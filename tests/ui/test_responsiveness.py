"""Responsiveness scenarios R1-R13 (M2 contract 8.3) and G1-G7 (M3 contract 8.4) on the real
application.

Every scenario runs the real window (``MainWindow`` on ``app.build_services``: the thread-mode
I/O service with payload checks, the real worker process, the stat probe) on the offscreen
platform under its own 5 ms ``EventLoopWatchdog`` (``TEST_INTERVAL_MS``), which attributes each
stall to the I/O jobs whose ``TaskTrace`` overlaps it [S5]. Warm-up before ``start()``: the
window is shown with a label in the UI font and one in the data font, then 300 ms pass (the
offscreen font-alias population otherwise counts as a 100-160 ms stall [S16b]). A scenario runs
at least 5 s and 1,000 ticks so its p99 means something [S4]; fixed ``qtbot.wait`` calls appear
only inside these measuring windows (8 General).

Pass (``tests/timing.py``): the largest raw tick-to-tick gap ``max_gap_ms`` is at most
``scenario_max_gap_ms()`` and the coordinated-omission-corrected p99 lateness at most
``scenario_p99_ms()``: 100 ms / 50 ms with ``TINYH5_STRICT_TIMING=1`` (PROMPT 7 fails any stall
over 100 ms; lateness under-reports a stall by up to one interval [S2]), 250 ms / 100 ms
otherwise. The relaxed limits stay until per-OS noise floors from CI exist (fact S22, rule
0.10). Each report is printed (with the stall list and the I/O tasks behind each stall), attached
to the JUnit XML (``record_property``) and, with ``TINYH5_SCENARIO_REPORT=FILE``, appended to
FILE as one JSON line.

Each measuring window also records the swap in use and the 1-minute load average before and
after it, and stalls list the data grid's ``PaintTrace`` entries that overlap them as well as
the I/O jobs (M3 8.4 [TS5]).

The data grid scenarios (M3 8.4) drive the window's Data tab (``Rig.grid()``, a
:class:`GridDriver`) at the rig's 512 MiB budget. "Filled" is measured by :class:`FillClock`:
from the action (the last wheel event, the last thumb move, a jump) to the end of the first grid
paint after every tile the viewport needs is stored (or the designed state is shown).

* **G1 wheel storm**: one wheel event per millisecond for 2 s on ``/grid_1e10x1e6`` near its
  end, ``/sparse`` and ``/bigchunk_128m`` (heavy: its 128 MiB chunk bypasses the chunk cache at
  512 MiB); filled within ``ui_limit(150)`` ms of the last event.
* **G2 thumb storm**: the vertical thumb dragged to random positions for 2 s on big_table
  ``/table`` and ``/bigchunk_128m``; after the second-to-last move ``clear_caches`` and
  ``drop_tiles``, so the last move's read is uncached (asserted: ``cache_hits == 0`` and
  ``fill_blocks == 0``); filled within ``ui_limit(150)`` ms.
* **G3**: 500 seeded jumps to random rows and columns over the six G3 datasets, then
  Ctrl/⌘+End on each; each filled within ``ui_limit(300)`` ms.
* **G4 N-D play**: every slider of ``/shapes/six_d`` and ``/netcdf/temperature`` played to its
  end; no slice read is wasted (every read slice shown, none read twice, every request run once
  and delivered: the I/O trace and the requests).
* **G5 wide compound**: ``compound_wide``'s 2,340 fields crossed a page at a time; every read
  names at most 64 top-level fields.
* **G6 copy**: 100,000 cells of ``/sparse`` copied off the UI thread within ``ui_limit(2000)``
  ms; 100,001 cells give the late banner and no read.
* **G7 frame pacing**: a 60 Hz timer scrolls 3 rows per frame for 5 s on ``/table``,
  ``/grid_1e10x1e6`` and ``compound_wide`` in a 1200 × 800 window; event to painted p95 ≤
  ``ui_limit(16.7)`` ms, max ≤ ``ui_limit(33)`` ms, at DPR 1 here and at DPR 2 in a fresh
  child (``QT_SCALE_FACTOR=2``, rule 0.18).

This module also holds the harness the other system tests use (``Rig``, ``make_rig``,
``CI_FILES``, ``core_opens``, ``GridDriver``, ``FillClock``): ``tests/ui/test_scenarios.py``
(8.4 targets, L1, M3's cold jumps) and ``tests/ui/test_robustness_gui.py`` (8.5, M3 8.7).
"""

from __future__ import annotations

import contextlib
import functools
import gc
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import psutil
import pytest
import shiboken6
from PySide6.QtCore import QObject, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QCursor, QGuiApplication, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel
from pytestqt.qtbot import QtBot

from tests import timing
from tests.conftest import FixtureStore
from tests.fakes.browse import SGroup, SWide
from tests.timing import (
    cpu_slowdown,
    limit,
    scenario_max_gap_ms,
    scenario_p99_ms,
    strict,
    ui_limit,
)
from tests.ui.conftest import IconsTheme
from tests.ui.test_tree_model import Rig as TreeRig
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import child_entries, inspect_node
from tinyh5.core.scrollmap import thumb_travel
from tinyh5.core.util import KiB, MiB
from tinyh5.services import io_service as io_service_module
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.goto import GotoTarget
from tinyh5.services.io_context import ATTR_TEXT_MAX, IoContext, job_inspect
from tinyh5.services.page_cost import PAGE_SIZE
from tinyh5.services.paths import AppPaths
from tinyh5.services.requests import CancelToken, Outcome, Priority
from tinyh5.services.settings import Settings
from tinyh5.services.types import AttrValue, BadgeBatch, Inspected, Kind, StorageSize
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui.main_window import AppServices, MainWindow
from tinyh5.ui.theme.fonts import fallback_data_font, ui_font
from tinyh5.ui.tree.filter import FilterResult
from tinyh5.ui.tree.model import BADGE_ROLE, FlatTreeModel, FNode
from tinyh5.ui.tree.panel import TreePanel
from tinyh5.ui.tree.view import FlatTreeView
from tinyh5.ui.watchdog import TEST_INTERVAL_MS, EventLoopWatchdog, WatchdogReport

pytestmark = pytest.mark.gui

#: Wait for anything behind the I/O thread or the worker (8 General: 10-30 s).
WAIT_MS: Final = 30_000
#: Minimum length of a scenario's measuring window and its minimum tick count [S4].
MIN_SCENARIO_S: Final = 5.0
MIN_TICKS: Final = 1_000
#: Gaps from this length on are listed as stalls (with their I/O tasks) in the report.
STALL_MS: Final = 40.0
#: Warm-up before the watchdog starts [S16b].
WARMUP_MS: Final = 300
#: Budget of the scenario window (as the ``services`` fixture: roomy, far below 2 GiB).
BUDGET_MIB: Final = 512
#: Window size: the offscreen screen is 800 x 800, so a larger window is clamped anyway.
WINDOW_SIZE: Final = (800, 760)
REPORT_ENV: Final = "TINYH5_SCENARIO_REPORT"

WIDE_LINKS: Final = 20_004  # ci profile of wide_group.h5: 20,000 numbered children + 4 others
WIDE_DEPTH: Final = 1_024

#: Every file the ci profile produces, as (fixture, file name). ``test_robustness_gui.py``
#: checks that this list equals the manifest, so a new fixture file cannot be skipped silently.
CI_FILES: Final[tuple[tuple[str, str], ...]] = (
    ("bad", "bad_base.h5"),
    ("bad", "bad_corrupt.h5"),
    ("bad", "bad_corrupt_header.h5"),
    ("bad", "bad_empty.h5"),
    ("bad", "bad_filter.h5"),
    ("bad", "bad_hdf4.hdf"),
    ("bad", "bad_matv5.mat"),
    ("bad", "bad_netcdf3.nc"),
    ("bad", "bad_not_hdf5.bin"),
    ("bad", "bad_truncated.h5"),
    ("bad", "bad_truncated_noopen.h5"),
    ("big_table", "big_table.h5"),
    ("huge_contig", "huge_contig.h5"),
    ("huge_sparse", "huge_sparse.h5"),
    ("pandas_store", "pandas_store.h5"),
    ("wide_group", "wide_group.h5"),
    ("zoo", "mat73.mat"),
    ("zoo", "userblock.h5"),
    ("zoo", "vds_src_0.h5"),
    ("zoo", "vds_src_1.h5"),
    ("zoo", "vds_src_2.h5"),
    ("zoo", "vds_src_3.h5"),
    ("zoo", "zoo.h5"),
    ("zoo", "zoo_external.h5"),
    ("zoo", "zoo_external.raw"),
)


def ci_file(fixtures: FixtureStore, name: str) -> Path:
    """Path of ci fixture file ``name`` (generated on first use)."""
    fixture = next(f for f, n in CI_FILES if n == name)
    return fixtures.path(fixture, name)


def ci_files(fixtures: FixtureStore) -> list[Path]:
    return [fixtures.path(fixture, name) for fixture, name in CI_FILES]


def deep_leaf(depth: int = WIDE_DEPTH) -> str:
    return "/deep" + "".join(f"/l{i}" for i in range(depth)) + "/leaf"


def join(group: str, name: str) -> str:
    return f"/{name}" if group == "/" else f"{group}/{name}"


def core_opens(path: Path) -> bool:
    """Whether core opens ``path`` the way ``IoContext.open`` does (sniff and open, inspect the
    root, list its first page). Run before any window opens the file: HDF5 shares one file
    object per process between handles."""
    handle = LocalH5File(str(path), MemoryBudget(256 * MiB))
    try:
        handle.open()
        inspect_node(handle, "/")
        child_entries(handle, "/", 0, PAGE_SIZE)
    except TinyH5Error:
        return False
    finally:
        handle.close()
    return True


def swap_used_mb() -> float:
    try:
        return psutil.swap_memory().used / 1e6
    except Exception:  # an exotic platform: the report says so
        return float("nan")


def load_average() -> float:
    """The 1-minute load average (NaN where the platform has none)."""
    try:
        return float(os.getloadavg()[0])
    except (AttributeError, OSError):  # Windows
        return float("nan")


# ---------------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------------
@dataclass
class Measurement:
    """One scenario's measuring window (filled when the ``with`` block ends)."""

    name: str
    t0_ns: int = 0
    duration_s: float = 0.0
    report: WatchdogReport | None = None
    swap_mb: float = float("nan")
    #: Swap in use and the 1-minute load average when the window opened (8.4: before and after).
    swap_before_mb: float = float("nan")
    load_before: float = float("nan")
    load_after: float = float("nan")
    notes: dict[str, object] = field(default_factory=dict)

    @property
    def r(self) -> WatchdogReport:
        assert self.report is not None, "the measuring window has not ended"
        return self.report


def describe(m: Measurement, gap_limit: float, p99_limit: float) -> str:
    r = m.r
    mode = "strict" if strict() else "relaxed"
    head = (
        f"{m.name}: {m.duration_s:.1f} s, {r.ticks} ticks at {r.interval_ms} ms; lateness "
        f"p50 {r.p50_ms:.2f} ms, p99 {r.p99_ms:.2f} ms, p99* {r.p99_corrected_ms:.2f} ms, "
        f"max {r.max_ms:.1f} ms; max gap {r.max_gap_ms:.1f} ms; {len(r.stalls)} stalls >= "
        f"{STALL_MS:.0f} ms; limits gap {gap_limit:.0f} ms / p99* {p99_limit:.0f} ms ({mode}); "
        f"swap used {m.swap_before_mb:,.0f} -> {m.swap_mb:,.0f} MB; load {m.load_before:.2f} -> "
        f"{m.load_after:.2f}"
    )
    lines = [head]
    lines += [f"  {key}: {value}" for key, value in m.notes.items()]
    for stall in r.stalls[:40]:
        at = (stall.at_ns - m.t0_ns) / 1e9
        tasks = ", ".join(stall.tasks) if stall.tasks else "no I/O task overlapped"
        lines.append(f"  stall {stall.duration_ms:.1f} ms at +{at:.3f} s: {tasks}")
    if len(r.stalls) > 40:
        lines.append(f"  ... and {len(r.stalls) - 40} more stalls")
    return "\n".join(lines)


class Watch:
    """A 5 ms watchdog with the scenario window rules (warm-up done by the caller)."""

    def __init__(
        self,
        qtbot: QtBot,
        io: Any,
        record: Callable[[str, object], None],
    ) -> None:
        self.qtbot = qtbot
        self.dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS, io=io)
        self.record = record

    @contextlib.contextmanager
    def measure(self, name: str, *, min_s: float = MIN_SCENARIO_S) -> Iterator[Measurement]:
        """Measure the ``with`` block, padded to ``min_s`` seconds and ``MIN_TICKS`` ticks.

        Before the window the garbage of earlier tests is collected here (the UI thread) and
        what remains is frozen, as ``app.main`` freezes its start-up objects (``freeze_gc``): a
        full collection inside the window then walks what the scenario allocates, not the heap
        of the thousands of tests before it in this pytest process (an idle G2 window of the
        wave-4 full suite stalled 172 ms with no I/O job and no paint overlapping)."""
        m = Measurement(name)
        m.swap_before_mb = swap_used_mb()
        m.load_before = load_average()
        gc.collect()
        gc.freeze()
        dog = self.dog
        dog.start()
        m.t0_ns = time.perf_counter_ns()
        try:
            yield m
            rest = min_s - (time.perf_counter_ns() - m.t0_ns) / 1e9
            if rest > 0:
                self.qtbot.wait(math.ceil(rest * 1000))  # the measuring window itself
            self.qtbot.waitUntil(lambda: dog.report().ticks >= MIN_TICKS, timeout=WAIT_MS)
        finally:
            dog.stop()
            gc.unfreeze()
        m.duration_s = (time.perf_counter_ns() - m.t0_ns) / 1e9
        m.report = dog.report()
        m.swap_mb = swap_used_mb()
        m.load_after = load_average()

    def check(
        self, m: Measurement, *, max_gap_ms: float | None = None, p99_ms: float | None = None
    ) -> None:
        """Print and record the report, then assert the 8.3 criteria."""
        gap_limit = scenario_max_gap_ms() if max_gap_ms is None else max_gap_ms
        p99_limit = scenario_p99_ms() if p99_ms is None else p99_ms
        text = describe(m, gap_limit, p99_limit)
        sys.stdout.write(text + "\n")  # shown by pytest on failure (and with -s)
        r = m.r
        key = m.name.split()[0].lower()
        for prop, value in (
            ("ticks", r.ticks),
            ("p99_ms", round(r.p99_ms, 3)),
            ("p99_corrected_ms", round(r.p99_corrected_ms, 3)),
            ("max_gap_ms", round(r.max_gap_ms, 3)),
            ("stalls", len(r.stalls)),
            ("duration_s", round(m.duration_s, 2)),
            ("swap_used_mb", _rounded(m.swap_mb)),
            ("swap_before_mb", _rounded(m.swap_before_mb)),
            ("load_before", _rounded(m.load_before, 2)),
            ("load_after", _rounded(m.load_after, 2)),
        ):
            self.record(f"{key}_{prop}", value)
        _append_report(m)
        assert r.ticks >= MIN_TICKS, text
        assert r.max_gap_ms <= gap_limit, text
        assert r.p99_corrected_ms <= p99_limit, text


def _rounded(value: float, digits: int = 0) -> float | None:
    """``round(value, digits)``, or None for NaN (JSON and JUnit properties)."""
    return None if math.isnan(value) else round(value, digits)


def _append_report(m: Measurement) -> None:
    target = os.environ.get(REPORT_ENV, "").strip()
    if not target:
        return
    r = m.r
    line = {
        "scenario": m.name,
        "strict": strict(),
        "duration_s": round(m.duration_s, 3),
        "ticks": r.ticks,
        "interval_ms": r.interval_ms,
        "p50_ms": round(r.p50_ms, 3),
        "p99_ms": round(r.p99_ms, 3),
        "p99_corrected_ms": round(r.p99_corrected_ms, 3),
        "max_ms": round(r.max_ms, 3),
        "max_gap_ms": round(r.max_gap_ms, 3),
        "stalls": [[round(s.duration_ms, 1), list(s.tasks)] for s in r.stalls[:40]],
        "swap_used_mb": _rounded(m.swap_mb),
        "swap_before_mb": _rounded(m.swap_before_mb),
        "load_before": _rounded(m.load_before, 2),
        "load_after": _rounded(m.load_after, 2),
        "notes": {k: str(v) for k, v in m.notes.items()},
    }
    with Path(target).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


def warm_up(qtbot: QtBot, parent: Any) -> None:
    """Show a label in the UI font and one in the data font, then wait 300 ms [S16b]."""
    labels = []
    for font in (ui_font(), fallback_data_font()):
        label = QLabel("TinyH5 warm-up 0123456789 · × →", parent)
        label.setFont(font)
        label.show()
        labels.append(label)
    qtbot.wait(WARMUP_MS)
    for label in labels:
        label.hide()
        label.deleteLater()


# ---------------------------------------------------------------------------------------------
# the window on the real services
# ---------------------------------------------------------------------------------------------
@dataclass
class Rig:
    """``MainWindow`` on the real services, a 5 ms watchdog and the errors the service sent."""

    qtbot: QtBot
    window: MainWindow
    services: AppServices
    settings: Settings
    watch: Watch
    errors: list[ErrorInfo] = field(default_factory=list)
    #: R8 ends the services itself (a failed join): teardown then skips the clean check.
    clean_shutdown: bool = True

    # -- parts -------------------------------------------------------------------------------
    @property
    def model(self) -> FlatTreeModel:
        return self.window.model()

    @property
    def view(self) -> FlatTreeView:
        return self.window.tree_view()

    @property
    def browse(self) -> Any:
        return self.services.browse

    @property
    def io(self) -> Any:
        return self.services.io

    @property
    def budget(self) -> MemoryBudget:
        return self.services.budget

    def measure(self, name: str, *, min_s: float = MIN_SCENARIO_S) -> Any:
        return self.watch.measure(name, min_s=min_s)

    def check(self, m: Measurement, **limits: float) -> None:
        self.watch.check(m, **limits)

    def wait(self, pred: Callable[[], bool], timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(pred, timeout=timeout)

    def grid(self) -> GridDriver:
        """The Data tab's driver (M3 scenarios)."""
        return GridDriver(self.window, self.services, self.wait)

    # -- errors the window was sent ----------------------------------------------------------
    def collect_errors(self) -> None:
        browse = self.browse

        def from_event(ev: object) -> None:
            error = getattr(ev, "error", None)
            if isinstance(error, ErrorInfo):
                self.errors.append(error)

        def from_badges(batch: BadgeBatch) -> None:
            self.errors.extend(batch.errors.values())

        def from_tiles(delivery: Any) -> None:  # GridTiles: the grid's tile failures
            self.errors.extend(failure.error for failure in delivery.failed)

        for signal in (browse.requestFailed, browse.pageFailed, browse.fileOpenFailed):
            signal.connect(from_event)
        browse.fileStateChanged.connect(from_event)
        browse.badgesReady.connect(from_badges)
        grid = self.services.grid  # GridFailed (open, tiles, cell, copy) and tile failures
        grid.failed.connect(from_event)
        grid.tilesReady.connect(from_tiles)

    def internal_errors(self) -> list[ErrorInfo]:
        return [e for e in self.errors if e.internal]

    # -- worker spy --------------------------------------------------------------------------
    def spy_worker(self) -> list[tuple[WOp, str, str]]:
        """Record ``(op, group, name)`` of every request the browse service sends the worker."""
        worker = self.services.worker
        submit = worker.submit
        ops: list[tuple[WOp, str, str]] = []

        def spy(op: WOp, **kwargs: Any) -> int:
            ops.append((op, str(kwargs.get("group", "")), str(kwargs.get("name", ""))))
            return int(submit(op, **kwargs))

        worker.submit = spy  # type: ignore[method-assign]
        return ops

    def io_labels(self) -> list[str]:
        return [t.label for t in self.io.trace()]

    # -- files -------------------------------------------------------------------------------
    def open_paths(self, paths: Sequence[Path | str]) -> dict[Path, int]:
        """Open ``paths`` through the open controller (as a drop does); returns their ids once
        every row is FILE or FILE_ERROR."""
        before = {fid for fid, _ in self.model.files()}
        self.window.opener().open_paths([str(p) for p in paths])
        model = self.model
        by_path: dict[str, int] = {}
        for fid, _name in model.files():
            known = model.file_path(fid)
            if fid not in before and known is not None:
                by_path[_norm(known)] = fid
        out = {Path(p): by_path[_norm(p)] for p in paths}  # string work only: no stat here
        self.wait_settled(out.values())
        return out

    def open(self, path: Path | str) -> int:
        return self.open_paths([path])[Path(path)]

    def wait_settled(self, fids: Iterable[int]) -> None:
        wanted = list(fids)
        model = self.model

        def settled() -> bool:
            return all(model.file_kind(f) in (Kind.FILE, Kind.FILE_ERROR) for f in wanted)

        self.qtbot.waitUntil(settled, timeout=WAIT_MS)

    # -- tree --------------------------------------------------------------------------------
    def flat(self, fid: int, path: str) -> int:
        flat = self.model.flat_row_of(fid, path)
        assert flat is not None, f"{path} is not a visible row"
        return flat

    def node(self, fid: int, path: str) -> FNode:
        node = self.model.node_for(fid, path)
        assert node is not None, f"{path} was never expanded"
        return node

    def expand(self, fid: int, path: str) -> FNode:
        """Expand group ``path`` and wait for its first page (or its error)."""
        self.model.expand_row(self.flat(fid, path))
        node = self.node(fid, path)
        self.qtbot.waitUntil(
            lambda: bool(node.names) or node.exhausted or node.error is not None, timeout=WAIT_MS
        )
        return node

    def page_all(self, node: FNode) -> None:
        """Request pages of ``node`` until it is exhausted (navigation's way, no painting)."""
        model = self.model
        while not node.exhausted and node.error is None and not node.budget_stopped:
            loaded = len(node.names)
            if not node.pending and not model.request_more(node, Priority.PREFETCH):
                return

            def moved(loaded: int = loaded) -> bool:
                return (
                    len(node.names) > loaded
                    or node.exhausted
                    or node.error is not None
                    or not node.pending
                )

            self.qtbot.waitUntil(moved, timeout=WAIT_MS)

    def scroll_all(self, node: FNode) -> None:
        """Load every page of ``node`` by tail-paint paging: keep its last loaded row painted
        (the node must be the last rows of the table) until it is exhausted."""
        view = self.view
        timer = QTimer()
        timer.setInterval(20)
        timer.timeout.connect(view.scrollToBottom)
        timer.start()
        try:
            self.qtbot.waitUntil(
                lambda: node.exhausted or node.error is not None or node.budget_stopped,
                timeout=WAIT_MS * 2,
            )
        finally:
            timer.stop()
        view.scrollToBottom()

    def visible_flats(self) -> range:
        view = self.view
        first = view.rowAt(0)
        if first < 0:
            return range(0)
        last = view.rowAt(view.viewport().height() - 1)
        if last < 0:
            last = self.model.rowCount() - 1
        return range(first, last + 1)

    def visible_badges_loaded(self) -> bool:
        """Every painted link row has its badge (no skeleton)."""
        model = self.model
        for flat in self.visible_flats():
            ref = model.ref_at(flat)
            if ref is None or ref.kind in _NO_BADGE or ref.row < 0:
                continue
            if model.index(flat, 1).data(BADGE_ROLE) is None:
                return False
        return True

    def wait_visible_badges(self, timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(self.visible_badges_loaded, timeout=timeout)

    def select(self, fid: int, path: str, *, wait: bool = True) -> None:
        """Select row ``path`` (``"/"``: the file row) and wait until the inspector, its
        attributes and the summary have loaded it."""
        self.view.select_flat(self.flat(fid, path))
        if wait:
            self.qtbot.waitUntil(lambda: selection_loaded(self.window, fid, path), timeout=WAIT_MS)

    # -- I/O thread probes -------------------------------------------------------------------
    def io_call(self, job: Callable[..., object], **kwargs: Any) -> object:
        """Run ``job(ctx, token, **kwargs)`` on the I/O thread and return its value."""
        outcomes: list[Outcome] = []
        self.io.submit(
            Priority.VISIBLE,
            ("probe", 0),
            functools.partial(job, **kwargs),
            outcomes.append,
            label=f"test probe {getattr(job, '__name__', 'job')}",
        )
        self.qtbot.waitUntil(lambda: bool(outcomes), timeout=WAIT_MS)
        out = outcomes[0]
        assert out.ok, out.error
        return out.value

    # -- teardown ----------------------------------------------------------------------------
    def close(self) -> None:
        window = self.window
        if shiboken6.isValid(window):
            window.release()
            window.close()
        clean = True
        if self.clean_shutdown:
            clean = self.services.shutdown(2.0)
        if shiboken6.isValid(window):
            shiboken6.delete(window)
        if self.clean_shutdown:
            assert clean, "the I/O thread did not stop within 2 s"
            assert self.budget.used(HDF5_CACHES) == 0, "an HDF5 handle was left open"


def _norm(path: Path | str) -> str:
    """The browse service's identity of a path (``normcase(abspath)``)."""
    return os.path.normcase(os.path.abspath(str(path)))


#: Rows that never get a badge (file rows, "Show links" rows).
_NO_BADGE: Final = frozenset(
    {Kind.FILE, Kind.FILE_ERROR, Kind.FILE_OPENING, Kind.MORE_BEFORE, Kind.MORE_AFTER}
)


def selection_loaded(window: MainWindow, fid: int, path: str) -> bool:
    """The inspector (overview and attributes) and the summary show ``path`` and wait for
    nothing (the summary only when it is the center page)."""
    inspector = window.inspector()
    if inspector.current() != (fid, path):
        return False
    if inspector._inspect.active or inspector._attrs.active:
        return False
    if window.center().page() == "summary":
        summary = window.summary()
        if summary.current() != (fid, path) or summary._inspect.token != 0:
            return False
    return True


def _mdc_status(
    ctx: IoContext, _token: CancelToken, *, file_id: int, group: str
) -> tuple[int, int, bool]:
    """I/O thread: list the first page of ``group`` (which loads its local heap, as a tree
    page does), then the handle's metadata-cache size against its cap and the huge-heap flag
    (other jobs in between may have evicted the heap, so it is loaded here)."""
    handle = ctx.handle(file_id)
    child_entries(handle, group, 0, PAGE_SIZE)
    status = handle.metadata_cache_status()
    return status.cur_size, status.configured_max, ctx.huge_heap(file_id)


@pytest.fixture
def make_rig(  # noqa: PLR0917  (pytest passes fixtures positionally)
    qtbot: QtBot,
    icons_theme: IconsTheme,
    settings: Settings,
    app_paths: AppPaths,
    app_runtime: None,
    record_property: Callable[[str, object], None],
) -> Iterator[Callable[..., Rig]]:
    """``make_rig(*, io_context=None, router=None, budget_mib=512)``: a shown window on the
    real services (worker ready), warmed up, with error collection on."""
    from tinyh5.app import build_services

    made: list[Rig] = []

    def make(
        *,
        io_context: Callable[[MemoryBudget, Any], IoContext] | None = None,
        router: Any = None,
        budget_mib: int = BUDGET_MIB,
    ) -> Rig:
        budget = MemoryBudget(budget_mib * MiB)
        services = build_services(
            budget,
            app_paths,
            start_worker=True,
            check_payloads=True,
            io_context=io_context,
            router=router,
        )
        window = MainWindow(
            services, icons_theme.theme, icons_theme.icons, settings, fallback_data_font()
        )
        rig = Rig(qtbot, window, services, settings, Watch(qtbot, services.io, record_property))
        # stalls list the grid's paints too (M3 8.4 [TS5]); the window's own watchdog has them
        rig.watch.dog.add_ui_trace(window.grid_panel().controller.paint_trace.entries)
        made.append(rig)
        rig.collect_errors()
        window.restore_layout()
        window.resize(*WINDOW_SIZE)
        window.show()
        qtbot.waitExposed(window)
        qtbot.waitUntil(lambda: services.worker.state == "ready", timeout=WAIT_MS)
        warm_up(qtbot, window)
        return rig

    try:
        yield make
    finally:
        for rig in made:
            rig.close()


# ---------------------------------------------------------------------------------------------
# generated test files (written by a child process: building them here peaked at 1.96 GB [C1])
# ---------------------------------------------------------------------------------------------
BIG_CHUNKS: Final = 400_000
SMALL_DATASETS: Final = 50
VLEN_ELEMENTS: Final = 1_000_000

MAKE_MANY_CHUNKS = """
import sys
import h5py
import numpy as np

path, big, small = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with h5py.File(path, "w", libver="earliest") as f:  # v1 B-tree chunk index [C1]
    g = f.create_group("grp")
    d = g.create_dataset("big", shape=(big,), chunks=(1,), dtype="u1")
    ones = np.ones(10_000, "u1")
    for i in range(0, big, 10_000):
        d[i : i + 10_000] = ones[: min(10_000, big - i)]
    for i in range(small):
        g.create_dataset(f"small_{i:02d}", data=np.arange(10 + i))
with h5py.File(path, "r") as f:
    print(f["grp/big"].id.get_storage_size())
"""

MAKE_VLEN = """
import sys
import h5py
import numpy as np

path, n = sys.argv[1], int(sys.argv[2])
with h5py.File(path, "w", libver="latest") as f:
    g = f.create_group("g")
    values = np.array([f"s{i}" for i in range(n)], dtype=object)
    g.attrs.create("vlen_1m", values, dtype=h5py.string_dtype())
    g.attrs["small"] = 7
"""


@dataclass(frozen=True)
class ChunksFile:
    path: Path
    big_storage: int


@pytest.fixture(scope="session")
def many_chunks_file(tmp_path_factory: pytest.TempPathFactory) -> ChunksFile:
    """``/grp``: a 400,000-chunk dataset ``big`` beside 50 small datasets (R10)."""
    path = tmp_path_factory.mktemp("r10") / "many_chunks.h5"
    proc = subprocess.run(
        [sys.executable, "-c", MAKE_MANY_CHUNKS, str(path), str(BIG_CHUNKS), str(SMALL_DATASETS)],
        check=True,
        timeout=240,
        capture_output=True,
        text=True,
    )
    return ChunksFile(path, int(proc.stdout.split()[-1]))


@pytest.fixture(scope="session")
def vlen_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``/g`` with a 1,000,000-element variable-length string attribute ``vlen_1m`` (R11)."""
    path = tmp_path_factory.mktemp("r11") / "vlen_attr.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_VLEN, str(path), str(VLEN_ELEMENTS)], check=True, timeout=240
    )
    return path


# ---------------------------------------------------------------------------------------------
# helpers for input
# ---------------------------------------------------------------------------------------------
def wheel(view: FlatTreeView, notches: int) -> None:
    """One wheel event on the tree's viewport (positive: up)."""
    viewport = view.viewport()
    pos = QPointF(viewport.width() / 2, viewport.height() / 2)
    event = QWheelEvent(
        pos,
        QPointF(viewport.mapToGlobal(pos.toPoint())),
        QPoint(0, 0),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, event)


class Ticker(QObject):
    """Calls ``step(i)`` every ``interval_ms`` (PreciseTimer) ``count`` times; ``done`` after."""

    def __init__(self, interval_ms: int, count: int, step: Callable[[int], None]) -> None:
        super().__init__()
        self.count = count
        self.step = step
        self.i = 0
        self.failure: BaseException | None = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(interval_ms)
        self.timer.timeout.connect(self._tick)

    @property
    def done(self) -> bool:
        return self.i >= self.count or self.failure is not None

    def start(self) -> None:
        self.timer.start()

    def _tick(self) -> None:
        if self.done:
            self.timer.stop()
            return
        try:
            self.step(self.i)
        except BaseException as exc:  # reported by the test, never into Qt
            self.failure = exc
            self.timer.stop()
            return
        self.i += 1
        if self.i >= self.count:
            self.timer.stop()

    def wait(self, qtbot: QtBot, timeout: int = WAIT_MS) -> None:
        qtbot.waitUntil(lambda: self.done, timeout=timeout)
        if self.failure is not None:
            raise self.failure


# =============================================================================================
# R1 open everything
# =============================================================================================
def test_r1_open_everything(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """All 25 ci fixture files (the bad ones too) open in one window, each as FILE or
    FILE_ERROR as core opens it, and every file row's inspector and summary load."""
    paths = ci_files(fixtures)
    expected = {p: core_opens(p) for p in paths}
    rig = make_rig()
    with rig.measure("R1 open everything") as m:
        fids = rig.open_paths(paths)
        for fid in fids.values():
            rig.select(fid, "/")
        m.notes["files"] = len(fids)
    rig.check(m)
    kinds = {p: rig.model.file_kind(fid) for p, fid in fids.items()}
    want = {p: Kind.FILE if expected[p] else Kind.FILE_ERROR for p in paths}
    assert {p.name: k for p, k in kinds.items()} == {p.name: k for p, k in want.items()}
    assert rig.internal_errors() == []


# =============================================================================================
# R2 browse wide (ci)
# =============================================================================================
def test_r2_browse_wide(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """Expand ``/wide`` (20,004 links), scroll to the end through every page (tail-paint
    paging) while badges load, then select 50 rows (inspector and attributes)."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    with rig.measure("R2 browse wide") as m:
        node = rig.expand(fid, "/wide")
        rig.scroll_all(node)
        rig.wait_visible_badges()
        for i in range(50):
            rig.select(fid, join("/wide", node.names[i * (WIDE_LINKS // 50)]))
        m.notes["rows"] = len(node.names)
    rig.check(m)
    assert len(node.names) == WIDE_LINKS
    assert node.exhausted
    assert rig.internal_errors() == []


# =============================================================================================
# R3 scroll storm [Q16]
# =============================================================================================
STORM_MS: Final = 2_000


def test_r3_scroll_storm(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """A wheel event every 1 ms for 2 s near the bottom of ``/wide`` (three notches up for
    every one down, so the viewport keeps reaching rows without badges); within 300 ms of the
    last event every row in the viewport shows its badge."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    node = rig.expand(fid, "/wide")
    rig.scroll_all(node)
    rig.wait_visible_badges()
    view = rig.view
    deadline = [math.inf]

    def storm(i: int) -> None:
        wheel(view, -1 if i % 4 == 3 else 1)
        if time.perf_counter() >= deadline[0]:
            ticker.count = i + 1  # the storm ends with this event

    ticker = Ticker(1, 10 * STORM_MS, storm)
    with rig.measure("R3 scroll storm") as m:
        top_before = view.rowAt(0)
        deadline[0] = time.perf_counter() + STORM_MS / 1000
        ticker.start()
        ticker.wait(rig.qtbot)
        ended = time.perf_counter()
        rig.wait_visible_badges(timeout=WAIT_MS)
        settle_ms = (time.perf_counter() - ended) * 1000
        m.notes["wheel events"] = ticker.i
        m.notes["rows moved"] = top_before - view.rowAt(0)
        m.notes["viewport complete after"] = f"{settle_ms:.0f} ms"
    rig.check(m)
    assert ticker.i >= 500, "the storm sent too few events to mean anything"
    assert view.rowAt(0) < top_before, "the storm did not move the viewport"
    assert settle_ms <= ui_limit(300), f"viewport incomplete {settle_ms:.0f} ms after the storm"
    assert rig.internal_errors() == []


# =============================================================================================
# R4 metadata burst [Q4]
# =============================================================================================
def test_r4_metadata_burst(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """The ci group's local heap cannot fit a 64 KiB metadata cache (``huge_heap``): badges go
    to the worker and no badge job of ``/wide`` runs on the I/O thread. Then, with the worker
    stopped (degraded mode), 60 one-row badge jobs queue on the I/O thread and a VISIBLE
    inspect submitted after them is answered within 100 ms."""
    rig = make_rig(
        io_context=lambda b, s: IoContext(
            b, stat_probe=s, mdc_ceiling=64 * KiB, handle_mdc_max=64 * KiB
        )
    )
    ops = rig.spy_worker()
    browse = rig.browse
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    inspected: dict[int, float] = {}

    def on_inspected(ev: Inspected) -> None:
        if ev.view == ("r4", 0):
            inspected.setdefault(ev.token, time.perf_counter())

    browse.inspected.connect(on_inspected)
    one_row_badges: list[int] = []

    def on_badges(batch: BadgeBatch) -> None:
        if batch.final and len(batch.rows) == 1:
            one_row_badges.append(batch.rows[0])

    browse.badgesReady.connect(on_badges)
    with rig.measure("R4 metadata burst") as m:
        node = rig.expand(fid, "/wide")
        status = rig.io_call(_mdc_status, file_id=fid, group="/wide")
        assert isinstance(status, tuple)
        cur, cap, huge = status
        assert cur > cap, (cur, cap)
        assert huge
        rig.page_all(node)
        for _ in range(3):  # a few screens: badges come from the worker
            rig.wait_visible_badges()
            view = rig.view
            view.verticalScrollBar().setValue(
                view.verticalScrollBar().value() + view.viewport().height()
            )
        rig.wait_visible_badges()
        # (the root's three rows were described on the I/O thread before /wide's page showed
        # that the file's heap does not fit; every /wide badge comes from the worker)
        assert any(op == WOp.BADGES and group == "/wide" for op, group, _n in ops)
        assert not [label for label in rig.io_labels() if label.startswith("badges /wide")]
        # degraded mode: the worker stops, huge-heap badges run here one row per job
        worker = rig.services.worker
        assert isinstance(worker, WorkerClient)
        worker.close()
        rig.qtbot.waitUntil(lambda: not browse.worker_available(), timeout=WAIT_MS)
        rows = list(range(12_000, 12_060))
        browse.request_badges(
            fid, node.id, node.gen, "/wide", [(r, node.names[r], node.kinds[r]) for r in rows]
        )
        t0 = time.perf_counter()
        token = browse.inspect(("r4", 0), fid, "/wide/c0015000")
        rig.qtbot.waitUntil(lambda: token in inspected, timeout=WAIT_MS)
        inspect_ms = (inspected[token] - t0) * 1000
        rig.qtbot.waitUntil(lambda: set(rows) <= set(one_row_badges), timeout=WAIT_MS)
        m.notes["inspect after submit"] = f"{inspect_ms:.1f} ms"
        m.notes["metadata cache"] = f"cur {cur:,} B > cap {cap:,} B"
    rig.check(m)
    one_row_jobs = [label for label in rig.io_labels() if label == "badges /wide (1 rows)"]
    assert len(one_row_jobs) >= len(rows)
    assert inspect_ms <= limit(100, 250), f"inspect answered {inspect_ms:.1f} ms after submit"


# =============================================================================================
# R5 cached burst [Q19]
# =============================================================================================
BURST_JOBS: Final = 3_000
BURST_CHUNK: Final = 100


def test_r5_cached_burst(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """3,000 cheap I/O jobs: inspects of zoo.h5 objects already in the metadata cache,
    submitted 100 per event-loop pass."""
    zoo = ci_file(fixtures, "zoo.h5")
    paths = _first_paths(zoo, 400)  # before the window opens the file
    rig = make_rig()
    fid = rig.open(zoo)
    io = rig.io
    warm: dict[str, float] = {}

    def warm_done(path: str, out: Outcome) -> None:
        warm[path] = (out.t_end_ns - out.t_start_ns) / 1e6 if out.ok else math.inf

    view = ("burst", 0)
    for i, path in enumerate(paths):
        io.submit(
            Priority.PREFETCH,
            view,
            functools.partial(job_inspect, token_id=i, view=view, file_id=fid, path=path),
            functools.partial(warm_done, path),
            label=f"warm {path}",
        )
    rig.qtbot.waitUntil(lambda: len(warm) == len(paths), timeout=WAIT_MS)
    cheap = [p for p, ms in warm.items() if ms < 1.0]
    assert len(cheap) >= 100, f"only {len(cheap)} cheap objects"
    done: list[bool] = []

    def submit_chunk(i: int) -> None:
        for j in range(i * BURST_CHUNK, (i + 1) * BURST_CHUNK):
            path = cheap[j % len(cheap)]
            io.submit(
                Priority.PREFETCH,
                view,
                functools.partial(job_inspect, token_id=j, view=view, file_id=fid, path=path),
                lambda out: done.append(out.ok),
                label=f"burst {path}",
            )

    ticker = Ticker(0, BURST_JOBS // BURST_CHUNK, submit_chunk)
    with rig.measure("R5 cached burst") as m:
        t0 = time.perf_counter()
        ticker.start()
        ticker.wait(rig.qtbot)
        rig.qtbot.waitUntil(lambda: len(done) == BURST_JOBS, timeout=WAIT_MS)
        m.notes["jobs"] = f"{len(done):,} in {(time.perf_counter() - t0) * 1000:.0f} ms"
    rig.check(m)
    assert all(done)


def _first_paths(path: Path, limit_: int) -> list[str]:
    """Up to ``limit_`` object paths of ``path``, breadth first (core; before the window opens
    nothing else, so the I/O thread's handle is not shared)."""
    out: list[str] = []
    handle = LocalH5File(str(path), MemoryBudget(256 * MiB))
    try:
        handle.open()
        groups = ["/"]
        while groups and len(out) < limit_:
            group = groups.pop(0)
            entries = child_entries(handle, group, 0, PAGE_SIZE)
            for name, kind in zip(entries.names, entries.kinds, strict=True):
                if kind in (Kind.GROUP, Kind.DATASET, Kind.DATATYPE):
                    out.append(join(group, name))
                    if kind == Kind.GROUP:
                        groups.append(join(group, name))
    finally:
        handle.close()
    return out[:limit_]


# =============================================================================================
# R6 filter
# =============================================================================================
FILTER_QUERIES: Final = ("c00999", "c00012", "c01234", "c00500")


def test_r6_filter(qtbot: QtBot, icons_theme: IconsTheme, record_property: Any) -> None:
    """Typing 6 characters at 50 ms intervals into the filter over a synthetic 300,000-row
    store, rounds until the window is full (matches, no match, clearing in between)."""
    budget = MemoryBudget(1024 * MiB, shares={DECODED_STRINGS: 0.9})
    tree = TreeRig(qtbot, view=False, delay_ms=None, page_size=100_000, budget=budget)
    view = FlatTreeView()
    panel = TreePanel(tree.model, view, icons_theme.theme)
    try:
        panel.resize(420, 760)
        panel.show()
        qtbot.waitExposed(panel)
        tree.fake.add_synthetic(
            "/virtual/big.h5", SGroup({f"g{i}": SWide(100_000) for i in range(3)})
        )
        fid = tree.open("/virtual/big.h5")
        for i in range(3):
            tree.expand(fid, f"/g{i}")
        assert tree.model.loaded_rows >= 300_000
        warm_up(qtbot, panel)
        controller = panel.filter_controller
        edit = panel.filter_edit
        results: list[FilterResult | None] = []
        controller.resultReady.connect(results.append)
        watch = Watch(qtbot, None, record_property)
        rounds = 0
        matched: list[int] = []
        with watch.measure("R6 filter") as m:
            t0 = time.perf_counter()
            while rounds < len(FILTER_QUERIES) or time.perf_counter() - t0 < MIN_SCENARIO_S:
                query = FILTER_QUERIES[rounds % len(FILTER_QUERIES)]

                def type_one(i: int, q: str = query) -> None:
                    QTest.keyClicks(edit, q[i])

                def applied(q: str = query) -> bool:
                    return bool(results) and results[-1] is not None and results[-1].query == q

                ticker = Ticker(50, len(query), type_one)
                ticker.start()
                ticker.wait(qtbot)
                qtbot.waitUntil(applied, timeout=WAIT_MS)
                last = results[-1]
                assert last is not None
                matched.append(last.matched)
                QTest.keyClick(edit, Qt.Key.Key_Escape)  # clears at once
                qtbot.waitUntil(lambda: not tree.model.filtering, timeout=WAIT_MS)
                rounds += 1
            m.notes["rounds"] = rounds
            m.notes["slices"] = f"max {max(controller.slice_ms or [0.0]):.1f} ms"
        watch.check(m)
        assert matched[: len(FILTER_QUERIES)] == [300, 300, 0, 300]
    finally:
        panel.close()
        panel.deleteLater()
        tree.close()


# =============================================================================================
# R7 deep chain
# =============================================================================================
def test_r7_deep_chain(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """Go to the 1,024-level leaf of ``/deep`` (expanding every level) and back."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    nav = rig.window.navigation()
    view = rig.view

    def at(path: str) -> bool:
        ref = view.current_ref()
        return ref is not None and (ref.file_id, ref.path) == (fid, path)

    start = view.current_ref()
    assert start is not None
    with rig.measure("R7 deep chain") as m:
        t0 = time.perf_counter()
        nav.go(fid, deep_leaf())
        rig.qtbot.waitUntil(lambda: at(deep_leaf()), timeout=120_000)
        t1 = time.perf_counter()
        assert nav.can_back()
        nav.back()
        rig.qtbot.waitUntil(lambda: at(start.path), timeout=WAIT_MS)
        m.notes["go"] = f"{(t1 - t0) * 1000:.0f} ms"
        m.notes["back"] = f"{(time.perf_counter() - t1) * 1000:.0f} ms"
    rig.check(m)


DEEP_SELECTIONS: Final = 40


def test_r7_selections_deep_in_the_chain(
    make_rig: Callable[..., Rig], fixtures: FixtureStore
) -> None:
    """After Go to the 1,024-level leaf, select its 40 nearest ancestors one by one, each
    waiting until the inspector, its attributes and the summary have loaded it. (Added at the
    wave-4 integration: the 5,039-character paths laid out in word-wrapped labels made every
    such selection stall the window for 250-500 ms; R7 selects only the leaf.)

    Outside strict mode the relaxed limits are multiplied by this runner's ``cpu_slowdown()``.
    Each selection costs 34-39 ms of UI-thread CPU on the development machine (its I/O jobs
    about 5 ms), so on cores about 3x slower every selection is a 90-160 ms stall although
    nothing regressed: on that machine's efficiency cores (``cpu_slowdown()`` 3.15-3.30) the
    largest gap was 309-321 ms and p99* 199-212 ms, and R7b was the one scenario that failed
    there. The report lists those stalls under the ``inspect`` job they overlap; that job is not
    what blocks. Without the path elision R7b still fails on both kinds of core."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    view = rig.view
    leaf = deep_leaf()
    rig.window.navigation().go(fid, leaf)

    def at_leaf() -> bool:
        ref = view.current_ref()
        return ref is not None and (ref.file_id, ref.path) == (fid, leaf)

    rig.qtbot.waitUntil(at_leaf, timeout=120_000)
    rig.qtbot.waitUntil(lambda: selection_loaded(rig.window, fid, leaf), timeout=WAIT_MS)
    groups = [
        "/deep" + "".join(f"/l{i}" for i in range(depth))
        for depth in range(WIDE_DEPTH, WIDE_DEPTH - DEEP_SELECTIONS, -1)
    ]
    slowdown = 1.0 if strict() else cpu_slowdown()
    rig.watch.record("r7b_cpu_slowdown", round(slowdown, 3))
    with rig.measure("R7b deep selections") as m:
        t0 = time.perf_counter()
        for path in groups:
            rig.select(fid, path)
        m.notes["per selection"] = f"{(time.perf_counter() - t0) / len(groups) * 1000:.1f} ms"
        m.notes["cpu slowdown"] = "not applied (strict)" if strict() else f"{slowdown:.2f}"
    rig.check(m, max_gap_ms=scenario_max_gap_ms() * slowdown, p99_ms=scenario_p99_ms() * slowdown)
    assert rig.window.summary().current() == (fid, groups[-1])
    assert rig.internal_errors() == []


def test_cpu_slowdown_only_loosens(monkeypatch: pytest.MonkeyPatch) -> None:
    """R7b's scale: the reference workload's median time over the development machine's, never
    below 1, so a runner faster than that machine keeps the relaxed limits as they are."""
    monkeypatch.setattr(timing, "REFERENCE_WORK_MS", 1e9)
    assert cpu_slowdown(reps=1) == 1.0
    monkeypatch.setattr(timing, "REFERENCE_WORK_MS", 1e-6)
    assert cpu_slowdown(reps=3) > 1_000.0
    with pytest.raises(ValueError, match="reps"):
        cpu_slowdown(reps=0)


# =============================================================================================
# R8 quit during a long call [Q10b]
# =============================================================================================
#: ``child_entries`` calls ``cancelled()`` once before iterating, then every 1,000 links.
_CANCEL_CHECKS: Final = 1 + WIDE_LINKS // 1_000


def _slow_listing(ctx: IoContext, _token: CancelToken, *, file_id: int, seconds: float) -> int:
    """A real HDF5 call that runs ``seconds``: one ``H5Literate`` over ``/wide`` whose Python
    callback sleeps at each cancel check, so h5py's lock stays held the whole time [G3]."""
    pause = seconds / _CANCEL_CHECKS

    def slow() -> bool:
        time.sleep(pause)
        return False

    handle = ctx.handle(file_id)
    return len(child_entries(handle, "/wide", 0, WIDE_LINKS, cancelled=slow).names)


def test_r8_quit_during_a_long_call(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a 3 s HDF5 call holds h5py's lock on the I/O thread the window keeps responding
    (scrolling, selecting: those requests queue); quitting during a second such call takes the
    ``os._exit`` path of ``shutdown_app`` at once, the I/O bridge is parked [C3], and the
    thread later ends and closes every handle on its own."""
    from tinyh5.app import shutdown_app

    rig = make_rig()
    io = rig.io
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    node = rig.expand(fid, "/wide")
    rig.page_all(node)
    finished: list[Outcome] = []

    def slow_job(label: str) -> None:
        io.submit(
            Priority.VISIBLE,
            ("r8", 0),
            functools.partial(_slow_listing, file_id=fid, seconds=3.0),
            finished.append,
            label=label,
        )
        rig.qtbot.waitUntil(
            lambda: (busy := io.busy()) is not None and busy.label == label, timeout=WAIT_MS
        )

    view = rig.view
    with rig.measure("R8 browsing during a long call") as m:
        slow_job("slow listing 1 (R8)")
        browse_steps = Ticker(
            20, 150, lambda i: wheel(view, 1 if i % 2 else -1) if i % 10 else view.select_flat(i)
        )
        browse_steps.start()
        browse_steps.wait(rig.qtbot)
        rig.qtbot.waitUntil(lambda: len(finished) == 1, timeout=WAIT_MS)
        m.notes["first long call"] = "finished" if finished[0].ok else finished[0].error
    rig.check(m)
    assert finished[0].ok, finished[0].error
    assert finished[0].value == WIDE_LINKS

    exits: list[int] = []
    flushed: list[bool] = []
    monkeypatch.setattr(os, "_exit", exits.append)
    monkeypatch.setattr("logging.shutdown", lambda *_a, **_k: flushed.append(True))
    slow_job("slow listing 2 (R8)")
    rig.clean_shutdown = False
    t0 = time.perf_counter()
    clean = shutdown_app(rig.window, rig.services, rig.settings, timeout=1.0)
    quit_s = time.perf_counter() - t0
    assert clean is False
    assert exits == [0]
    assert flushed == [True]
    assert 0.9 <= quit_s <= limit(3.0, 6.0), f"shutdown took {quit_s:.2f} s"
    bridge = io._bridge
    assert bridge is not None
    assert any(b is bridge for b in io_service_module._ORPHANED_BRIDGES)
    thread = io._thread
    assert thread is not None
    rig.qtbot.waitUntil(lambda: not thread.is_alive(), timeout=WAIT_MS)
    assert len(finished) == 1, "a result was delivered after close"
    assert rig.budget.used(HDF5_CACHES) == 0, "the I/O thread did not close its handles"


R8_DRIVER = '''
"""R8 subprocess variant: run TinyH5 on a file and quit while an 8 s HDF5 call runs."""
import functools
import sys
import time

CHECKS = 21  # child_entries calls cancelled() once, then every 1,000 of the 20,004 links


def slow_listing(ctx, token, *, file_id, seconds):
    from tinyh5.core.nodeinfo import child_entries

    def slow():
        time.sleep(seconds / CHECKS)
        return False

    handle = ctx.handle(file_id)
    return len(child_entries(handle, "/wide", 0, 20_004, cancelled=slow).names)


def main():
    from tinyh5 import app
    from tinyh5.services.requests import Priority

    build = app.build_services

    def build_with_slow_job(*args, **kwargs):
        services = build(*args, **kwargs)

        def opened(ev):
            services.io.submit(
                Priority.VISIBLE,
                ("r8", 0),
                functools.partial(slow_listing, file_id=ev.file_id, seconds=8.0),
                lambda _outcome: None,
                label="slow listing (R8)",
            )
            print("R8: slow call submitted", flush=True)

        services.browse.fileOpened.connect(opened)
        return services

    app.build_services = build_with_slow_job
    return app.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
'''


def test_r8_subprocess_quit_during_a_long_call(fixtures: FixtureStore, tmp_path: Path) -> None:
    """The real app quits (``TINYH5_TEST_QUIT_AFTER_MS``: 300 ms after the file opened and the
    worker answered) while an HDF5 call runs on its I/O thread: it exits with code 0 through
    ``os._exit`` within 20 s, without a traceback. The call lasts 8 s (the in-process variant's
    3 s) so a slow worker start cannot let it end before the quit; ``os._exit`` does not wait
    for it."""
    driver = tmp_path / "r8_driver.py"
    driver.write_text(R8_DRIVER, encoding="utf-8")
    env = dict(os.environ)
    env.update(
        {
            "QT_QPA_PLATFORM": "offscreen",
            "TINYH5_APP_DIR": str(tmp_path / "app"),
            "TINYH5_TEST_QUIT_AFTER_MS": "300",
            "PYTHONFAULTHANDLER": "1",
        }
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(driver), str(ci_file(fixtures, "wide_group.h5"))],
        capture_output=True,
        text=True,
        timeout=20,
        env=env,
        cwd=tmp_path,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    output = f"exit {proc.returncode} after {elapsed:.1f} s\n{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, output
    assert "R8: slow call submitted" in proc.stdout, output
    assert "did not stop within" in proc.stderr, output  # the os._exit path was taken
    assert "Traceback" not in proc.stderr, output


# =============================================================================================
# R9 type-ahead [C6]
# =============================================================================================
NO_MATCH_LETTERS: Final = "qzxjvwkybf"


def test_r9_type_ahead(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """``/wide`` fully loaded (20,004 rows): 10 letters without a match at 50 ms intervals;
    the selection stays, and no page or badge request is made while typing."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "wide_group.h5"))
    node = rig.expand(fid, "/wide")
    rig.scroll_all(node)
    first = join("/wide", node.names[0])
    rig.select(fid, first)
    rig.wait_visible_badges()
    browse = rig.browse
    calls: list[str] = []
    for name in ("request_page", "request_badges"):
        original = getattr(browse, name)

        def spy(*args: Any, _name: str = name, _orig: Any = original, **kwargs: Any) -> Any:
            calls.append(_name)
            return _orig(*args, **kwargs)

        setattr(browse, name, spy)
    view = rig.view
    view.setFocus()
    keystroke_ms: list[float] = []

    def press(i: int) -> None:
        t0 = time.perf_counter()
        QTest.keyClicks(view, NO_MATCH_LETTERS[i])  # delivered and handled synchronously
        keystroke_ms.append((time.perf_counter() - t0) * 1000)

    with rig.measure("R9 type-ahead") as m:
        ticker = Ticker(50, len(NO_MATCH_LETTERS), press)
        ticker.start()
        ticker.wait(rig.qtbot)
        m.notes["requests while typing"] = len(calls)
        m.notes["keystrokes"] = ", ".join(f"{ms:.1f}" for ms in keystroke_ms) + " ms"
    rig.check(m)
    assert calls == []
    # 8.4: a type-ahead keystroke costs at most 16 ms (Qt's own search: 64-71 ms here [C6])
    assert max(keystroke_ms) <= ui_limit(16), keystroke_ms
    ref = view.current_ref()
    assert ref is not None
    assert ref.path == first


# =============================================================================================
# R10 many chunks [C1]
# =============================================================================================
def test_r10_many_chunks(make_rig: Callable[..., Rig], many_chunks_file: ChunksFile) -> None:
    """A 400,000-chunk dataset beside 50 small ones: expand, paint every row, select the big
    dataset (inspector and summary). Its size comes from the worker (``WOp.STORAGE_SIZE``),
    and the I/O thread's badge and inspect jobs of that group each stay under 15 ms. Since M3
    the selection also opens the dataset's grid on the Data tab (M3 8.2): its 1-element chunks
    give tiles of 256 rows (3.4), so the open job and a later tile job (a jump to row 200,000)
    stay under 15 ms too. The first tile job also lists the written chunks once, one
    ``chunk_iter`` walk stopped after ``MAX_INDEXED_CHUNKS`` (M3 4.1.3 #3: its Python callback
    yields the GIL [RD9]); it is recorded, not limited, and the watchdog covers it."""
    rig = make_rig()
    ops = rig.spy_worker()
    sizes: list[StorageSize] = []
    rig.browse.storageSizeReady.connect(sizes.append)
    fid = rig.open(many_chunks_file.path)
    big = "/grp/big"
    with rig.measure("R10 many chunks") as m:
        node = rig.expand(fid, "/grp")
        rig.page_all(node)
        view = rig.view
        view.scrollToTop()
        rig.wait_visible_badges()
        view.scrollToBottom()
        rig.wait_visible_badges()
        model = rig.model
        unbadged = [
            name
            for name in node.names
            if model.index(rig.flat(fid, join("/grp", name)), 1).data(BADGE_ROLE) is None
        ]
        assert unbadged == []
        rig.select(fid, big)
        rig.qtbot.waitUntil(
            lambda: any(s.path == big and s.view == ("inspector", 0) for s in sizes),
            timeout=WAIT_MS,
        )
        panel = rig.window.grid_panel()
        grid = panel.controller
        rig.qtbot.waitUntil(
            lambda: (
                panel.current() == (fid, big)
                and grid.phase == "ready"
                and viewport_filled(grid, panel.grid)
                and not grid.in_flight
            ),
            timeout=WAIT_MS,
        )
        geometry = grid.geometry
        assert geometry is not None
        assert geometry.tile_rows == 256  # TILE_MAX_CHUNKS of 1-element chunks
        grid.goto(GotoTarget(200_000, None))
        rig.qtbot.waitUntil(
            lambda: viewport_filled(grid, panel.grid) and not grid.in_flight, timeout=WAIT_MS
        )
    rig.check(m)
    assert any(op == WOp.STORAGE_SIZE for op, _g, _n in ops)
    assert {s.nbytes for s in sizes if s.path == big} == {many_chunks_file.big_storage}
    jobs = [
        t
        for t in rig.io.trace()
        if t.label.startswith("badges /grp")
        or t.label in (f"inspect {big}", f"attrs {big}", f"grid open {big}", f"grid tiles {big}")
    ]
    assert any(t.label.startswith("badges /grp") for t in jobs)
    assert any(t.label == f"inspect {big}" for t in jobs)
    tile_jobs = sorted(
        (t for t in jobs if t.label == f"grid tiles {big}"), key=lambda t: t.t_start_ns
    )
    assert len(tile_jobs) >= 2  # the first viewport, then the jump
    first = (tile_jobs[0].t_end_ns - tile_jobs[0].t_start_ns) / 1e6
    rig.watch.record("r10_first_tiles_ms", round(first, 2))  # with the written-chunk listing
    slow: dict[str, float] = {}  # the longest job of each label (a label can repeat)
    for t in jobs:
        if t is not tile_jobs[0]:
            slow[t.label] = max(slow.get(t.label, 0.0), (t.t_end_ns - t.t_start_ns) / 1e6)
    for label in (f"grid open {big}", f"grid tiles {big}"):
        rig.watch.record(f"r10_{label.split()[1]}_max_ms", round(slow[label], 2))
    over = {label: ms for label, ms in slow.items() if ms >= ui_limit(15)}
    assert not over, over
    assert rig.internal_errors() == []


# =============================================================================================
# R11 large attribute [C2]
# =============================================================================================
def test_r11_large_attribute(make_rig: Callable[..., Rig], vlen_file: Path) -> None:
    """Show more on a 1,000,000-element variable-length string attribute: read in the worker
    (``WOp.READ_ATTR``); the popup shows the text clipped at 1,000,000 characters and gives
    its reservation back when it closes."""
    rig = make_rig()
    ops = rig.spy_worker()
    values: list[AttrValue] = []
    rig.browse.attrValueReady.connect(values.append)
    fid = rig.open(vlen_file)
    inspector = rig.window.inspector()
    before = rig.budget.used(DECODED_STRINGS)
    with rig.measure("R11 large attribute") as m:
        rig.select(fid, "/g")
        model = inspector.attributes_model
        i = model.find("vlen_1m")
        assert i is not None
        row = model.row(i)
        assert row.vlen
        assert row.truncated
        inspector.attributes_view.showMoreRequested.emit("vlen_1m")
        popup = inspector.popup
        rig.qtbot.waitUntil(lambda: popup.value() is not None, timeout=WAIT_MS)
        value = popup.value()
        assert value is not None
        m.notes["text"] = f"{len(value.text):,} characters, clipped {value.clipped}"
        popup.close()
        rig.qtbot.waitUntil(
            lambda: rig.budget.used(DECODED_STRINGS) <= before + 1 * MiB, timeout=WAIT_MS
        )
    rig.check(m)
    assert any(op == WOp.READ_ATTR and name == "vlen_1m" for op, _g, name in ops)
    assert value.clipped
    assert len(value.text) <= ATTR_TEXT_MAX + 1  # the clip mark "…"
    assert values
    assert values[-1].name == "vlen_1m"
    assert rig.internal_errors() == []


# =============================================================================================
# R12 huge variable-length attribute on selection (contract 3.3)
# =============================================================================================
HUGE_VLEN_BYTES: Final = 40 * MiB

MAKE_HUGE_VLEN = """
import sys
import h5py

path, n = sys.argv[1], int(sys.argv[2])
with h5py.File(path, "w", libver="latest") as f:  # dense attribute storage: > 64 KiB
    g = f.create_group("g")
    g.attrs["huge"] = "v" * n
    g.attrs["units"] = "m/s"
"""


@pytest.fixture(scope="session")
def huge_vlen_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``/g`` with a 40 MiB scalar variable-length string ``huge`` and a short str ``units``."""
    path = tmp_path_factory.mktemp("r12") / "huge_vlen.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_HUGE_VLEN, str(path), str(HUGE_VLEN_BYTES)],
        check=True,
        timeout=240,
    )
    return path


def test_r12_huge_vlen_attribute_on_selection(
    make_rig: Callable[..., Rig], huge_vlen_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selecting an object with a 40 MiB variable-length string attribute: the I/O thread's
    listing reads no variable-length value (H5Aread holds the GIL for the whole read; the
    review measured 44-88 ms per selection and 330 MB of RSS outside the budget for 60 MiB),
    and the short str attribute's preview comes from the worker (``WOp.ATTR_PREVIEWS``)."""
    from tinyh5.core import nodeinfo

    vlen_reads: list[str] = []
    real = nodeinfo._read_attr_value

    def spy(aid: Any, dtype_info: Any, shape: tuple[int, ...]) -> Any:
        if dtype_info.has_vlen:
            vlen_reads.append(threading.current_thread().name)
        return real(aid, dtype_info, shape)

    monkeypatch.setattr(nodeinfo, "_read_attr_value", spy)  # this process only: not the worker
    rig = make_rig()
    ops = rig.spy_worker()
    previews: list[Any] = []
    rig.browse.attrPreviewsReady.connect(previews.append)
    fid = rig.open(huge_vlen_file)
    inspector = rig.window.inspector()
    model = inspector.attributes_model

    def units_preview() -> str:
        i = model.find("units")
        return model.row(i).preview if i is not None else ""

    # The 50 ms bar is this selection's, tighter than the other scenarios' 100 ms: freeze the
    # objects earlier tests left in this pytest process, as app.main freezes its start-up
    # objects (freeze_gc), so a full collection over them (33-48 ms here) does not set the
    # largest gap.
    gc.collect()
    gc.freeze()
    try:
        with rig.measure("R12 huge vlen attribute") as m:
            rig.select(fid, "/g")
            rig.qtbot.waitUntil(lambda: units_preview() == "m/s", timeout=WAIT_MS)
            i = model.find("huge")
            assert i is not None
            huge = model.row(i)
            m.notes["huge"] = (
                f"truncated {huge.truncated}, vlen {huge.vlen}, preview {huge.preview!r}"
            )
    finally:
        gc.unfreeze()
    rig.check(m, max_gap_ms=limit(50, 250))
    assert vlen_reads == []
    assert "attrs /g" in rig.io_labels()
    assert (huge.truncated, huge.vlen, huge.preview) == (True, True, "")
    assert any(op == WOp.ATTR_PREVIEWS and group == "/g" for op, group, _n in ops)
    assert previews
    assert previews[-1].path == "/g"
    assert rig.internal_errors() == []


# =============================================================================================
# R13 a huge link name (review conc-5)
# =============================================================================================
LONG_NAME: Final = "n" + "a" * 100_000


@pytest.fixture(scope="session")
def long_name_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``/g`` with one child group named ``"n" + "a" * 100_000``."""
    import h5py

    path = tmp_path_factory.mktemp("r13") / "long_name.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("g").create_group(LONG_NAME)
    return path


def test_r13_huge_link_name(make_rig: Callable[..., Rig], long_name_file: Path) -> None:
    """A 100,001-character link name: the tree row, the breadcrumb, the window title, the
    summary and the inspector each lay out a bounded part of it (the review measured stalls of
    344-359 ms per paint of such a row and 87 ms per breadcrumb update)."""
    rig = make_rig()
    fid = rig.open(long_name_file)
    path = join("/g", LONG_NAME)
    with rig.measure("R13 huge link name") as m:
        rig.expand(fid, "/g")
        rig.select(fid, path)
        rig.view.viewport().repaint()
        rig.select(fid, "/g")
        rig.select(fid, path)
        m.notes["title"] = f"{len(rig.window.windowTitle()):,} characters"
    rig.check(m, max_gap_ms=limit(100, 250))
    assert len(rig.window.windowTitle()) < 1_000
    assert rig.internal_errors() == []


# =============================================================================================
# the data grid (M3 8.4): helpers of G1-G7, test_scenarios.py and the robustness walk
# =============================================================================================
#: PaintTrace parts that are paints (the controller also records "open" and "tiles").
GRID_PAINT_PARTS: Final = frozenset({"cells", "index", "labels", "header", "corner"})
#: 8.4/8.5 targets: strict local values, ``ui_limit`` gives 5x outside strict mode.
FILLED_AFTER_STOP_MS: Final = 150.0
JUMP_FILLED_MS: Final = 300.0
FRAME_P95_MS: Final = 16.7
FRAME_MAX_MS: Final = 33.0
COPY_SET_MS: Final = 2_000.0
#: Wheel and thumb storms: one event per millisecond (as fast as the loop takes them) for 2 s.
G_STORM_MS: Final = 2_000

type Pred = Callable[[], bool]
type WaitFn = Callable[[Callable[[], bool], int], None]


def viewport_filled(controller: Any, grid: Any) -> bool:
    """``GridController.filled`` for a viewport that has its size: ``filled`` is also true
    while the cells have no size yet (nothing is needed then), until the layout gives them one
    and the first viewport is asked for."""
    c = controller
    if not c.filled:
        return False
    if c.phase != "ready" or grid.isHidden() or c.rows.count == 0 or c.layout.visual_count == 0:
        return True  # a designed state, a value card, no rows or no columns: nothing to read
    return c.rows.view_px > 0 and c.cols.view_px > 0 and bool(c.needed)


#: Paint entries this close together belong to one backing-store flush (the parts paint one
#: after the other in the same event-loop pass: cells, header, index, labels, corner).
FLUSH_GAP_NS: Final = 1_000_000


def painted_after(controller: Any, since_ns: int) -> int | None:
    """End (``perf_counter_ns``) of the first grid paint flush that started at or after
    ``since_ns``: its first part's paint and the parts painted right after it."""
    end: int | None = None
    for part, start, ms in controller.paint_trace.entries():
        if part not in GRID_PAINT_PARTS or start < since_ns:
            continue
        if end is not None and start > end + FLUSH_GAP_NS:
            break
        end = max(end or 0, start + round(ms * 1e6))
    return end


class FillClock(QObject):
    """From an action (a jump, the last scroll event, a move of the thumb) to the end of the
    first grid paint after the viewport is filled, or to the designed state (``"empty"`` or
    ``"error"``): "cells filled" of 8.4/8.5. ``filled`` is checked when tiles arrive (this slot
    runs after the controller's own, which stores them), when the phase changes, and every
    millisecond while the clock runs. Start it right after the action, with the time taken
    just before it."""

    def __init__(self, controller: Any, grid: Any, grid_service: Any, parent: QObject) -> None:
        super().__init__(parent)
        self._c = controller
        self._grid = grid
        self._signals = (grid_service.tilesReady, controller.phaseChanged)
        self.t0_ns = 0
        self.filled_ns: int | None = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(1)
        self._timer.timeout.connect(self._check)
        for signal in self._signals:
            signal.connect(self._check)

    def start(self, t0_ns: int | None = None) -> None:
        self.t0_ns = time.perf_counter_ns() if t0_ns is None else t0_ns
        self.filled_ns = None
        self._timer.start()
        self._check()

    def _check(self, *_args: object) -> None:
        if self.t0_ns and self.filled_ns is None and viewport_filled(self._c, self._grid):
            self.filled_ns = time.perf_counter_ns()
            self._timer.stop()

    def painted_ns(self) -> int | None:
        if self.filled_ns is None:
            return None
        if self._c.phase in ("empty", "error"):  # a designed state: the grid paints nothing
            return self.filled_ns
        return painted_after(self._c, self.filled_ns)

    def ready(self) -> bool:
        return self.painted_ns() is not None

    @property
    def ms(self) -> float:
        end = self.painted_ns()
        assert end is not None, "the viewport was not filled and painted"
        return (end - self.t0_ns) / 1e6

    def close(self) -> None:
        self._timer.stop()
        for signal in self._signals:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(self._check)


class Script(QObject):
    """Runs a generator of wait predicates from a 1 ms ``PreciseTimer``: each tick moves the
    script on once the predicate it waits for is true (no ``processEvents``, and no 10 ms poll
    between a step and the next, as ``qtbot.waitUntil`` has)."""

    def __init__(
        self, steps: Iterator[Pred], parent: QObject, *, step_timeout_s: float = WAIT_MS / 1000
    ) -> None:
        super().__init__(parent)
        self._steps = steps
        self._waiting: Pred = lambda: True
        self._timeout_s = step_timeout_s
        self._deadline = math.inf
        self.done = False
        self.failure: BaseException | None = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(1)
        self.timer.timeout.connect(self._tick)

    def run(self, wait: WaitFn, timeout_ms: int) -> None:
        self._deadline = time.perf_counter() + self._timeout_s
        self.timer.start()
        try:
            wait(lambda: self.done or self.failure is not None, timeout_ms)
        finally:
            self.timer.stop()
        if self.failure is not None:
            raise self.failure

    def _tick(self) -> None:
        if self.done or self.failure is not None:
            self.timer.stop()
            return
        try:
            if self._waiting():
                self._waiting = next(self._steps)
                self._deadline = time.perf_counter() + self._timeout_s
            elif time.perf_counter() > self._deadline:
                raise TimeoutError(f"a step waited more than {self._timeout_s:.0f} s")
        except StopIteration:
            self.done = True
            self.timer.stop()
        except BaseException as exc:  # reported by the test, never into Qt
            self.failure = exc
            self.timer.stop()


@dataclass(frozen=True)
class TileStat:
    """What a test needs of one delivered tile (no array is kept)."""

    at_ns: int
    gen: int
    final: bool
    key: Any  #: TileKey
    cache_hits: int
    fill_blocks: int
    plan_blocks: int


class TileLog(QObject):
    """Every tile and tile failure ``GridService`` delivers, as plain statistics."""

    def __init__(self, grid_service: Any, parent: QObject) -> None:
        super().__init__(parent)
        self.tiles: list[TileStat] = []
        self.failures: list[tuple[str, str]] = []  #: (dataset path, ErrorInfo kind)
        self._signal = grid_service.tilesReady
        self._signal.connect(self._on_tiles)

    def _on_tiles(self, delivery: Any) -> None:
        now = time.perf_counter_ns()
        for tile in delivery.tiles:
            self.tiles.append(
                TileStat(
                    now,
                    delivery.gen,
                    delivery.final,
                    tile.key,
                    tile.cache_hits,
                    tile.fill_blocks,
                    tile.plan_blocks,
                )
            )
        self.failures.extend((delivery.path, f.error.kind) for f in delivery.failed)

    def close(self) -> None:
        with contextlib.suppress(RuntimeError, TypeError):
            self._signal.disconnect(self._on_tiles)


@dataclass
class GridDriver:
    """The main window's Data tab, driven from a test (``Rig.grid()``) or from G7's DPR-2
    child; ``wait(pred, timeout_ms)`` waits on the event loop."""

    window: MainWindow
    services: AppServices
    wait: WaitFn

    @property
    def panel(self) -> Any:
        return self.window.grid_panel()

    @property
    def controller(self) -> Any:
        return self.panel.controller

    @property
    def grid(self) -> Any:
        return self.panel.grid

    def shown(self, fid: int, path: str) -> Pred:
        """The Data tab shows ``path``'s grid opened (``"ready"``, ``"empty"`` or ``"error"``)."""
        window, panel = self.window, self.panel
        c = panel.controller
        return lambda: (
            window.center().page() == "data"
            and panel.current() == (fid, path)
            and c.phase not in ("idle", "opening")
        )

    def show(self, fid: int, path: str, *, settle: bool = True) -> None:
        """Select dataset ``path`` (Data tab) and wait until it is shown and, with ``settle``,
        filled with no read in flight."""
        self.window.navigation().go(fid, path)
        self.wait(self.shown(fid, path), WAIT_MS)
        if settle:
            self.settle()

    def filled(self) -> bool:
        """The viewport is filled (or the designed state shown): :func:`viewport_filled`."""
        return viewport_filled(self.controller, self.grid)

    def settle(self) -> None:
        """Wait until the viewport is filled and no read is in flight."""
        c = self.controller
        self.wait(lambda: self.filled() and not c.in_flight, WAIT_MS)

    def wheel(
        self,
        *,
        angle: tuple[int, int] = (0, 0),
        pixel: tuple[int, int] = (0, 0),
        mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> None:
        """One wheel event on the cells (angle: 120 per notch; positive scrolls up/left)."""
        vp = self.grid.cells.viewport()
        at = QPointF(vp.width() / 2, vp.height() / 2)
        event = QWheelEvent(
            at,
            QPointF(vp.mapToGlobal(at.toPoint())),
            QPoint(*pixel),
            QPoint(*angle),
            Qt.MouseButton.NoButton,
            mods,
            Qt.ScrollPhase.ScrollUpdate if pixel != (0, 0) else Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(vp, event)

    def key(self, key: Qt.Key, mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier) -> None:
        """A key on the cells (the grid's key map, 6.2)."""
        QTest.keyClick(self.grid.cells, key, mods)

    def clock(self) -> FillClock:
        return FillClock(self.controller, self.grid, self.services.grid, self.window)

    def tile_log(self) -> TileLog:
        return TileLog(self.services.grid, self.window)

    def clear_caches(self, fid: int) -> None:
        """``GridService.clear_caches``: the file's BlockCache entries and pooled chunk caches
        are dropped; returns when the I/O thread has run it."""
        label = f"grid clear caches of file {fid}"
        io = self.services.io
        since = time.perf_counter_ns()
        self.services.grid.clear_caches(fid)
        self.wait(
            lambda: any(t.label == label and t.t_start_ns >= since for t in io.trace()), WAIT_MS
        )

    def cold(self, fid: int) -> None:
        """Make the next read of the viewport uncached: wait for the reads in flight, then drop
        the file's caches and the view's tiles and texts (G2, 8.4 cold jumps)."""
        self.settle()
        self.clear_caches(fid)
        self.controller.drop_tiles()

    def script(self, steps: Iterator[Pred], timeout_ms: int = WAIT_MS * 4) -> None:
        """Run ``steps`` (see :class:`Script`) to the end."""
        runner = Script(steps, self.window)
        try:
            runner.run(self.wait, timeout_ms)
        finally:
            runner.deleteLater()


def dispose(obj: QObject) -> None:
    """Delete a parentless helper ``QObject`` now, on the UI thread. Left to the cyclic GC (its
    timer's connection keeps it in a cycle) it could be destroyed on the I/O thread, against
    rule [C3] (the wave-3b deadlock)."""
    if shiboken6.isValid(obj):
        shiboken6.delete(obj)


def _note_ms(values: Sequence[float]) -> str:
    if not values:
        return "none"
    ordered = sorted(values)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return (
        f"n {len(values)}, median {ordered[len(ordered) // 2]:.1f} ms, p95 {p95:.1f} ms, max "
        f"{ordered[-1]:.1f} ms"
    )


# =============================================================================================
# G1 wheel storm (M3 8.4)
# =============================================================================================
#: (dataset, first row of the storm): near the end of /grid_1e10x1e6; /sparse from the top;
#: /bigchunk_128m (heavy at 512 MiB: its 128 MiB chunk bypasses the chunk cache) from the end of
#: the first 4,096-row read box, so the storm crosses into a box that was never read.
G1_CASES: Final = (
    ("/grid_1e10x1e6", -5_000),
    ("/sparse", 0),
    ("/bigchunk_128m", 4_096 - 300),
)


@pytest.mark.parametrize(("path", "first_row"), G1_CASES, ids=[p for p, _r in G1_CASES])
def test_g1_wheel_storm(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, path: str, first_row: int
) -> None:
    """A wheel event every millisecond for 2 s on the grid (three notches down for every one
    up); the viewport is filled and painted within 150 ms of the last event (``/bigchunk_128m``:
    the 40 ms quiet wait plus one box decode, 93.4-93.8 ms in the probe [RD14])."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    g = rig.grid()
    g.show(fid, path)
    c = g.controller
    start = first_row if first_row >= 0 else c.rows.count + first_row
    g.grid.scroll_to_row(start, where="top", select=False)
    g.settle()
    clock = g.clock()
    deadline = [math.inf]

    def storm(i: int) -> None:
        t = time.perf_counter_ns()
        g.wheel(angle=(0, 120 if i % 4 == 3 else -120))
        if time.perf_counter() >= deadline[0]:
            ticker.count = i + 1  # the storm ends with this event
            clock.start(t)

    ticker = Ticker(1, 10 * G_STORM_MS, storm)
    try:
        with rig.measure(f"G1 wheel storm {path}") as m:
            top_before = c.rows.first_item
            deadline[0] = time.perf_counter() + G_STORM_MS / 1000
            ticker.start()
            ticker.wait(rig.qtbot)
            rig.wait(clock.ready)
            fill_ms = clock.ms
            events = ticker.i
            m.notes["wheel events"] = events
            m.notes["rows moved"] = f"{c.rows.first_item - top_before:,} (from row {top_before:,})"
            m.notes["filled after the last event"] = f"{fill_ms:.1f} ms"
            m.notes["heavy"] = c.geometry.heavy
    finally:
        clock.close()
        dispose(ticker)
    rig.check(m)
    rig.watch.record(f"g1_{path.strip('/')}_filled_ms", round(fill_ms, 2))
    assert events >= 500, "the storm sent too few events to mean anything"
    assert c.rows.first_item != top_before, "the storm did not move the viewport"
    # 8.4: /bigchunk_128m is the heavy case at 512 MiB (its chunk bypasses the chunk cache)
    assert c.geometry.heavy == (path == "/bigchunk_128m"), m.notes
    assert fill_ms <= ui_limit(FILLED_AFTER_STOP_MS), m.notes
    assert rig.internal_errors() == []


# =============================================================================================
# G2 thumb storm (M3 8.4)
# =============================================================================================
#: (file, dataset, part of the thumb's travel whose rows are stored data): ``/bigchunk_128m``
#: (8,192 x 8,192 in 4,096 x 4,096 chunks) has one written chunk, (0, 0); the last move lands
#: in the first 40 % of the travel (rows below 3,277), so its read decodes data, not fill.
G2_CASES: Final = (
    ("big_table.h5", "/table", 1.0),
    ("huge_sparse.h5", "/bigchunk_128m", 0.4),
)


@pytest.mark.parametrize(
    ("file_name", "path", "written"), G2_CASES, ids=[p for _f, p, _w in G2_CASES]
)
def test_g2_thumb_storm(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, file_name: str, path: str, written: float
) -> None:
    """The vertical thumb dragged to random positions for 2 s (one move per millisecond); after
    the second-to-last move the reads in flight finish, then ``GridService.clear_caches`` (the
    BlockCache entries and the chunk caches of the file) and ``GridController.drop_tiles`` (the
    view's tiles and texts) make the last move's read uncached [TS7]: the viewport is filled
    and painted within 150 ms of the last move, and the first tile it read had
    ``cache_hits == 0`` and ``fill_blocks == 0``."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, file_name))
    g = rig.grid()
    g.show(fid, path)
    c, bar = g.controller, g.grid.vbar
    rng = random.Random(2)
    x = bar.width() // 2
    thumb = bar.thumb_rect()
    grab = thumb.height() / 2  # the press below grabs the thumb in its middle
    travel = thumb_travel(bar.groove_px(), c.rows)
    assert travel > 100, travel

    def at(pos: int) -> QPoint:
        return QPoint(x, round(pos + grab))

    clock = g.clock()
    log = g.tile_log()
    deadline = [math.inf]
    last_pos = [0]

    def storm(i: int) -> None:
        last_pos[0] = rng.randint(0, travel)
        QTest.mouseMove(bar, at(last_pos[0]))
        if time.perf_counter() >= deadline[0]:
            ticker.count = i + 1

    ticker = Ticker(1, 10 * G_STORM_MS, storm)
    saved = QCursor.pos()
    QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(0))
    try:
        assert bar.pressed
        with rig.measure(f"G2 thumb storm {path}") as m:
            deadline[0] = time.perf_counter() + G_STORM_MS / 1000
            ticker.start()
            ticker.wait(rig.qtbot)
            g.cold(fid)  # after the second-to-last move
            final_pos = last_pos[0]
            while final_pos == last_pos[0]:  # the last move must move the thumb
                final_pos = rng.randint(0, int(travel * written))
            since = len(log.tiles)
            t0 = time.perf_counter_ns()
            QTest.mouseMove(bar, at(final_pos))
            clock.start(t0)
            rig.wait(clock.ready)
            fill_ms = clock.ms
            final = [t for t in log.tiles[since:] if t.key.source == 0]
            moves = ticker.i + 1
            m.notes["thumb moves"] = moves
            m.notes["filled after the last move"] = f"{fill_ms:.1f} ms"
            m.notes["last read"] = ", ".join(
                f"tile {t.key.tr},{t.key.tc}: hits {t.cache_hits}, fill {t.fill_blocks}/"
                f"{t.plan_blocks}"
                for t in final
            )
            m.notes["heavy"] = c.geometry.heavy
    finally:
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QCursor.setPos(saved)
        clock.close()
        log.close()
        dispose(ticker)
    rig.check(m)
    rig.watch.record(f"g2_{path.strip('/')}_filled_ms", round(fill_ms, 2))
    assert moves >= 500, "the storm moved the thumb too few times to mean anything"
    assert c.geometry.heavy == (path == "/bigchunk_128m"), m.notes  # 8.4's heavy case
    assert final, "the last move read nothing"
    assert (final[0].cache_hits, final[0].fill_blocks) == (0, 0), m.notes
    assert final[0].plan_blocks >= 1, m.notes
    assert fill_ms <= ui_limit(FILLED_AFTER_STOP_MS), m.notes
    assert rig.internal_errors() == []


# =============================================================================================
# G3 500 jumps and the ends (M3 8.4)
# =============================================================================================
G3_DATASETS: Final = (
    ("huge_sparse.h5", "/sparse"),
    ("huge_contig.h5", "/contig_2d_400g"),
    ("huge_contig.h5", "/contig_200g"),
    ("big_table.h5", "/table"),
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("huge_sparse.h5", "/bigchunk_128m"),
)
G3_JUMPS: Final = 500


def test_g3_jumps_and_ends(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """500 seeded jumps to a random row **and** column (Go to Row's ``GridController.goto``),
    shared out over G3's six datasets, then Ctrl/⌘+End (the last row and the last column) on
    each: every jump is filled and painted (or shows the designed state) within 300 ms."""
    rig = make_rig()
    names = sorted({f for f, _p in G3_DATASETS})
    files = {name: ci_file(fixtures, name) for name in names}
    fids = rig.open_paths(list(files.values()))
    g = rig.grid()
    c = g.controller
    clock = g.clock()
    rng = random.Random(3)
    jumps: dict[str, list[float]] = {}
    ends: dict[str, float] = {}
    states: dict[str, str] = {}

    def script() -> Iterator[Pred]:
        per, extra = divmod(G3_JUMPS, len(G3_DATASETS))
        for k, (name, path) in enumerate(G3_DATASETS):
            fid = fids[files[name]]
            g.window.navigation().go(fid, path)
            yield g.shown(fid, path)
            yield g.filled
            states[path] = c.phase
            mine = jumps.setdefault(path, [])
            for _ in range(per + (1 if k < extra else 0)):
                if c.phase != "ready":  # the designed state is the jump's outcome
                    mine.append(0.0)
                    continue
                row, col = rng.randrange(c.rows.count), rng.randrange(c.layout.count)
                t0 = time.perf_counter_ns()
                c.goto(GotoTarget(row, col))
                clock.start(t0)
                yield clock.ready
                mine.append(clock.ms)
            if c.phase == "ready":
                t0 = time.perf_counter_ns()
                g.key(Qt.Key.Key_End, Qt.KeyboardModifier.ControlModifier)
                clock.start(t0)
                yield clock.ready
                ends[path] = clock.ms
                last = (c.rows.count - 1, c.layout.visual_count - 1)
                assert c.selection.current == last, (path, c.selection.current, last)

    with rig.measure("G3 500 jumps + ends") as m:
        g.script(script(), timeout_ms=600_000)
        for path, values in jumps.items():
            m.notes[f"jumps {path}"] = _note_ms(values)
        m.notes["ends"] = ", ".join(f"{p} {ms:.1f} ms" for p, ms in ends.items())
        m.notes["states"] = states
    clock.close()
    rig.check(m)
    assert sum(len(v) for v in jumps.values()) == G3_JUMPS
    worst = max(max(v) for v in jumps.values())
    rig.watch.record("g3_worst_jump_ms", round(worst, 2))
    assert worst <= ui_limit(JUMP_FILLED_MS), m.notes
    assert set(ends) == {p for _f, p in G3_DATASETS if states[p] == "ready"}, m.notes
    assert max(ends.values()) <= ui_limit(JUMP_FILLED_MS), m.notes
    assert rig.internal_errors() == []


# =============================================================================================
# G4 N-D play (M3 8.4)
# =============================================================================================
@pytest.mark.parametrize("path", ["/shapes/six_d", "/netcdf/temperature"])
def test_g4_nd_play(make_rig: Callable[..., Rig], fixtures: FixtureStore, path: str) -> None:
    """Play through every slider of the dataset, one after the other (the slice bar's single
    flight: a step once the previous slice was shown and 100 ms passed). No slice read is
    wasted: every data request was for a slice the grid then showed, no slice was read twice,
    every request ran once on the I/O thread and was delivered."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "zoo.h5"))
    g = rig.grid()
    g.show(fid, path)
    panel, c = g.panel, g.controller
    bar = panel.slicebar
    assert bar is not None, "an N-D dataset shows a slice bar"
    assert bar.rows, "the slice bar has sliders"
    service = rig.services.grid
    #: (gen, slice index, data tiles) of every tile request of the dataset
    requests: list[tuple[int, tuple[int, ...], frozenset[Any]]] = []
    real_request = service.request_tiles

    def spy(request: Any, **kwargs: Any) -> None:
        if request.path == path:
            data = frozenset(k for k in request.keys if k.source == 0)
            requests.append((request.gen, tuple(request.spec.index), data))
        real_request(request, **kwargs)

    service.request_tiles = spy  # type: ignore[method-assign]
    finals: set[int] = set()
    deliveries: list[tuple[int, bool, int, int]] = []

    def on_tiles(d: Any) -> None:
        if d.path == path:
            deliveries.append((d.gen, d.final, len(d.tiles), len(d.failed)))
            if d.final:
                finals.add(d.gen)

    service.tilesReady.connect(on_tiles)
    shown: list[tuple[int, ...]] = [tuple(c.spec.index)]  # the first slice, shown already
    c.sliceShown.connect(lambda: shown.append(tuple(c.spec.index)))
    label = f"grid tiles {path}"
    played: dict[int, int] = {}

    def played_to_the_end(dim: int, last: int) -> Pred:
        def done() -> bool:
            return (
                not bar.playing
                and not bar.throttle.busy()
                and c.spec.index[dim] == last
                and g.filled()
                and not c.in_flight
            )

        return done

    def script() -> Iterator[Pred]:
        for dim, row in list(bar.rows.items()):
            row.play.setChecked(True)
            yield played_to_the_end(dim, row.extent - 1)
            played[dim] = row.extent - 1

    since = time.perf_counter_ns()
    with rig.measure(f"G4 N-D play {path}") as m:
        g.script(script(), timeout_ms=120_000)
        jobs = [t for t in rig.io.trace() if t.label == label and t.t_start_ns >= since]
        m.notes["played"] = {f"dim {d}": f"0-{last}" for d, last in played.items()}
        m.notes["slices shown"] = len(set(shown))
        m.notes["tile requests"] = len(requests)
        m.notes["tile jobs"] = len(jobs)
    rig.check(m)
    indices = {index for _gen, index, data in requests if data}
    tiles = [(index, key) for _gen, index, data in requests for key in data]
    assert len(set(shown)) >= 1 + sum(played.values()), m.notes  # every step was shown
    assert indices <= set(shown), "a slice was read and never shown"
    assert len(indices) >= sum(played.values()), m.notes  # each step read its slice
    assert len(tiles) == len(set(tiles)), "a tile of a slice was read twice"
    assert len(jobs) == len(requests), m.notes  # each request ran once
    assert {gen for gen, _i, _d in requests} <= finals, (requests, deliveries)
    assert rig.internal_errors() == []


# =============================================================================================
# G5 wide compound (M3 8.4)
# =============================================================================================
WIDE_COMPOUND: Final = "/dtypes/compound_wide"


def test_g5_wide_compound(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scroll horizontally across all 2,340 fields of ``compound_wide`` a page at a time,
    each page filled before the next: every read of the dataset names at most 64 top-level
    fields (aligned groups of ``FIELD_GROUP``, 3.4) and the last field is reached."""
    from tinyh5.core import slicer as slicer_module

    reads: list[int | None] = []
    real_read = slicer_module.Slicer.read

    def spy(self: Any, handle: Any, request: Any) -> Any:
        if request.path == WIDE_COMPOUND:
            reads.append(None if request.fields is None else len(request.fields))
        return real_read(self, handle, request)

    monkeypatch.setattr(slicer_module.Slicer, "read", spy)
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "zoo.h5"))
    g = rig.grid()
    g.show(fid, WIDE_COMPOUND)
    c = g.controller
    geometry = c.geometry
    assert geometry.kind == "record"
    assert geometry.group_fields is not None
    assert c.layout.count == 2_340
    page = g.grid.cells.viewport().width()
    pages: list[float] = []

    def script() -> Iterator[Pred]:
        clock = g.clock()
        try:
            while c.cols.offset < c.cols.max_offset:
                t0 = time.perf_counter_ns()
                g.wheel(pixel=(-page, 0))
                clock.start(t0)
                yield clock.ready
                pages.append(clock.ms)
        finally:
            clock.close()

    with rig.measure("G5 wide compound") as m:
        g.script(script(), timeout_ms=300_000)
        g.settle()
        m.notes["pages"] = _note_ms(pages)
        m.notes["reads"] = f"{len(reads)} reads, fields per read {sorted(set(reads), key=str)}"
    rig.check(m)
    visible = {logical for _v, logical, _x, _w in c.layout.visible(c.cols.offset, c.cols.view_px)}
    assert c.layout.logical(c.layout.visual_count - 1) in visible
    assert len(pages) > 10, "the scroll took too few pages to cross 2,340 fields"
    assert reads, "no read of the dataset"
    assert all(n is not None and n <= 64 for n in reads), sorted(set(reads), key=str)
    assert max(len(fields) for fields in geometry.group_fields) <= 64
    assert rig.internal_errors() == []


# =============================================================================================
# G6 copy (M3 8.4)
# =============================================================================================
def test_g6_copy(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """Copy 10,000 rows × 10 columns of ``/sparse`` (100,000 cells): the TSV is built on the
    I/O thread (a "grid copy" job) and is on the clipboard within 2 s; then a selection of
    100,001 cells shows the late banner and reads nothing."""
    from tinyh5.ui.grid.panel import COPY_LIMIT_TEXT

    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    g = rig.grid()
    g.show(fid, "/sparse")
    c, panel = g.controller, g.panel
    clipboard = QGuiApplication.clipboard()
    clipboard.clear()
    finished: list[object] = []
    c.copyFinished.connect(finished.append)
    copy_jobs = "grid copy 100,000 cells of /sparse"
    with rig.measure("G6 copy 100,000 cells") as m:
        c.selection.click(0, 0)
        c.selection.shift_click(9_999, 9)
        assert c.selection.copy_cells() == 100_000
        t0 = time.perf_counter()
        panel.copy(headers=False)
        rig.wait(lambda: bool(finished))
        copy_ms = (time.perf_counter() - t0) * 1000
        text = clipboard.text()
        m.notes["copied"] = f"{copy_ms:.0f} ms to the clipboard, {len(text):,} characters"
        jobs_before = sum(1 for label in rig.io_labels() if label.startswith("grid copy"))
        c.selection.click(0, 0)
        c.selection.shift_click(100_000, 0)
        assert c.selection.copy_cells() == 100_001
        panel.copy(headers=False)
        banner = panel.late_banner("copy")
        m.notes["100,001 cells"] = banner.message() if banner is not None else "no banner"
    rig.check(m)
    rig.watch.record("g6_copy_ms", round(copy_ms, 1))
    assert copy_jobs in rig.io_labels()  # built off the UI thread
    lines = text.split("\n")
    assert len(lines) == 10_000, lines[:3]
    assert all(line.count("\t") == 9 for line in lines), lines[:3]
    assert copy_ms <= ui_limit(COPY_SET_MS), m.notes
    assert banner is not None
    assert banner.isVisible()
    assert banner.message() == COPY_LIMIT_TEXT.format(n=100_001)
    jobs_after = sum(1 for label in rig.io_labels() if label.startswith("grid copy"))
    assert jobs_after == jobs_before, "the refused copy read something"
    assert rig.internal_errors() == []


# =============================================================================================
# G7 frame pacing (M3 8.4, 8.5): DPR 1 here, DPR 2 in a fresh child (QT_SCALE_FACTOR=2)
# =============================================================================================
G7_DATASETS: Final = (
    ("big_table.h5", "/table"),
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("zoo.h5", "/dtypes/compound_wide"),
)
#: The product's default window size (the grid is its centre).
G7_WINDOW: Final = (1200, 800)
#: A 60 Hz timer scrolls this many rows per frame for this long, per dataset.
G7_FRAME_MS: Final = 16
G7_ROWS_PER_FRAME: Final = 3
G7_SECONDS: Final = 5.0
#: The child's driver: ``python -c`` keeps multiprocessing's spawn from re-importing a main
#: module in the worker (this test module imports Qt, the worker must not).
G7_DRIVER: Final = (
    "import sys\n"
    "from tests.ui.test_responsiveness import g7_child_main\n"
    "raise SystemExit(g7_child_main(sys.argv[1:]))\n"
)


class FramePacer(QObject):
    """A 60 Hz ``PreciseTimer`` that scrolls the grid ``G7_ROWS_PER_FRAME`` rows per frame
    (pixel deltas: exactly 3 rows, through the wheel path and its blit), turning at either end,
    for ``seconds``; it keeps every paint entry of the grid's ``PaintTrace`` (a 512-entry ring)
    and the time of every frame. Frame k's latency is from its scroll event to the end of the
    last grid paint that started before frame k + 1; a frame with no paint, or one slower than
    16.7 ms, is a dropped frame."""

    def __init__(self, driver: GridDriver, seconds: float = G7_SECONDS) -> None:
        super().__init__(driver.window)
        self._g = driver
        self._seconds = seconds
        self.frames: list[int] = []
        self.paints: dict[tuple[str, int], float] = {}
        self._direction = -1  # down first
        self._end = 0.0
        self.done = False
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(G7_FRAME_MS)
        self._timer.timeout.connect(self._frame)

    def start(self) -> None:
        self._end = time.perf_counter() + self._seconds
        self._timer.start()

    def finished(self) -> bool:
        return self.done

    def _collect(self) -> None:
        for part, start, ms in self._g.controller.paint_trace.entries():
            if part in GRID_PAINT_PARTS:
                self.paints[(part, start)] = ms

    def _frame(self) -> None:
        self._collect()
        if time.perf_counter() >= self._end:
            self._timer.stop()
            self.done = True
            return
        rows = self._g.controller.rows
        if self._direction < 0 and rows.offset >= rows.max_offset:
            self._direction = 1
        elif self._direction > 0 and rows.offset == 0:
            self._direction = -1
        self.frames.append(time.perf_counter_ns())
        step = G7_ROWS_PER_FRAME * rows.item_px
        self._g.wheel(pixel=(0, self._direction * step))

    def latencies(self) -> list[float | None]:
        """Per frame: ms to the end of its last paint, or None when it painted nothing."""
        self._collect()
        paints = sorted((start, start + round(ms * 1e6)) for (_p, start), ms in self.paints.items())
        out: list[float | None] = []
        for k, t in enumerate(self.frames):
            nxt = self.frames[k + 1] if k + 1 < len(self.frames) else math.inf
            ends = [end for start, end in paints if t <= start < nxt]
            out.append((max(ends) - t) / 1e6 if ends else None)
        return out


def frame_stats(latencies: Sequence[float | None]) -> dict[str, float]:
    painted = sorted(v for v in latencies if v is not None)
    if not painted:
        return {"frames": float(len(latencies)), "painted": 0.0}
    return {
        "frames": float(len(latencies)),
        "painted": float(len(painted)),
        "dropped": float(sum(1 for v in latencies if v is None or v > FRAME_P95_MS)),
        "p50": round(painted[len(painted) // 2], 2),
        "p95": round(painted[max(0, math.ceil(0.95 * len(painted)) - 1)], 2),
        "max": round(painted[-1], 2),
    }


def frame_pacing(driver: GridDriver) -> dict[str, float]:
    """G7 on the dataset the grid shows: clear its text cache (so first-paint formatting is
    included), run the 60 Hz scroll for 5 s; returns the frame statistics."""
    c = driver.controller
    c.text_cache.clear()
    pacer = FramePacer(driver)
    pacer.start()
    try:
        driver.wait(pacer.finished, WAIT_MS)
    finally:
        pacer.deleteLater()
    stats = frame_stats(pacer.latencies())
    stats["rows_px"] = float(c.rows.view_px)
    stats["cols_px"] = float(c.cols.view_px)
    return stats


def _check_frames(where: str, frames: dict[str, dict[str, float]]) -> None:
    for path, stats in frames.items():
        assert stats.get("painted", 0) >= stats["frames"] * 0.5, (where, path, stats)
        assert stats["p95"] <= ui_limit(FRAME_P95_MS), (where, path, stats)
        assert stats["max"] <= ui_limit(FRAME_MAX_MS), (where, path, stats)


def test_g7_frame_pacing(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """The real pipeline (tile arrivals, ``update(rect)``, first-paint formatting, the a11y
    settle) at 60 frames per second, 3 rows per frame for 5 s on ``/table``,
    ``/grid_1e10x1e6`` and ``compound_wide`` in a 1200 × 800 window: event to painted p95
    ≤ 16.7 ms and max ≤ 33 ms, at DPR 1 in this process and at DPR 2 in a fresh child
    (``QT_SCALE_FACTOR=2``, rule 0.18); both under the 5 ms watchdog."""
    rig = make_rig()
    window = rig.window
    window.resize(*G7_WINDOW)
    rig.wait(lambda: window.splitter().width() == G7_WINDOW[0])
    names = sorted({f for f, _p in G7_DATASETS})
    files = {name: ci_file(fixtures, name) for name in names}
    opened = rig.open_paths(list(files.values()))
    fids = {name: opened[files[name]] for name in names}
    g = rig.grid()
    frames: dict[str, dict[str, float]] = {}
    for name, path in G7_DATASETS:
        g.show(fids[name], path)  # each dataset's own measuring window: pacing only
        with rig.measure(f"G7 frame pacing {path}, DPR 1") as m:
            frames[path] = stats = frame_pacing(g)
            m.notes.update(stats)
        rig.check(m)
        rig.watch.record(f"g7_dpr1_{path.strip('/').replace('/', '_')}", json.dumps(stats))
    _check_frames("DPR 1", frames)
    assert rig.internal_errors() == []

    child = run_g7_child(tmp_path, [str(files[name]) for name in names])
    sys.stdout.write(f"G7 DPR 2 child: {json.dumps(child)}\n")
    for path, stats in child["frames"].items():
        rig.watch.record(f"g7_dpr2_{path.strip('/').replace('/', '_')}", json.dumps(stats))
    assert child["dpr"] == 2.0, child
    assert child["errors"] == [], child["errors"]
    assert child["clean_shutdown"] is True
    _check_frames("DPR 2", child["frames"])
    for path, watchdog in child["watchdog"].items():
        assert watchdog["ticks"] >= MIN_TICKS, (path, watchdog)
        assert watchdog["max_gap_ms"] <= scenario_max_gap_ms(), (path, watchdog)
        assert watchdog["p99_corrected_ms"] <= scenario_p99_ms(), (path, watchdog)


def run_g7_child(tmp_path: Path, files: Sequence[str]) -> dict[str, Any]:
    """G7 at DPR 2 in a fresh interpreter (``QT_SCALE_FACTOR=2`` and an offscreen screen twice
    as large, rule 0.18) on the real window and services; returns its JSON."""
    from tests.ui.test_grid_paint import offscreen_dpr2_env

    out = tmp_path / "g7_dpr2.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            G7_DRIVER,
            "--out",
            str(out),
            "--work",
            str(tmp_path / "g7"),
            *files,
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=offscreen_dpr2_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    output = f"exit {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    assert proc.returncode == 0, output
    assert out.exists(), output
    result: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return result


def _loop_wait(pred: Callable[[], bool], timeout_ms: int) -> None:
    """The child's wait: an event loop (no ``processEvents``) until ``pred()``."""
    if pred():
        return
    from PySide6.QtCore import QEventLoop

    loop = QEventLoop()
    deadline = time.perf_counter() + timeout_ms / 1000
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(1)

    def check() -> None:
        if pred() or time.perf_counter() > deadline:
            loop.quit()

    timer.timeout.connect(check)
    timer.start()
    loop.exec()
    timer.stop()
    if not pred():
        raise TimeoutError(f"waited more than {timeout_ms} ms")


def g7_child_main(argv: Sequence[str]) -> int:
    """G7's DPR-2 child (``G7_DRIVER``): the window on the real services (512 MiB, as the
    rig), 1200 × 800, warmed up; the files of ``G7_DATASETS`` opened; each dataset shown, then
    :func:`frame_pacing` under a 5 ms watchdog; the JSON written to ``--out``."""
    import argparse

    from tinyh5.app import build_services
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(list(argv))
    work = Path(args.work)
    app = QApplication(sys.argv[:1])
    from tinyh5.services.runtime import configure_runtime

    configure_runtime()
    budget = MemoryBudget(BUDGET_MIB * MiB)
    services = build_services(
        budget, AppPaths(work / "config", work / "log", work / "cache"), check_payloads=True
    )
    icons = IconSet()
    theme = ThemeManager(app, icons, preference="light")
    window = MainWindow(
        services, theme, icons, Settings(work / "settings.ini"), fallback_data_font()
    )
    result: dict[str, Any] = {"errors": []}
    try:
        window.restore_layout()
        window.resize(*G7_WINDOW)
        window.show()
        _loop_wait(lambda: window.splitter().width() == G7_WINDOW[0], WAIT_MS)
        _loop_wait(lambda: services.worker.state == "ready", WAIT_MS)
        labels = []
        for font in (ui_font(), fallback_data_font()):
            label = QLabel("TinyH5 warm-up 0123456789 · × →", window)
            label.setFont(font)
            label.show()
            labels.append(label)
        t0 = time.perf_counter()
        _loop_wait(lambda: time.perf_counter() - t0 >= WARMUP_MS / 1000, WAIT_MS)
        for label in labels:
            label.hide()
            label.deleteLater()
        model = window.model()
        window.opener().open_paths(args.files)
        _loop_wait(
            lambda: (
                len(model.files()) == len(args.files)
                and all(model.file_kind(f) == Kind.FILE for f, _n in model.files())
            ),
            WAIT_MS,
        )
        fids = {os.path.basename(services.browse.file_path(f) or ""): f for f, _n in model.files()}
        driver = GridDriver(window, services, _loop_wait)
        result["dpr"] = window.devicePixelRatioF()
        dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS, io=services.io)
        dog.add_ui_trace(window.grid_panel().controller.paint_trace.entries)
        result["frames"], result["watchdog"] = {}, {}
        for name, path in G7_DATASETS:
            driver.show(fids[name], path)
            dog.start()  # the pacing only, padded to MIN_TICKS as each in-process window
            result["frames"][path] = frame_pacing(driver)
            _loop_wait(lambda: dog.report().ticks >= MIN_TICKS, WAIT_MS)
            dog.stop()
            rep = dog.report()
            result["watchdog"][path] = {
                "ticks": rep.ticks,
                "p99_corrected_ms": round(rep.p99_corrected_ms, 2),
                "max_gap_ms": round(rep.max_gap_ms, 2),
                "stalls": [[round(s.duration_ms, 1), list(s.tasks)[:6]] for s in rep.stalls[:20]],
            }
        result["swap_used_mb"] = round(swap_used_mb())
        result["load"] = round(load_average(), 2)
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        window.release()
        window.close()
        result["clean_shutdown"] = bool(services.shutdown(2.0))
        Path(args.out).write_text(json.dumps(result, default=str), encoding="utf-8")
    return 0

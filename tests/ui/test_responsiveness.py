"""Responsiveness scenarios R1-R13 (M2 contract 8.3), G1-G7 (M3 contract 8.4), P1-P6 (M4
contract 8.4), I1, I2, S1, E1 (M5a contract 8.3) and F1-F4 (M5b contract 8.3) on the real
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
the I/O jobs (M3 8.4 [TS5]). A :class:`StallSampler` thread wakes every 10 ms during the window:
each stall line adds how late it woke (late too: the process, or the interpreter, did not run)
and the UI thread's innermost Python frames once the UI had not ticked for 50 ms (on time: what
the UI was doing). A :class:`Heartbeat`, a second process, wakes the same way: its lateness
tells a runner that ran nothing from a UI thread that waited while holding the GIL. It also asks
an ordinary process at each wake-up: answers tens of ms late tell that threads of the tests'
priority competed for the CPU, which a real-time heartbeat does not notice.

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

The plot scenarios (M4 contract 8.4) drive the window's Plot tab (``Rig.plot()``, a
:class:`PlotDriver`: ``show``, the predicates ``ready``, ``refined``, ``exact`` and ``served``,
and a :class:`PaintClock` of the plot's frames) on a rig built with ``make_rig(plot=...)``:
the ``PlotService`` keywords of the scenario (``partial_ms=20``, ``min_cache_s=0``), a
:class:`PlotLog` of what the service delivers and what the controller applies, pyqtgraph
ready, a 1200 × 800 window, 512 MiB:

* **P1 first plot and refinement**: ``/series_1e9`` and ``/sparse`` column 65,686 from the
  Data tab: the coarse preview painted within ``ui_limit(1000)`` ms of the action, the first
  painted curve reported, a scan partial applied before the result, at most 10 progressive
  repaints a second; ``/series_1e9`` complete and its full view exact after the worker's
  refinement.
* **P2 zoom and pan storm**: ``/series_1e9`` scanned with a cache file, left and selected again
  (flow A); a wheel event every 10 ms and a drag with moves 12 ms apart: each input followed
  within ``ui_limit(100)`` ms by the frame of a served view of its range or a later one, the
  storm's last (raw-sized) range drawn exactly within ``ui_limit(100)`` ms, the worker's exact
  refinement of the full range reported.
* **P3 histogram**: big_table ``value`` and ``/sparse`` column 0: the counts sum to the finite
  count, every ``BIN_CHOICES`` entry re-binned without a request.
* **P4 density and scatter**: big_table ``value`` against ``id`` (a density), a 199,999-point
  pair and three series of 66,666 rows (scatters), and a 5 s hover at 100 Hz, here and in a
  fresh DPR-2 child (:func:`plot_child_main`).
* **P5 crosshair and linked cursor**: ``/contig_200g`` and ``/table``: a 5 s hover at 100 Hz,
  then a click whose row (26,843,545,599) reaches ``GridPanel.show_point`` as Python ints
  after the double-click interval.
* **P6 export**: the ``value`` line and a density as PNG, SVG and CSV: written on
  ``tinyh5-export``, the density SVG merged to at most ``SVG_DENSITY_MAX_BINS`` bins.

The Milestone 5a scenarios (M5a contract 8.3) drive the window's Image tab (``Rig.image()``, an
:class:`ImageDriver` with an :class:`ImageLog` of the region requests, answers and the layers
the canvas draws, and a :class:`PaintClock` of the canvas' ``"image"`` frames) on a rig built
with ``make_rig(image=True)`` (pyqtgraph ready before the show, 1200 × 800), and the Column
Statistics pane and Data > Export Data… on the default rig, all at 512 MiB:

* **I1 overview and zoom**: ``/images/large`` (the I/O thread's build), ``/sparse`` (the
  worker's) and ``/grid_1e10x1e6`` (the worker's, stretched): ``PlotRuntime.ready`` before the
  tab is shown; the first overview frame within ``ui_limit(1000)`` ms of the tab shown
  (``/images/large``: ``ui_limit(400)``, 8.4); a wheel notch every 10 ms for 2 s, then a drag,
  each followed by the detail of its final view (at most 24 MiB, the I/O thread's) painted
  within ``ui_limit(250)`` ms of its last event; the stretched overview lit in every quarter of
  the view box; no UI turn maps more than 2^20 pixels (rule 50).
* **I2 stack and contrast**: ``/images/stack`` played through its 16 planes (each painted),
  Cycle Colormap × 8 (each painted within ``ui_limit(16)`` ms), Cycle Contrast × 8 and Fit
  Contrast to Visible Area.
* **S1 statistics walk**: big_table with the pane shown, five runs of 8 arrow keys 100 ms
  apart (one request per settled target, exact), then ``/series_1e9`` (its first values within
  ``ui_limit(300)`` ms of the worker's ``SCAN``).
* **E1 export while browsing**: big_table's whole CSV and NPY with PageDown every 50 ms in the
  grid, then a cancel: task, part file and notice within ``ui_limit(200)`` ms plus one step.

The Milestone 5b scenarios (M5b contract 8.3) drive the Search Results pane, the command
palette, the Settings dialog and the pandas tables of the default rig (512 MiB):

* **F1 search while browsing**: PageDown in the tree every 50 ms while wide_group.h5 is
  searched for "c00" four times (each stops at the 10,000-result cap; a ``/wide`` page is
  requested right after each Return), a whole-file walk is stopped three times with Stop, and
  zoo.h5 is searched twice for "a" with attribute names: first results painted within
  ``ui_limit(300)`` ms of Return, at most 10 appends a second, "Search stopped" and the
  child's ``Cancelled`` within ``ui_limit(200)`` ms of Stop, every tree page asked while a
  search runs answered within ``ui_limit(150)`` ms.
* **F2 palette at 200,000 names**: the session's ``names_file`` (``tests/conftest.py``: two
  old-style groups of 100,000 links and 2,000 names of 1,000 characters, all loaded in the
  tree); ⌘K, then "c0001" typed at once at 80 ms per key (the masks still building), "/g"
  (path mode) and "long": first results within ``ui_limit(50)`` ms of each key, no palette
  turn over ``ui_limit(16)`` ms, each ranking's match count equal to a brute-force count.
* **F3 live budget change**: big_table's grid with PageDown every 50 ms while the Settings
  dialog's Memory field sets 2 GiB, 256 MiB and 1 GiB: ``set_total`` within ``ui_limit(50)``
  ms on the UI thread, the gauge shows each total within 1.2 s and the worker's PING
  ``budget_total`` equals the worker share within 1 s.
* **F4 pandas tables**: pandas_store.h5 ``/fixed``, ``/table``, ``/variants/tz_fixed`` and
  ``/variants/blocks_table``: first tiles within ``ui_limit(300)`` ms of the selection,
  PageDown ×40 every 50 ms, Go to Row 50 %, then Plot of ``value`` (``b`` on ``tz_fixed``,
  the values-block element ``b2`` on ``blocks_table``) against the index: its first frame
  within ``ui_limit(1000)`` ms; no ``ScanSpec`` names a table target (rule 65).

This module also holds the harness the other system tests use (``Rig``, ``make_rig``,
``CI_FILES``, ``core_opens``, ``GridDriver``, ``FillClock``): ``tests/ui/test_scenarios.py``
(8.4 targets, L1, M3's cold jumps) and ``tests/ui/test_robustness_gui.py`` (8.5, M3 8.7, M4
8.7).
"""

from __future__ import annotations

import bisect
import contextlib
import csv
import ctypes
import dataclasses
import functools
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import psutil
import pytest
import shiboken6
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QCursor, QGuiApplication, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel
from pytestqt.exceptions import TimeoutError as QtTimeoutError
from pytestqt.qtbot import QtBot

from tests import timing
from tests.conftest import FixtureStore, NamesFile
from tests.fakes.browse import SGroup, SWide
from tests.timing import (
    Heartbeat,
    StallSampler,
    TimingMiss,
    answered,
    beaten,
    cpu_slowdown,
    limit,
    sampled,
    scenario_max_gap_ms,
    scenario_p99_ms,
    strict,
    ui_limit,
    waited,
    waited_in,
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
from tinyh5.services.page_cost import PAGE_SIZE, PageRouter
from tinyh5.services.paths import AppPaths
from tinyh5.services.requests import CancelToken, Outcome, Priority
from tinyh5.services.search_types import SEARCH_MAX_RESULTS, SEARCH_RESULT_MAX_BYTES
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
from tinyh5.ui.watchdog import TEST_INTERVAL_MS, EventLoopWatchdog, Stall, WatchdogReport

pytestmark = [pytest.mark.gui, pytest.mark.measured]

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
    #: The :class:`StallSampler`'s wake-ups (``perf_counter_ns``, ms late) and UI stacks
    #: (``perf_counter_ns``, the UI's last tick, the innermost frames).
    wakes: list[tuple[int, float]] = field(default_factory=list)
    stacks: list[tuple[int, int, str]] = field(default_factory=list)
    #: The UI thread's CPU time (ns) at each wake-up that could read it (``perf_counter_ns``).
    cpu: list[tuple[int, int]] = field(default_factory=list)
    #: The :class:`Heartbeat` process's wake-ups; ``None`` in a window without one.
    beats: list[tuple[int, float]] | None = None
    #: How long its ordinary process took to answer each question (``perf_counter_ns``, ms).
    answers: list[tuple[int, float]] = field(default_factory=list)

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
        beat = "" if m.beats is None else beaten(m.beats, stall) + answered(m.answers, stall)
        lines.append(
            f"  stall {stall.duration_ms:.1f} ms at +{at:.3f} s: {tasks}{beat}{sampled(m, stall)}"
        )
    if len(r.stalls) > 40:
        lines.append(f"  ... and {len(r.stalls) - 40} more stalls")
    return "\n".join(lines)


class Watch:
    """A 5 ms watchdog with the scenario window rules (warm-up done by the caller). Its stalls
    name what held the interpreter (``diagnostics``: garbage-collector passes, the I/O
    thread's share) and the UI thread's deliveries of I/O results
    (``IoService.delivery_trace``), so a failure in CI says where the time went."""

    def __init__(
        self,
        qtbot: QtBot,
        io: Any,
        record: Callable[[str, object], None],
    ) -> None:
        self.qtbot = qtbot
        self.dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS, io=io, diagnostics=True)
        self.sampler = StallSampler(self.dog)
        deliveries = getattr(io, "delivery_trace", None)
        if callable(deliveries):
            self.dog.add_ui_trace(deliveries)
        self.record = record

    @contextlib.contextmanager
    def measure(self, name: str, *, min_s: float = MIN_SCENARIO_S) -> Iterator[Measurement]:
        """Measure the ``with`` block, padded to ``min_s`` seconds and ``MIN_TICKS`` ticks,
        with a :class:`Heartbeat` process beating beside it.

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
        beat = Heartbeat()
        beat.start()
        dog = self.dog
        dog.start()
        self.sampler.start()
        m.t0_ns = time.perf_counter_ns()
        try:
            yield m
            rest = min_s - (time.perf_counter_ns() - m.t0_ns) / 1e9
            if rest > 0:
                self.qtbot.wait(math.ceil(rest * 1000))  # the measuring window itself
            self.qtbot.waitUntil(lambda: dog.report().ticks >= MIN_TICKS, timeout=WAIT_MS)
        finally:
            self.sampler.stop()
            dog.stop()
            beat.stop()
            gc.unfreeze()
        m.beats = beat.wakes
        m.answers = beat.answers
        m.wakes = self.sampler.wakes
        m.stacks = self.sampler.stacks
        m.cpu = self.sampler.cpu
        m.duration_s = (time.perf_counter_ns() - m.t0_ns) / 1e9
        m.report = dog.report()
        m.swap_mb = swap_used_mb()
        m.load_after = load_average()

    def check(
        self, m: Measurement, *, max_gap_ms: float | None = None, p99_ms: float | None = None
    ) -> None:
        """Print and record the report, then assert the 8.3 criteria. A missed limit is a
        :class:`TimingMiss` with the ordinary process's wait for the CPU during the longest
        stall."""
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
        if r.max_gap_ms > gap_limit or r.p99_corrected_ms > p99_limit:
            longest = max(r.stalls, key=lambda stall: stall.duration_ms, default=None)
            raise TimingMiss(text, None if longest is None else waited_in(m.answers, longest))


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
    #: The plot scenarios' recorder (``make_rig(plot=...)``), connected to the plot service
    #: before the window's panel, so its slots run before the controller's.
    plot_log: PlotLog | None = None
    #: The image scenarios' recorder (``make_rig(image=True)``), connected after the window's
    #: image panel, so its ``layersChanged`` slot sees what the canvas draws.
    image_log: ImageLog | None = None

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

    def wait(
        self,
        pred: Callable[[], bool],
        timeout: int = WAIT_MS,
        *,
        explain: Callable[[], str] | None = None,
    ) -> None:
        """Wait until ``pred()``; a timeout's message ends with ``explain()``, if given."""
        try:
            self.qtbot.waitUntil(pred, timeout=timeout)
        except QtTimeoutError as exc:
            if explain is None:
                raise
            raise QtTimeoutError(f"{exc}; {explain()}") from None

    def grid(self) -> GridDriver:
        """The Data tab's driver (M3 scenarios)."""
        return GridDriver(self.window, self.services, self.wait)

    def plot(self) -> PlotDriver:
        """The Plot tab's driver (M4 scenarios; ``make_rig(plot=...)``)."""
        assert self.plot_log is not None, "make_rig(plot=...) builds the plot scenarios' rig"
        return PlotDriver(self.window, self.services, self.wait, self.plot_log)

    def image(self) -> ImageDriver:
        """The Image tab's driver (M5a scenarios; ``make_rig(image=True)``)."""
        assert self.image_log is not None, "make_rig(image=True) builds the image scenarios' rig"
        return ImageDriver(self.window, self.services, self.wait, self.image_log)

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
        plot = self.services.plot  # PlotFailed (open, scan, view, points, value, export, ...)
        plot.failed.connect(from_event)
        # M5a: ImageFailed (open, overview, region, pixel), DataExportFailed, failed statistics
        self.services.image.failed.connect(from_event)
        self.services.export.failed.connect(from_event)

        def from_stats(update: Any) -> None:
            self.errors.extend(
                c.error for c in update.columns if isinstance(getattr(c, "error", None), ErrorInfo)
            )

        self.services.stats.updated.connect(from_stats)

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
        if self.plot_log is not None:
            self.plot_log.close()
            dispose(self.plot_log)
            self.plot_log = None
        if self.image_log is not None:
            self.image_log.close()
            dispose(self.image_log)
            self.image_log = None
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
    """``make_rig(*, io_context=None, router=None, budget_mib=512, plot=None, image=False,
    plot_ready=False)``:
    a shown window on the real services (worker ready), warmed up, with error collection on.

    ``plot`` (the M4 scenarios): the ``PlotService`` keywords for tests (``partial_ms``,
    ``min_cache_s``, ...); the service ``build_services`` made is replaced by one built with
    them (its disk cache is the default context's, under the test's ``app_paths``), a
    :class:`PlotLog` is connected before the window exists, pyqtgraph is made ready before the
    show (``PlotRuntime.ensure_ready``) and the window is 1200 × 800 (``PLOT_WINDOW``).

    ``image`` (the M5a image scenarios): an :class:`ImageLog` connected after the window's
    image panel, pyqtgraph ready before the show (I1: ``PlotRuntime.ready`` before the tab is
    shown) and the window 1200 × 800, as for ``plot``.

    ``plot_ready`` (the M5b table scenario F4): pyqtgraph ready before the show and the window
    1200 × 800 and active, without a recorder."""
    from tinyh5.app import build_services
    from tinyh5.services.plot_service import PlotService

    made: list[Rig] = []

    def make(
        *,
        io_context: Callable[[MemoryBudget, Any], IoContext] | None = None,
        router: Any = None,
        budget_mib: int = BUDGET_MIB,
        plot: Mapping[str, float] | None = None,
        image: bool = False,
        plot_ready: bool = False,
    ) -> Rig:
        budget = MemoryBudget(budget_mib * MiB)
        services = build_services(
            budget,
            app_paths,
            start_worker=True,
            check_payloads=True,
            io_context=io_context,
            router=router,
            settings=settings,
        )
        log: PlotLog | None = None
        if plot is not None:
            options: dict[str, Any] = {key: float(value) for key, value in plot.items()}
            built = services.plot
            services.plot = PlotService(
                services.io,
                services.worker,
                services.browse,
                services.tasks,
                budget,
                settings,
                **options,
            )
            built.shutdown()
            shiboken6.delete(built)
            log = PlotLog(services)
        window = MainWindow(
            services, icons_theme.theme, icons_theme.icons, settings, fallback_data_font()
        )
        rig = Rig(qtbot, window, services, settings, Watch(qtbot, services.io, record_property))
        rig.plot_log = log
        # stalls list the grid's and the plot's paints too (M3 8.4 [TS5], M4 8.4 "UI plot …");
        # the window's own watchdog has them
        rig.watch.dog.add_ui_trace(window.grid_panel().controller.paint_trace.entries)
        rig.watch.dog.add_ui_trace(window.plot_panel().paint_trace.entries)
        rig.watch.dog.add_ui_trace(window.image_panel().paint_trace.entries)
        made.append(rig)
        rig.collect_errors()
        window.restore_layout()
        if log is not None:
            log.attach(window.plot_panel().controller)
            window.plot_runtime().ensure_ready()  # pyqtgraph on this thread now
        if image:
            rig.image_log = ImageLog(services, window.image_panel())
        if image or plot_ready:
            window.plot_runtime().ensure_ready()  # pyqtgraph ready before any tab is shown
        window.resize(*WINDOW_SIZE)
        window.show()
        qtbot.waitExposed(window)
        if plot is not None or image or plot_ready:  # after the show: a larger window is clamped
            window.resize(*PLOT_WINDOW)
            qtbot.waitUntil(lambda: window.splitter().width() == PLOT_WINDOW[0], timeout=WAIT_MS)
            window.activateWindow()
            qtbot.waitUntil(window.isActiveWindow, timeout=WAIT_MS)
        qtbot.waitUntil(lambda: services.worker.state == "ready", timeout=WAIT_MS)
        if plot is not None:  # an open before the readiness PING is flow E (M4_WAVE_3b 5)
            qtbot.waitUntil(
                lambda: services.plot.worker_available() and bool(services.worker.pid),
                timeout=WAIT_MS,
            )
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
    with rig.measure("R5 cached burst") as m, pacer_note(io, m):
        t0 = time.perf_counter()
        ticker.start()
        ticker.wait(rig.qtbot)
        rig.qtbot.waitUntil(lambda: len(done) == BURST_JOBS, timeout=WAIT_MS)
        m.notes["jobs"] = f"{len(done):,} in {(time.perf_counter() - t0) * 1000:.0f} ms"
    rig.check(m)
    assert all(done)


@contextlib.contextmanager
def pacer_note(io: Any, m: Measurement) -> Iterator[None]:
    """Note what the I/O thread's GIL pacer gave away during the block (``tinyh5.core.gilpace``:
    pauses after every 20 ms of work, repeated while the UI thread held the GIL on waking)."""
    pacer = io.pacer
    polls, pauses, paused_ns = pacer.polls, pacer.pauses, pacer.paused_ns
    yield
    m.notes["I/O pauses"] = (
        f"{pacer.polls - polls:,} ({pacer.pauses - pauses:,} sleeps, "
        f"{(pacer.paused_ns - paused_ns) / 1e6:.1f} ms)"
    )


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
    """Go to the 1,024-level leaf of ``/deep`` (expanding every level) and back. CI's macOS
    runner stalled once here in runs 27 and 29 (296.0 and 366.3 ms) with the UI thread in a tree
    paint, 25-39 ms of its CPU and the sampler late by most of the stall: the heartbeat says
    whether the runner stood still or only this process did."""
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


def test_the_thread_cpu_clock_reads_its_thread_from_another() -> None:
    """The stall sampler's reader of the UI thread's CPU time (:func:`timing.thread_cpu_clock`),
    called from another thread, agrees with the thread's own ``time.thread_time_ns`` while it
    computes for 100 ms and while it sleeps for 100 ms (within two of Windows' 15.6 ms
    ticks)."""
    read = timing.thread_cpu_clock()
    seen: list[int | None] = []

    def from_another() -> None:
        thread = threading.Thread(target=lambda: seen.append(read()))
        thread.start()
        thread.join()

    for busy in (True, False):
        seen.clear()
        from_another()
        own = time.thread_time_ns()
        if busy:
            while time.thread_time_ns() - own < 100_000_000:
                pass
        else:
            time.sleep(0.1)
        own = time.thread_time_ns() - own
        from_another()
        first, last = seen
        assert first is not None
        assert last is not None
        assert abs((last - first) - own) <= 32_000_000, (busy, last - first, own)


def test_the_partition_note_names_the_cpu_and_three_timings() -> None:
    """The report header's NumPy line (CI run 22: the image levels' np.partition stalled on
    one Linux runner only), so a run's log tells which CPU and SIMD path it ran on."""
    note = timing.partition_note(samples=4_096)
    ms = r"\d+\.\d\d ms"
    assert re.fullmatch(
        rf"CPU .+; NumPy \S+ SIMD .+; np\.partition of 4,096 float32: equal {ms}, "
        rf"99\.9 % equal {ms}, random {ms}",
        note,
    ), note


#: A real-time thread that waits 10 ms at a time while the main thread is busy for 150 ms with
#: the GIL released; prints the QoS, whether the thread became real-time and its lateness.
_CLAMPED_WAITER: Final = """
import hashlib, json, threading, time
from tests import timing
stop, wakes, status = threading.Event(), [], []
def wait() -> None:
    status.append(timing.realtime_thread(10, 1, 5))
    due = time.perf_counter_ns() + 10_000_000
    while not stop.wait(max(0, due - time.perf_counter_ns()) / 1e9):
        now = time.perf_counter_ns()
        wakes.append((now, (now - due) / 1e6))
        due = time.perf_counter_ns() + 10_000_000
thread = threading.Thread(target=wait)
thread.start()
time.sleep(0.05)
start, data, digest = time.perf_counter_ns(), bytes(1 << 20), hashlib.sha256()
while time.perf_counter_ns() < start + 150_000_000:
    digest.update(data)
end = time.perf_counter_ns()
stop.set()
thread.join()
late = [ms for t, ms in wakes if start <= t <= end]
print(json.dumps({"qos": timing.qos_note(), "realtime": status[0], "late": late}))
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="QoS clamps are macOS's")
def test_a_real_time_thread_wakes_on_time_in_a_clamped_process() -> None:
    """``timing.realtime_thread``, as the stall sampler uses it: in a process clamped to
    ``utility`` QoS (``taskpolicy -c utility``, as CI's macOS runner runs its jobs) a real-time
    thread that waits 10 ms at a time wakes on time while another thread is busy. Not
    real-time, such a thread came 23.9-40.1 ms late on the development machine, and the stall
    sampler's latest wake-up in its self-test 80.8-85.6 ms on CI's runner."""
    result = subprocess.run(
        ["/usr/sbin/taskpolicy", "-c", "utility", sys.executable, "-c", _CLAMPED_WAITER],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
        check=False,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["qos"] == "utility (clamped)", out
    assert out["realtime"] is True, out
    assert len(out["late"]) >= 10, out  # one wake-up per 10 ms of the 150 ms hold, give or take
    assert max(out["late"]) < 20.0, out


class _Local:
    """A local of :func:`_hold_ui`: the sampler must not keep it alive once the hold returns."""


#: What :func:`_hold_ui` hashes per call (hashlib releases the GIL for it).
_HOLD_BYTES: Final = bytes(1 << 20)


def _hold_ui(ms: float, locals_: list[weakref.ref[_Local]]) -> None:
    """Keep the UI thread from its event loop with the GIL released and a core busy, as a long
    C++ call does: 1 MiB hashes until ``ms`` have passed. Not a sleep: on CI's macOS runner (a
    virtual machine) an idle process woke late, and a 150 ms sleep stalled 267.6 ms (run 11)."""
    local = _Local()
    locals_.append(weakref.ref(local))
    end = time.perf_counter_ns() + int(ms * 1e6)
    digest = hashlib.sha256()
    while time.perf_counter_ns() < end:
        digest.update(_HOLD_BYTES)


def test_the_stall_sampler_names_what_the_ui_thread_ran(qtbot: QtBot) -> None:
    """A stall line quotes the :class:`StallSampler`: on time while only the UI thread was
    held, and the UI thread's innermost frames once it had not ticked for
    :data:`timing.SAMPLE_STACK_MS`; the frames it read keep nothing alive after their functions
    return (:func:`timing._ui_stack`). As in a measuring window (:meth:`Watch.measure`), the heap is
    collected and frozen first and the collector's passes are traced. On CI's macOS runner,
    which clamps its jobs to ``utility`` QoS, a wake-up came 80.8-85.6 ms late here (runs 9, 10,
    13 and 14) until the sampler's thread was made real-time there, which this test checks;
    the failure line names the QoS."""
    dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS, diagnostics=True)
    sampler = StallSampler(dog)
    m = Measurement("sampler")
    held: list[weakref.ref[_Local]] = []
    gc.collect()
    gc.freeze()
    dog.start()
    sampler.start()
    m.t0_ns = time.perf_counter_ns()
    try:
        qtbot.wait(50)
        _hold_ui(150, held)
        qtbot.wait(50)
        kept = [ref() for ref in held]  # the sampler still runs: it must hold no frame now
    finally:
        sampler.stop()
        dog.stop()
        gc.unfreeze()
    m.wakes, m.stacks, m.report = sampler.wakes, sampler.stacks, dog.report()
    m.cpu = sampler.cpu
    stall = next((st for st in m.r.stalls if st.duration_ms >= 150), None)
    assert stall is not None, m.r.stalls
    line = f"stall {stall.duration_ms:.1f} ms: {', '.join(stall.tasks)}{sampled(m, stall)}"
    assert re.search(r"UI at \+\d+ ms: \S+ _hold_ui < \S+ test_the_stall_sampler_", line), line
    # the hold kept a core busy: the line says how much CPU the UI thread had over the stall
    assert re.search(r"; UI thread CPU \d+ ms of \d+;", line), line
    assert kept == [None], line
    start = stall.at_ns - int(stall.duration_ms * 1e6)
    late = [ms for t, ms in m.wakes if start <= t <= stall.at_ns]
    assert late, m.wakes
    note = f"{line}; QoS {timing.qos_note()}; real-time sampler {sampler.realtime}"
    assert sampler.realtime or platform.system() != "Darwin", note
    assert max(late) < 75.0, note  # the sampler ran while the UI thread was held


def test_a_stall_sampler_without_stacks_reads_none(qtbot: QtBot) -> None:
    """``StallSampler(dog, stacks=False)``, as the memory session's child runs it (CI run 27):
    through a 150 ms hold of the UI thread it still wakes and reads the UI thread's CPU time,
    and it reads no stack, so the stall line ends with the CPU time."""
    dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS)
    sampler = StallSampler(dog, stacks=False)
    m = Measurement("sampler without stacks")
    held: list[weakref.ref[_Local]] = []
    dog.start()
    sampler.start()
    try:
        qtbot.wait(50)
        _hold_ui(150, held)
        qtbot.wait(50)
    finally:
        sampler.stop()
        dog.stop()
    m.wakes, m.stacks, m.cpu, m.report = sampler.wakes, sampler.stacks, sampler.cpu, dog.report()
    stall = next((st for st in m.r.stalls if st.duration_ms >= 150), None)
    assert stall is not None, m.r.stalls
    line = sampled(m, stall)
    assert sampler.stacks == [], sampler.stacks
    assert sampler.read_stacks is False
    assert re.fullmatch(r"; sampler late max [\d.]+ ms; UI thread CPU \d+ ms of \d+", line), line


def _sleep_holding_the_gil(ms: int) -> None:
    """Sleep in C with the GIL held, as a call that waits for the system while it holds it."""
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(ms)
    else:
        ctypes.PyDLL(None).usleep(ms * 1000)


def test_the_heartbeat_tells_a_held_gil_from_a_paused_runner(qtbot: QtBot) -> None:
    """The UI thread sleeps 200 ms with the GIL held: the sampler comes late by most of it and
    the UI thread used no CPU, as if the runner had paused the process (R7, CI runs 27 and 29),
    while the :class:`Heartbeat` process beats on time and its ordinary process answers."""
    dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS)
    sampler = StallSampler(dog, stacks=False)
    beat = Heartbeat()
    m = Measurement("heartbeat")
    beat.start()
    dog.start()
    sampler.start()
    m.t0_ns = time.perf_counter_ns()
    try:
        qtbot.wait(50)
        _sleep_holding_the_gil(200)
        qtbot.wait(50)
    finally:
        sampler.stop()
        dog.stop()
        beat.stop()
    m.wakes, m.cpu, m.report = sampler.wakes, sampler.cpu, dog.report()
    m.beats, m.answers = beat.wakes, beat.answers
    text = f"{describe(m, 250, 100)}; QoS {timing.qos_note()}; real-time {beat.realtime}"
    stall = next((st for st in m.r.stalls if st.duration_ms >= 200), None)
    assert stall is not None, text
    line = beaten(m.beats, stall) + answered(m.answers, stall) + sampled(m, stall)
    found = re.fullmatch(
        r"; heartbeat process late max ([\d.]+) ms; ordinary process late max ([\d.]+) ms"
        r"; sampler late max ([\d.]+) ms; UI thread CPU (\d+) ms of \d+",
        line,
    )
    assert found is not None, text
    assert line in text
    beat_late, ordinary_late, sampler_late, cpu = (float(x) for x in found.groups())
    assert sampler_late >= 150.0, text
    assert cpu < 100, text
    assert beat_late < 75.0, text  # the sampler's own limit while only the UI thread is held
    assert ordinary_late < 150.0, text  # well under the stall: it did not wait with the UI


def test_the_heartbeat_tells_an_ordinary_process_that_got_no_cpu() -> None:
    """The ordinary process stopped for 200 ms stands for one that gets no CPU: its answers come
    late, while the heartbeat goes on beating and does not wait for them."""
    beat = Heartbeat()
    beat.start()
    try:
        time.sleep(0.05)
        ordinary = psutil.Process(beat.ordinary_pid)
        ordinary.suspend()
        time.sleep(0.2)
        end = time.perf_counter_ns()
        ordinary.resume()
        time.sleep(0.05)
    finally:
        beat.stop()
    stall = Stall(at_ns=end, duration_ms=200.0, tasks=())
    line = beaten(beat.wakes, stall) + answered(beat.answers, stall)
    found = re.fullmatch(
        r"; heartbeat process late max ([\d.]+) ms; ordinary process late max ([\d.]+) ms", line
    )
    assert found is not None, line
    beat_late, ordinary_late = (float(x) for x in found.groups())
    assert ordinary_late >= 150.0, line
    assert beat_late < 75.0, line
    assert len(beat.answers) == len(beat.wakes)  # every question was answered in the end


def test_a_stall_the_heartbeat_slept_through_says_so() -> None:
    """A heartbeat late by the stall, or without a wake-up in it, stood still as well; one after
    the stall does not count."""
    stall = Stall(at_ns=1_000_000_000, duration_ms=300.0, tasks=())
    before, inside, after = 690_000_000, 1_001_000_000, 1_020_000_000
    assert beaten([(before, 400.0), (inside, 291.0), (after, 500.0)], stall) == (
        "; heartbeat process late max 291.0 ms"
    )
    assert beaten([(before, 0.1), (after, 0.1)], stall) == "; heartbeat process: no wake-up"


def test_an_answer_counts_while_its_question_was_open_in_the_stall() -> None:
    """Asked before the stall and answered in it, or asked in it and answered later, counts; an
    exchange that ended before the stall or began after it does not."""
    stall = Stall(at_ns=1_000_000_000, duration_ms=300.0, tasks=())  # from 700 to 1,000 ms
    ended, across, inside, later = 100_000_000, 650_000_000, 900_000_000, 1_001_000_000
    assert answered([(ended, 599.0), (later, 700.0)], stall) == "; ordinary process: no answer"
    assert answered([(ended, 599.0), (across, 60.0), (later, 700.0)], stall) == (
        "; ordinary process late max 60.0 ms"
    )
    assert answered([(across, 60.0), (inside, 450.0)], stall) == (
        "; ordinary process late max 450.0 ms"
    )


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
    stay under 15 ms too. The first tile job also finds out that every chunk is written, by
    looking up a few of them (until CI run 32 by a ``chunk_iter`` walk of 65,536 chunks, which
    held the UI thread up); it is recorded, not limited, and the watchdog covers it."""
    rig = make_rig()
    ops = rig.spy_worker()
    sizes: list[StorageSize] = []
    rig.browse.storageSizeReady.connect(sizes.append)
    fid = rig.open(many_chunks_file.path)
    big = "/grp/big"
    with rig.measure("R10 many chunks") as m, pacer_note(rig.io, m):
        node = rig.expand(fid, "/grp")
        rig.page_all(node)
        view = rig.view
        view.scrollToTop()
        rig.wait_visible_badges()
        # every row painted, a screen at a time: the top and bottom screens alone leave a middle
        # row unpainted where the tree is a row shorter (the window's own menu bar on Linux and
        # Windows; macOS's is the screen's), and a row's badge loads when it is painted
        bar = view.verticalScrollBar()
        while bar.value() < bar.maximum():
            bar.setValue(bar.value() + view.viewport().height())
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
    rig.watch.record("r10_first_tiles_ms", round(first, 2))  # with the chunk lookups
    slow: dict[str, float] = {}  # the longest job of each label (a label can repeat)
    for t in jobs:
        if t is not tile_jobs[0]:
            slow[t.label] = max(slow.get(t.label, 0.0), (t.t_end_ns - t.t_start_ns) / 1e6)
    for label in (f"grid open {big}", f"grid tiles {big}"):
        rig.watch.record(f"r10_{label.split()[1]}_max_ms", round(slow[label], 2))
    over = {label: ms for label, ms in slow.items() if ms >= ui_limit(15)}
    if over:
        waits = [  # of each job over the limit: the miss is the runner's when all of them are
            waited(m.answers, t.t_start_ns, t.t_end_ns) or 0.0
            for t in jobs
            if t is not tile_jobs[0] and (t.t_end_ns - t.t_start_ns) / 1e6 >= ui_limit(15)
        ]
        raise TimingMiss(f"R10 jobs over {ui_limit(15):.0f} ms: {over}", min(waits))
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


# =============================================================================================
# M4: the plot (contract 8.4 P1-P6)
# =============================================================================================
#: The plot scenarios' window (``make_rig(plot=...)``): as the plot fixtures' and G7's.
PLOT_WINDOW: Final = (1200, 800)
#: 8.4/8.5 targets: strict local values, ``ui_limit`` gives 5x outside strict mode.
COARSE_PAINTED_MS: Final = 1_000.0
SERVED_PAINTED_MS: Final = 100.0
#: Rule 38: a progressive repaint at most every ``UI_REPAINT_MIN_MS`` (100 ms). The controller's
#: repaint timer is a coarse ``QTimer``, which Qt may fire up to 5 % early, so two progressive
#: repaints are at least 95 ms apart.
REPAINT_MIN_GAP_MS: Final = 95.0
#: P2: a wheel event every 10 ms over :data:`P2_ANCHOR_ROW`, in blocks of 20 notches in and 20
#: out (0.743^20 = 1/385 [TS9]: 2.6 million rows, below ``RAW_M4_MAX_POINTS``), 11 blocks
#: (2.2 s) so the storm ends zoomed in at the centre of ``/series_1e9``, whose written chunks
#: there decode at most 16 MiB (raw M4 on the I/O thread, at most ``RAW_VIEW_IO_MAX_BYTES``);
#: between the ends the views are served from the cache file's level 2 or from memory. Then 25
#: drag moves 12 ms apart (8.4: at least 11 ms) of 8 px each, there and back.
P2_WHEEL_MS: Final = 10
P2_BLOCK: Final = 20
P2_WHEEL_EVENTS: Final = 11 * P2_BLOCK
P2_DRAG_MS: Final = 12
P2_DRAG_MOVES: Final = 25
P2_DRAG_PX: Final = 8
#: The row every P2 notch zooms about: the middle of ``/series_1e9``'s written chunks 953-956
#: (2^19 rows each: rows 499,646,464 to 501,743,615; ``SERIES_WRITTEN`` of
#: scripts/fixturegen/huge.py). Not the plot area's centre: Qt places a wheel event on a whole
#: pixel (3.5 million rows at the full range) and that centre's row depends on the axes' text
#: widths, so the storm ended in a never-written gap on every platform (485, 494 and 505
#: million on Linux, Windows and macOS), decoding nothing and drawing an all-NaN line, whose
#: exact view changes no pixel and so is painted by no frame (CI run 3; on arm64 a NaN bounding
#: rect repainted a 1 px strip, see ``SeriesCurve.boundingRect``).
P2_ANCHOR_ROW: Final = 955 * (1 << 19)
#: P4, P5: hover at 100 Hz for 5 s.
HOVER_MS: Final = 10
HOVER_S: Final = 5.0
#: P4's generated scatter file: a column pair one point below the density threshold and three
#: series whose drawn points (rows × series) are 199,998.
SCATTER_PAIR_ROWS: Final = 199_999
SCATTER_THREE_ROWS: Final = 66_666
#: The plot phases in which a plot has settled (its scans ended, or its designed state).
PLOT_SETTLED: Final = ("ready", "empty", "error")


@dataclass(frozen=True)
class UpdateRec:
    """One ``PlotService.updated`` as the controller received it (no array kept)."""

    t_ns: int
    current: bool  #: for the controller's view and generation at arrival
    coarse_part: bool
    coarse_done: tuple[bool, int, int, int] | None  #: (complete, spans read, total, rows)
    partial_rows: int | None
    partial_pid: int | None
    result: bool
    cache_path: str | None
    phase: str


@dataclass(frozen=True)
class ViewRec:
    """One ``PlotService.viewReady``: its range, how it was drawn, where it came from and
    whether the controller applied it (served and drawn). ``x`` is the view's range when it
    was asked; ``asked`` the range asked instead, when it was asked ahead of a growing view
    (3.6 #6: such an answer is never an exact view of ``x``). ``late``: the view had left
    ``x`` when it arrived; ``covers``: the range asked covered the view's then (3.6 #6 draws a
    late answer that covers the view where it is finer than what is drawn)."""

    t_ns: int
    x: tuple[float, float]
    served: bool
    exact: bool
    level: int
    decode_bytes: int
    worker: bool
    applied: bool
    late: bool = False
    covers: bool = True
    asked: tuple[float, float] | None = None


@dataclass(frozen=True)
class PointsRec:
    """One ``PlotController.pointsChanged``: when, why (``"update"``: inside the handling of a
    service update; ``"view"``/``"points"``: of a view or scatter answer; ``"other"``: a timer's
    progress repaint, a geometry change or an input event), whether the arrays were recomputed
    for another range, pixel grid or log axis than the emission before (``moved``: an input
    or a geometry change, not progress) and whether a line series had a finite value then."""

    t_ns: int
    cause: str
    moved: bool
    curve: bool

    @property
    def progress(self) -> bool:
        """A progressive repaint (rule 38): new data for the same view."""
        return self.cause in ("update", "other") and not self.moved


class PlotLog(QObject):
    """What the plot service delivers and what the controller does with it (UI thread).

    Built before the window (``make_rig(plot=...)``), so each ``_before_*`` slot runs before
    the controller's slot for the same signal; :meth:`attach` (after the window is built)
    connects the ``_after_*`` slots, which run after the controller's, and the controller's
    ``pointsChanged``, which is classified by the delivery it happened in. The worker's
    ``submit`` is wrapped so that a view answered by ``M4_RANGE`` is marked ``worker``, and the
    plot service's ``request_hist``/``request_density`` are counted (P3: re-binning requests
    nothing)."""

    def __init__(self, services: AppServices) -> None:
        super().__init__()  # deleted by Rig.close on the UI thread (rule 25)
        self.services = services
        self.controller: Any = None
        self.updates: list[UpdateRec] = []
        self.views: list[ViewRec] = []
        self.points: list[PointsRec] = []
        self.failures: list[str] = []
        self.m4_ranges = 0
        self.scans = 0
        self.chart_requests = 0
        self._cause = "other"
        self._view_emitted = False
        self._pending_view: tuple[int, Any, bool] | None = None
        self._from_worker: object = None
        self._stamp: object = None
        plot = services.plot
        self._signals: list[tuple[Any, Callable[..., None]]] = [
            (plot.updated, self._before_update),
            (plot.viewReady, self._before_view),
            (plot.pointsReady, self._before_points),
            (plot.failed, self._on_failed),
        ]
        for signal, slot in self._signals:
            signal.connect(slot)
        worker = services.worker
        submit = worker.submit

        def submit_spy(op: WOp, **kwargs: Any) -> int:
            if op == WOp.M4_RANGE:
                self.m4_ranges += 1
                on_reply = kwargs["on_reply"]

                def reply(answer: Any, inner: Callable[[Any], None] = on_reply) -> None:
                    self._from_worker = answer.value if answer.ok else None
                    try:
                        inner(answer)
                    finally:
                        self._from_worker = None

                kwargs["on_reply"] = reply
            elif op == WOp.SCAN:
                self.scans += 1
            return int(submit(op, **kwargs))

        worker.submit = submit_spy  # type: ignore[method-assign]
        # the view's range when each view was asked, by (view, seq): the range asked may be
        # grown ahead of a growing view (3.6 #6)
        self._asked_for: dict[tuple[object, int], tuple[float, float]] = {}
        request_view = plot.request_view

        def asked(request: Any, _real: Callable[[Any], None] = request_view) -> None:
            c = self.controller
            if c is not None:
                self._asked_for[(request.view, request.seq)] = c.ranges[0]
            _real(request)

        plot.request_view = asked  # type: ignore[method-assign]
        for name in ("request_hist", "request_density"):
            real = getattr(plot, name)

            def counted(*args: Any, _real: Callable[..., None] = real, **kwargs: Any) -> None:
                self.chart_requests += 1
                _real(*args, **kwargs)

            setattr(plot, name, counted)

    def attach(self, controller: Any) -> None:
        """After the window's panel exists: the slots that follow the controller's."""
        self.controller = controller
        plot = self.services.plot
        for signal, slot in (
            (plot.updated, self._after),
            (plot.viewReady, self._after_view),
            (plot.pointsReady, self._after),
            (controller.pointsChanged, self._on_points),
        ):
            signal.connect(slot)
            self._signals.append((signal, slot))

    def close(self) -> None:
        for signal, slot in self._signals:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._signals.clear()

    def clear(self) -> None:
        """Forget everything recorded (a new action's records start here)."""
        self.updates.clear()
        self.views.clear()
        self.points.clear()
        self.failures.clear()

    # -- slots ---------------------------------------------------------------------------------
    def _before_update(self, update: Any) -> None:
        c = self.controller
        current = c is not None and update.view == c.view_key and update.gen == c.generation
        coarse = update.coarse
        done = None
        if coarse is not None and hasattr(coarse, "spans_total"):
            done = (bool(coarse.complete), coarse.spans_read, coarse.spans_total, coarse.rows_read)
        partial = update.partial
        result = update.result
        self.updates.append(
            UpdateRec(
                time.perf_counter_ns(),
                current,
                coarse is not None and done is None,
                done,
                None if partial is None else int(partial.rows_done),
                None if partial is None else int(partial.pid),
                result is not None,
                None if result is None else result.cache_path,
                str(update.phase),
            )
        )
        self._cause = "update"

    def _before_view(self, result: Any) -> None:
        self._pending_view = (time.perf_counter_ns(), result, result is self._from_worker)
        self._view_emitted = False
        self._cause = "view"

    def _before_points(self, _result: Any) -> None:
        self._cause = "points"

    def _after(self, *_args: object) -> None:
        self._cause = "other"

    def _after_view(self, result: Any) -> None:
        pending, self._pending_view = self._pending_view, None
        self._cause = "other"
        if pending is None or pending[1] is not result:
            return
        t_ns, _r, worker = pending
        c = self.controller
        applied = bool(result.served and self._view_emitted and c is not None)
        x0, x1 = c.ranges[0] if c is not None else (result.x0, result.x1)
        asked = (float(result.x0), float(result.x1))
        base = self._asked_for.pop((result.view, result.seq), asked)
        ahead = asked != base
        late = base != (x0, x1)
        covers = result.x0 <= x0 and result.x1 >= x1
        self.views.append(
            ViewRec(
                t_ns,
                base,
                bool(result.served),
                bool(result.exact) and not ahead,
                int(result.level),
                int(result.decode_bytes),
                worker,
                applied,
                late,
                covers,
                asked if ahead else None,
            )
        )

    def _on_points(self, series: Any) -> None:
        c = self.controller
        curve = False
        for i in series:
            drawn = c.drawn(int(i))
            if drawn is not None and bool(np.isfinite(drawn.y).any()):
                curve = True
                break
        if self._cause == "view":
            self._view_emitted = True
        stamp = c._stamp()  # (x range, pixel grid, log X, log Y) the arrays were made for
        moved = stamp != self._stamp
        self._stamp = stamp
        self.points.append(PointsRec(time.perf_counter_ns(), self._cause, moved, curve))

    def _on_failed(self, failure: Any) -> None:
        error = getattr(failure, "error", None)
        self.failures.append(
            f"{getattr(failure, 'op', '?')}: {getattr(error, 'kind', '?')}: "
            f"{getattr(error, 'user_message', failure)}"
        )

    # -- reading -------------------------------------------------------------------------------
    def current_updates(self) -> list[UpdateRec]:
        return [u for u in self.updates if u.current]

    def applied_views(self) -> list[ViewRec]:
        return [v for v in self.views if v.applied]


class PaintClock(QObject):
    """The plot's frames: every ``"plot"`` entry of the panel's ``PaintTrace`` (a 512-entry
    ring; ``part="image"``: the image canvas' frames), collected every 20 ms and on every
    query, as ``(start_ns, end_ns)``."""

    def __init__(self, panel: Any, parent: QObject, part: str = "plot") -> None:
        super().__init__(parent)
        self._trace = panel.paint_trace
        self._part = part
        self._seen: dict[int, float] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self.collect)
        self._timer.start()
        self.collect()

    def collect(self) -> None:
        for part, start, ms in self._trace.entries():
            if part == self._part:
                self._seen[start] = ms

    def frames(self) -> list[tuple[int, int]]:
        self.collect()
        return sorted((start, start + round(ms * 1e6)) for start, ms in self._seen.items())

    def first_after(self, since_ns: int) -> int | None:
        """End of the first frame that started at or after ``since_ns``."""
        for start, end in self.frames():
            if start >= since_ns:
                return end
        return None

    def frame_ms(self, since_ns: int = 0, until_ns: int | None = None) -> list[float]:
        """Durations of the frames that started in ``[since_ns, until_ns)``."""
        stop = math.inf if until_ns is None else until_ns
        return [(end - start) / 1e6 for start, end in self.frames() if since_ns <= start < stop]

    def close(self) -> None:
        self._timer.stop()


@dataclass
class PlotDriver:
    """The main window's Plot tab, driven from a test (``Rig.plot()``) or from P4's DPR-2
    child; ``wait(pred, timeout_ms)`` waits on the event loop.

    Predicates: :meth:`shown` (the tab shows the dataset past opening), :meth:`ready`
    (settled in "ready", the panel synced and the view built), :meth:`refined` (ready and no
    longer approximate: the overview complete), :meth:`exact` (every visible line series drawn
    from raw rows for the current range), :meth:`served` (a served view for the current range
    applied, :class:`PlotLog`). :meth:`clock` gives a :class:`PaintClock`."""

    window: MainWindow
    services: AppServices
    wait: WaitFn
    log: PlotLog | None = None

    @property
    def panel(self) -> Any:
        return self.window.plot_panel()

    @property
    def controller(self) -> Any:
        return self.panel.controller

    @property
    def view(self) -> Any:
        return self.panel.view

    def shown(self, fid: int, path: str) -> Pred:
        window, panel = self.window, self.panel
        c = panel.controller
        return lambda: (
            window.center().page() == "plot"
            and panel.current() == (fid, path)
            and c.phase not in ("idle", "opening")
        )

    def settled(self) -> bool:
        c, panel = self.controller, self.panel
        return (
            c.phase in PLOT_SETTLED
            and not panel.sync_pending()
            and (c.phase != "ready" or panel.view is not None)
        )

    def ready(self) -> bool:
        return self.controller.phase == "ready" and self.settled()

    def refined(self) -> bool:
        return self.ready() and not self.controller.approximate

    def exact(self) -> bool:
        c = self.controller
        styles = c.styles
        visible = [i for i, st in enumerate(styles) if st.visible]
        return (
            self.ready()
            and c.chart == "line"
            and bool(visible)
            and all(c.drawn_exact(i) for i in visible)
        )

    def box_zoom(self, x: tuple[float, float]) -> None:
        """What a box zoom over ``x`` (the Y range kept) does: the view box takes the range,
        then the controller hears of it (``PlotView.rangeChanged`` → ``on_range``)."""
        y = self.controller.ranges[1]
        self.view.set_ranges(x, y)
        self.controller.on_range(x, y)

    def row_drawn_exactly(self, row: int, series: int = 0) -> Pred:
        """The view is exact and draws ``row``'s point of ``series``."""

        def drawn() -> bool:
            d = self.controller.drawn(series)
            return self.exact() and d is not None and bool((d.rows == row).any())

        return drawn

    def histogram_exact(self) -> bool:
        """A histogram drawn from the scan's exact snapshot (its status counts the values; a
        partial of a scan whose range is known says "Approximate histogram" until the result,
        CI run 1 on Linux: 196,608 of 262,144 values after one 250 ms snapshot)."""
        c = self.controller
        return (
            c.chart == "histogram"
            and self.ready()
            and not c.approximate
            and c.histogram() is not None
            and c.status_text().endswith("NaN skipped")
        )

    def served(self) -> bool:
        """A served view (file levels, raw or the worker's exact M4) for the current range."""
        log = self.log
        if log is None:
            return False
        x = self.controller.ranges[0]
        return any(v.x == x for v in log.applied_views())

    def action(self, action_id: str) -> int:
        """Trigger a registry action (waiting until it is enabled) after clearing the log;
        returns ``perf_counter_ns()`` taken just before the trigger."""
        action = self.window.registry.action(action_id)
        self.wait(action.isEnabled, WAIT_MS)
        if self.log is not None:
            self.log.clear()
        t0 = time.perf_counter_ns()
        action.trigger()
        return t0

    def show(self, fid: int, path: str, spec: Any = None) -> None:
        """Select ``path`` in the tree, plot ``spec`` (None: its plot or defaults) and choose
        View > Show Plot; wait until the plot is settled."""
        window = self.window
        window.navigation().go(fid, path)
        self.wait(
            lambda: (
                (ref := window.tree_view().current_ref()) is not None
                and (ref.file_id, ref.path) == (fid, path)
            ),
            WAIT_MS,
        )
        if spec is not None:
            self.panel.show_dataset(fid, path, spec=spec)
        if window.center().page() != "plot":
            self.action("view.center_plot")
        self.wait(self.shown(fid, path), WAIT_MS)
        self.wait(self.settled, WAIT_MS)

    def clock(self) -> PaintClock:
        return PaintClock(self.panel, self.window)

    def centre(self) -> QPointF:
        """The viewport position of the plot area's centre."""
        view = self.view
        rect = view.getPlotItem().getViewBox().sceneBoundingRect()
        return QPointF(view.viewportTransform().map(rect.center()))

    def area(self) -> tuple[QPointF, QPointF]:
        """The viewport positions of the plot area's top-left and bottom-right corners."""
        view = self.view
        rect = view.getPlotItem().getViewBox().sceneBoundingRect()
        t = view.viewportTransform()
        return QPointF(t.map(rect.topLeft())), QPointF(t.map(rect.bottomRight()))

    def point_pos(self, row: int, series: int = 0) -> QPointF:
        """The viewport position of the drawn point of ``row`` (it must be drawn)."""
        from tests.ui import plotdriver

        drawn = self.controller.drawn(series)
        assert drawn is not None, "nothing drawn"
        hits = np.flatnonzero(drawn.rows == row)
        assert hits.size, f"row {row:,} is not drawn"
        k = int(hits[0])
        return plotdriver.viewport_pos(self.view, float(drawn.x[k]), float(drawn.y[k]))


def _ms(t_ns: int | None, t0_ns: int) -> float:
    return math.inf if t_ns is None else (t_ns - t0_ns) / 1e6


@dataclass
class FirstPlot:
    """P1's timeline of one first plot, measured from the action (``t0_ns``)."""

    flow: str | None
    coarse_painted_ms: float | None  #: the first paint after CoarseDone and the spans' redraw
    coarse_done: tuple[bool, int, int, int] | None
    first_curve_ms: float  #: the first paint after a line series first had a finite value
    partials_before_result: int
    result_ms: float
    progress_gaps_ms: list[float]  #: between progressive repaints (rule 38)
    trail: list[str]  #: every pointsChanged: "ms after the action:cause[/moved]"

    def notes(self) -> dict[str, object]:
        gaps = self.progress_gaps_ms
        coarse = self.coarse_painted_ms
        repaints = f"{len(gaps) + 1}, smallest gap {min(gaps):.1f} ms" if gaps else "fewer than 2"
        return {
            "flow": self.flow,
            "coarse preview painted": "n/a" if coarse is None else f"{coarse:.1f} ms",
            "CoarseDone (complete, spans read, spans, rows)": self.coarse_done,
            "first painted curve": f"{self.first_curve_ms:.1f} ms",
            "partials applied before the result": self.partials_before_result,
            "scan result (complete)": f"{self.result_ms:.1f} ms",
            "progressive repaints during the scan": repaints,
            "pointsChanged (ms:cause)": " ".join(self.trail),
        }


def curve_painted(log: PlotLog, clock: PaintClock, t0_ns: int) -> bool:
    """A frame has ended after the first ``pointsChanged`` (at or after ``t0_ns``) whose line
    series held a finite value: :func:`first_plot`'s "first painted curve" can be read. A short
    I/O scan can finish (``PlotDriver.refined``) before its first finite curve is drawn, which
    may come with the view's raw M4 answer."""
    curve = next((p.t_ns for p in log.points if p.curve and p.t_ns >= t0_ns), None)
    return curve is not None and clock.first_after(curve) is not None


def first_plot(log: PlotLog, clock: PaintClock, t0_ns: int, controller: Any) -> FirstPlot:
    """The timeline of the plot opened at ``t0_ns`` from the log and the frames."""
    updates = log.current_updates()
    done = next((u for u in updates if u.coarse_done is not None), None)
    painted: float | None = None
    if done is not None:
        parts = [u.t_ns for u in updates if u.coarse_part and u.t_ns <= done.t_ns]
        after = max([t0_ns, *parts])
        redraw = next((p.t_ns for p in log.points if p.t_ns >= after), None)
        since = max(done.t_ns, redraw if redraw is not None else done.t_ns)
        painted = _ms(clock.first_after(since), t0_ns)
    curve = next((p.t_ns for p in log.points if p.curve and p.t_ns >= t0_ns), None)
    first_curve = _ms(None if curve is None else clock.first_after(curve), t0_ns)
    result = next((u for u in updates if u.result), None)
    t_result = result.t_ns if result is not None else None
    partials = [u for u in updates if u.partial_rows is not None]
    before = [u for u in partials if t_result is not None and u.t_ns < t_result]
    progress: list[int] = []
    if partials and t_result is not None:
        first = partials[0].t_ns
        progress = [p.t_ns for p in log.points if first <= p.t_ns < t_result and p.progress]
    gaps = [(b - a) / 1e6 for a, b in itertools.pairwise(progress)]
    trail = [
        f"{(p.t_ns - t0_ns) / 1e6:.0f}:{p.cause}{'/moved' if p.moved else ''}"
        for p in log.points
        if p.t_ns >= t0_ns
    ]
    opened = controller.opened
    return FirstPlot(
        None if opened is None else str(opened.flow),
        painted,
        None if done is None else done.coarse_done,
        first_curve,
        len(before),
        _ms(t_result, t0_ns),
        gaps,
        trail[:60],
    )


# =============================================================================================
# P1 first plot and refinement (M4 8.4)
# =============================================================================================
def _check_first_plot(fp: FirstPlot, *, where: str, worker_scan: bool) -> None:
    notes = fp.notes()
    assert fp.first_curve_ms <= ui_limit(COARSE_PAINTED_MS), (where, notes)
    if worker_scan:
        assert fp.flow == "worker_scan", (where, notes)
        assert fp.coarse_done is not None, (where, notes)
        assert fp.coarse_painted_ms is not None, (where, notes)
        assert fp.coarse_painted_ms <= ui_limit(COARSE_PAINTED_MS), (where, notes)
        assert fp.partials_before_result >= 1, (where, notes)  # partial_ms=20 (8.4)
    if fp.progress_gaps_ms:  # rule 38: at most 10 progressive repaints a second
        assert min(fp.progress_gaps_ms) >= REPAINT_MIN_GAP_MS, (where, notes)


def test_p1_first_plot_and_refinement(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """``/series_1e9`` (flow D) and ``/sparse`` column 65,686, each plotted from the Data tab
    (View > Show Plot; Plot with the grid's current column) with ``partial_ms=20``: the coarse
    preview (the first frame after ``CoarseDone`` and the spans' redraw) painted within 1 s of
    the action, the first painted curve reported, at least one scan partial applied before the
    result, progressive repaints at most 10 a second (rule 38), and ``/series_1e9`` complete
    with its full view exact after the worker's ``M4_RANGE`` refinement."""
    from tinyh5.services.goto import GotoTarget

    rig = make_rig(plot={"partial_ms": 20.0})
    p = rig.plot()
    log = rig.plot_log
    assert log is not None
    fid = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    g = rig.grid()
    n = 1_000_000_000
    g.show(fid, "/series_1e9")
    clock = p.clock()
    try:
        with rig.measure("P1 first plot /series_1e9") as m:
            t0 = p.action("view.center_plot")
            rig.wait(p.shown(fid, "/series_1e9"))
            rig.wait(p.refined)
            c = p.controller
            # the full view at screen resolution: the worker's exact M4 (64 MiB of written
            # chunks: more than the I/O thread's 24 MiB, at most WORKER_RAW_MAX_BYTES)
            rig.wait(lambda: p.exact() and c.ranges[0][1] - c.ranges[0][0] >= n - 2)
            rig.wait(lambda: curve_painted(log, clock, t0))
            fp = first_plot(log, clock, t0, c)
            exact_views = [v for v in log.applied_views() if v.exact and v.worker]
            m.notes.update(fp.notes())
            m.notes["status"] = c.status_text()
            m.notes["full view exact (the worker's M4_RANGE)"] = (
                f"{_ms(exact_views[-1].t_ns if exact_views else None, t0):.1f} ms after the "
                f"action ({log.m4_ranges} M4_RANGE submitted)"
            )
        rig.check(m)
        rig.watch.record("p1_series_1e9", json.dumps(m.notes, default=str))
        _check_first_plot(fp, where="/series_1e9", worker_scan=True)
        assert c.status_text() == f"{n:,} rows", m.notes
        assert exact_views, [dataclasses.astuple(v) for v in log.views]
        assert all(u.partial_pid == rig.services.worker.pid for u in log.updates if u.partial_pid)
        # /sparse column 65,686: the grid's current column, then Plot (7 #2)
        p.action("view.center_data")
        g.window.navigation().go(fid, "/sparse")
        rig.wait(g.shown(fid, "/sparse"))
        g.controller.goto(GotoTarget(0, 65_686))
        g.settle()
        g.grid.cells.setFocus()
        rig.wait(g.panel.has_focus_within)
        with rig.measure("P1 first plot /sparse column 65,686") as m:
            t0 = p.action("plot.plot")
            rig.wait(p.shown(fid, "/sparse"))
            rig.wait(p.refined)
            c = p.controller
            rig.wait(lambda: curve_painted(log, clock, t0))
            fp = first_plot(log, clock, t0, c)
            m.notes.update(fp.notes())
            m.notes["status"] = c.status_text()
            m.notes["series"] = repr(c.spec.ys if c.spec is not None else None)
        rig.check(m)
        rig.watch.record("p1_sparse_65686", json.dumps(m.notes, default=str))
        spec = c.spec
        assert spec is not None
        assert [y.index for y in spec.ys] == [(0, 65_686)], spec
        _check_first_plot(fp, where="/sparse 65,686", worker_scan=fp.flow == "worker_scan")
        assert c.status_text() == "1,049,076 rows", m.notes
    finally:
        clock.close()
    assert log.failures == []
    assert rig.internal_errors() == []


# =============================================================================================
# P2 zoom and pan storm (M4 8.4)
# =============================================================================================
class RangeLog(QObject):
    """The X ranges a storm's input events left: :meth:`send` notes the time an input is sent,
    and every ``PlotView.rangeChanged`` it causes (a user zoom or pan; the controller's
    ``on_range`` has run then) records the range for that time (the last one counts). Inputs
    that change nothing leave no record."""

    def __init__(self, view: Any, parent: QObject) -> None:
        super().__init__(parent)
        self.t_input = 0
        self.inputs = 0
        self._ranges: dict[int, tuple[float, float]] = {}
        self._closed = False
        self._signal = view.rangeChanged
        self._signal.connect(self._on_range)

    def send(self, deliver: Callable[[], object]) -> None:
        self.t_input = time.perf_counter_ns()
        self.inputs += 1
        deliver()

    def _on_range(self, rng: Any) -> None:
        (x0, x1), _y = rng
        self._ranges[self.t_input] = (float(x0), float(x1))

    @property
    def events(self) -> list[tuple[int, tuple[float, float]]]:
        return sorted(self._ranges.items())

    def close(self) -> None:
        """Stop recording (idempotent)."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(RuntimeError, TypeError):
            self._signal.disconnect(self._on_range)


def served_latencies(
    events: Sequence[tuple[int, tuple[float, float]]], views: Sequence[ViewRec], clock: PaintClock
) -> list[float]:
    """Per input event: ms from the event to the end of the first frame after a served view
    (file levels, raw or the worker's exact M4) for its range or a later event's range was
    applied (``inf`` when none was)."""
    index: dict[tuple[float, float], int] = {}
    for k, (_t, x) in enumerate(events):
        index[x] = k
    applied = [(v.t_ns, index[v.x]) for v in views if v.applied and v.x in index]
    out: list[float] = []
    for k, (t, _x) in enumerate(events):
        hit = next((ta for ta, j in applied if ta >= t and j >= k), None)
        end = None if hit is None else clock.first_after(hit)
        out.append(_ms(end, t))
    return out


def exact_painted(
    since_ns: int, x: tuple[float, float], views: Sequence[ViewRec], clock: PaintClock
) -> bool:
    """A frame has ended after an exact view of range ``x`` applied at or after ``since_ns``:
    the frames :func:`served_latencies` and :func:`settled_after` look for exist (the frame
    follows the controller's ``pointsChanged`` one event-loop pass later). The view must draw
    something: an all-NaN line replacing an all-NaN line changes no pixel and is painted by no
    frame (:func:`drawn_finite`)."""
    return any(
        v.applied and v.exact and v.x == x and v.t_ns >= since_ns and clock.first_after(v.t_ns)
        for v in views
    )


def drawn_finite(p: PlotDriver) -> list[bool]:
    """Per visible line series: whether its drawn arrays hold a finite point (False: nothing
    on screen, a never-written gap of the column)."""
    c = p.controller
    out = []
    for i, st in enumerate(c.styles):
        if st.visible:
            d = c.drawn(i)
            out.append(d is not None and bool(np.isfinite(d.y).any()))
    return out


def exact_state(
    p: PlotDriver, since_ns: int, x: tuple[float, float], log: PlotLog, clock: PaintClock
) -> Callable[[], str]:
    """For a timeout's message: why no exact view of ``x`` was painted after ``since_ns`` (the
    plot's state, the views that arrived since, the frames and the worker)."""

    def explain() -> str:
        c = p.controller
        visible = [i for i, st in enumerate(c.styles) if st.visible]
        views = [
            f"{'x' if v.x == x else v.x} served {v.served} exact {v.exact} applied {v.applied} "
            f"worker {v.worker} level {v.level} decode {v.decode_bytes} at "
            f"{(v.t_ns - since_ns) / 1e6:+.1f} ms"
            for v in log.views
            if v.t_ns >= since_ns
        ]
        frames = [round((s - since_ns) / 1e6, 1) for s, _e in clock.frames() if s >= since_ns]
        # arrays recomputed for another range or pixel grid since: a layout that keeps moving
        moved = sum(1 for pr in log.points if pr.t_ns >= since_ns and pr.moved)
        area = p.view.getPlotItem().getViewBox().sceneBoundingRect()
        worker = log.services.worker
        return (
            f"phase {c.phase} approximate {c.approximate} chart {c.chart} sync pending "
            f"{p.panel.sync_pending()} exact {[c.drawn_exact(i) for i in visible]} level "
            f"{[c.drawn_level(i) for i in visible]} finite {drawn_finite(p)}; range "
            f"{c.ranges[0]} wanted {x}; plot "
            f"area {area.x():.2f} {area.width():.2f}; {moved} moved redraws since; "
            f"{len(views)} views since: {views[:4]} ... {views[-6:]}; {len(frames)} frames "
            f"since (ms): {frames[:3]} ... {frames[-3:]}; M4_RANGE {log.m4_ranges}; failures "
            f"{log.failures}; worker {worker.state} pid {worker.pid}"
        )

    return explain


def settled_after(
    t_last: int, x: tuple[float, float], views: Sequence[ViewRec], clock: PaintClock
) -> tuple[float, ViewRec | None]:
    """ms from the last event to the end of the first frame after the first applied served
    view of its range, and that view."""
    hit = next((v for v in views if v.applied and v.x == x and v.t_ns >= t_last), None)
    if hit is None:
        return math.inf, None
    return _ms(clock.first_after(hit.t_ns), t_last), hit


def _regimes(views: Sequence[ViewRec]) -> dict[str, int]:
    out = {"file levels": 0, "raw (I/O thread)": 0, "worker exact": 0, "not served": 0}
    for v in views:
        if not v.served:
            out["not served"] += 1
        elif v.exact and v.worker:
            out["worker exact"] += 1
        elif v.exact:
            out["raw (I/O thread)"] += 1
        else:
            out["file levels"] += 1
    return out


def round_trips(io: Any, views: Sequence[ViewRec], t0: int, t1: int, what: str) -> dict[str, str]:
    """Where the view round trips of an input burst (``t0`` to ``t1``) went, for the notes: the
    I/O thread's view jobs, the wait from an answer's arrival to the next view job's start (the
    UI's handling, the next request and the queue) and from a job's end to the next answer's
    arrival (the delivery); the answers the controller applied (late: after the range moved
    on) and those it dropped: late ones that covered the view (what was drawn was finer) and
    late ones past it (no longer covering it). P2 missed on CI's Windows runner while the
    pacer paused for 23-41 ms in all (CI runs 6 and 7): these show which part grew."""
    jobs = sorted(
        (t.t_start_ns, t.t_end_ns)
        for t in io.trace()
        if t.label.startswith("plot view ") and t.t_end_ns and t0 <= t.t_start_ns <= t1
    )
    arrivals = sorted(v.t_ns for v in views if not v.worker and t0 <= v.t_ns <= t1)
    turnaround: list[float] = []
    delivery: list[float] = []
    for start, end in jobs:
        before = bisect.bisect_right(arrivals, start)
        if before:
            turnaround.append((start - arrivals[before - 1]) / 1e6)
        after = bisect.bisect_left(arrivals, end)
        if after < len(arrivals):
            delivery.append((arrivals[after] - end) / 1e6)
    within = [v for v in views if t0 <= v.t_ns <= t1]
    applied = [v for v in within if v.applied]
    dropped = [v for v in within if not v.applied]
    covering = sum(1 for v in dropped if v.late and v.covers)
    past = sum(1 for v in dropped if v.late and not v.covers)
    ahead = [v for v in within if v.asked is not None]
    return {
        f"{what}: view jobs (I/O thread)": _note_ms([(end - start) / 1e6 for start, end in jobs]),
        f"{what}: answer to the next view job": _note_ms(turnaround),
        f"{what}: view job to its answer": _note_ms(delivery),
        f"{what}: answers applied (late)": f"{len(applied)} ({sum(v.late for v in applied)})",
        f"{what}: answers dropped (late covering, late past the view)": (
            f"{len(dropped)} ({covering}, {past})"
        ),
        f"{what}: asked ahead of a growing view (applied)": (
            f"{len(ahead)} ({sum(v.applied for v in ahead)})"
        ),
    }


def test_p2_zoom_and_pan_storm(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """``/series_1e9`` scanned with ``min_cache_s=0`` (a cache file), left and selected again
    (flow A, levels from the file); then a wheel event every 10 ms (220 events) over
    :data:`P2_ANCHOR_ROW` and a drag of 25 moves 12 ms apart: every input event is followed
    within 100 ms by the frame of a served view (file levels or exact) of its range or a later
    one (drawn late when it covers the view, 3.6 #6); the storm and the drag end on stored
    values in a range of at most
    ``RAW_VIEW_IO_MAX_BYTES``, which is drawn exactly within 100 ms of the last event; a reset
    to the full range is served from the file at once and refined by the worker's exact
    ``M4_RANGE`` (reported separately)."""
    from tests.ui import plotdriver
    from tinyh5.services.plot_jobs import RAW_VIEW_IO_MAX_BYTES

    rig = make_rig(plot={"min_cache_s": 0.0})
    p = rig.plot()
    log = rig.plot_log
    assert log is not None
    fid = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    p.show(fid, "/series_1e9")
    rig.wait(p.refined)
    scanned = [u for u in log.current_updates() if u.result]
    assert scanned, log.updates[-3:]
    committed = scanned[-1].cache_path
    assert committed is not None, scanned[-1]  # min_cache_s=0: the scan wrote its file
    cache = Path(committed)
    assert cache.is_file()
    # leave the dataset and select it again: flow A, the levels from the cache file
    rig.window.navigation().go(fid, "/")
    rig.wait(lambda: p.panel.current() is None or p.panel.current() != (fid, "/series_1e9"))
    log.clear()
    p.show(fid, "/series_1e9")
    rig.wait(p.refined)
    c = p.controller
    opened = c.opened
    assert opened is not None
    assert opened.flow == "cached", opened.flow
    rig.wait(p.served)  # the full view from the file's finer levels
    view = p.view
    clock = p.clock()
    wheel = RangeLog(view, rig.window)
    drag: RangeLog | None = None
    try:
        log.clear()
        with rig.measure("P2 zoom and pan storm /series_1e9") as m, pacer_note(rig.io, m):

            def notch(i: int) -> None:
                delta = 120 if (i // P2_BLOCK) % 2 == 0 else -120
                # over the anchor row, mid-height (the axes may have moved the plot area)
                x = plotdriver.viewport_pos(view, float(P2_ANCHOR_ROW), 0.0).x()
                at = QPointF(x, p.centre().y())
                wheel.send(lambda: plotdriver.send_wheel(view, at, delta))

            ticker = Ticker(P2_WHEEL_MS, P2_WHEEL_EVENTS, notch)
            try:
                ticker.start()
                ticker.wait(rig.qtbot)
            finally:
                dispose(ticker)
            wheel.close()  # the range changes of its events only
            t_last, x_last = wheel.events[-1]
            rig.wait(
                lambda: (
                    p.exact()
                    and c.ranges[0] == x_last
                    and exact_painted(t_last, x_last, log.views, clock)
                ),
                explain=exact_state(p, t_last, x_last, log, clock),
            )
            assert all(drawn_finite(p)), (x_last, P2_ANCHOR_ROW)  # stored values, not a gap
            wheel_settled, wheel_view = settled_after(t_last, x_last, log.views, clock)
            wheel_lat = served_latencies(wheel.events, log.views, clock)
            wheel_regimes = _regimes(log.views)
            wheel_trips = round_trips(rig.io, log.views, wheel.events[0][0], t_last, "wheel")
            wheel_m4 = log.m4_ranges
            # the drag: press, 25 moves of 8 px to the right and back, release
            log.clear()
            moves = [P2_DRAG_PX * (k if k <= 13 else 26 - k) for k in range(1, P2_DRAG_MOVES + 1)]
            centre = p.centre()
            drag = drag_log = RangeLog(view, rig.window)
            with plotdriver.plot_events():  # every move delivered (8.4: >= 11 ms apart)

                def step(i: int) -> None:
                    if i == 0:
                        _plot_mouse(view, "press", centre)
                        return
                    if i <= len(moves):
                        pos = QPointF(centre.x() + moves[i - 1], centre.y())
                        drag_log.send(lambda: _plot_mouse(view, "move", pos))
                        return
                    _plot_mouse(view, "release", QPointF(centre.x() + moves[-1], centre.y()))

                ticker = Ticker(P2_DRAG_MS, len(moves) + 2, step)
                try:
                    ticker.start()
                    ticker.wait(rig.qtbot)
                finally:
                    dispose(ticker)
            drag_log.close()
            t_drag, x_drag = drag_log.events[-1]
            rig.wait(
                lambda: (
                    p.exact()
                    and c.ranges[0] == x_drag
                    and exact_painted(t_drag, x_drag, log.views, clock)
                ),
                explain=exact_state(p, t_drag, x_drag, log, clock),
            )
            assert all(drawn_finite(p)), x_drag
            drag_settled, drag_view = settled_after(t_drag, x_drag, log.views, clock)
            drag_lat = served_latencies(drag_log.events, log.views, clock)
            drag_regimes = _regimes(log.views)
            drag_trips = round_trips(rig.io, log.views, drag_log.events[0][0], t_drag, "drag")
            # reset to the full range: the file's levels at once, then the worker's exact M4
            log.clear()
            t_reset = time.perf_counter_ns()
            QTest.keyClick(view, Qt.Key.Key_R)
            full = c.ranges[0]
            rig.wait(
                lambda: (
                    p.exact()
                    and c.ranges[0] == full
                    and exact_painted(t_reset, full, log.views, clock)
                ),
                explain=exact_state(p, t_reset, full, log, clock),
            )
            reset_served, _v = settled_after(t_reset, full, log.views, clock)
            worker_views = [v for v in log.views if v.applied and v.worker and v.x == full]
            reset_exact = (
                _ms(clock.first_after(worker_views[0].t_ns), t_reset) if worker_views else math.inf
            )
            m.notes["wheel events (that moved the view)"] = f"{wheel.inputs} ({len(wheel.events)})"
            m.notes["wheel: event to served frame"] = _note_ms(wheel_lat)
            m.notes["wheel: views applied"] = wheel_regimes
            m.notes.update(wheel_trips)
            wheel_bytes = wheel_view.decode_bytes if wheel_view is not None else -1
            m.notes["wheel: settled (exact) after the last event"] = (
                f"{wheel_settled:.1f} ms, decode {wheel_bytes:,} B"
            )
            m.notes["drag moves (that moved the view)"] = f"{drag.inputs} ({len(drag.events)})"
            m.notes["drag: move to served frame"] = _note_ms(drag_lat)
            m.notes["drag: views applied"] = drag_regimes
            m.notes.update(drag_trips)
            drag_bytes = drag_view.decode_bytes if drag_view is not None else -1
            m.notes["drag: settled (exact) after the last move"] = (
                f"{drag_settled:.1f} ms, decode {drag_bytes:,} B"
            )
            m.notes["reset: served from the file"] = f"{reset_served:.1f} ms"
            m.notes["reset: worker's exact refinement painted"] = (
                f"{reset_exact:.1f} ms ({log.m4_ranges} M4_RANGE; {wheel_m4} during the wheel)"
            )
    finally:
        clock.close()
        wheel.close()
        if drag is not None:
            drag.close()
    rig.check(m)
    rig.watch.record("p2_series_1e9", json.dumps(m.notes, default=str))
    limit_ms = ui_limit(SERVED_PAINTED_MS)
    assert wheel.inputs == P2_WHEEL_EVENTS
    assert len(wheel.events) == P2_WHEEL_EVENTS, "every notch zooms"
    assert drag is not None
    assert len(drag.events) >= P2_DRAG_MOVES // 2, "the drag moved nothing"
    assert max(wheel_lat) <= limit_ms, m.notes
    assert max(drag_lat) <= limit_ms, m.notes
    assert 0 <= wheel_bytes <= RAW_VIEW_IO_MAX_BYTES, m.notes  # the storm ends on a raw view
    assert 0 <= drag_bytes <= RAW_VIEW_IO_MAX_BYTES, m.notes
    assert wheel_settled <= limit_ms, m.notes
    assert drag_settled <= limit_ms, m.notes
    assert reset_served <= limit_ms, m.notes
    assert worker_views, m.notes  # the full range (64 MiB) is refined by the worker
    assert log.failures == []
    assert rig.internal_errors() == []


def _plot_mouse(view: Any, kind: str, pos: QPointF) -> None:
    """A left-button press, move (button held), release or hover (a move with no button) at
    viewport position ``pos``, sent as an explicit event (rule 34)."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QMouseEvent

    types = {
        "press": QEvent.Type.MouseButtonPress,
        "move": QEvent.Type.MouseMove,
        "hover": QEvent.Type.MouseMove,
        "release": QEvent.Type.MouseButtonRelease,
    }
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    button = none if kind in ("move", "hover") else left
    buttons = none if kind in ("release", "hover") else left
    global_pos = QPointF(view.viewport().mapToGlobal(pos.toPoint()))
    event = QMouseEvent(
        types[kind], pos, global_pos, button, buttons, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(view.viewport(), event)


# =============================================================================================
# P3 histogram (M4 8.4)
# =============================================================================================
#: (file, dataset, the plotted series' finite count): big_table's ``value`` (the compound's
#: first float field, 5.2) and ``/sparse`` column 0 (a 2-D dataset's default; its fill -1.0
#: is a finite value).
P3_CASES: Final = (
    ("big_table.h5", "/table", 262_144),
    ("huge_sparse.h5", "/sparse", 1_049_076),
)


def test_p3_histogram(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """Chart > Histogram of the plotted series (the worker's scan): the exact snapshot's counts
    sum to the finite count; then the display steps through every ``BIN_CHOICES`` entry
    (capped at the plot's width in pixels) without a request to the service or the worker,
    each re-binning keeping the sum."""
    from tinyh5.core.stats import BIN_CHOICES

    rig = make_rig(plot={})
    p = rig.plot()
    log = rig.plot_log
    assert log is not None
    names = sorted({f for f, _p, _n in P3_CASES})
    files = {name: ci_file(fixtures, name) for name in names}
    opened = rig.open_paths(list(files.values()))
    for name, path, finite in P3_CASES:
        fid = opened[files[name]]
        p.show(fid, path)
        rig.wait(p.ready)
        c = p.controller
        with rig.measure(f"P3 histogram {path}") as m:
            t0 = p.action("plot.type_histogram")
            rig.wait(p.histogram_exact)
            exact_ms = (time.perf_counter_ns() - t0) / 1e6
            hist = c.histogram()
            assert hist is not None
            total = int(hist[1].sum())
            requests, scans = log.chart_requests, log.scans
            width = int(p.view.plot_size_px()[0])
            steps: list[tuple[int, int, int, float]] = []
            for bins in BIN_CHOICES:
                t1 = time.perf_counter_ns()
                p.panel.series_panel.binsEdited.emit(bins)  # the Bins box
                ms = (time.perf_counter_ns() - t1) / 1e6
                shown = c.histogram()
                assert shown is not None
                steps.append((bins, int(shown[1].shape[0]), int(shown[1].sum()), ms))
            rig.wait(lambda: not p.panel.sync_pending())
            m.notes["series"] = repr(c.spec.ys if c.spec is not None else None)
            m.notes["exact snapshot"] = f"{exact_ms:.1f} ms after the action"
            m.notes["status"] = c.status_text()
            m.notes["plot width"] = f"{width} px"
            m.notes["re-bin"] = _note_ms([ms for *_r, ms in steps])
            m.notes["bins shown"] = " ".join(f"{b}->{n}" for b, n, _s, _ms in steps)
        rig.check(m)
        rig.watch.record(f"p3_{path.strip('/')}", json.dumps(m.notes, default=str))
        assert total == finite, m.notes
        assert (log.chart_requests, log.scans) == (requests, scans), "re-binning asked again"
        # float values: exactly the bins asked for, capped at the widest choice that fits
        fitting = [b for b in BIN_CHOICES if b <= width]
        cap = fitting[-1] if fitting else BIN_CHOICES[0]
        for bins, shown, summed, _ms in steps:
            assert summed == finite, (bins, shown, summed)
            assert shown == min(bins, cap), (bins, shown, width)
        assert c.bins == BIN_CHOICES[-1]
        assert c.status_text() == f"{finite:,} values in {cap:,} bins · 0 NaN skipped", m.notes
    assert log.failures == []
    assert rig.internal_errors() == []


# =============================================================================================
# P4 density and scatter (M4 8.4), with its DPR-2 child
# =============================================================================================
MAKE_SCATTER = """
import sys
import h5py
import numpy as np

path, pair_rows, three_rows = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(4)
with h5py.File(path, "w") as f:
    pair = np.zeros(pair_rows, dtype=[("x", "<f8"), ("y", "<f8")])
    pair["x"] = rng.random(pair_rows)  # unsorted: points, never a line
    pair["y"] = rng.normal(size=pair_rows)
    f.create_dataset("pair", data=pair)
    three = np.zeros(three_rows, dtype=[("a", "<f8"), ("b", "<f8"), ("c", "<f8")])
    for k, name in enumerate("abc"):
        three[name] = np.cumsum(rng.normal(size=three_rows)) + 40 * k
    f.create_dataset("three", data=three)
"""


@pytest.fixture(scope="session")
def scatter_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """P4's file: ``/pair`` (x, y: 199,999 rows, x unsorted) and ``/three`` (a, b, c: 66,666
    random walks), written by a child process."""
    path = tmp_path_factory.mktemp("p4") / "scatter.h5"
    subprocess.run(
        [
            sys.executable,
            "-c",
            MAKE_SCATTER,
            str(path),
            str(SCATTER_PAIR_ROWS),
            str(SCATTER_THREE_ROWS),
        ],
        check=True,
        timeout=120,
    )
    return path


def scatter_specs() -> dict[str, tuple[Any, int]]:
    """P4's two scatters: ``/pair``'s y against its x (199,999 drawn points, the density
    threshold minus one) and ``/three``'s a, b, c against the row index (199,998), as
    ``(PlotSpec, drawn points)`` by dataset; Scatter chosen, not automatic."""
    from tinyh5.core.decimate import Selector
    from tinyh5.services.plot_types import ColumnRef
    from tinyh5.ui.plot.controller import PlotSpec

    pair = PlotSpec(
        (ColumnRef("/pair", ("y",)),), ColumnRef("/pair", ("x",)), "scatter", False, Selector.VALUE
    )
    three = PlotSpec(
        tuple(ColumnRef("/three", (name,)) for name in "abc"),
        None,
        "scatter",
        False,
        Selector.VALUE,
    )
    return {"/pair": (pair, SCATTER_PAIR_ROWS), "/three": (three, 3 * SCATTER_THREE_ROWS)}


def density_spec() -> Any:
    """big_table's ``value`` against ``id`` as a Scatter that may change by itself: 262,144
    points are above the density threshold, so it is drawn as a density (5.2)."""
    from tinyh5.core.decimate import Selector
    from tinyh5.services.plot_types import ColumnRef
    from tinyh5.ui.plot.controller import PlotSpec

    return PlotSpec(
        (ColumnRef("/table", ("value",)),),
        ColumnRef("/table", ("id",)),
        "scatter",
        True,
        Selector.VALUE,
    )


def scatter_drawn(controller: Any) -> int:
    """The points the scatter chart draws (every series)."""
    if controller.chart != "scatter":
        return 0
    total = 0
    for i in range(len(controller.styles)):
        pts = controller.scatter(i)
        total += 0 if pts is None else int(pts[0].shape[0])
    return total


def drawn_is(p: PlotDriver, points: int) -> Pred:
    """The scatter chart draws ``points`` points."""
    return lambda: scatter_drawn(p.controller) == points


def painted_since(clock: PaintClock, t_ns: int) -> Pred:
    """A plot frame started at or after ``t_ns``."""
    return lambda: clock.first_after(t_ns) is not None


def density_exact(p: PlotDriver) -> bool:
    """The density scan's result is shown: every progressive grid is ``exact`` too (binned on
    the final ranges, rows still unread), so the scan must also have ended (``approximate``
    stays true while it runs). CI run 1 on Linux, where the scan outlasted its 500 ms
    snapshot cadence, exported a progressive grid of 200,540 of the 262,144 rows (P6)."""
    c = p.controller
    snap = c.density()
    return (
        c.chart == "density"
        and p.ready()
        and not c.approximate
        and snap is not None
        and bool(snap.exact)
    )


def hover_path(p: PlotDriver, i: int) -> QPointF:
    """The ``i``-th position of a Lissajous path across the plot area (10 px from its edges)."""
    top_left, bottom_right = p.area()
    w = bottom_right.x() - top_left.x() - 20
    h = bottom_right.y() - top_left.y() - 20
    fx = 0.5 + 0.5 * math.sin(2 * math.pi * i / 97)
    fy = 0.5 + 0.5 * math.sin(2 * math.pi * i / 61 + 1.0)
    return QPointF(top_left.x() + 10 + fx * w, top_left.y() + 10 + fy * h)


def hover(p: PlotDriver, wait: WaitFn, seconds: float = HOVER_S) -> tuple[int, int, int]:
    """Mouse moves (no button) along :func:`hover_path` every ``HOVER_MS`` for ``seconds``,
    every move delivered (``plot_events``); returns (moves, start ns, end ns)."""
    from tests.ui import plotdriver

    count = round(seconds * 1000 / HOVER_MS)
    view = p.view
    with plotdriver.plot_events():
        ticker = Ticker(HOVER_MS, count, lambda i: _plot_mouse(view, "hover", hover_path(p, i)))
        t0 = time.perf_counter_ns()
        try:
            ticker.start()
            wait(lambda: ticker.done, WAIT_MS)
            if ticker.failure is not None:
                raise ticker.failure
        finally:
            t1 = time.perf_counter_ns()
            dispose(ticker)
    return count, t0, t1


def test_p4_density_and_scatter(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, scatter_file: Path, tmp_path: Path
) -> None:
    """big_table ``value`` against ``id`` (262,144 points: a density), ``/pair`` (199,999
    points: a scatter at the threshold minus one) and ``/three`` (three series of 66,666 rows:
    199,998 points, a scatter), then hover at 100 Hz for 5 s over ``/pair``: each window
    within the scenario limits, here at DPR 1 and in a fresh child at ``QT_SCALE_FACTOR=2``
    [TS14][PL21] (the hover there is RV2's case); hover frames reported (8.5: 16.7 ms)."""
    rig = make_rig(plot={})
    p = rig.plot()
    log = rig.plot_log
    assert log is not None
    table = ci_file(fixtures, "big_table.h5")
    opened = rig.open_paths([table, scatter_file])
    clock = p.clock()
    shown: dict[str, int] = {}
    try:
        with rig.measure("P4 density and scatter, DPR 1") as m:
            p.show(opened[table], "/table", density_spec())
            rig.wait(lambda: density_exact(p))
            snap = p.controller.density()
            assert snap is not None
            m.notes["density"] = (
                f"{snap.counts.shape[1]} x {snap.counts.shape[0]} bins, {snap.n_in:,} rows in"
            )
            for path, (spec, points) in scatter_specs().items():
                t0 = time.perf_counter_ns()
                p.show(opened[scatter_file], path, spec)
                rig.wait(drawn_is(p, points))
                done = log.points[-1].t_ns  # the points handed to the view
                rig.wait(painted_since(clock, done))
                shown[path] = scatter_drawn(p.controller)
                m.notes[f"{path} scatter painted"] = (
                    f"{_ms(clock.first_after(done), t0):.1f} ms, {shown[path]:,} points"
                )
        rig.check(m)
        p.show(opened[scatter_file], "/pair", scatter_specs()["/pair"][0])
        rig.wait(lambda: scatter_drawn(p.controller) == SCATTER_PAIR_ROWS)
        with rig.measure("P4 scatter hover 100 Hz, DPR 1") as m:
            moves, t0, t1 = hover(p, rig.wait)
            frames = clock.frame_ms(t0, t1)
            m.notes["hover moves"] = moves
            m.notes["hover frames"] = _note_ms(frames)
        rig.check(m)
    finally:
        clock.close()
    rig.watch.record("p4_dpr1", json.dumps(m.notes, default=str))
    assert shown == {path: n for path, (_s, n) in scatter_specs().items()}
    assert snap.n_in == 262_144
    assert frames, "the hover painted nothing"
    assert statistics.median(frames) <= ui_limit(16.7), m.notes
    assert log.failures == []
    assert rig.internal_errors() == []

    child = run_plot_child(tmp_path, "p4", [str(scatter_file)])
    sys.stdout.write(f"P4 DPR 2 child: {json.dumps(child)}\n")
    rig.watch.record("p4_dpr2", json.dumps(child))
    assert child["errors"] == [], child["errors"]
    assert child["dpr"] == 2.0, child
    assert child["clean_shutdown"] is True
    assert child["shown"] == {path: n for path, (_s, n) in scatter_specs().items()}, child
    assert child["hover_frames"]["n"] > 0, child
    assert child["hover_frames"]["median"] <= ui_limit(16.7), child
    for name, watchdog in child["watchdog"].items():
        assert watchdog["ticks"] >= MIN_TICKS, (name, watchdog)
        assert watchdog["max_gap_ms"] <= scenario_max_gap_ms(), (name, watchdog)
        assert watchdog["p99_corrected_ms"] <= scenario_p99_ms(), (name, watchdog)


#: The plot scenarios' DPR-2 child (``python -c``: spawn must not re-import a main module that
#: imports Qt in the worker).
PLOT_CHILD_DRIVER: Final = (
    "import sys\n"
    "from tests.ui.test_responsiveness import plot_child_main\n"
    "raise SystemExit(plot_child_main(sys.argv[1:]))\n"
)


def run_plot_child(tmp_path: Path, scenario: str, files: Sequence[str]) -> dict[str, Any]:
    """``plot_child_main`` for ``scenario`` at DPR 2 in a fresh interpreter (rule 18) on the
    real window and services; returns its JSON."""
    from tests.ui.plotdriver import REPO, offscreen_env

    out = tmp_path / f"{scenario}_dpr2.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            PLOT_CHILD_DRIVER,
            "--scenario",
            scenario,
            "--out",
            str(out),
            "--work",
            str(tmp_path / f"{scenario}_child"),
            *files,
        ],
        cwd=REPO,
        env=offscreen_env(tmp_path, scale=2),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    output = f"exit {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    assert proc.returncode == 0, output
    assert out.exists(), output
    result: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return result


def _watchdog_json(dog: EventLoopWatchdog, sampler: StallSampler) -> dict[str, Any]:
    """A child's window for its parent: each stall with its first tasks and what the
    :class:`StallSampler` saw of it (:func:`sampled`)."""
    rep = dog.report()
    m = Measurement("child")
    m.wakes, m.stacks, m.cpu = sampler.wakes, sampler.stacks, sampler.cpu
    return {
        "ticks": rep.ticks,
        "p99_corrected_ms": round(rep.p99_corrected_ms, 2),
        "max_gap_ms": round(rep.max_gap_ms, 2),
        "stalls": [
            [round(st.duration_ms, 1), list(st.tasks)[:8], sampled(m, st).removeprefix("; ")]
            for st in rep.stalls[:20]
        ],
    }


def _frame_json(frames: Sequence[float]) -> dict[str, float]:
    if not frames:
        return {"n": 0}
    ordered = sorted(frames)
    return {
        "n": len(ordered),
        "median": round(statistics.median(ordered), 2),
        "p95": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 2),
        "max": round(ordered[-1], 2),
    }


def plot_child_main(argv: Sequence[str]) -> int:
    """A plot scenario's DPR-2 child (:data:`PLOT_CHILD_DRIVER`): the window on the real
    services (512 MiB, as the rig), 1200 × 800, pyqtgraph ready, warmed up; ``--scenario p4``:
    ``/pair`` and ``/three`` shown as scatters, each under a 5 ms watchdog padded to 5 s and
    1,000 ticks, then the hover at 100 Hz for 5 s over ``/pair``; the JSON written to
    ``--out``."""
    import argparse

    from tinyh5.app import build_services
    from tinyh5.services.runtime import configure_runtime
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager

    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=["p4"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(list(argv))
    work = Path(args.work)
    app = QApplication(sys.argv[:1])
    configure_runtime()
    budget = MemoryBudget(BUDGET_MIB * MiB)
    settings = Settings(work / "settings.ini")
    services = build_services(
        budget,
        AppPaths(work / "config", work / "log", work / "cache"),
        check_payloads=True,
        settings=settings,
    )
    log = PlotLog(services)
    icons = IconSet()
    theme = ThemeManager(app, icons, preference="light")
    window = MainWindow(services, theme, icons, settings, fallback_data_font())
    log.attach(window.plot_panel().controller)
    result: dict[str, Any] = {"errors": [], "watchdog": {}, "shown": {}}
    # as the in-process windows (Watch): the collector's passes and the sampler name a stall
    dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=STALL_MS, io=services.io, diagnostics=True)
    dog.add_ui_trace(window.plot_panel().paint_trace.entries)
    sampler = StallSampler(dog)
    try:
        window.plot_runtime().ensure_ready()
        window.restore_layout()
        window.show()
        window.resize(*PLOT_WINDOW)
        _loop_wait(lambda: window.splitter().width() == PLOT_WINDOW[0], WAIT_MS)
        _loop_wait(lambda: services.plot.worker_available() and bool(services.worker.pid), WAIT_MS)
        labels = []
        for font in (ui_font(), fallback_data_font()):
            label = QLabel("TinyH5 warm-up 0123456789 · × →", window)
            label.setFont(font)
            label.show()
            labels.append(label)
        t_warm = time.perf_counter()
        _loop_wait(lambda: time.perf_counter() - t_warm >= WARMUP_MS / 1000, WAIT_MS)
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
        fid = model.files()[0][0]
        driver = PlotDriver(window, services, _loop_wait, log)
        clock = driver.clock()
        result["dpr"] = window.devicePixelRatioF()

        def window_end(t0: float) -> Callable[[], bool]:
            return lambda: (
                time.perf_counter() - t0 >= MIN_SCENARIO_S and dog.report().ticks >= MIN_TICKS
            )

        for path, (spec, points) in scatter_specs().items():
            gc.collect()
            dog.start()
            sampler.start()
            t0 = time.perf_counter()
            driver.show(fid, path, spec)
            _loop_wait(drawn_is(driver, points), WAIT_MS)
            result["shown"][path] = scatter_drawn(driver.controller)
            _loop_wait(window_end(t0), WAIT_MS)
            sampler.stop()
            dog.stop()
            result["watchdog"][f"scatter {path}"] = _watchdog_json(dog, sampler)
        driver.show(fid, "/pair", scatter_specs()["/pair"][0])
        _loop_wait(lambda: scatter_drawn(driver.controller) == SCATTER_PAIR_ROWS, WAIT_MS)
        gc.collect()
        dog.start()
        sampler.start()
        t0 = time.perf_counter()
        moves, h0, h1 = hover(driver, _loop_wait)
        _loop_wait(window_end(t0), WAIT_MS)
        sampler.stop()
        dog.stop()
        result["watchdog"]["hover /pair"] = _watchdog_json(dog, sampler)
        result["hover_moves"] = moves
        result["hover_frames"] = _frame_json(clock.frame_ms(h0, h1))
        clock.close()
        result["plot_failures"] = list(log.failures)
        result["errors"].extend(log.failures)
        result["swap_used_mb"] = round(swap_used_mb())
        result["load"] = round(load_average(), 2)
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        sampler.stop()
        log.close()
        shiboken6.delete(log)
        window.release()
        window.close()
        result["clean_shutdown"] = bool(services.shutdown(2.0))
        Path(args.out).write_text(json.dumps(result, default=str), encoding="utf-8")
    return 0


# =============================================================================================
# P5 crosshair and linked cursor (M4 8.4)
# =============================================================================================
#: (file, dataset, the row clicked): ``/contig_200g``'s last row (2.68 x 10^10 rows, flow B)
#: and a row of big_table's ``value``.
P5_CASES: Final = (
    ("huge_contig.h5", "/contig_200g", 26_843_545_599),
    ("big_table.h5", "/table", 100_000),
)
#: P6's window for the density export: its plot area makes a grid above the SVG's
#: ``SVG_DENSITY_MAX_BINS`` (131,072), which the SVG merges 2 × 2.
P6_DENSITY_WINDOW: Final = (2400, 1400)
#: The zoom before the click: 64 rows around the row (the view ends half a row after the
#: last row, so that it is inside), every row drawn.
P5_ROWS: Final = 64


def test_p5_crosshair_and_linked_cursor(
    make_rig: Callable[..., Rig], fixtures: FixtureStore
) -> None:
    """Each dataset shown on the Data tab (its grid stays open, hidden, under the plot), then
    View > Show Plot: hover at 100 Hz for 5 s (crosshair and readout), then a zoom to 64 rows
    and a click on the point of the row: ``GridPanel.show_point`` is called once the
    double-click interval has passed, with Python ints (row 26,843,545,599 of
    ``/contig_200g``), and the grid's current row becomes it; the windows within the scenario
    limits."""
    from tests.ui import plotdriver

    rig = make_rig(plot={})
    p = rig.plot()
    g = rig.grid()
    log = rig.plot_log
    assert log is not None
    names = sorted({f for f, _p, _r in P5_CASES})
    files = {name: ci_file(fixtures, name) for name in names}
    opened = rig.open_paths(list(files.values()))
    grid_panel = rig.window.grid_panel()
    calls: list[tuple[int, tuple[int, ...], int | None, bool]] = []
    real_show_point = grid_panel.show_point

    def spy(index: tuple[int, ...], logical: int | None) -> bool:
        t = time.perf_counter_ns()
        done = bool(real_show_point(index, logical))
        calls.append((t, index, logical, done))
        return done

    grid_panel.show_point = spy  # type: ignore[method-assign]
    interval = QGuiApplication.styleHints().mouseDoubleClickInterval()
    clock = p.clock()
    results: dict[str, dict[str, object]] = {}
    try:
        for name, path, row in P5_CASES:
            fid = opened[files[name]]
            if rig.window.center().page() == "plot":  # the tab is the center's choice
                p.action("view.center_data")
            g.show(fid, path)
            p.action("view.center_plot")
            rig.wait(p.shown(fid, path))
            rig.wait(p.refined)
            c = p.controller
            n = int(c.opened.n) if c.opened is not None else 0
            calls.clear()
            with rig.measure(f"P5 crosshair and linked cursor {path}") as m:
                moves, h0, h1 = hover(p, rig.wait)
                hover_frames = clock.frame_ms(h0, h1)
                readout = p.panel.readout_text()
                first = max(0, min(row - P5_ROWS // 2, n - P5_ROWS))
                p.box_zoom((float(first), first + P5_ROWS - 0.5))
                rig.wait(p.row_drawn_exactly(row))
                with plotdriver.plot_events():
                    t_click = time.perf_counter_ns()
                    plotdriver.send_click(p.view, p.point_pos(row))
                selected = c.selected
                rig.wait(lambda: bool(calls))
                t_call, index, logical, moved = calls[0]
                gc_ = grid_panel.controller
                rig.wait(grid_row_is(grid_panel, row))
                m.notes["grid"] = (
                    f"current {gc_.selection.current}, shown {grid_panel.current()}, moved {moved}"
                )
                m.notes["hover moves"] = moves
                m.notes["hover frames"] = _note_ms(hover_frames)
                m.notes["readout while hovering"] = readout
                m.notes["click to show_point"] = (
                    f"{_ms(t_call, t_click):.1f} ms (double-click interval {interval} ms)"
                )
                m.notes["show_point"] = f"index {index}, logical {logical}"
            rig.check(m)
            results[path] = dict(m.notes)
            assert hover_frames, m.notes
            assert statistics.median(hover_frames) <= ui_limit(8.0), m.notes  # 8.5 crosshair
            assert selected is not None
            assert selected.row == row
            assert len(calls) == 1, calls
            # after the interval (a coarse QTimer may fire up to 5 % early)
            assert _ms(t_call, t_click) >= 0.95 * interval - 1, m.notes
            assert index[0] == row
            assert all(type(i) is int for i in index), index
            assert logical is None or type(logical) is int, logical
            assert rig.window.center().page() == "plot"  # the grid moved hidden
    finally:
        clock.close()
        grid_panel.show_point = real_show_point  # type: ignore[method-assign]
    rig.watch.record("p5", json.dumps(results, default=str))
    assert log.failures == []
    assert rig.internal_errors() == []


# =============================================================================================
# P6 export (M4 8.4)
# =============================================================================================
def test_p6_export(
    make_rig: Callable[..., Rig],
    fixtures: FixtureStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """big_table's ``value`` line and its density against ``id``, each exported as PNG, SVG
    and CSV through the panel (``export_to``, as the save dialog's choice) under the watchdog:
    the PNG is encoded and both files written on ``tinyh5-export`` (never the UI thread), the
    windows within the scenario limits; the PNG starts with the PNG signature, the SVGs parse
    and hold no "nan", the density SVG has at most ``SVG_DENSITY_MAX_BINS`` bins (merged 2 × 2
    while larger, with the notice saying so), and the CSVs hold the drawn points (the line's
    long form) and the non-empty bins (the density's)."""
    import xml.etree.ElementTree as ET

    from tinyh5.ui.plot import export as plot_export

    writers: list[tuple[str, str, float]] = []
    real_write = plot_export._write_file

    def write_spy(key: int, bridge: Any, path: str, image: Any, data: Any) -> None:
        t0 = time.perf_counter_ns()
        try:
            real_write(key, bridge, path, image, data)
        finally:
            ms = (time.perf_counter_ns() - t0) / 1e6
            writers.append((os.path.basename(path), threading.current_thread().name, ms))

    monkeypatch.setattr(plot_export, "_write_file", write_spy)
    rig = make_rig(plot={})
    p = rig.plot()
    log = rig.plot_log
    assert log is not None
    fid = rig.open(ci_file(fixtures, "big_table.h5"))
    finished: list[tuple[int, str]] = []
    notices: list[str] = []
    panel = p.panel
    panel.exportFinished.connect(lambda path: finished.append((time.perf_counter_ns(), path)))
    panel.noticeRequested.connect(notices.append)

    def export_all(stem: str, m: Measurement) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for kind in ("png", "svg", "csv"):
            path = tmp_path / f"{stem}.{kind}"
            t0 = time.perf_counter_ns()
            panel.export_to(kind, str(path))
            rendered = time.perf_counter_ns()
            rig.wait(exported(finished, path))
            done = next(t for t, f in finished if f == str(path))
            m.notes[f"{kind}: on the UI thread"] = f"{_ms(rendered, t0):.1f} ms"
            m.notes[f"{kind}: written"] = f"{_ms(done, t0):.1f} ms, {path.stat().st_size:,} B"
            out[kind] = path
        return out

    # the line of `value` (the table's default plot)
    p.show(fid, "/table")
    rig.wait(p.refined)
    rig.wait(p.served)
    with rig.measure("P6 export /table value line") as m:
        line = export_all("table_value", m)
    rig.check(m)
    drawn = p.controller.drawn(0)
    assert drawn is not None
    line_notes = dict(m.notes)
    # the density of `value` against `id`, at the plot's size (a first density of a new view
    # is asked again once the view has its size), in a window large enough for a grid above
    # SVG_DENSITY_MAX_BINS, so that the SVG merges it
    window = rig.window
    window.resize(*P6_DENSITY_WINDOW)
    rig.wait(lambda: window.splitter().width() == P6_DENSITY_WINDOW[0])
    p.show(fid, "/table", density_spec())
    rig.wait(lambda: density_sized(p))
    snap = p.controller.density()
    assert snap is not None
    notices.clear()
    with rig.measure("P6 export density /table value against id") as m:
        density = export_all("table_density", m)
        m.notes["density grid"] = f"{snap.counts.shape[1]} x {snap.counts.shape[0]} bins"
        m.notes["notices"] = list(notices)
    rig.check(m)
    rig.watch.record("p6", json.dumps({"line": line_notes, "density": m.notes}, default=str))
    # written off the UI thread
    threads = {name: thread for name, thread, _ms in writers}
    for path in (line["png"], line["svg"], density["png"], density["svg"]):
        assert threads[path.name] == plot_export.EXPORT_THREAD, writers
    # PNG, SVG, CSV of the line
    assert line["png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    svg = line["svg"].read_text(encoding="utf-8")
    ET.fromstring(svg)  # noqa: S314  (our own output)
    assert "nan" not in _without_data_uris(svg).lower()
    rows = line["csv"].read_text(encoding="utf-8").splitlines()
    assert rows[0] == "series,row,x,y", rows[:2]
    assert len(rows) - 1 == drawn.x.shape[0], (len(rows), drawn.x.shape)
    # the density's
    assert density["png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    svg = density["svg"].read_text(encoding="utf-8")
    ET.fromstring(svg)  # noqa: S314  (our own output)
    assert "nan" not in _without_data_uris(svg).lower()  # the image's base64 may hold "nan"
    ny, nx = (int(v) for v in snap.counts.shape)
    merged = [text for text in notices if "density bins" in text]
    assert nx * ny > plot_export.SVG_DENSITY_MAX_BINS, (nx, ny)  # the SVG merges it
    assert merged, notices
    bins = merged[0].split(" with ")[1].split(" density")[0]  # "{nx:,} × {ny:,}"
    mx, my = (int(v.replace(",", "")) for v in bins.split(" × "))
    assert mx * my <= plot_export.SVG_DENSITY_MAX_BINS, merged
    rows = density["csv"].read_text(encoding="utf-8").splitlines()
    assert rows[0] == "x_start,x_end,y_start,y_end,count", rows[:2]
    assert len(rows) - 1 == int(np.count_nonzero(snap.counts))
    assert sum(int(r.rsplit(",", 1)[1]) for r in rows[1:]) == 262_144
    assert log.failures == []
    assert rig.internal_errors() == []


def _without_data_uris(svg: str) -> str:
    """``svg`` without its embedded ``data:`` URIs (an image's base64 text)."""
    return re.sub(r"data:[^\"']*", "", svg)


def grid_row_is(grid_panel: Any, row: int) -> Pred:
    """The data grid's current cell is on ``row``."""
    return lambda: grid_panel.controller.selection.current[0] == row


def exported(finished: Sequence[tuple[int, str]], path: Path) -> Pred:
    """The panel announced the export of ``path`` (``exportFinished``)."""
    return lambda: any(f == str(path) for _t, f in finished)


def density_sized(p: PlotDriver) -> bool:
    """The density is exact and its grid follows the plot's size (5.2: ``nx = clamp(width //
    2, 64, 1024)``, ``ny`` likewise)."""
    if not density_exact(p):
        return False
    snap = p.controller.density()
    width, height = p.view.plot_size_px()
    want = (min(1024, max(64, height // 2)), min(1024, max(64, width // 2)))
    return snap is not None and tuple(snap.counts.shape) == want


# =============================================================================================
# M5a: the image, the statistics pane and data export (contract 8.3 I1, I2, S1, E1)
# =============================================================================================
#: The image phases in which an image has settled (its designed states included).
IMAGE_SETTLED: Final = ("ready", "stopped", "empty", "error")
#: 8.3 / 8.4 targets: strict local values, ``ui_limit`` gives 5x outside strict mode.
IMAGE_FIRST_PAINT_MS: Final = 1_000.0  #: I1: first overview paint after the tab is shown
IMAGE_FIRST_PAINT_IO_MS: Final = 400.0  #: 8.4: /images/large (I/O build), runtime ready first
IMAGE_DETAIL_MS: Final = 250.0  #: I1: a detail of at most 24 MiB painted after the last event
COLORMAP_PAINTED_MS: Final = 16.0  #: I2: a colormap change painted
STATS_FIRST_PARTIAL_MS: Final = 300.0  #: S1: /series_1e9's first values after its scan starts
EXPORT_CANCEL_MS: Final = 200.0  #: E1: a cancelled export's task and part file gone ...
#: ... plus one export step: the longest measured step is a read step of one 65,536-row gzip
#: chunk of big_table, 71-83 ms [EX3] (format steps 34-52 ms, the sync step about 2 ms).
EXPORT_STEP_MS: Final = 83.0
#: I1's storm: a wheel notch every 10 ms for 2 s, 10 in then 10 out about a pointer moving
#: across the view (``measure_m5a``'s storm), then a drag of 25 moves 12 ms apart (8 px each,
#: right and back) as P2's.
I1_WHEEL_MS: Final = 10
I1_WHEEL_EVENTS: Final = 200
I1_WHEEL_GROUP: Final = 10
I1_DRAG_MS: Final = 12
I1_DRAG_MOVES: Final = 25
I1_DRAG_PX: Final = 8
#: The storm starts from the view of 1 data pixel per device pixel (``measure_m5a.view_at``)
#: around a data point: ``/images/large``'s centre and ``/sparse``'s written chunk (512, 64)
#: (1024² chunks), whose detail regions decode at most 24 MiB on the I/O thread.
I1_START_K: Final = 1.0
I1_VIEW_MARGIN_PX: Final = 4
SPARSE_CHUNK_SIDE: Final = 1024
SPARSE_WRITTEN_CHUNK: Final = (512, 64)
#: I2: the stack's planes, then 8 colormap and 8 contrast changes.
STACK_PLANES: Final = 16
I2_CHANGES: Final = 8
#: S1: 8 arrow keys 100 ms apart, five times (alternately Right and Left: big_table has 7
#: columns, so a second run of Right keys from the last column would change nothing).
S1_KEYS: Final = 8
S1_KEY_MS: Final = 100
S1_ROUNDS: Final = 5
STATS_DONE: Final = ("exact", "stopped", "failed", "unavailable", "not_numeric")
#: E1: PageDown every 50 ms in the grid while the exports run.
E1_PAGE_MS: Final = 50
E1_CSV_LINES: Final = 262_145  #: big_table's 262,144 rows and the header line
E1_TASK: Final = "Exporting 'table' to CSV"
#: E1 writes about 70 MB (a 30 MB CSV, a 9 MB NPY and a cancelled CSV's part file).
E1_WRITE_BYTES: Final = 100 * 1000 * 1000


class ImageLog(QObject):
    """What the image service answers and what the canvas draws (UI thread). Built after the
    window (``make_rig(image=True)``), so its ``layersChanged`` slot runs after the panel's,
    which hands the controller's layers to the canvas. ``requests``: every
    ``ImageService.request_region`` (spied) with its time; ``ready``: every ``regionReady``
    as ``(t_ns, seq, route, decode_bytes)``; ``layers``: per ``layersChanged``, ``(t_ns,
    overview drawn, detail drawn as (r0, c0, kr, kc) or None)``; ``planes``: per
    ``planeShown``, ``(t_ns, index)``; ``failures``: every ``ImageService.failed``."""

    def __init__(self, services: AppServices, panel: Any) -> None:
        super().__init__()  # deleted by Rig.close on the UI thread (rule 25)
        self.panel = panel
        self.requests: list[tuple[int, Any]] = []
        self.ready: list[tuple[int, int, str, int]] = []
        self.layers: list[tuple[int, bool, tuple[int, int, int, int] | None]] = []
        self.planes: list[tuple[int, tuple[int, ...]]] = []
        self.failures: list[str] = []
        image = services.image
        self._image = image
        real = image.request_region

        def request_region(request: Any) -> None:
            self.requests.append((time.perf_counter_ns(), request))
            real(request)

        image.request_region = request_region  # type: ignore[method-assign]
        c = panel.controller
        self._signals: list[tuple[Any, Callable[..., None]]] = [
            (image.regionReady, self._on_ready),
            (image.failed, self._on_failed),
            (c.layersChanged, self._on_layers),
            (c.planeShown, self._on_plane),
        ]
        for signal, slot in self._signals:
            signal.connect(slot)

    def close(self) -> None:
        for signal, slot in self._signals:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._signals.clear()
        with contextlib.suppress(AttributeError):
            del self._image.request_region

    def clear(self) -> None:
        for records in (self.requests, self.ready, self.layers, self.planes, self.failures):
            records.clear()

    def _on_ready(self, result: Any) -> None:
        self.ready.append(
            (time.perf_counter_ns(), int(result.seq), str(result.route), int(result.decode_bytes))
        )

    def _on_failed(self, failed: Any) -> None:
        error = getattr(failed, "error", None)
        self.failures.append(
            f"{getattr(failed, 'op', '?')}: {getattr(error, 'kind', '?')}: "
            f"{getattr(error, 'user_message', failed)}"
        )

    def _on_layers(self) -> None:
        canvas = self.panel.canvas()
        if canvas is None:
            return
        overview = bool(canvas.drawn_pieces("overview"))
        d = canvas.detail_layer()
        key = None
        if d is not None and canvas.drawn_pieces("detail"):
            key = (int(d.r0), int(d.c0), int(d.kr), int(d.kc))
        self.layers.append((time.perf_counter_ns(), overview, key))

    def _on_plane(self) -> None:
        self.planes.append((time.perf_counter_ns(), tuple(self.panel.controller.index)))


@dataclass
class ImageDriver:
    """The main window's Image tab, driven from a test (``Rig.image()``); ``wait(pred,
    timeout_ms)`` waits on the event loop. Input goes to the canvas as explicit events
    (``tests.ui.imagedriver``, M4 rule 34)."""

    window: MainWindow
    services: AppServices
    wait: WaitFn
    log: ImageLog

    @property
    def panel(self) -> Any:
        return self.window.image_panel()

    @property
    def controller(self) -> Any:
        return self.panel.controller

    @property
    def canvas(self) -> Any:
        return self.panel.canvas()

    def shown(self, fid: int, path: str) -> Pred:
        window, panel = self.window, self.panel
        return lambda: window.center().page() == "image" and panel.current() == (fid, path)

    def settled(self) -> bool:
        """In a settled phase; a ready image has nothing left to map and no sharper view in
        flight, and its canvas exists."""
        from tinyh5.ui.image.controller import LOADING_SUFFIX

        c = self.controller
        if c.phase not in IMAGE_SETTLED:
            return False
        return c.phase != "ready" or (
            not c.mapping_pending()
            and LOADING_SUFFIX not in c.status_text()
            and self.canvas is not None
        )

    def complete(self) -> bool:
        """Ready with the overview complete (no "Approximate" chip) and settled."""
        c = self.controller
        return c.phase == "ready" and not c.approximate and self.settled()

    def action(self, action_id: str) -> int:
        """Trigger a registry action once it is enabled; ``perf_counter_ns()`` before it."""
        action = self.window.registry.action(action_id)
        self.wait(action.isEnabled, WAIT_MS)
        t0 = time.perf_counter_ns()
        action.trigger()
        return t0

    def show(self, fid: int, path: str) -> int:
        """Select ``path`` with the Data tab shown (its grid behind), wait until View > Show
        Image is offered (the selection's ``NodeInfo`` said image), then choose it; returns
        ``perf_counter_ns()`` taken just before the tab was shown."""
        window = self.window
        if window.center().page() == "image":
            self.action("view.center_data")
            self.wait(lambda: window.center().page() == "data", WAIT_MS)
        window.navigation().go(fid, path)
        self.wait(
            lambda: (
                (ref := window.tree_view().current_ref()) is not None
                and (ref.file_id, ref.path) == (fid, path)
            ),
            WAIT_MS,
        )
        t0 = self.action("view.center_image")
        self.wait(self.shown(fid, path), WAIT_MS)
        return t0

    def clock(self) -> PaintClock:
        return PaintClock(self.panel, self.window, part="image")

    def first_overview_painted(self, clock: PaintClock, since_ns: int) -> int | None:
        """End of the first canvas frame after the overview was first drawn at or after
        ``since_ns``."""
        drawn = next((t for t, ov, _d in self.log.layers if ov and t >= since_ns), None)
        return None if drawn is None else clock.first_after(drawn)

    def view_at(self, centre: tuple[int, int], k: float) -> Any:
        """The data rectangle of ``k`` data pixels per device pixel around ``centre``, inside
        the image where it fits (``measure_m5a.ImageSession.view_at``)."""
        from tinyh5.ui.image.model import ViewRect

        th, tw = self.canvas.device_target()
        opened = self.controller.opened
        rows, cols = int(opened.rows), int(opened.cols)
        h = max(1.0, k * (th - I1_VIEW_MARGIN_PX))
        w = max(1.0, k * (tw - I1_VIEW_MARGIN_PX))

        def start(mid: int, span: float, extent: int) -> float:
            if span >= extent:
                return (extent - span) / 2.0
            return float(min(max(0, math.floor(mid - span / 2.0)), math.floor(extent - span)))

        r0, c0 = start(centre[0], h, rows), start(centre[1], w, cols)
        return ViewRect(r0, r0 + h, c0, c0 + w)


@dataclass
class DetailOutcome:
    """What the view after an input's last event got (I1): ``"detail"`` (the detail of the
    last region request drawn), ``"overview"`` (the final view needs no region, or no request:
    the overview or a drawn detail serves the view), ``"no room"``, ``"failed"`` or ``"not
    drawn"``; ``latency_ms`` from the last event to the end of the first frame that drew it.
    ``need``: the factors the final view needs a region at (None: it needs none); ``box``: the
    last request's ``(r0, r1, c0, c1)``."""

    outcome: str
    latency_ms: float
    requests: int
    route: str | None = None
    decode_bytes: int | None = None
    factors: tuple[int, int] | None = None
    need: tuple[int, int] | None = None
    box: tuple[int, int, int, int] | None = None

    def note(self) -> str:
        where = "" if self.route is None else f", {self.route} {self.decode_bytes or 0:,} B"
        kk = "" if self.factors is None else f" at {self.factors[0]} x {self.factors[1]}"
        need = (
            "the final view needs no region"
            if self.need is None
            else f"the final view needs {self.need[0]} x {self.need[1]}"
        )
        asked = ""
        if self.box is not None:
            r0, r1, c0, c1 = self.box
            asked = f"; the last request asked rows [{r0:,}, {r1:,}) x columns [{c0:,}, {c1:,})"
        return (
            f"{self.outcome}{kk} painted {self.latency_ms:.1f} ms after the last event "
            f"({self.requests} requests{where}; {need}{asked})"
        )


def view_need(im: ImageDriver) -> tuple[int, int] | None:
    """The factors the canvas' final view needs a detail region at, as
    ``ImageController._want`` works them out at stride 1 (3.4 #2-#3: the view clipped to the
    image, reduced to the device target), or None when it needs none: none of the image is
    visible, or the overview is at least as fine on both axes. (A budget too small for stride 1
    is the controller's ``no_room``.)"""
    from tinyh5.core import imaging

    c, canvas = im.controller, im.canvas
    opened = c.opened
    assert opened is not None, "an open image"
    assert canvas is not None, "the image's canvas"
    rect = canvas.view_rect()
    th, tw = canvas.device_target()
    rows, cols = int(opened.rows), int(opened.cols)
    r0, r1 = max(0, math.floor(rect.r0)), min(rows, math.ceil(rect.r1))
    c0, c1 = max(0, math.floor(rect.c0)), min(cols, math.ceil(rect.c1))
    if th <= 0 or tw <= 0 or r1 <= r0 or c1 <= c0:
        return None
    kr, kc = imaging.reduce_factors(r1 - r0, c1 - c0, th, tw, square=c.square)
    fr, fc = opened.factors
    if c.overview is not None and kr >= fr and kc >= fc:
        return None
    return int(kr), int(kc)


def detail_outcome(im: ImageDriver, clock: PaintClock, t_last: int, since: int) -> DetailOutcome:
    """The outcome of the view left at ``t_last`` (``measure_m5a._detail_outcome``). A final
    view that needs no region (:func:`view_need`) is served by the overview: its first frame
    after ``t_last``, whatever became of requests for the views the input passed through (one
    that no longer overlaps the view is dropped, 3.4 #5). Otherwise the last region request
    from ``since`` on, its answer and the first frame that drew its detail."""
    log = im.log
    c = im.controller
    requests = [r for t, r in log.requests if t >= since]
    need = view_need(im)
    box = None
    if requests:
        last = requests[-1]
        box = (int(last.r0), int(last.r1), int(last.c0), int(last.c1))
    if need is None or not requests:
        painted_ms = _ms(clock.first_after(t_last), t_last)
        return DetailOutcome("overview", painted_ms, len(requests), need=need, box=box)
    req = requests[-1]
    answers = [(route, nbytes) for t, seq, route, nbytes in log.ready if seq == req.seq]
    route, nbytes = answers[-1] if answers else (None, None)
    key = (int(req.r0), int(req.c0), int(req.kr), int(req.kc))
    installed = next((t for t, _ov, d in log.layers if t >= since and d == key), None)
    factors = (int(req.kr), int(req.kc))
    if installed is None:
        outcome = "no room" if c.no_room else "failed" if log.failures else "not drawn"
        return DetailOutcome(
            outcome, math.inf, len(requests), route, nbytes, factors, need=need, box=box
        )
    painted = clock.first_after(max(installed, t_last))
    return DetailOutcome(
        "detail", _ms(painted, t_last), len(requests), route, nbytes, factors, need=need, box=box
    )


class MapTurns:
    """``imaging.map_to_index`` spied (rule 50): pixels mapped per call and per mapping turn
    (the controller's ``_map_slice`` frame that made the calls)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tinyh5.core import imaging

        self.turns: list[tuple[object, int]] = []
        real = imaging.map_to_index

        def spy(  # noqa: PLR0917  (map_to_index's own signature)
            values: Any, lo: float, hi: float, out: Any, start: int, stop: int
        ) -> None:
            frame = sys._getframe(1)
            n = int(stop) - int(start)
            if self.turns and self.turns[-1][0] is frame:
                self.turns[-1] = (frame, self.turns[-1][1] + n)
            else:
                self.turns.append((frame, n))
            real(values, lo, hi, out, start, stop)

        monkeypatch.setattr(imaging, "map_to_index", spy)

    def max_turn(self) -> int:
        return max((n for _f, n in self.turns), default=0)


def _wheel_storm(im: ImageDriver, qtbot: QtBot) -> tuple[int, int]:
    """I1's storm on the canvas; returns (first event, last event) as ``perf_counter_ns``."""
    from tests.ui import imagedriver

    canvas = im.canvas
    vp = canvas.viewport()
    w, h = float(vp.width()), float(vp.height())
    times: list[int] = []

    def notch(i: int) -> None:
        f = i / I1_WHEEL_EVENTS
        pos = QPointF(w * (0.25 + 0.5 * f), h * (0.3 + 0.4 * (1.0 - f)))
        delta = 120 if (i // I1_WHEEL_GROUP) % 2 == 0 else -120
        times.append(time.perf_counter_ns())
        imagedriver.send_wheel(canvas, pos, delta)

    ticker = Ticker(I1_WHEEL_MS, I1_WHEEL_EVENTS, notch)
    try:
        ticker.start()
        ticker.wait(qtbot)
    finally:
        dispose(ticker)
    return times[0], times[-1]


def _drag(im: ImageDriver, qtbot: QtBot) -> tuple[int, int]:
    """I1's drag (press, 25 moves of 8 px right and back 12 ms apart, release) from the view's
    centre; returns (first move, last move) as ``perf_counter_ns``: the moves change the view,
    the release does not."""
    canvas = im.canvas
    vp = canvas.viewport()
    centre = QPointF(vp.width() / 2, vp.height() / 2)
    moves = [I1_DRAG_PX * (k if k <= 13 else 26 - k) for k in range(1, I1_DRAG_MOVES + 1)]
    times: list[int] = []

    def step(i: int) -> None:
        if i == 0:
            _plot_mouse(canvas, "press", centre)
        elif i <= len(moves):
            times.append(time.perf_counter_ns())
            _plot_mouse(canvas, "move", QPointF(centre.x() + moves[i - 1], centre.y()))
        else:
            _plot_mouse(canvas, "release", QPointF(centre.x() + moves[-1], centre.y()))

    ticker = Ticker(I1_DRAG_MS, len(moves) + 2, step)
    try:
        ticker.start()
        ticker.wait(qtbot)
    finally:
        dispose(ticker)
    return times[0], times[-1]


def _after_input(im: ImageDriver, clock: PaintClock, first: int, last: int) -> DetailOutcome:
    """Wait until the image settled after an input that ran from ``first`` to ``last``, then
    its outcome. The final view's region is asked for at or after the last event (single
    flight); when the last event changed nothing, the last request since the first counts. A
    final view that needs no region gets the overview's frame (:func:`detail_outcome`)."""
    im.wait(lambda: clock.first_after(last) is not None, WAIT_MS)
    im.wait(im.settled, WAIT_MS)
    since = last if any(t >= last for t, _r in im.log.requests) else first

    def known() -> bool:  # the frame that draws the outcome has ended
        out = detail_outcome(im, clock, last, since)
        return out.outcome not in ("detail", "overview") or not math.isinf(out.latency_ms)

    im.wait(known, WAIT_MS)
    return detail_outcome(im, clock, last, since)


def _quarters_lit(im: ImageDriver) -> list[tuple[int, int, int, tuple[int, int, int]]]:
    """For each quarter of the view box, the data pixel at its centre: ``(row, col, overview
    index drawn there, colour drawn there)``. A lit pixel has an index of 1..255 (0 is the
    transparent NaN slot) and is drawn in that index's LUT colour."""
    from tests.ui import imagedriver

    canvas = im.canvas
    rect = canvas.view_rect()
    rows, cols = canvas.image_size()
    index = imagedriver.drawn_index(canvas, "overview")
    layer = canvas.overview_layer()
    assert index is not None
    assert layer is not None
    rgb = imagedriver.grab_rgb(canvas)
    out = []
    for fy in (0.25, 0.75):
        for fx in (0.25, 0.75):
            row = min(rows - 1, max(0, int(rect.r0 + (rect.r1 - rect.r0) * fy)))
            col = min(cols - 1, max(0, int(rect.c0 + (rect.c1 - rect.c0) * fx)))
            i = int(index[(row - layer.r0) // layer.kr, (col - layer.c0) // layer.kc])
            out.append((row, col, i, imagedriver.lit_rgb(canvas, row, col, rgb=rgb)))
    return out


def test_i1_image_overview_and_zoom(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/images/large`` (the I/O thread's build), ``/sparse`` (the worker's) and
    ``/grid_1e10x1e6`` (the worker's, stretched): pyqtgraph is ready before each tab is shown;
    the first overview frame is painted within 1 s of the tab shown (``/images/large``: 400 ms,
    8.4); then a wheel notch every 10 ms for 2 s and a drag, each followed by the detail of its
    final view (at most 24 MiB decoded, the I/O thread's) painted within 250 ms of its last
    event (``/grid_1e10x1e6``: the overview's frame where no detail is needed); the stretched
    overview fills the view: a lit pixel in every quarter of the view box; no UI turn maps
    more than 2^20 pixels (rule 50); every window within the scenario limits."""
    from tinyh5.core.imaging import MAP_SLICE_PIXELS
    from tinyh5.services.image_jobs import IMAGE_IO_REGION_MAX_BYTES

    turns = MapTurns(monkeypatch)
    rig = make_rig(image=True)
    im = rig.image()
    zoo = rig.open(ci_file(fixtures, "zoo.h5"))
    hs = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    side = SPARSE_CHUNK_SIDE
    sparse_centre = tuple(n * side + side // 2 for n in SPARSE_WRITTEN_CHUNK)
    cases: list[tuple[int, str, tuple[int, int] | None, str]] = [
        (zoo, "/images/large", (1024, 1024), "io_build"),
        (hs, "/sparse", (int(sparse_centre[0]), int(sparse_centre[1])), "worker_build"),
        (hs, "/grid_1e10x1e6", None, "worker_build"),
    ]
    clock = im.clock()
    results: dict[str, dict[str, object]] = {}
    try:
        for fid, path, centre, flow in cases:
            assert rig.window.plot_runtime().is_ready, "pyqtgraph is ready before the tab"
            im.log.clear()
            with rig.measure(f"I1 overview and zoom {path}") as m:
                t0 = im.show(fid, path)

                def first_frame(t0: int = t0) -> bool:
                    return im.first_overview_painted(clock, t0) is not None

                rig.wait(first_frame)
                first_ms = _ms(im.first_overview_painted(clock, t0), t0)
                rig.wait(im.complete)
                c = im.controller
                opened = c.opened
                m.notes["flow"] = opened.flow
                m.notes["first overview frame"] = f"{first_ms:.1f} ms after the tab was shown"
                m.notes["complete"] = f"{_ms(time.perf_counter_ns(), t0):.1f} ms"
                m.notes["status"] = c.status_text()
                quarters = None
                if centre is None:  # stretched: the fitted overview fills the view box
                    quarters = _quarters_lit(im)
                    m.notes["quarters (row, col, index, colour)"] = quarters
                else:
                    t_view = time.perf_counter_ns()
                    im.canvas.set_view_rect(im.view_at(centre, I1_START_K))

                    def framed(t: int = t_view) -> bool:
                        return clock.first_after(t) is not None

                    rig.wait(framed)
                    rig.wait(im.settled)
                with plotdriver_events():
                    first, last = _wheel_storm(im, rig.qtbot)
                    storm = _after_input(im, clock, first, last)
                    first, last = _drag(im, rig.qtbot)
                    drag = _after_input(im, clock, first, last)
                m.notes["storm"] = storm.note()
                m.notes["drag"] = drag.note()
                m.notes["requests"] = len(im.log.requests)
                m.notes["largest mapping turn"] = f"{turns.max_turn():,} pixels"
            rig.check(m)
            results[path] = dict(m.notes)
            assert opened.flow == flow, m.notes
            assert first_ms <= ui_limit(IMAGE_FIRST_PAINT_MS), m.notes
            if flow == "io_build":
                assert first_ms <= ui_limit(IMAGE_FIRST_PAINT_IO_MS), m.notes
            for out in (storm, drag):
                if centre is not None:
                    assert out.outcome == "detail", m.notes
                else:
                    assert out.outcome in ("detail", "overview"), m.notes
                if out.outcome == "detail":
                    assert out.route == "io", m.notes
                    assert 0 <= (out.decode_bytes or 0) <= IMAGE_IO_REGION_MAX_BYTES, m.notes
                assert out.latency_ms <= ui_limit(IMAGE_DETAIL_MS), m.notes
            if quarters is not None:
                lut = im.canvas.lut()
                assert not c.square, m.notes  # 10^10 x 10^6: stretched (7 #18)
                for row, col, index, colour in quarters:
                    assert index != 0, (row, col, m.notes)
                    want = tuple(int(v) for v in lut[index][:3])
                    assert max(abs(a - b) for a, b in zip(colour, want, strict=True)) <= 2, (
                        row,
                        col,
                        colour,
                        want,
                    )
    finally:
        clock.close()
    rig.watch.record("i1", json.dumps(results, default=str))
    assert turns.max_turn() <= MAP_SLICE_PIXELS, turns.max_turn()
    assert im.log.failures == []
    assert rig.internal_errors() == []


@contextlib.contextmanager
def plotdriver_events() -> Iterator[None]:
    """``tests.ui.plotdriver.plot_events()`` (every mouse move delivered, M4 rule 34)."""
    from tests.ui import plotdriver

    with plotdriver.plot_events():
        yield


def _painted_ms(im: ImageDriver, clock: PaintClock, t0: int) -> float:
    """Wait for the first canvas frame that started at or after ``t0``; ms to its end."""
    im.canvas.viewport().update()
    im.wait(lambda: clock.first_after(t0) is not None, WAIT_MS)
    return _ms(clock.first_after(t0), t0)


def test_i2_stack_and_contrast(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """``/images/stack`` (16 × 256 × 256 int16) played through its 16 planes with Play Slices
    (each plane drawn: a canvas frame after its ``planeShown`` and before the next plane's),
    then Cycle Colormap × 8 (each change painted within 16 ms), Cycle Contrast × 8 and Fit
    Contrast to Visible Area, every window within the scenario limits."""
    rig = make_rig(image=True)
    im = rig.image()
    zoo = rig.open(ci_file(fixtures, "zoo.h5"))
    clock = im.clock()
    try:
        with rig.measure("I2 stack and contrast /images/stack") as m:
            im.show(zoo, "/images/stack")
            rig.wait(im.complete)
            c = im.controller
            assert c.index[0] == 0, c.index
            im.log.clear()
            im.action("data.play")
            bar = im.panel.controls.slice_bar
            assert bar is not None
            rig.wait(lambda: c.index[0] == STACK_PLANES - 1 and not bar.playing)
            rig.wait(im.complete)
            planes = list(im.log.planes)
            ends = [t for t, _i in planes[1:]] + [math.inf]
            unpainted = [
                index
                for (t, index), end in zip(planes, ends, strict=True)
                if not any(t <= start < end for start, _end in clock.frames())
            ]
            m.notes["planes shown"] = [index[0] for _t, index in planes]
            m.notes["planes not painted before the next"] = unpainted
            colormaps: list[float] = []
            names: list[str] = []
            for _ in range(I2_CHANGES):
                t0 = im.action("image.cycle_colormap")
                colormaps.append(round(_painted_ms(im, clock, t0), 2))
                names.append(str(c.colormap))
                rig.wait(im.settled)
            contrasts: list[float] = []
            modes: list[str] = []
            for _ in range(I2_CHANGES):
                t0 = im.action("image.cycle_contrast")
                rig.wait(im.settled)
                contrasts.append(round(_painted_ms(im, clock, t0), 2))
                modes.append(str(c.contrast))
            t0 = im.action("image.auto_contrast_visible")
            rig.wait(im.settled)
            visible_ms = _painted_ms(im, clock, t0)
            m.notes["colormaps"] = names
            m.notes["colormap change painted"] = _note_ms(colormaps) + f" {colormaps}"
            m.notes["contrasts"] = modes
            m.notes["contrast change painted (after its mapping)"] = _note_ms(contrasts)
            m.notes["Fit Contrast to Visible Area painted"] = f"{visible_ms:.1f} ms"
            m.notes["status"] = c.status_text()
    finally:
        clock.close()
    rig.check(m)
    rig.watch.record("i2", json.dumps(m.notes, default=str))
    assert [index[0] for _t, index in planes] == list(range(1, STACK_PLANES)), m.notes
    assert unpainted == [], m.notes
    assert len(set(names)) == 4, m.notes  # the four colormaps, twice
    assert max(colormaps) <= ui_limit(COLORMAP_PAINTED_MS), m.notes
    assert c.contrast == "visible", m.notes
    assert im.log.failures == []
    assert rig.internal_errors() == []


def test_s1_statistics_walk(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """The Column Statistics pane shown on big_table ``/table``; five times 8 arrow keys 100 ms
    apart in the grid (Right, then Left, ...): one request per settled target (the 300 ms
    debounce outlasts the keys), its rows exact; then ``/series_1e9`` (a worker scan): its
    first values within 300 ms of the scan's start and exact at the end; the windows within
    the scenario limits."""
    rig = make_rig()
    g = rig.grid()
    window = rig.window
    services = rig.services
    fid = rig.open(ci_file(fixtures, "big_table.h5"))
    hs = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    requests: list[tuple[int, Any]] = []
    stats = services.stats
    real_request = stats.request

    def request(req: Any) -> None:
        requests.append((time.perf_counter_ns(), req))
        real_request(req)

    stats.request = request  # type: ignore[method-assign,assignment]
    scans: list[int] = []
    worker = services.worker
    submit = worker.submit

    def submit_spy(op: WOp, **kwargs: Any) -> int:
        if op == WOp.SCAN:
            scans.append(time.perf_counter_ns())
        return int(submit(op, **kwargs))

    worker.submit = submit_spy  # type: ignore[method-assign]
    updates: list[tuple[int, Any]] = []

    def on_update(update: Any) -> None:
        updates.append((time.perf_counter_ns(), update))

    stats.updated.connect(on_update)
    ctl = window.stats_controller()
    g.show(fid, "/table")
    g.grid.cells.setFocus()
    rig.wait(g.panel.has_focus_within)
    action = window.registry.action("view.column_stats")
    rig.wait(action.isEnabled)
    action.trigger()
    rig.wait(lambda: ctl.active and window.stats_pane().isVisible())
    gc = g.controller
    names = [col.member_path[0] for col in gc.columns]

    def exact_for(col: int) -> Pred:
        want = [names[gc.layout.logical(col)]]
        return lambda: (
            not ctl.pending()
            and [r.label for r in ctl.rows] == want
            and all(r.phase == "exact" for r in ctl.rows)
        )

    rig.wait(exact_for(gc.selection.current[1]))
    # Every column painted once before the window, as the walk will show them: the first paint
    # of `note`'s CJK, Hangul and emoji texts looks up fallback fonts once per process (54-138
    # ms in QPainter.drawText, PERFORMANCE.md "The one stall of a fresh process"), the start-up
    # item that waits for the user (13 L-6); S1 measures the statistics walk.
    for col in [*range(1, gc.layout.visual_count), 0]:
        gc.goto(GotoTarget(0, col))

        def there(col: int = col) -> bool:
            return bool(gc.selection.current[1] == col and g.filled())

        rig.wait(there)
        t_paint = time.perf_counter_ns()
        g.grid.cells.viewport().update()

        def painted(t: int = t_paint) -> bool:
            return painted_after(gc, t) is not None

        rig.wait(painted)
    rig.wait(exact_for(0))
    rounds: list[dict[str, object]] = []
    try:
        with rig.measure("S1 statistics walk /table") as m:
            for k in range(S1_ROUNDS):
                key = Qt.Key.Key_Right if k % 2 == 0 else Qt.Key.Key_Left
                before = len(requests)
                targets: list[int] = []

                def press(_i: int, key: Qt.Key = key, targets: list[int] = targets) -> None:
                    g.key(key)
                    targets.append(gc.selection.current[1])

                ticker = Ticker(S1_KEY_MS, S1_KEYS, press)
                try:
                    ticker.start()
                    ticker.wait(rig.qtbot)
                finally:
                    dispose(ticker)
                col = gc.selection.current[1]
                t_settle = time.perf_counter_ns()
                rig.wait(exact_for(col))
                made = requests[before:]
                rounds.append(
                    {
                        "key": "Right" if k % 2 == 0 else "Left",
                        "targets": targets,
                        "requests": [list(r.labels) for _t, r in made],
                        "settled": names[gc.layout.logical(col)],
                        "exact after the last key": f"{_ms(time.perf_counter_ns(), t_settle):.0f}"
                        " ms",
                    }
                )
            m.notes["rounds"] = rounds
        rig.check(m)
        # /series_1e9: a worker scan (flow D)
        scans.clear()
        updates.clear()
        with rig.measure("S1 statistics /series_1e9") as m2:
            g.show(hs, "/series_1e9")
            rig.wait(lambda: bool(scans))
            t_scan = scans[0]

            def has_values() -> bool:
                return any(
                    t >= t_scan and any(col.stats is not None for col in u.columns)
                    for t, u in updates
                )

            rig.wait(has_values)
            t_first = next(
                t
                for t, u in updates
                if t >= t_scan and any(col.stats is not None for col in u.columns)
            )
            rig.wait(
                lambda: (
                    [r.label for r in ctl.rows] == ["series_1e9"]
                    and all(r.phase in STATS_DONE for r in ctl.rows)
                )
            )
            first_ms = _ms(t_first, t_scan)
            partials = sum(
                1
                for t, u in updates
                if t >= t_scan and any(col.phase == "scanning" and col.stats for col in u.columns)
            )
            m2.notes["first values after the SCAN"] = f"{first_ms:.1f} ms"
            m2.notes["partials"] = partials
            m2.notes["rows"] = [(r.label, r.phase, r.rows_done, r.rows_total) for r in ctl.rows]
        rig.check(m2)
    finally:
        with contextlib.suppress(RuntimeError, TypeError):
            stats.updated.disconnect(on_update)
        with contextlib.suppress(AttributeError):
            del stats.request
        with contextlib.suppress(AttributeError):
            del worker.submit
    rig.watch.record("s1", json.dumps({"walk": m.notes, "series": m2.notes}, default=str))
    for info in rounds:  # one request per settled target, for that target only
        assert info["requests"] == [[info["settled"]]], rounds
    assert first_ms <= ui_limit(STATS_FIRST_PARTIAL_MS), m2.notes
    assert [r.phase for r in ctl.rows] == ["exact"], m2.notes
    assert ctl.rows[0].rows_done == ctl.rows[0].rows_total == 1_000_000_000, m2.notes
    assert rig.internal_errors() == []


def test_e1_export_while_browsing(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """big_table ``/table`` exported whole to CSV, then to NPY (its six fixed fields: the
    variable-length ``note`` hidden), through Data > Export Data… while PageDown is pressed in
    the grid every 50 ms; then a third export cancelled from the task list once it shows: the
    task gone, the part file deleted and the cancelled notice within 200 ms plus one export
    step. The window within the scenario limits; the CSV holds every row, the NPY every field
    (read with ``np.load(mmap_mode="r")``)."""
    from tests.conftest import require_free_disk

    require_free_disk(tmp_path, E1_WRITE_BYTES, what="E1's exports", export=True)
    rig = make_rig()
    g = rig.grid()
    window = rig.window
    services = rig.services
    fid = rig.open(ci_file(fixtures, "big_table.h5"))
    g.show(fid, "/table")
    gc = g.controller
    started: list[Any] = []
    export = services.export
    real_start = export.start

    def start(file_id: int, spec: Any, *, label: str) -> int:
        started.append(spec)
        return int(real_start(file_id, spec, label=label))

    export.start = start  # type: ignore[method-assign]
    status = window.status()

    def export_to(path: Path, fmt: Literal["csv", "npy"]) -> None:
        action = window.registry.action("data.export")
        rig.wait(action.isEnabled)
        action.trigger()
        rig.wait(lambda: (d := window.export_dialog()) is not None and d.isVisible())
        dialog = window.export_dialog()
        assert dialog is not None
        dialog.set_scope("dataset")
        dialog.format_buttons[fmt].click()
        assert dialog.export_to(str(path)), (dialog.problem(), dialog.refusal_text())
        rig.wait(lambda: window.export_dialog() is None)

    def done(path: Path) -> Pred:
        prefix = f"Exported 262,144 rows to '{path.name}'"
        return lambda: (status.notice_text() or "").startswith(prefix)

    def page(_i: int) -> None:
        if window.export_dialog() is None:  # no key into a window a dialog blocks
            g.key(Qt.Key.Key_PageDown)

    csv_path, npy_path, cut_path = tmp_path / "t.csv", tmp_path / "t.npy", tmp_path / "cut.csv"
    pager = Ticker(E1_PAGE_MS, 10**6, page)
    try:
        with rig.measure("E1 export while browsing /table") as m:
            pager.start()
            t0 = time.perf_counter_ns()
            export_to(csv_path, "csv")
            rig.wait(done(csv_path))
            m.notes["CSV"] = (
                f"{_ms(time.perf_counter_ns(), t0):.0f} ms, {csv_path.stat().st_size:,} B"
            )
            # NPY needs fixed-size fields: hide `note` (variable-length strings, cut 1.3 #8)
            note = next(i for i, col in enumerate(gc.columns) if col.member_path == ("note",))
            g.controller.goto(GotoTarget(0, note))
            rig.wait(lambda: gc.layout.logical(gc.selection.current[1]) == note)
            g.grid.hide_current_column()
            rig.wait(lambda: gc.layout.visual(note) is None)
            t0 = time.perf_counter_ns()
            export_to(npy_path, "npy")
            rig.wait(done(npy_path))
            m.notes["NPY"] = (
                f"{_ms(time.perf_counter_ns(), t0):.0f} ms, {npy_path.stat().st_size:,} B"
            )
            # a third export, cancelled once its task is listed and its part file exists
            export_to(cut_path, "csv")
            spec = started[-1]
            part = Path(spec.part_path)
            tasks = services.tasks

            def listed() -> int | None:
                return next((t.task_id for t in tasks.tasks() if t.label == E1_TASK), None)

            rig.wait(lambda: listed() is not None and part.exists())
            task = listed()
            assert task is not None
            t_cancel = time.perf_counter_ns()
            tasks.cancel(task)
            gone = f"Export of '{cut_path.name}' cancelled."
            rig.wait(
                lambda: listed() is None and not part.exists() and status.notice_text() == gone
            )
            cancel_ms = _ms(time.perf_counter_ns(), t_cancel)
            m.notes["cancel: task gone, part file deleted, notice"] = f"{cancel_ms:.1f} ms"
            m.notes["pages"] = pager.i
            pager.timer.stop()
    finally:
        pager.timer.stop()
        dispose(pager)
        with contextlib.suppress(AttributeError):
            del export.start
    rig.check(m)
    rig.watch.record("e1", json.dumps(m.notes, default=str))
    assert cancel_ms <= ui_limit(EXPORT_CANCEL_MS) + EXPORT_STEP_MS, m.notes
    assert not cut_path.exists()
    assert not list(tmp_path.glob("*.tinyh5-part"))
    with csv_path.open(encoding="utf-8", newline="") as fh:
        lines = sum(1 for _row in csv.reader(fh))
    assert lines == E1_CSV_LINES, lines
    arr = np.load(npy_path, mmap_mode="r")
    try:
        assert arr.shape == (262_144,), arr.shape
        assert arr.dtype.names == ("id", "value", "flag", "kind", "code", "ts"), arr.dtype
        assert int(arr["id"][-1]) == int(arr["id"][0]) + 262_143
    finally:
        mm = getattr(arr, "_mmap", None)
        del arr
        if mm is not None:
            mm.close()
    for path in (csv_path, npy_path):
        path.unlink()
    assert rig.internal_errors() == []


# =============================================================================================
# Milestone 5b scenarios (M5b contract 8.3): F1 search while browsing, F2 the palette at
# 200,000 names, F3 a live budget change, F4 pandas tables
# =============================================================================================
#: F1: the queries, the tree's PageDown interval and the rounds of each part.
F1_QUERY: Final = "c00"
F1_STOP_QUERY: Final = "zzz"  #: matches nothing: the whole file is walked
F1_ZOO_QUERY: Final = "a"
F1_PAGE_MS: Final = 50
F1_ROUNDS: Final = 4
F1_STOPS: Final = 3
F1_ZOO_ROUNDS: Final = 2
#: Tries of one stop when the search ended before the Stop reached it.
F1_STOP_TRIES: Final = 10
#: F1's limits (8.3; ``ui_limit``): first results painted after Return, Stop to the child's
#: ``Cancelled`` and the pane's "stopped", a tree page requested while a search runs answered.
FIRST_RESULTS_MS: Final = 300.0
SEARCH_STOP_MS: Final = 200.0
SEARCH_PAGE_MS: Final = 150.0
#: Rule 70: at most this many appends of one search in any second.
APPENDS_PER_S: Final = 10
#: wide_group.h5 "c00" stops at the result cap (gate 2 (b): 11,261 links in 1,028 groups).
F1_CAP_LINKS: Final = 11_261
F1_CAP_GROUPS: Final = 1_028
#: F2: the queries typed at 80 ms per key, the first one at once after the first open.
F2_KEY_MS: Final = 80
F2_QUERIES: Final = ("c0001", "/g", "long")
#: F2's limits (8.3, 8.4): first results after each key, no turn of palette work longer.
PALETTE_FIRST_MS: Final = 50.0
PALETTE_TURN_MAX_MS: Final = 16.0
#: F3: the totals the dialog sets (MB as typed), the grid's PageDown interval and the limits.
F3_TOTALS_MB: Final = (2048, 256, 1024)
F3_PAGE_MS: Final = 50
F3_BETWEEN_MS: Final = 1_000
SET_TOTAL_MS: Final = 50.0
GAUGE_SHOWS_MS: Final = 1_200.0
WORKER_SHARE_MS: Final = 1_000.0
#: F4: each pandas key and the column plotted against its index (``/variants/tz_fixed`` has no
#: ``value``: its float64 ``b``, the wave 1-0 note; ``blocks_table``'s ``b2`` is an element of
#: its ``values_block_1``), the PageDown presses and the limits.
F4_TABLES: Final[tuple[tuple[str, str], ...]] = (
    ("/fixed", "value"),
    ("/table", "value"),
    ("/variants/tz_fixed", "b"),
    ("/variants/blocks_table", "b2"),
)
#: F4: each key's X, the frame's index as its source dataset (fixed format: ``axis1``; table
#: format: the ``table`` compound's ``index`` field) and member, named "index" (the fixture's
#: indexes have no name, the wave-4 review's finding 5).
F4_X: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    "/fixed": ("/fixed/axis1", ()),
    "/table": ("/table/table", ("index",)),
    "/variants/tz_fixed": ("/variants/tz_fixed/axis1", ()),
    "/variants/blocks_table": ("/variants/blocks_table/table", ("index",)),
}
F4_X_NAME: Final = "index"
F4_PAGE_MS: Final = 50
F4_PAGES: Final = 40
TABLE_TILES_MS: Final = 300.0
TABLE_PLOT_MS: Final = 1_000.0


def search_ready(rig: Rig) -> Any:
    """The window's Search Results pane, shown (View > Show Search Results)."""
    window = rig.window
    action = window.registry.action("view.search_results")
    if not action.isChecked():
        action.trigger()
    pane = window.search_pane()
    rig.wait(pane.isVisible)
    return pane


def select_in(rig: Rig, fid: int, path: str) -> None:
    """Select row ``path`` of file ``fid`` without waiting for the panes (a key may move the
    current row on at once), and wait until the current row is in that file."""
    rig.select(fid, path, wait=False)
    rig.wait(lambda: (ref := rig.view.current_ref()) is not None and ref.file_id == fid)


def search_ended(controller: Any) -> Pred:
    """The search ended (any phase but ``running``) and every hit received is appended."""
    return lambda: controller.state().phase != "running" and controller.pending() == 0


class ViewPaints(QObject):
    """Paints of a view's viewport: each ``Paint`` event schedules a 0 ms timer that stamps
    the end of the loop pass painting it (an upper bound of that paint's end)."""

    def __init__(self, viewport: Any, parent: QObject) -> None:
        super().__init__(parent)
        self.ends: list[int] = []
        self._viewport = viewport
        viewport.installEventFilter(self)

    def eventFilter(self, _obj: QObject, event: Any) -> bool:  # noqa: N802
        try:
            if event.type() == QEvent.Type.Paint:
                QTimer.singleShot(0, self, self._stamp)
        except Exception:  # never into Qt
            return False
        return False

    def _stamp(self) -> None:
        self.ends.append(time.perf_counter_ns())

    def first_after(self, since_ns: int) -> int | None:
        return next((t for t in self.ends if t >= since_ns), None)

    def close(self) -> None:
        with contextlib.suppress(RuntimeError):
            self._viewport.removeEventFilter(self)


@dataclass
class PageLog:
    """Tree pages: each ``BrowseService.request_page`` (time, group, start, the search's phase
    then), each ``PAGE`` the browse service sent to the worker (time, group, start) and each
    ``FlatTreeModel.pageApplied`` (time, group, start)."""

    requests: list[tuple[int, str, int, str]] = field(default_factory=list)
    to_worker: list[tuple[int, str, int]] = field(default_factory=list)
    applied: list[tuple[int, str, int]] = field(default_factory=list)

    def on_applied(self, event: tuple[Any, int, int]) -> None:
        ref, start, _count = event
        self.applied.append((time.perf_counter_ns(), str(ref.path), int(start)))

    def answers(self) -> list[tuple[str, int, str, float]]:
        """``(group, start, phase at the request, ms to its page)`` of every request a page
        answered; a request a newer one of the same group replaced before its page arrived is
        left out (the browse service cancels it)."""
        out: list[tuple[str, int, str, float]] = []
        for i, (t, group, start, phase) in enumerate(self.requests):
            answer = next(
                (a for a, g, s in self.applied if a >= t and g == group and s == start), None
            )
            later = next((r[0] for r in self.requests[i + 1 :] if r[1] == group), None)
            if answer is None or (later is not None and later < answer):
                assert later is not None, f"the page of {group} from {start:,} never arrived"
                continue
            out.append((group, start, phase, (answer - t) / 1e6))
        return out

    def routes(self) -> list[tuple[str, int, str, str]]:
        """``(group, start, phase at the request, "worker" | "io")`` of every request: "worker"
        when a ``PAGE`` of that group and start went to the worker at or after the request
        and before the next request of that group."""
        out: list[tuple[str, int, str, str]] = []
        for i, (t, group, start, phase) in enumerate(self.requests):
            later = next((r[0] for r in self.requests[i + 1 :] if r[1] == group), None)
            sent = any(
                w >= t and g == group and st == start and (later is None or w < later)
                for w, g, st in self.to_worker
            )
            out.append((group, start, phase, "worker" if sent else "io"))
        return out


def spy_pages(rig: Rig, controller: Any, monkeypatch: pytest.MonkeyPatch) -> PageLog:
    """Record the tree's page requests, the ``PAGE`` requests sent to the worker and the
    answers (:class:`PageLog`)."""
    log = PageLog()
    browse = rig.browse
    real = browse.request_page
    worker = rig.services.worker
    real_submit = worker.submit

    def submit(op: WOp, **kw: Any) -> Any:
        if op is WOp.PAGE:
            log.to_worker.append((time.perf_counter_ns(), str(kw["group"]), int(kw["start"])))
        return real_submit(op, **kw)

    monkeypatch.setattr(worker, "submit", submit)

    def request_page(
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        start: int,
        *,
        priority: Priority = Priority.VISIBLE,
    ) -> int:
        log.requests.append(
            (time.perf_counter_ns(), str(group), int(start), controller.state().phase)
        )
        return int(real(file_id, node_id, gen, group, start, priority=priority))

    monkeypatch.setattr(browse, "request_page", request_page)
    rig.model.pageApplied.connect(log.on_applied)
    return log


class ReplyLog:
    """Every reply of the worker, stamped when the UI thread handles it (the ``Cancelled`` of a
    stopped search included, which the client drops)."""

    def __init__(self, client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.client = client
        self.replies: dict[int, tuple[int, Any]] = {}
        original = client._on_reply

        def spy(epoch: int, reply: Any) -> None:
            self.replies.setdefault(reply.rid, (time.perf_counter_ns(), reply))
            original(epoch, reply)

        monkeypatch.setattr(client, "_on_reply", spy)

    def in_flight(self, rid: int) -> bool:
        """The client sent request ``rid`` to the child."""
        shared = self.client._shared
        with shared.lock:
            return rid in shared.sent


def appends_per_second(stamps: Sequence[int]) -> int:
    """The largest number of ``stamps`` (ns) in any half-open second."""
    best = 0
    j = 0
    for i, t in enumerate(stamps):
        while stamps[j] <= t - 1_000_000_000:
            j += 1
        best = max(best, i - j + 1)
    return best


@dataclass
class SearchRound:
    """One search of F1 through the pane: what it found and how fast it showed it."""

    query: str
    file_name: str
    phase: str
    stopped: str | None
    matches: int
    links: int
    groups: int
    rows: int
    lease: int
    first_ms: float | None
    appends: list[int]
    attributes: bool


def f1_round(
    rig: Rig, pane: Any, paints: ViewPaints, text: str, *, during: Callable[[], None] | None
) -> SearchRound:
    """Search ``text`` with the pane's field and Return; ``during`` runs right after the
    Return (a tree page while the search runs); wait for the end."""
    controller = pane.controller
    model = controller.model
    appends: list[int] = []

    def on_rows(*_args: object) -> None:
        appends.append(time.perf_counter_ns())

    pane.field.setText(text)
    model.rowsInserted.connect(on_rows)
    try:
        t0 = time.perf_counter_ns()
        QTest.keyClick(pane.field, Qt.Key.Key_Return)
        if during is not None:
            during()
        rig.wait(search_ended(controller))
        if model.rowCount() > 0:
            rig.wait(lambda: bool(appends) and paints.first_after(appends[0]) is not None)
    finally:
        model.rowsInserted.disconnect(on_rows)
    state = controller.state()
    painted = paints.first_after(appends[0]) if appends else None
    return SearchRound(
        text,
        state.file_name,
        str(state.phase),
        state.stopped,
        int(state.matches),
        int(state.links),
        int(state.groups),
        int(model.rowCount()),
        int(model.nbytes),
        None if painted is None else (painted - t0) / 1e6,
        appends,
        bool(state.attributes),
    )


def f1_stop(rig: Rig, pane: Any, replies: ReplyLog) -> tuple[float, float] | None:
    """A whole-file walk of :data:`F1_STOP_QUERY` stopped with the pane's Stop button once its
    request reached the child: ``(ms to the pane's "Search stopped", ms to the child's
    Cancelled on the UI thread)``, or None when the walk ended before the stop."""
    controller = pane.controller
    service = rig.services.search
    pane.field.setText(F1_STOP_QUERY)
    QTest.keyClick(pane.field, Qt.Key.Key_Return)
    running = service._search
    if running is None or running.rid <= 0:
        rig.wait(search_ended(controller))
        return None
    rid = int(running.rid)
    rig.wait(lambda: replies.in_flight(rid) or rid in replies.replies)
    if controller.state().phase != "running" or rid in replies.replies:
        rig.wait(search_ended(controller))
        return None
    t0 = time.perf_counter_ns()
    pane.stop_button.click()
    rig.wait(lambda: pane.title.text().startswith("Search stopped"))
    t_ui = time.perf_counter_ns()
    rig.wait(lambda: rid in replies.replies)
    t_reply, reply = replies.replies[rid]
    if reply.ok:  # the walk ended in the child before the cancel arrived
        return None
    assert reply.error is not None, reply
    assert reply.error.kind == "Cancelled", reply.error
    assert controller.state().phase == "stopped", controller.state()
    return (t_ui - t0) / 1e6, (t_reply - t0) / 1e6


def test_f1_search_while_browsing(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 (8.3): with PageDown pressed in the tree every 50 ms, wide_group.h5 is searched for
    "c00" four times (each stops at the 10,000-result cap; a page of ``/wide`` is requested
    right after each Return, and ``PageRouter(max_hold_ms=0)`` sends every page past the first
    to the worker, so it waits in the worker's queue behind the running search: rule 67 (a)
    end to end, asserted by the PAGE requests the worker was sent), a whole-file walk
    is stopped three times with the pane's Stop button, then zoo.h5 is searched twice for "a"
    with attribute names matched. First results painted within ``ui_limit(300)`` ms of Return;
    at most 10 appends of one search in any second (rule 70); Stop shows "Search stopped" and
    the child's ``Cancelled`` reaches the UI thread within ``ui_limit(200)`` ms; every tree
    page requested while a search runs answered within ``ui_limit(150)`` ms (all others are
    reported); the window within the scenario limits; the worker never restarted."""
    rig = make_rig(router=PageRouter(max_hold_ms=0))
    window = rig.window
    wide = rig.open(ci_file(fixtures, "wide_group.h5"))
    zoo = rig.open(ci_file(fixtures, "zoo.h5"))
    pane = search_ready(rig)
    controller = pane.controller
    node = rig.expand(wide, "/wide")
    rig.select(wide, join("/wide", node.names[0]))
    pages = spy_pages(rig, controller, monkeypatch)
    replies = ReplyLog(rig.services.worker, monkeypatch)
    paints = ViewPaints(pane.list.viewport(), window)
    pid = rig.services.worker.pid
    view = rig.view
    pager = Ticker(F1_PAGE_MS, 10**6, lambda _i: QTest.keyClick(view, Qt.Key.Key_PageDown))
    rounds: list[SearchRound] = []
    stops: list[tuple[float, float]] = []
    zoo_rounds: list[SearchRound] = []
    try:
        with rig.measure("F1 search while browsing") as m:
            pager.start()
            for k in range(F1_ROUNDS):
                base = 1_000 + 2_000 * k
                # the search walks the selected row's file: a row of /wide (the last round's
                # page moved the tree's window, and the current row with it)
                rig.wait(lambda: not node.pending and bool(node.names))
                select_in(rig, wide, join("/wide", node.names[0]))
                rounds.append(
                    f1_round(
                        rig,
                        pane,
                        paints,
                        F1_QUERY,
                        during=lambda base=base: rig.model.rebase(node, base),  # type: ignore[misc]
                    )
                )
                rig.qtbot.wait(150)  # browsing between two searches
            tries = 0
            rig.wait(lambda: not node.pending and bool(node.names))
            while len(stops) < F1_STOPS:
                select_in(rig, wide, join("/wide", node.names[0]))
                tries += 1
                assert tries <= F1_STOP_TRIES, f"the walk kept ending before the stop: {stops}"
                got = f1_stop(rig, pane, replies)
                if got is not None:
                    stops.append(got)
            # zoo.h5's row: the tree keeps paging down inside zoo.h5, the last file
            select_in(rig, zoo, "/")
            pane.attr_names_action.setChecked(True)
            for _ in range(F1_ZOO_ROUNDS):
                zoo_rounds.append(f1_round(rig, pane, paints, F1_ZOO_QUERY, during=None))
                rig.qtbot.wait(150)
            searched = [*rounds, *zoo_rounds]
            firsts = [r.first_ms for r in searched if r.first_ms is not None]
            answered = pages.answers()
            during = [ms for _g, _s, phase, ms in answered if phase == "running"]
            routed = pages.routes()
            m.notes["c00 rounds"] = [
                (r.matches, r.links, r.groups, r.stopped, f"{r.lease:,} B") for r in rounds
            ]
            m.notes["zoo rounds"] = [(r.matches, r.links, r.groups, r.stopped) for r in zoo_rounds]
            m.notes["first results painted"] = _note_ms(firsts)
            m.notes["stop: pane stopped"] = _note_ms([ui for ui, _r in stops])
            m.notes["stop: child's Cancelled"] = _note_ms([r for _ui, r in stops])
            m.notes["tree pages while a search ran"] = _note_ms(during)
            m.notes["every tree page"] = _note_ms([ms for *_rest, ms in answered])
            m.notes["tree pages sent to the worker (while a search ran / all)"] = (
                sum(1 for *_r, phase, route in routed if route == "worker" and phase == "running"),
                sum(1 for *_r, route in routed if route == "worker"),
            )
            m.notes["appends per second (max over searches)"] = max(
                appends_per_second(r.appends) for r in searched
            )
    finally:
        pager.timer.stop()
        presses = pager.i
        dispose(pager)
        paints.close()
        with contextlib.suppress(RuntimeError, TypeError):
            rig.model.pageApplied.disconnect(pages.on_applied)
    m.notes["PageDown presses"] = presses  # the tree is paged until the window ends
    rig.check(m)
    rig.watch.record("f1", json.dumps(m.notes, default=str))
    for r in rounds:  # the 10,000-result cap of 5.1, inside the 8 MiB lease
        assert r.file_name == "wide_group.h5", r
        assert (r.phase, r.stopped, r.rows) == ("done", "results", SEARCH_MAX_RESULTS), r
        assert (r.links, r.groups) == (F1_CAP_LINKS, F1_CAP_GROUPS), r
        assert 0 < r.lease <= SEARCH_RESULT_MAX_BYTES, r
    for r in zoo_rounds:
        assert (r.file_name, r.phase, r.stopped, r.attributes) == ("zoo.h5", "done", None, True)
        assert r.rows == r.matches > 0, r
    assert zoo_rounds[0].matches == zoo_rounds[1].matches, zoo_rounds
    for r in searched:
        assert r.first_ms is not None, r
        assert r.first_ms <= ui_limit(FIRST_RESULTS_MS), m.notes
        assert appends_per_second(r.appends) <= APPENDS_PER_S, (r.query, r.appends)
    for ui_ms, reply_ms in stops:
        assert ui_ms <= ui_limit(SEARCH_STOP_MS), m.notes
        assert reply_ms <= ui_limit(SEARCH_STOP_MS), m.notes
    assert len(during) >= F1_ROUNDS // 2, ("too few pages were asked while a search ran", answered)
    # rule 67 (a) end to end: every page asked at a non-zero offset while a search ran went to
    # the worker, which the search was keeping busy
    running = [(g, st, route) for g, st, phase, route in routed if phase == "running" and st > 0]
    assert len(running) >= F1_ROUNDS // 2, routed
    assert all(route == "worker" for _g, _st, route in running), routed
    assert max(during) <= ui_limit(SEARCH_PAGE_MS), m.notes
    assert presses >= 50, "the tree was hardly browsed"
    assert rig.services.worker.pid == pid, "the worker restarted"
    assert rig.internal_errors() == []


# ---------------------------------------------------------------------------------------------
# F2 the palette at 200,000 names
# ---------------------------------------------------------------------------------------------
class PaletteLog(QObject):
    """When the palette's results list was reset (its first results and every update after),
    and the matches of each query's finished ranking."""

    def __init__(self, palette: Any, parent: QObject) -> None:
        super().__init__(parent)
        self.palette = palette
        self.resets: list[int] = []
        self.keys: list[tuple[int, str]] = []  #: (time, the field's text after the key)
        self._model = palette.results_view().model()
        self._model.modelReset.connect(self._on_reset)

    def _on_reset(self) -> None:
        self.resets.append(time.perf_counter_ns())

    def key(self, ch: str) -> None:
        t = time.perf_counter_ns()
        QTest.keyClicks(self.palette.field(), ch)
        self.keys.append((t, self.palette.field().text()))

    def first_results_ms(self) -> list[tuple[str, float | None]]:
        """Per key: the text then and ms to the first reset after it (before the next key)."""
        out: list[tuple[str, float | None]] = []
        for i, (t, text) in enumerate(self.keys):
            nxt = self.keys[i + 1][0] if i + 1 < len(self.keys) else None
            first = next((r for r in self.resets if r >= t and (nxt is None or r < nxt)), None)
            out.append((text, None if first is None else (first - t) / 1e6))
        return out

    def object_matches(self) -> int:
        scan = self.palette._scan
        assert scan is not None, "no ranking ran"
        assert scan.done, "the ranking has not ended"
        return int(scan.matches - scan.command_matches)

    def close(self) -> None:
        with contextlib.suppress(RuntimeError, TypeError):
            self._model.modelReset.disconnect(self._on_reset)


def palette_oracle(model: FlatTreeModel, text: str) -> int:
    """Brute force: how many names the tree holds match ``text`` (3.4 #3's texts)."""
    from tinyh5.services.fuzzy import fuzzy_score, name_text, path_score, path_tail
    from tinyh5.services.palette_types import PaletteQuery

    query = PaletteQuery.parse(text)
    q = query.folded
    count = 0
    for node, names in model.loaded_names():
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


def test_f2_palette_at_200000_names(make_rig: Callable[..., Rig], names_file: NamesFile) -> None:
    """F2 (8.3): a tmp file whose two groups of 100,000 links are both loaded in the tree, plus
    2,000 names of 1,000 characters; ⌘K, then "c0001" typed at once (its first key right after
    the open, while the masks are still building: asserted at that key) and on at 80 ms per
    key, then "/g" (path mode) and "long": the first results within
    ``ui_limit(50)`` ms of each key, no turn of palette work over ``ui_limit(16)`` ms, every
    ranking's match count equal to a brute-force count over the names the tree holds; the
    window within the scenario limits."""
    rig = make_rig()
    window = rig.window
    fid = rig.open(names_file.path)
    for group in (*names_file.groups, names_file.long_group):
        node = rig.expand(fid, group)
        rig.page_all(node)
        assert not node.budget_stopped, f"{group}: the tree stopped for memory"
        assert node.exhausted, group
        want = names_file.long_links if group == names_file.long_group else names_file.group_links
        assert len(node.names) == want, (group, len(node.names))
    loaded = rig.model.loaded_rows
    assert loaded >= names_file.names, loaded
    palette = window.command_palette()
    objects = window.palette_objects()
    window.activateWindow()
    rig.wait(window.isActiveWindow)
    view = rig.view
    view.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.wait(view.hasFocus)
    log = PaletteLog(palette, window)
    shortcut = window.registry.action("view.command_palette").shortcut()
    matches: dict[str, int] = {}
    built_at_first_key: bool | None = None
    turns_before = len(palette.turn_trace())
    try:
        with rig.measure("F2 palette at 200,000 names") as m:
            QTest.keySequence(view, shortcut)
            rig.wait(palette.is_open)
            for n, text in enumerate(F2_QUERIES):
                if n:
                    palette.field().clear()
                rest = text
                if n == 0:  # typed at once after the first open (8.3): the masks still building
                    built_at_first_key = bool(objects.complete)
                    log.key(text[0])
                    rest = text[1:]
                keys = Ticker(F2_KEY_MS, len(rest), lambda i, rest=rest: log.key(rest[i]))  # type: ignore[misc]
                keys.start()
                keys.wait(rig.qtbot)
                dispose(keys)
                rig.wait(lambda: not palette.scanning())
                matches[text] = log.object_matches()
            QTest.keyClick(palette.field(), Qt.Key.Key_Escape)
            rig.wait(lambda: not palette.is_open())
            turns = palette.turn_trace()[turns_before:]
            firsts = log.first_results_ms()
            m.notes["names loaded"] = loaded
            m.notes["masks complete at the first key"] = built_at_first_key
            m.notes["first results per key (ms)"] = [
                (t, None if ms is None else round(ms, 1)) for t, ms in firsts
            ]
            m.notes["turns"] = (
                f"n {len(turns)}, median {statistics.median(turns):.2f} ms, max {max(turns):.2f} ms"
            )
            m.notes["matches"] = matches
    finally:
        log.close()
    rig.check(m)
    rig.watch.record("f2", json.dumps(m.notes, default=str))
    assert built_at_first_key is False, "the masks were built before the first key"
    assert len(firsts) == sum(len(q) for q in F2_QUERIES), firsts
    for text, ms in firsts:
        assert ms is not None, (text, m.notes)
        assert ms <= ui_limit(PALETTE_FIRST_MS), (text, m.notes)
    assert max(turns) <= ui_limit(PALETTE_TURN_MAX_MS), m.notes
    for text, got in matches.items():  # nothing missed, nothing stale
        assert got == palette_oracle(rig.model, text), (text, got)
    assert matches["long"] >= names_file.long_links, matches
    assert matches["/g"] >= len(names_file.groups) * names_file.group_links, matches
    assert rig.internal_errors() == []


# ---------------------------------------------------------------------------------------------
# F3 a live budget change
# ---------------------------------------------------------------------------------------------
def worker_budget_total(rig: Rig) -> int:
    """The worker's ``budget_total`` from a PING."""
    got: list[Any] = []
    rig.services.worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got.append)
    rig.wait(lambda: bool(got))
    assert got[0].ok, got[0]
    return int(got[0].value["budget_total"])


def test_f3_live_budget_change(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3 (8.3): big_table's grid with PageDown every 50 ms while the Settings dialog's
    Memory field sets 2 GiB, 256 MiB, then 1 GiB (typed in MB, Return): each
    ``MemoryBudget.set_total`` within ``ui_limit(50)`` ms on the UI thread, the gauge shows
    each total within 1.2 s and the worker's PING ``budget_total`` equals the worker share
    within 1 s of the Return; the block cache within its new limit after 256 MiB; the window
    within the scenario limits."""
    from PySide6.QtWidgets import QSpinBox

    from tinyh5.core.budget import BLOCK_CACHE, WORKER

    rig = make_rig()
    window = rig.window
    budget = rig.budget
    g = rig.grid()
    fid = rig.open(ci_file(fixtures, "big_table.h5"))
    g.show(fid, "/table")
    for _ in range(20):  # tiles in the block cache before the change
        g.key(Qt.Key.Key_PageDown)
        g.settle()
    calls: list[tuple[int, float]] = []
    real = budget.set_total

    def timed(total: int) -> None:
        t0 = time.perf_counter()
        real(total)
        calls.append((int(total), (time.perf_counter() - t0) * 1000))

    monkeypatch.setattr(budget, "set_total", timed)
    gauge = window.status().gauge()
    pager = Ticker(F3_PAGE_MS, 10**6, lambda _i: g.key(Qt.Key.Key_PageDown))
    results: list[dict[str, Any]] = []
    cache_before = int(budget.used(BLOCK_CACHE))
    try:
        with rig.measure("F3 live budget change") as m:
            pager.start()
            window.registry.action("edit.settings").trigger()
            rig.wait(lambda: (d := window.settings_dialog()) is not None and d.isVisible())
            dialog = window.settings_dialog()
            assert dialog is not None
            dialog.show_page("memory")
            dialog.activateWindow()
            rig.wait(dialog.isActiveWindow)
            spin = dialog.findChild(QSpinBox, "budgetSpin")
            assert spin is not None
            for mb in F3_TOTALS_MB:
                total = mb * MiB
                spin.setFocus(Qt.FocusReason.OtherFocusReason)
                rig.wait(spin.hasFocus)
                spin.lineEdit().selectAll()
                QTest.keyClicks(spin, str(mb))
                t0 = time.perf_counter()
                QTest.keyClick(spin, Qt.Key.Key_Return)
                rig.wait(lambda total=total: budget.total == total)  # type: ignore[misc]
                rig.wait(
                    lambda total=total: (s := gauge.snapshot()) is not None and s.total == total  # type: ignore[misc]
                )
                gauge_ms = (time.perf_counter() - t0) * 1000
                rig.wait(lambda: worker_budget_total(rig) == budget.limit(WORKER))
                worker_ms = (time.perf_counter() - t0) * 1000
                block = (int(budget.used(BLOCK_CACHE)), int(budget.limit(BLOCK_CACHE)))
                results.append(
                    {"total_mb": mb, "gauge_ms": gauge_ms, "worker_ms": worker_ms, "block": block}
                )
                rig.qtbot.wait(F3_BETWEEN_MS)  # browsing at the new total
            dialog.close()
            m.notes["set_total (MB, ms)"] = [(t // MiB, round(ms, 2)) for t, ms in calls]
            m.notes["gauge shows the total (ms)"] = [round(r["gauge_ms"], 1) for r in results]
            m.notes["worker share by PING (ms)"] = [round(r["worker_ms"], 1) for r in results]
            m.notes["block cache used / limit after each"] = [r["block"] for r in results]
            m.notes["block cache before"] = f"{cache_before:,} B"
    finally:
        pager.timer.stop()
        presses, failure = pager.i, pager.failure
        dispose(pager)
    m.notes["PageDown presses"] = presses  # the grid is paged until the window ends
    rig.check(m)
    rig.watch.record("f3", json.dumps(m.notes, default=str))
    assert failure is None, failure
    assert presses >= 50, "the grid was hardly browsed"
    assert [t for t, _ms in calls] == [mb * MiB for mb in F3_TOTALS_MB], calls
    for _total, ms in calls:
        assert ms <= ui_limit(SET_TOTAL_MS), m.notes
    for r in results:
        assert r["gauge_ms"] <= GAUGE_SHOWS_MS, m.notes
        assert r["worker_ms"] <= WORKER_SHARE_MS, m.notes
    used, limit_ = results[1]["block"]  # 256 MiB: the cache trims through its listener
    assert used <= limit_, m.notes
    assert rig.settings.budget_bytes() == F3_TOTALS_MB[-1] * MiB
    assert rig.internal_errors() == []


# ---------------------------------------------------------------------------------------------
# F4 pandas tables
# ---------------------------------------------------------------------------------------------
def holds_nul(value: object, depth: int = 0) -> bool:
    """Whether a ``str`` or ``bytes`` inside ``value`` (dataclass fields, containers) holds a
    NUL, the separator of a table target (rule 64)."""
    if depth > 12:
        return False
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, bytes):
        return b"\x00" in value
    if isinstance(value, np.ndarray):
        return False
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(
            holds_nul(getattr(value, f.name, None), depth + 1) for f in dataclasses.fields(value)
        )
    if isinstance(value, dict):
        return any(holds_nul(k, depth + 1) or holds_nul(v, depth + 1) for k, v in value.items())
    if isinstance(value, tuple | list | set | frozenset):
        return any(holds_nul(v, depth + 1) for v in value)
    return False


def plot_has_data(c: Any) -> bool:
    """The plot's chart has something to draw (a line or scatter series' points, a histogram
    or a density)."""
    chart = c.chart
    if chart == "histogram":
        return c.histogram() is not None
    if chart == "density":
        return c.density() is not None
    series = range(len(c.styles))
    if chart == "scatter":
        return any((pts := c.scatter(i)) is not None and pts[0].shape[0] > 0 for i in series)
    return any((d := c.drawn(i)) is not None and d.x.shape[0] > 0 for i in series)


class FirstPlotPaint(QObject):
    """When the plot first had something to draw (``pointsChanged`` after the panel's own
    slot) and the end of the first plot frame painted from then on."""

    def __init__(self, panel: Any, parent: QObject) -> None:
        super().__init__(parent)
        self.panel = panel
        self.data_ns: int | None = None
        panel.controller.pointsChanged.connect(self._on_points)

    def reset(self) -> None:
        self.data_ns = None

    def _on_points(self, _series: object) -> None:
        if self.data_ns is None and plot_has_data(self.panel.controller):
            self.data_ns = time.perf_counter_ns()

    def painted_ns(self) -> int | None:
        since = self.data_ns
        if since is None:
            return None
        for part, start, ms in self.panel.paint_trace.entries():
            if part == "plot" and start >= since:
                return int(start + ms * 1e6)
        return None

    def close(self) -> None:
        with contextlib.suppress(RuntimeError, TypeError):
            self.panel.controller.pointsChanged.disconnect(self._on_points)


def test_f4_pandas_tables(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 (8.3): pandas_store.h5 ``/fixed``, ``/table``, ``/variants/tz_fixed`` and
    ``/variants/blocks_table`` selected in the tree (each key's group shows its table): the
    first tiles within ``ui_limit(300)`` ms of the selection; PageDown ×40 every 50 ms; Go to
    Row 50 %; then Plot of ``value`` (``b`` on ``tz_fixed``, the values-block element ``b2`` on
    ``blocks_table``) against the index: its first painted frame within ``ui_limit(1000)`` ms
    of the action, the series named by the table's column, the X the frame's index (its source
    dataset); no ``ScanSpec`` built in this process names a table target; the window within the
    scenario limits."""
    from tinyh5.core.adapters import TABLE_SEP, table_target
    from tinyh5.services.plot_types import ScanSpec

    scans: list[Any] = []
    real_post_init = ScanSpec.__post_init__

    def recording_post_init(spec: ScanSpec) -> None:
        real_post_init(spec)
        scans.append(spec)

    monkeypatch.setattr(ScanSpec, "__post_init__", recording_post_init)
    rig = make_rig(plot_ready=True)
    window = rig.window
    g = rig.grid()
    fid = rig.open(ci_file(fixtures, "pandas_store.h5"))
    plot_panel = window.plot_panel()
    first_paint = FirstPlotPaint(plot_panel, window)
    rows: dict[str, Any] = {}
    try:
        with rig.measure("F4 pandas tables") as m:
            for key, column in F4_TABLES:
                target = table_target(key)
                if window.center().page() != "data" and window.table_shown() is not None:
                    window.registry.action("view.center_data").trigger()
                    rig.wait(lambda: window.center().page() == "data")
                clock = g.clock()
                t0 = time.perf_counter_ns()
                window.navigation().go(fid, key)
                clock.start(t0)
                rig.wait(g.shown(fid, target))
                rig.wait(clock.ready)
                tiles_ms = clock.ms
                clock.close()
                dispose(clock)
                c = g.controller
                assert c.phase == "ready", (key, c.phase)
                pager = Ticker(F4_PAGE_MS, F4_PAGES, lambda _i: g.key(Qt.Key.Key_PageDown))
                pager.start()
                pager.wait(rig.qtbot)
                dispose(pager)
                g.settle()
                total = int(c.rows.count)
                names = [spec.name for spec in c.columns]
                logical = names.index(column)
                jump = g.clock()
                t1 = time.perf_counter_ns()
                c.goto(GotoTarget(total // 2, logical))
                jump.start(t1)
                rig.wait(jump.ready)
                jump_ms = jump.ms
                jump.close()
                dispose(jump)
                assert c.selection.current[0] == total // 2, (key, c.selection.current)
                g.grid.cells.setFocus(Qt.FocusReason.OtherFocusReason)
                rig.wait(g.grid.cells.hasFocus)
                first_paint.reset()
                action = window.registry.action("plot.plot")
                rig.wait(action.isEnabled)
                t2 = time.perf_counter_ns()
                action.trigger()
                rig.wait(
                    lambda target=target: (  # type: ignore[misc]
                        window.center().page() == "plot"
                        and plot_panel.current() == (fid, target)
                        and first_paint.painted_ns() is not None
                    )
                )
                painted = first_paint.painted_ns()
                assert painted is not None
                spec = plot_panel.controller.spec
                rows[key] = {
                    "tiles_ms": round(tiles_ms, 1),
                    "rows": total,
                    "go_to_row_ms": round(jump_ms, 1),
                    "plot_ms": round((painted - t2) / 1e6, 1),
                    "series": None if spec is None else [y.name for y in spec.ys],
                    "x": None if spec is None or spec.x is None else spec.x.path,
                    "x_member": None if spec is None or spec.x is None else list(spec.x.member),
                    "x_name": None if spec is None or spec.x is None else spec.x.name,
                    "y_paths": None if spec is None else [y.path for y in spec.ys],
                    "elements": None if spec is None else [y.element for y in spec.ys],
                }
            m.notes.update(rows)
    finally:
        first_paint.close()
    rig.check(m)
    rig.watch.record("f4", json.dumps(m.notes, default=str))
    for key, column in F4_TABLES:
        r = rows[key]
        assert r["tiles_ms"] <= ui_limit(TABLE_TILES_MS), (key, r)
        assert r["plot_ms"] <= ui_limit(TABLE_PLOT_MS), (key, r)
        assert r["series"] == [column], (key, r)
        x_path, x_member = F4_X[key]  # the frame's index, through its source dataset
        assert (r["x"], r["x_member"], r["x_name"]) == (x_path, list(x_member), F4_X_NAME), (
            key,
            r,
        )
        assert all(TABLE_SEP not in p for p in [r["x"], *r["y_paths"]]), (key, r)
        assert r["rows"] > 0, (key, r)
    blocks = rows["/variants/blocks_table"]  # b2: element 1 of values_block_1 (4.1.5)
    assert (blocks["y_paths"], blocks["elements"]) == (["/variants/blocks_table/table"], [1])
    assert not [s for s in scans if holds_nul(s)], "a ScanSpec named a table target"
    assert rig.internal_errors() == []

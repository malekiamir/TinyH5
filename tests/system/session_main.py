"""The scripted memory session (contract 8.6), run in a fresh interpreter.

``python -m tests.system.session_main --out FILE --fixtures DIR --work DIR [--jumps 500]
[--seed 101] [--budget-mib 256] [--plot-column FILE:PATH]`` with the repository as the
working directory (so ``tests`` imports, also in the spawned worker for its
``TINYH5_CHILD_HOOK``). The parent
(``tests/system/test_memory_session.py``, and ``test_session_command.py`` with 3 jumps) builds
that command and its environment with :func:`session_argv` and :func:`session_env` and asserts
on the JSON written to ``--out``.

The child runs the real ``MainWindow`` on the real services (``app.build_services``: thread-mode
I/O, the spawned worker) offscreen with ``MemoryBudget(256 MiB)``, the read-path guard in this
process and, through ``TINYH5_CHILD_HOOK``, in the worker. Every step goes through the window:
tree navigation, ``CenterStack``, ``GridPanel``, ``GridController``, ``GridService``, the I/O
thread.

* **Baseline**, per process (UI, worker): the window shown, the worker ready, a 300 ms warm-up
  with both fonts painted, ``gc.collect()`` + ``gc.freeze()``, before any file opens; on Linux
  the peak counters start again there (``clear_refs``, :mod:`tests.system.peakmem`).
* **Steps** (:data:`STEPS`, an extensible list: Milestone 5 appends its own): show the six
  datasets of G3 once; :data:`JUMPS` random jumps (seeded, random row **and** column) round-robin
  over them, each after a switch to its dataset through the tree, each waiting for "viewport
  filled" or the designed error state; then the last row and last column of each dataset.
* **Plot steps** (M4 contract 8.6, :data:`PLOT_STEPS`), at a 1200 × 800 window (the window is
  resized when they start: at the session's own size on the 800 px offscreen screen the plot
  area is 96 px wide, which caps a histogram at 50 bins; the M3 steps before keep their size):
  "plot 3 columns full-range" (big_table ``/table``, the headers of :data:`PLOT_COLUMNS`
  selected as Ctrl/⌘-clicks select them, ``plot.plot_selected``, wait for phase "ready" with the
  scan complete), "zoom 20x" (10 wheel notches at the plot centre, wait until every series is
  drawn exactly), "build a histogram" (:data:`HIST_FIELD` as the current series, Histogram,
  100 bins, wait for the exact snapshot), "plot a 10^9-point column" (:data:`SERIES_1E9`, wait
  for complete, zoom 20x, wait exact, then switch to :data:`LEAVE_TO`, whose plot needs no
  worker, and wait until the worker's step jobs are gone, at most :data:`LEAVE_WAIT_S`).
  ``--plot-column FILE:PATH`` appends "plot a column scanned in the worker" (``measure_m4``).
  Per plot step the JSON's ``plot`` list holds the phases, waits, status text, the
  ``plot_buffers`` peak, the worker's used bytes (the parent's mirror: max and end), the
  worker's ``files_open`` (from its progress messages), every budget refusal in this process
  (per account) and every ``PlotService.failed``. pyqtgraph is imported
  (``PlotRuntime.ensure_ready()``) before the baseline: its +24 MB belong to it [TS7].
* **Milestone 5a steps** (M5a contract 8.6, :data:`M5A_STEPS`, recorded in the same ``plot``
  list with the same budget, refusal and failure records, the image's, statistics' and export's
  failures included): "export 1 GB to CSV" (the Data tab of :data:`SERIES_1E9`, Data > Export
  Data…, CSV, rows 0 to ``--export-rows`` − 1 (default :data:`EXPORT_ROWS`: 1,037,615,190
  bytes [EX2]) with row numbers and column names into the work folder; the done notice waited
  for, the file's size and header recorded and the file deleted at once, also in a
  ``finally``; it runs only when the work folder's volume has :func:`export_free_needed` free,
  else the step records ``skipped`` with the free space; the worker's footprint is sampled
  through the export), "image overview and zoom" (the Image tab of :data:`IMAGE_SPARSE` built
  complete, then the view at :data:`IMAGE_ZOOM` data pixels per device pixel around written
  chunk :data:`IMAGE_CHUNK`, waiting for the detail) and "column statistics" (big_table
  ``/table``, the columns :data:`PLOT_COLUMNS` selected, View > Show Column Statistics,
  waiting until every row is exact).
* **Milestone 5b steps** (M5b contract 8.6, :data:`M5B_STEPS`, recorded in the same ``plot``
  list with the same budget, refusal and failure records): "search whole file" (the worker's
  used bytes by PING, :data:`SEARCH_FILE` opened through the open controller, its file row
  selected, :data:`SEARCH_TEXT` typed into the Search Results pane and Return, waited to its
  end at the 10,000-result cap; the pane's lease after every append, the search's links,
  groups and elapsed time; then the file closed and the worker's used bytes by PING again once
  it holds no more files than before: the search's lease in the child is gone) and "pandas
  table" (:data:`TABLE_FILE`'s key :data:`TABLE_KEY` on the Data tab, its first tiles timed,
  PageDown × :data:`TABLE_PAGES`, its column :data:`TABLE_COLUMN` plotted against the frame's
  index with Plot, waited until the plot's first frame painted). The parent also checks that
  the worker's footprint at the end is at most its footprint after step 1 plus
  :data:`WORKER_GROWTH_MAX` (3.10: a miss reopens idle-worker recycling).
* **Peaks**, read from the OS per process at the end while both live: macOS
  ``ri_lifetime_max_phys_footprint``, Linux ``VmHWM``, Windows ``peak_wset`` [TS3]. No sampling
  thread (a third GIL-active thread raised UI stalls [G13]).
* An ``EventLoopWatchdog`` at 5 ms measures the steps (PROMPT 7 measures responsiveness during
  the scripted session); its max gap and p99* go into the JSON (with the first 20 stalls and the
  20 longest, each named by its step; stalls list the grid's and the plot's paints and the UI
  thread's deliveries of I/O results), as do the
  cgroup v2 memory files
  on Linux (``memory.max``, ``memory.peak``, ``memory.events``), the worker's pid and states,
  the budget's peaks and every ``ERROR`` record of a ``tinyh5`` logger.
* After 0.1.0 the watchdog's stalls also say what held them, as in the responsiveness tests:
  its ``diagnostics`` (the garbage collector's passes, the I/O thread's share) first, and last
  what ``tests.timing.StallSampler`` saw (:func:`watchdog_result`): how late its thread woke
  and the UI thread's CPU time over the stall. It reads no UI stack here (``stacks=False``):
  with stacks, this child crashed once in a plot paint (CI run 27, a bus error in pyqtgraph's
  ``drawPath``), and reading another thread's frames is the one thing the sampler does that
  can reach a paint's objects (CI run 10). CI's Windows session missed its gap limit twice in
  a row with almost no UI work in the stall (CI runs 24 and 26: 682 ms in the CSV export, 625
  ms in the plot's scan of ``/table``); these tell a UI thread that waited for the GIL from a
  process the runner did not run. The sampler is the one thread more: it wakes every 10 ms for
  a few microseconds of work, as in every responsiveness scenario. Two processes more
  (``tests.timing.Heartbeat``) run through the steps, too: a real-time one, and an ordinary one
  it asks every 10 ms, whose late answers tell that processes like this one competed for the CPU
  (``Heartbeat`` says how to read them). CI's macOS session stalled for 301 ms with the sampler
  on time and 2 ms of UI CPU (CI run 34): the UI thread waited, or got no CPU. The peaks do not
  count the two processes (they are read per process); a cgroup's memory does.

Spawn re-imports this module in the worker as ``__mp_main__``: everything that imports Qt,
NumPy or h5py stays inside :func:`main` (the worker must load no Qt).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import math
import os
import random
import statistics
import sys
import time
import traceback
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "BUDGET_MIB",
    "DATASETS",
    "EXPORT_BYTES",
    "EXPORT_ROWS",
    "EXPORT_WORKER_GROWTH_MAX",
    "HIST_FIELD",
    "IMAGE_CHUNK",
    "IMAGE_SPARSE",
    "IMAGE_ZOOM",
    "JUMPS",
    "LIMIT_FACTOR",
    "M5A_STEPS",
    "M5B_STEPS",
    "PLOT_COLUMNS",
    "PLOT_STEPS",
    "REQUIRE_EXPORT_ENV",
    "SEARCH_FILE",
    "SEARCH_TEXT",
    "SEED",
    "SERIES_1E9",
    "STEPS",
    "TABLE_COLUMN",
    "TABLE_FILE",
    "TABLE_KEY",
    "TABLE_PAGES",
    "WORKER_GROWTH_MAX",
    "export_free_needed",
    "main",
    "session_argv",
    "session_env",
    "watchdog_result",
]

REPO: Final = Path(__file__).resolve().parents[2]
MODULE: Final = "tests.system.session_main"
#: The session's budget and the pass factor (8.6: Σ peaks ≤ Σ baselines + 1.15 × budget).
BUDGET_MIB: Final = 256
LIMIT_FACTOR: Final = 1.15
JUMPS: Final = 500
SEED: Final = 101
#: G3's six datasets (8.4), as (fixture file, dataset path). At 256 MiB ``/bigchunk_128m`` is
#: the designed error state ("Chunk too large for memory budget (128 MB chunk, 256 MB budget)").
DATASETS: Final[tuple[tuple[str, str], ...]] = (
    ("huge_sparse.h5", "/sparse"),
    ("huge_contig.h5", "/contig_2d_400g"),
    ("huge_contig.h5", "/contig_200g"),
    ("big_table.h5", "/table"),
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("huge_sparse.h5", "/bigchunk_128m"),
)
#: Longest wait for one step (a dataset shown, a jump filled).
STEP_TIMEOUT_S: Final = 60.0
WATCHDOG_MS: Final = 5
STALL_MS: Final = 40.0
WARMUP_S: Final = 0.3
#: Memory samples during the jumps: every this many jumps.
SAMPLE_EVERY: Final = 25
#: The environment the parent gives the child: the read-path guard in the worker, no re-exec.
CHILD_HOOK_ENV: Final = "TINYH5_CHILD_HOOK"
CHILD_HOOK: Final = "tests.guard:install"
REEXEC_GUARD_ENV: Final = "TINYH5_NO_REEXEC"
#: Every variable ``runtime.malloc_env`` sets on some platform (removed for the run without it).
MALLOC_KEYS: Final = ("MallocLargeCache", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_")

# ---- the plot steps (M4 contract 8.6)
#: The table the first three plot steps use, and the fields whose headers step 1 selects (in
#: file order: ``ts`` is the table's last field).
PLOT_TABLE: Final = ("big_table.h5", "/table")
PLOT_COLUMNS: Final = ("id", "value", "ts")
#: The histogram of step 3: this field of the same table, 100 bins, every row finite.
HIST_FIELD: Final = "value"
HIST_BINS: Final = 100
HIST_COUNT: Final = 262_144
#: Step 4's column (a worker scan at every profile: 16 written 4 MiB chunks decode 64 MiB).
SERIES_1E9: Final = ("huge_sparse.h5", "/series_1e9")
#: The dataset step 4 switches to: its plot is arithmetic (flow B), so it starts no worker job.
LEAVE_TO: Final = ("huge_contig.h5", "/contig_200g")
#: "zoom 20x": 0.743^10 = 1/19.6 [TS9], one notch every 15 ms.
ZOOM_NOTCHES: Final = 10
ZOOM_NOTCH_MS: Final = 15
#: After step 4 switches away, the worker's step jobs are gone within this time.
LEAVE_WAIT_S: Final = 3.0
#: The window of the plot steps (the offscreen screen is 800 px wide; a larger window is not
#: clamped, as the grid's G7 window shows).
PLOT_WINDOW: Final = (1200, 800)
PLOT_STEPS: Final = (
    "plot 3 columns full-range",
    "zoom 20x",
    "build a histogram",
    "plot a 10^9-point column",
)
PLOT_COLUMN_STEP: Final = "plot a column scanned in the worker"
#: The plot phases in which a plot has settled (its scans ended, or its designed state).
PLOT_SETTLED: Final = ("ready", "empty", "error")

# ---- the Milestone 5a steps (M5a contract 8.6)
M5A_STEPS: Final = ("export 1 GB to CSV", "image overview and zoom", "column statistics")
#: Step 5: rows 0..79,999,999 of /series_1e9 with row numbers and column names make
#: 1,037,615,190 bytes of CSV [EX2].
EXPORT_ROWS: Final = 80_000_000
EXPORT_BYTES: Final = 1_037_615_190
#: The 1 GB export runs only with this much free on the work folder's volume (13 L-4).
EXPORT_FREE_BYTES: Final = 3 * 2**30
#: A shorter export (``--export-rows``, the command test) needs its size, the export's own
#: margin (``EXPORT_FREE_MARGIN``, 1 GiB, M5a rule 53) and this headroom free.
EXPORT_HEADROOM_BYTES: Final = 64 * 2**20
#: Upper bound of one exported row's CSV bytes for the free-space check of a shorter export
#: (the 1 GB file averages 13 B per row).
EXPORT_ROW_BYTES_MAX: Final = 32
#: Lines are counted (read back) up to this many rows; the 1 GB file is checked by its size.
EXPORT_LINES_MAX: Final = 5_000_000
#: The worker's footprint while it exports stays within its value before plus this (M5a 8.4).
EXPORT_WORKER_GROWTH_MAX: Final = 64 * 1000 * 1000
#: The worker's footprint is sampled this often while the export runs.
EXPORT_SAMPLE_S: Final = 0.2
#: The 1 GB export may take a while on a slow runner (12.3 s here [EX2]).
EXPORT_TIMEOUT_S: Final = 300.0
#: Step 6: the Image tab of /sparse (a worker build at 256 MiB: 96 MiB of written chunks), then
#: the view at 8 data pixels per device pixel around its written chunk (512, 64) (1024² chunks):
#: the region decodes the written chunks (511, 63), (512, 64) and (513, 65), 24 MiB, on the I/O
#: thread (M5a_WAVE_3 W5-A note).
IMAGE_SPARSE: Final = ("huge_sparse.h5", "/sparse")
IMAGE_CHUNK: Final = (512, 64)
IMAGE_CHUNK_SIDE: Final = 1024
IMAGE_ZOOM: Final = 8
#: Device pixels a view of factor k leaves out on each axis, so that the controller's outward
#: snapping keeps ``ceil(rows / target) = k`` (``measure_m5a.VIEW_MARGIN_PX``).
IMAGE_VIEW_MARGIN_PX: Final = 4
#: The image phases in which an image has settled (its designed states included).
IMAGE_SETTLED: Final = ("ready", "stopped", "empty", "error")
#: Step 7's statistics rows have settled in one of these phases.
STATS_SETTLED: Final = ("exact", "stopped", "failed", "unavailable", "not_numeric")
#: The variable the CI memory jobs set: a skipped export step fails the session there (8.6).
REQUIRE_EXPORT_ENV: Final = "TINYH5_REQUIRE_EXPORT_STEP"

# ---- the Milestone 5b steps (M5b contract 8.6)
M5B_STEPS: Final = ("search whole file", "pandas table")
#: Step 11: wide_group.h5 searched for "c00" (it stops at the 10,000-result cap).
SEARCH_FILE: Final = "wide_group.h5"
SEARCH_TEXT: Final = "c00"
#: Step 12: pandas_store.h5's key ``/table`` on the Data tab, PageDown ×20, then its column
#: ``value`` plotted against the frame's index.
TABLE_FILE: Final = "pandas_store.h5"
TABLE_KEY: Final = "/table"
TABLE_COLUMN: Final = "value"
TABLE_PAGES: Final = 20
#: 3.10: the worker's footprint at the session's end stays within its value after step 1 plus
#: this; a miss reopens idle-worker recycling (11.3 #1).
WORKER_GROWTH_MAX: Final = 64 * 1000 * 1000

type Wait = Callable[[], bool]


@dataclass(frozen=True)
class LongWait:
    """A step's wait predicate allowed ``timeout_s`` instead of :data:`STEP_TIMEOUT_S`."""

    pred: Callable[[], bool]
    timeout_s: float

    def __call__(self) -> bool:
        return self.pred()


def export_free_needed(rows: int) -> int:
    """Free bytes step 5 needs on the work folder's volume to export ``rows`` rows: 3 GiB for
    the 1 GB export (13 L-4), else an upper bound of the file plus the export's own 1 GiB
    margin and some headroom."""
    if rows >= EXPORT_ROWS:
        return EXPORT_FREE_BYTES
    return rows * EXPORT_ROW_BYTES_MAX + 2**30 + EXPORT_HEADROOM_BYTES


def viewport_filled(controller: Any, grid: Any) -> bool:
    """``GridController.filled`` for a viewport that has its size (``filled`` is also true
    while the cells have no size yet, before the first viewport is asked for)."""
    c = controller
    if not c.filled:
        return False
    if c.phase != "ready" or grid.isHidden() or c.rows.count == 0 or c.layout.visual_count == 0:
        return True  # a designed state, a value card, no rows or no columns
    return c.rows.view_px > 0 and c.cols.view_px > 0 and bool(c.needed)


# =============================================================================================
# the command (parent side; stdlib only, so the parent imports no Qt from here)
# =============================================================================================
def session_argv(
    out: Path,
    fixtures: Path,
    work: Path,
    *,
    jumps: int = JUMPS,
    seed: int = SEED,
    budget_mib: int = BUDGET_MIB,
    plot_column: str | None = None,
    export_rows: int = EXPORT_ROWS,
) -> list[str]:
    """The child's command line (run it with the repository as the working directory);
    ``plot_column`` (``FILE:PATH``) appends the step "plot a column scanned in the worker";
    ``export_rows`` is the row count of step 5's CSV (the command test exports fewer)."""
    extra = [] if plot_column is None else ["--plot-column", str(plot_column)]
    if int(export_rows) != EXPORT_ROWS:
        extra += ["--export-rows", str(int(export_rows))]
    return [
        sys.executable,
        "-m",
        MODULE,
        "--out",
        str(out),
        "--fixtures",
        str(fixtures),
        "--work",
        str(work),
        "--jumps",
        str(int(jumps)),
        "--seed",
        str(int(seed)),
        "--budget-mib",
        str(int(budget_mib)),
        *extra,
    ]


def session_env(base: Mapping[str, str] | None = None, *, malloc: bool = True) -> dict[str, str]:
    """The child's environment: ``base`` (default ``os.environ``) offscreen, with the worker's
    read-path guard hook, no macOS re-exec, and ``runtime.malloc_env()`` (3.7) unless
    ``malloc`` is False (the CI ``memory-cap`` job runs the session both ways)."""
    from tinyh5.services.runtime import malloc_env

    env = dict(os.environ if base is None else base)
    for key in MALLOC_KEYS:
        env.pop(key, None)
    if malloc:
        env.update(malloc_env())
    env["QT_QPA_PLATFORM"] = "offscreen"
    env[CHILD_HOOK_ENV] = CHILD_HOOK
    env[REEXEC_GUARD_ENV] = "1"
    env.setdefault("PYTHONFAULTHANDLER", "1")
    return env


# =============================================================================================
# the child
# =============================================================================================
@dataclass
class Session:
    """What the steps act on and what they record (child, UI thread)."""

    window: Any
    services: Any
    panel: Any
    controller: Any
    datasets: tuple[tuple[str, str], ...]
    file_ids: dict[str, int]
    rng: random.Random
    jumps: int
    mem: Callable[[str], dict[str, Any]]
    latency: dict[str, list[float]] = field(default_factory=dict)
    open_latency: dict[str, list[float]] = field(default_factory=dict)
    outcomes: dict[str, dict[str, int]] = field(default_factory=dict)
    dims: dict[str, list[int]] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    shown: tuple[str, str] | None = None
    #: The plot steps' recorder (:class:`PlotTrack`) and ``--plot-column``'s (file, path).
    track: PlotTrack | None = None
    plot_column: tuple[str, str] | None = None
    #: The work folder (step 5 writes its CSV there) and step 5's row count.
    work: Path | None = None
    export_rows: int = EXPORT_ROWS
    #: The fixture folder (the Milestone 5b steps open wide_group.h5 and pandas_store.h5).
    fixtures: Path | None = None

    def count(self, name: str, what: str) -> None:
        bucket = self.outcomes.setdefault(name, {})
        bucket[what] = bucket.get(what, 0) + 1

    def show(self, key: tuple[str, str], *, record: bool = True) -> Iterator[Wait]:
        """Select a dataset in the tree (Data tab) and wait for its viewport or its state;
        ``record``: count its outcome and open latency (the M3 steps' records)."""
        file_name, path = key
        fid = self.file_ids[file_name]
        window, panel, c = self.window, self.panel, self.controller
        t0 = time.perf_counter()
        window.navigation().go(fid, path)
        yield (
            lambda: (
                window.center().page() == "data"
                and panel.current() == (fid, path)
                and c.phase not in ("idle", "opening")
            )
        )
        yield lambda: viewport_filled(c, panel.grid)
        self.shown = key
        if not record:
            return
        name = f"{file_name}:{path}"
        self.open_latency.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
        self.count(name, f"open:{c.phase}")
        if c.phase == "ready":
            self.dims[name] = [int(c.rows.count), int(c.layout.count)]

    def jump(self, key: tuple[str, str], *, end: bool) -> Iterator[Wait]:
        """A jump to a random cell (or to the last cell) of ``key``'s dataset, shown first."""
        if self.shown != key:
            yield from self.show(key)
        from tinyh5.services.goto import GotoTarget

        c = self.controller
        name = f"{key[0]}:{key[1]}"
        if c.phase != "ready":  # the designed state of this dataset (e.g. a chunk too large)
            self.count(name, f"{'end' if end else 'jump'}:{c.phase}")
            return
        rows, cols = int(c.rows.count), int(c.layout.count)
        if end:
            row, col = rows - 1, cols - 1
        else:
            row, col = self.rng.randrange(rows), self.rng.randrange(cols)
        t0 = time.perf_counter()
        c.goto(GotoTarget(row, col))
        yield lambda: viewport_filled(c, self.panel.grid)
        self.latency.setdefault(("END " if end else "") + name, []).append(
            (time.perf_counter() - t0) * 1e3
        )
        self.count(name, f"{'end' if end else 'jump'}:{c.phase}")


def step_show_datasets(s: Session) -> Iterator[Wait]:
    """Show each of the six datasets once."""
    for key in s.datasets:
        yield from s.show(key)
    s.samples.append(s.mem("datasets_shown"))


def step_jumps(s: Session) -> Iterator[Wait]:
    """``s.jumps`` random jumps, round-robin over the datasets (a switch before each)."""
    for i in range(s.jumps):
        yield from s.jump(s.datasets[i % len(s.datasets)], end=False)
        if i % SAMPLE_EVERY == 0:
            s.samples.append(s.mem(f"jump{i}"))


def step_jump_ends(s: Session) -> Iterator[Wait]:
    """The last row and last column of each dataset."""
    for key in s.datasets:
        yield from s.jump(key, end=True)
    s.samples.append(s.mem("ends"))


# =============================================================================================
# the plot steps (M4 contract 8.6)
# =============================================================================================
@dataclass
class PlotTrack:
    """What the plot steps record, one ``dict`` per step in :attr:`steps` (UI thread; the
    budget hooks also run on the I/O thread, where they only count).

    :meth:`install` wraps this process's budget instance (``try_reserve``, through which
    ``reserve`` goes, and ``_grow_lease``, through which a lease grows): while a step is active
    a refused reservation or growth is counted per account, and every account's largest use is
    kept (the worker's mirror included, which grows with ``force``). The worker's ``submit`` is
    wrapped so that each step job's progress messages give the worker's ``files_open``."""

    budget: Any
    services: Any
    steps: list[dict[str, Any]] = field(default_factory=list)
    active: dict[str, Any] | None = None
    t0: float = 0.0
    _phases: list[str] = field(default_factory=list)

    def install(self) -> None:
        budget = self.budget
        try_reserve = budget.try_reserve
        grow_lease = budget._grow_lease

        def counted_reserve(
            account: str, nbytes: int, *, borrow: bool = False, force: bool = False
        ) -> bool:
            ok = bool(try_reserve(account, nbytes, borrow=borrow, force=force))
            self._note(account, ok)
            return ok

        def counted_grow(lease: Any, nbytes: int, *, borrow: bool, force: bool) -> bool:
            ok = bool(grow_lease(lease, nbytes, borrow=borrow, force=force))
            self._note(lease.account, ok)
            return ok

        budget.try_reserve = counted_reserve
        budget._grow_lease = counted_grow
        worker = self.services.worker
        submit = worker.submit

        def submit_spy(op: Any, **kwargs: Any) -> int:
            on_progress = kwargs.get("on_progress")
            if on_progress is not None:

                def progress(message: Any, inner: Any = on_progress) -> None:
                    step = self.active
                    if step is not None:
                        n = int(getattr(message, "files_open", 0))
                        step["files_open_max"] = max(step["files_open_max"], n)
                    inner(message)

                kwargs["on_progress"] = progress
            return int(submit(op, **kwargs))

        worker.submit = submit_spy
        plot = self.services.plot
        plot.failed.connect(self._on_failed)
        # the M5a services' failures count in every tracked step (8.6: none in steps 5-7)
        self.services.image.failed.connect(self._on_failed)
        self.services.export.failed.connect(self._on_failed)
        self.services.stats.updated.connect(self._on_stats)

    def _on_stats(self, update: Any) -> None:
        step = self.active
        if step is None:
            return
        for column in getattr(update, "columns", ()):
            if column.phase == "failed":
                error = column.error
                step["failures"].append(
                    f"stats {column.label}: {getattr(error, 'kind', '?')}: "
                    f"{getattr(error, 'user_message', '')}"[:300]
                )

    def _note(self, account: str, ok: bool) -> None:
        step = self.active
        if step is None:
            return
        if not ok:
            refusals = step["refusals"]
            refusals[account] = refusals.get(account, 0) + 1
            return
        used = int(self.budget.used(account))
        peaks = step["used_max"]
        if used > peaks.get(account, 0):
            peaks[account] = used

    def _on_failed(self, failure: Any) -> None:
        step = self.active
        if step is not None:
            error = getattr(failure, "error", None)
            step["failures"].append(
                f"{getattr(failure, 'op', '?')}: {getattr(error, 'kind', '?')}: "
                f"{getattr(error, 'user_message', failure)}"[:300]
            )

    def on_phase(self, phase: object) -> None:
        self._phases.append(str(phase))

    def start(self, name: str) -> dict[str, Any]:
        from tinyh5.core.budget import WORKER

        self._phases = []
        self.t0 = time.perf_counter()
        self.active = {
            "step": name,
            "refusals": {},
            "failures": [],
            "used_max": {},
            "files_open_max": 0,
            "worker_used_start": int(self.budget.used(WORKER)),
        }
        return self.active

    def phases(self) -> list[str]:
        """The plot phases since :meth:`start` (or the last call), then cleared."""
        out, self._phases = self._phases, []
        return out

    def stop(self, s: Session) -> None:
        from tinyh5.core.budget import PLOT_BUFFERS, WORKER

        step = self.active
        if step is None:
            return
        self.active = None
        mem = s.mem(str(step["step"]))
        s.samples.append(mem)
        budget = self.budget
        step.update(
            wall_s=round(time.perf_counter() - self.t0, 3),
            plot_buffers_max=step["used_max"].get(PLOT_BUFFERS, 0),
            plot_buffers_end=int(budget.used(PLOT_BUFFERS)),
            worker_used_max=max(step["used_max"].get(WORKER, 0), step["worker_used_start"]),
            worker_used_end=int(budget.used(WORKER)),
            ui_footprint=mem.get("ui"),
            worker_footprint=mem.get("worker"),
            worker_pid=getattr(self.services.worker, "pid", None),
        )
        self.steps.append(step)


def _plot_tracked(
    name: str, body: Callable[[Session, dict[str, Any]], Iterator[Wait]]
) -> Callable[[Session], Iterator[Wait]]:
    """A plot step: ``body(s, record)`` between :meth:`PlotTrack.start` and ``stop``."""

    def run(s: Session) -> Iterator[Wait]:
        track = s.track
        assert track is not None, "the plot steps need the session's PlotTrack"
        record = track.start(name)
        try:
            yield from body(s, record)
        finally:
            track.stop(s)

    run.__name__ = run.__qualname__ = f"plot step {name}"
    return run


def _elapsed(ms: float) -> Wait:
    t0 = time.perf_counter()
    return lambda: (time.perf_counter() - t0) * 1e3 >= ms


def _plot_settled(s: Session, fid: int, path: str, record: dict[str, Any]) -> Iterator[Wait]:
    """Wait until the Plot tab shows ``path``'s plot settled: phase "ready" with its scans
    complete (not approximate) and the view built, or a designed state; the panel has applied
    it (its view and labels follow one event-loop pass after a phase change)."""
    w = s.window
    panel = w.plot_panel()
    c = panel.controller
    t0 = time.perf_counter()
    yield lambda: w.center().page() == "plot" and panel.current() == (fid, path)
    yield lambda: c.phase in PLOT_SETTLED and not panel.sync_pending()
    yield lambda: c.phase != "ready" or (not c.approximate and panel.view is not None)
    assert s.track is not None
    record["phases"] = s.track.phases()
    record["phase"] = str(c.phase)
    record["status"] = c.status_text()
    record["approximate"] = bool(c.approximate)
    opened = c.opened
    record["flow"] = None if opened is None else str(opened.flow)
    record["settled_s"] = round(time.perf_counter() - t0, 3)


def _plot_centre(view: Any) -> Any:
    """The viewport position of the plot area's centre."""
    from PySide6.QtCore import QPointF

    rect = view.getPlotItem().getViewBox().sceneBoundingRect()
    return QPointF(view.viewportTransform().map(rect.center()))


def _zoom_20x(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """10 wheel notches at the plot centre, then wait until every visible series is drawn
    exactly (the I/O thread's raw M4 or the worker's ``M4_RANGE``)."""
    from tests.ui import plotdriver

    panel = s.window.plot_panel()
    view, c = panel.view, panel.controller
    (x0, x1), _y = c.ranges[:2]
    centre = _plot_centre(view)
    t0 = time.perf_counter()
    for _ in range(ZOOM_NOTCHES):
        plotdriver.send_wheel(view, centre)
        yield _elapsed(ZOOM_NOTCH_MS)
    series = len(c.styles)
    yield lambda: c.phase == "ready" and all(c.drawn_exact(i) for i in range(series))
    (z0, z1), _y = c.ranges[:2]
    record["span_ratio"] = round((x1 - x0) / max(z1 - z0, 1e-300), 2)
    record["exact_s"] = round(time.perf_counter() - t0, 3)
    record["exact"] = [bool(c.drawn_exact(i)) for i in range(series)]
    record["status"] = c.status_text()


def _plot_three(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """big_table ``/table``: the headers of ``id``, ``value`` and ``ts`` selected as
    Ctrl/⌘-clicks select them (the grid view's header press: the first click selects its
    column, each Ctrl-click adds a whole-column range and moves the current cell), then
    ``plot.plot_selected``."""
    from tinyh5.services.gridgeom import CellRange

    w = s.window
    w.resize(*PLOT_WINDOW)
    yield lambda: w.width() == PLOT_WINDOW[0] and w.height() == PLOT_WINDOW[1]
    yield from s.show(PLOT_TABLE)
    fid = s.file_ids[PLOT_TABLE[0]]
    gc = s.controller
    columns = gc.columns
    visual: list[int] = []
    for name in PLOT_COLUMNS:
        logical = next(i for i, col in enumerate(columns) if col.member_path == (name,))
        at = gc.layout.visual(logical)
        assert at is not None, f"{name} is hidden"
        visual.append(int(at))
    sel = gc.selection
    rows = int(gc.rows.count)
    r = sel.current[0]
    sel.select_cols(visual[0], visual[0])
    sel.anchor = sel.current = (r, visual[0])
    for at in visual[1:]:
        sel.ranges = [*sel.ranges, CellRange(0, rows, at, at + 1)]
        sel.anchor = sel.current = (r, at)
    action = w.registry.action("plot.plot_selected")
    yield action.isEnabled
    record["selection_count"] = int(gc.plot_selection(8).count)
    action.trigger()
    yield from _plot_settled(s, fid, PLOT_TABLE[1], record)
    c = w.plot_panel().controller
    spec = c.spec
    record["ys"] = [] if spec is None else [".".join(y.member) for y in spec.ys]
    record["x"] = None if spec is None or spec.x is None else str(spec.x.path)


def _zoom_table(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    yield from _zoom_20x(s, record)


def _histogram(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """The table's ``value`` as the current series (the series list's current row), chart
    Histogram (its radio action), 100 bins (the Bins box); wait for the exact snapshot."""
    w = s.window
    panel = w.plot_panel()
    c = panel.controller
    spec = c.spec
    assert spec is not None
    series = next(i for i, y in enumerate(spec.ys) if y.member == (HIST_FIELD,))
    panel.series_panel.currentSeriesChanged.emit(series)
    yield lambda: c.spec is not None and c.spec.current == series
    action = w.registry.action("plot.type_histogram")
    yield action.isEnabled
    t0 = time.perf_counter()
    action.trigger()
    panel.series_panel.binsEdited.emit(HIST_BINS)

    def exact() -> bool:
        hist = c.histogram()
        return (
            c.phase == "ready"
            and c.chart == "histogram"
            and not c.approximate
            and hist is not None
            and c.status_text().endswith("NaN skipped")
        )

    yield exact
    yield lambda: not panel.sync_pending()
    hist = c.histogram()
    assert hist is not None
    assert s.track is not None
    record["phases"] = s.track.phases()
    record["phase"] = str(c.phase)
    record["chart"] = str(c.chart)
    record["bins_chosen"] = int(c.bins)
    record["bins"] = int(hist[1].shape[0])
    record["count_sum"] = int(hist[1].sum())
    record["exact_s"] = round(time.perf_counter() - t0, 3)
    record["status"] = c.status_text()
    record["plot_size_px"] = list(panel.view.plot_size_px()) if panel.view is not None else None


def _show_on_plot_tab(s: Session, key: tuple[str, str]) -> Iterator[Wait]:
    """Select ``key``'s dataset in the tree with the Plot tab shown (the tab stays the
    center's choice from one dataset to the next)."""
    w = s.window
    fid = s.file_ids[key[0]]
    w.navigation().go(fid, key[1])
    action = w.registry.action("view.center_plot")
    yield action.isEnabled
    if w.center().page() != "plot":
        action.trigger()


def _leave_scans(s: Session, record: dict[str, Any], *, pid: int | None) -> Iterator[Wait]:
    """Switch to :data:`LEAVE_TO` (its plot is arithmetic) and wait until the worker's step
    jobs are gone (at most :data:`LEAVE_WAIT_S`), recording how long it took."""
    from tinyh5.core.budget import WORKER

    w = s.window
    worker = s.services.worker
    budget = s.services.budget
    t1 = time.perf_counter()
    w.navigation().go(s.file_ids[LEAVE_TO[0]], LEAVE_TO[1])
    yield (
        lambda: (
            w.plot_panel().current() == (s.file_ids[LEAVE_TO[0]], LEAVE_TO[1])
            and (not getattr(worker, "_steps", ()) or time.perf_counter() - t1 > LEAVE_WAIT_S)
        )
    )
    record["leave_s"] = round(time.perf_counter() - t1, 3)
    record["worker_steps_after_leave"] = len(getattr(worker, "_steps", ()))
    record["worker_used_after_leave"] = int(budget.used(WORKER))
    record["pid_unchanged"] = getattr(worker, "pid", None) == pid
    panel = w.plot_panel()
    c = panel.controller
    yield lambda: c.phase in PLOT_SETTLED and not panel.sync_pending()
    record["leave_flow"] = None if c.opened is None else str(c.opened.flow)
    record["leave_phase"] = str(c.phase)


def _series_1e9(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """``/series_1e9`` on the Plot tab: complete (a worker scan; the worker closes big_table.h5
    before it plans, 3.7), zoom 20x and wait exact, then switch away (:func:`_leave_scans`)."""
    fid = s.file_ids[SERIES_1E9[0]]
    pid = getattr(s.services.worker, "pid", None)
    t0 = time.perf_counter()
    yield from _show_on_plot_tab(s, SERIES_1E9)
    yield from _plot_settled(s, fid, SERIES_1E9[1], record)
    record["complete_s"] = round(time.perf_counter() - t0, 3)
    zoom: dict[str, Any] = {}
    yield from _zoom_20x(s, zoom)
    record["zoom"] = zoom
    yield from _leave_scans(s, record, pid=pid)


def _plot_column(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """``--plot-column``: that dataset on the Plot tab until its scan completes."""
    key = s.plot_column
    assert key is not None
    t0 = time.perf_counter()
    record["dataset"] = f"{key[0]}:{key[1]}"
    yield from _show_on_plot_tab(s, key)
    yield from _plot_settled(s, s.file_ids[key[0]], key[1], record)
    record["complete_s"] = round(time.perf_counter() - t0, 3)


def plot_column_step() -> tuple[str, Callable[[Session], Iterator[Wait]]]:
    """``--plot-column``'s step, appended after :data:`STEPS` (``measure_m4``; not in CI)."""
    return (PLOT_COLUMN_STEP, _plot_tracked(PLOT_COLUMN_STEP, _plot_column))


# =============================================================================================
# the Milestone 5a steps (M5a contract 8.6)
# =============================================================================================
def _show_on_data_tab(s: Session, key: tuple[str, str]) -> Iterator[Wait]:
    """Select ``key``'s dataset in the tree with the Data tab shown (the plot steps leave the
    Plot tab chosen) and wait for its viewport or its designed state."""
    w = s.window
    fid = s.file_ids[key[0]]
    w.navigation().go(fid, key[1])
    action = w.registry.action("view.center_data")
    yield action.isEnabled
    if w.center().page() != "data":
        action.trigger()
    yield from s.show(key, record=False)


def _select_columns(s: Session, names: tuple[str, ...]) -> None:
    """The headers of the fields ``names`` of the shown table selected as Ctrl/⌘-clicks select
    them (the first click selects its column, each Ctrl-click adds a whole-column range)."""
    from tinyh5.services.gridgeom import CellRange

    gc = s.controller
    visual: list[int] = []
    for name in names:
        logical = next(i for i, col in enumerate(gc.columns) if col.member_path == (name,))
        at = gc.layout.visual(logical)
        assert at is not None, f"{name} is hidden"
        visual.append(int(at))
    sel = gc.selection
    rows = int(gc.rows.count)
    r = sel.current[0]
    sel.select_cols(visual[0], visual[0])
    sel.anchor = sel.current = (r, visual[0])
    for at in visual[1:]:
        sel.ranges = [*sel.ranges, CellRange(0, rows, at, at + 1)]
        sel.anchor = sel.current = (r, at)


def _count_lines(path: Path) -> tuple[int, str]:
    """The number of lines of ``path`` and its first line (read in 8 MiB blocks)."""
    lines = 0
    first = b""
    with path.open("rb") as fh:
        while block := fh.read(8 * 2**20):
            if not first:
                first = block.split(b"\n", 1)[0]
            lines += block.count(b"\n")
    return lines, first.decode("utf-8", "replace")


def _export_csv(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """Step 5 (see the module docstring); every outcome is recorded, the checks are the
    parent's (``test_memory_session.check_m5a``)."""
    import shutil
    import threading

    from tests.system.peakmem import sample
    from tinyh5.core.util import fmt_bytes

    work = s.work
    assert work is not None, "the export step needs the work folder"
    rows = int(s.export_rows)
    out = work / f"{SERIES_1E9[1].rsplit('/', 1)[-1]}.csv"
    need = export_free_needed(rows)
    free = int(shutil.disk_usage(work).free)
    record.update(rows=rows, free_before=free, free_needed=need, skipped=None, started=False)
    if free < need:
        record["skipped"] = (
            f"{free / 2**30:.2f} GiB free on the work folder's volume, {need / 2**30:.2f} GiB "
            "needed"
        )
        return
    w = s.window
    worker = s.services.worker
    try:
        yield from _show_on_data_tab(s, SERIES_1E9)
        action = w.registry.action("data.export")
        yield action.isEnabled
        action.trigger()
        yield lambda: w.export_dialog() is not None
        dialog = w.export_dialog()
        assert dialog is not None
        dialog.set_scope("rows")
        dialog.format_buttons["csv"].click()
        dialog.row_numbers_box.setChecked(True)
        dialog.column_names_box.setChecked(True)
        dialog.from_field.setText("0")
        dialog.to_field.setText(str(rows - 1))
        yield lambda: dialog.row_range() == (0, rows - 1)
        pid = getattr(worker, "pid", None)
        before = sample(pid) if pid else None
        record["worker_before"] = before
        samples: list[int] = []
        last = [0.0]

        def note_worker() -> None:
            now = time.perf_counter()
            if pid and now - last[0] >= EXPORT_SAMPLE_S:
                last[0] = now
                samples.append(int(sample(pid)["current"]))

        t0 = time.perf_counter()
        record["started"] = bool(dialog.export_to(str(out)))
        if not record["started"]:
            record["problem"] = dialog.problem() or dialog.refusal_text()
            dialog.close()
            return
        status = w.status()
        prefix = f"Exported {rows:,} rows to '{out.name}' ("
        deadline = t0 + EXPORT_TIMEOUT_S

        def ended() -> bool:
            note_worker()
            text = status.notice_text() or ""
            return (
                text.startswith((prefix, "Export of "))
                or bool(w.export_boxes())
                or time.perf_counter() > deadline
            )

        yield LongWait(ended, EXPORT_TIMEOUT_S)
        seconds = time.perf_counter() - t0
        note_worker()
        size = out.stat().st_size if out.exists() else None
        record["seconds"] = round(seconds, 3)
        record["notice"] = status.notice_text()
        record["failure_boxes"] = [box.text() for box in w.export_boxes()]
        record["bytes"] = size
        record["notice_expected"] = None if size is None else f"{prefix[:-2]} ({fmt_bytes(size)})."
        record["mb_per_s"] = round(size / 1e6 / seconds, 1) if size and seconds > 0 else None
        record["worker_samples"] = len(samples)
        record["worker_current_max"] = max(samples, default=None)
        record["worker_after"] = sample(pid) if pid else None
        record["part_files"] = sorted(p.name for p in work.glob("*.tinyh5-part"))
        if size is not None and rows <= EXPORT_LINES_MAX:
            record["lines"], record["header"] = _count_lines(out)
        elif size is not None:
            with out.open("rb") as fh:
                record["header"] = fh.readline().decode("utf-8", "replace").rstrip("\n")
        for box in w.export_boxes():
            box.close()
        # deleted at once (13 L-4) on a helper thread: unlinking 1 GB takes about 176 ms here,
        # which on the UI thread would be the harness's stall, not the application's
        deleter = threading.Thread(
            target=out.unlink, kwargs={"missing_ok": True}, name="session-delete", daemon=True
        )
        t_delete = time.perf_counter()
        deleter.start()
        yield lambda: not deleter.is_alive()
        record["delete_ms"] = round((time.perf_counter() - t_delete) * 1e3, 1)
    finally:
        out.unlink(missing_ok=True)  # a step cut short: deleted here, whatever happened
        record["deleted"] = not out.exists()
        record["free_after"] = int(shutil.disk_usage(work).free)


def _image_zoom(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """Step 6 (see the module docstring)."""
    from tinyh5.ui.image.controller import LOADING_SUFFIX
    from tinyh5.ui.image.model import ViewRect

    w = s.window
    fid = s.file_ids[IMAGE_SPARSE[0]]
    path = IMAGE_SPARSE[1]
    image = s.services.image
    routes: list[tuple[str, int]] = []

    def on_ready(result: Any) -> None:
        routes.append((str(result.route), int(result.decode_bytes)))

    image.regionReady.connect(on_ready)
    try:
        yield from _show_on_data_tab(s, IMAGE_SPARSE)
        action = w.registry.action("view.center_image")
        yield action.isEnabled
        t0 = time.perf_counter()
        action.trigger()
        panel = w.image_panel()
        c = panel.controller
        yield lambda: w.center().page() == "image" and panel.current() == (fid, path)

        def complete() -> bool:
            if c.phase not in IMAGE_SETTLED:
                return False
            return c.phase != "ready" or (
                not c.approximate and not c.mapping_pending() and panel.canvas() is not None
            )

        yield complete
        opened = c.opened
        record.update(
            phase=str(c.phase),
            flow=None if opened is None else str(opened.flow),
            factors=None if opened is None else list(opened.factors),
            complete_s=round(time.perf_counter() - t0, 3),
            status_complete=c.status_text(),
        )
        canvas = panel.canvas()
        if c.phase != "ready" or canvas is None or opened is None:
            return
        rows, cols = int(opened.rows), int(opened.cols)
        th, tw = canvas.device_target()
        h = float(IMAGE_ZOOM * max(1, th - IMAGE_VIEW_MARGIN_PX))
        wd = float(IMAGE_ZOOM * max(1, tw - IMAGE_VIEW_MARGIN_PX))
        side = IMAGE_CHUNK_SIDE
        centre = (IMAGE_CHUNK[0] * side + side // 2, IMAGE_CHUNK[1] * side + side // 2)

        def start(mid: int, span: float, extent: int) -> float:
            if span >= extent:
                return (extent - span) / 2.0
            return float(min(max(0, math.floor(mid - span / 2.0)), math.floor(extent - span)))

        r0, c0 = start(centre[0], h, rows), start(centre[1], wd, cols)
        routes.clear()
        t1 = time.perf_counter()
        canvas.set_view_rect(ViewRect(r0, r0 + h, c0, c0 + wd))
        yield _elapsed(20)  # the controller hears of the range and asks for its region
        yield lambda: not c.mapping_pending() and LOADING_SUFFIX not in c.status_text()
        d = c.detail
        record.update(
            device_target=[int(th), int(tw)],
            view=[r0, r0 + h, c0, c0 + wd],
            detail_s=round(time.perf_counter() - t1, 3),
            detail=None
            if d is None
            else {
                "r0": int(d.r0),
                "c0": int(d.c0),
                "kr": int(d.kr),
                "kc": int(d.kc),
                "shape": [int(n) for n in d.values.shape],
            },
            routes=[list(r) for r in routes],
            no_room=bool(c.no_room),
            status=c.status_text(),
        )
    finally:
        with contextlib.suppress(RuntimeError, TypeError):
            image.regionReady.disconnect(on_ready)


def _column_stats(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """Step 7 (see the module docstring)."""
    w = s.window
    t0 = time.perf_counter()
    yield from _show_on_data_tab(s, PLOT_TABLE)
    _select_columns(s, PLOT_COLUMNS)
    action = w.registry.action("view.column_stats")
    yield action.isEnabled
    if not action.isChecked():
        action.trigger()
    ctl = w.stats_controller()
    names = list(PLOT_COLUMNS)

    def settled() -> bool:
        rows = ctl.rows
        return (
            ctl.active
            and not ctl.pending()
            and [r.label for r in rows] == names
            and all(r.phase in STATS_SETTLED for r in rows)
        )

    yield settled
    record["stats_s"] = round(time.perf_counter() - t0, 3)
    record["rows"] = [
        {
            "label": r.label,
            "phase": str(r.phase),
            "rows_done": int(r.rows_done),
            "rows_total": int(r.rows_total),
            "count": None if r.stats is None else int(r.stats.n_finite),
        }
        for r in ctl.rows
    ]
    record["pane_visible"] = bool(w.stats_pane().isVisible())


# =============================================================================================
# the Milestone 5b steps (M5b contract 8.6)
# =============================================================================================
def _ping(s: Session, out: dict[str, Any]) -> Iterator[Wait]:
    """A PING of the worker: ``out["files"]``, ``out["used"]`` (the child's
    ``budget.used()`` the reply carries; the parent's mirror follows it), ``out["scratch"]``
    (the bytes of the child's ``read_scratch``) and ``out["steps_live"]`` (its live step
    jobs)."""
    from tinyh5.core.budget import WORKER
    from tinyh5.services.worker_protocol import WOp

    replies: list[Any] = []
    s.services.worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=replies.append)
    yield lambda: bool(replies)
    reply = replies[0]
    out["ok"] = bool(reply.ok)
    out["files"] = int(reply.value["files_open"]) if reply.ok else None
    out["used"] = int(getattr(reply, "worker_used", s.services.budget.used(WORKER)))
    out["scratch"] = int(reply.value["read_scratch"]) if reply.ok else None
    out["steps_live"] = int(reply.value["steps_live"]) if reply.ok else None


def _open_file(s: Session, name: str, record: dict[str, Any]) -> Iterator[Wait]:
    """Open fixture file ``name`` through the open controller (as a drop does); its id goes
    to ``s.file_ids``."""
    from tinyh5.services.types import Kind

    assert s.fixtures is not None, "the Milestone 5b steps need the fixture folder"
    w = s.window
    model = w.model()
    before = {fid for fid, _n in model.files()}
    w.opener().open_paths([str(s.fixtures / name)])

    def opened() -> bool:
        new = [fid for fid, _n in model.files() if fid not in before]
        return bool(new) and all(model.file_kind(f) in (Kind.FILE, Kind.FILE_ERROR) for f in new)

    yield opened
    fid = next(fid for fid, _n in model.files() if fid not in before)
    s.file_ids[name] = fid
    record["file_kind"] = str(model.file_kind(fid))


def _search_whole_file(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """Step 11: the worker's used bytes by PING, wide_group.h5 opened, its file row selected,
    the child's ``read_scratch`` by PING, "c00" typed into the Search Results pane and Return;
    waited to the end (the 10,000-result cap) with the pane's lease followed; the child's
    ``read_scratch`` and live step jobs by PING with the file still open (the search lease
    released: like with like, whatever other files the idle close drops meanwhile); then the
    file closed and the worker's used bytes by PING again once it holds no more files than
    before."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from tinyh5.services.search_types import SEARCH_RESULT_MAX_BYTES

    w = s.window
    before: dict[str, Any] = {}
    yield from _ping(s, before)
    record["worker_before"] = before
    yield from _open_file(s, SEARCH_FILE, record)
    fid = s.file_ids[SEARCH_FILE]
    action = w.registry.action("view.search_results")
    if not action.isChecked():
        action.trigger()
    pane = w.search_pane()
    yield pane.isVisible
    view = w.tree_view()
    flat = w.model().flat_row_of(fid, "/")
    assert flat is not None, "the file row is not shown"
    view.select_flat(flat)
    yield lambda: (ref := view.current_ref()) is not None and ref.file_id == fid
    controller = w.search_controller()
    model = controller.model
    leases: list[int] = []
    opened: dict[str, Any] = {}
    yield from _ping(s, opened)
    record["worker_opened"] = opened

    def on_rows(*_args: object) -> None:
        leases.append(int(model.nbytes))

    model.rowsInserted.connect(on_rows)
    try:
        pane.field.setText(SEARCH_TEXT)
        t0 = time.perf_counter()
        QTest.keyClick(pane.field, Qt.Key.Key_Return)
        yield lambda: controller.state().phase != "running" and controller.pending() == 0
        wall = time.perf_counter() - t0
    finally:
        model.rowsInserted.disconnect(on_rows)
    state = controller.state()
    record.update(
        query=SEARCH_TEXT,
        searched_file=state.file_name,
        search_phase=str(state.phase),  # not "phase": the plot steps' rule reads that one
        matches=int(state.matches),
        rows=int(model.rowCount()),
        links=int(state.links),
        groups=int(state.groups),
        errors=int(state.errors),
        stopped=state.stopped,
        elapsed_ms=round(float(state.elapsed_ms), 1),
        wall_s=round(wall, 3),
        appends=len(leases),
        lease_end=int(model.nbytes),
        lease_max=max(leases, default=0),
        lease_cap=SEARCH_RESULT_MAX_BYTES,
    )
    # the search ended in the child (its SearchDone came after close_search): no lease left
    done: dict[str, Any] = {}
    yield from _ping(s, done)
    record["worker_done"] = done
    # the file closed: its results go with it, and the child drops the file
    s.services.browse.close_file(fid)
    yield lambda: fid not in {f for f, _n in w.model().files()}
    record["lease_after_close"] = int(model.nbytes)
    after: dict[str, Any] = {}
    deadline = time.perf_counter() + LEAVE_WAIT_S * 2
    while True:
        yield from _ping(s, after)
        if after["files"] is None or after["files"] <= before["files"]:
            break
        if time.perf_counter() > deadline:
            break
        yield _elapsed(50)
    record["worker_after"] = after


def _plot_painted(panel: Any, since_ns: int) -> bool:
    """A plot frame started at or after ``since_ns`` (the plot's paint trace)."""
    return any(
        part == "plot" and start >= since_ns for part, start, _ms in panel.paint_trace.entries()
    )


def _plot_has_data(c: Any) -> bool:
    """The plot's line series have points to draw."""
    return any((d := c.drawn(i)) is not None and d.x.shape[0] > 0 for i in range(len(c.styles)))


def _pandas_table(s: Session, record: dict[str, Any]) -> Iterator[Wait]:
    """Step 12: pandas_store.h5's key ``/table`` selected on the Data tab (its table), the
    first tiles timed; PageDown ×20 (each waits for its viewport); its column ``value`` made
    current and Plot (``plot.plot`` with the grid focused): the plot of ``value`` against the
    frame's index, waited until its first frame painted."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from tinyh5.core.adapters import table_target
    from tinyh5.services.goto import GotoTarget

    w = s.window
    yield from _open_file(s, TABLE_FILE, record)
    fid = s.file_ids[TABLE_FILE]
    target = table_target(TABLE_KEY)
    panel, c = s.panel, s.controller
    t0 = time.perf_counter()
    w.navigation().go(fid, TABLE_KEY)
    yield lambda: w.table_shown() == (fid, TABLE_KEY)
    data = w.registry.action("view.center_data")
    yield data.isEnabled
    if w.center().page() != "data":
        data.trigger()
    yield (
        lambda: (
            w.center().page() == "data"
            and panel.current() == (fid, target)
            and c.phase not in ("idle", "opening")
        )
    )
    yield lambda: viewport_filled(c, panel.grid)
    record["first_tiles_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    record["grid_phase"] = str(c.phase)
    record["table_rows"] = int(c.rows.count)
    if c.phase != "ready":
        return
    for _ in range(TABLE_PAGES):
        QTest.keyClick(panel.grid.cells, Qt.Key.Key_PageDown)
        yield _elapsed(5)
        yield lambda: viewport_filled(c, panel.grid)
    record["row_after_pages"] = int(c.selection.current[0])
    names = [spec.name for spec in c.columns]
    logical = names.index(TABLE_COLUMN)
    row = int(c.selection.current[0])
    c.goto(GotoTarget(row, logical))
    yield lambda: c.selection.current == (row, c.layout.visual(logical))
    # Plot acts on the current column while the grid has the focus (6.3), which needs the
    # window active (an earlier step's dialog or notice may have taken the activation)
    w.activateWindow()
    yield w.isActiveWindow
    panel.grid.cells.setFocus(Qt.FocusReason.OtherFocusReason)
    yield panel.grid.cells.hasFocus
    plot_panel = w.plot_panel()
    pc = plot_panel.controller
    data_ns: list[int] = []

    def on_points(_series: object) -> None:
        if not data_ns and _plot_has_data(pc):
            data_ns.append(time.perf_counter_ns())

    pc.pointsChanged.connect(on_points)
    try:
        plot = w.registry.action("plot.plot")
        yield plot.isEnabled
        t1 = time.perf_counter()
        plot.trigger()
        yield lambda: w.center().page() == "plot" and plot_panel.current() == (fid, target)
        yield lambda: bool(data_ns) and _plot_painted(plot_panel, data_ns[0])
        record["plot_painted_ms"] = round((time.perf_counter() - t1) * 1e3, 1)
    finally:
        pc.pointsChanged.disconnect(on_points)
    spec = pc.spec
    record["series"] = [] if spec is None else [str(y.name) for y in spec.ys]
    record["x"] = None if spec is None or spec.x is None else str(spec.x.path)
    record["plot_phase"] = str(pc.phase)
    record["status"] = pc.status_text()


#: The session's steps in order (8.6): Milestone 3's three, Milestone 4's plot steps,
#: Milestone 5a's export, image and statistics steps, then Milestone 5b's search and table.
STEPS: list[tuple[str, Callable[[Session], Iterator[Wait]]]] = [
    ("show the six datasets", step_show_datasets),
    ("jumps", step_jumps),
    ("jump to the end of each dataset", step_jump_ends),
    (PLOT_STEPS[0], _plot_tracked(PLOT_STEPS[0], _plot_three)),
    (PLOT_STEPS[1], _plot_tracked(PLOT_STEPS[1], _zoom_table)),
    (PLOT_STEPS[2], _plot_tracked(PLOT_STEPS[2], _histogram)),
    (PLOT_STEPS[3], _plot_tracked(PLOT_STEPS[3], _series_1e9)),
    (M5A_STEPS[0], _plot_tracked(M5A_STEPS[0], _export_csv)),
    (M5A_STEPS[1], _plot_tracked(M5A_STEPS[1], _image_zoom)),
    (M5A_STEPS[2], _plot_tracked(M5A_STEPS[2], _column_stats)),
    (M5B_STEPS[0], _plot_tracked(M5B_STEPS[0], _search_whole_file)),
    (M5B_STEPS[1], _plot_tracked(M5B_STEPS[1], _pandas_table)),
]


class _ErrorRecords(logging.Handler):
    """``ERROR`` and worse records of ``tinyh5`` loggers (rule 0.11, in the child)."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = f"{record.levelname} {record.name} [{record.threadName}]: {record.getMessage()}"
        except Exception as exc:
            text = f"{record.levelname} {record.name}: unformattable {exc!r}"
        if record.exc_info and record.exc_info[1] is not None:
            text += "\n" + logging.Formatter().formatException(record.exc_info)[-2000:]
        self.records.append(text)


def _stats(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "p95": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 2),
        "max": round(ordered[-1], 2),
    }


def _gaps_by_step(stalls: Iterable[Any], step_of: Callable[[int], str]) -> dict[str, float]:
    """The longest stall of each step (steps without a stall are left out)."""
    out: dict[str, float] = {}
    for stall in stalls:
        name = step_of(int(stall.at_ns))
        out[name] = max(out.get(name, 0.0), round(float(stall.duration_ms), 1))
    return out


def watchdog_result(
    rep: Any, stall_count: int, step_of: Callable[[int], str], sampler: Any, beat: Any
) -> dict[str, Any]:
    """The JSON's ``watchdog`` from the steps' report ``rep``: its figures, the first 20 stalls
    ``[ms, tasks, seen]`` and the 20 longest ``[ms, step, tasks, seen]``, where ``seen`` is what
    the stall sampler ``sampler`` (a ``tests.timing.StallSampler`` or its record) saw of the
    stall (``tests.timing.sampled``: ``"sampler late max 2.1 ms; UI thread CPU 40 ms of 92"``,
    then the UI stacks it read, if it read any) and then how late the two processes of ``beat``
    (a ``tests.timing.Heartbeat`` or its record) were (``"heartbeat process late max 0.3 ms;
    ordinary process late max 1.2 ms"``), the longest stall of each step, how long that ordinary
    process waited for the CPU in the longest stall of all, the sampler's wake-up
    count, latest wake-up, whether it read stacks and whether its thread was real-time, and the
    same of the two processes."""
    from tests.timing import answered, beaten, sampled, waited_in

    def seen(stall: Any) -> str:
        processes = beaten(beat.wakes, stall) + answered(beat.answers, stall)
        return sampled(sampler, stall).removeprefix("; ") + processes

    longest = sorted(rep.stalls, key=lambda st: -st.duration_ms)[:20]
    wakes = [late for _t, late in sampler.wakes]
    beats = [late for _t, late in beat.wakes]
    answers = [late for _t, late in beat.answers]
    return {
        "interval_ms": rep.interval_ms,
        "ticks": rep.ticks,
        "p50_ms": round(rep.p50_ms, 2),
        "p99_ms": round(rep.p99_ms, 2),
        "p99_corrected_ms": round(rep.p99_corrected_ms, 2),
        "max_ms": round(rep.max_ms, 2),
        "max_gap_ms": round(rep.max_gap_ms, 2),
        "stall_count": stall_count,
        "stalls": [[round(s.duration_ms, 1), list(s.tasks), seen(s)] for s in rep.stalls[:20]],
        "stalls_longest": [
            [round(s.duration_ms, 1), step_of(s.at_ns), list(s.tasks), seen(s)] for s in longest
        ],
        "max_gap_by_step": _gaps_by_step(rep.stalls, step_of),
        "longest_waited_ms": waited_in(beat.answers, longest[0]) if longest else None,
        "sampler": {
            "wakes": len(wakes),
            "late_max_ms": round(max(wakes), 1) if wakes else None,
            "stacks": bool(getattr(sampler, "read_stacks", False)),
            "realtime": bool(getattr(sampler, "realtime", False)),
        },
        "heartbeat": {
            "wakes": len(beats),
            "late_max_ms": round(max(beats), 1) if beats else None,
            "realtime": bool(getattr(beat, "realtime", False)),
            "answers": len(answers),
            "ordinary_late_max_ms": round(max(answers), 1) if answers else None,
        },
    }


def _ru_maxrss() -> int | None:
    """This process's ``ru_maxrss`` (bytes on macOS, KiB on Linux; None on Windows)."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _swap_used_mb() -> float | None:
    try:
        import psutil

        return round(psutil.swap_memory().used / 1e6, 1)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--jumps", type=int, default=JUMPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--budget-mib", type=int, default=BUDGET_MIB)
    parser.add_argument(
        "--plot-column",
        default=None,
        help="FILE:PATH: append the step 'plot a column scanned in the worker' (measure_m4)",
    )
    parser.add_argument(
        "--export-rows",
        type=int,
        default=EXPORT_ROWS,
        help="rows of step 5's CSV export of /series_1e9 (default: the 1 GB file of 8.6)",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.export_rows <= 1_000_000_000:
        parser.error("--export-rows takes 1 to 1,000,000,000 rows")
    column_file: Path | None = None
    column_key: tuple[str, str] | None = None
    if args.plot_column:
        file_text, sep, dataset = str(args.plot_column).rpartition(":")
        if not sep or not file_text or not dataset.startswith("/"):
            parser.error("--plot-column takes FILE:PATH, e.g. data.h5:/group/column")
        column_file = Path(file_text).resolve()
        column_key = (column_file.name, dataset)
    steps = [*STEPS, plot_column_step()] if column_key is not None else list(STEPS)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    out = Path(args.out)
    fixtures = Path(args.fixtures)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    errors = _ErrorRecords()
    logging.getLogger("tinyh5").addHandler(errors)

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QLabel

    from tests import guard
    from tests.system.peakmem import cgroup_memory, reset_peak, sample
    from tests.timing import Heartbeat, StallSampler
    from tinyh5.app import build_services, hand_grid_settings
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.util import MiB
    from tinyh5.services.paths import AppPaths
    from tinyh5.services.runtime import configure_runtime
    from tinyh5.services.settings import Settings
    from tinyh5.services.types import Kind
    from tinyh5.ui.main_window import MainWindow
    from tinyh5.ui.theme.fonts import data_font, ui_font
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager
    from tinyh5.ui.watchdog import EventLoopWatchdog

    guard.install()  # the read-path guard in this process (the worker gets it from the hook)
    t_start = time.perf_counter()
    app = QApplication(sys.argv[:1])
    configure_runtime()
    budget = MemoryBudget(args.budget_mib * MiB)
    over_seen: set[str] = set()
    max_used = [0]

    def on_budget(snap: Any) -> None:
        over_seen.update(getattr(snap, "over_limit", ()))
        max_used[0] = max(max_used[0], int(getattr(snap, "used", 0)))

    budget.add_listener(on_budget)
    settings = Settings(work / "settings.ini")
    # the plot's disk cache is in the work folder (work/cache/pyramids, 13 L-4)
    services = build_services(
        budget, AppPaths(work / "config", work / "log", work / "cache"), settings=settings
    )
    icons = IconSet()
    theme = ThemeManager(app, icons, preference="light")
    window = MainWindow(services, theme, icons, settings, data_font())
    hand_grid_settings(window, settings)
    window.restore_layout()
    # pyqtgraph is imported and configured before the baseline (its +24 MB belong to it [TS7])
    window.plot_runtime().ensure_ready()
    window.show()
    window.activateWindow()
    panel = window.grid_panel()
    controller = panel.controller
    dog = EventLoopWatchdog(WATCHDOG_MS, stall_ms=STALL_MS, io=services.io, diagnostics=True)
    dog.add_ui_trace(controller.paint_trace.entries)
    dog.add_ui_trace(services.io.delivery_trace)
    # built on the UI thread (it reads that thread's CPU time); no stacks (module docstring)
    sampler = StallSampler(dog, stacks=False)
    beat = Heartbeat()
    plot_panel = window.plot_panel()
    dog.add_ui_trace(plot_panel.paint_trace.entries)
    track = PlotTrack(budget, services)
    track.install()
    plot_panel.controller.phaseChanged.connect(track.on_phase)
    worker_states: list[str] = []
    services.browse.workerStateChanged.connect(lambda state: worker_states.append(str(state)))
    fatal: dict[str, int] = {}

    def on_fatal(error: Any) -> None:
        key = f"{getattr(error, 'kind', '?')}: {getattr(error, 'user_message', '')}"
        fatal[key] = fatal.get(key, 0) + 1

    controller.fatalError.connect(on_fatal)
    datasets = tuple(DATASETS)
    result: dict[str, Any] = {
        "schema": 1,
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "budget_mib": args.budget_mib,
        "budget_bytes": args.budget_mib * MiB,
        "limit_factor": LIMIT_FACTOR,
        "jumps": args.jumps,
        "seed": args.seed,
        "datasets": [f"{f}:{p}" for f, p in datasets],
        "steps": [name for name, _ in steps],
        "plot_column": args.plot_column,
        "export_rows": args.export_rows,
        "env": {k: os.environ.get(k) for k in (*MALLOC_KEYS, CHILD_HOOK_ENV)},
        "errors": [],
    }

    def mem(tag: str) -> dict[str, Any]:
        pid = getattr(services.worker, "pid", None)
        return {
            "tag": tag,
            "t_s": round(time.perf_counter() - t_start, 2),
            "ui": sample(os.getpid()),
            "worker": sample(pid) if pid else None,
            "budget_used": budget.used(),
        }

    def elapsed_since(t0: float) -> Callable[[], bool]:
        return lambda: time.perf_counter() - t0 >= WARMUP_S

    def script() -> Generator[Wait]:
        # 1. the worker ready, a warm-up with both fonts painted, then the baseline
        yield lambda: services.worker.state == "ready"
        labels = []
        for font in (ui_font(), data_font()):
            label = QLabel("TinyH5 warm-up 0123456789 · × → ⚠ –", window)
            label.setFont(font)
            label.show()
            labels.append(label)
        yield elapsed_since(time.perf_counter())
        for label in labels:
            label.hide()
            label.deleteLater()
        t0 = time.perf_counter()
        yield lambda: time.perf_counter() - t0 >= 0.05
        gc.collect()
        gc.freeze()
        pid = getattr(services.worker, "pid", None)
        result["worker_pid_start"] = pid
        result["peak_reset"] = reset_peak(os.getpid()) and bool(pid and reset_peak(pid))
        result["baseline"] = mem("baseline")
        # 2. open the three files through the open controller (as a drop does)
        names = sorted({f for f, _ in datasets})
        paths = [str(fixtures / f) for f in names]
        if column_file is not None and column_file.name not in names:
            paths.append(str(column_file))
        model = window.model()
        window.opener().open_paths(paths)
        yield (
            lambda: (
                len(model.files()) >= len(paths)
                and all(
                    model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR) for fid, _ in model.files()
                )
            )
        )
        file_ids = {
            os.path.basename(services.browse.file_path(fid) or ""): fid for fid, _ in model.files()
        }
        result["files_open"] = mem("files_open")
        session = Session(
            window,
            services,
            panel,
            controller,
            datasets,
            file_ids,
            random.Random(args.seed),
            args.jumps,
            mem,
            track=track,
            plot_column=column_key,
            work=work,
            export_rows=args.export_rows,
            fixtures=fixtures,
        )
        # 3. the steps, under the watchdog (each stall is named by the step it fell in)
        beat.start()  # returns once its processes run: their start-up is not in the window
        dog.start()
        sampler.start()
        t_steps = time.perf_counter()
        marks: list[tuple[int, str]] = []
        for name, step in steps:
            marks.append((time.perf_counter_ns(), name))
            yield from step(session)
        result["steps_wall_s"] = round(time.perf_counter() - t_steps, 2)
        sampler.stop()
        dog.stop()
        beat.stop()
        rep = dog.report()

        def step_of(at_ns: int) -> str:
            named = [name for t, name in marks if t <= at_ns]
            return named[-1] if named else "before the steps"

        result["watchdog"] = watchdog_result(rep, dog.stall_count, step_of, sampler, beat)
        result["latency_ms"] = {k: _stats(v) for k, v in session.latency.items()}
        result["open_latency_ms"] = {k: _stats(v) for k, v in session.open_latency.items()}
        result["outcomes"] = session.outcomes
        result["dims"] = session.dims
        result["samples"] = session.samples
        result["fatal"] = fatal
        result["plot"] = track.steps
        # 4. the peaks, while both processes live
        result["end"] = mem("end")
        result["worker_pid_end"] = getattr(services.worker, "pid", None)
        result["budget"] = {
            "max_used": max_used[0],
            "over_limit_seen": sorted(over_seen),
            "peaks": {account: budget.peak(account) for account in budget.accounts},
        }
        result["ui_ru_maxrss"] = _ru_maxrss()
        result["cgroup"] = cgroup_memory()

    gen = script()
    waiting: list[Wait] = [lambda: True]
    deadline = [time.perf_counter() + STEP_TIMEOUT_S]

    def finish() -> None:
        timer.stop()
        sampler.stop()  # a step cut short left it running
        with contextlib.suppress(Exception):  # and the heartbeat's processes
            beat.stop()
        try:  # a step cut short (a timeout) runs its finally now: step 5 deletes its file
            gen.close()
        except Exception:
            result["errors"].append(traceback.format_exc()[-3000:])
        try:
            result["worker_states"] = list(worker_states)  # before shutdown stops the worker
            window.release()
            window.close()
            result["clean_shutdown"] = bool(services.shutdown(2.0))
        except Exception:
            result["errors"].append(traceback.format_exc()[-3000:])
        # an export cut short may have been renamed into place after its step gave up (13 L-4:
        # nothing large stays); the quit cancels running exports and deletes their part files
        left = [*work.glob("*.csv"), *work.glob("*.tinyh5-part")]
        for path in left:
            path.unlink(missing_ok=True)
        result["work_left"] = sorted(path.name for path in left)
        try:
            result["logged_errors"] = errors.records[:20]
            result["logged_error_count"] = len(errors.records)
            result["wall_s"] = round(time.perf_counter() - t_start, 2)
            result["swap_used_mb_end"] = _swap_used_mb()
            out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        finally:
            app.quit()  # the parent reads the JSON; a missing one fails its test

    def step() -> None:
        try:
            if waiting[0]():
                waiting[0] = next(gen)
                allowed = getattr(waiting[0], "timeout_s", STEP_TIMEOUT_S)
                deadline[0] = time.perf_counter() + float(allowed)
            elif time.perf_counter() > deadline[0]:
                code = getattr(getattr(waiting[0], "pred", waiting[0]), "__code__", None)
                where = "?" if code is None else f"{code.co_name} at line {code.co_firstlineno}"
                result["errors"].append(
                    f"a step waited more than {STEP_TIMEOUT_S:.0f} s ({where}): phase "
                    f"{controller.phase}, "
                    f"shown {panel.current()}, page {window.center().page()}, in flight "
                    f"{len(controller.in_flight)}; plot {plot_panel.current()} phase "
                    f"{plot_panel.controller.phase} status {plot_panel.controller.status_text()!r}"
                    f"; last I/O jobs {[t.label for t in services.io.trace()[-8:]]}"
                    f"; tracked step {json.dumps(track.active, default=str)[:2000]}"
                )
                finish()
        except StopIteration:
            finish()
        except Exception:
            result["errors"].append(traceback.format_exc()[-3000:])
            finish()

    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(1)
    timer.timeout.connect(step)
    timer.start()
    app.exec()
    guard.uninstall()
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

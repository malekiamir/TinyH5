"""Measure TinyH5's Milestone 5a targets (the Image tab, column statistics and data export) on
the real services and panels and write them, with the machine and the method, to the Milestone
5a section of ``docs/PERFORMANCE.md``.

    MallocLargeCache=0 uv run python scripts/measure_m5a.py                  # offscreen parts
    MallocLargeCache=0 uv run python scripts/measure_m5a.py --only image,costs --runs 5
    MallocLargeCache=0 uv run python scripts/measure_m5a.py --render-only --results DIR

Every part runs in a process of its own (``--part NAME``, internal) with
``runtime.malloc_env()``, ``TINYH5_STRICT_TIMING=1``, ``TINYH5_NO_REEXEC=1`` and
``TINYH5_APP_DIR`` in the work folder (contract 8.8, as ``measure_m4.py``). The parts drive the
real services and panels in this script's own harness window, never ``MainWindow``: a
thread-mode ``IoService`` (its ``IoContext`` with the plot cache in the part's work folder), a
spawned ``WorkerClient``, ``TaskRegistry``, ``BrowseService``, and on top of them
``ImageService`` + ``ImagePanel``, ``StatsService`` + ``StatsController`` + ``StatsPane``, or
``ExportService``, at a 512 MiB budget (the scenarios' rig) unless a row says otherwise, on the
offscreen Qt platform with ``PlotRuntime.ready`` before anything is shown.

Parts (contract 8.8, the targets of 8.4):

* ``generate``: writes ``img8k_f4.h5`` (8192 × 8192 float32, 512² chunks, gzip 1, a smooth
  field plus noise) in a child process, records its size and time and deletes it (only with
  the file's size plus 3 GiB free; the ``image`` part writes it again and deletes it at its
  end, 13 L-4).
* ``image``: overview timelines (tab shown → opened → first part → first overview frame →
  complete) of ``/images/large`` (I/O build), ``/sparse``, ``/grid_1e10x1e6`` and
  ``img8k_f4.h5`` (worker builds); detail latencies per reduction factor and route (a view set
  on the canvas → the detail's first frame); a 2 s wheel storm and the detail painted after its
  last event; streamed worker regions at a 256 MiB budget (and at 384 MiB, where ``/sparse``'s
  8 MiB gzip chunks fit the child's share); the overview task's Cancel; colormap changes on the
  panel; ``imaging.map_to_index`` over 64 slices of 2^20 float32 and ``percentile_levels`` over
  32 calls of 2^18 samples (median and max), plus the controller's own slices during the part.
* ``stats``: flows A (cache file) to D (worker scan) of the Column Statistics pane: request →
  update arrived → pane shown, the first partial after the ``SCAN`` was submitted, the partial
  cadence, and Stop → "stopped".
* ``export``: CSV and NPY of big_table and CSV of 10^7 rows of ``/series_1e9`` on the 3.6 #3
  step plan, in process (every step timed by its kind: read, format, write) and in the real
  worker (throughput, the worker's RSS before, during and after, the UI heartbeat); the decode
  counts of a 4,096-row export of ``/bigchunk_128m``; Cancel → "cancelled" and the part file
  gone; the 1 GB CSV of 8.6 (80,000,000 rows of ``/series_1e9``) only with at least 3 GiB free,
  deleted at once.
* ``costs``: one child per device pixel ratio (``QT_SCALE_FACTOR``, rule 18): 32 canvas frames
  at 1200 × 800 and at 2560 × 1440, and 32 colormap changes to their frame at 1200 × 800.
* ``native`` (``--native``; opt-in, not run in Milestone 5a, 13 L-2): the platform's own plugin
  (cocoa on macOS) for under a minute: ``/images/large`` shown, a wheel storm and colormap
  changes with their frames.

Each number is the median of ``--runs`` runs (7), the range in brackets, unless a row says
otherwise. The swap in use and the load average are read before and after every part; a part is
flagged noisy when swap moved by more than 100 MB or the 1-minute load exceeded 4. The report
section between this script's two marker comments is rewritten; without the markers it goes
after Milestone 4's end marker and *Milestone 4 notes*; everything else in the file, including
the hand-written *Milestone 5a notes* after the end marker, is kept. This script imports only
marker-free helpers from ``measure_m2.py``, ``measure_m3.py`` and ``measure_m4.py`` and nothing
of ``tinyh5.app`` or ``tinyh5.ui.main_window``.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import logging
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

from measure_m2 import (
    ErrorLog,
    Machine,
    Ui,
    fmt_mb,
    fmt_ms,
    fmt_range,
    generate,
    load_text,
    machine_lines,
    rss_peak,
    swap_used_mb,
)
from measure_m3 import PartData, cell, run_child
from measure_m4 import dog_summary, finite, frozen_gc, ms_ns, run_ticks

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
BEGIN_MARK: Final = (
    "<!-- measure_m5a.py: begin (generated; edits between the markers are overwritten) -->"
)
END_MARK: Final = "<!-- measure_m5a.py: end -->"
#: Where the block goes when its markers are missing: after Milestone 4's end marker and notes.
M4_END_MARK: Final = "<!-- measure_m4.py: end -->"
M4_NOTES_HEADING: Final = "## Milestone 4 notes"
NOTES_HEADING: Final = "## Milestone 5a notes"
TITLE: Final = "# TinyH5 performance (Milestone 5a: image, statistics, export)"
PARTS: Final = ("generate", "image", "stats", "export", "costs", "native")
#: Parts that run only when asked for (``--native`` shows a window).
OPTIONAL_PARTS: Final = frozenset({"native"})
#: Parts whose own process starts no Qt (the ``costs`` coordinator starts one child per ratio).
NO_QT_PARTS: Final = frozenset({"generate"})
PART_TIMEOUT_S: Final = 3_600
WAIT_S: Final = 60.0
BUILD_WAIT_S: Final = 300.0
#: The scenarios' rig budget and window (8.3, 8.4).
BUDGET_MIB: Final = 512
#: The budgets of the streamed worker regions (8.8; wave-3 gate open issue 1).
REGION_BUDGETS_MIB: Final = (256, 384)
WINDOW: Final = (1200, 800)
SHOW_SIZE: Final = (800, 760)
BIG_WINDOW: Final = (2560, 1440)
#: 8.8's noisy flag (as Milestone 4's).
NOISY_SWAP_MB: Final = 100.0
NOISY_LOAD: Final = 4.0
#: Watchdog of the measuring windows: 5 ms ticks, stalls from 40 ms (as Milestone 4's).
WATCHDOG_MS: Final = 5
STALL_MS: Final = 40.0
#: 8.4's counts.
MAP_SLICES: Final = 64
PERCENTILE_CALLS: Final = 32
FRAMES: Final = 32
COLORMAP_CHANGES: Final = 32
#: Strict local limits of 8.4 (ms, MB/s, bytes).
FIRST_PAINT_MS: Final = 400.0
WORKER_COMPLETE_MS: Final = 1_500.0
DETAIL_MS: Final = 250.0
MAP_MEDIAN_MS: Final = 6.0
MAP_MAX_MS: Final = 12.0
PERCENTILE_MEDIAN_MS: Final = 5.0
PERCENTILE_MAX_MS: Final = 12.0
FRAME_MEDIAN_MS: Final = 16.0
FRAME_MAX_MS: Final = 25.0
STATS_SHOWN_MS: Final = 150.0
STATS_IO_EXACT_MS: Final = 1_000.0
STATS_FIRST_PARTIAL_MS: Final = 300.0
CANCEL_MS: Final = 200.0
CSV_MIXED_MB_S: Final = 15.0
CSV_FILL_MB_S: Final = 60.0
NPY_MB_S: Final = 40.0
EXPORT_GROWTH_BYTES: Final = 64 * 10**6
GAP_LIMIT_MS: Final = 100.0
P99C_LIMIT_MS: Final = 50.0
#: The detail factors measured on the canvas (8.4: ``/images/large`` k = 1..8), and the device
#: pixels a view of factor k leaves out on each axis (see ``ImageSession.view_at``).
DETAIL_FACTORS: Final = (1, 2, 4, 8)
VIEW_MARGIN_PX: Final = 4
#: The wheel storm (I1's): 200 notches 10 ms apart, 10 in then 10 out about a moving pointer.
STORM_EVENTS: Final = 200
STORM_SPACING_MS: Final = 10
STORM_GROUP: Final = 10
#: ``/sparse``: 1024² chunks; the written ones (manifest) the detail runs centre on.
SPARSE_CHUNK: Final = 1024
SPARSE_WRITTEN: Final = ((512, 64), (511, 63), (513, 65), (796, 5), (201, 108), (558, 112), (1, 1))
#: 4 × 4-chunk boxes of ``/sparse`` holding two or three written chunks (16-24 MiB decoded),
#: the worker route's regions at ``kr = kc = 2`` (the wave-3 gate's box first).
SPARSE_BOXES: Final = ((511, 63), (0, 0), (1021, 125), (510, 62), (512, 64), (509, 61), (1022, 126))
#: The region of a box is asked for at 2048 × 2048 device pixels (kr = kc = 2) with the I/O
#: route capped at 8 MiB, so 16-24 MiB go to the worker (the wave-3 gate's setup).
BOX_TARGET: Final = (2048, 2048)
FORCED_IO_REGION_BYTES: Final = 8 * 2**20
#: The 1 GB CSV of 8.6: rows 0..79,999,999 of ``/series_1e9`` with row numbers and column names.
CSV_1GB_ROWS: Final = 80_000_000
CSV_1GB_BYTES: Final = 1_037_615_190
#: ``/series_1e9``'s fill-dominated CSV (8.4): rows 0..10^7.
SERIES_ROWS: Final = 10_000_000
#: The 4,096-row ``/bigchunk_128m`` export (gate 2 (d)) at a raised budget.
BIGCHUNK_ROWS: Final = 4_096
BIGCHUNK_PARENT_BUDGET: Final = 4 * 2**30
#: Free disk kept beyond a part's measurement files (13 L-4), and the 1 GB export's own rule.
FREE_MARGIN: Final = 3 * 2**30
CSV_1GB_FREE: Final = 3 * 2**30
#: RSS sampling of the worker during exports.
RSS_SAMPLE_MS: Final = 50
#: big_table's fixed-size fields (NPY refuses the variable-length ``note``, 5.3).
TABLE_FIXED_RUNS: Final = ((0, 5), (6, 1))
OVERVIEW_TASK: Final = "Building image overview of "
#: Statistics phases whose rows carry values (a partial or the exact result), and those that end
#: a request (5.2).
_VALUED: Final = frozenset({"scanning", "exact"})
_ENDED: Final = ("exact", "failed", "stopped", "not_numeric", "unavailable")

# ============================================================================== generated files
MAKE_IMAGE: Final = """
import sys
import h5py
import numpy as np

out, n, chunk = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(20261114)
cols = np.arange(n, dtype=np.float64)
wave_c = np.cos(cols * (2 * np.pi / 2700.0))
ramp_c = cols / n
with h5py.File(out, "w", libver="latest") as f:
    d = f.create_dataset(
        "image", shape=(n, n), dtype="<f4", chunks=(chunk, chunk),
        compression="gzip", compression_opts=1,
    )
    for r0 in range(0, n, chunk):
        rows = np.arange(r0, r0 + chunk, dtype=np.float64)[:, None]
        v = 100.0 * np.sin(rows * (2 * np.pi / 3100.0)) * wave_c[None, :]
        v += 40.0 * np.cos((rows / n - ramp_c[None, :]) * 9.0)
        v += rng.standard_normal((chunk, n)) * 2.0
        d[r0 : r0 + chunk] = (np.round(v * 256.0) / 256.0).astype(np.float32)
"""


@dataclass(frozen=True)
class FileSpec:
    """One measurement file: its generator and arguments, its dataset and its expected size
    (for the free-space check)."""

    filename: str
    dataset: str
    script: str
    args: tuple[object, ...]
    expect_bytes: int
    description: str
    contract: str


FILES: Final[dict[str, FileSpec]] = {
    "img8k_f4": FileSpec(
        "img8k_f4.h5",
        "/image",
        MAKE_IMAGE,
        (8192, 512),
        260_000_000,
        "8192 × 8192 f4 (256 MiB of values), 512² chunks, gzip 1, a smooth field plus noise "
        "(in steps of 1/256)",
        "≈ 150-250 MB (8.8)",
    ),
}

#: The image datasets: key -> (fixture file or ``FILES`` key, dataset, label).
IMAGES: Final[dict[str, tuple[str, str, str]]] = {
    "images_large": ("zoo.h5", "/images/large", "`/images/large` (2048² u1, gzip 512² chunks)"),
    "sparse": (
        "huge_sparse.h5",
        "/sparse",
        "`/sparse` (1,049,076 × 131,372 f8, 12 written gzip 1024² chunks)",
    ),
    "grid": (
        "huge_sparse.h5",
        "/grid_1e10x1e6",
        "`/grid_1e10x1e6` (10^10 × 10^6 i8, 12 written chunks, stretched)",
    ),
    "img8k": ("img8k_f4", "/image", "`img8k_f4.h5` (8192² f4, gzip 1, 512² chunks)"),
}
#: The datasets of the detail runs, with the factor the overview is at least as fine from.
DETAIL_IMAGES: Final = ("images_large", "sparse", "img8k")
STORM_IMAGES: Final = ("images_large", "sparse")
#: Statistics flows (3.5): key -> (fixture file, dataset, members, label).
STATS_FLOWS: Final[dict[str, tuple[str, str, tuple[tuple[str, ...], ...], str]]] = {
    "B": ("huge_contig.h5", "/contig_200g", ((),), "B constant, `/contig_200g`"),
    "C": (
        "big_table.h5",
        "/table",
        (("value",), ("id",), ("ts",)),
        "C I/O scan, big_table `value`, `id`, `ts`",
    ),
    "D": ("huge_sparse.h5", "/series_1e9", ((),), "D worker scan, `/series_1e9`"),
    "A": ("huge_sparse.h5", "/series_1e9", ((),), "A cache file, `/series_1e9`"),
}
#: Export cases: key -> (fixture file, dataset, format, label, threshold MB/s).
EXPORTS: Final[dict[str, tuple[str, str, str, str, float]]] = {
    "big_table_csv": (
        "big_table.h5",
        "/table",
        "csv",
        "CSV, big_table all 7 fields + row numbers (mixed)",
        CSV_MIXED_MB_S,
    ),
    "series_csv": (
        "huge_sparse.h5",
        "/series_1e9",
        "csv",
        "CSV, `/series_1e9` rows 0..10^7 + row numbers (fill-dominated)",
        CSV_FILL_MB_S,
    ),
    "big_table_npy": (
        "big_table.h5",
        "/table",
        "npy",
        "NPY, big_table's six fixed-size fields",
        NPY_MB_S,
    ),
}


# ============================================================================== records
@dataclass
class Context:
    fixtures: Path
    runs: int
    work: Path
    result: PartData
    dpr: int = 0


class Clock:
    """Every canvas paint ``(part, started_ns, ms)`` (the canvas' ``PaintTrace`` protocol, no
    ring limit), so a frame after any moment of a part can be found. UI thread."""

    def __init__(self) -> None:
        self.frames: list[tuple[str, int, float]] = []

    def record(self, part: str, started_ns: int, duration_ms: float) -> None:
        self.frames.append((part, int(started_ns), float(duration_ms)))

    def entries(self) -> list[tuple[str, int, float]]:
        """The last 512 entries (the watchdog's stall report reads them)."""
        return list(self.frames[-512:])

    def painted_after(self, t_ns: int, part: str = "image") -> int | None:
        """The end (ns) of the first ``part`` frame started at or after ``t_ns``."""
        for name, started, ms in self.frames:
            if name == part and started >= t_ns:
                return started + round(ms * 1e6)
        return None

    def frame_ms(self, t0: int, t1: int, part: str = "image") -> list[float]:
        return [ms for name, s, ms in self.frames if name == part and t0 <= s <= t1]


class Services:
    """The services a harness needs, built as ``app.build_services`` builds them (the stat
    probe, a thread-mode ``IoService`` whose context owns the plot cache in this session's
    folder, the worker client, the task registry and the browse service), without importing
    ``tinyh5.app``. UI thread."""

    counter = 0

    def __init__(self, work: Path, budget_mib: int, *, budget_bytes: int | None = None) -> None:
        from tinyh5.core.budget import MemoryBudget
        from tinyh5.core.util import MiB
        from tinyh5.services.browse import BrowseService
        from tinyh5.services.io_context import IoContext
        from tinyh5.services.io_service import IoService
        from tinyh5.services.plot_cache import CACHE_SUBDIR
        from tinyh5.services.settings import Settings
        from tinyh5.services.statprobe import StatProbe
        from tinyh5.services.tasks import TaskRegistry
        from tinyh5.services.worker_client import WorkerClient

        Services.counter += 1
        self.folder = work / f"session{Services.counter}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.settings: Any = Settings(self.folder / "settings.ini")
        self.budget: Any = MemoryBudget(budget_bytes or budget_mib * MiB)
        self.cache_root = self.folder / "cache" / CACHE_SUBDIR
        stat = StatProbe()
        budget, root, cap = self.budget, self.cache_root, int(self.settings.cache_cap_bytes())

        def context() -> Any:
            ctx = IoContext(budget, stat_probe=stat, cache_root=root)
            ctx.set_plot_cache_cap(cap)
            return ctx

        self.stat: Any = stat
        self.io: Any = IoService(context, mode="thread")
        self.worker: Any = WorkerClient(self.budget)
        self.tasks: Any = TaskRegistry()
        self.browse: Any = BrowseService(self.io, self.worker, self.tasks, self.budget, stat)
        self.files: dict[str, int] = {}
        self._closed = False

    def start(self, ui: Ui) -> None:
        self.worker.start()
        worker = self.worker
        ui.wait(lambda: worker.state == "ready" and worker.pid is not None, what="worker ready")

    def open(self, ui: Ui, path: Path) -> int:
        key = str(path)
        if key not in self.files:
            browse = self.browse
            fid = int(browse.open_file(key))
            ui.wait(lambda: browse.file_info(fid) is not None, what=f"{path.name} open")
            self.files[key] = fid
        return self.files[key]

    def open_paths(self) -> tuple[str, ...]:
        return tuple(os.path.abspath(p) for p in self.files)

    def steps_idle(self) -> bool:
        return not getattr(self.worker, "_steps", None)

    def io_idle(self) -> bool:
        return bool(self.io.pending_count() == 0 and self.io.busy() is None)

    def clear_cache(self) -> int:
        """Delete the plot cache's files (statistics flows that must scan); bytes removed."""
        removed = 0
        if self.cache_root.is_dir():
            for entry in self.cache_root.iterdir():
                with contextlib.suppress(OSError):
                    removed += entry.stat().st_size
                    entry.unlink()
        return removed

    def worker_rss(self) -> int | None:
        pid = self.worker.pid
        if not pid:
            return None
        try:
            import psutil

            return int(psutil.Process(int(pid)).memory_info().rss)
        except Exception:
            return None

    def close(self, timeout: float = 2.0) -> bool:
        """Stop the browse service (and the I/O thread), the worker and the stat probe."""
        if self._closed:
            return True
        self._closed = True
        clean = bool(self.browse.shutdown(timeout))
        self.worker.close(timeout)
        self.stat.close()
        for qobject in (self.browse, self.worker, self.tasks):  # no Qt parent: deleted here
            qobject.deleteLater()
        return clean


def _host(ui: Ui, size: tuple[int, int]) -> Any:
    """A top-level widget with a vertical layout, shown and resized to ``size`` (after the
    show: a larger window is clamped to the offscreen screen before it)."""
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    host.resize(*SHOW_SIZE)
    host.show()

    def exposed() -> bool:
        handle: Any = cast("Any", host.windowHandle())
        return handle is not None and bool(handle.isExposed())

    ui.wait(exposed, what="harness window exposed")
    host.resize(*size)
    ui.wait(lambda: host.width() == size[0], what="harness window resized")
    return host


def watchdog(io: Any, clock: Clock | None) -> Any:
    from tinyh5.ui.watchdog import EventLoopWatchdog

    dog = EventLoopWatchdog(interval_ms=WATCHDOG_MS, stall_ms=STALL_MS, io=io)
    if clock is not None:
        dog.add_ui_trace(clock.entries)
    return dog


# ============================================================================== image harness
class ImageSession:
    """``ImagePanel`` on the real ``ImageService`` (recorders connected before the panel, so
    they see each signal before the controller does) and a spawned worker, in a 1200 × 800
    harness window with ``PlotRuntime.ready`` before anything is shown. The canvas' paints go
    to a :class:`Clock`; ``imaging.map_to_index`` and ``percentile_levels`` calls are timed by
    the part's spies."""

    def __init__(
        self,
        ui: Ui,
        work: Path,
        *,
        budget_mib: int = BUDGET_MIB,
        size: tuple[int, int] = WINDOW,
        **image_kw: Any,
    ) -> None:
        from tinyh5.services.image_service import ImageService
        from tinyh5.ui.image.panel import ImagePanel
        from tinyh5.ui.plot.runtime import PlotRuntime

        self.ui = ui
        self.base = Services(work, budget_mib)
        b = self.base
        self.image: Any = cast(
            "Any", ImageService(b.io, b.worker, b.browse, b.tasks, b.budget, b.settings, **image_kw)
        )
        self.opened: list[tuple[int, Any]] = []
        self.updates: list[tuple[int, Any]] = []
        self.parts: list[tuple[int, Any]] = []
        self.ready: list[tuple[int, Any]] = []
        self.failed: list[tuple[int, Any]] = []
        self.requests: list[tuple[int, Any]] = []
        self.layers: list[tuple[int, int | None, tuple[int, int, int, int, int] | None]] = []
        self.phases: list[tuple[int, str]] = []
        self.statuses: list[tuple[int, str]] = []
        image = self.image
        image.opened.connect(lambda o: self.opened.append((time.perf_counter_ns(), o)))
        image.updated.connect(lambda u: self.updates.append((time.perf_counter_ns(), u)))
        image.regionPart.connect(lambda p: self.parts.append((time.perf_counter_ns(), p)))
        image.regionReady.connect(lambda r: self.ready.append((time.perf_counter_ns(), r)))
        image.failed.connect(lambda f: self.failed.append((time.perf_counter_ns(), f)))
        real = image.request_region

        def record(request: Any) -> None:
            self.requests.append((time.perf_counter_ns(), request))
            real(request)

        image.request_region = record
        self.host = _host(ui, size)
        self.runtime: Any = PlotRuntime(self.host)
        self.runtime.ensure_ready()
        self.panel: Any = ImagePanel(
            image, b.browse, b.budget, b.settings, self.runtime, ui.icons, self.host, theme=ui.theme
        )
        self.host.layout().addWidget(self.panel)
        c = self.panel.controller
        c.layersChanged.connect(self._on_layers)  # after the panel's: the canvas has them
        c.phaseChanged.connect(lambda p: self.phases.append((time.perf_counter_ns(), str(p))))
        c.statusChanged.connect(lambda x: self.statuses.append((time.perf_counter_ns(), str(x))))
        self.clock = Clock()
        self._traced = False
        b.start(ui)
        ui.idle(100)

    # ----------------------------------------------------------------------------- recorders
    def _on_layers(self) -> None:
        c = self.panel.controller
        ov, d = c.overview, c.detail
        detail = None if d is None else (id(d), int(d.r0), int(d.c0), int(d.kr), int(d.kc))
        self.layers.append((time.perf_counter_ns(), None if ov is None else id(ov), detail))

    def reset(self) -> None:
        for records in (
            self.opened, self.updates, self.parts, self.ready, self.failed, self.requests,
            self.layers, self.phases, self.statuses, self.clock.frames,
        ):  # fmt: skip
            records.clear()

    # ------------------------------------------------------------------------------- helpers
    @property
    def c(self) -> Any:
        return self.panel.controller

    @property
    def canvas(self) -> Any:
        return self.panel.canvas()

    def wait(self, pred: Callable[[], bool], timeout_s: float = WAIT_S, what: str = "") -> None:
        self.ui.wait(pred, timeout_s, what=what or "the image")

    def show(self, fid: int, path: str) -> None:
        """``ImagePanel.show_dataset`` (the stack's call when the tab is shown); the canvas'
        paints go to the clock from its creation on."""
        self.panel.show_dataset(fid, path)
        canvas = self.canvas
        if canvas is not None and not self._traced:
            canvas.set_paint_trace(self.clock)
            self._traced = True

    def wait_painted(self, t_ns: int) -> None:
        """Until a canvas frame started at or after ``t_ns``."""
        clock = self.clock
        self.wait(lambda: clock.painted_after(t_ns) is not None, 20.0, "a canvas frame")

    def settled(self) -> bool:
        """No mapping left and no detail request in flight (or pending)."""
        from tinyh5.ui.image.controller import LOADING_SUFFIX

        c = self.c
        return bool(not c.mapping_pending() and LOADING_SUFFIX not in c.status_text())

    def wait_ready(self, timeout_s: float = BUILD_WAIT_S) -> None:
        c = self.c
        self.wait(
            lambda: c.phase in ("ready", "error", "empty", "stopped") and self.settled(),
            timeout_s,
            "the overview complete",
        )
        if c.phase != "ready":
            raise RuntimeError(f"the image ended {c.phase!r}: {c.status_text()!r}")

    def leave(self) -> None:
        """Leave the dataset (the overview dropped, builds and regions cancelled) and wait until
        the worker runs no step job and the I/O thread is idle."""
        self.panel.clear()
        b = self.base
        self.wait(lambda: b.steps_idle() and b.io_idle(), BUILD_WAIT_S, "the image left")
        self.ui.idle(30)

    def watchdog(self) -> Any:
        return watchdog(self.base.io, self.clock)

    def task_id(self, prefix: str) -> int | None:
        tasks = self.base.tasks._tasks.values()
        found = [t.task_id for t in tasks if str(t.label).startswith(prefix)]
        return int(found[0]) if found else None

    def view_at(self, centre: tuple[int, int], k: float) -> Any:
        """The data rectangle of reduction factor ``k`` around ``centre``, inside the image
        where it fits: ``k`` × the device target less :data:`VIEW_MARGIN_PX` device pixels on
        each axis, from a whole data row and column, so that the controller's outward snapping
        to whole pixels (and the aspect lock's widening of one side) keeps
        ``ceil(rows / target) = k`` instead of ``k + 1``."""
        from tinyh5.ui.image.model import ViewRect

        th, tw = self.canvas.device_target()
        opened = self.c.opened
        rows, cols = int(opened.rows), int(opened.cols)
        h = max(1.0, k * (th - VIEW_MARGIN_PX))
        w = max(1.0, k * (tw - VIEW_MARGIN_PX))

        def start(mid: int, span: float, extent: int) -> float:
            if span >= extent:
                return (extent - span) / 2.0
            return float(min(max(0, math.floor(mid - span / 2.0)), math.floor(extent - span)))

        r0, c0 = start(centre[0], h, rows), start(centre[1], w, cols)
        return ViewRect(r0, r0 + h, c0, c0 + w)

    def close(self) -> bool:
        self.panel.release()
        self.image.shutdown()
        clean = self.base.close()
        self.host.close()
        self.host.deleteLater()
        self.image.deleteLater()
        self.ui.idle(50)
        return clean


@contextlib.contextmanager
def imaging_spies(out: dict[str, list[Any]]) -> Iterator[None]:
    """Every ``imaging.map_to_index`` call (``(pixels, ms)``) and ``percentile_levels`` call
    (``ms``) of the controller, timed (the controller calls them through the module)."""
    from tinyh5.core import imaging

    real_map, real_pct = imaging.map_to_index, imaging.percentile_levels

    def map_spy(  # noqa: PLR0917  (map_to_index's own signature)
        values: Any, lo: float, hi: float, index: Any, start: int, stop: int
    ) -> None:
        t0 = time.perf_counter_ns()
        real_map(values, lo, hi, index, start, stop)
        out.setdefault("map", []).append([stop - start, (time.perf_counter_ns() - t0) / 1e6])

    def pct_spy(values: Any, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter_ns()
        result = real_pct(values, *args, **kwargs)
        out.setdefault("percentiles", []).append((time.perf_counter_ns() - t0) / 1e6)
        return result

    imaging.map_to_index = map_spy  # type: ignore[assignment]
    imaging.percentile_levels = pct_spy
    try:
        yield
    finally:
        imaging.map_to_index = real_map
        imaging.percentile_levels = real_pct


def _image_path(ctx: Context, key: str, made: dict[str, Path | None]) -> Path | None:
    filename = IMAGES[key][0]
    if filename in FILES:
        return made.get(filename)
    return ctx.fixtures / filename


def _overview_run(s: ImageSession, fid: int, path: str) -> dict[str, Any]:
    """The tab shown (``show_dataset``) → opened → the first overview part → the first
    overview frame → complete (``OverviewDone``) → its last frame."""
    s.leave()
    s.reset()
    dog = s.watchdog()
    with frozen_gc():
        dog.start()
        t0 = time.perf_counter_ns()
        s.show(fid, path)
        s.wait_ready()
        s.ui.idle(100)
        dog.stop()
    c = s.c
    opened = c.opened
    first_layer = next((t for t, ov, _d in s.layers if ov is not None), None)
    last_layer = s.layers[-1][0] if s.layers else None
    parts = [(t, u) for t, u in s.updates if u.part is not None]
    done = next(((t, u.done) for t, u in s.updates if u.done is not None), None)
    first_paint = s.clock.painted_after(first_layer) if first_layer is not None else None
    last_paint = s.clock.painted_after(last_layer) if last_layer is not None else None
    t_open = s.opened[0][0] if s.opened else None
    timeline = [
        [round(ms_ns(t, t0), 1), int(u.part.rows_done)]
        for t, u in parts[:: max(1, len(parts) // 12)]
    ]
    return {
        "flow": str(opened.flow),
        "rows": int(opened.rows),
        "cols": int(opened.cols),
        "factors": [int(f) for f in opened.factors],
        "decode_bytes": int(opened.decode_bytes),
        "opened_ms": ms_ns(t_open, t0) if t_open is not None else None,
        "first_part_ms": ms_ns(parts[0][0], t0) if parts else None,
        "first_paint_ms": ms_ns(first_paint, t0) if first_paint is not None else None,
        "complete_ms": ms_ns(done[0], t0) if done is not None else None,
        "complete_painted_ms": ms_ns(last_paint, t0) if last_paint is not None else None,
        "elapsed_ms": round(float(done[1].elapsed_ms), 1) if done is not None else None,
        "parts": len(parts),
        "timeline": timeline,
        "status": str(c.status_text()),
        "watchdog": dog_summary(dog),
    }


def _detail_outcome(s: ImageSession, t0: int, since: int) -> dict[str, Any]:
    """What the view at ``t0`` got: the last region request from ``since`` on, its answer, and
    the first frame (from ``t0`` on) that drew the detail it asked for; without a detail drawn
    for it (no request, the overview route, a result for an older view dropped) the first frame
    from ``t0`` on, which shows the overview there. A refused or failed request has no
    latency."""
    requests = [r for t, r in s.requests if t >= since]
    c = s.c
    out: dict[str, Any] = {"requests": len(requests), "status": str(c.status_text())}

    def overview_frame() -> dict[str, Any]:
        painted = s.clock.painted_after(t0)
        out.update(
            outcome="overview",
            latency_ms=ms_ns(painted, t0) if painted is not None else None,
        )
        return out

    if not requests:
        return overview_frame()
    req = requests[-1]
    out.update(kr=int(req.kr), kc=int(req.kc), region=[req.r0, req.r1, req.c0, req.c1])
    answers = [r for t, r in s.ready if r.seq == req.seq and t >= since]
    parts = [p for t, p in s.parts if p.seq == req.seq and t >= since]
    failures = [str(f.error.kind) for t, f in s.failed if t >= since and f.op == "region"]
    out["parts"] = len(parts)
    out["failures"] = failures
    if answers:
        out.update(route=str(answers[-1].route), decode_bytes=int(answers[-1].decode_bytes))
    installed = next(
        (
            t
            for t, _ov, d in s.layers
            if t >= since
            and d is not None
            and (d[1], d[2], d[3], d[4]) == (req.r0, req.c0, req.kr, req.kc)
        ),
        None,
    )
    if installed is None:
        if c.no_room:
            out.update(outcome="no room", latency_ms=None)
            return out
        if failures:
            out.update(outcome="failed", latency_ms=None)
            return out
        return overview_frame()
    start = max(installed, t0)
    painted = s.clock.painted_after(start)
    out["outcome"] = "detail"
    out["mapped_ms"] = ms_ns(start, t0)
    out["latency_ms"] = ms_ns(painted, t0) if painted is not None else None
    return out


def _detail_run(s: ImageSession, centre: tuple[int, int], k: int) -> dict[str, Any]:
    """The canvas shows the view ``k`` data pixels per device pixel around ``centre`` (one
    ``set_view_rect``: the canvas' ``rangeChanged`` → ``ImageController.on_view``) → the first
    frame of the detail it asked for (or of the overview when it asks for none)."""
    rect = s.view_at(centre, k)
    s.reset()
    since = time.perf_counter_ns()
    with frozen_gc():
        t0 = time.perf_counter_ns()
        s.canvas.set_view_rect(rect)
        s.ui.idle(5)
        s.wait(s.settled, WAIT_S, "the detail")
        s.ui.idle(60)
    out = _detail_outcome(s, t0, since)
    out["k"] = k
    return out


def _storm_run(s: ImageSession, centre: tuple[int, int], k: float) -> dict[str, Any]:
    """I1's storm: from the view ``k`` around ``centre``, a wheel notch every 10 ms for 2 s
    (10 in, 10 out, about a pointer moving across the view), then the detail of the final view
    painted after the last event."""
    from PySide6.QtCore import QPointF

    from tests.ui import imagedriver, plotdriver

    s.canvas.set_view_rect(s.view_at(centre, k))
    s.ui.idle(5)
    s.wait(s.settled, WAIT_S, "the storm's start")
    s.ui.idle(50)
    s.reset()
    vp = s.canvas.viewport()
    w, h = float(vp.width()), float(vp.height())
    events: list[int] = []

    def notch(i: int) -> None:
        f = i / STORM_EVENTS
        pos = QPointF(w * (0.25 + 0.5 * f), h * (0.3 + 0.4 * (1.0 - f)))
        delta = 120 if (i // STORM_GROUP) % 2 == 0 else -120
        imagedriver.send_wheel(s.canvas, pos, delta)
        events.append(time.perf_counter_ns())

    dog = s.watchdog()
    since = time.perf_counter_ns()
    with plotdriver.plot_events():
        dog.start()
        run_ticks(s.ui, s.host, STORM_SPACING_MS, STORM_EVENTS, notch)
        t_last = events[-1]
        s.ui.idle(5)
        s.wait(s.settled, WAIT_S, "the storm's detail")
        s.ui.idle(100)
        dog.stop()
    # the final view's region may have been asked for during the storm (single flight: the
    # last request then is the one whose detail stays); the latency counts from the last event
    after = any(t >= t_last for t, _r in s.requests)
    out = _detail_outcome(s, t_last, t_last if after else since)
    out["events"] = len(events)
    out["requests_during"] = len([1 for t, _r in s.requests if since <= t < t_last])
    out["frames"] = len(s.clock.frame_ms(since, t_last))
    out["watchdog"] = dog_summary(dog)
    return out


def _cancel_run(s: ImageSession, fid: int, path: str) -> dict[str, Any]:
    """The overview task's Cancel after the first worker part: ms to phase "stopped" on the UI
    and to the worker running no step job (its reply)."""
    s.leave()
    s.reset()
    s.show(fid, path)
    c = s.c
    s.wait(
        lambda: (
            any(u.part is not None for _t, u in s.updates)
            or c.phase in ("ready", "stopped", "error", "empty")
        ),
        BUILD_WAIT_S,
        "a worker part",
    )
    task = s.task_id(OVERVIEW_TASK)
    if c.phase != "building" or task is None:
        s.wait_ready()
        return {"outcome": "finished before the cancel"}
    t0 = time.perf_counter_ns()
    s.base.tasks.cancel(task)
    s.wait(lambda: c.phase == "stopped", WAIT_S, "the stopped phase")
    t_ui = next(t for t, p in s.phases if p == "stopped" and t >= t0)
    s.wait(s.base.steps_idle, WAIT_S, "the build ended in the worker")
    t_worker = time.perf_counter_ns()
    return {
        "outcome": "stopped",
        "ui_ms": ms_ns(t_ui, t0),
        "worker_ms": ms_ns(t_worker, t0),
        "status": str(c.status_text()),
    }


def _colormap_changes(s: ImageSession) -> list[float]:
    """``ImagePanel.set_colormap`` of the next map until its frame is painted (ms; the frame's
    end), on the shown image at its fitted view."""
    names = ("magma", "gray", "diverging", "viridis")
    out = []
    for k in range(COLORMAP_CHANGES):
        t0 = time.perf_counter_ns()
        s.panel.set_colormap(names[k % 4])
        s.canvas.viewport().update()
        s.wait_painted(t0)
        painted = s.clock.painted_after(t0)
        if painted is not None:
            out.append(round(ms_ns(painted, t0), 3))
        s.wait(s.settled, WAIT_S, "the colormap settled")
    return out


def _centres(key: str, rows: int, cols: int, n: int) -> list[tuple[int, int]]:
    if key == "sparse":
        return [
            (cr * SPARSE_CHUNK + SPARSE_CHUNK // 2, cc * SPARSE_CHUNK + SPARSE_CHUNK // 2)
            for cr, cc in (SPARSE_WRITTEN[i % len(SPARSE_WRITTEN)] for i in range(n))
        ]
    return [
        (rows // 4 + (i * 977) % (rows // 2), cols // 4 + (i * 1471) % (cols // 2))
        for i in range(n)
    ]


def _bench_imaging(runs: dict[str, Any]) -> None:
    """8.4's micro-benchmarks on the UI thread: 64 slices of 2^20 float32 (a 2^22-element
    layer with NaNs) and 32 percentile calls of 2^18 samples (median and max)."""
    import numpy as np

    from tinyh5.core import imaging

    rng = np.random.default_rng(9)
    values = rng.normal(size=imaging.DETAIL_MAX_PIXELS).astype(np.float32)
    values[::97] = np.nan
    out = np.zeros(values.size, dtype=np.uint8)
    step = imaging.MAP_SLICE_PIXELS
    mapping, pct = [], []
    with frozen_gc():
        for i in range(MAP_SLICES):
            start = (i * step) % values.size
            t0 = time.perf_counter_ns()
            imaging.map_to_index(values, -1.0, 1.0, out, start, start + step)
            mapping.append(round((time.perf_counter_ns() - t0) / 1e6, 4))
        for _ in range(PERCENTILE_CALLS):
            t0 = time.perf_counter_ns()
            imaging.percentile_levels(values)
            pct.append(round((time.perf_counter_ns() - t0) / 1e6, 4))
    runs["mapping_bench_ms"] = mapping
    runs["percentile_bench_ms"] = pct


def _image_main(ctx: Context, ui: Ui, made: dict[str, Path | None]) -> None:
    """The 512 MiB session: overviews, details, storms, the build's Cancel, colormaps."""
    res = ctx.result
    s = ImageSession(ui, ctx.work)
    try:
        zoo = s.base.open(ui, ctx.fixtures / "zoo.h5")
        s.show(zoo, "/images/gray")  # the canvas is built once, before any measured run
        s.wait_ready()
        fids: dict[str, int] = {}
        for key in IMAGES:
            path = _image_path(ctx, key, made)
            if path is not None:
                fids[key] = s.base.open(ui, path)
        overviews: dict[str, list[dict[str, Any]]] = {}
        for key, fid in fids.items():
            dataset = IMAGES[key][1]
            runs = []
            for k in range(ctx.runs):
                runs.append(_overview_run(s, fid, dataset))
                print(f"image: overview {key} run {k + 1}: {runs[-1]['complete_ms']}", flush=True)
            overviews[key] = runs
        res.data["overview"] = overviews
        details: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for key in DETAIL_IMAGES:
            if key not in fids:
                continue
            s.leave()
            s.show(fids[key], IMAGES[key][1])
            s.wait_ready()
            opened = s.c.opened
            centres = _centres(key, int(opened.rows), int(opened.cols), ctx.runs)
            per: dict[str, list[dict[str, Any]]] = {}
            for k in DETAIL_FACTORS:
                per[str(k)] = [_detail_run(s, centre, k) for centre in centres]
                print(f"image: detail {key} k {k}: {per[str(k)][-1]}", flush=True)
            details[key] = per
            if key in STORM_IMAGES:
                start_k = 1.0 if key == "images_large" else 4.0
                storms = [_storm_run(s, centre, start_k) for centre in centres]
                res.data.setdefault("storm", {})[key] = storms
                print(f"image: storm {key}: {storms[-1].get('latency_ms')}", flush=True)
        res.data["detail"] = details
        target = s.canvas.device_target() if s.canvas is not None else None
        res.data["device_target"] = list(target) if target is not None else None
        cancel_key = "img8k" if "img8k" in fids else "sparse"
        cancels = [_cancel_run(s, fids[cancel_key], IMAGES[cancel_key][1]) for _ in range(ctx.runs)]
        res.data["cancel"] = {"file": cancel_key, "runs": cancels}
        s.leave()
        s.show(zoo, "/images/large")
        s.wait_ready()
        s.canvas.fit()
        s.ui.idle(5)
        s.wait(s.settled, WAIT_S, "the fitted view")
        with frozen_gc():
            res.data["colormap_panel_ms"] = _colormap_changes(s)
        s.leave()
    finally:
        s.close()


def _region_box(cr: int, cc: int) -> tuple[int, int, int, int]:
    return (
        cr * SPARSE_CHUNK,
        (cr + 4) * SPARSE_CHUNK,
        cc * SPARSE_CHUNK,
        (cc + 4) * SPARSE_CHUNK,
    )


def _box_run(s: ImageSession, box: tuple[int, int, int, int]) -> dict[str, Any]:
    """The wave-3 gate's worker region: ``on_view`` of a 4 × 4-chunk box of ``/sparse`` at a
    2048² device target (kr = kc = 2) with the I/O route capped at 8 MiB → the detail mapped
    (streamed), or the "not enough memory" status (refused twice, drawn from the overview)."""
    from tinyh5.ui.image.controller import NO_ROOM_SUFFIX
    from tinyh5.ui.image.model import ViewRect

    c = s.c
    s.reset()
    since = time.perf_counter_ns()
    r0, r1, c0, c1 = box
    with frozen_gc():
        t0 = time.perf_counter_ns()
        c.on_view(ViewRect(r0, r1, c0, c1), BOX_TARGET)
        s.ui.idle(5)
        s.wait(s.settled, WAIT_S, "the worker region")
        t_end = time.perf_counter_ns()
    requests = [r for t, r in s.requests if t >= since]
    out: dict[str, Any] = {
        "asked": [[int(r.kr), int(r.kc)] for r in requests],
        "failures": [str(f.error.kind) for t, f in s.failed if t >= since],
        "routes": [str(r.route) for t, r in s.ready if t >= since],
        "parts": sum(1 for t, _p in s.parts if t >= since),
        "status": str(c.status_text()),
    }
    d = c.detail
    if d is not None and requests and (d.r0, d.c0, d.kr) == (r0, c0, requests[-1].kr):
        installed = next((t for t, _ov, dd in s.layers if dd is not None and dd[0] == id(d)), t_end)
        out.update(outcome="streamed", ms=ms_ns(installed, t0))
    elif str(c.status_text()).endswith(NO_ROOM_SUFFIX):
        said = next((t for t, x in s.statuses if t >= t0 and x.endswith(NO_ROOM_SUFFIX)), t_end)
        out.update(outcome="refused, drawn from the overview", ms=ms_ns(said, t0))
    else:
        out.update(outcome="other", ms=ms_ns(t_end, t0))
    return out


def _worker_regions(ctx: Context, ui: Ui, made: dict[str, Path | None]) -> None:
    """Streamed worker regions at 256 MiB (and ``/sparse`` at 384 MiB, wave-3 gate open issue
    1): ``img8k_f4.h5`` at k = 4 on the canvas (its natural worker route), ``/sparse``'s boxes
    with the I/O route capped at 8 MiB."""
    res = ctx.result
    out: dict[str, Any] = {}
    img8k = made.get("img8k_f4")
    if img8k is not None:
        s = ImageSession(ui, ctx.work, budget_mib=REGION_BUDGETS_MIB[0])
        try:
            fid = s.base.open(ui, img8k)
            s.show(fid, IMAGES["img8k"][1])
            s.wait_ready()
            opened = s.c.opened
            centres = _centres("img8k", int(opened.rows), int(opened.cols), ctx.runs)
            runs = [_detail_run(s, centre, 4) for centre in centres]
            out[f"img8k k = 4 at {REGION_BUDGETS_MIB[0]} MiB"] = runs
            s.leave()
        finally:
            s.close()
    for budget in REGION_BUDGETS_MIB:
        s = ImageSession(
            ui, ctx.work, budget_mib=budget, io_region_max_bytes=FORCED_IO_REGION_BYTES
        )
        try:
            fid = s.base.open(ui, ctx.fixtures / "huge_sparse.h5")
            pid = None
            runs = []
            for i in range(ctx.runs):
                # a fresh image each run: a detail still drawn from the run before would hold
                # its plot_buffers bytes and coarsen the next request (3.4 #2)
                s.leave()
                s.show(fid, "/sparse")
                s.wait_ready()
                pid = pid or s.base.worker.pid
                run = _box_run(s, _region_box(*SPARSE_BOXES[i % len(SPARSE_BOXES)]))
                run["worker_pid_unchanged"] = s.base.worker.pid == pid
                runs.append(run)
            out[f"/sparse kr = kc = 2 at {budget} MiB"] = runs
            print(f"image: worker regions at {budget} MiB: {runs[-1]['outcome']}", flush=True)
            s.leave()
        finally:
            s.close()
    res.data["worker_regions"] = out


def part_image(ctx: Context, ui: Ui) -> None:
    made: dict[str, Path | None] = {"img8k_f4": need_file(ctx, "img8k_f4")}
    spied: dict[str, list[Any]] = {}
    try:
        with imaging_spies(spied):
            _image_main(ctx, ui, made)
            _worker_regions(ctx, ui, made)
    finally:
        drop_file(ctx, "img8k_f4")
    maps = spied.get("map", [])
    ctx.result.data["mapping_controller"] = {
        "slices": len(maps),
        "max_pixels": max((int(n) for n, _ms in maps), default=0),
        "ms": [round(float(ms), 4) for n, ms in maps if int(n) >= 1 << 19],
    }
    ctx.result.data["percentile_controller_ms"] = [
        round(float(v), 4) for v in spied.get("percentiles", [])
    ]
    _bench_imaging(ctx.result.data)


# ============================================================================== statistics
class StatsSession:
    """``StatsPane`` + ``StatsController`` on the real ``StatsService`` and a spawned worker:
    ``updated`` recorded before the controller sees it ("arrived"), the controller's
    ``changed`` after the pane redrew ("shown"), the service's ``request`` and the worker's
    ``SCAN`` submissions timed. ``min_cache_s`` is the service's keyword (flow A's session
    passes 0: the plot cache keeps only scans of ``CACHE_MIN_SCAN_S`` or longer)."""

    def __init__(self, ui: Ui, work: Path, *, min_cache_s: float | None = None) -> None:
        from tinyh5.services.stats_service import StatsService
        from tinyh5.ui.stats.controller import StatsController
        from tinyh5.ui.stats.pane import StatsPane

        self.ui = ui
        self.base = Services(work, BUDGET_MIB)
        b = self.base
        kw: dict[str, Any] = {} if min_cache_s is None else {"min_cache_s": min_cache_s}
        self.stats: Any = cast(
            "Any", StatsService(b.io, b.worker, b.browse, b.tasks, b.budget, b.settings, **kw)
        )
        self.arrived: list[tuple[int, Any]] = []
        self.shown: list[tuple[int, tuple[str, ...]]] = []
        self.requests: list[int] = []
        self.submits: list[int] = []
        self.stats.updated.connect(lambda u: self.arrived.append((time.perf_counter_ns(), u)))
        real_request = self.stats.request

        def request(req: Any) -> None:
            self.requests.append(time.perf_counter_ns())
            real_request(req)

        self.stats.request = request
        submit = b.worker.submit

        def submit_times(op: Any, **kwargs: Any) -> int:
            if str(getattr(op, "value", op)).lower() == "scan":
                self.submits.append(time.perf_counter_ns())
            return int(submit(op, **kwargs))

        b.worker.submit = submit_times
        self.host = _host(ui, (900, 400))
        self.controller: Any = StatsController(self.stats, b.settings, self.host, budget=b.budget)
        self.pane: Any = StatsPane(self.controller, self.host)
        self.host.layout().addWidget(self.pane)
        self.controller.changed.connect(self._on_changed)  # after the pane's slot
        self._target: tuple[int, Any] | None = None
        b.start(ui)
        self.controller.set_active(True)
        ui.idle(100)

    def _on_changed(self) -> None:
        phases = tuple(str(r.phase) for r in self.controller.rows)
        self.shown.append((time.perf_counter_ns(), phases))

    def reset(self) -> None:
        for records in (self.arrived, self.shown, self.requests, self.submits):
            records.clear()

    def ask(self, fid: int, refs: tuple[Any, ...], labels: tuple[str, ...]) -> None:
        """Request ``refs`` now: a new target through the pane's debounce, the same target with
        Compute Again (no debounce)."""
        from tinyh5.ui.grid.controller import StatsSelection

        selection = StatsSelection(refs, labels, len(refs), 0)
        if self._target == (fid, selection):
            self.controller.compute_again()
        else:
            self._target = (fid, selection)
            self.controller.set_target(fid, selection)
        self.ui.wait(lambda: bool(self.requests), WAIT_S, what="the statistics request")

    def shown_all(self, *phases: str) -> int | None:
        """When the pane first showed every row of the request made since :meth:`reset` in one
        of ``phases`` (the pane keeps the previous target's rows until the new target's first
        update, so only updates after the reset count)."""
        return next((t for t, p in self.shown if p and all(x in phases for x in p)), None)

    def close(self) -> bool:
        self.controller.release()
        self.stats.shutdown()
        clean = self.base.close()
        self.host.close()
        self.host.deleteLater()
        self.stats.deleteLater()
        self.ui.idle(50)
        return clean


def _stats_run(s: StatsSession, fid: int, refs: tuple[Any, ...], labels: tuple[str, ...]) -> Any:
    """One request until every row is exact: request → the exact update arrived → shown."""
    s.reset()
    with frozen_gc():
        s.ask(fid, refs, labels)
        s.ui.wait(
            lambda: s.shown_all(*_ENDED) is not None,
            BUILD_WAIT_S,
            what="exact",
        )
        s.ui.idle(30)
    t0 = s.requests[0]
    exact_arrived = next(
        (t for t, u in s.arrived if u.columns and all(c.phase == "exact" for c in u.columns)),
        None,
    )
    exact_shown = s.shown_all("exact")
    scanning = [t for t, u in s.arrived if any(c.phase == "scanning" for c in u.columns)]
    submit = s.submits[0] if s.submits else None
    gaps = [round((b - a) / 1e6, 1) for a, b in itertools.pairwise(scanning)]
    last = s.shown[-1][1] if s.shown else ()
    # the first update after the SCAN that carries values: a partial, or the exact result when
    # the scan ends before its first partial is due (then it is the most complete partial)
    valued = [
        t
        for t, u in s.arrived
        if submit is not None and t >= submit and any(c.phase in _VALUED for c in u.columns)
    ]
    return {
        "phases": sorted(set(last)),
        "arrived_ms": ms_ns(exact_arrived, t0) if exact_arrived is not None else None,
        "shown_ms": ms_ns(exact_shown, t0) if exact_shown is not None else None,
        "worker_scans": len(s.submits),
        "scanning_updates": len(scanning),
        "first_partial_after_submit_ms": (
            ms_ns(scanning[0], submit) if submit is not None and scanning else None
        ),
        "first_values_after_submit_ms": (
            ms_ns(valued[0], submit) if valued and submit is not None else None
        ),
        "partial_gaps_ms": gaps,
    }


def _stats_cancel_run(s: StatsSession, fid: int, refs: tuple[Any, ...]) -> dict[str, Any]:
    """A ``/series_1e9`` worker scan (the cache emptied) stopped 20 ms after its ``SCAN`` was
    submitted (the scan takes about 0.1-0.2 s here, so a stop after its first partial would
    mostly come too late): ms to the "stopped" update on the UI and to the worker running no
    step job."""
    s.base.clear_cache()
    s.reset()
    s.ask(fid, refs, ("series_1e9",))
    finished = _ENDED
    s.ui.wait(
        lambda: bool(s.submits) or s.shown_all(*finished) is not None, WAIT_S, what="the SCAN"
    )
    if s.submits:
        s.ui.idle(max(0.0, 20.0 - ms_ns(time.perf_counter_ns(), s.submits[0])))
    if s.shown_all(*finished) is not None:
        return {"outcome": "finished before the stop"}
    t0 = time.perf_counter_ns()
    s.controller.stop()
    s.ui.wait(lambda: s.shown_all(*finished) is not None, WAIT_S, what="stopped")
    stopped = next((t for t, p in s.shown if t >= t0 and "stopped" in p), None)
    s.ui.wait(s.base.steps_idle, WAIT_S, what="the scan ended in the worker")
    t_worker = time.perf_counter_ns()
    if stopped is None:
        return {"outcome": "finished before the stop", "worker_ms": ms_ns(t_worker, t0)}
    return {
        "outcome": "stopped",
        "ui_ms": ms_ns(stopped, t0),
        "worker_ms": ms_ns(t_worker, t0),
        "partials_before": sum(
            1 for t, u in s.arrived if t < t0 and any(c.phase == "scanning" for c in u.columns)
        ),
    }


def _stats_flow(
    ctx: Context, ui: Ui, s: StatsSession, key: str
) -> tuple[int, tuple[Any, ...], tuple[str, ...]]:
    from tinyh5.services.plot_types import ColumnRef

    filename, dataset, members, _label = STATS_FLOWS[key]
    fid = s.base.open(ui, ctx.fixtures / filename)
    refs = tuple(ColumnRef(dataset, m) for m in members)
    labels = tuple(m[-1] if m else dataset.rsplit("/", 1)[-1] for m in members)
    return fid, refs, labels


def part_stats(ctx: Context, ui: Ui) -> None:
    """Flows B, C and D (the cache emptied before each C and D run) and Stop on one session;
    flow A on a second one whose service keeps every scan in the plot cache
    (``min_cache_s=0``): a priming worker scan of ``/series_1e9`` writes the cache file, then
    every run reads it."""
    res = ctx.result
    flows: dict[str, list[dict[str, Any]]] = {}
    res.data["flows"] = flows  # filled in place: a later failure keeps the flows measured
    s = StatsSession(ui, ctx.work)
    try:
        for key in ("B", "C", "D"):
            fid, refs, labels = _stats_flow(ctx, ui, s, key)
            runs = []
            for k in range(ctx.runs):
                if key in ("C", "D"):
                    s.base.clear_cache()
                runs.append(_stats_run(s, fid, refs, labels))
                print(f"stats: flow {key} run {k + 1}: {runs[-1]['shown_ms']}", flush=True)
            flows[key] = runs
        fid, refs, _labels = _stats_flow(ctx, ui, s, "D")
        res.data["cancel"] = [_stats_cancel_run(s, fid, refs) for _ in range(ctx.runs)]
        s.base.clear_cache()
    finally:
        s.close()
    s = StatsSession(ui, ctx.work, min_cache_s=0.0)
    try:
        fid, refs, labels = _stats_flow(ctx, ui, s, "A")
        priming = _stats_run(s, fid, refs, labels)
        cached = sorted(p.name for p in s.base.cache_root.glob("*"))
        res.data["flow_a_priming"] = {**priming, "cache_files": cached}
        runs = []
        for k in range(ctx.runs):
            runs.append(_stats_run(s, fid, refs, labels))
            print(f"stats: flow A run {k + 1}: {runs[-1]['shown_ms']}", flush=True)
        flows["A"] = runs
        s.base.clear_cache()
    finally:
        s.close()


# ============================================================================== export
def _export_spec(
    ctx: Context, key: str, out: Path, *, export_id: int, open_paths: tuple[str, ...] = ()
) -> Any:
    """The dialog's ``ExportSpec`` of an export case (``tests.fakes.export.export_spec``)."""
    from tests.fakes.export import export_spec

    filename, dataset, fmt_name, _label, _limit = EXPORTS[key]
    fmt = cast("Literal['csv', 'npy']", fmt_name)
    path = ctx.fixtures / filename
    if key == "big_table_npy":
        return export_spec(
            path, dataset, out, fmt="npy", header=False, row_label=None,
            runs=TABLE_FIXED_RUNS, export_id=export_id, open_paths=open_paths,
        )  # fmt: skip
    rows = (0, SERIES_ROWS) if key == "series_csv" else None
    return export_spec(
        path, dataset, out, fmt=fmt, rows=rows, export_id=export_id, open_paths=open_paths
    )


def _child_budget(parent_total: int) -> Any:
    """The worker child's own budget for a parent budget (its total is the ``worker`` share,
    ``worker_client``), so the in-process plan meets the child's limits."""
    from tinyh5.core.budget import WORKER, MemoryBudget

    return MemoryBudget(int(MemoryBudget(parent_total).limit(WORKER)))


def _in_process(
    spec: Any, file_path: str, budget: Any, *, slicer_hook: Callable[[Any], None] | None = None
) -> tuple[Any, dict[str, Any]]:
    """Plan, step and finish ``spec`` (of the file ``file_path``) in this process as
    ``worker_main`` runs it (the grid plane's written tiles as the plan's ``TileMap``); every
    step timed by its kind."""
    from tests.fakes.export import plan_with_tiles
    from tinyh5.core.budget import READ_SCRATCH
    from tinyh5.core.filehandle import LocalH5File
    from tinyh5.core.slicer import Slicer
    from tinyh5.services import export_jobs as ej

    slicer = Slicer(budget)
    if slicer_hook is not None:
        slicer_hook(slicer)
    steps: dict[str, list[float]] = {}
    try:
        with LocalH5File(file_path, budget) as handle, frozen_gc():
            t0 = time.perf_counter_ns()
            state = plan_with_tiles(slicer, handle, spec)
            plan_ms = ms_ns(time.perf_counter_ns(), t0)
            try:
                while True:
                    t = time.perf_counter_ns()
                    more = ej.export_step(state, slicer, handle, check=lambda: None)
                    steps.setdefault(state.last_step, []).append(
                        round((time.perf_counter_ns() - t) / 1e6, 3)
                    )
                    if not more:
                        break
                t = time.perf_counter_ns()
                done = ej.finish_export(state)
                steps.setdefault("finish", []).append(round((time.perf_counter_ns() - t) / 1e6, 3))
            finally:
                ej.abort_export(state)
            total_ms = ms_ns(time.perf_counter_ns(), t0)
    finally:
        slicer.close()
    return state, {
        "ms": round(total_ms, 1),
        "plan_ms": round(plan_ms, 2),
        "bytes": int(done.nbytes),
        "rows": int(done.rows),
        "mb_s": round(done.nbytes / 1e6 / (total_ms / 1e3), 2) if total_ms > 0 else None,
        "steps": steps,
        "read_steps": int(state.read_steps),
        "format_steps": int(state.format_steps),
        "write_steps": int(state.write_steps),
        "max_step_cells": int(state.max_step_cells),
        "max_read_decode": int(state.max_read_decode),
        "decode_bytes": int(state.decode_bytes),
        "band_rows": int(state.band_rows),
        "read_scratch_peak": int(budget.peak(READ_SCRATCH)),
    }


class ExportSession:
    """``ExportService`` on the real services and a spawned worker; ``progress``, ``finished``
    and ``failed`` timed; the worker's RSS sampled every 50 ms while an export runs."""

    def __init__(self, ui: Ui, work: Path) -> None:
        from tinyh5.services.export_service import ExportService

        self.ui = ui
        self.base = Services(work, BUDGET_MIB)
        b = self.base
        self.export: Any = ExportService(b.worker, b.io, b.browse, b.tasks)
        self.progress: list[tuple[int, Any]] = []
        self.finished: list[tuple[int, Any]] = []
        self.failed: list[tuple[int, Any]] = []
        self.export.progress.connect(lambda p: self.progress.append((time.perf_counter_ns(), p)))
        self.export.finished.connect(lambda d: self.finished.append((time.perf_counter_ns(), d)))
        self.export.failed.connect(lambda f: self.failed.append((time.perf_counter_ns(), f)))
        self.host = _host(ui, (400, 200))
        self.rss: list[int] = []
        b.start(ui)
        ui.idle(100)

    def reset(self) -> None:
        for records in (self.progress, self.finished, self.failed, self.rss):
            records.clear()

    def ended(self, export_id: int) -> bool:
        return any(d.export_id == export_id for _t, d in self.finished) or any(
            f.export_id == export_id for _t, f in self.failed
        )

    def start(self, fid: int, spec: Any) -> int:
        from tinyh5.services.export_service import task_label

        name = spec.path.rsplit("/", 1)[-1]
        return int(self.export.start(fid, spec, label=task_label(name, spec.fmt)))

    @contextlib.contextmanager
    def sampling(self) -> Iterator[None]:
        from PySide6.QtCore import QTimer

        timer = QTimer(self.host)
        timer.setInterval(RSS_SAMPLE_MS)

        def sample() -> None:
            rss = self.base.worker_rss()
            if rss is not None:
                self.rss.append(rss)

        timer.timeout.connect(sample)
        sample()
        timer.start()
        try:
            yield
        finally:
            timer.stop()
            timer.deleteLater()
            sample()

    def close(self) -> bool:
        self.export.shutdown()
        clean = self.base.close()
        self.host.close()
        self.host.deleteLater()
        self.export.deleteLater()
        self.ui.idle(50)
        return clean


def _worker_export(s: ExportSession, fid: int, spec: Any) -> dict[str, Any]:
    """One export in the worker: start → ``finished``; the worker's RSS before (idle), its
    peak while it ran and after; the UI heartbeat."""
    out_path = Path(spec.out_path)
    s.reset()
    s.ui.idle(200)
    before = s.base.worker_rss()
    dog = watchdog(s.base.io, None)
    try:
        with s.sampling():
            dog.start()
            t0 = time.perf_counter_ns()
            export_id = s.start(fid, spec)
            s.ui.wait(lambda: s.ended(export_id), BUILD_WAIT_S * 4, what="the export")
            dog.stop()
        ends = [t for t, d in s.finished if d.export_id == export_id] + [
            t for t, f in s.failed if f.export_id == export_id
        ]
        t1 = min(ends)
        s.ui.idle(200)
        after = s.base.worker_rss()
        done = next((d for _t, d in s.finished if d.export_id == export_id), None)
        failed = next((f for _t, f in s.failed if f.export_id == export_id), None)
        ms = ms_ns(t1, t0)
        out: dict[str, Any] = {
            "ms": round(ms, 1),
            "rss_before": before,
            "rss_peak": max(s.rss) if s.rss else None,
            "rss_after": after,
            "watchdog": dog_summary(dog),
            "progress": len(s.progress),
            "part_left": Path(spec.part_path).exists(),
        }
        if done is not None:
            size = out_path.stat().st_size if out_path.exists() else None
            out.update(bytes=int(done.nbytes), file_bytes=size)
            out["mb_s"] = round(done.nbytes / 1e6 / (ms / 1e3), 2) if ms > 0 else None
        else:
            out["error"] = (
                f"{failed.error.kind}: {failed.error.user_message}" if failed is not None else "?"
            )
        return out
    finally:
        out_path.unlink(missing_ok=True)
        Path(spec.part_path).unlink(missing_ok=True)


def _cancel_export(s: ExportSession, fid: int, spec: Any) -> dict[str, Any]:
    """A whole big_table CSV cancelled after its first progress: ms to ``failed(cancelled)``
    on the UI (the keep-reply cancel waits for the worker's final reply) and to the part file
    gone."""
    part = Path(spec.part_path)
    out_path = Path(spec.out_path)
    s.reset()
    try:
        export_id = s.start(fid, spec)
        s.ui.wait(
            lambda: bool(s.progress) or s.ended(export_id), BUILD_WAIT_S, what="export progress"
        )
        if s.ended(export_id):
            return {"outcome": "finished before the cancel"}
        t0 = time.perf_counter_ns()
        s.export.cancel(export_id)
        s.ui.wait(lambda: s.ended(export_id), WAIT_S, what="the export's end")
        t_end = time.perf_counter_ns()
        s.ui.wait(lambda: not part.exists(), WAIT_S, what="the part file gone")
        t_gone = time.perf_counter_ns()
        failed = next((f for _t, f in s.failed if f.export_id == export_id), None)
        cancelled = failed is not None and bool(failed.cancelled)
        t_fail = next((t for t, f in s.failed if f.export_id == export_id), t_end)
        return {
            "outcome": "cancelled" if cancelled else "finished first",
            "ui_ms": ms_ns(t_fail, t0),
            "part_gone_ms": ms_ns(t_gone, t0),
            "target_written": out_path.exists(),
        }
    finally:
        out_path.unlink(missing_ok=True)
        part.unlink(missing_ok=True)


def _bigchunk_counts(ctx: Context, folder: Path) -> dict[str, Any]:
    """Rows 0..4,096 of ``/bigchunk_128m`` (every column) to CSV in process at the child
    budget of a 4 GiB parent (its 76.8 MiB default share holds no 128 MiB chunk): every
    ``Slicer.read`` recorded (its box, hence the chunks it decodes)."""
    from tests.fakes.export import export_spec

    out = folder / "bigchunk.csv"
    path = ctx.fixtures / "huge_sparse.h5"
    spec = export_spec(path, "/bigchunk_128m", out, rows=(0, BIGCHUNK_ROWS), export_id=900)
    reads: list[list[list[int]]] = []

    def hook(slicer: Any) -> None:
        real = slicer.read

        def read(handle: Any, request: Any) -> Any:
            sel = request.selection if isinstance(request.selection, tuple) else ()
            box = [
                [int(x.start or 0), int(x.stop)]
                for x in sel
                if isinstance(x, slice) and x.stop is not None
            ]
            reads.append(box)
            return real(handle, request)

        slicer.read = read

    try:
        state, run = _in_process(
            spec, str(path), _child_budget(BIGCHUNK_PARENT_BUDGET), slicer_hook=hook
        )
    finally:
        out.unlink(missing_ok=True)
        Path(spec.part_path).unlink(missing_ok=True)
    chunk = 4096
    chunks = [
        sorted(
            {
                (r // chunk, c // chunk)
                for r in range(box[0][0] // chunk * chunk, box[0][1], chunk)
                for c in range(box[1][0] // chunk * chunk, box[1][1], chunk)
            }
        )
        if len(box) == 2
        else []
        for box in reads
    ]
    decoded = sum(len(c) for c in chunks) * int(state.chunk_bytes)
    run.pop("steps", None)
    run.update(
        reads=[[list(c) for c in cs] for cs in chunks],
        boxes=reads,
        decoded_bytes=decoded,
        chunk_bytes=int(state.chunk_bytes),
        values_bytes=int(state.values_bytes),
    )
    return run


def part_export(ctx: Context, ui: Ui) -> None:
    from tinyh5.core.util import MiB

    res = ctx.result
    folder = ctx.work / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    ids = iter(range(1, 1_000_000))
    inproc: dict[str, list[dict[str, Any]]] = {}
    try:
        for key in EXPORTS:
            runs = []
            for k in range(ctx.runs):
                out = folder / f"inproc-{key}-{k}.{EXPORTS[key][2]}"
                spec = _export_spec(ctx, key, out, export_id=next(ids))
                file_path = str(ctx.fixtures / EXPORTS[key][0])
                try:
                    _state, run = _in_process(spec, file_path, _child_budget(BUDGET_MIB * MiB))
                finally:
                    out.unlink(missing_ok=True)
                    Path(spec.part_path).unlink(missing_ok=True)
                runs.append(run)
                print(f"export: in process {key} run {k + 1}: {run['mb_s']} MB/s", flush=True)
            inproc[key] = runs
        res.data["inprocess"] = inproc
        res.data["bigchunk"] = _bigchunk_counts(ctx, folder)
        s = ExportSession(ui, ctx.work)
        try:
            fids = {name: s.base.open(ui, ctx.fixtures / name) for name, *_r in EXPORTS.values()}
            worker: dict[str, list[dict[str, Any]]] = {}
            for key in EXPORTS:
                runs = []
                for k in range(ctx.runs):
                    out = folder / f"worker-{key}-{k}.{EXPORTS[key][2]}"
                    spec = _export_spec(
                        ctx, key, out, export_id=next(ids), open_paths=s.base.open_paths()
                    )
                    runs.append(_worker_export(s, fids[EXPORTS[key][0]], spec))
                    print(f"export: worker {key} run {k + 1}: {runs[-1].get('mb_s')}", flush=True)
                worker[key] = runs
            res.data["worker"] = worker
            cancels = []
            for k in range(ctx.runs):
                out = folder / f"cancel-{k}.csv"
                spec = _export_spec(
                    ctx, "big_table_csv", out, export_id=next(ids), open_paths=s.base.open_paths()
                )
                cancels.append(_cancel_export(s, fids["big_table.h5"], spec))
            res.data["cancel"] = cancels
            free = shutil.disk_usage(folder).free
            if free < CSV_1GB_FREE:
                res.facts["skipped csv_1gb"] = (
                    f"the 1 GB CSV was not written: {free / 2**30:.1f} GiB free, it runs only "
                    "with at least 3 GiB free (13 L-4)"
                )
            else:
                from tests.fakes.export import export_spec

                out = folder / "series_1gb.csv"
                spec = export_spec(
                    ctx.fixtures / "huge_sparse.h5", "/series_1e9", out,
                    rows=(0, CSV_1GB_ROWS), export_id=next(ids), open_paths=s.base.open_paths(),
                )  # fmt: skip
                run = _worker_export(s, fids["huge_sparse.h5"], spec)
                run["free_before"] = free
                res.data["csv_1gb"] = run
                print(f"export: 1 GB CSV {run.get('bytes')} B, {run.get('mb_s')} MB/s", flush=True)
        finally:
            s.close()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ============================================================================== costs
def _canvas_rig(ui: Ui, size: tuple[int, int]) -> Any:
    """``tests/ui/test_image_canvas.py``'s rig in this process (a shown host with an
    ``ImageCanvas`` and its ``PaintTrace``; the runtime made ready on this thread)."""
    import pyqtgraph as pg

    from tests.ui import test_image_canvas as tic

    rig = tic.build_rig(lambda c: ui.wait(c, 20.0, what="canvas frame"), size=size)
    pg.setConfigOptions(mouseRateLimit=0)
    rig.host.show()
    rig.canvas.set_image_size(2048, 2048)
    tic.settle(rig)
    return rig


def _free_rig(ui: Ui, rig: Any) -> None:
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    rig.host.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    ui.idle(20)


def _costs_child(ctx: Context, ui: Ui) -> None:
    """One device pixel ratio: 32 frames and 32 colormap changes at 1200 × 800 and 32 frames
    at 2560 × 1440 (an overview of 2^21 pixels under a 1:1 detail covering the view, the
    canvas tests' layers)."""
    from tests.ui import test_image_canvas as tic

    cases: dict[str, list[float]] = {}
    rig = _canvas_rig(ui, WINDOW)
    tic.frame_rig_layers(rig)
    with frozen_gc():
        cases["frame 1200×800"] = [round(v, 3) for v in tic.frame_times(rig, FRAMES)]
        cases["colormap change 1200×800"] = [
            round(v, 3) for v in tic.colormap_changes(rig, COLORMAP_CHANGES)
        ]
    ctx.result.data["dpr"] = float(rig.canvas.devicePixelRatioF())
    ctx.result.data["target"] = list(rig.canvas.device_target())
    _free_rig(ui, rig)
    big = _canvas_rig(ui, BIG_WINDOW)
    tic.frame_rig_layers(big)
    with frozen_gc():
        cases["frame 2560×1440"] = [round(v, 3) for v in tic.frame_times(big, FRAMES)]
    _free_rig(ui, big)
    ctx.result.data["cases"] = cases


def part_costs(ctx: Context, ui: Ui | None) -> None:
    """The coordinator: one child per device pixel ratio (``QT_SCALE_FACTOR``, rule 18) on a
    2600 × 1500 logical offscreen screen; a child measures (``--dpr``)."""
    if ctx.dpr:
        if ui is None:
            raise RuntimeError("a costs child needs Qt")
        _costs_child(ctx, ui)
        return
    from tests.ui.plotdriver import offscreen_env
    from tinyh5.services.runtime import malloc_env

    res = ctx.result
    for dpr in (1, 2):
        out = ctx.work / f"costs-dpr{dpr}.json"
        out.unlink(missing_ok=True)
        env = offscreen_env(ctx.work, scale=dpr)
        env.update(malloc_env())
        env["TINYH5_STRICT_TIMING"] = "1"
        env["TINYH5_NO_REEXEC"] = "1"
        (ctx.work / f"dpr{dpr}").mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--part", "costs", "--dpr", str(dpr), "--part-out", str(out),
            "--fixtures", str(ctx.fixtures), "--runs", str(ctx.runs),
            "--work", str(ctx.work / f"dpr{dpr}"),
        ]  # fmt: skip
        code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
        entry: dict[str, Any] = {"exit": code, "wall_s": round(wall, 1), "machine": machine}
        if not out.exists():
            res.errors.append(f"the DPR-{dpr} child wrote no result (exit {code}): {text[-1500:]}")
        else:
            child = PartData.from_json(json.loads(out.read_text("utf-8")))
            res.errors += [f"DPR {dpr}: {e}" for e in child.errors]
            entry.update(child.data, rss_peak=child.rss_peak)
        res.data[f"dpr{dpr}"] = entry


# ============================================================================== native
def part_native(ctx: Context, ui: Ui) -> None:
    """The platform's own plugin (cocoa on macOS), a visible window for under a minute:
    ``/images/large`` shown three times (first overview frame), a 2 s wheel storm with its
    frames and the detail after it, 8 colormap changes to their frame."""
    s = ImageSession(ui, ctx.work)
    res = ctx.result
    try:
        host = s.host
        screen = host.screen()
        res.facts["screen"] = (
            f"{screen.name()} {screen.size().width()}×{screen.size().height()} pt, device pixel "
            f"ratio {host.devicePixelRatioF():g}; window {host.width()}×{host.height()} pt"
        )
        fid = s.base.open(ui, ctx.fixtures / "zoo.h5")
        s.show(fid, "/images/gray")
        s.wait_ready()
        firsts = [_overview_run(s, fid, "/images/large") for _ in range(3)]
        res.data["first_paint_ms"] = [r["first_paint_ms"] for r in firsts]
        storm = _storm_run(s, (1024, 1024), 1.0)
        res.data["storm"] = storm
        changes = []
        for k in range(8):
            t0 = time.perf_counter_ns()
            s.panel.set_colormap(("magma", "gray", "viridis", "diverging")[k % 4])
            s.wait_painted(t0)
            painted = s.clock.painted_after(t0)
            changes.append(ms_ns(painted, t0) if painted is not None else math.inf)
            s.wait(s.settled, WAIT_S, "the colormap settled")
        res.data["colormap_ms"] = [round(v, 2) for v in changes]
        # the clock holds the storm's frames (its run reset it) and the colormap changes'
        res.data["frames"] = [round(v, 2) for v in s.clock.frame_ms(0, time.perf_counter_ns())]
        s.leave()
    finally:
        s.close()


# ============================================================================== generate
def need_file(ctx: Context, name: str) -> Path | None:
    """Generate measurement file ``name`` into the part's work folder (once per part) after the
    free-space check (the file + 3 GiB); None (and the reason in the facts) when it does not
    fit."""
    spec = FILES[name]
    path = ctx.work / spec.filename
    if path.exists():
        return path
    free = shutil.disk_usage(ctx.work).free
    if free < spec.expect_bytes + FREE_MARGIN:
        ctx.result.facts[f"skipped {name}"] = (
            f"`{spec.filename}` not generated: {free / 1e9:.1f} GB free, it needs "
            f"{spec.expect_bytes / 1e9:.1f} GB plus 3 GiB kept free"
        )
        return None
    seconds = generate(spec.script, path, *spec.args)
    ctx.result.data.setdefault("files", {})[name] = {
        "bytes": path.stat().st_size,
        "seconds": round(seconds, 1),
        "free_before": free,
    }
    return path


def drop_file(ctx: Context, name: str) -> None:
    (ctx.work / FILES[name].filename).unlink(missing_ok=True)


def part_generate(ctx: Context, _ui: Ui | None) -> None:
    """Each measurement file generated in a child process, then deleted."""
    for name in FILES:
        path = need_file(ctx, name)
        if path is None:
            continue
        drop_file(ctx, name)
        print(f"generate: {name} {ctx.result.data['files'][name]}", flush=True)


# ============================================================================== child process
PART_FUNCS: Final[dict[str, Callable[[Context, Any], None]]] = {
    "generate": part_generate,
    "image": part_image,
    "stats": part_stats,
    "export": part_export,
    "costs": part_costs,
    "native": part_native,
}


def child_main(args: argparse.Namespace) -> int:
    """Run one part in this process and write its ``PartData`` as JSON."""
    import traceback

    sys.path.insert(0, str(REPO_ROOT))  # the harness pieces live in tests/
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    errors = ErrorLog()
    logging.getLogger("tinyh5").addHandler(errors)
    result = PartData(args.part)
    started = time.perf_counter()
    ctx = Context(
        fixtures=args.fixtures, runs=args.runs, work=args.work, result=result, dpr=args.dpr
    )
    ctx.work.mkdir(parents=True, exist_ok=True)
    code = 0
    try:
        ui = None
        if args.part not in NO_QT_PARTS and not (args.part == "costs" and args.dpr == 0):
            ui = Ui()
            result.facts["qt platform"] = ui.platform
            result.facts["qt version"] = ui.qt_version
        PART_FUNCS[args.part](ctx, ui)
    except Exception:
        result.errors.append(traceback.format_exc()[-4000:])
        code = 1
    result.errors += errors.records
    result.rss_peak = rss_peak()
    result.seconds = time.perf_counter() - started
    args.part_out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    sys.stdout.flush()
    sys.stderr.flush()
    # The services are shut down; skip interpreter finalization of Qt and h5py objects.
    os._exit(code)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--fixtures", type=Path, default=REPO_ROOT / "fixtures")
    parser.add_argument("--runs", type=int, default=7, help="runs per measurement (median)")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--no-write", action="store_true", help="print the section only")
    parser.add_argument(
        "--native", action="store_true", help="also run the native-platform part (shows a window)"
    )
    parser.add_argument("--only", help="comma-separated parts to run (default: all)")
    parser.add_argument("--work", type=Path, help="folder for generated files (default: temp)")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="remove measurement files and part folders left in --work, before and after",
    )
    parser.add_argument(
        "--results", type=Path, help="keep each part's JSON here (and reuse with --reuse)"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="reuse JSON in --results for parts not run now"
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="measure nothing: rewrite the section from the JSON in --results",
    )
    parser.add_argument("--part", choices=PARTS, help=argparse.SUPPRESS)
    parser.add_argument("--part-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dpr", type=int, default=0, choices=(0, 1, 2), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    args.wide_2m = None  # machine_lines() of measure_m2 names the full-profile file
    return args


# ============================================================================== parent process
def clean_work(work: Path) -> None:
    """``--clean``: the measurement files, part folders and part files a run may have left."""
    if not work.is_dir():
        return
    for spec in FILES.values():
        for found in work.rglob(spec.filename):
            found.unlink(missing_ok=True)
    for found in work.rglob("*.tinyh5-part"):
        found.unlink(missing_ok=True)
    for part in PARTS:
        shutil.rmtree(work / part, ignore_errors=True)
    shutil.rmtree(work / "app", ignore_errors=True)


def run_part(part: str, args: argparse.Namespace, work: Path, results: Path) -> PartData:
    """One part in a fresh process (contract 8.8): ``malloc_env()``, strict timing, no re-exec,
    its own application folder; the swap and load before and after."""
    from tinyh5.services.runtime import malloc_env

    out = results / f"{part}.json"
    out.unlink(missing_ok=True)
    env = dict(os.environ, TINYH5_APP_DIR=str(work / "app"), TINYH5_STRICT_TIMING="1")
    env.update(malloc_env())
    env["TINYH5_NO_REEXEC"] = "1"
    env.pop("QT_SCALE_FACTOR", None)
    if part == "native":
        env.pop("QT_QPA_PLATFORM", None)
    else:
        env["QT_QPA_PLATFORM"] = "offscreen"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--part", part,
        "--part-out", str(out),
        "--fixtures", str(args.fixtures),
        "--runs", str(args.runs),
        "--work", str(work / part),
    ]  # fmt: skip
    (work / part).mkdir(parents=True, exist_ok=True)
    print(f"part {part}: started (swap {swap_used_mb()}, load {load_text()})", flush=True)
    code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
    if not out.exists():
        result = PartData(part, errors=[f"the part's process wrote no result (exit {code})", text])
    else:
        result = PartData.from_json(json.loads(out.read_text("utf-8")))
    result.machine = machine
    out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    # a part's measurement and export files never outlive it (8.8, 13 L-4)
    for spec in FILES.values():
        (work / part / spec.filename).unlink(missing_ok=True)
    shutil.rmtree(work / part / "exports", ignore_errors=True)
    print(f"part {part}: {wall:.0f} s, exit {code}", flush=True)
    return result


def render_only(args: argparse.Namespace) -> int:
    """``--render-only``: rewrite the section from the JSON of an earlier run (``--results``)."""
    if args.results is None:
        raise SystemExit("--render-only needs --results")
    machine_file = args.results / "machine.json"
    if not machine_file.exists():
        raise SystemExit(f"{machine_file} does not exist: run the measurement with --results first")
    return finish(load_results(args.results), Machine.load(machine_file), args)


def parent_main(args: argparse.Namespace) -> int:
    selected = [p.strip() for p in (args.only or "").split(",") if p.strip()] or [
        p for p in PARTS if p not in OPTIONAL_PARTS or (p == "native" and args.native)
    ]
    unknown = sorted(set(selected) - set(PARTS))
    if unknown:
        raise SystemExit(f"unknown parts {unknown}; expected some of {PARTS}")
    temporary = args.work is None
    work = Path(tempfile.mkdtemp(prefix="tinyh5-m5a-")) if temporary else args.work
    work.mkdir(parents=True, exist_ok=True)
    if args.clean:
        clean_work(work)
    results_dir = args.results if args.results is not None else work / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    machine = Machine(machine_lines(args))
    if args.reuse and (results_dir / "machine.json").exists():
        machine = Machine.load(results_dir / "machine.json")
        machine.lines = [
            ln for ln in machine.lines if not ln.startswith(("* Load average", "* Free disk"))
        ]
    machine.swap.append(("before the run" if not args.reuse else "before this run", swap_used_mb()))
    machine.lines.append(f"* Load average when the run started: {load_text()}.")
    free = shutil.disk_usage(work).free
    machine.lines.append(
        f"* Free disk in the work folder when the run started: {free / 1e9:.1f} GB."
    )
    started = time.perf_counter()
    results: dict[str, PartData] = {}
    try:
        for part in selected:
            results[part] = run_part(part, args, work, results_dir)
            machine.swap.append((f"after part `{part}`", swap_used_mb()))
    finally:
        if args.clean:
            clean_work(work)
        if temporary and args.results is None:
            shutil.rmtree(work, ignore_errors=True)
    if args.reuse and args.results is not None:
        for part, saved in load_results(args.results).items():
            results.setdefault(part, saved)
    machine.lines.append(f"* Load average when the run ended: {load_text()}.")
    machine.seconds += time.perf_counter() - started
    machine.date = time.strftime("%Y-%m-%d")
    if results_dir.is_dir():
        machine.save(results_dir / "machine.json")
    return finish(results, machine, args)


def load_results(folder: Path) -> dict[str, PartData]:
    out: dict[str, PartData] = {}
    for part in PARTS:
        path = folder / f"{part}.json"
        if path.exists():
            out[part] = PartData.from_json(json.loads(path.read_text("utf-8")))
    return out


def finish(results: dict[str, PartData], machine: Machine, args: argparse.Namespace) -> int:
    text = render(results, machine, args)
    print(text)
    if not args.no_write:
        write_section(args.doc, text)
        print(f"wrote {args.doc}")
    failed = [p for p, r in results.items() if r.errors]
    for part in failed:
        print(f"part {part} reported errors:\n" + "\n".join(results[part].errors), file=sys.stderr)
    return 1 if failed else 0


# ============================================================================== report
METHOD: Final = """\
* Every part runs in a process of its own (`--part NAME`) with `runtime.malloc_env()`
  (`MallocLargeCache=0` on macOS), `TINYH5_STRICT_TIMING=1` and `TINYH5_NO_REEXEC=1`, on the
  real services built as the application builds them (a thread-mode I/O service whose context
  owns the plot cache in the part's work folder, the spawned worker process, the task registry,
  the browse service) and the real panels in this script's own harness window, never the main
  window: `ImageService` + `ImagePanel` at 1200 × 800 with `PlotRuntime.ready` before anything
  is shown (the canvas built once on `/images/gray` before the measured runs),
  `StatsService` + `StatsController` + `StatsPane`, `ExportService`. The budget is 512 MiB (the
  scenarios' rig) unless a row says otherwise. Qt runs offscreen (device pixel ratio 1; the
  `costs` part runs a child per ratio with `QT_SCALE_FACTOR` on a 2600 × 1500 screen, rule
  0.18) except in the native part.
* "Painted" is the end of the first canvas frame (its `PaintTrace` entries "image") after the
  moment named: the first overview frame after the overview's first rows were mapped, a
  detail's first frame after the controller swapped it in. A view is set on the canvas
  (`ImageCanvas.set_view_rect`, whose `rangeChanged` reaches `ImageController.on_view`) at
  `k` data pixels per device pixel; the request, its route (`RegionResult.route`) and its
  decode are the service's.
* Statistics are timed from the pane controller's `StatsService.request` call: "arrived" is the
  exact `StatsUpdate` reaching the UI thread, "shown" the controller's `changed` after the pane
  redrew. The plot cache folder is emptied before every flow C and D run, so they scan.
* Exports: "in process" runs `plan_export` (with the grid plane's written tiles) and every
  `export_step` and `finish_export` in the part's process on a budget equal to the worker
  child's (the parent's `worker` share), each step timed by its kind (`ExportState.last_step`);
  "worker" is `ExportService` with the real child, from `start` to `finished`, the child's RSS
  sampled every 50 ms. Every output is deleted at once.
* Each timing row is the median of {runs} runs, the range in brackets (rows that pool several
  samples per run say so). Single-call timings collect and freeze the garbage collector around
  the measured calls (rule 0.44 of Milestone 4). `EventLoopWatchdog` at 5 ms (stalls from
  40 ms) runs during every overview build, wheel storm and worker export.
* The swap in use and the 1-minute load are read before and after every part; a part is
  flagged **noisy** when swap moved by more than 100 MB or the load exceeded 4."""


def _verdict(ok: bool | str | None) -> str:
    if isinstance(ok, str):
        return ok
    if ok is None:
        return "not run"
    return "meets" if ok else "**misses**"


def _range_text(values: Sequence[float]) -> str:
    vals = finite(values)
    if not vals:
        return "—"
    return fmt_range(vals)


def _med_max(values: Sequence[float]) -> str:
    vals = finite(values)
    if not vals:
        return "—"
    return f"median {fmt_ms(statistics.median(vals))}, max {fmt_ms(max(vals))} (n {len(vals)})"


def _count_text(values: Sequence[float]) -> str:
    """A count's median and range (plain numbers)."""
    vals = finite(values)
    if not vals:
        return "—"
    med = statistics.median(vals)
    if min(vals) == max(vals):
        return f"{med:,.0f}"
    return f"{med:,.0f} ({min(vals):,.0f}–{max(vals):,.0f})"


def _mb_s(values: Sequence[float]) -> str:
    vals = finite(values)
    if not vals:
        return "—"
    med = statistics.median(vals)
    if len(vals) == 1:
        return f"{med:.1f} MB/s"
    return f"{med:.1f} MB/s ({min(vals):.1f}–{max(vals):.1f})"


def _values(runs: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [float(r[key]) for r in runs if r.get(key) is not None]


def _data(results: dict[str, PartData], part: str) -> dict[str, Any]:
    r = results.get(part)
    return r.data if r is not None else {}


def _image_label(key: str) -> str:
    return IMAGES[key][2] if key in IMAGES else key


def _detail_pool(per: dict[str, list[dict[str, Any]]], route: str) -> list[float]:
    return [
        float(r["latency_ms"])
        for runs in per.values()
        for r in runs
        if r.get("outcome") == "detail" and r.get("route") == route and r.get("latency_ms")
    ]


def _reads_unpainted(per: dict[str, list[dict[str, Any]]], route: str) -> int:
    """Views that read on ``route`` (or were refused or failed) without a detail frame: each is
    a miss of "every view"."""
    return sum(
        1
        for runs in per.values()
        for r in runs
        if (r.get("route") == route or r.get("outcome") in ("failed", "no room"))
        and (r.get("outcome") != "detail" or r.get("latency_ms") is None)
    )


def _overview_drawn(per: dict[str, list[dict[str, Any]]]) -> list[str]:
    return [
        k for k, runs in per.items() if runs and all(r.get("outcome") == "overview" for r in runs)
    ]


def _target_rows(results: dict[str, PartData]) -> list[str]:
    rows: list[str] = []

    def add(target: str, threshold: str, measured: str, ok: bool | str | None) -> None:
        rows.append(f"| {cell(target)} | {cell(threshold)} | {cell(measured)} | {_verdict(ok)} |")

    image = _data(results, "image")
    overview = image.get("overview", {})
    large = overview.get("images_large")
    if large:
        first = _values(large, "first_paint_ms")
        add(
            "Image: first overview paint (I/O build), `/images/large`, `PlotRuntime.ready` "
            "before the tab is shown",
            "≤ 400 ms after the tab is shown, every run",
            f"{_range_text(first)} ({', '.join(sorted({str(r['flow']) for r in large}))})",
            bool(first) and len(first) == len(large) and max(first) <= FIRST_PAINT_MS,
        )
    sparse = overview.get("sparse")
    if sparse:
        done = _values(sparse, "complete_ms")
        add(
            "Image: overview complete (worker), `/sparse`",
            "≤ 1.5 s every run",
            _range_text(done),
            bool(done) and len(done) == len(sparse) and max(done) <= WORKER_COMPLETE_MS,
        )
    big = overview.get("img8k")
    if big:
        done = _values(big, "complete_ms")
        rate = [
            r["decode_bytes"] / 1e6 / (r["complete_ms"] / 1e3)
            for r in big
            if r.get("complete_ms") and r.get("decode_bytes")
        ]
        add(
            "Image: overview complete (worker), `img8k_f4.h5` (8192² f4): the 8192² rate",
            "reported (11.3 #2: the rebuild time of a revisit)",
            f"{_range_text(done)}; {_mb_s(rate)} decoded, "
            f"{8192 * 8192 / 1e6 / (statistics.median(done) / 1e3):.0f} Mpx/s"
            if done
            else "—",
            "reported",
        )
    elif "skipped img8k_f4" in (results["image"].facts if "image" in results else {}):
        add(
            "Image: overview complete (worker), `img8k_f4.h5`",
            "reported",
            results["image"].facts["skipped img8k_f4"],
            "not run",
        )
    detail = image.get("detail", {})
    for key in ("images_large", "sparse"):
        per = detail.get(key)
        if not per:
            continue
        pooled = _detail_pool(per, "io")
        unpainted = _reads_unpainted(per, "io")
        coarse = _overview_drawn(per)
        note = f"; k = {', '.join(coarse)} drawn from the overview (no read)" if coarse else ""
        add(
            f"Image: detail painted after the zoom event (I/O route), {_image_label(key)}, "
            f"k = {', '.join(per)}",
            "≤ 250 ms every view",
            f"{_med_max(pooled)}{note}"
            + (f"; {unpainted} reading views drew no detail" if unpainted else ""),
            bool(pooled) and max(pooled) <= DETAIL_MS and not unpainted,
        )
    for key, storms in image.get("storm", {}).items():
        lat = [float(r["latency_ms"]) for r in storms if r.get("latency_ms") is not None]
        routes = sorted({str(r.get("route") or r.get("outcome")) for r in storms})
        add(
            f"Image: detail painted after the last event of a 2 s wheel storm, {_image_label(key)}",
            "≤ 250 ms every run",
            f"{_range_text(lat)} ({', '.join(routes)})",
            bool(lat) and len(lat) == len(storms) and max(lat) <= DETAIL_MS,
        )
    mapping = image.get("mapping_bench_ms")
    if mapping:
        add(
            "Mapping slice (UI), 2^20 float32 with NaN, 64 slices",
            "median ≤ 6 ms, max ≤ 12 ms",
            _med_max(mapping),
            statistics.median(mapping) <= MAP_MEDIAN_MS and max(mapping) <= MAP_MAX_MS,
        )
    controller = image.get("mapping_controller", {})
    if controller.get("ms"):
        add(
            "Mapping slices of the controller during the image part (slices ≥ 2^19 pixels)",
            f"reported; largest slice ≤ 2^20 pixels (rule 50): {controller['max_pixels']:,}",
            _med_max(controller["ms"]),
            controller["max_pixels"] <= 1 << 20 or "**misses**",
        )
    pct = image.get("percentile_bench_ms")
    if pct:
        add(
            "Percentiles (UI), 2^18 samples, 32 calls",
            "median ≤ 5 ms, max ≤ 12 ms",
            _med_max(pct),
            statistics.median(pct) <= PERCENTILE_MEDIAN_MS and max(pct) <= PERCENTILE_MAX_MS,
        )
    costs = _data(results, "costs")
    for dpr in (1, 2):
        cases = costs.get(f"dpr{dpr}", {}).get("cases", {})
        frames = cases.get("frame 1200×800")
        if frames:
            add(
                f"Canvas frame, 1200 × 800, DPR {dpr}, 32 frames",
                "median ≤ 16 ms, max ≤ 25 ms",
                _med_max(frames),
                statistics.median(frames) <= FRAME_MEDIAN_MS and max(frames) <= FRAME_MAX_MS,
            )
    changes = costs.get("dpr2", {}).get("cases", {}).get("colormap change 1200×800")
    if changes:
        add(
            "Colormap change → painted, 1200 × 800, DPR 2, 32 changes",
            "median ≤ 16 ms, max ≤ 25 ms",
            _med_max(changes),
            statistics.median(changes) <= FRAME_MEDIAN_MS and max(changes) <= FRAME_MAX_MS,
        )
    large_frames = costs.get("dpr2", {}).get("cases", {}).get("frame 2560×1440")
    if large_frames:
        add(
            "Canvas frame, 2560 × 1440, DPR 2, 32 frames",
            "reported (11.2)",
            _med_max(large_frames),
            "reported",
        )
    flows = _data(results, "stats").get("flows", {})
    for key in ("A", "B"):
        runs = flows.get(key)
        if runs:
            shown = _values(runs, "shown_ms")
            add(
                f"Statistics: {'cached' if key == 'A' else 'constant'} shown, flow "
                f"{STATS_FLOWS[key][3]}",
                "≤ 150 ms after the request, every run",
                f"{_range_text(shown)}; arrived {_range_text(_values(runs, 'arrived_ms'))}",
                bool(shown) and len(shown) == len(runs) and max(shown) <= STATS_SHOWN_MS,
            )
    runs = flows.get("C")
    if runs:
        shown = _values(runs, "shown_ms")
        add(
            f"Statistics: exact, flow {STATS_FLOWS['C'][3]}",
            "≤ 1 s, every run",
            _range_text(shown),
            bool(shown) and len(shown) == len(runs) and max(shown) <= STATS_IO_EXACT_MS,
        )
    runs = flows.get("D")
    if runs:
        first = _values(runs, "first_values_after_submit_ms")
        partials = _values(runs, "first_partial_after_submit_ms")
        add(
            "Statistics: first partial (worker), `/series_1e9` (the exact result when the scan "
            "ends before its first partial)",
            "≤ 300 ms after the scan starts, every run",
            f"{_range_text(first)}; partials only {_range_text(partials)} "
            f"({len(partials)} of {len(runs)} runs had one); exact shown "
            f"{_range_text(_values(runs, 'shown_ms'))}",
            bool(first) and len(first) == len(runs) and max(first) <= STATS_FIRST_PARTIAL_MS,
        )
    for label, cancels, key in (
        ("export (big_table CSV)", _data(results, "export").get("cancel"), "ui_ms"),
        (
            f"overview ({_image_label(image.get('cancel', {}).get('file', 'img8k'))})",
            image.get("cancel", {}).get("runs"),
            "ui_ms",
        ),
        ("statistics (`/series_1e9` worker scan)", _data(results, "stats").get("cancel"), "ui_ms"),
    ):
        if not cancels:
            continue
        ui_ms = _values(cancels, key)
        worker_ms = _values(cancels, "worker_ms") or _values(cancels, "part_gone_ms")
        others = sorted({str(c["outcome"]) for c in cancels if c.get(key) is None})
        add(
            f"Worker cancel → cancelled on the UI: {label}",
            "≤ 200 ms (PROMPT 3), every run",
            f"{_range_text(ui_ms)}; worker idle / part file gone {_range_text(worker_ms)}"
            + (f"; {', '.join(others)}" if others else ""),
            bool(ui_ms) and max(ui_ms) <= CANCEL_MS,
        )
    export = _data(results, "export")
    for key, (_f, _d, _fmt, label, limit) in EXPORTS.items():
        worker_runs = export.get("worker", {}).get(key)
        inproc_runs = export.get("inprocess", {}).get(key)
        if not worker_runs and not inproc_runs:
            continue
        rates = _values(worker_runs or [], "mb_s")
        add(
            f"{label}: throughput in the worker",
            f"≥ {limit:.0f} MB/s every run",
            f"{_mb_s(rates)}; in process {_mb_s(_values(inproc_runs or [], 'mb_s'))}",
            bool(rates) and len(rates) == len(worker_runs or []) and min(rates) >= limit,
        )
    big_csv = export.get("csv_1gb")
    if big_csv:
        before, peak = big_csv.get("rss_before"), big_csv.get("rss_peak")
        growth = None if before is None or peak is None else peak - before
        written = big_csv.get("bytes") == CSV_1GB_BYTES
        add(
            "Export memory: the 1 GB CSV (80,000,000 rows of `/series_1e9`), worker footprint",
            "≤ its pre-export value + 64 MB (and the file complete: 1,037,615,190 B)",
            f"{fmt_mb(before)} before, peak {fmt_mb(peak)} (+{(growth or 0) / 1e6:.1f} MB); "
            + (
                f"{big_csv.get('bytes', 0):,} B at {big_csv.get('mb_s')} MB/s"
                if "error" not in big_csv
                else f"failed: {big_csv['error']}"
            ),
            written and growth is not None and growth <= EXPORT_GROWTH_BYTES,
        )
    elif "export" in results and "skipped csv_1gb" in results["export"].facts:
        add(
            "Export memory: the 1 GB CSV, worker footprint",
            "≤ its pre-export value + 64 MB",
            results["export"].facts["skipped csv_1gb"],
            "not run",
        )
    dogs = _heartbeats(results)
    if dogs:
        gaps = [d["max_gap_ms"] for _w, d in dogs]
        p99 = [d["p99_corrected_ms"] for _w, d in dogs]
        add(
            "UI heartbeat during this script's builds, storms and worker exports (I1 and E1 "
            "assert it in their scenarios)",
            "max gap ≤ 100 ms, p99* ≤ 50 ms",
            f"{len(dogs)} windows: max gap {fmt_ms(max(gaps))}, worst p99* {fmt_ms(max(p99))}",
            max(gaps) <= GAP_LIMIT_MS and max(p99) <= P99C_LIMIT_MS,
        )
    regions = image.get("worker_regions", {})
    for name, runs in regions.items():
        outcomes = sorted({str(r.get("outcome")) for r in runs})
        times = [float(r["ms"]) for r in runs if r.get("ms") is not None] or [
            float(r["latency_ms"]) for r in runs if r.get("latency_ms") is not None
        ]
        add(
            f"Streamed worker region: {name}",
            "reported (8.8; wave-3 gate open issue 1)",
            f"{', '.join(outcomes)}: {_range_text(times)}",
            "reported",
        )
    return rows


def _heartbeats(results: dict[str, PartData]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    image = _data(results, "image")
    for key, runs in image.get("overview", {}).items():
        out += [(f"overview {key}", r["watchdog"]) for r in runs if r.get("watchdog")]
    for key, runs in image.get("storm", {}).items():
        out += [(f"storm {key}", r["watchdog"]) for r in runs if r.get("watchdog")]
    export = _data(results, "export")
    for key, runs in export.get("worker", {}).items():
        out += [(f"export {key}", r["watchdog"]) for r in runs if r.get("watchdog")]
    if export.get("csv_1gb", {}).get("watchdog"):
        out.append(("export 1 GB CSV", export["csv_1gb"]["watchdog"]))
    return out


def _section_files(results: dict[str, PartData]) -> list[str]:
    files: dict[str, dict[str, Any]] = {}
    for r in results.values():
        for name, info in r.data.get("files", {}).items():
            files.setdefault(name, info)
    out: list[str] = []
    if files:
        lines = ["| File | Content | Size | Written in | Contract |", "|---|---|---|---|---|"]
        for name, info in files.items():
            spec = FILES[name]
            lines.append(
                f"| `{spec.filename}` | {cell(spec.description)} | {info['bytes']:,} B | "
                f"{info['seconds']:.1f} s | {cell(spec.contract)} |"
            )
        out += [
            (
                "Written by a child process (`h5py`) into the part's work folder and deleted "
                "when the part ends; the `generate` part writes it alone and deletes it at once "
                "(the time is the first generation in the run)."
            ),
            "\n".join(lines),
        ]
    for r in results.values():
        out += [f"* {cell(v)}." for k, v in r.facts.items() if k.startswith("skipped ")]
    return out or ["Not run."]


def _section_overview(results: dict[str, PartData]) -> list[str]:
    overview = _data(results, "image").get("overview", {})
    if not overview:
        return ["Not run."]
    table = [
        (
            "| Image | Flow | Overview (factors) | Decoded | Opened | First part | First overview "
            "frame | Complete | Last frame | Worker's own build time | Parts |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, runs in overview.items():
        r0 = runs[0]
        fr, fc = r0["factors"]
        size = f"{-(-r0['rows'] // fr):,} × {-(-r0['cols'] // fc):,} ({fr:,}, {fc:,})"
        parts = _values(runs, "parts")
        table.append(
            f"| {_image_label(key)} | {', '.join(sorted({str(r['flow']) for r in runs}))} "
            f"| {size} | {fmt_mb(r0['decode_bytes'])} "
            f"| {_range_text(_values(runs, 'opened_ms'))} "
            f"| {_range_text(_values(runs, 'first_part_ms'))} "
            f"| {_range_text(_values(runs, 'first_paint_ms'))} "
            f"| {_range_text(_values(runs, 'complete_ms'))} "
            f"| {_range_text(_values(runs, 'complete_painted_ms'))} "
            f"| {_range_text(_values(runs, 'elapsed_ms'))} "
            f"| {statistics.median(parts) if parts else 0:.0f} |"
        )
    out = [
        (
            "`ImagePanel.show_dataset` (the stack's call when the Image tab is shown) after the "
            "dataset was left (its overview dropped), the times from that call: `ImageOpened` "
            "arrived, the first `OverviewPart`, the first canvas frame after the overview's "
            "first rows were mapped, `OverviewDone` arrived, and the frame after the last "
            "mapping; the worker's own build time is `OverviewDone.elapsed_ms`."
        ),
        "\n".join(table),
    ]
    for key, runs in overview.items():
        timeline = runs[len(runs) // 2].get("timeline") or []
        if len(timeline) > 1:
            text = ", ".join(f"{ms:,.0f} ms: {rows:,}" for ms, rows in timeline)
            out.append(
                f"* Part timeline of {_image_label(key)} (a middle run; ms after the call: data "
                f"rows done): {text}."
            )
    out.append(
        "* Status lines when complete: "
        + "; ".join(f'{k}: "{runs[-1].get("status")}"' for k, runs in overview.items())
        + "."
    )
    return out


def _section_detail(results: dict[str, PartData]) -> list[str]:
    image = _data(results, "image")
    detail = image.get("detail", {})
    if not detail:
        return ["Not run."]
    target = image.get("device_target")
    out = [
        (
            "A view of `k` data pixels per device pixel set on the canvas around a new centre "
            "each run (`/sparse`: its written chunks), the time from `set_view_rect` to the "
            "first frame of the detail it asked for (the overview's frame when the overview is "
            "at least as fine). The view box's device target was "
            + (
                f"{target[0]:,} rows × {target[1]:,} columns of device pixels; a view of factor "
                f"k spans k × ({target[0]:,} − {VIEW_MARGIN_PX}) rows by k × ({target[1]:,} − "
                f"{VIEW_MARGIN_PX}) columns from a whole pixel, so the controller asks for "
                "exactly k (its outward snapping to whole pixels would otherwise make it k + 1)."
                if target
                else "not recorded."
            )
        ),
    ]
    table = [
        "| Image | k | Asked (kr × kc) | Route | Decoded | Detail mapped | Detail painted |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, per in detail.items():
        for k, runs in per.items():
            asked = sorted({f"{r['kr']} × {r['kc']}" for r in runs if r.get("kr")})
            routes = sorted({str(r.get("route") or r.get("outcome")) for r in runs})
            decoded = _values(runs, "decode_bytes")
            table.append(
                f"| {_image_label(key)} | {k} | {', '.join(asked) or 'none (overview)'} "
                f"| {', '.join(routes)} "
                f"| {fmt_mb(round(statistics.median(decoded))) if decoded else '—'} "
                f"| {_range_text(_values(runs, 'mapped_ms'))} "
                f"| {_range_text(_values(runs, 'latency_ms'))} |"
            )
    out.append("\n".join(table))
    storms = image.get("storm", {})
    if storms:
        lines = [
            (
                "| Image | Events | Requests during | Frames during | After the last event: "
                "route | Detail painted | Max gap / p99* |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for key, runs in storms.items():
            gaps = [r["watchdog"]["max_gap_ms"] for r in runs if r.get("watchdog")]
            p99 = [r["watchdog"]["p99_corrected_ms"] for r in runs if r.get("watchdog")]
            lines.append(
                f"| {_image_label(key)} | {runs[0].get('events')} "
                f"| {_count_text(_values(runs, 'requests_during'))} "
                f"| {_count_text(_values(runs, 'frames'))} "
                f"| {', '.join(sorted({str(r.get('route') or r.get('outcome')) for r in runs}))} "
                f"| {_range_text(_values(runs, 'latency_ms'))} "
                f"| {fmt_ms(max(gaps)) if gaps else '—'} / {fmt_ms(max(p99)) if p99 else '—'} |"
            )
        out += [
            (
                "Wheel storms (I1's): a notch every 10 ms for 2 s (10 in, 10 out, about a "
                "pointer moving across the view), then the detail of the final view painted "
                "after the last event; the requests and frames during the storm are counts."
            ),
            "\n".join(lines),
        ]
    regions = image.get("worker_regions", {})
    if regions:
        lines = [
            "| Region | Outcome | Requests (kr × kc) | Failures | Parts | Time | Worker pid |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, runs in regions.items():
            asked = sorted(
                {" → ".join(f"{a} × {b}" for a, b in r.get("asked", [])) for r in runs} - {""}
            ) or sorted({f"{r['kr']} × {r['kc']}" for r in runs if r.get("kr")})
            fails = sorted({", ".join(r.get("failures", [])) or "none" for r in runs})
            times = _values(runs, "ms") or _values(runs, "latency_ms")
            pids = {r.get("worker_pid_unchanged") for r in runs} - {None}
            lines.append(
                f"| {cell(name)} | {', '.join(sorted({str(r.get('outcome')) for r in runs}))} "
                f"| {'; '.join(asked) or '—'} | {'; '.join(fails)} "
                f"| {_count_text(_values(runs, 'parts'))} | {_range_text(times)} "
                f"| {'unchanged' if pids == {True} else 'changed' if pids else '—'} |"
            )
        out += [
            (
                "Streamed worker regions (3.4 #4): `img8k_f4.h5` at k = 4 on the canvas (its "
                "natural worker route, the time to the detail's frame), and the wave-3 gate's "
                "`/sparse` boxes of 4 × 4 chunks (two or three written, 16-24 MiB decoded) at a "
                "2048² device target with the I/O route capped at 8 MiB (`ImageController."
                'on_view` → the detail mapped, or the "not enough memory" status after the '
                "stride-2 retry)."
            ),
            "\n".join(lines),
        ]
    cancel = image.get("cancel", {})
    if cancel.get("runs"):
        runs = cancel["runs"]
        out.append(
            f"* The overview task's Cancel after the first worker part of "
            f"{_image_label(cancel['file'])}: {_med_max(_values(runs, 'ui_ms'))} to phase "
            f'"stopped"; {_med_max(_values(runs, "worker_ms"))} until the worker ran no step '
            f"job ({', '.join(sorted({str(r['outcome']) for r in runs}))})."
        )
    panel = image.get("colormap_panel_ms")
    if panel:
        out.append(
            "* `ImagePanel.set_colormap` → painted on `/images/large` (DPR 1, 1200 × 800, "
            f"cycling Magma, Gray, Blue–White–Red, Viridis): {_med_max(panel)}."
        )
    return out


def _section_mapping(results: dict[str, PartData]) -> list[str]:
    image = _data(results, "image")
    mapping, pct = image.get("mapping_bench_ms"), image.get("percentile_bench_ms")
    if not mapping and not pct:
        return ["Not run."]
    out = []
    if mapping:
        out.append(
            "* `imaging.map_to_index` over 64 slices of 2^20 float32 (a 2^22-element layer, "
            f"every 97th value NaN), on the UI thread: {_med_max(mapping)}."
        )
    if pct:
        out.append(
            "* `imaging.percentile_levels` of that layer (a strided sample of 2^18 values), "
            f"32 calls: {_med_max(pct)}."
        )
    controller = image.get("mapping_controller", {})
    if controller.get("slices"):
        out.append(
            f"* The controller's own mapping during the image part: {controller['slices']:,} "
            f"slices, the largest {controller['max_pixels']:,} pixels; slices of at least "
            f"2^19 pixels: {_med_max(controller.get('ms', []))}."
        )
    ctl_pct = image.get("percentile_controller_ms")
    if ctl_pct:
        out.append(f"* The controller's percentile calls: {_med_max(ctl_pct)}.")
    return out


def _section_stats(results: dict[str, PartData]) -> list[str]:
    data = _data(results, "stats")
    flows = data.get("flows", {})
    if not flows:
        return ["Not run."]
    table = [
        (
            "| Flow | Phases | Worker scans | Exact arrived | Exact shown | First partial (or the "
            "result) after the `SCAN` | Partials | Gap between partials |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in ("A", "B", "C", "D"):
        runs = flows.get(key)
        if not runs:
            continue
        gaps = [g for r in runs for g in r.get("partial_gaps_ms", [])]
        table.append(
            f"| {STATS_FLOWS[key][3]} "
            f"| {', '.join(sorted({p for r in runs for p in r['phases']}))} "
            f"| {statistics.median(_values(runs, 'worker_scans')):.0f} "
            f"| {_range_text(_values(runs, 'arrived_ms'))} "
            f"| {_range_text(_values(runs, 'shown_ms'))} "
            f"| {_range_text(_values(runs, 'first_values_after_submit_ms'))} "
            f"| {statistics.median(_values(runs, 'scanning_updates')):.0f} "
            f"| {_med_max(gaps) if gaps else '—'} |"
        )
    out = [
        (
            "The pane's request (`StatsService.request`) of the target, again with Compute "
            'Again for each run; times from that call ("arrived": the exact `StatsUpdate` on '
            'the UI thread; "shown": the controller\'s `changed` after the pane redrew). C and '
            "D run with the plot cache folder emptied. Flow A runs on a second session whose "
            "service keeps every scan in the cache (`min_cache_s=0`; by default only scans of "
            "`CACHE_MIN_SCAN_S` = 1 s or longer are kept, and `/series_1e9` scans faster): a "
            "priming worker scan writes the cache file, then every run reads it. Partial counts "
            "and worker scans are plain numbers (medians)."
        ),
        "\n".join(table),
    ]
    priming = data.get("flow_a_priming")
    if priming:
        files = priming.get("cache_files") or []
        out.append(
            f"* Flow A's priming scan: exact shown {fmt_ms(priming.get('shown_ms'))} after the "
            f"request, {priming.get('worker_scans')} worker scan, {len(files)} cache "
            f"file{'s' if len(files) != 1 else ''} written."
        )
    cancel = data.get("cancel")
    if cancel:
        out.append(
            "* Stop 20 ms after the `SCAN` of a `/series_1e9` worker scan was submitted: "
            f'{_med_max(_values(cancel, "ui_ms"))} to "stopped" on the UI, '
            f"{_med_max(_values(cancel, 'worker_ms'))} until the worker ran no step job "
            f"({', '.join(sorted({str(c['outcome']) for c in cancel}))})."
        )
    return out


def _pool_steps(runs: Sequence[dict[str, Any]], kind: str) -> list[float]:
    return [float(v) for r in runs for v in r.get("steps", {}).get(kind, [])]


def _section_export(results: dict[str, PartData]) -> list[str]:
    data = _data(results, "export")
    if not data:
        return ["Not run."]
    out: list[str] = []
    inproc = data.get("inprocess", {})
    if inproc:
        table = [
            (
                "| Export | Bytes | In process | Plan | Read steps (pooled) | Format / write "
                "steps (pooled) | Steps | Largest format step | Decode (plan) | `read_scratch` "
                "peak |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for key, runs in inproc.items():
            r0 = runs[0]
            reads = _pool_steps(runs, "read")
            fmt = _pool_steps(runs, "format") + _pool_steps(runs, "write")
            table.append(
                f"| {EXPORTS[key][3]} | {r0['bytes']:,} | {_mb_s(_values(runs, 'mb_s'))} "
                f"| {_range_text(_values(runs, 'plan_ms'))} | {_med_max(reads)} "
                f"| {_med_max(fmt)} | {r0['read_steps']:,} read, {r0['format_steps']:,} format, "
                f"{r0['write_steps']:,} write | {r0['max_step_cells']:,} cells "
                f"| {fmt_mb(r0['decode_bytes'])} "
                f"| {fmt_mb(max(int(r['read_scratch_peak']) for r in runs))} |"
            )
        out += [
            (
                "In process, on the worker child's budget (the 3.6 #3 step plan exactly as "
                "`worker_main` runs it; every step timed by its kind)."
            ),
            "\n".join(table),
        ]
        sync = _pool_steps([r for runs in inproc.values() for r in runs], "sync")
        if sync:
            out.append(f"* The sync step (`os.fsync`, its own step): {_med_max(sync)}.")
    worker = data.get("worker", {})
    if worker:
        table = [
            (
                "| Export | Throughput | Wall time | Worker RSS before → peak → after | Progress "
                "records | Max gap / p99* | Part file left |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for key, runs in worker.items():
            peaks = _values(runs, "rss_peak")
            befores = _values(runs, "rss_before")
            afters = _values(runs, "rss_after")
            gaps = [r["watchdog"]["max_gap_ms"] for r in runs if r.get("watchdog")]
            p99 = [r["watchdog"]["p99_corrected_ms"] for r in runs if r.get("watchdog")]
            errors = sorted({str(r["error"]) for r in runs if r.get("error")})
            table.append(
                f"| {EXPORTS[key][3]} | {_mb_s(_values(runs, 'mb_s'))} "
                f"| {_range_text(_values(runs, 'ms'))} "
                f"| {fmt_mb(round(statistics.median(befores))) if befores else '—'} → "
                f"{fmt_mb(round(max(peaks))) if peaks else '—'} → "
                f"{fmt_mb(round(statistics.median(afters))) if afters else '—'} "
                f"| {statistics.median(_values(runs, 'progress')):.0f} "
                f"| {fmt_ms(max(gaps)) if gaps else '—'} / {fmt_ms(max(p99)) if p99 else '—'} "
                f"| {'yes' if any(r.get('part_left') for r in runs) else 'no'}"
                + (f"; errors: {cell('; '.join(errors))}" if errors else "")
                + " |"
            )
        out += [
            "In the worker (`ExportService`, `start` → `finished`; RSS of the child process).",
            "\n".join(table),
        ]
    big = data.get("bigchunk")
    if big:
        reads = big.get("reads", [])
        out.append(
            f"* `/bigchunk_128m` rows 0..4,096 (every column, CSV) in process at the child "
            f"budget of a 4 GiB parent: {len(reads)} reads of chunks "
            f"{'; '.join(', '.join(f'({a}, {b})' for a, b in r) for r in reads)} "
            f"(band rows {big.get('band_rows'):,}), {fmt_mb(big.get('decoded_bytes'))} decoded "
            f"against the plan's estimate {fmt_mb(big.get('decode_bytes'))} and "
            f"{fmt_mb(big.get('values_bytes'))} of values; the largest read decoded "
            f"{fmt_mb(big.get('max_read_decode'))}; `read_scratch` peak "
            f"{fmt_mb(big.get('read_scratch_peak'))}; {big.get('bytes', 0):,} B of CSV in "
            f"{fmt_ms(big.get('ms'))}."
        )
    cancel = data.get("cancel")
    if cancel:
        out.append(
            "* Cancel of a whole big_table CSV after its first progress: "
            f"{_med_max(_values(cancel, 'ui_ms'))} to `failed(cancelled=True)` on the UI, "
            f"{_med_max(_values(cancel, 'part_gone_ms'))} until the part file was gone "
            f"({', '.join(sorted({str(c['outcome']) for c in cancel}))}; target written: "
            f"{'yes' if any(c.get('target_written') for c in cancel) else 'never'})."
        )
    big_csv = data.get("csv_1gb")
    if big_csv:
        expected = "equal to" if big_csv.get("bytes") == CSV_1GB_BYTES else "**not** equal to"
        out.append(
            f"* The 1 GB CSV (rows 0..79,999,999 of `/series_1e9`, row numbers and column "
            f"names): {big_csv.get('bytes', 0):,} B ({expected} 1,037,615,190 [EX2]) in "
            f"{fmt_ms(big_csv.get('ms'))} = {big_csv.get('mb_s')} MB/s; worker RSS "
            f"{fmt_mb(big_csv.get('rss_before'))} before, peak {fmt_mb(big_csv.get('rss_peak'))}, "
            f"{fmt_mb(big_csv.get('rss_after'))} after; {big_csv['free_before'] / 2**30:.1f} GiB "
            "free before; deleted at once."
        )
    return out


def _section_costs(results: dict[str, PartData]) -> list[str]:
    costs = _data(results, "costs")
    if not costs:
        return ["Not run."]
    lines = [
        "| Case | DPR 1 | DPR 2 |",
        "|---|---|---|",
    ]
    names = ("frame 1200×800", "colormap change 1200×800", "frame 2560×1440")
    for name in names:
        cells = []
        for dpr in (1, 2):
            values = costs.get(f"dpr{dpr}", {}).get("cases", {}).get(name)
            cells.append(_med_max(values) if values else "—")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    out = [
        (
            "`tests/ui/test_image_canvas.py`'s layers (an overview of 2^21 pixels under a 1:1 "
            "detail covering the view, uint8 indices with a 256-entry LUT) in a fresh rig per "
            "size; a frame is one canvas paint after `viewport().update()`, a colormap change "
            "`set_lut` until its frame is painted."
        ),
        "\n".join(lines),
    ]
    for dpr in (1, 2):
        entry = costs.get(f"dpr{dpr}", {})
        if entry.get("dpr") is not None:
            target = entry.get("target") or [0, 0]
            out.append(
                f"* DPR-{dpr} child: device pixel ratio {entry['dpr']:g}, view box "
                f"{target[1]:,} × {target[0]:,} device pixels (width × height) at 1200 × 800, "
                "peak RSS "
                f"{fmt_mb(entry.get('rss_peak'))}, {entry.get('wall_s', 0):.0f} s."
            )
    return out


def _section_native(results: dict[str, PartData]) -> list[str]:
    native = results.get("native")
    if native is None:
        return ["Not run (`--native`; Milestone 5a does not run it, 13 L-2)."]
    data = native.data
    out = []
    if native.facts.get("screen"):
        out.append(f"* Screen: {native.facts['screen']}.")
    if data.get("first_paint_ms"):
        out.append(
            f"* `/images/large` first overview frame: {_range_text(data['first_paint_ms'])}."
        )
    if data.get("frames"):
        out.append(
            f"* Canvas frames of the wheel storm and the colormap changes: "
            f"{_med_max(data['frames'])}."
        )
    storm = data.get("storm", {})
    if storm:
        out.append(
            f"* After a 2 s wheel storm: {storm.get('outcome')}, painted "
            f"{fmt_ms(storm.get('latency_ms'))} after the last event."
        )
    if data.get("colormap_ms"):
        out.append(f"* Colormap change → painted: {_med_max(data['colormap_ms'])}.")
    return out or ["No data."]


def _section_parts(results: dict[str, PartData]) -> list[str]:
    lines = [
        (
            "| Part | Process peak RSS | Wall time | Swap before → after | Load before → after "
            "| Noisy |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r.machine
        swap = (
            f"{m.get('swap_before') or 0:,.0f} → {m.get('swap_after') or 0:,.0f} MB"
            if m.get("swap_before") is not None
            else "—"
        )
        load = (
            f"{m.get('load_before') or 0:.2f} → {m.get('load_after') or 0:.2f}"
            if m.get("load_before") is not None
            else "—"
        )
        lines.append(
            f"| `{name}` | {fmt_mb(r.rss_peak) if name not in NO_QT_PARTS else '—'} | "
            f"{r.seconds:.0f} s | {swap} | {load} | {r.noisy() or 'no'} |"
        )
    return ["\n".join(lines)]


def render(results: dict[str, PartData], machine: Machine, args: argparse.Namespace) -> str:
    qt = next((r.facts["qt version"] for r in results.values() if "qt version" in r.facts), "?")
    swaps = {reading for _moment, reading in machine.swap}
    out = [
        TITLE,
        (
            f"Generated by `scripts/measure_m5a.py` on {machine.date} in "
            f"{machine.seconds / 60:.0f} min; regenerate with `MallocLargeCache=0 uv run python "
            "scripts/measure_m5a.py` (`--native` adds a window for under a minute). The script "
            "rewrites only this generated part, between its two marker comments; the Milestone "
            "1-4 sections above and the hand-written *Milestone 5a notes* after the end marker "
            "are kept. Every number in this generated part was measured by that script."
        ),
        "## Milestone 5a machine",
        "\n".join(
            [
                ln.replace("PySide6-Essentials", f"Qt {qt}, PySide6-Essentials")
                for ln in machine.lines
            ]
            + (
                [f"* Swap: {next(iter(swaps))}, before the run and after every part."]
                if len(swaps) == 1
                else [f"* Swap {moment}: {reading}." for moment, reading in machine.swap]
            )
        ),
        "## Milestone 5a method",
        METHOD.format(runs=args.runs),
        "## Milestone 5a targets",
        "| Target (contract 8.4) | Threshold (strict, local) | Measured | Result |\n"
        "|---|---|---|---|\n" + "\n".join(_target_rows(results)),
        "## Milestone 5a measurement files",
        *_section_files(results),
        "## Image overviews",
        *_section_overview(results),
        "## Image details (zoom and pan)",
        *_section_detail(results),
        "## Image mapping and contrast",
        *_section_mapping(results),
        "## Column statistics",
        *_section_stats(results),
        "## Data export",
        *_section_export(results),
        "## Image frame costs",
        *_section_costs(results),
        "## Native platform (Milestone 5a)",
        *_section_native(results),
        "## Milestone 5a parts",
        (
            "Each part's process (wall time, its own peak RSS; the generator and the `costs` "
            "children are separate processes, and so is the worker), and the machine around it."
        ),
        *_section_parts(results),
    ]
    errors = [(part, e) for part, r in results.items() for e in r.errors]
    if errors:
        out.append("## Errors in this Milestone 5a run")
        out.append("\n".join(f"* `{part}`: {cell(e[-600:])}" for part, e in errors))
    else:
        out.append("No part logged an ERROR record from a `tinyh5` logger.")
    return "\n\n".join(x for x in out if x) + "\n"


def write_section(doc: Path, section: str) -> None:
    """Replace the generated Milestone 5a section of ``doc`` (between this script's markers),
    keeping everything else; without the markers the block goes after Milestone 4's end
    marker and Milestone 4's notes (before the next level-1 heading or marker after them), or
    at the end of the file."""
    text = doc.read_text("utf-8") if doc.exists() else ""
    block = f"{BEGIN_MARK}\n\n{section.strip()}\n\n{END_MARK}"
    if BEGIN_MARK in text and END_MARK in text:
        head, rest = text.split(BEGIN_MARK, 1)
        _old, tail = rest.split(END_MARK, 1)
        text = head + block + tail
    else:
        at = len(text)
        if M4_END_MARK in text:
            start = text.index(M4_END_MARK) + len(M4_END_MARK)
            notes = text.find(M4_NOTES_HEADING, start)
            scan = notes + len(M4_NOTES_HEADING) if notes >= 0 else start
            for marker in ("\n# ", "\n<!-- "):
                found = text.find(marker, scan)
                if found >= 0:
                    at = min(at, found + 1)
        head, tail = text[:at].rstrip("\n"), text[at:]
        text = (head + "\n\n" if head else "") + block + "\n" + ("\n" + tail if tail else "")
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(text, encoding="utf-8", newline="\n")  # LF on every platform


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.part is not None:
        return child_main(args)
    sys.path.insert(0, str(REPO_ROOT))
    if args.render_only:
        return render_only(args)
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())

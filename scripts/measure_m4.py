"""Measure TinyH5's Milestone 4 (Plotting) targets in the real application and write them, with
the machine description and the method, to the Milestone 4 section of ``docs/PERFORMANCE.md``.

    MallocLargeCache=0 uv run python scripts/measure_m4.py                # offscreen parts
    MallocLargeCache=0 uv run python scripts/measure_m4.py --native       # + cocoa (a window)
    MallocLargeCache=0 uv run python scripts/measure_m4.py --only first_plot,zoom --runs 5

Every part runs in a process of its own (``--part NAME``, internal) on the real services and
window: ``app.build_services`` (thread-mode I/O service, real worker process, stat probe, the
plot service with its disk cache under the part's work folder) and ``MainWindow`` (1200 x 800,
pyqtgraph made ready before the window is shown) at a 512 MiB budget, as the plot scenarios'
rig, on the offscreen Qt platform; ``native`` uses the platform's own plugin (cocoa on macOS)
and shows a window for under a minute. Every part process gets ``runtime.malloc_env()``,
``TINYH5_STRICT_TIMING=1``, ``TINYH5_NO_REEXEC=1`` and ``TINYH5_APP_DIR`` in the work folder
(contract 8.9). Times come from the plot's own ``PaintTrace`` and the wave-4 harness of
``tests/ui/test_responsiveness.py`` (``PlotLog``, ``PaintClock``, ``PlotDriver``,
``first_plot``): "painted" is the end of the first plot frame after the event.

Parts (contract 8.9; the targets of 8.5):

* ``generate``: writes each measurement file in a child process, one at a time, records its
  size and time and deletes it (the parts below generate what they need again and delete it at
  their end; at most 1.7 GB of measurement files exist at once, 13 L-4).
* ``first_plot``: ``col1e9_zstd`` (10^9 f8, 8 MiB zstd chunks), ``col1e8_gzip``,
  ``col1e8_small`` (256 KiB chunks), ``col1e8_contig`` (contiguous) and the fixture
  ``/series_1e9``: View > Show Plot from the Data tab, the plot cache emptied before each run:
  coarse preview painted, first painted curve, first rows, box end, the partial timeline, the
  first partial after the scan was submitted, each partial's handling on the UI thread,
  complete, the cache file's size, the UI heartbeat; on ``col1e8_gzip`` the overview task's
  Cancel to the "stopped" notice.
* ``zoom``: ``col1e9_zstd`` scanned, left and selected again (flow A: levels from the cache
  file), then 177 views 40 ms apart, 5 runs per regime (file levels, raw on the I/O thread,
  the worker's exact refinement): every view's event to the frame of a served view, the
  immediate redraw from memory and the settled serve timed separately.
* ``hist``: Histogram of big_table ``value``, ``/sparse`` column 0 and ``col1e8_small``:
  action to the exact snapshot, re-binning through every ``BIN_CHOICES`` entry the plot's width
  allows (no request), its frames.
* ``density``: big_table ``value`` against ``id`` (an automatic density), ``col1e8_small``
  against the row index (10^8 pairs), ``--table1e8`` adds 10^8 table rows ``y`` against ``x``;
  action to the exact grid, a zoom's re-scan; the core ``Density2D`` per 10^6 pairs.
* ``export``: PNG (render on the UI thread, encode and write on ``tinyh5-export`` with the UI
  heartbeat), SVG of 8 lines and of a density grid at the 131,072-bin cap and merged, and the
  window's PNG / SVG / CSV of a line and a density plot through ``PlotPanel.export_to``.
* ``costs``: 5.5's frame costs at device pixel ratios 1 and 2 (a child per ratio,
  ``QT_SCALE_FACTOR``, rule 18) with device-pixel buckets: line frames, dense noise, zoom
  updates, crosshair, scatter frame and hover, density and histogram updates, theme switch,
  2560 x 1440 dense noise with device and logical buckets; at DPR 1 the controller's immediate
  redraw and settled serve of 8 series of 7.2 x 10^8 rows from memory.
* ``memory``: the scripted memory session of 8.6 (``tests.system.session_main`` with its plot
  steps and ``--plot-column`` on ``col1e8_small``), 5 sessions.
* ``scenarios``: P1-P6 of ``tests/ui/test_responsiveness.py``, each in 3 fresh pytest
  processes (strict limits), from their JSON-lines reports.
* ``walk``: the robustness walk (``tests/ui/test_robustness_gui.py``, with its Plot tabs) once.
* ``native`` (``--native``): cocoa first plots of ``/series_1e9``, wheel zooms, crosshair and
  theme frames in a visible window, and how often the slow-frame rule fired.

Each number is the median of ``--runs`` runs (7), the range in brackets, unless a row says
otherwise. The load average and the swap in use are read before and after every part; a part is
flagged noisy when swap moved by more than 100 MB or the 1-minute load exceeded 4. The report
section between the two ``measure_m4.py`` marker comments is rewritten (inserted after Milestone
3's end marker and notes when the markers are missing); everything else in the file, including
the hand-written *Milestone 4 notes* after the end marker, is kept, and the two plot rows of
Milestone 1's "Targets that belong to later milestones" table point to this section. This script
imports only marker-free helpers from ``measure_m2.py`` and ``measure_m3.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import gc
import json
import logging
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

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
from measure_m3 import (
    PartData,
    cell,
    parse_junit,
    run_child,
)

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DOC: Final = REPO_ROOT / "docs" / "PERFORMANCE.md"
BEGIN_MARK: Final = (
    "<!-- measure_m4.py: begin (generated; edits between the markers are overwritten) -->"
)
END_MARK: Final = "<!-- measure_m4.py: end -->"
#: Where the block goes when its markers are missing: after Milestone 3's end marker and notes.
M3_END_MARK: Final = "<!-- measure_m3.py: end -->"
M3_NOTES_HEADING: Final = "## Milestone 3 notes"
NOTES_HEADING: Final = "## Milestone 4 notes"
#: Milestone 1's table rows this script answers (contract 8.9).
M1_PLOT_ROWS: Final = (
    "| First plot of a 10⁹-point column: coarse preview < 1 s |",
    "| Zoom or pan on a cached plot < 100 ms |",
)
PARTS: Final = (
    "generate",
    "first_plot",
    "zoom",
    "hist",
    "density",
    "export",
    "costs",
    "memory",
    "scenarios",
    "walk",
    "native",
)
#: Parts that run only when asked for (``--native`` shows a window).
OPTIONAL_PARTS: Final = frozenset({"native"})
#: Parts whose own process starts no Qt (they run generators, pytest or session children; the
#: ``costs`` coordinator starts one child per device pixel ratio).
NO_QT_PARTS: Final = frozenset({"generate", "memory", "scenarios", "walk"})
PART_TIMEOUT_S: Final = 3_600
WAIT_S: Final = 60.0
SCAN_WAIT_S: Final = 300.0
#: The plot scenarios' rig budget and window (8.4, 8.9).
BUDGET_MIB: Final = 512
WINDOW: Final = (1200, 800)
SHOW_SIZE: Final = (800, 760)
BIG_WINDOW: Final = (2560, 1440)
#: 8.9's noisy flag.
NOISY_SWAP_MB: Final = 100.0
NOISY_LOAD: Final = 4.0
#: Watchdog of the measuring windows (8.4): 5 ms ticks, stalls from 40 ms.
WATCHDOG_MS: Final = 5
STALL_MS: Final = 40.0
#: Strict local limits of 8.5 (ms).
COARSE_LIMIT_MS: Final = 1_000.0
SERVED_LIMIT_MS: Final = 100.0
IMMEDIATE_MAX_MS: Final = 5.0
SETTLED_MAX_MS: Final = 25.0
ZOOM_UPDATE_MAX_MS: Final = 30.0
LINE_FRAME_MAX_MS: Final = 25.0
NOISE_FRAME_MAX_MS: Final = 50.0
CROSSHAIR_MEDIAN_MS: Final = 8.0
CROSSHAIR_MAX_MS: Final = 16.7
SCATTER_FRAME_MS: Final = 60.0
SCATTER_HOVER_MAX_MS: Final = 16.7
DENSITY_UPDATE_MS: Final = 30.0
HIST_RENDER_MS: Final = 16.0
THEME_MS: Final = 30.0
SVG_LINES_MS: Final = 50.0
SVG_DENSITY_MS: Final = 50.0
PNG_RENDER_MS: Final = 30.0
PNG_GAP_EXTRA_MS: Final = 5.0
CANCEL_LIMIT_MS: Final = 200.0
FIRST_PARTIAL_MS: Final = 300.0
PARTIAL_APPLY_MS: Final = 5.0
GAP_LIMIT_MS: Final = 100.0
P99C_LIMIT_MS: Final = 50.0
#: The controller's slow-frame rule (3.6 #11, ``controller.LINE_FRAME_SLOW_MS``).
SLOW_FRAME_MS: Final = 50.0
#: Zoom part (8.5): 177 views 40 ms apart, 5 runs per regime.
ZOOM_VIEWS: Final = 177
ZOOM_SPACING_MS: Final = 40
ZOOM_RUNS: Final = 5
#: Each regime's spans in rows of ``col1e9_zstd`` (8 MiB chunks of 1,048,576 rows): file
#: levels above 256 MiB decoded (no worker refinement), the worker's exact M4 between 24 and
#: 256 MiB (served from the file at once), raw M4 on the I/O thread at most 3 chunks (24 MiB).
ZOOM_REGIMES: Final = (
    ("file levels", 5.0e7, 1.0e9),
    ("worker exact", 4.2e6, 3.0e7),
    ("raw", 2.0e4, 2.0e6),
)
#: Free disk kept beyond a part's measurement files (8.1.4, 13 L-4).
FREE_MARGIN: Final = 3 * 2**30
SESSION_TIMEOUT_S: Final = 900
SCENARIO_TIMEOUT_S: Final = 1_800
SEED_BASE: Final = 101
SESSION_LIMIT_FACTOR: Final = 1.15
P_TESTS: Final = (
    "test_p1_first_plot_and_refinement",
    "test_p2_zoom_and_pan_storm",
    "test_p3_histogram",
    "test_p4_density_and_scatter",
    "test_p5_crosshair_and_linked_cursor",
    "test_p6_export",
)
#: The fixture of the 10^9-point first plot and the native part.
SERIES_FILE: Final = "huge_sparse.h5"
SERIES_PATH: Final = "/series_1e9"
OVERVIEW_TASK: Final = "Building plot overview of "

# ============================================================================== generated files
MAKE_COLUMN: Final = """
import sys
import h5py
import hdf5plugin
import numpy as np

out, codec, gap = sys.argv[1], sys.argv[4], sys.argv[5]
n, chunk = int(sys.argv[2]), int(sys.argv[3])
if codec == "zstd":
    comp = {"compression": hdf5plugin.Zstd(clevel=3), "shuffle": True}
else:
    comp = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
lo, hi = (int(v) for v in gap.split(":")) if gap != "-" else (0, 0)
rng = np.random.default_rng(20261110)
walk = 0.0
with h5py.File(out, "w", libver="latest") as f:
    d = f.create_dataset(
        "signal", shape=(n,), dtype="<f8", chunks=(chunk,), fillvalue=np.nan, **comp
    )
    for k in range(-(-n // chunk)):
        s = k * chunk
        m = min(chunk, n - s)
        t = np.arange(s, s + m, dtype=np.float64)
        v = 8.0 * np.sin(t * (2 * np.pi / 2.5e8)) + 2.0 * np.sin(t * (2 * np.pi / 1.7e6))
        w = walk + np.cumsum(rng.standard_normal(-(-m // 4096)) * 0.01)
        walk = float(w[-1])
        v += np.repeat(w, 4096)[:m]
        v += rng.standard_normal(m) * 0.25
        np.clip(v, -15.9, 15.9, out=v)
        v *= 1024.0
        np.rint(v, out=v)
        v /= 1024.0
        if lo <= k < hi:
            continue
        if k == 3:
            v[1000:1100] = np.nan
            v[500_000:500_010] = np.nan
        d[s : s + m] = v
"""
MAKE_CONTIG: Final = """
import sys
import h5py
import numpy as np

out, n = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(7)
level = 0.0
with h5py.File(out, "w", libver="latest") as f:
    d = f.create_dataset("walk", shape=(n,), dtype="<f8")
    block = 1 << 22
    for s in range(0, n, block):
        m = min(block, n - s)
        v = level + np.cumsum(rng.standard_normal(m))
        level = float(v[-1])
        d[s : s + m] = v
"""
MAKE_TABLE: Final = """
import sys
import h5py
import hdf5plugin
import numpy as np

out, rows = sys.argv[1], int(sys.argv[2])
dt = np.dtype([("id", "<i8"), ("value", "<f8"), ("x", "<f4"), ("y", "<f4")])
rng = np.random.default_rng(7)
chunk = 65_536
step = chunk * 16
walk = 0.0
with h5py.File(out, "w", libver="latest") as f:
    d = f.create_dataset(
        "table", shape=(rows,), dtype=dt, chunks=(chunk,),
        compression=hdf5plugin.Zstd(clevel=3), shuffle=True,
    )
    for s in range(0, rows, step):
        n = min(step, rows - s)
        a = np.zeros(n, dtype=dt)
        a["id"] = np.arange(s, s + n, dtype=np.int64)
        v = walk + np.cumsum(rng.standard_normal(n) * 0.01)
        walk = float(v[-1])
        a["value"] = np.round(v * 1024.0) / 1024.0
        x = rng.standard_normal(n).astype(np.float32)
        a["x"] = x
        a["y"] = (0.6 * x + 0.8 * rng.standard_normal(n)).astype(np.float32)
        d[s : s + n] = a
"""


@dataclass(frozen=True)
class FileSpec:
    """One measurement file: its generator and arguments, its dataset and its expected size
    (for the free-space check), with SC1's numbers for comparison."""

    filename: str
    dataset: str
    script: str
    args: tuple[object, ...]
    expect_bytes: int
    description: str
    contract: str


FILES: Final[dict[str, FileSpec]] = {
    "col1e9_zstd": FileSpec(
        "col1e9_zstd.h5",
        "/signal",
        MAKE_COLUMN,
        (1_000_000_000, 1_048_576, "zstd", "500:510"),
        1_400_000_000,
        "10^9 f8, 8 MiB chunks, shuffle + Zstd 3, fill NaN, chunks 500-509 unwritten, "
        "110 NaN in chunk 3",
        "1,371,612,552 B in 34.1 s [SC1]",
    ),
    "col1e8_gzip": FileSpec(
        "col1e8_gzip.h5",
        "/signal",
        MAKE_COLUMN,
        (100_000_000, 1_048_576, "gzip", "-"),
        150_000_000,
        "10^8 f8, 8 MiB chunks, shuffle + gzip 4",
        "140.7 MB in 10.7 s [SC1]",
    ),
    "col1e8_small": FileSpec(
        "col1e8_small.h5",
        "/signal",
        MAKE_COLUMN,
        (100_000_000, 32_768, "zstd", "-"),
        150_000_000,
        "10^8 f8, 256 KiB chunks, shuffle + Zstd 3",
        "147.6 MB in 3.3 s [SC1]",
    ),
    "col1e8_contig": FileSpec(
        "col1e8_contig.h5",
        "/walk",
        MAKE_CONTIG,
        (100_000_000,),
        800_100_000,
        "10^8 f8 random walk, contiguous (allocated)",
        "800 MB [CR4]",
    ),
    "table1e8": FileSpec(
        "table1e8.h5",
        "/table",
        MAKE_TABLE,
        (100_000_000,),
        1_300_000_000,
        "10^8 compound rows (id i8, value f8, x f4, y f4), 65,536-row chunks, shuffle + Zstd 3",
        "746.9 MB in 15.7 s for 34 B rows [SC1]",
    ),
}
FIRST_PLOT_FILES: Final = ("col1e9_zstd", "col1e8_gzip", "col1e8_small", "col1e8_contig")


# ============================================================================== records
@dataclass
class Context:
    fixtures: Path
    runs: int
    work: Path
    result: PartData
    repeats: int = 3
    sessions: int = 5
    dpr: int = 0
    table1e8: bool = False


class Brackets:
    """How long the window's slots take for each ``PlotService.updated`` and ``viewReady``:
    connected once before the window exists (its slot runs before the controller's) and once
    after the controller's (:meth:`attach`). ``updates``: (arrival ns, ms, partial, result);
    ``views``: (arrival ns, ms, served, exact); ``completed``: (arrival ns, "hist" or
    "density", the result's snapshot) of each histogram or density scan's result for the
    controller's current view and generation (a density's progressive snapshots are exact in
    their bins but not complete: only the result counts every row)."""

    def __init__(self, plot: Any) -> None:
        self.plot = plot
        self.controller: Any = None
        self.updates: list[tuple[int, float, bool, bool]] = []
        self.views: list[tuple[int, float, bool, bool]] = []
        self.completed: list[tuple[int, str, Any]] = []
        self._t_update = 0
        self._t_view = 0
        self._links: list[tuple[Any, Callable[..., None]]] = [
            (plot.updated, self._before_update),
            (plot.viewReady, self._before_view),
        ]
        for signal, slot in self._links:
            signal.connect(slot)

    def attach(self, controller: Any) -> None:
        self.controller = controller
        for signal, slot in (
            (self.plot.updated, self._after_update),
            (self.plot.viewReady, self._after_view),
        ):
            signal.connect(slot)
            self._links.append((signal, slot))

    def clear(self) -> None:
        self.updates.clear()
        self.views.clear()
        self.completed.clear()

    def done(self, kind: str, since_ns: int) -> Any:
        """The snapshot of the first completed ``kind`` scan since ``since_ns``, or None."""
        for t, k, snap in self.completed:
            if k == kind and t >= since_ns:
                return snap
        return None

    def close(self) -> None:
        for signal, slot in self._links:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._links.clear()

    def _before_update(self, update: Any) -> None:
        self._t_update = t = time.perf_counter_ns()
        result, c = update.result, self.controller
        if result is None or c is None:
            return
        if update.view != c.view_key or update.gen != c.generation:
            return
        if result.hist is not None:
            self.completed.append((t, "hist", result.hist))
        if result.density is not None:
            self.completed.append((t, "density", result.density))

    def _after_update(self, update: Any) -> None:
        t = self._t_update
        ms = (time.perf_counter_ns() - t) / 1e6
        self.updates.append((t, ms, update.partial is not None, update.result is not None))

    def _before_view(self, _result: Any) -> None:
        self._t_view = time.perf_counter_ns()

    def _after_view(self, result: Any) -> None:
        t = self._t_view
        ms = (time.perf_counter_ns() - t) / 1e6
        self.views.append((t, ms, bool(result.served), bool(result.exact)))


class PlotSession:
    """The real services and main window with the plot scenarios' recorders (UI thread): as
    ``make_rig(plot=...)`` of ``tests/ui/test_responsiveness.py``, a :class:`PlotLog` and
    :class:`Brackets` connected before the window exists, pyqtgraph made ready before the show,
    the window at 1200 x 800 and the worker ready before anything opens (an open before the
    readiness PING is flow E)."""

    counter = 0

    def __init__(
        self,
        ui: Ui,
        work: Path,
        *,
        options: dict[str, float] | None = None,
        size: tuple[int, int] | None = WINDOW,
        budget_mib: int = BUDGET_MIB,
    ) -> None:
        import shiboken6

        from tests.ui.test_responsiveness import PlotDriver, PlotLog
        from tinyh5.app import build_services
        from tinyh5.core.budget import MemoryBudget
        from tinyh5.core.util import MiB
        from tinyh5.services.paths import AppPaths
        from tinyh5.services.plot_service import PlotService
        from tinyh5.services.settings import Settings
        from tinyh5.ui.main_window import MainWindow

        PlotSession.counter += 1
        self.folder = work / f"plot-session{PlotSession.counter}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.ui = ui
        self.paths = AppPaths(self.folder / "config", self.folder / "log", self.folder / "cache")
        self.settings = Settings(self.folder / "settings.ini")
        self.budget = MemoryBudget(budget_mib * MiB)
        self.services: Any = build_services(
            self.budget, self.paths, start_worker=True, settings=self.settings
        )
        services: Any = self.services
        if options:
            keywords: dict[str, Any] = dict(options)
            built = services.plot
            services.plot = PlotService(
                services.io,
                services.worker,
                services.browse,
                services.tasks,
                self.budget,
                self.settings,
                **keywords,
            )
            built.shutdown()
            shiboken6.delete(built)
        self.log: Any = PlotLog(services)
        self.brackets = Brackets(services.plot)
        self.scan_submits: list[int] = []
        submit = services.worker.submit

        def submit_times(op: Any, **kwargs: Any) -> int:
            if str(getattr(op, "value", op)).lower() == "scan":
                self.scan_submits.append(time.perf_counter_ns())
            return int(submit(op, **kwargs))

        services.worker.submit = submit_times
        self.window: Any = MainWindow(services, ui.theme, ui.icons, self.settings, ui.font)
        self.window.restore_layout()
        self.log.attach(self.window.plot_panel().controller)
        self.brackets.attach(self.window.plot_panel().controller)
        self.window.plot_runtime().ensure_ready()
        model = self.window.model()
        self.ready: set[int] = set()
        self.failed: set[int] = set()
        model.fileReady.connect(lambda fid: self.ready.add(int(fid)))
        model.fileFailed.connect(lambda fid: self.failed.add(int(fid)))
        window = self.window
        window.resize(*SHOW_SIZE)
        window.show()
        ui.wait(self._exposed, what="window exposed")
        if size is not None:  # after the show: a larger window is clamped to the screen there
            window.resize(*size)
            ui.wait(lambda: window.splitter().width() == size[0], what="window resized")
        window.raise_()
        window.activateWindow()
        ui.wait(lambda: services.worker.state == "ready", what="worker ready")
        ui.wait(
            lambda: services.plot.worker_available() and bool(services.worker.pid),
            what="plot worker available",
        )
        ui.idle(200)
        self.driver: Any = PlotDriver(window, services, self.wait, self.log)

    # ------------------------------------------------------------------------------- helpers
    def _exposed(self) -> bool:
        handle = self.window.windowHandle()
        return handle is not None and bool(handle.isExposed())

    def wait(self, pred: Callable[[], bool], timeout_ms: int = int(WAIT_S * 1000)) -> None:
        self.ui.wait(pred, timeout_ms / 1000, what="the plot")

    @property
    def controller(self) -> Any:
        return self.window.plot_panel().controller

    @property
    def cache_dir(self) -> Path:
        return Path(self.paths.cache_dir) / "pyramids"

    def open(self, path: Path) -> int:
        model = self.window.model()
        before = {fid for fid, _ in model.files()}
        self.window.opener().open_paths([str(path)])
        new = {fid for fid, _ in model.files()} - before
        if len(new) != 1:
            raise RuntimeError(f"opening {path} added rows {sorted(new)}")
        fid = int(new.pop())
        self.ui.wait(lambda: fid in self.ready or fid in self.failed, what=f"{path.name} open")
        if fid in self.failed:
            raise RuntimeError(f"{path.name} did not open")
        return fid

    def watchdog(self) -> Any:
        from tinyh5.ui.watchdog import EventLoopWatchdog

        dog = EventLoopWatchdog(interval_ms=WATCHDOG_MS, stall_ms=STALL_MS, io=self.services.io)
        dog.add_ui_trace(self.window.grid_panel().controller.paint_trace.entries)
        dog.add_ui_trace(self.window.plot_panel().paint_trace.entries)
        return dog

    def steps_idle(self) -> bool:
        return not getattr(self.services.worker, "_steps", None)

    def leave(self, fid: int) -> None:
        """Select the file's root (the plot is cleared: scans cancelled, readers closed) and
        wait until the worker runs no step job and the I/O thread is idle."""
        window, panel = self.window, self.window.plot_panel()
        window.navigation().go(fid, "/")
        io = self.services.io
        self.ui.wait(
            lambda: (
                panel.current() is None
                and self.steps_idle()
                and io.pending_count() == 0
                and io.busy() is None
            ),
            SCAN_WAIT_S,
            what="the plot left",
        )

    def clear_cache(self) -> int:
        """Delete the plot's cache files (between first plots); returns the bytes removed."""
        removed = 0
        if self.cache_dir.is_dir():
            for entry in self.cache_dir.iterdir():
                with contextlib.suppress(OSError):
                    removed += entry.stat().st_size
                    entry.unlink()
        return removed

    def _select(self, fid: int, path: str) -> None:
        window = self.window
        window.navigation().go(fid, path)
        self.ui.wait(
            lambda: (
                (ref := window.tree_view().current_ref()) is not None
                and (ref.file_id, ref.path) == (fid, path)
            ),
            what="selected",
        )

    def show_plot_tab(self, fid: int, path: str) -> None:
        """Select ``path`` with the Plot tab shown (without waiting for it to settle)."""
        p = self.driver
        self.settings.set_dataset_tab("plot")  # the tab a dataset selection shows (1.1)
        self._select(fid, path)
        if self.window.center().page() != "plot":
            p.action("view.center_plot")
        self.ui.wait(p.shown(fid, path), what="plot shown")

    def show_data_tab(self, fid: int, path: str) -> None:
        """Select ``path`` with the Data tab shown and wait until its grid is open. The center
        shows the last tab chosen for datasets (1.1): it is set to Data first, so the selection
        never opens (and starts scanning) the plot before the measured action."""
        window = self.window
        self.settings.set_dataset_tab("data")
        self._select(fid, path)
        if window.center().page() != "data":
            self.driver.action("view.center_data")
        grid = window.grid_panel()
        self.ui.wait(
            lambda: (
                window.center().page() == "data"
                and grid.current() == (fid, path)
                and grid.controller.phase not in ("idle", "opening")
            ),
            what="grid shown",
        )

    def close(self) -> bool:
        from tests.ui.test_responsiveness import dispose

        self.log.close()
        dispose(self.log)
        self.brackets.close()
        self.window.release()
        clean = bool(self.services.shutdown(2.0))
        self.window.close()
        self.window.deleteLater()
        self.ui.idle(50)
        return clean


# ============================================================================== small helpers
def ms_ns(t1: int | None, t0: int) -> float:
    return math.inf if t1 is None else (t1 - t0) / 1e6


def finite(values: Sequence[float]) -> list[float]:
    return [v for v in values if math.isfinite(v)]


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


def run_ticks(
    ui: Ui, owner: Any, interval_ms: int, count: int, step: Callable[[int], None]
) -> None:
    """Call ``step(i)`` every ``interval_ms`` (a precise timer parented to ``owner``) ``count``
    times, then return."""
    from PySide6.QtCore import Qt, QTimer

    state: dict[str, Any] = {"i": 0, "error": None}
    timer = QTimer(owner)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(interval_ms)

    def tick() -> None:
        i = state["i"]
        if i >= count or state["error"] is not None:
            timer.stop()
            return
        try:
            step(i)
        except Exception as exc:
            state["error"] = exc
            timer.stop()
            return
        state["i"] = i + 1

    timer.timeout.connect(tick)
    timer.start()
    try:
        ui.wait(lambda: state["i"] >= count or state["error"] is not None, 300.0, what="ticks")
    finally:
        timer.stop()
        timer.deleteLater()
    if state["error"] is not None:
        raise RuntimeError("a timed step failed") from state["error"]


def dog_summary(dog: Any) -> dict[str, Any]:
    r = dog.report()
    return {
        "ticks": r.ticks,
        "max_gap_ms": round(r.max_gap_ms, 2),
        "p99_corrected_ms": round(r.p99_corrected_ms, 2),
        "stalls": [[round(s.duration_ms, 1), list(s.tasks)[:3]] for s in r.stalls[:5]],
    }


@contextlib.contextmanager
def frozen_gc() -> Iterator[None]:
    """The collector collected, then frozen for the block (rule 44)."""
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def _painted_after(clock: Any, t_ns: int) -> bool:
    """A plot frame started at or after ``t_ns``."""
    return clock.first_after(t_ns) is not None


def _density_complete(ps: PlotSession, since_ns: int) -> bool:
    """A density scan requested at or after ``since_ns`` has delivered its result and the
    controller shows that grid (its counts, ready)."""
    from tests.ui.test_responsiveness import density_exact

    done = ps.brackets.done("density", since_ns)
    snap = ps.controller.density()
    return (
        done is not None
        and snap is not None
        and bool(density_exact(ps.driver))
        and int(snap.n_in) == int(done.n_in)
    )


def _stamp(out: list[int], _error: object) -> None:
    """An export's ``done``: when it was called."""
    out.append(time.perf_counter_ns())


def _exported(finished: Sequence[tuple[int, str]], target: Path) -> bool:
    """The panel announced the export of ``target`` (``exportFinished``)."""
    return any(f == str(target) for _t, f in finished)


def file_label(name: str) -> str:
    return f"`{FILES[name].filename}`"


# ============================================================================== generate
def part_generate(ctx: Context, _ui: Ui | None) -> None:
    """Each measurement file generated in a child process, one at a time, then deleted."""
    names = [n for n in FILES if n != "table1e8" or ctx.table1e8]
    for name in names:
        path = need_file(ctx, name)
        if path is None:
            continue
        drop_file(ctx, name)
        print(f"generate: {name} {ctx.result.data['files'][name]}", flush=True)


# ============================================================================== first plot
def _first_plot_run(ps: PlotSession, fid: int, path: str) -> dict[str, Any]:
    """One first plot of ``path`` from the Data tab (View > Show Plot), the cache emptied."""
    from tests.ui.test_responsiveness import first_plot

    p, ui, log = ps.driver, ps.ui, ps.log
    ps.leave(fid)
    ps.clear_cache()
    ps.show_data_tab(fid, path)
    ui.idle(150)
    c = ps.controller
    clock = p.clock()
    dog = ps.watchdog()
    try:
        with frozen_gc():
            ps.brackets.clear()
            ps.scan_submits.clear()
            dog.start()
            t0 = p.action("view.center_plot")
            ui.wait(p.shown(fid, path), what="plot shown")

            def complete() -> bool:
                opened = c.opened
                scanning = opened is not None and opened.flow in ("io_scan", "worker_scan")
                done = not scanning or any(u.result for u in log.current_updates())
                return bool(p.refined() and done)

            ui.wait(complete, SCAN_WAIT_S, what=f"{path} complete")
            ui.idle(150)  # the last frames
            dog.stop()
    finally:
        clock.close()
        clock.deleteLater()
    fp = first_plot(log, clock, t0, c)
    updates = log.current_updates()
    first_part = next((u.t_ns for u in updates if u.coarse_part), None)
    done = next((u for u in updates if u.coarse_done is not None), None)
    partials = [u for u in updates if u.partial_rows is not None]
    result = next((u for u in updates if u.result), None)
    submit = ps.scan_submits[0] if ps.scan_submits else None
    first_partial = None
    if submit is not None and partials:
        first_partial = (partials[0].t_ns - submit) / 1e6
    cache_bytes = None
    if result is not None and result.cache_path:
        with contextlib.suppress(OSError):
            cache_bytes = os.path.getsize(result.cache_path)
    applied = [ms for _t, ms, partial, _r in ps.brackets.updates if partial]
    opened = c.opened
    return {
        "flow": fp.flow,
        "coarse_painted_ms": fp.coarse_painted_ms,
        "coarse_done": list(fp.coarse_done) if fp.coarse_done is not None else None,
        "first_curve_ms": fp.first_curve_ms,
        "first_rows_ms": ms_ns(first_part, t0) if first_part is not None else None,
        "box_end_ms": ms_ns(done.t_ns, t0) if done is not None else None,
        "partials": len(partials),
        "partials_before_result": fp.partials_before_result,
        "partial_timeline": [
            [round(ms_ns(u.t_ns, t0), 1), u.partial_rows]
            for u in partials[:: max(1, len(partials) // 12)]
        ],
        "first_partial_after_submit_ms": first_partial,
        "result_ms": fp.result_ms if math.isfinite(fp.result_ms) else None,
        "progress_gap_min_ms": min(fp.progress_gaps_ms) if fp.progress_gaps_ms else None,
        "partial_apply_ms": [round(v, 3) for v in applied],
        "cache_bytes": cache_bytes,
        "cache_path": bool(result is not None and result.cache_path),
        "rows": None if opened is None else int(opened.n),
        "status": c.status_text(),
        "watchdog": dog_summary(dog),
    }


def _cancel_run(ps: PlotSession, fid: int, path: str) -> float:
    """The overview task's Cancel after the first worker partial: ms to the "stopped" notice."""
    from tinyh5.ui.plot.controller import NOTICE_STOPPED

    ui, log = ps.ui, ps.log
    ps.leave(fid)
    ps.clear_cache()
    log.clear()
    ps.show_plot_tab(fid, path)
    ui.wait(
        lambda: any(u.partial_rows is not None for u in log.current_updates()),
        SCAN_WAIT_S,
        what="a worker partial",
    )
    tasks = ps.services.tasks
    overview = [t for t in tasks._tasks.values() if t.label.startswith(OVERVIEW_TASK)]
    if len(overview) != 1:
        raise RuntimeError(f"expected one overview task, found {len(overview)}")
    notices: list[tuple[int, str]] = []
    c = ps.controller

    def on_notice(notice: Any) -> None:
        notices.append((time.perf_counter_ns(), str(notice[0])))

    c.noticeRaised.connect(on_notice)
    try:
        t0 = time.perf_counter_ns()
        tasks.cancel(overview[0].task_id)
        ui.wait(lambda: any(k == NOTICE_STOPPED for _t, k in notices), what="stopped notice")
    finally:
        c.noticeRaised.disconnect(on_notice)
    t1 = next(t for t, k in notices if k == NOTICE_STOPPED)
    ui.wait(ps.steps_idle, what="the scan ended")
    return (t1 - t0) / 1e6


def _first_plots(ctx: Context, ui: Ui, key: str, path: Path, dataset: str) -> None:
    res = ctx.result
    ps = PlotSession(ui, ctx.work)
    try:
        fid = ps.open(path)
        runs = []
        for k in range(ctx.runs):
            runs.append(_first_plot_run(ps, fid, dataset))
            print(f"first_plot: {key} run {k + 1}: {runs[-1]['result_ms']} ms", flush=True)
        res.data.setdefault("first_plot", {})[key] = runs
        if key == "col1e8_gzip":
            cancels = [_cancel_run(ps, fid, dataset) for _ in range(ctx.runs)]
            res.data["cancel"] = {"file": key, "ms": [round(v, 2) for v in cancels]}
        ps.leave(fid)
        ps.clear_cache()
    finally:
        ps.close()


def part_first_plot(ctx: Context, ui: Ui) -> None:
    for name in FIRST_PLOT_FILES:
        path = need_file(ctx, name)
        if path is None:
            continue
        try:
            _first_plots(ctx, ui, name, path, FILES[name].dataset)
        finally:
            drop_file(ctx, name)
    _first_plots(ctx, ui, "series_1e9", ctx.fixtures / SERIES_FILE, SERIES_PATH)


# ============================================================================== zoom
def _zoom_ranges(rng: random.Random, n: int, lo: float, hi: float) -> list[tuple[float, float]]:
    out = []
    for _ in range(ZOOM_VIEWS):
        span = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        span = min(span, n - 1.0)
        x0 = rng.uniform(0.0, n - 1.0 - span)
        out.append((float(math.floor(x0)), float(math.floor(x0) + math.floor(span))))
    return out


def _zoom_run(ps: PlotSession, ranges: list[tuple[float, float]], regime: str) -> dict[str, Any]:
    """The views of one run, ``ZOOM_SPACING_MS`` apart, each applied as a box zoom does (the
    view's range, then ``on_range``): per view the event to the frame of a served view of its
    range or a later one, the immediate redraw (the ``on_range`` call, and its frame), the
    settled serves and the worker's exact refinements."""
    from tests.ui.test_responsiveness import served_latencies, settled_after

    ui, p, log, c = ps.ui, ps.driver, ps.log, ps.controller
    clock = p.clock()
    dog = ps.watchdog()
    events: list[tuple[int, tuple[float, float]]] = []
    calls: list[float] = []
    try:
        with frozen_gc():
            log.clear()
            ps.brackets.clear()
            dog.start()

            def step(i: int) -> None:
                t = time.perf_counter_ns()
                p.box_zoom((float(ranges[i][0]), float(ranges[i][1])))
                calls.append((time.perf_counter_ns() - t) / 1e6)
                x = c.ranges[0]
                events.append((t, (float(x[0]), float(x[1]))))

            run_ticks(ui, ps.window, ZOOM_SPACING_MS, len(ranges), step)
            t_last, x_last = events[-1]
            ui.wait(p.served, 30.0, what="the last view served")
            if regime != "file levels":
                with contextlib.suppress(TimeoutError):
                    ui.wait(p.exact, 30.0, what="the last view exact")
            ui.idle(100)
            dog.stop()
        latencies = served_latencies(events, log.views, clock)
        settled, _view = settled_after(t_last, x_last, log.views, clock)
        immediate = [ms_ns(clock.first_after(t), t) for t, _x in events]
        applied = log.applied_views()
        worker = [v for v in applied if v.worker]
        index = {x: t for t, x in events}
        worker_ms = [ms_ns(clock.first_after(v.t_ns), index[v.x]) for v in worker if v.x in index]
        kinds = {"file levels": 0, "raw": 0, "worker exact": 0, "not served": 0}
        for v in log.views:
            if not v.served:
                kinds["not served"] += 1
            elif v.exact and v.worker:
                kinds["worker exact"] += 1
            elif v.exact:
                kinds["raw"] += 1
            else:
                kinds["file levels"] += 1
        settle_ms = [ms for _t, ms, served, exact in ps.brackets.views if not (served and exact)]
        return {
            "served_ms": [round(v, 2) if math.isfinite(v) else None for v in latencies],
            "settled_last_ms": round(settled, 2) if math.isfinite(settled) else None,
            "on_range_ms": [round(v, 3) for v in calls],
            "immediate_frame_ms": [round(v, 2) for v in finite(immediate)],
            "view_handling_ms": [round(v, 3) for v in settle_ms],
            "worker_exact_ms": [round(v, 1) for v in finite(worker_ms)],
            "views": kinds,
            "m4_ranges": log.m4_ranges,
            "watchdog": dog_summary(dog),
        }
    finally:
        clock.close()
        clock.deleteLater()


def part_zoom(ctx: Context, ui: Ui) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    res = ctx.result
    path = need_file(ctx, "col1e9_zstd")
    if path is None:
        return
    dataset = FILES["col1e9_zstd"].dataset
    try:
        ps = PlotSession(ui, ctx.work)
        try:
            fid = ps.open(path)
            p, log = ps.driver, ps.log
            t0 = time.perf_counter()
            ps.show_plot_tab(fid, dataset)
            ps.wait(p.refined, int(SCAN_WAIT_S * 1000))
            scanned = [u for u in log.current_updates() if u.result]
            committed = scanned[-1].cache_path if scanned else None
            res.facts["scan"] = (
                f"the overview of {file_label('col1e9_zstd')} completed in "
                f"{time.perf_counter() - t0:.1f} s (flow {ps.controller.opened.flow})"
            )
            if committed is None:
                res.errors.append("the scan wrote no cache file: the zoom part needs flow A")
                return
            info = ps.controller.opened.ys[0]
            res.data["cache"] = {
                "bytes": os.path.getsize(committed),
                "file_levels": list(info.file_levels),
                "ui_from": info.ui_from,
            }
            ps.leave(fid)
            log.clear()
            ps.show_plot_tab(fid, dataset)
            ps.wait(p.refined, int(SCAN_WAIT_S * 1000))
            flow = str(ps.controller.opened.flow)
            res.data["reopened_flow"] = flow
            if flow != "cached":
                res.errors.append(f"reopened as flow {flow}, not cached")
            ps.wait(p.served)
            n = int(ps.controller.opened.n)
            regimes: dict[str, list[dict[str, Any]]] = {}
            for name, lo, hi in ZOOM_REGIMES:
                regimes[name] = []
                for run in range(ZOOM_RUNS):
                    rng = random.Random(1_000 * (ZOOM_REGIMES.index((name, lo, hi)) + 1) + run)
                    ranges = _zoom_ranges(rng, n, lo, hi)
                    regimes[name].append(_zoom_run(ps, ranges, name))
                    print(f"zoom: {name} run {run + 1}", flush=True)
                    QTest.keyClick(p.view, Qt.Key.Key_R)  # back to the full range
                    ps.wait(p.served)
                    ui.idle(200)
            res.data["regimes"] = regimes
            ps.leave(fid)
        finally:
            ps.close()
    finally:
        drop_file(ctx, "col1e9_zstd")


# ============================================================================== histogram
def _hist_runs(ctx: Context, ps: PlotSession, fid: int, path: str, label: str) -> None:
    from tinyh5.core.stats import BIN_CHOICES

    ui, p, c = ps.ui, ps.driver, ps.controller
    ps.show_plot_tab(fid, path)
    ps.wait(p.refined, int(SCAN_WAIT_S * 1000))
    runs = []
    for _ in range(ctx.runs):
        if c.chart != "line":
            p.action("plot.type_line")
            ps.wait(p.refined, int(SCAN_WAIT_S * 1000))
        first: list[int] = []
        t0 = time.perf_counter_ns()

        def complete(first: list[int] = first, t0: int = t0) -> bool:
            if not first and c.histogram() is not None:
                first.append(time.perf_counter_ns())
            return bool(p.histogram_exact()) and ps.brackets.done("hist", t0) is not None

        with frozen_gc():
            ps.brackets.clear()
            t0 = p.action("plot.type_histogram")
            ui.wait(complete, SCAN_WAIT_S, what="complete histogram")
            exact_ms = ms_ns(time.perf_counter_ns(), t0)
        hist = c.histogram()
        result_t = next(t for t, k, _s in ps.brackets.completed if k == "hist" and t >= t0)
        runs.append(
            {
                "exact_ms": round(exact_ms, 1),
                "result_ms": round(ms_ns(result_t, t0), 1),
                "first_ms": round(ms_ns(first[0], t0), 1) if first else None,
                "sum": int(hist[1].sum()) if hist is not None else None,
            }
        )
    # re-binning: every BIN_CHOICES entry the plot's width allows, no request
    clock = p.clock()
    rebins: list[tuple[int, int, float, float]] = []
    try:
        requests = ps.log.chart_requests
        width = int(p.view.plot_size_px()[0])
        with frozen_gc():
            for bins in BIN_CHOICES:
                t1 = time.perf_counter_ns()
                p.panel.series_panel.binsEdited.emit(bins)
                call = ms_ns(time.perf_counter_ns(), t1)
                ui.wait(functools.partial(_painted_after, clock, t1), what="re-bin frame")
                frames = clock.frame_ms(t1)
                shown = c.histogram()
                rebins.append(
                    (
                        bins,
                        0 if shown is None else len(shown[1]),
                        call,
                        frames[0] if frames else 0.0,
                    )
                )
        extra = ps.log.chart_requests - requests
    finally:
        clock.close()
        clock.deleteLater()
    ctx.result.data.setdefault("hist", {})[label] = {
        "runs": runs,
        "rebins": [list(r) for r in rebins],
        "plot_width_px": width,
        "requests_during_rebin": extra,
        "status": c.status_text(),
    }
    p.action("plot.type_line")
    ps.wait(p.refined, int(SCAN_WAIT_S * 1000))


def part_hist(ctx: Context, ui: Ui) -> None:
    from tinyh5.services.goto import GotoTarget

    path = need_file(ctx, "col1e8_small")
    try:
        ps = PlotSession(ui, ctx.work)
        try:
            table = ps.open(ctx.fixtures / "big_table.h5")
            _hist_runs(ctx, ps, table, "/table", "big_table /table value")
            sparse = ps.open(ctx.fixtures / SERIES_FILE)
            # /sparse column 0 is the 2-D dataset's default series (5.2)
            ps.show_data_tab(sparse, "/sparse")
            ps.window.grid_panel().controller.goto(GotoTarget(0, 0))
            _hist_runs(ctx, ps, sparse, "/sparse", "/sparse column 0")
            if path is not None:
                col = ps.open(path)
                _hist_runs(ctx, ps, col, FILES["col1e8_small"].dataset, "col1e8_small")
        finally:
            ps.close()
    finally:
        drop_file(ctx, "col1e8_small")


# ============================================================================== density
def _density_runs(
    ctx: Context, ps: PlotSession, fid: int, path: str, *, label: str, spec: Any | None
) -> None:

    ui, p, c = ps.ui, ps.driver, ps.controller
    ps.show_plot_tab(fid, path)
    ps.wait(p.settled, int(SCAN_WAIT_S * 1000))
    runs = []
    for _ in range(ctx.runs):
        first: list[int] = []
        t0 = time.perf_counter_ns()

        def complete(first: list[int] = first, t0: int = t0) -> bool:
            if not first and c.density() is not None:
                first.append(time.perf_counter_ns())
            return _density_complete(ps, t0)

        with frozen_gc():
            if spec is not None:
                ps.brackets.clear()
                t0 = time.perf_counter_ns()
                p.panel.show_dataset(fid, path, spec=spec)
            else:
                ps.brackets.clear()
                t0 = p.action("plot.type_density")
            ui.wait(complete, SCAN_WAIT_S, what="complete density")
            exact_ms = ms_ns(time.perf_counter_ns(), t0)
        snap = c.density()
        result_t = next(t for t, k, _s in ps.brackets.completed if k == "density" and t >= t0)
        runs.append(
            {
                "exact_ms": round(exact_ms, 1),
                "result_ms": round(ms_ns(result_t, t0), 1),
                "first_ms": round(ms_ns(first[0], t0), 1) if first else None,
                "grid": None if snap is None else [int(v) for v in snap.counts.shape[::-1]],
                "n_in": None if snap is None else int(snap.n_in),
                "n_dropped": None if snap is None else int(snap.n_dropped + snap.n_nonpositive),
            }
        )
        # back to a line before the next run (the session's plot state keeps the last chart of
        # a dataset, so showing the same density spec again would request nothing)
        if spec is None:
            p.action("plot.type_line")
        else:
            line = dataclasses.replace(spec, x=None, chart="line", chart_auto=True)
            p.panel.show_dataset(fid, path, spec=line)
        ps.wait(p.refined, int(SCAN_WAIT_S * 1000))
    # a zoom of the density re-scans the visible ranges (1.3 #5)
    t_shown = time.perf_counter_ns()
    if spec is None:
        p.action("plot.type_density")
    else:
        p.panel.show_dataset(fid, path, spec=spec)
    ui.wait(functools.partial(_density_complete, ps, t_shown), SCAN_WAIT_S, what="density")
    zooms = []
    for k in range(min(ctx.runs, 5)):
        (x0, x1), _y = c.ranges[0], c.ranges[1]
        span = (x1 - x0) * (0.5 if k % 2 == 0 else 2.0)
        mid = (x0 + x1) / 2
        with frozen_gc():
            t0 = time.perf_counter_ns()
            p.box_zoom((mid - span / 2, mid + span / 2))
            ui.wait(
                functools.partial(_density_complete, ps, t0),
                SCAN_WAIT_S,
                what="re-binned density",
            )
            zooms.append(ms_ns(time.perf_counter_ns(), t0))
    ctx.result.data.setdefault("density", {})[label] = {
        "runs": runs,
        "zoom_ms": [round(v, 1) for v in zooms],
        "status": c.status_text(),
    }


def _density_core(ctx: Context) -> None:
    """``Density2D.update`` per 10^6 pairs on the largest grid (1024 x 1024) and the default
    grid of a 1200 x 800 plot (587 x 384), in slices of ``DENSITY_SLICE`` pairs (wave 1's open
    issue)."""
    import numpy as np

    from tinyh5.core.stats import Density2D
    from tinyh5.services.plot_scan import DENSITY_SLICE

    rng = np.random.default_rng(5)
    x = rng.standard_normal(1_000_000)
    y = rng.standard_normal(1_000_000)
    out = {}
    for nx, ny in ((1024, 1024), (587, 384)):
        times = []
        with frozen_gc():
            for _ in range(ctx.runs):
                d = Density2D((-5.0, 5.0), (-5.0, 5.0), nx, ny)
                t0 = time.perf_counter()
                for s in range(0, x.shape[0], DENSITY_SLICE):
                    d.update(x[s : s + DENSITY_SLICE], y[s : s + DENSITY_SLICE])
                times.append((time.perf_counter() - t0) * 1e3)
        out[f"{nx}x{ny}"] = [round(t, 2) for t in times]
    ctx.result.data["density_core_ms_per_1e6"] = out


def part_density(ctx: Context, ui: Ui) -> None:
    from tests.ui.test_responsiveness import density_spec

    _density_core(ctx)
    col = need_file(ctx, "col1e8_small")
    try:
        ps = PlotSession(ui, ctx.work)
        try:
            table = ps.open(ctx.fixtures / "big_table.h5")
            _density_runs(
                ctx, ps, table, "/table", label="big_table value against id", spec=density_spec()
            )
            if col is not None:
                fid = ps.open(col)
                _density_runs(
                    ctx,
                    ps,
                    fid,
                    FILES["col1e8_small"].dataset,
                    label="col1e8_small against rows",
                    spec=None,
                )
        finally:
            ps.close()
    finally:
        drop_file(ctx, "col1e8_small")
    if ctx.table1e8:
        big = need_file(ctx, "table1e8")
        if big is None:
            return
        try:
            from tinyh5.core.decimate import Selector
            from tinyh5.services.plot_types import ColumnRef
            from tinyh5.ui.plot.controller import PlotSpec

            spec = PlotSpec(
                (ColumnRef("/table", ("y",)),),
                ColumnRef("/table", ("x",)),
                "density",
                False,
                Selector.VALUE,
            )
            ps = PlotSession(ui, ctx.work)
            try:
                fid = ps.open(big)
                _density_runs(ctx, ps, fid, "/table", label="table1e8 y against x", spec=spec)
            finally:
                ps.close()
        finally:
            drop_file(ctx, "table1e8")


# ============================================================================== export
def _synthetic_view(ui: Ui) -> tuple[Any, Any]:
    """A bare ``PlotView`` at 1200 x 800 in a host widget (``tests/ui/test_plot_export.py``)."""
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from tests.ui import plotdriver
    from tinyh5.ui.grid.controller import PaintTrace
    from tinyh5.ui.plot.theme import PlotTheme
    from tinyh5.ui.plot.view import PlotView
    from tinyh5.ui.theme.tokens import LIGHT

    host = QWidget()
    plotdriver.ensure_ready(host)
    view = PlotView(PlotTheme.from_tokens(LIGHT, dark=False), PaintTrace(), host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(view)
    host.resize(*WINDOW)
    host.show()
    ui.wait(lambda: view.viewport().size().width() == WINDOW[0], what="view shown")
    return host, view


def _heartbeat_gap(ui: Ui, until: Callable[[], bool], min_ms: float) -> float:
    """The largest gap of a 1 ms UI-thread timer while waiting for ``until()`` (at least
    ``min_ms``)."""
    import numpy as np
    from PySide6.QtCore import QTimer

    stamps: list[float] = []
    timer = QTimer()
    timer.setInterval(1)
    timer.timeout.connect(lambda: stamps.append(time.perf_counter()))
    t0 = time.perf_counter()
    timer.start()
    try:
        ui.wait(lambda: until() and (time.perf_counter() - t0) * 1e3 >= min_ms, what="heartbeat")
    finally:
        timer.stop()
        timer.deleteLater()
    gaps = np.diff(np.asarray(stamps)) * 1e3
    return float(gaps.max()) if gaps.size else 0.0


def _export_synthetic(ctx: Context, ui: Ui) -> None:
    from tests.ui.test_plot_export import density, eight_lines
    from tinyh5.ui.plot.export import encode_png, render_png, render_svg

    res = ctx.result
    host, view = _synthetic_view(ui)
    out: dict[str, Any] = {}
    try:
        eight_lines(view)
        render_png(view)  # warm-up
        with frozen_gc():
            out["png_render_ms"] = [_timed(lambda: render_png(view)) for _ in range(ctx.runs)]
            out["svg_lines_ms"] = [_timed(lambda: render_svg(view)) for _ in range(ctx.runs)]
        image = render_png(view)
        idle, busy, encode = [], [], []
        for k in range(ctx.runs):
            idle.append(_heartbeat_gap(ui, lambda: True, 300.0))
            target = ctx.work / f"synthetic-{k}.png"
            done: list[int] = []
            t0 = time.perf_counter_ns()
            encode_png(image, str(target), functools.partial(_stamp, done))
            busy.append(_heartbeat_gap(ui, functools.partial(bool, done), 0.0))
            encode.append(ms_ns(done[0], t0))
            target.unlink(missing_ok=True)
        out["png_idle_gap_ms"] = [round(v, 2) for v in idle]
        out["png_busy_gap_ms"] = [round(v, 2) for v in busy]
        out["png_encode_write_ms"] = [round(v, 1) for v in encode]
        cap = density(512, 256)  # exactly SVG_DENSITY_MAX_BINS
        view.set_density(cap)
        view.set_ranges((0.0, 1.0), (0.0, 1.0))
        with frozen_gc():
            out["svg_density_cap_ms"] = [_timed(lambda: render_svg(view)) for _ in range(ctx.runs)]
        merged = density(587, 384)  # the default grid of a 1200 x 800 plot: merged 2 x 2
        view.set_density(merged)
        with frozen_gc():
            out["svg_density_merged_ms"] = [
                _timed(lambda: render_svg(view)) for _ in range(ctx.runs)
            ]
    finally:
        host.deleteLater()
        ui.idle(20)
    res.data["synthetic"] = out


def _timed(fn: Callable[[], object]) -> float:
    t0 = time.perf_counter()
    fn()
    return round((time.perf_counter() - t0) * 1e3, 3)


def _export_window(ctx: Context, ui: Ui) -> None:
    from tests.ui.test_responsiveness import density_exact, density_spec

    res = ctx.result
    ps = PlotSession(ui, ctx.work)
    folder = ctx.work / "exports"
    folder.mkdir(exist_ok=True)
    try:
        fid = ps.open(ctx.fixtures / "big_table.h5")
        p = ps.driver
        panel = p.panel
        finished: list[tuple[int, str]] = []
        panel.exportFinished.connect(lambda path: finished.append((time.perf_counter_ns(), path)))
        out: dict[str, Any] = {}
        for li, (label, spec) in enumerate(
            (("line of value", None), ("density of value against id", "d"))
        ):
            if spec is None:
                ps.show_plot_tab(fid, "/table")
                ps.wait(p.refined)
                ps.wait(p.served)
            else:
                t_shown = time.perf_counter_ns()
                panel.show_dataset(fid, "/table", spec=density_spec())
                ps.wait(functools.partial(_density_complete, ps, t_shown), int(SCAN_WAIT_S * 1000))
                ui.idle(300)  # a first density of a new view is asked again at the view's size
                ps.wait(functools.partial(_density_complete, ps, t_shown), int(WAIT_S * 1000))
                ps.wait(lambda: density_exact(p) and not panel.sync_pending())
            kinds: dict[str, Any] = {}
            for kind in ("png", "svg", "csv"):
                ui_ms, written_ms, sizes = [], [], []
                for k in range(ctx.runs):
                    target = folder / f"plot{li}-{k}.{kind}"
                    finished.clear()
                    with frozen_gc():
                        t0 = time.perf_counter_ns()
                        panel.export_to(kind, str(target))
                        rendered = time.perf_counter_ns()
                        ui.wait(
                            functools.partial(_exported, finished, target),
                            what=f"{kind} written",
                        )
                    done = next(t for t, f in finished if f == str(target))
                    ui_ms.append(round(ms_ns(rendered, t0), 2))
                    written_ms.append(round(ms_ns(done, t0), 1))
                    sizes.append(target.stat().st_size)
                    target.unlink(missing_ok=True)
                kinds[kind] = {"ui_ms": ui_ms, "written_ms": written_ms, "bytes": sizes[-1]}
            snap = ps.controller.density() if spec is not None else None
            if snap is not None:
                kinds["grid"] = [int(v) for v in snap.counts.shape[::-1]]
            out[label] = kinds
        res.data["window"] = out
    finally:
        ps.close()
        shutil.rmtree(folder, ignore_errors=True)


def part_export(ctx: Context, ui: Ui) -> None:
    _export_synthetic(ctx, ui)
    _export_window(ctx, ui)


# ============================================================================== costs
def _cost_rig(ui: Ui, size: tuple[int, int]) -> Any:
    """``tests/ui/test_plot_view.py``'s rig in this process: a ``PlotView`` in a shown host,
    every synthetic move delivered (``mouseRateLimit=0`` after the runtime applied 60)."""
    import pyqtgraph as pg

    from tests.ui.test_plot_view import build_rig, settle

    rig = build_rig(lambda c: ui.wait(c, 20.0, what="plot frame"), size=size)
    pg.setConfigOptions(mouseRateLimit=0)
    rig.host.show()
    rig.view.set_ranges((0.0, 10.0), (0.0, 10.0))
    settle(rig)
    return rig


def _free_rig(ui: Ui, rig: Any) -> None:
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    rig.host.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    ui.idle(20)


def _bucket_frames(rig: Any, data: list[Any], stride: int) -> list[float]:
    """Line frames of 8 series with M4 buckets of ``stride`` device columns (1: device pixels;
    the DPR: logical pixels, the slow-frame fallback)."""
    from tests.ui.test_plot_view import frame_after, m4_points, settle
    from tinyh5.core.decimate import pixel_edges
    from tinyh5.ui.plot.model import SeriesStyle

    view = rig.view
    view.set_series([SeriesStyle(f"s{i}", i, True, False, "line") for i in range(len(data))])
    n = data[0].shape[0]
    view.set_ranges(
        (0.0, float(n - 1)), (min(float(d.min()) for d in data), max(float(d.max()) for d in data))
    )
    settle(rig)
    grid = view.pixel_grid(stride=stride)
    edges = pixel_edges(0.0, float(n - 1), grid, n)
    for i, y in enumerate(data):
        view.set_line_points(i, m4_points(y, edges), columns=grid.columns)
    frame_after(rig)
    return [frame_after(rig)[1] for _ in range(7)]


def _costs_child(ctx: Context, ui: Ui) -> None:
    """One device pixel ratio's frame costs (``tests/ui/test_plot_view.py``'s methods), each
    case in a fresh rig, 3 repeats."""
    import numpy as np

    from tests.ui import test_plot_view as tpv
    from tinyh5.services.plot_types import DensitySnapshot
    from tinyh5.ui.plot.theme import PlotTheme
    from tinyh5.ui.theme.tokens import DARK, LIGHT

    res = ctx.result
    cases: dict[str, list[list[float]]] = {}
    dpr = 0.0

    def case(name: str, fn: Callable[[Any], list[float]], size: tuple[int, int] = WINDOW) -> None:
        nonlocal dpr
        for _ in range(3):
            rig = _cost_rig(ui, size)
            with frozen_gc():
                values = fn(rig)
            dpr = float(rig.dpr)
            _free_rig(ui, rig)
            cases.setdefault(name, []).append([round(v, 3) for v in values])
        print(f"costs DPR {ctx.dpr}: {name}", flush=True)

    walk = tpv.walk_data(1 << 20)
    noise = tpv.noise_data(1 << 20)
    case("line frame, 8 random walks", lambda r: tpv.line_frames(r, walk))
    case("line frame, 8 dense noise", lambda r: tpv.line_frames(r, noise))
    case("zoom update (setData + frame), 8 walks", lambda r: tpv.zoom_updates(r, walk))
    small = tpv.walk_data(tpv.CROSSHAIR_POINTS // 4 * 64)
    case("crosshair move → painted, 8 × 4,604 points", lambda r: tpv.crosshair_moves(r, small))

    def scatter_pan(rig: Any) -> list[float]:
        return list(tpv.scatter_frames(rig, 200_000)[0])

    def scatter_cached(rig: Any) -> list[float]:
        return list(tpv.scatter_frames(rig, 200_000)[1])

    case("scatter frame (cache image rendered), 200,000 points", scatter_pan)
    case("scatter frame (cached image), 200,000 points", scatter_cached)
    case("scatter hover → painted, 199,999 points", lambda r: tpv.scatter_hover(r, 199_999))

    def density_updates(rig: Any) -> list[float]:
        rng = np.random.default_rng(3)
        grids = [rng.integers(0, 1_000, (1024, 1024)).astype(np.uint32) for _ in range(2)]
        snaps = [
            DensitySnapshot(g, (0.0, 1.0), (0.0, 1.0), False, False, int(g.sum()), 0, 0, True)
            for g in grids
        ]
        rig.view.set_ranges((0.0, 1.0), (0.0, 1.0))
        out = []
        for k in range(7):
            changed, frame = tpv.frame_after(
                rig, functools.partial(rig.view.set_density, snaps[k % 2])
            )
            out.append(changed + frame)
        return out

    def histogram_updates(rig: Any) -> list[float]:
        rng = np.random.default_rng(3)
        edges = np.linspace(0.0, 1.0, 2_401)
        counts = [rng.integers(0, 10_000, 2_400).astype(np.int64) for _ in range(2)]
        rig.view.set_ranges((0.0, 1.0), (0.0, 10_000.0))
        out = []
        for k in range(7):
            changed, frame = tpv.frame_after(
                rig,
                functools.partial(rig.view.set_histogram, edges, counts[k % 2], log_y=False),
            )
            out.append(changed + frame)
        return out

    def theme_switches(rig: Any) -> list[float]:
        from tinyh5.ui.plot.model import SeriesStyle

        view = rig.view
        light = PlotTheme.from_tokens(LIGHT, dark=False)
        dark = PlotTheme.from_tokens(DARK, dark=True)
        view.set_series(
            [SeriesStyle("a", 2, True, False, "line"), SeriesStyle("b", 5, True, True, "line")]
        )
        for i in range(2):
            view.set_line_points(i, tpv.line(), columns=1_000)
        view.set_ranges((0.0, 99.0), (0.0, 99.0), (0.0, 99.0))
        out = []
        for k in range(7):
            theme = dark if k % 2 == 0 else light
            changed, frame = tpv.frame_after(rig, functools.partial(view.apply_theme, theme))
            out.append(changed + frame)
        return out

    case("density update 1024²", density_updates)
    case("histogram update 2,400 bins", histogram_updates)
    case("theme switch + frame", theme_switches)
    if ctx.dpr == 2:
        case(
            "line frame 2560×1440, 8 dense noise, device buckets",
            lambda r: _bucket_frames(r, noise, 1),
            BIG_WINDOW,
        )
        case(
            "line frame 2560×1440, 8 dense noise, logical buckets (fallback)",
            lambda r: _bucket_frames(r, noise, 2),
            BIG_WINDOW,
        )
        case(
            "line frame 1200×800, 8 dense noise, logical buckets (fallback)",
            lambda r: _bucket_frames(r, noise, 2),
        )
    res.data["cases"] = cases
    res.data["dpr"] = dpr
    if ctx.dpr == 1:
        _memory_serves(ctx, ui)


def _memory_serves(ctx: Context, ui: Ui) -> None:
    """The controller's immediate redraw (L3, 2,400 and 7,680 bucket columns) and settled
    serve (L2, ``SERVE_MAX_RECORDS`` per series) of 8 series of 7.2 x 10^8 rows held in memory
    (``tests/ui/test_plot_controller.py``'s synthetic flow A)."""
    from PySide6.QtCore import QObject

    from tests.ui.test_plot_controller import _big_controller
    from tinyh5.core.util import GiB, MiB
    from tinyh5.services.plot_types import ViewResult
    from tinyh5.services.settings import Settings

    settings = Settings(ctx.work / "serves.ini")
    holder = QObject()
    out: dict[str, Any] = {}
    try:
        for columns in (2_400, 7_680):
            c, _stub = _big_controller(settings, holder, 512 * MiB, 3, columns)
            times = []
            with frozen_gc():
                for k in range(3 * ctx.runs):
                    lo = 1e8 + k * 1e7
                    t0 = time.perf_counter()
                    c.on_range((lo, lo + 3e8), (-500.0, 500.0))
                    times.append((time.perf_counter() - t0) * 1e3)
            c.close()
            out[f"immediate {columns:,}"] = [round(v, 3) for v in times]
            c, stub = _big_controller(settings, holder, 2 * GiB, 2, columns)

            def not_served(req: Any) -> Any:
                return ViewResult(
                    req.view, req.gen, req.seq, req.x0, req.x1, req.i0, req.i1, req.grid,
                    False, False, -1, (), 0,
                )  # fmt: skip

            stub.viewReady.emit(not_served(stub.views[-1]))
            settled = []
            with frozen_gc():
                for k in range(ctx.runs):
                    lo = 2e7 + k * 1e7
                    c.on_range((lo, lo + 4e8), (-500.0, 500.0))
                    answer = not_served(stub.views[-1])
                    t0 = time.perf_counter()
                    stub.viewReady.emit(answer)
                    settled.append((time.perf_counter() - t0) * 1e3)
            c.close()
            out[f"settled {columns:,}"] = [round(v, 3) for v in settled]
    finally:
        holder.deleteLater()
        ui.idle(20)
    ctx.result.data["serves"] = out


def part_costs(ctx: Context, ui: Ui | None) -> None:
    """The coordinator: one child per device pixel ratio (``QT_SCALE_FACTOR``, rule 18) on a
    2600 x 1500 logical offscreen screen; a child measures (``--dpr``)."""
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
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--part", "costs", "--dpr", str(dpr), "--part-out", str(out),
            "--fixtures", str(ctx.fixtures), "--runs", str(ctx.runs),
            "--work", str(ctx.work / f"dpr{dpr}"),
        ]  # fmt: skip
        (ctx.work / f"dpr{dpr}").mkdir(parents=True, exist_ok=True)
        code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
        entry: dict[str, Any] = {"exit": code, "wall_s": round(wall, 1), "machine": machine}
        if not out.exists():
            res.errors.append(f"the DPR-{dpr} child wrote no result (exit {code}): {text[-1500:]}")
        else:
            child = PartData.from_json(json.loads(out.read_text("utf-8")))
            res.errors += [f"DPR {dpr}: {e}" for e in child.errors]
            entry.update(child.data, rss_peak=child.rss_peak)
        res.data[f"dpr{dpr}"] = entry


# ============================================================================== no-Qt parts
def _pytest_env(**extra: str) -> dict[str, str]:
    from tinyh5.services.runtime import malloc_env

    env = dict(os.environ)
    env.update(malloc_env())
    env["TINYH5_STRICT_TIMING"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("QT_SCALE_FACTOR", None)
    env.update(extra)
    return env


def part_scenarios(ctx: Context, _ui: Ui | None) -> None:
    """P1-P6 in ``--repeats`` fresh pytest processes each, strict limits, JSON-lines reports."""
    runs = []
    for rep in range(ctx.repeats):
        for test in P_TESTS:
            report = ctx.work / f"{test}-{rep}.jsonl"
            junit = ctx.work / f"{test}-{rep}.xml"
            report.unlink(missing_ok=True)
            command = [
                sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                "--timeout=900", f"--junitxml={junit}",
                "tests/ui/test_responsiveness.py", "-k", test,
            ]  # fmt: skip
            env = _pytest_env(TINYH5_SCENARIO_REPORT=str(report))
            code, text, wall, machine = run_child(command, env, SCENARIO_TIMEOUT_S)
            windows = []
            if report.exists():
                windows = [
                    json.loads(line)
                    for line in report.read_text("utf-8").splitlines()
                    if line.strip()
                ]
            runs.append(
                {
                    "rep": rep,
                    "test": test,
                    "exit": code,
                    "wall_s": round(wall, 1),
                    "machine": machine,
                    "cases": parse_junit(junit),
                    "windows": windows,
                    "tail": text[-1200:] if code not in (0, 1) else "",
                }
            )
            print(f"scenarios: {test} run {rep + 1}: exit {code}, {wall:.0f} s", flush=True)
    ctx.result.data["runs"] = runs


def part_walk(ctx: Context, _ui: Ui | None) -> None:
    """The robustness walk of 8.7 (every ci fixture in the window, with its Plot tab), once."""
    junit = ctx.work / "walk.xml"
    command = [
        sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--timeout=900",
        f"--junitxml={junit}", "tests/ui/test_robustness_gui.py",
    ]  # fmt: skip
    code, text, wall, machine = run_child(command, _pytest_env(), PART_TIMEOUT_S)
    ctx.result.data.update(
        exit=code,
        wall_s=round(wall, 1),
        machine=machine,
        cases=parse_junit(junit),
        tail=text[-1500:] if code else "",
    )


def part_memory(ctx: Context, _ui: Ui | None) -> None:
    """The scripted memory session (8.6, with its plot steps) ``--sessions`` times, seeds 101,
    102, …, each with ``--plot-column`` on ``col1e8_small`` (a 10^8-point worker scan)."""
    from tests.system.session_main import JUMPS, session_argv, session_env
    from tests.system.test_memory_session import check_session, sums

    column = need_file(ctx, "col1e8_small")
    plot_column = None if column is None else f"{column}:{FILES['col1e8_small'].dataset}"
    sessions = []
    try:
        for k in range(ctx.sessions):
            seed = SEED_BASE + k
            out = ctx.work / f"session-{seed}.json"
            out.unlink(missing_ok=True)
            argv = session_argv(
                out, ctx.fixtures, ctx.work / f"session-{seed}", seed=seed, plot_column=plot_column
            )
            code, text, wall, machine = run_child(argv, session_env(malloc=True), SESSION_TIMEOUT_S)
            shutil.rmtree(ctx.work / f"session-{seed}", ignore_errors=True)
            if not out.exists():
                ctx.result.errors.append(
                    f"session {seed} wrote no JSON (exit {code}): {text[-800:]}"
                )
                continue
            result = json.loads(out.read_text("utf-8"))
            result["runner"] = {"malloc_env": True, "machine": machine}
            verdict = "passes"
            try:
                check_session(result, jumps=JUMPS)
            except (AssertionError, KeyError) as exc:
                verdict = f"fails: {str(exc)[:400]}"
            entry: dict[str, Any] = {
                "seed": seed,
                "exit": code,
                "wall_s": round(wall, 1),
                "machine": machine,
                "verdict": verdict,
            }
            if "end" in result and "baseline" in result:
                baselines, peaks, limit = sums(result)
                base, end = result["baseline"], result["end"]
                entry.update(
                    baselines=baselines,
                    peaks=peaks,
                    limit=limit,
                    budget=result["budget_bytes"],
                    ui=[base["ui"]["current"], end["ui"]["peak"]],
                    worker=[base["worker"]["current"], end["worker"]["peak"]],
                    watchdog={
                        k: v
                        for k, v in result.get("watchdog", {}).items()
                        if k in ("ticks", "max_gap_ms", "p99_corrected_ms", "stall_count")
                    },
                    longest=result.get("watchdog", {}).get("stalls_longest", [])[:5],
                    gap_by_step=result.get("watchdog", {}).get("max_gap_by_step", {}),
                    plot=[
                        {
                            k: v
                            for k, v in step.items()
                            if k not in ("ui_footprint", "worker_footprint", "phases")
                        }
                        for step in result.get("plot", [])
                    ],
                    budget_peaks=result.get("budget", {}).get("peaks", {}),
                    steps_wall_s=result.get("steps_wall_s"),
                )
            sessions.append(entry)
            print(f"memory: session {seed}: {verdict[:60]}", flush=True)
    finally:
        drop_file(ctx, "col1e8_small")
    ctx.result.data["sessions"] = sessions
    ctx.result.data["plot_column"] = plot_column is not None


# ============================================================================== native
def part_native(ctx: Context, ui: Ui) -> None:
    """The platform's own plugin (cocoa on macOS), a visible window for under a minute: three
    first plots of ``/series_1e9``, a 2 s wheel storm and 3 s of hover with their frames, a
    theme switch, and whether the slow-frame rule (two line frames above 50 ms) fired."""
    from tests.ui import plotdriver
    from tests.ui.test_responsiveness import _plot_mouse, first_plot, hover_path

    res = ctx.result
    ps = PlotSession(ui, ctx.work)
    try:
        window = ps.window
        screen = window.screen()
        p, c, log = ps.driver, ps.controller, ps.log
        fid = ps.open(ctx.fixtures / SERIES_FILE)
        res.facts["screen"] = (
            f"{screen.name()} {screen.size().width()}×{screen.size().height()} pt, device pixel "
            f"ratio {window.devicePixelRatioF():g}; window {window.width()}×{window.height()} pt"
        )
        firsts = []
        for _ in range(3):
            ps.leave(fid)
            ps.clear_cache()
            clock = p.clock()
            try:
                log.clear()
                t0 = time.perf_counter_ns()
                ps.show_plot_tab(fid, SERIES_PATH)
                ps.wait(p.refined, int(SCAN_WAIT_S * 1000))
                ui.idle(100)
                fp = first_plot(log, clock, t0, c)
            finally:
                clock.close()
                clock.deleteLater()
            firsts.append(
                {
                    "coarse_painted_ms": fp.coarse_painted_ms,
                    "first_curve_ms": fp.first_curve_ms,
                    "result_ms": fp.result_ms,
                }
            )
        res.data["first_plots"] = firsts
        res.facts["plot area"] = (
            f"plot area {p.view.plot_size_px()[0]}×{p.view.plot_size_px()[1]} pt, pixel grid "
            f"{c.columns():,} bucket columns"
        )
        clock = p.clock()
        try:
            stride_before = c.stride
            view = p.view
            x_before = c.ranges[0]
            entries_before = len(p.panel.paint_trace.entries())
            t0 = time.perf_counter_ns()
            with plotdriver.plot_events():

                def notch(i: int) -> None:
                    plotdriver.send_wheel(view, p.centre(), 120 if (i // 20) % 2 == 0 else -120)

                run_ticks(ui, window, 10, 200, notch)
                ui.idle(300)
                t1 = time.perf_counter_ns()
                run_ticks(
                    ui, window, 10, 300, lambda i: _plot_mouse(view, "hover", hover_path(p, i))
                )
                ui.idle(100)
            t2 = time.perf_counter_ns()
            res.facts["wheel"] = (
                f"the wheel moved X from {x_before} to {c.ranges[0]}; the paint trace grew by "
                f"{len(p.panel.paint_trace.entries()) - entries_before} entries; the window "
                f"was {'' if window.isActiveWindow() else 'not '}active and "
                f"{'' if window.windowHandle().isExposed() else 'not '}exposed"
            )
            wheel = clock.frame_ms(t0, t1)
            hover = clock.frame_ms(t1, t2)
            themes = []
            for pref in ("dark", "light", "dark", "light"):
                ts = time.perf_counter_ns()
                ui.theme.set_preference(pref)
                ui.wait(functools.partial(_painted_after, clock, ts), what="theme frame")
                themes.append(ms_ns(clock.first_after(ts), ts))
            res.data["frames"] = {
                "wheel": [round(v, 2) for v in wheel],
                "hover": [round(v, 2) for v in hover],
                "theme_ms": [round(v, 2) for v in themes],
                "slow_frames": sum(1 for v in wheel + hover if v > SLOW_FRAME_MS),
                "stride_before": stride_before,
                "stride_after": c.stride,
            }
        finally:
            clock.close()
            clock.deleteLater()
        ps.leave(fid)
        ps.clear_cache()
    finally:
        ps.close()


# ============================================================================== child process
PART_FUNCS: Final[dict[str, Callable[[Context, Any], None]]] = {
    "generate": part_generate,
    "first_plot": part_first_plot,
    "zoom": part_zoom,
    "hist": part_hist,
    "density": part_density,
    "export": part_export,
    "costs": part_costs,
    "memory": part_memory,
    "scenarios": part_scenarios,
    "walk": part_walk,
    "native": part_native,
}


def child_main(args: argparse.Namespace) -> int:
    """Run one part in this process and write its ``PartData`` as JSON."""
    import traceback

    sys.path.insert(0, str(REPO_ROOT))  # the wave-4 harness lives in tests/
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    errors = ErrorLog()
    logging.getLogger("tinyh5").addHandler(errors)
    result = PartData(args.part)
    started = time.perf_counter()
    ctx = Context(
        fixtures=args.fixtures,
        runs=args.runs,
        work=args.work,
        result=result,
        repeats=args.repeats,
        sessions=args.sessions,
        dpr=args.dpr,
        table1e8=args.table1e8,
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
    parser.add_argument("--repeats", type=int, default=3, help="processes per P-scenario")
    parser.add_argument("--sessions", type=int, default=5, help="memory sessions")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--no-write", action="store_true", help="print the section only")
    parser.add_argument(
        "--native", action="store_true", help="also run the native-platform part (shows a window)"
    )
    parser.add_argument(
        "--table1e8",
        action="store_true",
        help="also generate the 10^8-row table (about 1 GB) for generate and density",
    )
    parser.add_argument("--only", help="comma-separated parts to run (default: all)")
    parser.add_argument("--work", type=Path, help="folder for generated files (default: temp)")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="remove measurement files and session folders left in --work, before and after",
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
    if args.runs < 1 or args.repeats < 1 or args.sessions < 1:
        parser.error("--runs, --repeats and --sessions must be at least 1")
    args.wide_2m = None  # machine_lines() of measure_m2 names the full-profile file
    return args


# ============================================================================== parent process
def clean_work(work: Path) -> None:
    """``--clean``: the measurement files and part folders a run may have left in ``work``."""
    if not work.is_dir():
        return
    for spec in FILES.values():
        for found in work.rglob(spec.filename):
            found.unlink(missing_ok=True)
    for part in PARTS:
        shutil.rmtree(work / part, ignore_errors=True)
    shutil.rmtree(work / "app", ignore_errors=True)


def run_part(part: str, args: argparse.Namespace, work: Path, results: Path) -> PartData:
    """One part in a fresh process (contract 8.9): ``malloc_env()``, strict timing, no re-exec,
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
        "--repeats", str(args.repeats),
        "--sessions", str(args.sessions),
        "--work", str(work / part),
    ]  # fmt: skip
    if args.table1e8:
        command.append("--table1e8")
    (work / part).mkdir(parents=True, exist_ok=True)
    print(f"part {part}: started (swap {swap_used_mb()}, load {load_text()})", flush=True)
    code, text, wall, machine = run_child(command, env, PART_TIMEOUT_S)
    if not out.exists():
        result = PartData(part, errors=[f"the part's process wrote no result (exit {code})", text])
    else:
        result = PartData.from_json(json.loads(out.read_text("utf-8")))
    result.machine = machine
    out.write_text(json.dumps(result.to_json()), encoding="utf-8")
    # a part's measurement files never outlive it (8.9, 13 L-4)
    for spec in FILES.values():
        (work / part / spec.filename).unlink(missing_ok=True)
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
    work = Path(tempfile.mkdtemp(prefix="tinyh5-m4-")) if temporary else args.work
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
  (`MallocLargeCache=0` on macOS), `TINYH5_STRICT_TIMING=1` and `TINYH5_NO_REEXEC=1`: the
  application's real services (`app.build_services`: the I/O thread, the spawned worker
  process, the stat probe and the plot service, whose disk cache lives in the part's work
  folder) and `MainWindow` resized to 1200 × 800, pyqtgraph made ready before the window is
  shown, at a 512 MiB budget (the plot scenarios' rig). Qt runs offscreen (device pixel ratio 1;
  the `costs` part runs a child per ratio with `QT_SCALE_FACTOR` on a 2600 × 1500 screen, rule
  0.18) except in the native part.
* "Painted" is the end of the first plot frame (the panel's `PaintTrace`, entries "plot") after
  the event; the first-plot timeline is `first_plot()` of the wave-4 harness: "coarse preview
  painted" is the first frame after `CoarseDone` and the spans' redraw, "first painted curve"
  the first frame after a line series first had a finite value. "Served" views are
  `PlotService.viewReady` answers with `served=True` (raw M4, the cache file's levels, or the
  worker's exact `M4_RANGE`) that the controller applied for the current range.
* Measurement files are generated by child processes into the part's work folder and deleted
  when the part ends (at most 1.7 GB at once); the operating system's page cache holds them
  warm after generation, so the reads are warm-disk reads. First plots empty the plot's cache
  folder before each run, so every run scans.
* Each timing row is the median of {runs} runs, the range in brackets (rows that pool several
  samples per run say so). Single-call timings collect and freeze the garbage collector around
  the measured calls (rule 0.44).
* Responsiveness: `EventLoopWatchdog` at 5 ms (stalls from 40 ms) around each first plot and
  zoom run; the P-scenarios are the pytest tests of `tests/ui/test_responsiveness.py`,
  {repeats} fresh processes each, with the strict limits (largest gap ≤ 100 ms,
  coordinated-omission-corrected p99\\* ≤ 50 ms).
* The swap in use and the 1-minute load are read before and after every part; a part is
  flagged **noisy** when swap moved by more than 100 MB or the load exceeded 4 (8.9)."""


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


def _first_plot_runs(results: dict[str, PartData]) -> dict[str, list[dict[str, Any]]]:
    part = results.get("first_plot")
    if part is None:
        return {}
    runs: dict[str, list[dict[str, Any]]] = part.data.get("first_plot", {})
    return runs


def _values(runs: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [float(r[key]) for r in runs if r.get(key) is not None]


def _costs_case(results: dict[str, PartData], dpr: int, name: str) -> list[list[float]]:
    part = results.get("costs")
    if part is None:
        return []
    cases: dict[str, list[list[float]]] = part.data.get(f"dpr{dpr}", {}).get("cases", {})
    return cases.get(name, [])


def _pooled(repeats: Sequence[Sequence[float]]) -> list[float]:
    return [v for rep in repeats for v in rep]


def _zoom_regimes(results: dict[str, PartData]) -> dict[str, list[dict[str, Any]]]:
    part = results.get("zoom")
    if part is None:
        return {}
    regimes: dict[str, list[dict[str, Any]]] = part.data.get("regimes", {})
    return regimes


def _served_values(runs: Sequence[dict[str, Any]]) -> list[float]:
    return [math.inf if v is None else float(v) for r in runs for v in r.get("served_ms", [])]


def _target_rows(results: dict[str, PartData]) -> list[str]:
    rows: list[str] = []

    def add(target: str, threshold: str, measured: str, ok: bool | str | None) -> None:
        rows.append(f"| {cell(target)} | {cell(threshold)} | {cell(measured)} | {_verdict(ok)} |")

    firsts = _first_plot_runs(results)
    for key in ("col1e9_zstd", "col1e8_contig", "series_1e9", "col1e8_gzip", "col1e8_small"):
        runs = firsts.get(key)
        if not runs:
            continue
        coarse = _values(runs, "coarse_painted_ms")
        name = SERIES_PATH if key == "series_1e9" else file_label(key)
        add(
            f"First plot: coarse preview painted, {name} "
            + ("(PROMPT 7)" if key in ("col1e9_zstd", "col1e8_contig", "series_1e9") else "(8.9)"),
            "≤ 1,000 ms every run",
            f"{_range_text(coarse)}; first painted curve "
            f"{_range_text(_values(runs, 'first_curve_ms'))}",
            bool(coarse) and len(coarse) == len(runs) and max(coarse) <= COARSE_LIMIT_MS,
        )
    regimes = _zoom_regimes(results)
    for name, runs in regimes.items():
        served = _served_values(runs)
        if not served:
            continue
        worst = max(served)
        add(
            f"Zoom or pan on a cached plot ({name}): event → served view painted (PROMPT 7)",
            "≤ 100 ms every view",
            f"{len(served)} views in {len(runs)} runs: {_med_max(served)}",
            worst <= SERVED_LIMIT_MS,
        )
    immediate = _pooled(
        [r.get("immediate_frame_ms", []) for runs in regimes.values() for r in runs]
    )
    if immediate:
        add(
            "Zoom: immediate redraw from memory painted (event → frame, one series)",
            "reported",
            _med_max(immediate),
            "reported",
        )
    costs = results.get("costs")
    serves = costs.data.get("dpr1", {}).get("serves", {}) if costs is not None else {}
    for columns in ("2,400", "7,680"):
        imm = serves.get(f"immediate {columns}")
        if imm:
            add(
                f"Immediate redraw from memory, 8 series × 7.2 × 10^8 rows, {columns} columns",
                "≤ 5 ms max",
                _med_max(imm),
                max(imm) <= IMMEDIATE_MAX_MS,
            )
        st = serves.get(f"settled {columns}")
        if st:
            add(
                f"Settled serve from memory, 8 series, `SERVE_MAX_RECORDS`, {columns} columns",
                "≤ 25 ms max",
                _med_max(st),
                max(st) <= SETTLED_MAX_MS,
            )
    for dpr in (1, 2):
        rows_spec: tuple[tuple[str, str, str, Callable[[list[float]], bool]], ...] = (
            (
                "zoom update (setData + frame), 8 walks",
                "setData + frame on a zoom update, 8 random walks",
                "≤ 30 ms max",
                lambda v: max(v) <= ZOOM_UPDATE_MAX_MS,
            ),
            (
                "line frame, 8 random walks",
                "Line frame, 8 random walks, device buckets",
                "≤ 25 ms max",
                lambda v: max(v) <= LINE_FRAME_MAX_MS,
            ),
            (
                "line frame, 8 dense noise",
                "Line frame, 8 dense noise series, device buckets",
                "≤ 50 ms max",
                lambda v: max(v) <= NOISE_FRAME_MAX_MS,
            ),
            (
                "crosshair move → painted, 8 × 4,604 points",
                "Crosshair move → painted, 8 × 4,604 points",
                "≤ 8 ms median, ≤ 16.7 ms max",
                lambda v: (
                    statistics.median(v) <= CROSSHAIR_MEDIAN_MS and max(v) <= CROSSHAIR_MAX_MS
                ),
            ),
            (
                "scatter frame (cache image rendered), 200,000 points",
                "Scatter frame, 200,000 points (cache image rendered)",
                "≤ 60 ms (reported)",
                lambda v: statistics.median(v) <= SCATTER_FRAME_MS,
            ),
            (
                "scatter hover → painted, 199,999 points",
                "Scatter hover move → painted, 199,999 points",
                "≤ 16.7 ms max",
                lambda v: max(v) <= SCATTER_HOVER_MAX_MS,
            ),
            (
                "density update 1024²",
                "Density update 1024² (setImage + frame)",
                "≤ 30 ms (median)",
                lambda v: statistics.median(v) <= DENSITY_UPDATE_MS,
            ),
            (
                "histogram update 2,400 bins",
                "Histogram render, 2,400 bins (update + frame)",
                "≤ 16 ms (median)",
                lambda v: statistics.median(v) <= HIST_RENDER_MS,
            ),
            (
                "theme switch + frame",
                "Theme switch, a line plot (switch + frame)",
                "≤ 30 ms (median)",
                lambda v: statistics.median(v) <= THEME_MS,
            ),
        )
        for case, label, threshold, check in rows_spec:
            values = _pooled(_costs_case(results, dpr, case))
            if values:
                add(f"{label}, DPR {dpr}", threshold, _med_max(values), check(values))
    export = results.get("export")
    synthetic = export.data.get("synthetic", {}) if export is not None else {}
    for key, label, threshold, limit in (
        ("svg_lines_ms", "SVG of 8 line series", "≤ 50 ms (median)", SVG_LINES_MS),
        (
            "svg_density_cap_ms",
            "SVG of a density plot, 131,072 bins (the cap)",
            "≤ 50 ms (median)",
            SVG_DENSITY_MS,
        ),
        (
            "png_render_ms",
            "PNG render 1200 × 800 at 2× (UI thread)",
            "≤ 30 ms (median)",
            PNG_RENDER_MS,
        ),
    ):
        vals = synthetic.get(key)
        if vals:
            add(label, threshold, _med_max(vals), statistics.median(vals) <= limit)
    idle, busy = synthetic.get("png_idle_gap_ms"), synthetic.get("png_busy_gap_ms")
    if idle and busy:
        add(
            "PNG encode and write off the UI thread: UI heartbeat largest gap",
            "≤ idle + 5 ms",
            f"idle {_range_text(idle)}, during the encode {_range_text(busy)}",
            max(busy) <= statistics.median(idle) + PNG_GAP_EXTRA_MS,
        )
    first = results.get("first_plot")
    if first is not None and first.data.get("cancel"):
        ms = first.data["cancel"]["ms"]
        add(
            f'Worker cancel → "stopped" on the UI thread ({file_label("col1e8_gzip")})',
            "≤ 200 ms every run (PROMPT 3)",
            _med_max(ms),
            max(ms) <= CANCEL_LIMIT_MS,
        )
    runs = firsts.get("col1e9_zstd", [])
    partial = _values(runs, "first_partial_after_submit_ms")
    if partial:
        add(
            f"First scan partial after the scan was submitted ({file_label('col1e9_zstd')})",
            "≤ 300 ms",
            _range_text(partial),
            max(partial) <= FIRST_PARTIAL_MS,
        )
    applied = [v for rs in firsts.values() for r in rs for v in r.get("partial_apply_ms", [])]
    if applied:
        add(
            "Partial applied on the UI thread (every worker partial of the first plots)",
            "≤ 5 ms median (max reported)",
            _med_max(applied),
            statistics.median(applied) <= PARTIAL_APPLY_MS,
        )
    dogs = [r["watchdog"] for rs in firsts.values() for r in rs if r.get("watchdog")]
    dogs += [r["watchdog"] for rs in regimes.values() for r in rs if r.get("watchdog")]
    if dogs:
        gaps = [d["max_gap_ms"] for d in dogs]
        p99 = [d["p99_corrected_ms"] for d in dogs]
        add(
            "UI heartbeat during worker scans and zooms (each first plot and zoom run)",
            "max gap ≤ 100 ms, p99\\* ≤ 50 ms",
            f"{len(dogs)} windows: max gap {min(gaps):.1f}-{max(gaps):.1f} ms, p99\\* "
            f"{min(p99):.1f}-{max(p99):.1f} ms",
            max(gaps) <= GAP_LIMIT_MS and max(p99) <= P99C_LIMIT_MS,
        )
    memory = results.get("memory")
    if memory is not None and memory.data.get("sessions"):
        sessions = [x for x in memory.data["sessions"] if "peaks" in x]
        if sessions:
            margins = [(x["peaks"] - x["baselines"]) / x["budget"] for x in sessions]
            refusals = sum(len(s["refusals"]) for x in sessions for s in x.get("plot", []))
            add(
                "Memory session with the plot steps: Σ peaks ≤ Σ baselines + 1.15 × 256 MiB, "
                "no refusal in the plot steps",
                "≤ 1.15 × budget above the baselines",
                f"{len(sessions)} sessions: {min(margins):.3f}-{max(margins):.3f} × budget; "
                f"{refusals} refusals in the plot steps",
                all(x["peaks"] <= x["limit"] for x in sessions)
                and refusals == 0
                and len(sessions) == len(memory.data["sessions"]),
            )
            gaps = [x["watchdog"].get("max_gap_ms", 0.0) for x in sessions]
            p99c = [x["watchdog"].get("p99_corrected_ms", 0.0) for x in sessions]
            slow_steps = sorted(
                {
                    step
                    for x in sessions
                    for step, gap in x.get("gap_by_step", {}).items()
                    if gap > GAP_LIMIT_MS
                }
            )
            passed = sum(x["verdict"] == "passes" for x in memory.data["sessions"])
            add(
                "Memory session responsiveness and the whole pass rule of 8.6 (strict)",
                "max gap ≤ 100 ms, p99\\* ≤ 50 ms; `check_session` passes",
                f"max gap {min(gaps):.1f}-{max(gaps):.1f} ms, p99\\* {min(p99c):.1f}-"
                f"{max(p99c):.1f} ms; {passed} of {len(memory.data['sessions'])} sessions pass"
                + (
                    f"; gaps above 100 ms in the steps {', '.join(slow_steps)}"
                    if slow_steps
                    else ""
                ),
                max(gaps) <= GAP_LIMIT_MS
                and max(p99c) <= P99C_LIMIT_MS
                and passed == len(memory.data["sessions"]),
            )
    scen = results.get("scenarios")
    cases = [c for r in (scen.data.get("runs", []) if scen else []) for c in r.get("cases", [])]
    if cases:
        failed = sorted({c["name"] for c in cases if c["outcome"] != "passed"})
        add(
            "Scenario tests P1-P6 with every strict assertion",
            "every test passes with `TINYH5_STRICT_TIMING=1`",
            f"{sum(c['outcome'] == 'passed' for c in cases)} of {len(cases)} pass"
            + (f"; failing: {', '.join(failed)}" if failed else ""),
            not failed,
        )
    windows = [w for r in (scen.data.get("runs", []) if scen else []) for w in r.get("windows", [])]
    if windows:
        bad = [
            w
            for w in windows
            if w["max_gap_ms"] > GAP_LIMIT_MS or w["p99_corrected_ms"] > P99C_LIMIT_MS
        ]
        worst_w = max(windows, key=lambda w: w["max_gap_ms"])
        add(
            "Responsiveness scenarios P1-P6 (strict)",
            "max gap ≤ 100 ms, p99\\* ≤ 50 ms per window",
            f"{len(windows) - len(bad)} of {len(windows)} windows pass; largest gap "
            f"{worst_w['max_gap_ms']:.1f} ms ({worst_w['scenario']})",
            not bad,
        )
    walk = results.get("walk")
    if walk is not None and walk.data.get("cases"):
        wcases = walk.data["cases"]
        wfailed = [c for c in wcases if c["outcome"] not in ("passed", "skipped")]
        add(
            "Robustness walk with every dataset's Plot tab, no internal error",
            "0 failures",
            f"{len(wcases) - len(wfailed)} of {len(wcases)} tests pass in "
            f"{walk.data['wall_s']:.0f} s",
            not wfailed,
        )
    return rows


def _section_files(results: dict[str, PartData]) -> list[str]:
    files: dict[str, dict[str, Any]] = {}
    for r in results.values():
        for name, info in r.data.get("files", {}).items():
            files.setdefault(name, info)
    if not files:
        return ["Not run."]
    lines = [
        "| File | Content | Size | Written in | Contract's probe |",
        "|---|---|---|---|---|",
    ]
    for name, info in files.items():
        spec = FILES[name]
        lines.append(
            f"| {file_label(name)} | {cell(spec.description)} | {info['bytes']:,} B | "
            f"{info['seconds']:.1f} s | {cell(spec.contract)} |"
        )
    out = [
        (
            "Written by a child process (`h5py`, `hdf5plugin`) into the part's work folder and "
            "deleted when the part ends; the `generate` part writes each one alone and deletes "
            "it at once (the times below are the first generation in the run)."
        ),
        "\n".join(lines),
    ]
    for r in results.values():
        out += [f"* {cell(v)}." for k, v in r.facts.items() if k.startswith("skipped ")]
    return out


def _section_first_plot(results: dict[str, PartData]) -> list[str]:
    firsts = _first_plot_runs(results)
    if not firsts:
        return ["Not run."]
    out = [
        (
            "View > Show Plot from the Data tab on the dataset (`/sparse`-style Plot of the "
            "grid's column is P1's), the plot's cache folder emptied before each run, the times "
            'from the action. "First rows" is the first `CoarsePart`, "box end" the '
            '`CoarseDone`, "complete" the scan\'s `ScanResult` (the overview complete); the '
            "first partial is timed from the `SCAN` submission."
        ),
    ]
    table = [
        (
            "| Dataset | Flow | Coarse preview painted | First painted curve | First rows "
            "| Box end (spans read of total) | First partial after submit | Partials | Complete "
            "| Cache file |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, runs in firsts.items():
        name = SERIES_PATH if key == "series_1e9" else file_label(key)
        done = [r["coarse_done"] for r in runs if r.get("coarse_done")]
        spans = f" ({done[0][1]:,} of {done[0][2]:,}; rows {done[0][3]:,})" if done else ""
        cache = [r["cache_bytes"] for r in runs if r.get("cache_bytes")]
        flows = sorted({str(r["flow"]) for r in runs})
        partials = _values(runs, "partials")
        table.append(
            f"| {name} | {', '.join(flows)} | {_range_text(_values(runs, 'coarse_painted_ms'))} "
            f"| {_range_text(_values(runs, 'first_curve_ms'))} "
            f"| {_range_text(_values(runs, 'first_rows_ms'))} "
            f"| {_range_text(_values(runs, 'box_end_ms'))}{spans} "
            f"| {_range_text(_values(runs, 'first_partial_after_submit_ms'))} "
            f"| {statistics.median(partials) if partials else 0:.0f} "
            f"| {_range_text(_values(runs, 'result_ms'))} "
            f"| {fmt_mb(cache[0]) if cache else 'none'} |"
        )
    out.append("\n".join(table))
    for key, runs in firsts.items():
        timeline = runs[len(runs) // 2].get("partial_timeline") or []
        if timeline:
            text = ", ".join(f"{ms:,.0f} ms: {rows:,}" for ms, rows in timeline)
            name = SERIES_PATH if key == "series_1e9" else file_label(key)
            out.append(
                f"* Partial timeline of {name} (a middle run; ms after the action: rows "
                f"done): {text}."
            )
    gaps = {
        key: [r["progress_gap_min_ms"] for r in runs if r.get("progress_gap_min_ms") is not None]
        for key, runs in firsts.items()
    }
    gap_text = "; ".join(f"{k} {min(v):.0f} ms" for k, v in gaps.items() if v)
    if gap_text:
        out.append(
            f"* Smallest gap between two progressive repaints during a scan (rule 38: ≥ 95 ms): "
            f"{gap_text}."
        )
    statuses = {key: runs[-1].get("status") for key, runs in firsts.items() if runs}
    out.append(
        "* Status lines when complete: "
        + "; ".join(f'{k}: "{v}"' for k, v in statuses.items())
        + "."
    )
    first = results.get("first_plot")
    if first is not None and first.data.get("cancel"):
        out.append(
            f"* Overview Cancel (the task's Cancel after the first worker partial) on "
            f"{file_label('col1e8_gzip')}: {_med_max(first.data['cancel']['ms'])} to the "
            '"stopped" notice.'
        )
    return out


def _section_zoom(results: dict[str, PartData]) -> list[str]:
    part = results.get("zoom")
    regimes = _zoom_regimes(results)
    if part is None or not regimes:
        return ["Not run." if part is None else "No zoom run completed (see Errors)."]
    cache = part.data.get("cache", {})
    out = [
        (
            f"{file_label('col1e9_zstd')} scanned once (its cache file "
            f"{fmt_mb(cache.get('bytes'))}, levels {cache.get('file_levels')} on disk, the UI "
            f"holding levels from {cache.get('ui_from')} up), then left and selected again "
            f"(flow `{part.data.get('reopened_flow')}`). Each run applies {ZOOM_VIEWS} views "
            f"{ZOOM_SPACING_MS} ms apart as a box zoom does (seeded random spans per regime), "
            f'{ZOOM_RUNS} runs per regime. "Served" is the event to the frame after a served '
            'view of its range or a later one; "immediate" the event to the next frame (the '
            "redraw from the levels in memory); `on_range` the controller's synchronous call; "
            '"view handling" the window\'s slots for an answer that was not exact (the settled '
            "serve); the worker's exact refinements are counted and timed from their event."
        ),
    ]
    rows = [
        (
            "| Regime (spans in rows) | Event → served view painted | Immediate frame | `on_range` "
            "| View handling (settled serve) | Answers (file / raw / worker / not served) | Worker "
            "exact painted | Last view settled |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, lo, hi in ZOOM_REGIMES:
        runs = regimes.get(name, [])
        if not runs:
            continue
        kinds = {k: sum(r["views"].get(k, 0) for r in runs) for k in runs[0]["views"]}
        settled = [r["settled_last_ms"] for r in runs if r.get("settled_last_ms") is not None]
        rows.append(
            f"| {name} ({lo:,.0f}-{hi:,.0f}) | {_med_max(_served_values(runs))} "
            f"| {_med_max(_pooled([r['immediate_frame_ms'] for r in runs]))} "
            f"| {_med_max(_pooled([r['on_range_ms'] for r in runs]))} "
            f"| {_med_max(_pooled([r['view_handling_ms'] for r in runs]))} "
            f"| {kinds.get('file levels', 0)} / {kinds.get('raw', 0)} / "
            f"{kinds.get('worker exact', 0)} / {kinds.get('not served', 0)} "
            f"| {_med_max(_pooled([r['worker_exact_ms'] for r in runs]))} "
            f"| {_range_text(settled)} |"
        )
    out.append("\n".join(rows))
    dogs = [r["watchdog"] for runs in regimes.values() for r in runs]
    out.append(
        f"* UI heartbeat during the zoom runs: largest gap "
        f"{max(d['max_gap_ms'] for d in dogs):.1f} ms, p99\\* "
        f"{max(d['p99_corrected_ms'] for d in dogs):.1f} ms ({len(dogs)} runs)."
    )
    if "scan" in part.facts:
        out.append(f"* {part.facts['scan']}.")
    return out


def _section_hist(results: dict[str, PartData]) -> list[str]:
    part = results.get("hist")
    if part is None or not part.data.get("hist"):
        return ["Not run."]
    out = [
        (
            "Plot > Chart Type > Histogram from the dataset's complete line plot (the range "
            "known from its scan: one worker pass): from the action to the first bars, to the "
            "scan's result and to its exact bars shown (the status counts the values); then the "
            "Bins box stepped through every `BIN_CHOICES` entry (capped at the plot's width in "
            "pixels): the re-binning call and its frame."
        ),
    ]
    table = [
        (
            "| Dataset | First bars | Scan result | Complete bars shown | Counts | Re-bin call "
            "| Re-bin frame | Requests while re-binning |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, info in part.data["hist"].items():
        runs = info["runs"]
        rebins = info["rebins"]
        table.append(
            f"| {label} | {_range_text(_values(runs, 'first_ms'))} | "
            f"{_range_text(_values(runs, 'result_ms'))} | "
            f"{_range_text(_values(runs, 'exact_ms'))} | {runs[-1].get('sum'):,} | "
            f"{_med_max([r[2] for r in rebins])} | {_med_max([r[3] for r in rebins])} "
            f"(largest {max(r[1] for r in rebins):,} bars) | {info['requests_during_rebin']} |"
        )
    out.append("\n".join(table))
    return out


def _section_density(results: dict[str, PartData]) -> list[str]:
    part = results.get("density")
    if part is None:
        return ["Not run."]
    out = [
        (
            "Density charts through the window (worker scans): from the action to the first grid "
            "drawn, to the scan's result (every row counted; the progressive grids before it are "
            "exact in their bins but partial) and to that grid shown; then box zooms of the "
            "density (each re-scans the visible ranges, 1.3 #5) to their complete grid."
        ),
    ]
    table = [
        (
            "| Plot | First grid | Scan result | Complete grid shown | Grid (x × y bins) | Rows "
            "in (dropped) | Zoom → complete grid |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for label, info in part.data.get("density", {}).items():
        runs = info["runs"]
        grid = runs[-1].get("grid")
        table.append(
            f"| {label} | {_range_text(_values(runs, 'first_ms'))} | "
            f"{_range_text(_values(runs, 'result_ms'))} | "
            f"{_range_text(_values(runs, 'exact_ms'))} | "
            f"{'—' if grid is None else f'{grid[0]} × {grid[1]}'} | "
            f"{runs[-1].get('n_in') or 0:,} ({runs[-1].get('n_dropped') or 0:,}) | "
            f"{_range_text(info.get('zoom_ms', []))} |"
        )
    out.append("\n".join(table))
    core = part.data.get("density_core_ms_per_1e6", {})
    if core:
        out.append(
            "* `Density2D.update` per 10^6 pairs in `DENSITY_SLICE` calls (core, this process): "
            + "; ".join(f"{k.replace('x', ' × ')} bins {_range_text(v)}" for k, v in core.items())
            + " (DC18's basis 14-16.5 ms)."
        )
    return out


def _section_export(results: dict[str, PartData]) -> list[str]:
    part = results.get("export")
    if part is None:
        return ["Not run."]
    syn = part.data.get("synthetic", {})
    out = []
    if syn:
        out.append(
            "A bare `PlotView` (1200 × 800, DPR 1) with 8 random-walk series and a right axis "
            "(`tests/ui/test_plot_export.py`'s view): "
            f"PNG render at 2× {_med_max(syn.get('png_render_ms', []))}; encode and write on "
            f"`tinyh5-export` {_med_max(syn.get('png_encode_write_ms', []))}, the UI heartbeat's "
            f"largest gap {_range_text(syn.get('png_busy_gap_ms', []))} against "
            f"{_range_text(syn.get('png_idle_gap_ms', []))} idle; SVG of the 8 lines "
            f"{_med_max(syn.get('svg_lines_ms', []))}; SVG of a 512 × 256 density grid "
            f"(131,072 bins, the cap) {_med_max(syn.get('svg_density_cap_ms', []))}, of the "
            "default 587 × 384 grid (merged 2 × 2) "
            f"{_med_max(syn.get('svg_density_merged_ms', []))}."
        )
    window = part.data.get("window", {})
    if window:
        lines = [
            (
                "| Window plot (big_table `/table`) | Kind | On the UI thread | Written (from the "
                "call) | File |"
            ),
            "|---|---|---|---|---|",
        ]
        for label, kinds in window.items():
            for kind in ("png", "svg", "csv"):
                k = kinds.get(kind)
                if not k:
                    continue
                grid = kinds.get("grid")
                shown = f"{label} ({grid[0]} × {grid[1]} bins)" if grid else label
                lines.append(
                    f"| {shown} "
                    f"| {kind.upper()} | {_med_max(k['ui_ms'])} | {_med_max(k['written_ms'])} | "
                    f"{k['bytes']:,} B |"
                )
        out.append("`PlotPanel.export_to` in the window (as the export dialog's choice does):")
        out.append("\n".join(lines))
    return out or ["Not run."]


def _section_costs(results: dict[str, PartData]) -> list[str]:
    part = results.get("costs")
    if part is None:
        return ["Not run."]
    names: list[str] = []
    for dpr in (1, 2):
        for name in part.data.get(f"dpr{dpr}", {}).get("cases", {}):
            if name not in names:
                names.append(name)
    if not names:
        return ["No case ran (see Errors)."]
    lines = [
        (
            "| Case (1200 × 800 unless named) | DPR 1: median, max | DPR 2: median, max | Frames "
            "above 50 ms |"
        ),
        "|---|---|---|---|",
    ]
    for name in names:
        one = _pooled(_costs_case(results, 1, name))
        two = _pooled(_costs_case(results, 2, name))
        slow = sum(1 for v in one + two if v > SLOW_FRAME_MS)
        lines.append(
            f"| {name} | {_med_max(one) if one else '—'} | {_med_max(two) if two else '—'} | "
            f"{slow} of {len(one) + len(two)} |"
        )
    out = [
        (
            "Each case on a fresh `PlotView` with axes (`tests/ui/test_plot_view.py`'s methods: "
            "M4 points on the view's own pixel grid, frames from its `PaintTrace`), 3 repeats of "
            "7 frames (21 moves for crosshair and hover), at device pixel ratio 1 and, in a child "
            'with `QT_SCALE_FACTOR=2`, 2. "Frames above 50 ms" counts the samples above the '
            "slow-frame threshold (`LINE_FRAME_SLOW_MS`, open question 11.3 #7; two consecutive "
            "line frames above it switch a plot to logical-pixel buckets)."
        ),
        "\n".join(lines),
    ]
    serves = part.data.get("dpr1", {}).get("serves", {})
    if serves:
        out.append(
            "* The controller's serves from memory (8 series of 7.2 × 10^8 rows, synthetic flow A, "
            "`tests/ui/test_plot_controller.py`'s method): "
            + "; ".join(f"{k} columns {_med_max(v)}" for k, v in serves.items())
            + "."
        )
    for dpr in (1, 2):
        entry = part.data.get(f"dpr{dpr}", {})
        if entry:
            out.append(
                f"* DPR {dpr} child: device pixel ratio {entry.get('dpr')}, peak RSS "
                f"{fmt_mb(entry.get('rss_peak'))}, {entry.get('wall_s')} s."
            )
    return out


def _section_memory(results: dict[str, PartData]) -> list[str]:
    memory = results.get("memory")
    if memory is None or not memory.data.get("sessions"):
        return ["Not run."]
    lines = [
        (
            "| Seed | Σ baselines (UI + worker) | Σ peaks (UI + worker) | Limit | (peaks − "
            "baselines) / budget | Largest gap / p99\\* | Verdict |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for x in memory.data["sessions"]:
        if "peaks" not in x:
            lines.append(f"| {x['seed']} | — | — | — | — | — | {cell(x['verdict'])} |")
            continue
        w = x.get("watchdog", {})
        lines.append(
            f"| {x['seed']} | {x['ui'][0] / 1e6:.1f} + {x['worker'][0] / 1e6:.1f} = "
            f"{x['baselines'] / 1e6:.1f} MB | {x['ui'][1] / 1e6:.1f} + {x['worker'][1] / 1e6:.1f} "
            f"= {x['peaks'] / 1e6:.1f} MB | {x['limit'] / 1e6:.1f} MB | "
            f"{(x['peaks'] - x['baselines']) / x['budget']:.3f} | {w.get('max_gap_ms')} / "
            f"{w.get('p99_corrected_ms')} ms | {cell(x['verdict'][:120])} |"
        )
    out = [
        (
            "`tests.system.session_main` in a fresh process at 256 MiB (the M3 steps, then the "
            "four plot steps of 8.6"
            + (
                ', then "plot a column scanned in the worker" on '
                f"{file_label('col1e8_small')} through `--plot-column`"
                if memory.data.get("plot_column")
                else ""
            )
            + "); peaks are the operating system's lifetime peak footprints of the UI process "
            "and the worker; the pass rule is Σ peaks ≤ Σ baselines + 1.15 × budget."
        ),
        "\n".join(lines),
    ]
    stalls = []
    for x in memory.data["sessions"]:
        for stall in x.get("longest", [])[:2]:
            if len(stall) >= 3:
                traces = ", ".join(str(t) for t in stall[2][:4])
                stalls.append(f'seed {x["seed"]}: {stall[0]} ms in "{stall[1]}" ({traces})')
    if stalls:
        out.append(
            "* Longest stalls (the step, the overlapping traces): " + "; ".join(stalls) + "."
        )
    sessions = [x for x in memory.data["sessions"] if "plot" in x]
    if sessions:
        steps: dict[str, list[dict[str, Any]]] = {}
        for x in sessions:
            for step in x["plot"]:
                steps.setdefault(step["step"], []).append(step)
        rows = [
            (
                "| Plot step | Flow | Wall | Worker used max / end | Files open (max) | "
                "`plot_buffers` max | Refusals |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for name, recs in steps.items():
            flows = sorted({str(r.get("flow")) for r in recs if r.get("flow")})
            rows.append(
                f"| {name} | {', '.join(flows) or '—'} | "
                f"{_range_text([r['wall_s'] * 1e3 for r in recs])} | "
                f"{max(r['worker_used_max'] for r in recs):,} / "
                f"{max(r['worker_used_end'] for r in recs):,} B | "
                f"{max(r['files_open_max'] for r in recs)} | "
                f"{max(r['plot_buffers_max'] for r in recs):,} B | "
                f"{sum(len(r['refusals']) for r in recs)} |"
            )
        out.append("\n".join(rows))
    return out


def _section_scenarios(results: dict[str, PartData]) -> list[str]:
    scen = results.get("scenarios")
    if scen is None:
        return ["Not run."]
    runs = scen.data.get("runs", [])
    lines = [
        "| Window | Runs | Largest gap (each run) | p99\\* (each run) | Notes (last run) |",
        "|---|---|---|---|---|",
    ]
    by_name: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        for w in run.get("windows", []):
            by_name.setdefault(w["scenario"], []).append(w)
    for name, ws in by_name.items():
        notes = ws[-1].get("notes", {})
        brief = "; ".join(f"{k}: {v}" for k, v in list(notes.items())[:6])
        lines.append(
            f"| {cell(name)} | {len(ws)} | "
            + ", ".join(f"{w['max_gap_ms']:.1f}" for w in ws)
            + " ms | "
            + ", ".join(f"{w['p99_corrected_ms']:.1f}" for w in ws)
            + f" ms | {cell(brief[:600])} |"
        )
    tests: dict[str, list[str]] = {}
    for run in runs:
        outcome = "passed" if run["exit"] == 0 else f"exit {run['exit']}"
        tests.setdefault(run["test"], []).append(f"{outcome} ({run['wall_s']:.0f} s)")
    return [
        (
            "Each P-test of `tests/ui/test_responsiveness.py` in fresh pytest processes with "
            "`TINYH5_STRICT_TIMING=1`; every measuring window's report line."
        ),
        "\n".join(lines),
        "* Processes: " + "; ".join(f"`{t}` " + ", ".join(v) for t, v in tests.items()) + ".",
    ]


def _section_walk(results: dict[str, PartData]) -> list[str]:
    walk = results.get("walk")
    if walk is None or not walk.data.get("cases"):
        return ["Not run."]
    cases = walk.data["cases"]
    failed = [c for c in cases if c["outcome"] not in ("passed", "skipped")]
    out = [
        (
            f"`tests/ui/test_robustness_gui.py` once ({walk.data['wall_s']:.0f} s): "
            f"{len(cases) - len(failed)} of {len(cases)} tests pass."
        )
    ]
    out += [f"* `{c['name']}`: {cell(c['message'][:300])}" for c in failed]
    return out


def _section_native(results: dict[str, PartData]) -> list[str]:
    part = results.get("native")
    if part is None or not part.data.get("first_plots"):
        return [
            (
                "Not measured in this run (`--native` not given); the offscreen numbers above "
                "stand in for every platform."
            )
        ]
    firsts = part.data["first_plots"]
    frames = part.data.get("frames", {})
    out = [
        (
            f"Qt platform `{part.facts.get('qt platform', '?')}`, {part.facts.get('screen', '?')}; "
            f"{part.facts.get('plot area', '')}."
        ),
        (
            f"* First plot of `{SERIES_PATH}` (3 runs, the cache emptied): coarse preview painted "
            f"{_range_text(_values(firsts, 'coarse_painted_ms'))}, first painted curve "
            f"{_range_text(_values(firsts, 'first_curve_ms'))}, complete "
            f"{_range_text(_values(firsts, 'result_ms'))}."
        ),
    ]
    if frames:
        out.append(
            f"* Frames during 200 wheel notches 10 ms apart: {_med_max(frames['wheel'])}; during "
            f"3 s of hover at 100 Hz: {_med_max(frames['hover'])}; theme switch to the next "
            f"frame: {_med_max(frames['theme_ms'])}. Frames above 50 ms: "
            f"{frames['slow_frames']}; the bucket stride was {frames['stride_before']} before and "
            f"{frames['stride_after']} after (the slow-frame rule "
            f"{'fired' if frames['stride_after'] != frames['stride_before'] else 'did not fire'})."
        )
    return out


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
        "# TinyH5 performance (Milestone 4: plotting)",
        (
            f"Generated by `scripts/measure_m4.py` on {machine.date} in "
            f"{machine.seconds / 60:.0f} min; regenerate with `MallocLargeCache=0 uv run python "
            "scripts/measure_m4.py --native` (`--native` shows a window for under a minute). The "
            "script rewrites only this generated part, between its two marker comments; the "
            "Milestone 1-3 sections above and the hand-written *Milestone 4 notes* after the end "
            "marker are kept. Every number in this generated part was measured by that script."
        ),
        "## Milestone 4 machine",
        "\n".join(
            [
                ln.replace("PySide6-Essentials", f"Qt {qt}, PySide6-Essentials")
                for ln in machine.lines
            ]
            + (
                [f"* Swap: {swaps.pop()}, before the run and after every part."]
                if len(swaps) == 1
                else [f"* Swap {moment}: {reading}." for moment, reading in machine.swap]
            )
        ),
        "## Milestone 4 method",
        METHOD.format(runs=args.runs, repeats=args.repeats),
        "## Milestone 4 targets",
        "| Target (contract 8.4/8.5, PROMPT 7) | Threshold (strict, local) | Measured | Result |\n"
        "|---|---|---|---|\n" + "\n".join(_target_rows(results)),
        "## Measurement files",
        *_section_files(results),
        "## First plot",
        *_section_first_plot(results),
        "## Zoom and pan on a cached plot",
        *_section_zoom(results),
        "## Histograms",
        *_section_hist(results),
        "## Density",
        *_section_density(results),
        "## Export",
        *_section_export(results),
        "## Frame costs",
        *_section_costs(results),
        "## Memory session with the plot steps",
        *_section_memory(results),
        "## Responsiveness scenarios P1-P6",
        *_section_scenarios(results),
        "## Robustness walk with plots",
        *_section_walk(results),
        "## Native platform (Milestone 4)",
        *_section_native(results),
        "## Milestone 4 parts",
        (
            "Each part's process (wall time, its own peak RSS; the generator, pytest and session "
            "children and the `costs` children are separate processes), and the machine around it."
        ),
        *_section_parts(results),
    ]
    errors = [(part, e) for part, r in results.items() for e in r.errors]
    if errors:
        out.append("## Errors in this run")
        out.append("\n".join(f"* `{part}`: {cell(e[-600:])}" for part, e in errors))
    else:
        out.append("No part logged an ERROR record from a `tinyh5` logger.")
    return "\n\n".join(x for x in out if x) + "\n"


def _point_m1_rows(text: str) -> str:
    """Milestone 1's "Targets that belong to later milestones" table: the two plot rows name
    this section instead of "not measured" (contract 8.9)."""
    out = []
    for line in text.split("\n"):
        cells = line.split(" | ")
        if any(line.startswith(prefix) for prefix in M1_PLOT_ROWS) and len(cells) >= 3:
            cells[-1] = (
                "measured in the window by `measure_m4.py`: see *TinyH5 performance "
                "(Milestone 4: plotting)* below |"
            )
            out.append(" | ".join(cells))
        else:
            out.append(line)
    return "\n".join(out)


def write_section(doc: Path, section: str) -> None:
    """Replace the generated Milestone 4 section of ``doc`` (between this script's markers),
    keeping everything else; without the markers the block goes after Milestone 3's end marker
    and Milestone 3's notes (before the next level-1 heading or marker after them). The two
    plot rows of Milestone 1's table are pointed here."""
    text = doc.read_text("utf-8") if doc.exists() else ""
    block = f"{BEGIN_MARK}\n\n{section.strip()}\n\n{END_MARK}"
    if BEGIN_MARK in text and END_MARK in text:
        head, rest = text.split(BEGIN_MARK, 1)
        _old, tail = rest.split(END_MARK, 1)
        text = head + block + tail
    else:
        at = len(text)
        if M3_END_MARK in text:
            start = text.index(M3_END_MARK) + len(M3_END_MARK)
            notes = text.find(M3_NOTES_HEADING, start)
            scan = notes + len(M3_NOTES_HEADING) if notes >= 0 else start
            for marker in ("\n# ", "\n<!-- "):
                found = text.find(marker, scan)
                if found >= 0:
                    at = min(at, found + 1)
        head, tail = text[:at].rstrip("\n"), text[at:]
        text = head + "\n\n" + block + "\n" + ("\n" + tail if tail else "")
    text = _point_m1_rows(text)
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

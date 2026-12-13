"""Wave-2 gate cross tests (contract 13 L-3, section 9, 8.2's "the real ``PlotService`` in thread
mode at the wave-2 gate"): ``PlotController`` against the real ``PlotService`` with a
thread-mode ``IoService`` (a disk cache under ``tmp_path``) and the real worker process at
512 MiB, then ``PlotView`` and the export functions driven by that controller.

* **big_table** ``/table``: ``value`` and ``id`` scanned on the I/O thread (flow C), every level
  equal to the oracle; a histogram of the current series, a density against the row index
  (``x=None``) and one against ``id``, each equal to ``np.histogram``/``np.histogram2d``.
  ``value`` through a worker scan (``io_scan_max_bytes=0``, flow D) commits a cache file,
  and the reopen is flow A from that file with the same levels.
* **/series_1e9**: the coarse preview (``CoarseDone``), progressive worker partials and level 3
  equal to the closed form of its written chunks; a narrow zoom answered by the I/O thread's
  raw M4, a wider one served from the cache file's level 2 and then refined by the worker's
  exact ``M4_RANGE``; a density against the row index (its fill runs counted by arithmetic).
* **A gzip column of 128 MiB** (16 chunks of 8 MiB): the overview task's Cancel leaves the plot
  approximate and Build Overview Again completes it; a worker killed mid-scan gives the crash
  notice and Retry completes it.
* **The view and export with a real controller**: the curves equal ``drawn``, a wheel zoom goes
  through the controller and back, the PNG, SVG and CSV of the plot; the strict 8.5 rows on
  these parts (line frame, zoom update, crosshair, scatter hover, SVG, PNG), reported, and
  asserted at ``ui_limit`` (the CI factor without ``TINYH5_STRICT_TIMING``).

The wiring of the view to the controller here is the minimum of the panel's (4.4.11), which
wave 3a builds.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QPointF
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles
from tests.timing import ui_limit
from tests.ui import plotdriver
from tests.ui.conftest import kill_now
from tests.ui.test_plot_controller import check_levels, record, spec
from tinyh5.core import decimate as dec
from tinyh5.core.budget import (
    DECODED_STRINGS,
    PLOT_BUFFERS,
    READ_SCRATCH,
    WORKER,
    MemoryBudget,
)
from tinyh5.core.decimate import PixelGrid, Selector
from tinyh5.core.util import MiB
from tinyh5.services.io_context import IoContext
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import (
    CoarseDone,
    ColumnRef,
    ExportDone,
    PlotFailed,
    PlotOpened,
    PlotUpdate,
    ScanResult,
    ViewResult,
)
from tinyh5.services.settings import Settings
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.plot.controller import (
    NOTICE_STOPPED,
    NOTICE_WORKER_CRASHED,
    PlotController,
    PlotSpec,
)
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = pytest.mark.gui

WAIT_MS = 60_000
GRID = PixelGrid(58.0, 1141.0)
GRID_DPR2 = PixelGrid(116.0, 2282.0)
REPEATS = 7  # rule 44: at least 5
LIGHT_THEME = PlotTheme.from_tokens(LIGHT, dark=False)

#: The gzip column of the cancel and kill tests (as test_worker_client's): float64 in 8 MiB
#: chunks, 16 of them (128 MiB decoded: a worker scan), a saw that compresses well.
GZIP_CHUNK = 1 << 20
GZIP_CHUNKS = 16
GZIP_N = GZIP_CHUNK * GZIP_CHUNKS


# ================================================================================ the rig
@dataclass
class Real:
    qtbot: QtBot
    services: Any  # AppServices (plot comes with wave 3a)
    plots: PlotService
    c: PlotController
    budget: MemoryBudget
    holder: QObject
    cache_root: Path
    updates: list[PlotUpdate] = field(default_factory=list)
    opens: list[PlotOpened] = field(default_factory=list)
    views: list[ViewResult] = field(default_factory=list)
    failures: list[PlotFailed] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ev = record(self.c)
        self.plots.updated.connect(self.updates.append)
        self.plots.opened.connect(self.opens.append)
        self.plots.viewReady.connect(self.views.append)
        self.plots.failed.connect(self.failures.append)

    def wait(self, cond: Callable[[], bool], timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(cond, timeout=timeout)

    def open_file(self, path: Path | str) -> int:
        browse = self.services.browse
        file_id: int = browse.open_file(str(path))
        self.wait(lambda: browse.file_info(file_id) is not None)
        return file_id

    def phase(self) -> str:
        return str(self.c.phase)

    def wait_ready(self) -> None:
        self.wait(lambda: self.phase() in ("ready", "empty", "error"))
        assert self.phase() == "ready", (self.phase(), self.c.error, self.failures)

    def opened(self) -> PlotOpened:
        assert self.opens, self.failures
        return self.opens[-1]

    def results(self) -> list[ScanResult]:
        return [u.result for u in self.updates if u.result is not None]

    def wait_complete(self) -> ScanResult:
        """The last scan's result, once every scan of the view ended (phase "complete")."""
        self.wait(lambda: bool(self.updates) and self.updates[-1].phase == "complete")
        results = self.results()
        assert results
        return results[-1]

    def worker_pid(self) -> int:
        worker = self.services.worker
        self.wait(lambda: bool(worker.available) and worker.pid is not None)
        pid: int = worker.pid
        return pid


@pytest.fixture
def make_real(
    qtbot: QtBot, tmp_path: Path, settings: Settings, app_runtime: None
) -> Iterator[Callable[..., Real]]:
    from tinyh5.app import build_services
    from tinyh5.services.paths import AppPaths

    made: list[Real] = []

    def make(**kw: Any) -> Real:
        budget = MemoryBudget(512 * MiB)
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context(b: MemoryBudget, stat: Any) -> IoContext:
            ctx = IoContext(b, stat_probe=stat, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0  # decisions must not depend on this Mac's free disk
            return ctx

        paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")
        services = build_services(
            budget, paths, start_worker=True, check_payloads=True, io_context=context
        )
        kw.setdefault("partial_ms", 0.0)
        kw.setdefault("min_cache_s", 0.0)
        plots = PlotService(
            services.io, services.worker, services.browse, services.tasks, budget, settings, **kw
        )
        holder = QObject()
        c = PlotController(plots, services.browse, budget, settings, parent=holder)
        c.set_plot_size(1200, 800)
        c.set_grid(GRID)
        real = Real(qtbot, services, plots, c, budget, holder, root)
        made.append(real)
        return real

    yield make
    for real in made:
        real.c.close()
        assert real.budget.used(PLOT_BUFFERS) == 0, real.budget.snapshot()
        real.plots.shutdown()
        assert real.services.shutdown(5.0), "the I/O thread did not stop within 5 s"
        # the Slicer's NodeInfo cache (decoded_strings) goes with the files
        assert real.budget.used(DECODED_STRINGS) == 0, real.budget.snapshot()
        assert real.budget.used(READ_SCRATCH) == 0, real.budget.snapshot()
        assert len(real.services.tasks) == 0
        real.plots.deleteLater()
        real.holder.deleteLater()


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture(scope="module")
def gzip_column(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("gate2") / "gzip_8m.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "/col", shape=(GZIP_N,), dtype="f8", chunks=(GZIP_CHUNK,),
            compression="gzip", compression_opts=1, shuffle=True,
        )  # fmt: skip
        for k in range(GZIP_CHUNKS):
            rows = np.arange(k * GZIP_CHUNK, (k + 1) * GZIP_CHUNK, dtype=np.int64)
            ds[k * GZIP_CHUNK : (k + 1) * GZIP_CHUNK] = (rows % 65_536).astype(np.float64)
    return path


def table_fields(path: Path, *names: str) -> dict[str, NDArray[Any]]:
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        data = f["/table"].fields(list(names))[:]
    return {name: np.ascontiguousarray(data[name]) for name in names}


VALUE = ColumnRef("/table", ("value",))
IDENT = ColumnRef("/table", ("id",))
SERIES = ColumnRef("/series_1e9")


# ================================================================================ big_table
def test_big_table_on_the_io_thread_then_histogram_and_densities(
    make_real: Callable[..., Real], big_table: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="tinyh5.ui.plot.controller")
    r = make_real()
    fid = r.open_file(big_table)
    r.c.open(fid, "/table", spec(VALUE, IDENT))
    r.wait_ready()
    assert r.opened().flow == "io_scan"
    result = r.wait_complete()
    assert result.cache_path is None  # flow C writes no cache file
    assert not r.c.approximate
    data = table_fields(big_table, "value", "id")
    n = data["value"].shape[0]
    check_levels(r.c, 0, data["value"])
    check_levels(r.c, 1, data["id"])
    assert r.c.status_text() == f"{n:,} rows"
    # a histogram of the current series (value): every finite value in a bar
    r.updates.clear()
    r.c.set_chart("histogram")
    r.wait(lambda: any(u.result is not None and u.result.hist is not None for u in r.updates))
    hist = r.c.histogram()
    assert hist is not None
    edges, counts = hist
    assert int(counts.sum()) == n
    want, _ = np.histogram(data["value"], bins=edges)
    assert np.array_equal(counts, want)
    # a density against the row index (x=None): one Y column scanned, rows as X
    r.updates.clear()
    r.c.set_chart("density")
    r.wait(lambda: any(u.result is not None and u.result.density is not None for u in r.updates))
    snap = r.c.density()
    assert snap is not None
    assert snap.x_range == (0.0, float(n - 1))
    assert snap.exact
    assert int(snap.counts.sum()) == snap.n_in == n
    rows = np.arange(n, dtype=np.float64)
    ny, nx = snap.counts.shape
    want2, _, _ = np.histogram2d(
        rows, data["value"], bins=(nx, ny), range=(snap.x_range, snap.y_range)
    )
    assert np.array_equal(snap.counts, want2.T.astype(np.uint32))
    # back to Line (a chart change bumps and opens again): levels equal to the oracle, no
    # histogram or density partial taken for a line scan's deltas
    r.updates.clear()
    r.c.set_chart("line")
    r.wait_ready()
    r.wait_complete()
    check_levels(r.c, 0, data["value"])
    check_levels(r.c, 1, data["id"])
    # value against id as X (plain numbers: aggregation units are plot coordinates)
    r.updates.clear()
    r.c.set_spec(PlotSpec((VALUE,), IDENT, "density", False, Selector.VALUE))
    r.wait(lambda: any(u.result is not None and u.result.density is not None for u in r.updates))
    r.wait(lambda: r.c.density() is not None and r.c.density().exact)  # type: ignore[union-attr]
    snap = r.c.density()
    assert snap is not None
    ny, nx = snap.counts.shape
    want3, _, _ = np.histogram2d(
        data["id"].astype(np.float64), data["value"], bins=(nx, ny),
        range=(snap.x_range, snap.y_range),
    )  # fmt: skip
    assert np.array_equal(snap.counts, want3.T.astype(np.uint32))
    assert r.failures == []
    # a density's scan ran beside the line scan of the same dataset: its partials never
    # reset the line buffers (no delta was skipped)
    assert not [rec for rec in caplog.records if "delta from record" in rec.getMessage()]


def test_a_worker_scan_commits_a_cache_file_and_the_reopen_is_flow_a(
    make_real: Callable[..., Real], big_table: Path
) -> None:
    r = make_real(io_scan_max_bytes=0)
    fid = r.open_file(big_table)
    r.c.open(fid, "/table", spec(VALUE))
    r.wait_ready()
    opened = r.opened()
    assert opened.flow == "worker_scan"
    info = opened.ys[0]
    assert info.file_levels
    assert info.cache_final is not None
    result = r.wait_complete()
    assert any(isinstance(u.coarse, CoarseDone) for u in r.updates)
    assert any(u.partial is not None and u.partial.pid == r.worker_pid() for u in r.updates)
    assert result.cache_path == info.cache_final
    assert Path(result.cache_path).is_file()
    assert result.cache_path.startswith(str(r.cache_root))
    assert [p.name for p in r.cache_root.iterdir() if "tmp" in p.name] == []
    values = table_fields(big_table, "value")["value"]
    check_levels(r.c, 0, values)
    # the reopen: flow A from the file, no scan
    r.c.close()
    r.updates.clear()
    r.c.open(fid, "/table", spec(VALUE))
    r.wait_ready()
    cached = r.opened()
    assert cached.flow == "cached"
    assert cached.ys[0].cache_path == info.cache_final
    check_levels(r.c, 0, values)
    assert all(u.partial is None and u.result is None for u in r.updates)
    assert r.failures == []


# ================================================================================ /series_1e9
def test_series_1e9_preview_levels_zoom_and_density(
    make_real: Callable[..., Real], huge_sparse: Path, fixtures: FixtureStore
) -> None:
    record_ = fixtures.info("huge_sparse")["series_1e9"]
    written = [int(k) for k in record_["written_chunks"]]
    chunk_rows = int(record_["chunks"][0])
    n = int(record_["shape"][0])
    r = make_real()
    fid = r.open_file(huge_sparse)
    r.c.set_grid(GRID_DPR2)
    r.c.open(fid, "/series_1e9", spec(SERIES))
    r.wait(lambda: r.phase() in ("coarse", "scanning", "ready"))
    opened = r.opened()
    assert opened.flow == "worker_scan"
    assert opened.ys[0].file_levels == (2, 3, 4)
    result = r.wait_complete()
    r.wait_ready()
    phases = r.ev.phases
    assert phases[0] == "opening"
    assert "coarse" in phases
    done = [u.coarse for u in r.updates if isinstance(u.coarse, CoarseDone)]
    assert done
    assert done[-1].complete
    assert done[-1].spans_read == done[-1].spans_total
    assert done[-1].rows_read == 8_047_104  # the written rows; fill runs are never read
    partials = [u.partial for u in r.updates if u.partial is not None]
    assert len(partials) >= 2  # progressive levels (partial_ms=0: one per step)
    assert all(p.pid == r.worker_pid() for p in partials)
    assert result.stats[0].n_finite == 8_047_104
    assert (result.stats[0].min, result.stats[0].max) == (-1e6, 1e6)
    assert result.cache_path is not None
    assert Path(result.cache_path).is_file()
    assert not r.c.approximate
    assert r.c.held_levels(0)[0] == 3
    level3 = r.c.level(0, 3)
    assert level3 is not None
    assert level3.count == dec.level_count(n, 3)
    bucket = dec.level_bucket(3)
    with h5py.File(huge_sparse, "r") as f, guard.allow_direct_reads():
        ds = f["/series_1e9"]
        for chunk in written:
            r0, r1 = chunk * chunk_rows, min((chunk + 1) * chunk_rows, n)
            values = ds[r0:r1]
            edges = [*range(r0, r1, bucket), r1]
            want = oracles.brute_m4(values, r0, edges)
            got = level3.records(r0 // bucket, -(-r1 // bucket))
            assert oracles.compare_records(got, want, bitwise_first_last=False) == []
    # a narrow zoom: the I/O thread's raw M4 (24 MiB at most over the range)
    r.views.clear()
    r.c.on_range((0.0, 3_000_000.0), (-2e6, 2e6))
    r.wait(lambda: r.c.drawn_exact(0))
    assert r.c.status_text() == "Rows 0–3,000,000 of 1,000,000,000 · every value drawn"
    drawn = r.c.drawn(0)
    assert drawn is not None
    assert (float(np.nanmin(drawn.y)), float(np.nanmax(drawn.y))) == (-1e6, 1e6)
    assert any(v.exact and v.level == 0 for v in r.views)
    # wider: 10 written chunks (40 MiB > 24 MiB raw on the I/O thread), finer than level 3 at
    # 2,282 device columns: served from the cache file's level 2, then the worker's exact M4
    r.views.clear()
    x1 = float(957 * chunk_rows)
    r.c.on_range((0.0, x1), (-2e6, 2e6))
    r.wait(lambda: any(v.exact and v.x1 == x1 for v in r.views))
    r.wait(lambda: r.c.drawn_exact(0))
    served = [v for v in r.views if v.x1 == x1]
    file_served = [v for v in served if v.served and not v.exact]
    assert file_served, [(v.served, v.exact, v.level) for v in served]
    assert file_served[0].level == 2
    exact = next(v for v in served if v.exact)
    assert exact.level == 0
    assert served.index(file_served[0]) < served.index(exact)
    assert exact.decode_bytes == 10 * chunk_rows * 8
    # a density against the row index: the written chunks binned, the fill runs (NaN) dropped
    # by arithmetic
    r.updates.clear()
    r.c.set_chart("density")
    r.wait(lambda: any(u.result is not None and u.result.density is not None for u in r.updates))
    r.wait(lambda: r.c.density() is not None and r.c.density().exact)  # type: ignore[union-attr]
    snap = r.c.density()
    assert snap is not None
    assert snap.x_range == (0.0, float(n - 1))  # set_chart asks for the whole column
    assert snap.n_in + snap.n_dropped + snap.n_nonpositive == n
    assert snap.n_in == int(snap.counts.sum()) == 8_047_104
    assert r.failures == []


# ================================================================================ cancel, kill
def test_the_overview_cancel_leaves_the_plot_approximate_and_build_again_completes(
    make_real: Callable[..., Real], gzip_column: Path
) -> None:
    r = make_real()
    fid = r.open_file(gzip_column)
    r.c.open(fid, "/col", spec(ColumnRef("/col")))
    r.wait(lambda: any(u.partial is not None for u in r.updates))
    assert r.opened().flow == "worker_scan"
    tasks = r.services.tasks
    # every task, also one younger than its show_after_ms (TaskRegistry.tasks() hides those)
    overview = [
        t for t in tasks._tasks.values() if t.label.startswith("Building plot overview of ")
    ]
    assert len(overview) == 1
    t0 = time.perf_counter()
    tasks.cancel(overview[0].task_id)
    r.wait(lambda: r.ev.notice(NOTICE_STOPPED) is not None)
    stopped_ms = (time.perf_counter() - t0) * 1e3
    r.wait(lambda: r.budget.used(WORKER) == 0)
    assert r.c.approximate
    assert r.phase() == "ready"
    assert not r.results()
    sys.stderr.write(f"overview Cancel → stopped notice: {stopped_ms:.1f} ms\n")
    assert stopped_ms <= ui_limit(200)
    r.updates.clear()
    r.c.rebuild()
    result = r.wait_complete()
    r.wait(lambda: not r.c.approximate)
    stats = result.stats[0]
    assert (stats.n_finite, stats.min, stats.max) == (GZIP_N, 0.0, 65_535.0)
    _check_saw_top(r)


def test_a_worker_killed_mid_scan_gives_the_crash_notice_and_retry_completes(
    make_real: Callable[..., Real], gzip_column: Path
) -> None:
    r = make_real()
    fid = r.open_file(gzip_column)
    pid = r.worker_pid()
    r.c.open(fid, "/col", spec(ColumnRef("/col")))
    r.wait(lambda: any(u.partial is not None for u in r.updates))
    assert not r.results()
    kill_now(pid)
    r.wait(lambda: r.ev.notice(NOTICE_WORKER_CRASHED) is not None)
    assert any(f.op == "scan" for f in r.failures)
    assert r.c.approximate
    assert not r.results()
    new_pid = r.worker_pid()
    assert new_pid != pid
    r.updates.clear()
    r.failures.clear()
    r.c.retry()
    result = r.wait_complete()
    r.wait(lambda: not r.c.approximate)
    assert all(p.pid == new_pid for p in (u.partial for u in r.updates) if p is not None)
    stats = result.stats[0]
    assert (stats.n_finite, stats.min, stats.max) == (GZIP_N, 0.0, 65_535.0)
    _check_saw_top(r)
    assert r.failures == []


def _check_saw_top(r: Real) -> None:
    """The top level of the saw: every record spans whole teeth, min 0 and max 65,535."""
    held = r.c.held_levels(0)
    top = r.c.level(0, held[-1])
    assert top is not None
    records = top.records(0, top.count)
    assert np.all(records.vmin == 0.0)
    assert np.all(records.vmax == 65_535.0)


# ================================================================================ view, export
class Wired:
    """A ``PlotView`` fed by the controller: the part of ``PlotPanel``'s wiring (4.4.11) that
    draws, plus the view's range going back to the controller."""

    def __init__(self, r: Real, qtbot: QtBot, size: tuple[int, int] = (1200, 800)) -> None:
        from tinyh5.ui.plot.view import PlotView

        self.r = r
        self.host = QWidget()
        plotdriver.ensure_ready(self.host)
        self.trace = PaintTrace()
        self.view = PlotView(LIGHT_THEME, self.trace, self.host)
        layout = QVBoxLayout(self.host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.host.resize(*size)
        qtbot.addWidget(self.host)
        self.host.show()
        qtbot.waitExposed(self.host)
        c = r.c
        c.pointsChanged.connect(self._points)
        c.rangesChanged.connect(self._ranges)
        c.chartChanged.connect(lambda _chart: self.sync())
        c.phaseChanged.connect(lambda _phase: self.sync())
        self.view.rangeChanged.connect(self._user_range)
        self.view.set_scatter_cache_reserve(c.reserve_scatter_cache)

    def sync(self) -> None:
        c, view = self.r.c, self.view
        if c.phase not in ("coarse", "scanning", "ready"):
            return
        view.set_axes(*c.axes())
        view.set_series(c.styles)
        view.set_log(x=c.log_x, y=c.log_y)
        x, y, right = c.ranges
        view.set_ranges(x, y, right)
        c.set_plot_size(*view.plot_size_px())
        c.set_grid(view.pixel_grid(stride=c.stride, log_x=c.log_x))
        self._points(tuple(range(len(c.styles))))

    def _points(self, series: tuple[int, ...]) -> None:
        c, view = self.r.c, self.view
        chart = c.chart
        if chart == "histogram":
            hist = c.histogram()
            if hist is not None:
                view.set_histogram(hist[0], hist[1], log_y=False)
            return
        if chart == "density":
            snap = c.density()
            if snap is not None:
                view.set_density(snap)
            return
        for i in series:
            if i >= len(c.styles):
                continue
            if chart == "scatter":
                pts = c.scatter(i)
                if pts is not None:
                    view.set_scatter(i, pts[0], pts[1])
                continue
            drawn = c.drawn(i)
            if drawn is not None:
                view.set_line_points(i, drawn, columns=c.columns())
                jx, jy = c.joins(i)
                view.set_joins(i, jx, jy)

    def _ranges(self, ranges: Any) -> None:
        x, y, right = ranges
        self.view.set_ranges(x, y, right)

    def _user_range(self, ranges: Any) -> None:
        x, y = ranges
        self.r.c.on_range(x, y)

    def settle(self) -> None:
        """Laid out: the view box no longer moves (axes size to their tick texts)."""
        last: list[Any] = [None]
        vb = self.view.getPlotItem().getViewBox()

        def settled() -> bool:
            self.view.grab()
            rect = vb.sceneBoundingRect()
            same = rect == last[0]
            last[0] = rect
            return same and rect.width() > 100

        self.r.wait(settled, timeout=10_000)
        self.sync()

    def next_frame(self, after_ns: int) -> tuple[int, float]:
        found: list[tuple[int, float]] = []

        def painted() -> bool:
            for part, started, ms in self.trace.entries():
                if part == "plot" and started > after_ns:
                    found.append((started, ms))
                    return True
            return False

        self.r.wait(painted, timeout=10_000)
        return found[0]

    def frame_after(self, change: Callable[[], object] | None = None) -> tuple[float, float]:
        before = time.perf_counter_ns()
        t0 = time.perf_counter()
        if change is not None:
            change()
        changed = (time.perf_counter() - t0) * 1e3
        self.view.viewport().update()
        _, ms = self.next_frame(before)
        return changed, ms


def walk_file(tmp_path: Path, series: int, n: int) -> Path:
    path = tmp_path / "walks.h5"
    rng = np.random.default_rng(31)
    with h5py.File(path, "w") as f:
        for s in range(series):
            f[f"w{s}"] = np.cumsum(rng.standard_normal(n)) + 40.0 * s
    return path


class Timings:
    def __init__(self, record_property: Callable[[str, object], None]) -> None:
        self.record_property = record_property
        self.rows: dict[str, list[float]] = {}

    def add(self, name: str, values: list[float]) -> list[float]:
        self.rows[name] = values
        text = f"{name}: median {statistics.median(values):.2f} ms, max {max(values):.2f} ms"
        self.record_property(name, text)
        sys.stderr.write(text + "\n")
        return values


def frozen(fn: Callable[[], list[float]]) -> list[float]:
    gc.collect()
    gc.freeze()
    try:
        return fn()
    finally:
        gc.unfreeze()


def test_view_and_export_with_a_real_controller(
    make_real: Callable[..., Real],
    qtbot: QtBot,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """Eight walks of 2^19 rows (flow C), drawn by a real view; the 8.5 rows on the real
    parts at the process's DPR (the gate ran it at ``QT_SCALE_FACTOR`` 1 and 2)."""
    from tinyh5.ui.plot import export

    n = 1 << 19
    path = walk_file(tmp_path, 8, n)
    r = make_real()
    w = Wired(r, qtbot)
    fid = r.open_file(path)
    refs = [ColumnRef(f"/w{s}") for s in range(8)]
    r.c.open(fid, "/w0", spec(*refs))
    r.wait_ready()
    r.wait_complete()
    w.settle()
    r.wait(lambda: all(r.c.drawn(i) is not None for i in range(8)))
    timings = Timings(record_property)
    dpr = w.view.devicePixelRatioF()  # 1, or 2 under QT_SCALE_FACTOR=2 (rule 18)
    # the curves are what the controller drew
    for i in range(8):
        drawn = r.c.drawn(i)
        assert drawn is not None
        x, y = plotdriver.curve_data(w.view, i)
        assert np.array_equal(x, drawn.x, equal_nan=True)
        assert np.array_equal(y, drawn.y, equal_nan=True)
    grid = w.view.pixel_grid()
    assert r.c.grid is not None
    assert (r.c.grid.left_dev, r.c.grid.width_dev) == (grid.left_dev, grid.width_dev)
    # a wheel notch on the view goes to the controller, which answers at screen resolution
    before = w.view.view_range()
    with plotdriver.plot_events():
        plotdriver.send_wheel(w.view, plotdriver.viewport_pos(w.view, n / 2, 40.0), 120)
    after = w.view.view_range()
    assert after[0][1] - after[0][0] < before[0][1] - before[0][0]
    r.wait(lambda: r.c.ranges[0] == after[0])
    r.wait(lambda: r.c.drawn_exact(0))  # 8 × 2^19 f8 = 32 MiB: the zoom reads raw values
    x, _ = plotdriver.curve_data(w.view, 0)
    assert x[0] >= after[0][0] - 1
    assert x[-1] <= after[0][1] + 1
    # line frames, zoom updates (setData + frame), crosshair moves
    w.frame_after()
    lines = timings.add(
        f"line frame, 8 walks × 2^19 from the real controller, device buckets, DPR {dpr:g}",
        frozen(lambda: [w.frame_after()[1] for _ in range(REPEATS)]),
    )
    zooms: list[float] = []

    def zoom_once(k: int) -> None:
        x0, x1 = r.c.ranges[0]
        span = (x1 - x0) * (0.8 if k % 2 == 0 else 1.25)
        mid = (x0 + x1) / 2
        rng = ((mid - span / 2, mid + span / 2), r.c.ranges[1])

        def change() -> None:
            w.view.set_ranges(*rng)
            r.c.on_range(*rng)  # the immediate serve from memory, then setData

        changed, frame = w.frame_after(change)
        zooms.append(changed + frame)

    gc.collect()
    gc.freeze()
    try:
        for k in range(REPEATS):
            zoom_once(k)
    finally:
        gc.unfreeze()
    timings.add(f"immediate serve + setData + frame on a zoom, 8 walks, DPR {dpr:g}", zooms)
    vb = w.view.getPlotItem().getViewBox()
    rect = vb.sceneBoundingRect()

    def crosshair() -> list[float]:
        out = []
        for k in range(REPEATS * 3):
            scene = QPointF(rect.left() + rect.width() * (0.2 + 0.03 * k), rect.center().y())
            pos = QPointF(w.view.mapFromScene(scene))
            before_ns = time.perf_counter_ns()
            with plotdriver.plot_events():
                plotdriver.send_hover(w.view, [pos])
            started, ms = w.next_frame(before_ns)
            out.append((started - before_ns) / 1e6 + ms)
        return out

    moves = timings.add(f"crosshair move → painted, 8 walks, DPR {dpr:g}", frozen(crosshair))
    # PNG and SVG of the view
    png_ms: list[float] = []
    svg_ms: list[float] = []
    image = None
    data = b""
    for _ in range(REPEATS):
        gc.collect()
        gc.freeze()
        try:
            t0 = time.perf_counter()
            image = export.render_png(w.view)
            png_ms.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            data, factor = export.render_svg(w.view)
            svg_ms.append((time.perf_counter() - t0) * 1e3)
        finally:
            gc.unfreeze()
        assert factor == 1
    timings.add("PNG render 1200×800 at 2×, 8 walks", png_ms)
    timings.add("SVG of 8 lines", svg_ms)
    assert image is not None
    vw, vh = w.view.width(), w.view.height()
    assert (image.width(), image.height()) == (2 * vw, 2 * vh)
    done: list[str | None] = []
    png_path = tmp_path / "plot.png"
    export.encode_png(image, str(png_path), done.append)
    r.wait(lambda: bool(done))
    assert done == [None]
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    text = data.decode("utf-8")
    assert "nan" not in text.lower()
    root = ET.fromstring(data)  # noqa: S314  (our own output)
    paths = [e for e in root.iter() if e.tag.endswith("path")]
    assert len(paths) >= 8
    # CSV of the drawn points through the real I/O thread
    csv_path = tmp_path / "plot.csv"
    csv_request = r.c.csv_request(str(csv_path))
    assert csv_request is not None
    exported: list[ExportDone] = []
    r.plots.exportDone.connect(exported.append)
    r.plots.export_csv(csv_request, label="Exporting plot.csv")
    r.wait(lambda: bool(exported))
    lines_csv = csv_path.read_text().splitlines()
    drawn_points = 0
    for i in range(8):
        drawn = r.c.drawn(i)
        assert drawn is not None
        drawn_points += int(np.count_nonzero(np.isfinite(drawn.y)))
    assert len(lines_csv) - 1 == len(csv_request.columns[0])
    assert len(csv_request.columns[0]) >= drawn_points
    assert not list(tmp_path.glob("*.tinyh5-part"))
    assert r.failures == []
    # CI factor of the strict limits (the strict values come with TINYH5_STRICT_TIMING=1)
    assert max(lines) <= ui_limit(25)
    assert max(zooms) <= ui_limit(30)
    assert statistics.median(moves) <= ui_limit(8)
    assert max(moves) <= ui_limit(16.7)
    assert max(png_ms) <= ui_limit(30)
    assert max(svg_ms) <= ui_limit(50)
    _dump(tmp_path, timings)


def test_scatter_hover_with_a_real_controller(
    make_real: Callable[..., Real],
    qtbot: QtBot,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """199,999 points against an unsorted X (flow C, then Scatter by the 5.2 rule): the
    points come from ``job_plot_points``; a hover repaints the cached image."""
    n = 199_999
    path = tmp_path / "scatter.h5"
    rng = np.random.default_rng(41)
    with h5py.File(path, "w") as f:
        f["x"] = rng.random(n) * 100.0
        f["y"] = rng.random(n) * 100.0
    r = make_real()
    w = Wired(r, qtbot)
    fid = r.open_file(path)
    r.c.open(fid, "/y", spec(ColumnRef("/y"), x=ColumnRef("/x")))
    r.wait_ready()
    r.wait(lambda: r.c.chart == "scatter" and r.c.scatter(0) is not None)
    w.settle()
    pts = r.c.scatter(0)
    assert pts is not None
    assert pts[0].shape[0] == n
    timings = Timings(record_property)
    dpr = w.view.devicePixelRatioF()
    w.frame_after()
    w.frame_after()
    vb = w.view.getPlotItem().getViewBox()
    rect = vb.sceneBoundingRect()

    def hovers() -> list[float]:
        out = []
        for k in range(REPEATS * 3):
            scene = QPointF(rect.left() + rect.width() * (0.2 + 0.03 * k), rect.center().y())
            pos = QPointF(w.view.mapFromScene(scene))
            before_ns = time.perf_counter_ns()
            with plotdriver.plot_events():
                plotdriver.send_hover(w.view, [pos])
            started, ms = w.next_frame(before_ns)
            out.append((started - before_ns) / 1e6 + ms)
        return out

    moves = timings.add(f"scatter hover → painted, 199,999 points, DPR {dpr:g}", frozen(hovers))
    assert max(moves) <= ui_limit(16.7)
    assert r.failures == []
    _dump(tmp_path, timings)


def _dump(tmp_path: Path, timings: Timings) -> None:
    """The measured rows as JSON next to the test (``TINYH5_GATE_TIMINGS``: a folder to copy
    them to, for the gate's notes)."""
    target = os.environ.get("TINYH5_GATE_TIMINGS")
    if not target:
        return
    out = Path(target)
    out.mkdir(parents=True, exist_ok=True)
    name = f"timings-{os.getpid()}-{len(list(out.iterdir()))}.json"
    rows = {
        k: {"median": statistics.median(v), "max": max(v), "values": v}
        for k, v in timings.rows.items()
    }
    (out / name).write_text(json.dumps(rows, indent=1))
    del tmp_path

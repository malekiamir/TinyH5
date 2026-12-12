"""``PlotService`` (Milestone 4 contract 4.3, 3.3-3.11, 8.1.2) with a manual-mode ``IoService``
(jobs run when the test calls ``run``), a queued ``FakeWorker`` whose ``SCAN`` and ``M4_RANGE``
step jobs run on ``plot_scan`` (``tests/fakes/plot_steps.py``), and the real ``BrowseService``:
the five open flows and their phases, scan specs and the cache, views and the worker's
refinement, histograms and densities, values, restarts, crashes, an unavailable worker,
conventions, tasks, the raise, generations, file events and shutdown."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.core import oracles
from tests.fakes import plot_steps
from tests.fakes.worker import FAKE_PID_FIRST, FakeWorker
from tests.guard import allow_direct_reads
from tests.services.plain import assert_plain
from tinyh5.core import decimate as dm
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.pyramidfile import PyramidReader
from tinyh5.core.util import MiB
from tinyh5.services import plot_service as psvc
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_cache import CacheKey
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import (
    CacheInfo,
    CoarseDone,
    CoarsePart,
    CoarseRequest,
    ColumnRef,
    DensitySpec,
    HistSpec,
    PlotFailed,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    PointsRequest,
    PointsResult,
    RangeSpec,
    ScanPartial,
    ScanResult,
    ScanSpec,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.ports import PlotPort, WorkerPort
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_protocol import WOp, WRequest

pytestmark = pytest.mark.gui

VIEW: ViewKey = ("plot", 0)
GRID = dm.PixelGrid(58.0, 1141.0)
SIGNALS = (
    "opened",
    "updated",
    "viewReady",
    "pointsReady",
    "valueReady",
    "exportProgress",
    "exportDone",
    "siblingsReady",
    "cacheInfo",
    "failed",
)
SERIES_N = 10**9


# ---------------------------------------------------------------------------------- harness
class FakeStatProbe:
    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        del paths, done, timeout_s

    def key_now(self, path: str, timeout_s: float) -> KeyResult:
        del path, timeout_s
        return "timeout"

    def close(self) -> None:
        pass


@dataclass
class Rig:
    plots: PlotService
    browse: BrowseService
    io: IoService
    worker: FakeWorker
    tasks: TaskRegistry
    budget: MemoryBudget
    contexts: list[IoContext]
    cache_root: Path
    events: list[tuple[str, Any]] = field(default_factory=list)

    def run(self) -> int:
        """Run the I/O thread's and the worker's queues until both are idle."""
        total = 0
        while True:
            ran = self.io.run_pending() + self.worker.run_pending()
            total += ran
            if not ran:
                return total

    def open_file(self, path: Path | str) -> int:
        file_id = self.browse.open_file(str(path))
        self.io.run_pending()
        assert self.browse.file_info(file_id) is not None
        return file_id

    def of(self, name: str) -> list[Any]:
        return [value for signal, value in self.events if signal == name]

    def updates(self) -> list[PlotUpdate]:
        return cast(list[PlotUpdate], self.of("updated"))

    def failures(self) -> list[PlotFailed]:
        return cast(list[PlotFailed], self.of("failed"))

    def plot(
        self,
        file_id: int,
        ys: Sequence[ColumnRef],
        x: ColumnRef | None = None,
        *,
        view: ViewKey = VIEW,
        allowance: int = 0,
        run: bool = True,
    ) -> PlotRequest:
        gen = self.plots.bump(view)
        req = PlotRequest(
            view, gen, file_id, tuple(ys), x, "line", 1200, 800, GRID, 200_000, 8 * MiB,
            allowance,
        )  # fmt: skip
        self.plots.open(req)
        if run:
            self.run()
        return req

    def opened(self, gen: int | None = None) -> PlotOpened:
        found = [o for o in self.of("opened") if gen is None or o.gen == gen]
        assert found, [f.error.full_text() for f in self.failures()]
        return cast(PlotOpened, found[-1])

    def scans(self) -> list[WRequest]:
        return [r for r in self.worker.requests if r.op == WOp.SCAN]

    def labels(self) -> list[str]:
        return [t.label for t in self.io.trace()]


def _record(events: list[tuple[str, Any]], name: str, value: object) -> None:
    assert_plain(value, max_items=None)
    events.append((name, value))


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def make(qapp: Any, budget: MemoryBudget, tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    del qapp
    made: list[Rig] = []

    def factory(**kw: Any) -> Rig:
        contexts: list[IoContext] = []
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context() -> IoContext:
            ctx = IoContext(budget, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0  # decisions must not depend on this Mac's free disk
            contexts.append(ctx)
            return ctx

        io = IoService(context, mode="manual", check_payloads=True)
        worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs=plot_steps.handlers())
        tasks = TaskRegistry()
        browse = BrowseService(
            io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, FakeStatProbe())
        )
        settings = Settings(tmp_path / f"settings{len(made)}.ini")
        kw.setdefault("partial_ms", 0.0)
        kw.setdefault("min_cache_s", 0.0)
        plots = PlotService(io, cast(WorkerPort, worker), browse, tasks, budget, settings, **kw)
        rig = Rig(plots, browse, io, worker, tasks, budget, contexts, root)
        for name in SIGNALS:
            getattr(plots, name).connect(functools.partial(_record, rig.events, name))
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.plots.shutdown()
        rig.browse.shutdown()
        rig.worker.close()
        assert len(rig.tasks) == 0
    for rig in made:
        assert rig.budget.used() == 0, rig.budget.snapshot()
        rig.plots.deleteLater()
        rig.browse.deleteLater()
        rig.tasks.deleteLater()


@pytest.fixture
def rig(make: Callable[..., Rig]) -> Rig:
    return make()


@pytest.fixture
def series(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


def view_request(
    opened: PlotOpened, x0: float, x1: float, *, seq: int, cache: bool = False
) -> ViewRequest:
    refs = tuple(info.ref for info in opened.ys)
    paths = tuple(info.cache_path if cache else None for info in opened.ys)
    return ViewRequest(
        opened.view, opened.gen, seq, opened.file_id, refs, None, x0, x1,
        max(0, int(x0)), min(opened.n, int(np.ceil(x1))), GRID,
        tuple(info.ui_from for info in opened.ys), paths,
    )  # fmt: skip


# ---------------------------------------------------------------------------------- basics
def test_plot_service_is_a_plot_port(rig: Rig) -> None:
    port: PlotPort = rig.plots
    assert port.worker_available()
    assert psvc.LABEL_CHARS == 120


def test_flow_b_constant(rig: Rig, fixtures: FixtureStore) -> None:
    fid = rig.open_file(fixtures.path("huge_contig", "huge_contig.h5"))
    rig.plot(fid, [ColumnRef("/contig_200g")])
    opened = rig.opened()
    assert opened.flow == "constant"
    assert opened.levels[0]
    assert rig.updates() == []
    assert rig.scans() == []
    assert rig.failures() == []


def test_flow_c_scans_on_the_io_thread(rig: Rig, big_table: Path) -> None:
    fid = rig.open_file(big_table)
    refs = [ColumnRef("/table", ("value",)), ColumnRef("/table", ("id",))]
    rig.plot(fid, refs)
    opened = rig.opened()
    assert opened.flow == "io_scan"
    updates = [u for u in rig.updates() if u.conventions is None]  # ts_units is pending
    assert updates
    assert all(u.partial is not None and u.phase == "scanning" for u in updates[:-1])
    last = updates[-1]
    assert last.result is not None
    assert last.phase == "complete"
    assert last.result.scan_id > 0
    assert {p.scan_id for u in updates[:-1] if (p := u.partial) is not None} <= {
        last.result.scan_id
    }
    assert rig.scans() == []  # nothing went to the worker
    assert len(rig.tasks) == 0


def test_flow_d_then_a_with_the_cache_file(rig: Rig, series: Path) -> None:
    """``/series_1e9``: the preview on the I/O thread (phase ``"coarse"``), one SCAN per
    dataset in the worker carrying its ``scan_id`` and the cache fields of ``PlotOpened``,
    partials (``"scanning"``) and the result (``"complete"``) with the committed file; a
    reopen then takes flow A from that file."""
    fid = rig.open_file(series)
    req = rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    opened = rig.opened(req.gen)
    assert opened.flow == "worker_scan"
    (scan_req,) = rig.scans()
    spec = scan_req.spec
    assert isinstance(spec, ScanSpec)
    info = opened.ys[0]
    assert spec.scan_id > 0
    assert spec.file_levels == info.file_levels == (2, 3, 4)
    assert spec.cache_key == info.cache_key
    assert spec.cache_final == info.cache_final
    assert (spec.cache_dir, spec.cache_cap, spec.cache_min_free) == (
        opened.cache_dir,
        opened.cache_cap,
        opened.cache_min_free,
    )
    assert spec.emit_from == 2
    assert spec.ui_from == 3
    assert spec.partial_ms == 0.0
    assert spec.min_cache_s == 0.0
    assert spec.roles == ("y",)
    assert spec.n == SERIES_N
    assert scan_req.priority == 2  # METADATA
    coarse = [u for u in rig.updates() if u.coarse is not None]
    assert coarse
    assert all(u.phase == "coarse" for u in coarse)
    assert isinstance(coarse[-1].coarse, CoarseDone)
    assert any(isinstance(u.coarse, CoarsePart) for u in coarse)
    assert len(rig.tasks) == 1
    rig.run()
    scanning = [u for u in rig.updates() if u.partial is not None]
    assert scanning
    assert all(u.phase == "scanning" for u in scanning)
    assert all(cast(ScanPartial, u.partial).scan_id == spec.scan_id for u in scanning)
    final = rig.updates()[-1]
    assert final.phase == "complete"
    result = final.result
    assert isinstance(result, ScanResult)
    assert result.cache_path == info.cache_final
    assert result.cache_path is not None
    assert Path(result.cache_path).exists()
    assert len(rig.tasks) == 0
    # a reopen hits the file: flow A, nothing more to compute
    before = len(rig.scans())
    req2 = rig.plot(fid, [ColumnRef("/series_1e9")])
    again = rig.opened(req2.gen)
    assert again.flow == "cached"
    assert again.ys[0].cache_path == result.cache_path
    assert [lv.level for lv in again.levels[0]] == [3, 4]
    assert len(rig.scans()) == before
    assert again.stats[0] is not None
    assert again.stats[0].exact


def test_a_two_column_plot_caches_one_column_per_reopen_in_plot_order(
    make: Callable[..., Rig], big_table: Path
) -> None:
    """Wave-2 gate: each worker scan of big_table ``value`` and ``id`` caches the next column
    that missed (one sink per scan), while the ``ScanSpec``'s refs keep the plot's order (the
    controller maps the deltas by it); the third open is flow A with both files' levels equal
    to the oracle."""
    rig = make(io_scan_max_bytes=0)
    fid = rig.open_file(big_table)
    value, ident = ColumnRef("/table", ("value",)), ColumnRef("/table", ("id",))
    for k in range(2):
        before = len(rig.scans())
        req = rig.plot(fid, [value, ident])
        opened = rig.opened(req.gen)
        assert opened.flow == "worker_scan"
        info = opened.ys[k]
        assert info.cache_key is not None
        assert opened.ys[1 - k].cache_key is None
        spec = rig.scans()[before].spec
        assert isinstance(spec, ScanSpec)
        assert spec.refs == (value, ident)
        assert spec.cache_key == info.cache_key
        results = [u.result for u in rig.updates() if u.result is not None]
        result = next(r for r in results if r.scan_id == spec.scan_id)
        assert result.cache_path == info.cache_final
        assert result.cache_path is not None
        with PyramidReader(result.cache_path) as reader:
            assert CacheKey.from_json(reader.header.key).column == info.ref.cache_column()
    req = rig.plot(fid, [value, ident])
    cached = rig.opened(req.gen)
    assert cached.flow == "cached"
    with h5py.File(big_table, "r") as f, allow_direct_reads():
        data = f["/table"].fields(["value", "id"])[:]
    for i, name in enumerate(("value", "id")):
        values = np.ascontiguousarray(data[name])
        assert cached.levels[i]
        for level in cached.levels[i]:
            assert level.count == dm.level_count(values.shape[0], level.level)
            want = oracles.reduceat_level(values, level.level)
            got = level.records(0, level.count)
            assert oracles.compare_records(got, want, bitwise_first_last=False) == []


def test_flow_e_without_the_worker(rig: Rig, series: Path, qtbot: QtBot) -> None:
    """Worker unavailable: flow D becomes E (only the preview, ``"approximate"`` after its
    ``CoarseDone``); histograms fail with ``WorkerUnavailable``."""
    fid = rig.open_file(series)
    rig.worker.state = "unavailable"
    assert not rig.plots.worker_available()
    rig.plot(fid, [ColumnRef("/series_1e9")])
    opened = rig.opened()
    assert opened.flow == "coarse_only"
    assert rig.scans() == []
    done = [u for u in rig.updates() if isinstance(u.coarse, CoarseDone)]
    assert done
    assert done[-1].phase == "approximate"
    assert all(u.phase == "coarse" for u in rig.updates() if isinstance(u.coarse, CoarsePart))
    rig.plots.request_hist(VIEW, ColumnRef("/series_1e9"), HistSpec(None, None, False))
    assert rig.failures() == []  # never inside the call
    qtbot.waitUntil(lambda: bool(rig.failures()))
    (failure,) = rig.failures()
    assert (failure.op, failure.error.kind) == ("hist", "WorkerUnavailable")
    x = ColumnRef("/series_1e9")
    rig.plots.request_density(VIEW, x, x, DensitySpec(None, None, 64, 64))
    qtbot.waitUntil(lambda: len(rig.failures()) == 2)
    assert (rig.failures()[1].op, rig.failures()[1].error.kind) == ("density", "WorkerUnavailable")
    assert len(rig.tasks) == 0


# ---------------------------------------------------------------------------------- views
def test_view_coalescing_and_the_worker_refinement(rig: Rig, series: Path) -> None:
    """Two requests before the I/O thread runs: only the newer is answered (key
    ``("plot-view", view)``). A full view of ``/series_1e9`` without a cache file is not served
    on the I/O thread (64 MiB); settled, it goes to the worker (``M4_RANGE``, VISIBLE) whose
    exact answer is the second ``viewReady``. A newer request cancels a pending refinement."""
    fid = rig.open_file(series)
    rig.worker.state = "unavailable"  # no scan: only views go to the worker below
    rig.plot(fid, [ColumnRef("/series_1e9")])
    rig.worker.state = "ready"
    opened = rig.opened()
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N, seq=1))
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N, seq=2))
    rig.io.run_pending()
    views = cast(list[ViewResult], rig.of("viewReady"))
    assert [v.seq for v in views] == [2]
    assert not views[0].served
    (rng,) = [r for r in rig.worker.requests if r.op == WOp.M4_RANGE]
    assert rng.priority == 0  # VISIBLE
    spec = rng.spec
    assert isinstance(spec, RangeSpec)
    assert spec.seq == 2
    # a newer request cancels the queued refinement
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N / 2, seq=3))
    assert rng.rid in rig.worker.cancelled
    rig.run()
    views = cast(list[ViewResult], rig.of("viewReady"))
    assert [(v.seq, v.exact) for v in views] == [(2, False), (3, False), (3, True)]
    exact = views[-1]
    assert (exact.served, exact.level) == (True, 0)
    assert exact.points[0].rows.shape[0] > 0


def test_no_refinement_while_a_newer_range_is_pending(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.worker.state = "unavailable"
    rig.plot(fid, [ColumnRef("/series_1e9")])
    rig.worker.state = "ready"
    opened = rig.opened()

    def newer(result: ViewResult) -> None:
        if result.seq == 1:  # the controller's single flight sends its pending range now
            rig.plots.request_view(view_request(opened, 0.0, SERIES_N / 4, seq=2))

    rig.plots.viewReady.connect(newer)
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N, seq=1))
    rig.io.run_pending()
    ranges = [cast(RangeSpec, r.spec) for r in rig.worker.requests if r.op == WOp.M4_RANGE]
    assert [r.seq for r in ranges] == [2]


def test_stale_worker_replies_are_dropped(
    rig: Rig, series: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replies whose generation moved on, or whose file is no longer open, are dropped before
    anything is applied (the client keeps no generation)."""
    fid = rig.open_file(series)
    rig.worker.state = "unavailable"
    rig.plot(fid, [ColumnRef("/series_1e9")])
    rig.worker.state = "ready"
    opened = rig.opened()
    rig.worker.hold(WOp.M4_RANGE)
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N, seq=1))
    rig.run()
    assert len(rig.worker.held()) == 1
    rig.io.bump(VIEW)  # the generation moved on without the service cancelling
    rig.worker.release_held()
    assert [v.exact for v in rig.of("viewReady")] == [False]
    # a file that is no longer open
    rig.io.bump(VIEW)
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.worker.hold(WOp.SCAN)
    rig.run()
    assert len(rig.worker.held()) == 1
    count = len(rig.updates())
    monkeypatch.setattr(rig.browse, "file_info", lambda _file_id: None)
    rig.worker.release_held()
    assert len(rig.updates()) == count  # the result was not applied
    monkeypatch.undo()


def test_bump_and_cancel_stop_the_views_worker_jobs(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    (scan,) = rig.scans()
    assert len(rig.tasks) == 1
    rig.plots.bump(VIEW)
    assert scan.rid in rig.worker.cancelled
    assert len(rig.tasks) == 0
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    scan2 = rig.scans()[-1]
    rig.worker.run_pending(max_jobs=1)
    rig.plots.cancel(VIEW)  # leaving the dataset (7 #3)
    assert scan2.rid in rig.worker.cancelled
    assert len(rig.tasks) == 0
    n = len(rig.events)
    rig.run()
    assert len(rig.events) == n  # nothing more for the cancelled scan


# ---------------------------------------------------------------------------------- hist etc.
def test_histogram_and_density_of_one_series(rig: Rig, big_table: Path, qtbot: QtBot) -> None:
    """After the I/O scan the exact statistics are known: the histogram's range comes from
    them (``known_stats``, one pass); a density of ``value`` against ``id``."""
    fid = rig.open_file(big_table)
    value = ColumnRef("/table", ("value",))
    ident = ColumnRef("/table", ("id",))
    rig.plot(fid, [value, ident])
    rig.plots.request_hist(VIEW, value, HistSpec(None, None, False))
    assert len(rig.tasks) == 1
    rig.run()
    (hist_req,) = rig.scans()
    spec = hist_req.spec
    assert isinstance(spec, ScanSpec)
    assert spec.hist == HistSpec(None, None, False)
    assert spec.refs == (value,)
    assert spec.roles == ("y",)
    assert not spec.pyramid
    assert isinstance(spec.known_stats[0], st.ColumnStats)
    result = rig.updates()[-1].result
    assert isinstance(result, ScanResult)
    assert result.hist is not None
    assert result.hist.exact
    assert int(result.hist.counts.sum()) == result.hist.n_finite == 262_144
    assert rig.updates()[-1].phase == "complete"
    rig.plots.request_density(VIEW, ident, value, DensitySpec(None, None, 64, 64))
    rig.run()
    dspec = rig.scans()[-1].spec
    assert isinstance(dspec, ScanSpec)
    assert dspec.refs == (ident, value)
    assert dspec.roles == ("x", "y")
    dresult = rig.updates()[-1].result
    assert isinstance(dresult, ScanResult)
    assert dresult.density is not None
    assert int(dresult.density.counts.sum()) == dresult.density.n_in == 262_144
    assert len(rig.tasks) == 0
    # a density against the row index scans the Y column alone (x=None)
    rig.plots.request_density(VIEW, None, value, DensitySpec(None, None, 64, 64))
    rig.run()
    rspec = rig.scans()[-1].spec
    assert isinstance(rspec, ScanSpec)
    assert rspec.refs == (value,)
    assert rspec.roles == ("y",)
    rresult = rig.updates()[-1].result
    assert isinstance(rresult, ScanResult)
    assert rresult.density is not None
    assert rresult.density.x_range == (0.0, 262_143.0)
    assert int(rresult.density.counts.sum()) == rresult.density.n_in == 262_144
    assert rig.failures() == []


def test_a_histogram_asked_for_during_the_open_starts_after_it(rig: Rig, big_table: Path) -> None:
    fid = rig.open_file(big_table)
    value = ColumnRef("/table", ("value",))
    rig.plot(fid, [value], run=False)
    rig.plots.request_hist(VIEW, value, HistSpec(None, None, False))
    assert rig.scans() == []
    rig.run()
    (hist,) = rig.scans()
    assert cast(ScanSpec, hist.spec).hist is not None
    results = [u.result for u in rig.updates() if u.result is not None and u.result.hist]
    assert len(results) == 1


def test_values_and_points(rig: Rig, big_table: Path) -> None:
    fid = rig.open_file(big_table)
    value = ColumnRef("/table", ("value",))
    ts = ColumnRef("/table", ("ts",))
    req = rig.plot(fid, [value], ts)
    rig.plots.request_value(ValueRequest(VIEW, req.gen, fid, 7, value, ts))
    rig.plots.request_value(ValueRequest(VIEW, req.gen, fid, 8, value, ts))  # replaces 7
    rig.run()
    values = cast(list[ValueResult], rig.of("valueReady"))
    assert [v.row for v in values] == [8]
    points = PointsRequest(VIEW, req.gen, fid, value, ts, 262_144, allow_temporary_budget=5)
    rig.plots.request_points(points)
    rig.run()
    (pts,) = cast(list[PointsResult], rig.of("pointsReady"))
    assert pts.rows.shape[0] + pts.n_dropped == 262_144


# ---------------------------------------------------------------------------------- failures
def test_worker_restarted_resubmits_once_then_crashes(rig: Rig, series: Path) -> None:
    """``WORKER_RESTARTED``: the scan again with a new ``scan_id`` (first update
    ``restarted=True``) and a cleanup of the old process's temporary files; a second restart of
    that scan takes the crash path."""
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=1)
    first = cast(ScanSpec, rig.scans()[0].spec)
    rig.worker.restart()
    second_req = rig.scans()[-1]
    second = cast(ScanSpec, second_req.spec)
    assert len(rig.scans()) == 2
    assert second.scan_id != first.scan_id
    assert replace(second, scan_id=first.scan_id).refs == first.refs
    rig.io.run_pending()
    assert f"plot cache cleanup of process {FAKE_PID_FIRST}" in rig.labels()
    rig.worker.run_pending(max_jobs=1)
    restarted = [u for u in rig.updates() if u.restarted]
    assert len(restarted) == 1
    assert cast(ScanPartial, restarted[0].partial).scan_id == second.scan_id
    assert rig.failures() == []
    rig.worker.restart()  # the same scan again: a crash
    rig.run()
    assert len(rig.scans()) == 2
    (failure,) = rig.failures()
    assert (failure.op, failure.error.kind) == ("scan", "WorkerCrashed")
    assert f"plot cache cleanup of process {FAKE_PID_FIRST + 1}" in rig.labels()
    assert len(rig.tasks) == 0


def test_worker_crash_mid_scan(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.worker.crash_on(WOp.SCAN, after_steps=2)
    rig.plot(fid, [ColumnRef("/series_1e9")])
    (failure,) = rig.failures()
    assert (failure.op, failure.error.kind) == ("scan", "WorkerCrashed")
    assert f"plot cache cleanup of process {FAKE_PID_FIRST}" in rig.labels()
    assert len([u for u in rig.updates() if u.partial is not None]) == 2
    assert len(rig.tasks) == 0
    cache = rig.contexts[0].plot_cache
    assert cache is not None
    assert not cache.root.exists() or not any(".tmp." in p.name for p in cache.root.iterdir())


# ---------------------------------------------------------------------------------- conventions
def test_pending_conventions_rebuild_the_specs(make: Callable[..., Rig], big_table: Path) -> None:
    """big_table ``ts_units`` has variable length: the worker reads it and
    ``updated(conventions=...)`` carries the rebuilt specs (``ts`` a time column); without the
    worker the column stays numeric with colspec's tooltip."""
    rig = make()
    fid = rig.open_file(big_table)
    ts = ColumnRef("/table", ("ts",))
    rig.plot(fid, [ts])
    opened = rig.opened()
    assert opened.pending == (("/table", ("ts_units",)),)
    assert any(r.op == WOp.CONVENTIONS for r in rig.worker.requests)
    conv = [u for u in rig.updates() if u.conventions is not None]
    assert len(conv) == 1
    (spec,) = cast(tuple[Any, ...], conv[0].conventions)
    assert spec.kind != opened.ys[0].column.kind
    assert spec.time_unit is not None or spec.time_axis is not None
    other = make()
    fid2 = other.open_file(big_table)
    other.worker.state = "unavailable"
    other.plot(fid2, [ts])
    (update,) = [u for u in other.updates() if u.conventions is not None]
    (numeric,) = cast(tuple[Any, ...], update.conventions)
    assert numeric.kind == opened.ys[0].column.kind
    assert numeric.tooltip != opened.ys[0].column.tooltip


# ---------------------------------------------------------------------------------- tasks, raise
def test_overview_task_progress_and_cancel(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=3)
    (task,) = rig.tasks._tasks.values()
    assert task.label == "Building plot overview of series_1e9"
    assert task.progress is not None
    assert 0.0 < task.progress < 1.0
    rid = rig.scans()[0].rid
    rig.tasks.cancel(task.task_id)
    assert rid in rig.worker.cancelled
    assert rig.updates()[-1].phase == "approximate"
    assert len(rig.tasks) == 0
    # views are still refined after a stop
    opened = rig.opened()
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N, seq=1))
    rig.run()
    assert [v.exact for v in rig.of("viewReady")] == [False, True]


def test_raise_flow(rig: Rig, series: Path) -> None:
    """An approved raise goes into the open's scan specs and later histogram specs (never a
    ``CoarseRequest``: it has no such field); ``end_raise`` drops it for later scans and drops
    the raised chunk caches on the I/O thread."""
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")], allowance=96 * MiB)
    spec = cast(ScanSpec, rig.scans()[0].spec)
    assert spec.allow_temporary_budget == 96 * MiB
    assert "allow_temporary_budget" not in CoarseRequest.__dataclass_fields__
    rig.plots.request_hist(VIEW, ColumnRef("/series_1e9"), HistSpec(None, None, False))
    rig.run()
    assert cast(ScanSpec, rig.scans()[-1].spec).allow_temporary_budget == 96 * MiB
    rig.plots.end_raise(VIEW)
    rig.run()
    assert any(label.startswith("plot end raise ") for label in rig.labels())
    rig.plots.request_hist(VIEW, ColumnRef("/series_1e9"), HistSpec(None, None, False))
    rig.run()
    assert cast(ScanSpec, rig.scans()[-1].spec).allow_temporary_budget == 0


# ---------------------------------------------------------------------------------- files, aux
def test_file_close_bumps_the_files_views(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    req = rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    (scan,) = rig.scans()
    rig.browse.close_file(fid)
    rig.io.run_pending()
    assert rig.plots.generation(VIEW) > req.gen
    assert scan.rid in rig.worker.cancelled
    assert len(rig.tasks) == 0


def test_cache_info_and_clear(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")])
    rig.plots.cache_info()
    rig.run()
    (info,) = cast(list[CacheInfo], rig.of("cacheInfo"))
    assert info.files == 1
    assert info.nbytes > 0
    assert info.freed == 0
    rig.plots.clear_cache()
    rig.run()
    cleared = cast(list[CacheInfo], rig.of("cacheInfo"))[-1]
    assert (cleared.files, cleared.nbytes, cleared.freed) == (0, 0, info.nbytes)
    rig.plots.set_cache_cap(0)
    rig.run()
    cache = rig.contexts[0].plot_cache
    assert cache is not None
    assert cache.cap == 0
    with pytest.raises(ValueError, match="negative"):
        rig.plots.set_cache_cap(-1)


def test_csv_export_and_cancel(rig: Rig, tmp_path: Path, qtbot: QtBot) -> None:
    from tinyh5.services.plot_types import CsvRequest

    out = tmp_path / "plot.csv"
    rows = np.arange(20_000, dtype=np.int64)
    req = CsvRequest(
        VIEW, str(out), "points", ("row", "x", "y"), (rows, rows.astype(np.float64), rows * 0.5),
        (None, None, None), ("s",), np.zeros(20_000, dtype=np.int16),
    )  # fmt: skip
    rig.plots.export_csv(req, label="Exporting plot.csv")
    assert len(rig.tasks) == 1
    rig.io.run_pending(max_jobs=1)
    assert rig.of("exportProgress")
    rig.plots.cancel_export(VIEW)
    (failure,) = rig.failures()
    assert (failure.op, failure.error.kind) == ("export", "Cancelled")
    rig.run()
    assert not out.exists()
    assert not Path(str(out) + ".tinyh5-part").exists()
    assert len(rig.tasks) == 0
    rig.plots.export_csv(req, label="Exporting plot.csv")
    rig.run()
    (done,) = rig.of("exportDone")
    assert done.path == str(out)
    assert out.exists()
    assert len(rig.tasks) == 0
    del qtbot


def test_shutdown_releases_everything(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    assert len(rig.tasks) == 1
    rig.plots.shutdown()
    assert len(rig.tasks) == 0
    n = len(rig.events)
    rig.run()
    assert len(rig.events) == n
    rig.plots.open(
        PlotRequest(VIEW, 99, fid, (ColumnRef("/series_1e9"),), None, "line", 1, 1, GRID, 1, 1)
    )
    assert rig.io.run_pending() == 0


def test_cleanup_of_an_old_pid_removes_its_temporaries(rig: Rig, series: Path) -> None:
    """The cleanup the crash path submits removes the dead process's temporaries."""
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")], run=False)
    rig.io.run_pending()
    cache = rig.contexts[0].plot_cache
    assert cache is not None
    key = CacheKey(os.path.abspath(str(series)), 1, 1, "/x", "c", "<f8", (3,))
    left = cache.temp_path(key, FAKE_PID_FIRST)
    left.write_bytes(b"\0" * 4096)
    rig.worker.crash_on(WOp.SCAN)
    rig.run()
    assert not left.exists()


def test_a_histogram_task_cancel_stops_its_scan(rig: Rig, series: Path) -> None:
    """The histogram's task Cancel stops the scan, also after a ``WORKER_RESTARTED``
    resubmission."""
    fid = rig.open_file(series)
    rig.worker.state = "unavailable"
    rig.plot(fid, [ColumnRef("/series_1e9")])
    rig.worker.state = "ready"
    rig.plots.request_hist(VIEW, ColumnRef("/series_1e9"), HistSpec(None, None, False))
    rig.worker.run_pending(max_jobs=1)
    rig.worker.restart()  # resubmitted with a new scan id
    rig.io.run_pending()
    (task,) = rig.tasks._tasks.values()
    assert task.label == "Computing histogram of series_1e9"
    fresh = rig.scans()[-1]
    rig.tasks.cancel(task.task_id)
    assert fresh.rid in rig.worker.cancelled
    n = len(rig.events)
    rig.run()
    assert len(rig.events) == n
    assert len(rig.tasks) == 0


# ---------------------------------------------------------------------------------- 5b: folders
VALUE = ColumnRef("/table", ("value",))


def context_root(rig: Rig) -> Path | None:
    """The I/O context's root, read afresh."""
    return rig.contexts[0].cache_root


def cache_infos(rig: Rig) -> list[CacheInfo]:
    return cast(list[CacheInfo], rig.of("cacheInfo"))


def last_result(rig: Rig) -> ScanResult:
    """The newest scan result delivered (later updates may carry rebuilt column specs)."""
    found = [u.result for u in rig.updates() if u.result is not None]
    assert found, [f.error.full_text() for f in rig.failures()]
    return found[-1]


def test_check_cache_dir_answers_through_its_signal(
    make: Callable[..., Rig], tmp_path: Path
) -> None:
    """Contract 4.3.3: ``check_cache_dir`` runs ``job_cache_dir_check`` on the I/O thread,
    coalesced to the latest path, and answers ``cacheDirChecked``; the current root is the
    context's."""
    from tinyh5.services.plot_cache import CacheDirCheck
    from tinyh5.services.preferences import ABSOLUTE_FOLDER_TEXT, CACHE_INSIDE_TEXT

    rig = make()
    checks: list[CacheDirCheck] = []

    def got(check: object) -> None:
        assert_plain(check, max_items=None)
        assert isinstance(check, CacheDirCheck)
        checks.append(check)

    rig.plots.cacheDirChecked.connect(got)
    rig.plots.check_cache_dir(str(tmp_path / "first"))
    rig.plots.check_cache_dir(str(tmp_path / "second"))
    assert checks == []  # never inside the call
    rig.run()
    assert [c.path for c in checks] == [os.path.realpath(tmp_path / "second")]
    assert checks[-1].ok
    assert not (tmp_path / "first").exists()
    rig.plots.check_cache_dir(str(rig.cache_root / "sub"))
    rig.run()
    inside = checks[-1]
    assert (inside.ok, inside.problem) == (False, CACHE_INSIDE_TEXT)
    rig.plots.check_cache_dir(str(rig.cache_root.parent))
    rig.run()
    same = checks[-1]
    assert same.same
    rig.plots.check_cache_dir(str(tmp_path / "unmounted" / "x"), create_parents=False)
    rig.run()
    start = checks[-1]
    assert not start.ok
    assert not (tmp_path / "unmounted").exists()
    rig.plots.check_cache_dir(cast(str, None))
    rig.run()
    assert checks[-1].problem == ABSOLUTE_FOLDER_TEXT
    assert rig.failures() == []


def test_a_start_time_check_and_a_users_check_both_answer(
    make: Callable[..., Rig], tmp_path: Path
) -> None:
    """Review finding 4 (gate 2): the window's start-time check (``create_parents=False``)
    and the Settings dialog's checks coalesce only among themselves, and every answer names
    the text it was asked for (``CacheDirCheck.requested``), so neither caller loses its
    answer or takes the other's."""
    rig = make()
    checks: list[object] = []
    rig.plots.cacheDirChecked.connect(checks.append)
    stored = tmp_path / "stored"
    stored.mkdir()
    rig.plots.check_cache_dir(str(stored), create_parents=False)  # the window, at start
    rig.plots.check_cache_dir(str(tmp_path / "first"))  # the user, meanwhile
    rig.plots.check_cache_dir(str(tmp_path / "second"))  # replaces the user's first only
    rig.run()
    got = sorted((c.requested, c.path) for c in checks)  # type: ignore[attr-defined]
    assert got == sorted([
        (str(stored), os.path.realpath(stored)),
        (str(tmp_path / "second"), os.path.realpath(tmp_path / "second")),
    ])  # fmt: skip
    assert not (tmp_path / "first").exists()
    # gate 3, review finding 4: each answer carries its own create_parents, so a start-time
    # answer and a user's answer of the same text are told apart too
    flags = {c.requested: c.create_parents for c in checks}  # type: ignore[attr-defined]
    assert flags == {str(stored): False, str(tmp_path / "second"): True}
    checks.clear()
    rig.plots.check_cache_dir(str(stored), create_parents=False)
    rig.plots.check_cache_dir(str(stored))
    rig.run()
    assert sorted(c.create_parents for c in checks) == [False, True]  # type: ignore[attr-defined]
    assert {c.requested for c in checks} == {str(stored)}  # type: ignore[attr-defined]
    assert rig.failures() == []


def test_set_cache_root_moves_the_cache_and_clears_the_old_root(
    make: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    """Contract 3.5.3: ``set_cache_root`` submits ``job_plot_set_root``, then the old root's
    ``clear_root`` (its committed file deleted, the empty folder removed), the old root is a
    former root, ``cacheInfo`` answers ``set_root`` then ``clear_root`` (the bytes freed), and
    later opens and scans use the new root. The same root again does nothing."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(io_scan_max_bytes=0, cache_root=old)
    assert rig.cache_root == old
    fid = rig.open_file(big_table)
    rig.plot(fid, [VALUE])
    first = last_result(rig)
    assert first.cache_path is not None
    committed = Path(first.cache_path)
    assert committed.parent == old
    size = committed.stat().st_size
    new = tmp_path / "moved" / "pyramids"
    rig.plots.set_cache_root(new)
    assert rig.plots.former_roots() == (old,)
    rig.run()
    assert not committed.exists()
    assert not old.exists()
    assert rig.contexts[0].cache_root == new
    infos = cache_infos(rig)
    assert [i.op for i in infos] == ["set_root", "clear_root"]
    assert (infos[0].nbytes, infos[0].files) == (0, 0)
    assert infos[1].freed == size
    labels = rig.labels()  # (labels keep the end of a long path)
    root_at = next(i for i, t in enumerate(labels) if t.startswith("plot cache root "))
    clear_at = next(i for i, t in enumerate(labels) if t.startswith("plot cache clear "))
    assert root_at < clear_at
    assert labels[clear_at].endswith(str(old)[-40:])
    req = rig.plot(fid, [VALUE])
    opened = rig.opened(req.gen)
    assert opened.flow == "worker_scan"  # a miss: the new folder is empty
    assert opened.cache_dir == str(new)
    spec = rig.scans()[-1].spec
    assert isinstance(spec, ScanSpec)
    assert spec.cache_dir == str(new)
    again = last_result(rig)
    assert again.cache_path is not None
    assert Path(again.cache_path).parent == new
    assert Path(again.cache_path).exists()
    before = len(rig.io.trace())
    rig.plots.set_cache_root(Path(str(new) + os.sep))
    rig.plots.set_cache_root(new)
    rig.run()
    assert len(rig.io.trace()) == before
    with pytest.raises(ValueError, match="absolute"):
        rig.plots.set_cache_root(Path("relative"))
    assert rig.failures() == []


def test_a_root_chosen_again_is_not_cleared(
    make: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    """A → B → A before the I/O thread runs: ``set_root`` coalesces to A, A's files stay, B
    becomes the one former root; a later move clears every root left since the last answer."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(io_scan_max_bytes=0, cache_root=old)
    fid = rig.open_file(big_table)
    rig.plot(fid, [VALUE])
    result = last_result(rig)
    assert result.cache_path is not None
    kept = Path(result.cache_path)
    other = tmp_path / "other" / "pyramids"
    rig.plots.set_cache_root(other)
    rig.plots.set_cache_root(old)
    assert rig.plots.former_roots() == (other,)
    rig.run()
    assert kept.exists()
    assert rig.contexts[0].cache_root == old
    third = tmp_path / "third" / "pyramids"
    fourth = tmp_path / "fourth" / "pyramids"
    rig.plots.set_cache_root(third)
    rig.plots.set_cache_root(fourth)  # set_root(third) coalesces: both left roots are cleared
    rig.run()
    assert not kept.exists()
    assert rig.contexts[0].cache_root == fourth
    assert rig.plots.former_roots() == (other, old, third)
    cleared = [label for label in rig.labels() if label.startswith("plot cache clear ")]
    assert len(cleared) == 3  # (labels keep the end of a long path)
    for folder in (other, old, third):
        assert sum(label.endswith(str(folder)[-40:]) for label in cleared) == 1, folder
    files = sorted(fourth.iterdir()) if fourth.exists() else []
    rig.plots.set_cache_root(None)  # the disk cache off: nothing is cleared, nothing former
    rig.run()
    assert context_root(rig) is None
    assert rig.plots.former_roots() == (other, old, third)
    assert (sorted(fourth.iterdir()) if fourth.exists() else []) == files
    rig.plots.set_cache_root(fourth)  # on again from None: nothing to clear
    rig.run()
    assert rig.contexts[0].cache_root == fourth
    assert rig.plots.former_roots() == (other, old, third)


def test_a_scan_committed_into_a_former_root_is_deleted(
    make: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    """Rule 72: the worker's scan was submitted with the old folder; it commits there after the
    move, so the service deletes that file (``op="drop"``, keyed per path) and delivers the
    result without its ``cache_path``; the folder goes once empty."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(io_scan_max_bytes=0, cache_root=old)
    fid = rig.open_file(big_table)
    req = rig.plot(fid, [VALUE], run=False)
    rig.io.run_pending()  # the open answers: the SCAN waits in the worker's queue
    (scan,) = rig.scans()
    assert cast(ScanSpec, scan.spec).cache_dir == str(old)
    new = tmp_path / "moved" / "pyramids"
    rig.plots.set_cache_root(new)
    rig.io.run_pending()  # set_root, clear_root (nothing there yet)
    rig.run()  # the scan commits into the former folder; the service drops it
    final = next(u for u in reversed(rig.updates()) if u.result is not None)
    assert final.gen == req.gen
    assert final.result is not None
    assert final.result.cache_path is None
    assert final.phase == "complete"
    assert not old.exists()
    assert any(label.startswith("plot cache drop ") for label in rig.labels())
    st = rig.plots._views[VIEW]
    assert st.cache_paths == set()
    assert cache_infos(rig)[-1].op == "clear_root"  # drops are silent
    assert rig.failures() == []


def test_a_scan_opened_before_the_move_writes_into_the_new_root(
    make: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    """An open that ran before the move names the old folder; its worker scan is submitted
    after the move, so it writes into the new root instead (``retarget_spec``)."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(io_scan_max_bytes=0, cache_root=old)
    fid = rig.open_file(big_table)
    rig.plot(fid, [VALUE], run=False)
    new = tmp_path / "moved" / "pyramids"
    rig.plots.set_cache_root(new)  # queued after the open: the open still sees the old root
    rig.run()
    (scan,) = rig.scans()
    spec = cast(ScanSpec, scan.spec)
    assert spec.cache_dir == str(new)
    assert spec.cache_final is not None
    assert Path(spec.cache_final).parent == new
    result = last_result(rig)
    assert result.cache_path == spec.cache_final
    assert Path(spec.cache_final).exists()
    assert not old.exists()


def test_a_former_roots_view_falls_back_and_rescans_on_zoom(
    make: Callable[..., Rig], series: Path, tmp_path: Path
) -> None:
    """M4's Clear Cache fallback for former roots (3.5.3, Minor 10): the view forgets the old
    folder's file at once; the next view request naming it gets it in ``dropped_paths`` and is
    refined by the worker (``M4_RANGE``), as after Clear Cache."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(cache_root=old)
    fid = rig.open_file(series)
    rig.plot(fid, [ColumnRef("/series_1e9")])
    req = rig.plot(fid, [ColumnRef("/series_1e9")])
    opened = rig.opened(req.gen)
    assert opened.flow == "cached"
    path = opened.ys[0].cache_path
    assert path is not None
    st = rig.plots._views[VIEW]
    assert path in st.cache_paths
    rig.plots.set_cache_root(tmp_path / "moved" / "pyramids")
    assert st.cache_paths == set()
    rig.run()
    assert not Path(path).exists()
    ranges = len([r for r in rig.worker.requests if r.op == WOp.M4_RANGE])
    rig.plots.request_view(view_request(opened, 0.0, SERIES_N / 2, seq=1, cache=True))
    rig.run()
    views = cast(list[ViewResult], rig.of("viewReady"))
    assert views[0].dropped_paths == (path,)
    assert not views[0].served
    assert len([r for r in rig.worker.requests if r.op == WOp.M4_RANGE]) == ranges + 1
    assert views[-1].exact
    assert views[-1].served


def test_a_lower_cap_evicts_at_once(make: Callable[..., Rig], big_table: Path) -> None:
    """3.5.3: ``set_cache_cap`` also submits ``job_plot_cache(op="evict")``: a lower cap
    frees disk now (``cacheInfo`` with ``op="evict"``)."""
    rig = make(io_scan_max_bytes=0)
    fid = rig.open_file(big_table)
    rig.plot(fid, [VALUE])
    result = last_result(rig)
    assert result.cache_path is not None
    size = Path(result.cache_path).stat().st_size
    rig.plots.set_cache_cap(size)  # fits: nothing evicted
    rig.run()
    assert cache_infos(rig)[-1].op == "evict"
    assert cache_infos(rig)[-1].freed == 0
    rig.plots.set_cache_cap(size - 1)
    rig.run()
    evicted = cache_infos(rig)[-1]
    assert (evicted.op, evicted.freed, evicted.files) == ("evict", size, 0)
    assert not Path(result.cache_path).exists()


def test_the_cache_jobs_coalescing_keys(make: Callable[..., Rig], tmp_path: Path) -> None:
    """3.5.3: drops are keyed per path and clear_roots per root (none is coalesced away);
    ``set_root`` and the folder check coalesce to the latest."""
    from tinyh5.services.plot_cache import CacheKey

    rig = make(cache_root=tmp_path / "cache0" / "pyramids")
    former = tmp_path / "former" / "pyramids"
    former.mkdir(parents=True)
    files = []
    for k in range(3):
        path = former / CacheKey("/x.h5", 1, 2, "/d", f"c{k}", "<f8", (5,)).name()
        path.write_bytes(b"\0" * 10)
        files.append(path)
    for path in files[:2]:
        rig.plots._drop(str(path))
    rig.plots._drop(str(files[0]))  # the same path again: coalesced with the first
    rig.run()
    assert [p.exists() for p in files] == [False, False, True]
    drops = [t for t in rig.labels() if t.startswith("plot cache drop ")]
    assert len(drops) == 2
    roots = [tmp_path / f"r{k}" / "pyramids" for k in range(3)]
    for root in roots:
        rig.plots.set_cache_root(root)
    rig.run()
    sets = [t for t in rig.labels() if t.startswith("plot cache root ")]
    clears = [t for t in rig.labels() if t.startswith("plot cache clear ")]
    assert len(sets) == 1  # coalesced to the latest
    assert len(clears) == 3  # cache0, r0, r1: one each
    assert context_root(rig) == roots[-1]

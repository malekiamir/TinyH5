"""Milestone 5b, W1-D with the real worker (contract 9 row W1-D "Must test", 3.5.3, 4.1.5): a
thread-mode ``IoService`` and a spawned worker child.

* A worker scan that commits into a cache folder the plot service left meanwhile has its file
  deleted (``job_plot_cache(op="drop")``, rule 72); the old folder is gone.
* A plot and the column statistics of ``b2`` (element 1 of ``values_block_1`` of
  ``/variants/blocks_table/table``, through ``ColumnRef.element``) equal NumPy over h5py; the
  worker's exact view (``M4_RANGE``) of an element, a time element included, equals the I/O
  thread's raw view, so the child describes an element with the dataset's attributes.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from PySide6.QtCore import QTimer
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.guard import allow_direct_reads
from tinyh5.core import decimate as dm
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services import plot_jobs as pj
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext, job_open
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import (
    ColumnRef,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    RangeSpec,
    ScanResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.requests import CancelToken, Continue, Generations, Priority, ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import STATS_VIEW, StatsRequest, StatsUpdate
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp, WReply

pytestmark = pytest.mark.gui

WAIT_MS = 120_000
VIEW: ViewKey = ("plot", 0)
GRID = dm.PixelGrid(58.0, 1141.0)
BLOCKS = "/variants/blocks_table/table"
B2 = ColumnRef(BLOCKS, ("values_block_1",), element=1, name="b2")


@dataclass
class Live:
    qtbot: QtBot
    budget: MemoryBudget
    io: IoService
    worker: WorkerClient
    browse: BrowseService
    plots: PlotService
    stats: StatsService
    root: Path
    updates: list[PlotUpdate] = field(default_factory=list)
    opened: list[PlotOpened] = field(default_factory=list)
    stats_updates: list[StatsUpdate] = field(default_factory=list)

    def open(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id

    def plot(self, file_id: int, ref: ColumnRef) -> PlotRequest:
        gen = self.plots.bump(VIEW)
        req = PlotRequest(
            VIEW, gen, file_id, (ref,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB
        )
        self.plots.open(req)
        return req

    def result(self, gen: int) -> ScanResult:
        def done() -> bool:
            return any(u.gen == gen and u.result is not None for u in self.updates)

        self.qtbot.waitUntil(done, timeout=WAIT_MS)
        found = [u.result for u in self.updates if u.gen == gen and u.result is not None]
        assert found[-1] is not None
        return found[-1]


@pytest.fixture
def make_live(qtbot: QtBot, tmp_path: Path) -> Iterator[Callable[..., Live]]:
    made: list[tuple[Live, StatProbe, TaskRegistry]] = []

    def make() -> Live:
        budget = MemoryBudget(512 * MiB)
        probe = StatProbe(timeout_s=2.0)
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context() -> IoContext:
            ctx = IoContext(budget, stat_probe=probe, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0  # decisions must not depend on this Mac's free disk
            return ctx

        io = IoService(context, mode="thread", check_payloads=True)
        worker = WorkerClient(budget)
        worker.start()
        tasks = TaskRegistry()
        browse = BrowseService(io, worker, tasks, budget, probe)
        settings = Settings(tmp_path / f"settings{len(made)}.ini")
        common: dict[str, Any] = {
            "io_scan_max_bytes": 0,  # every scan goes to the worker
            "min_cache_s": 0.0,
            "cache_root": root,
        }
        plots = PlotService(io, worker, browse, tasks, budget, settings, **common)
        stats = StatsService(io, worker, browse, tasks, budget, settings, **common)
        live = Live(qtbot, budget, io, worker, browse, plots, stats, root)
        plots.updated.connect(live.updates.append)
        plots.opened.connect(live.opened.append)
        stats.updated.connect(live.stats_updates.append)
        made.append((live, probe, tasks))
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        return live

    try:
        yield make
    finally:
        for live, probe, tasks in made:
            live.stats.shutdown()
            live.plots.shutdown()
            assert live.browse.shutdown(2.0) is True
            live.worker.close()
            probe.close()
            assert len(tasks) == 0
            live.plots.deleteLater()
            live.stats.deleteLater()


def blocks_values(path: Path, member: str, element: int) -> NDArray[Any]:
    with h5py.File(path, "r") as f, allow_direct_reads():
        out: NDArray[Any] = np.ascontiguousarray(f[BLOCKS][member][:, element])
    return out


def test_a_real_worker_scan_committed_into_a_former_root_is_deleted(
    make_live: Callable[..., Live], fixtures: FixtureStore, tmp_path: Path
) -> None:
    """``/series_1e9``: the worker's scan was submitted with the old folder; the move happens
    while it runs; its commit lands in the old folder and is deleted by the plot service; the
    old folder is gone and the new one holds nothing."""
    live = make_live()
    fid = live.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    new = tmp_path / "moved" / "pyramids"
    moved: list[bool] = []

    def move(opened: PlotOpened) -> None:
        assert opened.flow == "worker_scan"
        assert opened.cache_dir == str(live.root)

        def later() -> None:  # after _on_opened submitted the SCAN with the old folder
            live.plots.set_cache_root(new)
            live.stats.set_cache_root(new)
            moved.append(True)

        QTimer.singleShot(0, later)

    live.plots.opened.connect(move)
    req = live.plot(fid, ColumnRef("/series_1e9"))
    result = live.result(req.gen)
    assert moved == [True]
    assert result.cache_path is None  # delivered without the dropped file
    live.qtbot.waitUntil(lambda: not live.root.exists(), timeout=WAIT_MS)
    assert any(t.label.startswith("plot cache drop ") for t in live.io.trace())
    assert live.plots.former_roots() == (live.root,)
    assert not new.exists() or not any(new.iterdir())
    assert not list(tmp_path.rglob("*.tmp.*"))


def test_real_worker_plot_and_statistics_of_a_values_block_element(
    make_live: Callable[..., Live], fixtures: FixtureStore
) -> None:
    """Gate 1 (g), W1-D's side: ``b2`` plotted (worker scan, its cache file, an exact view)
    and its statistics (from that cache file) equal NumPy; the series is labelled "b2"."""
    live = make_live()
    path = fixtures.path("pandas_store", "pandas_store.h5")
    values = blocks_values(path, "values_block_1", 1)
    n = len(values)
    fid = live.open(path)
    req = live.plot(fid, B2)
    result = live.result(req.gen)
    opened = live.opened[-1]
    (info,) = opened.ys
    assert (opened.flow, info.reason, info.axis.title) == ("worker_scan", None, "b2")
    assert B2.label([info.column]) == "b2"
    stats = result.stats[0]
    assert stats.exact
    assert stats.n_finite == int(np.isfinite(values).sum())
    assert (stats.min, stats.max) == (float(np.nanmin(values)), float(np.nanmax(values)))
    assert stats.mean is not None
    assert np.isclose(stats.mean, float(np.nanmean(values)), rtol=1e-12, atol=1e-12)
    assert result.cache_path is not None
    assert Path(result.cache_path).parent == live.root
    views: list[ViewResult] = []
    live.plots.viewReady.connect(views.append)
    view = ViewRequest(
        VIEW, req.gen, 1, fid, (B2,), None, 0.0, float(n), 0, n, GRID, (dm.top_level(n) + 1,),
        (None,),
    )  # fmt: skip
    live.plots.request_view(view)
    live.qtbot.waitUntil(lambda: any(v.exact for v in views), timeout=WAIT_MS)
    exact = next(v for v in views if v.exact)
    pts = exact.points[0]
    assert pts.rows.shape[0] > 0
    assert np.array_equal(pts.values, values[pts.rows])
    gen = live.stats.bump(STATS_VIEW)
    live.stats.request(StatsRequest(STATS_VIEW, gen, fid, (B2,), ("b2",), 0))

    def exact_stats() -> bool:
        return any(u.gen == gen and u.columns[0].phase == "exact" for u in live.stats_updates)

    live.qtbot.waitUntil(exact_stats, timeout=WAIT_MS)
    col = next(u for u in live.stats_updates if u.gen == gen and u.columns[0].phase == "exact")
    got = col.columns[0].stats
    assert got is not None
    assert got.exact
    assert (got.n_finite, got.min, got.max) == (stats.n_finite, stats.min, stats.max)
    assert got.mean == stats.mean


@pytest.mark.parametrize(
    ("member", "element"), [("values_block_1", 1), ("values_block_3", 0), ("values_block_4", 0)]
)
def test_the_workers_exact_view_of_an_element_equals_the_io_threads(
    make_live: Callable[..., Live], fixtures: FixtureStore, member: str, element: int
) -> None:
    """``M4_RANGE`` in the child resolves an element ref with the dataset's convention
    attributes (a pandas time element keeps its time axis and its origin), so its points equal
    the I/O thread's raw view of the same range (``job_plot_view`` in process)."""
    live = make_live()
    path = fixtures.path("pandas_store", "pandas_store.h5")
    fid = live.open(path)
    ref = ColumnRef(BLOCKS, (member,), element=element)
    n = len(blocks_values(path, member, element))
    x0, x1 = 100.0, float(n - 50)
    i0, i1 = 100, n - 50
    budget = MemoryBudget(256 * MiB)
    ctx = IoContext(budget)
    token = CancelToken(Generations(), VIEW, 0)
    try:
        job_open(ctx, token, file_id=1, path=str(path))
        req = PlotRequest(VIEW, 0, 1, (ref,), None, "line", 1200, 800, GRID, 200_000, 8 * MiB)
        job: Callable[..., object] = functools.partial(pj.job_plot_open, request=req)
        while isinstance(value := job(ctx, token), Continue):
            job = value.next_job
        assert isinstance(value, PlotOpened)
        assert value.ys[0].reason is None
        view = ViewRequest(VIEW, 0, 1, 1, (ref,), None, x0, x1, i0, i1, GRID, (1,), (None,))
        job = functools.partial(pj.job_plot_view, request=view)
        while isinstance(value := job(ctx, token), Continue):
            job = value.next_job
        assert isinstance(value, ViewResult)
        assert value.exact
        local = value.points[0]
    finally:
        ctx.close_all()
    opened_file = live.browse.file_info(fid)
    assert opened_file is not None
    replies: list[WReply] = []
    spec = RangeSpec(VIEW, 0, 1, BLOCKS, (ref,), None, x0, x1, i0, i1, GRID)
    live.worker.submit(
        WOp.M4_RANGE,
        file_path=opened_file.path,
        file_key=opened_file.file_key,
        spec=spec,
        priority=Priority.VISIBLE,
        on_reply=replies.append,
    )
    live.qtbot.waitUntil(lambda: bool(replies), timeout=WAIT_MS)
    (reply,) = replies
    assert reply.ok, reply.error
    assert isinstance(reply.value, ViewResult)
    remote = reply.value.points[0]
    assert np.array_equal(remote.rows, local.rows)
    assert np.array_equal(remote.values, local.values)
    assert np.array_equal(remote.y, local.y, equal_nan=True)
    assert np.array_equal(remote.x, local.x, equal_nan=True)

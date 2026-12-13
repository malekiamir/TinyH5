"""Gate 1 (g) of the Milestone 5b contract (section 9, 4.1.5, rule 65): W1-B's ``TableColumn`` of
``/variants/blocks_table`` column ``b2`` is turned by hand into W1-D's
``ColumnRef(source, member, element=sub, name)``. Through the real worker, it plots and gives
statistics equal to NumPy, labelled "b2".

W1-B's planner (``Slicer.table_plan``, the synthetic ``NodeInfo.sources``) and W1-D's
``ColumnRef.element`` / ``name`` meet here for the first time, with no ``services.tables`` in
between (that is W2-B's). A thread-mode ``IoService``, a spawned worker child, the real
``PlotService`` and ``StatsService``; every scan goes to the worker (``io_scan_max_bytes=0``) and
commits a cache file (``min_cache_s=0``). The cases try to break the join:

* the plan's ``TableColumn`` and the synthetic ``SourceRef`` give the same ref; it is one
  element (not the whole member, not ``b``), it refuses the target path, and it is labelled
  "b2" with and without column specs;
* ``b2`` through the worker: statistics first (a fresh worker scan writes the cache file), then
  the plot opens that file; then the worker's exact view; all equal NumPy over h5py and titled
  "b2";
* ``b`` and ``b2`` share one array member but never a cache file: a plot of ``b`` first, then
  ``b2``, rescans and keeps both files; statistics of both and a plot of both stay apart;
* every column of the plan at once (statistics: a, b, b2, c, the time element ``t_naive``, the
  duration ``d``, the text ``s``), each equal to NumPy or "not numeric", with the plan's names
  as axis titles; ``b2`` against the plan's index plots on a time X titled "index".
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.guard import allow_direct_reads
from tinyh5.core import decimate as dm
from tinyh5.core.adapters import TableColumn, TablePlan, table_target
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import open_file
from tinyh5.core.nodeinfo import NodeInfo, SourceRef
from tinyh5.core.slicer import Slicer
from tinyh5.core.stats import ColumnStats
from tinyh5.core.util import MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import (
    ColumnRef,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    ScanResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import (
    NOT_NUMERIC_TEXT,
    STATS_VIEW,
    ColumnStatsState,
    StatsRequest,
    StatsUpdate,
)
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient

pytestmark = pytest.mark.gui

WAIT_MS = 120_000
VIEW: ViewKey = ("plot", 0)
GRID = dm.PixelGrid(58.0, 1141.0)
GROUP = "/variants/blocks_table"
BLOCKS = "/variants/blocks_table/table"
NAT = np.iinfo(np.int64).min
UTC = " (UTC)"  # M4 5.3: every time axis title ends with it


# ------------------------------------------------------------------------------ the plan (W1-B)
@dataclass(frozen=True)
class Planned:
    plan: TablePlan
    info: NodeInfo  # the synthetic NodeInfo of the target ("table" part)

    def column(self, name: str) -> TableColumn:
        (found,) = [c for c in self.plan.columns if c.name == name]
        return found

    def source(self, name: str) -> SourceRef:
        i = [c.name for c in self.plan.columns].index(name)
        return self.info.sources[i]


@pytest.fixture(scope="module")
def planned(fixtures: FixtureStore) -> Iterator[Planned]:
    budget = MemoryBudget(256 * MiB)
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    slicer = Slicer(budget)
    try:
        plan = slicer.table_plan(handle, GROUP)
        info = slicer.info(handle, table_target(GROUP))
        yield Planned(plan, info)
    finally:
        slicer.close()
        handle.close()


def ref_of(column: TableColumn) -> ColumnRef:
    """Gate 1 (g)'s conversion by hand: ``ColumnRef(source, member, element=sub, name)``."""
    return ColumnRef(column.source, column.member, element=column.sub, name=column.name)


def ref_of_source(source: SourceRef, name: str) -> ColumnRef:
    """The same from the synthetic NodeInfo's ``SourceRef`` (4.2.6's ``column_ref`` recipe)."""
    return ColumnRef(
        source.path, source.member, source.axis, source.index, element=source.sub, name=name
    )


def index_ref(plan: TablePlan) -> ColumnRef:
    index = plan.index
    assert index is not None
    assert index.sub is None
    return ColumnRef(index.source, index.member, name=plan.index_name)


def values_of(path: Path, column: TableColumn) -> NDArray[Any]:
    """The column's stored values read with h5py (the oracle)."""
    with h5py.File(path, "r") as f, allow_direct_reads():
        field_values = f[column.source][column.member[0]]
        out = field_values if column.sub is None else field_values[:, column.sub]
        return np.ascontiguousarray(out)


def check_stats(got: ColumnStats | None, values: NDArray[Any], *, time_like: bool) -> None:
    """``got`` is the exact statistics of ``values`` (ColumnStats' rules: NaT counts as NaN for
    int64 times; integer extremes are exact Python ints; population std)."""
    assert got is not None
    assert got.exact
    assert got.rows == got.scanned_rows == len(values)
    if values.dtype.kind == "f":
        finite = values[np.isfinite(values)].astype(np.float64)
        n_nan = int(np.isnan(values).sum())
        lo: float | int = float(values[np.isfinite(values)].min())
        hi: float | int = float(values[np.isfinite(values)].max())
    else:
        keep = values != NAT if time_like else np.ones(len(values), dtype=bool)
        finite = values[keep].astype(np.float64)
        n_nan = int((~keep).sum())
        lo, hi = int(values[keep].min()), int(values[keep].max())
    assert (got.n_finite, got.n_nan, got.n_posinf, got.n_neginf) == (len(finite), n_nan, 0, 0)
    assert (got.min, got.max) == (lo, hi)
    assert type(got.min) is type(lo)
    assert got.mean is not None
    assert got.std is not None
    assert np.isclose(got.mean, float(np.mean(finite)), rtol=1e-12, atol=1e-12)
    assert np.isclose(got.std, float(np.std(finite)), rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------------------ the services
@dataclass
class Live:
    qtbot: QtBot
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

    def plot(self, file_id: int, ys: tuple[ColumnRef, ...], x: ColumnRef | None = None) -> int:
        gen = self.plots.bump(VIEW)
        self.plots.open(
            PlotRequest(VIEW, gen, file_id, ys, x, "line", 1200, 800, GRID, 200_000, 8 * MiB)
        )
        return gen

    def opened_of(self, gen: int) -> PlotOpened:
        self.qtbot.waitUntil(lambda: any(o.gen == gen for o in self.opened), timeout=WAIT_MS)
        return next(o for o in self.opened if o.gen == gen)

    def result(self, gen: int) -> ScanResult:
        def done() -> bool:
            return any(u.gen == gen and u.result is not None for u in self.updates)

        self.qtbot.waitUntil(done, timeout=WAIT_MS)
        found = [u.result for u in self.updates if u.gen == gen and u.result is not None]
        assert found[-1] is not None
        return found[-1]

    def statistics(
        self, file_id: int, refs: tuple[ColumnRef, ...], labels: tuple[str, ...]
    ) -> tuple[ColumnStatsState, ...]:
        gen = self.stats.bump(STATS_VIEW)
        self.stats.request(StatsRequest(STATS_VIEW, gen, file_id, refs, labels, 0))
        settled = ("exact", "not_numeric", "failed", "unavailable", "stopped")

        def done() -> bool:
            return any(
                u.gen == gen and all(c.phase in settled for c in u.columns)
                for u in self.stats_updates
            )

        self.qtbot.waitUntil(done, timeout=WAIT_MS)
        final = next(
            u
            for u in self.stats_updates
            if u.gen == gen and all(c.phase in settled for c in u.columns)
        )
        return final.columns

    def cache_files(self) -> list[Path]:
        return sorted(self.root.glob("*.pyr")) if self.root.is_dir() else []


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
        live = Live(qtbot, io, worker, browse, plots, stats, root)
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


# ------------------------------------------------------------------------------ tests
def test_the_plans_b2_becomes_one_element_ref_named_b2(planned: Planned) -> None:
    col = planned.column("b2")
    assert (col.source, col.member, col.sub, col.axis) == (BLOCKS, ("values_block_1",), 1, 0)
    assert (col.hint, col.refused, col.categories) == (None, None, None)
    ref = ref_of(col)
    from_source = ref_of_source(planned.source("b2"), col.name)
    assert ref == from_source
    assert hash(ref) == hash(from_source)
    assert ref.cache_column() == from_source.cache_column()
    assert ref == ColumnRef(BLOCKS, ("values_block_1",), element=1)  # name outside equality
    b = ref_of(planned.column("b"))
    whole = ColumnRef(BLOCKS, ("values_block_1",))
    assert len({ref, b, whole}) == 3
    assert len({ref.cache_column(), b.cache_column(), whole.cache_column()}) == 3
    assert ref.label() == "b2"
    assert ref.label(()) == "b2"
    assert ColumnRef(BLOCKS, ("values_block_1",), element=1).label() == "values_block_1[1]"
    with pytest.raises(ValueError, match="NUL"):
        ColumnRef(planned.info.path, element=1, name="b2")  # the target never reaches a plot
    with pytest.raises(ValueError, match="NUL"):
        ColumnRef(table_target(GROUP), col.member, element=col.sub, name=col.name)


def test_b2_statistics_then_plot_through_the_real_worker_equal_numpy(
    make_live: Callable[..., Live], fixtures: FixtureStore, planned: Planned
) -> None:
    """Statistics first: a fresh worker scan computes them and writes the cache file; the plot
    then opens that file (flow A); the worker's exact view gives the stored values."""
    path = fixtures.path("pandas_store", "pandas_store.h5")
    col = planned.column("b2")
    ref = ref_of(col)
    values = values_of(path, col)
    assert values.dtype == np.float64
    live = make_live()
    fid = live.open(path)

    (state,) = live.statistics(fid, (ref,), (col.name,))
    assert state.phase == "exact", state
    assert state.label == "b2"
    assert state.axis is not None
    assert (state.axis.kind, state.axis.title) == ("number", "b2")
    check_stats(state.stats, values, time_like=False)
    (committed,) = live.cache_files()  # the statistics' worker scan wrote b2's file

    gen = live.plot(fid, (ref,))
    opened = live.opened_of(gen)
    (info,) = opened.ys
    assert (opened.flow, info.reason, info.axis.title) == ("cached", None, "b2")
    assert info.cache_path == str(committed)
    assert info.ref.label([info.column]) == "b2"
    assert info.n == len(values) == planned.plan.rows
    check_stats(opened.stats[0], values, time_like=False)

    views: list[ViewResult] = []
    live.plots.viewReady.connect(views.append)
    n = len(values)
    levels = (dm.top_level(n) + 1,)
    request = ViewRequest(
        VIEW, gen, 1, fid, (ref,), None, 0.0, float(n), 0, n, GRID, levels, (None,)
    )
    live.plots.request_view(request)
    live.qtbot.waitUntil(lambda: any(v.exact for v in views), timeout=WAIT_MS)
    exact = next(v for v in views if v.exact)
    pts = exact.points[0]
    assert pts.rows.shape[0] > 0
    assert np.array_equal(pts.values, values[pts.rows])
    assert not np.array_equal(values, values_of(path, planned.column("b")))


def test_b_and_b2_never_share_a_cache_file(
    make_live: Callable[..., Live], fixtures: FixtureStore, planned: Planned
) -> None:
    """One array member, two elements: ``|element=i`` keeps their cache keys apart, so ``b2``
    after ``b`` is a new worker scan (not ``b``'s file), its commit does not replace ``b``'s
    file as "another version of the column", and statistics and a plot of both stay apart."""
    path = fixtures.path("pandas_store", "pandas_store.h5")
    b_col, b2_col = planned.column("b"), planned.column("b2")
    b, b2 = ref_of(b_col), ref_of(b2_col)
    b_values, b2_values = values_of(path, b_col), values_of(path, b2_col)
    live = make_live()
    fid = live.open(path)

    gen_b = live.plot(fid, (b,))
    assert live.opened_of(gen_b).flow == "worker_scan"
    result_b = live.result(gen_b)
    check_stats(result_b.stats[0], b_values, time_like=False)
    assert result_b.cache_path is not None
    b_file = Path(result_b.cache_path)

    gen_b2 = live.plot(fid, (b2,))
    opened_b2 = live.opened_of(gen_b2)
    assert opened_b2.flow == "worker_scan", "b2 opened b's cache file"
    assert opened_b2.ys[0].cache_path is None
    assert opened_b2.ys[0].axis.title == "b2"
    result_b2 = live.result(gen_b2)
    check_stats(result_b2.stats[0], b2_values, time_like=False)
    assert result_b2.cache_path is not None
    b2_file = Path(result_b2.cache_path)
    assert b2_file != b_file
    assert b2_file.name[:16] != b_file.name[:16]  # different columns, not versions of one
    assert b_file.is_file()
    assert b2_file.is_file()
    assert live.cache_files() == sorted([b_file, b2_file])

    states = live.statistics(fid, (b2, b), ("b2", "b"))
    assert [s.phase for s in states] == ["exact", "exact"]
    assert [s.axis.title if s.axis else None for s in states] == ["b2", "b"]
    check_stats(states[0].stats, b2_values, time_like=False)
    check_stats(states[1].stats, b_values, time_like=False)

    gen_both = live.plot(fid, (b2, b))
    both = live.opened_of(gen_both)
    assert [s.axis.title for s in both.ys] == ["b2", "b"]
    assert [s.cache_path for s in both.ys] == [str(b2_file), str(b_file)]
    assert both.ys[0].ref.label([both.ys[0].column]) == "b2"
    check_stats(both.stats[0], b2_values, time_like=False)
    check_stats(both.stats[1], b_values, time_like=False)


def test_every_column_of_the_plan_through_the_real_worker(
    make_live: Callable[..., Live], fixtures: FixtureStore, planned: Planned
) -> None:
    """All seven columns in one statistics request (one worker scan of ``table`` reading six
    members, two elements of one of them): each equals NumPy, the time element and the
    duration keep their kinds from the ``<member>_dtype`` hints, the text element is "not
    numeric", and every axis is titled with the plan's name (time axes add " (UTC)", M4 5.3).
    Then ``b2`` against the plan's index: a time X titled "index (UTC)"."""
    path = fixtures.path("pandas_store", "pandas_store.h5")
    plan = planned.plan
    assert [c.name for c in plan.columns] == ["a", "b", "b2", "c", "t_naive", "d", "s"]
    refs = tuple(ref_of(c) for c in plan.columns)
    assert all(r.element is not None for r in refs)
    live = make_live()
    fid = live.open(path)

    states = live.statistics(fid, refs, tuple(c.name for c in plan.columns))
    kinds = {"a": "integer", "b": "number", "b2": "number", "c": "number", "t_naive": "time",
             "d": "duration"}  # fmt: skip
    for col, state in zip(plan.columns, states, strict=True):
        if col.name == "s":
            assert (state.phase, state.reason, state.stats) == ("not_numeric", NOT_NUMERIC_TEXT,
                                                               None)  # fmt: skip
            continue
        assert state.phase == "exact", (col.name, state)
        assert state.axis is not None
        title = col.name + UTC if kinds[col.name] == "time" else col.name  # M4 5.3
        assert (state.axis.kind, state.axis.title) == (kinds[col.name], title)
        check_stats(state.stats, values_of(path, col), time_like=col.hint is not None)

    b2_col = planned.column("b2")
    b2_values = values_of(path, b2_col)
    x = index_ref(plan)
    index_values = values_of(path, plan.index) if plan.index is not None else None
    assert index_values is not None
    gen = live.plot(fid, (ref_of(b2_col),), x)
    opened = live.opened_of(gen)
    # the statistics' one scan cached only its first column (M4's rule), so this is a scan
    assert opened.flow == "worker_scan"
    assert opened.x is not None
    assert (opened.x.axis.kind, opened.x.axis.title, opened.x.reason) == (
        "time",
        "index" + UTC,  # 8.2's "titled 'index'" plus M4 5.3's suffix of every time axis
        None,
    )
    assert opened.ys[0].axis.title == "b2"
    assert opened.ys[0].reason is None
    result = live.result(gen)
    check_stats(result.stats[0], b2_values, time_like=False)  # refs: ys, then x
    check_stats(result.stats[1], index_values, time_like=True)
    assert result.monotonic == "increasing"  # the X: the frame's index, minutes apart

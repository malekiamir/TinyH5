"""Gate 2 (f) of the Milestone 5b contract (section 9, gate duties after wave 2; rule 65, 3.6.4).

Every plottable column of every pandas target, with its ``ColumnRef`` built by W2-B's
``services.tables.column_ref`` (and the X by ``scale_ref``) from the column specs the real
``GridService`` delivers for the target, is opened by the real ``PlotService`` (thread mode: a
threaded ``IoService`` doing real I/O and a spawned worker child): no ``ScanSpec`` (and no
other worker request) holds a NUL, every ``SeriesInfo`` is labelled with the table's column
name (legend text and axis title, the index's name on X), and values-block elements are plotted:
their statistics and their exact view equal the oracle's stored values.

The oracle is gate 1 (b)'s (``tests/core/test_m5b_g1_b.py``), independent of the planner.

Adversarial parts:

* both scan routes: the worker (``io_scan_max_bytes=0``, every scan a ``WOp.SCAN`` writing a
  cache file) and the default route (small tables scan on the I/O thread);
* all plottable columns of a key in one plot (up to ``MAX_SERIES`` per plot): fixed frames mix
  2-D block column refs of several blocks, table formats mix plain fields with several
  elements of one array member (one scan of one source with ``b`` and ``b2`` side by side);
* the grid's column kind and the plot's axis kind agree (a pandas time column plots on a time
  axis, a duration on a duration axis), and the plot never refuses a column the grid calls
  plottable;
* a reopen of the same plot (flow "cached" for the worker route): the names survive the
  cache-file path too;
* the modified copy of gate 2 (c) (a block stored transposed, a 1-D block, big-endian blocks
  and compounds, gzip one column per chunk, permuted names, empty tables): its refs address
  the source as stored (``SourceRef.axis`` 1 for the transposed block) and plot its values;
* a table without rows (``/variants/empty_fixed``: pandas keeps ``(1, 1)`` placeholder blocks
  whose ``shape`` attribute holds the 0): no ref may read the placeholder, so the plot shows
  no value and the statistics count no row (or ``column_ref`` offers nothing to plot);
* statistics (``StatsService``, the same refs, rule 65 and 3.6.4) of every pandas target are
  labelled with the table's names and equal the oracle.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  (the blosc2 filter of /table, for the h5py oracle)
import numpy as np
import pytest
from numpy.typing import NDArray
from pytestqt.qtbot import QtBot

from tests import guard
from tests.conftest import FixtureStore
from tests.core.test_m5b_g1_b import GROUPS, Oracle, build_oracles
from tests.services.test_m5b_g2_c import MODIFIED_KEYS, build_modified
from tinyh5.core import decimate as dm
from tinyh5.core.adapters import table_target
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.stats import ColumnStats
from tinyh5.core.util import MiB
from tinyh5.services import plot_axes, tables
from tinyh5.services import plot_service as plot_service_module
from tinyh5.services import stats_service as stats_service_module
from tinyh5.services.browse import BrowseService
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.grid_service import GridService
from tinyh5.services.grid_types import GridFailed, GridOpened
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_jobs import scan_specs as real_scan_specs
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import (
    MAX_SERIES,
    ColumnRef,
    PlotFailed,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    ScanResult,
    ScanSpec,
    SeriesInfo,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import STATS_MAX_COLUMNS, StatsRequest, StatsUpdate
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient

pytestmark = pytest.mark.gui

WAIT_MS = 120_000
PLOT_VIEW: ViewKey = ("plot", 0)
STATS_VIEW: ViewKey = ("stats", 0)
STATS_DONE = frozenset({"exact", "stopped", "failed", "unavailable", "not_numeric"})
GRID_VIEW: ViewKey = ("grid", 0)
GRID = dm.PixelGrid(58.0, 1141.0)
NAT = np.iinfo(np.int64).min
UTC = " (UTC)"  # M4 5.3: a time axis title ends with it
TIME_KINDS = frozenset({"pandas_datetime", "datetime64", "cf_time", "time64", "unix_time"})
DURATION_KINDS = frozenset({"pandas_timedelta", "timedelta64"})


# ============================================================================== oracles
@pytest.fixture(scope="module")
def store_path(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


@pytest.fixture(scope="module")
def oracles(store_path: Path) -> dict[str, Oracle]:
    return build_oracles(store_path, GROUPS)


@pytest.fixture(scope="module")
def modified(store_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_modified(store_path, tmp_path_factory.mktemp("g2f") / "pandas_store_mod.h5")


@pytest.fixture(scope="module")
def modified_oracles(modified: Path) -> dict[str, Oracle]:
    return build_oracles(modified, MODIFIED_KEYS)


# ============================================================================== NUL spies
def nul_paths(value: object, where: str = "", depth: int = 0) -> list[str]:
    """Every string (or bytes) inside ``value`` holding a NUL, with where it was found:
    dataclass fields, tuples, lists, dicts and partials are walked; arrays are skipped."""
    if depth > 12:
        return []
    if isinstance(value, str):
        return [f"{where}={value!r}"] if "\x00" in value else []
    if isinstance(value, bytes):
        return [f"{where}={value!r}"] if b"\x00" in value else []
    if isinstance(value, np.ndarray):
        return []
    found: list[str] = []
    if isinstance(value, functools.partial):
        found += nul_paths(value.args, f"{where}.args", depth + 1)
        found += nul_paths(value.keywords, f"{where}.keywords", depth + 1)
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            found += nul_paths(getattr(value, f.name, None), f"{where}.{f.name}", depth + 1)
    elif isinstance(value, dict):
        for k, v in value.items():
            found += nul_paths(k, f"{where}[key]", depth + 1)
            found += nul_paths(v, f"{where}[{k!r}]", depth + 1)
    elif isinstance(value, (tuple, list, frozenset, set)):
        for i, v in enumerate(value):
            found += nul_paths(v, f"{where}[{i}]", depth + 1)
    return found


@dataclass
class Spies:
    #: the specs ``plot_jobs.scan_specs`` planned for the plot and statistics services
    scan_specs: list[ScanSpec] = field(default_factory=list)
    #: every ScanSpec built in this process, on any thread (``__post_init__``)
    built: list[ScanSpec] = field(default_factory=list)
    worker_requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def assert_clean(self) -> None:
        assert self.built or not self.scan_specs, "the ScanSpec spy saw nothing"
        for spec in [*self.scan_specs, *self.built]:
            bad = nul_paths(spec, "ScanSpec")
            assert bad == [], bad
        for op, kwargs in self.worker_requests:
            if op in ("export", "read_cell", "cell", "read"):
                continue  # grid side: a table target is legal there (rule 64)
            bad = nul_paths({k: v for k, v in kwargs.items() if not callable(v)}, f"worker {op}")
            assert bad == [], bad


# ============================================================================== the services
@dataclass
class Live:
    qtbot: QtBot
    budget: MemoryBudget
    io: IoService
    worker: WorkerClient
    browse: BrowseService
    grid: GridService
    plots: PlotService
    stats: StatsService
    spies: Spies
    root: Path
    grid_opened: list[GridOpened] = field(default_factory=list)
    grid_failed: list[GridFailed] = field(default_factory=list)
    opened: list[PlotOpened] = field(default_factory=list)
    updates: list[PlotUpdate] = field(default_factory=list)
    failed: list[PlotFailed] = field(default_factory=list)
    views: list[ViewResult] = field(default_factory=list)
    stats_updates: list[StatsUpdate] = field(default_factory=list)
    _seq: int = 0

    def open_file(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id

    def grid_open(self, file_id: int, path: str) -> GridOpened:
        gen = self.grid.open(GRID_VIEW, file_id, path)

        def settled() -> bool:
            return any(o.gen == gen for o in self.grid_opened) or any(
                f.gen == gen for f in self.grid_failed
            )

        self.qtbot.waitUntil(settled, timeout=WAIT_MS)
        bad = [f.error.full_text() for f in self.grid_failed if f.gen == gen]
        assert bad == [], bad
        return next(o for o in self.grid_opened if o.gen == gen)

    def plot(self, file_id: int, ys: tuple[ColumnRef, ...], x: ColumnRef | None) -> int:
        gen = self.plots.bump(PLOT_VIEW)
        self.plots.open(
            PlotRequest(PLOT_VIEW, gen, file_id, ys, x, "line", 1200, 800, GRID, 200_000, 8 * MiB)
        )
        return gen

    def opened_of(self, gen: int) -> PlotOpened:
        def settled() -> bool:
            return any(o.gen == gen for o in self.opened) or any(f.gen == gen for f in self.failed)

        self.qtbot.waitUntil(settled, timeout=WAIT_MS)
        bad = [f"{f.op}: {f.error.full_text()}" for f in self.failed if f.gen == gen]
        assert bad == [], bad
        return next(o for o in self.opened if o.gen == gen)

    def complete(self, gen: int) -> list[ScanResult]:
        """Every scan result of ``gen`` once the plot's phase is complete."""

        def done() -> bool:
            failed = any(f.gen == gen for f in self.failed)
            return failed or any(u.gen == gen and u.phase == "complete" for u in self.updates)

        self.qtbot.waitUntil(done, timeout=WAIT_MS)
        bad = [f"{f.op}: {f.error.full_text()}" for f in self.failed if f.gen == gen]
        assert bad == [], bad
        return [u.result for u in self.updates if u.gen == gen and u.result is not None]

    def statistics(
        self, file_id: int, refs: tuple[ColumnRef, ...], labels: tuple[str, ...]
    ) -> StatsUpdate:
        """``StatsService``'s last update of ``refs`` once every column is settled."""
        gen = self.stats.bump(STATS_VIEW)
        self.stats.request(StatsRequest(STATS_VIEW, gen, file_id, refs, labels))

        def settled() -> bool:
            last = next((u for u in reversed(self.stats_updates) if u.gen == gen), None)
            return last is not None and all(c.phase in STATS_DONE for c in last.columns)

        self.qtbot.waitUntil(settled, timeout=WAIT_MS)
        return next(u for u in reversed(self.stats_updates) if u.gen == gen)

    def exact_view(self, gen: int, file_id: int, refs: tuple[ColumnRef, ...], n: int) -> ViewResult:
        self._seq += 1
        seq = self._seq
        levels = tuple(dm.top_level(n) + 1 for _ in refs)
        request = ViewRequest(
            PLOT_VIEW, gen, seq, file_id, refs, None, 0.0, float(n), 0, n, GRID, levels,
            tuple(None for _ in refs),
        )  # fmt: skip
        self.plots.request_view(request)

        def exact() -> bool:
            return any(v.gen == gen and v.seq == seq and v.exact for v in self.views) or any(
                f.gen == gen and f.op == "view" for f in self.failed
            )

        self.qtbot.waitUntil(exact, timeout=WAIT_MS)
        bad = [f.error.full_text() for f in self.failed if f.gen == gen]
        assert bad == [], bad
        return next(v for v in self.views if v.gen == gen and v.seq == seq and v.exact)


@pytest.fixture
def make_live(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., Live]]:
    made: list[tuple[Live, StatProbe, TaskRegistry]] = []
    spies = Spies()

    def recording_scan_specs(*args: Any, **kwargs: Any) -> list[ScanSpec]:
        out = real_scan_specs(*args, **kwargs)
        spies.scan_specs.extend(out)
        return out

    monkeypatch.setattr(plot_service_module, "scan_specs", recording_scan_specs)
    monkeypatch.setattr(stats_service_module, "scan_specs", recording_scan_specs)
    real_post_init = ScanSpec.__post_init__

    def recording_post_init(self: ScanSpec) -> None:
        real_post_init(self)
        spies.built.append(self)

    monkeypatch.setattr(ScanSpec, "__post_init__", recording_post_init)

    def make(*, worker_route: bool) -> Live:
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
        real_submit = worker.submit

        def submit(op: Any, **kwargs: Any) -> int:
            spies.worker_requests.append((str(getattr(op, "value", op)), dict(kwargs)))
            return real_submit(op, **kwargs)

        worker.submit = submit  # type: ignore[method-assign]
        tasks = TaskRegistry()
        browse = BrowseService(io, worker, tasks, budget, probe)
        grid = GridService(io, worker, browse, tasks, budget)
        settings = Settings(tmp_path / f"settings{len(made)}.ini")
        common: dict[str, Any] = {"min_cache_s": 0.0, "cache_root": root}
        if worker_route:
            common["io_scan_max_bytes"] = 0  # every scan goes to the worker
        plots = PlotService(io, worker, browse, tasks, budget, settings, **common)
        stats = StatsService(io, worker, browse, tasks, budget, settings, **common)
        live = Live(qtbot, budget, io, worker, browse, grid, plots, stats, spies, root)
        grid.opened.connect(live.grid_opened.append)
        grid.failed.connect(live.grid_failed.append)
        plots.opened.connect(live.opened.append)
        plots.updated.connect(live.updates.append)
        plots.failed.connect(live.failed.append)
        plots.viewReady.connect(live.views.append)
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
            live.grid.shutdown()
            assert live.browse.shutdown(2.0) is True
            live.worker.close()
            probe.close()
            assert len(tasks) == 0
            live.plots.deleteLater()
            live.stats.deleteLater()
            live.grid.deleteLater()


# ============================================================================== checks
def expected_title(spec: ColumnSpec, name: str) -> str:
    return name + UTC if spec.kind in TIME_KINDS else name


def expected_axis_kinds(spec: ColumnSpec) -> set[str]:
    if spec.kind in TIME_KINDS:
        return {"time"}
    if spec.kind in DURATION_KINDS:
        return {"duration"}
    return {"number", "integer", "bool", "enum"}


def oracle_values(oracle: Oracle, name: str) -> NDArray[Any]:
    values = oracle.columns[name]
    assert values is not None, name
    return np.asarray(values)


def check_stats(
    got: ColumnStats | None, values: NDArray[Any], *, time_like: bool, where: str
) -> None:
    """``got`` is the exact statistics of ``values`` (ColumnStats' rules)."""
    assert got is not None, where
    assert got.exact, where
    assert got.rows == len(values), (where, got.rows, len(values))
    if values.dtype.kind == "f":
        ok = np.isfinite(values)
        finite = values[ok].astype(np.float64)
        n_nan = int(np.isnan(values).sum())
        lo: float | int = float(values[ok].min())
        hi: float | int = float(values[ok].max())
    else:
        keep = values != NAT if time_like else np.ones(len(values), dtype=bool)
        finite = values[keep].astype(np.float64)
        n_nan = int((~keep).sum())
        lo, hi = int(values[keep].min()), int(values[keep].max())
    assert (got.n_finite, got.n_nan) == (len(finite), n_nan), where
    assert (got.min, got.max) == (lo, hi), (where, got.min, got.max, lo, hi)
    assert got.mean is not None, where
    assert got.std is not None, where
    assert np.isclose(got.mean, float(np.mean(finite)), rtol=1e-9, atol=1e-12), where
    assert np.isclose(got.std, float(np.std(finite)), rtol=1e-6, atol=1e-9), where


@dataclass(frozen=True)
class Planned:
    """What the window would plot for one target: the grid's specs and the routed refs."""

    file_id: int
    opened: GridOpened
    columns: tuple[ColumnSpec, ...]  # plottable, in grid order
    refs: tuple[ColumnRef, ...]
    x: ColumnRef | None
    x_spec: ColumnSpec | None
    index_name: str | None


def plan_target(live: Live, file_id: int, group: str, oracle: Oracle) -> Planned:
    target = table_target(group)
    opened = live.grid_open(file_id, target)
    assert [c.name for c in opened.columns] == oracle.order, group
    columns: list[ColumnSpec] = []
    refs: list[ColumnRef] = []
    for spec in opened.columns:
        ref = tables.column_ref(target, spec, 0, (0,))
        if spec.kind == "refused":
            assert ref is None, (group, spec.name)
            assert oracle.columns[spec.name] is None
            continue
        if ref is None and oracle.rows == 0:  # a table without rows may offer nothing to plot
            continue
        assert ref is not None, (group, spec.name)
        assert "\x00" not in ref.path
        assert ref.name == spec.name
        assert spec.source is not None
        assert (ref.path, ref.member, ref.axis) == (
            spec.source.path,
            spec.source.member,
            spec.source.axis,
        ), (group, spec.name)
        if plot_axes.plottable(spec) is None:
            columns.append(spec)
            refs.append(ref)
        else:  # only text is refused among non-pickled pandas columns of the fixture
            assert spec.kind == "text", (group, spec.name, spec.kind, plot_axes.plottable(spec))
    scale = next((s for s in opened.scales if s.dim == opened.spec.row_dim), None)
    x = x_spec = None
    index_name = None
    if scale is not None and scale.column is not None and plot_axes.x_capable(scale.column):
        x = tables.scale_ref(scale)
        assert x is not None
        assert "\x00" not in x.path
        x_spec = scale.column
        index_name = scale.name
        assert x.name == scale.name
    return Planned(file_id, opened, tuple(columns), tuple(refs), x, x_spec, index_name)


def check_series(
    info: SeriesInfo, spec: ColumnSpec, name: str, where: str, *, rows: int | None = None
) -> None:
    if rows == 0:  # a table without rows: nothing to plot, said as M4 says it (4.6)
        assert info.n == 0, (where, name, "a 0-row table plots", info.n, "values")
        assert info.reason is not None
        assert info.reason.startswith("This dataset has no values"), (where, name, info.reason)
    else:
        assert info.reason is None, (where, name, info.reason)
    assert info.ref.name == name, (where, info.ref.name, name)
    assert info.ref.label([info.column]) == name, (where, info.ref.label([info.column]), name)
    assert info.ref.label() == name, where
    if rows == 0:
        return
    assert info.axis.title == expected_title(spec, name), (where, info.axis.title)
    assert info.axis.kind in expected_axis_kinds(spec), (where, name, spec.kind, info.axis.kind)


def run_target(
    live: Live, planned: Planned, oracle: Oracle, group: str, *, worker_route: bool
) -> dict[str, int]:
    """Plot every plottable column of ``planned`` (chunks of MAX_SERIES, X the index when it
    can be one); check names, statistics and the exact view against the oracle."""
    counts = {"series": 0, "elements": 0, "points": 0}
    n = oracle.rows
    for start in range(0, len(planned.refs), MAX_SERIES):
        ys = planned.refs[start : start + MAX_SERIES]
        specs = planned.columns[start : start + MAX_SERIES]
        before = len(live.spies.scan_specs)
        gen = live.plot(planned.file_id, ys, planned.x)
        opened = live.opened_of(gen)
        where = f"{group} gen {gen}"
        assert len(opened.ys) == len(ys), where
        if n:
            assert opened.n == n, where
        for info, spec in zip(opened.ys, specs, strict=True):
            check_series(info, spec, spec.name, where, rows=n)
            counts["series"] += 1
        if planned.x is not None:
            assert opened.x is not None, where
            assert planned.x_spec is not None
            assert planned.index_name is not None
            check_series(opened.x, planned.x_spec, planned.index_name, f"{where} X", rows=n)
        if n == 0:
            continue
        results = live.complete(gen)
        new_specs = live.spies.scan_specs[before:]
        flow = opened.flow
        if flow in ("worker_scan", "io_scan"):
            assert new_specs, (where, flow)
            assert flow == ("worker_scan" if worker_route else "io_scan"), (where, flow)
        stats_of: dict[ColumnRef, ColumnStats | None] = {}
        for info, stats in zip([*opened.ys, *([opened.x] if opened.x else [])], opened.stats,
                               strict=False):  # fmt: skip
            if stats is not None:
                stats_of[info.ref] = stats
        by_id = {s.scan_id: s for s in new_specs}
        for result in results:
            spec_of = by_id.get(result.scan_id)
            assert spec_of is not None, (where, result.scan_id)
            assert "\x00" not in result.path
            for ref, stats in zip(spec_of.refs, result.stats, strict=True):
                assert ref.name is not None, (where, "a ScanSpec ref lost its name", ref)
                stats_of[ref] = stats
        for ref, spec in zip(ys, specs, strict=True):
            values = oracle_values(oracle, spec.name)
            check_stats(stats_of.get(ref), values, time_like=spec.kind in TIME_KINDS,
                        where=f"{where} {spec.name}")  # fmt: skip
            if ref.element is not None:
                counts["elements"] += 1
        view = live.exact_view(gen, planned.file_id, ys, n)
        for ref, spec, pts in zip(ys, specs, view.points, strict=True):
            values = oracle_values(oracle, spec.name)
            assert pts.rows.shape[0] > 0, (where, spec.name)
            expected = values[pts.rows].astype(pts.values.dtype)
            assert np.array_equal(pts.values, expected), (where, spec.name, ref)
            counts["points"] += int(pts.rows.shape[0])
    return counts


# ============================================================================== the tests
ROUTES = ("worker", "io")


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("group", GROUPS)
def test_every_plottable_column_of_every_target_plots_by_name(
    group: str,
    route: str,
    make_live: Callable[..., Live],
    store_path: Path,
    oracles: dict[str, Oracle],
) -> None:
    oracle = oracles[group]
    live = make_live(worker_route=route == "worker")
    file_id = live.open_file(store_path)
    planned = plan_target(live, file_id, group, oracle)
    if not planned.refs:  # the categories table of cat_table (one text column), or no rows
        assert oracle.rows == 0 or [c.kind for c in planned.opened.columns] == ["text"], group
        live.spies.assert_clean()
        return
    counts = run_target(live, planned, oracle, group, worker_route=route == "worker")
    assert counts["series"] == len(planned.refs)
    if group in ("/variants/blocks_table",):  # every value column is an element of a block
        assert counts["elements"] == len(planned.refs) == 6
    live.spies.assert_clean()
    if route == "worker" and oracle.rows:
        scans = [op for op, _ in live.spies.worker_requests if op == "scan"]
        assert scans, f"{group}: no worker scan"
        # a reopen is served from the cache files the scans committed: names survive it
        gen = live.plot(file_id, planned.refs[:MAX_SERIES], planned.x)
        opened = live.opened_of(gen)
        for info, spec in zip(opened.ys, planned.columns, strict=False):
            check_series(info, spec, spec.name, f"{group} reopen")
        if opened.flow != "cached":  # a dataset scan caches one column per open (M4)
            live.complete(gen)
        live.spies.assert_clean()


def test_values_block_elements_side_by_side_through_one_worker_scan(
    make_live: Callable[..., Live], store_path: Path, oracles: dict[str, Oracle]
) -> None:
    """``b`` and ``b2`` (elements 0 and 1 of ``values_block_1``) and ``a`` in one plot: one
    worker scan of ``table`` carries the three refs in the plot's order, names kept through
    the pipe; each statistic and the exact view equal their own element (never the other's)."""
    group = "/variants/blocks_table"
    oracle = oracles[group]
    live = make_live(worker_route=True)
    file_id = live.open_file(store_path)
    planned = plan_target(live, file_id, group, oracle)
    by_name = dict(zip([c.name for c in planned.columns], planned.refs, strict=True))
    ys = (by_name["b2"], by_name["a"], by_name["b"])
    assert (ys[0].element, ys[2].element) == (1, 0)
    assert ys[0].member == ys[2].member == ("values_block_1",)
    before = len(live.spies.scan_specs)
    gen = live.plot(file_id, ys, None)
    opened = live.opened_of(gen)
    assert [i.ref.label([i.column]) for i in opened.ys] == ["b2", "a", "b"]
    results = live.complete(gen)
    (scan,) = live.spies.scan_specs[before:]  # one source dataset: one scan
    assert scan.path == f"{group}/table"
    assert [r.name for r in scan.refs] == ["b2", "a", "b"]
    assert [r.element for r in scan.refs] == [1, 0, 0]
    (result,) = results
    for ref, stats in zip(scan.refs, result.stats, strict=True):
        assert ref.name is not None
        check_stats(stats, oracle_values(oracle, ref.name), time_like=False, where=ref.name)
    assert not np.array_equal(oracle_values(oracle, "b"), oracle_values(oracle, "b2"))
    view = live.exact_view(gen, file_id, ys, oracle.rows)
    for ref, pts in zip(ys, view.points, strict=True):
        assert ref.name is not None
        values = oracle_values(oracle, ref.name)
        assert np.array_equal(pts.values, values[pts.rows].astype(pts.values.dtype)), ref.name
    live.spies.assert_clean()


@pytest.mark.parametrize("key", MODIFIED_KEYS)
def test_odd_storage_forms_plot_their_own_values(
    key: str,
    make_live: Callable[..., Live],
    modified: Path,
    modified_oracles: dict[str, Oracle],
) -> None:
    """The modified copy (gate 2 (c)): a transposed block (refs on axis 1), a 1-D block,
    big-endian blocks and compounds, gzip one column per chunk, permuted names, an empty
    table and changed values, each through the worker."""
    oracle = modified_oracles[key]
    live = make_live(worker_route=True)
    file_id = live.open_file(modified)
    planned = plan_target(live, file_id, key, oracle)
    if key == "/variants/tz_T":  # block1 (b, b2) is stored (2, n): its refs run along axis 1
        by_name = dict(zip([c.name for c in planned.columns], planned.refs, strict=True))
        assert (by_name["b"].axis, by_name["b"].index) == (1, (0, 0))
        assert (by_name["b2"].axis, by_name["b2"].index) == (1, (1, 0))
    if key == "/variants/tz_1d":
        by_name = dict(zip([c.name for c in planned.columns], planned.refs, strict=True))
        assert by_name["a"].index == (0,)
    assert planned.refs or oracle.rows == 0, key  # a table without rows may offer nothing
    run_target(live, planned, oracle, key, worker_route=True)
    live.spies.assert_clean()


def test_the_store_has_the_columns_this_gate_names(
    store_path: Path, oracles: dict[str, Oracle]
) -> None:
    """Guards the parametrization: every pandas key of the fixture (each group with a
    ``pandas_type`` attribute, found by an h5py walk) is covered and the values-block key
    holds the elements this gate plots."""
    keys: list[str] = []
    with h5py.File(store_path, "r") as f, guard.allow_direct_reads():

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Group) and "pandas_type" in obj.attrs:
                keys.append(f"/{name}")

        f.visititems(visit)
    assert sorted(keys) == sorted(GROUPS)
    assert sorted(oracles) == sorted(GROUPS)
    assert oracles["/variants/blocks_table"].order == ["a", "b", "b2", "c", "t_naive", "d", "s"]


INDEX_KEYS = (
    "/table",
    "/variants/blocks_table",
    "/variants/cat_table",
    "/variants/cat_table/meta/cat/meta",
    "/variants/series_table",
)


@pytest.mark.parametrize("group", INDEX_KEYS)
def test_the_index_target_plots_as_the_index(
    group: str, make_live: Callable[..., Live], store_path: Path, oracles: dict[str, Oracle]
) -> None:
    """The ``"index"`` part of a table-format key (the row scale's path): its one column, routed
    by ``column_ref``, reads the ``table`` compound's ``index`` field (no NUL anywhere) and plots
    as "index" with the oracle's values (a time axis for a datetime index)."""
    oracle = oracles[group]
    assert oracle.index is not None
    live = make_live(worker_route=True)
    file_id = live.open_file(store_path)
    target = table_target(group, "index")
    opened = live.grid_open(file_id, target)
    (spec,) = opened.columns
    ref = tables.column_ref(target, spec, 0, (0,))
    assert ref is not None
    assert (ref.path, ref.member, ref.element) == (f"{group}/table", ("index",), None)
    assert ref.label() == "index"
    gen = live.plot(file_id, (ref,), None)
    plotted = live.opened_of(gen)
    (info,) = plotted.ys
    assert info.reason is None
    assert info.ref.label([info.column]) == "index"
    assert info.axis.title == expected_title(spec, "index")
    assert info.axis.kind in expected_axis_kinds(spec)
    results = live.complete(gen)
    stats: list[ColumnStats | None] = [r.stats[0] for r in results] or [plotted.stats[0]]
    check_stats(stats[-1], np.asarray(oracle.index), time_like=spec.kind in TIME_KINDS,
                where=f"{group} index")  # fmt: skip
    live.spies.assert_clean()


@pytest.mark.parametrize(
    "group",
    [
        "/fixed",
        "/table",
        "/variants/blocks_table",
        "/variants/tz_fixed",
        "/variants/multicol_fixed",
    ],
)
def test_exact_views_refined_by_the_worker_equal_the_oracle(
    group: str,
    make_live: Callable[..., Live],
    store_path: Path,
    oracles: dict[str, Oracle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the I/O thread's raw view limit at 0 (this process only), the exact view comes from
    the worker's ``WOp.M4_RANGE``: 2-D block column refs and values-block elements are read in
    the child (its own imports, its own Slicer) and equal the stored values."""
    from tinyh5.services import plot_jobs

    monkeypatch.setattr(plot_jobs, "RAW_VIEW_IO_MAX_BYTES", 0)
    oracle = oracles[group]
    live = make_live(worker_route=True)
    file_id = live.open_file(store_path)
    planned = plan_target(live, file_id, group, oracle)
    ys = planned.refs[:MAX_SERIES]
    specs = planned.columns[:MAX_SERIES]
    gen = live.plot(file_id, ys, None)
    live.opened_of(gen)
    live.complete(gen)
    before = len(live.spies.worker_requests)
    view = live.exact_view(gen, file_id, ys, oracle.rows)
    ops = [op for op, _ in live.spies.worker_requests[before:]]
    assert "m4_range" in ops, ops
    for ref, spec, pts in zip(ys, specs, view.points, strict=True):
        values = oracle_values(oracle, spec.name)
        assert pts.rows.shape[0] > 0, spec.name
        assert np.array_equal(pts.values, values[pts.rows].astype(pts.values.dtype)), (
            group, spec.name, ref,
        )  # fmt: skip
    live.spies.assert_clean()


# ============================================================================== no rows, statistics
def test_a_table_without_rows_plots_and_counts_no_value(
    make_live: Callable[..., Live], store_path: Path, oracles: dict[str, Oracle]
) -> None:
    """``/variants/empty_fixed`` has 0 rows (the grid shows none), but pandas stores each block
    as a ``(1, 1)`` placeholder whose ``shape`` attribute holds the 0 (3.6.2). A column's ref
    must never read that placeholder: either ``column_ref`` offers nothing to plot (``None``),
    or the plot holds no value and the statistics count no row. Reading it would show a value
    the table does not have (one 0.0 per column)."""
    group = "/variants/empty_fixed"
    oracle = oracles[group]
    assert oracle.rows == 0
    live = make_live(worker_route=False)
    file_id = live.open_file(store_path)
    target = table_target(group)
    opened = live.grid_open(file_id, target)
    assert opened.spec.shape == (0,)
    assert [c.name for c in opened.columns] == oracle.order
    offered = [
        (spec, ref)
        for spec in opened.columns
        if (ref := tables.column_ref(target, spec, 0, (0,))) is not None
    ]
    problems: list[str] = []
    if offered:
        refs = tuple(ref for _, ref in offered)
        gen = live.plot(file_id, refs, None)
        plotted = live.opened_of(gen)
        for info, (spec, ref) in zip(plotted.ys, offered, strict=True):
            if info.n != 0:
                problems.append(
                    f"plot of {spec.name!r}: {info.n} value(s) read from {ref.path} axis "
                    f"{ref.axis} ({info.reason})"
                )
        update = live.statistics(file_id, refs, tuple(spec.name for spec, _ in offered))
        for column in update.columns:
            got = column.stats
            if column.rows_total != 0 or (got is not None and got.rows != 0):
                problems.append(
                    f"statistics of {column.label!r}: phase {column.phase}, {column.rows_total} "
                    f"row(s), min {got and got.min}, max {got and got.max}, mean {got and got.mean}"
                )
    live.spies.assert_clean()
    assert problems == [], problems


@pytest.mark.parametrize("group", GROUPS)
def test_statistics_of_every_target_by_name(
    group: str, make_live: Callable[..., Live], store_path: Path, oracles: dict[str, Oracle]
) -> None:
    """Statistics take the same refs (3.6.4: ``GridController.column_ref``, i.e. the sources):
    through the worker (``io_scan_max_bytes=0``) every plottable column of every target is
    labelled with its table name and its exact statistics equal the oracle's stored values
    (2-D block columns, values-block elements and table fields alike)."""
    oracle = oracles[group]
    live = make_live(worker_route=True)
    file_id = live.open_file(store_path)
    planned = plan_target(live, file_id, group, oracle)
    if not planned.refs or oracle.rows == 0:
        return  # nothing to count (the text-only categories table; the 0-row frame above)
    for start in range(0, len(planned.refs), STATS_MAX_COLUMNS):
        refs = planned.refs[start : start + STATS_MAX_COLUMNS]
        specs = planned.columns[start : start + STATS_MAX_COLUMNS]
        update = live.statistics(file_id, refs, tuple(s.name for s in specs))
        for column, spec in zip(update.columns, specs, strict=True):
            where = f"{group} stats {spec.name!r}"
            assert column.label == spec.name, where
            assert column.ref.name == spec.name, where
            assert column.phase == "exact", (where, column.phase, column.reason, column.error)
            assert column.axis is not None, where
            assert column.axis.title.startswith(spec.name), (where, column.axis.title)
            check_stats(column.stats, oracle_values(oracle, spec.name),
                        time_like=spec.kind in TIME_KINDS, where=where)  # fmt: skip
    live.spies.assert_clean()

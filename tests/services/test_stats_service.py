"""``StatsService`` (Milestone 5a contract 4.3, 3.5, 8.1.2) with a manual-mode ``IoService``
(jobs run when the test calls ``run``), a queued ``FakeWorker`` whose ``SCAN`` step jobs run
on ``plot_scan`` (``tests/fakes/plot_steps.py``), and the real ``BrowseService``: flows A
(a cache file written by a scan of the test), B (``/contig_200g``), C (big_table ``value``,
``id``, ``ts`` in one request), D (``/series_1e9``: partials, then the closed form) and E (no
worker); columns without statistics; the per-column cache lookups of a repeated request; stop,
bump, restart, crash, failures, file events, the raise and shutdown."""

from __future__ import annotations

import functools
import math
import pickle
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import plot_steps
from tests.fakes.worker import FAKE_PID_FIRST, FakeWorker
from tests.guard import allow_direct_reads
from tests.services.plain import assert_plain
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import PixelGrid
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.pyramidfile import PyramidReader
from tinyh5.core.util import MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.errorinfo import error_info
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_cache import CacheKey
from tinyh5.services.plot_jobs import job_plot_open, scan_specs
from tinyh5.services.plot_types import ColumnRef, PlotOpened, PlotRequest, ScanSpec
from tinyh5.services.ports import WorkerPort
from tinyh5.services.requests import Outcome, Priority, ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.stats_service import LABEL_CHARS, StatsService, task_label
from tinyh5.services.stats_types import (
    NOT_NUMERIC_TEXT,
    STATS_VIEW,
    UNAVAILABLE_TEXT,
    ColumnStatsState,
    StatsRequest,
    StatsUpdate,
)
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_protocol import WOp, WRequest

pytestmark = pytest.mark.gui

VIEW: ViewKey = STATS_VIEW
SERIES_N = 10**9
#: ``/series_1e9``'s formula (manifest ``formula``), restated here.
SAW_PERIOD = 65_536
SAW_OFFSET = 32_768
SPIKES = ((1_000_003, 7, 1e6), (999_983, 11, -1e6))


class StatsPortLike(Protocol):
    """Contract 4.3's ``StatsPort`` (``ports.py`` gains it in wave 2), with ``updated``."""

    @property
    def updated(self) -> Any: ...
    def bump(self, view: ViewKey) -> int: ...
    def request(self, request: StatsRequest) -> None: ...
    def stop(self, view: ViewKey) -> None: ...
    def cancel(self, view: ViewKey) -> None: ...
    def end_raise(self, view: ViewKey) -> None: ...
    def worker_available(self) -> bool: ...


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
    stats: StatsService
    browse: BrowseService
    io: IoService
    worker: FakeWorker
    tasks: TaskRegistry
    budget: MemoryBudget
    cache_root: Path
    events: list[StatsUpdate] = field(default_factory=list)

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

    def ask(
        self,
        file_id: int,
        refs: Sequence[ColumnRef],
        *,
        allowance: int = 0,
        run: bool = True,
    ) -> StatsRequest:
        gen = self.stats.bump(VIEW)
        labels = tuple(ref.label() for ref in refs)
        req = StatsRequest(VIEW, gen, file_id, tuple(refs), labels, allowance)
        self.stats.request(req)
        if run:
            self.run()
        return req

    def of(self, gen: int) -> list[StatsUpdate]:
        return [u for u in self.events if u.gen == gen]

    def last(self, gen: int | None = None) -> StatsUpdate:
        found = self.events if gen is None else self.of(gen)
        assert found
        return found[-1]

    def scans(self) -> list[WRequest]:
        return [r for r in self.worker.requests if r.op == WOp.SCAN]

    def labels(self) -> list[str]:
        """Labels of the I/O jobs that ended (a job's ``Continue`` slices not counted)."""
        return [t.label for t in self.io.trace() if not t.partial]


def _record(events: list[StatsUpdate], value: object) -> None:
    assert_plain(value, max_items=None)
    assert isinstance(value, StatsUpdate)
    pickle.loads(pickle.dumps(value))  # noqa: S301  (the payload crosses no pipe, but must pickle)
    events.append(value)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def make(qapp: Any, budget: MemoryBudget, tmp_path: Path) -> Iterator[Callable[..., Rig]]:
    del qapp
    made: list[Rig] = []

    def factory(**kw: Any) -> Rig:
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context() -> IoContext:
            ctx = IoContext(budget, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0  # decisions must not depend on this Mac's free disk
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
        stats = StatsService(io, cast(WorkerPort, worker), browse, tasks, budget, settings, **kw)
        rig = Rig(stats, browse, io, worker, tasks, budget, root)
        stats.updated.connect(functools.partial(_record, rig.events))
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.stats.shutdown()
        rig.browse.shutdown()
        rig.worker.close()
        assert len(rig.tasks) == 0
    for rig in made:
        assert rig.budget.used() == 0, rig.budget.snapshot()
        rig.stats.deleteLater()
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


VALUE = ColumnRef("/table", ("value",))
IDENT = ColumnRef("/table", ("id",))
TS = ColumnRef("/table", ("ts",))
SERIES = ColumnRef("/series_1e9")


def table_oracle(path: Path, *names: str) -> dict[str, st.ColumnStats]:
    """``core.stats`` over big_table's fields read whole with h5py (one block each)."""
    with h5py.File(path, "r") as f, allow_direct_reads():
        data = f["/table"].fields(list(names))[:]
    out: dict[str, st.ColumnStats] = {}
    for name in names:
        values = np.ascontiguousarray(data[name])
        if values.dtype == np.bool_:
            values = values.astype(np.uint8)
        moments = st.Moments()
        moments.update(values)
        out[name] = moments.result(rows=values.shape[0], exact=True)
    return out


def assert_stats(got: st.ColumnStats | None, want: st.ColumnStats) -> None:
    assert got is not None
    assert got.exact
    assert (got.rows, got.n_finite, got.n_nan, got.n_posinf, got.n_neginf) == (
        want.rows,
        want.n_finite,
        want.n_nan,
        want.n_posinf,
        want.n_neginf,
    )
    assert (got.min, got.max) == (want.min, want.max)
    assert type(got.min) is type(want.min)
    assert got.mean == pytest.approx(want.mean, rel=1e-12)
    assert got.std == pytest.approx(want.std, rel=1e-9)


def series_closed_form(fixtures: FixtureStore) -> st.ColumnStats:
    """``/series_1e9``'s statistics from its formula over its written chunks (fill NaN)."""
    record = fixtures.info("huge_sparse")["series_1e9"]
    n, c = int(record["shape"][0]), int(record["chunks"][0])
    chunks = [(k * c, min((k + 1) * c, n)) for k in record["written_chunks"]]

    def values(r0: int, r1: int) -> np.ndarray[Any, Any]:
        rows = np.arange(r0, r1, dtype=np.int64)
        out = (rows % SAW_PERIOD).astype(np.float64) - float(SAW_OFFSET)
        for modulus, remainder, value in SPIKES:
            out[rows % modulus == remainder] = value
        return out

    count = sum(b - a for a, b in chunks)
    mean = math.fsum(float(values(a, b).sum()) for a, b in chunks) / count
    var = math.fsum(float(((values(a, b) - mean) ** 2).sum()) for a, b in chunks) / count
    lo = min(float(values(a, b).min()) for a, b in chunks)
    hi = max(float(values(a, b).max()) for a, b in chunks)
    return st.ColumnStats(n, n, count, n - count, 0, 0, lo, hi, mean, math.sqrt(var), True)


# ---------------------------------------------------------------------------------- basics
def test_stats_service_is_a_stats_port(rig: Rig) -> None:
    port: StatsPortLike = rig.stats
    assert port.worker_available()
    assert LABEL_CHARS == 120
    assert task_label("series_1e9") == "Computing statistics of series_1e9"
    long = task_label("x" * 500)
    assert len(long) == LABEL_CHARS
    assert long.startswith("Computing statistics of ...")
    assert long.endswith("x")


def test_flow_b_constant(rig: Rig, fixtures: FixtureStore) -> None:
    fid = rig.open_file(fixtures.path("huge_contig", "huge_contig.h5"))
    req = rig.ask(fid, [ColumnRef("/contig_200g")])
    (update,) = rig.of(req.gen)
    (col,) = update.columns
    n = 26_843_545_600
    assert (col.phase, col.rows_done, col.rows_total) == ("exact", n, n)
    assert col.stats is not None
    assert col.stats.exact
    assert (col.stats.n_finite, col.stats.min, col.stats.max, col.stats.mean) == (
        n,
        -2.0,
        -2.0,
        -2.0,
    )
    assert col.stats.std == 0.0
    assert col.axis is not None
    assert col.axis.kind == "number"
    assert col.label == "contig_200g"
    assert rig.scans() == []
    assert not any("stats scan" in label for label in rig.labels())
    assert len(rig.tasks) == 0


def test_flow_c_io_scan_of_three_fields(rig: Rig, big_table: Path) -> None:
    """big_table ``value``, ``id`` and ``ts`` in one request: three per-column lookups, one
    open of the three, one I/O-thread scan with partials, exact statistics equal to the
    ``core.stats`` oracle; ``ts``'s axis becomes a time axis once the worker read its
    ``ts_units`` (``WOp.CONVENTIONS``)."""
    fid = rig.open_file(big_table)
    req = rig.ask(fid, [VALUE, IDENT, TS])
    updates = rig.of(req.gen)
    assert len(updates) >= 3
    labels = rig.labels()
    assert sum(label.startswith("stats lookup /table") for label in labels) == 3
    assert sum(label.startswith("stats open /table") for label in labels) == 1
    assert sum(label.startswith("stats scan /table") for label in labels) == 1
    assert rig.scans() == []  # nothing went to the worker
    first = updates[0]
    assert [c.phase for c in first.columns] == ["queued"] * 3
    scanning = [u for u in updates if u.columns[0].phase == "scanning"]
    assert scanning
    for u in scanning:
        assert all(c.phase == "scanning" for c in u.columns)
        assert all(c.stats is not None and not c.stats.exact for c in u.columns)
        assert 0 < u.columns[0].rows_done < u.columns[0].rows_total == 262_144
    final = updates[-1]
    assert [c.phase for c in final.columns] == ["exact"] * 3
    oracle = table_oracle(big_table, "value", "id", "ts")
    for col, name in zip(final.columns, ("value", "id", "ts"), strict=True):
        assert_stats(col.stats, oracle[name])
        assert col.rows_done == col.rows_total == 262_144
        assert col.label == col.ref.label()
    axes = [c.axis for c in final.columns]
    assert [a.kind if a is not None else None for a in axes] == ["number", "integer", "time"]
    assert any(r.op == WOp.CONVENTIONS for r in rig.worker.requests)
    assert len(rig.tasks) == 0


def test_flow_d_worker_scan_of_series_1e9(rig: Rig, series: Path, fixtures: FixtureStore) -> None:
    """``/series_1e9``: a worker ``SCAN`` (METADATA) with the plot's cache fields, its task,
    partials ``"scanning"``, then ``"exact"`` equal to the closed form; the cache file it
    wrote makes the next request flow A."""
    fid = rig.open_file(series)
    req = rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    (scan_req,) = rig.scans()
    spec = scan_req.spec
    assert isinstance(spec, ScanSpec)
    assert scan_req.priority == 2  # METADATA
    assert spec.scan_id > 0
    assert spec.pyramid
    assert spec.refs == (SERIES,)
    assert spec.file_levels
    assert spec.cache_key is not None
    assert spec.cache_final is not None
    assert spec.partial_ms == 0.0
    assert spec.min_cache_s == 0.0
    assert spec.ui_from == spec.emit_from or spec.emit_from == spec.file_levels[0]
    assert len(rig.tasks) == 1  # hidden for 300 ms
    queued = rig.last(req.gen)
    assert queued.columns[0].phase == "queued"
    assert queued.columns[0].rows_total == SERIES_N
    rig.run()
    updates = rig.of(req.gen)
    scanning = [u.columns[0] for u in updates if u.columns[0].phase == "scanning"]
    assert len(scanning) >= 3
    done = [c.rows_done for c in scanning]
    assert done == sorted(done)
    assert 0 < done[0] < SERIES_N
    assert done[-1] <= SERIES_N
    # partials are approximate until the scan's one pass is done
    assert all(c.stats is not None for c in scanning)
    assert all(not c.stats.exact for c in scanning if c.stats and c.rows_done < SERIES_N)
    final = updates[-1].columns[0]
    assert final.phase == "exact"
    assert_stats(final.stats, series_closed_form(fixtures))
    assert len(rig.tasks) == 0
    assert spec.cache_final is not None
    assert Path(spec.cache_final).exists()
    before = len(rig.scans())
    req2 = rig.ask(fid, [SERIES])
    (again,) = rig.of(req2.gen)
    assert again.columns[0].phase == "exact"
    assert_stats(again.columns[0].stats, series_closed_form(fixtures))
    assert len(rig.scans()) == before


def test_flow_a_from_a_cache_file_written_by_a_scan(
    make: Callable[..., Rig], big_table: Path
) -> None:
    rig = make(io_scan_max_bytes=0)
    fid = rig.open_file(big_table)
    req = rig.ask(fid, [VALUE])
    (scan,) = rig.scans()
    spec = scan.spec
    assert isinstance(spec, ScanSpec)
    assert spec.cache_final is not None
    scanned = rig.last(req.gen).columns[0]
    assert scanned.phase == "exact"
    with PyramidReader(spec.cache_final) as reader:
        assert CacheKey.from_json(reader.header.key).column == VALUE.cache_column()
    req2 = rig.ask(fid, [VALUE])
    (cached,) = rig.of(req2.gen)  # one update: exact at once
    col = cached.columns[0]
    assert col.phase == "exact"
    assert col.stats == scanned.stats
    assert len(rig.scans()) == 1
    # cancel closes the reader the open used
    rig.stats.cancel(VIEW)
    rig.run()
    assert any(label.startswith("stats close 1 cache readers") for label in rig.labels())


def test_flow_e_without_the_worker(rig: Rig, series: Path, fixtures: FixtureStore) -> None:
    fid = rig.open_file(series)
    rig.worker.state = "unavailable"
    assert not rig.stats.worker_available()
    req = rig.ask(fid, [SERIES])
    (update,) = rig.of(req.gen)
    col = update.columns[0]
    assert (col.phase, col.reason, col.stats) == ("unavailable", UNAVAILABLE_TEXT, None)
    assert rig.scans() == []
    assert len(rig.tasks) == 0
    # a constant column next to it is still exact (its lookup needs no worker)
    contig = rig.open_file(fixtures.path("huge_contig", "huge_contig.h5"))
    req2 = rig.ask(contig, [ColumnRef("/contig_200g"), ColumnRef("/contig_200g")])
    assert [c.phase for c in rig.last(req2.gen).columns] == ["exact", "exact"]


def test_columns_without_statistics(rig: Rig, big_table: Path) -> None:
    fid = rig.open_file(big_table)
    note, code = ColumnRef("/table", ("note",)), ColumnRef("/table", ("code",))
    req = rig.ask(fid, [VALUE, note, code])
    first = rig.of(req.gen)[0]
    assert [c.phase for c in first.columns][1:] == ["not_numeric", "not_numeric"]
    final = rig.last(req.gen)
    assert final.columns[0].phase == "exact"
    for col in final.columns[1:]:
        assert (col.phase, col.reason, col.axis, col.stats) == (
            "not_numeric",
            NOT_NUMERIC_TEXT,
            None,
            None,
        )
        assert col.rows_total == 262_144
    # one not-numeric column alone
    req2 = rig.ask(fid, [note])
    (only,) = rig.of(req2.gen)
    assert only.columns[0].phase == "not_numeric"


def test_repeated_requests_cache_one_more_column_each_time(
    make: Callable[..., Rig], big_table: Path
) -> None:
    """A 3-column request repeated three times after worker scans: each scan caches its first
    column (M4's one sink per scan); the per-column lookups make the cached columns exact at
    once and leave them out of the next scan; the third repeat scans nothing. Every result
    equals the ``core.stats`` oracle."""
    rig = make(io_scan_max_bytes=0)
    fid = rig.open_file(big_table)
    refs = [VALUE, IDENT, TS]
    oracle = table_oracle(big_table, "value", "id", "ts")
    expected_scans = [(VALUE, IDENT, TS), (IDENT, TS), (TS,), None]
    for k, scanned in enumerate(expected_scans):
        before = len(rig.scans())
        req = rig.ask(fid, refs)
        updates = rig.of(req.gen)
        first = updates[0]
        assert [c.phase for c in first.columns] == ["exact"] * k + ["queued"] * (3 - k)
        new = rig.scans()[before:]
        if scanned is None:
            assert new == []
            assert len(updates) == 1
        else:
            (scan,) = new
            spec = scan.spec
            assert isinstance(spec, ScanSpec)
            assert spec.refs == scanned
            assert spec.cache_key is not None
            assert spec.cache_key["column"] == scanned[0].cache_column()
        final = rig.last(req.gen)
        for col, name in zip(final.columns, ("value", "id", "ts"), strict=True):
            assert col.phase == "exact", (k, name)
            assert_stats(col.stats, oracle[name])
    assert len(rig.tasks) == 0


def test_stop_keeps_the_last_partial(rig: Rig, series: Path, qtbot: QtBot) -> None:
    fid = rig.open_file(series)
    req = rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    (scan,) = rig.scans()
    rig.worker.run_pending(max_jobs=6)
    partial = rig.last(req.gen).columns[0]
    assert partial.phase == "scanning"
    assert partial.rows_done > 0
    count = len(rig.events)
    rig.stats.stop(VIEW)
    assert len(rig.events) == count  # never inside the call
    assert scan.rid in rig.worker.cancelled
    assert len(rig.tasks) == 0
    qtbot.waitUntil(lambda: len(rig.events) > count)
    stopped = rig.last(req.gen).columns[0]
    assert stopped.phase == "stopped"
    assert stopped.stats == partial.stats
    assert stopped.rows_done == partial.rows_done
    assert stopped.percent == (100 * partial.rows_done) // SERIES_N
    rig.run()
    assert rig.last().columns[0].phase == "stopped"


def test_the_task_cancel_stops_like_stop(rig: Rig, series: Path, qtbot: QtBot) -> None:
    fid = rig.open_file(series)
    req = rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=3)
    (task_id,) = list(rig.tasks._tasks)
    rig.tasks.cancel(task_id)
    qtbot.waitUntil(lambda: rig.last(req.gen).columns[0].phase == "stopped")
    assert rig.worker.cancelled


def test_a_new_request_cancels_the_previous(rig: Rig, series: Path, big_table: Path) -> None:
    fid = rig.open_file(series)
    table = rig.open_file(big_table)
    old = rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    (scan,) = rig.scans()
    rig.worker.run_pending(max_jobs=2)
    count = len(rig.of(old.gen))
    new = rig.ask(table, [VALUE])
    assert new.gen > old.gen
    assert scan.rid in rig.worker.cancelled
    assert len(rig.of(old.gen)) == count  # nothing more for the old request
    assert rig.last().gen == new.gen
    assert rig.last().columns[0].phase == "exact"
    # a request of an older generation is dropped unanswered
    events = len(rig.events)
    rig.stats.request(StatsRequest(VIEW, old.gen, table, (IDENT,), ("id",)))
    rig.run()
    assert len(rig.events) == events
    # a newer generation is adopted
    ahead = rig.stats.generation(VIEW) + 3
    rig.stats.request(StatsRequest(VIEW, ahead, table, (IDENT,), ("id",)))
    rig.run()
    assert rig.stats.generation(VIEW) == ahead
    assert rig.last().gen == ahead
    assert rig.last().columns[0].phase == "exact"


def test_worker_restarted_resubmits_once_then_fails(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    req = rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    (first,) = rig.scans()
    rig.worker.run_pending(max_jobs=2)
    pid1 = rig.worker.pid
    rig.worker.restart()
    restarted = [u for u in rig.of(req.gen) if u.restarted]
    assert len(restarted) == 1
    assert restarted[0].columns[0].phase == "queued"
    second = rig.scans()[-1]
    assert second.rid != first.rid
    assert isinstance(first.spec, ScanSpec)
    assert isinstance(second.spec, ScanSpec)
    assert second.spec.scan_id != first.spec.scan_id
    rig.io.run_pending()
    assert f"stats cache cleanup of process {pid1}" in rig.labels()
    rig.worker.run_pending(max_jobs=2)
    assert rig.last(req.gen).columns[0].phase == "scanning"
    pid2 = rig.worker.pid
    rig.worker.restart()
    rig.run()
    col = rig.last(req.gen).columns[0]
    assert col.phase == "failed"
    assert col.error is not None
    assert col.error.kind == "WorkerCrashed"
    assert f"stats cache cleanup of process {pid2}" in rig.labels()
    assert len(rig.scans()) == 2
    assert len(rig.tasks) == 0


def test_worker_crash_fails_and_cleans_up(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.worker.crash_on(WOp.SCAN, after_steps=2)
    req = rig.ask(fid, [SERIES])
    col = rig.last(req.gen).columns[0]
    assert col.phase == "failed"
    assert col.error is not None
    assert col.error.kind == "WorkerCrashed"
    assert f"stats cache cleanup of process {FAKE_PID_FIRST}" in rig.labels()
    assert len(rig.tasks) == 0


def test_failures_keep_their_error(rig: Rig, big_table: Path, series: Path) -> None:
    fid = rig.open_file(big_table)
    missing = ColumnRef("/table", ("nope",))
    req = rig.ask(fid, [VALUE, missing])
    cols = rig.last(req.gen).columns
    assert cols[0].phase == "exact"
    assert cols[1].phase == "failed"
    assert cols[1].error is not None
    assert cols[1].error.kind == "ObjectNotFoundError"
    # a budget refusal in the worker keeps its raise (the pane offers it)
    refusal = BudgetExceededError(64 * MiB, 8 * MiB, account="read_scratch")
    refusal.required_raise = 56 * MiB
    rig.worker.fail(WOp.SCAN, error_info(refusal), after_steps=1)
    sid = rig.open_file(series)
    req2 = rig.ask(sid, [SERIES], allowance=0)
    col = rig.last(req2.gen).columns[0]
    assert col.phase == "failed"
    assert col.error is not None
    assert col.error.kind == "BudgetExceededError"
    assert col.error.get("required_raise") == 56 * MiB
    # the raise goes into the next request's scan
    req3 = rig.ask(sid, [SERIES], allowance=56 * MiB, run=False)
    rig.io.run_pending()
    spec = rig.scans()[-1].spec
    assert isinstance(spec, ScanSpec)
    assert spec.allow_temporary_budget == 56 * MiB
    rig.stats.end_raise(VIEW)
    rig.run()
    assert "stats end raise /series_1e9" in rig.labels()
    assert rig.last(req3.gen).columns[0].phase == "exact"


def test_one_value_columns(rig: Rig, tmp_path: Path) -> None:
    """A numeric column of one value (which a plot refuses) gets its statistics from a
    one-row scan; null, scalar and zero-size data have none."""
    path = tmp_path / "one.h5"
    with h5py.File(path, "w") as f:
        f["one"] = np.array([2.5])
        f["row"] = np.array([[1, 2, 3]], dtype=np.int64)
        f["scalar"] = 7.0
        f["empty"] = np.zeros((0,))
        f.create_dataset("null", dtype="f8", data=h5py.Empty("f8"))
    fid = rig.open_file(path)
    req = rig.ask(fid, [ColumnRef("/one")])
    col = rig.last(req.gen).columns[0]
    assert col.phase == "exact"
    assert col.stats is not None
    assert (col.stats.n_finite, col.stats.min, col.stats.max, col.stats.std) == (1, 2.5, 2.5, 0.0)
    assert (col.rows_done, col.rows_total) == (1, 1)
    refs = [ColumnRef("/row", axis=0, index=(0, i)) for i in range(3)]
    req = rig.ask(fid, refs)
    cols = rig.last(req.gen).columns
    assert [c.phase for c in cols] == ["exact"] * 3
    assert [c.stats.min if c.stats else None for c in cols] == [1, 2, 3]
    assert all(c.axis is not None and c.axis.kind == "integer" for c in cols)
    for name in ("scalar", "empty", "null"):
        req = rig.ask(fid, [ColumnRef(f"/{name}")])
        assert rig.last(req.gen).columns[0].phase == "not_numeric", name


def test_file_close_bumps_and_stops(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    req = rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    (scan,) = rig.scans()
    rig.worker.run_pending(max_jobs=2)
    count = len(rig.events)
    rig.browse.close_file(fid)
    rig.run()
    assert rig.stats.generation(VIEW) > req.gen
    # the worker closed the file and ended the scan (or the service cancelled it first)
    assert all(r.op != WOp.SCAN for r in rig.worker.pending())
    assert rig.worker.steps_done(scan.rid) == 0
    assert len(rig.events) == count
    assert len(rig.tasks) == 0


def test_shutdown_while_scanning(rig: Rig, series: Path) -> None:
    fid = rig.open_file(series)
    rig.ask(fid, [SERIES], run=False)
    rig.io.run_pending()
    rig.worker.run_pending(max_jobs=2)
    count = len(rig.events)
    rig.stats.shutdown()
    assert len(rig.tasks) == 0
    assert rig.worker.cancelled
    rig.run()
    rig.stats.request(StatsRequest(VIEW, 99, fid, (SERIES,), ("s",)))
    rig.stats.stop(VIEW)
    rig.run()
    assert len(rig.events) == count


def test_states_are_in_request_order_with_labels(rig: Rig, big_table: Path) -> None:
    fid = rig.open_file(big_table)
    gen = rig.stats.bump(VIEW)
    rig.stats.request(StatsRequest(VIEW, gen, fid, (TS, VALUE), ("Time", "Value")))
    rig.run()
    final = rig.last(gen)
    assert [c.label for c in final.columns] == ["Time", "Value"]
    assert [c.ref for c in final.columns] == [TS, VALUE]
    assert all(isinstance(c, ColumnStatsState) for c in final.columns)


def test_lookups_reuse_the_description_and_its_conventions(rig: Rig, big_table: Path) -> None:
    """``job_plot_open(fresh=False)``: a second request reuses the I/O context's description
    of the file's version, with the convention values the worker read for the first one, so
    ``ts`` is a time column at once and the worker is not asked again (and a plot's rebuilt
    specs are never undone by the statistics)."""
    fid = rig.open_file(big_table)
    rig.ask(fid, [TS, VALUE])
    conventions = [r for r in rig.worker.requests if r.op == WOp.CONVENTIONS]
    assert len(conventions) == 1
    req = rig.ask(fid, [TS, VALUE])
    first = rig.of(req.gen)[0].columns[0]
    assert first.axis is not None
    assert first.axis.kind == "time"
    assert [r for r in rig.worker.requests if r.op == WOp.CONVENTIONS] == conventions


def test_scan_specs_of_both_routes(rig: Rig, series: Path) -> None:
    """``plot_jobs.scan_specs`` (extracted from ``PlotService``): the worker route carries the
    cache fields of the column the open chose and the cadence; the I/O route neither."""
    fid = rig.open_file(series)
    got: list[Outcome] = []
    request = PlotRequest(
        ("t", 0), 0, fid, (SERIES,), None, "line", 1, 1, PixelGrid(0.0, 1.0), 200_000, 0, 7
    )
    rig.io.submit(
        Priority.VISIBLE, ("t", 0), functools.partial(job_plot_open, request=request), got.append
    )
    rig.io.run_pending()
    opened = got[-1].value
    assert isinstance(opened, PlotOpened)
    assert opened.flow == "worker_scan"
    ids = iter(range(40, 50))
    kw: dict[str, Any] = {"view": VIEW, "gen": 5, "next_id": lambda: next(ids)}
    (worker,) = scan_specs(
        opened, route="worker", min_cache_s=0.5, partial_ms=100.0, allowance=7, **kw
    )
    (io,) = scan_specs(opened, route="io", min_cache_s=0.5, partial_ms=100.0, allowance=7, **kw)
    info = opened.ys[0]
    assert (worker.scan_id, io.scan_id) == (40, 41)
    assert (worker.view, worker.gen, worker.path, worker.refs, worker.roles) == (
        VIEW,
        5,
        "/series_1e9",
        (SERIES,),
        ("y",),
    )
    assert worker.file_levels == info.file_levels
    assert worker.cache_key == info.cache_key
    assert worker.cache_final == info.cache_final
    assert worker.cache_dir == opened.cache_dir
    assert worker.emit_from == min(info.ui_from, info.file_levels[0])
    assert (worker.partial_ms, worker.min_cache_s, worker.allow_temporary_budget) == (
        100.0,
        0.5,
        7,
    )
    assert (io.file_levels, io.cache_key, io.cache_final, io.cache_dir, io.cache_cap) == (
        (),
        None,
        None,
        None,
        0,
    )
    assert io.partial_ms == 0.0
    assert io.emit_from == io.ui_from == info.ui_from
    assert worker.pyramid
    assert io.pyramid


# ---------------------------------------------------------------------------------- 5b: folders
def _move_context(rig: Rig, root: Path) -> None:
    """The I/O context's root moved as ``PlotService.set_cache_root`` moves it."""
    from tinyh5.services.plot_jobs import job_plot_set_root

    done: list[Outcome] = []
    rig.io.submit(
        Priority.VISIBLE,
        ("plot-aux", 0),
        functools.partial(job_plot_set_root, root=str(root)),
        done.append,
    )
    rig.io.run_pending()
    assert done
    assert done[0].ok


def test_a_scan_committed_into_a_former_root_is_deleted(
    make: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    """Contract 4.3.3, rule 72: a worker scan submitted with the old folder commits there after
    the move; the statistics service deletes that file (``op="drop"``, keyed per path) and the
    column is exact as before; the root left is a former root."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(io_scan_max_bytes=0, cache_root=old)
    fid = rig.open_file(big_table)
    req = rig.ask(fid, [VALUE], run=False)
    rig.io.run_pending()  # the open answers; the SCAN waits in the worker's queue
    (scan,) = rig.scans()
    spec = cast(ScanSpec, scan.spec)
    assert spec.cache_dir == str(old)
    assert spec.cache_final is not None
    new = tmp_path / "moved" / "pyramids"
    rig.stats.set_cache_root(new)
    assert rig.stats.former_roots() == (old,)
    _move_context(rig, new)
    rig.run()
    assert rig.last(req.gen).columns[0].phase == "exact"
    assert not Path(spec.cache_final).exists()
    assert not old.exists()
    assert any(label.startswith("stats cache drop ") for label in rig.labels())
    # the same root again changes nothing; a former root chosen again is not former
    rig.stats.set_cache_root(Path(str(new) + "/"))
    assert rig.stats.former_roots() == (old,)
    rig.stats.set_cache_root(old)
    assert rig.stats.former_roots() == (new,)
    with pytest.raises(ValueError, match="absolute"):
        rig.stats.set_cache_root(Path("relative"))


def test_a_scan_opened_before_the_move_writes_into_the_new_root(
    make: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    """``set_cache_root`` before the open's answer: the worker scan is retargeted to the new
    root (its cache file lands there and serves the next request, flow A)."""
    old = tmp_path / "cache0" / "pyramids"
    rig = make(io_scan_max_bytes=0, cache_root=old)
    fid = rig.open_file(big_table)
    rig.ask(fid, [VALUE], run=False)
    new = tmp_path / "moved" / "pyramids"
    rig.stats.set_cache_root(new)
    rig.io.run_pending()  # the open (it saw the old root) answers; the SCAN is retargeted
    _move_context(rig, new)
    rig.run()
    (scan,) = rig.scans()
    spec = cast(ScanSpec, scan.spec)
    assert spec.cache_dir == str(new)
    assert spec.cache_final is not None
    assert Path(spec.cache_final).parent == new
    assert Path(spec.cache_final).exists()
    req = rig.ask(fid, [VALUE])
    (cached,) = rig.of(req.gen)
    assert cached.columns[0].phase == "exact"
    assert len(rig.scans()) == 1  # flow A from the new root's file

"""``FakePlot`` (``tests/fakes/plot.py``) answers like ``PlotService`` (M4 contract 4.3, 8.1.2):
it implements ``PlotPort`` and the service's signals, synchronously or with ``QTimer`` delays;
its payloads are real ``plot_types`` records whose levels, statistics, views, histograms and
densities equal the core oracles; its generations, cancels and failure injection follow 3.11.
``FakeWorker``'s generic step jobs drive toy step handlers built on core calls only (no
``plot_scan``): yielded values arrive as ``WProgress``, the return value as the reply, a cancel
between steps closes the job, and ``pid`` names the process."""

from __future__ import annotations

import csv
import math
import os
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.core import oracles
from tests.fakes.grid import synthetic_info
from tests.fakes.plot import FakePlot, length_text, spread_order
from tests.fakes.worker import (
    FAKE_PID_FIRST,
    STEP_CANCELLED,
    WORKER_CRASHED,
    FakeWorker,
    StepJob,
)
from tests.guard import allow_direct_reads
from tinyh5.core import decimate as dec
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileChangedError
from tinyh5.core.filehandle import FileKey
from tinyh5.core.slicer import ReadRequest
from tinyh5.services.cells import FORMAT_SLICE
from tinyh5.services.colspec import column_specs
from tinyh5.services.plot_axes import AxisSpec, axis_for, time_texts
from tinyh5.services.plot_types import (
    CacheInfo,
    CoarseDone,
    CoarsePart,
    ColumnRef,
    CsvRequest,
    DensitySpec,
    ExportDone,
    ExportProgress,
    HistSpec,
    PlotFailed,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    PointsRequest,
    PointsResult,
    ScanResult,
    Siblings,
    SiblingsRequest,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.ports import PlotPort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_protocol import WOp, WProgress, WReply, WRequest

pytestmark = pytest.mark.gui

MiB = 1 << 20
GRID = dec.PixelGrid(58.0, 1141.0)
V0: ViewKey = ("plot", 0)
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


# ---------------------------------------------------------------------------------- helpers
class Events:
    """Every signal of a FakePlot, in order."""

    def __init__(self, plots: FakePlot) -> None:
        self.items: list[tuple[str, object]] = []
        for name in SIGNALS:
            getattr(plots, name).connect(lambda value, name=name: self.items.append((name, value)))

    def of(self, name: str) -> list[Any]:
        return [v for n, v in self.items if n == name]

    @property
    def names(self) -> list[str]:
        return [n for n, _ in self.items]

    def updates(self) -> list[PlotUpdate]:
        return cast("list[PlotUpdate]", self.of("updated"))

    def failures(self) -> list[PlotFailed]:
        return cast("list[PlotFailed]", self.of("failed"))

    def opened(self) -> PlotOpened:
        found = self.of("opened")
        assert len(found) == 1, self.failures()
        return cast("PlotOpened", found[0])

    def clear(self) -> None:
        self.items.clear()


def plot_request(
    plots: FakePlot,
    file_id: int,
    ys: Sequence[ColumnRef],
    x: ColumnRef | None = None,
    *,
    view: ViewKey = V0,
    cap: int = 8 * MiB,
) -> PlotRequest:
    gen = plots.bump(view)
    return PlotRequest(view, gen, file_id, tuple(ys), x, "line", 1200, 800, GRID, 200_000, cap)


@dataclass
class Buffers:
    """The level buffers of one column, filled as the controller fills them (3.5, 4.4.7)."""

    n: int
    dtype: np.dtype[Any]
    ui_from: int
    levels: dict[int, dec.LevelBuffer] = field(default_factory=dict)
    scan_id: int | None = None

    def adopt(self, levels: Sequence[dec.PyramidLevel]) -> None:
        for level in levels:
            buf = self._buf(level.level)
            buf.fill_all(level)

    def feed(self, scan_id: int, deltas: Sequence[dec.PyramidLevel]) -> None:
        if scan_id != self.scan_id:
            for buf in self.levels.values():
                buf.reset()
            self.scan_id = scan_id
        for delta in deltas:
            self._buf(delta.level).append(delta)

    def _buf(self, level: int) -> dec.LevelBuffer:
        buf = self.levels.get(level)
        if buf is None:
            buf = self.levels[level] = dec.LevelBuffer(level, self.n, self.dtype)
        return buf


def buffers_of(plots: FakePlot, opened: PlotOpened, updates: Sequence[PlotUpdate]) -> list[Buffers]:
    """Each column's buffers after ``opened`` and ``updates`` (the deltas of its scans, in the
    order of the scan's refs; a new ``scan_id`` resets them)."""
    infos = [*opened.ys, *([opened.x] if opened.x is not None else [])]
    refs = [info.ref for info in infos]
    scan_refs = {scan.scan_id: scan.refs for scan in plots.scans}
    out = [Buffers(i.n, np.dtype(i.dtype or "f8"), i.ui_from) for i in infos]
    for buf, levels in zip(out, opened.levels, strict=True):
        buf.adopt(levels)
    for update in updates:
        payload = update.partial or update.result
        if payload is None:
            continue
        for ref, deltas in zip(scan_refs[payload.scan_id], payload.deltas, strict=True):
            out[refs.index(ref)].feed(payload.scan_id, deltas)
    return out


def read_column(path: Path, dataset: str, member: str | None = None) -> NDArray[Any]:
    with allow_direct_reads(), h5py.File(path, "r") as f:
        values = f[dataset][()]
    return np.asarray(values[member] if member else values)


def check_levels(buf: Buffers, values: NDArray[Any]) -> None:
    """Every level held equals the brute-force pyramid of ``values``."""
    assert buf.levels, "no level"
    for level, lbuf in buf.levels.items():
        view = lbuf.view()
        assert view.count == dec.level_count(buf.n, level), level
        rec = view.records(0, view.count)
        want = oracles.reduceat_level(values, level)
        assert oracles.compare_records(rec, want, bitwise_first_last=False) == [], level


@pytest.fixture
def plots(qtbot: QtBot) -> Iterator[FakePlot]:
    fake = FakePlot(MemoryBudget(512 * MiB), delay_ms=None)
    yield fake
    fake.close()


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


def walk(n: int, seed: int = 7) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    values = np.cumsum(rng.standard_normal(n))
    values[n // 3 : n // 3 + 50] = np.nan
    values[n // 2] = np.inf
    return values


# ---------------------------------------------------------------------------------- the port
def test_fake_plot_is_a_plot_port_with_the_service_signals(plots: FakePlot) -> None:
    port: PlotPort = plots  # the type checker verifies the protocol
    assert port.worker_available()
    for name in SIGNALS:
        assert isinstance(getattr(type(plots), name), Signal), name
    gen = port.bump(V0)
    assert gen == 1
    assert port.bump(V0) == 2
    assert plots.generation(V0) == 2
    assert [r.op for r in plots.requests] == ["bump", "bump"]


def test_synchronous_delivery_happens_inside_the_call(plots: FakePlot) -> None:
    plots.add_array(1, "/walk", walk(5_000))
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    assert events.names[0] == "opened"
    assert events.opened().flow == "io_scan"
    assert events.updates()[-1].phase == "complete"
    assert plots.pending == 0


def test_delayed_delivery_waits_for_the_event_loop(qtbot: QtBot) -> None:
    plots = FakePlot(MemoryBudget(512 * MiB), delay_ms=0)
    try:
        plots.add_array(1, "/walk", walk(5_000))
        events = Events(plots)
        plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
        assert events.items == []
        assert plots.pending == 1
        qtbot.waitUntil(lambda: bool(events.updates()) and events.updates()[-1].phase == "complete")
        assert events.names[0] == "opened"
        plots.op_delays["open"] = 30
        plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
        events.clear()
        with qtbot.waitSignal(plots.opened, timeout=10_000):
            pass
        assert events.names == ["opened"]
    finally:
        plots.close()


def test_paused_results_wait_for_deliver_one_payload_at_a_time(plots: FakePlot) -> None:
    plots.add_array(1, "/walk", walk(5_000))
    events = Events(plots)
    plots.paused = True
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    assert events.items == []
    assert plots.deliver(1) == 1
    assert events.names == ["opened"]
    assert plots.deliver(1) == 1
    assert events.names == ["opened", "updated"]
    assert events.updates()[0].partial is not None
    plots.resume()
    assert events.updates()[-1].phase == "complete"
    assert not plots.paused


# ---------------------------------------------------------------------------------- open flows
def test_flow_c_levels_stats_and_sortedness_equal_the_oracles(
    plots: FakePlot, big_table: Path
) -> None:
    plots.add_file(1, big_table)
    events = Events(plots)
    ys = [ColumnRef("/table", ("value",)), ColumnRef("/table", ("ts",))]
    x = ColumnRef("/table", ("id",))
    plots.open(plot_request(plots, 1, ys, x))
    opened = events.opened()
    assert opened.flow == "io_scan"
    assert opened.n == 262_144
    assert opened.x is not None
    assert [s.reason for s in (*opened.ys, opened.x)] == [None, None, None]
    assert all(lv == () for lv in opened.levels)
    assert opened.stats == (None, None, None)
    scans = [s for s in plots.scans if s.view == V0 and s.gen == opened.gen]
    assert len(scans) == 1  # one pass over the dataset for its three columns [SC9]
    assert scans[0].roles == ("y", "y", "x")
    assert not scans[0].worker
    assert scans[0].pid == os.getpid()
    updates = [u for u in events.updates() if u.partial or u.result]
    assert [u.phase for u in updates][-1] == "complete"
    assert all(u.partial is None or u.partial.pid == os.getpid() for u in updates)
    result = updates[-1].result
    assert isinstance(result, ScanResult)
    assert result.monotonic == "increasing"  # big_table id
    assert result.cache_path is None  # flow C writes no cache file
    for buf, (member, values) in zip(
        buffers_of(plots, opened, updates),
        [(m, read_column(big_table, "/table", m)) for m in ("value", "ts", "id")],
        strict=True,
    ):
        check_levels(buf, values)
        stats = result.stats[("value", "ts", "id").index(member)]
        counts = oracles.brute_counts(oracles.agg_values(values))
        assert stats.n_finite == counts["n_finite"]
        assert stats.exact


def test_flow_d_series_1e9_coarse_scan_and_cache(
    qtbot: QtBot, huge_sparse: Path, fixtures: FixtureStore, tmp_path: Path
) -> None:
    tasks = TaskRegistry()
    plots = FakePlot(
        MemoryBudget(512 * MiB), delay_ms=None, tasks=tasks, cache_dir=str(tmp_path / "pyr")
    )
    try:
        record = fixtures.info("huge_sparse")["series_1e9"]
        written = [int(c) for c in record["written_chunks"]]
        chunk_rows = int(record["chunks"][0])
        n = int(record["shape"][0])
        plots.add_file(1, huge_sparse)
        events = Events(plots)
        plots.open(plot_request(plots, 1, [ColumnRef("/series_1e9")]))
        opened = events.opened()
        info = opened.ys[0]
        assert opened.flow == "worker_scan"
        assert info.decode_bytes == len(written) * chunk_rows * 8  # 64 MiB > 48 MiB
        assert info.ui_from == 3
        assert info.file_levels
        assert info.cache_key is not None
        assert info.cache_final
        assert opened.cache_dir == str(tmp_path / "pyr")
        coarse = [u.coarse for u in events.updates() if u.coarse is not None]
        parts = [c for c in coarse if isinstance(c, CoarsePart)]
        done = coarse[-1]
        assert isinstance(done, CoarseDone)
        assert (done.complete, done.spans_read, done.spans_total, done.skipped) == (
            True, len(written), len(written), 0,
        )  # fmt: skip
        spans = [s for p in parts for s in p.spans]
        constant = [s for s in spans if s.constant]
        reads = [s for s in spans if not s.constant]
        assert all(s.constant for s in parts[0].spans[: len(constant)])  # fill runs first
        assert sum(s.r1 - s.r0 for s in constant) + done.rows_read == n
        assert [s.r0 // chunk_rows for s in reads] == [written[k] for k in spread_order(16)]
        for span in reads:
            rec = span.records[0]
            assert rec.n == min(span.r1 - span.r0, 1_024)
        updates = [u for u in events.updates() if u.partial or u.result]
        assert all(u.partial.pid == FAKE_PID_FIRST for u in updates if u.partial)
        result = updates[-1].result
        assert isinstance(result, ScanResult)
        assert updates[-1].phase == "complete"
        assert result.stats[0].n_finite == 8_047_104
        assert (result.stats[0].min, result.stats[0].max) == (-1e6, 1e6)
        assert result.monotonic is None  # no X
        assert result.cache_path == info.cache_final
        (buf,) = buffers_of(plots, opened, updates)
        level3 = buf.levels[3].view()
        assert level3.count == dec.level_count(n, 3)
        bucket = dec.level_bucket(3)
        with allow_direct_reads(), h5py.File(huge_sparse, "r") as f:
            ds = f["/series_1e9"]
            for chunk in written:
                r0, r1 = chunk * chunk_rows, min((chunk + 1) * chunk_rows, n)
                values = ds[r0:r1]
                edges = [*list(range(r0, r1, bucket)), r1]
                want = oracles.brute_m4(values, r0, edges)
                got = level3.records(r0 // bucket, -(-r1 // bucket))
                assert oracles.compare_records(got, want, bitwise_first_last=False) == []
        unwritten = level3.records(4 * 2, 4 * 2 + 2)  # chunk 4 (never written): fill NaN
        assert np.isnan(unwritten.vmin).all()
        assert unwritten.nbad.tolist() == [bucket, bucket]
        assert len(tasks) == 0  # the overview task finished
        # flow A: the same column from its cache entry, levels equal to the scan's
        events.clear()
        plots.open(plot_request(plots, 1, [ColumnRef("/series_1e9")]))
        cached = events.opened()
        assert cached.flow == "cached"
        assert cached.ys[0].cache_path == info.cache_final
        assert events.updates() == []
        assert cached.stats[0] == result.stats[0]
        for level in cached.levels[0]:
            held = buf.levels[level.level].view()
            for name in ("vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad"):
                assert np.array_equal(getattr(level, name), getattr(held, name), equal_nan=True)
        plots.cache_info()
        info_before = cast("CacheInfo", events.of("cacheInfo")[-1])
        assert info_before.files == 1
        assert info_before.nbytes > 0
        plots.clear_cache()
        cleared = cast("CacheInfo", events.of("cacheInfo")[-1])
        assert (cleared.files, cleared.nbytes, cleared.freed) == (0, 0, info_before.nbytes)
    finally:
        plots.close()


def test_flow_b_constant_columns_need_no_read(plots: FakePlot, fixtures: FixtureStore) -> None:
    plots.add_file(1, fixtures.path("huge_contig", "huge_contig.h5"))
    events = Events(plots)
    ref = ColumnRef("/contig_200g")
    plots.open(plot_request(plots, 1, [ref], ref))
    opened = events.opened()
    n = opened.n
    assert n == 26_843_545_600
    assert opened.flow == "constant"
    assert opened.monotonic == "constant"
    assert events.updates() == []
    for levels, stats in zip(opened.levels, opened.stats, strict=True):
        assert stats is not None
        assert stats.exact
        assert (stats.n_finite, stats.min, stats.max) == (n, -2.0, -2.0)
        assert [lv.level for lv in levels] == list(
            range(opened.ys[0].ui_from, dec.top_level(n) + 1)
        )
        for level in levels:
            assert level.count == dec.level_count(n, level.level)
            rec = level.records(0, level.count)
            assert (rec.vmin == -2.0).all()
            assert (rec.vmax == -2.0).all()
            assert (rec.nbad == 0).all()
            assert np.array_equal(rec.imin, rec.start)
    assert plots.scans == []


def test_flow_e_without_the_worker_stays_a_coarse_preview(
    plots: FakePlot, huge_sparse: Path
) -> None:
    plots.add_file(1, huge_sparse)
    plots.set_worker_available(False)
    plots.coarse_spans = 4  # the box closes after four read spans
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/series_1e9")]))
    assert events.opened().flow == "coarse_only"
    updates = events.updates()
    done = updates[-1].coarse
    assert isinstance(done, CoarseDone)
    assert updates[-1].phase == "approximate"
    assert (done.complete, done.spans_read, done.spans_total) == (False, 4, 16)
    assert all(u.partial is None and u.result is None for u in updates)
    assert plots.scans == []
    plots.request_hist(V0, ColumnRef("/series_1e9"), HistSpec(None, None, False))
    plots.request_density(V0, None, ColumnRef("/series_1e9"), DensitySpec(None, None, 64, 64))
    assert [(f.op, f.error.kind) for f in events.failures()] == [
        ("hist", "WorkerUnavailable"),
        ("density", "WorkerUnavailable"),
    ]


_NULL = "This dataset has a null dataspace: a type and attributes, no values."
_SCALAR = "This dataset holds a single value. Plots need at least two values."
_TEXT = "Its values are text. Plots need numbers, booleans, enums or times."


@pytest.mark.parametrize(
    ("path", "index", "reason"),
    [
        ("/shapes/null_f4", (0,), _NULL),
        ("/shapes/zero_2d", (0, 0), "This dataset has no values (shape 0 × 5)."),
        ("/shapes/scalar_f8", (0,), _SCALAR),
        ("/dtypes/vlen_utf8", (0,), _TEXT),
    ],
)
def test_columns_that_cannot_be_plotted_carry_their_reason(
    plots: FakePlot, zoo: Path, path: str, index: tuple[int, ...], reason: str
) -> None:
    plots.add_file(1, zoo)
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef(path, (), 0, index)]))
    opened = events.opened()
    assert opened.ys[0].reason == reason
    assert opened.flow == "constant"
    assert opened.levels == ((),)
    assert events.updates() == []


def test_one_value_and_compound_without_numbers(plots: FakePlot) -> None:
    plots.add_array(1, "/row", np.arange(1_000.0).reshape(1, 1_000))
    texts = np.array([(b"a", b"b")] * 4, dtype=[("p", "S1"), ("q", "S1")])
    plots.add_array(1, "/texts", texts)
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/row", (), 0, (0, 3))]))
    assert events.opened().ys[0].reason == (
        "The plotted series has one value. Plots need at least two values."
    )
    events.clear()
    plots.open(plot_request(plots, 1, [ColumnRef("/texts")]))
    assert events.opened().ys[0].reason == (
        "None of its 2 fields holds numbers, booleans, enums or times."
    )


def test_open_failures(plots: FakePlot, zoo: Path) -> None:
    plots.add_file(1, zoo)
    plots.add_array(2, "/a", np.arange(10.0))
    plots.add_array(2, "/b", np.arange(12.0))
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/groups")]))
    plots.open(plot_request(plots, 2, [ColumnRef("/a"), ColumnRef("/b")]))
    plots.open(plot_request(plots, 3, [ColumnRef("/a")]))  # an unknown file
    plots.fail("open", FileChangedError(str(zoo)))
    plots.open(plot_request(plots, 2, [ColumnRef("/a")]))
    failures = events.failures()
    assert [(f.op, f.error.kind) for f in failures] == [
        ("open", "ObjectNotFoundError"),
        ("open", "TinyH5Error"),
        ("open", "FileGoneError"),
        ("open", "FileChangedError"),
    ]
    assert failures[1].error.user_message == length_text("/b", 12, 10)
    assert events.of("opened") == []


# ---------------------------------------------------------------------------------- generations
def test_generations_drop_stale_work(plots: FakePlot) -> None:
    plots.add_array(1, "/walk", walk(5_000))
    events = Events(plots)
    plots.paused = True
    old = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.open(old)
    plots.bump(V0)  # another dataset: the queued open is dropped
    assert plots.pending == 0
    plots.open(old)  # an older generation than the view's: dropped unanswered
    assert plots.pending == 0
    plots.paused = False

    # a slot that bumps while the results arrive: nothing of the old generation follows
    def bump_now(_opened: object) -> None:
        plots.bump(V0)

    plots.opened.connect(bump_now)
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    assert events.names == ["opened"]
    plots.opened.disconnect(bump_now)
    events.clear()
    request = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.open(request)
    view = ViewRequest(V0, request.gen - 1, 1, 1, (ColumnRef("/walk"),), None, 0.0, 4_999.0,
                       0, 5_000, GRID, (1,), (None,))  # fmt: skip
    plots.request_view(view)  # stale: dropped
    assert events.of("viewReady") == []


def test_cancel_drops_everything_but_the_export(plots: FakePlot, tmp_path: Path) -> None:
    plots.add_array(1, "/walk", walk(5_000))
    events = Events(plots)
    request = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.paused = True
    plots.open(request)
    csv_request = CsvRequest(
        V0,
        str(tmp_path / "out.csv"),
        "histogram",
        ("bin_start", "bin_end", "count"),
        (np.arange(3.0), np.arange(1.0, 4.0), np.arange(3)),
        (None, None, None),
        (),
        np.empty(0, np.int16),
    )
    plots.export_csv(csv_request, label="Exporting")
    plots.cancel(V0)
    assert plots.generation(V0) == request.gen  # a cancel is not a bump
    plots.resume()
    assert events.names == ["exportProgress", "exportDone"]
    done = cast("ExportDone", events.of("exportDone")[0])
    assert Path(done.path).read_text("utf-8").splitlines() == [
        "bin_start,bin_end,count",
        "0,1,0",
        "1,2,1",
        "2,3,2",
    ]


def test_file_events_of_the_browse_port_bump_the_views(qtbot: QtBot) -> None:
    class Browse(QObject):
        fileClosed = Signal(object)  # noqa: N815
        fileRefreshed = Signal(object)  # noqa: N815
        fileStateChanged = Signal(object)  # noqa: N815

        def file_path(self, file_id: int) -> str | None:
            del file_id
            return None

    @dataclass
    class Event:
        file_id: int
        state: str = ""

    browse = Browse()
    plots = FakePlot(MemoryBudget(512 * MiB), delay_ms=None, browse=browse)
    try:
        plots.add_array(1, "/walk", walk(5_000))
        events = Events(plots)
        plots.paused = True
        request = plot_request(plots, 1, [ColumnRef("/walk")])
        plots.open(request)
        browse.fileRefreshed.emit(Event(1))
        assert plots.generation(V0) == request.gen + 1
        assert plots.pending == 0
        plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
        browse.fileStateChanged.emit(Event(1, "changed"))
        assert plots.pending == 0
        browse.fileStateChanged.emit(Event(1, "ok"))
        browse.fileClosed.emit(Event(1))
        plots.resume()
        assert events.items == []
    finally:
        plots.close()


# ---------------------------------------------------------------------------------- views
def _expected_points(values: NDArray[Any], edges: NDArray[np.int64]) -> dec.LinePoints:
    rows = slice(int(edges[0]), int(edges[-1]))
    want = oracles.brute_m4(values[rows], int(edges[0]), edges)
    rec = dec.BucketRecords(*(np.asarray(getattr(want, f)) for f in oracles.M4_FIELDS))
    return dec.line_points(rec)


def _same_points(got: dec.LinePoints, want: dec.LinePoints) -> None:
    assert np.array_equal(got.rows, want.rows)
    assert np.array_equal(got.x, want.x)
    assert np.array_equal(got.y, want.y, equal_nan=True)
    assert got.x_exact.all()


def test_views_are_raw_m4_on_the_pixel_grid(plots: FakePlot) -> None:
    values = walk(200_000)
    plots.add_array(1, "/walk", values, chunks=(4_096,))
    events = Events(plots)
    request = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.open(request)
    n = 200_000
    for x0, x1, grid in (
        (0.0, n - 1.0, GRID),
        (1_234.5, 9_876.25, dec.PixelGrid(26.3, 1172.7)),
        (100.0, 160.0, dec.PixelGrid(58.0, 1141.0, stride=2)),
        (0.0, math.log10(n), dec.PixelGrid(58.0, 1141.0, log_x=True)),
    ):
        events.clear()
        view = ViewRequest(V0, request.gen, 7, 1, (ColumnRef("/walk"),), None, x0, x1,
                           0, n, grid, (1,), (None,))  # fmt: skip
        plots.request_view(view)
        (result,) = cast("list[ViewResult]", events.of("viewReady"))
        assert (result.served, result.exact, result.level, result.seq) == (True, True, 0, 7)
        assert (result.x0, result.x1, result.grid) == (x0, x1, grid)
        edges = dec.pixel_edges(x0, x1, grid, n)
        _same_points(result.points[0], _expected_points(values, edges))


def test_a_view_against_an_x_column(plots: FakePlot) -> None:
    n = 20_000
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.uniform(0.5, 1.5, n))
    x[100:110] = np.nan  # rows without a position: their Y breaks the line
    y = rng.standard_normal(n)
    plots.add_array(1, "/x", x)
    plots.add_array(1, "/y", y)
    plots.add_array(1, "/x_down", x[::-1].copy())
    events = Events(plots)
    for xpath in ("/x", "/x_down"):
        events.clear()
        request = plot_request(plots, 1, [ColumnRef("/y")], ColumnRef(xpath))
        plots.open(request)
        assert events.updates()[-1].result is not None
        events.clear()
        x0, x1 = 50.0, 9_000.0
        view = ViewRequest(V0, request.gen, 1, 1, (ColumnRef("/y"),), ColumnRef(xpath), x0, x1,
                           0, n, GRID, (1,), (None,))  # fmt: skip
        plots.request_view(view)
        (result,) = cast("list[ViewResult]", events.of("viewReady"))
        pts = result.points[0]
        assert result.exact
        finite_x = pts.x[np.isfinite(pts.x)]
        assert (np.diff(finite_x) >= 0).all()  # x non-decreasing (a decreasing X reversed)
        xs = x if xpath == "/x" else x[::-1]
        assert np.array_equal(pts.x, xs[pts.rows], equal_nan=True)
        inside = np.isfinite(pts.y)
        assert np.array_equal(pts.y[inside], y[pts.rows[inside]])
        bounds = GRID.boundaries(x0, x1)
        placed = xs[pts.rows[inside]]
        assert ((placed >= bounds[0]) & (placed < bounds[-1])).all()
        assert np.isnan(pts.y[~np.isfinite(xs[pts.rows])]).all()  # no position: a gap
        assert inside.sum() > 1_000


def test_large_views_come_from_the_cache_then_the_worker(qtbot: QtBot, tmp_path: Path) -> None:
    plots = FakePlot(
        MemoryBudget(512 * MiB),
        delay_ms=None,
        cache_dir=str(tmp_path),
        io_scan_max_bytes=0,
        raw_view_max_bytes=64 * 1024,
    )
    try:
        values = walk(300_000)
        plots.add_array(1, "/walk", values, chunks=(16_384,))
        events = Events(plots)
        request = plot_request(plots, 1, [ColumnRef("/walk")], cap=64 * 1024)
        plots.open(request)
        opened = events.opened()
        assert opened.flow == "worker_scan"
        result = events.updates()[-1].result
        assert isinstance(result, ScanResult)
        assert result.cache_path is not None
        ui_from = opened.ys[0].ui_from
        assert ui_from > min(opened.ys[0].file_levels)
        events.clear()
        view = ViewRequest(V0, request.gen, 3, 1, (ColumnRef("/walk"),), None, 0.0, 299_999.0,
                           0, 300_000, GRID, (ui_from,), (result.cache_path,))  # fmt: skip
        plots.request_view(view)
        served, exact = cast("list[ViewResult]", events.of("viewReady"))
        assert (served.served, served.exact) == (True, False)
        assert 1 <= served.level < ui_from
        assert (exact.served, exact.exact, exact.level) == (True, True, 0)
        edges = dec.pixel_edges(0.0, 299_999.0, GRID, 300_000)
        _same_points(exact.points[0], _expected_points(values, edges))
        plots.clear_cache()
        events.clear()
        plots.set_worker_available(False)
        plots.request_view(view)
        (dropped,) = cast("list[ViewResult]", events.of("viewReady"))
        assert (dropped.served, dropped.level, dropped.points) == (False, -1, ())
        assert dropped.dropped_paths == (result.cache_path,)
    finally:
        plots.close()


def test_a_newer_view_replaces_a_queued_one_and_its_refinement(plots: FakePlot) -> None:
    plots.add_array(1, "/walk", walk(50_000))
    plots.raw_view_max_bytes = 0  # every view is refined by the worker
    events = Events(plots)
    request = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.open(request)
    events.clear()
    plots.paused = True

    def view(seq: int) -> ViewRequest:
        return ViewRequest(V0, request.gen, seq, 1, (ColumnRef("/walk"),), None, 0.0,
                           49_999.0, 0, 50_000, GRID, (1,), (None,))  # fmt: skip

    plots.request_view(view(1))
    plots.request_view(view(2))
    assert plots.pending == 1
    plots.deliver(1)  # the served=False answer of seq 2; its refinement is queued
    plots.request_view(view(3))  # replaces the refinement of seq 2
    plots.resume()
    seqs = [(r.seq, r.exact) for r in cast("list[ViewResult]", events.of("viewReady"))]
    assert seqs == [(2, False), (3, False), (3, True)]


# ---------------------------------------------------------------------------------- failures
def test_failure_injection_per_operation(plots: FakePlot, tmp_path: Path) -> None:
    values = walk(20_000)
    plots.add_array(1, "/walk", values)
    events = Events(plots)
    plots.fail("scan", after=1)
    plots.scan_parts = 3
    request = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.open(request)
    assert [u.partial is not None for u in events.updates()] == [True]
    (failure,) = events.failures()
    assert (failure.op, failure.gen, failure.error.kind) == (
        "scan",
        request.gen,
        "CorruptFileError",
    )
    ref = ColumnRef("/walk")
    view = ViewRequest(V0, request.gen, 1, 1, (ref,), None, 0.0, 9.0, 0, 20_000, GRID, (1,),
                       (None,))  # fmt: skip
    cases: list[tuple[str, Callable[[], None]]] = [
        ("view", lambda: plots.request_view(view)),
        (
            "points",
            lambda: plots.request_points(PointsRequest(V0, request.gen, 1, ref, None, 20_000)),
        ),
        ("value", lambda: plots.request_value(ValueRequest(V0, request.gen, 1, 5, ref, None))),
        ("hist", lambda: plots.request_hist(V0, ref, HistSpec(None, None, False))),
        ("density", lambda: plots.request_density(V0, None, ref, DensitySpec(None, None, 8, 8))),
        ("siblings", lambda: plots.siblings(SiblingsRequest(V0, request.gen, 1, "/", 20_000, ""))),
        ("cache", plots.cache_info),
    ]
    for op, call in cases:
        events.clear()
        plots.fail(op)  # type: ignore[arg-type]
        call()
        assert [(f.op, f.error.kind) for f in events.failures()] == [(op, "CorruptFileError")], op
    events.clear()
    plots.fail("export", after=1)
    out = tmp_path / "x.csv"
    column = np.arange(5_000.0)
    plots.export_csv(
        CsvRequest(V0, str(out), "histogram", ("a", "b", "c"), (column, column, column),
                   (None, None, None), (), np.empty(0, np.int16)),
        label="Export",
    )  # fmt: skip
    assert events.names == ["exportProgress", "failed"]
    assert not out.exists()
    assert not Path(str(out) + ".tinyh5-part").exists()


def test_a_worker_crash_mid_scan(plots: FakePlot) -> None:
    plots.add_array(1, "/walk", walk(50_000), chunks=(1_024,))
    plots.io_scan_max_bytes = 0
    events = Events(plots)
    plots.fail("scan", WORKER_CRASHED, after=1)
    request = plot_request(plots, 1, [ColumnRef("/walk")])
    plots.open(request)
    partials = [u.partial for u in events.updates() if u.partial]
    assert len(partials) == 1
    assert partials[0].pid == FAKE_PID_FIRST
    (failure,) = events.failures()
    assert (failure.op, failure.error.kind) == ("scan", "WorkerCrashed")
    assert plots.cleanups == [FAKE_PID_FIRST]
    assert plots.worker_pid == FAKE_PID_FIRST + 1


def test_a_restarted_scan_is_resubmitted_once_then_a_crash(plots: FakePlot) -> None:
    values = walk(60_000)
    plots.add_array(1, "/walk", values, chunks=(2_048,))
    plots.io_scan_max_bytes = 0
    plots.scan_parts = 4
    events = Events(plots)
    plots.restart_scan(after=2)
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    opened = events.opened()
    updates = [u for u in events.updates() if u.partial or u.result]
    first, second = plots.scans
    assert second.restarted
    assert second.scan_id != first.scan_id
    assert second.pid == first.pid + 1
    assert plots.cleanups == [first.pid]
    assert [u.restarted for u in updates] == [False, False, True, False, False, False]
    assert updates[2].partial is not None
    assert updates[2].partial.scan_id == second.scan_id
    (buf,) = buffers_of(plots, opened, updates)  # buffers reset when the new scan_id arrives
    check_levels(buf, values)
    assert events.failures() == []
    # a second restart of the resubmitted scan takes the crash path
    events.clear()
    plots.restart_scan(after=0)
    plots.restart_scan(after=0)
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    assert [(f.op, f.error.kind) for f in events.failures()] == [("scan", "WorkerCrashed")]


def test_stop_scan_from_the_task(qtbot: QtBot, huge_sparse: Path) -> None:
    tasks = TaskRegistry()
    plots = FakePlot(MemoryBudget(512 * MiB), delay_ms=None, tasks=tasks)
    try:
        plots.add_file(1, huge_sparse)
        events = Events(plots)
        plots.paused = True
        plots.open(plot_request(plots, 1, [ColumnRef("/series_1e9")]))
        while not any(u.partial for u in events.updates()):
            assert plots.deliver(1) == 1
        (task,) = list(tasks._tasks.values())
        assert task.label == "Building plot overview of series_1e9"
        assert task.progress is not None
        assert 0.0 < task.progress < 1.0
        tasks.cancel(task.task_id)
        last = events.updates()[-1]
        assert (last.phase, last.partial, last.result, last.coarse) == (
            "approximate", None, None, None,
        )  # fmt: skip
        assert plots.pending == 0
        assert len(tasks) == 0
    finally:
        plots.close()


# ---------------------------------------------------------------------------------- statistics
def test_histograms_equal_numpy(plots: FakePlot) -> None:
    values = walk(30_000)
    plots.add_array(1, "/walk", values)
    ints = np.random.default_rng(5).integers(-40, 60, 30_000).astype(np.int16)
    plots.add_array(1, "/ints", ints)
    plots.add_array(1, "/axis", np.arange(30_000.0))
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/axis")]))
    events.clear()
    plots.request_hist(V0, ColumnRef("/walk"), HistSpec(None, None, False))
    updates = events.updates()
    partials = [u.partial for u in updates if u.partial]
    assert {p.pass_no for p in partials} == {1, 2}
    assert partials[0].passes == 2
    assert all(p.hist is not None and not p.hist.exact for p in partials if p.pass_no == 1)
    result = updates[-1].result
    assert isinstance(result, ScanResult)
    assert result.hist is not None
    hist = result.hist
    finite = values[np.isfinite(values)]
    want, _ = np.histogram(finite, bins=st.FINE_BINS, range=(finite.min(), finite.max()))
    assert hist.exact
    assert np.array_equal(hist.counts, want)
    assert (hist.n_finite, hist.n_nan, hist.n_inf) == (finite.size, 50, 1)
    assert (hist.lo, hist.hi) == (finite.min(), finite.max())
    events.clear()
    plots.request_hist(V0, ColumnRef("/ints"), HistSpec(-40, 59, True))
    updates = events.updates()
    assert all(u.partial is None or u.partial.passes == 1 for u in updates)
    ihist = updates[-1].result.hist if updates[-1].result else None
    assert ihist is not None
    assert ihist.integer
    assert ihist.width == 1
    assert np.array_equal(ihist.counts, np.bincount(ints.astype(np.int64) + 40, minlength=100))


def test_densities_equal_histogram2d(plots: FakePlot) -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal(40_000)
    y = x * 2 + rng.standard_normal(40_000)
    y[::97] = np.nan
    plots.add_array(1, "/x", x)
    plots.add_array(1, "/y", y)
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/y")], ColumnRef("/x")))
    events.clear()
    plots.request_density(V0, ColumnRef("/x"), ColumnRef("/y"), DensitySpec(None, None, 64, 48))
    result = events.updates()[-1].result
    assert isinstance(result, ScanResult)
    assert result.density is not None
    snap = result.density
    good = np.isfinite(y)
    want, _, _ = np.histogram2d(x[good], y[good], bins=(64, 48), range=(snap.x_range, snap.y_range))
    assert np.array_equal(snap.counts, want.T.astype(np.uint32))
    assert (snap.n_in, snap.n_dropped, snap.exact) == (int(good.sum()), int((~good).sum()), True)
    assert snap.x_range == (x.min(), x.max())
    # against the row index, on a log Y axis with a given range (one pass)
    events.clear()
    spec = DensitySpec((0.0, 40_000.0), (-1.0, 1.0), 32, 16, log_y=True)
    plots.request_density(V0, None, ColumnRef("/y"), spec)
    updates = events.updates()
    assert all(u.partial is None or u.partial.passes == 1 for u in updates)
    final = updates[-1].result
    assert final is not None
    assert final.density is not None
    rows = np.arange(40_000.0)
    positive = good & (y > 0)
    want, _, _ = np.histogram2d(
        rows[positive], np.log10(y[positive]), bins=(32, 16), range=((0.0, 40_000.0), (-1.0, 1.0))
    )
    assert np.array_equal(final.density.counts, want.T.astype(np.uint32))
    assert final.density.n_nonpositive == int((good & (y <= 0)).sum())


def test_fake_agrees_with_plot_service_on_cache_files_and_density_units(
    qtbot: QtBot, big_table: Path, tmp_path: Path
) -> None:
    """Wave-2 gate reconciliation with ``PlotService``: a dataset's worker scan caches one
    column (the first that missed the cache), so each reopen of a two-column plot caches one
    more until the open is flow A (wave 2-0 D-1); density ranges and bins are aggregation
    units (D-3): a time X bins its stored counts, not seconds since its origin."""
    plots = FakePlot(
        MemoryBudget(512 * MiB), delay_ms=None, cache_dir=str(tmp_path / "pyr"),
        io_scan_max_bytes=0,
    )  # fmt: skip
    try:
        plots.add_file(1, big_table)
        refs = [ColumnRef("/table", ("value",)), ColumnRef("/table", ("id",))]
        events = Events(plots)
        for k in range(2):
            events.clear()
            plots.open(plot_request(plots, 1, refs))
            opened = events.opened()
            assert opened.flow == "worker_scan"
            info = opened.ys[k]
            assert info.cache_final
            assert info.file_levels
            assert info.cache_key is not None
            for other in opened.ys[:k] + opened.ys[k + 1 :]:
                assert (other.cache_final, other.cache_key, other.file_levels) == (None, None, ())
            result = events.updates()[-1].result
            assert isinstance(result, ScanResult)
            assert result.cache_path == info.cache_final
        events.clear()
        plots.open(plot_request(plots, 1, refs))
        assert events.opened().flow == "cached"
        # a time X: the density's X range is the stored seconds, not seconds since the origin
        n = 50_000
        stamps = np.int64(1_600_000_000) + np.arange(n, dtype=np.int64) * 7
        path = tmp_path / "times.h5"
        with h5py.File(path, "w") as f:
            f["t"] = stamps.view("M8[s]").view(h5py.opaque_dtype(np.dtype("M8[s]")))
            f["y"] = np.sin(np.arange(n) / 100.0)
        plots.add_file(2, path)
        events.clear()
        plots.open(plot_request(plots, 2, [ColumnRef("/y")], ColumnRef("/t")))
        assert events.opened().x is not None
        events.clear()
        plots.request_density(V0, ColumnRef("/t"), ColumnRef("/y"), DensitySpec(None, None, 50, 10))
        final = events.updates()[-1].result
        assert isinstance(final, ScanResult)
        assert final.density is not None
        assert final.density.x_range == (float(stamps[0]), float(stamps[-1]))
        y = np.sin(np.arange(n) / 100.0)
        ranges = (final.density.x_range, final.density.y_range)
        want, _, _ = np.histogram2d(stamps.astype(np.float64), y, bins=(50, 10), range=ranges)
        assert np.array_equal(final.density.counts, want.T.astype(np.uint32))
    finally:
        plots.close()


def test_points_and_values(plots: FakePlot, big_table: Path) -> None:
    plots.add_file(1, big_table)
    plots.add_array(2, "/y", np.array([1.0, -2.0, np.nan, 4.0, 0.0, np.inf]))
    events = Events(plots)
    request = plot_request(plots, 2, [ColumnRef("/y")])
    plots.open(request)
    plots.request_points(PointsRequest(V0, request.gen, 2, ColumnRef("/y"), None, 6, log_y=True))
    result = cast("PointsResult", events.of("pointsReady")[0])
    assert result.rows.tolist() == [0, 3]
    assert (result.n_dropped, result.n_nonpositive) == (2, 2)
    assert result.y.tolist() == [1.0, 4.0]
    assert result.yv.tolist() == [1.0, 4.0]
    value = ColumnRef("/table", ("value",))
    ident = ColumnRef("/table", ("id",))
    request = plot_request(plots, 1, [value], ident)
    plots.open(request)
    plots.request_value(ValueRequest(V0, request.gen, 1, 12_345, value, ident))
    (got,) = cast("list[ValueResult]", events.of("valueReady"))
    stored = read_column(big_table, "/table")
    assert got.row == 12_345
    assert got.y_value == stored["value"][12_345]
    assert type(got.y_value) is np.float64
    assert got.x_value == stored["id"][12_345]
    assert type(got.x_value) is np.int64


def test_csv_export_slices_and_time_texts(plots: FakePlot, tmp_path: Path) -> None:
    rows = np.arange(5_000, dtype=np.int64)
    times = rows * 60  # CF "seconds since 2020-01-01": a time column formatted by timefmt
    spec_axis = _time_axis(times)
    assert spec_axis.kind == "time"
    y = np.linspace(0.0, 1.0, 5_000)
    events = Events(plots)
    out = tmp_path / "plotted.csv"
    request = CsvRequest(V0, str(out), "points", ("row", "x", "y"), (rows, times, y),
                         (None, spec_axis, None), ("walk", "other"),
                         (rows % 2).astype(np.int16))  # fmt: skip
    plots.export_csv(request, label="Exporting")
    progress = cast("list[ExportProgress]", events.of("exportProgress"))
    step = FORMAT_SLICE // 3
    assert [p.rows_done for p in progress] == [*range(step, 5_000, step), 5_000]
    done = cast("ExportDone", events.of("exportDone")[0])
    assert done.nbytes == out.stat().st_size
    with out.open(newline="", encoding="utf-8") as fh:
        lines = list(csv.reader(fh))
    assert lines[0] == ["series", "row", "x", "y"]
    first_slice = time_texts(times[:step], spec_axis)  # formatted per slice (rule 16)
    assert lines[1] == ["walk", "0", first_slice[0], "0"]
    assert [line[2] for line in lines[1 : step + 1]] == first_slice
    assert lines[2][0] == "other"
    assert lines[2][3] == format(y[1], ".17g")
    assert len(lines) == 5_001
    # a cancelled export removes its part file and reports Cancelled
    plots.paused = True
    plots.export_csv(request, label="Exporting")
    plots.deliver(1)
    assert Path(str(out) + ".tinyh5-part").exists()
    plots.cancel_export(V0)
    assert not Path(str(out) + ".tinyh5-part").exists()
    assert [(f.op, f.error.kind) for f in events.failures()] == [("export", "Cancelled")]


def _time_axis(times: NDArray[Any]) -> AxisSpec:
    info = synthetic_info("/t", times.dtype, times.shape)
    spec = column_specs(info, {"units": "seconds since 2020-01-01 00:00:00"}, {})[0]
    return axis_for(spec, dec.Selector.VALUE, origin=int(times[0]))


def test_siblings(plots: FakePlot, fixtures: FixtureStore) -> None:
    plots.add_file(1, fixtures.path("pandas_store", "pandas_store.h5"))
    plots.add_file(2, fixtures.path("wide_group", "wide_group.h5"))
    events = Events(plots)
    plots.siblings(
        SiblingsRequest(V0, plots.generation(V0), 1, "/series", 10_000, "/series/values")
    )
    plots.siblings(SiblingsRequest(V0, plots.generation(V0), 2, "/wide", 3, ""))
    first, second = cast("list[Siblings]", events.of("siblingsReady"))
    assert first.paths == ("/series/index",)
    assert (first.scanned, first.truncated) == (2, False)
    assert (second.scanned, second.truncated) == (1_000, True)


def test_conventions_arrive_as_rebuilt_specs(plots: FakePlot, big_table: Path) -> None:
    plots.add_file(1, big_table)
    events = Events(plots)
    ts = ColumnRef("/table", ("ts",))
    plots.open(plot_request(plots, 1, [ts]))
    opened = events.opened()
    assert opened.pending  # vlen convention attributes are read "by the worker"
    first = events.updates()[0]
    assert first.conventions is not None
    assert len(first.conventions) == 1
    assert (first.partial, first.result, first.coarse) == (None, None, None)
    assert first.conventions[0].member_path == ("ts",)
    events.clear()
    plots.fail("conventions")
    plots.open(plot_request(plots, 1, [ts]))
    failed_specs = events.updates()[0].conventions
    assert failed_specs is not None
    assert not failed_specs[0].pending


def test_scale_offers_and_cache_cap(plots: FakePlot, zoo: Path) -> None:
    plots.add_file(1, zoo)
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/netcdf/temperature", (), 0, (0, 0, 0))]))
    opened = events.opened()
    assert opened.scales  # the dataset's dimension scales are offered as X
    assert opened.cache_dir is None
    assert opened.ys[0].file_levels == ()
    plots.set_cache_cap(0)
    assert plots.cache_cap == 0
    plots.end_raise(V0)
    assert [r.op for r in plots.requests][-2:] == ["set_cache_cap", "end_raise"]


# ---------------------------------------------------------------------------------- FakeWorker
@dataclass(frozen=True)
class ToyScanSpec:
    """Stands for a ``ScanSpec``: one column of a file, scanned in chunks of ``step`` rows."""

    path: str
    n: int
    step: int


def toy_scan(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """A toy SCAN handler on core calls: per step one window read by the worker's Slicer and
    fed to a ``PyramidBuilder`` and ``Moments``; yields ``ScanPartial``-like progress and
    returns the exact ``ColumnStats`` (its ``finally`` records that it was closed)."""
    spec = request.spec
    assert isinstance(spec, ToyScanSpec)
    builder = dec.PyramidBuilder(spec.n, np.dtype(np.float64), emit_from=1)
    moments = st.Moments()
    CLOSED[request.rid] = False
    try:
        for r0 in range(0, spec.n, spec.step):
            r1 = min(spec.n, r0 + spec.step)
            job.check()
            with job.slicer.read(
                job.handle(), ReadRequest(spec.path, selection=slice(r0, r1), use_cache=False)
            ) as result:
                block = np.asarray(result.array, dtype=np.float64)
            builder.feed(block)
            moments.update(block)
            yield (r1, builder.take_deltas(), moments.result(rows=spec.n, exact=False))
        builder.finish()
        return moments.result(rows=spec.n, exact=True)
    finally:
        CLOSED[request.rid] = True


CLOSED: dict[int, bool] = {}


def test_fake_worker_drives_step_handlers(qtbot: QtBot, fixtures: FixtureStore) -> None:
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs={WOp.SCAN: toy_scan})
    try:
        key = FileKey.from_path(path)
        file_key = (key.size, key.mtime_ns, key.inode, key.dev)
        replies: list[WReply] = []
        progress: list[WProgress] = []
        spec = ToyScanSpec("/series_1e9", 1_200_000, 400_000)
        rid = worker.submit(
            WOp.SCAN, file_path=str(path), file_key=file_key, spec=spec,
            priority=Priority.METADATA, on_reply=replies.append, on_progress=progress.append,
        )  # fmt: skip
        assert worker.pid == FAKE_PID_FIRST
        assert worker.run_pending(max_jobs=1) == 1
        assert [p.rid for p in progress] == [rid]
        assert replies == []
        rows, deltas, _ = cast("tuple[int, tuple[dec.PyramidLevel, ...], st.ColumnStats]",
                               progress[0].value)  # fmt: skip
        assert rows == 400_000
        assert deltas[0].count == 400_000 // 64
        assert progress[0].files_open == 1
        assert progress[0].worker_used >= 0
        worker.run_pending()
        assert len(progress) == 3
        assert progress[0] is not progress[1]
        (reply,) = replies
        assert reply.ok
        assert reply.rid == rid
        stats = cast("st.ColumnStats", reply.value)
        with allow_direct_reads(), h5py.File(path, "r") as f:
            values = f["/series_1e9"][: spec.n]
        assert stats.exact
        assert stats.n_finite == int(np.isfinite(values).sum()) == spec.n
        assert (stats.min, stats.max) == (float(values.min()), float(values.max()))
        assert CLOSED[rid]
        # a cancel between steps closes the generator at once; nothing more arrives
        progress.clear()
        rid2 = worker.submit(
            WOp.SCAN, file_path=str(path), file_key=file_key, spec=spec,
            on_reply=replies.append, on_progress=progress.append,
        )  # fmt: skip
        worker.run_pending(max_jobs=1)
        assert not CLOSED[rid2]
        worker.cancel(rid2)
        assert CLOSED[rid2]
        assert worker.run_pending() == 0
        assert len(progress) == 1
        assert len(replies) == 1
        # a file close ends a live step job with Cancelled
        rid3 = worker.submit(
            WOp.SCAN, file_path=str(path), file_key=file_key, spec=spec, on_reply=replies.append,
        )  # fmt: skip
        worker.run_pending(max_jobs=1)
        worker.close_file(str(path))
        assert replies[-1].rid == rid3
        assert replies[-1].error == STEP_CANCELLED
        assert CLOSED[rid3]
    finally:
        worker.close()


def test_spread_order() -> None:
    assert spread_order(8) == [0, 7, 4, 2, 6, 1, 5, 3]
    assert spread_order(0) == []
    assert spread_order(1) == [0]
    assert spread_order(2) == [0, 1]
    for n in (3, 5, 16, 17, 100, 1_000):
        order = spread_order(n)
        assert sorted(order) == list(range(n))
        assert order[:2] == [0, n - 1]


# ---------------------------------------------------------------------------------- edge cases
def test_all_nan_and_uint64_near_2_64(plots: FakePlot) -> None:
    nan = np.full(3_000, np.nan)
    big = (np.uint64(2**64 - 1) - np.arange(5_000, dtype=np.uint64)[::-1]).copy()
    big[::7] = np.uint64(2**63 + 5)
    plots.add_array(1, "/nan", nan)
    plots.add_array(1, "/big", big)
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/nan")]))
    for path, values in (("/nan", nan), ("/big", big)):
        events.clear()
        plots.open(plot_request(plots, 1, [ColumnRef(path)]))
        opened = events.opened()
        result = events.updates()[-1].result
        assert isinstance(result, ScanResult)
        (buf,) = buffers_of(plots, opened, events.updates())
        check_levels(buf, values)
        stats = result.stats[0]
        if path == "/nan":
            assert (stats.n_finite, stats.n_nan, stats.min, stats.max) == (0, 3_000, None, None)
        else:
            assert (stats.min, stats.max) == (2**63 + 5, 2**64 - 1)
            assert type(stats.max) is int
    # histograms: no finite value, and integers near 2**64 binned exactly
    events.clear()
    plots.request_hist(V0, ColumnRef("/nan"), HistSpec(None, None, False))
    hist = events.updates()[-1].result
    assert hist is not None
    assert hist.hist is not None
    assert (int(hist.hist.counts.sum()), hist.hist.n_nan) == (0, 3_000)
    events.clear()
    plots.request_hist(V0, ColumnRef("/big"), HistSpec(None, None, True))
    ihist = events.updates()[-1].result
    assert ihist is not None
    assert ihist.hist is not None
    assert ihist.hist.integer
    assert (ihist.hist.lo, ihist.hist.hi) == (2**63 + 5, 2**64 - 1)
    assert int(ihist.hist.counts.sum()) == 5_000


def test_huge_chunks_are_left_out_of_the_coarse_preview(plots: FakePlot, huge_sparse: Path) -> None:
    plots.add_file(1, huge_sparse)
    plots.set_worker_available(False)
    events = Events(plots)
    plots.open(plot_request(plots, 1, [ColumnRef("/bigchunk_128m", (), 0, (0, 0))]))
    opened = events.opened()
    assert opened.flow == "coarse_only"
    assert opened.ys[0].decode_bytes == 128 * MiB
    parts = [u.coarse for u in events.updates() if isinstance(u.coarse, CoarsePart)]
    assert all(span.constant for part in parts for span in part.spans)  # only the fill run
    done = events.updates()[-1].coarse
    assert isinstance(done, CoarseDone)
    assert (done.spans_read, done.spans_total, done.skipped, done.rows_read) == (0, 1, 1, 0)


def test_close_while_busy_delivers_nothing(qtbot: QtBot, tmp_path: Path) -> None:
    tasks = TaskRegistry()
    plots = FakePlot(MemoryBudget(512 * MiB), delay_ms=None, tasks=tasks, io_scan_max_bytes=0)
    plots.add_array(1, "/walk", walk(50_000))
    events = Events(plots)
    plots.paused = True
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    plots.deliver(2)  # opened and the first coarse part: the overview task is registered
    plots.export_csv(
        CsvRequest(V0, str(tmp_path / "x.csv"), "histogram", ("a",), (np.arange(10_000.0),),
                   (None,), (), np.empty(0, np.int16)),
        label="Export",
    )  # fmt: skip
    plots.deliver(1)
    assert len(tasks) == 2
    plots.close()
    assert len(tasks) == 0
    assert plots.pending == 0
    count = len(events.items)
    plots.resume()
    plots.open(plot_request(plots, 1, [ColumnRef("/walk")]))
    assert len(events.items) == count
    assert list(tmp_path.iterdir()) == []


def test_a_failed_preview_or_dataset_scan_leaves_the_rest_going(plots: FakePlot) -> None:
    plots.add_array(1, "/a", walk(30_000, seed=1), chunks=(1_024,))
    plots.add_array(1, "/b", walk(30_000, seed=2), chunks=(1_024,))
    plots.io_scan_max_bytes = 0
    events = Events(plots)
    plots.fail("coarse", after=1)
    plots.fail("scan", match=lambda path: path == "/a")
    plots.open(plot_request(plots, 1, [ColumnRef("/a"), ColumnRef("/b")]))
    failures = events.failures()
    assert [(f.op, f.error.kind) for f in failures] == [
        ("coarse", "CorruptFileError"),
        ("scan", "CorruptFileError"),
    ]
    coarse = [u.coarse for u in events.updates() if u.coarse is not None]
    assert len(coarse) == 1  # one part, then the preview stopped (no CoarseDone)
    results = [u.result for u in events.updates() if u.result is not None]
    assert [r.path for r in results] == ["/b"]
    assert events.updates()[-1].phase == "complete"

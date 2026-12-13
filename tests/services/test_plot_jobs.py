"""``services.plot_jobs`` (Milestone 4 contract 4.2.4, 3.3-3.6, 3.9, 8.1.2): the plot's I/O-thread
jobs, run on the test thread exactly as the I/O thread runs them (``job(ctx, token)``,
continuations included), on the ci fixtures and tmp files; values are compared with the core
oracles over plain h5py reads (under ``guard.allow_direct_reads``)."""

from __future__ import annotations

import csv
import functools
import gc
import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles as orc
from tests.services.plain import assert_plain
from tests.timing import limit
from tinyh5.core import decimate as dm
from tinyh5.core import stats as st
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import ObjectNotFoundError, SelectionError, TinyH5Error
from tinyh5.core.pyramidfile import PyramidReader, PyramidWriter
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import cells
from tinyh5.services import plot_axes as pa
from tinyh5.services import plot_jobs as pj
from tinyh5.services import plot_scan as ps
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.io_context import IoContext, job_open
from tinyh5.services.plot_axes import AxisSpec, axis_for, to_coords
from tinyh5.services.plot_cache import TEMP_MAX_AGE_S, CacheKey
from tinyh5.services.plot_types import (
    CacheInfo,
    ChartType,
    CoarseDone,
    CoarsePart,
    CoarseRequest,
    ColumnRef,
    CsvRequest,
    ExportDone,
    ExportProgress,
    PlotOpened,
    PlotRequest,
    PointsRequest,
    PointsResult,
    ScanPartial,
    ScanResult,
    ScanSpec,
    SeriesInfo,
    Siblings,
    SiblingsRequest,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.requests import Cancelled, CancelToken, Continue, Generations

type Array = NDArray[Any]

VIEW = ("plot", 0)
GRID = dm.PixelGrid(58.0, 1141.0)
SERIES_N = 10**9
SERIES_CHUNK = 1 << 19
SERIES_WRITTEN = (0, 1, 2, 3, 270, 424, 953, 954, 955, 956, 1190, 1466, 1568, 1904, 1906, 1907)


# ---------------------------------------------------------------------------------- helpers
def token() -> CancelToken:
    return CancelToken(Generations(), VIEW, 0)


@dataclass
class Drained:
    """Every delivery of one job (continuations included) and the slices it ran."""

    values: list[object] = field(default_factory=list)
    slices: int = 0
    durations_ms: list[float] = field(default_factory=list)

    @property
    def final(self) -> object:
        return self.values[-1]

    @property
    def partials(self) -> list[object]:
        return self.values[:-1]


def drain(ctx: IoContext, job: Callable[..., object], tok: CancelToken | None = None) -> Drained:
    """Run ``job`` and its continuations as the I/O thread does; every value must be plain."""
    tok = tok if tok is not None else token()
    out = Drained()
    while True:
        t0 = time.perf_counter()
        value = job(ctx, tok)
        out.durations_ms.append((time.perf_counter() - t0) * 1e3)
        out.slices += 1
        if isinstance(value, Continue):
            if value.value is not None:
                assert_plain(value.value, max_items=None)
                out.values.append(value.value)
            job = value.next_job
            continue
        if value is not None:
            assert_plain(value, max_items=None)
        out.values.append(value)
        return out


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def ctx(budget: MemoryBudget, tmp_path: Path) -> Iterator[IoContext]:
    context = IoContext(budget, cache_root=tmp_path / "cache" / "pyramids")
    cache = context.plot_cache
    assert cache is not None
    cache.min_free = 0  # decisions must not depend on this Mac's free disk
    yield context
    context.close_all()
    assert budget.used() == 0, budget.snapshot()


@pytest.fixture
def bare() -> Iterator[IoContext]:
    """A context without a cache root (the disk cache is off), with a budget of its own."""
    own = MemoryBudget(512 * MiB)
    context = IoContext(own)
    yield context
    context.close_all()
    assert own.used() == 0, own.snapshot()


def open_file(ctx: IoContext, path: Path | str, file_id: int = 1) -> None:
    job_open(ctx, token(), file_id=file_id, path=str(path))


def request(
    ys: Sequence[ColumnRef],
    x: ColumnRef | None = None,
    *,
    file_id: int = 1,
    cap: int = 8 * MiB,
    chart: ChartType = "line",
) -> PlotRequest:
    return PlotRequest(
        VIEW,
        0,
        file_id,
        tuple(ys),
        x,
        chart,
        1200,
        800,
        GRID,
        200_000,
        cap,
    )


def plot_open(ctx: IoContext, req: PlotRequest, **kw: Any) -> tuple[PlotOpened, Drained]:
    drained = drain(ctx, functools.partial(pj.job_plot_open, request=req, **kw))
    opened = drained.final
    assert isinstance(opened, PlotOpened)
    assert drained.partials == []  # Continue(None, next) only
    return opened, drained


def direct(path: Path | str, name: str, selection: Any = ()) -> Array:
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        out: Array = np.asarray(f[name][selection])
        return out


def series_values(r0: int, r1: int) -> NDArray[np.float64]:
    rows = np.arange(r0, r1, dtype=np.int64)
    values = (rows % 65_536).astype(np.float64) - 32_768.0
    values[rows % 1_000_003 == 7] = 1e6
    values[rows % 999_983 == 11] = -1e6
    return values


def scan_levels(
    deltas: Sequence[tuple[dm.PyramidLevel, ...]], n: int, dtype: np.dtype[Any]
) -> dict[int, dm.LevelBuffer]:
    buffers: dict[int, dm.LevelBuffer] = {}
    for group in deltas:
        for delta in group:
            buffers.setdefault(delta.level, dm.LevelBuffer(delta.level, n, dtype))
            buffers[delta.level].append(delta)
    return buffers


def records(level: dm.PyramidLevel) -> dm.BucketRecords:
    return level.records(level.j0, level.j0 + level.count)


def write_cache(ctx: IoContext, info: SeriesInfo, *, file_id: int = 1) -> Path:
    """What the worker does for a SCAN with ``file_levels`` (4.2.6): the scan's sink is a
    ``PyramidWriter`` at ``temp_path``; ``finish`` and ``commit`` at the end."""
    cache = ctx.plot_cache
    assert cache is not None
    assert info.cache_key is not None
    assert info.file_levels
    key = CacheKey.from_json(info.cache_key)
    handle = ctx.handle(file_id)
    spec = ScanSpec(
        VIEW, 0, 1, info.ref.path, (info.ref,), ("y",), info.n, True,
        min(info.ui_from, info.file_levels[0]), info.ui_from, info.file_levels,
        str(cache.root), cache.cap, 0, info.cache_final, info.cache_key, 0.0, None, None, (),
        0.0, 0.0, 0.0,
    )  # fmt: skip
    writer = PyramidWriter(
        str(cache.temp_path(key, os.getpid())), info.n, np.dtype(key.dtype), info.file_levels,
        key.as_json(),
    )  # fmt: skip
    state = ps.plan_scan(ctx.slicer, handle, spec, columns=(info.column,), sink=writer)
    try:
        while ps.scan_step(state, ctx.slicer, handle, check=lambda: None):
            ps.scan_partial(state, now=time.monotonic())
        ps.scan_result(state)
        writer.finish(*ps.sink_header(state))
        final = cache.commit(Path(writer.path), key)
    finally:
        ps.close_scan(state)
        writer.abort()
    assert final is not None
    assert str(final) == info.cache_final
    return final


@pytest.fixture
def series(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


# ---------------------------------------------------------------------------------- constants
def test_constants_follow_the_contract() -> None:
    assert pj.PLOT_SLICE_MS == 20.0
    assert pj.COARSE_BOX_MS == 400.0
    assert 48 * MiB == pj.IO_SCAN_MAX_BYTES
    assert 24 * MiB == pj.RAW_VIEW_IO_MAX_BYTES
    assert 256 * MiB == pj.WORKER_RAW_MAX_BYTES
    assert pj.SIBLING_LINKS_MAX == 1_000
    assert pj.zero_size_text((0, 5)) == "This dataset has no values (shape 0 × 5)."
    assert pj.length_text("/a", 12, 10) == (
        "'/a' has 12 values; this plot has 10 rows. Only datasets of the same length can be "
        "plotted together."
    )


# ---------------------------------------------------------------------------------- open flows
def test_flow_b_is_arithmetic_for_unallocated_contiguous_data(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/contig_200g`` (2.68 x 10^10 rows, fill -2.0): flow B with every UI level and the exact
    statistics by arithmetic, one Continue for its one dataset, and no read at all."""
    open_file(ctx, fixtures.path("huge_contig", "huge_contig.h5"))
    reads: list[object] = []
    real_read = Slicer.read

    def spy(self: Slicer, *a: Any, **k: Any) -> Any:
        reads.append(a)
        return real_read(self, *a, **k)

    monkeypatch.setattr(Slicer, "read", spy)
    opened, drained = plot_open(ctx, request([ColumnRef("/contig_200g")]))
    assert reads == []
    assert drained.slices == 2  # one Continue per dataset, then the record
    assert opened.flow == "constant"
    (info,) = opened.ys
    n = 26_843_545_600
    assert opened.n == info.n == n
    assert info.fill is not None
    assert info.fill.constant
    assert info.decode_bytes == 0
    levels = opened.levels[0]
    assert [lv.level for lv in levels] == list(range(info.ui_from, dm.top_level(n) + 1))
    for lv in levels:
        assert lv.count == dm.level_count(n, lv.level)
        rec = records(lv)
        assert np.all(rec.vmin == -2.0)
        assert np.all(rec.vmax == -2.0)
        assert np.all(rec.nbad == 0)
    stats = opened.stats[0]
    assert stats is not None
    assert stats.exact
    assert (stats.min, stats.max, stats.n_finite, stats.std) == (-2.0, -2.0, n, 0.0)
    assert opened.monotonic is None  # no X column
    assert_plain(opened, max_items=None)


def test_flow_c_for_small_columns_and_its_scan(big_table: Path, ctx: IoContext) -> None:
    """big_table ``value`` and ``id``: flow C (both decode 11 MiB); ``job_plot_scan``'s levels
    and statistics equal the oracles over the stored values."""
    open_file(ctx, big_table)
    refs = [ColumnRef("/table", ("value",)), ColumnRef("/table", ("id",))]
    opened, drained = plot_open(ctx, request(refs))
    assert opened.flow == "io_scan"
    assert drained.slices == 2  # one dataset
    assert all(s.file_levels == () and s.cache_key is None for s in opened.ys)
    assert sum(s.decode_bytes for s in opened.ys) <= pj.IO_SCAN_MAX_BYTES
    table = direct(big_table, "/table")
    spec = ScanSpec(
        VIEW, 0, 5, "/table", tuple(refs), ("y", "y"), opened.n, True, 1, 1, (), None, 0, 0,
        None, None, 0.0, None, None, (), 0.0, 0.0, 0.0,
    )  # fmt: skip
    out = drain(ctx, functools.partial(pj.job_plot_scan, spec=spec, file_id=1))
    result = out.final
    assert isinstance(result, ScanResult)
    assert all(isinstance(p, ScanPartial) for p in out.partials)
    for k, (name, dtype) in enumerate((("value", "f8"), ("id", "i8"))):
        values = np.asarray(table[name])
        deltas = [cast(ScanPartial, p).deltas[k] for p in out.partials] + [result.deltas[k]]
        buffers = scan_levels(deltas, opened.n, np.dtype(dtype))
        assert sorted(buffers) == list(range(1, dm.top_level(opened.n) + 1))
        for level, buf in buffers.items():
            want = orc.reduceat_level(values, level)
            assert orc.compare_records(records(buf.view()), want) == [], (name, level)
        counts = orc.brute_counts(values)
        assert result.stats[k].exact
        assert result.stats[k].n_finite == counts["n_finite"]
        assert (result.stats[k].min, result.stats[k].max) == (counts["min"], counts["max"])


def test_io_scan_continues_between_segments_every_slice(
    tmp_path: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``job_plot_scan`` returns ``Continue`` at the first segment boundary after
    ``PLOT_SLICE_MS``: within a slice no step starts after the deadline, and each slice
    delivers a partial (``partial_ms=0``). A 4 Mi-row gzip column in 4 MiB chunks: 4 segments
    of 8 MiB."""
    path = tmp_path / "steps.h5"
    n = 1 << 22
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "v", data=np.sin(np.arange(n) / 1e4), chunks=(1 << 19,), compression="gzip"
        )
    open_file(ctx, path)
    ref = ColumnRef("/v")
    steps: list[tuple[float, float]] = []
    real_step = ps.scan_step

    def timed(*a: Any, **k: Any) -> bool:
        t0 = time.monotonic()
        more = real_step(*a, **k)
        steps.append((t0, time.monotonic()))
        return more

    monkeypatch.setattr(ps, "scan_step", timed)
    spec = ScanSpec(
        VIEW, 0, 6, "/v", (ref,), ("y",), n, True, 1, 1, (), None, 0, 0, None, None,
        0.0, None, None, (), 0.0, 0.0, 0.0,
    )  # fmt: skip
    slices: list[list[tuple[float, float]]] = []
    job: Callable[..., object] = functools.partial(pj.job_plot_scan, spec=spec, file_id=1)
    partials = 0
    while True:
        steps.clear()
        start = time.monotonic()
        value = job(ctx, token())
        slices.append([(a - start, b - start) for a, b in steps])
        if isinstance(value, Continue):
            partials += isinstance(value.value, ScanPartial)
            job = value.next_job
            continue
        assert isinstance(value, ScanResult)
        break
    assert sum(len(s) for s in slices) >= 4
    for s in slices:
        for a, _ in s[1:]:
            assert a < pj.PLOT_SLICE_MS / 1e3, s  # no step starts after the deadline
    assert partials == len(slices) - 1
    assert len(slices) >= 2


def test_flow_d_decides_the_cache_file_on_this_thread(
    series: Path, ctx: IoContext, bare: IoContext
) -> None:
    """``/series_1e9`` decodes 64 MiB: flow D (``"worker_scan"``; PlotService makes it E without
    the worker). With a cache root the decisions of 3.9 come with it (levels from the finest
    whose file fits a quarter of the cap; key, final path); without a root, none."""
    open_file(ctx, series)
    opened, drained = plot_open(ctx, request([ColumnRef("/series_1e9")]))
    assert drained.slices == 2
    assert opened.flow == "worker_scan"
    (info,) = opened.ys
    assert info.decode_bytes == 16 * 4 * MiB
    assert info.ui_from == 3  # 10^9 float64 at an 8 MiB cap [DC11]
    assert info.file_levels == (2, 3, 4)  # level 1 (547 MB) is above 1 GiB // 4
    cache = ctx.plot_cache
    assert cache is not None
    assert opened.cache_dir == str(cache.root)
    assert (opened.cache_cap, opened.cache_min_free) == (cache.cap, cache.min_free)
    assert info.cache_key is not None
    key = CacheKey.from_json(info.cache_key)
    handle = ctx.handle(1)
    assert key == CacheKey(
        os.path.abspath(handle.key.path), handle.key.size, handle.key.mtime_ns, "/series_1e9",
        ColumnRef("/series_1e9").cache_column(), "float64", (SERIES_N,),
    )  # fmt: skip
    assert info.cache_final == str(cache.root / key.name())
    assert info.cache_path is None
    assert info.fill is not None
    assert info.fill.listed
    assert not cache.root.exists() or list(cache.root.iterdir()) == []  # nothing written
    # a cap too small for any level: no file
    ctx.set_plot_cache_cap(64 * 1024)
    small, _ = plot_open(ctx, request([ColumnRef("/series_1e9")]))
    assert small.ys[0].file_levels == ()
    assert small.ys[0].cache_key is None
    # without a cache root
    open_file(bare, series)
    plain, _ = plot_open(bare, request([ColumnRef("/series_1e9")]))
    assert plain.flow == "worker_scan"
    assert plain.cache_dir is None
    assert plain.cache_cap == 0
    assert plain.ys[0].file_levels == ()
    assert plain.ys[0].cache_key is None


def test_flow_a_reads_the_ui_levels_from_the_cache_file(series: Path, ctx: IoContext) -> None:
    """After a scan committed ``/series_1e9``'s file, a reopen hits (flow A): its UI levels and
    statistics come from the file, one Continue per dataset and per column; a damaged file is
    deleted and the open takes the scan's flow again."""
    open_file(ctx, series)
    req = request([ColumnRef("/series_1e9")])
    first, _ = plot_open(ctx, req)
    final = write_cache(ctx, first.ys[0])
    opened, drained = plot_open(ctx, req)
    assert opened.flow == "cached"
    assert drained.slices == 3  # the dataset, the column's levels, the record
    (info,) = opened.ys
    assert info.cache_path == str(final)
    assert info.ui_from == 3
    levels = opened.levels[0]
    assert [lv.level for lv in levels] == [3, 4]
    for lv in levels:
        rec = records(lv)
        assert rec.n == dm.level_count(SERIES_N, lv.level)
        # each chunk written or not: a written bucket holds the saw's extremes
        b = dm.level_bucket(lv.level)
        for j in (0, 4, rec.n - 1):
            r0, r1 = j * b, min((j + 1) * b, SERIES_N)
            chunks = range(r0 // SERIES_CHUNK, -(-r1 // SERIES_CHUNK))
            if any(c in SERIES_WRITTEN for c in chunks):
                assert np.isfinite(rec.vmin[j])
            else:
                assert np.isnan(rec.vmin[j])
                assert rec.nbad[j] == r1 - r0
    stats = opened.stats[0]
    assert stats is not None
    assert stats.exact
    assert stats.n_finite == 8_047_104
    assert (stats.min, stats.max) == (-1e6, 1e6)
    # a damaged file is a miss: deleted, and the open scans again
    ctx.close_readers([str(final)])
    final.write_bytes(b"not a pyramid")
    again, _ = plot_open(ctx, req)
    assert again.flow == "worker_scan"
    assert not final.exists()
    assert again.ys[0].file_levels == (2, 3, 4)


def test_one_continue_per_dataset_and_unequal_lengths(tmp_path: Path, ctx: IoContext) -> None:
    path = tmp_path / "three.h5"
    with h5py.File(path, "w") as f:
        for name in ("a", "b", "c"):
            f[name] = np.arange(10.0)
        f["long"] = np.arange(12.0)
    open_file(ctx, path)
    refs = [ColumnRef("/a"), ColumnRef("/b"), ColumnRef("/c")]
    opened, drained = plot_open(ctx, request(refs[:2], x=refs[2]))
    assert drained.slices == 4  # three datasets, then the record
    assert opened.flow == "io_scan"
    assert opened.x is not None
    assert opened.x.ref == refs[2]
    with pytest.raises(TinyH5Error) as err:
        plot_open(ctx, request([ColumnRef("/a"), ColumnRef("/long")]))
    assert err.value.user_message == (
        "'/long' has 12 values; this plot has 10 rows. Only datasets of the same length can be "
        "plotted together."
    )
    with pytest.raises(ObjectNotFoundError):
        plot_open(ctx, request([ColumnRef("/")]))
    with pytest.raises(ObjectNotFoundError):
        plot_open(ctx, request([ColumnRef("/a", ("nope",))]))


def test_reasons_of_4_6(tmp_path: Path, ctx: IoContext, fixtures: FixtureStore) -> None:
    """Every series that cannot be plotted carries its 4.6 text; with no plottable Y the flow is
    B with nothing to compute."""
    path = tmp_path / "states.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("null", data=h5py.Empty("f8"))
        f["scalar"] = 3.0
        f.create_dataset("zero", shape=(0, 5), dtype="f8")
        f["row"] = np.zeros((1, 1000))
        f["text"] = np.array([b"a", b"b"])
        f["strings"] = np.array([(b"a", b"b")], dtype=[("p", "S1"), ("q", "S1")])
        # a scalar compound (zoo /shapes/scalar_compound): the panel's default series names no
        # member, and the reason comes before the member lookup (wave 4)
        f["scalar_compound"] = np.array((1.5, 2), dtype=[("a", "f8"), ("b", "i4")])
    open_file(ctx, path)
    cases = [
        (ColumnRef("/null"), pj.NULL_TEXT),
        (ColumnRef("/scalar"), pj.SCALAR_TEXT),
        (ColumnRef("/zero", index=(0, 0)), "This dataset has no values (shape 0 × 5)."),
        (ColumnRef("/row", index=(0, 3)), pj.ONE_VALUE_TEXT),
        (ColumnRef("/text"), "Its values are text. Plots need numbers, booleans, enums or times."),
        (
            ColumnRef("/strings"),
            "None of its 2 fields holds numbers, booleans, enums or times.",
        ),
        (ColumnRef("/scalar_compound"), pj.SCALAR_TEXT),
        (ColumnRef("/scalar_compound", ("a",)), pj.SCALAR_TEXT),
    ]
    for ref, text in cases:
        opened, _ = plot_open(ctx, request([ref]))
        assert opened.ys[0].reason == text, ref
        assert opened.flow == "constant"
        assert opened.levels == ((),)
        assert opened.stats == (None,)
    open_file(ctx, fixtures.path("zoo", "zoo.h5"), file_id=2)
    opened, _ = plot_open(ctx, request([ColumnRef("/dtypes/vlen_utf8")], file_id=2))
    assert opened.ys[0].reason is not None
    assert opened.ys[0].reason.startswith("Its values are ")


def test_virtual_data_is_plotted_through_windows(fixtures: FixtureStore, ctx: IoContext) -> None:
    """zoo ``/vds/good`` has no fill runs (virtual): its column opens, scans through row windows
    and equals the stored values; ``/vds/missing`` carries the M3 banner text."""
    zoo = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, zoo)
    ref = ColumnRef("/vds/good", index=(0, 3))
    opened, _ = plot_open(ctx, request([ref]))
    (info,) = opened.ys
    assert info.fill is None
    assert opened.flow == "io_scan"
    assert opened.warnings == ()
    values = direct(zoo, "/vds/good", (slice(None), 3))
    spec = ScanSpec(
        VIEW, 0, 1, "/vds/good", (ref,), ("y",), opened.n, True, 1, 1, (), None, 0, 0, None,
        None, 0.0, None, None, (), 0.0, 0.0, 0.0,
    )  # fmt: skip
    result = drain(ctx, functools.partial(pj.job_plot_scan, spec=spec, file_id=1)).final
    assert isinstance(result, ScanResult)
    buffers = scan_levels([result.deltas[0]], opened.n, np.dtype("f4"))
    for level, buf in buffers.items():
        assert orc.compare_records(records(buf.view()), orc.reduceat_level(values, level)) == []
    missing, _ = plot_open(ctx, request([ColumnRef("/vds/missing", index=(0, 3))]))
    assert missing.warnings
    assert missing.warnings[0].endswith("part shows the fill value.")


# ---------------------------------------------------------------------------------- coarse
def test_coarse_preview_of_series_1e9(
    series: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fill runs come first as constant spans (no read); then one read span per slice, in
    spread order, each inside a written chunk; ``CoarseDone`` once every span was returned.
    ``box_ms=0`` ends the preview at once (incomplete)."""
    open_file(ctx, series)
    reads: list[Any] = []
    real_read = Slicer.read

    def spy(self: Slicer, handle: Any, req: Any) -> Any:
        reads.append(req.selection)
        return real_read(self, handle, req)

    monkeypatch.setattr(Slicer, "read", spy)
    ref = ColumnRef("/series_1e9")
    req = CoarseRequest(VIEW, 0, 1, (ref,), SERIES_N, 60_000.0)
    out = drain(ctx, functools.partial(pj.job_plot_coarse, request=req))
    done = out.final
    assert isinstance(done, CoarseDone)
    parts = [cast(CoarsePart, p) for p in out.partials]
    spans = [s for p in parts for s in p.spans]
    constant = [s for s in spans if s.constant]
    read = [s for s in spans if not s.constant]
    first_read = next(i for i, s in enumerate(spans) if not s.constant)
    assert all(s.constant for s in spans[:first_read])
    assert len(read) == len(reads) == 16  # each written chunk once, nothing else
    for p in parts:
        assert sum(not s.constant for s in p.spans) <= 1
    for s in read:
        assert s.r0 // SERIES_CHUNK in SERIES_WRITTEN
        assert s.r1 - s.r0 <= SERIES_CHUNK
        values = series_values(s.r0, s.r1)
        edges = dm.even_edges(s.r0, s.r1, min(s.r1 - s.r0, ps.COARSE_SPAN_BUCKETS))
        want = orc.brute_m4(values, s.r0, edges)
        assert orc.compare_records(s.records[0], want) == []
    # spread order over the written chunks
    starts = [s.r0 // SERIES_CHUNK for s in read]
    written = sorted(SERIES_WRITTEN)
    assert [written.index(c) for c in starts] == ps.spread_order(16)
    covered = sum(s.r1 - s.r0 for s in spans)
    assert covered == SERIES_N
    assert all(np.isnan(s.records[0].vmin).all() for s in constant)
    assert done.complete
    assert done.spans_read == done.spans_total == len(spans)
    assert done.rows_read == sum(s.r1 - s.r0 for s in read)
    assert ctx.budget.used(READ_SCRATCH) == 0
    # the box
    boxed = drain(
        ctx, functools.partial(pj.job_plot_coarse, request=replace(req, box_ms=0.0))
    ).final
    assert isinstance(boxed, CoarseDone)
    assert not boxed.complete
    assert boxed.spans_read == 0
    assert ctx.budget.used(READ_SCRATCH) == 0


def test_coarse_slices_decode_at_most_one_chunk(
    tmp_path: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8 refs in 8 gzip datasets with 8 MiB chunks: every slice of the preview reads at most
    one chunk, so it lasts at most one chunk decode plus the slice."""
    path = tmp_path / "eight.h5"
    n = 1 << 21  # two 8 MiB chunks per dataset
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as f:
        for k in range(8):
            data = np.repeat(rng.normal(size=n // 4096), 4096) + k
            f.create_dataset(f"d{k}", data=data, chunks=(1 << 20,), compression="gzip")
    open_file(ctx, path)
    reads: list[int] = []
    real_read = Slicer.read

    def spy(self: Slicer, handle: Any, req: Any) -> Any:
        t0 = time.perf_counter()
        result = real_read(self, handle, req)
        reads.append(int((time.perf_counter() - t0) * 1e6))
        return result

    monkeypatch.setattr(Slicer, "read", spy)
    refs = tuple(ColumnRef(f"/d{k}") for k in range(8))
    req = CoarseRequest(VIEW, 0, 1, refs, n, 60_000.0)
    job: Callable[..., object] = functools.partial(pj.job_plot_coarse, request=req)
    per_slice: list[tuple[int, float, float]] = []
    while True:
        before = len(reads)
        t0 = time.perf_counter()
        value = job(ctx, token())
        elapsed = (time.perf_counter() - t0) * 1e3
        decode = sum(reads[before:]) / 1e3
        per_slice.append((len(reads) - before, elapsed, decode))
        if not isinstance(value, Continue):
            break
        job = value.next_job
    assert len(reads) == 16
    for count, elapsed, decode in per_slice:
        assert count <= 1
        assert elapsed - decode <= limit(pj.PLOT_SLICE_MS + 10, 200), per_slice
    # datasets take turns: span k of every dataset before span k + 1 of any
    assert len(per_slice) >= 16


# ---------------------------------------------------------------------------------- views
def view_request(
    refs: Sequence[ColumnRef],
    x0: float,
    x1: float,
    *,
    i0: int,
    i1: int,
    grid: dm.PixelGrid = GRID,
    ui_levels: tuple[int, ...] = (),
    cache_paths: tuple[str | None, ...] = (),
    x: ColumnRef | None = None,
    seq: int = 1,
) -> ViewRequest:
    return ViewRequest(
        VIEW, 0, seq, 1, tuple(refs), x, x0, x1, i0, i1, grid,
        ui_levels or tuple(99 for _ in refs), cache_paths or tuple(None for _ in refs),
    )  # fmt: skip


def raw_points(values: Array, x0: float, x1: float, grid: dm.PixelGrid, n: int) -> dm.LinePoints:
    edges = dm.pixel_edges(x0, x1, grid, n)
    want = orc.brute_m4(values, 0, edges)
    return dm.line_points(dm.BucketRecords(*(getattr(want, f) for f in orc.M4_FIELDS)))


def test_view_is_raw_m4_below_the_io_limit(big_table: Path, ctx: IoContext) -> None:
    open_file(ctx, big_table)
    ref = ColumnRef("/table", ("value",))
    values = np.asarray(direct(big_table, "/table")["value"])
    n = values.shape[0]
    for x0, x1 in ((0.0, float(n)), (1000.5, 70_000.25)):
        req = view_request([ref], x0, x1, i0=int(x0), i1=math.ceil(x1))
        result = drain(ctx, functools.partial(pj.job_plot_view, request=req)).final
        assert isinstance(result, ViewResult)
        assert (result.served, result.exact, result.level) == (True, True, 0)
        assert result.decode_bytes <= pj.RAW_VIEW_IO_MAX_BYTES
        (got,) = result.points
        want = raw_points(values, x0, x1, GRID, n)
        assert np.array_equal(got.rows, want.rows)
        assert np.array_equal(got.y, want.y, equal_nan=True)
        assert np.array_equal(got.x, want.x, equal_nan=True)
    assert ctx.budget.used(READ_SCRATCH) == 0


def test_view_limits_are_totals_over_every_ref(tmp_path: Path, ctx: IoContext) -> None:
    """Two contiguous 16 MiB columns: each alone is read raw, both together decode 32 MiB
    (above 24 MiB): not served without a cache file."""
    path = tmp_path / "two.h5"
    n = 1 << 21
    with h5py.File(path, "w") as f:
        f["a"] = np.cumsum(np.ones(n))
        f["b"] = -np.cumsum(np.ones(n))
    open_file(ctx, path)
    one = drain(
        ctx,
        functools.partial(
            pj.job_plot_view, request=view_request([ColumnRef("/a")], 0.0, n, i0=0, i1=n)
        ),
    ).final
    assert isinstance(one, ViewResult)
    assert one.exact
    both = drain(
        ctx,
        functools.partial(
            pj.job_plot_view,
            request=view_request([ColumnRef("/a"), ColumnRef("/b")], 0.0, n, i0=0, i1=n),
        ),
    ).final
    assert isinstance(both, ViewResult)
    assert (both.served, both.exact, both.level, both.points) == (False, False, -1, ())
    assert both.decode_bytes == 2 * n * 8


def test_view_from_the_cache_files_levels(series: Path, ctx: IoContext) -> None:
    """``/series_1e9`` with its cache file: a full view decodes 64 MiB, so it is served from the
    file's level 2 (finer than the UI's level 3) per bucket; under Log X the rows of buckets
    narrower than level 2 are read raw and equal brute force; a deleted file gives
    ``served=False`` and its path in ``dropped_paths``."""
    open_file(ctx, series)
    first, _ = plot_open(ctx, request([ColumnRef("/series_1e9")]))
    final = write_cache(ctx, first.ys[0])
    ref = ColumnRef("/series_1e9")
    req = view_request(
        [ref], 0.0, float(SERIES_N), i0=0, i1=SERIES_N, ui_levels=(3,), cache_paths=(str(final),)
    )
    result = drain(ctx, functools.partial(pj.job_plot_view, request=req)).final
    assert isinstance(result, ViewResult)
    assert (result.served, result.exact, result.level) == (True, False, 2)
    with PyramidReader(str(final)) as reader:
        levels = [reader.read_level(e.level, 0, e.count) for e in reader.header.levels]
    edges = dm.pixel_edges(0.0, float(SERIES_N), GRID, SERIES_N)
    want = dm.line_points(dm.serve(levels[:1], edges, max_records=dm.SERVE_MAX_RECORDS).records)
    (got,) = result.points
    assert np.array_equal(got.rows, want.rows)
    assert np.array_equal(got.y, want.y, equal_nan=True)
    # Log X: the left buckets are narrower than level 2's 4,096 rows: read raw
    log_grid = dm.PixelGrid(58.0, 1141.0, log_x=True)
    x1 = math.log10(SERIES_N)
    req = view_request(
        [ref], 0.0, x1, i0=1, i1=SERIES_N, grid=log_grid, ui_levels=(3,),
        cache_paths=(str(final),),
    )  # fmt: skip
    out = drain(ctx, functools.partial(pj.job_plot_view, request=req))
    log_result = out.final
    assert isinstance(log_result, ViewResult)
    assert log_result.served
    assert not log_result.exact
    (pts,) = log_result.points
    log_edges = dm.pixel_edges(0.0, x1, log_grid, SERIES_N)
    served = dm.serve(levels[:1], log_edges, max_records=dm.SERVE_MAX_RECORDS)
    assert served.unresolved is not None
    u0, u1 = served.unresolved
    inside = (pts.rows >= u0) & (pts.rows < u1)
    assert inside.any()
    raw_edges = log_edges[(log_edges >= u0) & (log_edges <= u1)]
    brute = orc.brute_m4(series_values(0, int(raw_edges[-1])), 0, raw_edges)
    exact = dm.line_points(dm.BucketRecords(*(getattr(brute, f) for f in orc.M4_FIELDS)))
    assert np.array_equal(pts.rows[inside], exact.rows)
    assert np.array_equal(pts.y[inside], exact.y, equal_nan=True)
    assert np.all(np.diff(pts.x) >= 0)
    # the file vanished: not served, its path dropped
    ctx.close_readers([str(final)])
    final.unlink()
    gone = drain(ctx, functools.partial(pj.job_plot_view, request=replace(req, seq=3))).final
    assert isinstance(gone, ViewResult)
    assert not gone.served
    assert gone.dropped_paths == (str(final),)
    # no file at all: not served
    none = drain(
        ctx, functools.partial(pj.job_plot_view, request=replace(req, cache_paths=(None,)))
    ).final
    assert isinstance(none, ViewResult)
    assert not none.served
    assert none.dropped_paths == ()
    assert ctx.budget.used(READ_SCRATCH) == 0


def test_dropped_continuations_return_their_budget_without_gc(
    big_table: Path, series: Path, ctx: IoContext
) -> None:
    """A cancelled or stale view, scan or preview continuation holds only plain state and a
    lease: dropping it returns ``budget.used()`` to its start value by reference counting (no
    ``gc.collect()``, rule 42); a slice cancelled inside raises and leaves nothing either."""
    open_file(ctx, big_table)
    open_file(ctx, series, file_id=2)
    budget = ctx.budget
    ref = ColumnRef("/table", ("value",))
    view = view_request([ref], 0.0, 262_144.0, i0=0, i1=262_144)
    spec = ScanSpec(
        VIEW, 0, 9, "/table", (ref,), ("y",), 262_144, True, 1, 1, (), None, 0, 0, None,
        None, 0.0, None, None, (), 0.0, 0.0, 0.0,
    )  # fmt: skip
    coarse_request = CoarseRequest(VIEW, 0, 2, (ColumnRef("/series_1e9"),), SERIES_N, 60_000.0)
    # warm up: NodeInfo snapshots, chunk and block caches are held on purpose, by the file
    drain(ctx, functools.partial(pj.job_plot_view, request=view))
    drain(ctx, functools.partial(pj.job_plot_scan, spec=spec, file_id=1))
    drain(ctx, functools.partial(pj.job_plot_coarse, request=coarse_request))

    def held() -> int:
        return budget.used()

    gc.disable()
    try:
        start = held()
        value = pj.job_plot_view(ctx, token(), request=view)
        assert isinstance(value, (Continue, ViewResult))
        del value
        assert held() == start
        scan = pj.job_plot_scan(ctx, token(), spec=spec, file_id=1)
        assert isinstance(scan, Continue)
        assert held() > start  # the scan's temporaries are reserved
        del scan
        assert held() == start
        coarse = pj.job_plot_coarse(ctx, token(), request=coarse_request)
        assert isinstance(coarse, Continue)
        del coarse
        assert held() == start
        # a stale token: the slice raises Cancelled and releases what it holds
        stale = CancelToken(Generations(), VIEW, 0)
        stale.cancel()
        with pytest.raises(Cancelled):
            pj.job_plot_scan(ctx, stale, spec=spec, file_id=1)
        assert held() == start
    finally:
        gc.enable()


# ---------------------------------------------------------------------------------- points
def test_points_drop_and_count_pairs(tmp_path: Path, ctx: IoContext) -> None:
    path = tmp_path / "pairs.h5"
    x = np.array([1.0, 2.0, np.nan, 4.0, -5.0, 6.0, 7.0, np.inf, 9.0, 0.0])
    y = np.array([1.0, -2.0, 3.0, np.nan, 5.0, 6.0, 0.0, 8.0, 9.0, 10.0])
    with h5py.File(path, "w") as f:
        f["x"] = x
        f["y"] = y
    open_file(ctx, path)
    req = PointsRequest(VIEW, 0, 1, ColumnRef("/y"), ColumnRef("/x"), 10)
    result = drain(ctx, functools.partial(pj.job_plot_points, request=req)).final
    assert isinstance(result, PointsResult)
    finite = np.isfinite(x) & np.isfinite(y)
    assert result.n_dropped == int((~finite).sum()) == 3
    assert result.n_nonpositive == 0
    assert np.array_equal(result.rows, np.flatnonzero(finite))
    assert np.array_equal(result.x, x[finite])
    assert np.array_equal(result.y, y[finite])
    assert np.array_equal(result.xv, x[finite])
    assert np.array_equal(result.yv, y[finite])
    logged = drain(
        ctx,
        functools.partial(pj.job_plot_points, request=replace(req, log_x=True, log_y=True)),
    ).final
    assert isinstance(logged, PointsResult)
    positive = finite & (x > 0) & (y > 0)
    assert logged.n_dropped == 3
    assert logged.n_nonpositive == int((finite & ~positive).sum()) == 4
    assert np.array_equal(logged.rows, np.flatnonzero(positive))
    row_index = drain(
        ctx, functools.partial(pj.job_plot_points, request=replace(req, x=None))
    ).final
    assert isinstance(row_index, PointsResult)
    assert np.array_equal(row_index.x, np.flatnonzero(np.isfinite(y)).astype(np.float64))
    assert ctx.budget.used(READ_SCRATCH) == 0


def test_value_returns_the_stored_values_of_one_row(big_table: Path, ctx: IoContext) -> None:
    open_file(ctx, big_table)
    table = direct(big_table, "/table")
    for row in (0, 77_777, 262_143):
        req = ValueRequest(
            VIEW, 0, 1, row, ColumnRef("/table", ("value",)), ColumnRef("/table", ("ts",))
        )
        result = pj.job_plot_value(ctx, token(), request=req)
        assert isinstance(result, ValueResult)
        assert_plain(result, max_items=None)
        assert result.y_value == table["value"][row]
        assert result.x_value == table["ts"][row]
        assert isinstance(result.y_value, np.generic)
    with pytest.raises(SelectionError):
        pj.job_plot_value(ctx, token(), request=replace(req, row=262_144))


# ---------------------------------------------------------------------------------- CSV
TS_UNITS = (("/table", "ts_units", "nanoseconds since 1970-01-01T00:00:00Z"),)


def time_axis(ctx: IoContext, big_table: Path) -> tuple[AxisSpec, ColumnSpec]:
    """big_table ``ts``: its ``ts_units`` attribute has variable length, so the open leaves it to
    the worker; the specs rebuilt with its text make the column a time column."""
    ref = ColumnRef("/table", ("ts",))
    opened, _ = plot_open(ctx, request([ref]))
    assert opened.pending == (("/table", ("ts_units",)),)
    assert opened.ys[0].axis.kind == "integer"
    (spec,) = pj.job_plot_specs(ctx, token(), file_id=1, refs=(ref,), values=TS_UNITS)
    origin = int(direct(big_table, "/table", 0)["ts"])
    axis = axis_for(spec, ref.part, origin=origin, name=ref.label((spec,)))
    assert axis.kind == "time"
    return axis, spec


def test_csv_writes_the_layouts_in_bounded_slices(
    big_table: Path, ctx: IoContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``"points"``: series name first, rows exact, floats ``%.17g`` (NaN ``nan``), times through
    ``time_texts`` in calls of at most ``FORMAT_SLICE`` values on this thread; slices of
    ``FORMAT_SLICE // columns`` rows separated by ``FORMAT_PAUSE_S``; renamed at the end."""
    open_file(ctx, big_table)
    axis, _ = time_axis(ctx, big_table)
    table = direct(big_table, "/table")
    n = 10_000
    rows = np.arange(n, dtype=np.int64)
    ts = np.asarray(table["ts"][:n])
    y = np.asarray(table["value"][:n]).copy()
    y[5] = np.nan
    series = (rows % 2).astype(np.int16)
    out_path = tmp_path / "out.csv"
    req = CsvRequest(
        VIEW, str(out_path), "points", ("row", "x", "y"), (rows, ts, y), (None, axis, None),
        ("a", "b"), series,
    )  # fmt: skip
    sleeps: list[float] = []
    calls: list[int] = []
    real_sleep = time.sleep
    real_texts = pa.time_texts

    def sleep(s: float) -> None:
        sleeps.append(s)
        real_sleep(0)

    def texts(values: Array, ax: AxisSpec) -> list[str]:
        calls.append(len(values))
        return real_texts(values, ax)

    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(pj, "time_texts", texts)
    out = drain(ctx, functools.partial(pj.job_plot_csv, request=req))
    done = out.final
    assert isinstance(done, ExportDone)
    assert done.path == str(out_path)
    assert done.nbytes == out_path.stat().st_size
    assert all(isinstance(p, ExportProgress) for p in out.partials)
    step = cells.FORMAT_SLICE // 3
    assert calls
    assert max(calls) <= cells.FORMAT_SLICE
    assert calls[0] == step
    assert len(sleeps) == math.ceil(n / step) - 1
    assert set(sleeps) == {cells.FORMAT_PAUSE_S}
    assert not Path(str(out_path) + pj.CSV_PART_SUFFIX).exists()
    with open(out_path, newline="", encoding="utf-8") as f:
        lines = list(csv.reader(f))
    assert lines[0] == ["series", "row", "x", "y"]
    assert len(lines) == n + 1
    want_times = real_texts(ts, axis)
    for k in (0, 5, 4_095, 9_999):
        name, row, x_text, y_text = lines[k + 1]
        assert name == ("a", "b")[k % 2]
        assert row == str(k)
        assert x_text == want_times[k]
        assert y_text == ("nan" if k == 5 else format(float(y[k]), ".17g"))
        if k != 5:
            assert float(y_text) == y[k]


def test_csv_histogram_and_density_layouts_and_failures(
    ctx: IoContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist = tmp_path / "hist.csv"
    edges = np.linspace(0.0, 1.0, 5)
    counts = np.array([3, 0, 7, 1], dtype=np.int64)
    req = CsvRequest(
        VIEW, str(hist), "histogram", ("bin_start", "bin_end", "count"),
        (edges[:-1].copy(), edges[1:].copy(), counts), (None, None, None), (),
        np.empty(0, dtype=np.int16),
    )  # fmt: skip
    assert isinstance(drain(ctx, functools.partial(pj.job_plot_csv, request=req)).final, ExportDone)
    text = hist.read_text(encoding="utf-8").splitlines()
    assert text == ["bin_start,bin_end,count", "0,0.25,3", "0.25,0.5,0", "0.5,0.75,7", "0.75,1,1"]
    # a failure mid-way leaves no file (neither the part nor the target)
    target = tmp_path / "failed.csv"
    big = np.arange(20_000, dtype=np.float64)
    failing = CsvRequest(
        VIEW, str(target), "density", ("x_start", "x_end", "y_start", "y_end", "count"),
        (big, big, big, big, big.astype(np.int64)), (None,) * 5, (), np.empty(0, np.int16),
    )  # fmt: skip
    real = pj._csv_texts
    seen = {"n": 0}

    def broken(values: Array, axis: AxisSpec | None) -> list[str]:
        seen["n"] += 1
        if seen["n"] > 7:
            raise OSError(28, "No space left on device")
        return real(values, axis)

    monkeypatch.setattr(pj, "_csv_texts", broken)
    with pytest.raises(OSError, match="No space"):
        drain(ctx, functools.partial(pj.job_plot_csv, request=failing))
    assert not target.exists()
    assert not Path(str(target) + pj.CSV_PART_SUFFIX).exists()
    # a cancelled export's part is removed by job_plot_csv_discard
    part = Path(str(target) + pj.CSV_PART_SUFFIX)
    part.write_text("partial")
    pj.job_plot_csv_discard(ctx, token(), path=str(target))
    assert not part.exists()


# ---------------------------------------------------------------------------------- siblings
def test_siblings_find_the_index_of_a_pandas_series(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_file(ctx, fixtures.path("pandas_store", "pandas_store.h5"))
    req = SiblingsRequest(VIEW, 0, 1, "/series", 10_000, "/series/values")
    result = drain(ctx, functools.partial(pj.job_plot_siblings, request=req)).final
    assert isinstance(result, Siblings)
    assert result.paths == ("/series/index",)
    assert (result.scanned, result.truncated) == (2, False)


def test_siblings_stop_at_1000_links(tmp_path: Path, ctx: IoContext) -> None:
    path = tmp_path / "many.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g", track_order=True)
        for k in range(1_005):
            g[f"d{k:04d}"] = np.arange(5.0) if k % 2 else np.arange(4.0)
    open_file(ctx, path)
    req = SiblingsRequest(VIEW, 0, 1, "/g", 5, "/g/d0001")
    out = drain(ctx, functools.partial(pj.job_plot_siblings, request=req))
    result = out.final
    assert isinstance(result, Siblings)
    assert (result.scanned, result.truncated) == (1_000, True)
    assert "/g/d0001" not in result.paths
    assert len(result.paths) == 499  # odd names below 1,000, less the excluded one


# ---------------------------------------------------------------------------------- cache
def test_cache_jobs(ctx: IoContext, bare: IoContext) -> None:
    cache = ctx.plot_cache
    assert cache is not None
    assert pj.job_plot_cache(ctx, token(), op="size") == CacheInfo(0, 0, 0)
    key = CacheKey("/x.h5", 1, 2, "/d", "c", "<f8", (5,))
    tmp = cache.temp_path(key, 4242)
    tmp.write_bytes(b"\0" * 4096)
    final = cache.commit(tmp, key)
    assert final is not None
    other = cache.temp_path(key, 4243)
    other.write_bytes(b"\0" * 1000)
    assert pj.job_plot_cache(ctx, token(), op="size") == CacheInfo(5096, 2, 0)
    assert pj.job_plot_cache(ctx, token(), op="cleanup", pid=4243) == CacheInfo(4096, 1, 1000)
    old = cache.temp_path(key, 77)
    old.write_bytes(b"\0" * 10)
    past = time.time() - TEMP_MAX_AGE_S - 10
    os.utime(old, (past, past))
    assert pj.job_plot_cache(ctx, token(), op="cleanup") == CacheInfo(4096, 1, 10)
    assert pj.job_plot_cache(ctx, token(), op="clear") == CacheInfo(0, 0, 4096)
    ops: tuple[Literal["size", "clear", "cleanup"], ...] = ("size", "clear", "cleanup")
    for op in ops:
        assert pj.job_plot_cache(bare, token(), op=op) == CacheInfo(0, 0, 0)
    pj.job_plot_set_cap(ctx, token(), cap=1234)
    assert cache.cap == 1234


def test_specs_are_rebuilt_with_the_workers_conventions(tmp_path: Path, ctx: IoContext) -> None:
    """A CF ``units`` attribute of variable length waits for the worker: the open lists it as
    pending; ``job_plot_specs`` with its text turns the column into a time column (and later
    views use the time axis), with ``None`` it stays numeric with colspec's tooltip."""
    path = tmp_path / "cf.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("t", data=np.arange(10, 30, dtype=np.int64))
        d.attrs.create("units", "days since 2000-01-01", dtype=h5py.string_dtype())
    open_file(ctx, path)
    ref = ColumnRef("/t")
    opened, _ = plot_open(ctx, request([ref]))
    assert opened.pending == (("/t", ("units",)),)
    assert opened.ys[0].column.kind != "cf_time"
    (spec,) = pj.job_plot_specs(
        ctx, token(), file_id=1, refs=(ref,), values=(("/t", "units", "days since 2000-01-01"),)
    )
    assert spec.kind == "cf_time"
    req = view_request([ref], 0.0, 20.0, i0=0, i1=20)
    view = drain(ctx, functools.partial(pj.job_plot_view, request=req)).final
    assert isinstance(view, ViewResult)
    finite = view.points[0].y[np.isfinite(view.points[0].y)]
    assert finite.min() == 0.0  # seconds since the series' first value (its origin)
    assert finite.max() == 19 * 86_400.0
    (failed,) = pj.job_plot_specs(
        ctx, token(), file_id=1, refs=(ref,), values=(("/t", "units", None),)
    )
    assert failed.kind != "cf_time"
    assert failed.tooltip != spec.tooltip


def test_time_origin_is_the_first_finite_value(big_table: Path, ctx: IoContext) -> None:
    """Once ``ts`` is a time column, a view's coordinates are seconds since the series' first
    value (the origin ``job_plot_open`` reads and later jobs reuse), exact to the nanosecond."""
    open_file(ctx, big_table)
    axis, _ = time_axis(ctx, big_table)
    ts = np.asarray(direct(big_table, "/table")["ts"][:1000])
    ref = ColumnRef("/table", ("ts",))
    req = view_request([ref], 0.0, 1000.0, i0=0, i1=1000)
    view = drain(ctx, functools.partial(pj.job_plot_view, request=req)).final
    assert isinstance(view, ViewResult)
    (pts,) = view.points
    first = int(np.flatnonzero(pts.rows == 0)[0])
    assert pts.y[first] == 0.0
    assert np.array_equal(pts.y, to_coords(ts[pts.rows], axis), equal_nan=True)


def test_open_payload_is_plain_and_measured(series: Path, ctx: IoContext) -> None:
    open_file(ctx, series)
    opened, _ = plot_open(ctx, request([ColumnRef("/series_1e9")]))
    assert opened.nbytes > 0
    assert_plain(opened, max_items=None)
    assert isinstance(opened.ys[0].axis, AxisSpec)
    assert isinstance(opened.stats[0], st.ColumnStats | type(None))


def test_open_through_a_manual_io_service(
    series: Path, big_table: Path, budget: MemoryBudget, tmp_path: Path, qapp: Any
) -> None:
    """The jobs as the ``IoService`` runs them (payload checks on): one traced slice per
    dataset and one for the record; flows D and C."""
    from tinyh5.services.io_service import IoService
    from tinyh5.services.requests import Outcome, Priority

    del qapp
    contexts: list[IoContext] = []

    def factory() -> IoContext:
        context = IoContext(budget, cache_root=tmp_path / "pyramids")
        contexts.append(context)
        return context

    io_service = IoService(factory, mode="manual", check_payloads=True)
    outcomes: list[Outcome] = []
    try:
        for file_id, path in ((1, series), (2, big_table)):
            io_service.submit(
                Priority.VISIBLE,
                ("files", 0),
                functools.partial(job_open, file_id=file_id, path=str(path)),
                outcomes.append,
            )
        io_service.run_pending()
        assert all(o.ok for o in outcomes)
        for file_id, ref, flow in (
            (1, ColumnRef("/series_1e9"), "worker_scan"),
            (2, ColumnRef("/table", ("value",)), "io_scan"),
        ):
            outcomes.clear()
            label = f"plot open {ref.path} {file_id}"
            io_service.submit(
                Priority.VISIBLE,
                VIEW,
                functools.partial(pj.job_plot_open, request=request([ref], file_id=file_id)),
                outcomes.append,
                key=("plot-open", VIEW),
                label=label,
            )
            io_service.run_pending()
            (out,) = outcomes
            assert out.ok, out.error
            assert isinstance(out.value, PlotOpened)
            assert out.value.flow == flow
            assert [t.label for t in io_service.trace()].count(label) == 2
    finally:
        io_service.close()
    assert budget.used() == 0


# ---------------------------------------------------------------------------------- 5b: elements
BLOCKS = "/variants/blocks_table/table"


@pytest.fixture
def store(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


def blocks_column(path: Path, member: str, element: int) -> Array:
    out: Array = np.ascontiguousarray(direct(path, BLOCKS)[member][:, element])
    return out


def test_an_element_of_a_values_block_is_plotted_like_a_column(store: Path, ctx: IoContext) -> None:
    """Contract 4.1.5 (M8): ``b2``, element 1 of ``values_block_1`` of
    ``/variants/blocks_table/table``: the open describes it with ``element_spec`` (float64, its
    name), flow C's scan, the coarse preview, the view, the points and the value read
    ``[..., 1]`` of the member (the read names only the top-level field) and equal NumPy over
    h5py; the cache key's column carries the element; the label is the ref's name."""
    open_file(ctx, store)
    ref = ColumnRef(BLOCKS, ("values_block_1",), element=1, name="b2")
    values = blocks_column(store, "values_block_1", 1)
    n = len(values)
    opened, _ = plot_open(ctx, request([ref]))
    assert opened.flow == "io_scan"
    (info,) = opened.ys
    assert info.reason is None
    assert (info.column.kind, info.column.name) == ("float", "values_block_1[1]")
    assert (info.n, info.dtype) == (n, "float64")
    assert info.axis.title == "b2"
    assert ref.label([info.column]) == "b2"
    spec = ScanSpec(
        VIEW, 0, 5, BLOCKS, (ref,), ("y",), n, True, 1, 1, (), None, 0, 0, None, None, 0.0,
        None, None, (), 0.0, 0.0, 0.0,
    )  # fmt: skip
    out = drain(ctx, functools.partial(pj.job_plot_scan, spec=spec, file_id=1))
    result = out.final
    assert isinstance(result, ScanResult)
    stats = result.stats[0]
    assert stats.exact
    assert stats.n_finite == int(np.isfinite(values).sum())
    assert (stats.min, stats.max) == (float(np.nanmin(values)), float(np.nanmax(values)))
    assert stats.mean is not None
    assert math.isclose(stats.mean, float(np.nanmean(values)), rel_tol=1e-12, abs_tol=1e-12)
    deltas = [cast(ScanPartial, p).deltas[0] for p in out.partials] + [result.deltas[0]]
    for level, buf in scan_levels(deltas, n, np.dtype("f8")).items():
        assert orc.compare_records(records(buf.view()), orc.reduceat_level(values, level)) == []
    coarse = drain(
        ctx,
        functools.partial(
            pj.job_plot_coarse, request=CoarseRequest(VIEW, 0, 1, (ref,), n, 60_000.0)
        ),
    )
    spans = [s for p in coarse.partials for s in cast(CoarsePart, p).spans]
    assert spans
    for s in spans:
        edges = dm.even_edges(s.r0, s.r1, min(s.r1 - s.r0, ps.COARSE_SPAN_BUCKETS))
        want = orc.brute_m4(values[s.r0 : s.r1], s.r0, edges)
        assert orc.compare_records(s.records[0], want) == []
    view = ViewRequest(VIEW, 0, 1, 1, (ref,), None, 0.0, float(n), 0, n, GRID, (1,), (None,))
    shown = drain(ctx, functools.partial(pj.job_plot_view, request=view)).final
    assert isinstance(shown, ViewResult)
    assert shown.served
    assert shown.exact
    points = shown.points[0]
    assert np.array_equal(points.values, values[points.rows])
    got = drain(
        ctx, functools.partial(pj.job_plot_points, request=PointsRequest(VIEW, 0, 1, ref, None, n))
    ).final
    assert isinstance(got, PointsResult)
    finite = np.isfinite(values)
    assert np.array_equal(got.yv, values[finite])
    one = pj.job_plot_value(ctx, token(), request=ValueRequest(VIEW, 0, 1, 7, ref, None))
    assert one.y_value == values[7]
    column = ref.cache_column()
    assert column.endswith("|element=1")
    assert column != ColumnRef(BLOCKS, ("values_block_1",), element=0).cache_column()


def test_elements_take_their_time_hint_and_their_reasons(store: Path, ctx: IoContext) -> None:
    """``values_block_3`` element 0 (``values_block_3_dtype = datetime64[us]``) is a time series
    with its origin at the first value; ``values_block_4``'s a duration; the bytes element of
    ``values_block_5`` is "text" (4.6); an element beyond the array or of a member that is no
    array raises ``SelectionError``; the table's ``index`` (``index_kind``) is a time X."""
    open_file(ctx, store)
    t_naive = ColumnRef(BLOCKS, ("values_block_3",), element=0)
    duration = ColumnRef(BLOCKS, ("values_block_4",), element=0)
    text = ColumnRef(BLOCKS, ("values_block_5",), element=0)
    index = ColumnRef(BLOCKS, ("index",))
    opened, _ = plot_open(ctx, request([t_naive, duration, text], index))
    first, second, third = opened.ys
    stored = blocks_column(store, "values_block_3", 0)
    assert (first.column.kind, first.column.time_unit) == ("pandas_datetime", "us")
    assert first.axis.kind == "time"
    assert first.axis.origin == int(stored[0])
    assert first.axis.title == "values_block_3[0] (UTC)"
    assert (second.column.kind, second.axis.kind) == ("pandas_timedelta", "duration")
    assert third.reason == pj.kind_text("text")
    assert third.column.kind == "text"
    assert opened.x is not None
    assert opened.x.axis.kind == "time"
    assert opened.monotonic is None  # decided by the scan (flow C)
    for bad, match in (
        (ColumnRef(BLOCKS, ("values_block_1",), element=2), "outside the 2 elements"),
        (ColumnRef(BLOCKS, ("index",), element=0), "not an array"),
    ):
        with pytest.raises(SelectionError, match=match):
            plot_open(ctx, request([bad]))
    whole = ColumnRef(BLOCKS, ("values_block_1",))  # the array itself stays unplottable
    refused, _ = plot_open(ctx, request([whole]))
    assert refused.ys[0].reason == pj.kind_text("fixed-size arrays")


def test_rebuilt_specs_keep_the_element(store: Path, ctx: IoContext) -> None:
    open_file(ctx, store)
    refs = (
        ColumnRef(BLOCKS, ("values_block_3",), element=0),
        ColumnRef(BLOCKS, ("values_block_1",), element=1),
        ColumnRef(BLOCKS, ("index",)),
    )
    plot_open(ctx, request(list(refs)))
    specs = pj.job_plot_specs(ctx, token(), file_id=1, refs=refs, values=())
    assert [s.name for s in specs] == ["values_block_3[0]", "values_block_1[1]", "index"]
    assert [s.kind for s in specs] == ["pandas_datetime", "float", "pandas_datetime"]


# ---------------------------------------------------------------------------------- 5b: cache ops
def _commit(cache_root: Path, column: str, nbytes: int, *, age_s: float = 0.0) -> Path:
    key = CacheKey("/x.h5", 1, 2, "/d", column, "<f8", (5,))
    cache_root.mkdir(parents=True, exist_ok=True)
    path = cache_root / key.name()
    path.write_bytes(b"\0" * nbytes)
    when = time.time() - age_s
    os.utime(path, (when, when))
    return path


def test_cache_ops_evict_clear_root_drop_and_set_root(
    ctx: IoContext, bare: IoContext, tmp_path: Path
) -> None:
    """Contract 4.2.5: ``evict`` to a lower cap; ``set_root`` swaps the folder (its size,
    ``op="set_root"``); ``clear_root`` empties a former folder (live temporaries kept, the
    folder removed when empty); ``drop`` deletes one file of a former folder; neither touches
    the current folder, also spelled otherwise; without a current cache they still work."""
    cache = ctx.plot_cache
    assert cache is not None
    old_root = cache.root
    files = [_commit(old_root, f"c{k}", 1_000, age_s=100 - k) for k in range(4)]
    pj.job_plot_set_cap(ctx, token(), cap=2_500)
    evicted = pj.job_plot_cache(ctx, token(), op="evict")
    assert (evicted.nbytes, evicted.files, evicted.freed, evicted.op) == (2_000, 2, 2_000, "evict")
    assert [p.exists() for p in files] == [False, False, True, True]
    new_root = tmp_path / "moved" / "pyramids"
    kept = _commit(new_root, "kept", 10)
    moved = pj.job_plot_set_root(ctx, token(), root=str(new_root))
    assert (moved.nbytes, moved.files, moved.freed, moved.op) == (10, 1, 0, "set_root")
    assert ctx.cache_root == new_root
    assert ctx.plot_cache is not None
    assert ctx.plot_cache.cap == 2_500
    live = old_root / f"{CacheKey('/x.h5', 1, 2, '/d', 'l', '<f8', (5,)).name()}.tmp.9.0badc0de"
    live.write_bytes(b"\0" * 50)
    dropped_file = files[3]
    drop = pj.job_plot_cache(ctx, token(), op="drop", path=str(dropped_file))
    assert (drop.freed, drop.op, drop.nbytes) == (1_000, "drop", 10)
    assert not dropped_file.exists()
    cleared = pj.job_plot_cache(ctx, token(), op="clear_root", root=str(old_root))
    assert (cleared.freed, cleared.nbytes, cleared.files, cleared.op) == (
        1_000,
        10,
        1,
        "clear_root",
    )
    assert old_root.exists()  # the live temporary keeps it
    assert [p.name for p in old_root.iterdir()] == [live.name]
    past = time.time() - 120
    os.utime(live, (past, past))
    assert pj.job_plot_cache(ctx, token(), op="clear_root", root=str(old_root)).freed == 50
    assert not old_root.exists()
    # the current folder is never cleared or dropped, whatever the spelling
    spelled = str(new_root) + os.sep + "." + os.sep
    assert pj.job_plot_cache(ctx, token(), op="clear_root", root=spelled).freed == 0
    assert pj.job_plot_cache(ctx, token(), op="drop", path=str(kept)).freed == 0
    assert kept.exists()
    for bad in ("", "relative", "/a\x00b"):
        with pytest.raises(ValueError, match="absolute"):
            pj.job_plot_cache(ctx, token(), op="clear_root", root=bad)
        with pytest.raises(ValueError, match="absolute"):
            pj.job_plot_set_root(ctx, token(), root=bad)
    with pytest.raises(ValueError, match="unknown"):
        pj.job_plot_cache(ctx, token(), op=cast(Any, "bogus"))
    # no current cache: former folders are still cleared, answers report an empty cache
    other = tmp_path / "other" / "pyramids"
    leftover = _commit(other, "x", 7)
    assert pj.job_plot_cache(bare, token(), op="drop", path=str(leftover)) == CacheInfo(0, 0, 7)
    _commit(other, "y", 3)
    assert pj.job_plot_cache(bare, token(), op="clear_root", root=str(other)) == CacheInfo(0, 0, 3)
    assert not other.exists()
    assert pj.job_plot_cache(bare, token(), op="evict") == CacheInfo(0, 0, 0)
    off = pj.job_plot_set_root(ctx, token(), root=None)
    now: tuple[object, object] = (ctx.cache_root, ctx.plot_cache)
    assert (off, now) == (CacheInfo(0, 0, 0), (None, None))


def test_clear_root_closes_the_readers_of_its_files(ctx: IoContext, tmp_path: Path) -> None:
    from tests.services.test_io_context import _pyramid_file

    cache = ctx.plot_cache
    assert cache is not None
    old_root = cache.root
    old_root.mkdir(parents=True, exist_ok=True)
    name = CacheKey("/x.h5", 1, 2, "/d", "r", "<f8", (100,)).name()
    path = _pyramid_file(old_root / name)
    reader = ctx.pyramid_reader(str(path))
    other = _pyramid_file(tmp_path / "keep.pyr")
    kept = ctx.pyramid_reader(str(other))
    pj.job_plot_set_root(ctx, token(), root=str(tmp_path / "new" / "pyramids"))
    assert reader.closed  # the move closed the old root's readers
    reopened = ctx.pyramid_reader(str(path))  # a late view of the old root
    pj.job_plot_cache(ctx, token(), op="clear_root", root=str(old_root))
    assert reopened.closed
    assert not path.exists()
    assert not kept.closed
    assert ctx.reader_paths() == [str(other)]


def test_cache_dir_check_job(ctx: IoContext, bare: IoContext, tmp_path: Path) -> None:
    """``job_cache_dir_check`` compares with the context's current root."""
    cache = ctx.plot_cache
    assert cache is not None
    folder = cache.root.parent
    inside = pj.job_cache_dir_check(ctx, token(), path=str(folder / "sub"))
    assert (inside.ok, inside.problem) == (False, "This folder is inside the current cache folder.")
    same = pj.job_cache_dir_check(ctx, token(), path=str(folder))
    assert (same.ok, same.same) == (True, True)
    fresh = pj.job_cache_dir_check(bare, token(), path=str(folder / "sub"))
    assert fresh.ok
    start = pj.job_cache_dir_check(
        bare, token(), path=str(tmp_path / "gone" / "x"), create_parents=False
    )
    assert not start.ok
    assert not (tmp_path / "gone").exists()
    assert_plain(start, max_items=None)

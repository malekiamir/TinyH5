"""``services.plot_types`` (contract 4.2.1, 4.3, 8.1.2): every plot payload, built from the
real core records (pyramid levels of a ``PyramidBuilder``, M4 records, line points, column
statistics, the ``FillRuns`` of ci fixtures), passes ``check_plain(max_items=None)`` and
pickles bit for bit, also into a fresh interpreter that loads no Qt (the worker's side of the
pipe); positions become Python ints and arrays are owned; ``ColumnRef.cache_column()`` is
stable and differs for each part, member, axis and index; ``ColumnRef.label()`` follows 5.3.
Milestone 5b (W1-D, 4.1.5): ``ColumnRef.element`` and ``name``, the refusal of table targets,
``CacheInfo.op``."""

from __future__ import annotations

import dataclasses
import math
import pickle
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import REPO_ROOT, FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import (
    NAT,
    PixelGrid,
    PyramidBuilder,
    PyramidLevel,
    Selector,
    aggregate,
    even_edges,
    line_points,
)
from tinyh5.core.errors import ChunkTooLargeError
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.slicer import FillRuns, Slicer
from tinyh5.core.stats import FINE_BINS, ColumnStats, Density2D, FixedHistogram, Moments
from tinyh5.core.util import MiB
from tinyh5.services import plot_types as pt
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    ColumnSpec,
    column_specs,
    convention_names,
    element_spec,
)
from tinyh5.services.errorinfo import error_info, plain_error
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec, axis_for
from tinyh5.services.requests import ViewKey
from tinyh5.services.worker_protocol import WOp, WProgress, WReply, WRequest

pytestmark = pytest.mark.filterwarnings("error")

VIEW: ViewKey = ("plot", 0)
GRID = PixelGrid(58.0, 1141.0, 1, False)
LOG_GRID = PixelGrid(26.3, 1172.7, 2, True)
#: The records that hold NumPy arrays (compared by identity, ``eq=False``).
ARRAY_RECORDS = frozenset(
    {
        "SeriesInfo",
        "PlotOpened",
        "CoarseSpan",
        "CoarsePart",
        "HistSnapshot",
        "DensitySnapshot",
        "ScanPartial",
        "ScanResult",
        "ViewResult",
        "PointsResult",
        "CsvRequest",
        "PlotUpdate",
    }
)


# ------------------------------------------------------------------------------- core records
@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("zoo", "zoo.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def store(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def sparse(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("huge_sparse", "huge_sparse.h5"), budget)
    yield handle
    handle.close()


def specs_of(handle: LocalH5File, slicer: Slicer, path: str) -> tuple[ColumnSpec, ...]:
    info = slicer.info(handle, path)
    attrs = list_attrs(handle, info.path, read_vlen=True)
    wanted = convention_names(info, (a.name for a in attrs))
    values = {a.name: a.value for a in attrs if a.name in wanted and not a.truncated}
    root = {
        a.name: a.value
        for a in list_attrs(handle, "/", read_vlen=False)
        if a.name in CONVENTION_NAMES and not a.truncated
    }
    return column_specs(info, values, root)


def walk(n: int, seed: int) -> np.ndarray[Any, Any]:
    """A float64 random walk with NaN runs and infinities."""
    rng = np.random.default_rng(seed)
    values = np.cumsum(rng.standard_normal(n))
    values[100:164] = np.nan
    values[5_000] = np.inf
    values[-3] = -np.inf
    return values


def levels_of(values: np.ndarray[Any, Any]) -> tuple[PyramidLevel, ...]:
    builder = PyramidBuilder(len(values), values.dtype, emit_from=1)
    for start in range(0, len(values), 77_777):
        builder.feed(values[start : start + 77_777])
    builder.finish()
    return builder.take_deltas()


def stats_of(values: np.ndarray[Any, Any], *, exact: bool = True) -> ColumnStats:
    moments = Moments()
    moments.update(values)
    return moments.result(rows=len(values), exact=exact)


class Core:
    """Real core records of a float64 walk, uint64 values near 2**64 and int64 nanosecond
    times above 2**53, plus real fixture specs and fill runs."""

    def __init__(self, zoo: LocalH5File, sparse: LocalH5File, slicer: Slicer) -> None:
        self.f8 = walk(300_001, 1)
        self.u8 = np.array([2**64 - 1, 2**63 + 5, 2**64 - 2, 0] * 1_000, dtype=np.uint64)
        self.ns = np.arange(1_577_836_800 * 10**9, 1_577_836_800 * 10**9 + 4_000, dtype=np.int64)
        self.ns[7] = NAT
        self.levels = levels_of(self.f8)
        self.u8_levels = levels_of(self.u8)
        edges = even_edges(0, len(self.f8), 1_141)
        self.records = aggregate(self.f8, 0, edges)
        self.u8_records = aggregate(self.u8, 0, even_edges(0, len(self.u8), 64))
        self.ns_records = aggregate(self.ns, 0, even_edges(0, len(self.ns), 64))
        self.points = line_points(self.records)
        self.ns_points = line_points(self.ns_records)
        self.stats = stats_of(self.f8)
        self.u8_stats = stats_of(self.u8)
        series = slicer.info(sparse, "/series_1e9")
        fill = slicer.fill_runs(sparse, series.path, axis=0, index=(0,))
        assert fill is not None
        assert fill.listed
        assert len(fill.written) == 9
        self.fill: FillRuns = fill
        grid = slicer.fill_runs(sparse, "/grid_1e10x1e6", axis=0, index=(0, 999_999))
        assert grid is not None
        self.grid_fill: FillRuns = grid
        (self.ts_spec,) = specs_of(zoo, slicer, "/dtypes/datetime64_opaque")
        (self.cf_spec,) = specs_of(zoo, slicer, "/netcdf/time")
        (self.f8_spec,) = specs_of(zoo, slicer, "/dtypes/float64")
        self.compound = specs_of(zoo, slicer, "/dtypes/compound_nested")
        self.ts_axis = axis_for(self.ts_spec, Selector.VALUE, origin=int(self.ns[0]))
        self.cf_axis = axis_for(self.cf_spec, Selector.VALUE, origin=0.0)
        self.scale = ScaleSpec(
            dim=0, path="/netcdf/time", name="time", length=24, phantom=False, column=self.cf_spec
        )
        hist = FixedHistogram(-100.0, 100.0)
        hist.update(self.f8)
        self.hist = hist
        density = Density2D((0.0, 1.0), (-100.0, 100.0), 587, 384)
        density.update(np.linspace(0.0, 1.0, len(self.f8)), self.f8)
        self.density = density


@pytest.fixture(scope="module")
def core(zoo: LocalH5File, sparse: LocalH5File, slicer: Slicer) -> Core:
    return Core(zoo, sparse, slicer)


def payloads(core: Core) -> list[Any]:
    """One instance (at least) of every plot payload, from real core records."""
    y = pt.ColumnRef("/dtypes/float64")
    x = pt.ColumnRef("/table", member=("ts",))
    nd = pt.ColumnRef("/shapes/five_d", axis=2, index=(1, 0, 0, 3, 4), part=Selector.REAL)
    info = pt.SeriesInfo(
        ref=y,
        column=core.f8_spec,
        axis=axis_for(core.f8_spec, Selector.VALUE),
        n=10**9,
        dtype="float64",
        fill=core.fill,
        decode_bytes=67_108_864,
        ui_from=3,
        cache_path=None,
        cache_key={"path": "/data/a.h5", "size": 13_649_013, "mtime_ns": 1_700_000_000_000_000_000},
        cache_final="/cache/pyramids/0123456789abcdef-0123456789abcdef01234567.pyr",
        file_levels=(2, 3, 4, 5),
        reason=None,
    )
    x_info = dataclasses.replace(
        info, ref=x, column=core.ts_spec, axis=core.ts_axis, dtype="int64", fill=core.grid_fill
    )
    hist = pt.HistSnapshot(
        counts=core.hist.counts.copy(),
        lo=-100.0,
        hi=100.0,
        integer=False,
        width=1,
        n_finite=core.stats.n_finite,
        n_nan=core.stats.n_nan,
        n_inf=2,
        below=core.hist.below,
        above=core.hist.above,
        exact=True,
    )
    density = pt.DensitySnapshot(
        counts=core.density.snapshot(),
        x_range=(0.0, 1.0),
        y_range=(-100.0, 100.0),
        log_x=False,
        log_y=False,
        n_in=core.density.n_in,
        n_dropped=core.density.n_dropped,
        n_nonpositive=0,
        exact=False,
    )
    spec = pt.ScanSpec(
        view=VIEW,
        gen=3,
        scan_id=17,
        path="/series_1e9",
        refs=(y, x),
        roles=("y", "x"),
        n=10**9,
        pyramid=True,
        emit_from=2,
        ui_from=3,
        file_levels=(2, 3, 4, 5),
        cache_dir="/cache/pyramids",
        cache_cap=2**30,
        cache_min_free=2 * 2**30,
        cache_final=info.cache_final,
        cache_key=info.cache_key,
        min_cache_s=1.0,
        hist=pt.HistSpec(None, None, integer=False),
        density=None,
        known_stats=(core.stats, None),
        partial_ms=pt.SCAN_PARTIAL_MS,
        hist_ms=pt.HIST_SNAPSHOT_MS,
        density_ms=pt.DENSITY_SNAPSHOT_MS,
        allow_temporary_budget=3 * 2**30,
    )
    partial = pt.ScanPartial(
        view=VIEW,
        gen=3,
        path="/series_1e9",
        scan_id=17,
        rows_done=2**21,
        rows_total=10**9,
        pass_no=1,
        passes=2,
        deltas=(core.levels[1:], core.u8_levels),
        stats=(stats_of(core.f8, exact=False), core.u8_stats),
        monotonic="no",
        first_break_row=8,
        hist=hist,
        density=density,
        pid=4_242,
    )
    result = pt.ScanResult(
        view=VIEW,
        gen=3,
        path="/series_1e9",
        scan_id=17,
        deltas=(core.levels, ()),
        stats=(core.stats, core.u8_stats),
        monotonic="increasing",
        first_break_row=None,
        hist=None,
        density=density,
        cache_path="/cache/pyramids/a.pyr",
        rows_done=10**9,
        elapsed_ms=8_550.5,
    )
    coarse_span = pt.CoarseSpan(
        path="/series_1e9",
        refs=(0, 1),
        r0=0,
        r1=2**19,
        records=(core.records, core.ns_records),
        constant=False,
    )
    fill_span = pt.CoarseSpan(
        path="/series_1e9",
        refs=(0,),
        r0=2**21,
        r1=270 * 2**19,
        records=(core.u8_records,),
        constant=True,
    )
    coarse = pt.CoarsePart(view=VIEW, gen=3, spans=(coarse_span, fill_span), rows_read=2**19)
    done = pt.CoarseDone(VIEW, 3, False, 40, 954, 40 * 2**19, skipped=2)
    view_request = pt.ViewRequest(
        view=VIEW,
        gen=3,
        seq=12,
        file_id=1,
        refs=(y,),
        x=x,
        x0=1.5,
        x1=26_843_545_599.0,
        i0=1,
        i1=26_843_545_600,
        grid=LOG_GRID,
        ui_levels=(3,),
        cache_paths=(None,),
    )
    view_result = pt.ViewResult(
        view=VIEW,
        gen=3,
        seq=12,
        x0=1.5,
        x1=26_843_545_599.0,
        i0=1,
        i1=26_843_545_600,
        grid=LOG_GRID,
        served=True,
        exact=False,
        level=3,
        points=(core.points, core.ns_points),
        decode_bytes=2**28,
        dropped_paths=("/cache/pyramids/gone.pyr",),
    )
    rows = np.arange(5, dtype=np.int64) + 2**40
    points = pt.PointsResult(
        view=VIEW,
        gen=3,
        y_ref=y,
        x=np.linspace(0.0, 1.0, 5),
        y=np.array([1.0, np.nan, -0.0, 1e308, -1e308]),
        rows=rows,
        xv=core.ns[:5].copy(),
        yv=core.u8[:5].copy(),
        n_dropped=1,
        n_nonpositive=0,
    )
    csv = pt.CsvRequest(
        view=VIEW,
        path="/tmp/out.csv",
        kind="points",
        header=("series", "row", "x", "y"),
        columns=(rows, core.ns[:5].copy(), core.u8[:5].copy()),
        axes=(None, core.ts_axis, None),
        names=("value", "ts"),
        series=np.array([0, 0, 1, 1, 0], dtype=np.int16),
    )
    error = error_info(
        ChunkTooLargeError(2**31, 2**29), file_path="/data/a.h5", object_path="/bigchunk_2g"
    )
    return [
        y,
        x,
        nd,
        pt.PlotRequest(
            view=VIEW,
            gen=3,
            file_id=1,
            ys=(y, nd),
            x=x,
            chart="line",
            width_px=1200,
            height_px=800,
            grid=GRID,
            density_threshold=200_000,
            ui_level_cap=8 * MiB,
        ),
        info,
        x_info,
        pt.PlotOpened(
            view=VIEW,
            gen=3,
            file_id=1,
            ys=(info,),
            x=x_info,
            n=10**9,
            flow="worker_scan",
            levels=(core.levels, core.u8_levels),
            stats=(core.stats, None),
            monotonic=None,
            first_break_row=None,
            scales=(core.scale,),
            pending=(("/table", ("ts_units",)),),
            warnings=("2 of 4 source files of this virtual dataset are missing.",),
            cache_dir="/cache/pyramids",
            cache_cap=2**30,
            cache_min_free=2 * 2**30,
            nbytes=12_345,
        ),
        pt.CoarseRequest(view=VIEW, gen=3, file_id=1, refs=(y, x), n=10**9, box_ms=400.0),
        coarse_span,
        fill_span,
        coarse,
        done,
        pt.HistSpec(lo=-(2**63), hi=2**64 - 1, integer=True),
        pt.DensitySpec(x_range=(0.0, 1.0), y_range=(-3.0, 2.0), nx=587, ny=384, log_y=True),
        spec,
        dataclasses.replace(spec, hist=None, density=pt.DensitySpec(None, None, 64, 64)),
        hist,
        density,
        partial,
        result,
        view_request,
        pt.RangeSpec(
            view=VIEW,
            gen=3,
            seq=13,
            path="/series_1e9",
            refs=(y,),
            x=None,
            x0=0.0,
            x1=1e9,
            i0=0,
            i1=10**9,
            grid=GRID,
        ),
        view_result,
        pt.PointsRequest(VIEW, 3, 1, y, x, n=199_999, log_x=True, allow_temporary_budget=2**31),
        points,
        pt.ValueRequest(VIEW, 3, 1, row=26_843_545_599, y=y, x=x),
        pt.ValueResult(
            VIEW, 3, row=26_843_545_599, y=y, y_value=np.uint64(2**64 - 1), x_value=None
        ),
        pt.ValueResult(
            VIEW, 3, row=5, y=x, y_value=np.float64(np.nan), x_value=core.ns[5:6].view("M8[ns]")[0]
        ),
        csv,
        pt.ExportProgress(VIEW, rows_done=4_096, rows_total=4_692),
        pt.ExportDone(VIEW, path="/tmp/out.csv", nbytes=720_000),
        pt.SiblingsRequest(VIEW, 3, 1, group="/series", length=10_000, exclude="/series/values"),
        pt.Siblings(VIEW, 3, paths=("/series/index",), scanned=2, truncated=False),
        pt.CacheInfo(nbytes=2**30, files=12, freed=0),
        pt.PlotFailed(VIEW, 3, "scan", error),
        pt.PlotFailed(
            VIEW, 3, "open", plain_error("WorkerCrashed", "The background worker stopped.")
        ),
        pt.PlotUpdate(
            view=VIEW,
            gen=3,
            coarse=coarse,
            partial=partial,
            result=None,
            conventions=tuple(core.compound),
            phase="scanning",
        ),
        pt.PlotUpdate(VIEW, 3, done, None, result, None, "complete", restarted=True),
    ]


# ------------------------------------------------------------------------------- comparison
def same(a: object, b: object, where: str = "value") -> None:
    """``a`` and ``b`` are equal bit for bit: dataclasses field by field (core records too),
    arrays and NumPy scalars by dtype, shape and bytes (NaN payloads, -0.0, uint64 extremes),
    floats by their bits. Arrays and records that hold objects (a compound's fill record with a
    string field) compare by their items, since their bytes are pointers."""
    assert type(a) is type(b), f"{where}: {type(a).__name__} != {type(b).__name__}"
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        for field in dataclasses.fields(a):
            same(getattr(a, field.name), getattr(b, field.name), f"{where}.{field.name}")
    elif isinstance(a, (np.ndarray, np.generic)) and a.dtype.hasobject:
        assert isinstance(b, (np.ndarray, np.generic))
        assert (a.dtype, a.shape) == (b.dtype, b.shape), where
        assert repr(a.tolist()) == repr(b.tolist()), where
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray)
        assert (a.dtype, a.shape) == (b.dtype, b.shape), where
        assert a.tobytes() == b.tobytes(), where
    elif isinstance(a, np.generic):
        assert isinstance(b, np.generic)
        assert a.dtype == b.dtype, where
        assert a.tobytes() == b.tobytes(), where
    elif isinstance(a, float):
        assert isinstance(b, float)
        assert a == b or (math.isnan(a) and math.isnan(b)), where
        assert math.copysign(1.0, a) == math.copysign(1.0, b), where
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list))
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(a, Mapping):
        assert isinstance(b, Mapping)
        assert list(a) == list(b), where
        for key in a:
            same(a[key], b[key], f"{where}[{key!r}]")
    else:
        assert a == b, where


def loose(value: object) -> Any:
    """``value`` typed as anything: tests pass NumPy scalars and lists where the records
    declare Python ints and tuples."""
    return value


def roundtrip(value: object) -> object:
    return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301  (our own bytes)


# ------------------------------------------------------------------------------- tests
def test_every_payload_is_plain_and_pickles_bit_for_bit(core: Core) -> None:
    """Every record of plot_types, built from real core records, passes the payload walk
    without a bound and pickles to an equal record (arrays bit for bit)."""
    values = payloads(core)
    classes = {
        getattr(pt, name)
        for name in pt.__all__
        if isinstance(getattr(pt, name), type) and dataclasses.is_dataclass(getattr(pt, name))
    }
    assert {type(v) for v in values} == classes
    assert len(classes) == 30  # 12 requests and 18 results of 4.2.1 and 4.3
    for value in values:
        assert_plain(value, max_items=None)
        assert_plain(value)
        same(value, roundtrip(value), type(value).__name__)
    assert_plain(values, max_items=None)


def test_records_are_frozen_slotted_and_compare_as_the_contract_says(core: Core) -> None:
    for value in payloads(core):
        cls = type(value)
        params = cls.__dataclass_params__
        assert params.frozen, cls.__name__
        assert "__slots__" in cls.__dict__, cls.__name__
        assert params.eq is (cls.__name__ not in ARRAY_RECORDS), cls.__name__
        first = dataclasses.fields(value)[0].name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, first, getattr(value, first))
    request = payloads(core)[3]
    assert isinstance(request, pt.PlotRequest)
    assert roundtrip(request) == request
    assert hash(roundtrip(request)) == hash(request)


def test_core_records_survive_pickling_exactly(core: Core) -> None:
    """The integers of records keep their dtype through the pipe: uint64 extremes near 2**64
    and nanosecond times above 2**53 come back exact, NaT included [SC26]."""
    partial = next(p for p in payloads(core) if isinstance(p, pt.ScanPartial))
    back = roundtrip(partial)
    assert isinstance(back, pt.ScanPartial)
    u8_top = back.deltas[1][-1]
    assert u8_top.vmax.dtype == np.uint64
    assert int(u8_top.vmax.max()) == 2**64 - 1
    view = next(p for p in payloads(core) if isinstance(p, pt.ViewResult))
    points = roundtrip(view)
    assert isinstance(points, pt.ViewResult)
    ns = points.points[1]
    assert ns.values.dtype == np.int64
    assert int(ns.values.max()) == int(core.ns.max()) > 2**53
    assert int(ns.values.min()) == NAT
    assert np.array_equal(ns.rows, view.points[1].rows)
    assert isinstance(points.grid, PixelGrid)
    assert points.grid == LOG_GRID
    info = next(p for p in payloads(core) if isinstance(p, pt.SeriesInfo))
    fill = roundtrip(info)
    assert isinstance(fill, pt.SeriesInfo)
    assert isinstance(fill.fill, FillRuns)
    assert fill.fill.written.dtype == np.int64
    assert fill.fill.written.shape == (9, 2)
    assert np.array_equal(fill.fill.written, core.fill.written)
    assert math.isnan(float(fill.fill.fill))  # type: ignore[arg-type]


def test_payloads_unpickle_in_a_fresh_process_without_qt(core: Core, tmp_path: Path) -> None:
    """The worker unpickles specs and the UI unpickles results: a fresh interpreter loads
    every payload (inside WRequest, WReply and WProgress too) and imports no Qt module."""
    values = payloads(core)
    scan = next(v for v in values if isinstance(v, pt.ScanSpec))
    rng = next(v for v in values if isinstance(v, pt.RangeSpec))
    partial = next(v for v in values if isinstance(v, pt.ScanPartial))
    result = next(v for v in values if isinstance(v, pt.ScanResult))
    wrapped = [
        WRequest(1, WOp.SCAN, spec=scan),
        WRequest(2, WOp.M4_RANGE, spec=rng),
        WProgress(1, partial, worker_used=37 * MiB, files_open=1),
        WReply(1, True, value=result),
    ]
    blob = tmp_path / "payloads.pickle"
    blob.write_bytes(pickle.dumps([*values, *wrapped], protocol=pickle.HIGHEST_PROTOCOL))
    code = (
        "import pickle, sys\n"
        f"objs = pickle.loads(open({str(blob)!r}, 'rb').read())\n"
        "qt = sorted(m for m in sys.modules if m.split('.')[0] in ('PySide6', 'shiboken6', "
        "'pyqtgraph'))\n"
        "first = objs[0]\n"
        "print(len(objs), type(first).__name__, qt)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.split() == [str(len(values) + 4), "ColumnRef", "[]"]


def test_column_ref_cache_column_is_stable_and_distinct() -> None:
    """The text of a column is stable (the cache key, 3.9) and differs for each part, member,
    axis and index; the axis entry of the index and NumPy integers do not change it; member
    names with separators or bytes that were not UTF-8 stay distinct and encode."""
    plain = pt.ColumnRef("/d")
    assert plain.cache_column() == "|axis=0|index=0|part=value"
    nested = pt.ColumnRef("/t", member=("pos", "err"), axis=1, index=(3, 0, 5), part=Selector.ABS)
    assert nested.cache_column() == "pos.err|axis=1|index=3,0,5|part=abs"
    assert pt.ColumnRef("/t", ("a.b",)).cache_column() == "a%2Eb|axis=0|index=0|part=value"
    texts = {
        *(pt.ColumnRef("/d", part=part).cache_column() for part in Selector),
        pt.ColumnRef("/d", member=("a",)).cache_column(),
        pt.ColumnRef("/d", member=("a", "b")).cache_column(),
        pt.ColumnRef("/d", member=("a.b",)).cache_column(),
        pt.ColumnRef("/d", member=("a|axis=0",)).cache_column(),
        pt.ColumnRef("/d", member=("a,b",)).cache_column(),
        pt.ColumnRef("/d", member=("a%2Eb",)).cache_column(),
        pt.ColumnRef("/d", member=("\udcff",)).cache_column(),
        pt.ColumnRef("/m", axis=0, index=(0, 7)).cache_column(),
        pt.ColumnRef("/m", axis=1, index=(7, 0)).cache_column(),
        pt.ColumnRef("/m", axis=0, index=(0, 8)).cache_column(),
        pt.ColumnRef("/m", axis=1, index=(8, 0)).cache_column(),
        pt.ColumnRef("/n", axis=2, index=(1, 2, 0)).cache_column(),
        pt.ColumnRef("/n", axis=2, index=(2, 1, 0)).cache_column(),
    }
    assert len(texts) == 5 + 7 + 6
    for text in texts:
        text.encode("utf-8")  # lone surrogates are escaped
    same_ref = pt.ColumnRef("/m", axis=1, index=loose((np.int64(7), np.int64(12345))))
    assert same_ref.index == (7, 0)
    assert all(type(i) is int for i in same_ref.index)
    assert same_ref == pt.ColumnRef("/m", axis=1, index=(7, 0))
    assert same_ref.cache_column() == "|axis=1|index=7,0|part=value"
    assert hash(same_ref) == hash(pt.ColumnRef("/m", axis=1, index=loose([7, 0])))
    assert pt.ColumnRef("/d", part="phase").part is Selector.PHASE  # type: ignore[arg-type]
    assert roundtrip(nested) == nested
    assert roundtrip(nested).cache_column() == nested.cache_column()  # type: ignore[attr-defined]


def test_column_ref_validation() -> None:
    with pytest.raises(ValueError, match="beyond"):
        pt.ColumnRef("/d", axis=1, index=(0,))
    with pytest.raises(ValueError, match="negative"):
        pt.ColumnRef("/d", axis=0, index=(0, -1))
    with pytest.raises(ValueError, match="at least one"):
        pt.ColumnRef("/d", index=())
    with pytest.raises(TypeError):
        pt.ColumnRef("/d", axis=1.0, index=(0, 0))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pt.ColumnRef("")
    with pytest.raises(TypeError):
        pt.ColumnRef("/d", member=(b"x",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="angle"):
        pt.ColumnRef("/d", part="angle")  # type: ignore[arg-type]
    assert pt.ColumnRef("/d", member=["a", "b"]).member == ("a", "b")  # type: ignore[arg-type]


def test_column_ref_labels(zoo: LocalH5File, slicer: Slicer) -> None:
    """Contract 5.3: the dotted field name, "column {c:,}", "row {r:,}", the dataset's base
    name, and the complex part's suffix (known from the column specs)."""
    nested = specs_of(zoo, slicer, "/dtypes/compound_nested")
    leaf = next(s for s in nested if len(s.member_path) > 1)
    ref = pt.ColumnRef("/dtypes/compound_nested", member=leaf.member_path)
    assert ref.label(nested) == leaf.name
    assert ref.label() == ".".join(leaf.member_path)
    assert pt.ColumnRef("/group/temperature").label() == "temperature"
    assert pt.ColumnRef("/m", axis=0, index=(0, 1_234)).label() == "column 1,234"
    assert pt.ColumnRef("/m", axis=1, index=(5_000, 0)).label() == "row 5,000"
    assert pt.ColumnRef("/n", axis=1, index=(3, 0, 5)).label() == "[3, :, 5]"
    assert pt.ColumnRef("/c", member=("a",), axis=0, index=(0, 2)).label() == "a column 2"
    assert pt.ColumnRef("/tab\nle").label() == "tab\\nle"
    complex64 = specs_of(zoo, slicer, "/dtypes/complex64")
    assert pt.ColumnRef("/dtypes/complex64").label(complex64) == "complex64 · |z|"
    assert pt.ColumnRef("/dtypes/complex64", part=Selector.PHASE).label() == (
        "complex64 · arg z (radians)"
    )
    assert pt.ColumnRef("/dtypes/complex64").label() == "complex64"
    floats = specs_of(zoo, slicer, "/dtypes/float64")
    assert pt.ColumnRef("/dtypes/float64", part=Selector.REAL).label(floats) == "float64"


def test_column_ref_refuses_a_table_target() -> None:
    """Rule 65: a path holding a NUL (``core.adapters.table_target``) never becomes a column
    of a plot or statistics: ``ValueError``."""
    for path in ("/fixed\x00table", "/t\x00index", "\x00", "/a/b\x00"):
        with pytest.raises(ValueError, match="NUL"):
            pt.ColumnRef(path)
        with pytest.raises(ValueError, match="NUL"):
            pt.ColumnRef(path, ("value",), element=0, name="value")
    assert pt.ColumnRef("/fixed/table").path == "/fixed/table"


def test_column_ref_element_is_part_of_equality_and_the_cache_column() -> None:
    """Contract 4.1.5: ``element`` (an element of a 1-D array member) distinguishes refs and
    their ``cache_column`` ("|element=i" appended); refs without one keep M4's text."""
    member = ("values_block_1",)
    whole = pt.ColumnRef("/t", member)
    first = pt.ColumnRef("/t", member, element=0)
    second = pt.ColumnRef("/t", member, element=loose(np.int64(1)))
    assert type(second.element) is int
    assert len({whole, first, second}) == 3
    assert whole.cache_column() == "values_block_1|axis=0|index=0|part=value"
    assert first.cache_column() == "values_block_1|axis=0|index=0|part=value|element=0"
    assert second.cache_column() == "values_block_1|axis=0|index=0|part=value|element=1"
    assert len({r.cache_column() for r in (whole, first, second)}) == 3
    assert roundtrip(second) == second
    assert_plain(second, max_items=None)
    with pytest.raises(ValueError, match="at least 0"):
        pt.ColumnRef("/t", member, element=-1)
    with pytest.raises(TypeError):
        pt.ColumnRef("/t", member, element=True)
    with pytest.raises(TypeError):
        pt.ColumnRef("/t", member, element=loose(1.0))
    # positional construction of M4 still works; the new fields come after ``part``
    assert pt.ColumnRef("/t", member, 0, (0,), Selector.VALUE, 1) == second


def test_column_ref_name_is_outside_equality_and_labels_the_series(
    zoo: LocalH5File, slicer: Slicer
) -> None:
    """Contract 4.1.5: ``name`` (an adapter's column name) is not part of equality, hashing or
    ``cache_column``; ``label`` returns it, plus the complex part's suffix; an element ref
    without a name is labelled "{member}[{element}]"."""
    plain = pt.ColumnRef("/fixed/block1_values", axis=0, index=(0, 1))
    named = pt.ColumnRef("/fixed/block1_values", axis=0, index=(0, 1), name="value")
    assert named == plain
    assert hash(named) == hash(plain)
    assert {named: 1}[plain] == 1
    assert named.cache_column() == plain.cache_column()
    assert plain.label() == "column 1"
    assert named.label() == "value"
    assert named.label([]) == "value"
    roundtripped = roundtrip(named)
    assert isinstance(roundtripped, pt.ColumnRef)
    assert roundtripped.name == "value"
    assert_plain(named, max_items=None)
    element = pt.ColumnRef("/t", ("values_block_1",), element=1)
    assert element.label() == "values_block_1[1]"
    assert pt.ColumnRef("/t", ("values_block_1",), element=1, name="b2").label() == "b2"
    assert pt.ColumnRef("/t", ("x",), name="a\nb").label() == "a\\nb"  # escaped like names
    assert pt.ColumnRef("/t", ("x",), name="").label() == ""
    complex64 = specs_of(zoo, slicer, "/dtypes/complex64")
    named_complex = pt.ColumnRef("/dtypes/complex64", name="z")
    assert named_complex.label(complex64) == "z · |z|"
    assert pt.ColumnRef("/dtypes/complex64", part=Selector.REAL, name="z").label() == "z · Re z"
    with pytest.raises(TypeError, match="name"):
        pt.ColumnRef("/t", name=loose(b"value"))


def test_column_ref_labels_of_array_elements(store: LocalH5File, slicer: Slicer) -> None:
    """With the dataset's specs an element ref takes the member's stored name and "[e]" once,
    whether the specs hold the array's spec or the element's own (``element_spec``)."""
    path = "/variants/blocks_table/table"
    specs = specs_of(store, slicer, path)
    array = next(s for s in specs if s.name == "values_block_1")
    ref = pt.ColumnRef(path, ("values_block_1",), element=1)
    assert ref.label(specs) == "values_block_1[1]"
    own = element_spec(array, 1, {})
    assert own is not None
    assert ref.label([own]) == "values_block_1[1]"
    assert pt.ColumnRef(path, ("values_block_1",), element=1, name="b2").label(specs) == "b2"


def test_cache_info_op_is_outside_equality() -> None:
    info = pt.CacheInfo(10, 1, 0, "clear_root")
    assert info == pt.CacheInfo(10, 1, 0)
    assert info.op == "clear_root"
    assert pt.CacheInfo(10, 1, 0).op == ""
    assert roundtrip(info) == info
    assert_plain(info, max_items=None)
    with pytest.raises(TypeError):
        pt.CacheInfo(10, 1, 0, loose(3))


def test_positions_become_python_ints_and_floats_are_refused(core: Core) -> None:
    """Rule 12: rows, counts, sequence numbers and sizes given as NumPy integers are stored as
    Python ints; a float position raises TypeError, a bool too."""
    request = pt.ValueRequest(
        VIEW,
        loose(np.int64(3)),
        loose(np.int32(1)),
        loose(np.uint64(2**63 + 1)),
        pt.ColumnRef("/d"),
        None,
    )
    assert type(request.row) is int
    assert request.row == 2**63 + 1
    assert type(request.gen) is int
    view = pt.ViewRequest(
        VIEW,
        1,
        loose(np.int64(2)),
        1,
        loose([pt.ColumnRef("/d")]),
        None,
        loose(np.float32(0.5)),
        7,
        loose(np.int64(0)),
        loose(np.int64(26_843_545_600)),
        GRID,
        loose([np.int64(3)]),
        loose([None]),
    )
    assert type(view.i1) is int
    assert type(view.x0) is float
    assert view.x1 == 7.0
    assert view.refs == (pt.ColumnRef("/d"),)
    assert view.ui_levels == (3,)
    assert type(view.ui_levels[0]) is int
    assert view.cache_paths == (None,)
    with pytest.raises(TypeError):
        pt.ValueRequest(VIEW, 3, 1, 2.0, pt.ColumnRef("/d"), None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pt.CacheInfo(nbytes=True, files=0, freed=0)
    with pytest.raises(ValueError, match="at least 0"):
        pt.CacheInfo(nbytes=-1, files=0, freed=0)
    with pytest.raises(ValueError, match="reversed"):
        pt.ViewRequest(VIEW, 1, 1, 1, (), None, 0.0, 1.0, 5, 4, GRID, (), ())
    with pytest.raises(ValueError, match="reversed"):
        pt.CoarseSpan("/d", (), 5, 4, (), False)
    with pytest.raises(TypeError, match="number"):
        pt.ViewResult(VIEW, 1, 1, "0", 1.0, 0, 1, GRID, True, True, 0, (), 0)  # type: ignore[arg-type]
    assert pt.ViewResult(VIEW, 1, 1, 0, 1, 0, 1, GRID, False, False, -1, (), 0).level == -1


def test_plot_request_rules() -> None:
    y = pt.ColumnRef("/d")
    base: dict[str, Any] = {
        "view": VIEW,
        "gen": 1,
        "file_id": 1,
        "x": None,
        "chart": "line",
        "width_px": 1200,
        "height_px": 800,
        "grid": GRID,
        "density_threshold": 200_000,
        "ui_level_cap": 8 * MiB,
    }
    assert len(pt.PlotRequest(ys=(y,) * pt.MAX_SERIES, **base).ys) == 8
    with pytest.raises(ValueError, match="1 to 8 series"):
        pt.PlotRequest(ys=(y,) * 9, **base)
    with pytest.raises(ValueError, match="1 to 8 series"):
        pt.PlotRequest(ys=(), **base)
    with pytest.raises(TypeError, match="ColumnRefs"):
        pt.PlotRequest(ys=loose(("/d",)), **base)
    with pytest.raises(ValueError, match="chart"):
        pt.PlotRequest(ys=(y,), **{**base, "chart": "pie"})
    for chart in ("line", "scatter", "density", "histogram"):
        assert pt.PlotRequest(ys=(y,), **{**base, "chart": chart}).chart == chart


def test_literal_fields_are_checked(core: Core) -> None:
    error = plain_error("X", "x")
    with pytest.raises(ValueError, match="op"):
        pt.PlotFailed(VIEW, 1, "export-csv", error)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ErrorInfo"):
        pt.PlotFailed(VIEW, 1, "open", "boom")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="phase"):
        pt.PlotUpdate(VIEW, 1, None, None, None, None, "done")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        pt.CsvRequest(VIEW, "/x.csv", "lines", (), (), (), (), np.empty(0, np.int16))  # type: ignore[arg-type]
    opened = next(p for p in payloads(core) if isinstance(p, pt.PlotOpened))
    with pytest.raises(ValueError, match="flow"):
        dataclasses.replace(opened, flow="cache")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="monotonic"):
        dataclasses.replace(opened, monotonic="sorted")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one entry per column"):
        dataclasses.replace(opened, stats=(None,))
    assert dataclasses.replace(opened, levels=(), stats=()).levels == ()
    scan = next(p for p in payloads(core) if isinstance(p, pt.ScanSpec))
    with pytest.raises(ValueError, match="roles"):
        dataclasses.replace(scan, roles=("y", "z"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one entry per column"):
        dataclasses.replace(scan, roles=("y",))
    with pytest.raises(ValueError, match="known_stats"):
        dataclasses.replace(scan, known_stats=(None,))
    with pytest.raises(ValueError, match="at least one bin"):
        pt.DensitySpec(None, None, 0, 64)


def test_arrays_are_owned_and_lossless() -> None:
    """A payload's arrays are C-contiguous and its own: a fresh array is kept as it is, a view
    or a strided array is copied once; dtypes are converted only without loss."""
    counts = np.arange(FINE_BINS, dtype=np.int64)
    snapshot = pt.HistSnapshot(counts, 0.0, 1.0, False, 1, FINE_BINS, 0, 0, 0, 0, True)
    assert snapshot.counts is counts
    strided = np.arange(2 * FINE_BINS, dtype=np.int64)[::2]
    snapshot = pt.HistSnapshot(strided, 0.0, 1.0, False, 1, FINE_BINS, 0, 0, 0, 0, True)
    assert snapshot.counts.base is None
    assert snapshot.counts.flags.c_contiguous
    assert np.array_equal(snapshot.counts, strided)
    narrow = np.arange(10, dtype=np.uint32)
    widened = pt.HistSnapshot(loose(narrow), 0, 9, True, 1, 10, 0, 0, 0, 0, True).counts
    assert widened.dtype == np.int64
    assert widened.tolist() == list(range(10))
    with pytest.raises(TypeError, match="int64"):
        pt.HistSnapshot(loose(np.arange(3.0)), 0, 2, True, 1, 3, 0, 0, 0, 0, True)
    with pytest.raises(TypeError, match="NumPy array"):
        pt.HistSnapshot([1, 2], 0, 2, True, 1, 3, 0, 0, 0, 0, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dimension"):
        pt.DensitySnapshot(np.zeros(4, np.uint32), (0, 1), (0, 1), False, False, 0, 0, 0, True)
    grid = np.zeros((384, 587), dtype=np.uint32)
    transposed = pt.DensitySnapshot(grid.T, (0, 1), (0, 1), False, False, 0, 0, 0, True)
    assert transposed.counts.flags.c_contiguous
    assert transposed.counts.shape == (587, 384)
    with pytest.raises(TypeError, match="uint32"):
        pt.DensitySnapshot(np.zeros((2, 2), np.int64), (0, 1), (0, 1), False, False, 0, 0, 0, True)
    base = np.arange(10.0)
    points = pt.PointsResult(
        VIEW, 1, pt.ColumnRef("/d"), base[:4], base[4:8], np.arange(4), base[:4], base[:4], 0, 0
    )
    for name in ("x", "y", "rows", "xv", "yv"):
        array = getattr(points, name)
        assert array.base is None
        assert not np.shares_memory(array, base)
    assert points.rows.dtype == np.int64
    with pytest.raises(ValueError, match="one entry per column"):
        pt.PointsResult(
            VIEW, 1, pt.ColumnRef("/d"), base[:4], base[:3], np.arange(4), base[:4], base[:4], 0, 0
        )


def test_csv_request_rules(core: Core) -> None:
    rows = np.arange(4, dtype=np.int64)
    view = rows[1:]
    request = pt.CsvRequest(
        VIEW,
        "/x.csv",
        "points",
        ("series", "row", "x", "y"),
        (view, view.astype(np.float64), core.ns[:3]),
        (None, None, core.ts_axis),
        ("a",),
        np.zeros(3, dtype=np.int8),
    )
    assert request.columns[0].base is None
    assert request.series.dtype == np.int16
    assert request.columns[2].dtype == np.int64
    with pytest.raises(ValueError, match="equal lengths"):
        pt.CsvRequest(
            VIEW,
            "/x.csv",
            "histogram",
            ("a", "b"),
            (rows, rows[:2]),
            (None, None),
            (),
            np.empty(0, np.int16),
        )
    with pytest.raises(ValueError, match="one entry per column"):
        pt.CsvRequest(VIEW, "/x.csv", "histogram", ("a",), (rows,), (), (), np.empty(0, np.int16))
    with pytest.raises(ValueError, match="series index per row"):
        pt.CsvRequest(
            VIEW, "/x.csv", "points", ("r",), (rows,), (None,), ("a",), np.zeros(2, np.int16)
        )
    with pytest.raises(ValueError, match="beyond its names"):
        pt.CsvRequest(
            VIEW, "/x.csv", "points", ("r",), (rows,), (None,), ("a",), np.ones(4, np.int16)
        )
    with pytest.raises(TypeError, match="1-D"):
        pt.CsvRequest(
            VIEW,
            "/x.csv",
            "density",
            ("a",),
            (np.zeros((2, 2)),),
            (None,),
            (),
            np.empty(0, np.int16),
        )
    density = pt.CsvRequest(
        VIEW, "/x.csv", "density", ("x_start",), (rows,), (None,), (), np.empty(0, np.int16)
    )
    assert density.series.size == 0


def test_constants_shared_by_both_sides() -> None:
    assert pt.MAX_SERIES == 8
    assert (pt.SCAN_PARTIAL_MS, pt.HIST_SNAPSHOT_MS, pt.DENSITY_SNAPSHOT_MS) == (
        100.0,
        250.0,
        500.0,
    )


def test_series_info_axis_of_the_row_index_pickles() -> None:
    """The row index's axis (``plot_axes.ROW_AXIS``) and an X series whose axis has a column
    are plain values a payload can carry."""
    request = pt.CoarseRequest(VIEW, 1, 1, (pt.ColumnRef("/d"),), 10, 400)
    assert request.box_ms == 400.0
    assert type(request.box_ms) is float
    assert_plain(ROW_AXIS, max_items=None)
    assert roundtrip(ROW_AXIS) == ROW_AXIS
    assert isinstance(roundtrip(AxisSpec("number", "n")), AxisSpec)


def test_a_h5py_object_is_never_plain(core: Core, sparse: LocalH5File) -> None:
    """The walk catches an h5py object smuggled into a payload's open mapping (the cache key)."""
    info = next(p for p in payloads(core) if isinstance(p, pt.SeriesInfo))
    with h5py.File(sparse.path, "r") as f:
        bad = dataclasses.replace(info, cache_key={"dataset": f["/series_1e9"]})
        with pytest.raises(AssertionError, match="h5py"):
            assert_plain(bad, max_items=None)

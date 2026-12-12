"""Wave-1b gate cross tests (M4 contract 13 L-3, section 9): the plot axes and payloads of
wave 1b with the core of wave 1, on the regenerated ci fixtures.

Every plottable column of every non-empty dataset of the ci files UX2 counted (a complex
column under each of its five parts; of a dataset wider than 64 plottable columns, 64 spread
over it, the others through the dtype and fill checks only) goes the way a scan will take it:

* values read through the Slicer at index 0 (compound fields as the strided views a structured
  read gives) -> ``plot_axes.numeric_block`` -> a ``PyramidBuilder`` of the dtype
  ``plot_axes.agg_dtype_for`` names (fed in blocks cut at random rows), ``Moments``,
  ``MonotonicCheck`` and an ``IntHistogram`` (integer aggregation values) or a
  ``FixedHistogram``; every level equals the oracle of the aggregation values;
* the column's fill value (``Slicer.fill_runs``; the member's field of a compound's record) ->
  ``numeric_block`` -> ``const_records`` / ``feed_constant``, equal to brute force over the
  repeated value (a raw fill is not an aggregation value: a complex part, an HDF5 TIME);
* the records -> ``to_coords`` (finite exactly where the aggregation values are) and
  ``line_points`` -> ``value_text``, whose readout of an aggregation value equals the readout
  of the stored value of the same row (a complex value adds the stored value after its part);
* all of it packed into ``ColumnRef``, ``SeriesInfo``, ``PlotOpened``, ``ScanResult``,
  ``ScanPartial``, ``HistSnapshot`` and ``PlotUpdate``, which pass
  ``check_plain(max_items=None)`` and pickle bit for bit with their dtypes.

The datasets that flow are exactly the plottable ones of ``test_plot_axes``'s golden table and
dataset states (119). Also: a series label passed as an axis title names a complex part once,
and the sortedness literals of ``stats`` and ``plot_types`` agree.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, get_args

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import ZOO_LONGDOUBLE, FixtureStore
from tests.core import oracles as orc
from tests.services.plain import assert_plain
from tests.services.test_plot_axes import (
    FIXTURE_OF,
    GOLDEN,
    UX2_FILES,
    as_aggregated,
    dataset_paths,
    golden_key,
    specs_of,
)
from tests.services.test_plot_types import same
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import (
    BucketRecords,
    PixelGrid,
    PyramidBuilder,
    PyramidLevel,
    Selector,
    const_records,
    line_points,
)
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import plot_axes as pa
from tinyh5.services import plot_types as pt
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.requests import ViewKey

pytestmark = pytest.mark.filterwarnings("error")

VIEW: ViewKey = ("plot", 0)
#: Rows read from the start of each series (two level-1 buckets beyond a level-2 bucket).
ROWS = 4_224
#: Chunks that decode more than this are not read here (``/bigchunk_*``): their columns go
#: through the fill path only.
READ_CHUNK_MAX = 16 * MiB
#: Readouts compared per column (spread over the series' points).
READOUTS = 24
#: Columns of one dataset that take the whole chain (spread, first and last included); the
#: others of a wider one (zoo ``/dtypes/compound_wide``: 2,340) get the dtype and fill checks.
FULL_COLUMNS = 64
FORMATS = (
    NumberFormat(),
    NumberFormat(float_mode="fixed", float_decimals=3, int_mode="grouped"),
    NumberFormat(float_mode="scientific", float_decimals=2, int_mode="hex"),
)
COMPLEX_PARTS = tuple(Selector)
#: Plottable datasets with values per UX2 file: 157 in all (``test_plot_axes`` dataset states;
#: 119 before Milestone 5b's fixture objects added 6 to zoo.h5 and 32 to pandas_store.h5), and
#: x86_64 Linux's /dtypes/longdouble.
FLOWING = {
    "zoo.h5": 82 + ZOO_LONGDOUBLE,
    "big_table.h5": 1,
    "huge_sparse.h5": 5,
    "huge_contig.h5": 3,
    "pandas_store.h5": 62,
    "mat73.mat": 1,
    "userblock.h5": 1,
    "zoo_external.h5": 1,
    "vds_src_0.h5": 1,
}


# ------------------------------------------------------------------------------ helpers
@dataclass
class Flowed:
    """What one dataset's columns became (one entry per column and part)."""

    path: str
    infos: list[pt.SeriesInfo] = field(default_factory=list)
    levels: list[tuple[PyramidLevel, ...]] = field(default_factory=list)
    stats: list[st.ColumnStats] = field(default_factory=list)
    checks: list[st.MonotonicCheck] = field(default_factory=list)
    hists: list[pt.HistSnapshot] = field(default_factory=list)


def roundtrip(value: object) -> object:
    return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301  (our own bytes)


def all_records(level: PyramidLevel) -> BucketRecords:
    return level.records(level.j0, level.j0 + level.count)


def leaf(values: Any, spec: ColumnSpec) -> Any:
    for name in spec.member_path:
        values = values[name]
    return values


def read_start(
    handle: LocalH5File, slicer: Slicer, info: NodeInfo, specs: Sequence[ColumnSpec], rows: int
) -> Any:
    """The first ``rows`` values along dimension 0 (index 0 elsewhere) of the dataset, the
    plottable fields of a compound only (a structured array: its fields are strided views)."""
    assert info.shape is not None
    selection: tuple[int | slice, ...] = (slice(0, rows), *([0] * (len(info.shape) - 1)))
    fields = None
    if specs[0].member is not None:
        fields = tuple(
            dict.fromkeys(
                s.member for s in specs if s.member is not None and pa.plottable(s) is None
            )
        )
    with slicer.read(handle, ReadRequest(info.path, selection, fields=fields)) as result:
        return np.array(result.array, copy=True)


def is_bad(agg: NDArray[Any]) -> NDArray[np.bool_]:
    """Non-finite aggregation values (NaN, ±Inf; ``NAT`` in every int64 column, D-6)."""
    return orc.nonfinite(agg, nat=agg.dtype == np.int64)


def check_fill(fill: object, spec: ColumnSpec, part: Selector, dtype: np.dtype[Any]) -> None:
    """A fill value reaches the pyramid as an aggregation value: through ``numeric_block``
    (the member's field of a compound record first), never raw."""
    value = np.asarray(leaf(fill, spec)).reshape(1)
    agg = pa.numeric_block(value, spec, part)
    assert agg.dtype == dtype, (spec.name, part)
    nat = dtype == np.int64
    edges = np.array([0, 64, 100], dtype=np.int64)
    got = const_records(edges, agg[0], dtype)
    want = orc.brute_m4(np.repeat(agg, 100), 0, edges.tolist(), nat=nat)
    assert orc.compare_records(got, want) == [], (spec.name, part)
    builder = PyramidBuilder(100, dtype, emit_from=1)
    builder.feed_constant(100, agg[0])
    builder.finish()
    (level,) = builder.take_deltas()
    whole = orc.reduceat_level(np.repeat(agg, 100), 1, nat=nat)
    assert orc.compare_records(all_records(level), whole) == []


def check_readouts(
    agg: NDArray[Any], stored: Any, level: PyramidLevel, axis: pa.AxisSpec, spec: ColumnSpec
) -> int:
    """``value_text`` of the aggregation values ``line_points`` carries equals that of the
    stored values of their rows (a complex readout writes the part, then the stored value; a
    long double on x86_64 Linux aggregates as its float64 rounding, ``as_aggregated``)."""
    points = line_points(all_records(level))
    rows = points.rows
    good = np.flatnonzero(~is_bad(points.values))
    assert np.array_equal(points.values[good], agg[rows[good]]), spec.name
    compared = 0
    for i in good[:: max(1, len(good) // READOUTS)].tolist():
        row = int(rows[i])
        for fmt in FORMATS:
            from_agg = pa.value_text(points.values[i], axis, fmt)
            from_stored = pa.value_text(as_aggregated(stored[row]), axis, fmt)
            if spec.kind == "complex":
                assert from_stored.startswith(from_agg + " ("), (from_agg, from_stored)
            else:
                assert from_agg == from_stored, (spec.name, row, fmt)
        compared += 1
    return compared


def flow_column(  # noqa: PLR0917  (one column of one dataset, as the scan holds it)
    flowed: Flowed,
    stored: Any,
    spec: ColumnSpec,
    part: Selector,
    info: NodeInfo,
    runs: FillRuns | None,
    rng: np.random.Generator,
) -> int:
    """One column under one part, from stored values to payload records; returns the readouts
    compared."""
    assert info.shape is not None
    dtype = pa.agg_dtype_for(spec, part)
    agg = pa.numeric_block(stored, spec, part)
    assert agg.dtype == dtype, (spec.name, part)
    assert agg.shape == stored.shape
    n = int(agg.shape[0])
    nat = dtype == np.int64
    # The pyramid, fed in blocks cut at random rows, equals the oracle level by level.
    builder = PyramidBuilder(n, np.dtype(str(dtype)), emit_from=1)
    cuts = sorted(set(rng.integers(1, n, size=3).tolist())) if n > 1 else []
    for a, b in zip([0, *cuts], [*cuts, n], strict=True):
        builder.feed(pa.numeric_block(stored[a:b], spec, part))
    builder.finish()
    levels = builder.take_deltas()
    for level in levels:
        want = orc.reduceat_level(agg, level.level, nat=nat)
        assert orc.compare_records(all_records(level), want) == [], (spec.name, part, level.level)
    # Statistics, sortedness and a histogram of the same values agree with the pyramid.
    moments = st.Moments()
    moments.update(agg)
    cs = moments.result(rows=n, exact=True)
    check = st.MonotonicCheck()
    check.update(agg, 0)
    top = all_records(levels[-1])
    assert int(top.nbad.sum()) == cs.n_nan + cs.n_posinf + cs.n_neginf == check.n_nan
    assert cs.n_finite == int((~is_bad(agg)).sum())
    if cs.n_finite:
        assert cs.min is not None
        assert cs.max is not None
        if dtype.kind in "iu":
            ihist = st.IntHistogram(int(cs.min), int(cs.max))
            ihist.update(agg)
            hist = pt.HistSnapshot(
                ihist.counts, ihist.lo, ihist.hi, True, ihist.width, cs.n_finite, cs.n_nan, 0,
                ihist.below, ihist.above, exact=True,
            )  # fmt: skip
        else:
            fhist = st.FixedHistogram(float(cs.min), float(cs.max))
            fhist.update(agg)
            hist = pt.HistSnapshot(
                fhist.counts, fhist.lo, fhist.hi, False, 1, cs.n_finite, cs.n_nan,
                cs.n_posinf + cs.n_neginf, fhist.below, fhist.above, exact=True,
            )  # fmt: skip
        assert int(hist.counts.sum()) == cs.n_finite
        flowed.hists.append(hist)
    # Coordinates: time and duration axes from the first finite value; finite exactly where
    # the aggregation values are.
    finite = np.flatnonzero(~is_bad(agg))
    origin = agg[finite[0]].item() if finite.size else None
    axis = pa.axis_for(spec, part, origin=origin)
    coords = pa.to_coords(agg, axis)
    assert np.array_equal(np.isfinite(coords), ~is_bad(agg)), (spec.name, part)
    if axis.kind in ("time", "duration") and finite.size:
        assert coords[finite[0]] == 0.0
    compared = check_readouts(agg, stored, levels[0], axis, spec)
    if runs is not None and runs.fill is not None:
        check_fill(runs.fill, spec, part, dtype)
    ref = pt.ColumnRef(
        info.path, member=spec.member_path, axis=0, index=(0,) * len(info.shape), part=part
    )
    flowed.infos.append(
        pt.SeriesInfo(
            ref=ref,
            column=spec,
            axis=axis,
            n=info.shape[0],
            dtype=str(dtype),
            fill=runs,
            decode_bytes=0,
            ui_from=1,
            cache_path=None,
            cache_key=None,
            cache_final=None,
            file_levels=(),
            reason=None,
        )
    )
    flowed.levels.append(levels)
    flowed.stats.append(cs)
    flowed.checks.append(check)
    return compared


def pack(flowed: Flowed) -> list[object]:
    """The payloads of one dataset's columns: an opened plot (each X-capable column as the X
    once), a scan result, a partial inside an update."""
    xs = [i for i, info in enumerate(flowed.infos) if pa.x_capable(info.column)]
    x = xs[0] if xs else None
    ys = tuple(info for i, info in enumerate(flowed.infos) if i != x) or (flowed.infos[0],)
    order = [i for i in range(len(flowed.infos)) if i != x] or [0]
    if x is not None:
        order.append(x)
    opened = pt.PlotOpened(
        view=VIEW,
        gen=1,
        file_id=1,
        ys=ys,
        x=None if x is None else flowed.infos[x],
        n=flowed.infos[0].n,
        flow="io_scan",
        levels=tuple(flowed.levels[i] for i in order),
        stats=tuple(flowed.stats[i] for i in order),
        monotonic=None if x is None else flowed.checks[x].sorted,
        first_break_row=None if x is None else flowed.checks[x].first_break_row,
        scales=(),
        pending=(),
        warnings=(),
        cache_dir=None,
        cache_cap=0,
        cache_min_free=0,
        nbytes=1,
    )
    refs = tuple(info.ref for info in flowed.infos)
    rows = int(flowed.stats[0].rows)
    result = pt.ScanResult(
        view=VIEW,
        gen=1,
        path=flowed.path,
        scan_id=1,
        deltas=tuple(flowed.levels),
        stats=tuple(flowed.stats),
        monotonic=flowed.checks[0].sorted,
        first_break_row=flowed.checks[0].first_break_row,
        hist=flowed.hists[0] if flowed.hists else None,
        density=None,
        cache_path=None,
        rows_done=rows,
        elapsed_ms=1.0,
    )
    partial = pt.ScanPartial(
        view=VIEW,
        gen=1,
        path=flowed.path,
        scan_id=1,
        rows_done=rows,
        rows_total=flowed.infos[0].n,
        pass_no=1,
        passes=2 if flowed.hists else 1,
        deltas=tuple(flowed.levels),
        stats=tuple(flowed.stats),
        monotonic=flowed.checks[-1].sorted,
        first_break_row=flowed.checks[-1].first_break_row,
        hist=flowed.hists[-1] if flowed.hists else None,
        density=None,
        pid=1,
    )
    update = pt.PlotUpdate(VIEW, 1, None, partial, None, None, "scanning")
    spec = pt.ScanSpec(
        view=VIEW,
        gen=1,
        scan_id=1,
        path=flowed.path,
        refs=refs,
        roles=tuple("y" for _ in refs),
        n=flowed.infos[0].n,
        pyramid=True,
        emit_from=1,
        ui_from=1,
        file_levels=(),
        cache_dir=None,
        cache_cap=0,
        cache_min_free=0,
        cache_final=None,
        cache_key=None,
        min_cache_s=0.0,
        hist=None,
        density=None,
        known_stats=tuple(flowed.stats),
        partial_ms=pt.SCAN_PARTIAL_MS,
        hist_ms=pt.HIST_SNAPSHOT_MS,
        density_ms=pt.DENSITY_SNAPSHOT_MS,
    )
    grid = PixelGrid(58.0, 1141.0, 1, False)
    view = pt.ViewRequest(
        VIEW, 1, 1, 1, refs, None, 0.0, float(rows), 0, rows, grid, (1,) * len(refs),
        (None,) * len(refs),
    )  # fmt: skip
    return [*refs, *flowed.infos, opened, result, update, spec, view, *flowed.hists]


@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


# ------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("filename", UX2_FILES)
def test_every_plottable_column_flows_from_reads_to_payloads(
    filename: str, fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    """Each plottable column of the file (each part of a complex column) through
    ``numeric_block``, the pyramid, the statistics, coordinates, readouts and fill values,
    into payloads that are plain and pickle exactly; the datasets that flow are the golden
    table's plottable, non-empty ones."""
    path = fixtures.path(FIXTURE_OF[filename], filename)
    rng = np.random.default_rng(len(filename))
    flowed_paths: list[str] = []
    shaped: set[str] = set()
    readouts = 0
    with open_file(path, budget) as handle:
        for dataset in dataset_paths(path):
            info, specs = specs_of(handle, slicer, dataset)
            if info.is_empty or not info.shape or 0 in info.shape:
                continue
            shaped.add(dataset)
            plottable = [s for s in specs if pa.plottable(s) is None]
            if not plottable:
                continue
            flowed_paths.append(dataset)
            runs = slicer.fill_runs(handle, info.path, axis=0, index=(0,) * len(info.shape))
            if runs is not None:
                assert runs.n == info.shape[0]
            flowed = Flowed(info.path)
            big_chunks = runs is not None and runs.chunk_bytes > READ_CHUNK_MAX
            values = None if big_chunks else read_start(handle, slicer, info, specs, ROWS)
            full = set(np.linspace(0, len(plottable) - 1, FULL_COLUMNS).round().astype(int))
            for i, spec in enumerate(plottable):
                for part in COMPLEX_PARTS if spec.kind == "complex" else (Selector.VALUE,):
                    if values is not None and i in full:
                        stored = leaf(values, spec)
                        readouts += flow_column(flowed, stored, spec, part, info, runs, rng)
                        continue
                    # Chunks too large to read here, or a column beyond FULL_COLUMNS.
                    dtype = pa.agg_dtype_for(spec, part)
                    if values is not None:
                        assert pa.numeric_block(leaf(values, spec), spec, part).dtype == dtype
                    if runs is not None and runs.fill is not None:
                        check_fill(runs.fill, spec, part, dtype)
            for value in pack(flowed) if flowed.infos else ():
                assert_plain(value, max_items=None)
                same(value, roundtrip(value), f"{filename}:{dataset}:{type(value).__name__}")
    # The datasets that flowed are the golden table's plottable ones that have values.
    golden = GOLDEN[filename]
    want = [
        dataset
        for dataset in dataset_paths(path)
        if dataset in shaped
        and any(run.split("*")[0] in ("xy", "y") for run in golden[golden_key(dataset)].split(","))
    ]
    assert flowed_paths == want
    assert len(flowed_paths) == FLOWING[filename]
    assert readouts > 0


def test_the_flowing_datasets_are_the_157_plottable_ones() -> None:
    """The per-file counts above add up to the 157 plottable datasets of
    ``test_plot_axes.test_dataset_states_of_the_ci_fixtures``."""
    assert set(FLOWING) == set(UX2_FILES)
    assert sum(FLOWING.values()) == 157 + ZOO_LONGDOUBLE


def test_a_series_label_as_the_axis_title_names_the_part_once(
    fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    """The controller titles an axis with its series' label (``axis_for(name=label)``): a
    complex part's suffix, already in the label, is not added twice; time axes add " (UTC)"."""
    path = fixtures.path("zoo", "zoo.h5")
    with open_file(path, budget) as handle:
        (z,) = specs_of(handle, slicer, "/dtypes/complex128")[1]
        (t,) = specs_of(handle, slicer, "/dtypes/datetime64_opaque")[1]
    for part in Selector:
        label = pt.ColumnRef("/dtypes/complex128", part=part).label([z])
        assert label == "complex128" + pa.part_suffix(part)
        assert pa.axis_for(z, part, name=label).title == label
        assert pa.axis_for(z, part).title == pa.axis_for(z, part, name=None).title
    plain = pt.ColumnRef("/dtypes/complex128").label()
    assert pa.axis_for(z, Selector.VALUE, name=plain).title == plain + " · |z|"
    label = pt.ColumnRef("/dtypes/datetime64_opaque").label([t])
    assert pa.axis_for(t, Selector.VALUE, name=label).title == label + " (UTC)"


def test_sortedness_literals_agree() -> None:
    """``MonotonicCheck.sorted`` returns ``stats.Sortedness``, which the payloads accept."""
    assert get_args(st.Sortedness.__value__) == get_args(pt.Sortedness.__value__)


def test_a_raw_fill_is_not_an_aggregation_value(
    fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    """Why the scan converts a ``FillRuns.fill`` with ``numeric_block`` before
    ``feed_constant``: the core reads a raw complex fill as its magnitude whatever the plotted
    part, and has no aggregation dtype for HDF5 TIME (``V8``)."""
    path = fixtures.path("zoo", "zoo.h5")
    with open_file(path, budget) as handle:
        (z,) = specs_of(handle, slicer, "/dtypes/complex128")[1]
    raw = np.complex128(3 + 4j)
    edges = np.array([0, 10], dtype=np.int64)
    phase = pa.numeric_block(np.array([raw]), z, Selector.PHASE)
    assert float(const_records(edges, raw, phase.dtype).vmin[0]) == 5.0  # |z|, not arg z
    assert float(const_records(edges, phase[0], phase.dtype).vmin[0]) == float(np.angle(raw))
    t = np.dtype([("t", "V8")])["t"]
    with pytest.raises(ValueError, match="aggregation"):
        PyramidBuilder(10, t)

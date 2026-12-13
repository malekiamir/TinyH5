"""Wave-1 cross tests: ``decimate``, ``stats`` and ``Slicer.fill_runs`` together on real data
(M4 contract 13 L-3, section 9).

A small scan driver walks a 1-D series the way a plot scan does (3.5):
``Slicer.fill_runs`` names the written runs, which are read through the Slicer in windows of at
most one chunk, each cut once more at a random row; the rows between the runs are fed as
constant fill runs of ``FillRuns.fill`` (the column's own dtype), cut at random rows and split so
that no step emits more than ``FILL_STEP_RECORDS`` records (``PyramidBuilder.records_emitted``).
The same segments feed a ``PyramidBuilder`` (deltas appended to ``LevelBuffer``s at random
moments), ``Moments`` and ``MonotonicCheck``; a second pass over the range found by the first
feeds the histograms, as a histogram scan does.

The results must equal references computed without those modules: the closed form of
``/series_1e9`` (its manifest's written chunks and formula), values read directly (``/sparse``
columns, big_table ``/table`` fields, tmp files with NaT, uint64 and float32 fills) and the
oracles of ``tests/core/oracles.py``; and the modules must agree with each other: the pyramid's
non-finite count equals the statistics' NaN and infinity counts, its extremes equal theirs, the
histogram counts every finite value once, and the Slicer reads no fill block.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles as orc
from tinyh5.core import decimate as d
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import FileHandle, open_file
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer
from tinyh5.core.util import MiB

type Array = NDArray[Any]

#: Records one fill step may emit: ``plot_scan.SCAN_FILL_STEP_RECORDS`` (3.5), written out here
#: because ``plot_scan`` is wave 2-0's.
FILL_STEP_RECORDS: Final = 1 << 17
#: Rows per read window of non-chunked data (``plot_scan`` cuts 8 MiB windows; smaller here).
WINDOW_ROWS: Final = 65_536

# ``/series_1e9`` (M4_WAVE_1-0 section 1; manifest ``formula``), restated independently of
# ``scripts/fixturegen/huge.py``: the saw, then 1e6 where i % 1,000,003 == 7 and -1e6 where
# i % 999,983 == 11.
SAW_PERIOD: Final = 65_536
SAW_OFFSET: Final = 32_768
SPIKES: Final = ((1_000_003, 7, 1e6), (999_983, 11, -1e6))


def series_values(r0: int, r1: int) -> NDArray[np.float64]:
    rows = np.arange(r0, r1, dtype=np.int64)
    values = (rows % SAW_PERIOD).astype(np.float64) - float(SAW_OFFSET)
    for modulus, remainder, value in SPIKES:
        values[rows % modulus == remainder] = value
    return values


# ------------------------------------------------------------------------------ the driver
@dataclass(frozen=True, slots=True)
class Segment:
    row0: int
    count: int
    values: Array | None  # None: ``count`` rows of the fill value


def fill_step_rows(emit_from: int, step_records: int = FILL_STEP_RECORDS) -> int:
    """The most rows one fill step may cover: ``records_emitted`` stays within
    ``step_records`` (binary search over the bound)."""
    lo, hi = 1, step_records * d.level_bucket(emit_from)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if d.PyramidBuilder.records_emitted(mid, emit_from) <= step_records:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _cuts(rng: np.random.Generator, r0: int, r1: int, most: int) -> list[int]:
    """``r0``, a few random rows inside, ``r1``, and enough more that no piece exceeds ``most``."""
    inner = sorted(
        {int(v) for v in rng.integers(r0 + 1, r1, int(rng.integers(0, 4)))}
        if r1 - r0 > 1
        else set()
    )
    points = [r0, *inner, r1]
    out = [r0]
    for a, b in itertools.pairwise(points):
        p = a
        while b - p > most:
            p += most
            out.append(p)
        out.append(b)
    return out


def _read(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    *,
    axis: int,
    index: tuple[int, ...],
    field: str | None,
    r0: int,
    r1: int,
) -> Array:
    selection = tuple(slice(r0, r1) if dim == axis else index[dim] for dim in range(len(index)))
    fields = (field,) if field is not None else None
    with slicer.read(handle, ReadRequest(path, selection, fields=fields)) as result:
        assert result.fill_blocks == 0, (path, r0, r1)  # FillRuns and the reads agree
        values = result.array[field] if field is not None else result.array
        return np.ascontiguousarray(values).copy()


def segments(  # noqa: PLR0917  (the read coordinates of one series)
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    runs: FillRuns,
    axis: int,
    index: tuple[int, ...],
    *,
    field: str | None = None,
    emit_from: int,
    rng: np.random.Generator,
    step_records: int = FILL_STEP_RECORDS,
) -> Iterator[Segment]:
    """The series' rows in order: fill runs between the written runs (no step emitting more
    than ``step_records`` records), written runs read in windows of at most one chunk
    (``WINDOW_ROWS`` for non-chunked data), all cut at random."""
    n = runs.n
    window = runs.chunk_rows if runs.layout == "chunked" else WINDOW_ROWS
    step = fill_step_rows(emit_from, step_records)
    pos = 0
    for r0, r1 in [*runs.written.tolist(), [n, n]]:
        if pos < r0:
            cuts = _cuts(rng, pos, r0, step)
            for a, b in itertools.pairwise(cuts):
                yield Segment(a, b - a, None)
        a = r0
        while a < r1:
            b = min((a // window + 1) * window, r1)
            values = _read(slicer, handle, path, axis=axis, index=index, field=field, r0=a, r1=b)
            cut = int(rng.integers(0, b - a + 1))
            for s, t in ((0, cut), (cut, b - a)):
                if t > s:
                    yield Segment(a + s, t - s, values[s:t])
            a = b
        pos = max(pos, r1)


@dataclass(slots=True)
class FirstPass:
    levels: dict[int, d.PyramidLevel]
    moments: st.Moments
    mono: st.MonotonicCheck
    data_rows: int
    fill_rows: int
    fill_steps: int


def first_pass(
    segs: Iterator[Segment],
    runs: FillRuns,
    dtype: np.dtype[Any],
    *,
    emit_from: int,
    top: int | None = None,
    rng: np.random.Generator,
    step_records: int = FILL_STEP_RECORDS,
) -> FirstPass:
    """Pass 1: the pyramid (deltas into ``LevelBuffer``s), moments and the sortedness. Every
    fill step emits at most ``records_emitted`` (<= ``step_records``) records."""
    n = runs.n
    builder = d.PyramidBuilder(n, dtype, emit_from=emit_from, top=top)
    buffers = {lv: d.LevelBuffer(lv, n, dtype) for lv in builder.levels}
    moments, mono = st.Moments(), st.MonotonicCheck()
    data_rows = fill_rows = fill_steps = 0

    def drain() -> int:
        emitted = 0
        for delta in builder.take_deltas():
            buffers[delta.level].append(delta)
            emitted += delta.count
        return emitted

    for seg in segs:
        assert seg.row0 == builder.rows_done
        if seg.values is None:
            bound = d.PyramidBuilder.records_emitted(seg.count, emit_from)
            assert bound <= step_records
            drain()
            builder.feed_constant(seg.count, runs.fill)
            assert drain() <= bound
            moments.update_constant(seg.count, runs.fill)
            mono.update_constant(seg.count, runs.fill, seg.row0)
            fill_rows += seg.count
            fill_steps += 1
        else:
            builder.feed(d.to_real(seg.values))
            moments.update(seg.values)
            mono.update(seg.values, seg.row0)
            data_rows += seg.count
            if rng.random() < 0.3:
                drain()
    builder.finish()
    drain()
    assert builder.rows_done == n
    levels = {}
    for lv, buf in buffers.items():
        assert buf.filled == d.level_count(n, lv)
        levels[lv] = buf.view()
    return FirstPass(levels, moments, mono, data_rows, fill_rows, fill_steps)


def all_records(level: d.PyramidLevel) -> d.BucketRecords:
    return level.records(level.j0, level.j0 + level.count)


def check_agreement(p: FirstPass, cs: st.ColumnStats) -> None:
    """The pyramid and the statistics describe the same rows: the top level's non-finite count
    is the statistics' NaN and infinity count, its extremes are the finite min and max, and the
    sortedness check skipped exactly those rows (its ``n_nan`` counts NaN, ±Inf and NaT, where
    ``Moments`` keeps the infinities apart)."""
    top = all_records(p.levels[max(p.levels)])
    assert int(top.nbad.sum()) == cs.n_nan + cs.n_posinf + cs.n_neginf
    assert cs.rows == cs.scanned_rows == p.data_rows + p.fill_rows
    assert cs.n_finite + cs.n_nan + cs.n_posinf + cs.n_neginf == cs.rows
    assert p.mono.n_nan == cs.n_nan + cs.n_posinf + cs.n_neginf
    good = top.imin >= 0
    if cs.n_finite == 0:
        assert not good.any()
        return
    assert top.vmin[good].min() == cs.min
    assert top.vmax[good].max() == cs.max


def check_moments(cs: st.ColumnStats, want: tuple[float, float] | None) -> None:
    assert want is not None
    mean, std = want
    assert cs.mean is not None
    assert cs.std is not None
    scale = max(abs(mean), std)
    assert abs(cs.mean - mean) <= 1e-12 * scale, (cs.mean, mean)
    assert abs(cs.std - std) <= 1e-12 * std, (cs.std, std)


def check_sortedness(mono: st.MonotonicCheck, want: orc.Sortedness) -> None:
    assert mono.sorted == want.sorted
    assert mono.non_decreasing == want.non_decreasing
    assert mono.non_increasing == want.non_increasing
    assert mono.first_break_row == want.first_break_row
    assert mono.n_nan == want.n_nonfinite


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


# ------------------------------------------------------------------------------ /series_1e9
def _nan_record(a: int, b: int, fill: np.float64) -> orc.BruteRecords:
    nan = np.full(1, fill, dtype=np.float64)
    one = np.array([-1], dtype=np.int64)
    return orc.BruteRecords(
        np.array([a], dtype=np.int64),
        np.array([b], dtype=np.int64),
        nan.copy(),
        nan.copy(),
        nan.copy(),
        nan.copy(),
        one,
        one.copy(),
        np.array([b - a], dtype=np.int64),
    )


def _concat(parts: list[orc.BruteRecords]) -> orc.BruteRecords:
    return orc.BruteRecords(
        *(np.concatenate([getattr(p, name) for p in parts]) for name in orc.M4_FIELDS)
    )


def _merge(rec: orc.BruteRecords, lo: int, hi: int) -> orc.BruteRecords:
    """One record over the rows ``[lo, hi)``, which whole records of ``rec`` cover, merged by a
    Python loop (independent of ``decimate.merge_groups``): extremes by value with ties to the
    smaller row, ``first`` of the first record, ``last`` of the last, ``nbad`` summed."""
    k0, k1 = (int(v) for v in np.searchsorted(rec.start, [lo, hi]))
    assert (int(rec.start[k0]), int(rec.stop[k1 - 1])) == (lo, hi)
    good = [k for k in range(k0, k1) if rec.imin[k] >= 0]
    if good:
        kmin = min(good, key=lambda k: (rec.vmin[k], k))
        kmax = min(good, key=lambda k: (-rec.vmax[k], k))
        vmin, imin, vmax, imax = rec.vmin[kmin], rec.imin[kmin], rec.vmax[kmax], rec.imax[kmax]
    else:
        vmin, imin, vmax, imax = rec.vmin[k0], -1, rec.vmax[k0], -1
    return orc.BruteRecords(
        np.array([lo], dtype=np.int64),
        np.array([hi], dtype=np.int64),
        np.array([vmin], dtype=rec.vmin.dtype),
        np.array([vmax], dtype=rec.vmax.dtype),
        rec.first[k0 : k0 + 1].copy(),
        rec.last[k1 - 1 : k1].copy(),
        np.array([imin], dtype=np.int64),
        np.array([imax], dtype=np.int64),
        np.array([int(rec.nbad[k0:k1].sum())], dtype=np.int64),
    )


def _coarser(rec: orc.BruteRecords, n: int, level: int) -> orc.BruteRecords:
    """Level ``level`` from the records of a finer level."""
    b = d.level_bucket(level)
    return _concat(
        [_merge(rec, j * b, min((j + 1) * b, n)) for j in range(d.level_count(n, level))]
    )


def _num(value: object) -> float:
    """A finite statistic or fill scalar as a Python float."""
    assert isinstance(value, (int, float, np.generic)), value
    out = float(np.asarray(value).item())
    assert math.isfinite(out) or math.isnan(out)
    return out


def test_the_closed_form_matches_the_file(fixtures: FixtureStore) -> None:
    """The local closed form equals ``/series_1e9`` on two written chunks (both spikes of chunk
    0 included), and an unwritten row holds the fill."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    record = fixtures.info("huge_sparse")["series_1e9"]
    c = record["chunks"][0]
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        ds = f["/series_1e9"]
        assert np.array_equal(ds[0:c], series_values(0, c))
        last = record["written_chunks"][-1]
        assert np.array_equal(ds[last * c : 10**9], series_values(last * c, 10**9))
        assert math.isnan(float(ds[4 * c]))
    v = series_values(0, 16)
    assert (v[7], v[11], v[8]) == (1e6, -1e6, 8.0 - SAW_OFFSET)


@pytest.mark.parametrize("seed", [1, 2])
def test_series_1e9_through_fill_runs_equals_its_closed_form(
    fixtures: FixtureStore, slicer: Slicer, seed: int
) -> None:
    """Levels 3 and 4 of ``/series_1e9`` built through its fill runs equal brute force over the
    written chunks (closed form) and the fill elsewhere; serving the full range on 1,200 and
    2,560 device columns equals brute force over the snapped rows; moments, sortedness and the
    72,000-bin histogram equal exact references, and all of them agree with each other."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    record = fixtures.info("huge_sparse")["series_1e9"]
    n, c = record["shape"][0], record["chunks"][0]
    written = list(record["written_chunks"])
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        fill_bits = np.float64(f["/series_1e9"][4 * c])  # an unwritten row: the fill, bit for bit
    rng = np.random.default_rng(20261111 + seed)
    f8 = np.dtype(np.float64)
    with open_file(path, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
        assert runs is not None
        assert runs.listed
        assert runs.written_chunks(0, n) == len(written)
        segs = segments(slicer, handle, "/series_1e9", runs, 0, (0,), emit_from=3, rng=rng)
        p = first_pass(segs, runs, f8, emit_from=3, rng=rng)
        cs = p.moments.result(rows=n, exact=True)
        hist = st.FixedHistogram(_num(cs.min), _num(cs.max))
        for seg in segments(slicer, handle, "/series_1e9", runs, 0, (0,), emit_from=3, rng=rng):
            if seg.values is None:
                hist.update_constant(seg.count, _num(runs.fill))
            else:
                hist.update(seg.values)
    assert sorted(p.levels) == [3, 4] == list(range(3, d.top_level(n) + 1))
    assert (
        p.data_rows == runs.written_rows(0, n) == sum(min((k + 1) * c, n) - k * c for k in written)
    )
    assert p.fill_rows == n - p.data_rows

    # Level 3: half-chunk buckets; the 32 that hold data by brute force, the rest are fill.
    b3 = d.level_bucket(3)
    parts = []
    for j in range(d.level_count(n, 3)):
        a, b = j * b3, min((j + 1) * b3, n)
        if a // c in written:
            parts.append(orc.brute_m4(series_values(a, b), a, [a, b]))
        else:
            parts.append(_nan_record(a, b, fill_bits))
    want3 = _concat(parts)
    assert orc.compare_records(all_records(p.levels[3]), want3) == []
    want4 = _coarser(want3, n, 4)
    assert orc.compare_records(all_records(p.levels[4]), want4) == []

    # Serving the full range: every bucket is wider than level 3, so it is served from it.
    for columns in (1200, 2560):
        grid = d.PixelGrid(0.0, float(columns))
        edges = d.pixel_edges(0.0, float(n), grid, n)
        served = d.serve(list(p.levels.values()), edges, max_records=d.SERVE_MAX_RECORDS)
        assert served.unresolved is None
        assert served.levels == (3,)
        snapped = d.snap_edges(edges, b3, n)
        assert served.records.start.tolist() == snapped[:-1].tolist()
        assert served.records.stop.tolist() == snapped[1:].tolist()
        rows = [(int(s), int(t)) for s, t in itertools.pairwise(snapped)]
        want = _concat([_merge(want3, s, t) for s, t in rows])
        assert orc.compare_records(served.records, want) == []

    # Statistics against the exact closed form (integers: exact sums in Python ints).
    total = squares = 0
    for k in written:
        v = series_values(k * c, min((k + 1) * c, n)).astype(np.int64)
        total += int(v.sum())
        squares += int((v * v).sum())
    count = p.data_rows
    mean = Fraction(total, count)
    var = Fraction(squares, count) - mean * mean
    assert (cs.n_finite, cs.n_nan, cs.n_posinf, cs.n_neginf) == (count, n - count, 0, 0)
    assert (cs.min, cs.max) == (-1e6, 1e6)
    assert cs.exact
    check_moments(cs, (float(mean), orc.fraction_sqrt(var)))
    check_agreement(p, cs)
    # Row 7 holds 1e6 and row 8 the saw again: the first inversion.
    assert p.mono.sorted == "no"
    assert p.mono.first_break_row == 8
    assert orc.brute_sortedness(series_values(0, c)).first_break_row == 8

    # The histogram counts every finite value once; per chunk np.histogram sums to it. Every
    # display equals np.histogram over the edges it returns; against np.histogram(bins=n) only
    # n = 120 differs: NumPy's edge 60 is 1.16e-10 (its linspace rounding), the display's 0.0,
    # so the column's zeros fall one bin lower in NumPy (W1-B's ulp gap, M4_WAVE_1 D-3).
    # The column holds about 65,538 distinct values: the references bin them with their counts.
    values_parts: list[NDArray[np.float64]] = []
    count_parts: list[NDArray[np.int64]] = []
    for k in written:
        u, w = np.unique(series_values(k * c, min((k + 1) * c, n)), return_counts=True)
        values_parts.append(u)
        count_parts.append(w.astype(np.int64))
    distinct, where = np.unique(np.concatenate(values_parts), return_inverse=True)
    weights = np.bincount(where, weights=np.concatenate(count_parts)).astype(np.int64)

    def reference(**kwargs: Any) -> NDArray[np.int64]:
        counts = np.histogram(distinct, weights=weights.astype(np.float64), **kwargs)[0]
        return np.asarray(counts, dtype=np.int64)  # sums of ints below 2**53: exact

    assert np.array_equal(hist.counts, reference(bins=st.FINE_BINS, range=(-1e6, 1e6)))
    assert (hist.nan, hist.below, hist.above) == (n - count, 0, 0)
    assert int(hist.counts.sum()) == cs.n_finite
    for nbins in st.BIN_CHOICES:
        bin_edges, shown = hist.display(nbins)
        assert np.array_equal(shown, reference(bins=bin_edges)), nbins
        moved = shown - reference(bins=nbins, range=(-1e6, 1e6))
        if nbins == 120:
            zeros = int(weights[np.flatnonzero(distinct == 0.0)[0]])
            assert zeros == 123
            assert np.flatnonzero(moved).tolist() == [59, 60]
            assert (int(moved[59]), int(moved[60])) == (-zeros, zeros)
        else:
            assert not moved.any(), nbins


# ------------------------------------------------------------------------------ /sparse
@pytest.mark.parametrize("column", [0, 65_686])
def test_sparse_columns_through_fill_runs_equal_brute_force(
    fixtures: FixtureStore, slicer: Slicer, column: int
) -> None:
    """Every level of a ``/sparse`` column (fill -1.0 between two or one written chunks) built
    through its fill runs equals the ``fmin.reduceat`` oracle of the column read whole; the
    moments, sortedness and histogram equal their references."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        col = f["/sparse"][:, column]
    n = col.shape[0]
    rng = np.random.default_rng(column)
    with open_file(path, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/sparse", axis=0, index=(0, column))
        assert runs is not None
        assert runs.listed
        assert _num(runs.fill) == -1.0
        segs = segments(slicer, handle, "/sparse", runs, 0, (0, column), emit_from=1, rng=rng)
        p = first_pass(segs, runs, col.dtype, emit_from=1, rng=rng)
        cs = p.moments.result(rows=n, exact=True)
        hist = st.FixedHistogram(_num(cs.min), _num(cs.max))
        for seg in segments(slicer, handle, "/sparse", runs, 0, (0, column), emit_from=1, rng=rng):
            if seg.values is None:
                hist.update_constant(seg.count, _num(runs.fill))
            else:
                hist.update(seg.values)
    assert p.data_rows == runs.written_rows(0, n) == int(np.count_nonzero(col != -1.0))
    assert p.fill_steps >= 1
    for lv, level in p.levels.items():
        assert orc.compare_records(all_records(level), orc.reduceat_level(col, lv)) == [], lv
    assert (cs.min, cs.max) == (float(col.min()), float(col.max()))
    assert cs.n_finite == n
    check_moments(cs, orc.exact_mean_std(col))
    check_agreement(p, cs)
    check_sortedness(p.mono, orc.brute_sortedness(col))
    ref = orc.brute_histogram(col, float(col.min()), float(col.max()), st.FINE_BINS)
    assert np.array_equal(hist.counts, ref.counts)
    assert np.array_equal(hist.edges(), ref.edges)


# ------------------------------------------------------------------------------ constants
@pytest.mark.parametrize(
    ("name", "emit_from", "step_records"),
    [("contig_200g", 4, 500), ("contig_i2_100g", 4, FILL_STEP_RECORDS), ("contig_2d_400g", 3, 64)],
)
def test_unallocated_contiguous_columns_are_constant_everywhere(
    fixtures: FixtureStore, slicer: Slicer, name: str, emit_from: int, step_records: int
) -> None:
    """A constant series (no written run) gives levels of the fill value only, in the column's
    own dtype (int16 stays int16), exact statistics with std 0, a constant sortedness and one
    histogram bin, without any read; fill steps split by ``records_emitted`` (500 records per
    step: 2.68 x 10**10 rows in several steps) each emit at most their bound."""
    path = fixtures.path("huge_contig", "huge_contig.h5")
    rng = np.random.default_rng(len(name))
    with open_file(path, slicer.budget) as handle:
        shape = slicer.info(handle, f"/{name}").shape
        assert shape is not None
        index = (0,) * len(shape)
        runs = slicer.fill_runs(handle, f"/{name}", axis=0, index=index)
        assert runs is not None
        assert runs.constant
        fill = runs.fill
        assert isinstance(fill, np.generic)
        dtype = fill.dtype
        segs = segments(
            slicer,
            handle,
            f"/{name}",
            runs,
            0,
            index,
            emit_from=emit_from,
            rng=rng,
            step_records=step_records,
        )
        p = first_pass(segs, runs, dtype, emit_from=emit_from, rng=rng, step_records=step_records)
    n = runs.n
    value = fill.item()
    assert p.data_rows == 0
    assert p.fill_rows == n
    step = fill_step_rows(emit_from, step_records)
    assert p.fill_steps >= -(-n // step)
    for lv, level in p.levels.items():
        rec = all_records(level)
        assert rec.vmin.dtype == d.agg_dtype(dtype)
        assert rec.start.tolist() == orc.level_edges(n, lv)[:-1].tolist()
        assert rec.stop.tolist() == orc.level_edges(n, lv)[1:].tolist()
        for field in ("vmin", "vmax", "first", "last"):
            assert bool((getattr(rec, field) == value).all()), (lv, field)
        assert np.array_equal(rec.imin, rec.start)
        assert np.array_equal(rec.imax, rec.start)
        assert not rec.nbad.any()
    cs = p.moments.result(rows=n, exact=True)
    assert (cs.min, cs.max, cs.mean, cs.std) == (value, value, float(value), 0.0)
    assert cs.n_finite == n
    check_agreement(p, cs)
    assert p.mono.sorted == "constant"
    assert p.mono.first_break_row is None
    if isinstance(value, float):
        hist = st.FixedHistogram(value, value)
        hist.update_constant(n, value)
        ref = np.histogram(np.full(3, value), bins=st.FINE_BINS)[0]
        assert int(hist.counts.sum()) == n
        assert np.flatnonzero(hist.counts).tolist() == np.flatnonzero(ref).tolist()
    else:
        assert isinstance(value, int)
        ihist = st.IntHistogram(value, value)
        ihist.update_constant(n, value)
        edges, counts = ihist.display(100)
        assert counts.tolist() == [n]
        assert edges.tolist() == [value - 0.5, value + 0.5]


# ------------------------------------------------------------------------------ big_table
@pytest.mark.parametrize("field", ["id", "value", "ts"])
def test_big_table_fields_through_fill_runs_equal_the_oracles(
    fixtures: FixtureStore, slicer: Slicer, field: str
) -> None:
    """A fully written compound (one unlisted run) read field by field in chunk windows cut at
    random rows: levels, moments, sortedness and histograms (integer bins for the int64 ``id``
    and ``ts``, w0 > 1 for ``ts``) equal the oracles of the field read whole."""
    path = fixtures.path("big_table", "big_table.h5")
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        values = f["/table"].fields(field)[:]
    n = values.shape[0]
    nat = values.dtype.kind == "i"
    rng = np.random.default_rng(len(field))
    with open_file(path, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/table", axis=0, index=(0,))
        assert runs is not None
        assert not runs.listed
        assert runs.written.tolist() == [[0, n]]
        segs = segments(slicer, handle, "/table", runs, 0, (0,), field=field, emit_from=1, rng=rng)
        p = first_pass(segs, runs, values.dtype, emit_from=1, rng=rng)
    assert p.fill_rows == 0
    for lv, level in p.levels.items():
        assert (
            orc.compare_records(all_records(level), orc.reduceat_level(values, lv, nat=nat)) == []
        )
    cs = p.moments.result(rows=n, exact=True)
    assert (cs.min, cs.max) == (values.min().item(), values.max().item())
    check_moments(cs, orc.exact_mean_std(values, nat=nat))
    check_agreement(p, cs)
    check_sortedness(p.mono, orc.brute_sortedness(values, nat=nat))
    if nat:
        lo, hi = int(values.min()), int(values.max())
        ihist = st.IntHistogram(lo, hi)
        for part in np.array_split(values, 5):
            ihist.update(part)
        for nbins in (100, 2400):
            ref = orc.int_histogram(values, lo, hi, nbins, nat=True)
            edges, counts = ihist.display(nbins)
            assert np.array_equal(counts, ref.counts), nbins
            assert np.array_equal(edges, orc.int_display_edges(ref)), nbins
        assert int(ihist.counts.sum()) == cs.n_finite
    else:
        hist = st.FixedHistogram(_num(cs.min), _num(cs.max))
        for part in np.array_split(values, 5):
            hist.update(part)
        ref_h = orc.brute_histogram(values, _num(cs.min), _num(cs.max), st.FINE_BINS)
        assert np.array_equal(hist.counts, ref_h.counts)


# ------------------------------------------------------------------------------ tmp kinds
TMP_ROWS: Final = 20_000
TMP_CHUNK: Final = 256
NAT_I8: Final = int(np.iinfo(np.int64).min)


def _tmp_values(kind: str, rng: np.random.Generator) -> tuple[Array, object, np.dtype[Any]]:
    """Values, fill value and the HDF5 storage dtype of one tmp series."""
    n = TMP_ROWS
    if kind == "time":
        v = rng.integers(1_500_000_000, 1_600_000_000, n).astype(np.int64) * 10**9
        stamps = v.view("M8[ns]").copy()
        stamps[rng.random(n) < 0.05] = np.datetime64("NaT", "ns")
        opaque = h5py.opaque_dtype(np.dtype("M8[ns]"))
        return stamps, np.array(np.datetime64("NaT", "ns"), dtype=opaque), opaque
    if kind == "u8":
        u = rng.integers(2**63 + 5, 2**64 - 1, n, dtype=np.uint64, endpoint=True)
        return u, np.uint64(2**64 - 1), np.dtype(np.uint64)
    if kind == "f4":
        f4 = rng.standard_normal(n).astype(np.float32)
        f4[rng.random(n) < 0.02] = np.nan
        f4[rng.random(n) < 0.005] = np.inf
        return f4, np.float32(9.97e36), np.dtype(np.float32)
    if kind == "i8nat":
        i8 = rng.integers(-(2**62), 2**62, n).astype(np.int64)
        i8[rng.random(n) < 0.03] = NAT_I8
        return i8, np.int64(NAT_I8), np.dtype(np.int64)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["time", "u8", "f4", "i8nat"])
def test_tmp_series_with_fills_of_every_kind(tmp_path: Path, slicer: Slicer, kind: str) -> None:
    """Chunked tmp series with unwritten chunks: NaT fill of a datetime64 column, a uint64 fill
    of 2**64 - 1, a float32 fill of 9.97e36 (netCDF's), an int64 fill of -2**63. The fill
    scalar of ``FillRuns`` (the column's own dtype) feeds the pyramid, the moments, the
    sortedness and the histograms unchanged, and every result equals the oracles of the column
    read whole (HDF5 writing the fill into the unwritten rows)."""
    rng = np.random.default_rng(sum(map(ord, kind)))
    values, fill, storage = _tmp_values(kind, rng)
    chunks = -(-TMP_ROWS // TMP_CHUNK)
    keep = sorted(int(k) for k in rng.choice(chunks, size=chunks // 3, replace=False))
    path = tmp_path / f"{kind}.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "s", shape=(TMP_ROWS,), chunks=(TMP_CHUNK,), dtype=storage, fillvalue=fill
        )
        for k in keep:
            a, b = k * TMP_CHUNK, min((k + 1) * TMP_CHUNK, TMP_ROWS)
            ds[a:b] = values[a:b].astype(storage)
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        whole = f["s"][:]
    nat = kind in ("time", "i8nat")
    with open_file(path, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/s", axis=0, index=(0,))
        assert runs is not None
        assert runs.listed
        assert runs.written_chunks(0, TMP_ROWS) == len(keep)
        dtype = whole.dtype
        segs = segments(slicer, handle, "/s", runs, 0, (0,), emit_from=1, rng=rng)
        p = first_pass(segs, runs, dtype, emit_from=1, rng=rng)
    assert p.data_rows == runs.written_rows(0, TMP_ROWS)
    for lv, level in p.levels.items():
        want = orc.reduceat_level(whole, lv, nat=nat)
        assert orc.compare_records(all_records(level), want) == [], (kind, lv)
    cs = p.moments.result(rows=TMP_ROWS, exact=True)
    ref = orc.agg_values(whole)  # the oracles count int64 times (NaT as NAT)
    counts = orc.brute_counts(ref, nat=nat)
    assert cs.n_finite == counts["n_finite"]
    assert cs.n_nan == counts["n_nan"]
    assert (cs.min, cs.max) == (counts["min"], counts["max"])
    check_moments(cs, orc.exact_mean_std(ref, nat=nat))
    check_agreement(p, cs)
    check_sortedness(p.mono, orc.brute_sortedness(ref, nat=nat))
    if ref.dtype.kind in "iu":
        assert isinstance(cs.min, int)
        assert isinstance(cs.max, int)
        lo, hi = cs.min, cs.max
        ihist = st.IntHistogram(lo, hi)
        ihist.update(whole)
        ref_i = orc.int_histogram(ref, lo, hi, 100, nat=nat)
        assert np.array_equal(ihist.display(100)[1], ref_i.counts)
        assert ihist.nan == cs.n_nan
    else:
        hist = st.FixedHistogram(_num(cs.min), _num(cs.max))
        hist.update(whole)
        ref_h = orc.brute_histogram(
            whole.astype(np.float64), _num(cs.min), _num(cs.max), st.FINE_BINS
        )
        assert np.array_equal(hist.counts, ref_h.counts)
        assert (hist.nan, hist.above) == (ref_h.nan, ref_h.above)

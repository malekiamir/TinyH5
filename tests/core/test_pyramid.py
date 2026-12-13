"""The min/max pyramid and its serving (contract 4.1.1, 8.1.1).

PROMPT 7's "pyramid matches brute force" is :func:`test_pyramid_equals_brute_force`: every
level and record of :class:`~tinyh5.core.decimate.PyramidBuilder` equals brute-force M4 of
``raw[j * 64**L : (j + 1) * 64**L]``, bit for bit whatever the block boundaries. Serving
(:func:`~tinyh5.core.decimate.serve`) is checked against a reference of its per-bucket rule
and against brute force over the rows it merged. Property tests are seeded and run
:func:`property_trials` trials per case (rule 36); warnings are errors (rule 30).
"""

from __future__ import annotations

import functools
import gc
import itertools
import math
import statistics
import sys
import time
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import property_trials
from tests.core import oracles as orc
from tests.timing import limit
from tinyh5.core import decimate as d

pytestmark = pytest.mark.filterwarnings("error")

TRIALS = property_trials()
NAT = d.NAT
U64_TOP = 2**64 - 1
#: The sizes of contract 8.1.1 for the pyramid.
SIZES = (1, 63, 64, 65, 4095, 4096, 4097, 64**3 - 1, 64**3 + 1)
KINDS = ["f8", "f4", "f2", "i8", "u8", "bool", "time", "c16 phase"]

type Array = NDArray[Any]


def _rng(*seed: int) -> np.random.Generator:
    return np.random.default_rng(list(seed))


def _values(kind: str, rng: np.random.Generator, n: int) -> tuple[Array, bool, d.Selector]:
    """Raw values of ``kind``, whether NAT is non-finite, and the complex part."""
    if kind == "f8":
        x = np.cumsum(rng.standard_normal(n))
        if n > 4:
            a = int(rng.integers(0, n))
            x[a : a + int(rng.integers(1, max(2, n // 3)))] = np.nan
        x[rng.random(n) < 0.02] = np.nan
        x[rng.random(n) < 0.004] = np.inf
        x[rng.random(n) < 0.004] = -np.inf
        x[rng.random(n) < 0.05] = 0.0
        if n > 128:
            x[64:128] = np.nan  # a level-1 record without a finite value
        return x, False, d.Selector.VALUE
    if kind == "f4":
        x = rng.standard_normal(n).astype(np.float32)
        x[rng.random(n) < 0.05] = np.nan
        return x, False, d.Selector.VALUE
    if kind == "f2":
        return (rng.standard_normal(n) * 50).astype(np.float16), False, d.Selector.VALUE
    if kind == "i8":
        return rng.integers(2**62 - 9, 2**62 + 9, n, dtype=np.int64), False, d.Selector.VALUE
    if kind == "u8":
        u = rng.integers(U64_TOP - 99, U64_TOP, n, dtype=np.uint64, endpoint=True)
        return u, False, d.Selector.VALUE
    if kind == "bool":
        return rng.random(n) < 0.5, False, d.Selector.VALUE
    if kind == "time":
        stamps = 1_577_836_800 * 10**9 + rng.integers(0, 10**12, n, dtype=np.int64)
        stamps[rng.random(n) < 0.1] = NAT
        if n > 4096 * 2:
            stamps[4096 : 4096 * 2] = NAT  # a level-2 record without a finite value
        return stamps, True, d.Selector.VALUE
    if kind == "c16 phase":
        z = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        z[rng.random(n) < 0.02] = complex(np.nan, 0.0)
        return z, False, d.Selector.PHASE
    raise AssertionError(kind)


def _cuts(rng: np.random.Generator, n: int, cap: int = 200) -> list[int]:
    """Random block boundaries (not aligned with buckets): a log-uniform count of blocks up to
    ``cap``, which is at most 2,000 [TS1][TS2]."""
    if n == 0:
        return [0]
    most = min(cap, 2000, n)
    count = int(math.exp(rng.uniform(0.0, math.log(most)))) if most > 1 else 1
    if n == 1:
        return [0, 1]
    inner = rng.choice(np.arange(1, n), min(count - 1, n - 1), replace=False)
    return [0, *sorted(int(c) for c in inner.tolist()), n]


def _build(
    agg: Array,
    cuts: list[int],
    *,
    emit_from: int = 1,
    top: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[int, d.PyramidLevel]:
    """Feeds ``agg`` block by block (deltas taken at random moments) into level buffers."""
    n = agg.shape[0]
    builder = d.PyramidBuilder(n, agg.dtype, emit_from=emit_from, top=top)
    buffers = {lv: d.LevelBuffer(lv, n, agg.dtype) for lv in builder.levels}

    def drain() -> None:
        for delta in builder.take_deltas():
            buffers[delta.level].append(delta)

    for a, b in itertools.pairwise(cuts):
        builder.feed(agg[a:b])
        assert builder.rows_done == b
        if rng is None or rng.random() < 0.3:
            drain()
    builder.finish()
    drain()
    return {lv: buf.view() for lv, buf in buffers.items()}


def _same_bits(a: Array, b: Array) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _level_bytes_equal(a: d.PyramidLevel, b: d.PyramidLevel) -> bool:
    return all(
        _same_bits(getattr(a, name), getattr(b, name))
        for name in ("vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad")
    )


# ------------------------------------------------------------------------------ building
@functools.cache
def _reference(kind: str, n: int) -> tuple[Array, Array, bool, d.Selector, dict[int, Any]]:
    """Raw values, aggregation values and the oracle's levels for (kind, n)."""
    raw, nat, sel = _values(kind, _rng(20, KINDS.index(kind), n), n)
    agg = d.to_real(raw, sel)
    want = {
        lv: orc.reduceat_level(raw, lv, nat=nat, selector=sel.value)
        for lv in range(1, d.top_level(n) + 1)
    }
    return raw, agg, nat, sel, want


@pytest.mark.parametrize("kind", KINDS)
def test_pyramid_equals_brute_force(kind: str) -> None:
    """PROMPT 7 [DC1][DC13]: every level L and record equals brute-force M4 of
    ``raw[j * 64**L : min((j + 1) * 64**L, N)]``, ``ceil(N / 64**L)`` records, for every size of
    8.1.1 and random block boundaries; the levels are bit-identical whatever the boundaries."""
    first_build: dict[int, dict[int, d.PyramidLevel]] = {}
    for trial in range(TRIALS):
        n = SIZES[trial % len(SIZES)]
        _, agg, _, _, want = _reference(kind, n)
        rng = _rng(21, KINDS.index(kind), trial)
        if trial < len(SIZES):
            cuts = [0, n]  # one block: the levels the oracle checks
        elif trial < 2 * len(SIZES) and kind in ("f8", "time"):
            cuts = _cuts(rng, n, cap=2000)  # the cap of 2,000 blocks, NaN and NaT across them
        else:
            cuts = _cuts(rng, n)
        levels = _build(agg, cuts, rng=rng)
        assert sorted(levels) == list(range(1, d.top_level(n) + 1))
        if n not in first_build:  # one block: compare every level with the oracle
            first_build[n] = levels
            for lv, level in levels.items():
                assert level.count == -(-n // 64**lv)
                assert level.j0 == 0
                assert level.vmin.dtype == agg.dtype
                assert level.imin_off.dtype == d.offset_dtype(lv)
                got = level.records(0, level.count)
                assert orc.compare_records(got, want[lv]) == [], (kind, n, lv)
            continue
        for lv, level in levels.items():  # bit-identical for any boundaries
            assert _level_bytes_equal(level, first_build[n][lv]), (kind, n, lv, len(cuts))


@pytest.mark.parametrize("emit_from", [1, 2, 3])
def test_emit_from_and_deltas_give_the_full_builds_records(emit_from: int) -> None:
    """3.5: a builder that emits from ``emit_from`` (levels below are carried, never emitted)
    and hands out deltas at random moments gives the same records as a full build; deltas
    start where the previous ones ended (``LevelBuffer.append`` accepts them in order)."""
    for trial in range(TRIALS // 4 + 1):
        rng = _rng(22, emit_from, trial)
        n = int(rng.integers(64**emit_from + 1, 64**3 * 2))
        raw, _, _ = _values("f8", rng, n)
        full = _build(raw, [0, n])
        top = d.top_level(n) if trial % 2 else int(rng.integers(emit_from, d.top_level(n) + 1))
        part = _build(raw, _cuts(rng, n), emit_from=emit_from, top=top, rng=rng)
        assert sorted(part) == list(range(emit_from, top + 1))
        for lv, level in part.items():
            assert _level_bytes_equal(level, full[lv]), (emit_from, lv)


def test_builder_properties_and_refusals() -> None:
    b = d.PyramidBuilder(10**9, np.dtype("f8"), emit_from=3)
    assert b.levels == range(3, 5)
    assert b.rows_done == 0
    with pytest.raises(ValueError, match="cannot feed"):
        b.feed(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="fed into"):
        b.feed_constant(10**9 + 1, 1.0)
    with pytest.raises(ValueError, match="at least 0"):
        b.feed_constant(-1, 1.0)
    b.feed_constant(0, 1.0)
    b.feed(np.zeros(0))
    assert b.rows_done == 0
    with pytest.raises(ValueError, match="were fed"):
        b.finish()
    assert d.PyramidBuilder(5000, np.dtype("f8"), emit_from=2).levels == range(2, 3)
    with pytest.raises(ValueError, match="cannot emit"):
        d.PyramidBuilder(5000, np.dtype("f8"), emit_from=3)  # top_level(5000) == 2
    with pytest.raises(ValueError, match="cannot emit"):
        d.PyramidBuilder(100, np.dtype("f8"), emit_from=0)
    with pytest.raises(ValueError, match="at least 0"):
        d.PyramidBuilder(-1, np.dtype("f8"))
    empty = d.PyramidBuilder(0, np.dtype("i2"))
    empty.finish()
    (only,) = empty.take_deltas()
    assert (only.level, only.count, only.vmin.dtype) == (1, 0, np.dtype("i2"))
    one = d.PyramidBuilder(1, np.dtype("f8"))
    one.feed(np.array([np.nan]))
    one.finish()
    (lv1,) = one.take_deltas()
    rec = lv1.records(0, 1)
    assert (rec.imin.tolist(), rec.nbad.tolist(), np.isnan(rec.vmin[0])) == ([-1], [1], True)
    assert one.take_deltas()[0].count == 0  # nothing new
    assert one.take_deltas()[0].j0 == 1


def test_carries_stay_below_one_bucket() -> None:
    """[DC13]: between blocks every level carries one partial record (fewer than 64 values or
    records), and nothing after the last row."""
    rng = _rng(23)
    n = 64**3 + 777
    raw, _, _ = _values("f8", rng, n)
    b = d.PyramidBuilder(n, raw.dtype)
    for a, z in itertools.pairwise(_cuts(rng, n)):
        b.feed(raw[a:z])
        carried = [c for c in b._carry if c is not None]
        assert all(c.n == 1 for c in carried)
        for c in carried:
            lv = next(lv for lv in range(1, 4) if b._carry[lv] is c)
            assert int(c.stop[0] - c.start[0]) < 64**lv
    b.finish()
    assert all(c is None for c in b._carry)


# ------------------------------------------------------------------------------ constant runs
def test_feed_constant_of_ten_billion_rows() -> None:
    """3.5 [SC13]: a 10**10-row fill run with ``emit_from=3`` costs O(records emitted): 38,147
    L3 records (and 597 L4, 10 L5) in < limit(500, 2500) ms (median of 5, rule 44)."""
    n = 10**10

    def run() -> tuple[d.PyramidLevel, ...]:
        b = d.PyramidBuilder(n, np.dtype("f8"), emit_from=3)
        b.feed_constant(n, np.nan)
        b.finish()
        return b.take_deltas()

    deltas = run()
    assert [x.level for x in deltas] == [3, 4, 5]
    assert [x.count for x in deltas] == [38_147, 597, 10]
    l3 = deltas[0].records(0, 38_147)
    assert int(l3.stop[-1]) == n
    assert bool(np.all(l3.nbad == l3.stop - l3.start))
    assert bool(np.all(l3.imin == -1))
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            run()
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.unfreeze()
    sys.stdout.write(
        f"feed_constant 1e10 rows: median {statistics.median(times):.2f} ms, max {max(times):.2f}\n"
    )
    assert statistics.median(times) < limit(500, 2500)


@pytest.mark.parametrize("kind", ["f8", "time", "u8", "f4"])
def test_feed_constant_equals_materialised_data(kind: str) -> None:
    """Fill runs fed by arithmetic, interleaved with data at random places, give the levels of
    the materialised column (NaN, finite, NAT, uint64 near 2**64 fills)."""
    fills: dict[str, list[object]] = {
        "f8": [np.nan, -2.0, np.inf, 0.0],
        "time": [NAT, 1_577_836_800 * 10**9],
        "u8": [U64_TOP, 0],
        "f4": [np.float32(9.97e36), np.float32(np.nan)],
    }
    for trial in range(TRIALS // 2 + 1):
        rng = _rng(24, ["f8", "time", "u8", "f4"].index(kind), trial)
        n = int(rng.integers(1, 64**3 + 3000))
        raw, nat, _ = _values(kind, rng, n)
        agg = d.to_real(raw).copy()
        emit_from = int(rng.integers(1, d.top_level(n) + 1))
        b = d.PyramidBuilder(n, agg.dtype, emit_from=emit_from)
        for a, z in itertools.pairwise(_cuts(rng, n)):
            if rng.random() < 0.5:
                value = fills[kind][int(rng.integers(0, len(fills[kind])))]
                agg[a:z] = value
                b.feed_constant(z - a, value)
            else:
                b.feed(agg[a:z])
        b.finish()
        for level in b.take_deltas():
            want = orc.reduceat_level(agg, level.level, nat=nat)
            got = level.records(0, level.count)
            assert orc.compare_records(got, want) == [], (kind, trial, level.level)


def test_unallocated_contiguous_column_of_2_68e10_rows() -> None:
    """Flow B (``/contig_200g``, 2.68 x 10**10 rows of fill -2.0): every level from Lui up by
    arithmetic, the same through ``const_records`` over the level's own edges."""
    n = 26_843_545_600
    f8 = np.dtype("f8")
    lui = d.ui_from_level(n, f8, d.ui_level_cap(1, 26_843_545))  # 256 MiB, one column
    assert lui == 3  # L3: 102,400 records, 4.5 MB [DC11], within the 6.4 MB cap
    b = d.PyramidBuilder(n, f8, emit_from=lui)
    b.feed_constant(n, -2.0)
    b.finish()
    deltas = b.take_deltas()
    assert [x.level for x in deltas] == [3, 4, 5]
    assert [x.count for x in deltas] == [102_400, 1_600, 25]
    for level in deltas:
        edges = np.append(np.arange(0, n, 64**level.level, dtype=np.int64), np.int64(n))
        direct = d.const_records(edges, -2.0, f8)
        assert orc.compare_records(level.records(0, level.count), direct) == []
        rec = level.records(level.count - 2, level.count)
        assert rec.stop.tolist()[-1] == n
        assert rec.imin.tolist() == rec.start.tolist()
        assert rec.vmin.tolist() == [-2.0, -2.0]
    view = d.serve(
        deltas,
        d.pixel_edges(0.0, float(n), d.PixelGrid(58.0, 1141.0), n),
        max_records=d.SERVE_MAX_RECORDS,
    )
    assert int(view.records.stop[-1]) == n
    assert view.levels == (3,)
    # Log X from row 1: the left buckets are narrower than level 3 (unresolved), every served
    # record holds -2.0 and equals the arithmetic over its rows.
    grid = d.PixelGrid(58.0, 1141.0, log_x=True)
    edges = d.pixel_edges(0.0, math.log10(n), grid, n)
    view = d.serve(deltas, edges, max_records=d.IMMEDIATE_TOTAL_MAX)
    narrow = np.flatnonzero(np.diff(edges) < 64**3)
    assert view.unresolved == (int(edges[narrow[0]]), int(edges[narrow[-1] + 1]))
    assert set(view.levels) <= {3, 4, 5}
    rec = view.records
    assert int(rec.stop[-1]) == n
    direct = d.const_records(np.append(rec.start, rec.stop[-1]), -2.0, f8)
    assert bool(np.all(rec.start[1:] == rec.stop[:-1]))
    assert orc.compare_records(rec, direct) == []


def test_sparse_column_of_a_billion_rows() -> None:
    """A ``/series_1e9``-like column: 10**9 rows, NaN fill with a few written 2**19-row chunks
    fed as data and the unwritten runs fed by arithmetic; levels 3 and 4 equal a brute force
    that merges the written values with the fill counts per bucket."""
    n = 10**9
    chunk = 1 << 19
    written = [0, 1, 2, 3, 270, 424, 953, 1190, 1907]
    rng = _rng(30)
    data = {c: np.cumsum(rng.standard_normal(min(chunk, n - c * chunk))) for c in written}
    data[270][100:200] = np.nan
    b = d.PyramidBuilder(n, np.dtype("f8"), emit_from=3)
    pos = 0
    for c in written:
        start = c * chunk
        if start > pos:
            b.feed_constant(start - pos, np.nan)
        b.feed(data[c])
        pos = start + data[c].shape[0]
    assert pos == n  # chunk 1907 is the partial last one
    b.finish()
    l3, l4 = b.take_deltas()
    for level in (l3, l4):
        bucket = level.bucket
        rec = level.records(0, level.count)
        for j in range(level.count):
            a, z = j * bucket, min((j + 1) * bucket, n)
            vals = [
                data[c][max(a, c * chunk) - c * chunk : min(z, (c + 1) * chunk) - c * chunk]
                for c in written
                if c * chunk < z and (c + 1) * chunk > a
            ]
            got_n = int(rec.nbad[j])
            finite = np.concatenate(vals) if vals else np.empty(0)
            finite = finite[np.isfinite(finite)]
            assert got_n == (z - a) - finite.shape[0]
            if finite.shape[0] == 0:
                assert (int(rec.imin[j]), int(rec.imax[j])) == (-1, -1)
                continue
            assert float(rec.vmin[j]) == float(finite.min())
            assert float(rec.vmax[j]) == float(finite.max())
            c = int(rec.imin[j]) // chunk
            assert data[c][int(rec.imin[j]) - c * chunk] == rec.vmin[j]


def test_records_emitted_bounds_every_fill_split() -> None:
    """3.5: ``records_emitted(count, emit_from)`` bounds what a fill run of ``count`` rows makes
    the builder emit, whatever row it starts at, and grows like ``count / 64**emit_from``."""
    assert d.PyramidBuilder.records_emitted(0, 1) == 0
    assert d.PyramidBuilder.records_emitted(-5, 2) == 0
    rng = _rng(25)
    for _ in range(TRIALS):
        emit_from = int(rng.integers(1, 6))
        n = int(rng.integers(64**emit_from + 1, 64**emit_from * (1 << 16)))
        b = d.PyramidBuilder(n, np.dtype("f8"), emit_from=emit_from)
        p = int(rng.integers(0, n))
        b.feed_constant(p, 1.0)
        b.take_deltas()
        count = int(rng.integers(1, n - p + 1))
        b.feed_constant(count, np.nan)
        emitted = sum(x.count for x in b.take_deltas())
        bound = d.PyramidBuilder.records_emitted(count, emit_from)
        assert emitted <= bound
        assert bound <= 2 * (count // 64**emit_from) + 43


# ------------------------------------------------------------------------------ serving
N_SERVE = 2_000_000


@functools.cache
def _serve_data(kind: str) -> tuple[Array, bool, dict[int, d.PyramidLevel]]:
    """A 2,000,000-row column (levels 1-3) and its complete levels."""
    raw, nat, _ = _values(kind, _rng(26, KINDS.index(kind)), N_SERVE)
    agg = d.to_real(raw)
    levels = _build(agg, [0, N_SERVE])
    return agg, nat, levels


def _fit_widths(buckets: list[tuple[int, int]]) -> list[int]:
    """The widths the level choice compares (3.6 #5): buckets of one width (``q`` and ``q + 1``
    inside, the ends possibly shorter: a linear axis) all count as the widest one."""
    widths = [z - a for a, z in buckets]
    inner = widths[1:-1] if len(widths) >= 3 else widths
    top = max(inner)
    if top - min(inner) <= 1 and widths[0] <= top + 1 and widths[-1] <= top + 1:
        return [max(widths)] * len(widths)
    return widths


def _choose(
    levels: list[d.PyramidLevel], buckets: list[tuple[int, int]], max_records: int
) -> list[int | None]:
    """Contract 3.6 #5 per bucket: the finest covering level with at most
    ``max(1, max_records // buckets)`` records in the bucket, else the coarsest covering one."""
    per = max(1, max_records // len(buckets))
    out: list[int | None] = []
    for (a, z), w in zip(buckets, _fit_widths(buckets), strict=True):
        covering = [x.level for x in levels if x.rows[0] <= a and z <= x.rows[1]]
        fitting = [lv for lv in covering if -(-w // 64**lv) <= per]
        out.append(min(fitting) if fitting else (max(covering) if covering else None))
    return out


def _snap1(e: int, b: int, n: int) -> int:
    """The nearest boundary of ``{0, b, 2b, ..} ∪ {n}`` to ``e``; ties: the later."""
    down = (e // b) * b
    up = min(down + b, n)
    return up if up - e <= e - down else down


def _subtract(span: tuple[int, int], taken: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``span`` without the intervals of ``taken``."""
    pieces = [span]
    for u, v in taken:
        rest: list[tuple[int, int]] = []
        for a, z in pieces:
            if v <= a or u >= z:
                rest.append((a, z))
                continue
            rest.extend(p for p in ((a, u), (v, z)) if p[1] > p[0])
        pieces = rest
    return [p for p in pieces if p[1] > p[0]]


def _bucket_list(edges: Array, n: int) -> list[tuple[int, int]]:
    e = [min(max(int(x), 0), n) for x in edges.tolist()]
    return [(a, z) for a, z in itertools.pairwise(e) if z > a]


def _reference_serve(
    levels: list[d.PyramidLevel], edges: Array, n: int, max_records: int
) -> list[tuple[int, int, int]]:
    """The served buckets ``(start, stop, level)`` written out in Python ints: runs of buckets
    on one level, their inner edges snapped to the run's level, run boundaries to the coarser
    neighbour, spans clipped to the level's records; where spans overlap, the coarsest run (the
    earlier one between equals) claims the rows first; collapsed buckets merged."""
    buckets = _bucket_list(edges, n)
    if not buckets:
        return []
    by_level = {x.level: x for x in levels}
    lam = _choose(levels, buckets, max_records)
    runs: list[tuple[int, int, int]] = []  # (level, first bucket, end bucket)
    for k, lv in enumerate(lam):
        if lv is None:
            continue
        if runs and runs[-1][0] == lv and runs[-1][2] == k:
            runs[-1] = (lv, runs[-1][1], k + 1)
        else:
            runs.append((lv, k, k + 1))
    spans = []
    for r, (lv, a, z) in enumerate(runs):
        left = lv if r == 0 or runs[r - 1][2] != a else max(lv, runs[r - 1][0])
        right = lv if r + 1 == len(runs) or runs[r + 1][1] != z else max(lv, runs[r + 1][0])
        cov_lo, cov_hi = by_level[lv].rows
        lo = max(_snap1(buckets[a][0], 64**left, n), cov_lo)
        hi = min(_snap1(buckets[z - 1][1], 64**right, n), cov_hi)
        spans.append((lo, hi))
    claimed: list[tuple[int, int, int]] = []
    taken: list[tuple[int, int]] = []
    for r in sorted(range(len(runs)), key=lambda r: (-runs[r][0], r)):
        lo, hi = spans[r]
        if hi <= lo:
            continue
        for piece in _subtract((lo, hi), taken):
            taken.append(piece)
            claimed.append((*piece, r))
    out: list[tuple[int, int, int]] = []
    for u, v, r in sorted(claimed):
        lv, a, z = runs[r]
        inner = [_snap1(buckets[k][0], 64**lv, n) for k in range(a + 1, z)]
        cut = [u, *(x for x in inner if u < x < v), v]
        out.extend((p, q, lv) for p, q in itertools.pairwise(cut) if q > p)
    return out


def _check_served(
    served: d.Served,
    want: list[tuple[int, int, int]],
    agg: Array,
    nat: bool,
    *,
    brute: bool,
) -> None:
    """``served`` equals ``want`` (the reference's ``(start, stop, level)`` per record), every
    record lies on its level's record boundaries, and the records equal brute force over their
    rows."""
    rec = served.records
    assert rec.start.tolist() == [w[0] for w in want]
    assert rec.stop.tolist() == [w[1] for w in want]
    assert served.levels == tuple(sorted({w[2] for w in want}))
    if rec.n == 0:
        return
    sizes = np.array([64 ** w[2] for w in want], dtype=np.int64)
    assert bool(np.all(rec.start % sizes == 0))
    assert bool(np.all((rec.stop % sizes == 0) | (rec.stop == agg.shape[0])))
    assert bool(np.all(rec.stop > rec.start))
    assert bool(np.all(rec.start[1:] >= rec.stop[:-1]))
    edges = np.concatenate([rec.start, rec.stop[-1:]])
    contiguous = bool(np.all(rec.start[1:] == rec.stop[:-1]))
    if contiguous:
        ref = orc.brute_m4(agg, 0, edges, nat=nat) if brute else d.aggregate(agg, 0, edges)
        assert orc.compare_records(rec, ref) == []
    else:
        for j in range(rec.n):
            a, z = int(rec.start[j]), int(rec.stop[j])
            one = d.aggregate(agg[a:z], a, np.array([a, z]))
            assert orc.compare_records(rec.take(j, j + 1), one) == []


@pytest.mark.parametrize("kind", ["f8", "time"])
def test_serve_on_uniform_buckets_snaps_every_edge_to_one_level(kind: str) -> None:
    """3.6 #5 on equal buckets (a linear axis): every bucket takes the finest level within
    ``max_records`` (revision 1's rule): the result equals snapping every edge to that level and
    merging, and the records equal brute force over the snapped rows [DC12]."""
    agg, nat, full = _serve_data(kind)
    levels = list(full.values())
    for trial in range(TRIALS):
        rng = _rng(27, int(kind == "time"), trial)
        nb = int(rng.integers(1, 1200))
        width = int(rng.integers(1, N_SERVE // nb + 1))
        row0 = int(rng.integers(0, N_SERVE - nb * width + 1))
        edges = row0 + np.arange(nb + 1, dtype=np.int64) * width
        max_records = int(rng.choice([1, nb, 4 * nb, d.IMMEDIATE_TOTAL_MAX, d.SERVE_MAX_RECORDS]))
        served = d.serve(levels, edges, max_records=max_records)
        per = max(1, max_records // nb)
        fitting = [lv for lv in (1, 2, 3) if -(-width // 64**lv) <= per]
        level = min(fitting) if fitting else 3
        snapped = d.snap_edges(edges, 64**level, N_SERVE)
        want = [(int(a), int(b), level) for a, b in itertools.pairwise(snapped.tolist())]
        assert _reference_serve(levels, edges, N_SERVE, max_records) == want
        _check_served(served, want, agg, nat, brute=trial % 10 == 0)
        merged = d.merge_groups(
            full[level].records(int(snapped[0]) // 64**level, -(-int(snapped[-1]) // 64**level)),
            -(-snapped // 64**level) - int(snapped[0]) // 64**level,
        )
        assert orc.compare_records(served.records, merged) == []
        unresolved = None if width >= 64 else (int(edges[0]), int(edges[-1]))
        assert served.unresolved == unresolved


@pytest.mark.parametrize("finest", [1, 2])
def test_serve_on_log_spaced_buckets_picks_a_level_per_bucket(finest: int) -> None:
    """3.6 #5 under Log X: every bucket's level is the finest within
    ``max(1, max_records // buckets)`` records, run boundaries snap to the coarser level, the
    records equal brute force over the snapped rows, and ``unresolved`` is exactly the rows of
    the buckets narrower than the finest level given."""
    agg, nat, full = _serve_data("f8")
    levels = [x for lv, x in full.items() if lv >= finest]
    mixed = 0
    for trial in range(TRIALS):
        rng = _rng(28, finest, trial)
        lo = float(rng.uniform(0.0, 2.0))
        hi = math.log10(N_SERVE) - float(rng.uniform(0.0, 1.0))
        grid = d.PixelGrid(float(rng.uniform(0, 60)), float(rng.uniform(200, 3000)), log_x=True)
        edges = d.pixel_edges(lo, hi, grid, N_SERVE)
        nb = edges.shape[0] - 1
        max_records = int(rng.choice([nb, 4 * nb, 16 * nb, d.IMMEDIATE_TOTAL_MAX]))
        served = d.serve(levels, edges, max_records=max_records)
        want = _reference_serve(levels, edges, N_SERVE, max_records)
        widths = np.diff(edges)
        narrow = np.flatnonzero(widths < 64**finest)
        unresolved = (
            None if narrow.shape[0] == 0 else (int(edges[narrow[0]]), int(edges[narrow[-1] + 1]))
        )
        assert served.unresolved == unresolved
        mixed += len({w[2] for w in want}) > 1
        _check_served(served, want, agg, nat, brute=trial % 10 == 0)
    assert mixed > 0  # some trials mix levels across the axis


def test_serve_with_levels_partly_filled() -> None:
    """3.6 #5 during a scan: coarser levels lag, so buckets beyond a coarse level's coverage take
    the finer level; buckets beyond every level are left out; the records still equal brute
    force over the rows merged."""
    agg, nat, full = _serve_data("f8")
    for trial in range(TRIALS):
        rng = _rng(29, trial)
        done = int(rng.integers(64**2, N_SERVE))
        partial = []
        for lv, level in full.items():
            count = min(level.count, done // 64**lv)  # complete records only: coarser lag
            if count:
                partial.append(d.PyramidLevel.from_records(lv, N_SERVE, 0, level.records(0, count)))
        grid = d.PixelGrid(float(rng.uniform(0, 60)), float(rng.uniform(300, 3000)))
        x1 = float(rng.uniform(done * 0.5, N_SERVE))
        edges = d.pixel_edges(0.0, x1, grid, N_SERVE)
        max_records = int(rng.choice([edges.shape[0], d.IMMEDIATE_TOTAL_MAX, d.SERVE_MAX_RECORDS]))
        served = d.serve(partial, edges, max_records=max_records)
        finest_end = max(x.rows[1] for x in partial)
        if served.records.n:
            assert int(served.records.stop[-1]) <= finest_end
        want = _reference_serve(partial, edges, N_SERVE, max_records)
        _check_served(served, want, agg, nat, brute=trial % 10 == 0)


def test_serve_from_a_window_of_a_level() -> None:
    """A cache file's level is read as a window ``j0 ..``: buckets outside it are left out."""
    agg, nat, full = _serve_data("f8")
    l1 = full[1]
    window = d.PyramidLevel.from_records(1, N_SERVE, 1000, l1.records(1000, 3000))
    edges = d.even_edges(0, N_SERVE // 4, 500)
    served = d.serve([window], edges, max_records=10**6)
    rec = served.records
    assert served.levels == (1,)
    assert int(rec.start[0]) >= 1000 * 64
    assert int(rec.stop[-1]) <= 3000 * 64
    want = _reference_serve([window], edges, N_SERVE, 10**6)
    _check_served(served, want, agg, nat, brute=True)


def test_serve_by_hand_and_refusals() -> None:
    values = np.arange(4096 * 3, dtype=np.float64)
    levels = list(_build(values, [0, values.shape[0]]).values())
    assert [x.level for x in levels] == [1, 2]
    # Two buckets of 4096 rows, at most 1 record each: level 2, one record per bucket.
    served = d.serve(levels, np.array([0, 4096, 8192]), max_records=2)
    assert served.levels == (2,)
    assert served.records.start.tolist() == [0, 4096]
    assert served.records.vmax.tolist() == [4095.0, 8191.0]
    assert served.unresolved is None
    # Up to 64 records each: level 1 merged 64 at a time gives the same records.
    finer = d.serve(levels, np.array([0, 4096, 8192]), max_records=128)
    assert finer.levels == (1,)
    assert orc.compare_records(finer.records, served.records) == []
    # Buckets narrower than level 1 are unresolved and collapse onto level-1 records: 10, 20
    # and 30 snap to row 0, 200 to row 192.
    narrow = d.serve(levels, np.array([10, 20, 30, 200]), max_records=100)
    assert narrow.unresolved == (10, 30)
    assert narrow.records.start.tolist() == [0]
    assert narrow.records.stop.tolist() == [192]
    # Edges beyond the column are clipped; empty buckets ignored.
    clipped = d.serve(levels, np.array([0, 0, 12_288, 20_000]), max_records=4)
    assert clipped.records.stop.tolist()[-1] == 12_288
    assert d.serve([], np.array([0, 10]), max_records=10).records.n == 0
    assert d.serve(levels, np.array([5]), max_records=10).records.n == 0
    assert d.serve(levels, np.array([5, 5, 5]), max_records=10).levels == ()
    with pytest.raises(ValueError, match="each level once"):
        d.serve([levels[0], levels[0]], np.array([0, 10]), max_records=10)
    other = list(_build(values[:100], [0, 100]).values())
    with pytest.raises(ValueError, match="one column"):
        d.serve([levels[1], other[0]], np.array([0, 10]), max_records=10)
    with pytest.raises(ValueError, match="non-decreasing"):
        d.serve(levels, np.array([0, 10, 5]), max_records=10)


def test_serve_inverted_runs_go_to_the_coarser_claim() -> None:
    """A narrow level-1 run between a level-3 and a level-2 run whose snapped boundaries cross
    (262,144 on its left, 200,704 on its right): the coarser runs claim the rows first, the
    finer ones collapse, and the served records tile every row they cover."""
    agg, nat, full = _serve_data("f8")
    levels = list(full.values())
    # Three records per bucket at most (max_records 12, 4 buckets): levels 3, 1, 2, 3.
    edges = np.array([0, 200_000, 200_150, 210_000, 400_000], dtype=np.int64)
    assert _choose(levels, _bucket_list(edges, N_SERVE), 12) == [3, 1, 2, 3]
    want = _reference_serve(levels, edges, N_SERVE, 12)
    assert want == [(0, 262_144, 3), (262_144, 524_288, 3)]  # the level-1 and -2 runs lose
    served = d.serve(levels, edges, max_records=12)
    assert served.levels == (3,)
    _check_served(served, want, agg, nat, brute=True)
    # A finer run that survives clipping: levels 2, 1, 1 with the boundary snapped to level 2.
    edges = np.array([0, 9_000, 9_100, 9_200], dtype=np.int64)
    assert _choose(levels, _bucket_list(edges, N_SERVE), 9) == [2, 1, 1]
    served = d.serve(levels, edges, max_records=9)
    want = _reference_serve(levels, edges, N_SERVE, 9)
    assert want == [(0, 8192, 2), (8192, 9088, 1), (9088, 9216, 1)]
    _check_served(served, want, agg, nat, brute=True)


def test_serve_on_pixel_edges_of_a_linear_axis_takes_one_level() -> None:
    """3.6 #5: on a linear axis every bucket takes one level, the finest within
    ``max_records``. Pixel edges give widths ``q`` and ``q + 1`` (and shorter end buckets);
    with ``q`` exactly on a level's limit, comparing each width on its own would alternate
    levels bucket by bucket, so the widest bucket decides for all of them."""
    agg, nat, full = _serve_data("f8")
    levels = list(full.values())
    straddled = 0
    for trial in range(TRIALS):
        rng = _rng(31, trial)
        k = int(rng.integers(1, 8))
        q = 64 * k  # level 1 holds k records per bucket at q rows, k + 1 at q + 1
        grid = d.PixelGrid(float(rng.uniform(0, 60)), float(rng.integers(300, 1200)) + 0.7)
        x0 = float(rng.uniform(-100.0, 1000.0))
        x1 = x0 + (q + float(rng.uniform(0.05, 0.95))) * grid.width_dev
        edges = d.pixel_edges(x0, x1, grid, N_SERVE)
        inner = np.diff(edges)[1:-1]
        assert set(inner.tolist()) <= {q, q + 1}
        straddled += len(set(inner.tolist())) == 2
        nb = edges.shape[0] - 1
        served = d.serve(levels, edges, max_records=k * nb)
        assert served.levels == (2,)  # the q + 1 buckets do not fit level 1: none takes it
        _check_served(
            served, _reference_serve(levels, edges, N_SERVE, k * nb), agg, nat, brute=False
        )
        assert d.serve(levels, edges, max_records=(k + 1) * nb).levels == (1,)
    assert straddled > TRIALS // 2


def _jittered_edges(rng: np.random.Generator, nb: int, centre: int, spread: int) -> Array:
    """Edges of ``nb`` buckets whose widths scatter around ``centre`` (an irregular X column)."""
    widths = np.maximum(1, centre + rng.integers(-spread, spread + 1, nb))
    edges = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
    return edges[edges <= N_SERVE]


def test_serve_with_levels_alternating_bucket_by_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """Irregular buckets (a Y against an irregular X column) make the level change from one
    bucket to the next, across three levels, so snapped runs overlap: the result equals the
    reference whatever the number of runs, and overlaps are resolved by the coarsest claim."""
    agg, nat, full = _serve_data("f8")
    levels = list(full.values())
    claims = 0
    real_claims = d._claims

    def counting(*args: Any) -> Any:
        nonlocal claims
        claims += 1
        return real_claims(*args)

    monkeypatch.setattr(d, "_claims", counting)
    for trial in range(TRIALS):
        rng = _rng(32, trial)
        nb = int(rng.integers(2, 300))
        widths = np.exp(rng.uniform(0.0, math.log(3 * 64**3), nb)).astype(np.int64) + 1
        edges = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
        edges = edges[edges <= N_SERVE]
        if trial % 3 == 0:
            edges = _jittered_edges(rng, nb, 64 * int(rng.integers(1, 64)), 60)
        given = levels
        if trial % 4 == 1:  # a scan in progress: coarser levels lag behind finer ones
            done = int(rng.integers(64**2, N_SERVE))
            given = [
                d.PyramidLevel.from_records(x.level, N_SERVE, 0, x.records(0, done // x.bucket))
                for x in levels
                if done // x.bucket
            ]
        max_records = int(rng.integers(1, 8)) * max(1, edges.shape[0] - 1)
        served = d.serve(given, edges, max_records=max_records)
        want = _reference_serve(given, edges, N_SERVE, max_records)
        _check_served(served, want, agg, nat, brute=trial % 10 == 0)
    assert claims > 0  # some trials had overlapping runs


def test_serve_cost_does_not_grow_with_the_number_of_runs() -> None:
    """Thousands of runs (widths of 384 ± 60 rows at 6 records per bucket: level 1 and level 2
    alternate) cost about what one run costs: 1.3-2.0 ms measured for 7,680 such buckets over
    a 4 x 10**6-row column, where serving run by run took 130 ms; median of 7, rule 44."""
    _, _, full = _serve_data("f8")
    levels = list(full.values())
    edges = _jittered_edges(_rng(33), 5000, 384, 60)
    nb = edges.shape[0] - 1
    cuts = np.diff(np.where(-(-np.diff(edges) // 64) <= 6, 1, 2))
    assert int(np.count_nonzero(cuts)) > 1000  # the level alternates over a thousand times
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            served = d.serve(levels, edges, max_records=6 * nb)
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.unfreeze()
    sys.stdout.write(
        f"serve with alternating levels: median {statistics.median(times):.2f} ms, "
        f"max {max(times):.2f}\n"
    )
    assert served.levels == (1, 2)
    assert statistics.median(times) < limit(20, 100)


def test_serve_costs_stay_within_the_measured_class() -> None:
    """[CR6] the immediate tier (16 records per bucket column, 2**17 in all for 8 series) stays
    in milliseconds; reported, not asserted against a strict limit (8.5 measures it in the
    real controller)."""
    _, _, full = _serve_data("f8")
    levels = [x for lv, x in full.items() if lv >= 2]
    edges = d.pixel_edges(0.0, float(N_SERVE), d.PixelGrid(26.3, 3840.0), N_SERVE)
    cap = min(d.IMMEDIATE_RECORDS_PER_COLUMN * 3840, d.IMMEDIATE_TOTAL_MAX // 8)
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            for _series in range(8):
                d.line_points(d.serve(levels, edges, max_records=cap).records)
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.unfreeze()
    sys.stdout.write(
        f"8 series immediate serve: median {statistics.median(times):.2f} ms, "
        f"max {max(times):.2f}\n"
    )
    assert statistics.median(times) < limit(25, 125)

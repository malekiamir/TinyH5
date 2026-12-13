"""The Decimator's M4 records, edges and line points (contract 4.1.1, 8.1.1).

PROMPT 7's "M4 keeps each bucket's min and max exactly" is
:func:`test_m4_keeps_each_buckets_min_and_max_exactly`: every kind of contract 8.1.1, every
size, NaN runs, an all-NaN half, ±Inf, ±0, ties, 1e300 and values near 2**53 against the
brute-force oracles of ``tests/core/oracles.py``. The pyramid and serving are in
``test_pyramid.py``. Property tests are seeded and run :func:`property_trials` trials per case
(rule 36). Every test runs with warnings as errors (rule 30: no ``nan*`` function may warn).
"""

from __future__ import annotations

import bisect
import gc
import itertools
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests import architecture
from tests.conftest import REPO_ROOT, property_trials
from tests.core import oracles as orc
from tinyh5.core import decimate as d
from tinyh5.core.budget import PLOT_BUFFERS, MemoryBudget
from tinyh5.core.util import GiB, MiB

pytestmark = pytest.mark.filterwarnings("error")

TRIALS = property_trials()
NAT = d.NAT
U64_TOP = 2**64 - 1
#: The sizes of contract 8.1.1 for the M4 property test.
SIZES = (1, 63, 64, 65, 4095, 4096, 4097, 262_143, 262_145, 300_001)
SMALL_SIZES = SIZES[:7]
SELECTORS = (d.Selector.ABS, d.Selector.PHASE, d.Selector.REAL, d.Selector.IMAG)

type Array = NDArray[Any]


def _rng(*seed: int) -> np.random.Generator:
    return np.random.default_rng(list(seed))


# ------------------------------------------------------------------------------ data
def _floats(rng: np.random.Generator, n: int, trial: int) -> NDArray[np.float64]:
    """A float column with the hazards of 8.1.1: a walk, noise, ties, 1e300 or values near
    2**53, with NaN runs, sometimes an all-NaN half, ±Inf and ±0."""
    shape = trial % 5
    if shape == 0:
        x = np.cumsum(rng.standard_normal(n))
    elif shape == 1:
        x = np.repeat(rng.integers(-3, 3, n // 8 + 1), 8)[:n].astype(np.float64)  # ties
    elif shape == 2:
        x = np.full(n, 2.0**53) + rng.integers(-2, 3, n)
    elif shape == 3:
        x = 1e300 * rng.standard_normal(n)
    else:
        x = rng.standard_normal(n)
        x[rng.random(n) < 0.2] = 0.0
        x[rng.random(n) < 0.2] = -0.0
    if n > 2:
        a = int(rng.integers(0, n))
        x[a : a + int(rng.integers(1, max(2, n // 4)))] = np.nan  # a NaN run
    x[rng.random(n) < 0.02] = np.nan
    x[rng.random(n) < 0.005] = np.inf
    x[rng.random(n) < 0.005] = -np.inf
    if trial % 3 == 0:
        half = n // 2
        if trial % 2:
            x[:half] = np.nan
        else:
            x[half:] = np.nan
    return x


def _values(kind: str, rng: np.random.Generator, n: int, trial: int) -> tuple[Array, bool]:
    """Raw values of ``kind`` and whether NaT/NAT counts as non-finite."""
    if kind == "f8":
        return _floats(rng, n, trial), False
    if kind == "f4":
        if trial % 5 == 3:  # 1e300 does not fit float32: large finite values instead
            return rng.standard_normal(n).astype(np.float32) * np.float32(1e30), False
        return _floats(rng, n, trial).astype(np.float32), False
    if kind == "f2":
        return (rng.standard_normal(n) * 100).astype(np.float16), False
    if kind == ">f8":
        return _floats(rng, n, trial).astype(">f8"), False
    if kind == "i8":
        return rng.integers(2**62 - 50, 2**62 + 50, n, dtype=np.int64), False
    if kind == "u8":
        return rng.integers(U64_TOP - 99, U64_TOP, n, dtype=np.uint64, endpoint=True), False
    if kind[0] in "iu":
        dt = np.dtype(kind)
        info = np.iinfo(dt)
        return rng.integers(info.min, info.max, n, dtype=dt, endpoint=True), False
    if kind == "bool":
        return rng.random(n) < 0.3, False
    if kind == "time":
        stamps = rng.integers(-(2**62), 2**62, n, dtype=np.int64)
        stamps[rng.random(n) < 0.1] = NAT
        if n > 128:
            stamps[64:128] = NAT  # a level-1 bucket without a finite value
        return stamps, True
    if kind == "M8":
        ns = rng.integers(1_500_000_000, 1_600_000_000, n, dtype=np.int64) * 10**9
        stamps = ns.view("M8[ns]").copy()
        stamps[rng.random(n) < 0.1] = np.datetime64("NaT", "ns")
        return stamps, True
    if kind.startswith(("c8", "c16")):
        z = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        z[rng.random(n) < 0.02] = complex(np.nan, 1.0)
        z[rng.random(n) < 0.01] = complex(np.inf, 0.0)
        return z.astype(np.complex64 if kind.startswith("c8") else np.complex128), False
    raise AssertionError(kind)


KINDS = [
    "f8", "f4", "f2", ">f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "bool", "time",
    "M8", *(f"c8 {s.value}" for s in SELECTORS), *(f"c16 {s.value}" for s in SELECTORS),
]  # fmt: skip


def _selector(kind: str) -> d.Selector:
    return d.Selector(kind.partition(" ")[2]) if " " in kind else d.Selector.VALUE


def _random_edges(rng: np.random.Generator, row0: int, n: int, most: int) -> NDArray[np.int64]:
    """Random non-decreasing edges inside ``[row0, row0 + n]``, with repeats (empty buckets)."""
    inner = rng.integers(row0, row0 + n + 1, int(rng.integers(0, most)))
    e = np.sort(np.concatenate([[row0, row0 + n], inner, inner[: len(inner) // 4]]))
    lo = int(rng.integers(0, len(e)))
    return e[: max(lo, 2)].astype(np.int64) if rng.random() < 0.3 else e.astype(np.int64)


def _good(rec: d.BucketRecords) -> NDArray[np.bool_]:
    return rec.imin >= 0


def _check_extremes(rec: d.BucketRecords, agg: Array, row0: int) -> None:
    """``values[imin] == vmin`` and ``values[imax] == vmax`` for buckets with a finite value."""
    g = _good(rec)
    assert np.array_equal(agg[rec.imin[g] - row0], rec.vmin[g])
    assert np.array_equal(agg[rec.imax[g] - row0], rec.vmax[g])


# ------------------------------------------------------------------------------ value kinds
@pytest.mark.parametrize(
    ("dtype", "want"),
    [
        ("f2", "f4"),
        ("f4", "f4"),
        ("f8", "f8"),
        (">f8", "f8"),
        (">i2", "i2"),
        ("u8", "u8"),
        ("i1", "i1"),
        ("?", "u1"),
        ("c8", "f4"),
        ("c16", "f8"),
        (">c16", "f8"),
        ("M8[ns]", "i8"),
        ("M8[D]", "i8"),
        ("m8[s]", "i8"),
    ],
)
def test_agg_dtype(dtype: str, want: str) -> None:
    got = d.agg_dtype(np.dtype(dtype))
    assert got == np.dtype(want)
    assert got.isnative
    for part in SELECTORS:
        assert d.agg_dtype(np.dtype(dtype), part) == got
    assert d.agg_dtype(got) == got  # idempotent


@pytest.mark.parametrize("dtype", ["U4", "S3", "O", "V8", [("a", "f8")], ("f8", (2,))])
def test_agg_dtype_refuses_what_has_no_numbers(dtype: Any) -> None:
    with pytest.raises(ValueError, match="aggregation"):
        d.agg_dtype(np.dtype(dtype))
    block = np.zeros(2, dtype=dtype)
    if block.ndim == 1:  # a subarray dtype dissolves into a 2-D float array
        with pytest.raises(ValueError, match="aggregation"):
            d.to_real(block)


def test_to_real_views_parts_and_byte_order() -> None:
    flags = np.array([True, False, True])
    as_u8 = d.to_real(flags)
    assert as_u8.dtype == np.uint8
    assert as_u8.tolist() == [1, 0, 1]
    assert np.shares_memory(as_u8, flags)
    dates = np.array(["2020-01-01", "NaT"], dtype="M8[D]")
    counts = d.to_real(dates)
    assert counts.dtype == np.int64
    assert counts.tolist() == [18262, NAT]
    assert np.shares_memory(counts, dates)
    big = np.array([1.5, -2.0], dtype=">f8")
    assert d.to_real(big).dtype == np.dtype("f8")
    assert d.to_real(big).tolist() == [1.5, -2.0]
    half = np.array([0.1, 65504.0], dtype=np.float16)
    assert np.array_equal(d.to_real(half), half.astype(np.float32))
    z = np.array([3 + 4j, -1j], dtype=np.complex64)
    assert d.to_real(z, d.Selector.ABS).tolist() == [5.0, 1.0]
    assert d.to_real(z, d.Selector.ABS).dtype == np.float32
    assert d.to_real(z).tolist() == [5.0, 1.0]  # VALUE on complex values: the magnitude
    assert d.to_real(z, d.Selector.REAL).tolist() == [3.0, -0.0]
    assert d.to_real(z, d.Selector.IMAG).tolist() == [4.0, -1.0]
    assert np.allclose(d.to_real(z, d.Selector.PHASE), [math.atan2(4, 3), -math.pi / 2])
    plain = np.arange(3.0)
    assert d.to_real(plain, d.Selector.ABS) is plain  # parts apply to complex values only


# ------------------------------------------------------------------------------ level arithmetic
def test_level_arithmetic() -> None:
    assert [d.level_bucket(lv) for lv in (1, 2, 3)] == [64, 4096, 262_144]
    with pytest.raises(ValueError, match="levels start at 1"):
        d.level_bucket(0)
    assert [d.level_count(n, 1) for n in (0, 1, 64, 65, 4097)] == [0, 1, 1, 2, 65]
    assert d.level_count(10**9, 2) == 244_141
    assert [d.top_level(n) for n in (0, 1, 4096, 4097, 262_144, 262_145)] == [1, 1, 1, 2, 2, 3]
    assert d.top_level(10**9) == 4  # 3,815 L3 records, 60 L4 records [SC17]
    assert d.top_level(2**63 - 1) == 10
    assert d.level_count(10**9, d.top_level(10**9)) <= d.TOP_RECORDS_MAX
    dts = [d.offset_dtype(lv) for lv in range(1, 8)]
    assert dts == [np.dtype(t) for t in ("u1", "u2", "u4", "u4", "u4", "u8", "u8")]
    for lv in range(1, 11):  # the offset b ("no finite value") fits
        assert d.level_bucket(lv) <= np.iinfo(d.offset_dtype(lv)).max
    f8 = np.dtype("f8")
    assert [d.record_nbytes(f8, lv) for lv in (1, 2, 3, 5, 6)] == [35, 38, 44, 44, 56]  # [DC11]
    assert d.record_nbytes(np.dtype("f4"), 1) == 19
    assert d.record_nbytes(np.dtype("i2"), 1) == 11
    assert d.record_nbytes(np.dtype("f2"), 1) == 19  # aggregated as float32
    assert d.level_nbytes(10**9, f8, 1) == 546_875_000  # 547 MB [DC11]
    assert d.level_nbytes(10**9, f8, 2) == 9_277_358
    assert d.level_nbytes(10**9, f8, 3) == 3_815 * 44


@pytest.mark.parametrize("total", [256 * MiB, 2 * GiB])
@pytest.mark.parametrize("columns", [1, 3, 9])
def test_ui_level_cap_and_ui_from_level(total: int, columns: int) -> None:
    """3.5: the cap per column counts every Y and an X column; ``Lui`` is the finest level whose
    whole array fits. 10**9 f8 points: L2 is 9.3 MB, so Lui = 3; 10**8: L2 0.93 MB [DC11]."""
    limit = MemoryBudget(total).limit(PLOT_BUFFERS)
    cap = d.ui_level_cap(columns, limit)
    assert cap == min(d.UI_LEVEL_MAX_BYTES, limit // (4 * columns))
    assert cap <= 8 * MiB
    f8 = np.dtype("f8")
    for n in (1, 10**5, 10**8, 10**9, 26_843_545_600):
        lui = d.ui_from_level(n, f8, cap)
        assert 1 <= lui <= d.top_level(n)
        if lui < d.top_level(n):
            assert d.level_nbytes(n, f8, lui) <= cap
        if lui > 1:
            assert d.level_nbytes(n, f8, lui - 1) > cap
    assert d.ui_from_level(10**9, f8, cap) == 3
    assert d.ui_from_level(10**5, f8, cap) == 1
    if cap >= 927_770:  # L2 of 10**8 points fits every cap but 9 columns at 256 MiB
        assert d.ui_from_level(10**8, f8, cap) == 2
    else:
        assert (total, columns) == (256 * MiB, 9)
        assert d.ui_from_level(10**8, f8, cap) == 3


def test_ui_level_cap_edges() -> None:
    assert d.ui_level_cap(1, 10**12) == d.UI_LEVEL_MAX_BYTES
    assert d.ui_level_cap(2, 0) == 0
    assert d.ui_from_level(10**9, np.dtype("f8"), 0) == d.top_level(10**9)  # nothing fits
    with pytest.raises(ValueError, match="at least one column"):
        d.ui_level_cap(0, 10**6)


# ------------------------------------------------------------------------------ records
def test_bucket_records_basics() -> None:
    values = np.array([np.nan, 3.0, 1.0, 1.0, np.inf, 2.0, np.nan, -np.inf, 7.0, 7.0])
    rec = d.aggregate(values, 100, np.array([100, 103, 106, 108, 110]))
    assert rec.n == 4
    assert rec.start.tolist() == [100, 103, 106, 108]
    assert rec.stop.tolist() == [103, 106, 108, 110]
    assert np.array_equal(rec.vmin, [1.0, 1.0, np.nan, 7.0], equal_nan=True)
    assert np.array_equal(rec.vmax, [3.0, 2.0, np.nan, 7.0], equal_nan=True)
    assert rec.imin.tolist() == [102, 103, -1, 108]
    assert rec.imax.tolist() == [101, 105, -1, 108]
    assert np.array_equal(rec.first, [np.nan, 1.0, np.nan, 7.0], equal_nan=True)
    assert np.array_equal(rec.last, [1.0, 2.0, -np.inf, 7.0], equal_nan=True)
    assert rec.nbad.tolist() == [1, 1, 2, 0]
    assert rec.nbytes == 4 * 9 * 8
    part = rec.take(1, 3)
    assert part.start.tolist() == [103, 106]
    assert np.shares_memory(part.vmin, rec.vmin)
    both = d.BucketRecords.concat([rec.take(0, 1), part])
    assert both.start.tolist() == [100, 103, 106]
    assert not np.shares_memory(both.vmin, rec.vmin)
    empty = d.BucketRecords.empty(np.dtype("f2"))
    assert empty.n == 0
    assert empty.vmin.dtype == np.dtype(np.float32)
    assert empty.imin.dtype == np.dtype(np.int64)
    with pytest.raises(ValueError, match="outside"):
        rec.take(3, 5)
    with pytest.raises(ValueError, match="nothing"):
        d.BucketRecords.concat([])
    with pytest.raises(ValueError, match="different dtypes"):
        d.BucketRecords.concat([rec, d.BucketRecords.empty(np.dtype("f4"))])
    z = np.zeros(2, np.int64)
    with pytest.raises(ValueError, match="shape"):
        d.BucketRecords(z, z, z, z, z, z, z, z, np.zeros(3, np.int64))


def test_aggregate_refuses_bad_edges() -> None:
    v = np.arange(10.0)
    assert d.aggregate(v, 0, np.array([5])).n == 0
    assert d.aggregate(v, 0, np.array([3, 3, 3])).n == 0
    assert d.aggregate(v, 0, np.array([0, 0, 5, 5, 10])).n == 2  # empty buckets left out
    with pytest.raises(ValueError, match="non-decreasing"):
        d.aggregate(v, 0, np.array([0, 5, 4]))
    with pytest.raises(ValueError, match="leave the rows"):
        d.aggregate(v, 0, np.array([0, 11]))
    with pytest.raises(ValueError, match="leave the rows"):
        d.aggregate(v, 5, np.array([4, 10]))
    with pytest.raises(ValueError, match="1-D"):
        d.aggregate(np.zeros((2, 2)), 0, np.array([0, 2]))
    with pytest.raises(ValueError, match="at least 1 row"):
        d.aggregate_uniform(v, 0, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_m4_keeps_each_buckets_min_and_max_exactly(kind: str) -> None:
    """PROMPT 7 [DC1]: ``vmin``/``vmax`` equal the finite min/max, ``imin``/``imax`` the first
    rows holding them, ``first``/``last`` bit for bit, ``nbad`` exact, NaN/NAT exactly for
    buckets without a finite value; for every size of 8.1.1, uniform buckets (against the
    ``fmin.reduceat`` oracle), random edges with empty buckets (against the per-bucket Python
    loop), and ``aggregate`` equal to ``aggregate_uniform`` on aligned edges."""
    sel = _selector(kind)
    base = kind.partition(" ")[0]
    for trial in range(TRIALS):
        rng = _rng(1, KINDS.index(kind), trial)
        n = SIZES[trial] if trial < len(SIZES) else int(rng.choice(SMALL_SIZES))
        raw, nat = _values(base, rng, n, trial)
        agg = d.to_real(raw, sel)
        assert agg.dtype == d.agg_dtype(raw.dtype, sel)
        bitwise = agg.dtype.kind == "f"
        # Uniform level-1 buckets from row 0.
        got = d.aggregate_uniform(agg, 0, 64)
        want = orc.reduceat_level(raw, 1, nat=nat, selector=sel.value)
        assert orc.compare_records(got, want, bitwise_first_last=bitwise) == [], (kind, n)
        assert got.vmin.dtype == agg.dtype
        _check_extremes(got, agg, 0)
        # Aligned edges: aggregate equals aggregate_uniform.
        row0 = int(rng.integers(0, 2**40)) * 64 + int(rng.integers(0, 64))
        uni = d.aggregate_uniform(agg, row0, 64)
        first_full = -(-row0 // 64) * 64
        edges = np.unique(
            np.clip(np.arange(first_full - 64, row0 + n + 64, 64), row0, row0 + n)
        ).astype(np.int64)
        assert orc.compare_records(d.aggregate(agg, row0, edges), uni) == []
        # Random edges (a few buckets: the Python oracle loops per bucket).
        sub = agg if n <= 4097 else agg[: int(rng.integers(1, 4097))]
        sub_raw = raw[: sub.shape[0]]
        edges = _random_edges(rng, row0, sub.shape[0], 60)
        got = d.aggregate(sub, row0, edges)
        want = orc.brute_m4(sub_raw, row0, edges, nat=nat, selector=sel.value)
        assert orc.compare_records(got, want, bitwise_first_last=bitwise) == [], (kind, edges)
        _check_extremes(got, sub, row0)


def test_m4_by_hand_signed_zero_ties_and_infinities() -> None:
    values = np.array([0.0, -0.0, 0.0, np.inf, -np.inf, 5.0, 5.0, -3.0, -3.0])
    rec = d.aggregate(values, 0, np.array([0, 3, 5, 9]))
    assert rec.imin.tolist() == [0, -1, 7]  # ties: the first row
    assert rec.imax.tolist() == [0, -1, 5]
    assert rec.nbad.tolist() == [0, 2, 0]
    assert math.copysign(1.0, float(rec.first[0])) == 1.0
    assert np.isinf(rec.first[1])
    assert np.isinf(rec.last[1])
    assert np.isnan(rec.vmin[1])
    assert np.isnan(rec.vmax[1])
    big = np.array([2**63 - 1, -(2**63) + 1, 2**62], dtype=np.int64)
    rec = d.aggregate(big, 7, np.array([7, 10]))
    assert (int(rec.vmin[0]), int(rec.vmax[0])) == (-(2**63) + 1, 2**63 - 1)
    assert (int(rec.imin[0]), int(rec.imax[0])) == (8, 7)
    top = np.array([U64_TOP, 2**63 + 5, U64_TOP - 1], dtype=np.uint64)
    rec = d.aggregate(top, 0, np.array([0, 3]))
    assert (int(rec.vmin[0]), int(rec.vmax[0])) == (2**63 + 5, U64_TOP)
    stamps = np.array([NAT, NAT, 5, NAT, 2**62], dtype=np.int64)
    rec = d.aggregate(stamps, 0, np.array([0, 2, 5]))
    assert rec.vmin.tolist() == [NAT, 5]
    assert rec.imin.tolist() == [-1, 2]
    assert rec.imax.tolist() == [-1, 4]
    assert rec.nbad.tolist() == [2, 1]


def test_m4_of_times_from_year_1_to_9999_and_scalars() -> None:
    """Times aggregate as int64 counts of their own unit, exact over 0001-01-01 .. 9999-12-31
    (no nanoseconds: a 9999 ``M8[s]`` value times 10**9 wraps in int64); a 0-d block is
    refused."""
    for unit in ("s", "D", "us"):
        dates = np.array(
            ["0001-01-01", "NaT", "9999-12-31", "1970-01-01", "1500-01-01", "NaT"],
            dtype=f"M8[{unit}]",
        )
        rec = d.aggregate(dates, 0, np.array([0, 3, 6]))
        want = orc.brute_m4(dates, 0, [0, 3, 6], nat=True)
        assert orc.compare_records(rec, want) == []
        assert int(rec.vmax[0]) == int(np.datetime64("9999-12-31", unit).astype(np.int64))
        assert int(rec.vmin[0]) == int(np.datetime64("0001-01-01", unit).astype(np.int64))
        pts = d.line_points(rec)
        assert bool(np.all(np.diff(pts.x) >= 0))
    fill = d.const_records(np.array([0, 5]), np.datetime64("9999-12-31", "D"), np.dtype("M8[s]"))
    assert int(fill.vmin[0]) == int(np.datetime64("9999-12-31", "s").astype(np.int64))
    with pytest.raises(ValueError, match="1-D"):
        d.aggregate(np.asarray(np.float64(3.0)), 0, np.array([0, 1]))
    with pytest.raises(ValueError, match="1-D"):
        d.aggregate_uniform(np.array(3.0), 0, 64)


def test_m4_with_strided_complex_parts_and_long_buckets() -> None:
    """The real part of complex values is a strided view; one bucket may hold every row."""
    rng = _rng(7)
    z = rng.standard_normal(10_000) + 1j * rng.standard_normal(10_000)
    part = d.to_real(z, d.Selector.REAL)
    assert not part.flags.c_contiguous
    rec = d.aggregate(part, 0, np.array([0, 3, 10_000]))
    want = orc.brute_m4(z, 0, [0, 3, 10_000], selector="real")
    assert orc.compare_records(rec, want) == []
    rec = d.aggregate_uniform(part, 5, 4096)
    want = orc.brute_m4(z, 5, [5, 4096, 8192, 10_005], selector="real")
    assert orc.compare_records(rec, want) == []


def test_m4_buckets_of_mixed_widths_use_size_classes() -> None:
    """Log-X-like buckets (1 row to 10**5 rows) and near-uniform pixel buckets agree with the
    oracle; widths of one size class are gathered together."""
    rng = _rng(8)
    n = 300_000
    values = np.cumsum(rng.standard_normal(n))
    values[rng.random(n) < 0.01] = np.nan
    edges = np.unique(np.round(np.geomspace(1, n, 400)).astype(np.int64))
    edges = np.concatenate([[0], edges]).astype(np.int64)
    rec = d.aggregate(values, 0, edges)
    want = orc.brute_m4(values, 0, edges)
    assert orc.compare_records(rec, want) == []
    pix = d.pixel_edges(0.0, float(n), d.PixelGrid(26.3, 1172.7), n)
    widths = np.diff(pix)[1:-1]  # the end buckets are cut at row 0 and row n
    assert widths.max() - widths.min() <= 1  # q or q + 1 rows
    rec = d.aggregate(values, 0, pix)
    assert orc.compare_records(rec, orc.brute_m4(values, 0, pix)) == []


# ------------------------------------------------------------------------------ edges
@pytest.mark.parametrize(
    ("start", "stop", "nbuckets"),
    [
        (0, 10, 3),
        (5, 5, 4),
        (7, 1_000_007, 1200),
        (0, 26_843_545_600, 7680),
        (0, 2**63 - 1, 1000),
        (-(2**40), 2**62, 4999),
        (3, 2**63 - 1 + 3 - 2**40, 2**20),
    ],
)
def test_even_edges_equal_python_ints(start: int, stop: int, nbuckets: int) -> None:
    """[DC9]: ``start + i*q + (i*r)//nb`` equals ``start + (i * n) // nb`` in Python ints."""
    got = d.even_edges(start, stop, nbuckets)
    assert got.dtype == np.int64
    assert got.tolist() == orc.even_edges_ref(start, stop, nbuckets)


def test_even_edges_exact_at_the_largest_counts() -> None:
    """n = 2**63 - 1 and nb = 2**31 - 1 (all edges would take 16 GiB): sampled edges, through
    the same formula, equal Python ints and never overflow."""
    rng = _rng(9)
    for start, stop in ((0, 2**63 - 1), (12_345, 2**63 - 1), (0, 2**62 + 17)):
        nb = 2**31 - 1
        i = np.unique(np.concatenate([[0, 1, nb - 1, nb], rng.integers(0, nb + 1, 4000)]))
        got = d._even_edges_at(start, stop, nb, i.astype(np.int64))
        n = stop - start
        assert got.tolist() == [start + (k * n) // nb for k in i.tolist()]


def test_even_edges_refusals() -> None:
    with pytest.raises(ValueError, match="nbuckets"):
        d.even_edges(0, 10, 0)
    with pytest.raises(ValueError, match="nbuckets"):
        d.even_edges(0, 10, 2**31)
    with pytest.raises(ValueError, match="cannot split"):
        d.even_edges(10, 0, 3)


GRIDS = [(58.0, 1141.0), (26.3, 1172.7), (0.0, 1200.0), (0.25, 3839.5), (1.5, 7680.0)]
VIEWS = [
    (0.0, 4097.0, 4097),
    (-37.5, 1000.25, 1000),
    (1.25e6, 3.5e6, 10**7),
    (0.0, 2.68e10, 26_843_545_600),
    (1.2e10, 1.2e10 + 977.0, 26_843_545_600),
    (2.68e10 - 64.0, 2.68e10 + 0.5, 26_843_545_600),
]


@pytest.mark.parametrize(("left", "width"), GRIDS)
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("view", VIEWS)
def test_pixel_edges_equal_brute_force(
    left: float, width: float, stride: int, view: tuple[float, float, int]
) -> None:
    """3.6 #2 [CS1]: boundaries bit for bit as the per-boundary Python formula, edges as the
    brute-force ones (fractional device positions, strides 1 and 2, n up to 2.68 x 10**10);
    only boundaries within 8 ulps of a row may round to the other side."""
    x0, x1, n = view
    grid = d.PixelGrid(left, width, stride)
    bounds = grid.boundaries(x0, x1)
    want_bounds = orc.brute_boundaries(x0, x1, left, width, stride=stride)
    assert bounds.tolist() == want_bounds
    assert grid.columns == len(want_bounds) - 1
    got = d.pixel_edges(x0, x1, grid, n)
    want = orc.brute_pixel_edges(x0, x1, left, width, n, stride=stride)
    assert got.dtype == np.int64
    assert got.tolist() == want.tolist()
    assert bool(np.all(np.diff(got) > 0))
    exact = orc.exact_pixel_edges(x0, x1, left, width, n, stride=stride)
    if not orc.boundary_ambiguity(x0, x1, left, width, stride=stride):
        assert got.tolist() == exact.tolist()


@pytest.mark.parametrize(("left", "width"), GRIDS[:3])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize(
    "view",
    [(0.0, 3.0, 1000), (0.0, 10.43, 26_843_545_600), (2.5, 7.25, 10**8), (300.0, 400.0, 10**9)],
)
def test_pixel_edges_under_log_x(
    left: float, width: float, stride: int, view: tuple[float, float, int]
) -> None:
    """Log X: the boundary values are ``10 ** v`` of the linear ones (``inf`` past the float
    range, clipped to n); edges equal the brute-force ones."""
    x0, x1, n = view
    grid = d.PixelGrid(left, width, stride, log_x=True)
    bounds = grid.boundaries(x0, x1)
    want = orc.brute_boundaries(x0, x1, left, width, stride=stride, log_x=True)
    for got_b, want_b in zip(bounds.tolist(), want, strict=True):
        assert got_b == want_b or math.isclose(got_b, want_b, rel_tol=4e-16)
    edges = d.pixel_edges(x0, x1, grid, n)
    ref = orc.brute_pixel_edges(x0, x1, left, width, n, stride=stride, log_x=True)
    if edges.tolist() != ref.tolist():  # only where 10**v lands within an ulp of a row
        near = [b for b in want if math.isfinite(b) and abs(b - round(b)) <= 4 * math.ulp(b)]
        assert near, (edges, ref)
        assert edges.shape == ref.shape
        assert int(np.abs(edges - ref).max()) <= 1


def test_pixel_grid_by_hand() -> None:
    grid = d.PixelGrid(0.0, 4.0)
    assert grid.boundaries(0.0, 10.0).tolist() == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert d.pixel_edges(0.0, 10.0, grid, 10).tolist() == [0, 3, 5, 8, 10]
    assert d.PixelGrid(0.5, 4.0).columns == 5  # partial columns at both ends
    assert d.PixelGrid(0.0, 8.0, stride=2).boundaries(0.0, 8.0).tolist() == [0, 2, 4, 6, 8]
    log = d.PixelGrid(0.0, 3.0, log_x=True)
    assert log.boundaries(0.0, 3.0).tolist() == [1.0, 10.0, 100.0, 1000.0]
    assert d.pixel_edges(0.0, 3.0, log, 500).tolist() == [1, 10, 100, 500]
    assert d.PixelGrid(0.0, 1.0, log_x=True).boundaries(300.0, 400.0)[-1] == math.inf
    # A span beyond the float range is computed at half scale: finite, increasing boundaries.
    wide = d.PixelGrid(0.0, 4.0).boundaries(-1.5e308, 1.5e308)
    assert bool(np.all(np.isfinite(wide)))
    assert wide[0] == -1.5e308
    assert wide[-1] == 1.5e308
    assert bool(np.all(np.diff(wide) > 0))
    # A grid of zero width (not laid out) paints nothing.
    flat = d.PixelGrid(10.0, 0.0)
    assert flat.columns == 0
    assert d.pixel_edges(0.0, 1.0, flat, 10).shape == (0,)
    assert d.pixel_edges_by_x(np.arange(4.0), 0, 0.0, 1.0, flat).shape == (0,)
    with pytest.raises(ValueError, match="stride"):
        d.PixelGrid(0.0, 10.0, stride=0)
    with pytest.raises(ValueError, match="finite"):
        d.PixelGrid(math.nan, 10.0)
    with pytest.raises(ValueError, match="finite"):
        d.PixelGrid(0.0, math.inf)
    assert d.PixelGrid(0.5, 2.0**20 - 1.0).columns == 2**20  # the largest grid accepted
    with pytest.raises(ValueError, match="columns"):
        d.PixelGrid(0.0, 1e12)  # a broken mapping cannot allocate without bound
    assert d.PixelGrid(0.0, 2.0**21, stride=2).columns == 2**20
    with pytest.raises(ValueError, match="x0 <= x1"):
        d.pixel_edges(2.0, 1.0, grid, 10)
    with pytest.raises(ValueError, match="x0 <= x1"):
        d.pixel_edges(math.nan, 1.0, grid, 10)


def test_pixel_grid_is_a_plain_value() -> None:
    import pickle

    grid = d.PixelGrid(58.0, 1141.0, 2, log_x=True)
    assert pickle.loads(pickle.dumps(grid)) == grid  # noqa: S301
    assert grid == d.PixelGrid(58.0, 1141.0, 2, True)
    assert grid != d.PixelGrid(58.0, 1141.0, 1, True)
    assert hash(grid) == hash(d.PixelGrid(58.0, 1141.0, 2, log_x=True))


X_SHAPES = ["clean", "ties", "nan gaps", "nan start", "nan end", "inf", "int64 ns"]


def _x_column(shape: str, rng: np.random.Generator, n: int) -> tuple[Array, bool]:
    x: Array
    if shape == "int64 ns":
        x = 1_577_836_800 * 10**9 + np.cumsum(rng.integers(0, 2_000, n)).astype(np.int64)
        x[rng.random(n) < 0.1] = NAT
        x[:3] = NAT
        return x, True
    x = np.cumsum(rng.uniform(0.0, 2.0, n)).astype(np.float64)
    if shape == "ties":
        x = np.floor(x / 5.0) * 5.0
    if shape == "nan gaps":
        x[rng.random(n) < 0.2] = np.nan
        x[n // 4 : n // 3] = np.nan
    if shape == "nan start":
        x[: n // 20 + 1] = np.nan
    if shape == "nan end":
        x[-(n // 20 + 1) :] = np.nan
    if shape == "inf" and n > 3:
        x[[3, n // 2]] = np.inf
    return x, False


@pytest.mark.parametrize("decreasing", [False, True])
@pytest.mark.parametrize("shape", X_SHAPES)
def test_pixel_edges_by_x_equal_brute_force(shape: str, decreasing: bool) -> None:
    """[DC20][CS3]: every row with a finite X lands in the bucket whose boundaries enclose its
    value (``brute_x_buckets`` over Python numbers, int64 timestamps exactly), for 7 X shapes
    increasing and decreasing, linear and log grids at fractional device positions."""
    for trial in range(TRIALS):
        rng = _rng(2, X_SHAPES.index(shape), int(decreasing), trial)
        n = int(rng.integers(2, 400))
        x, nat = _x_column(shape, rng, n)
        if decreasing:
            x = x[::-1].copy()
        finite = ~orc.nonfinite(x, nat=nat)
        if not finite.any():
            continue
        fin = x[finite]
        lo, hi = float(fin.min()), float(fin.max())
        log_x = trial % 4 == 3 and shape != "int64 ns" and hi > 0
        span = max(hi - lo, 1.0)
        x0 = lo - span * float(rng.uniform(-0.2, 0.3))
        x1 = hi + span * float(rng.uniform(-0.3, 0.2))
        if x1 <= x0:
            x1 = x0 + span
        if log_x:  # plot x is log10 of the value; the values here are positive
            x0, x1 = math.log10(max(lo, 1e-3) * 0.9), math.log10(hi * 1.1)
        grid = d.PixelGrid(float(rng.uniform(0, 60)), float(rng.uniform(5, 300)), 1, log_x)
        row0 = int(rng.integers(0, 2**40))
        given = decreasing if trial % 2 else None  # a known direction, or detected
        edges = d.pixel_edges_by_x(x, row0, x0, x1, grid, decreasing=given)
        bounds = grid.boundaries(x0, x1).tolist()
        flat = bool(np.all(fin == fin[0]))  # detection treats a constant block as increasing
        reversed_labels = decreasing and not (given is None and flat)
        assert edges.dtype == np.int64
        assert edges.shape == (len(bounds),)
        assert bool(np.all(np.diff(edges) >= 0))
        assert int(edges[0]) >= row0
        assert int(edges[-1]) <= row0 + n
        want = orc.brute_x_buckets(x, bounds, nat=nat)
        rows = np.flatnonzero(finite)
        got = orc.buckets_of_rows(edges - row0, rows)
        k = len(bounds) - 1
        ref = (k - 1 - want[rows]) if reversed_labels else want[rows]
        assert got.tolist() == ref.tolist(), (shape, decreasing, trial)


def test_pixel_edges_by_x_edge_cases() -> None:
    grid = d.PixelGrid(0.0, 4.0)
    assert d.pixel_edges_by_x(np.full(5, np.nan), 10, 0.0, 4.0, grid).tolist() == [10] * 5
    assert d.pixel_edges_by_x(np.empty(0), 3, 0.0, 4.0, grid).tolist() == [3] * 5
    # Integer X compared exactly against float boundaries: the boundaries 2**53 + 1 and
    # 2**53 + 3 round to 2**53 and 2**53 + 4 in float64, and 2**53 + 1 lies above 2**53.
    x = np.array([2**53 - 1, 2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64)
    edges = d.pixel_edges_by_x(x, 0, 2.0**53, 2.0**53 + 4.0, grid)
    assert grid.boundaries(2.0**53, 2.0**53 + 4.0).tolist() == [
        2.0**53,
        2.0**53,
        2.0**53 + 2,
        2.0**53 + 4,
        2.0**53 + 4,
    ]
    assert edges.tolist() == [1, 1, 3, 4, 4]
    assert d.pixel_edges_by_x(x[::-1].copy(), 0, 2.0**53, 2.0**53 + 4.0, grid).tolist() == [
        0,
        0,
        1,
        3,
        3,
    ]
    # The direction can be given: a constant block of a decreasing column is labelled reversed.
    flat = np.full(3, 2.0)
    assert d.pixel_edges_by_x(flat, 0, 0.0, 4.0, grid).tolist() == [0, 0, 0, 3, 3]
    assert d.pixel_edges_by_x(flat, 0, 0.0, 4.0, grid, decreasing=True).tolist() == [0, 0, 3, 3, 3]
    u = np.array([2**63, 2**64 - 2, 2**64 - 1], dtype=np.uint64)
    edges = d.pixel_edges_by_x(u, 0, 0.0, 2.0**64 * 4, grid)
    assert edges.tolist() == [0, 3, 3, 3, 3]
    flags = np.array([True, True, False])  # bool X aggregates as uint8; this one decreases
    assert d.pixel_edges_by_x(flags, 0, 0.0, 4.0, grid).tolist() == [0, 0, 0, 2, 3]
    assert d.pixel_edges_by_x(flags[::-1], 0, 0.0, 4.0, grid).tolist() == [0, 1, 3, 3, 3]
    with pytest.raises(ValueError, match="1-D"):
        d.pixel_edges_by_x(np.zeros((2, 2)), 0, 0.0, 1.0, grid)
    with pytest.raises(ValueError, match="no boundaries"):
        d.pixel_edges_by_x(np.arange(3.0), 0, math.nan, 1.0, grid)


@pytest.mark.parametrize("carry", [None, 0.5])
def test_fill_forward_equals_brute_force(carry: float | None) -> None:
    for trial in range(TRIALS):
        rng = _rng(3, int(carry is None), trial)
        n = int(rng.integers(0, 300))
        x = rng.standard_normal(n)
        x[rng.random(n) < float(rng.uniform(0, 1))] = np.nan
        x[rng.random(n) < 0.05] = np.inf
        x[rng.random(n) < 0.05] = -np.inf
        got = d.fill_forward(x, carry)
        want = orc.brute_fill_forward(x, carry)
        assert np.array_equal(got, want, equal_nan=True)
        stamps = rng.integers(0, 10**18, n, dtype=np.int64)
        stamps[rng.random(n) < 0.3] = NAT
        c = None if carry is None else 7
        assert (
            d.fill_forward(stamps, c).tolist()
            == orc.brute_fill_forward(stamps, c, nat=True).tolist()
        )


def test_fill_forward_copies_only_when_needed() -> None:
    clean = np.arange(5.0)
    assert d.fill_forward(clean) is clean
    ints = np.array([1, NAT + 1, 3], dtype=np.int64)
    assert d.fill_forward(ints) is ints
    small = np.array([3, -128], dtype=np.int8)  # only int64 has a NaT code
    assert d.fill_forward(small) is small
    empty = np.array([np.nan, np.nan])
    assert d.fill_forward(empty) is empty
    assert d.fill_forward(empty, 7.0).tolist() == [7.0, 7.0]
    x = np.array([np.nan, 1.0, np.nan, np.inf, 3.0, np.nan])
    assert d.fill_forward(x).tolist() == [1.0, 1.0, 1.0, 1.0, 3.0, 3.0]
    assert d.fill_forward(x, 0.5).tolist() == [0.5, 1.0, 1.0, 1.0, 3.0, 3.0]
    assert np.isnan(x[0])  # the input is untouched


def test_fill_forward_across_its_running_maximum_slices() -> None:
    """The running maximum runs in slices of GIL_CALL_MAX (rule 29); the fill crosses them."""
    n = 3 * d.GIL_CALL_MAX + 17
    x = np.full(n, np.nan)
    x[5] = 1.0
    x[d.GIL_CALL_MAX + 3] = 2.0
    got = d.fill_forward(x)
    assert got[: d.GIL_CALL_MAX + 3].tolist() == [1.0] * (d.GIL_CALL_MAX + 3)
    assert bool(np.all(got[d.GIL_CALL_MAX + 3 :] == 2.0))


def _snap_ref(e: int, boundaries: list[int]) -> int:
    """The nearest of ``boundaries`` (sorted, from 0 to n) to ``e`` clipped; ties: the later."""
    e = min(max(e, boundaries[0]), boundaries[-1])
    i = bisect.bisect_left(boundaries, e)
    near = boundaries[max(0, i - 1) : i + 1]
    return min(near, key=lambda c: (abs(c - e), -c))


def test_snap_edges() -> None:
    assert d.snap_edges(np.array([0, 31, 32, 33, 64, 100, 980]), 64, 980).tolist() == [
        0, 64, 128, 980
    ]  # fmt: skip
    assert d.snap_edges(np.array([0, 950, 979]), 64, 980).tolist() == [0, 960, 980]
    assert d.snap_edges(np.array([-5, 2000]), 64, 100).tolist() == [0, 100]
    assert d.snap_edges(np.array([0, 10]), 64, 10).tolist() == [0, 10]
    assert d.snap_edges(np.array([0, 0]), 64, 0).tolist() == [0]
    with pytest.raises(ValueError, match="at least 1 row"):
        d.snap_edges(np.array([1]), 0, 10)
    rng = _rng(4)
    for _ in range(TRIALS):
        b = int(rng.choice([1, 3, 64, 4096]))
        n = int(rng.integers(0, 20_000))
        e = np.sort(rng.integers(-10, n + 10, int(rng.integers(1, 30))))
        got = d.snap_edges(e, b, n).tolist()
        boundaries = sorted({*range(0, n, b), n})
        want = [_snap_ref(int(v), boundaries) for v in e.tolist()]
        assert got == [v for i, v in enumerate(want) if i == 0 or v != want[i - 1]]
    huge = 2**63 - 1
    assert d.snap_edges(np.array([huge - 5, huge]), d.level_bucket(10), huge).tolist() == [huge]


# ------------------------------------------------------------------------------ constant runs
@pytest.mark.parametrize(
    ("value", "dtype", "nat"),
    [
        (-2.0, "f8", False),
        (np.float32(9.97e36), "f4", False),
        (np.nan, "f8", False),
        (np.inf, "f8", False),
        (-3, "i2", False),
        (U64_TOP, "u8", False),
        (NAT, "i8", True),
        (np.datetime64("2020-01-01", "s"), "M8[s]", True),
        (np.datetime64("NaT", "s"), "M8[s]", True),
        (True, "?", False),
        (np.float16(1.5), "f2", False),
    ],
)
def test_const_records_equal_materialised_data(value: object, dtype: str, nat: bool) -> None:
    rng = _rng(5)
    for _ in range(20):
        row0 = int(rng.integers(0, 10**12))
        n = int(rng.integers(1, 3000))
        edges = _random_edges(rng, row0, n, 40)
        got = d.const_records(edges, value, np.dtype(dtype))
        full = np.full(n, value, dtype=np.dtype(dtype))
        want = orc.brute_m4(full, row0, edges, nat=nat)
        assert orc.compare_records(got, want) == [], (value, dtype)
    assert d.const_records(np.array([4]), value, np.dtype(dtype)).n == 0


def test_const_records_refusals_and_complex_fill() -> None:
    with pytest.raises(ValueError, match="undefined"):
        d.const_records(np.array([0, 4]), None, np.dtype("f8"))
    with pytest.raises(ValueError, match="not an integer"):
        d.const_records(np.array([0, 4]), np.nan, np.dtype("i4"))
    with pytest.raises(ValueError, match="outside"):
        d.const_records(np.array([0, 4]), -1, np.dtype("u1"))
    with pytest.raises(ValueError, match="one value"):
        d.const_records(np.array([0, 4]), [1.0, 2.0], np.dtype("f8"))
    with pytest.raises(ValueError, match="non-decreasing"):
        d.const_records(np.array([4, 0]), 1.0, np.dtype("f8"))
    rec = d.const_records(np.array([0, 4]), np.complex64(3 + 4j), np.dtype("c8"))
    assert rec.vmin.dtype == np.float32
    assert rec.vmin.tolist() == [5.0]  # a complex fill aggregates as its magnitude


# ------------------------------------------------------------------------------ merging
def _cut_buckets(
    rng: np.random.Generator, edges: NDArray[np.int64], pieces: int
) -> list[NDArray[np.int64]]:
    """For each bucket, ``pieces + 1`` cut points from start to stop (every piece non-empty)."""
    cuts = []
    for s, t in itertools.pairwise(edges.tolist()):
        inner = np.sort(rng.choice(np.arange(s + 1, t), pieces - 1, replace=False))
        cuts.append(np.concatenate([[s], inner, [t]]).astype(np.int64))
    return cuts


@pytest.mark.parametrize("kind", ["f8", "time", "u8", "f4"])
def test_merge_pieces_equals_brute_force_in_any_order(kind: str) -> None:
    """[DC13]: pieces of the same buckets merge to the records of their union in any order, and
    the merge is associative; an all-NaN piece never replaces a stored extreme [TS2]."""
    for trial in range(TRIALS):
        rng = _rng(6, ["f8", "time", "u8", "f4"].index(kind), trial)
        nb = int(rng.integers(1, 30))
        widths = rng.integers(3, 40, nb)
        row0 = int(rng.integers(0, 2**40))
        edges = (row0 + np.concatenate([[0], np.cumsum(widths)])).astype(np.int64)
        n = int(edges[-1] - row0)
        raw, nat = _values(kind, rng, n, trial)
        agg = d.to_real(raw)
        cuts = _cut_buckets(rng, edges, 3)
        # one record set per piece index: piece k of every bucket
        parts = []
        for k in range(3):
            starts = np.array([c[k] for c in cuts], dtype=np.int64)
            stops = np.array([c[k + 1] for c in cuts], dtype=np.int64)
            recs = [
                d.aggregate(agg[s - row0 : t - row0], int(s), np.array([s, t]))
                for s, t in zip(starts.tolist(), stops.tolist(), strict=True)
            ]
            parts.append(d.BucketRecords.concat(recs))
        a, b, c = parts
        if kind == "f8" and trial % 2 == 0:  # the later piece all-NaN after a finite one [TS2]
            nan_vals = np.full(n, np.nan)
            c = d.BucketRecords.concat(
                [
                    d.aggregate(nan_vals[s - row0 : t - row0], int(s), np.array([s, t]))
                    for s, t in zip([x[2] for x in cuts], [x[3] for x in cuts], strict=True)
                ]
            )
            for x in cuts:
                agg[int(x[2]) - row0 : int(x[3]) - row0] = np.nan
            raw = agg
        want = orc.brute_m4(raw, row0, edges, nat=nat)
        orders = [
            d.merge_pieces(d.merge_pieces(a, b), c),
            d.merge_pieces(a, d.merge_pieces(b, c)),
            d.merge_pieces(d.merge_pieces(c, a), b),
            d.merge_pieces(b, d.merge_pieces(c, a)),
        ]
        for got in orders:
            assert orc.compare_records(got, want) == [], (kind, trial)


def test_merge_pieces_refusals() -> None:
    a = d.aggregate(np.arange(4.0), 0, np.array([0, 2, 4]))
    with pytest.raises(ValueError, match="cannot merge"):
        d.merge_pieces(a, a.take(0, 1))
    b = d.aggregate(np.arange(4.0, dtype=np.float32), 0, np.array([0, 2, 4]))
    with pytest.raises(ValueError, match="cannot merge"):
        d.merge_pieces(a, b)


@pytest.mark.parametrize("kind", ["f8", "time", "i8", "bool"])
def test_merge_groups_equals_brute_force(kind: str) -> None:
    for trial in range(TRIALS):
        rng = _rng(7, ["f8", "time", "i8", "bool"].index(kind), trial)
        n = int(rng.integers(1, 5000))
        raw, nat = _values(kind, rng, n, trial)
        agg = d.to_real(raw)
        fine = _random_edges(rng, 0, n, 200)
        fine = np.unique(fine)
        rec = d.aggregate(agg, 0, fine)
        offsets = np.unique(np.concatenate([[0, rec.n], rng.integers(0, rec.n + 1, 20)]))
        offsets = np.sort(np.concatenate([offsets, offsets[:2]]))  # empty groups too
        got = d.merge_groups(rec, offsets)
        group_edges = np.unique(np.concatenate([fine[offsets[offsets < rec.n]], [fine[-1]]]))
        want = orc.brute_m4(raw, 0, group_edges, nat=nat)
        assert orc.compare_records(got, want) == [], (kind, trial)
    with pytest.raises(ValueError, match="offsets"):
        d.merge_groups(rec, np.array([0, rec.n + 1]))
    assert d.merge_groups(rec, np.array([0])).n == 0


# ------------------------------------------------------------------------------ the accumulator
CHUNK_SIZES = (1, 63, 64, 65, 65_536, 125_000)


@pytest.mark.parametrize("kind", ["f8", "time", "u8"])
def test_streamed_m4_accumulator_equals_one_shot(kind: str) -> None:
    """[TS2]: an M4Accumulator fed chunk by chunk (sizes around 1, 63, 64, 65, 65,536 and
    125,000 rows, cut at random places, at most 2,000 chunks, some fed as constant runs) equals
    the one-shot M4, including an all-NaN chunk arriving after a finite one in the same
    bucket."""
    for trial in range(TRIALS):
        rng = _rng(8, ["f8", "time", "u8"].index(kind), trial)
        size = CHUNK_SIZES[trial % len(CHUNK_SIZES)]
        most = min(2000, max(2, 400_000 // size))
        chunks = int(math.exp(rng.uniform(0.0, math.log(most))))  # log-uniform, up to the cap
        if trial < len(CHUNK_SIZES):
            chunks = most  # every size once at its cap of chunks
        lengths = np.maximum(1, rng.integers(size // 2, size * 3 // 2 + 1, chunks))
        n = int(lengths.sum())
        raw, nat = _values(kind, rng, n, trial)
        agg = np.array(d.to_real(raw))
        row0 = int(rng.integers(0, 2**40))
        cols = int(rng.integers(1, 2000))
        edges = d.even_edges(row0, row0 + n, cols)
        acc = d.M4Accumulator(edges, agg.dtype)
        pos = 0
        for i, length in enumerate(lengths.tolist()):
            piece = agg[pos : pos + length]
            if kind == "f8" and i % 3 == 2:
                piece[:] = np.nan  # a later all-NaN piece
            if i % 7 == 5:  # a constant run, fed by arithmetic
                piece[:] = piece[0]
                acc.feed_constant(row0 + pos, length, piece[0])
            else:
                acc.feed(row0 + pos, piece)
            pos += length
        got = acc.result()
        want = orc.brute_m4(agg, row0, edges, nat=nat) if edges.shape[0] < 400 else None
        if want is None:
            want_rec = d.aggregate(agg, row0, edges)
            assert orc.compare_records(got, want_rec) == []
            check = rng.integers(0, max(1, got.n), 5)
            for j in check.tolist():
                s, t = int(got.start[j]), int(got.stop[j])
                one = orc.brute_m4(agg[s - row0 : t - row0], s, [s, t], nat=nat)
                assert orc.compare_records(got.take(j, j + 1), one) == []
        else:
            assert orc.compare_records(got, want) == [], (kind, trial)


def test_m4_accumulator_gaps_order_and_outside_rows() -> None:
    edges = np.array([10, 20, 30, 40, 40, 50])
    acc = d.M4Accumulator(edges, np.dtype("f8"))
    acc.feed(0, np.arange(15.0))  # rows 0-9 are outside the edges
    acc.feed_constant(22, 3, 7.5)  # rows 15-21 never fed
    acc.feed(45, np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0]))  # rows 50-51 outside
    rec = acc.result()
    assert rec.start.tolist() == [10, 22, 45]  # each record covers the rows fed into it
    assert rec.stop.tolist() == [15, 25, 50]
    assert rec.vmin.tolist() == [10.0, 7.5, 1.0]
    assert rec.imin.tolist() == [10, 22, 46]
    assert rec.nbad.tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match="cannot follow"):
        acc.feed(40, np.zeros(2))
    with pytest.raises(ValueError, match="cannot feed"):
        d.M4Accumulator(edges, np.dtype("f8")).feed(0, np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="non-decreasing"):
        d.M4Accumulator(np.array([3, 1]), np.dtype("f8"))
    with pytest.raises(ValueError, match="at least 0"):
        acc.feed_constant(60, -1, 1.0)
    assert d.M4Accumulator(np.array([5]), np.dtype("f8")).result().n == 0


# ------------------------------------------------------------------------------ line points
def _rows_of_buckets(rec: d.BucketRecords, rows: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.searchsorted(rec.start, rows, side="right") - 1


@pytest.mark.parametrize("kind", ["f8", "time", "u8", "f4"])
def test_line_points(kind: str) -> None:
    """[DC10]: 4 points per bucket in row order plus a NaN marker after every bucket with a
    non-finite value inside; x non-decreasing; NaN y exactly in buckets with ``nbad > 0``; every
    finite y is the value stored at its row."""
    for trial in range(TRIALS):
        rng = _rng(9, ["f8", "time", "u8", "f4"].index(kind), trial)
        n = int(rng.integers(1, 3000))
        raw, _ = _values(kind, rng, n, trial)
        agg = d.to_real(raw)
        row0 = int(rng.integers(0, 2**40))
        rec = d.aggregate(agg, row0, _random_edges(rng, row0, n, 80))
        pts = d.line_points(rec)
        if agg.dtype.kind == "f" or agg.dtype == np.int64:
            inner_bad = rec.nbad > orc.nonfinite(rec.first, nat=True).astype(
                np.int64
            ) + orc.nonfinite(rec.last, nat=True).astype(np.int64)
        else:
            inner_bad = np.zeros(rec.n, dtype=bool)
        assert pts.x.shape == (4 * rec.n + int(inner_bad.sum()),)
        assert pts.x.dtype == np.float64
        assert pts.y.dtype == np.float64
        assert pts.rows.dtype == np.int64
        assert pts.values.dtype == agg.dtype
        assert bool(np.all(np.diff(pts.x) >= 0))
        assert bool(np.all(pts.x_exact))
        assert np.array_equal(pts.x, pts.rows.astype(np.float64))
        assert pts.nbytes <= 33 * pts.x.shape[0]
        for arr in (pts.x, pts.y, pts.rows, pts.values, pts.x_exact):  # owned (3.8)
            assert arr.flags.owndata
            assert arr.flags.c_contiguous
        bucket = _rows_of_buckets(rec, pts.rows)
        has_nan = np.zeros(rec.n, dtype=bool)
        has_nan[bucket[np.isnan(pts.y)]] = True
        assert np.array_equal(has_nan, rec.nbad > 0)
        finite = ~np.isnan(pts.y)
        stored = agg[pts.rows[finite] - row0]
        assert np.array_equal(pts.y[finite], stored.astype(np.float64))
        assert np.array_equal(pts.values[finite], stored)
        # Each bucket: first at start, last at stop - 1, extremes in row order between.
        per = np.split(pts.rows, np.flatnonzero(np.diff(bucket)) + 1) if rec.n else []
        assert len(per) == rec.n
        for j, rows in enumerate(per):
            assert rows[0] == rec.start[j]
            assert rows[3] == rec.stop[j] - 1
            assert rows[1] <= rows[2]
            assert len(rows) == 4 + int(inner_bad[j])
        plain = d.line_points(rec, gap_marker=False)
        assert plain.x.shape == (4 * rec.n,)


def test_line_points_by_hand_and_with_x_and_y_maps() -> None:
    values = np.array([1.0, 5.0, np.nan, -2.0, 3.0, np.nan, np.nan, np.nan, 4.0])
    rec = d.aggregate(values, 0, np.array([0, 5, 8, 9]))
    pts = d.line_points(rec)
    # Bucket 0: first 1 (row 0), max 5 (row 1) before min -2 (row 3), last 3 (row 4), a marker
    # for the NaN inside; bucket 1 has no finite value (3 NaN, a marker); bucket 2 one row.
    assert pts.rows.tolist() == [0, 1, 3, 4, 4, 5, 5, 5, 7, 7, 8, 8, 8, 8]
    nan = np.nan
    want_y = [1.0, 5.0, -2.0, 3.0, nan, nan, nan, nan, nan, nan, 4.0, 4.0, 4.0, 4.0]
    assert np.array_equal(pts.y, want_y, equal_nan=True)
    inf = d.line_points(d.aggregate(np.array([np.inf, 1.0, -np.inf]), 0, np.array([0, 3])))
    assert np.array_equal(inf.y, [nan, 1.0, 1.0, nan], equal_nan=True)  # ±Inf break the line
    assert inf.values[0] == np.inf
    assert d.line_points(d.BucketRecords.empty(np.dtype("f8"))).x.shape == (0,)
    stamps = np.array([NAT, 5, NAT, 9], dtype=np.int64)
    pts = d.line_points(d.aggregate(stamps, 0, np.array([0, 4])))
    assert np.isnan(pts.y[0])  # the default y maps NAT to NaN
    assert pts.y.tolist()[1:4] == [5.0, 9.0, 9.0]
    assert np.isnan(pts.y[4])  # a NaT inside the bucket: a marker

    # An X column on levels: first/last x stored (exact), extremes interpolated (not exact).
    def x_of_rows(rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        x = (100.0 + 2.0 * rows).astype(np.float64)
        exact = np.isin(rows, [0, 4, 5, 7, 8])
        return x, exact

    pts = d.line_points(rec, x_of_rows=x_of_rows, y_of_values=lambda v: v * 10.0)
    assert pts.x.tolist()[:4] == [100.0, 102.0, 106.0, 108.0]
    assert pts.x_exact.tolist()[:4] == [True, False, False, True]
    assert pts.y.tolist()[:4] == [10.0, 50.0, -20.0, 30.0]
    assert np.isnan(pts.y[5:10]).all()  # forced NaN where the bucket has no finite value
    with pytest.raises(ValueError, match="one value per point"):
        d.line_points(rec, x_of_rows=lambda r: (np.zeros(1), np.ones(1, dtype=bool)))  # noqa: ARG005


def test_line_points_interpolated_x_on_levels() -> None:
    """DC20 / 4.1.1: on levels, a point's x is its own row's X value for the first and last of
    each bucket (exact) and interpolated between them for the extremes (``x_exact`` False)."""
    rng = _rng(10)
    n = 64 * 40
    xcol = np.cumsum(rng.uniform(0.1, 1.0, n))
    y = np.cumsum(rng.standard_normal(n))
    yrec = d.aggregate_uniform(y, 0, 64)
    xrec = d.aggregate_uniform(xcol, 0, 64)

    def x_of_rows(rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        j = rows // 64
        s = xrec.start[j]
        t = xrec.stop[j] - 1
        exact = (rows == s) | (rows == t)
        frac = (rows - s) / np.maximum(t - s, 1)
        x = xrec.first[j] + frac * (xrec.last[j] - xrec.first[j])
        x[rows == s] = xrec.first[j][rows == s]
        x[rows == t] = xrec.last[j][rows == t]
        return x, exact

    pts = d.line_points(yrec, x_of_rows=x_of_rows)
    assert bool(np.all(np.diff(pts.x) >= 0))
    firsts = pts.rows == yrec.start[pts.rows // 64]
    lasts = pts.rows == yrec.stop[pts.rows // 64] - 1
    assert bool(np.all(pts.x_exact[firsts | lasts]))
    assert not bool(np.any(pts.x_exact[~(firsts | lasts)]))
    assert np.array_equal(pts.x[firsts | lasts], xcol[pts.rows[firsts | lasts]])


# ------------------------------------------------------------------------------ level buffers
def _level(n: int, values: Array, level: int) -> d.PyramidLevel:
    b = d.level_bucket(level)
    rec = d.aggregate_uniform(values, 0, b)
    return d.PyramidLevel.from_records(level, n, 0, rec)


def test_pyramid_level_records_round_trip() -> None:
    rng = _rng(11)
    n = 64 * 50 + 13
    values = rng.standard_normal(n)
    values[64:128] = np.nan
    rec = d.aggregate_uniform(values, 0, 64)
    lv = d.PyramidLevel.from_records(1, n, 0, rec)
    assert (lv.bucket, lv.count, lv.rows) == (64, 51, (0, n))
    assert lv.imin_off.dtype == np.uint8
    assert int(lv.imin_off[1]) == 64  # "no finite value"
    assert lv.nbytes == 51 * 35
    assert orc.compare_records(lv.records(0, 51), rec) == []
    part = lv.records(10, 20)
    assert orc.compare_records(part, rec.take(10, 20)) == []
    window = d.PyramidLevel.from_records(1, n, 10, rec.take(10, 20))
    assert window.rows == (640, 1280)
    assert orc.compare_records(window.records(12, 15), rec.take(12, 15)) == []
    with pytest.raises(ValueError, match="outside"):
        window.records(5, 12)
    with pytest.raises(ValueError, match="not the buckets"):
        d.PyramidLevel.from_records(1, n, 11, rec.take(10, 20))
    with pytest.raises(ValueError, match="outside"):
        d.PyramidLevel.from_records(1, n, 45, rec.take(0, 10))
    z = np.zeros(2)
    with pytest.raises(ValueError, match="shape"):
        d.PyramidLevel(1, n, 0, z, z, z, z, z, z, np.zeros(3, np.uint8))


def test_level_buffer_append_reset_view_and_adoption() -> None:
    rng = _rng(12)
    n = 64 * 30 + 5
    values = rng.standard_normal(n)
    whole = _level(n, values, 1)
    buf = d.LevelBuffer(1, n, np.dtype("f8"))
    assert (buf.level, buf.n, buf.capacity, buf.filled) == (1, n, 31, 0)
    assert buf.nbytes == 31 * 35
    rec = whole.records(0, 31)
    buf.append(d.PyramidLevel.from_records(1, n, 0, rec.take(0, 10)))
    buf.append(d.PyramidLevel.from_records(1, n, 10, rec.take(10, 25)))
    assert buf.filled == 25
    view = buf.view()
    assert orc.compare_records(view.records(0, 25), rec.take(0, 25)) == []
    assert np.shares_memory(view.vmin, buf.view().vmin)  # no copy
    with pytest.raises(ValueError, match="cannot follow"):
        buf.append(d.PyramidLevel.from_records(1, n, 10, rec.take(10, 12)))
    with pytest.raises(ValueError, match="does not fit"):
        buf.append(_level(n, values, 2))
    f4 = d.PyramidLevel.from_records(
        1, n, 25, d.aggregate_uniform(values.astype(np.float32), 0, 64).take(25, 31)
    )
    with pytest.raises(ValueError, match="field vmin"):
        buf.append(f4)
    buf.reset()  # a new scan: appends start again at record 0
    assert buf.filled == 0
    buf.append(d.PyramidLevel.from_records(1, n, 0, rec.take(0, 3)))
    assert buf.filled == 3
    # A complete, owned level is adopted without a copy.
    buf.fill_all(whole)
    assert buf.filled == 31
    assert np.shares_memory(buf.view().vmin, whole.vmin)
    assert np.shares_memory(buf.view().imin_off, whole.imin_off)
    # A partial level, or one made of views, is copied.
    other = d.LevelBuffer(1, n, np.dtype("f8"))
    other.fill_all(buf.view())
    assert other.filled == 31
    assert not np.shares_memory(other.view().vmin, whole.vmin)
    part = d.PyramidLevel.from_records(1, n, 0, rec.take(0, 7))
    other.fill_all(part)
    assert other.filled == 7
    assert not np.shares_memory(other.view().vmin, part.vmin)
    with pytest.raises(ValueError, match="record 0"):
        other.fill_all(d.PyramidLevel.from_records(1, n, 7, rec.take(7, 9)))
    for empty_n in (0, 1):
        tiny = d.LevelBuffer(3, empty_n, np.dtype("i8"))
        assert tiny.capacity == empty_n
        assert tiny.view().count == 0


# ------------------------------------------------------------------------------ raster [DC2]
def _raster_case(kind: str, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    noise = rng.standard_normal(n)
    if kind == "random walk":
        return np.cumsum(noise)
    if kind == "noise with spikes":
        return noise + np.where(rng.random(n) < 0.001, 25.0, 0.0)
    return np.sin(np.arange(n) / 9000.0) * 10.0 + 0.3 * noise


@pytest.mark.parametrize("kind", ["random walk", "noise with spikes", "sine"])
@pytest.mark.parametrize(
    ("left", "width"), [(0.0, 1200.0), (58.0, 1141.0), (26.3, 1172.7), (0.0, 3840.0)]
)
def test_pixel_aligned_raw_m4_lights_the_same_pixels(kind: str, left: float, width: float) -> None:
    """[DC2] under the raster model (the Qt-rendered check is in ``test_plot_view.py``): raw M4
    on the device-pixel grid (plus the rows beyond the view as buckets of their own) lights
    exactly the pixels of drawing every point, for views from the full range to 1/50; buckets of
    two device columns (stride 2) do not."""
    rng = _rng(13, int(width), int(left * 10))
    n = 1 << 20
    values = _raster_case(kind, n, rng)
    rows = np.arange(n, dtype=np.float64)
    for zoom in (1.0, 7.3, 50.0):
        span = (n - 3) / zoom
        x0 = float(rng.uniform(0.0, max(0.0, n - span - 2.5))) + 0.37
        x1 = x0 + span
        for stride, same in ((1, True), (2, False)):
            grid = d.PixelGrid(left, width, stride)
            bounds = grid.boundaries(x0, x1)
            edges = d.pixel_edges(x0, x1, grid, n)
            cut = np.unique(np.concatenate([[0], edges, [n]])).astype(np.int64)
            pts = d.line_points(d.aggregate(values, 0, cut))
            lo, hi = float(values.min()), float(values.max())
            cols = (len(bounds) - 1) * stride  # device columns from the first boundary
            frame = {
                "x0": float(bounds[0]), "x1": float(bounds[-1]), "y0": lo, "y1": hi,
                "width": cols, "height": 800,
            }  # fmt: skip
            full = orc.raster_columns(rows, values, **frame)  # type: ignore[arg-type]
            m4 = orc.raster_columns(pts.x, pts.y, **frame)  # type: ignore[arg-type]
            diff, columns, lit = orc.diff_pixels(m4, full)
            if same:
                assert (diff, columns) == (0, 0), (kind, zoom, left, width)
                assert lit > cols
            elif zoom < 50.0:  # a 1/50 view leaves too few points per column for a difference
                assert diff > 0, (kind, zoom)


# ------------------------------------------------------------------------------ rule 29 [DC8]
class _UfuncSpy:
    """Stands in for a ufunc, recording the sizes its ``accumulate`` and ``at`` receive."""

    def __init__(self, ufunc: Any, log: list[tuple[str, int]]) -> None:
        self._ufunc = ufunc
        self._log = log

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ufunc(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ufunc, name)

    def accumulate(self, a: Any, *args: Any, **kwargs: Any) -> Any:
        self._log.append((f"{self._ufunc.__name__}.accumulate", int(np.size(a))))
        return self._ufunc.accumulate(a, *args, **kwargs)

    def at(self, a: Any, indices: Any, *args: Any) -> Any:
        self._log.append((f"{self._ufunc.__name__}.at", int(np.size(indices))))
        return self._ufunc.at(a, indices, *args)


@pytest.fixture
def gil_log(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    log: list[tuple[str, int]] = []
    for name in ("repeat", "bincount", "cumsum"):
        real = getattr(np, name)

        def spy(*args: Any, _name: str = name, _real: Any = real, **kwargs: Any) -> Any:
            size = int(np.size(args[0]))
            if _name == "repeat":
                size = int(np.sum(np.broadcast_to(args[1], np.shape(args[0]))))
            log.append((_name, size))
            return _real(*args, **kwargs)

        monkeypatch.setattr(np, name, spy)
    for name in ("add", "maximum", "minimum"):
        monkeypatch.setattr(np, name, _UfuncSpy(getattr(np, name), log))
    return log


def _io_thread_inputs(n: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    rng = _rng(14)
    values = np.cumsum(rng.standard_normal(n))
    values[rng.random(n) < 0.01] = np.nan
    stamps = (np.arange(n, dtype=np.int64) * 1000) + 10**18
    stamps[rng.random(n) < 0.05] = NAT
    return values, stamps


def _io_thread_calls(values: NDArray[np.float64], stamps: NDArray[np.int64]) -> None:
    """Every function the I/O thread runs, on inputs far above GIL_CALL_MAX."""
    n = values.shape[0]
    grid = d.PixelGrid(26.3, 7680.0)
    edges = d.pixel_edges(0.0, float(n), grid, n)
    log_edges = d.pixel_edges(0.0, math.log10(n), d.PixelGrid(0.0, 3840.0, log_x=True), n)
    rec = d.aggregate(values, 0, edges)
    d.aggregate(values, 0, log_edges)
    d.aggregate(values, 0, np.array([0, n]))  # one bucket of every row
    d.aggregate(stamps, 0, edges)
    uni = d.aggregate_uniform(values, 3, 64)
    d.merge_groups(uni, np.arange(0, uni.n + 1, 64))
    d.merge_groups(uni, np.array([0, uni.n]))
    d.merge_pieces(rec, rec)
    d.line_points(rec)
    d.line_points(uni)
    d.fill_forward(values)
    d.fill_forward(stamps)
    d.pixel_edges_by_x(
        np.where(np.isnan(values), np.nan, np.arange(n, dtype=np.float64)), 0, 0.0, float(n), grid
    )
    d.pixel_edges_by_x(stamps, 0, 1e18, 1e18 + n * 1000.0, grid)
    acc = d.M4Accumulator(edges, np.dtype("f8"))
    acc.feed(0, values[: n // 2])
    acc.feed_constant(n // 2, n // 4, 1.5)
    acc.feed(n // 2 + n // 4, values[n // 2 + n // 4 :])
    acc.result()
    builder = d.PyramidBuilder(n, np.dtype("f8"))
    builder.feed(values[: n // 3])
    builder.feed_constant(n // 3, np.nan)
    builder.feed(values[2 * (n // 3) :])
    levels = builder.take_deltas()
    d.serve(levels, edges, max_records=d.SERVE_MAX_RECORDS)
    d.serve(levels, log_edges, max_records=d.IMMEDIATE_TOTAL_MAX)
    d.snap_edges(edges, 4096, n)
    d.const_records(np.arange(0, n + 1, 3, dtype=np.int64), 2.0, np.dtype("f8"))


def test_no_gil_holding_call_receives_more_than_gil_call_max(
    gil_log: list[tuple[str, int]],
) -> None:
    """Rule 29 [DC8]: on inputs of 2**20 rows, no ``np.repeat``, ``np.bincount``, ``np.add.at``
    or integer ``cumsum``/accumulate call of the I/O-thread functions receives more than
    GIL_CALL_MAX elements (spied)."""
    values, stamps = _io_thread_inputs(1 << 20)
    gil_log.clear()  # the inputs were built with a cumsum
    _io_thread_calls(values, stamps)
    assert [entry for entry in gil_log if entry[0] in ("repeat", "bincount", "add.at")] == []
    big = [entry for entry in gil_log if entry[1] > d.GIL_CALL_MAX]
    assert big == []
    assert any(name == "maximum.accumulate" for name, _ in gil_log)  # the spy saw the fill


def test_aggregation_temporaries_stay_below_six_times_the_block() -> None:
    """[DC21]: extra peak memory of one call stays below 6 x the input block (tracemalloc
    counts NumPy's allocations), also with 1 % NaN and all values non-finite."""
    import tracemalloc

    rng = _rng(15)
    n = 1 << 20
    walk = np.cumsum(rng.standard_normal(n))
    cases = {"clean": walk, "1% NaN": np.where(rng.random(n) < 0.01, np.nan, walk)}
    cases["all NaN"] = np.full(n, np.nan)
    edges = d.pixel_edges(0.0, float(n), d.PixelGrid(26.3, 1172.7), n)
    log_edges = d.pixel_edges(0.0, math.log10(n), d.PixelGrid(0.0, 1200.0, log_x=True), n)
    for name, values in cases.items():
        calls: list[Callable[[Array], d.BucketRecords]] = [
            lambda v: d.aggregate(v, 0, edges),
            lambda v: d.aggregate(v, 0, log_edges),
            lambda v: d.aggregate_uniform(v, 0, 64),
        ]
        for call in calls:
            gc.collect()
            tracemalloc.start()
            try:
                call(values)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert peak < 6 * values.nbytes, (name, peak / values.nbytes)


# ------------------------------------------------------------------------------ R14
def test_decimate_is_a_pure_module() -> None:
    """R14: the standard library, NumPy and ``tinyh5.core.util`` only; no memory mapping."""
    relpath = "tinyh5/core/decimate.py"
    source = (REPO_ROOT / relpath).read_text(encoding="utf-8")
    assert architecture.check_source(relpath, source) == []
    code = (
        "import sys, tinyh5.core.decimate\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'pyqtgraph', 'mmap')]\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run(  # a fresh interpreter: this one may have Qt loaded
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(REPO_ROOT),
        timeout=60,
    )
    assert out.stdout.strip() == ""


def test_all_names_exist() -> None:
    assert sorted(d.__all__) == sorted(set(d.__all__))
    for name in d.__all__:
        assert hasattr(d, name), name
    assert d.FACTOR == 64
    assert d.SERVE_MAX_RECORDS == 1 << 18
    assert d.IMMEDIATE_RECORDS_PER_COLUMN == 16
    assert d.IMMEDIATE_TOTAL_MAX == 1 << 17
    assert d.RAW_M4_MAX_POINTS == 1 << 22
    assert d.GIL_CALL_MAX == 1 << 16
    assert d.TOP_RECORDS_MAX == 64
    assert d.UI_LEVEL_MAX_BYTES == 8 << 20
    assert d.NAT == -(2**63)
    assert isinstance(d.NAT, int)
    assert [s.value for s in d.Selector] == ["value", "abs", "phase", "real", "imag"]

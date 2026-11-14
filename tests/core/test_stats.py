"""Tests of ``tinyh5.core.stats`` (Milestone 4 contract 4.1.2; the ``test_stats.py`` row of 8.1.1).

**Streaming statistics match an exact reference and NumPy (PROMPT 7).** Counts and extremes are
compared with ``==``; means and standard deviations with the exact rational reference of
``tests/core/oracles.py`` on the hard inputs of [DC14] (where ``np.mean``/``np.std`` are shown
to fail) and with NumPy itself on well-conditioned data. Histograms and the density are compared
with ``np.histogram``/``np.histogram2d`` exactly, the monotonic check with a brute-force walk over
the finite values [DC16][DC18][DC19].

Property tests are seeded and run :func:`tests.conftest.property_trials` trials per case
(``TINYH5_PROPERTY_TRIALS``, 100 by default) [TS1]; blocks are cut at random places that never
line up with anything, at most 2,000 per trial (rule 36). The whole module runs with warnings as
errors, so any RuntimeWarning (an ``np.nan*`` function, an overflow) fails it [TS3]; NumPy's own
reference computations on the hard inputs run under ``np.errstate(all="ignore")``.

Tolerances: a mean is compared relative to ``max(|mean|, std)`` (the data's own scale: a mean
near 0 has no relative precision of its own), a standard deviation relative to itself.
"""

from __future__ import annotations

import inspect
import itertools
import json
import math
import pickle
import re
import warnings
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import FixtureStore, property_trials
from tests.core import oracles as orc
from tests.guard import allow_direct_reads
from tinyh5.core import stats
from tinyh5.core.stats import (
    BIN_CHOICES,
    FINE_BINS,
    AdaptiveHistogram,
    ColumnStats,
    Density2D,
    FixedHistogram,
    IntHistogram,
    Moments,
    MonotonicCheck,
    snap_bins,
)

pytestmark = pytest.mark.filterwarnings("error")

type Array = NDArray[Any]

NAT = orc.NAT
DBL_MAX = orc.DBL_MAX
EPS = float(np.finfo(np.float64).eps)
U64_TOP = 2**64 - 1
#: The contract's tolerance for mean and std against the exact reference (8.1.1).
EXACT_RTOL = 1e-12
#: Agreement of two streams of the same data cut at different places (8.1.1).
BOUNDARY_RTOL = 1e-13
STATS_PATH = Path(stats.__file__)


def _rng(*seed: int) -> np.random.Generator:
    return np.random.default_rng(list(seed))


def _trials() -> int:
    return property_trials()


# ---------------------------------------------------------------------------------- blocks
def _cuts(rng: np.random.Generator, n: int, *, max_blocks: int = 2_000) -> list[int]:
    """Block boundaries ``0 = c0 < c1 < ... < ck = n`` at random places: one block, a fixed
    awkward size (1, 7, 61, 63, 64, 65, 4093, 65,537; raised so there are at most
    ``min(max_blocks, 256)`` blocks, within rule 36's 2,000) or up to 40 random cuts
    [TS1][TS2]."""
    if n <= 1:
        return [0, n]
    mode = int(rng.integers(0, 4))
    if mode == 0:
        return [0, n]
    if mode == 1:
        size = int(rng.choice([1, 7, 61, 63, 64, 65, 4093, 65_537]))
        size = max(size, -(-n // min(max_blocks, 256)))
        return [*range(0, n, size), n]
    k = int(rng.integers(1, min(n - 1, 40) + 1))
    inner = np.sort(rng.choice(np.arange(1, n), size=k, replace=False)).tolist()
    return [0, *inner, n]


def _blocks(x: Array, cuts: list[int]) -> Iterator[tuple[int, Array]]:
    for a, b in itertools.pairwise(cuts):
        yield a, x[a:b]


def _streamed(x: Array, cuts: list[int], acc: Moments | None = None) -> Moments:
    m = Moments() if acc is None else acc
    for _, block in _blocks(x, cuts):
        m.update(block)
    return m


# ---------------------------------------------------------------------------------- data
def _sprinkle_nonfinite(rng: np.random.Generator, x: Array) -> Array:
    """NaN, +Inf and -Inf at random rows of a float array (a copy)."""
    out = x.copy()
    n = out.shape[0]
    for value in (np.nan, np.inf, -np.inf):
        k = int(rng.integers(0, max(1, n // 50) + 1))
        out[rng.integers(0, n, k)] = value
    return out


MOMENT_CASES = (
    "N(0,1)",
    "1e9+N",
    "1e15+U(0,4)",
    "1e300*N",
    "+-DBL_MAX sentinels",
    "1e-200*N",
    "f4 with 9.97e36 fills",
    "i8 ns timestamps",
    "i8 full range",
    "u8 near 2^64",
    "u8 full range",
    "subnormals",
    "f2",
    "i2",
)


def _moment_case(case: str, rng: np.random.Generator, n: int) -> Array:
    """The hard inputs of [DC14] (and a few more kinds); floats sometimes with NaN/±Inf,
    int64 timestamps sometimes with NaT."""
    normal = rng.standard_normal(n)
    if case == "N(0,1)":
        x: Array = normal
    elif case == "1e9+N":
        x = 1e9 + normal
    elif case == "1e15+U(0,4)":
        x = 1e15 + rng.uniform(0.0, 4.0, n)
    elif case == "1e300*N":
        x = 1e300 * normal
    elif case == "+-DBL_MAX sentinels":
        sentinel = rng.random(n) < 0.02
        x = np.where(sentinel, np.where(rng.random(n) < 0.5, DBL_MAX, -DBL_MAX), normal)
    elif case == "1e-200*N":
        x = 1e-200 * normal
    elif case == "f4 with 9.97e36 fills":
        x = np.where(rng.random(n) < 0.05, np.float32(9.97e36), normal.astype(np.float32))
    elif case == "i8 ns timestamps":
        x = np.int64(1_700_000_000_000_000_000) + rng.integers(0, 1_000_000, n)
        if rng.random() < 0.3:
            x[rng.integers(0, n, max(1, n // 100))] = NAT
        return x.astype(np.int64)
    elif case == "i8 full range":
        return rng.integers(-(2**63) + 1, 2**63 - 1, n, dtype=np.int64, endpoint=True)
    elif case == "u8 near 2^64":
        return rng.integers(2**63 + 5, U64_TOP, n, dtype=np.uint64, endpoint=True)
    elif case == "u8 full range":
        return rng.integers(0, U64_TOP, n, dtype=np.uint64, endpoint=True)
    elif case == "subnormals":
        x = rng.choice(np.array([5e-324, -5e-324, 0.0, 1e-310, -2.5e-315, 3e-320]), n)
    elif case == "f2":
        x = (normal * 100).astype(np.float16)
    else:
        assert case == "i2"
        return rng.integers(-(2**15), 2**15 - 1, n, dtype=np.int16, endpoint=True)
    if rng.random() < 0.3:
        x = _sprinkle_nonfinite(rng, x)
    return x


def _nat(x: Array) -> bool:
    return x.dtype.kind == "i" and x.dtype.itemsize == 8


def _check_counts(m: Moments, x: Array) -> None:
    """Counts and extremes exact (``==``), the extremes in the source kind."""
    ref = orc.brute_counts(x, nat=_nat(x))
    assert m.n == ref["n_finite"]
    assert m.n_nan == ref["n_nan"]
    assert m.n_posinf == ref["n_posinf"]
    assert m.n_neginf == ref["n_neginf"]
    assert m.vmin == ref["min"]
    assert m.vmax == ref["max"]
    if x.dtype.kind in "iu" and m.vmin is not None:
        assert type(m.vmin) is int
        assert type(m.vmax) is int
    elif m.vmin is not None:
        assert type(m.vmin) is float
        assert type(m.vmax) is float


def _errors(m: Moments, exact: orc.ExactMoments) -> tuple[float, float]:
    """``(mean error, std error)``: relative to ``max(|mean|, std)`` and to ``std``; 0 when
    exactly equal (a constant column)."""
    assert exact.mean is not None
    assert exact.var is not None
    mean, std = m.mean, m.std
    assert mean is not None
    assert std is not None
    want_mean = float(exact.mean)
    want_std = orc.fraction_sqrt(exact.var)
    scale = max(abs(want_mean), want_std)
    mean_err = abs(mean - want_mean) / scale if scale else abs(mean - want_mean)
    std_err = abs(std - want_std) / want_std if want_std else abs(std)
    return mean_err, std_err


def _close(a: float | None, b: float | None, *, rtol: float, scale: float) -> bool:
    assert a is not None
    assert b is not None
    return abs(a - b) <= rtol * scale


# ---------------------------------------------------------------------------------- Moments
@pytest.mark.parametrize("case", MOMENT_CASES)
def test_moments_match_the_exact_reference(case: str) -> None:
    """PROMPT 7: counts and min/max exact, mean and std within 1e-12 of the ``Fraction``
    reference on N(0,1), 1e9+N, 1e15+U(0,4), 1e300·N, ±DBL_MAX sentinels, 1e-200·N, f4 with
    9.97e36 fills, int64 ns timestamps and the full int64 range [DC14] (plus uint64, subnormals,
    f2, i2), streamed over random block boundaries."""
    rng = _rng(101, MOMENT_CASES.index(case))
    worst = (0.0, 0.0)
    for _ in range(_trials()):
        n = int(rng.choice([1, 2, 3, 63, 64, 65, int(rng.integers(1, 4_000))]))
        x = _moment_case(case, rng, n)
        m = _streamed(x, _cuts(rng, n))
        _check_counts(m, x)
        exact = orc.exact_moments(x, nat=_nat(x))
        if exact.n == 0:
            assert (m.mean, m.std, m.var) == (None, None, None)
            continue
        mean_err, std_err = _errors(m, exact)
        worst = (max(worst[0], mean_err), max(worst[1], std_err))
        assert mean_err <= EXACT_RTOL, (case, n, m.mean, float(exact.mean or 0))
        assert std_err <= EXACT_RTOL, (case, n, m.std, exact.std_float)
    assert worst[0] <= EXACT_RTOL
    assert worst[1] <= EXACT_RTOL


@pytest.mark.parametrize("case", ["N(0,1)", "U(0,1)", "f4 N(0,1)"])
def test_moments_agree_with_numpy_on_well_conditioned_data(case: str) -> None:
    """Agreement with ``np.min``, ``np.max``, ``np.mean``, ``np.std`` and
    ``np.isnan(...).sum()`` at rtol 1e-12 on well-conditioned data (contract 8.1.1, R2-57).
    float32 data is compared with NumPy's float64 accumulation (``dtype=np.float64``)."""
    rng = _rng(103, len(case))
    for trial in range(_trials()):
        n = int(rng.choice([1, 2, 1_000, int(rng.integers(1, 60_000))]))
        if case == "N(0,1)":
            x: Array = rng.standard_normal(n)
        elif case == "U(0,1)":
            x = rng.random(n)
        else:
            x = rng.standard_normal(n).astype(np.float32)
        if trial % 2:
            x[rng.integers(0, n, max(1, n // 30))] = np.nan
        m = _streamed(x, _cuts(rng, n))
        assert m.n_nan == int(np.isnan(x).sum())
        finite = x[~np.isnan(x)]
        if finite.shape[0] == 0:
            assert m.vmin is None
            continue
        assert m.vmin == float(np.min(finite))
        assert m.vmax == float(np.max(finite))
        want_mean = float(np.mean(finite, dtype=np.float64))
        want_std = float(np.std(finite, dtype=np.float64))
        scale = max(abs(want_mean), want_std)
        assert m.mean is not None
        assert m.std is not None
        assert math.isclose(m.mean, want_mean, rel_tol=EXACT_RTOL, abs_tol=EXACT_RTOL * scale)
        assert math.isclose(m.std, want_std, rel_tol=EXACT_RTOL, abs_tol=EXACT_RTOL * scale)


def test_cancelling_data_stays_within_the_rounding_bound() -> None:
    """Huge values that cancel (1e16, 1, -1e16, 3, ...): the mean is within
    ``8·eps·log2(n)·mean|x - pivot|`` of the exact mean (the deviations themselves are rounded
    in float64), and the std within 1e-12 [DC14]."""
    rng = _rng(107)
    for trial in range(_trials()):
        n = int(rng.integers(4, 20_000))
        if trial % 2:
            x: Array = np.tile(np.array([1e16, 1.0, -1e16, 3.0]), n // 4 + 1)[:n]
        else:
            big = rng.choice(np.array([1e16, -1e16, 3e15, -3e15]), n)
            x = np.where(rng.random(n) < 0.5, big, rng.standard_normal(n))
        m = _streamed(x, _cuts(rng, n))
        exact = orc.exact_moments(x)
        assert exact.mean is not None
        assert m.mean is not None
        assert m.pivot is not None
        spread = float(np.mean(np.abs(x - float(m.pivot))))
        bound = 8 * EPS * math.log2(n) * spread
        assert abs(m.mean - float(exact.mean)) <= bound
        _, std_err = _errors(m, exact)
        assert std_err <= EXACT_RTOL


def test_moments_do_not_depend_on_block_boundaries() -> None:
    """The same values cut at two different sets of places agree within 1e-13 (counts and
    extremes identically) [TS2]."""
    rng = _rng(109)
    for trial in range(_trials()):
        case = MOMENT_CASES[trial % len(MOMENT_CASES)]
        n = int(rng.integers(1, 5_000))
        x = _moment_case(case, rng, n)
        a = _streamed(x, _cuts(rng, n))
        b = _streamed(x, _cuts(rng, n))
        assert (a.n, a.n_nan, a.n_posinf, a.n_neginf) == (b.n, b.n_nan, b.n_posinf, b.n_neginf)
        assert (a.vmin, a.vmax) == (b.vmin, b.vmax)
        if a.n == 0:
            continue
        assert a.mean is not None
        assert a.std is not None
        scale = max(abs(a.mean), a.std)
        assert _close(a.mean, b.mean, rtol=BOUNDARY_RTOL, scale=scale), case
        assert _close(a.std, b.std, rtol=BOUNDARY_RTOL, scale=a.std), case


@pytest.mark.parametrize("same_pivot", [True, False], ids=["one pivot", "own pivots"])
def test_merged_parts_equal_one_pass(same_pivot: bool) -> None:
    """Parts merged with ``Moments.merge`` (in either order, with empty parts) equal one pass
    within 1e-12 [DC14]. With one pivot per column (a scan's partials) the frames are the same;
    with each part's own pivot the shift between them is exact, so integer timestamps merged
    with different pivots also stay within 1e-12, tighter than the 1e-7 the contract allows
    (DC14 lost 4.1e-8 shifting through floats)."""
    rng = _rng(113, int(same_pivot))
    for trial in range(_trials()):
        case = MOMENT_CASES[trial % len(MOMENT_CASES)]
        n = int(rng.integers(2, 6_000))
        x = _moment_case(case, rng, n)
        whole = _streamed(x, [0, n])
        cut = sorted({0, n, *rng.integers(1, n, int(rng.integers(1, 4))).tolist()})
        parts: list[Moments] = []
        for _, block in _blocks(x, cut):
            part = Moments(pivot=whole.pivot) if same_pivot else Moments()
            parts.append(_streamed(block, _cuts(rng, block.shape[0]), part))
        if rng.random() < 0.5:
            parts.reverse()
        merged = Moments()
        for part in [Moments(), *parts, Moments()]:
            merged.merge(part)
        assert (merged.n, merged.n_nan, merged.n_posinf, merged.n_neginf) == (
            whole.n,
            whole.n_nan,
            whole.n_posinf,
            whole.n_neginf,
        )
        assert (merged.vmin, merged.vmax) == (whole.vmin, whole.vmax)
        if whole.n == 0:
            continue
        exact = orc.exact_moments(x, nat=_nat(x))
        mean_err, std_err = _errors(merged, exact)
        assert mean_err <= EXACT_RTOL, case
        assert std_err <= EXACT_RTOL, case


def test_merge_leaves_the_other_part_unchanged() -> None:
    a = Moments()
    a.update(np.array([1.0, 2.0, 3.0]))
    b = Moments()
    b.update(np.array([1e300, -1e300, np.nan]))
    before = (b.n, b.n_nan, b.vmin, b.vmax, b.pivot, b.scale, b.mean_s, b.m2_s)
    a.merge(b)
    assert (b.n, b.n_nan, b.vmin, b.vmax, b.pivot, b.scale, b.mean_s, b.m2_s) == before
    assert (a.n, a.n_nan, a.vmin, a.vmax) == (5, 1, -1e300, 1e300)


def _numpy_mean_std(x: Array) -> tuple[float, float]:
    with np.errstate(all="ignore"):
        return float(np.mean(x, dtype=np.float64)), float(np.std(x, dtype=np.float64))


@pytest.mark.parametrize(
    "case", ["1e15+U(0,4)", "1e300*N", "+-DBL_MAX sentinels", "1e-200*N", "i8 ns timestamps"]
)
def test_numpy_fails_on_the_hard_inputs_where_the_stats_do_not(case: str) -> None:
    """Why the exact reference exists [DC14][TS4][TS5]: on these inputs ``np.mean``/``np.std``
    lose digits (1e15+U(0,4), int64 timestamps), overflow (1e300·N, ±DBL_MAX) or underflow to 0
    (1e-200·N), while the streaming stats stay within 1e-12 of exact."""
    rng = _rng(127, len(case))
    n = 20_000
    x = _moment_case(case, rng, n)
    x = x[np.isfinite(x)] if x.dtype.kind == "f" else x[x != NAT]
    exact = orc.exact_moments(x)
    assert exact.mean is not None
    assert exact.var is not None
    want_mean, want_std = float(exact.mean), orc.fraction_sqrt(exact.var)
    np_mean, np_std = _numpy_mean_std(x)
    if case in ("1e15+U(0,4)", "i8 ns timestamps"):
        assert abs(np_std - want_std) / want_std > 1e-9  # measured 4.8e-7 and 3.4e-6 [DC14]
    elif case == "1e300*N":
        assert not math.isfinite(np_std)
    elif case == "+-DBL_MAX sentinels":
        assert not (math.isfinite(np_mean) and math.isfinite(np_std))
    else:
        assert np_std == 0.0 < want_std
    m = _streamed(x, _cuts(rng, x.shape[0]))
    mean_err, std_err = _errors(m, exact)
    assert mean_err <= EXACT_RTOL
    assert std_err <= EXACT_RTOL
    assert want_mean == pytest.approx(m.mean, rel=EXACT_RTOL, abs=EXACT_RTOL * want_std)


@pytest.mark.parametrize(
    ("low", "high"), [(2**63 + 5, U64_TOP), (0, U64_TOP)], ids=["near 2^64", "full range"]
)
def test_uint64_extremes_are_exact_without_overflow_or_wrap(low: int, high: int) -> None:
    """Unsigned 64-bit data near 2**64 and over the whole range [R2-29]: exact min and max as
    Python ints, no ``OverflowError``, no wrap (an int64 cast would make 2**64 - 1 into -1),
    mean and std within 1e-12; ``IntHistogram`` and ``MonotonicCheck`` likewise."""
    rng = _rng(131, low % 97)
    for _ in range(max(10, _trials() // 5)):
        n = int(rng.integers(1, 5_000))
        x = rng.integers(low, high, n, dtype=np.uint64, endpoint=True)
        x[rng.integers(0, n)] = high
        m = _streamed(x, _cuts(rng, n))
        assert m.vmin == int(x.min())
        assert m.vmax == high
        assert type(m.vmax) is int
        assert m.vmax > 0
        mean_err, std_err = _errors(m, orc.exact_moments(x))
        assert mean_err <= EXACT_RTOL
        assert std_err <= EXACT_RTOL
        lo, hi = int(x.min()), high
        hist = IntHistogram(lo, hi)
        for _, block in _blocks(x, _cuts(rng, n)):
            hist.update(block)
        ref = orc.int_histogram(x, lo, hi, FINE_BINS)
        assert np.array_equal(hist.counts, ref.counts)
        assert (hist.below, hist.above, hist.nan) == (0, 0, 0)
        ordered = np.sort(x)
        check = MonotonicCheck()
        for row0, block in _blocks(ordered, _cuts(rng, n)):
            check.update(block, row0)
        assert check.sorted == orc.brute_sortedness(ordered).sorted
    swapped = np.array([U64_TOP - 3, U64_TOP - 1, U64_TOP - 2, U64_TOP], dtype=np.uint64)
    check = MonotonicCheck()
    check.update(swapped[:2], 0)
    check.update(swapped[2:], 2)
    assert (check.sorted, check.first_break_row) == ("no", 2)


def test_update_constant_equals_materialised_values() -> None:
    """A fill run fed by arithmetic equals the same values materialised, for floats, ints,
    uint64 near 2**64, bools, NaN, ±Inf and NaT, before, between and after blocks."""
    rng = _rng(137)
    fills: list[tuple[object, Any]] = [
        (2.5, np.float64),
        (np.float32(-7.25), np.float32),
        (0.0, np.float64),
        (np.nan, np.float64),
        (np.inf, np.float64),
        (-np.inf, np.float64),
        (1e300, np.float64),
        (np.int64(-3), np.int64),
        (np.int64(NAT), np.int64),
        (np.uint64(U64_TOP), np.uint64),
        (np.int16(12), np.int16),
    ]
    for value, dtype in fills:
        for _ in range(10):
            sizes = rng.integers(0, 300, 3).tolist()
            run = int(rng.integers(0, 2_000))
            if np.dtype(dtype).kind == "f":
                blocks = [rng.standard_normal(s).astype(dtype) * 10 for s in sizes]
            elif np.dtype(dtype).kind == "u":
                blocks = [rng.integers(2**63, U64_TOP, s, dtype=np.uint64) for s in sizes]
            else:
                blocks = [rng.integers(-1000, 1000, s).astype(dtype) for s in sizes]
            where = int(rng.integers(0, 4))
            fed = Moments()
            pieces: list[Array] = []
            for i, block in enumerate(blocks):
                if i == where:
                    fed.update_constant(run, value)
                    pieces.append(np.full(run, value, dtype=dtype))
                fed.update(block)
                pieces.append(block)
            if where == 3:
                fed.update_constant(run, value)
                pieces.append(np.full(run, value, dtype=dtype))
            x = np.concatenate(pieces).astype(dtype)
            _check_counts(fed, x)
            exact = orc.exact_moments(x, nat=_nat(x))
            if exact.n:
                mean_err, std_err = _errors(fed, exact)
                assert mean_err <= EXACT_RTOL, (value, dtype)
                assert std_err <= EXACT_RTOL, (value, dtype)


def test_update_constant_of_ten_billion_rows_is_arithmetic() -> None:
    """A 10**10-row fill run costs O(1): the result equals the closed form."""
    m = Moments()
    m.update(np.array([0.0, 2.0]))
    m.update_constant(10**10, 1.0)
    m.update_constant(10**10, np.nan)
    assert (m.n, m.n_nan, m.vmin, m.vmax) == (10**10 + 2, 10**10, 0.0, 2.0)
    assert m.mean == 1.0
    exact_std = math.sqrt(2 / (10**10 + 2))
    assert m.std == pytest.approx(exact_std, rel=EXACT_RTOL)
    with pytest.raises(ValueError, match="cannot be negative"):
        m.update_constant(-1, 1.0)
    m.update_constant(0, 5.0)
    assert m.vmax == 2.0


def test_moments_edge_cases() -> None:
    """Empty, all-NaN, one value, a 0-d scalar, bool, float16, datetime64 with NaT,
    timedelta64; complex and object data are refused."""
    empty = Moments()
    empty.update(np.zeros(0))
    result = empty.result(rows=0, exact=True)
    assert result == ColumnStats(0, 0, 0, 0, 0, 0, None, None, None, None, True)
    nans = Moments()
    nans.update(np.full(5, np.nan))
    nans.update(np.array([np.inf, -np.inf]))
    assert (nans.n, nans.n_nan, nans.n_posinf, nans.n_neginf) == (0, 5, 1, 1)
    assert (nans.mean, nans.std, nans.vmin) == (None, None, None)
    one = Moments()
    one.update(np.array([3.25]))
    assert (one.mean, one.std, one.var, one.vmin, one.vmax) == (3.25, 0.0, 0.0, 3.25, 3.25)
    scalar = Moments()
    scalar.update(np.array(7, dtype=np.int32))
    assert (scalar.n, scalar.mean, scalar.vmin) == (1, 7.0, 7)
    flags = Moments()
    flags.update(np.array([True, False, True, True]))
    assert (flags.n, flags.vmin, flags.vmax, flags.mean) == (4, 0, 1, 0.75)
    half = Moments()
    half.update(np.array([1.5, -2.0, np.nan], dtype=np.float16))
    assert (half.n, half.n_nan, half.vmin, half.vmax, half.mean) == (2, 1, -2.0, 1.5, -0.25)
    times = np.array(["2020-01-01", "NaT", "2020-01-03"], dtype="datetime64[D]")
    when = Moments()
    when.update(times)
    day0 = int(times[0].astype(np.int64))
    assert (when.n, when.n_nan, when.vmin, when.vmax, when.mean) == (
        2,
        1,
        day0,
        day0 + 2,
        day0 + 1.0,
    )
    spans = Moments()
    spans.update(np.array([10, -4], dtype="timedelta64[s]"))
    assert (spans.vmin, spans.vmax, spans.mean, spans.std) == (-4, 10, 3.0, 7.0)
    big_endian = Moments()
    big_endian.update(np.array([1, 2, 3, 4], dtype=">i8"))
    assert (big_endian.vmin, big_endian.vmax, big_endian.mean) == (1, 4, 2.5)
    for bad in (np.array([1 + 2j]), np.array(["a"]), np.array([object()], dtype=object)):
        with pytest.raises(ValueError, match="no statistics"):
            Moments().update(bad)
    with pytest.raises(ValueError, match="no statistics"):
        Moments().update_constant(1, "text")


def test_moments_scale_follows_the_magnitudes() -> None:
    """The scale is 1 inside [2**-480, 2**480] and a power of two outside; a column of zeros
    followed by 1e-200 data, and tiny data followed by normal data, keep their variance."""
    zeros_then_tiny = Moments()
    zeros_then_tiny.update(np.zeros(10))
    assert zeros_then_tiny.scale == 1.0
    tiny = 1e-200 * _rng(139).standard_normal(1_000)
    zeros_then_tiny.update(tiny)
    exact = orc.exact_moments(np.concatenate([np.zeros(10), tiny]))
    mean_err, std_err = _errors(zeros_then_tiny, exact)
    assert mean_err <= EXACT_RTOL
    assert std_err <= EXACT_RTOL
    assert zeros_then_tiny.scale < 2.0**-480
    assert math.frexp(zeros_then_tiny.scale)[0] == 0.5  # a power of two
    tiny_then_normal = Moments()
    tiny_then_normal.update(tiny)
    tiny_then_normal.update(np.array([1.0, -1.0]))
    assert tiny_then_normal.scale == 1.0
    exact = orc.exact_moments(np.concatenate([tiny, [1.0, -1.0]]))
    mean_err, std_err = _errors(tiny_then_normal, exact)
    assert mean_err <= EXACT_RTOL
    assert std_err <= EXACT_RTOL
    huge = Moments()
    huge.update(np.array([DBL_MAX, -DBL_MAX]))
    assert huge.scale == 2.0**1023
    assert (huge.mean, huge.std) == (0.0, DBL_MAX)
    assert huge.var == math.inf  # the variance itself overflows; the std does not


def test_result_counts_every_row_seen() -> None:
    m = Moments()
    m.update(np.array([1.0, np.nan, np.inf, -np.inf, 2.0]))
    m.update_constant(3, 2.0)
    r = m.result(rows=100, exact=False)
    assert (r.rows, r.scanned_rows, r.n_finite, r.n_nan, r.n_posinf, r.n_neginf) == (
        100,
        8,
        5,
        1,
        1,
        1,
    )
    assert (r.min, r.max, r.exact) == (1.0, 2.0, False)
    assert r.mean == pytest.approx(1.8, rel=1e-15)
    assert r.std == pytest.approx(0.4, rel=1e-15)


# ---------------------------------------------------------------------------------- ColumnStats
def test_column_stats_json_round_trip() -> None:
    """``as_json`` is strict JSON (ints stay ints, uint64 extremes included) and ``from_json``
    restores the record; pickling works."""
    m = Moments()
    m.update(np.array([2**63 + 5, U64_TOP], dtype=np.uint64))
    for record in (
        m.result(rows=10**10, exact=False),
        Moments().result(rows=0, exact=True),
        ColumnStats(5, 5, 4, 1, 0, 0, -1.5, 2.25, 0.5, 1.25, True),
    ):
        text = json.dumps(record.as_json(), allow_nan=False)
        back = ColumnStats.from_json(json.loads(text))
        assert back == record
        assert type(back.min) is type(record.min)
        assert pickle.loads(pickle.dumps(record)) == record  # noqa: S301 (our own bytes)
    plain = ColumnStats(1, 1, 1, 0, 0, 0, np.int64(3), np.float32(4.5), 3.0, 0.0, True)  # type: ignore[arg-type]
    assert plain.as_json()["min"] == 3
    assert type(plain.as_json()["min"]) is int
    assert plain.as_json()["max"] == 4.5
    assert type(plain.as_json()["max"]) is float
    json.dumps(plain.as_json(), allow_nan=False)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rows", -1),
        ("rows", True),
        ("rows", 1.5),
        ("n_nan", None),
        ("min", math.nan),
        ("max", math.inf),
        ("mean", "1.0"),
        ("std", True),
        ("exact", 1),
    ],
)
def test_column_stats_from_json_refuses_damaged_headers(key: str, value: object) -> None:
    good = ColumnStats(5, 5, 5, 0, 0, 0, 1, 9, 5.0, 2.0, True).as_json()
    with pytest.raises(ValueError, match="column statistics"):
        ColumnStats.from_json({**good, key: value})
    missing = dict(good)
    del missing[key]
    with pytest.raises(ValueError, match="missing"):
        ColumnStats.from_json(missing)
    with pytest.raises(ValueError, match="mapping"):
        ColumnStats.from_json([1, 2])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------- bins
def test_bin_choices_divide_the_fine_bins() -> None:
    assert FINE_BINS == 72_000 == 2**6 * 3**2 * 5**3
    assert list(BIN_CHOICES) == sorted(set(BIN_CHOICES))
    assert (BIN_CHOICES[0], BIN_CHOICES[-1], len(BIN_CHOICES)) == (10, 2_400, 23)
    assert all(FINE_BINS % n == 0 for n in BIN_CHOICES)
    assert 100 in BIN_CHOICES  # the default of plot/hist_bins


@pytest.mark.parametrize(
    ("n", "want"),
    [
        (-5, 10),
        (0, 10),
        (10, 10),
        (15, 10),
        (16, 20),
        (22, 20),
        (23, 25),
        (99, 100),
        (101, 100),
        (110, 100),
        (111, 120),
        (1_320, 1_200),
        (1_321, 1_440),
        (2_200, 2_000),
        (9_999, 2_400),
    ],
)
def test_snap_bins_takes_the_nearest_choice_and_the_smaller_on_ties(n: int, want: int) -> None:
    assert snap_bins(n) == want
    assert snap_bins(np.int64(n)) == want  # type: ignore[arg-type]


def test_snap_bins_keeps_every_choice() -> None:
    assert [snap_bins(n) for n in BIN_CHOICES] == list(BIN_CHOICES)


# ---------------------------------------------------------------------------------- FixedHistogram
def _histogram_data(rng: np.random.Generator, n: int, kind: int) -> Array:
    if kind == 0:
        return rng.standard_normal(n)
    if kind == 1:
        return rng.uniform(-3.5, 7.25, n)
    if kind == 2:
        return np.cumsum(rng.standard_normal(n)) + 1e6
    return np.round(rng.standard_normal(n) * 4) / 4  # ties


def _fed(hist: FixedHistogram, x: Array, cuts: list[int]) -> FixedHistogram:
    for _, block in _blocks(x, cuts):
        hist.update(block)
    return hist


def test_fixed_histogram_per_block_equals_numpy_including_values_on_edges() -> None:
    """[DC16][TS6]: accumulated over random blocks, the counts equal ``np.histogram`` of the
    whole array with the same bins and range, values exactly on the edges, on ``lo`` and on
    ``hi`` included; NaN, below (with -Inf) and above (with +Inf) equal the oracle's."""
    rng = _rng(149)
    for trial in range(_trials()):
        n = int(rng.choice([1, 2, 100, int(rng.integers(1, 30_000))]))
        x = _histogram_data(rng, n, trial % 4)
        finite = x[np.isfinite(x)]
        lo, hi = float(finite.min()), float(finite.max())
        if trial % 3 == 0 and lo < hi:  # a sub-range: values below and above it
            a, b = sorted(float(v) for v in rng.uniform(lo, hi, 2))
            if b - a > 1e-6 * max(1.0, abs(a), abs(b)):  # bins wider than the float spacing
                lo, hi = a, b
        nbins = int(rng.choice([FINE_BINS, FINE_BINS, 1, 7, 1_000]))
        edges = orc.histogram_edges(lo, hi, nbins)
        extra = [edges[rng.integers(0, nbins + 1, 200)], [lo, hi, np.nan, np.inf, -np.inf]]
        x = np.concatenate([x, *extra])
        rng.shuffle(x)
        hist = _fed(FixedHistogram(lo, hi, nbins), x, _cuts(rng, x.shape[0]))
        values = x[np.isfinite(x)]
        inside = values[(values >= edges[0]) & (values <= edges[-1])]
        want, want_edges = np.histogram(inside, bins=nbins, range=(lo, hi))
        assert np.array_equal(hist.counts, want)
        assert np.array_equal(hist.edges(), want_edges)
        ref = orc.brute_histogram(x, lo, hi, nbins)
        assert np.array_equal(hist.counts, ref.counts)
        assert (hist.below, hist.above, hist.nan) == (ref.below, ref.above, ref.nan)
        assert int(hist.counts.sum()) + hist.below + hist.above + hist.nan == x.shape[0]


def test_display_equals_numpy_for_every_bin_choice() -> None:
    """``display(n)`` for every ``BIN_CHOICES`` n equals ``np.histogram(bins=n)`` with 0 values
    moved [DC16]. Its edges are the fine edges at those positions: the counts are exactly
    ``np.histogram(values, bins=edges)`` always, and the edges are within 4 ulps (of the range's
    magnitude or width) of ``np.histogram_bin_edges(bins=n)``: each of NumPy's two ``linspace``
    roundings carries about an ulp of the width."""
    rng = _rng(151)
    for trial in range(_trials()):
        n = int(rng.integers(2, 5_000))  # one value would sit exactly on the middle edge
        x = _histogram_data(rng, n, trial % 3)
        lo, hi = float(x.min()), float(x.max())
        hist = _fed(FixedHistogram(lo, hi), x, _cuts(rng, n))
        ulp = float(np.spacing(max(abs(hist.lo), abs(hist.hi), hist.hi - hist.lo)))
        for nbins in BIN_CHOICES:
            edges, counts = hist.display(nbins)
            want, want_edges = np.histogram(x, bins=nbins, range=(lo, hi))
            assert np.array_equal(counts, want), (trial, nbins)
            assert edges.shape == (nbins + 1,)
            assert counts.dtype == np.int64
            assert float(np.max(np.abs(edges - want_edges))) <= 4 * ulp
            assert np.array_equal(counts, np.histogram(x, bins=edges)[0])


def test_display_of_values_on_fine_edges_moves_only_values_in_an_ulp_gap() -> None:
    """Values placed exactly on the 72,000-bin edges: the display counts still equal
    ``np.histogram`` over the display edges, and differ from ``np.histogram(bins=n)`` only by
    values lying between a fine edge and NumPy's n-bin edge one ulp away (NumPy rounds the two
    ``linspace`` calls separately)."""
    rng = _rng(157)
    lo, hi = -3.5, 7.25
    fine = orc.histogram_edges(lo, hi, FINE_BINS)
    x = np.concatenate([rng.uniform(lo, hi, 20_000), fine])
    hist = _fed(FixedHistogram(lo, hi), x, _cuts(rng, x.shape[0]))
    moved_any = False
    for nbins in BIN_CHOICES:
        edges, counts = hist.display(nbins)
        assert np.array_equal(counts, np.histogram(x, bins=edges)[0])
        want, want_edges = np.histogram(x, bins=nbins, range=(lo, hi))
        low = np.minimum(edges, want_edges)
        high = np.maximum(edges, want_edges)
        in_gap = sum(
            int(np.count_nonzero((x >= a) & (x < b))) for a, b in zip(low, high, strict=True)
        )
        moved = int(np.abs(counts - want).sum()) // 2
        assert moved <= in_gap
        moved_any |= moved > 0
    assert moved_any  # the ulp gaps are real for this range


def test_fixed_histogram_beyond_half_dbl_max_uses_half_scale_edges() -> None:
    """Ranges whose width overflows (both ends beyond ±DBL_MAX/2) [TS5]: edges at half scale
    (NumPy itself refuses), finite and increasing; counts equal the oracle; no warning."""
    rng = _rng(163)
    for lo, hi in ((-DBL_MAX, DBL_MAX), (-DBL_MAX, 1.0), (-1e308, 1.5e308)):
        x = np.concatenate(
            [
                rng.uniform(-1.0, 1.0, 5_000) * min(abs(lo), abs(hi)),
                [lo, hi, 0.0, -0.0, np.nan, -np.inf, np.inf],
                orc.histogram_edges(lo, hi, 100)[rng.integers(0, 101, 50)],
            ]
        )
        for nbins in (100, FINE_BINS):
            hist = _fed(FixedHistogram(lo, hi, nbins), x, _cuts(rng, x.shape[0]))
            ref = orc.brute_histogram(x, lo, hi, nbins)
            assert np.array_equal(hist.edges(), ref.edges)
            assert np.array_equal(hist.counts, ref.counts)
            assert (hist.below, hist.above, hist.nan) == (ref.below, ref.above, ref.nan)
            edges, counts = hist.display(10 if nbins == 100 else 2_400)
            assert bool(np.all(np.isfinite(edges)))
            assert bool(np.all(np.diff(edges) > 0))
            assert int(counts.sum()) == int(hist.counts.sum())


def _searchsorted_bins(x: Array, edges: Array) -> Array:
    """Counts by the rule ``edges[i] <= v`` (largest such i), the last bin closed, for edges
    NumPy would refuse (repeated)."""
    nbins = edges.shape[0] - 1
    idx = np.minimum(np.searchsorted(edges, x, side="right") - 1, nbins - 1)
    return np.bincount(idx, minlength=nbins)


def test_fixed_histogram_of_a_range_narrower_than_the_float_spacing() -> None:
    """1e15 .. 1e15 + 4 in 72,000 bins: NumPy refuses ("Too many bins"); the histogram still
    bins every value by its edges (repeated edges hold nothing), and a constant 1e300 column
    (whose ±0.5 widening changes nothing) lands in the last bin."""
    lo, hi = 1e15, 1e15 + 4.0
    x = 1e15 + np.arange(0.0, 4.125, 0.125)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite-sized bins"):
        np.histogram(x, bins=FINE_BINS, range=(lo, hi))
    hist = _fed(FixedHistogram(lo, hi), x, [0, 5, 17, x.shape[0]])
    assert np.array_equal(hist.counts, _searchsorted_bins(x, hist.edges()))
    assert int(hist.counts.sum()) == x.shape[0]
    constant = FixedHistogram(1e300, 1e300, 10)
    constant.update(np.full(7, 1e300))
    assert constant.counts.tolist() == [0] * 9 + [7]
    small = FixedHistogram(2.0, 2.0)
    small.update(np.array([2.0, 2.0, 1.5, 2.5]))
    want, want_edges = np.histogram(
        np.array([2.0, 2.0, 1.5, 2.5]), bins=FINE_BINS, range=(2.0, 2.0)
    )
    assert (small.lo, small.hi) == (1.5, 2.5)
    assert np.array_equal(small.counts, want)
    assert np.array_equal(small.edges(), want_edges)


def test_fixed_histogram_constant_runs_merge_and_errors() -> None:
    rng = _rng(167)
    lo, hi = -2.0, 3.0
    edges = orc.histogram_edges(lo, hi, FINE_BINS)
    fed = FixedHistogram(lo, hi)
    materialised: list[Array] = []
    runs: list[tuple[object, int]] = [
        (0.5, 10),
        (np.nan, 3),
        (-np.inf, 2),
        (np.inf, 1),
        (-9.0, 4),
        (9.0, 5),
        (float(edges[123]), 6),
        (hi, 7),
        (lo, 8),
        (np.float32(1.25), 9),
        (np.int64(2), 11),
        (1.0, 0),
    ]
    for value, count in runs:
        fed.update_constant(count, value)  # type: ignore[arg-type]
        materialised.append(np.full(count, float(value)))  # type: ignore[arg-type]
        block = rng.uniform(-3.0, 4.0, 50)
        fed.update(block)
        materialised.append(block)
    x = np.concatenate(materialised)
    ref = orc.brute_histogram(x, lo, hi, FINE_BINS)
    assert np.array_equal(fed.counts, ref.counts)
    assert (fed.below, fed.above, fed.nan) == (ref.below, ref.above, ref.nan)
    a, b = FixedHistogram(lo, hi), FixedHistogram(lo, hi)
    a.update(x[:300])
    b.update(x[300:])
    a.merge(b)
    assert np.array_equal(a.counts, fed.counts)
    assert (a.below, a.above, a.nan) == (
        fed.below,
        fed.above,
        fed.nan,
    )
    as_f4 = FixedHistogram(lo, hi)
    as_f4.update(x.astype(np.float32))
    assert np.array_equal(
        as_f4.counts, orc.brute_histogram(x.astype(np.float32), lo, hi, FINE_BINS).counts
    )
    ints = FixedHistogram(-2, 3, 5)
    ints.update(np.array([-2, 0, 3, NAT, 7], dtype=np.int64))
    assert (ints.counts.tolist(), ints.nan, ints.above) == ([1, 0, 1, 0, 1], 1, 1)
    with pytest.raises(ValueError, match="same range"):
        a.merge(FixedHistogram(lo, hi + 1))
    with pytest.raises(ValueError, match="do not divide"):
        a.display(7)
    with pytest.raises(ValueError, match="do not divide"):
        a.display(0)
    for bad_lo, bad_hi in ((math.nan, 1.0), (0.0, math.inf), (2.0, 1.0)):
        with pytest.raises(ValueError, match="histogram range"):
            FixedHistogram(bad_lo, bad_hi)
    with pytest.raises(ValueError, match="at least one bin"):
        FixedHistogram(0.0, 1.0, 0)


def test_float32_and_float16_values_are_binned_against_float64_edges() -> None:
    """float32 and float16 values widen exactly to float64 and are binned against the float64
    edges the display shows: the counts equal ``np.histogram``/``np.histogram2d`` of the widened
    values. (NumPy 2 bins float32 data against edges rounded to float32, so a value next to an
    edge can land one bin away from where the float64 edges put it.)"""
    rng = _rng(169)
    n = 50_000
    for dtype, scale in ((np.float32, 1.0), (np.float16, 40.0)):
        x: Array = (rng.standard_normal(n) * scale).astype(dtype)
        x[rng.integers(0, n, 20)] = np.nan
        wide = x.astype(np.float64)
        finite = wide[np.isfinite(wide)]
        lo, hi = float(finite.min()), float(finite.max())
        for nbins in (FINE_BINS, 1_000):
            hist = _fed(FixedHistogram(lo, hi, nbins), x, _cuts(rng, n))
            want, want_edges = np.histogram(finite, bins=nbins, range=(lo, hi))
            assert np.array_equal(hist.counts, want), (dtype, nbins)
            assert np.array_equal(hist.edges(), want_edges)
            assert hist.nan == int(np.count_nonzero(np.isnan(wide)))
        y: Array = (rng.standard_normal(n) * scale).astype(dtype)
        density = Density2D((lo, hi), (-3.0 * scale, 3.0 * scale), 97, 61)
        for a, b in itertools.pairwise(_cuts(rng, n)):
            density.update(x[a:b], y[a:b])
        both = np.isfinite(wide)
        want2d, _, _ = np.histogram2d(
            wide[both],
            y.astype(np.float64)[both],
            bins=(97, 61),
            range=((lo, hi), (-3.0 * scale, 3.0 * scale)),
        )
        assert np.array_equal(density.counts, want2d.T.astype(np.int64)), dtype


# ---------------------------------------------------------------------------------- IntHistogram
def _check_int_display(hist: IntHistogram, values: Array, *, numpy_too: bool = True) -> None:
    """For every ``BIN_CHOICES`` n: counts equal the oracle's exact integer bins and, where
    ``numpy_too``, ``np.histogram`` with the edges ``lo - 0.5 + j*k*w0``; one bar per value when
    the range holds at most n values."""
    span = hist.hi - hist.lo + 1
    for nbins in BIN_CHOICES:
        edges, counts = hist.display(nbins)
        ref = orc.int_histogram(values, hist.lo, hist.hi, nbins, nat=_nat(values))
        assert np.array_equal(counts, ref.counts), nbins
        assert np.array_equal(edges, orc.int_display_edges(ref)), nbins
        if numpy_too:
            assert np.array_equal(counts, np.histogram(values, bins=edges)[0]), nbins
        if span <= nbins:
            assert counts.shape == (span,)
            assert edges.tolist() == [hist.lo - 0.5 + j for j in range(span + 1)]


@pytest.mark.parametrize(
    "case", ["narrow", "bool", "u1 full", "i1 full", "ns timestamps on a 2^20 grid", "ids 0..10^6"]
)
def test_int_histogram_display_equals_numpy_with_integer_edges(case: str) -> None:
    """[R2-17][DC16]: ``display(n)`` equals ``np.histogram`` with edges ``lo - 0.5 + j·k·w0`` for
    every ``BIN_CHOICES`` n: narrow ranges (one bar per value), bools, full 8-bit ranges, ids
    and int64 nanosecond timestamps (w0 > 1; on a 2**20 ns grid, so the float64 edges NumPy
    compares with are exact)."""
    rng = _rng(173, len(case))
    if case == "narrow":
        x: Array = rng.integers(-3, 8, 5_000).astype(np.int16)
        lo, hi = -3, 7
    elif case == "bool":
        x = rng.random(5_000) < 0.3
        lo, hi = 0, 1
    elif case == "u1 full":
        x = rng.integers(0, 256, 20_000).astype(np.uint8)
        lo, hi = 0, 255
    elif case == "i1 full":
        x = rng.integers(-128, 128, 20_000).astype(np.int8)
        lo, hi = -128, 127
    elif case == "ns timestamps on a 2^20 grid":
        step = 2**20
        lo = (1_577_836_800_000_000_000 // step) * step
        hi = lo + FINE_BINS * step * 37 - 1  # w0 = 37 * 2**20
        x = lo + step * rng.integers(0, FINE_BINS * 37, 50_000)
        x = x.astype(np.int64)
    else:
        x = rng.integers(0, 10**6, 50_000).astype(np.int64)
        lo, hi = 0, 10**6 - 1
    hist = IntHistogram(lo, hi)
    for _, block in _blocks(x, _cuts(rng, x.shape[0])):
        hist.update(block)
    assert hist.width == -(-(hi - lo + 1) // FINE_BINS)
    if case.startswith("ns"):
        assert hist.width == 37 * 2**20
    _check_int_display(hist, x.astype(np.uint8) if x.dtype == np.bool_ else x)


def _big_table_column(fixtures: FixtureStore, name: str) -> Array:
    path = fixtures.path("big_table", "big_table.h5")
    with h5py.File(path, "r") as f, allow_direct_reads():
        return np.asarray(f["/table"].fields(name)[:])


@pytest.mark.parametrize("column", ["id", "ts"])
def test_int_histogram_of_big_table_columns(fixtures: FixtureStore, column: str) -> None:
    """big_table ``id`` (0 .. 262,143: w0 = 4) and ``ts`` (int64 ns timestamps above 2**60:
    w0 = 3,640,870): ``display(n)`` equals ``np.histogram`` with the integer edges and the exact
    oracle for every ``BIN_CHOICES`` n."""
    x = _big_table_column(fixtures, column)
    assert x.dtype == np.int64
    lo, hi = int(x.min()), int(x.max())
    hist = IntHistogram(lo, hi)
    for start in range(0, x.shape[0], 65_536):
        hist.update(x[start : start + 65_536])
    assert hist.width == (4 if column == "id" else 3_640_870)
    _check_int_display(hist, x)


INT_KINDS = ("i1", "i2", "i4", "i8 with NaT", "i8 full", "u1", "u2", "u8 near 2^64", "u8 full")


def _int_values(kind: str, rng: np.random.Generator, n: int) -> Array:
    if kind == "i8 with NaT":
        x = rng.integers(-(10**12), 10**12, n, dtype=np.int64)
        x[rng.integers(0, n, max(1, n // 50))] = NAT
        return x
    if kind == "i8 full":
        return rng.integers(-(2**63) + 1, 2**63 - 1, n, dtype=np.int64, endpoint=True)
    if kind == "u8 near 2^64":
        return rng.integers(2**63 + 5, U64_TOP, n, dtype=np.uint64, endpoint=True)
    if kind == "u8 full":
        return rng.integers(0, U64_TOP, n, dtype=np.uint64, endpoint=True)
    info = np.iinfo(np.dtype(kind))
    return rng.integers(info.min, info.max, n, dtype=np.dtype(kind), endpoint=True)


def test_int_histogram_fine_bins_are_exact() -> None:
    """Random integer kinds (int64 with NaT, the full int64 and uint64 ranges included) and
    random ranges, some narrower than the data: the fine counts equal exact Python-int binning,
    ``below``/``above``/``nan`` are exact, over random blocks."""
    rng = _rng(179)
    for trial in range(_trials()):
        kind = INT_KINDS[trial % len(INT_KINDS)]
        n = int(rng.integers(1, 3_000))
        x = _int_values(kind, rng, n)
        finite = x[x != NAT] if _nat(x) else x
        if finite.shape[0] == 0:
            continue
        lo, hi = int(finite.min()), int(finite.max())
        if trial % 3 == 0:
            a, b = sorted(int(v) for v in rng.choice(finite, 2))
            lo, hi = a, b
        hist = IntHistogram(lo, hi)
        for _, block in _blocks(x, _cuts(rng, n)):
            hist.update(block)
        ref = orc.int_histogram(x, lo, hi, FINE_BINS, nat=_nat(x))
        assert hist.width == ref.w0 == ref.width
        assert np.array_equal(hist.counts, ref.counts), kind
        assert (hist.below, hist.above) == (ref.below, ref.above), kind
        assert hist.nan == (int(np.count_nonzero(x == NAT)) if _nat(x) else 0)
        nbins = int(rng.choice(BIN_CHOICES))
        _, counts = hist.display(nbins)
        assert np.array_equal(counts, orc.int_histogram(x, lo, hi, nbins, nat=_nat(x)).counts)


def test_int_histogram_constant_runs_merge_and_errors() -> None:
    fed = IntHistogram(-10, 10**9)
    runs: list[tuple[object, int, int]] = [  # (value, count, the value as an int64)
        (5, 3, 5),
        (np.int64(NAT), 2, NAT),
        (-11, 4, -11),
        (10**9 + 1, 5, 10**9 + 1),
        (10**9, 6, 10**9),
        (np.int32(-10), 7, -10),
        (True, 8, 1),
        (np.datetime64(12, "s"), 1, 12),
    ]
    pieces: list[Array] = []
    for value, count, as_int in runs:
        fed.update_constant(count, value)  # type: ignore[arg-type]
        pieces.append(np.full(count, as_int, dtype=np.int64))
    x = np.concatenate(pieces)
    ref = orc.int_histogram(x, -10, 10**9, FINE_BINS, nat=True)
    assert np.array_equal(fed.counts, ref.counts)
    assert (fed.below, fed.above, fed.nan) == (ref.below, ref.above, 2)
    other = IntHistogram(-10, 10**9)
    other.update(x)
    fed.merge(other)
    assert np.array_equal(fed.counts, 2 * ref.counts)
    assert fed.nan == 4
    with pytest.raises(ValueError, match="same range"):
        fed.merge(IntHistogram(0, 10))
    with pytest.raises(ValueError, match="lo <= hi"):
        IntHistogram(2, 1)
    with pytest.raises(ValueError, match="at most 2\\*\\*64"):
        IntHistogram(-1, U64_TOP)
    with pytest.raises(ValueError, match="integer values"):
        IntHistogram(0, 1).update(np.array([0.5]))
    with pytest.raises(ValueError, match="integer values"):
        IntHistogram(0, 1).update_constant(1, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer values"):
        IntHistogram(0, 1).update_constant(1, math.inf)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="display bin"):
        IntHistogram(0, 1).display(0)
    full = IntHistogram(0, U64_TOP)
    full.update(np.array([0, U64_TOP, 2**63], dtype=np.uint64))
    assert full.width == -(-(2**64) // FINE_BINS)
    assert (int(full.counts[0]), int(full.counts[-1]), int(full.counts.sum())) == (1, 1, 3)
    edges, counts = full.display(10)
    assert int(counts.sum()) == 3
    assert edges[0] == -0.5
    assert edges[-1] >= float(U64_TOP)


# ---------------------------------------------------------------------------------- Density2D
def _density_case(
    rng: np.random.Generator, log: bool
) -> tuple[Array, Array, tuple[float, float], tuple[float, float]]:
    n = int(rng.integers(1, 20_000))
    x: Array
    y: Array
    if log:
        x = np.exp(rng.standard_normal(n) * 3) * rng.choice([1.0, -1.0, 0.0], n, p=[0.8, 0.1, 0.1])
        y = np.exp(rng.standard_normal(n) * 2) * rng.choice([1.0, -1.0], n, p=[0.85, 0.15])
        x_range = (float(rng.uniform(-4, -1)), float(rng.uniform(0.5, 4)))
        y_range = (float(rng.uniform(-3, -0.5)), float(rng.uniform(0.2, 3)))
    else:
        x = rng.standard_normal(n)
        y = 0.5 * x + rng.standard_normal(n)
        x_range = (float(rng.uniform(-3, -0.5)), float(rng.uniform(0.5, 3)))
        y_range = (float(rng.uniform(-4, -0.5)), float(rng.uniform(0.5, 4)))
    k = max(1, n // 40)
    x[rng.integers(0, n, k)] = np.nan
    y[rng.integers(0, n, k)] = rng.choice([np.nan, np.inf, -np.inf], k)
    return x, y, x_range, y_range


def test_density_equals_histogram2d() -> None:
    """[DC18][TS6]: over random blocks and grid sizes, the counts equal ``np.histogram2d`` of the
    same pairs exactly (``counts[iy, ix]``), pairs on every edge included; ``n_in`` and
    ``n_dropped`` exact; on log10 axes the non-positive pairs are counted in ``n_nonpositive``
    exactly and log10 of the others is binned."""
    rng = _rng(181)
    for trial in range(_trials()):
        log = trial % 3 == 2
        log_x, log_y = (bool(rng.random() < 0.7), True) if log else (False, False)
        x, y, x_range, y_range = _density_case(rng, log)
        nx, ny = int(rng.integers(1, 400)), int(rng.integers(1, 300))
        if not log:  # pairs exactly on the edges of both axes
            xe = np.linspace(*x_range, nx + 1)
            ye = np.linspace(*y_range, ny + 1)
            x = np.concatenate([x, xe, xe[rng.integers(0, nx + 1, ny + 1)]])
            y = np.concatenate([y, ye[rng.integers(0, ny + 1, nx + 1)], ye])
        density = Density2D(x_range, y_range, nx, ny, log_x=log_x, log_y=log_y)
        for a, b in itertools.pairwise(_cuts(rng, x.shape[0])):
            density.update(x[a:b], y[a:b])
        ref = orc.brute_density(
            x, y, x_range=x_range, y_range=y_range, nx=nx, ny=ny, log_x=log_x, log_y=log_y
        )
        assert density.counts.shape == (ny, nx)
        assert np.array_equal(density.counts, ref.counts), trial
        assert (density.n_in, density.n_dropped, density.n_nonpositive) == (
            ref.n_in,
            ref.n_dropped,
            ref.n_nonpositive,
        )
        assert density.n_in + density.n_dropped + density.n_nonpositive == x.shape[0]


def test_density_constant_runs_merge_snapshot_and_errors() -> None:
    rng = _rng(191)
    x_range, y_range = (-2.0, 2.0), (0.0, 1.0)
    fed = Density2D(x_range, y_range, 40, 20)
    xs: list[Array] = []
    ys: list[Array] = []
    pairs: list[tuple[object, object, int]] = [
        (0.5, 0.5, 10),
        (np.nan, 0.5, 3),
        (0.0, np.inf, 2),
        (5.0, 0.5, 4),
        (2.0, 1.0, 5),
        (-2.0, 0.0, 6),
        (1.0, 0.25, 0),
        (np.int64(1), np.float32(0.75), 7),
    ]
    for px, py, count in pairs:
        fed.update_constant(count, px, py)  # type: ignore[arg-type]
        xs.append(np.full(count, float(px)))  # type: ignore[arg-type]
        ys.append(np.full(count, float(py)))  # type: ignore[arg-type]
        bx, by = rng.uniform(-3, 3, 30), rng.uniform(-0.5, 1.5, 30)
        fed.update(bx, by)
        xs.append(bx)
        ys.append(by)
    x, y = np.concatenate(xs), np.concatenate(ys)
    ref = orc.brute_density(x, y, x_range=x_range, y_range=y_range, nx=40, ny=20)
    assert np.array_equal(fed.counts, ref.counts)
    assert (fed.n_in, fed.n_dropped, fed.n_nonpositive) == (ref.n_in, ref.n_dropped, 0)
    log = Density2D((-1.0, 1.0), (-1.0, 1.0), 4, 4, log_x=True, log_y=True)
    log.update_constant(5, 1.0, 1.0)
    log.update_constant(3, -1.0, 1.0)
    log.update_constant(2, 1.0, 0.0)
    log.update_constant(4, 1000.0, 1.0)
    log.update_constant(1, np.datetime64("NaT", "s"), 1.0)  # type: ignore[arg-type]
    assert (log.n_in, log.n_nonpositive, log.n_dropped, int(log.counts[2, 2])) == (5, 5, 5, 5)
    a = Density2D(x_range, y_range, 40, 20)
    b = Density2D(x_range, y_range, 40, 20)
    a.update(x[:100], y[:100])
    b.update(x[100:], y[100:])
    a.merge(b)
    assert np.array_equal(a.counts, ref.counts)
    assert a.n_dropped == ref.n_dropped
    a.counts[0, 0] = 2**40
    snap = a.snapshot()
    assert snap.dtype == np.uint32
    assert int(snap[0, 0]) == 2**32 - 1
    assert np.array_equal(snap[1:], a.counts[1:].astype(np.uint32))
    with pytest.raises(ValueError, match="same ranges"):
        a.merge(Density2D(x_range, y_range, 40, 21))
    with pytest.raises(ValueError, match="differ in length"):
        a.update(np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="at least 1 x 1"):
        Density2D(x_range, y_range, 0, 5)
    with pytest.raises(ValueError, match="histogram range"):
        Density2D((0.0, math.nan), y_range, 5, 5)


def test_density_update_rows_equals_binning_the_rows() -> None:
    """``Density2D.update_rows`` (a fill run of a series against the row index, wave-2 gate)
    equals ``update`` of the rows as float64 and ``np.histogram2d``: X ranges cutting the run
    on either side, Log X (row 0 non-positive), Log Y, non-finite and out-of-range values,
    1 to 1,024 bins; 4 × 10^8 rows at once without materialising them."""
    rng = np.random.default_rng(23)
    for trial in range(max(50, 4 * property_trials())):
        nx, ny = int(rng.choice([1, 2, 7, 64, 97, 1024])), int(rng.choice([1, 5, 64]))
        log_x, log_y = bool(rng.random() < 0.3), bool(rng.random() < 0.2)
        r0 = int(rng.choice([0, 1, 2, int(rng.integers(0, 10**6))]))
        count = int(rng.choice([0, 1, 2, int(rng.integers(1, 5_000))]))
        if log_x:
            lo = float(rng.uniform(-1.0, 3.0))
            x_range = (lo, lo + float(rng.uniform(0.0, 4.0)))
        else:
            lo = float(rng.uniform(-100.0, r0 + count + 100.0))
            x_range = (lo, lo + float(rng.uniform(0.0, 3.0 * count + 10.0)))
        y = float(rng.choice([math.nan, math.inf, -2.0, 0.0, 0.5, 3.0, rng.uniform(-5, 5)]))
        y_range = (-1.0, 1.0) if log_y else (-1.0, 4.0)
        fed = Density2D(x_range, y_range, nx, ny, log_x=log_x, log_y=log_y)
        rows = Density2D(x_range, y_range, nx, ny, log_x=log_x, log_y=log_y)
        xs = np.arange(r0, r0 + count, dtype=np.float64)
        with np.errstate(divide="ignore"):
            fed.update(xs, np.full(count, y))
        rows.update_rows(r0, count, y)
        assert np.array_equal(rows.counts, fed.counts), trial
        got = (rows.n_in, rows.n_dropped, rows.n_nonpositive)
        assert got == (fed.n_in, fed.n_dropped, fed.n_nonpositive), trial
        ref = orc.brute_density(
            xs, np.full(count, y), x_range=fed.x_range, y_range=fed.y_range, nx=nx, ny=ny,
            log_x=log_x, log_y=log_y,
        )  # fmt: skip
        assert np.array_equal(rows.counts, ref.counts), trial
    big = Density2D((0.0, 1e9), (0.0, 1.0), 1024, 64)
    big.update_rows(0, 4 * 10**8, 0.5)
    assert int(big.counts.sum()) == big.n_in == 4 * 10**8
    want = np.diff(np.minimum(np.ceil(np.linspace(0.0, 1e9, 1025)), 4 * 10**8))
    assert np.array_equal(big.counts[32], want.astype(np.int64))


def test_density_on_degenerate_and_overflowing_ranges() -> None:
    """An empty range widens by 0.5 as ``np.histogram2d``; ranges beyond ±DBL_MAX/2 use half
    scale edges and still bin by the edges (NumPy's ``linspace`` overflows there); int64
    input with NaT drops those pairs."""
    x = np.array([3.0, 3.0, 2.6, 3.4, 4.0])
    y = np.array([1.0, 2.0, 1.5, 1.0, 1.0])
    density = Density2D((3.0, 3.0), (1.0, 2.0), 3, 2)
    density.update(x, y)
    want, _, _ = np.histogram2d(x, y, bins=(3, 2), range=((3.0, 3.0), (1.0, 2.0)))
    assert np.array_equal(density.counts, want.T.astype(np.int64))
    assert (density.n_in, density.n_dropped) == (4, 1)
    rng = _rng(193)
    big = rng.uniform(-1.0, 1.0, 2_000) * DBL_MAX
    other = rng.uniform(-1.0, 1.0, 2_000)
    wide = Density2D((-DBL_MAX, DBL_MAX), (-1.0, 1.0), 64, 8)
    wide.update(big, other)
    xe = orc.histogram_edges(-DBL_MAX, DBL_MAX, 64)
    ix = np.minimum(np.searchsorted(xe, big, side="right") - 1, 63)
    iy = np.minimum(np.searchsorted(np.linspace(-1.0, 1.0, 9), other, side="right") - 1, 7)
    want_wide = np.zeros((8, 64), dtype=np.int64)
    np.add.at(want_wide, (iy, ix), 1)
    assert np.array_equal(wide.counts, want_wide)
    stamps = np.array([5, NAT, 6], dtype=np.int64)
    timed = Density2D((0.0, 10.0), (0.0, 10.0), 10, 10)
    timed.update(stamps, np.array([1, 2, 3], dtype=np.int16))
    assert (timed.n_in, timed.n_dropped, int(timed.counts[1, 5]), int(timed.counts[3, 6])) == (
        2,
        1,
        1,
        1,
    )


# ---------------------------------------------------------------------------------- MonotonicCheck
DC19_SHAPES = (
    "increasing",
    "ties",
    "one inversion",
    "decreasing",
    "NaN gaps, increasing",
    "NaN gaps hiding an inversion",
    "int64 ns timestamps",
    "NaN start",
    "decreasing with NaN gaps and an inversion",
    "constant",
    "all NaN",
    "one value",
    "random walk",
    "+-Inf skipped",
    "int64 with NaT",
    "uint64 near 2^64",
    "bool",
)


def _x_shape(shape: str, rng: np.random.Generator, n: int) -> Array:
    """The seven X shapes of [DC19] and more."""
    walk = np.cumsum(rng.random(n) + 0.01)
    if shape == "increasing":
        return walk
    if shape == "ties":
        return np.repeat(np.arange(n // 2 + 1, dtype=np.float64), 2)[:n]
    if shape == "one inversion":
        if n > 2:
            k = int(rng.integers(2, n))
            walk[k] = walk[k - 2] - 1.0
        return walk
    if shape == "decreasing":
        return -walk
    if shape == "NaN gaps, increasing":
        walk[rng.random(n) < 0.05] = np.nan
        return walk
    if shape == "NaN gaps hiding an inversion":
        if n > 3:
            k = int(rng.integers(1, n - 2))
            walk[k] = np.nan
            walk[k + 1] = walk[k - 1] - 0.5
        return walk
    if shape == "int64 ns timestamps":
        return np.int64(1_577_836_800_000_000_000) + np.arange(n, dtype=np.int64) * 1_000
    if shape == "NaN start":
        walk[: int(rng.integers(0, n + 1))] = np.nan
        return walk
    if shape == "decreasing with NaN gaps and an inversion":
        down = -walk
        down[rng.random(n) < 0.05] = np.nan
        if n > 2:
            k = int(rng.integers(1, n))
            down[k] = 1e9
        return down
    if shape == "constant":
        return np.full(n, 4.0)
    if shape == "all NaN":
        return np.full(n, np.nan)
    if shape == "one value":
        out = np.full(n, np.nan)
        out[int(rng.integers(0, n))] = 1.0
        return out
    if shape == "random walk":
        return np.cumsum(rng.standard_normal(n))
    if shape == "+-Inf skipped":
        walk[rng.random(n) < 0.05] = np.inf
        walk[rng.random(n) < 0.05] = -np.inf
        return walk
    if shape == "int64 with NaT":
        stamps = np.int64(10**18) + np.cumsum(rng.integers(0, 3, n)).astype(np.int64)
        stamps[rng.random(n) < 0.1] = NAT
        return stamps
    if shape == "uint64 near 2^64":
        return np.sort(rng.integers(2**63, U64_TOP, n, dtype=np.uint64, endpoint=True))
    assert shape == "bool"
    return np.sort(rng.random(n) < 0.5)


def _check_sortedness(check: MonotonicCheck, x: Array, row0: int) -> None:
    want = orc.brute_sortedness(x, row0, nat=_nat(x))
    assert check.sorted == want.sorted
    assert (check.non_decreasing, check.non_increasing) == (
        want.non_decreasing,
        want.non_increasing,
    )
    assert check.first_break_row == want.first_break_row
    assert check.n_nan == want.n_nonfinite


@pytest.mark.parametrize("shape", DC19_SHAPES)
def test_monotonic_check_equals_brute_force(shape: str) -> None:
    """[DC19]: the sortedness of the finite subsequence, its flags, the first break row and the
    non-finite count equal brute force for the seven X shapes (and more), over random blocks
    whose boundaries split consecutive values (a block-boundary pair), from any first row."""
    rng = _rng(197, DC19_SHAPES.index(shape))
    for _ in range(_trials()):
        n = int(rng.choice([1, 2, 3, int(rng.integers(1, 3_000))]))
        x = _x_shape(shape, rng, n)
        row0 = int(rng.choice([0, 7, 10**10]))
        check = MonotonicCheck()
        for start, block in _blocks(x, _cuts(rng, n)):
            check.update(block, row0 + start)
        _check_sortedness(check, x, row0)


def test_monotonic_check_inversions_at_block_boundaries() -> None:
    """An inversion exactly between two blocks, and one hidden behind a NaN that ends a block,
    where ``(x[1:] >= x[:-1]).all()`` per block sees nothing [DC19]."""
    x = np.array([1.0, 2.0, 3.0, 2.5, 4.0])
    check = MonotonicCheck()
    check.update(x[:3], 100)
    check.update(x[3:], 103)
    assert (check.sorted, check.first_break_row) == ("no", 103)
    hidden = np.array([1.0, 2.0, np.nan, 1.5, 3.0])
    assert bool((hidden[1:] >= hidden[:-1]).all()) is False  # the naive check fails on the NaN
    check = MonotonicCheck()
    check.update(hidden[:3], 0)
    check.update(hidden[3:], 3)
    assert (check.sorted, check.first_break_row, check.n_nan) == ("no", 3, 1)
    gaps = np.array([1.0, np.nan, 2.0, np.nan, np.nan, 3.0])
    check = MonotonicCheck()
    for start in range(gaps.shape[0]):
        check.update(gaps[start : start + 1], start)
    assert (check.sorted, check.first_break_row, check.n_nan) == ("increasing", None, 3)
    falling = MonotonicCheck()
    falling.update(np.array([5, 4, 4], dtype=np.int64), 0)
    falling.update(np.array([NAT, 6], dtype=np.int64), 3)
    assert (falling.sorted, falling.first_break_row, falling.n_nan) == ("no", 4, 1)


def test_monotonic_check_with_fill_runs_equals_materialised() -> None:
    """Fill runs fed by ``update_constant`` between blocks equal the materialised column."""
    rng = _rng(199)
    for trial in range(_trials()):
        pieces: list[Array] = []
        check = MonotonicCheck()
        row = 0
        base = 0.0
        sign = 1.0 if trial % 3 else -1.0
        for _ in range(int(rng.integers(1, 6))):
            if rng.random() < 0.5:
                value: float = float(rng.choice([np.nan, np.inf, base + sign * rng.random()]))
                if rng.random() < 0.15:
                    value = base - sign * 5.0  # an inversion carried by a fill run
                count = int(rng.integers(0, 50))
                check.update_constant(count, value, row)
                pieces.append(np.full(count, value))
            else:
                count = int(rng.integers(1, 50))
                block = base + sign * np.cumsum(rng.random(count))
                block[rng.random(count) < 0.1] = np.nan
                check.update(block, row)
                pieces.append(block)
            row += count
            finite = np.concatenate(pieces)
            finite = finite[np.isfinite(finite)]
            if finite.shape[0]:
                base = float(finite[-1])
        _check_sortedness(check, np.concatenate([np.zeros(0), *pieces]), 0)
    check = MonotonicCheck()
    check.update_constant(0, 1.0, 0)
    check.update_constant(5, np.int64(NAT), 0)
    check.update_constant(3, np.uint64(U64_TOP), 5)
    check.update(np.array([U64_TOP - 1], dtype=np.uint64), 8)
    assert (check.sorted, check.first_break_row, check.n_nan) == ("decreasing", None, 5)


# ---------------------------------------------------------------------------------- Adaptive
def _rebin_error_bound(x: Array, edges: Array, width: float) -> Array:
    """Per display bin, the values within ``width`` of either of its edges: the only ones a
    proportional split of fine bins of at most that width can misplace."""
    ordered = np.sort(x)
    near = np.searchsorted(ordered, edges + width, side="right") - np.searchsorted(
        ordered, edges - width, side="left"
    )
    return near[:-1] + near[1:]


def test_adaptive_histogram_rebins_close_to_numpy() -> None:
    """Fed in random block order (the range grows unpredictably), every value is binned once
    (merges are exact pairs), and the re-binned counts differ from ``np.histogram`` only by the
    values within one fine bin of a display edge [DC16]."""
    rng = _rng(211)
    for trial in range(max(10, _trials() // 2)):
        n = int(rng.integers(1, 40_000))
        kind = trial % 3
        if kind == 0:
            x: Array = rng.standard_normal(n)
        elif kind == 1:
            x = rng.uniform(0, 1e6, n)
        else:
            x = np.cumsum(rng.standard_normal(n))
        cuts = _cuts(rng, n)
        order = rng.permutation(len(cuts) - 1)
        hist = AdaptiveHistogram(int(rng.choice([1 << 14, 1 << 10, 64])))
        x_bad = np.concatenate([x, [np.nan, np.inf, -np.inf]])
        for j in order.tolist():
            hist.update(x[cuts[j] : cuts[j + 1]])
        hist.update(x_bad[-3:])
        assert hist.n == n
        assert int(hist.counts.sum()) == n
        lo, hi = float(x.min()), float(x.max())
        for nbins in (10, 100, 1_000):
            edges, counts = hist.rebin(lo, hi, nbins)
            want, want_edges = np.histogram(x, bins=nbins, range=(lo, hi))
            assert np.array_equal(edges, want_edges)
            assert counts.dtype == np.float64
            assert float(counts.sum()) == pytest.approx(n, rel=1e-12)
            span = hi - lo if hi > lo else 1.0
            bound = _rebin_error_bound(x, edges, 4 * span / (hist.nbins - 1))
            assert bool(np.all(np.abs(counts - want) <= bound + 1e-6 * n))


def test_adaptive_histogram_extremes_and_edge_cases() -> None:
    """±DBL_MAX, subnormal and constant data, NaN-only and empty blocks, drifting data that
    forces many re-fits: nothing overflows or warns, every value is counted once."""
    cases: list[Array] = [
        np.array([DBL_MAX, -DBL_MAX, 0.0, 1.0]),
        np.array([5e-324, -5e-324, 0.0, 1e-310]),
        np.full(1_000, 1e300),
        np.full(10, 3.0),
        np.array([0.0]),
    ]
    for x in cases:
        hist = AdaptiveHistogram(256)
        hist.update(np.zeros(0))
        hist.update(np.full(3, np.nan))
        hist.update(x)
        assert hist.n == x.shape[0] == int(hist.counts.sum())
        lo, hi = float(x.min()), float(x.max())
        edges, counts = hist.rebin(lo, hi, 50)
        assert bool(np.all(np.isfinite(edges)))
        assert float(counts.sum()) == pytest.approx(x.shape[0], rel=1e-9)
    drift = AdaptiveHistogram(64)
    stamps = np.int64(1_577_836_800_000_000_000) + np.arange(100_000, dtype=np.int64) * 977
    for start in range(0, stamps.shape[0], 1_000):
        drift.update(stamps[start : start + 1_000])
    assert drift.n == 100_000 == int(drift.counts.sum())
    as_float = stamps.astype(np.float64)
    lo, hi = float(as_float[0]), float(as_float[-1])
    edges, counts = drift.rebin(lo, hi, 10)
    want, _ = np.histogram(as_float, bins=10, range=(lo, hi))
    assert float(counts.sum()) == pytest.approx(100_000, rel=1e-12)
    bound = _rebin_error_bound(as_float, edges, 4 * (hi - lo) / (drift.nbins - 1))
    assert bool(np.all(np.abs(counts - want) <= bound + 1e-6))
    empty = AdaptiveHistogram()
    edges, counts = empty.rebin(0.0, 1.0, 5)
    assert np.array_equal(edges, np.linspace(0.0, 1.0, 6))
    assert counts.tolist() == [0.0] * 5
    with pytest.raises(ValueError, match="at least 2 bins"):
        AdaptiveHistogram(1)


# ---------------------------------------------------------------------------------- rules
def test_every_accumulator_survives_adversarial_blocks_without_a_warning() -> None:
    """No RuntimeWarning under ``-W error`` [TS3]: all-NaN, ±Inf, ±DBL_MAX, subnormal, NaT,
    empty and one-value blocks through every accumulator."""
    blocks: list[Array] = [
        np.zeros(0),
        np.full(4, np.nan),
        np.array([np.inf, -np.inf, np.nan]),
        np.array([DBL_MAX, -DBL_MAX]),
        np.array([5e-324, -5e-324]),
        np.array([1e-300, 1e300]),
        np.array([-0.0, 0.0]),
        np.array([2.0]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m, check = Moments(), MonotonicCheck()
        fixed = FixedHistogram(-DBL_MAX, DBL_MAX, 1_000)
        adaptive = AdaptiveHistogram()
        density = Density2D((-1.0, 1.0), (-1.0, 1.0), 8, 8, log_x=True)
        row = 0
        for block in blocks:
            m.update(block)
            check.update(block, row)
            fixed.update(block)
            adaptive.update(block)
            density.update(block, block)
            row += block.shape[0]
        stamps = np.array([NAT, NAT, 5, NAT], dtype=np.int64)
        m.update(stamps)
        check.update(stamps, row)
        IntHistogram(0, 10).update(stamps)
        result = m.result(rows=row + 4, exact=True)
        assert result.n_nan == 4 + 1 + 3
        assert result.min == -DBL_MAX
        assert result.std is not None
        assert math.isfinite(result.std)
        assert result.mean is not None
        assert math.isfinite(result.mean)
        fixed.display(10)
        adaptive.rebin(-1.0, 1.0, 10)
        density.snapshot()


def test_the_module_uses_no_nan_functions() -> None:
    """Rule 30 [TS3]: ``np.nan*`` reductions warn on all-NaN slices; the module masks
    non-finite values explicitly instead."""
    source = STATS_PATH.read_text(encoding="utf-8")
    names = "min|max|mean|std|var|sum|prod|argmin|argmax|median|percentile|quantile|cumsum"
    pattern = rf"\bnan({names}|cumprod)\b"
    assert re.search(pattern, source) is None


@pytest.fixture
def no_gil_holding_calls(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Makes the NumPy calls that hold the GIL [DC8] raise (rule 29)."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a GIL-holding NumPy call on an I/O-thread accumulator")

    def arm() -> None:
        for name in ("bincount", "repeat", "cumsum"):
            monkeypatch.setattr(np, name, refuse)

    return arm


def test_io_thread_accumulators_make_no_gil_holding_calls(
    no_gil_holding_calls: Callable[[], None],
) -> None:
    """Rule 29: ``Moments`` and ``MonotonicCheck`` run on the I/O thread (small scans, coarse
    spans), so they never call ``np.bincount``, ``np.repeat`` or a cumulative sum, whatever the
    data (spied), nor ``np.add.at`` (a ufunc method cannot be patched: the only call in the
    module is the adaptive histogram's re-fit, which runs in the worker)."""
    source = STATS_PATH.read_text(encoding="utf-8")
    assert source.count(".at(") == inspect.getsource(AdaptiveHistogram).count(".at(") == 1
    rng = _rng(223)
    data: list[Array] = [
        rng.standard_normal(70_000),
        _sprinkle_nonfinite(rng, rng.standard_normal(70_000)),
        rng.integers(0, U64_TOP, 70_000, dtype=np.uint64, endpoint=True),
        np.where(rng.random(70_000) < 0.1, NAT, rng.integers(0, 10**12, 70_000)).astype(np.int64),
        rng.random(70_000) < 0.5,
        1e300 * rng.standard_normal(70_000),
    ]
    no_gil_holding_calls()
    for x in data:
        m = Moments()
        check = MonotonicCheck()
        m.update(x)
        m.update_constant(10**9, x[0])
        check.update(x, 0)
        check.update_constant(5, x[1], x.shape[0])
        other = Moments()
        other.update(x[::-1])
        m.merge(other)
        m.result(rows=x.shape[0], exact=False)


def test_the_module_imports_only_the_standard_library_and_numpy() -> None:
    """Rule R14 (also enforced by ``tests/architecture.py``): no h5py, Qt or other TinyH5 module,
    and no memory mapping."""
    source = STATS_PATH.read_text(encoding="utf-8")
    imported = set(re.findall(r"^(?:from|import) ([\w.]+)", source, flags=re.MULTILINE))
    assert imported <= {
        "__future__",
        "math",
        "operator",
        "collections.abc",
        "dataclasses",
        "fractions",
        "typing",
        "numpy",
        "numpy.typing",
    }
    assert "mmap" not in source
    assert "memmap" not in source


def test_exact_mean_is_rounded_once() -> None:
    """The mean is the exact ``pivot + mean_s * scale`` rounded once to float64 (int64 values
    above 2**62 included) and never leaves ``[vmin, vmax]``, even next to DBL_MAX."""
    stamps = np.array([2**62 + 1, 2**62 + 2], dtype=np.int64)
    m = Moments()
    m.update(stamps)
    assert m.mean == float(Fraction(2**63 + 3, 2))
    tops = np.full(1_000, DBL_MAX)
    tops[::7] = np.nextafter(DBL_MAX, 0.0)
    m = Moments()
    for start in range(0, tops.shape[0], 13):
        m.update(tops[start : start + 13])
    assert m.mean is not None
    assert m.mean <= DBL_MAX
    assert m.vmax == DBL_MAX


@pytest.mark.parametrize("unit", ["D", "s", "ms", "us"])
def test_times_from_year_1_to_9999_in_their_own_unit(unit: str) -> None:
    """datetime64 columns aggregate as int64 counts of their own unit (NaT = -2**63), never
    nanoseconds (year 1 is outside int64 nanoseconds, rule 28): 0001-01-01 .. 9999-12-31 keep
    exact extremes, exact-reference moments, exact integer bins and their order."""
    rng = _rng(227, len(unit))
    dtype = np.dtype(f"datetime64[{unit}]")
    ends = np.array(["0001-01-01T00:00:00", "9999-12-31T23:59:59"]).astype(dtype)
    first, last = (int(v) for v in ends.view(np.int64))
    assert first < 0 < last  # before and after 1970 in the column's own unit
    counts = first + np.sort(rng.integers(0, last - first, 5_000, endpoint=True))
    counts[0], counts[-1] = first, last
    counts[rng.integers(1, 4_999, 50)] = NAT
    times = counts.astype(np.int64).view(dtype)
    assert str(times[0]).startswith("0001-01-01")
    assert str(times[-1]).startswith("9999-12-31")
    m = Moments()
    check = MonotonicCheck()
    for start, block in _blocks(times, _cuts(rng, times.shape[0])):
        m.update(block)
        check.update(block, start)
    assert (m.vmin, m.vmax) == (first, last)
    assert m.n_nan == int(np.isnat(times).sum())
    mean_err, std_err = _errors(m, orc.exact_moments(counts, nat=True))
    assert mean_err <= EXACT_RTOL
    assert std_err <= EXACT_RTOL
    assert check.sorted == "increasing"
    assert check.n_nan == m.n_nan
    hist = IntHistogram(first, last)
    hist.update(times)
    ref = orc.int_histogram(counts, first, last, FINE_BINS, nat=True)
    assert np.array_equal(hist.counts, ref.counts)
    assert hist.nan == m.n_nan


def test_counts_of_tens_of_billions_of_rows() -> None:
    """2.7 x 10**10 fill rows (a 10**10-row grid column's scale) through every accumulator's
    ``update_constant``: Python-int and int64 counts stay exact, the density snapshot
    saturates at 2**32 - 1, nothing is materialised."""
    rows = 27_000_000_000
    m = Moments()
    m.update_constant(rows, -2.0)
    m.update(np.array([4.0]))
    assert (m.n, m.vmin, m.vmax) == (rows + 1, -2.0, 4.0)
    assert m.mean == pytest.approx(float(Fraction(-2 * rows + 4, rows + 1)), rel=EXACT_RTOL)
    fixed = FixedHistogram(-2.0, 4.0)
    fixed.update_constant(rows, -2.0)
    ints = IntHistogram(0, 10**10)
    ints.update_constant(rows, 10**10)
    density = Density2D((0.0, 1.0), (0.0, 1.0), 4, 4)
    density.update_constant(rows, 0.5, 0.5)
    check = MonotonicCheck()
    check.update_constant(rows, 1.0, 0)
    check.update(np.array([0.5]), rows)
    assert (int(fixed.counts[0]), int(ints.counts[-1]), int(density.counts[2, 2])) == (rows,) * 3
    assert int(density.snapshot()[2, 2]) == 2**32 - 1
    assert (check.sorted, check.first_break_row) == ("decreasing", None)

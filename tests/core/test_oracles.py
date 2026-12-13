"""Self-checks of the Milestone 4 core oracles (``tests/core/oracles.py``, contract 8.1.1).

The oracles are the references of ``test_decimate.py``, ``test_pyramid.py`` and
``test_stats.py``; these tests pin them against hand-computed values, against each other (two
formulations of M4, float and rational pixel edges) and against NumPy or plain ``Fraction``
arithmetic, so a wrong oracle fails here rather than passing a wrong implementation. Each test
is fast (the module runs in about a second).
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.core import oracles as orc

I64 = np.iinfo(np.int64)
U64_TOP = 2**64 - 1


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------------- M4 records
def test_brute_m4_record_semantics_by_hand() -> None:
    """Contract 4.1.1 record semantics [DC1]: finite min/max, first rows holding them, raw first
    and last values, non-finite counts, NaN and -1 for a bucket without a finite value."""
    values = np.array([np.nan, 3.0, 1.0, 1.0, np.inf, 2.0, np.nan, -np.inf, 7.0, 7.0])
    rec = orc.brute_m4(values, 100, [100, 103, 106, 108, 110])
    assert rec.n == 4
    assert rec.start.tolist() == [100, 103, 106, 108]
    assert rec.stop.tolist() == [103, 106, 108, 110]
    assert np.array_equal(rec.vmin, [1.0, 1.0, np.nan, 7.0], equal_nan=True)
    assert np.array_equal(rec.vmax, [3.0, 2.0, np.nan, 7.0], equal_nan=True)
    assert rec.imin.tolist() == [102, 103, -1, 108]  # the first row holding the minimum
    assert rec.imax.tolist() == [101, 105, -1, 108]
    assert np.array_equal(rec.first, [np.nan, 1.0, np.nan, 7.0], equal_nan=True)
    assert np.array_equal(rec.last, [1.0, 2.0, -np.inf, 7.0], equal_nan=True)
    assert rec.nbad.tolist() == [1, 1, 2, 0]
    # Repeated edges are empty buckets and left out; edges outside the rows are refused.
    assert orc.brute_m4(values, 0, [0, 0, 5, 5, 10]).n == 2
    with pytest.raises(ValueError, match="leave the rows"):
        orc.brute_m4(values, 0, [0, 11])
    with pytest.raises(ValueError, match="non-decreasing"):
        orc.brute_m4(values, 0, [0, 5, 4])


def test_brute_m4_time_data_with_nat() -> None:
    nat = orc.NAT
    stamps = np.array([nat, 5, nat, nat, nat, 2], dtype=np.int64)
    rec = orc.brute_m4(stamps, 0, [0, 2, 5, 6], nat=True)
    assert rec.vmin.dtype == np.int64
    assert rec.vmin.tolist() == [5, nat, 2]
    assert rec.imin.tolist() == [1, -1, 5]
    assert rec.nbad.tolist() == [1, 3, 0]
    # datetime64 values aggregate as their int64 counts; NaT is the NAT code.
    dates = np.array(["2020-01-01", "NaT", "1970-01-02"], dtype="M8[D]")
    rec = orc.brute_m4(dates, 0, [0, 3], nat=True)
    assert rec.vmin.tolist() == [1]
    assert rec.vmax.tolist() == [18262]
    assert rec.nbad.tolist() == [1]


def _m4_cases() -> list[tuple[str, NDArray[Any], bool, str]]:
    """(name, values, nat, selector) over the kinds of contract 8.1.1."""
    rng = _rng(4)
    n = 4097
    walk = np.cumsum(rng.standard_normal(n))
    walk[100:300] = np.nan  # a NaN run across a level-1 boundary
    walk[2048:] = np.where(rng.random(n - 2048) < 0.5, np.nan, walk[2048:])  # a ragged half
    walk[5], walk[6], walk[7] = np.inf, -np.inf, -0.0
    ties = np.repeat(rng.integers(-3, 3, n // 8 + 1), 8)[:n].astype(np.float64)
    big = np.full(n, 2.0**53) + rng.integers(-2, 3, n)
    stamps = rng.integers(-(2**62), 2**62, n, dtype=np.int64)
    stamps[rng.random(n) < 0.1] = orc.NAT
    stamps[64:128] = orc.NAT  # a level-1 bucket without a finite value
    complex_values = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
    complex_values[9] = complex(np.nan, 1.0)
    return [
        ("f8 walk with NaN runs and infinities", walk, False, "value"),
        ("f8 ties", ties, False, "value"),
        ("f8 near 2**53", big, False, "value"),
        ("f8 1e300", 1e300 * rng.standard_normal(n), False, "value"),
        ("f4", rng.standard_normal(n).astype(np.float32), False, "value"),
        ("f2", rng.standard_normal(n).astype(np.float16), False, "value"),
        ("i1", rng.integers(-128, 128, n, dtype=np.int8), False, "value"),
        ("i8 near 2**62", rng.integers(2**62 - 50, 2**62 + 50, n, dtype=np.int64), False, "value"),
        ("u8 near 2**64", rng.integers(U64_TOP - 99, U64_TOP, n, dtype=np.uint64), False, "value"),
        ("bool", rng.random(n) < 0.3, False, "value"),
        ("int64 time with NAT", stamps, True, "value"),
        *[
            ("c16 " + part, complex_values, False, part)
            for part in ("abs", "phase", "real", "imag")
        ],
        ("c8 abs", complex_values.astype(np.complex64), False, "abs"),
    ]


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("size", [1, 63, 64, 65, 4097])
@pytest.mark.parametrize("case", _m4_cases(), ids=[c[0] for c in _m4_cases()])
def test_brute_m4_equals_the_reduceat_pyramid(
    case: tuple[str, NDArray[Any], bool, str], size: int, level: int
) -> None:
    """The two M4 oracles of contract 8.1.1 (a Python loop per bucket, ``np.fmin.reduceat``)
    agree on every field, ``first``/``last`` bit for bit."""
    name, values, nat, selector = case
    part = values[:size]
    brute = orc.brute_level(part, level, nat=nat, selector=selector)
    fast = orc.reduceat_level(part, level, nat=nat, selector=selector)
    assert orc.compare_records(fast, brute) == [], name
    assert brute.n == -(-size // 64**level)
    agg = orc.agg_values(part, selector)
    assert brute.vmin.dtype == agg.dtype
    good = brute.imin >= 0
    assert np.array_equal(agg[brute.imin[good]], brute.vmin[good])
    assert np.array_equal(agg[brute.imax[good]], brute.vmax[good])


def test_agg_values_and_compare_records() -> None:
    assert orc.agg_values(np.array([True, False])).dtype == np.uint8
    assert orc.agg_values(np.array([1.5], dtype=np.float16)).dtype == np.float32
    assert orc.agg_values(np.array([1 + 1j], dtype=np.complex64), "real").dtype == np.float32
    with pytest.raises(ValueError, match="need a part"):
        orc.agg_values(np.array([1j]))
    with pytest.raises(ValueError, match="complex values only"):
        orc.agg_values(np.array([1.0]), "abs")
    a = orc.brute_m4(np.array([1.0, np.nan, 2.0]), 0, [0, 3])
    b = orc.brute_m4(np.array([1.0, np.nan, 2.0]), 0, [0, 3])
    assert orc.compare_records(a, b) == []
    c = orc.brute_m4(np.array([1.0, np.nan, 3.0]), 0, [0, 3])
    assert [p.partition(":")[0] for p in orc.compare_records(c, a)] == ["vmax[0]", "last[0]"]
    # first/last compare bitwise: -0.0 and 0.0 differ there, nowhere else.
    z0 = orc.brute_m4(np.array([0.0, 1.0]), 0, [0, 2])
    z1 = orc.brute_m4(np.array([-0.0, 1.0]), 0, [0, 2])
    assert [p.partition(":")[0] for p in orc.compare_records(z1, z0)] == ["first[0]"]
    assert orc.compare_records(z1, z0, bitwise_first_last=False) == []


# ---------------------------------------------------------------------------------- edges
@pytest.mark.parametrize(
    ("start", "stop", "nbuckets"),
    [(0, 10, 3), (5, 5, 4), (7, 1_000_007, 1200), (0, I64.max, 1000), (-(2**40), 2**62, 4999)],
)
def test_even_edges_ref(start: int, stop: int, nbuckets: int) -> None:
    """Python-int edges [DC9]: both ends exact, ``r`` buckets of ``q + 1`` rows and the others of
    ``q``, with ``q, r = divmod(n, nbuckets)``."""
    edges = orc.even_edges_ref(start, stop, nbuckets)
    assert len(edges) == nbuckets + 1
    assert (edges[0], edges[-1]) == (start, stop)
    q, r = divmod(stop - start, nbuckets)
    widths = [b - a for a, b in itertools.pairwise(edges)]
    assert set(widths) <= {q, q + 1}
    assert widths.count(q + 1) == r
    assert edges == [start + (i * (stop - start)) // nbuckets for i in range(nbuckets + 1)]
    with pytest.raises(ValueError, match="at least one bucket"):
        orc.even_edges_ref(0, 1, 0)


def test_even_edges_ref_where_a_float_formula_fails() -> None:
    """The reason for Python ints [DC9]: at n near 2**63 a float formula is off by many rows."""
    n = I64.max
    edges = orc.even_edges_ref(0, n, 7)
    assert edges[-1] == n
    floats = [int(i * (float(n) / 7)) for i in range(8)]
    assert floats != edges


@pytest.mark.parametrize(
    ("left", "width"), [(58.0, 1141.0), (26.3, 1172.7), (0.0, 1200.0), (0.25, 3839.5)]
)
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize(
    "view",
    [
        (0.0, 4097.0, 4097),
        (-37.5, 1000.25, 1000),
        (1.25e6, 3.5e6, 10**7),
        (0.0, 2.68e10, 26_843_545_600),
        (1.2e10, 1.2e10 + 977.0, 26_843_545_600),
    ],
)
def test_pixel_edges_float_and_rational_agree(
    left: float, width: float, stride: int, view: tuple[float, float, int]
) -> None:
    """The device-pixel grid of contract 4.1.1 / 3.6 #2 [CS1]: the per-boundary float edges equal
    the exact rational ones except at boundaries within 8 ulps of a row (named by
    ``boundary_ambiguity``); edges are int64, strictly increasing, inside [0, n], and their
    count is at most the number of boundaries."""
    x0, x1, n = view
    got = orc.brute_pixel_edges(x0, x1, left, width, n, stride=stride)
    exact = orc.exact_pixel_edges(x0, x1, left, width, n, stride=stride)
    bounds = orc.brute_boundaries(x0, x1, left, width, stride=stride)
    k0, k1 = math.floor(left / stride), math.ceil((left + width) / stride)
    assert len(bounds) == k1 - k0 + 1
    assert got.dtype == np.int64
    assert bool(np.all(np.diff(got) > 0))
    assert int(got[0]) >= 0
    assert int(got[-1]) <= n
    # Per boundary: the float row and the exact row differ only where the oracle says so.
    fx0, fx1, fleft, fwidth = (Fraction(v) for v in (x0, x1, left, width))
    per_float = [min(max(math.ceil(b), 0), n) for b in bounds]
    per_exact = [
        min(max(math.ceil(fx0 + (Fraction(stride * k) - fleft) * (fx1 - fx0) / fwidth), 0), n)
        for k in range(k0, k1 + 1)
    ]
    differ = {i for i, (a, b) in enumerate(zip(per_float, per_exact, strict=True)) if a != b}
    ambiguous = set(orc.boundary_ambiguity(x0, x1, left, width, stride=stride))
    assert differ <= ambiguous
    if not ambiguous:
        assert got.tolist() == exact.tolist()
    # A boundary on the view's left device edge maps to x0.
    if float(left).is_integer() and int(left) % stride == 0:
        assert bounds[0] == x0


def test_pixel_edges_by_hand_and_under_log_x() -> None:
    # 10 rows over 4 device pixels from device x 0: boundaries 0, 2.5, 5, 7.5, 10.
    assert orc.brute_boundaries(0.0, 10.0, 0.0, 4.0) == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert orc.brute_pixel_edges(0.0, 10.0, 0.0, 4.0, 10).tolist() == [0, 3, 5, 8, 10]
    # A fractional left edge adds the partial column on each side.
    assert len(orc.brute_boundaries(0.0, 10.0, 0.5, 4.0)) == 6
    # Stride 2: every other device column.
    assert orc.brute_boundaries(0.0, 8.0, 0.0, 8.0, stride=2) == [0.0, 2.0, 4.0, 6.0, 8.0]
    # Log X: plot x is log10 of the row; boundaries 10**v, an overflow gives inf (clipped to n).
    log_bounds = orc.brute_boundaries(0.0, 3.0, 0.0, 3.0, log_x=True)
    assert log_bounds == [1.0, 10.0, 100.0, 1000.0]
    assert orc.brute_pixel_edges(0.0, 3.0, 0.0, 3.0, 500, log_x=True).tolist() == [1, 10, 100, 500]
    assert orc.brute_boundaries(300.0, 400.0, 0.0, 1.0, log_x=True)[-1] == math.inf
    with pytest.raises(ValueError, match="stride"):
        orc.brute_boundaries(0.0, 1.0, 0.0, 0.0)


@pytest.mark.parametrize("decreasing", [False, True])
@pytest.mark.parametrize("shape", ["clean", "nan gaps", "nan start", "nan end", "ties", "inf"])
def test_x_buckets_match_searchsorted_on_the_filled_column(shape: str, decreasing: bool) -> None:
    """Contract 4.1.1 ``pixel_edges_by_x``: ``searchsorted(fill_forward(x), boundaries, "left")``
    puts every finite row in the bucket ``brute_x_buckets`` gives it [DC20][CS3]."""
    rng = _rng(11)
    n = 2000
    x = np.cumsum(rng.uniform(0.0, 2.0, n))
    if shape == "ties":
        x = np.floor(x / 5.0) * 5.0
    if shape == "nan gaps":
        x[rng.random(n) < 0.2] = np.nan
        x[500:700] = np.nan
    if shape == "nan start":
        x[:40] = np.nan
    if shape == "nan end":
        x[-40:] = np.nan
    if shape == "inf":
        x[[3, 900]] = np.inf
    bounds = np.linspace(-10.0, float(np.nanmax(x[np.isfinite(x)])) + 10.0, 301).tolist()
    finite = np.isfinite(x)
    if decreasing:
        x = x[::-1].copy()
        finite = finite[::-1]
    buckets = orc.brute_x_buckets(x, bounds)
    assert bool(np.all(buckets[~finite] == orc.NO_POSITION))
    filled = orc.brute_fill_forward(x)
    if decreasing:  # searched reversed, as contract 4.1.1 says
        rev = filled[::-1]
        edges = np.searchsorted(rev, bounds, side="left").astype(np.int64)
        rows = np.flatnonzero(finite[::-1])
    else:
        edges = np.searchsorted(filled, bounds, side="left").astype(np.int64)
        rows = np.flatnonzero(finite)
    ref = buckets[::-1] if decreasing else buckets
    assert orc.buckets_of_rows(edges, rows).tolist() == ref[rows].tolist()


def test_brute_fill_forward() -> None:
    x = np.array([np.nan, 1.0, np.nan, np.inf, 3.0, np.nan])
    assert orc.brute_fill_forward(x).tolist() == [1.0, 1.0, 1.0, 1.0, 3.0, 3.0]
    assert orc.brute_fill_forward(x, 0.5).tolist() == [0.5, 1.0, 1.0, 1.0, 3.0, 3.0]
    stamps = np.array([orc.NAT, 4, orc.NAT, 9], dtype=np.int64)
    assert orc.brute_fill_forward(stamps, nat=True).tolist() == [4, 4, 4, 9]
    assert orc.brute_fill_forward(stamps, 2, nat=True).tolist() == [2, 4, 4, 9]
    empty = np.array([np.nan, np.nan])
    same = orc.brute_fill_forward(empty)
    assert np.isnan(same).all()
    assert same is not empty
    assert orc.brute_fill_forward(empty, 7.0).tolist() == [7.0, 7.0]


@pytest.mark.parametrize(
    ("values", "label", "first_break", "bad"),
    [
        ([1.0, 2.0, np.nan, 2.0, 5.0], "increasing", None, 1),
        ([5.0, 4.0, np.nan, 1.0], "decreasing", None, 1),
        ([3.0, 3.0, 3.0], "constant", None, 0),
        ([1.0, np.nan, 0.0, 2.0], "no", 3, 1),  # first a decrease (row 2), then an increase
        ([1.0, 2.0, np.nan, 1.5, 3.0], "no", 3, 1),  # an inversion hidden behind a NaN
        ([np.nan, np.nan], "constant", None, 2),
    ],
)
def test_brute_sortedness(
    values: list[float], label: str, first_break: int | None, bad: int
) -> None:
    result = orc.brute_sortedness(np.array(values), row0=0)
    assert (result.sorted, result.first_break_row, result.n_nonfinite) == (label, first_break, bad)
    shifted = orc.brute_sortedness(np.array(values), row0=1000)
    assert shifted.first_break_row == (None if first_break is None else first_break + 1000)


def test_brute_sortedness_uint64_and_nat() -> None:
    u = np.array([2**63 + 1, 2**63 + 2, U64_TOP], dtype=np.uint64)
    assert orc.brute_sortedness(u).sorted == "increasing"
    stamps = np.array([3, orc.NAT, 2], dtype=np.int64)
    assert orc.brute_sortedness(stamps, nat=True).sorted == "decreasing"
    assert orc.brute_sortedness(stamps).sorted == "no"  # without nat, NAT is the int64 minimum


# ---------------------------------------------------------------------------------- statistics
def _fraction_moments(values: list[float] | list[int]) -> tuple[Fraction, Fraction]:
    fr = [Fraction(v) for v in values]
    mean = sum(fr, Fraction(0)) / len(fr)
    return mean, sum((f * f for f in fr), Fraction(0)) / len(fr) - mean * mean


@pytest.mark.parametrize(
    "values",
    [
        [orc.DBL_MAX, -orc.DBL_MAX, orc.DBL_MAX, 1.0, 5e-324],
        [1e-310, -2.5e-320, 3.0, -7.25, 1e300, 0.0, -0.0],
        [1e15 + 0.5, 1e15 + 1.0, 1e15 + 3.75],
        [0.1] * 7,
        [2.0**-1074],
    ],
)
def test_exact_moments_equal_plain_fractions(values: list[float]) -> None:
    """The mantissa sums of :func:`exact_moments` are exact: they equal ``Fraction`` arithmetic,
    including ±DBL_MAX and subnormals; NaN and ±Inf are left out."""
    noisy = np.array([*values, np.nan, np.inf, -np.inf])
    got = orc.exact_moments(noisy)
    mean, var = _fraction_moments(values)
    assert (got.n, got.mean, got.var) == (len(values), mean, var)
    assert got.total == mean * len(values)


def test_exact_moments_of_integers_and_empty_input() -> None:
    ints = [I64.min, I64.max, -1, 0, 12_345]
    got = orc.exact_moments(np.array(ints, dtype=np.int64))
    assert (got.mean, got.var) == _fraction_moments(ints)
    unsigned = [U64_TOP, 2**63 + 5, 0, 7]
    got = orc.exact_moments(np.array(unsigned, dtype=np.uint64))
    assert (got.mean, got.var) == _fraction_moments(unsigned)
    stamps = np.array([orc.NAT, 10, 20], dtype=np.int64)
    assert orc.exact_moments(stamps, nat=True).mean == 15
    none = orc.exact_moments(np.array([np.nan]))
    assert none.n == 0
    assert (none.mean, none.var, none.mean_float, none.std_float) == (None, None, None, None)
    assert orc.exact_mean_std(np.array([np.nan])) is None
    with pytest.raises(ValueError, match="no exact moments"):
        orc.exact_moments(np.array(["a"]))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(Fraction(4), 2.0), (Fraction(1, 4), 0.5), (Fraction(0), 0.0), (Fraction(9, 10**600), 3e-300)],
)
def test_fraction_sqrt(value: Fraction, expected: float) -> None:
    assert orc.fraction_sqrt(value) == pytest.approx(expected, rel=2.3e-16, abs=0.0)
    with pytest.raises(ValueError, match="no real square root"):
        orc.fraction_sqrt(Fraction(-1))


def test_fraction_sqrt_beyond_float_range_of_the_square() -> None:
    """The variance of ±DBL_MAX data is about 3e616, beyond float64; its root is not."""
    var = Fraction(orc.DBL_MAX) ** 2
    assert orc.fraction_sqrt(var) == orc.DBL_MAX
    assert orc.fraction_sqrt(Fraction(2)) == math.sqrt(2.0)


def _stats_case(case: str, rng: np.random.Generator, n: int) -> NDArray[Any]:
    if case == "N(0,1)":
        return rng.standard_normal(n)
    if case == "1e9+N":
        return 1e9 + rng.standard_normal(n)
    if case == "1e15+U(0,4)":
        return 1e15 + rng.uniform(0.0, 4.0, n)
    if case == "1e300*N":
        return 1e300 * rng.standard_normal(n)
    if case == "1e-200*N":
        return 1e-200 * rng.standard_normal(n)
    if case == "+-DBL_MAX":
        return rng.choice([orc.DBL_MAX, -orc.DBL_MAX, 1.0], n)
    assert case == "f4 fills"
    normal = rng.standard_normal(n).astype(np.float32)
    return np.where(rng.random(n) < 0.1, np.float32(9.97e36), normal)


@pytest.mark.parametrize(
    "case", ["N(0,1)", "1e9+N", "1e15+U(0,4)", "1e300*N", "1e-200*N", "+-DBL_MAX", "f4 fills"]
)
def test_scaled_fsum_agrees_with_the_exact_reference(case: str) -> None:
    """The overflow-safe scaled fsum [TS5] is within 1e-12 of the exact mean and std (contract
    8.1.1's tolerance for the stats) on the hard inputs, where NumPy overflows or loses
    digits."""
    values = _stats_case(case, _rng(21), 5000)
    exact = orc.exact_mean_std(values)
    fast = orc.scaled_fsum_mean_std(values)
    assert exact is not None
    assert fast is not None
    mean, std = exact
    assert math.isfinite(std)
    scale = max(abs(mean), std)
    assert abs(fast[0] - mean) <= 1e-12 * scale
    assert abs(fast[1] - std) <= 1e-12 * std
    if case == "+-DBL_MAX":
        with np.errstate(over="ignore", invalid="ignore"):
            assert not math.isfinite(float(np.std(values)))  # why the oracles exist [TS5]


def test_brute_counts() -> None:
    values = np.array([np.nan, 1.0, -np.inf, np.inf, np.inf, -3.0])
    assert orc.brute_counts(values) == {
        "n": 6,
        "n_finite": 2,
        "n_nan": 1,
        "n_posinf": 2,
        "n_neginf": 1,
        "min": -3.0,
        "max": 1.0,
    }
    u = orc.brute_counts(np.array([U64_TOP, 2**63 + 5], dtype=np.uint64))
    assert (u["min"], u["max"]) == (2**63 + 5, U64_TOP)  # exact Python ints, no wrap
    t = orc.brute_counts(np.array([orc.NAT, 5], dtype=np.int64), nat=True)
    assert (t["n_nan"], t["min"], t["max"]) == (1, 5, 5)
    assert orc.brute_counts(np.array([np.nan]))["min"] is None


# ---------------------------------------------------------------------------------- histograms
@pytest.mark.parametrize(
    ("lo", "hi"), [(0.0, 1.0), (-3.5, 7.25), (1e15, 1e15 + 4096.0), (2.0, 2.0)]
)
@pytest.mark.parametrize("nbins", [10, 100, 2400])
def test_histogram_edges_are_numpys(lo: float, hi: float, nbins: int) -> None:
    edges = orc.histogram_edges(lo, hi, nbins)
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    want = np.histogram_bin_edges(np.zeros(0), bins=nbins, range=(lo, hi))
    assert np.array_equal(edges, want)


def test_histogram_edges_refuse_bins_narrower_than_the_float_spacing() -> None:
    """Like NumPy, the oracle refuses edges it cannot make distinct (1e15 .. 1e15 + 4 in 100 bins
    of 0.04 where the float spacing is 0.125) rather than returning repeated edges."""
    assert orc.histogram_edges(1e15, 1e15 + 4.0, 10).shape == (11,)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite-sized bins"):
        orc.histogram_edges(1e15, 1e15 + 4.0, 100)


def test_histogram_edges_at_half_scale_beyond_dbl_max_over_two() -> None:
    """[TS5]: NumPy cannot build edges over ±DBL_MAX; the half-scale edges are finite, strictly
    increasing, pinned to both ends and within rounding of the ideal edges."""
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite-sized bins"):
        np.histogram_bin_edges(np.zeros(0), bins=4, range=(-orc.DBL_MAX, orc.DBL_MAX))
    with np.errstate(all="raise"):  # no overflow inside the oracle
        edges = orc.histogram_edges(-orc.DBL_MAX, orc.DBL_MAX, 4)
        many = orc.histogram_edges(-orc.DBL_MAX, orc.DBL_MAX, 2400)
        sentinel = orc.histogram_edges(-orc.DBL_MAX, 1.0, 100)
    ideal = [-orc.DBL_MAX, -orc.DBL_MAX / 2, 0.0, orc.DBL_MAX / 2, orc.DBL_MAX]
    assert (float(edges[0]), float(edges[-1])) == (-orc.DBL_MAX, orc.DBL_MAX)
    np.testing.assert_allclose(edges, ideal, rtol=1e-15, atol=0.0)
    for e in (many, sentinel):
        assert bool(np.all(np.isfinite(e)))
        assert bool(np.all(np.diff(e) > 0))
    assert float(sentinel[-1]) == 1.0
    forced = orc.histogram_edges(0.0, 1.0, 10, half_scale=True)
    np.testing.assert_allclose(forced, np.linspace(0.0, 1.0, 11), rtol=0.0, atol=1e-16)
    with pytest.raises(ValueError, match="finite lo <= hi"):
        orc.histogram_edges(1.0, 0.0, 10)


def test_brute_histogram_counts_edges_and_outsiders() -> None:
    values = np.array([0.0, 0.5, 1.0, 2.0, 2.0, -1.0, 3.0, np.nan, np.inf, -np.inf])
    ref = orc.brute_histogram(values, 0.0, 2.0, 4)
    assert ref.edges.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert ref.counts.tolist() == [1, 1, 1, 2]  # a value on an edge goes up; the last bin closed
    assert (ref.below, ref.above, ref.nan) == (2, 2, 1)
    rng = _rng(31)
    data = rng.standard_normal(10_000)
    ref = orc.brute_histogram(data, float(data.min()), float(data.max()), 100)
    want, _ = np.histogram(data, bins=100)
    assert ref.counts.tolist() == want.tolist()


@pytest.mark.parametrize(
    ("lo", "hi", "nbins", "width"),
    [
        (0, 9, 100, 1),
        (-5, 5, 10, 2),
        (0, 10**6 - 1, 100, 10_010),
        (U64_TOP - 999, U64_TOP, 10, 100),
    ],
)
def test_int_histogram(lo: int, hi: int, nbins: int, width: int) -> None:
    rng = _rng(41)
    dtype = np.uint64 if hi > I64.max else np.int64
    values = np.array(
        [lo + int(v) for v in rng.integers(0, hi - lo + 1, 3000, dtype=np.uint64)], dtype=dtype
    )
    ref = orc.int_histogram(values, lo, hi, nbins)
    assert ref.width == width
    assert int(ref.counts.sum()) == 3000
    assert (ref.below, ref.above) == (0, 0)
    for j in (0, ref.counts.shape[0] - 1):
        low = lo + j * ref.width
        inside = [int(v) for v in values.tolist() if low <= int(v) < low + ref.width]
        assert int(ref.counts[j]) == len(inside)
    edges = orc.int_display_edges(ref)
    assert edges[0] == float(Fraction(2 * lo - 1, 2))
    assert edges.shape[0] == ref.counts.shape[0] + 1


def test_int_histogram_one_bar_per_value_and_outsiders() -> None:
    ref = orc.int_histogram(np.array([1, 2, 2, 5, 0, 9], dtype=np.int64), 1, 5, 100)
    assert (ref.width, ref.counts.tolist(), ref.below, ref.above) == (1, [1, 2, 0, 0, 1], 1, 1)
    assert orc.int_display_edges(ref).tolist() == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    with pytest.raises(ValueError, match="lo <= hi"):
        orc.int_histogram(np.array([1]), 2, 1, 10)


def test_brute_density_matches_histogram2d_and_counts_log_drops() -> None:
    rng = _rng(51)
    x = rng.standard_normal(5000)
    y = 2.0 * x + rng.standard_normal(5000)
    x[:10] = np.nan
    ref = orc.brute_density(x, y, x_range=(-2.0, 2.0), y_range=(-4.0, 4.0), nx=40, ny=30)
    finite = np.isfinite(x) & np.isfinite(y)
    want, _, _ = np.histogram2d(
        x[finite], y[finite], bins=(40, 30), range=((-2.0, 2.0), (-4.0, 4.0))
    )
    assert ref.counts.shape == (30, 40)  # row-major: counts[iy, ix]
    assert ref.counts.tolist() == want.T.astype(np.int64).tolist()
    assert ref.n_in == int(ref.counts.sum())
    assert ref.n_in + ref.n_dropped == 5000
    log = orc.brute_density(
        x, y, x_range=(-3.0, 1.0), y_range=(-3.0, 1.0), nx=8, ny=8, log_x=True, log_y=True
    )
    assert log.n_nonpositive == int((finite & ((x <= 0) | (y <= 0))).sum())
    assert log.n_in == int(log.counts.sum())


# ---------------------------------------------------------------------------------- raster
def _m4_points(values: NDArray[np.float64], edges: NDArray[np.int64]) -> NDArray[np.int64]:
    """The rows M4 draws per bucket: first, the two extremes in row order, last [DC10]."""
    rec = orc.brute_m4(values, 0, edges)
    rows = np.stack(
        [rec.start, np.minimum(rec.imin, rec.imax), np.maximum(rec.imin, rec.imax), rec.stop - 1],
        axis=1,
    )
    return rows.reshape(-1)


@pytest.mark.parametrize("kind", ["random walk", "noise with spikes", "sine"])
@pytest.mark.parametrize(("width", "views"), [(1200, 128), (3840, 32)])
def test_pixel_aligned_m4_lights_the_same_pixels(kind: str, width: int, views: int) -> None:
    """[DC2] under the column-coverage raster: M4 on buckets aligned with the device pixels lights
    exactly the pixels of drawing every point; buckets two pixels wide do not (the negative
    control the raster must detect)."""
    rng = _rng(61)
    n = width * views  # an exact number of rows per pixel: every boundary is a whole row
    rows = np.arange(n, dtype=np.float64)
    noise = rng.standard_normal(n)
    if kind == "random walk":
        values = np.cumsum(noise)
    elif kind == "noise with spikes":
        values = noise + np.where(rng.random(n) < 0.001, 25.0, 0.0)
    else:
        values = np.sin(rows / 900.0) + 0.05 * noise
    lo, hi = float(values.min()), float(values.max())

    def raster(picked: NDArray[np.int64] | slice) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return orc.raster_columns(
            rows[picked], values[picked], x0=0.0, x1=float(n), y0=lo, y1=hi, width=width, height=800
        )

    full = raster(slice(None))
    edges = orc.brute_pixel_edges(0.0, float(n), 0.0, float(width), n)
    assert edges.shape[0] == width + 1
    diff, columns, lit = orc.diff_pixels(raster(_m4_points(values, edges)), full)
    assert (diff, columns) == (0, 0)
    assert lit > width
    coarse = orc.brute_pixel_edges(0.0, float(n), 0.0, float(width), n, stride=2)
    assert orc.diff_pixels(raster(_m4_points(values, coarse)), full)[0] > 0


def test_raster_breaks_at_non_finite_points_and_reports_unlit_columns() -> None:
    x = np.array([0.5, 1.5, 2.5, 3.5])
    y = np.array([0.5, np.nan, 2.5, 3.5])
    lo, hi = orc.raster_columns(x, y, x0=0.0, x1=4.0, y0=0.0, y1=4.0, width=4, height=4)
    assert lo.tolist() == [0, 1, 2, 3]
    # Column 1 is unlit (lo > hi): no segment touches the NaN point; the segment from (2.5, 2.5)
    # to (3.5, 3.5) crosses the edge x = 3 at y = 3, which lights row 3 of columns 2 and 3.
    assert hi.tolist() == [0, 0, 3, 3]
    assert orc.diff_pixels((lo, hi), (lo, hi)) == (0, 0, 4)

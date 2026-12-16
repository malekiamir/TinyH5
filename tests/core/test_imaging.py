"""core.imaging (Milestone 5a contract 4.1.1, 8.1.1).

* ``overview_factors`` against brute force over powers of two, from 1 × 1 to 10**10 × 10**6
  (Python ints): square factors minimal; stretched factors fit, are not over-reduced and are
  balanced (``/grid_1e10x1e6`` 1,193 × 977 pixels, 10**8 × 128 -> (8192, 1));
  ``reduce_factors`` / ``reduced_shape`` integer-exact; ``band_rows`` an lcm;
  ``exact_in_float32``.
* ``BlockAccumulator`` equals brute force (offset + mean of the finite stored pixels of each
  kr × kc block, fill counted where no window replaced it) for kr, kc in {1, 2, 3, 7, 64, 512},
  windows cut at random places not aligned to the factors and added in any order, every real
  dtype and complex parts, NaN / ±Inf, NaN and finite fills, RGB/RGBA rounding; the precision
  cases of review M2 (f8 1e9 + 0.5 k, int64 ns, uint64 near 2**63, int64 spanning more than
  2**63, f8 1e39 and 3e300).
* ``percentile_levels``, ``symmetric_levels`` and ``map_to_index`` against brute force; slices
  covering any split; nothing warns (every test runs with warnings as errors).
"""

from __future__ import annotations

import gc
import itertools
import math
import statistics
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import property_trials
from tests.timing import limit
from tinyh5.core import imaging as im
from tinyh5.core.imaging import (
    FLOAT32_MAX,
    MAP_SLICE_PIXELS,
    NAN_INDEX,
    PERCENTILE_SAMPLES,
    BlockAccumulator,
    band_rows,
    exact_in_float32,
    map_to_index,
    overview_factors,
    percentile_levels,
    reduce_factors,
    reduced_shape,
    rgb_block_means,
    symmetric_levels,
)

pytestmark = pytest.mark.filterwarnings("error")

FACTORS = (1, 2, 3, 7, 64, 512)
#: Pixels of one property-test image at most (the brute force walks every block).
MAX_PIXELS = 1 << 18
EPS64 = 2.0**-52


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng([20261114, *key])


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------------- factors
def _smallest_square(rows: int, cols: int, cap: int) -> int:
    """Brute force: the smallest power of two f with ceil(rows/f) * ceil(cols/f) <= cap."""
    for e in range(80):
        f = 1 << e
        if _ceil(rows, f) * _ceil(cols, f) <= cap:
            return f
    raise AssertionError("no power fits")


def _greedy(rows: int, cols: int, cap: int) -> tuple[int, int]:
    """The stretched rule as the contract words it, step by step."""
    fr = fc = 1
    while _ceil(rows, fr) * _ceil(cols, fc) > cap:
        if _ceil(rows, fr) >= _ceil(cols, fc):
            fr *= 2
        else:
            fc *= 2
    return fr, fc


def _check_stretched(rows: int, cols: int, cap: int, fr: int, fc: int) -> None:
    assert type(fr) is int
    assert type(fc) is int
    assert fr & (fr - 1) == 0
    assert fc & (fc - 1) == 0
    r, c = _ceil(rows, fr), _ceil(cols, fc)
    assert r * c <= cap
    if (fr, fc) != (1, 1):
        assert 2 * r * c > cap  # the last doubling was needed: not over-reduced
    if fr > 1:
        assert c <= 2 * r  # balanced: the rows were never reduced below half the columns
    if fc > 1:
        assert r < 2 * c
    assert (fr, fc) == _greedy(rows, cols, cap)


@pytest.mark.parametrize(
    ("rows", "cols", "square", "expected"),
    [
        (1, 1, True, (1, 1)),
        (1, 1, False, (1, 1)),
        (0, 0, False, (1, 1)),
        (2048, 2048, True, (2, 2)),
        (512, 512, True, (1, 1)),
        (1_049_076, 131_372, True, (512, 512)),  # /sparse: 2049 × 257
        (10**10, 10**6, True, (131_072, 131_072)),  # the sliver of review M1: 76,294 × 8
        (10**10, 10**6, False, (1 << 23, 1 << 10)),  # 1,193 × 977
        (10**8, 128, False, (8192, 1)),
        (128, 10**8, False, (1, 8192)),
        (10**6, 50_000, False, (1024, 32)),  # /contig_2d_400g, 20:1: stretched
    ],
)
def test_overview_factors_known_shapes(
    rows: int, cols: int, *, square: bool, expected: tuple[int, int]
) -> None:
    fr, fc = overview_factors(rows, cols, square=square)
    assert (fr, fc) == expected
    assert type(fr) is int
    assert type(fc) is int


def test_grid_overview_is_stretched_not_a_sliver() -> None:
    fr, fc = overview_factors(10**10, 10**6, square=False)
    assert reduced_shape(10**10, 10**6, fr, fc) == (1_193, 977)
    assert reduced_shape(10**8, 128, *overview_factors(10**8, 128, square=False)) == (12_208, 128)
    square = overview_factors(10**10, 10**6, square=True)
    assert reduced_shape(10**10, 10**6, *square) == (76_294, 8)


def test_overview_factors_brute_force() -> None:
    rng = _rng(1)
    caps = (1, 2, 3, 1000, 1 << 16, 1 << 20, 1 << 21)
    for _ in range(20 * property_trials()):
        rows = int(10 ** rng.uniform(0, 10)) if rng.random() < 0.9 else int(rng.integers(0, 4))
        cols = int(10 ** rng.uniform(0, 6)) if rng.random() < 0.9 else int(rng.integers(0, 4))
        cap = int(rng.choice(caps))
        f = overview_factors(rows, cols, cap, square=True)
        smallest = _smallest_square(rows, cols, cap)
        assert f == (smallest, smallest), (rows, cols, cap)
        fr, fc = overview_factors(rows, cols, cap, square=False)
        _check_stretched(rows, cols, cap, fr, fc)
    # NumPy integers are accepted; the result is still Python ints.
    fr, fc = overview_factors(np.int64(10**10), np.uint64(10**6), square=False)  # type: ignore[arg-type]
    assert (type(fr), type(fc)) == (int, int)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((-1, 5), ValueError),
        ((5, 5, 0), ValueError),
        ((5.0, 5), TypeError),
        ((True, 5), TypeError),
    ],
)
def test_overview_factors_refuses_bad_arguments(args: tuple[Any, ...], error: type) -> None:
    with pytest.raises(error):
        overview_factors(*args, square=False)


def test_reduce_factors_and_reduced_shape_are_exact() -> None:
    rng = _rng(2)
    for _ in range(20 * property_trials()):
        rows = int(rng.integers(0, 1 << 62)) if rng.random() < 0.5 else int(rng.integers(0, 5000))
        cols = int(rng.integers(0, 1 << 40)) if rng.random() < 0.5 else int(rng.integers(0, 5000))
        th, tw = int(rng.integers(1, 4000)), int(rng.integers(1, 4000))
        kr, kc = reduce_factors(rows, cols, th, tw, square=False)
        assert kr == max(1, _ceil(rows, th))
        assert kc == max(1, _ceil(cols, tw))
        assert type(kr) is int
        assert type(kc) is int
        out_r, out_c = reduced_shape(rows, cols, kr, kc)
        assert out_r == _ceil(rows, kr)
        assert out_c == _ceil(cols, kc)
        assert out_r <= th
        assert out_c <= tw
        if kr > 1:
            assert (kr - 1) * th < rows  # and kr is the smallest factor that does
        sq = reduce_factors(rows, cols, th, tw, square=True)
        assert sq == (max(kr, kc), max(kr, kc))
    assert reduce_factors(0, 0, 1, 1, square=True) == (1, 1)
    assert reduced_shape(0, 7, 3, 3) == (0, 3)
    with pytest.raises(ValueError, match="target_rows"):
        reduce_factors(10, 10, 0, 5, square=False)
    with pytest.raises(ValueError, match="kr"):
        reduced_shape(10, 10, 0, 1)


def test_band_rows_is_an_lcm_or_a_window_multiple() -> None:
    rng = _rng(3)
    for _ in range(10 * property_trials()):
        fr = 1 << int(rng.integers(0, 24))
        tile = int(rng.choice([0, 1, 7, 64, 196, 999, 1024, 4096, int(rng.integers(1, 10**6))]))
        window = int(rng.integers(1, 10**6))
        band = band_rows(fr, tile, window)
        if tile:
            assert band == math.lcm(fr, tile)
            assert band % fr == 0
            assert band % tile == 0
        else:
            assert band == fr * _ceil(window, fr)
            assert band % fr == 0
            assert band >= window
            assert band - window < fr
    assert band_rows(8, 999, 5) == 7992
    assert band_rows(4, 0, 9) == 12
    with pytest.raises(ValueError, match="fr"):
        band_rows(0, 4, 4)


@pytest.mark.parametrize(
    ("dtype", "exact"),
    [
        ("?", True),
        ("i1", True),
        ("u1", True),
        ("<i2", True),
        (">u2", True),
        ("f2", True),
        ("<f4", True),
        (">f4", True),
        ("i4", False),
        ("u4", False),
        ("i8", False),
        ("u8", False),
        ("f8", False),
        ("c8", False),
        ("c16", False),
        ("M8[ns]", False),
        ("m8[s]", False),
        ("S4", False),
        ("O", False),
        ([("a", "u1")], False),
        (("u1", (3,)), False),
    ],
)
def test_exact_in_float32(dtype: Any, *, exact: bool) -> None:
    assert exact_in_float32(np.dtype(dtype)) is exact


# ---------------------------------------------------------------------- brute force means
def _exact_residual_mean(stored: list[Any], fill_n: int, fill: Any, offset: Any) -> Fraction:
    """Mean of (value - offset) over the stored values plus ``fill_n`` fill pixels, exactly."""
    off = Fraction(offset)
    total = sum((Fraction(v) - off for v in stored), Fraction(0))
    if fill_n:
        total += fill_n * (Fraction(fill) - off)
    return total / (len(stored) + fill_n)


@dataclass
class _Case:
    values: NDArray[Any]  # the stored pixels
    written: NDArray[np.bool_]  # pixels replaced by a window
    fill: float | int | None
    offset: int | float
    row0: int
    kr: int
    kc: int


def _brute(case: _Case) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reference residual means (NaN where no finite pixel) and the allowed error per block."""
    rows, cols = case.values.shape
    out_r, out_c = _ceil(rows, case.kr), _ceil(cols, case.kc)
    ref = np.full((out_r, out_c), np.nan)
    slack = np.zeros((out_r, out_c))
    fill_ok = case.fill is not None and (
        isinstance(case.fill, int) or math.isfinite(float(case.fill))
    )
    is_float = case.values.dtype.kind == "f"
    for i in range(out_r):
        for j in range(out_c):
            sel = (slice(i * case.kr, (i + 1) * case.kr), slice(j * case.kc, (j + 1) * case.kc))
            blk, wm = case.values[sel], case.written[sel]
            stored = blk[wm]
            fill_n = int((~wm).sum()) if fill_ok else 0
            if is_float:
                stored = stored[np.isfinite(stored)]
                resid = stored.astype(np.float64) - float(case.offset)  # the float64 residuals
                terms = resid.tolist()
                if fill_n:
                    terms += [float(case.fill) - float(case.offset)] * fill_n  # type: ignore[arg-type]
                if not terms:
                    continue
                mean = Fraction(math.fsum(terms)) / len(terms)
                magnitude = sum(abs(t) for t in terms) / len(terms)
            else:
                values = (
                    stored.astype(object).tolist()
                    if stored.dtype.kind != "b"
                    else [int(v) for v in stored]
                )
                if not values and not fill_n:
                    continue
                mean = _exact_residual_mean(values, fill_n, case.fill, case.offset)
                magnitude = abs(float(mean)) + 1.0
            ref[i, j] = min(max(float(mean), -FLOAT32_MAX), FLOAT32_MAX)
            n = len(stored) + fill_n
            slack[i, j] = 4 * n * EPS64 * magnitude
    return ref, slack


def _assert_close(result: NDArray[Any], case: _Case, what: str) -> None:
    ref, slack = _brute(case)
    assert result.dtype == np.float32
    assert result.shape == ref.shape
    nan = np.isnan(ref)
    assert np.array_equal(np.isnan(result), nan), what
    got = result.astype(np.float64)[~nan]
    want = ref[~nan]
    ulp = np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    ulp = np.where(np.isfinite(ulp), ulp, 0.0)
    err = np.abs(got - want)
    bad = err > ulp + slack[~nan]
    assert not bad.any(), f"{what}: got {got[bad][:5]}, want {want[bad][:5]}"


def _windows(rng: np.random.Generator, rows: int, cols: int) -> list[tuple[int, int, int, int]]:
    """A random tiling of the image into rectangles not aligned to any factor."""
    out = []
    r = 0
    while r < rows:
        h = int(rng.integers(1, max(2, rows - r + 1)))
        if rng.random() < 0.5:
            h = min(h, int(rng.integers(1, 9)))
        c = 0
        while c < cols:
            w = int(rng.integers(1, max(2, cols - c + 1)))
            if rng.random() < 0.5:
                w = min(w, int(rng.integers(1, 9)))
            out.append((r, min(rows, r + h), c, min(cols, c + w)))
            c += w
        r += h
    return out


def _values(rng: np.random.Generator, kind: str, shape: tuple[int, int]) -> NDArray[Any]:
    """Stored values of one dtype (complex data as one of its parts)."""
    if ":" in kind:
        base, part = kind.split(":")
        z = (rng.normal(size=shape) * 1e3 + 1j * rng.normal(size=shape)).astype(base)
        out: NDArray[Any] = {
            "abs": np.abs(z),
            "phase": np.angle(z),
            "real": z.real.copy(),
            "imag": z.imag.copy(),
        }[part]
        return out
    dt = np.dtype(kind)
    if dt.kind == "b":
        return rng.random(shape) < 0.3
    if dt.kind in "iu":
        info = np.iinfo(dt)
        mode = rng.random()
        if mode < 0.3:  # the whole range
            lo, hi = int(info.min), int(info.max)
        elif mode < 0.6:  # near the top
            lo, hi = max(int(info.min), int(info.max) - 5000), int(info.max)
        else:
            lo, hi = max(int(info.min), -1000), min(int(info.max), 1000)
        ints: NDArray[Any] = rng.integers(lo, hi, size=shape, dtype=dt, endpoint=True)
        return ints
    scale = float(rng.choice([1.0, 1e3, 1e-3]))
    loc = float(rng.choice([0.0, 1e9, -5.0])) if dt.itemsize == 8 else 0.0
    vals = (rng.normal(size=shape) * scale + loc).astype(dt)
    bad = rng.random(shape)
    vals[bad < 0.05] = np.nan
    vals[(bad >= 0.05) & (bad < 0.07)] = np.inf
    vals[(bad >= 0.07) & (bad < 0.09)] = -np.inf
    if rng.random() < 0.2:  # an all-NaN band
        vals[: max(1, shape[0] // 3)] = np.nan
    return vals


def _fill_for(rng: np.random.Generator, values: NDArray[Any]) -> float | int | None:
    choice = rng.random()
    if choice < 0.35:
        return None
    if values.dtype.kind == "f":
        return float("nan") if choice < 0.55 else float(rng.normal() * 10)
    if values.dtype.kind == "b":
        return int(rng.random() < 0.5)
    info = np.iinfo(values.dtype)
    return int(rng.integers(info.min, info.max, dtype=values.dtype, endpoint=True))


def _first_finite_of(case_values: NDArray[Any], order: list[tuple[int, int, int, int]]) -> Any:
    for r0, r1, c0, c1 in order:
        block = case_values[r0:r1, c0:c1]
        flat = block.reshape(-1)
        if block.dtype.kind != "f":
            return int(flat[0]) if flat.size else None
        finite = np.flatnonzero(np.isfinite(flat))
        if finite.size:
            return float(flat[finite[0]])
    return None


KINDS = (
    "f2",
    "f4",
    "f8",
    "i1",
    "i2",
    "i4",
    "i8",
    "u1",
    "u2",
    "u4",
    "u8",
    "?",
    "c8:abs",
    "c16:phase",
    "c16:real",
    "c8:imag",
)


@pytest.mark.parametrize("kind", KINDS)
def test_block_accumulator_equals_brute_force(kind: str) -> None:
    rng = _rng(4, KINDS.index(kind))
    for trial in range(max(8, property_trials() // 4)):
        kr, kc = int(rng.choice(FACTORS)), int(rng.choice(FACTORS))
        rows = int(rng.integers(1, 5 * kr + 2))
        cols = int(rng.integers(1, 5 * kc + 2))
        if rows * cols > MAX_PIXELS:
            cols = max(1, MAX_PIXELS // rows)
        values = _values(rng, kind, (rows, cols))
        fill = _fill_for(rng, values)
        offset_mode = rng.random()
        offset: int | float | None
        if offset_mode < 0.4:
            offset = None
        elif offset_mode < 0.6 or values.dtype.kind == "b":
            offset = 0
        elif values.dtype.kind == "f":
            offset = float(rng.normal() * 1e3)
        else:
            info = np.iinfo(values.dtype)
            offset = int(rng.integers(info.min, info.max, dtype=values.dtype, endpoint=True))
        row0 = int(rng.choice([0, kr * int(rng.integers(0, 5)), int(rng.integers(0, 10**12))]))
        windows = _windows(rng, rows, cols)
        keep = [w for w in windows if rng.random() < 0.85]
        rng.shuffle(keep)
        written = np.zeros((rows, cols), dtype=bool)
        acc = BlockAccumulator(row0, rows, cols, kr, kc, fill=fill, offset=offset)
        small = rows * cols <= 300
        for r0, r1, c0, c1 in keep:
            block = values[r0:r1, c0:c1]
            if rng.random() < 0.2 and block.dtype.itemsize > 1:  # big-endian, contiguous
                block = block.astype(block.dtype.newbyteorder(">"))
            choices: list[int | None] = [None, 7, 64, 1000] + ([1, 2] if small else [])
            slice_elems = choices[int(rng.integers(0, len(choices)))]
            acc.add(block, row0 + r0, c0, slice_elems=slice_elems)
            written[r0:r1, c0:c1] = True
        fill_finite = fill is not None and (isinstance(fill, int) or math.isfinite(fill))
        if offset is not None:
            assert acc.offset == offset
        elif fill_finite:
            assert acc.offset == fill
        else:
            assert acc.offset == _first_finite_of(values, keep)
        result = acc.finish()
        if acc.offset is None:  # no finite value at all
            assert bool(np.isnan(result).all())
            continue
        case = _Case(values, written, fill, acc.offset, row0, kr, kc)
        _assert_close(result, case, f"{kind} trial {trial} k=({kr}, {kc}) fill={fill}")


def test_block_accumulator_is_independent_of_window_order_and_cuts() -> None:
    """The same image added as different tilings in different orders gives the same means
    (exactly for integers, within float32 rounding for floats)."""
    rng = _rng(5)
    for trial in range(max(5, property_trials() // 5)):
        kr, kc = int(rng.choice(FACTORS[:4])), int(rng.choice(FACTORS[:4]))
        rows, cols = int(rng.integers(1, 60)), int(rng.integers(1, 60))
        for kind in ("i8", "f8"):
            values = _values(rng, kind, (rows, cols))
            results = []
            for _ in range(3):
                acc = BlockAccumulator(0, rows, cols, kr, kc, fill=None, offset=0)
                windows = _windows(rng, rows, cols)
                rng.shuffle(windows)
                for r0, r1, c0, c1 in windows:
                    acc.add(values[r0:r1, c0:c1], r0, c0)
                results.append(acc.finish())
            for other in results[1:]:
                if kind == "i8":
                    assert np.array_equal(results[0], other, equal_nan=True), trial
                else:
                    np.testing.assert_allclose(other, results[0], rtol=2e-7, atol=0)


def test_fill_counts_where_no_window_replaced_it() -> None:
    acc = BlockAccumulator(10, 4, 4, 2, 2, fill=5, offset=0)
    acc.add(np.array([[1, 1], [1, 1]], dtype=np.int32), 10, 0)  # the top-left block
    acc.add(np.array([[9]], dtype=np.int32), 12, 2)  # one pixel of the bottom-right block
    result = acc.finish()
    assert result.tolist() == [[1.0, 5.0], [5.0, (9 + 3 * 5) / 4]]
    nan_fill = BlockAccumulator(0, 2, 4, 2, 2, fill=float("nan"), offset=None)
    nan_fill.add(np.array([[np.nan, 3.0]]), 0, 2)
    out = nan_fill.finish()
    assert np.isnan(out[0, 0])  # neither written nor a finite fill: empty
    assert out[0, 1] == 0.0  # the one finite value is the offset
    assert nan_fill.offset == 3.0


def test_offset_rules() -> None:
    finite_fill = BlockAccumulator(0, 4, 4, 1, 1, fill=-1.5, offset=None)
    assert finite_fill.offset == -1.5  # fixed by a finite fill at once
    given = BlockAccumulator(0, 4, 4, 1, 1, fill=7, offset=3)
    assert given.offset == 3
    first = BlockAccumulator(0, 4, 4, 1, 1, fill=None, offset=None)
    offsets = [first.offset]
    first.add(np.array([[np.nan, np.inf], [-np.inf, 2.5]]), 2, 2)
    offsets.append(first.offset)  # the first finite element of the first window met
    first.add(np.array([[7.0]]), 0, 0)
    offsets.append(first.offset)
    assert offsets == [None, 2.5, 2.5]
    ints = BlockAccumulator(0, 2, 2, 1, 1, fill=None, offset=None)
    ints.add(np.array([[np.iinfo(np.uint64).max]], dtype=np.uint64), 1, 1)
    assert ints.offset == 2**64 - 1
    assert type(ints.offset) is int
    rgb = BlockAccumulator(0, 2, 2, 1, 1, fill=None, offset=None, channels=3)
    assert rgb.offset == 0


def test_accumulator_memory_and_validation() -> None:
    acc = BlockAccumulator(0, 1000, 1000, 3, 7, fill=None, offset=None)
    assert acc.shape == (334, 143)
    assert acc.nbytes == 334 * 143 * 16
    rgba = BlockAccumulator(0, 64, 64, 2, 2, fill=0, offset=None, channels=4)
    assert rgba.nbytes == 32 * 32 * 16 * 4
    with pytest.raises(ValueError, match="outside"):
        acc.add(np.zeros((2, 2)), 999, 0)
    with pytest.raises(ValueError, match="outside"):
        acc.add(np.zeros((2, 2)), 0, 999)
    with pytest.raises(TypeError, match="part"):
        acc.add(np.zeros((2, 2), dtype=np.complex128), 0, 0)
    with pytest.raises(TypeError):
        acc.add(np.zeros((2, 2), dtype="S2"), 0, 0)
    with pytest.raises(ValueError, match="2 dimensions"):
        acc.add(np.zeros((2, 2, 3)), 0, 0)
    with pytest.raises(TypeError):
        acc.add([[1.0]], 0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="channels"):
        BlockAccumulator(0, 4, 4, 1, 1, fill=None, offset=None, channels=2)
    with pytest.raises(ValueError, match="offset"):
        BlockAccumulator(0, 4, 4, 1, 1, fill=None, offset=float("nan"))
    with pytest.raises(ValueError, match="RGB"):
        BlockAccumulator(0, 4, 4, 1, 1, fill=None, offset=5, channels=3)
    with pytest.raises(ValueError, match="RGB fill"):
        BlockAccumulator(0, 4, 4, 1, 1, fill=300, offset=None, channels=3)
    with pytest.raises(ValueError, match="bands"):
        BlockAccumulator(0, 10**10, 10**6, 1, 1, fill=None, offset=None)
    with pytest.raises(ValueError, match="kr"):
        BlockAccumulator(0, 4, 4, 0, 1, fill=None, offset=None)
    # An empty window and an empty accumulator are fine.
    acc.add(np.zeros((0, 5)), 0, 0)
    empty = BlockAccumulator(5, 0, 7, 2, 2, fill=1.0, offset=None)
    assert empty.finish().shape == (0, 4)


# ---------------------------------------------------------------------- precision cases
def test_f8_offset_data_keeps_its_variation() -> None:
    values = (1e9 + 0.5 * np.arange(1000)).reshape(10, 100)
    assert len(np.unique(values.astype(np.float32))) == 9  # what plain float32 keeps
    acc = BlockAccumulator(0, 10, 100, 1, 1, fill=None, offset=None)
    acc.add(values, 0, 0)
    result = acc.finish()
    assert acc.offset == 1e9
    assert len(np.unique(result)) == 1000
    assert np.array_equal(result.reshape(-1), (0.5 * np.arange(1000)).astype(np.float32))


def test_int64_nanosecond_times_keep_their_variation() -> None:
    values = (1_700_000_000_000_000_000 + np.arange(10_000, dtype=np.int64)).reshape(100, 100)
    assert len(np.unique(values.astype(np.float32))) == 1
    acc = BlockAccumulator(0, 100, 100, 1, 1, fill=None, offset=None)
    acc.add(values, 0, 0)
    result = acc.finish()
    assert acc.offset == 1_700_000_000_000_000_000
    assert type(acc.offset) is int
    assert len(np.unique(result)) == 10_000
    assert np.array_equal(result.reshape(-1), np.arange(10_000, dtype=np.float32))
    reduced = BlockAccumulator(0, 100, 100, 2, 5, fill=None, offset=acc.offset)
    reduced.add(values, 0, 0)
    brute = (values - acc.offset).reshape(50, 2, 20, 5).mean(axis=(1, 3))
    assert np.array_equal(reduced.finish(), brute.astype(np.float32))


def test_uint64_near_2_63_keeps_its_variation() -> None:
    values = (np.uint64(2**63) + np.uint64(1000) * np.arange(1000, dtype=np.uint64)).reshape(20, 50)
    assert len(np.unique(values.astype(np.float32))) == 1
    acc = BlockAccumulator(0, 20, 50, 1, 1, fill=None, offset=None)
    acc.add(values, 0, 0)
    result = acc.finish()
    assert acc.offset == 2**63
    assert len(np.unique(result)) == 1000
    assert np.array_equal(result.reshape(-1), (1000 * np.arange(1000)).astype(np.float32))
    top = np.full((2, 2), np.iinfo(np.uint64).max, dtype=np.uint64)
    near_top = BlockAccumulator(0, 2, 2, 2, 2, fill=None, offset=2**64 - 3)
    near_top.add(top, 0, 0)
    assert near_top.finish().tolist() == [[2.0]]


def test_int64_spanning_more_than_2_63_goes_through_float64() -> None:
    lo, hi = -(2**62) - 12_345, 2**62 + 54_321
    values = np.array([[lo, hi, 0, 7], [hi, hi, lo, -1]], dtype=np.int64)
    for kr, kc in ((1, 1), (2, 2), (1, 2)):
        acc = BlockAccumulator(0, 2, 4, kr, kc, fill=None, offset=lo)
        acc.add(values, 0, 0)  # hi - lo >= 2**63: the float64 path
        case = _Case(values, np.ones((2, 4), dtype=bool), None, lo, 0, kr, kc)
        _assert_close(acc.finish(), case, f"k=({kr}, {kc})")


def test_huge_floats_are_clipped_never_nan() -> None:
    values = np.array(
        [
            [1e39, -1e39, 3e300, -3e300],
            [3e300, 3e300, 1.0, np.nan],
            [np.inf, 1e39, -np.inf, 2.0],
            [np.nan, np.nan, -1e39, -3e300],
        ]
    )
    finite_block = np.isfinite(values)
    for offset in (None, 0, 1e39, -3e300):
        for kr, kc in ((1, 1), (2, 2), (4, 4), (1, 4)):
            acc = BlockAccumulator(0, 4, 4, kr, kc, fill=None, offset=offset)
            acc.add(values, 0, 0, slice_elems=3)
            result = acc.finish()
            out_r, out_c = result.shape
            for i in range(out_r):
                for j in range(out_c):
                    has = finite_block[i * kr : (i + 1) * kr, j * kc : (j + 1) * kc].any()
                    assert bool(np.isnan(result[i, j])) is (not has), (offset, kr, kc, i, j)
            assert bool(np.all(np.abs(result[np.isfinite(result)]) <= FLOAT32_MAX))
    one = BlockAccumulator(0, 4, 4, 1, 1, fill=None, offset=0)
    one.add(values, 0, 0)
    out = one.finish()
    assert out[0].tolist() == [FLOAT32_MAX, -FLOAT32_MAX, FLOAT32_MAX, -FLOAT32_MAX]
    assert out[1, 2] == 1.0
    assert np.isnan(out[1, 3])
    big_fill = BlockAccumulator(0, 2, 2, 2, 2, fill=3e300, offset=0)
    assert big_fill.finish().tolist() == [[FLOAT32_MAX]]


# ---------------------------------------------------------------------------------- RGB
def _brute_rgb(block: NDArray[np.uint8], kr: int, kc: int) -> NDArray[np.uint8]:
    h, w, ch = block.shape
    out = np.zeros((_ceil(h, kr), _ceil(w, kc), ch), dtype=np.uint8)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            sub = block[i * kr : (i + 1) * kr, j * kc : (j + 1) * kc].reshape(-1, ch)
            for c in range(ch):
                mean = Fraction(int(sub[:, c].astype(np.int64).sum()), sub.shape[0])
                out[i, j, c] = math.floor(mean + Fraction(1, 2))  # half up
    return out


@pytest.mark.parametrize("channels", [3, 4])
def test_rgb_means_round_half_up(channels: int) -> None:
    rng = _rng(6, channels)
    for _ in range(max(5, property_trials() // 5)):
        kr, kc = int(rng.choice(FACTORS[:5])), int(rng.choice(FACTORS[:5]))
        h, w = int(rng.integers(1, 4 * kr + 2)), int(rng.integers(1, 4 * kc + 2))
        block = rng.integers(0, 256, size=(h, w, channels), dtype=np.uint8)
        expected = _brute_rgb(block, kr, kc)
        assert np.array_equal(rgb_block_means(block, kr, kc), expected)
        acc = BlockAccumulator(0, h, w, kr, kc, fill=None, offset=None, channels=channels)
        windows = _windows(rng, h, w)
        rng.shuffle(windows)
        for r0, r1, c0, c1 in windows:
            acc.add(block[r0:r1, c0:c1], r0, c0, slice_elems=int(rng.choice([5, 64, 1 << 20])))
        assert np.array_equal(acc.finish(), expected)
    halves = np.array([[[0, 1, 255]], [[1, 2, 254]]], dtype=np.uint8)  # means .5 round up
    assert rgb_block_means(halves, 2, 1).tolist() == [[[1, 2, 255]]]
    assert np.array_equal(rgb_block_means(halves, 1, 1), halves)


def test_rgb_fill_and_empty_blocks() -> None:
    acc = BlockAccumulator(0, 2, 4, 2, 2, fill=10, offset=None, channels=3)
    acc.add(np.full((2, 2, 3), 20, dtype=np.uint8), 0, 0)
    acc.add(np.full((1, 1, 3), 50, dtype=np.uint8), 1, 3)
    assert acc.finish().tolist() == [[[20] * 3, [round((50 + 30) / 4)] * 3]]
    empty = BlockAccumulator(0, 2, 2, 1, 1, fill=None, offset=None, channels=4)
    assert empty.finish().tolist() == [[[0] * 4] * 2] * 2


# ------------------------------------------------------------------------------- levels
def test_percentile_levels_brute_force() -> None:
    rng = _rng(7)
    for _ in range(max(10, property_trials() // 2)):
        n = int(rng.choice([1, 2, 5, 1000, 70_001, (1 << 20) + 3]))
        values = rng.normal(size=n).astype(np.float32)
        values[rng.random(n) < float(rng.choice([0.0, 0.1, 0.9]))] = np.nan
        shape = (n,) if rng.random() < 0.5 or n % 2 else (2, n // 2)
        values = values.reshape(shape)
        samples = int(rng.choice([1, 7, 1000, PERCENTILE_SAMPLES]))
        low, high = sorted(float(x) for x in rng.choice([0.0, 1.0, 50.0, 99.0, 100.0], size=2))
        got = percentile_levels(values, low, high, samples=samples)
        flat = values.reshape(-1)
        sub = flat[:: _ceil(flat.size, samples)]
        finite = np.sort(sub[np.isfinite(sub)])
        if finite.size == 0:
            assert got is None
            continue
        assert got is not None
        levels = got
        if got[1] - got[0] == 1.0 and got[0] + 0.5 == got[1] - 0.5:  # equal levels, widened
            levels = (got[0] + 0.5, got[1] - 0.5)
        for pct, level in zip((low, high), levels, strict=True):
            exact = float(np.percentile(finite, pct))
            pos = pct / 100.0 * (finite.size - 1)
            lo_rank = max(0, math.floor(pos) - 1)
            hi_rank = min(finite.size - 1, math.ceil(pos) + 1)
            assert float(finite[lo_rank]) <= level <= float(finite[hi_rank]), (pct, level, exact)
            assert float(finite[lo_rank]) <= exact <= float(finite[hi_rank])


def test_percentile_levels_edge_cases() -> None:
    assert percentile_levels(np.full(10, np.nan, dtype=np.float32)) is None
    assert percentile_levels(np.zeros(0, dtype=np.float32)) is None
    assert percentile_levels(np.array([np.inf, -np.inf], dtype=np.float32)) is None
    assert percentile_levels(np.full((3, 3), 4.0, dtype=np.float32)) == (3.5, 4.5)
    huge = percentile_levels(np.full(4, 3e38, dtype=np.float32))
    assert huge is not None
    assert huge[0] < huge[1]
    # Strided: only every 4th element is sampled (values elsewhere are ignored).
    values = np.full(16, 1000.0, dtype=np.float32)
    values[::4] = [1.0, 2.0, 3.0, 4.0]
    assert percentile_levels(values, 0.0, 100.0, samples=4) == (1.0, 4.0)
    with pytest.raises(ValueError, match="percentiles"):
        percentile_levels(values, 60.0, 40.0)
    with pytest.raises(ValueError, match="samples"):
        percentile_levels(values, samples=0)


def _nearest_ranks(values: NDArray[Any], low: float, high: float) -> tuple[float, float]:
    """The nearest ranks ``percentile_levels`` selects, from a full sort (widened when equal)."""
    finite = np.sort(values[np.isfinite(values)])
    m = finite.size
    lo = float(finite[math.floor(low / 100.0 * (m - 1) + 0.5)])
    hi = float(finite[math.floor(high / 100.0 * (m - 1) + 0.5)])
    return (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)


@pytest.mark.parametrize("share", [1.0, 0.9999, 0.9, 0.6, 0.51])
@pytest.mark.parametrize("found_at", ["middle", "first", "last"])
def test_percentile_levels_count_a_dominant_value(share: float, found_at: str) -> None:
    """CI run 22: samples mostly of one value (an overview of unwritten chunks) are split
    around it, found at whichever of the three tried samples holds it, and the levels are
    exactly the nearest ranks np.partition selects (with and without NaN)."""
    rng = _rng(11)
    n = 1 << 18
    dominant = np.zeros(n, dtype=bool)
    dominant[rng.permutation(n)[: math.ceil(share * n)]] = True
    tried = (n // 2, 0, n - 1)  # the order _dominant_split tries them in
    if share < 1.0:  # only the sample at `found_at` holds the value; the count is kept
        for index in tried:
            want = index == tried[("middle", "first", "last").index(found_at)]
            if dominant[index] != want:
                swap = next(i for i in range(1, n - 1) if i != n // 2 and dominant[i] == want)
                dominant[index], dominant[swap] = want, not want
    values = np.where(dominant, np.float32(0.25), rng.normal(size=n).astype(np.float32))
    split = im._dominant_split(values.copy())
    assert split is not None
    assert split[1:3] == (0.25, int(np.count_nonzero(values == np.float32(0.25))))
    with_nan = values.copy()
    with_nan[1::1000] = np.nan
    for low, high in ((1.0, 99.0), (0.0, 100.0), (50.0, 50.0), (0.0, 0.0), (99.0, 100.0)):
        assert percentile_levels(values, low, high) == _nearest_ranks(values, low, high)
        assert percentile_levels(with_nan, low, high) == _nearest_ranks(with_nan, low, high)


def test_percentile_levels_without_a_dominant_value() -> None:
    rng = _rng(12)
    values = rng.normal(size=1 << 18).astype(np.float32)
    values[: 1 << 16] = 0.25  # a quarter of the samples: not more than half
    rng.shuffle(values)
    assert im._dominant_split(values.copy()) is None
    assert percentile_levels(values) == _nearest_ranks(values, 1.0, 99.0)


def test_symmetric_levels() -> None:
    assert symmetric_levels(-2.0, 5.0) == (-5.0, 5.0)
    assert symmetric_levels(-7.0, 1.0) == (-7.0, 7.0)
    assert symmetric_levels(0.0, 5.0) == (0.0, 5.0)
    assert symmetric_levels(-3.0, 0.0) == (-3.0, 0.0)
    assert symmetric_levels(2.0, 9.0) == (2.0, 9.0)
    assert symmetric_levels(-9.0, -2.0) == (-9.0, -2.0)


def _brute_index(v: float, lo: float, hi: float) -> int:
    """The mapping of one float32 value, in float32 arithmetic as the contract writes it."""
    if not math.isfinite(v):
        return NAN_INDEX
    if lo == hi:
        return 128
    with np.errstate(over="ignore", invalid="ignore"):
        t = (np.float32(v) - np.float32(lo)) * np.float32(254.0 / (hi - lo))
        t = np.float32(min(max(float(t), 0.0), 254.0))
    return 1 + int(np.rint(t))


def test_map_to_index_equals_brute_force_in_any_split() -> None:
    rng = _rng(8)
    specials = np.array(
        [np.nan, np.inf, -np.inf, 3.4e38, -3.4e38, FLOAT32_MAX, -FLOAT32_MAX, 0.0, -0.0, 1e-45],
        dtype=np.float32,
    )
    for _ in range(max(10, property_trials() // 2)):
        n = int(rng.integers(1, 3000))
        values = (rng.normal(size=n) * float(rng.choice([1.0, 1e3, 1e37]))).astype(np.float32)
        values[rng.integers(0, n, size=min(n, 20))] = rng.choice(specials, size=min(n, 20))
        mode = rng.random()
        if mode < 0.15:
            lo = hi = float(rng.normal())
        elif mode < 0.3:
            lo, hi = -3e38, 3e38
        else:
            a, b = sorted(float(x) for x in rng.normal(size=2) * float(rng.choice([1.0, 1e3])))
            lo, hi = a, b if b > a else a + 1.0
        expected = np.array([_brute_index(float(v), lo, hi) for v in values], dtype=np.uint8)
        whole = np.full(n, 77, dtype=np.uint8)
        map_to_index(values, lo, hi, whole, 0, n)
        assert np.array_equal(whole, expected), (lo, hi)
        cuts = sorted({0, n, *(int(c) for c in rng.integers(0, n + 1, size=5))})
        split = np.full(n, 77, dtype=np.uint8)
        order = list(itertools.pairwise(cuts))
        rng.shuffle(order)
        for start, stop in order:
            map_to_index(values, lo, hi, split, start, stop)
        assert np.array_equal(split, expected)


def test_map_to_index_ends_nan_and_constant() -> None:
    values = np.array([[-5.0, 0.0, 0.5, 1.0, 9.0], [np.nan, np.inf, -np.inf, 0.25, 0.75]], "f4")
    out = np.zeros((2, 5), dtype=np.uint8)
    map_to_index(values, 0.0, 1.0, out, 0, 10)
    assert out.tolist() == [[1, 1, 128, 255, 255], [0, 0, 0, 1 + round(63.5), 1 + round(190.5)]]
    map_to_index(values, 2.0, 2.0, out, 0, 10)
    assert out.tolist() == [[128] * 5, [0, 0, 0, 128, 128]]
    # Levels ±3e38: overflowing differences clip to the ends instead of warning.
    edge = np.array([FLOAT32_MAX, -FLOAT32_MAX, 0.0], dtype=np.float32)
    idx = np.zeros(3, dtype=np.uint8)
    map_to_index(edge, -3e38, 3e38, idx, 0, 3)
    assert idx.tolist() == [255, 1, 128]
    # Levels float32 cannot hold, or too close for a scale: never an index of NaN.
    for lo, hi in ((-1e300, 1e300), (-1.7e308, 1.7e308), (1.0, 1.0 + 2**-52), (5e-324, 1e-323)):
        map_to_index(edge, lo, hi, idx, 0, 3)
        assert all(1 <= int(i) <= 255 for i in idx), (lo, hi, idx)
    half = np.array([0.0, 1.0], dtype=np.float16)
    small = np.zeros(2, dtype=np.uint8)
    map_to_index(half, 0.0, 1.0, small, 0, 2)  # type: ignore[arg-type]
    assert small.tolist() == [1, 255]


def test_map_to_index_validation() -> None:
    values = np.zeros(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.uint8)
    with pytest.raises(ValueError, match="below"):
        map_to_index(values, 1.0, 0.0, out, 0, 4)
    with pytest.raises(ValueError, match="finite"):
        map_to_index(values, float("nan"), 1.0, out, 0, 4)
    with pytest.raises(ValueError, match="slice"):
        map_to_index(values, 0.0, 1.0, out, 3, 2)
    with pytest.raises(ValueError, match="slice"):
        map_to_index(values, 0.0, 1.0, out, 0, 5)
    with pytest.raises(ValueError, match="differ"):
        map_to_index(values, 0.0, 1.0, np.zeros(3, dtype=np.uint8), 0, 3)
    with pytest.raises(TypeError):
        map_to_index(values, 0.0, 1.0, np.zeros(4, dtype=np.int16), 0, 4)
    with pytest.raises(TypeError):
        map_to_index(np.zeros(4, dtype=np.int32), 0.0, 1.0, out, 0, 4)
    with pytest.raises(ValueError, match="C-contiguous"):
        map_to_index(np.zeros((4, 4), dtype=np.float32)[:, :1], 0.0, 1.0, out, 0, 4)
    map_to_index(values, 0.0, 1.0, out, 2, 2)  # an empty slice is fine


# ------------------------------------------------------------------------------- timing
def _timed(fn: Any, reps: int) -> list[float]:
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.unfreeze()
    return times


def test_mapping_slices_and_percentiles_are_ui_sized() -> None:
    """A mapping slice of 2**20 float32 and the percentiles of 2**18 samples fit a UI turn
    (8.4: mapping median <= 6 ms, max <= 12 ms; percentiles median <= 5 ms, max <= 12 ms)."""
    rng = _rng(9)
    values = rng.normal(size=1 << 22).astype(np.float32)
    values[::97] = np.nan
    out = np.zeros(values.size, dtype=np.uint8)
    slices = itertools.cycle(range(0, values.size, MAP_SLICE_PIXELS))

    def one_slice() -> None:
        start = next(slices)
        map_to_index(values, -1.0, 1.0, out, start, start + MAP_SLICE_PIXELS)

    mapping = _timed(one_slice, 16)
    percentiles = _timed(lambda: percentile_levels(values), 16)
    sys.stdout.write(
        f"map_to_index 2**20: median {statistics.median(mapping):.2f} ms, max "
        f"{max(mapping):.2f}; percentile_levels 2**18 samples: median "
        f"{statistics.median(percentiles):.2f} ms, max {max(percentiles):.2f}\n"
    )
    assert statistics.median(mapping) <= limit(6, 30)
    assert statistics.median(percentiles) <= limit(5, 25)


def test_module_is_pure() -> None:
    """R14: the standard library and NumPy only (the architecture test checks the source)."""
    assert im.__name__ == "tinyh5.core.imaging"
    names = set(im.__all__)
    assert {"BlockAccumulator", "map_to_index", "overview_factors", "FLOAT32_MAX"} <= names

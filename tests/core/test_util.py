"""Tests for ``tinyh5.core.util``: byte/count/shape formatting, exact integer helpers, the
memory measurement of arrays that reference Python objects and of object graphs, and the
open-file limit."""

from __future__ import annotations

import enum
import json
import math
import os
import subprocess
import sys
import tracemalloc
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tinyh5.core import util
from tinyh5.core.util import (
    NDARRAY_OVERHEAD,
    OBJECT_OVERHEAD,
    OPEN_FILES_WANTED,
    GiB,
    KiB,
    MiB,
    TiB,
    ceil_div,
    clamp,
    fmt_bytes,
    fmt_count,
    fmt_shape,
    iprod,
    is_prime,
    measure_graph_bytes,
    measure_object_bytes,
    next_prime,
    open_file_count,
    open_file_limit,
    raise_open_file_limit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

PiB = 1 << 50
EiB = 1 << 60


def _reference_fmt_bytes(n: int) -> str:
    """The original float-based algorithm, kept to prove the overflow-safe rewrite of
    ``fmt_bytes`` prints exactly the same text wherever the old code worked."""
    if n < 0:
        return "-" + _reference_fmt_bytes(-n)
    if n < 1024:
        return f"{n} B"
    units = ("B", "KB", "MB", "GB", "TB", "PB", "EB")
    value = float(n)
    unit = 0
    while value >= 1024 and unit < len(units) - 1:
        value /= 1024
        unit += 1
    if value >= 99.95:
        rounded = round(value)
        if rounded >= 1024 and unit < len(units) - 1:
            return f"{rounded / 1024:.1f} {units[unit + 1]}"
        return f"{rounded} {units[unit]}"
    return f"{value:.1f} {units[unit]}"


def _primes_below(limit: int) -> set[int]:
    sieve = bytearray([1]) * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(range(i * i, limit, i)))
    return {i for i in range(limit) if sieve[i]}


# ---------------------------------------------------------------------------------- constants


def test_binary_unit_constants() -> None:
    assert (KiB, MiB, GiB, TiB) == (1024, 1024**2, 1024**3, 1024**4)
    assert all(type(c) is int for c in (KiB, MiB, GiB, TiB))


# ---------------------------------------------------------------------------------- fmt_bytes


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "0 B"),
        (1, "1 B"),
        (1023, "1023 B"),
        (1024, "1.0 KB"),
        (1536, "1.5 KB"),
        (10 * KiB, "10.0 KB"),
        (102_348, "99.9 KB"),  # 99.949 KB: below the 99.95 switch, one decimal
        (102_349, "100 KB"),  # 99.950 KB would print as "100.0": shown as an integer instead
        (102_359, "100 KB"),  # 99.96 KB
        (1023 * KiB + 410, "1023 KB"),  # 1023.4 KB: rounds down, stays in KB
        (1023 * KiB + 1000, "1.0 MB"),  # 1023.98 KB rounds to 1024: promoted to the next unit
        (1_048_575, "1.0 MB"),  # one byte short of 1 MiB
        (MiB, "1.0 MB"),
        (MiB + 512 * KiB, "1.5 MB"),
        (512 * MiB, "512 MB"),
        (1023 * MiB, "1023 MB"),
        (GiB - 1, "1.0 GB"),
        (2 * GiB, "2.0 GB"),
        (int(99.5 * GiB), "99.5 GB"),
        (TiB, "1.0 TB"),
        (5 * TiB + 512 * GiB, "5.5 TB"),
        (100 * TiB, "100 TB"),
        (PiB, "1.0 PB"),
        (3 * PiB, "3.0 PB"),
        (EiB, "1.0 EB"),
        (EiB - 1, "1.0 EB"),  # float(n) rounds up to 2**60: same text as the exact path
        (1024 * EiB, "1024 EB"),  # EB is the largest unit
        (2**100, f"{2**40} EB"),
    ],
)
def test_fmt_bytes_table(n: int, expected: str) -> None:
    assert fmt_bytes(n) == expected


def test_fmt_bytes_huge_sparse_fixture_size() -> None:
    # huge_sparse.h5:/sparse is (2**20 + 500) x (2**17 + 300) float64, about 1.10e12 bytes.
    logical = iprod((2**20 + 500, 2**17 + 300)) * 8
    assert logical == 1_049_076 * 131_372 * 8 == 1_102_553_698_176
    assert fmt_bytes(logical) == "1.0 TB"


@pytest.mark.parametrize(
    ("n", "expected"), [(-1, "-1 B"), (-1536, "-1.5 KB"), (-2 * GiB, "-2.0 GB")]
)
def test_fmt_bytes_negative(n: int, expected: str) -> None:
    assert fmt_bytes(n) == expected


def test_fmt_bytes_beyond_float_range() -> None:
    # float(2**1100) raises OverflowError; the logical size of a 32-dimensional dataspace can
    # exceed 2**1024, so the formatter must never convert the whole int to float.
    assert fmt_bytes(2**1100) == f"{2**1040} EB"
    assert fmt_bytes(-(2**1100)) == f"-{2**1040} EB"
    assert fmt_bytes(2**1023 * 3).endswith(" EB")


def test_fmt_bytes_accepts_numpy_integers() -> None:
    assert fmt_bytes(np.int64(1536)) == "1.5 KB"  # type: ignore[arg-type]
    assert fmt_bytes(np.uint64(2**63)) == "8.0 EB"  # type: ignore[arg-type]


def test_fmt_bytes_matches_float_reference_where_float_works() -> None:
    rng = np.random.default_rng(20261031)
    values = {0, 1}
    for k in range(80):
        for delta in (-2, -1, 0, 1, 2):
            values.add(max(0, 2**k + delta))
    for unit in range(7):
        for mantissa in (99.94, 99.95, 99.96, 1023.4, 1023.5, 1023.96, 1.05, 9.95):
            values.add(int(mantissa * 1024**unit))
    for bits in range(1, 90):
        values.update(int(v) for v in rng.integers(0, 2**31, size=8) << max(0, bits - 31))
    for n in sorted(values):
        assert fmt_bytes(n) == _reference_fmt_bytes(n), n


# ---------------------------------------------------------------------------------- fmt_count


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "0"),
        (7, "7"),
        (9_999, "9999"),
        (-9_999, "-9999"),
        (10_000, "1.0e4"),
        (12_345, "1.2e4"),
        (-12_345, "-1.2e4"),
        (99_999, "1.0e5"),  # rounds up into the next decade
        (262_144, "2.6e5"),
        (1_234_567_890, "1.2e9"),
        (200_000_000, "2.0e8"),
        (10**10, "1.0e10"),
        (2**64, "1.8e19"),
        # exact decimal rounding: float would double-round 9.9499...e16 up to 1.0e17
        (99_499_999_999_999_999, "9.9e16"),
        (10**400, "1.0e400"),  # beyond float range
    ],
)
def test_fmt_count(n: int, expected: str) -> None:
    assert fmt_count(n) == expected


def test_fmt_count_accepts_numpy_integers() -> None:
    assert fmt_count(np.int64(123_456)) == "1.2e5"  # type: ignore[arg-type]
    assert fmt_count(np.uint64(42)) == "42"  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------- fmt_shape


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((4096, 4096, 300), "4096×4096×300"),
        ((), "scalar"),
        (None, "empty"),
        ((0,), "0"),
        ((0, 5), "0×5"),
        ((10**10,), "10000000000"),
        ((2**64 - 1, 2), "18446744073709551615×2"),
        ([2, 3], "2×3"),
        ((np.int64(3), np.uint64(4)), "3×4"),
    ],
)
def test_fmt_shape(shape: Any, expected: str) -> None:
    assert fmt_shape(shape) == expected


# ---------------------------------------------------------------------------------- iprod


def test_iprod_is_exact_for_huge_shapes() -> None:
    assert iprod([10**10, 10**6]) == 10**16
    assert iprod([10**10, 10**10, 10**10]) == 10**30
    assert type(iprod([10**10, 10**6])) is int


def test_iprod_numpy_inputs_never_overflow() -> None:
    # numpy would wrap around at 2**63; iprod converts each factor to a Python int first
    assert iprod(np.array([2**40, 2**40], dtype=np.int64)) == 2**80
    assert iprod(np.array([2**63, 4], dtype=np.uint64)) == 2**65


@pytest.mark.parametrize(
    ("values", "expected"),
    [([], 1), ((), 1), ([7], 7), ([0, 10**10], 0), ([-2, 3], -6), (iter([2, 3, 4]), 24)],
)
def test_iprod_edge_cases(values: Any, expected: int) -> None:
    assert iprod(values) == expected


# ---------------------------------------------------------------------------------- ceil_div


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (7, 2, 4),
        (8, 2, 4),
        (0, 5, 0),
        (1, 5, 1),
        (5, 5, 1),
        (-7, 2, -3),
        (-8, 2, -4),
        (-1, 5, 0),
        (10**20 + 1, 10**10, 10**10 + 1),
        (2**70, 3, (2**70 + 2) // 3),
    ],
)
def test_ceil_div(a: int, b: int, expected: int) -> None:
    assert ceil_div(a, b) == expected


def test_ceil_div_matches_exact_ceiling() -> None:
    for a in range(-60, 61):
        for b in range(1, 13):
            assert ceil_div(a, b) == math.ceil(Fraction(a, b)), (a, b)


@pytest.mark.parametrize("b", [0, -1, -(10**12)])
def test_ceil_div_rejects_non_positive_divisor(b: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ceil_div(10, b)


# ---------------------------------------------------------------------------------- clamp


@pytest.mark.parametrize(
    ("value", "lo", "hi", "expected"),
    [
        (5, 0, 10, 5),
        (-1, 0, 10, 0),
        (11, 0, 10, 10),
        (0, 0, 10, 0),
        (10, 0, 10, 10),
        (3, 3, 3, 3),
        (-(10**30), -5, 5, -5),
        (10**30, 0, 2**64, 2**64),
    ],
)
def test_clamp(value: int, lo: int, hi: int, expected: int) -> None:
    assert clamp(value, lo, hi) == expected


def test_clamp_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="inverted"):
        clamp(5, 10, 0)
    with pytest.raises(ValueError, match="inverted"):
        clamp(0, 1, 0)


# ---------------------------------------------------------------------------------- primes


def test_is_prime_matches_sieve() -> None:
    primes = _primes_below(5000)
    for n in range(-10, 5000):
        assert is_prime(n) == (n in primes), n


@pytest.mark.parametrize("n", [521, 4099, 8191, 100_003, 2**31 - 1])
def test_is_prime_known_primes(n: int) -> None:
    assert is_prime(n)


@pytest.mark.parametrize("n", [4097, 100_001, 521 * 523, 65_537 * 65_521, 2**31 - 3])
def test_is_prime_known_composites(n: int) -> None:
    assert not is_prime(n)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (-5, 2),
        (0, 2),
        (1, 2),
        (2, 2),
        (3, 3),
        (4, 5),
        (14, 17),
        (521, 521),
        (522, 523),
        (8190, 8191),
        (100_000, 100_003),
    ],
)
def test_next_prime(n: int, expected: int) -> None:
    assert next_prime(n) == expected


def test_next_prime_matches_sieve() -> None:
    primes = sorted(_primes_below(3000))
    for n in range(2900):
        assert next_prime(n) == next(p for p in primes if p >= n), n


# ---------------------------------------------------------------------------------- measure


@pytest.mark.parametrize(
    "arr",
    [
        np.zeros((10, 10), dtype="<f8"),
        np.zeros(7, dtype=">i4"),
        np.zeros((3, 4, 5), dtype=np.complex128),
        np.zeros(0, dtype="f4"),
        np.zeros((0, 5), dtype="i2"),
        np.float64(1.5) * np.ones(()),
        np.zeros(4, dtype=[("a", "<i8"), ("b", ">f4", (3,))]),
        np.arange(100, dtype="i8").reshape(10, 10)[:, ::3],
    ],
    ids=["f8-2d", "big-endian", "complex", "empty", "zero-rows", "0-d", "structured", "view"],
)
def test_measure_numeric_arrays_is_nbytes(arr: np.ndarray[Any, Any]) -> None:
    assert measure_object_bytes(arr) == arr.nbytes


def test_measure_object_array_of_bytes_str_ndarray_none() -> None:
    elems: list[object] = [b"ab", b"", "text", "日本語", np.zeros(10, "f8"), None, 7]
    arr = np.empty(len(elems), dtype=object)
    for i, e in enumerate(elems):
        arr[i] = e
    expected = (
        arr.nbytes
        + sys.getsizeof(b"ab")
        + sys.getsizeof(b"")
        + sys.getsizeof("text")
        + sys.getsizeof("日本語")
        + (80 + NDARRAY_OVERHEAD)
        + 0  # None holds nothing beyond its pointer
        + OBJECT_OVERHEAD  # anything else (an int, an h5py Reference) gets the fixed estimate
    )
    assert measure_object_bytes(arr) == expected


def test_measure_object_array_all_none_is_pointer_buffer() -> None:
    arr = np.full((4, 5), None, dtype=object)
    assert measure_object_bytes(arr) == arr.nbytes == 20 * 8


def test_measure_object_array_of_ndarrays() -> None:
    arr = np.empty(3, dtype=object)
    arr[0] = np.zeros(10, "f8")
    arr[1] = np.zeros((2, 3), "i2")
    arr[2] = np.zeros(0, "f4")
    expected = arr.nbytes + (80 + NDARRAY_OVERHEAD) + (12 + NDARRAY_OVERHEAD) + NDARRAY_OVERHEAD
    assert measure_object_bytes(arr) == expected


def test_measure_zero_size_and_0d_object_arrays() -> None:
    assert measure_object_bytes(np.empty((0, 5), dtype=object)) == 0
    scalar = np.empty((), dtype=object)
    scalar[()] = b"abc"
    assert measure_object_bytes(scalar) == 8 + sys.getsizeof(b"abc")


def test_measure_structured_array_with_object_field() -> None:
    arr = np.zeros(3, dtype=[("id", "<i8"), ("name", object), ("x", "<f4")])
    arr["name"] = [b"a", "bb", None]
    expected = arr.nbytes + sys.getsizeof(b"a") + sys.getsizeof("bb")
    assert measure_object_bytes(arr) == expected


def test_measure_nested_structured_array() -> None:
    inner = np.dtype([("x", "<f8"), ("label", object)])
    arr = np.zeros(2, dtype=[("pos", inner), ("tags", object, (2,)), ("n", "<i4")])
    arr["pos"]["label"] = ["p", "qq"]
    tags = arr["tags"]
    tags[0, 0] = b"t1"
    tags[0, 1] = None
    tags[1, 0] = np.arange(3, dtype="i8")
    tags[1, 1] = 7
    expected = (
        arr.nbytes
        + sys.getsizeof("p")
        + sys.getsizeof("qq")
        + sys.getsizeof(b"t1")
        + (24 + NDARRAY_OVERHEAD)
        + OBJECT_OVERHEAD
    )
    assert measure_object_bytes(arr) == expected


def test_measure_big_endian_structured_array_with_object_field() -> None:
    dt = np.dtype([("a", ">i4"), ("s", object), ("b", ">f8", (2,))])
    assert not dt.isnative
    arr = np.zeros(4, dtype=dt)
    arr["s"] = [b"xy", "z", None, np.zeros(3, ">i2")]
    expected = arr.nbytes + sys.getsizeof(b"xy") + sys.getsizeof("z") + (6 + NDARRAY_OVERHEAD)
    assert measure_object_bytes(arr) == expected
    assert measure_object_bytes(arr[["a", "b"]]) == arr.nbytes  # a view without the object field


def test_measure_non_contiguous_views_match_their_copies() -> None:
    arr = np.empty((6, 7), dtype=object)
    for i in range(6):
        for j in range(7):
            arr[i, j] = b"x" * (i * 7 + j)
    for view in (arr.T, arr[::2, 1::3], arr[:, 3]):
        copy = np.ascontiguousarray(view)
        assert measure_object_bytes(view) == measure_object_bytes(copy)
    table = np.zeros((40, 30), dtype=[("v", "f8"), ("s", object)])
    table["s"] = "abc"
    assert measure_object_bytes(table) == table.nbytes + 1200 * sys.getsizeof("abc")


def _count_object_sizes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    original = util._object_size

    def counting(x: object) -> int:
        calls[0] += 1
        return original(x)

    monkeypatch.setattr(util, "_object_size", counting)
    return calls


def test_measure_sampling_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_object_sizes(monkeypatch)
    limit = 1000
    exact = np.array([b"%08d" % i for i in range(limit)], dtype=object)
    assert measure_object_bytes(exact, sample_limit=limit) == exact.nbytes + limit * 41
    assert calls[0] == limit  # every object measured
    calls[0] = 0
    sampled = np.array([b"%08d" % i for i in range(limit + 1)], dtype=object)
    measured = measure_object_bytes(sampled, sample_limit=limit)
    assert calls[0] == ceil_div(limit + 1, 2)  # stride 2 above the limit
    assert measured == sampled.nbytes + (limit + 1) * 41


def test_measure_sampling_uniform_data_within_ten_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 200_000
    arr = np.array([b"%016d" % i for i in range(n)], dtype=object)  # distinct, equal-size objects
    exact = arr.nbytes + n * sys.getsizeof(b"0" * 16)
    calls = _count_object_sizes(monkeypatch)
    estimate = measure_object_bytes(arr)
    assert calls[0] <= 65_536  # the cost of measuring stays bounded
    assert abs(estimate - exact) <= 0.10 * exact
    assert estimate == exact  # uniform data: the extrapolation is exact


def test_measure_sampling_random_lengths_within_ten_percent() -> None:
    rng = np.random.default_rng(7)
    lengths = rng.integers(0, 200, size=150_000)
    arr = np.empty(lengths.size, dtype=object)
    for i, length in enumerate(lengths.tolist()):
        arr[i] = "s" * length
    exact = arr.nbytes + sum(sys.getsizeof(s) for s in arr)
    estimate = measure_object_bytes(arr, sample_limit=10_000)
    assert abs(estimate - exact) <= 0.10 * exact


def test_measure_does_not_copy_non_contiguous_object_arrays() -> None:
    # A transposed 2000 x 2000 object array has 32 MB of pointers; measuring it used to copy
    # all of them (reshape(-1) of a non-contiguous view). Only the sample may be copied now.
    base = np.empty((2000, 2000), dtype=object)
    base[...] = b"x"
    view = base.T
    tracemalloc.start()
    try:
        result = measure_object_bytes(view)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result == view.nbytes + view.size * sys.getsizeof(b"x")
    assert peak < 2 * MiB, f"measuring allocated {peak} bytes"


# --------------------------------------------------------------------------- open-file limit
# ---------------------------------------------------------------------- object graphs
class _Kind(enum.Enum):
    LEAF = 1


@dataclass(frozen=True, slots=True)
class _Node:
    name: str
    kind: _Kind
    children: tuple[_Node, ...] = ()
    labels: dict[int, str] | None = None
    dtype: np.dtype[Any] | None = None


def test_measure_graph_counts_each_object_once() -> None:
    name = "x" * 1000
    leaf = _Node(name, _Kind.LEAF)
    single = measure_graph_bytes(leaf)
    assert sys.getsizeof(name) < single < sys.getsizeof(name) + 200  # the node and its text
    twice = measure_graph_bytes(_Node("root", _Kind.LEAF, (leaf, leaf)))
    assert twice < 2 * single  # a shared child counts once
    labels = {i: f"label {i}" for i in range(100)}
    with_labels = measure_graph_bytes(_Node("n", _Kind.LEAF, labels=labels))
    assert with_labels > sys.getsizeof(labels) + sum(sys.getsizeof(v) for v in labels.values())


def test_measure_graph_skips_shared_objects() -> None:
    big = "y" * 100_000
    node = _Node("n", _Kind.LEAF, children=(_Node(big, _Kind.LEAF),))
    assert measure_graph_bytes(node) > 100_000
    assert measure_graph_bytes(node, skip=(node.children[0],)) < 1000  # big only through it
    assert measure_graph_bytes(_Kind.LEAF) == measure_graph_bytes(_Node) == 0  # enum, class
    assert measure_graph_bytes(np.dtype("<f8")) == 0  # NumPy's own


def test_measure_graph_follows_dtypes_arrays_and_scalars() -> None:
    wide = np.dtype([(f"field_{i:04d}", "<f4") for i in range(500)])
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        copy = np.dtype([(f"field_{i:04d}", "<f4") for i in range(500)])
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    measured = measure_graph_bytes(copy)
    assert held / 2 < measured < 2 * held
    scalar = np.zeros((), dtype=wide)[()]
    assert measure_graph_bytes(scalar) > measured  # its dtype comes with it
    assert measure_graph_bytes(scalar, skip=(wide,)) < 3 * wide.itemsize
    arr = np.zeros(1000)
    assert measure_graph_bytes(_Node("a", _Kind.LEAF, children=(), dtype=wide)) > measured
    assert measure_graph_bytes([arr]) >= arr.nbytes + NDARRAY_OVERHEAD


class _Base:
    __slots__ = ("box", "n")


class _Fresh(_Base):
    """``box`` reads as a new list each time, as NumPy's ``dtype.metadata`` and
    ``dtype.fields`` give a new mappingproxy per access."""

    __slots__ = ()

    def __init__(self, n: int) -> None:
        self.n = n

    @property  # shadows the base's slot on purpose
    def box(self) -> list[str]:
        return [str(self.n) * 50]


def test_measure_graph_counts_objects_that_attribute_reads_create() -> None:
    """Wave-3a gate: the walk keeps every visited object alive. It used to drop each temporary
    once visited, so the next object CPython placed at its address (here: the second fresh
    list, from the list free list) counted as seen and was skipped with all it reaches; the
    grid's ``GridOpened.nbytes`` (dtype metadata proxies, ``__dict__``\\ s made by ``vars()``)
    then came out short in some test orders."""
    a, b = _Fresh(1), _Fresh(2)
    root = (a, b)
    per_object = sys.getsizeof([""]) + sys.getsizeof("1" * 50)
    want = (
        sys.getsizeof(root)
        + sys.getsizeof(a)
        + sys.getsizeof(b)
        + sys.getsizeof(1)
        + sys.getsizeof(2)
        + 2 * per_object
    )
    for _ in range(20):
        assert measure_graph_bytes(root) == want
    refs = np.dtype("O", metadata={"ref": "x" * 300})
    other = np.dtype("O", metadata={"ref": "y" * 300})
    assert measure_graph_bytes((refs, other)) > 2 * sys.getsizeof("x" * 300)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors")
def test_open_file_count_follows_opened_files(tmp_path: Path) -> None:
    before = open_file_count()
    assert before is not None
    assert before >= 3  # stdin, stdout, stderr
    with open(tmp_path / "a", "wb"), open(tmp_path / "b", "wb"):
        assert open_file_count() == before + 2
    assert open_file_count() == before


LIMIT_SCRIPT = r"""
import json, resource, sys
from tinyh5.core.util import OPEN_FILES_WANTED, open_file_limit, raise_open_file_limit

soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
report = {}
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))  # launchd's default on macOS
report["lowered"] = open_file_limit()
report["raised"] = raise_open_file_limit()
report["kept"] = raise_open_file_limit(64)  # never lowers
resource.setrlimit(resource.RLIMIT_NOFILE, (100, 128))  # a lowered hard limit is final
report["capped"] = raise_open_file_limit()
report["final"] = resource.getrlimit(resource.RLIMIT_NOFILE)
report["hard"] = hard if hard != resource.RLIM_INFINITY else None
print(json.dumps(report))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no RLIMIT_NOFILE on Windows")
def test_raise_open_file_limit() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", LIMIT_SCRIPT],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    report = json.loads(proc.stdout)
    hard = report["hard"]
    wanted = OPEN_FILES_WANTED if hard is None else min(OPEN_FILES_WANTED, hard)
    assert report["lowered"] == 256
    assert report["raised"] == report["kept"] == max(256, wanted)
    assert report["capped"] == 128
    assert report["final"] == [128, 128]


def test_open_file_limit_matches_the_platform() -> None:
    limit = open_file_limit()
    if sys.platform == "win32":
        assert limit is None
        assert raise_open_file_limit() is None
    else:
        assert limit is None or limit > 0

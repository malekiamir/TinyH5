"""slicer on the generated fixtures: every zoo dataset against the values and formulas its
generator recorded, the huge sparse and contiguous files (fill-value shortcuts, 64-bit indices,
refusals before any data call), the big compound table (field subsets, vlen blocks capped by
bytes), the damaged files, streaming at a small budget, and the read latencies of PROMPT.md
section 7.
"""

from __future__ import annotations

import math
import shutil
import sys
import time
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import X87_NUMPY, FixtureStore
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.cost import required_raise
from tinyh5.core.errors import (
    BudgetExceededError,
    ChunkTooLargeError,
    CorruptFileError,
    FileGoneError,
    FilterUnavailableError,
)
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import GiB, MiB


def reads() -> int:
    return sum(guard.read_counts().values())


def getitem_calls() -> int:
    return sum(n for name, n in guard.read_counts().items() if name.endswith("__getitem__"))


def fetch(slicer: Slicer, handle: LocalH5File, request: ReadRequest) -> np.ndarray[Any, Any]:
    with slicer.read(handle, request) as result:
        return result.array


@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("zoo", "zoo.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def zoo_info(fixtures: FixtureStore) -> dict[str, Any]:
    return fixtures.info("zoo")


# ---------------------------------------------------------------------------- zoo values
def _float(text: Any) -> float:
    if isinstance(text, (int, float)):
        return float(text)
    return float.fromhex(text) if "0x" in text else float(text)


def _leaf_equal(got: Any, want: Any, dt: np.dtype[Any]) -> bool:
    kind = dt.kind
    if kind == "f":
        expected = _float(want)
        value = float(got)
        if math.isnan(expected):
            return math.isnan(value)
        return value == expected and math.copysign(1, value) == math.copysign(1, expected)
    if kind == "c":  # each part as a float: NaN equals NaN (zoo /dtypes/be_c16 holds nan+1j)
        number = complex(got)
        part = np.dtype("f8")
        return _leaf_equal(number.real, want[0], part) and _leaf_equal(number.imag, want[1], part)
    plain: Any
    if kind in "iu":
        plain = int(got)
    elif kind == "b":
        plain = bool(got)
    elif kind in "mM":
        plain = int(np.asarray(got).view("<i8"))
    elif kind == "V" and isinstance(want, int):  # HDF5 TIME read as raw little-endian bytes
        plain = int.from_bytes(bytes(got), "little", signed=True)
    elif kind in "SV":
        plain = bytes(got).hex()
    elif kind == "O" and isinstance(got, bytes):
        string = h5py.check_string_dtype(dt)
        utf8 = string is not None and string.encoding == "utf-8"
        plain = got.decode("utf-8") if utf8 else got.hex()
    else:
        plain = got
    return bool(plain == want)


def assert_matches(got: Any, want: Any, dt: np.dtype[Any], where: str) -> None:
    """``got`` (what the Slicer returned) equals ``want`` (the generator's JSON encoding)."""
    if isinstance(got, np.ndarray):
        if got.dtype.names is not None:
            assert isinstance(want, dict), where
            for name, column in want.items():
                assert_matches(got[name], column, got.dtype[name], f"{where}.{name}")
            return
        if got.ndim == 0:
            assert_matches(got[()], want, got.dtype, where)
            return
        assert isinstance(want, list), where
        assert len(want) == len(got), where
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            assert_matches(g, w, got.dtype, f"{where}[{i}]")
        return
    assert _leaf_equal(got, want, dt), f"{where}: {got!r} != {want!r}"


def test_zoo_recorded_values(
    zoo: LocalH5File, zoo_info: dict[str, Any], slicer: Slicer, budget: MemoryBudget
) -> None:
    values: dict[str, Any] = zoo_info["values"]
    assert len(values) > 50
    for path, want in values.items():
        with slicer.read(zoo, ReadRequest(path)) as result:
            assert result.array.flags.writeable
            assert_matches(result.array, want, result.array.dtype, path)
    assert budget.used(READ_SCRATCH) == 0


def test_zoo_every_dataset_reads(
    zoo: LocalH5File, zoo_info: dict[str, Any], slicer: Slicer
) -> None:
    objects: dict[str, Any] = zoo_info["objects"]
    count = 0
    for path, record in objects.items():
        resolves = record.get("resolves", True)
        if record["kind"] not in ("dataset", "soft_link", "external_link") or not resolves:
            continue
        info = slicer.info(zoo, path)
        if not info.is_dataset:
            continue
        array = fetch(slicer, zoo, ReadRequest(path))
        expected_shape = (0,) if info.shape is None else info.shape
        assert array.shape[: len(expected_shape)] == expected_shape, path
        count += 1
    assert count > 90


def _filter_values(kind: str, rows: int, cols: int) -> np.ndarray[Any, Any]:
    r = np.arange(rows, dtype=np.int64)[:, None]
    c = np.arange(cols, dtype=np.int64)[None, :]
    if kind == "uint16":
        return ((r * 13 + c * 7) % 4096).astype("<u2")
    values: np.ndarray[Any, Any] = (r * 0.25 + c * 0.125 + ((r * 7 + c * 3) % 16) * 0.0625).astype(
        "<f4"
    )
    return values


def test_zoo_filters(zoo: LocalH5File, zoo_info: dict[str, Any], slicer: Slicer) -> None:
    filters: dict[str, Any] = zoo_info["filters"]
    assert len(filters) >= 10
    for path, record in filters.items():
        info = slicer.info(zoo, path)
        assert info.shape is not None
        expected = _filter_values(record["data"], *info.shape)
        for sel in (None, (slice(17, 240, 3), slice(5, 395, 7))):
            got = fetch(slicer, zoo, ReadRequest(path, sel))
            want = expected if sel is None else expected[sel]
            tolerance = record["tolerance"]
            if tolerance is None:
                np.testing.assert_array_equal(got, want, err_msg=path)
            else:
                assert float(np.max(np.abs(got - want))) <= tolerance * 1.0001, path


def test_zoo_formulas(zoo: LocalH5File, slicer: Slicer, zoo_info: dict[str, Any]) -> None:
    rows, cols = np.mgrid[0:200, 0:300]
    np.testing.assert_array_equal(
        fetch(slicer, zoo, ReadRequest("/layouts/chunked_all_builtin", (slice(None, None, 3),))),
        (rows * 300 + cols - 30000).astype("<i4")[::3],
    )
    rows, cols = np.mgrid[0:100, 0:100]
    np.testing.assert_array_equal(
        fetch(slicer, zoo, ReadRequest("/layouts/chunked_nbit")), (rows * 37 + cols * 11) % 4096
    )
    np.testing.assert_array_equal(
        fetch(slicer, zoo, ReadRequest("/layouts/contiguous", (-1, slice(5, None, 9)))),
        (99 * 1000 + np.arange(5, 100, 9)).astype("<f8"),
    )
    np.testing.assert_array_equal(
        fetch(slicer, zoo, ReadRequest("/layouts/external_raw")), np.arange(120).reshape(12, 10)
    )
    np.testing.assert_array_equal(
        fetch(slicer, zoo, ReadRequest("/layouts/resizable")), np.arange(25) * 1.5
    )
    five = np.arange(2520, dtype="<i2").reshape(3, 4, 5, 6, 7)
    for sel in ((1, slice(None), slice(1, 4), -1, slice(None, None, 3)), (slice(None),) * 5):
        for axis in range(5):
            got = fetch(slicer, zoo, ReadRequest("/shapes/five_d", sel, block_axis=axis))
            np.testing.assert_array_equal(got, five[sel])
    six = (np.arange(576, dtype="<f4") * 0.5).reshape(2, 3, 4, 2, 3, 4)
    np.testing.assert_array_equal(
        fetch(slicer, zoo, ReadRequest("/shapes/six_d", (1, slice(None), 2))), six[1, :, 2]
    )
    side = int(zoo_info["images"]["side"])
    r, c = np.mgrid[0:side:97, 0:side:89]
    got = fetch(
        slicer, zoo, ReadRequest("/images/large", (slice(None, None, 97), slice(None, None, 89)))
    )
    np.testing.assert_array_equal(got, ((r + c) * 255 // (2 * side - 2)).astype("u1"))
    array = fetch(slicer, zoo, ReadRequest("/dtypes/array_3x4", slice(1, 4, 2)))
    i, rr, cc = np.mgrid[0:5, 0:3, 0:4]
    np.testing.assert_array_equal(array, (i * 100 + rr * 10 + cc).astype("<f4")[1:4:2])
    external = fetch(slicer, zoo, ReadRequest("/links/external"))
    er, ec = np.mgrid[0:5, 0:4]
    np.testing.assert_array_equal(external, (er * 10 + ec).astype("<f8"))
    temperature = fetch(slicer, zoo, ReadRequest("/netcdf/temperature"))
    t, la, lo = np.mgrid[0:24, 0:10, 0:20]
    want = (270 + 0.5 * t + 0.25 * la - 0.125 * lo).astype("<f4")
    want[0, 0:2, 0:3] = -999
    np.testing.assert_array_equal(temperature, want)


def test_zoo_wide_compound_field_subset(zoo: LocalH5File, slicer: Slicer) -> None:
    fields = ("f2339", "f0000", "f1170")
    got = fetch(slicer, zoo, ReadRequest("/dtypes/compound_wide", slice(10, 100, 30), fields))
    assert got.dtype.names == fields
    for name in fields:
        k = int(name[1:])
        np.testing.assert_array_equal(got[name], (np.arange(10, 100, 30) * 10000 + k).astype("f4"))


def test_zoo_virtual_datasets(zoo: LocalH5File, slicer: Slicer) -> None:
    rows, cols = np.mgrid[0:400, 0:50]
    good = (rows * 100 + cols).astype("f4")
    with slicer.read(zoo, ReadRequest("/vds/good", (slice(50, 350, 7), slice(None, None, 4)))) as r:
        np.testing.assert_array_equal(r.array, good[50:350:7, ::4])
        assert r.warnings == ()
    with slicer.read(zoo, ReadRequest("/vds/missing")) as r:
        np.testing.assert_array_equal(r.array[:300], good[:300])
        assert (r.array[300:] == -9999.0).all()
        assert r.warnings == (
            (
                "1 source file of this virtual dataset is missing or cannot be read; its part "
                "shows the fill value."
            ),
        )


def test_zoo_snippet_and_conversion_notes(zoo: LocalH5File, slicer: Slicer) -> None:
    with slicer.read(zoo, ReadRequest("/dtypes/float80_raw")) as result:
        if X87_NUMPY is None:
            assert result.warnings == ("80-bit long double shown as float64",)
        else:  # Linux x86_64: read as np.longdouble, as it is
            assert result.array.dtype == X87_NUMPY
            assert result.warnings == ()
    assert slicer.snippet(ReadRequest("/shapes/scalar_f8"), handle=zoo) == (
        'f["/shapes/scalar_f8"][()]'
    )


# ---------------------------------------------------------------------------- huge_sparse
@pytest.fixture(scope="module")
def sparse(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("huge_sparse", "huge_sparse.h5"), budget)
    yield handle
    handle.close()


def _formula(rows: Any, cols: Any) -> Any:
    return rows + cols * 2.0**-20


def test_huge_sparse_written_and_unwritten_chunks(
    sparse: LocalH5File, fixtures: FixtureStore, slicer: Slicer
) -> None:
    info = fixtures.info("huge_sparse")["sparse"]
    shape = tuple(info["shape"])
    cr, cc = info["chunks"]
    written = {tuple(c) for c in info["written_chunks"]}
    assert shape == (2**20 + 500, 2**17 + 300)
    for ci, cj in sorted(written):
        r0, c0 = ci * cr, cj * cc
        sel = (slice(r0 + 3, min(r0 + cr, shape[0]), 101), slice(c0, min(c0 + cc, shape[1]), 37))
        got = fetch(slicer, sparse, ReadRequest("/sparse", sel))
        rows = np.arange(shape[0])[sel[0]][:, None]
        cols = np.arange(shape[1])[sel[1]][None, :]
        np.testing.assert_array_equal(got, _formula(rows, cols))
    unwritten = (5, 7)
    assert unwritten not in written
    guard.reset_read_counts()
    sel = (slice(5 * cr + 10, 5 * cr + 20), slice(7 * cc, 7 * cc + 40))
    with slicer.read(sparse, ReadRequest("/sparse", sel)) as result:
        assert (result.array == -1.0).all()
        assert result.fill_blocks >= 1
        assert result.fill_blocks == result.plan_blocks
    assert getitem_calls() == 0


def test_huge_sparse_spanning_reads_and_partial_edges(
    sparse: LocalH5File, slicer: Slicer, fixtures: FixtureStore
) -> None:
    info = fixtures.info("huge_sparse")["sparse"]
    rows_total, cols_total = info["shape"]
    # (511, 63), (512, 64) and (513, 65) are written; (511, 64) and (512, 63) are not.
    sel = (slice(511 * 1024 + 1000, 513 * 1024 + 30, 3), slice(63 * 1024 + 1000, 65 * 1024 + 20, 5))
    with slicer.read(sparse, ReadRequest("/sparse", sel)) as result:
        rows = np.arange(rows_total)[sel[0]][:, None]
        cols = np.arange(cols_total)[sel[1]][None, :]
        chunk_r, chunk_c = rows // 1024, cols // 1024
        written = {tuple(c) for c in info["written_chunks"]}
        mask = np.vectorize(lambda a, b: (int(a), int(b)) in written)(chunk_r, chunk_c)
        expected = np.where(mask, _formula(rows, cols), -1.0)
        np.testing.assert_array_equal(result.array, expected)
        assert 0 < result.fill_blocks < result.plan_blocks
    # The last chunk row and column are partial (500 rows, 300 columns) and written.
    edge = (slice(rows_total - 500, None), slice(cols_total - 300, None))
    got = fetch(slicer, sparse, ReadRequest("/sparse", edge))
    assert got.shape == (500, 300)
    rows = np.arange(rows_total - 500, rows_total)[:, None]
    cols = np.arange(cols_total - 300, cols_total)[None, :]
    np.testing.assert_array_equal(got, _formula(rows, cols))
    # Flat element index beyond 2**32 (and beyond 2**36): exact.
    last = fetch(slicer, sparse, ReadRequest("/sparse", (-1, -1)))
    assert (rows_total - 1) * cols_total + (cols_total - 1) > 2**36
    assert float(last) == _formula(rows_total - 1, cols_total - 1)
    row = fetch(slicer, sparse, ReadRequest("/sparse", (2**20 + 7, slice(None, None, 4096))))
    np.testing.assert_array_equal(
        row,
        np.where(
            np.isin(np.arange(0, cols_total, 4096) // 1024, [0, 128]),
            _formula(2**20 + 7, np.arange(0, cols_total, 4096)),
            -1.0,
        ),
    )


def test_bigchunk_2g_is_refused_before_any_read(
    sparse: LocalH5File, slicer: Slicer, budget: MemoryBudget
) -> None:
    guard.reset_read_counts()
    request = ReadRequest("/bigchunk_2g", (slice(0, 10), slice(0, 10)))
    for call in (slicer.plan, slicer.read):
        with pytest.raises(ChunkTooLargeError) as info:
            call(sparse, request)
        assert str(info.value) == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    plan = slicer.plan(
        sparse,
        ReadRequest("/bigchunk_2g", (slice(0, 10), slice(0, 10)), allow_temporary_budget=5 * GiB),
    )
    assert plan.cost.chunk_bytes == 2 * GiB
    assert plan.cost.decompress_bytes == 4 * GiB  # the chunk bypasses the cache: twice its size
    assert reads() == 0
    assert budget.used(READ_SCRATCH) == 0


@pytest.mark.parametrize(
    ("path", "total"),
    [("/bigchunk_2g", 2 * GiB), ("/bigchunk_128m", 130 * MiB), ("/bigchunk_128m", 200 * MiB)],
)
def test_chunk_whose_decode_exceeds_the_budget_is_too_large(
    sparse: LocalH5File, path: str, total: int
) -> None:
    """One element of a gzip chunk that bypasses the cache needs twice the chunk to decode;
    at the default 2 GiB budget /bigchunk_2g is "Chunk too large", not "select fewer rows"."""
    guard.reset_read_counts()
    slicer = Slicer(MemoryBudget(total))
    request = ReadRequest(path, (0, slice(0, 1)))
    with pytest.raises(ChunkTooLargeError) as info:
        slicer.plan(sparse, request)
    assert info.value.budget_bytes == total
    assert reads() == 0
    raise_by = required_raise(info.value)
    assert raise_by is not None
    plan = slicer.plan(sparse, replace(request, allow_temporary_budget=raise_by))
    assert plan.cost.peak <= total + raise_by  # the offered raise is enough
    assert raise_by >= 2 * info.value.chunk_bytes - total  # and twice the chunk is needed


def test_virtual_dataset_over_a_big_chunk_is_refused(
    fixtures: FixtureStore, tmp_path: Path, budget: MemoryBudget
) -> None:
    """A VDS over /bigchunk_128m (128 MiB gzip chunks) at a 64 MiB budget: HDF5 would decode a
    whole source chunk for any element, so the read is refused like a read of the source."""
    source = fixtures.path("huge_sparse", "huge_sparse.h5")
    with h5py.File(tmp_path / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=(8192, 8192), dtype="<f8")
        layout[...] = h5py.VirtualSource(str(source), "/bigchunk_128m", shape=(8192, 8192))
        f.create_virtual_dataset("v", layout, fillvalue=0.0)
    guard.reset_read_counts()
    slicer = Slicer(MemoryBudget(64 * MiB))
    with open_file(tmp_path / "vds.h5", budget) as handle:
        for use_cache in (True, False):
            request = ReadRequest("/v", (slice(0, 10), slice(0, 10)), use_cache=use_cache)
            for call in (slicer.plan, slicer.read):
                with pytest.raises(ChunkTooLargeError) as info:
                    call(handle, request)
                assert str(info.value) == (
                    "Chunk too large for memory budget (128 MB chunk, 64.0 MB budget)"
                )
    assert reads() == 0


def test_bigchunk_128m_reads_within_budget(sparse: LocalH5File, slicer: Slicer) -> None:
    with slicer.read(
        sparse, ReadRequest("/bigchunk_128m", (slice(4090, 4100), slice(10, 20)))
    ) as r:
        assert r.array[:6].tolist() == [[1.0] * 10] * 6  # rows 4090-4095 lie in chunk (0, 0)
        assert r.array[6:].tolist() == [[0.0] * 10] * 4  # rows 4096+: unwritten, fill value 0.0
        assert r.fill_blocks == 1


# ---------------------------------------------------------------------------- huge_contig
@pytest.fixture(scope="module")
def contig(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("huge_contig", "huge_contig.h5"), budget)
    yield handle
    handle.close()


def test_huge_contig_last_element_is_fill_and_fast(
    contig: LocalH5File, fixtures: FixtureStore
) -> None:
    info = fixtures.info("huge_contig")
    n = info["contig_200g"]["shape"][0]
    assert n > 2**34
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    start = time.perf_counter()
    with slicer.read(contig, ReadRequest("/contig_200g", n - 1)) as result:
        assert float(result.array) == -2.0
    elapsed = time.perf_counter() - start
    assert elapsed < 0.3, f"jump to the last row took {elapsed * 1000:.0f} ms"
    assert (
        fetch(slicer, contig, ReadRequest("/contig_200g", slice(n - 5, None, 2))).tolist()
        == [-2.0] * 3
    )
    corner = fetch(slicer, contig, ReadRequest("/contig_2d_400g", (-1, slice(-3, None))))
    assert corner.tolist() == [-2.0] * 3
    i2 = fetch(slicer, contig, ReadRequest("/contig_i2_100g", -1))
    assert i2.dtype == np.int16
    assert int(i2) == -3


def test_huge_contig_ten_gigabytes_are_refused(contig: LocalH5File, slicer: Slicer) -> None:
    guard.reset_read_counts()
    with pytest.raises(BudgetExceededError) as info:
        slicer.read(contig, ReadRequest("/contig_200g", slice(0, 10 * GiB // 8)))
    assert info.value.needed == 10 * GiB
    assert reads() == 0


def test_iter_blocks_streams_200_mb_at_a_64_mib_budget(contig: LocalH5File) -> None:
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    handle = open_file(contig.path, budget)
    try:
        n = 200_000_000 // 8
        request = ReadRequest("/contig_200g", slice(10**10, 10**10 + n), use_cache=False)
        with pytest.raises(BudgetExceededError):
            slicer.read(handle, request)  # the output alone exceeds the budget
        total = 0
        peak_scratch = 0
        tracemalloc.start()
        try:
            for dest, values in slicer.iter_blocks(handle, request):
                assert isinstance(dest[0], slice)
                assert (values == -2.0).all()
                total += values.size
                peak_scratch = max(peak_scratch, budget.used(READ_SCRATCH))
            _current, traced_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert total == n
        assert peak_scratch <= 4 * MiB
        assert traced_peak < 16 * MiB, f"traced peak {traced_peak / MiB:.1f} MiB"
        assert budget.used(READ_SCRATCH) == 0
    finally:
        handle.close()


# ------------------------------------------------------------------------------ big_table
@pytest.fixture(scope="module")
def table(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("big_table", "big_table.h5"), budget)
    yield handle
    handle.close()


def test_big_table_field_subsets_across_chunk_boundaries(
    table: LocalH5File, fixtures: FixtureStore, slicer: Slicer
) -> None:
    info = fixtures.info("big_table")
    chunk = info["chunk_rows"]
    codes = [c.encode() for c in info["codes"]]
    t0, step = info["t0_ns"], info["ts_step_ns"]
    start, stop = chunk - 40, chunk + 40
    fields = ("ts", "code", "id", "flag")
    got = fetch(slicer, table, ReadRequest("/table", slice(start, stop), fields))
    assert got.dtype.names == fields
    rows = np.arange(start, stop)
    np.testing.assert_array_equal(got["id"], rows)
    np.testing.assert_array_equal(got["flag"], rows % 3 == 0)
    assert got["code"].tolist() == [codes[r % len(codes)] for r in rows]
    assert ((got["ts"] >= t0 + rows * step) & (got["ts"] < t0 + (rows + 1) * step)).all()
    samples = {s["row"]: s for s in info["samples"]}
    for row, sample in samples.items():
        rec = fetch(slicer, table, ReadRequest("/table", row, ("note", "value", "kind", "ts")))
        note: object = rec["note"][()]
        assert isinstance(note, bytes)
        assert note == sample["note"].encode("utf-8")
        assert float(rec["value"]) == sample["value"]
        assert int(rec["kind"]) == sample["kind"]
        assert int(rec["ts"]) == sample["ts"]
    labels = fetch(slicer, table, ReadRequest("/table", slice(0, 1000), ("kind",)))
    assert h5py.check_enum_dtype(labels.dtype["kind"]) == info["kind_labels"]


def test_big_table_vlen_blocks_are_capped_by_bytes(
    table: LocalH5File, fixtures: FixtureStore
) -> None:
    info = fixtures.info("big_table")
    chunk = info["chunk_rows"]
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    with slicer.read(table, ReadRequest("/table", slice(0, 2 * chunk))) as result:
        assert result.array["note"][-1] is not None
        assert result.cost.approximate
    plan = slicer.plan(table, ReadRequest("/table", slice(0, 2 * chunk)))
    assert plan.blocks is not None
    assert plan.blocks.rows_per_block < chunk  # vlen notes: a chunk is cut into parts
    stats = slicer.cache.stats
    assert stats.entries >= 4
    per_block = stats.bytes / stats.entries
    assert 0.5 * plan.blocks.target_bytes <= per_block <= 1.5 * plan.blocks.target_bytes
    estimate = slicer.vlen_estimate(table, "/table")
    assert estimate is not None
    assert 40 < estimate < 200  # notes of 8-40 characters, as bytes objects


# ------------------------------------------------------------------------------------ bad
def test_unavailable_filter(fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget) -> None:
    info = fixtures.info("bad")["files"]["bad_filter.h5"]
    handle = open_file(fixtures.path("bad", "bad_filter.h5"), budget)
    try:
        guard.reset_read_counts()
        for call in (slicer.plan, slicer.read):
            with pytest.raises(FilterUnavailableError) as refused:
                call(handle, ReadRequest("/gz"))
            assert refused.value.filter_id == info["filter"]["id"] == 32767
            assert refused.value.filter_name == "mystery"
            assert refused.value.hint is not None
        assert reads() == 0
        with pytest.raises(FilterUnavailableError) as failed:
            slicer.read(handle, ReadRequest("/gz", allow_unavailable_filters=True))
        assert failed.value.filter_id == 32767
        assert "can't open directory" in failed.value.detail  # HDF5's own error, translated
        assert reads() > 0
        assert fetch(slicer, handle, ReadRequest("/plain")).shape[0] > 0
        assert budget.used(READ_SCRATCH) == 0
    finally:
        handle.close()


def test_virtual_dataset_over_an_unavailable_filter(
    fixtures: FixtureStore, tmp_path: Path, budget: MemoryBudget
) -> None:
    """A virtual dataset whose source needs a filter that is not available is refused before any
    value is read, naming the filter, as the source itself is (HDF5 only says it found no
    plugin)."""
    shutil.copyfile(fixtures.path("bad", "bad_filter.h5"), tmp_path / "bad_filter.h5")
    with h5py.File(tmp_path / "bad_filter.h5", "r") as f:
        shape, dtype = f["gz"].shape, f["gz"].dtype
    with h5py.File(tmp_path / "vds.h5", "w") as f:
        layout = h5py.VirtualLayout(shape=shape, dtype=dtype)
        layout[...] = h5py.VirtualSource("bad_filter.h5", "gz", shape=shape)
        f.create_virtual_dataset("v", layout, fillvalue=0)
    slicer = Slicer(budget)
    handle = open_file(tmp_path / "vds.h5", budget)
    try:
        guard.reset_read_counts()
        for call in (slicer.plan, slicer.read):
            with pytest.raises(FilterUnavailableError) as refused:
                call(handle, ReadRequest("/v", tuple(slice(0, 2) for _ in shape)))
            assert (refused.value.filter_id, refused.value.filter_name) == (32767, "mystery")
            assert refused.value.hint is not None
            assert "'gz' in 'bad_filter.h5'" in refused.value.detail
        assert reads() == 0
        assert budget.used(READ_SCRATCH) == 0
    finally:
        handle.close()
        slicer.close()


def test_corrupt_chunk(fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget) -> None:
    handle = open_file(fixtures.path("bad", "bad_corrupt.h5"), budget)
    try:
        for path in ("/corrupt/gz", "/corrupt/fl"):
            with pytest.raises(CorruptFileError):
                slicer.read(handle, ReadRequest(path, slice(0, 2048)))
            assert fetch(slicer, handle, ReadRequest(path, slice(2048, 8192))).shape == (6144,)
        assert budget.used(READ_SCRATCH) == 0
    finally:
        handle.close()


def test_deleted_while_open(fixtures: FixtureStore, tmp_path: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("an open file cannot be deleted on Windows")
    copy = tmp_path / "userblock.h5"
    shutil.copyfile(fixtures.path("zoo", "userblock.h5"), copy)
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    handle = open_file(copy, budget)
    try:
        assert fetch(slicer, handle, ReadRequest("/data")).tolist() == list(range(10))
        copy.unlink()
        guard.reset_read_counts()
        with pytest.raises(FileGoneError):
            slicer.read(handle, ReadRequest("/data"))
        assert reads() == 0
    finally:
        handle.close()


# -------------------------------------------------------------------------------- latency
def test_read_latencies(
    sparse: LocalH5File, contig: LocalH5File, table: LocalH5File, fixtures: FixtureStore
) -> None:
    """PROMPT.md section 7: cells filled < 150 ms after scrolling stops (uncached) and a jump to
    row 10**10 - 1 < 300 ms. Generous bounds here (CI machines vary); docs record the numbers."""
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    rows = fixtures.info("big_table")["rows"]
    timings: dict[str, float] = {}

    def timed(name: str, handle: LocalH5File, request: ReadRequest) -> None:
        start = time.perf_counter()
        slicer.read(handle, request).release()
        timings[name] = (time.perf_counter() - start) * 1000

    timed("table page cold", table, ReadRequest("/table", slice(rows // 2, rows // 2 + 60)))
    timed("table page warm", table, ReadRequest("/table", slice(rows // 2 + 1, rows // 2 + 61)))
    timed("contig jump cold", contig, ReadRequest("/contig_200g", (slice(10**10 - 60, 10**10),)))
    timed(
        "contig jump warm", contig, ReadRequest("/contig_200g", (slice(10**10 - 59, 10**10 + 1),))
    )
    timed(
        "sparse page cold",
        sparse,
        ReadRequest(
            "/sparse", (slice(1023 * 1024, 1023 * 1024 + 60), slice(127 * 1024, 127 * 1024 + 20))
        ),
    )
    timed(
        "sparse page warm",
        sparse,
        ReadRequest(
            "/sparse",
            (slice(1023 * 1024 + 1, 1023 * 1024 + 61), slice(127 * 1024, 127 * 1024 + 20)),
        ),
    )
    for name, ms in timings.items():
        limit = 150 if "cold" in name else 50
        assert ms < limit * 4, f"{name}: {ms:.1f} ms"

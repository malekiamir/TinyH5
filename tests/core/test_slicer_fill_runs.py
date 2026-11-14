"""``Slicer.fill_runs`` and ``FillRuns`` (M4 contract 4.1.4, 8.1.1).

For one 1-D series of a dataset, ``fill_runs`` says which rows may hold data and gives the
storage facts that plan a plot's reads, from metadata only:

* unallocated contiguous datasets of the huge_contig fixture are constant at their fill values;
* listed chunked series (``/sparse``, ``/grid_1e10x1e6``, ``/series_1e9``) have exactly the
  manifest's written chunks along their axis, and unwritten rows read as the fill value without
  a data call;
* fully written chunked data (big_table ``/table``, zoo ``/netcdf/temperature``, whose listing is
  ``None`` [CP3]) is one unlisted run with its chunk geometry; allocated contiguous and compact
  data is one run without chunks;
* virtual datasets, external raw storage, SWMR files and unwritten rows without a usable fill
  value give ``None``;
* nothing is read (runtime guard), and the written-chunk listing is walked once per file
  generation, shared with reads;
* the record's checks, ``written_rows`` / ``written_chunks`` against brute force, rows up to
  2^63 - 1, and a seeded property test against the chunks written into random datasets.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import math
import os
import pickle
import statistics
import subprocess
import sys
import time
import typing
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5d, h5p, h5s, h5t

from tests import guard
from tests.conftest import FixtureStore, property_trials
from tests.timing import limit
from tinyh5.core import slicer as slicer_module
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import (
    BrokenLinkError,
    FileChangedError,
    FileGoneError,
    NotADatasetError,
    SelectionError,
    TinyH5Error,
)
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer, StorageLayout
from tinyh5.core.util import MiB, ceil_div

INT64_MAX = 2**63 - 1

#: A writer that turns SWMR writing on and exits without closing: the superblock keeps its
#: SWMR-write flags, so ``open_file`` opens the file in SWMR read mode (as in test_slicer_m3).
CRASHED_SWMR_WRITER = """
import os, sys
import h5py
f = h5py.File(sys.argv[1], "a", libver="latest")
f.swmr_mode = True
os._exit(0)
"""


# ------------------------------------------------------------------------------- helpers
def guarded_calls() -> int:
    """Guarded h5py read calls so far (the Slicer's own included): unchanged = no data call."""
    return sum(guard.read_counts().values())


@contextlib.contextmanager
def guard_unchanged() -> Iterator[None]:
    """Assert that the block makes no guarded h5py read call."""
    before = guarded_calls()
    yield
    assert guarded_calls() == before


class _CountingId:
    """A DatasetID proxy counting calls of the chunk-index functions (h5py's ``DatasetID``
    methods cannot be patched)."""

    COUNTED = ("get_num_chunks", "chunk_iter", "get_storage_size", "get_chunk_info")

    def __init__(self, dsid: Any, counts: dict[str, int], *, fail: bool = False) -> None:
        self._dsid = dsid
        self._counts = counts
        self._fail = fail

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._dsid, name)
        if name not in self.COUNTED:
            return attr

        def counted(*args: Any, **kwargs: Any) -> Any:
            self._counts[name] = self._counts.get(name, 0) + 1
            if self._fail:
                raise RuntimeError(f"{name} failed (test)")
            return attr(*args, **kwargs)

        return counted


def spy_listings(
    monkeypatch: pytest.MonkeyPatch, *, fail: bool = False
) -> dict[str, dict[str, int]]:
    """Count the chunk-index calls of every ``_list_written`` (reads and ``fill_runs``), per
    dataset path; with ``fail`` every such call raises."""
    counts: dict[str, dict[str, int]] = {}
    real = slicer_module._list_written

    def listing(dsid: Any, info: Any) -> Any:
        return real(_CountingId(dsid, counts.setdefault(info.path, {}), fail=fail), info)

    monkeypatch.setattr(slicer_module, "_list_written", listing)
    return counts


def merged_runs(ks: Iterable[int], chunk_rows: int, n: int) -> list[list[int]]:
    """Row runs of the chunks ``ks`` along an axis of ``n`` rows (brute force, Python ints)."""
    runs: list[list[int]] = []
    for k in sorted(set(ks)):
        r0, r1 = k * chunk_rows, min((k + 1) * chunk_rows, n)
        if runs and runs[-1][1] == r0:
            runs[-1][1] = r1
        else:
            runs.append([r0, r1])
    return runs


def series_chunks(
    written: Iterable[tuple[int, ...]],
    chunks: tuple[int, ...],
    axis: int,
    index: tuple[int, ...],
) -> list[int]:
    """Chunk indices along ``axis`` of the written chunk coordinates at ``index``."""
    return sorted(
        c[axis]
        for c in written
        if all(c[d] == index[d] // chunks[d] for d in range(len(chunks)) if d != axis)
    )


def brute_rows(ks: Iterable[int], chunk_rows: int, n: int, r0: int, r1: int) -> int:
    lo, hi = min(max(r0, 0), n), min(max(r1, 0), n)
    total = 0
    for k in set(ks):
        total += max(0, min((k + 1) * chunk_rows, n, hi) - max(k * chunk_rows, lo))
    return total


def brute_chunks(ks: Iterable[int], chunk_rows: int, n: int, r0: int, r1: int) -> int:
    lo, hi = min(max(r0, 0), n), min(max(r1, 0), n)
    if hi <= lo:
        return 0
    return sum(1 for k in set(ks) if k * chunk_rows < hi and min((k + 1) * chunk_rows, n) > lo)


def edge_ranges(n: int, chunk_rows: int, ks: Iterable[int]) -> list[tuple[int, int]]:
    """Ranges at and around the edges of the given chunks and of the series."""
    ranges = [(0, n), (-5, n + 5), (n, n + 10), (5, 5), (7, 3), (0, 1), (n - 1, n)]
    for k in sorted(set(ks))[:12]:
        a, b = k * chunk_rows, min((k + 1) * chunk_rows, n)
        ranges += [(a, b), (a - 1, a + 1), (b - 1, b + 1), (a + 1, b - 1), (b, b + chunk_rows)]
    return ranges


def check_record(runs: FillRuns) -> None:
    """Invariants every record keeps."""
    assert isinstance(runs.written, np.ndarray)
    assert runs.written.dtype == np.int64
    assert runs.written.ndim == 2
    assert runs.written.shape[1] == 2
    assert runs.written.flags.c_contiguous
    assert runs.constant == (len(runs.written) == 0)
    assert type(runs.n) is int
    assert type(runs.chunk_rows) is int
    assert type(runs.chunk_bytes) is int
    assert type(runs.row_bytes) is int
    assert type(runs.listed) is bool
    assert runs.fill is None or isinstance(runs.fill, np.generic)
    if len(runs.written):
        starts, stops = runs.written[:, 0], runs.written[:, 1]
        assert int(starts[0]) >= 0
        assert int(stops[-1]) <= runs.n
        assert bool(np.all(starts < stops))
        assert bool(np.all(starts[1:] > stops[:-1]))
    if runs.layout == "chunked":
        assert runs.chunk_rows >= 1
        assert bool(np.all(runs.written[:, 0] % runs.chunk_rows == 0))
    else:
        assert (runs.chunk_rows, runs.chunk_bytes, runs.listed) == (0, 0, False)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


@pytest.fixture
def huge_contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


# ------------------------------------------------------- unallocated contiguous: constant
CONSTANT_CASES = [
    ("contig_200g", 0, (0,)),
    ("contig_2d_400g", 0, (0, 0)),
    ("contig_2d_400g", 0, (0, 49_999)),
    ("contig_2d_400g", 1, (999_999, 0)),
    ("contig_i2_100g", 0, (0,)),
]


@pytest.mark.parametrize(("name", "axis", "index"), CONSTANT_CASES)
def test_unallocated_contiguous_data_is_constant(  # noqa: PLR0917  (pytest parameters)
    fixtures: FixtureStore,
    huge_contig: Path,
    slicer: Slicer,
    name: str,
    axis: int,
    index: tuple[int, ...],
) -> None:
    record = fixtures.info("huge_contig")[name]
    shape = tuple(record["shape"])
    dtype = np.dtype(record["dtype"])
    with open_file(huge_contig, slicer.budget) as handle:
        before = guarded_calls()
        runs = slicer.fill_runs(handle, record["path"], axis=axis, index=index)
        assert guarded_calls() == before
    assert runs is not None
    check_record(runs)
    assert runs.n == shape[axis]
    assert runs.constant
    assert runs.written.shape == (0, 2)
    assert runs.layout == "contiguous"
    assert (runs.chunk_rows, runs.chunk_bytes, runs.listed) == (0, 0, False)
    assert runs.row_bytes == dtype.itemsize
    assert isinstance(runs.fill, np.generic)
    assert runs.fill.dtype == dtype
    assert runs.fill == record["fillvalue"]  # -2.0, -2.0, -3
    assert runs.written_rows(0, runs.n) == 0
    assert runs.written_chunks(0, runs.n) == 0


def test_constant_fill_values_are_the_contract_ones(huge_contig: Path, slicer: Slicer) -> None:
    with open_file(huge_contig, slicer.budget) as handle:
        fills = [
            slicer.fill_runs(handle, path, axis=0, index=index)
            for path, index in (
                ("/contig_200g", (0,)),
                ("/contig_2d_400g", (0, 3)),
                ("/contig_i2_100g", (0,)),
            )
        ]
    assert [None if f is None else f.fill for f in fills] == [-2.0, -2.0, -3]
    assert [None if f is None else type(f.fill) for f in fills] == [
        np.float64,
        np.float64,
        np.int16,
    ]
    assert [None if f is None else f.n for f in fills] == [
        26_843_545_600,
        1_000_000,
        53_687_091_200,
    ]


# ------------------------------------------------------------ listed chunked series
def _manifest_chunks(record: dict[str, Any]) -> list[tuple[int, ...]]:
    return [tuple(c) if isinstance(c, list) else (int(c),) for c in record["written_chunks"]]


LISTED_CASES = [
    ("sparse", 0, (0, 0)),
    ("sparse", 0, (0, 65_686)),
    ("sparse", 0, (0, 131_371)),
    ("sparse", 1, (1_048_575, 0)),
    ("sparse", 1, (1_049_075, 0)),  # the last row: the last (partial) chunk row
    ("sparse", 1, (524_800, 0)),
    ("grid_1e10x1e6", 0, (0, 0)),
    ("grid_1e10x1e6", 0, (0, 999_999)),
    ("grid_1e10x1e6", 0, (0, 500_000)),
    ("grid_1e10x1e6", 1, (9_999_999_999, 0)),
    ("series_1e9", 0, (0,)),
]


@pytest.mark.parametrize(("name", "axis", "index"), LISTED_CASES)
def test_listed_series_hold_the_manifest_chunks(  # noqa: PLR0917  (pytest parameters)
    fixtures: FixtureStore,
    huge_sparse: Path,
    slicer: Slicer,
    name: str,
    axis: int,
    index: tuple[int, ...],
) -> None:
    record = fixtures.info("huge_sparse")[name]
    shape = tuple(record["shape"])
    chunks = tuple(record["chunks"])
    with open_file(huge_sparse, slicer.budget) as handle:
        before = guarded_calls()
        runs = slicer.fill_runs(handle, record["path"], axis=axis, index=index)
        assert guarded_calls() == before
    assert runs is not None
    check_record(runs)
    n, chunk_rows = shape[axis], chunks[axis]
    ks = series_chunks(_manifest_chunks(record), chunks, axis, index)
    assert ks  # every case crosses at least one written chunk
    assert runs.written.tolist() == merged_runs(ks, chunk_rows, n)
    assert runs.listed
    assert not runs.constant
    assert runs.layout == "chunked"
    assert runs.n == n
    assert runs.chunk_rows == chunk_rows
    assert runs.chunk_bytes == record["chunk_bytes"]
    assert runs.row_bytes == np.dtype(record["dtype"]).itemsize
    fill = record["fillvalue"]
    assert isinstance(runs.fill, np.generic)
    assert runs.fill.dtype == np.dtype(record["dtype"])
    if fill == "nan":
        assert math.isnan(float(runs.fill))
    else:
        assert runs.fill == fill
    for r0, r1 in edge_ranges(n, chunk_rows, ks):
        assert runs.written_rows(r0, r1) == brute_rows(ks, chunk_rows, n, r0, r1), (r0, r1)
        assert runs.written_chunks(r0, r1) == brute_chunks(ks, chunk_rows, n, r0, r1), (r0, r1)


def test_series_1e9_has_nine_runs(huge_sparse: Path, slicer: Slicer) -> None:
    # Chunks 0-3, 953-956 and 1906-1907 merge; 270, 424, 1190, 1466, 1568 and 1904 stay alone
    # (M4_WAVE_1-0 section 3).
    with open_file(huge_sparse, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
    assert runs is not None
    c = 1 << 19
    assert runs.written.tolist() == [
        [0, 4 * c],
        [270 * c, 271 * c],
        [424 * c, 425 * c],
        [953 * c, 957 * c],
        [1190 * c, 1191 * c],
        [1466 * c, 1467 * c],
        [1568 * c, 1569 * c],
        [1904 * c, 1905 * c],
        [1906 * c, 10**9],
    ]
    assert runs.written[-1].tolist() == [999_292_928, 1_000_000_000]
    assert runs.written_chunks(0, 10**9) == 16
    assert runs.written_rows(0, 10**9) == 15 * c + (10**9 - 1907 * c)
    assert runs.written_chunks(4 * c, 5 * c) == 0  # the unwritten probe chunk 4
    assert (runs.chunk_rows, runs.chunk_bytes, runs.row_bytes) == (c, 4 * MiB, 8)


def test_random_ranges_count_rows_and_chunks_exactly(
    fixtures: FixtureStore, huge_sparse: Path, slicer: Slicer
) -> None:
    rng = np.random.default_rng(20261111)
    info = fixtures.info("huge_sparse")
    cases = [("series_1e9", 0, (0,)), ("sparse", 0, (0, 0)), ("grid_1e10x1e6", 1, (0, 0))]
    with open_file(huge_sparse, slicer.budget) as handle:
        for name, axis, index in cases:
            record = info[name]
            shape, chunks = tuple(record["shape"]), tuple(record["chunks"])
            runs = slicer.fill_runs(handle, record["path"], axis=axis, index=index)
            assert runs is not None
            n, chunk_rows = shape[axis], chunks[axis]
            ks = series_chunks(_manifest_chunks(record), chunks, axis, index)
            for _ in range(property_trials()):
                a, b = (int(v) for v in rng.integers(-chunk_rows, n + chunk_rows, size=2))
                if rng.random() < 0.5:  # near a written chunk
                    k = int(rng.choice(ks))
                    a = k * chunk_rows + int(rng.integers(-chunk_rows, chunk_rows))
                    b = a + int(rng.integers(0, 3 * chunk_rows))
                lo, hi = min(a, b), max(a, b)
                assert runs.written_rows(lo, hi) == brute_rows(ks, chunk_rows, n, lo, hi)
                assert runs.written_chunks(lo, hi) == brute_chunks(ks, chunk_rows, n, lo, hi)


# ------------------------------------------------------ every chunk written: no listing
def test_fully_written_chunked_data_is_one_unlisted_run(
    big_table: Path, zoo: Path, slicer: Slicer
) -> None:
    # _list_written gives None for both: every chunk is written [CP3].
    budget = slicer.budget
    with open_file(big_table, budget) as handle:
        before = guarded_calls()
        table = slicer.fill_runs(handle, "/table", axis=0, index=(0,))
        assert guarded_calls() == before
        info = slicer.info(handle, "/table")
    assert table is not None
    check_record(table)
    n = 262_144
    assert table.written.tolist() == [[0, n]]
    assert not table.listed
    assert not table.constant
    assert table.layout == "chunked"
    assert table.chunk_rows == 65_536
    assert table.chunk_bytes == 65_536 * info.itemsize
    assert table.row_bytes == info.itemsize  # every field of the record
    assert isinstance(table.fill, np.void)  # the fill record, its vlen note included
    assert table.fill.dtype.names == ("id", "value", "flag", "kind", "code", "note", "ts")
    assert (table.fill["id"], table.fill["value"], table.fill["ts"]) == (0, 0.0, 0)
    assert table.written_chunks(0, n) == 4
    assert table.written_chunks(65_535, 65_537) == 2
    assert table.written_chunks(65_536, 131_072) == 1
    assert table.written_rows(100, 200_000) == 199_900
    with open_file(zoo, budget) as handle:
        for index in ((0, 0, 0), (0, 9, 19), (0, 4, 11), (4, 11)):
            temperature = slicer.fill_runs(handle, "/netcdf/temperature", axis=0, index=index)
            assert temperature is not None
            check_record(temperature)
            assert temperature.written.tolist() == [[0, 24]]
            assert not temperature.listed
            assert temperature.chunk_rows == 6
            assert temperature.chunk_bytes == 6 * 10 * 20 * 4
            assert temperature.row_bytes == 4
            assert temperature.fill == np.float32(-999.0)
            assert temperature.written_chunks(0, 24) == 4
            assert temperature.written_chunks(5, 7) == 2
        along_lat = slicer.fill_runs(handle, "/netcdf/temperature", axis=1, index=(23, 0, 19))
    assert along_lat is not None
    assert along_lat.written.tolist() == [[0, 10]]
    assert (along_lat.n, along_lat.chunk_rows, along_lat.written_chunks(0, 10)) == (10, 10, 1)


# --------------------------------------------- allocated contiguous and compact: one run
def _create_compact(f: h5py.File, name: str, data: np.ndarray[Any, Any]) -> None:
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_layout(h5d.COMPACT)
    tid = h5t.py_create(data.dtype, logical=True)
    dsid = h5d.create(f.id, name.encode(), tid, h5s.create_simple(data.shape), dcpl=dcpl)
    dsid.write(h5s.ALL, h5s.ALL, np.ascontiguousarray(data))
    dsid.close()


def test_allocated_contiguous_and_compact_data_is_one_run(
    zoo: Path, tmp_path: Path, slicer: Slicer
) -> None:
    record = np.dtype([("a", "<i4"), ("b", "<f8"), ("c", "S3")])
    path = tmp_path / "layouts.h5"
    with h5py.File(path, "w") as f:
        _create_compact(f, "compact_i2", np.arange(100, dtype="<i2"))
        _create_compact(f, "compact_rec", np.zeros(7, dtype=record))
        f.create_dataset("contig_2d", data=np.arange(60.0).reshape(12, 5), fillvalue=9.5)
    with open_file(path, slicer.budget) as handle, guard_unchanged():
        compact = slicer.fill_runs(handle, "/compact_i2", axis=0, index=(0,))
        rec = slicer.fill_runs(handle, "/compact_rec", axis=0, index=())
        column = slicer.fill_runs(handle, "/contig_2d", axis=0, index=(0, 4))
        row = slicer.fill_runs(handle, "/contig_2d", axis=1, index=(11, 0))
    assert compact is not None
    assert rec is not None
    assert column is not None
    assert row is not None
    for runs, n, layout, row_bytes in (
        (compact, 100, "compact", 2),
        (rec, 7, "compact", record.itemsize),
        (column, 12, "contiguous", 8),
        (row, 5, "contiguous", 8),
    ):
        check_record(runs)
        assert runs.written.tolist() == [[0, n]]
        assert (runs.n, runs.layout, runs.row_bytes) == (n, layout, row_bytes)
        assert (runs.chunk_rows, runs.chunk_bytes, runs.listed) == (0, 0, False)
        assert runs.written_rows(0, n) == n
        assert runs.written_rows(2, 5) == 3
        assert runs.written_chunks(0, n) == 0
    assert compact.fill == np.int16(0)
    assert isinstance(rec.fill, np.void)
    assert rec.fill.dtype == record
    assert column.fill == 9.5
    with open_file(zoo, slicer.budget) as handle, guard_unchanged():
        float64 = slicer.fill_runs(handle, "/dtypes/float64", axis=0, index=(0,))
        zoo_compact = slicer.fill_runs(handle, "/layouts/compact", axis=1, index=(3, 0))
        unallocated_nv = slicer.fill_runs(handle, "/netcdf/nv", axis=0, index=(0,))
    assert float64 is not None
    assert float64.written.tolist() == [[0, 10]]
    assert (float64.layout, float64.chunk_rows, float64.row_bytes) == ("contiguous", 0, 8)
    assert zoo_compact is not None
    assert zoo_compact.written.tolist() == [[0, 5]]
    assert (zoo_compact.layout, zoo_compact.row_bytes) == ("compact", 4)
    # netCDF's dimension dataset without values was never allocated: it reads as its fill.
    assert unallocated_nv is not None
    assert unallocated_nv.constant


# -------------------------------------------------------------------- None: read everything
def test_virtual_external_and_swmr_series_give_none(
    zoo: Path, tmp_path: Path, slicer: Slicer
) -> None:
    budget = slicer.budget
    with open_file(zoo, budget) as handle, guard_unchanged():
        for path in ("/vds/good", "/vds/missing"):
            assert slicer.fill_runs(handle, path, axis=0, index=(0, 3)) is None
            assert slicer.fill_runs(handle, path, axis=1, index=(399, 0)) is None
        # zoo.h5:/layouts/external_raw keeps its values in zoo_external.raw
        assert slicer.info(handle, "/layouts/external_raw").external_files
        assert slicer.fill_runs(handle, "/layouts/external_raw", axis=0, index=(0, 1)) is None
    swmr = tmp_path / "swmr.h5"
    with h5py.File(swmr, "w", libver="latest") as f:
        f.create_dataset("unalloc", shape=(1000, 20), dtype="<f8", fillvalue=3.0)
        grow = f.create_dataset("grow", shape=(64,), maxshape=(None,), chunks=(8,), dtype="<f8")
        grow[:8] = np.arange(8.0)
    with open_file(swmr, budget) as handle:  # not yet in SWMR mode: records
        assert slicer.fill_runs(handle, "/unalloc", axis=0, index=(0, 1)) is not None
        assert slicer.fill_runs(handle, "/grow", axis=0, index=(0,)) is not None
    subprocess.run([sys.executable, "-c", CRASHED_SWMR_WRITER, str(swmr)], check=True, timeout=60)
    swmr_slicer = Slicer(budget)
    try:
        with open_file(swmr, budget) as handle, guard_unchanged():
            assert handle.is_swmr
            assert swmr_slicer.fill_runs(handle, "/unalloc", axis=0, index=(0, 1)) is None
            assert swmr_slicer.fill_runs(handle, "/grow", axis=0, index=(0,)) is None
    finally:
        swmr_slicer.close()


def test_unwritten_rows_without_a_usable_fill_value_give_none(
    tmp_path: Path, slicer: Slicer
) -> None:
    path = tmp_path / "fills.h5"
    record = np.dtype([("x", "<f8"), ("note", h5py.string_dtype())])
    with h5py.File(path, "w") as f:
        never = f.create_dataset(
            "never", shape=(64, 16), chunks=(8, 8), dtype="<f8", fillvalue=2.0, fill_time="never"
        )
        never[:, 0:8] = 1.0  # chunk column 0 fully written, chunk column 1 not at all
        f.create_dataset("never_unalloc", shape=(100,), dtype="<f8", fill_time="never")
        f.create_dataset("never_alloc", data=np.arange(5.0), fill_time="never")
        text = f.create_dataset("text", shape=(32,), chunks=(4,), dtype=h5py.string_dtype())
        text[0:4] = ["a", "b", "c", "d"]
        f.create_dataset("text_unalloc", shape=(6,), dtype=h5py.string_dtype())
        table = f.create_dataset("table", shape=(32,), chunks=(4,), dtype=record)
        table[4:8] = np.array([(1.5, "x")] * 4, dtype=record)
        sparse = f.create_dataset("sparse", shape=(40,), chunks=(10,), dtype="<i4", fillvalue=-7)
        sparse[10:20] = 5
        f.create_dataset("unalloc", shape=(30,), dtype="<i4", fillvalue=-8)
    with open_file(path, slicer.budget) as handle, guard_unchanged():
        # Fill time "never": unwritten chunks read as nothing defined, HDF5 must answer.
        assert slicer.fill_runs(handle, "/never", axis=0, index=(0, 12)) is None
        written_column = slicer.fill_runs(handle, "/never", axis=0, index=(0, 3))
        assert written_column is not None  # its chunks are all written
        assert written_column.written.tolist() == [[0, 64]]
        assert written_column.listed
        assert written_column.fill is None
        assert slicer.fill_runs(handle, "/never_unalloc", axis=0, index=(0,)) is None
        allocated = slicer.fill_runs(handle, "/never_alloc", axis=0, index=(0,))
        assert allocated is not None
        assert allocated.written.tolist() == [[0, 5]]
        assert allocated.fill is None
        # Variable-length strings have no NumPy fill scalar (reads let HDF5 fill them).
        assert slicer.fill_runs(handle, "/text", axis=0, index=(0,)) is None
        assert slicer.fill_runs(handle, "/text_unalloc", axis=0, index=(0,)) is None
        # A compound holding one keeps its fill record: its numeric fields are served as fill.
        table = slicer.fill_runs(handle, "/table", axis=0, index=(0,))
        assert table is not None
        assert table.written.tolist() == [[4, 8]]
        assert isinstance(table.fill, np.void)
        assert table.fill["x"] == 0.0
    # An undefined fill value (H5Pset_fill_value with NULL; h5py cannot write one): adopt a
    # snapshot that says so, as the Inspector would hand it over.
    undefined = Slicer(slicer.budget)
    try:
        with open_file(path, slicer.budget) as handle:
            infos = {name: undefined.info(handle, name) for name in ("/sparse", "/unalloc")}
            undefined.invalidate(handle)
            for name, info in infos.items():
                assert info.fill is not None
                changed = replace(info, fill=replace(info.fill, status="undefined", value=None))
                undefined.adopt_info(handle, name, changed)
            assert undefined.fill_runs(handle, "/sparse", axis=0, index=(0,)) is None
            assert undefined.fill_runs(handle, "/unalloc", axis=0, index=(0,)) is None
            defined = slicer.fill_runs(handle, "/sparse", axis=0, index=(0,))
            assert defined is not None
            assert defined.written.tolist() == [[10, 20]]
            assert defined.fill == -7
    finally:
        undefined.close()


# ------------------------------------------------------------------ fill scalars by type
FILL_CASES: list[tuple[str, Any, Any]] = [
    ("<f8", 1.5, np.float64(1.5)),
    (">f8", -2.5, np.float64(-2.5)),  # big-endian in the file, native in reads
    ("<f4", 0.25, np.float32(0.25)),
    ("<f2", 0.5, np.float16(0.5)),
    ("<i1", -128, np.int8(-128)),
    (">i8", 2**62 + 3, np.int64(2**62 + 3)),
    ("<u8", 2**64 - 1, np.uint64(2**64 - 1)),
    ("|b1", True, np.True_),
    ("<c16", 1 + 2j, np.complex128(1 + 2j)),
    ("|S8", b"abc", np.bytes_(b"abc")),
]


@pytest.mark.parametrize(("dtype", "value", "expected"), FILL_CASES)
def test_fill_is_a_numpy_scalar_of_the_native_read_dtype(
    tmp_path: Path, slicer: Slicer, dtype: str, value: Any, expected: Any
) -> None:
    path = tmp_path / "fill.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("d", shape=(64,), chunks=(16,), dtype=dtype, fillvalue=value)
        d[16:32] = np.zeros(16, dtype=dtype)
        f.create_dataset("c", shape=(10,), dtype=dtype, fillvalue=value)  # unallocated
    with open_file(path, slicer.budget) as handle:
        chunked = slicer.fill_runs(handle, "/d", axis=0, index=(0,))
        contiguous = slicer.fill_runs(handle, "/c", axis=0, index=(0,))
        with slicer.read(handle, ReadRequest("/d", slice(0, 4))) as read:
            read_dtype = read.array.dtype
    assert chunked is not None
    assert contiguous is not None
    assert chunked.written.tolist() == [[16, 32]]
    assert contiguous.constant
    for runs in (chunked, contiguous):
        assert type(runs.fill) is type(expected)
        assert isinstance(runs.fill, np.generic)
        if read_dtype.kind == "S":  # NumPy's bytes scalars drop trailing NULs: b"abc" is S3
            assert runs.fill.dtype.kind == "S"
            assert np.array(runs.fill, dtype=read_dtype).tobytes() == b"abc".ljust(8, b"\0")
        else:
            assert runs.fill.dtype == read_dtype
            assert runs.fill.dtype.isnative
        assert runs.fill == expected


def test_fill_of_enum_and_time_types(zoo: Path, tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "kinds.h5"
    colours = h5py.enum_dtype({"red": 0, "green": 1, "blue": 2}, basetype="i1")
    with h5py.File(path, "w") as f:
        f.create_dataset("enum", shape=(8,), chunks=(4,), dtype=colours, fillvalue=2)
    with open_file(path, slicer.budget) as handle:
        enum = slicer.fill_runs(handle, "/enum", axis=0, index=(0,))
    assert enum is not None
    assert enum.constant
    assert enum.fill == np.int8(2)
    assert isinstance(enum.fill, np.int8)
    with open_file(zoo, slicer.budget) as handle:
        dt = slicer.fill_runs(handle, "/dtypes/datetime64_opaque", axis=0, index=(0,))
        td = slicer.fill_runs(handle, "/dtypes/timedelta64_opaque", axis=0, index=(0,))
        u64 = slicer.fill_runs(handle, "/dtypes/uint64", axis=0, index=(0,))
        bitfield = slicer.fill_runs(handle, "/dtypes/be_bitfield16", axis=0, index=(0,))
    assert dt is not None
    assert isinstance(dt.fill, np.datetime64)
    assert td is not None
    assert isinstance(td.fill, np.timedelta64)
    assert u64 is not None
    assert u64.fill == np.uint64(0)
    assert bitfield is not None
    assert isinstance(bitfield.fill, np.uint16)
    assert bitfield.fill.dtype.isnative


@pytest.mark.parametrize("when", ["0001-01-01T00:00:00", "9999-12-31T23:59:59"])
def test_time_fill_values_from_year_1_to_9999_are_exact(
    tmp_path: Path, slicer: Slicer, when: str
) -> None:
    # NumPy datetimes are stored as opaque (h5py's opaque_dtype); in seconds, never through
    # nanoseconds (a 9999-12-31 M8[s] value wraps in int64 ns, rule 28).
    stamp = np.datetime64(when, "s")
    opaque = h5py.opaque_dtype(np.dtype("M8[s]"))
    path = tmp_path / "times.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "t", shape=(8,), chunks=(4,), dtype=opaque, fillvalue=np.array(stamp, dtype=opaque)
        )
        d[4:8] = np.array([stamp] * 4, dtype=opaque)
    with open_file(path, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/t", axis=0, index=(0,))
        assert runs is not None
        with guard_unchanged(), slicer.read(handle, ReadRequest("/t", slice(0, 4))) as unwritten:
            assert unwritten.fill_blocks == unwritten.plan_blocks == 1
            values = unwritten.array
    assert runs.written.tolist() == [[4, 8]]
    assert isinstance(runs.fill, np.datetime64)
    assert runs.fill.dtype == np.dtype("M8[s]")
    assert runs.fill.astype(np.int64) == stamp.astype(np.int64)
    assert values.dtype == runs.fill.dtype
    assert values.astype(np.int64).tolist() == [int(stamp.astype(np.int64))] * 4


# ------------------------------------------------------------- no value read, one listing
def test_no_value_is_read_and_no_read_memory_is_reserved(
    huge_contig: Path, huge_sparse: Path, big_table: Path, zoo: Path
) -> None:
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    cases = [
        (huge_contig, "/contig_200g", 0, (0,)),
        (huge_contig, "/contig_2d_400g", 1, (5, 0)),
        (huge_sparse, "/series_1e9", 0, (0,)),
        (huge_sparse, "/sparse", 0, (0, 131_371)),
        (huge_sparse, "/grid_1e10x1e6", 0, (0, 999_999)),
        (huge_sparse, "/bigchunk_2g", 0, (0, 0)),
        (big_table, "/table", 0, (0,)),
        (zoo, "/netcdf/temperature", 2, (5, 5, 0)),
        (zoo, "/vds/good", 0, (0, 0)),
    ]
    try:
        guard.reset_read_counts()
        for path, name, axis, index in cases:
            with open_file(path, budget) as handle:
                for _ in range(2):
                    slicer.fill_runs(handle, name, axis=axis, index=index)
        assert guard.read_counts() == {}
        assert budget.peak(READ_SCRATCH) == 0
        assert len(slicer.cache) == 0
    finally:
        slicer.close()


def test_the_chunk_listing_is_walked_once_per_generation_and_shared_with_reads(
    huge_sparse: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = spy_listings(monkeypatch)
    slicer = Slicer(budget)
    try:
        with open_file(huge_sparse, budget) as handle:
            first = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
            second = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
            assert counts["/series_1e9"] == {"get_num_chunks": 1, "chunk_iter": 1}
            assert first is not None
            assert second is not None
            assert first.written.tolist() == second.written.tolist()
            for column in (0, 65_686, 131_371, 70_000):  # one dataset, one listing
                slicer.fill_runs(handle, "/sparse", axis=0, index=(0, column))
            assert counts["/sparse"] == {"chunk_iter": 1}
            # A read of unwritten rows uses the same listing (no second walk) and no data call.
            before = guarded_calls()
            with slicer.read(handle, ReadRequest("/series_1e9", slice(4 << 19, 5 << 19))) as r:
                assert r.fill_blocks == r.plan_blocks >= 1
                assert bool(np.isnan(r.array).all())
            assert guarded_calls() == before
            assert counts["/series_1e9"] == {"get_num_chunks": 1, "chunk_iter": 1}
            # A refresh starts a new generation: listed once more, then kept again.
            handle.refresh()
            slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
            slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
            assert counts["/series_1e9"] == {"get_num_chunks": 2, "chunk_iter": 2}
    finally:
        slicer.close()
    # The other way round: a read lists the chunks, fill_runs reuses them.
    counts.clear()
    slicer = Slicer(budget)
    try:
        with open_file(huge_sparse, budget) as handle:
            request = ReadRequest("/grid_1e10x1e6", (slice(2048, 2050), slice(2048, 2051)))
            with slicer.read(handle, request) as result:
                assert result.fill_blocks == result.plan_blocks == 1
            assert counts["/grid_1e10x1e6"] == {"chunk_iter": 1}
            runs = slicer.fill_runs(handle, "/grid_1e10x1e6", axis=0, index=(0, 0))
            assert runs is not None
            assert runs.listed
            assert counts["/grid_1e10x1e6"] == {"chunk_iter": 1}
    finally:
        slicer.close()


def test_unwritten_rows_read_as_fill_without_a_data_call(
    huge_sparse: Path, huge_contig: Path, slicer: Slicer
) -> None:
    budget = slicer.budget
    with open_file(huge_sparse, budget) as handle:
        series = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
        column = slicer.fill_runs(handle, "/grid_1e10x1e6", axis=0, index=(0, 999_999))
        assert series is not None
        assert column is not None
        for runs, path, extra in (
            (series, "/series_1e9", ()),
            (column, "/grid_1e10x1e6", (999_999,)),
        ):
            gap = int(runs.written[0, 1])  # the first unwritten row
            assert runs.written_rows(gap, gap + 100) == 0
            before = guarded_calls()
            selection = (slice(gap, gap + 100), *extra)
            with slicer.read(handle, ReadRequest(path, selection)) as result:
                assert result.fill_blocks == result.plan_blocks >= 1
                values = result.array
            assert guarded_calls() == before
            if math.isnan(float(runs.fill)):  # type: ignore[arg-type]
                assert bool(np.isnan(values).all())
            else:
                assert bool((values == runs.fill).all())
            # The rows of a written run are read from the file.
            r0 = int(runs.written[0, 0])
            selection = (slice(r0, r0 + 100), *extra)
            with slicer.read(handle, ReadRequest(path, selection)) as result:
                assert result.fill_blocks == 0
    with open_file(huge_contig, budget) as handle:
        contig = slicer.fill_runs(handle, "/contig_200g", axis=0, index=(0,))
        assert contig is not None
        n = contig.n
        before = guarded_calls()
        with slicer.read(handle, ReadRequest("/contig_200g", slice(n - 50, n))) as result:
            assert result.fill_blocks == result.plan_blocks == 1
            assert bool((result.array == contig.fill).all())
        assert guarded_calls() == before


def test_too_many_or_failed_listings_keep_the_chunk_geometry(
    huge_sparse: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    # More written chunks than MAX_INDEXED_CHUNKS (65,536; lowered here to 8 of /series_1e9's
    # 16): no listing, every chunk treated as written.
    with monkeypatch.context() as patch:
        patch.setattr(slicer_module, "MAX_INDEXED_CHUNKS", 8)
        slicer = Slicer(budget)
        try:
            with open_file(huge_sparse, budget) as handle:
                runs = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
        finally:
            slicer.close()
    assert runs is not None
    check_record(runs)
    assert runs.written.tolist() == [[0, 10**9]]
    assert not runs.listed
    assert (runs.chunk_rows, runs.chunk_bytes) == (1 << 19, 4 * MiB)
    assert runs.written_chunks(0, 10**9) == 1908
    # A listing that fails is not a failure of fill_runs.
    counts = spy_listings(monkeypatch, fail=True)
    slicer = Slicer(budget)
    try:
        with open_file(huge_sparse, budget) as handle:
            failed = slicer.fill_runs(handle, "/sparse", axis=0, index=(0, 0))
            assert failed is not None
            assert failed.written.tolist() == [[0, 1_049_076]]
            assert not failed.listed
            assert counts["/sparse"] == {"chunk_iter": 1}
            # The pooled dataset cannot even be opened: not listed, and not kept as listed.
            with monkeypatch.context() as patch:

                def broken(self: LocalH5File, path: str, *, cache_allowance: int = 0) -> Any:
                    raise RuntimeError("cannot open (test)")

                patch.setattr(LocalH5File, "dataset_for_read", broken)
                unopened = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
            assert unopened is not None
            assert not unopened.listed
            assert "/series_1e9" not in counts
            slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
            assert counts["/series_1e9"] == {"get_num_chunks": 1}  # failing proxy: 1st call
    finally:
        slicer.close()


# ------------------------------------------------------------------- positions and errors
def test_axis_and_index_forms(huge_sparse: Path, slicer: Slicer) -> None:
    with open_file(huge_sparse, slicer.budget) as handle:

        def written(axis: int, index: tuple[object, ...]) -> list[list[int]]:
            fill_runs: Callable[..., FillRuns | None] = slicer.fill_runs  # NumPy ints too
            runs = fill_runs(handle, "/sparse", axis=axis, index=index)
            assert runs is not None
            return list(runs.written.tolist())

        full = written(0, (0, 131_371))
        assert written(0, (12_345, 131_371)) == full  # the axis entry is ignored
        assert written(0, (131_371,)) == full  # one entry per other dimension
        assert written(0, (0, -1)) == full  # negative entries count from the end
        assert written(-2, (0, 131_371)) == full  # so do negative axes
        assert written(0, (np.int64(0), np.int32(131_371))) == full
        assert written(1, (1_049_075, 0)) == written(-1, (-1,))
        assert written(1, (1_049_075, 0)) != written(1, (1_048_575, 0))
        with pytest.raises(SelectionError, match="axis 2 does not exist"):
            slicer.fill_runs(handle, "/sparse", axis=2, index=(0, 0))
        with pytest.raises(SelectionError, match="axis -3 does not exist"):
            slicer.fill_runs(handle, "/sparse", axis=-3, index=(0, 0))
        with pytest.raises(SelectionError, match="one int per dimension"):
            slicer.fill_runs(handle, "/sparse", axis=0, index=(0, 0, 0))
        with pytest.raises(SelectionError, match="one int per dimension"):
            slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0, 0))
        with pytest.raises(SelectionError, match="out of range for axis 1 with size 131372"):
            slicer.fill_runs(handle, "/sparse", axis=0, index=(0, 131_372))
        with pytest.raises(SelectionError, match="out of range for axis 1"):
            slicer.fill_runs(handle, "/sparse", axis=0, index=(0, -131_373))
        with pytest.raises(SelectionError, match="must be an int"):
            slicer.fill_runs(handle, "/sparse", axis=True, index=(0, 0))
        with pytest.raises(SelectionError, match="must be ints"):
            slicer.fill_runs(handle, "/sparse", axis=0, index=(0, 1.0))  # type: ignore[arg-type]
        with pytest.raises(SelectionError, match="must be ints"):
            slicer.fill_runs(handle, "/sparse", axis=0, index=(0, False))
        with pytest.raises(SelectionError, match="tuple of ints"):
            slicer.fill_runs(handle, "/sparse", axis=0, index=5)  # type: ignore[arg-type]


def test_what_is_not_a_series_is_refused(zoo: Path, tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "shapes.h5"
    with h5py.File(path, "w") as f:
        f.create_group("group")
        f["broken"] = h5py.SoftLink("/nowhere")
        f.create_dataset("scalar", data=np.float64(2.5))
        f.create_dataset("null", data=h5py.Empty("<f4"))
        f.create_dataset("zero", shape=(0,), dtype="<f8")
        f.create_dataset("zero_chunked", shape=(0, 4), maxshape=(None, 4), dtype="<i4")
        f.create_dataset("zero_cols", shape=(3, 0), dtype="<i4")
        f["alias"] = h5py.SoftLink("/zero_chunked")
    with open_file(path, slicer.budget) as handle:
        with pytest.raises(NotADatasetError):
            slicer.fill_runs(handle, "/group", axis=0, index=(0,))
        with pytest.raises(BrokenLinkError):
            slicer.fill_runs(handle, "/broken", axis=0, index=(0,))
        with pytest.raises(SelectionError, match="holds a single value"):
            slicer.fill_runs(handle, "/scalar", axis=0, index=())
        with pytest.raises(SelectionError, match="null"):
            slicer.fill_runs(handle, "/null", axis=0, index=())
        with pytest.raises(SelectionError, match="out of range for axis 1 with size 0"):
            slicer.fill_runs(handle, "/zero_cols", axis=0, index=(0, 0))
        zero = slicer.fill_runs(handle, "/zero", axis=0, index=(0,))
        zero_chunked = slicer.fill_runs(handle, "/zero_chunked", axis=0, index=(0, 3))
        through_link = slicer.fill_runs(handle, "/alias", axis=0, index=(0, 3))
    for runs, layout in (
        (zero, "contiguous"),
        (zero_chunked, "chunked"),
        (through_link, "chunked"),
    ):
        assert runs is not None
        check_record(runs)
        assert runs.n == 0
        assert runs.constant
        assert runs.layout == layout
        assert runs.written_rows(0, 10) == 0
        assert runs.written_chunks(0, 10) == 0
    with open_file(zoo, slicer.budget) as handle:
        with pytest.raises(SelectionError, match="null"):
            slicer.fill_runs(handle, "/shapes/null_f4", axis=0, index=())
        with pytest.raises(SelectionError, match="single value"):
            slicer.fill_runs(handle, "/shapes/scalar_f8", axis=0, index=())


def test_changed_deleted_and_closed_files(tmp_path: Path, budget: MemoryBudget) -> None:
    path = tmp_path / "changing.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("d", shape=(64,), chunks=(8,), dtype="<f8", fillvalue=1.0)
        d[0:8] = 2.0
    slicer = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            runs = slicer.fill_runs(handle, "/d", axis=0, index=(0,))
            assert runs is not None
            assert runs.written.tolist() == [[0, 8]]
            stat = os.stat(path)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
            with pytest.raises(FileChangedError):
                slicer.fill_runs(handle, "/d", axis=0, index=(0,))
        with open_file(path, budget) as handle:
            assert slicer.fill_runs(handle, "/d", axis=0, index=(0,)) is not None
            os.remove(path)
            with pytest.raises(FileGoneError):
                slicer.fill_runs(handle, "/d", axis=0, index=(0,))
    finally:
        slicer.close()
    with h5py.File(path, "w") as f:
        f.create_dataset("d", shape=(64,), chunks=(8,), dtype="<f8")
    handle = open_file(path, budget)
    handle.close()
    with pytest.raises(TinyH5Error):
        slicer.fill_runs(handle, "/d", axis=0, index=(0,))  # a closed Slicer
    other = Slicer(budget)
    try:
        with pytest.raises(TinyH5Error):
            other.fill_runs(handle, "/d", axis=0, index=(0,))  # a closed handle
    finally:
        other.close()


# --------------------------------------------------------------------- 64-bit row counts
def test_rows_up_to_int64_max_stay_exact(tmp_path: Path, slicer: Slicer) -> None:
    n = INT64_MAX
    c = 1 << 20
    path = tmp_path / "huge_rows.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("d", shape=(n,), chunks=(c,), dtype="u1", fillvalue=5)
        d[0] = 1
        d[n - 3 : n] = [1, 2, 3]
        f.create_dataset("contig", shape=(n,), dtype="u1", fillvalue=7)
    with open_file(path, slicer.budget) as handle:
        runs = slicer.fill_runs(handle, "/d", axis=0, index=(0,))
        contig = slicer.fill_runs(handle, "/contig", axis=0, index=(0,))
    assert runs is not None
    check_record(runs)
    last = (n // c) * c  # the start of the last, partial chunk
    assert runs.written.tolist() == [[0, c], [last, n]]
    assert runs.n == n
    assert runs.written_rows(0, n) == c + (n - last)
    assert runs.written_rows(-(2**70), 2**70) == c + (n - last)
    assert runs.written_rows(2**62, n) == n - last
    assert runs.written_chunks(0, n) == 2
    assert runs.written_chunks(n - 1, n) == 1
    assert runs.written_chunks(c, last) == 0
    assert runs.fill == np.uint8(5)
    assert contig is not None
    assert contig.constant
    assert contig.n == n
    assert contig.fill == np.uint8(7)
    # HDF5 itself refuses more rows than this ("unable to get the next power of 2"); a snapshot
    # that claims more (sizes go to 2**64 - 2) is refused, not wrapped.
    claims = Slicer(slicer.budget)
    try:
        with open_file(path, slicer.budget) as handle:
            info = claims.info(handle, "/contig")
            claims.invalidate(handle)
            claims.adopt_info(handle, "/contig", replace(info, shape=(2**64 - 2,)))
            with pytest.raises(SelectionError, match="more than 9,223,372,036,854,775,807"):
                claims.fill_runs(handle, "/contig", axis=0, index=(0,))
    finally:
        claims.close()


# ------------------------------------------------------------------------ the record itself
def _record(
    n: object = 100,
    written: object = ((10, 20), (40, 60)),
    *,
    layout: object = "chunked",
    chunk_rows: object = 10,
    chunk_bytes: object = 80,
    row_bytes: object = 8,
    listed: object = True,
    fill: object = None,
) -> FillRuns:
    """A record built from any values (the constructor checks them)."""
    make: Callable[..., FillRuns] = FillRuns
    return make(n, written, fill, layout, chunk_rows, chunk_bytes, row_bytes, listed)


def test_storage_layout_names_the_three_layouts() -> None:
    value: object = getattr(StorageLayout, "__value__", None)
    assert typing.get_args(value) == ("chunked", "contiguous", "compact")


def test_record_coerces_and_checks_its_fields() -> None:
    runs = _record()
    assert runs.written.dtype == np.int64
    assert runs.written.tolist() == [[10, 20], [40, 60]]
    assert runs.written.flags.c_contiguous
    assert _record(written=np.array([[10, 20]], dtype=np.uint64)).written.dtype == np.int64
    assert _record(written=[]).written.shape == (0, 2)
    assert _record(written=np.zeros((0, 2), dtype=np.float64)).constant
    strided = np.array([[0, 5, 9, 9], [20, 30, 9, 9]], dtype=np.int64)[:, :2]
    assert _record(written=strided).written.flags.c_contiguous
    assert _record(listed=np.bool_(True)).listed is True
    assert _record(n=np.int64(100)).n == 100
    bad: list[tuple[type[Exception], Callable[[], object]]] = [
        (ValueError, lambda: _record(written=((10, 20), (20, 30)))),  # touching: not merged
        (ValueError, lambda: _record(written=((10, 25), (20, 30)))),  # overlapping
        (ValueError, lambda: _record(written=((40, 50), (10, 20)))),  # unsorted
        (ValueError, lambda: _record(written=((10, 10),))),  # empty run
        (ValueError, lambda: _record(written=((-1, 10),))),
        (ValueError, lambda: _record(written=((90, 101),))),  # beyond n
        (ValueError, lambda: _record(written=(10, 20))),  # not (k, 2)
        (ValueError, lambda: _record(written=np.zeros((0, 3), dtype=np.int64))),
        (ValueError, lambda: _record(written=np.array([[0, 2**63]], dtype=np.uint64))),
        (TypeError, lambda: _record(written=((0.0, 10.0),))),
        (TypeError, lambda: _record(written=((True, False),))),
        (ValueError, lambda: _record(n=-1)),
        (ValueError, lambda: _record(n=2**63, written=())),
        (TypeError, lambda: _record(n=True)),
        (TypeError, lambda: _record(n=10.0)),
        (ValueError, lambda: _record(layout="virtual")),
        (ValueError, lambda: _record(chunk_rows=0)),
        (ValueError, lambda: _record(row_bytes=0)),
        (ValueError, lambda: _record(chunk_bytes=-1)),
        (TypeError, lambda: _record(listed=1)),
        (ValueError, lambda: _record(listed=False)),  # unlisted: every chunk is written
        (ValueError, lambda: _record(layout="contiguous", chunk_rows=0, chunk_bytes=0)),
        (ValueError, lambda: _record(layout="contiguous", chunk_rows=10, listed=False)),
        (ValueError, lambda: _record(layout="compact", chunk_rows=0, listed=True)),
    ]
    for kind, make in bad:
        with pytest.raises(kind):
            make()
    assert _record(written=((0, 100),), listed=False).written.tolist() == [[0, 100]]
    assert _record(n=0, written=(), listed=False).constant
    contiguous = _record(written=(), layout="contiguous", chunk_rows=0, chunk_bytes=0, listed=False)
    assert contiguous.constant


def test_record_queries_match_brute_force() -> None:
    rng = np.random.default_rng(4)
    for _ in range(property_trials()):
        n = int(rng.integers(1, 400))
        chunk_rows = int(rng.integers(1, 40))
        grid = ceil_div(n, chunk_rows)
        ks = sorted({int(k) for k in rng.integers(0, grid, size=int(rng.integers(0, grid + 1)))})
        runs = FillRuns(
            n,
            np.array(merged_runs(ks, chunk_rows, n), dtype=np.int64).reshape(-1, 2),
            np.float64(0.0),
            "chunked",
            chunk_rows,
            chunk_rows * 8,
            8,
            True,
        )
        assert runs.constant == (not ks)
        rows = np.zeros(n, dtype=bool)
        for k in ks:
            rows[k * chunk_rows : (k + 1) * chunk_rows] = True
        for _ in range(8):
            a, b = (int(v) for v in rng.integers(-10, n + 10, size=2))
            lo, hi = min(a, b), max(a, b)
            assert runs.written_rows(lo, hi) == int(rows[max(lo, 0) : max(hi, 0)].sum())
            assert runs.written_chunks(lo, hi) == brute_chunks(ks, chunk_rows, n, lo, hi)
            assert runs.written_rows(hi, lo) == 0


def test_record_pickles_with_plain_values(huge_sparse: Path, big_table: Path) -> None:
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with open_file(huge_sparse, budget) as handle:
            series = slicer.fill_runs(handle, "/series_1e9", axis=0, index=(0,))
        with open_file(big_table, budget) as handle:
            table = slicer.fill_runs(handle, "/table", axis=0, index=(0,))
    finally:
        slicer.close()
    for runs in (series, table):
        assert runs is not None
        assert not runs.written.flags.writeable  # shared records are read-only
        copy = pickle.loads(pickle.dumps(runs))  # noqa: S301 (data made right here)
        assert isinstance(copy, FillRuns)
        check_record(copy)
        assert copy.written.tolist() == runs.written.tolist()
        assert (copy.n, copy.layout, copy.chunk_rows, copy.chunk_bytes, copy.row_bytes) == (
            runs.n,
            runs.layout,
            runs.chunk_rows,
            runs.chunk_bytes,
            runs.row_bytes,
        )
        assert copy.listed == runs.listed
        assert copy.fill is not None
        assert repr(copy.fill) == repr(runs.fill)
        assert copy != runs  # compared by identity (eq=False)


# -------------------------------------------------- property test: random chunked datasets
@dataclass(frozen=True)
class _Case:
    name: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    written: frozenset[tuple[int, ...]]  # chunk coordinates holding data
    fill: float
    never: bool  # fill time "never"
    early: bool  # every chunk allocated at creation

    @property
    def grid(self) -> tuple[int, ...]:
        return tuple(ceil_div(s, c) for s, c in zip(self.shape, self.chunks, strict=True))


def _make_cases(path: Path, trials: int, seed: int) -> list[_Case]:
    rng = np.random.default_rng(seed)
    cases: list[_Case] = []
    with h5py.File(path, "w") as f:
        for t in range(trials):
            ndim = int(rng.integers(1, 4))
            top = {1: 300, 2: 40, 3: 12}[ndim]
            shape = tuple(int(rng.integers(1, top + 1)) for _ in range(ndim))
            chunks = tuple(int(rng.integers(1, s + 1)) for s in shape)
            grid = tuple(ceil_div(s, c) for s, c in zip(shape, chunks, strict=True))
            every = [tuple(int(v) for v in c) for c in np.ndindex(*grid)]
            variant = int(rng.integers(0, 8))
            fill = float("nan") if variant == 1 else float(rng.integers(-50, 50))
            never, early = variant == 2, variant == 3
            if variant == 4:
                chosen = set(every)  # every chunk written
            elif variant == 5:
                chosen = set()  # no chunk written
            else:
                count = int(rng.integers(0, len(every) + 1))
                picks = rng.choice(len(every), size=count, replace=False)
                chosen = {every[int(i)] for i in picks}
            name = f"d{t}"
            if early:
                dcpl = h5p.create(h5p.DATASET_CREATE)
                dcpl.set_chunk(chunks)
                dcpl.set_alloc_time(h5d.ALLOC_TIME_EARLY)
                dcpl.set_fill_time(h5d.FILL_TIME_ALLOC)
                dcpl.set_fill_value(np.array(fill, dtype="<f8"))
                space = h5s.create_simple(shape)
                h5d.create(f.id, name.encode(), h5t.IEEE_F64LE, space, dcpl=dcpl).close()
                chosen = set(every)  # allocated (and filled) at creation
            else:
                d = f.create_dataset(
                    name,
                    shape=shape,
                    chunks=chunks,
                    dtype="<f8",
                    fillvalue=fill,
                    fill_time="never" if never else "ifset",
                    # HDF5 refuses fill time "never" with filters
                    compression="gzip" if not never and rng.random() < 0.4 else None,
                )
                for c in sorted(chosen):
                    d[tuple(ci * ce for ci, ce in zip(c, chunks, strict=True))] = 1.0
            cases.append(_Case(name, shape, chunks, frozenset(chosen), fill, never, early))
    return cases


def test_property_runs_equal_the_written_chunks(tmp_path: Path, budget: MemoryBudget) -> None:
    trials = property_trials()
    path = tmp_path / "random_chunks.h5"
    cases = _make_cases(path, trials, seed=411)
    rng = np.random.default_rng(412)
    outcomes: set[str] = set()
    slicer = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            before = guarded_calls()
            for case in cases:
                total = math.prod(case.grid)
                for _ in range(3):
                    axis = int(rng.integers(0, len(case.shape)))
                    index = tuple(int(rng.integers(0, s)) for s in case.shape)
                    given = index
                    if rng.random() < 0.3:  # negative entries, or only the other dimensions
                        given = tuple(i - s for i, s in zip(index, case.shape, strict=True))
                    if rng.random() < 0.3:
                        given = given[:axis] + given[axis + 1 :]
                    runs = slicer.fill_runs(handle, case.name, axis=axis, index=given)
                    n, chunk_rows = case.shape[axis], case.chunks[axis]
                    ks = series_chunks(case.written, case.chunks, axis, index)
                    complete = len(ks) == case.grid[axis]
                    where = f"{case} axis={axis} index={index}"
                    if len(case.written) == total:  # no listing: every chunk is written
                        assert runs is not None, where
                        assert not runs.listed, where
                        assert runs.written.tolist() == [[0, n]], where
                        ks = list(range(case.grid[axis]))
                        outcomes.add("unlisted")
                    elif case.never and not complete:
                        assert runs is None, where
                        outcomes.add("none")
                        continue
                    else:
                        assert runs is not None, where
                        assert runs.listed, where
                        assert runs.written.tolist() == merged_runs(ks, chunk_rows, n), where
                        outcomes.add("complete" if complete else "constant" if not ks else "runs")
                    check_record(runs)
                    assert (runs.n, runs.chunk_rows, runs.layout) == (n, chunk_rows, "chunked")
                    assert runs.chunk_bytes == math.prod(case.chunks) * 8
                    if case.never:
                        assert runs.fill is None, where
                    elif math.isnan(case.fill):
                        assert math.isnan(float(runs.fill)), where  # type: ignore[arg-type]
                    else:
                        assert runs.fill == case.fill, where
                    for _ in range(4):
                        a, b = (int(v) for v in rng.integers(-3, n + 3, size=2))
                        lo, hi = min(a, b), max(a, b)
                        assert runs.written_rows(lo, hi) == brute_rows(ks, chunk_rows, n, lo, hi), (
                            where
                        )
                        assert runs.written_chunks(lo, hi) == brute_chunks(
                            ks, chunk_rows, n, lo, hi
                        ), where
            assert guarded_calls() == before
    finally:
        slicer.close()
    if trials >= 50:  # every kind of answer was checked
        assert outcomes == {"unlisted", "none", "complete", "constant", "runs"}


# -------------------------------------------------------------------------------- timing
def _median_ms(call: Callable[[], object], repeats: int = 7) -> tuple[float, float]:
    """Median and max wall time of ``call`` (rule 44: collected and frozen first)."""
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            call()
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    return statistics.median(times), max(times)


def _fresh_call(
    budget: MemoryBudget, handle: LocalH5File, name: str, index: tuple[int, ...]
) -> None:
    """``fill_runs`` with a new Slicer: inspection and listing included."""
    slicer = Slicer(budget)
    try:
        slicer.fill_runs(handle, name, axis=0, index=index)
    finally:
        slicer.close()


def _time_fill_runs(
    budget: MemoryBudget, path: Path, name: str, index: tuple[int, ...]
) -> tuple[float, float, float, float]:
    """Median and max ms of a first call (a fresh Slicer) and of a repeated one."""
    with open_file(path, budget) as handle:
        handle.dataset_for_read(name)  # open the pooled dataset (not part of fill_runs)
        first_ms, first_max = _median_ms(
            functools.partial(_fresh_call, budget, handle, name, index)
        )
        slicer = Slicer(budget)
        try:
            again = functools.partial(slicer.fill_runs, handle, name, axis=0, index=index)
            again()
            again_ms, again_max = _median_ms(again)
        finally:
            slicer.close()
    return first_ms, first_max, again_ms, again_max


def test_fill_runs_takes_milliseconds_first_and_microseconds_after(
    huge_contig: Path, huge_sparse: Path, budget: MemoryBudget
) -> None:
    # Flow B plots /contig_200g (2.68e10 rows) from arithmetic in milliseconds (1.1). Measured
    # on the M1 (swap 0.98 GB, load 2.2-2.7; 5 runs of 7 calls): a first call with a fresh
    # Slicer (inspection and, when chunked, the listing walk) 0.14-0.23 ms median, 0.63 ms max;
    # a repeated call 0.012-0.040 ms median, 0.14 ms max. At the listing cap (65,536 written
    # one-row chunks) the first call took 55.1 ms (the M3 walk) and a repeated one 1.33 ms.
    cases = [
        (huge_contig, "/contig_200g", (0,)),
        (huge_sparse, "/grid_1e10x1e6", (0, 999_999)),
        (huge_sparse, "/series_1e9", (0,)),
    ]
    for path, name, index in cases:
        first_ms, first_max, again_ms, again_max = _time_fill_runs(budget, path, name, index)
        assert first_ms <= limit(5, 50), (name, first_ms, first_max)
        assert again_ms <= limit(0.5, 5), (name, again_ms, again_max)

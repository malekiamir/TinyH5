"""Milestone 3 read-path changes of the Slicer, the slab planner and the dataset pool (M3
contract 4.1.3, 8.1.1): object outputs allocated with ``np.zeros``; ``Slicer.info`` that does
not size large chunk indexes; ``_list_written`` without ``H5Dget_num_chunks`` above 25,000 grid
chunks; unallocated contiguous data served as fill; the file-span cap of 2-D contiguous slabs;
``peek_info`` / ``adopt_info`` / ``info_nbytes``; and the raised one-chunk cache of an approved
temporary budget raise.
"""

from __future__ import annotations

import random
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.core.test_filehandle import CRASHED_SWMR_WRITER
from tests.timing import limit
from tinyh5.core import slicer as slicer_module
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, READ_SCRATCH, MemoryBudget
from tinyh5.core.cost import required_raise
from tinyh5.core.errors import ChunkTooLargeError, TinyH5Error
from tinyh5.core.filehandle import (
    DatasetPool,
    LocalH5File,
    one_chunk_rdcc,
    open_file,
    rdcc_footprint,
)
from tinyh5.core.gilpace import YIELD_EVERY
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    ExternalFile,
    Layout,
    NodeInfo,
    NodeKind,
    inspect_node,
)
from tinyh5.core.selection import (
    BLOCK_TARGET_BYTES,
    NormSel,
    normalize_selection,
    plan_slab_blocks,
)
from tinyh5.core.slicer import (
    MAX_INDEXED_CHUNKS,
    SLAB_SPAN_MAX_BYTES,
    ReadRequest,
    Slicer,
)
from tinyh5.core.util import GiB, KiB, MiB, ceil_div, iprod

BIG_CHUNKS = 400_000

# Built in a child process, written in slices of 10,000 chunks: building files like this in the
# test process took it to 1.96 GB (M2 fact C1).
MAKE_CHUNKS = """
import sys
import h5py
import numpy as np

big = int(sys.argv[2])
with h5py.File(sys.argv[1], "w", libver="earliest") as f:  # v1 B-tree chunk indexes
    d = f.create_dataset("big", shape=(big,), chunks=(1,), dtype="u1")
    ones = np.ones(10_000, "u1")
    for i in range(0, big, 10_000):
        d[i : i + 10_000] = ones[: min(10_000, big - i)]
    sparse = f.create_dataset(
        "sparse_gz", shape=(100_000,), chunks=(1,), dtype="<f8", compression="gzip", fillvalue=-1.0
    )
    sparse[:10] = np.arange(10.0)
    sparse[99_990:] = np.arange(10.0)
    f.create_dataset("small_gz", data=np.arange(1000.0), chunks=(10,), compression="gzip")
"""


# ------------------------------------------------------------------------------- helpers
def rdcc_bypass(handle: LocalH5File, path: str) -> bool:
    rdcc = handle.rdcc_for(path)
    assert rdcc is not None
    return rdcc.bypass


def guarded_calls() -> int:
    """Guarded h5py read calls so far (the Slicer's own included): unchanged = no data call."""
    return sum(guard.read_counts().values())


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


@pytest.fixture(scope="module")
def chunks_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("m3chunks") / "many_chunks.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_CHUNKS, str(path), str(BIG_CHUNKS)], check=True, timeout=240
    )
    return path


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def huge_contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


class _CountingId:
    """A DatasetID proxy counting calls of the chunk-index functions (h5py's ``DatasetID``
    methods cannot be patched: "cannot set 'get_num_chunks' attribute of immutable type")."""

    COUNTED = ("get_num_chunks", "chunk_iter", "get_storage_size", "get_chunk_info")

    def __init__(self, dsid: Any) -> None:
        self._dsid = dsid
        self.counts: dict[str, int] = {}
        self.visited = 0  # chunks that chunk_iter called back with

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._dsid, name)
        if name not in self.COUNTED:
            return attr

        def counted(*args: Any, **kwargs: Any) -> Any:
            self.counts[name] = self.counts.get(name, 0) + 1
            if name != "chunk_iter":
                return attr(*args, **kwargs)
            (visit,) = args

            def visiting(stored: Any) -> Any:
                self.visited += 1
                return visit(stored)

            return attr(visiting, **kwargs)

        return counted


def m1_list_written(dsid: Any, info: NodeInfo) -> tuple[tuple[int, ...], list[int]] | None:
    """Milestone 1's listing (count with ``H5Dget_num_chunks`` first), as a reference."""
    assert info.shape is not None
    assert info.chunks is not None
    grid = tuple(ceil_div(s, c) for s, c in zip(info.shape, info.chunks, strict=True))
    total = iprod(grid)
    count = int(dsid.get_num_chunks())
    if count >= total or count > MAX_INDEXED_CHUNKS:
        return None
    offsets: list[tuple[int, ...]] = []

    def visit(stored: Any) -> None:
        if stored.byte_offset is not None and int(stored.size):
            offsets.append(tuple(int(v) for v in stored.chunk_offset))

    dsid.chunk_iter(visit)
    strides = tuple(iprod(grid[d + 1 :]) for d in range(len(grid)))
    linear = sorted(
        sum((o // c) * s for o, c, s in zip(off, info.chunks, strides, strict=True))
        for off in offsets
    )
    return strides, linear


# ------------------------------------------------------------------- object outputs (RD3)
def test_object_outputs_are_allocated_with_zeros(
    fixtures: FixtureStore, tmp_path: Path, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # np.empty sets every object field to None element by element holding the GIL (65,536
    # big_table rows: 28.21 ms against 1.69 ms for np.zeros) [RD3].
    rec = np.dtype([("id", "<i4"), ("note", h5py.string_dtype())])
    with h5py.File(tmp_path / "objects.h5", "w") as f:
        f.create_dataset("scalar_text", data="one value", dtype=h5py.string_dtype())
        table = f.create_dataset("table", shape=(100,), dtype=rec, chunks=(10,))
        table[:20] = np.array([(i, f"n{i}") for i in range(20)], dtype=rec)
    empties: list[tuple[np.dtype[Any], str]] = []
    zeros: list[np.dtype[Any]] = []
    real_empty, real_zeros = np.empty, np.zeros

    def spy_empty(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> Any:
        dt = np.dtype(dtype)
        if dt.hasobject:
            empties.append((dt, sys._getframe(1).f_code.co_filename))
        return real_empty(shape, dtype, *args, **kwargs)

    def spy_zeros(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> Any:
        dt = np.dtype(dtype)
        if dt.hasobject and sys._getframe(1).f_code.co_filename.endswith("slicer.py"):
            zeros.append(dt)
        return real_zeros(shape, dtype, *args, **kwargs)

    monkeypatch.setattr(np, "empty", spy_empty)
    monkeypatch.setattr(np, "zeros", spy_zeros)
    big_table = fixtures.path("big_table", "big_table.h5")
    zoo = fixtures.path("zoo", "zoo.h5")
    budget = slicer.budget
    with open_file(big_table, budget) as h:
        with slicer.read(h, ReadRequest("/table", slice(0, 4096))) as result:
            assert result.array.shape == (4096,)
            assert all(isinstance(note, bytes) for note in result.array["note"][:100])
        # Only the numeric fields of a table whose type holds objects: fill path untouched.
        with slicer.read(h, ReadRequest("/table", slice(0, 10), fields=("id",))) as result:
            assert result.array["id"].tolist() == list(range(10))
    with open_file(zoo, budget) as h:
        for path in ("/dtypes/compound_refs", "/dtypes/compound_nested", "/dtypes/be_vlen_i4"):
            with slicer.read(h, ReadRequest(path, use_cache=False)) as result:
                assert result.array.dtype.hasobject
    with open_file(tmp_path / "objects.h5", budget) as h:
        with slicer.read(h, ReadRequest("/scalar_text")) as result:  # h5py returns a scalar
            assert result.array.shape == ()
            assert result.array[()] == b"one value"
        # Unwritten chunks of a type holding objects, numeric field only: a fill element.
        with slicer.read(h, ReadRequest("/table", fields=("id",))) as result:
            assert result.array["id"].tolist() == list(range(20)) + [0] * 80
            assert result.fill_blocks == 8
    from_slicer = [dt for dt, filename in empties if filename.endswith("slicer.py")]
    assert from_slicer == []
    assert zeros  # the object outputs were allocated (with np.zeros)


# ------------------------------------------------------------- large chunk indexes (RD9)
def test_info_does_not_size_large_chunk_indexes(
    chunks_file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    # H5Dget_storage_size walks the whole chunk index holding the GIL: 37.9 ms at 400,000
    # chunks [RD9]. Slicer.info passes the I/O-thread limit, so the snapshot is pending.
    calls: list[dict[str, Any]] = []
    real_inspect = inspect_node

    def spy(handle: Any, path: str, **kwargs: Any) -> NodeInfo:
        calls.append(kwargs)
        return real_inspect(handle, path, **kwargs)

    monkeypatch.setattr(slicer_module, "inspect_node", spy)
    times: list[float] = []
    for _ in range(5):
        slicer = Slicer(budget)
        with open_file(chunks_file, budget) as handle:
            start = time.perf_counter()
            info = slicer.info(handle, "/big")
            times.append((time.perf_counter() - start) * 1e3)
            assert info.storage_pending
            assert info.storage_bytes == 0
            assert info.chunk_grid == BIG_CHUNKS
            assert slicer.info(handle, "/small_gz").storage_bytes > 0  # small: sized as before
        slicer.close()
    assert calls
    assert all(kw == {"storage_size_max_chunks": STORAGE_SIZE_IO_MAX_CHUNKS} for kw in calls)
    assert statistics.median(times) <= limit(15, 75)


def test_the_chunk_walk_is_a_safe_point_of_the_gil_pacer_every_yield_every_chunks(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each callback of the ``H5Dchunk_iter`` walk takes and gives back the GIL, which keeps the
    UI thread's wait for it from running out, so the walk calls ``yield_point`` (the I/O
    thread's pacer: a pause once it has worked a slice) at its first written chunk and every
    :data:`~tinyh5.core.gilpace.YIELD_EVERY` after it."""
    path = tmp_path / "walk.h5"
    written = 2 * YIELD_EVERY + 5
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("d", shape=(10_000,), dtype="i1", chunks=(1,))
        ds[:written] = 1
    points: list[int] = []

    def yield_point() -> bool:
        points.append(1)
        return False

    monkeypatch.setattr(slicer_module, "yield_point", yield_point)
    with open_file(path, budget) as handle:
        info = slicer.info(handle, "/d")
        listed = slicer_module._list_written(handle.dataset_for_read("/d").id, info)
    assert listed is not None
    assert listed.linear.tolist() == list(range(written))
    assert len(points) == 3  # chunks 0, YIELD_EVERY and 2 * YIELD_EVERY


def test_list_written_skips_the_chunk_count_of_large_grids(
    huge_sparse: Path, chunks_file: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    # Above 25,000 grid chunks H5Dget_num_chunks (a GIL-holding walk of the whole index) is not
    # called; the H5Dchunk_iter walk (a Python callback per chunk) lists the written chunks.
    with open_file(huge_sparse, budget) as handle:
        for path in ("/sparse", "/grid_1e10x1e6"):
            info = slicer.info(handle, path)
            assert info.chunk_grid is not None
            assert info.chunk_grid > STORAGE_SIZE_IO_MAX_CHUNKS
            proxy = _CountingId(handle.dataset_for_read(path).id)
            written = slicer_module._list_written(proxy, info)
            assert proxy.counts == {"chunk_iter": 1}
            reference = m1_list_written(handle.dataset_for_read(path).id, info)
            assert reference is not None
            assert isinstance(written, slicer_module._WrittenChunks)
            assert written.strides == reference[0]
            assert written.linear.tolist() == reference[1]
    with open_file(chunks_file, budget) as handle:
        # Every chunk written: a few lookups tell, the only walk ends at its first chunk, and
        # HDF5 reads them all.
        info = slicer.info(handle, "/big")
        proxy = _CountingId(handle.dataset_for_read("/big").id)
        assert slicer_module._list_written(proxy, info) is None
        assert proxy.counts == {"chunk_iter": 1}
        assert proxy.visited == 1
        # 20 of 100,000 one-element gzip chunks written: listed, the rest read as fill.
        info = slicer.info(handle, "/sparse_gz")
        proxy = _CountingId(handle.dataset_for_read("/sparse_gz").id)
        written = slicer_module._list_written(proxy, info)
        assert proxy.counts == {"chunk_iter": 1}
        assert written is not None
        assert written.linear.tolist() == [*range(10), *range(99_990, 100_000)]
        with slicer.read(handle, ReadRequest("/sparse_gz", slice(99_980, None))) as result:
            assert result.array.tolist() == [-1.0] * 10 + [float(i) for i in range(10)]
            assert result.fill_blocks == 10
        # Small grids keep Milestone 1's count first.
        info = slicer.info(handle, "/small_gz")
        proxy = _CountingId(handle.dataset_for_read("/small_gz").id)
        assert slicer_module._list_written(proxy, info) is None  # all 100 chunks written
        assert proxy.counts == {"get_num_chunks": 1}


def test_a_listing_stops_after_the_most_chunks_worth_listing(
    chunks_file: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not full, so walked; the walk ends at its limit (20 chunks are written).
    with open_file(chunks_file, budget) as handle:
        info = slicer.info(handle, "/sparse_gz")
        for most, listed in ((19, False), (20, True)):
            monkeypatch.setattr(slicer_module, "MAX_INDEXED_CHUNKS", most)
            proxy = _CountingId(handle.dataset_for_read("/sparse_gz").id)
            assert (slicer_module._list_written(proxy, info) is not None) is listed
            assert proxy.counts == {"chunk_iter": 1}
            assert proxy.visited == 20


#: One case per HDF5 chunk index: file format, maximum shape, creation options.
CHUNK_INDEXES: dict[str, tuple[str, tuple[int | None, ...] | None, dict[str, Any]]] = {
    "v1 B-tree": ("earliest", None, {}),
    "v1 B-tree, gzip": ("earliest", None, {"compression": "gzip"}),
    "fixed array": ("latest", None, {}),
    "fixed array, gzip": ("latest", None, {"compression": "gzip"}),
    "extensible array": ("latest", (None, 25), {}),
    "v2 B-tree": ("latest", (None, None), {}),
    "implicit": ("latest", None, {"track_times": False}),
}


@pytest.mark.parametrize("index", CHUNK_INDEXES)
def test_only_a_full_dataset_skips_its_listing(
    index: str, tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    # 50 × 13 chunks of 3 × 2 elements, the edge chunks partly outside the 149 × 25 dataset.
    libver, maxshape, options = CHUNK_INDEXES[index]
    grid, chunks, shape = (50, 13), (3, 2), (149, 25)
    every = {(i, j) for i in range(grid[0]) for j in range(grid[1])}
    cases = {
        "full": every,
        "no_last": every - {(49, 12)},
        "first_half": {c for c in every if c[0] < 25},
        "even_rows": {c for c in every if c[0] % 2 == 0},
        "odd_chunks": {c for c in every if (c[0] * 13 + c[1]) % 2},
        "one_column": {c for c in every if c[1] == 0},
        "empty": set[tuple[int, int]](),
    }
    path = tmp_path / "indexes.h5"
    with h5py.File(path, "w", libver=libver) as f:
        for name, written in cases.items():
            if index == "implicit":  # allocated at once: every chunk has storage
                dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                dcpl.set_chunk(chunks)
                dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
                space = h5py.h5s.create_simple(shape)
                h5py.h5d.create(f.id, name.encode(), h5py.h5t.STD_I32LE, space, dcpl)
                ds = f[name]
            else:
                ds = f.create_dataset(
                    name, shape=shape, maxshape=maxshape, chunks=chunks, dtype="<i4", **options
                )
            for i, j in written:
                ds[3 * i : 3 * i + 3, 2 * j : 2 * j + 2] = 1
    before = guarded_calls()
    with open_file(path, budget) as handle:
        for name, written in cases.items():
            has_storage = every if index == "implicit" else written
            dsid = handle.dataset_for_read(f"/{name}").id
            if has_storage:  # without any storage HDF5 leaves the size it is asked for unset
                asked = {
                    (i, j)
                    for i, j in every
                    if slicer_module._chunk_is_written(dsid, (3 * i, 2 * j))
                }
                assert asked == has_storage, name
            # as for a grid too large to be counted on the I/O thread
            info = replace(slicer.info(handle, f"/{name}"), storage_pending=True)
            proxy = _CountingId(dsid)
            listed = slicer_module._list_written(proxy, info)
            if has_storage == every:
                assert listed is None
                assert proxy.visited == 1, name
            else:
                assert listed is not None
                assert listed.linear.tolist() == sorted(13 * i + j for i, j in written)
                assert proxy.visited == len(written), name
    assert guarded_calls() == before  # no data was read


def test_grid_reads_written_and_unwritten_chunks(
    huge_sparse: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    rows, cols = 10_000_000_000, 1_000_000
    with open_file(huge_sparse, budget) as handle:
        request = ReadRequest("/grid_1e10x1e6", (slice(rows - 3, rows), slice(cols - 2, cols)))
        with slicer.read(handle, request) as result:
            expected = [
                [r * 10**6 + c for c in range(cols - 2, cols)] for r in range(rows - 3, rows)
            ]
            assert result.array.tolist() == expected
        before = guarded_calls()
        unwritten = ReadRequest("/grid_1e10x1e6", (slice(2048, 2050), slice(2048, 2051)))
        with slicer.read(handle, unwritten) as result:  # chunk (2, 2) was never written
            assert result.array.tolist() == [[-1] * 3] * 2
            assert result.fill_blocks == result.plan_blocks == 1
        assert guarded_calls() == before


# ------------------------------------------------------- unallocated contiguous data (RD10)
def test_unallocated_contiguous_data_is_served_as_fill(huge_contig: Path) -> None:
    # 500 random jumps over /contig_200g kept a 2 MiB fill slab per jump: maxrss 946 MB [RD10].
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    n = 26_843_545_600
    reads: list[tuple[str, tuple[int | slice, ...]]] = [
        ("/contig_200g", (slice(n - 1000, n),)),
        ("/contig_200g", (slice(12_345_678_901, 12_345_679_001),)),
        ("/contig_200g", (n // 2,)),
        ("/contig_2d_400g", (slice(999_960, 1_000_000), slice(49_985, 50_000))),
        ("/contig_2d_400g", (slice(0, 40), slice(0, 15))),
        ("/contig_2d_400g", (slice(500_000, 500_040), 7)),
    ]
    with open_file(huge_contig, budget) as handle:
        before = guarded_calls()
        for path, selection in reads:
            for use_cache in (True, False):
                request = ReadRequest(path, selection, use_cache=use_cache)
                with slicer.read(handle, request) as result:
                    assert result.fill_blocks == result.plan_blocks >= 1
                    assert np.all(result.array == -2.0)
        streamed = list(slicer.iter_blocks(handle, ReadRequest("/contig_200g", slice(0, 10))))
        assert [view.tolist() for _, view in streamed] == [[-2.0] * 10]
        assert guarded_calls() == before  # no data call at all
        assert len(slicer.cache) == 0
    slicer.close()


def test_fill_rule_needs_an_unallocated_plain_contiguous_dataset(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = np.arange(100.0)
    raw.tofile(tmp_path / "ext.raw")
    with h5py.File(tmp_path / "rules.h5", "w") as f:
        f.create_dataset("ext", shape=(100,), dtype="<f8", external=[("ext.raw", 0, 800)])
        f.create_dataset("never", shape=(1000, 20), dtype="<f8", fillvalue=3.0, fill_time="never")
        f.create_dataset("unalloc", shape=(1000, 20), dtype="<f8", fillvalue=3.0)
        f.create_dataset("written", data=np.full((1000, 20), 4.0), fillvalue=3.0)
    with open_file(tmp_path / "rules.h5", budget) as handle:
        with slicer.read(handle, ReadRequest("/ext", slice(90, 100))) as result:
            assert result.array.tolist() == raw[90:].tolist()
            assert result.fill_blocks == 0
        with slicer.read(handle, ReadRequest("/never", (slice(0, 5), 1))) as result:
            assert result.fill_blocks == 0  # HDF5 writes nothing: the Slicer may not either
        with slicer.read(handle, ReadRequest("/written", (slice(0, 5), 1))) as result:
            assert result.array.tolist() == [4.0] * 5
            assert result.fill_blocks == 0
        with slicer.read(handle, ReadRequest("/unalloc", (slice(0, 5), 1))) as result:
            assert result.array.tolist() == [3.0] * 5
            assert result.fill_blocks == 1
    # An SWMR writer may allocate the dataset at any time: HDF5 decides.
    monkeypatch.setattr(LocalH5File, "is_swmr", property(lambda _self: True))
    swmr_slicer = Slicer(budget)
    request = ReadRequest("/unalloc", (slice(0, 5), 1))
    with (
        open_file(tmp_path / "rules.h5", budget) as handle,
        swmr_slicer.read(handle, request) as result,
    ):
        assert result.array.tolist() == [3.0] * 5
        assert result.fill_blocks == 0
    swmr_slicer.close()


def test_fill_rule_skips_a_real_swmr_file(tmp_path: Path, budget: MemoryBudget) -> None:
    # An SWMR writer may allocate a dataset at any time, so HDF5 answers the read (8.1.1).
    path = tmp_path / "swmr.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_dataset("unalloc", shape=(1000, 20), dtype="<f8", fillvalue=3.0)
    subprocess.run([sys.executable, "-c", CRASHED_SWMR_WRITER, str(path)], check=True, timeout=60)
    slicer = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            assert handle.is_swmr
            info = slicer.info(handle, "/unalloc")
            assert info.layout is Layout.CONTIGUOUS
            assert info.storage_bytes == 0
            with slicer.read(handle, ReadRequest("/unalloc", (slice(0, 5), 1))) as result:
                assert result.array.tolist() == [3.0] * 5
                assert result.fill_blocks == 0
    finally:
        slicer.close()


def test_unallocated_rule_on_snapshots() -> None:
    info = NodeInfo("/d", "d", NodeKind.DATASET, layout=Layout.CONTIGUOUS, storage_bytes=0)
    rule = slicer_module._unallocated_contiguous
    assert rule(info, swmr=False)
    assert not rule(info, swmr=True)
    assert not rule(replace(info, storage_bytes=8), swmr=False)
    assert not rule(replace(info, storage_pending=True), swmr=False)
    external = (ExternalFile("x.raw", 0, 800, True),)
    assert not rule(replace(info, external_files=external), swmr=False)
    for layout in (Layout.CHUNKED, Layout.COMPACT, Layout.VIRTUAL):
        assert not rule(replace(info, layout=layout), swmr=False)


# ----------------------------------------------------------------- slab span cap (RD11, V4)
def _sparse_early(path: Path, name: str, shape: tuple[int, ...]) -> None:
    """A contiguous float64 dataset allocated at creation without writing it (a sparse file)."""
    with h5py.File(path, "a") as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        space = h5py.h5s.create_simple(shape)
        h5py.h5d.create(f.id, name.encode(), h5py.h5t.IEEE_F64LE, space, dcpl=dcpl).close()


def test_contiguous_slabs_are_capped_by_file_span(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    path = tmp_path / "slabs.h5"
    _sparse_early(path, "wide", (2048, 32768))  # RD11: 512 MiB, 256 KiB per row
    _sparse_early(path, "stack", (4, 1024, 4096))  # a slider stack, 128 MiB
    rng = np.random.default_rng(7)
    wide = rng.standard_normal((64, 64))
    stack = rng.standard_normal((256, 128))
    with h5py.File(path, "a") as f:
        f["wide"][0:64, 0:64] = wide
        f["stack"][1, 256:512, 0:128] = stack
    with open_file(path, budget) as handle:
        window = ReadRequest("/wide", (slice(0, 40), slice(0, 15)))
        plan = slicer.plan(handle, window)
        assert plan.blocks is not None
        assert plan.blocks.rows_per_block == 32
        assert plan.blocks.n_blocks == 2
        with slicer.read(handle, window) as result:
            np.testing.assert_array_equal(result.array, wide[0:40, 0:15])
            assert result.plan_blocks == 2
        tile = ReadRequest("/stack", (1, slice(256, 512), slice(64, 128)), block_axis=1)
        plan = slicer.plan(handle, tile)
        assert plan.blocks is not None
        assert plan.blocks.rows_per_block == 256
        assert plan.blocks.n_blocks == 1
        with slicer.read(handle, tile) as result:
            np.testing.assert_array_equal(result.array, stack[:, 64:128])
        with guard.allow_direct_reads(), h5py.File(path, "r") as f:
            np.testing.assert_array_equal(result.array, f["stack"][1, 256:512, 64:128])


def test_span_cap_examples_without_a_file() -> None:
    def norm(sel: Any, shape: tuple[int, ...]) -> NormSel:
        return normalize_selection(sel, shape)

    cap = SLAB_SPAN_MAX_BYTES
    tall = norm((5, slice(0, 256), slice(0, 64)), (128, 1024, 8192))
    assert plan_slab_blocks(tall, 8, axis=1, max_span_bytes=cap).rows_per_block == 128
    deep = norm((3, 7, slice(0, 256), slice(0, 64)), (64, 32, 1024, 1024))
    assert plan_slab_blocks(deep, 8, axis=2, max_span_bytes=cap).rows_per_block == 1024
    # A transposed tile (rows on the last axis, 64 columns on the first) of (10^6, 5, 5 * 10^4):
    # its other axes alone span more than the cap, so no row count helps and M1's plan stays.
    shape = (10**6, 5, 5 * 10**4)
    transposed = norm((slice(4096, 4160), 2, slice(256, 512)), shape)
    assert plan_slab_blocks(transposed, 8, axis=2, max_span_bytes=cap) == plan_slab_blocks(
        transposed, 8, axis=2
    )
    exact = norm((slice(4096, 4160), 2, slice(256, 512)), (10**6, 5, 10**4))  # 8.1.1's shape
    assert plan_slab_blocks(exact, 8, axis=2, max_span_bytes=cap) == plan_slab_blocks(
        exact, 8, axis=2
    )
    # 1-D slabs span exactly their rows.
    flat = norm(slice(0, 10**6), (10**9,))
    assert plan_slab_blocks(flat, 8, max_span_bytes=cap) == plan_slab_blocks(flat, 8)
    with pytest.raises(TinyH5Error):
        plan_slab_blocks(flat, 8, max_span_bytes=0)


def _block_span(
    block_start: tuple[int, ...], block_stop: tuple[int, ...], shape: Any, bpe: int
) -> int:
    """Bytes of a row-major file between a block's first and last element (inclusive)."""
    strides = [bpe * iprod(shape[d + 1 :]) for d in range(len(shape))]
    first = sum(a * s for a, s in zip(block_start, strides, strict=True))
    last = sum((b - 1) * s for b, s in zip(block_stop, strides, strict=True))
    return last - first + bpe


def test_span_cap_brute_force() -> None:
    rng = random.Random(20261104)
    for _ in range(400):
        ndim = rng.randint(2, 4)
        shape = tuple(rng.choice((1, 3, 17, 256, 1000, 4096, 10**5)) for _ in range(ndim))
        sel: list[Any] = []
        for size in shape:
            if rng.random() < 0.25:
                sel.append(rng.randrange(size))
            else:
                a = rng.randrange(size)
                b = rng.randint(a + 1, min(size, a + rng.choice((1, 15, 64, 300))))
                sel.append(slice(a, b, rng.choice((1, 1, 1, 2))))
        n = normalize_selection(tuple(sel), shape)
        axis = rng.randrange(ndim)
        bpe = rng.choice((1, 2, 8, 16, 24))
        cap = rng.choice((64, 4 * KiB, 1 * MiB, SLAB_SPAN_MAX_BYTES, 2**30))
        target = rng.choice((64 * KiB, BLOCK_TARGET_BYTES))
        m1 = plan_slab_blocks(n, bpe, axis=axis, target_bytes=target)
        capped = plan_slab_blocks(n, bpe, axis=axis, target_bytes=target, max_span_bytes=cap)
        assert plan_slab_blocks(n, bpe, axis=axis, target_bytes=target, max_span_bytes=None) == m1
        r, r1 = capped.rows_per_block, m1.rows_per_block
        assert 1 <= r <= r1
        lo = list(n.starts)
        hi = list(n.bbox_stop)
        one_row = _block_span(
            (*lo[:axis], 0, *lo[axis + 1 :]), (*hi[:axis], 1, *hi[axis + 1 :]), shape, bpe
        )
        if one_row >= cap:
            assert r == r1
        else:
            rows = (*lo[:axis], 0, *lo[axis + 1 :]), (*hi[:axis], r, *hi[axis + 1 :])
            assert _block_span(*rows, shape, bpe) <= cap
            if r < r1:  # the largest row count that fits
                more = (*lo[:axis], 0, *lo[axis + 1 :]), (*hi[:axis], r + 1, *hi[axis + 1 :])
                assert _block_span(*more, shape, bpe) > cap
        blocks = list(capped)
        assert len(blocks) == capped.n_blocks
        assert max(b.nelems for b in blocks) == capped.max_block_nelems
        assert sum(b.nelems for b in blocks) == capped.total_nelems
        for block in blocks:
            assert block.shape[axis] <= r


# ------------------------------------------------------- shared NodeInfo (RD6) and its bytes
def test_peek_and_adopt_share_one_snapshot(
    fixtures: FixtureStore, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    slicer = Slicer(budget)
    with open_file(zoo, budget) as handle:
        path = "/dtypes/compound_wide"
        assert slicer.peek_info(handle, path) is None
        inspected = inspect_node(handle, path)
        adopted = slicer.adopt_info(handle, path, inspected)
        assert slicer.info(handle, path) is adopted
        assert slicer.peek_info(handle, "dtypes//compound_wide/") is adopted
        again = slicer.adopt_info(handle, path, inspect_node(handle, path))
        assert again is adopted  # the kept snapshot stays
        # A snapshot the Slicer inspected itself is the one a later adoption returns.
        own = slicer.info(handle, "/dtypes/int32")
        assert (
            slicer.adopt_info(handle, "/dtypes/int32", inspect_node(handle, "/dtypes/int32")) is own
        )
        # Links reaching a dataset are datasets; everything else is refused.
        assert slicer.adopt_info(
            handle, "/links/soft", inspect_node(handle, "/links/soft")
        ).is_dataset
        for other in ("/groups", "/types/compound_t", "/links/soft_broken", "/links/soft_to_group"):
            with pytest.raises(ValueError, match="only dataset snapshots"):
                slicer.adopt_info(handle, other, inspect_node(handle, other))
        with pytest.raises(ValueError, match="cannot be kept"):
            slicer.adopt_info(handle, "/dtypes/float32", inspect_node(handle, "/dtypes/int32"))

        # peek makes no HDF5 call.
        def no_hdf5(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("peek_info made an HDF5 call")

        monkeypatch.setattr(handle, "h5", no_hdf5)
        monkeypatch.setattr(handle, "dataset_for_read", no_hdf5)
        monkeypatch.setattr(slicer_module, "inspect_node", no_hdf5)
        assert slicer.peek_info(handle, path) is adopted
        assert slicer.peek_info(handle, "/dtypes/float64") is None
    # A new generation (close, refresh) has nothing cached.
    with open_file(zoo, budget) as handle:
        assert slicer.peek_info(handle, path) is None
    assert slicer.peek_info(LocalH5File(zoo, budget), path) is None  # never opened
    slicer.close()


def test_info_nbytes_is_what_the_snapshots_reserve(fixtures: FixtureStore) -> None:
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    zoo = fixtures.path("zoo", "zoo.h5")
    assert slicer.info_nbytes == 0
    with open_file(zoo, budget) as handle:
        for path in ("/dtypes/compound_wide", "/dtypes/int32", "/netcdf/temperature"):
            slicer.info(handle, path)
        assert slicer.info_nbytes > 0
        assert budget.used(DECODED_STRINGS) == slicer.info_nbytes
        slicer.adopt_info(handle, "/dtypes/float32", inspect_node(handle, "/dtypes/float32"))
        assert budget.used(DECODED_STRINGS) == slicer.info_nbytes
    assert slicer.info_nbytes == 0  # dropped with the file's generation
    assert budget.used(DECODED_STRINGS) == 0
    slicer.close()


# --------------------------------------------------------------- raised one-chunk cache (RD7)
def test_raised_cache_decodes_a_big_chunk_once(huge_sparse: Path) -> None:
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    path = "/bigchunk_128m"
    chunk = 4096 * 4096 * 8
    with open_file(huge_sparse, budget) as handle:
        first = ReadRequest(path, (slice(0, 4096), slice(0, 64)))
        with pytest.raises(ChunkTooLargeError) as refused:
            slicer.read(handle, first)
        allowance = required_raise(refused.value)
        assert allowance is not None
        assert allowance >= rdcc_footprint(one_chunk_rdcc(chunk), chunk)
        assert rdcc_bypass(handle, path)  # the chunk is larger than the hdf5_caches limit
        before = budget.used(HDF5_CACHES)
        start = time.perf_counter()
        with slicer.read(handle, replace(first, allow_temporary_budget=allowance)) as result:
            first_ms = (time.perf_counter() - start) * 1e3
            assert np.all(result.array == 1.0)
        assert handle.pool.is_raised(path)
        footprint = rdcc_footprint(one_chunk_rdcc(chunk), chunk)
        assert handle.pool.reserved_bytes(path) == footprint
        assert budget.used(HDF5_CACHES) >= before + footprint - 2 * MiB
        times = []
        for c0 in (64, 128, 192, 256, 320):
            box = ReadRequest(path, (slice(0, 4096), slice(c0, c0 + 64)))
            start = time.perf_counter()
            with slicer.read(handle, replace(box, allow_temporary_budget=allowance)) as result:
                times.append((time.perf_counter() - start) * 1e3)
                assert result.cache_hits == 0  # read from the chunk cache, not the block cache
                assert np.all(result.array == 1.0)
        assert statistics.median(times) < limit(5, 25)
        assert first_ms > statistics.median(times)
        assert budget.used(READ_SCRATCH) == 0
        # The raise ends: the reservation goes back, the dataset reopens with its normal cache.
        assert handle.release_raised_cache(path)
        assert not handle.pool.is_raised(path)
        assert rdcc_bypass(handle, path)
        assert budget.used(HDF5_CACHES) == before
        assert not handle.release_raised_cache(path)
    assert budget.used(HDF5_CACHES) == 0
    slicer.close()


def test_reads_without_the_raise_leave_the_raised_cache(huge_sparse: Path) -> None:
    budget = MemoryBudget(512 * MiB)  # the 128 MiB chunk still exceeds hdf5_caches (76.8 MiB)
    slicer = Slicer(budget)
    path = "/bigchunk_128m"
    with open_file(huge_sparse, budget) as handle:
        box = ReadRequest(path, (slice(0, 16), slice(0, 16)), use_cache=False)
        with slicer.read(handle, box) as result:  # fits without a raise: bypasses the cache
            assert np.all(result.array == 1.0)
        assert not handle.pool.is_raised(path)
        with slicer.read(handle, replace(box, allow_temporary_budget=512 * MiB)) as result:
            assert np.all(result.array == 1.0)
        assert handle.pool.is_raised(path)
        dataset = handle.dataset_for_read(path)
        with slicer.read(handle, replace(box, allow_temporary_budget=512 * MiB)) as result:
            assert np.all(result.array == 1.0)
        assert handle.dataset_for_read(path) is dataset  # not reopened
        assert handle.pool.is_raised(path)
        handle.refresh()  # a refresh ends the raised cache
        assert not handle.pool.is_raised(path)
        assert not handle.release_raised_cache(path)
    assert not handle.release_raised_cache(path)  # closed: nothing held
    assert budget.used(HDF5_CACHES) == 0
    slicer.close()


def test_pool_raise_rules(tmp_path: Path) -> None:
    budget = MemoryBudget(16 * MiB)  # hdf5_caches limit 2.4 MiB
    data = np.arange(512 * 1024, dtype="<f8").reshape(512, 1024)  # 4 MiB
    with h5py.File(tmp_path / "pool.h5", "w") as f:
        f.create_dataset("gz", data=data, chunks=(512, 1024), compression="gzip")
        f.create_dataset("plain", data=data, chunks=(512, 1024))
        f.create_dataset("small_gz", data=data, chunks=(64, 1024), compression="gzip")  # 512 KiB
        for i in range(3):
            f.create_dataset(f"other{i}", data=data, chunks=(32, 1024), compression="gzip")
    chunk = 4 * MiB
    footprint = rdcc_footprint(one_chunk_rdcc(chunk), chunk)
    with open_file(tmp_path / "pool.h5", budget) as handle:
        pool = handle.pool
        handle.dataset_for_read("/plain", cache_allowance=64 * MiB)
        assert not pool.is_raised("/plain")  # not filtered: a bypassed chunk decodes nothing
        handle.dataset_for_read("/small_gz", cache_allowance=64 * MiB)
        assert not pool.is_raised("/small_gz")  # it fits the normal cache
        handle.dataset_for_read("/gz", cache_allowance=footprint - 1)
        assert not pool.is_raised("/gz")  # the allowance does not cover one chunk
        assert rdcc_bypass(handle, "/gz")
        handle.dataset_for_read("/gz", cache_allowance=footprint)
        assert pool.is_raised("/gz")
        assert handle.rdcc_for("/gz") == one_chunk_rdcc(chunk)
        assert pool.reserved_bytes("/gz") == footprint
        # Other datasets' caches are made smaller or dropped; the raised one is never closed for
        # them, and calls without an allowance use it as it is.
        for i in range(3):
            handle.dataset_for_read(f"/other{i}")
        handle.dataset_for_read("/gz")
        assert pool.is_raised("/gz")
        assert budget.used(HDF5_CACHES) > budget.limit(HDF5_CACHES)
        pool.refresh_all()
        assert not pool.is_raised("/gz")
        handle.dataset_for_read("/gz", cache_allowance=footprint)
        assert pool.is_raised("/gz")
        budget.set_total(32 * MiB)  # a budget change closes every pooled dataset
        handle.dataset_for_read("/plain")
        assert not pool.is_raised("/gz")
        with pytest.raises(ValueError, match="cache_allowance"):
            handle.dataset_for_read("/gz", cache_allowance=-1)
    assert budget.used(HDF5_CACHES) == 0


def test_slicer_passes_the_allowance_only_for_data_calls(
    tmp_path: Path, budget: MemoryBudget, slicer: Slicer, monkeypatch: pytest.MonkeyPatch
) -> None:
    with h5py.File(tmp_path / "allow.h5", "w") as f:
        d = f.create_dataset(
            "gz", shape=(100, 100), dtype="<f8", chunks=(50, 50), compression="gzip"
        )
        d[:50, :50] = 1.0
    seen: list[int] = []
    real_get = DatasetPool.get

    def spy(self: DatasetPool, name: str, *, cache_allowance: int = 0) -> Any:
        seen.append(cache_allowance)
        return real_get(self, name, cache_allowance=cache_allowance)

    monkeypatch.setattr(DatasetPool, "get", spy)
    with open_file(tmp_path / "allow.h5", budget) as handle:
        unwritten = ReadRequest("/gz", (slice(60, 70), slice(60, 70)), allow_temporary_budget=GiB)
        with slicer.read(handle, unwritten) as result:  # fill only: nothing raised for it
            assert result.fill_blocks == 1
        assert GiB not in seen
        written = ReadRequest("/gz", (slice(0, 10), slice(0, 10)), allow_temporary_budget=GiB)
        for use_cache in (True, False):
            seen.clear()
            with slicer.read(handle, replace(written, use_cache=use_cache)) as result:
                assert np.all(result.array == 1.0)
            assert GiB in seen

"""huge_sparse.h5 (``/sparse``, the big chunks, the 10**10 x 10**6 ``/grid_1e10x1e6`` and the
10**9-point ``/series_1e9``) and huge_contig.h5, generated at the ci profile into temporary
directories."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import cli, huge
from fixturegen.common import PROFILES, FixtureContext, GeneratorFn

from tests.guard import allow_direct_reads

MiB = 1 << 20
SPARSE_SHAPE = (2**20 + 500, 2**17 + 300)
CHUNK = 1024

Generated = tuple[Path, dict[str, Any]]


def _generate(generate: GeneratorFn, out: Path) -> Generated:
    ctx = FixtureContext(out, PROFILES["ci"], verbose=False)
    with allow_direct_reads():  # generators verify their own output by reading it back
        result = generate(ctx)
    assert len(result.files) == 1
    # Round-trip through JSON: this is what tests later read from the manifest.
    info = json.loads(json.dumps(result.info))
    assert info == result.info
    return out / result.files[0], info


@pytest.fixture(scope="module")
def sparse(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(huge.generate_sparse, tmp_path_factory.mktemp("huge_sparse"))


@pytest.fixture(scope="module")
def contig(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(huge.generate_contig, tmp_path_factory.mktemp("huge_contig"))


def _expected(r0: int, r1: int, c0: int, c1: int) -> np.ndarray[Any, Any]:
    rows = np.arange(r0, r1, dtype=np.float64)[:, None]
    cols = np.arange(c0, c1, dtype=np.float64)[None, :]
    return rows + cols * 2.0**-20


def _chunk_bounds(ci: int, cj: int) -> tuple[int, int, int, int]:
    r0, c0 = ci * CHUNK, cj * CHUNK
    return r0, min(r0 + CHUNK, SPARSE_SHAPE[0]), c0, min(c0 + CHUNK, SPARSE_SHAPE[1])


def test_sparse_logical_size_is_at_least_one_terabyte(sparse: Generated) -> None:
    path, info = sparse
    with h5py.File(path, "r") as f:
        dset = f["/sparse"]
        shape = tuple(int(s) for s in dset.shape)
        logical = shape[0] * shape[1] * int(dset.dtype.itemsize)
    assert shape == SPARSE_SHAPE == tuple(info["sparse"]["shape"])
    assert logical >= 10**12
    assert logical >= 2**40
    assert logical == info["sparse"]["logical_bytes"] == 1_102_553_698_176


def test_sparse_written_chunks_match_info(sparse: Generated) -> None:
    path, info = sparse
    written = [(int(ci), int(cj)) for ci, cj in info["sparse"]["written_chunks"]]
    assert len(written) == len(set(written)) == PROFILES["ci"].sparse_chunks
    assert set(huge.FIXED_CHUNKS) <= set(written)
    assert {(0, 0), (0, 128), (1024, 0), (1024, 128), (512, 64)} <= set(written)
    grid = info["sparse"]["chunk_grid"]
    assert grid == [1025, 129]
    assert all(0 <= ci < grid[0] and 0 <= cj < grid[1] for ci, cj in written)
    with h5py.File(path, "r") as f:
        dsid = f["/sparse"].id
        assert int(dsid.get_num_chunks()) == len(written)
        stored = {
            tuple(int(x) for x in dsid.get_chunk_info(i).chunk_offset) for i in range(len(written))
        }
        assert stored == {(ci * CHUNK, cj * CHUNK) for ci, cj in written}
        for ci, cj in written:
            chunk = dsid.get_chunk_info_by_coord((ci * CHUNK, cj * CHUNK))
            assert chunk.byte_offset is not None
            assert int(chunk.size) > 0
            assert int(chunk.filter_mask) == 0


def test_sparse_values_follow_the_formula(sparse: Generated) -> None:
    path, info = sparse
    assert info["sparse"]["formula"] == "row + col * 2**-20"
    windows: list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = []
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/sparse"]
        for ci, cj in info["sparse"]["written_chunks"]:
            r0, r1, c0, c1 = _chunk_bounds(ci, cj)
            windows.append((dset[r0 : r0 + 3, c0 : c0 + 3], _expected(r0, r0 + 3, c0, c0 + 3)))
            windows.append((dset[r1 - 3 : r1, c1 - 3 : c1], _expected(r1 - 3, r1, c1 - 3, c1)))
        last = float(dset[SPARSE_SHAPE[0] - 1, SPARSE_SHAPE[1] - 1])
    for got, want in windows:
        np.testing.assert_array_equal(got, want)
        # Exact and invertible: the integer part is the row, the rest the column.
        rows = np.floor(got)
        np.testing.assert_array_equal((got - rows) * 2.0**20, np.floor((got - rows) * 2.0**20))
    assert last == (SPARSE_SHAPE[0] - 1) + (SPARSE_SHAPE[1] - 1) * 2.0**-20


def test_sparse_unwritten_chunk_reads_the_fill_value(sparse: Generated) -> None:
    path, info = sparse
    written = {(int(ci), int(cj)) for ci, cj in info["sparse"]["written_chunks"]}
    probe = next((k, k) for k in range(2, 129) if (k, k) not in written)
    origin = (probe[0] * CHUNK, probe[1] * CHUNK)
    assert info["sparse"]["fillvalue"] == -1.0
    with h5py.File(path, "r") as f:
        dset = f["/sparse"]
        chunk = dset.id.get_chunk_info_by_coord(origin)
        assert chunk.byte_offset is None
        assert int(chunk.size) == 0
        with allow_direct_reads():
            block = dset[origin[0] : origin[0] + 4, origin[1] + 1000 : origin[1] + 1030]
        assert int(dset.id.get_num_chunks()) == len(written)
    np.testing.assert_array_equal(block, np.full((4, 30), -1.0))


def test_sparse_storage_is_small_and_filtered(sparse: Generated) -> None:
    path, info = sparse
    assert path.stat().st_size < 100 * MiB
    with h5py.File(path, "r") as f:
        dset = f["/sparse"]
        assert int(dset.id.get_storage_size()) < 100 * MiB
        assert dset.chunks == (1024, 1024)
        dcpl = dset.id.get_create_plist()
        ids = [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))]
        fill = np.zeros((), dtype="<f8")
        dcpl.get_fill_value(fill)
        assert int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_INCR
    assert ids == [2, 1] == info["sparse"]["filters"]
    assert float(fill) == -1.0


@pytest.mark.parametrize(
    ("name", "chunk_bytes"), [("bigchunk_128m", 128 * MiB), ("bigchunk_2g", 2048 * MiB)]
)
def test_bigchunk_chunk_info(sparse: Generated, name: str, chunk_bytes: int) -> None:
    path, info = sparse
    big = info[name]
    assert big["chunk_bytes"] == chunk_bytes
    assert big["written_chunks"] == [[0, 0]]
    with h5py.File(path, "r") as f:
        dset = f[big["path"]]
        dsid = dset.id
        chunks = tuple(int(c) for c in dset.chunks)
        assert chunks == tuple(big["chunks"])
        assert chunks[0] * chunks[1] * int(dset.dtype.itemsize) == chunk_bytes
        assert int(dsid.get_num_chunks()) == 1
        chunk = dsid.get_chunk_info_by_coord((0, 0))
        assert chunk.byte_offset is not None
        assert int(chunk.filter_mask) == 0
        assert int(chunk.size) == big["stored_bytes"] == int(dsid.get_storage_size())
        assert int(chunk.size) < chunk_bytes // 100  # only the compressed stream is stored
        assert dsid.get_chunk_info_by_coord((chunks[0], 0)).byte_offset is None
        dcpl = dsid.get_create_plist()
        assert [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))] == [1]
        with allow_direct_reads():
            mask, raw = dsid.read_direct_chunk((0, 0))
    assert int(mask) == 0
    head = zlib.decompressobj().decompress(raw, MiB)
    np.testing.assert_array_equal(np.frombuffer(head, dtype="<f8"), np.full(MiB // 8, big["value"]))


GRID_SHAPE = (10**10, 10**6)
GRID_GRID = (9_765_625, 977)  # chunk rows and columns; the last column is 576 wide


def _grid_expected(r0: int, r1: int, c0: int, c1: int) -> np.ndarray[Any, Any]:
    rows = np.arange(r0, r1, dtype=np.int64)[:, None] * 10**6
    return rows + np.arange(c0, c1, dtype=np.int64)[None, :]


def test_grid_shape_type_and_storage(sparse: Generated) -> None:
    path, info = sparse
    grid = info["grid_1e10x1e6"]
    assert grid["path"] == "/grid_1e10x1e6"
    assert grid["shape"] == list(GRID_SHAPE)
    assert grid["chunks"] == [1024, 1024]
    assert grid["chunk_grid"] == list(GRID_GRID)
    assert grid["dtype"] == "int64"
    assert grid["fillvalue"] == -1
    assert grid["filters"] == [2, 1]
    assert grid["gzip_level"] == 1
    assert grid["logical_bytes"] == 8 * 10**16
    assert grid["chunk_bytes"] == 8 * MiB
    assert grid["formula"] == "row * 10**6 + col"
    with h5py.File(path, "r") as f:
        dset = f["/grid_1e10x1e6"]
        assert tuple(int(s) for s in dset.shape) == GRID_SHAPE
        assert dset.dtype == np.dtype("<i8")
        assert dset.chunks == (1024, 1024)
        assert dset.maxshape == GRID_SHAPE  # fixed dimensions
        dcpl = dset.id.get_create_plist()
        assert [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))] == [2, 1]
        assert dcpl.get_filter(1)[2] == (1,)  # gzip level 1
        fill = np.zeros((), dtype="<i8")
        dcpl.get_fill_value(fill)
        assert int(fill) == -1
        assert int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_INCR
        assert int(dset.id.get_storage_size()) < MiB
    # The default libver (earliest): superblock version 0 and a version 1 B-tree chunk index.
    # A Fixed Array index made a 190 GB sparse file [TS10]; this one stays small.
    with path.open("rb") as fh:
        assert fh.read(9)[8] == 0
    assert path.stat().st_size < 64 * MiB


def test_grid_written_chunks_match_info(sparse: Generated) -> None:
    path, info = sparse
    grid = info["grid_1e10x1e6"]
    written = [(int(ci), int(cj)) for ci, cj in grid["written_chunks"]]
    last_row, last_col = GRID_GRID[0] - 1, GRID_GRID[1] - 1
    assert len(written) == len(set(written)) == 12
    assert written[:5] == [
        (0, 0),
        (0, last_col),
        (last_row, 0),
        (last_row, last_col),
        (GRID_GRID[0] // 2, GRID_GRID[1] // 2),
    ]
    assert written == [tuple(c) for c in huge.GRID_WRITTEN]
    assert tuple(grid["unwritten_chunk"]) not in written
    with h5py.File(path, "r") as f:
        dsid = f["/grid_1e10x1e6"].id
        assert int(dsid.get_num_chunks()) == 12
        stored = {tuple(int(x) for x in dsid.get_chunk_info(i).chunk_offset) for i in range(12)}
        assert stored == {(ci * 1024, cj * 1024) for ci, cj in written}
        for ci, cj in written:
            chunk = dsid.get_chunk_info_by_coord((ci * 1024, cj * 1024))
            assert int(chunk.size) > 0
            assert int(chunk.filter_mask) == 0


def test_grid_values_follow_the_formula(sparse: Generated) -> None:
    path, info = sparse
    windows: list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = []
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/grid_1e10x1e6"]
        for ci, cj in info["grid_1e10x1e6"]["written_chunks"]:
            r0, r1, c0, c1 = huge.grid_chunk_bounds(ci, cj)
            assert r1 - r0 == 1024
            assert c1 - c0 == (576 if cj == GRID_GRID[1] - 1 else 1024)
            # Both corners in one read (each read decodes the whole chunk).
            got = dset[r0 : r1 : r1 - r0 - 1, c0:c1]
            windows.append((got, _grid_expected(r0, r1, c0, c1)[:: r1 - r0 - 1]))
        last = int(dset[GRID_SHAPE[0] - 1, GRID_SHAPE[1] - 1])
        first = int(dset[0, 0])
        unwritten_r, unwritten_c = (1024 * k for k in info["grid_1e10x1e6"]["unwritten_chunk"])
        fill = dset[unwritten_r : unwritten_r + 3, unwritten_c + 500 : unwritten_c + 510]
        middle = int(dset[GRID_SHAPE[0] // 2, GRID_SHAPE[1] // 2])
    for got, want in windows:
        assert got.dtype == np.dtype("<i8")
        np.testing.assert_array_equal(got, want)
    assert first == 0
    assert last == 10**16 - 1 == (GRID_SHAPE[0] - 1) * 10**6 + GRID_SHAPE[1] - 1
    assert middle == (GRID_SHAPE[0] // 2) * 10**6 + GRID_SHAPE[1] // 2  # in the middle chunk
    np.testing.assert_array_equal(fill, np.full((3, 10), -1, dtype=np.int64))


SERIES_ROWS = 10**9
SERIES_CHUNK = 1 << 19  # 4 MiB of float64
SERIES_WRITTEN = [0, 1, 2, 3, 270, 424, 953, 954, 955, 956, 1190, 1466, 1568, 1904, 1906, 1907]
ZSTD_ID = 32015
#: plot_jobs.IO_SCAN_MAX_BYTES (Milestone 4 contract 4.2.4): columns that decode more than this
#: are scanned in the worker. /series_1e9 must stay above it (contract 8.1.4).
IO_SCAN_MAX_BYTES = 48 * MiB


def _series_expected(r0: int, r1: int) -> np.ndarray[Any, Any]:
    """The closed form of contract 8.1.4, written independently of the generator: the saw
    ``(i % 65,536) - 32,768``, 1e6 where ``i % 1,000,003 == 7``, -1e6 where
    ``i % 999,983 == 11`` (they first coincide at 599,991,799,977, beyond the column)."""
    i = np.arange(r0, r1, dtype=np.int64)
    saw = (i % 65_536 - 32_768).astype(np.float64)
    return np.where(i % 999_983 == 11, -1e6, np.where(i % 1_000_003 == 7, 1e6, saw))


def _series_value(i: int) -> float:
    """One value of the closed form in Python ints."""
    if i % 999_983 == 11:
        return -1e6
    if i % 1_000_003 == 7:
        return 1e6
    return float(i % 65_536 - 32_768)


def test_series_manifest_record(sparse: Generated) -> None:
    """Contract 8.1.4: the record test_robustness and the Milestone 4 tests read."""
    _, info = sparse
    record = info["series_1e9"]
    assert record == {
        "path": "/series_1e9",
        "shape": [SERIES_ROWS],
        "chunks": [SERIES_CHUNK],
        "chunk_grid": [1908],
        "dtype": "float64",
        "fillvalue": "nan",
        "filters": [2, ZSTD_ID],
        "zstd_level": 3,
        "logical_bytes": 8 * 10**9,
        "chunk_bytes": 4_194_304,
        "written_chunks": SERIES_WRITTEN,
        "unwritten_chunk": 4,
        "formula": huge.SERIES_FORMULA,
    }
    # Strict JSON: no NaN token anywhere in the record (common.py writes the manifest with
    # json.dumps, which would otherwise write the non-standard NaN).
    json.dumps(info, allow_nan=False)
    # Every huge_sparse record carries chunk_bytes and shape (tests/test_robustness.py).
    assert all({"chunk_bytes", "shape", "path"} <= set(r) for r in info.values())
    # 16 written chunks decode 64 MiB: more than the I/O thread scans, so a plot of it takes the
    # worker path (flow D).
    assert len(SERIES_WRITTEN) * record["chunk_bytes"] == 64 * MiB > IO_SCAN_MAX_BYTES
    assert -(-SERIES_ROWS // SERIES_CHUNK) == 1908
    assert SERIES_ROWS - 1907 * SERIES_CHUNK == 182_784  # the partial last chunk


def test_series_shape_type_and_storage(sparse: Generated) -> None:
    path, _ = sparse
    with h5py.File(path, "r") as f:
        dset = f["/series_1e9"]
        assert tuple(int(s) for s in dset.shape) == (SERIES_ROWS,)
        assert dset.maxshape == (SERIES_ROWS,)
        assert dset.dtype == np.dtype("<f8")
        assert dset.chunks == (SERIES_CHUNK,)
        dcpl = dset.id.get_create_plist()
        assert [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))] == [
            2,
            ZSTD_ID,
        ]
        assert dcpl.get_filter(1)[2] == (3,)  # Zstd level 3
        fill = np.zeros((), dtype="<f8")
        dcpl.get_fill_value(fill)
        assert np.isnan(fill)
        assert int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_INCR
        assert int(dcpl.get_layout()) == h5py.h5d.CHUNKED
        # The saw compresses about 100x or more: 16 chunks of 4 MiB stay far below 1 MiB.
        assert 0 < int(dset.id.get_storage_size()) < MiB


def test_series_written_chunks_match_info(sparse: Generated) -> None:
    path, info = sparse
    written = info["series_1e9"]["written_chunks"]
    assert written == SERIES_WRITTEN == list(huge.SERIES_WRITTEN)
    assert written[:4] == [0, 1, 2, 3]
    assert written[-1] == 1907  # the partial last chunk
    unwritten = info["series_1e9"]["unwritten_chunk"]
    assert unwritten not in written
    with h5py.File(path, "r") as f:
        dsid = f["/series_1e9"].id
        assert int(dsid.get_num_chunks()) == 16
        stored = {int(dsid.get_chunk_info(i).chunk_offset[0]) for i in range(16)}
        assert stored == {c * SERIES_CHUNK for c in written}
        for c in written:
            chunk = dsid.get_chunk_info_by_coord((c * SERIES_CHUNK,))
            assert chunk.byte_offset is not None
            assert int(chunk.size) > 0
            assert int(chunk.filter_mask) == 0
        for c in (unwritten, 5, 952, 957, 1905):
            assert dsid.get_chunk_info_by_coord((c * SERIES_CHUNK,)).byte_offset is None


def test_series_values_follow_the_formula(sparse: Generated) -> None:
    """Every written chunk read whole, against the closed form; unwritten rows read NaN."""
    path, info = sparse
    record = info["series_1e9"]
    lows: list[float] = []
    highs: list[float] = []
    with h5py.File(path, "r") as f, allow_direct_reads():
        dset = f["/series_1e9"]
        for c in record["written_chunks"]:
            r0, r1 = c * SERIES_CHUNK, min((c + 1) * SERIES_CHUNK, SERIES_ROWS)
            got = np.asarray(dset[r0:r1])
            np.testing.assert_array_equal(got, _series_expected(r0, r1))
            assert huge.series_chunk_bounds(c) == (r0, r1)
            lows.append(float(got.min()))
            highs.append(float(got.max()))
        # A window across a written/unwritten boundary: three saw values, then three NaN.
        edge = 4 * SERIES_CHUNK
        window = np.asarray(dset[edge - 3 : edge + 3])
        head = [float(dset[i]) for i in (0, 7, 11, 1_000_010, SERIES_ROWS - 1)]
        middle = float(dset[SERIES_ROWS // 2])  # chunk 953 is written
    np.testing.assert_array_equal(window[:3], _series_expected(edge - 3, edge))
    assert np.isnan(window[3:]).all()
    assert head == [
        _series_value(0),
        1e6,  # 7 % 1,000,003 == 7
        -1e6,  # 11 % 999,983 == 11
        1e6,  # 1,000,010 % 1,000,003 == 7
        _series_value(SERIES_ROWS - 1),
    ]
    assert head[0] == -32_768.0
    assert middle == _series_value(SERIES_ROWS // 2)
    # The spikes reach the extremes the closed-form M4 of /series_1e9 relies on [TS24].
    assert min(lows) == -1e6
    assert max(highs) == 1e6


def test_series_values_helper_matches_the_closed_form() -> None:
    for r0, r1 in (
        (0, 70_000),
        (999_983 * 3 + 5, 999_983 * 3 + 20),
        (SERIES_ROWS - 100, SERIES_ROWS),
    ):
        np.testing.assert_array_equal(huge.series_values(r0, r1), _series_expected(r0, r1))
    rows = [7, 11, 1_000_010, 999_994, 32_768, 65_535, 65_536]
    assert [float(huge.series_values(i, i + 1)[0]) for i in rows] == [
        _series_value(i) for i in rows
    ]
    assert huge.series_chunk_bounds(1907) == (1907 * SERIES_CHUNK, SERIES_ROWS)
    assert huge.series_chunk_bounds(0) == (0, SERIES_CHUNK)


def _layout(path: Path) -> dict[str, tuple[int, list[tuple[int, ...]]]]:
    """Every dataset's object header address and its chunks' (offset, byte offset, size)."""
    out: dict[str, tuple[int, list[tuple[int, ...]]]] = {}
    with h5py.File(path, "r") as f:
        for name in f:
            dsid = f[name].id
            chunks = [dsid.get_chunk_info(i) for i in range(int(dsid.get_num_chunks()))]
            out[name] = (
                int(h5py.h5o.get_info(dsid).addr),
                [(*map(int, c.chunk_offset), int(c.byte_offset), int(c.size)) for c in chunks],
            )
    return out


def test_series_is_appended_after_every_earlier_object(
    sparse: Generated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Contract 8.1.4: adding /series_1e9 moves no earlier object or chunk. The file generated
    without it (the Milestone 3 layout) and the real one hold the other four datasets at the same
    addresses with the same chunks, and /series_1e9 starts where that file ended [TS21]."""
    monkeypatch.setattr(huge, "_write_series", lambda _: None)
    monkeypatch.setattr(huge, "_verify_series", lambda _: None)
    before_path, _ = _generate(huge.generate_sparse, tmp_path)
    before = _layout(before_path)
    after = _layout(sparse[0])
    assert sorted(before) == ["bigchunk_128m", "bigchunk_2g", "grid_1e10x1e6", "sparse"]
    assert set(after) == {*before, "series_1e9"}
    for name, layout in before.items():
        assert after[name] == layout, name
    end = before_path.stat().st_size
    series_addr, series_chunks = after["series_1e9"]
    assert series_addr >= end
    assert len(series_chunks) == 16
    assert all(byte_offset > series_addr for _, byte_offset, _ in series_chunks)
    # Everything the four datasets hold ends before the old end of file.
    assert max(o + s for _, chunks in before.values() for *_, o, s in chunks) <= end


def test_sparse_file_stays_below_its_size_estimate(sparse: Generated) -> None:
    """Contract 8.1.4: the size estimate of the disk-space check is unchanged and still covers
    huge_sparse.h5 with /series_1e9 (13,649,013 B measured against 18,350,080 B)."""
    path, _ = sparse
    estimate = cli.estimate_bytes("huge_sparse", PROFILES["ci"])
    assert estimate == 18_350_080
    assert path.stat().st_size < estimate
    assert path.stat().st_size < 64 * MiB


EXPECTED_CONTIG: dict[str, tuple[tuple[int, ...], np.dtype[Any], float, int]] = {
    "contig_200g": ((200 * 2**30 // 8,), np.dtype("<f8"), -2.0, 200 * 2**30),
    "contig_2d_400g": ((1_000_000, 50_000), np.dtype("<f8"), -2.0, 400 * 10**9),
    "contig_i2_100g": ((50 * 2**30,), np.dtype("<i2"), -3, 100 * 2**30),
}


def test_contig_shapes_dtypes_and_zero_storage(contig: Generated) -> None:
    path, info = contig
    assert set(info) == set(EXPECTED_CONTIG)
    assert path.stat().st_size < 64 * 1024
    with h5py.File(path, "r") as f:
        assert sorted(f.keys()) == sorted(EXPECTED_CONTIG)
        for name, (shape, dtype, fill, logical) in EXPECTED_CONTIG.items():
            dset = f[name]
            dcpl = dset.id.get_create_plist()
            assert tuple(int(s) for s in dset.shape) == shape == tuple(info[name]["shape"])
            assert dset.dtype == dtype
            assert info[name]["dtype"] == str(dtype)
            assert info[name]["path"] == f"/{name}"
            assert info[name]["fillvalue"] == fill
            assert info[name]["logical_bytes"] == logical
            assert int(dcpl.get_layout()) == h5py.h5d.CONTIGUOUS
            assert int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_LATE
            assert int(dset.id.get_storage_size()) == 0


def test_contig_fill_values_read_back(contig: Generated) -> None:
    path, _ = contig
    with h5py.File(path, "r") as f:
        for name, (shape, dtype, fill, _) in EXPECTED_CONTIG.items():
            dset = f[name]
            stored = np.zeros((), dtype=dtype)
            dset.id.get_create_plist().get_fill_value(stored)
            assert stored.item() == fill
            first = tuple(0 for _ in shape)
            last = tuple(s - 1 for s in shape)
            tail = (slice(shape[0] - 3, shape[0]), *(slice(s - 2, s) for s in shape[1:]))
            with allow_direct_reads():
                values = [np.asarray(dset[first]).item(), np.asarray(dset[last]).item()]
                window = np.asarray(dset[tail])
            assert values == [fill, fill]
            assert window.dtype == dtype
            assert bool(np.all(window == fill))
            assert int(dset.id.get_storage_size()) == 0  # reading allocated nothing


def test_generation_is_deterministic(tmp_path: Path, sparse: Generated, contig: Generated) -> None:
    for generate, (path, info) in ((huge.generate_contig, contig), (huge.generate_sparse, sparse)):
        again, again_info = _generate(generate, tmp_path)
        assert again_info == info
        assert again.read_bytes() == path.read_bytes()


def test_pick_sparse_chunks_is_seeded_and_bounded() -> None:
    ctx = FixtureContext(Path("unused"), PROFILES["full"])
    picks = huge.pick_sparse_chunks(ctx.rng("huge_sparse"), 20)
    assert picks == huge.pick_sparse_chunks(ctx.rng("huge_sparse"), 20)
    assert picks[: len(huge.FIXED_CHUNKS)] == list(huge.FIXED_CHUNKS)
    assert len(set(picks)) == 20
    assert huge.pick_sparse_chunks(ctx.rng("huge_sparse"), 3) == list(huge.FIXED_CHUNKS)
    with pytest.raises(ValueError, match="distinct chunks"):
        huge.pick_sparse_chunks(ctx.rng("huge_sparse"), 1025 * 129 + 1)
    assert huge.first_unwritten_chunk([(0, 0), (0, 1)]) == (0, 2)


def test_constant_zlib_stream_decodes_to_the_constant() -> None:
    stream = huge.constant_zlib_stream(3.5, 4 * MiB)
    data = zlib.decompress(stream)
    assert len(data) == 4 * MiB
    np.testing.assert_array_equal(np.frombuffer(data, dtype="<f8"), np.full(MiB // 2, 3.5))
    with pytest.raises(ValueError, match="multiple"):
        huge.constant_zlib_stream(1.0, MiB + 8)

"""huge_sparse.h5 and huge_contig.h5, generated at the ci profile into temporary directories."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import huge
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

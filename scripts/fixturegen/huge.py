"""``huge_sparse.h5`` and ``huge_contig.h5``: datasets whose logical size dwarfs any RAM.

``huge_sparse.h5``
    ``/sparse``: float64, shape ``(2**20 + 500, 2**17 + 300)`` (about 1.10 TB logical), chunks
    ``(1024, 1024)``, shuffle + gzip 1, fill value -1.0, default (incremental) allocation. Only
    ``profile.sparse_chunks`` chunks are written: the four corners (three of them partial edge
    chunks), the middle chunk and its diagonal neighbours, two chunks next to the corners, then
    seeded picks. Every written element holds ``row + col * 2**-20``, exact in float64 (rows
    need 21 integer bits, columns 18 bits shifted 20 places right: 41 significant bits).
    ``/bigchunk_128m`` and ``/bigchunk_2g``: one constant 128 MiB / 2 GiB chunk each, written
    with ``write_direct_chunk`` from a zlib stream fed 1 MiB at a time, so the chunk itself is
    never in memory.
``huge_contig.h5``
    Contiguous datasets of 100 to 400 GB that are never written: storage stays 0 and every read
    returns the fill value. Never write to them (one element would allocate everything).

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.huge --out DIR [--fixture
huge_sparse|huge_contig]``.
"""

from __future__ import annotations

import argparse
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import h5py
import numpy as np

from fixturegen.common import (
    FixtureContext,
    FixtureResult,
    GeneratorFn,
    atomic_output,
    create_with_dcpl,
    human_bytes,
    main_for,
    make_dcpl,
)

SPARSE_NAME: Final = "huge_sparse"
CONTIG_NAME: Final = "huge_contig"
SPARSE_FILE: Final = "huge_sparse.h5"
CONTIG_FILE: Final = "huge_contig.h5"

_MIB: Final = 1 << 20

SPARSE_PATH: Final = "/sparse"
SPARSE_SHAPE: Final = (2**20 + 500, 2**17 + 300)
SPARSE_CHUNKS: Final = (1024, 1024)
SPARSE_FILL: Final = -1.0
SPARSE_GZIP_LEVEL: Final = 1
#: ``value(row, col) = row + col * COL_SCALE``.
COL_SCALE: Final = 2.0**-20
SPARSE_FORMULA: Final = "row + col * 2**-20"
#: Chunk-grid indices written in every profile, before the seeded picks. The grid is
#: 1025 x 129 chunks; row 1024 and column 128 are partial (500 rows, 300 columns).
FIXED_CHUNKS: Final[tuple[tuple[int, int], ...]] = (
    (0, 0),
    (0, 128),
    (1024, 0),
    (1024, 128),
    (512, 64),
    (511, 63),
    (513, 65),
    (1, 1),
    (1023, 127),
)

#: Bytes fed to zlib per call while streaming a constant big chunk.
PIECE_BYTES: Final = _MIB
BIGCHUNK_GZIP_LEVEL: Final = 1


@dataclass(frozen=True)
class BigChunkSpec:
    """A float64 dataset of which only chunk (0, 0) is written, with a constant ``value``."""

    name: str
    shape: tuple[int, int]
    chunks: tuple[int, int]
    value: float

    @property
    def path(self) -> str:
        return f"/{self.name}"

    @property
    def chunk_bytes(self) -> int:
        return self.chunks[0] * self.chunks[1] * 8


BIG_CHUNKS: Final = (
    BigChunkSpec("bigchunk_128m", (8192, 8192), (4096, 4096), 1.0),
    BigChunkSpec("bigchunk_2g", (32768, 32768), (16384, 16384), 7.0),
)


@dataclass(frozen=True)
class ContigSpec:
    """A contiguous dataset that is created but never written."""

    name: str
    shape: tuple[int, ...]
    dtype: str  # explicit little-endian numpy dtype string
    fill: float | int

    @property
    def path(self) -> str:
        return f"/{self.name}"

    @property
    def logical_bytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n * np.dtype(self.dtype).itemsize


CONTIG_DATASETS: Final = (
    ContigSpec("contig_200g", (200 * 2**30 // 8,), "<f8", -2.0),
    ContigSpec("contig_2d_400g", (1_000_000, 50_000), "<f8", -2.0),
    ContigSpec("contig_i2_100g", (50 * 2**30,), "<i2", -3),
)


def sparse_grid() -> tuple[int, int]:
    """Number of chunks along each axis of ``/sparse``: ``(1025, 129)``."""
    return (
        -(-SPARSE_SHAPE[0] // SPARSE_CHUNKS[0]),
        -(-SPARSE_SHAPE[1] // SPARSE_CHUNKS[1]),
    )


def chunk_bounds(ci: int, cj: int) -> tuple[int, int, int, int]:
    """``(row0, row1, col0, col1)`` of chunk ``(ci, cj)`` of ``/sparse``, clipped to the shape."""
    r0 = ci * SPARSE_CHUNKS[0]
    c0 = cj * SPARSE_CHUNKS[1]
    return (
        r0,
        min(r0 + SPARSE_CHUNKS[0], SPARSE_SHAPE[0]),
        c0,
        min(c0 + SPARSE_CHUNKS[1], SPARSE_SHAPE[1]),
    )


def sparse_values(r0: int, r1: int, c0: int, c1: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The values of ``/sparse[r0:r1, c0:c1]`` wherever they were written."""
    rows = np.arange(r0, r1, dtype=np.float64)
    cols = np.arange(c0, c1, dtype=np.float64) * COL_SCALE
    return rows[:, None] + cols[None, :]


def pick_sparse_chunks(rng: np.random.Generator, count: int) -> list[tuple[int, int]]:
    """:data:`FIXED_CHUNKS` followed by seeded distinct picks until there are ``count``
    chunks. The fixed chunks are always included, even when ``count`` is smaller."""
    grid = sparse_grid()
    if count > grid[0] * grid[1]:
        raise ValueError(f"cannot pick {count} distinct chunks from a {grid} grid")
    chosen = list(FIXED_CHUNKS)
    seen = set(chosen)
    while len(chosen) < count:
        candidate = (int(rng.integers(0, grid[0])), int(rng.integers(0, grid[1])))
        if candidate not in seen:
            seen.add(candidate)
            chosen.append(candidate)
    return chosen


def constant_zlib_stream(value: float, nbytes: int, *, level: int = BIGCHUNK_GZIP_LEVEL) -> bytes:
    """The zlib stream (what HDF5's deflate filter stores) of ``nbytes`` bytes of float64
    ``value``, built from :data:`PIECE_BYTES` pieces so the plain data is never in memory.

    Measured: 2 GiB of 7.0 at level 1 takes 2.3 s and gives 11,451,817 bytes."""
    piece = np.full(PIECE_BYTES // 8, value, dtype="<f8").tobytes()
    if nbytes % len(piece):
        raise ValueError(f"{nbytes} is not a multiple of {len(piece)}")
    compressor = zlib.compressobj(level)
    parts = [compressor.compress(piece) for _ in range(nbytes // len(piece))]
    parts.append(compressor.flush())
    return b"".join(parts)


def _filter_ids(dcpl: Any) -> list[int]:
    return [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _origin(ci: int, cj: int) -> tuple[int, int]:
    return (ci * SPARSE_CHUNKS[0], cj * SPARSE_CHUNKS[1])


def first_unwritten_chunk(written: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """The first chunk of ``/sparse`` in C order that is not in ``written`` (``None`` if all
    are written)."""
    taken = set(written)
    rows, cols = sparse_grid()
    for ci in range(rows):
        for cj in range(cols):
            if (ci, cj) not in taken:
                return (ci, cj)
    return None


def _write_sparse(f: h5py.File, written: Sequence[tuple[int, int]]) -> None:
    dset = f.create_dataset(
        SPARSE_PATH,
        shape=SPARSE_SHAPE,
        dtype="<f8",
        chunks=SPARSE_CHUNKS,
        shuffle=True,
        compression="gzip",
        compression_opts=SPARSE_GZIP_LEVEL,
        fillvalue=SPARSE_FILL,
        track_times=False,
    )
    for ci, cj in written:
        r0, r1, c0, c1 = chunk_bounds(ci, cj)
        dset[r0:r1, c0:c1] = sparse_values(r0, r1, c0, c1)


def _write_bigchunk(f: h5py.File, spec: BigChunkSpec) -> bytes:
    dset = f.create_dataset(
        spec.path,
        shape=spec.shape,
        dtype="<f8",
        chunks=spec.chunks,
        compression="gzip",
        compression_opts=BIGCHUNK_GZIP_LEVEL,
        fillvalue=0.0,
        track_times=False,
    )
    stream = constant_zlib_stream(spec.value, spec.chunk_bytes)
    dset.id.write_direct_chunk((0, 0), stream, filter_mask=0)
    return stream


def _verify_sparse(f: h5py.File, written: Sequence[tuple[int, int]]) -> None:
    dset = f[SPARSE_PATH]
    dsid = dset.id
    _check(tuple(int(s) for s in dset.shape) == SPARSE_SHAPE, f"/sparse shape {dset.shape}")
    _check(dset.dtype == np.dtype("<f8"), f"/sparse dtype {dset.dtype}")
    _check(tuple(dset.chunks) == SPARSE_CHUNKS, f"/sparse chunks {dset.chunks}")
    dcpl = dsid.get_create_plist()
    _check(_filter_ids(dcpl) == [2, 1], f"/sparse filters {_filter_ids(dcpl)}")
    _check(int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_INCR, "/sparse alloc time")
    fill = np.zeros((), dtype="<f8")
    dcpl.get_fill_value(fill)
    _check(float(fill) == SPARSE_FILL, f"/sparse fill value {fill}")

    expected = {_origin(ci, cj) for ci, cj in written}
    stored = {
        tuple(int(x) for x in dsid.get_chunk_info(i).chunk_offset)
        for i in range(int(dsid.get_num_chunks()))
    }
    _check(stored == expected, f"/sparse stores chunks {sorted(stored)}, not {sorted(expected)}")
    for ci, cj in written:
        info = dsid.get_chunk_info_by_coord(_origin(ci, cj))
        _check(
            info.byte_offset is not None and int(info.size) > 0 and int(info.filter_mask) == 0,
            f"/sparse chunk {(ci, cj)} is not stored as written: {info}",
        )
        r0, r1, c0, c1 = chunk_bounds(ci, cj)
        corner = np.asarray(dset[r0 : r0 + 2, c0 : c0 + 2])
        _check(
            np.array_equal(corner, sparse_values(r0, min(r0 + 2, r1), c0, min(c0 + 2, c1))),
            f"/sparse values in chunk {(ci, cj)} do not follow {SPARSE_FORMULA}",
        )
        last = float(dset[r1 - 1, c1 - 1])
        _check(last == (r1 - 1) + (c1 - 1) * COL_SCALE, f"/sparse[{r1 - 1}, {c1 - 1}] = {last}")
    probe = first_unwritten_chunk(written)
    if probe is not None:
        _check(
            dsid.get_chunk_info_by_coord(_origin(*probe)).byte_offset is None,
            f"/sparse chunk {probe} should not be allocated",
        )
        r0, _, c0, _ = chunk_bounds(*probe)
        _check(float(dset[r0, c0]) == SPARSE_FILL, f"unwritten chunk {probe} does not read fill")


def _verify_bigchunk(f: h5py.File, spec: BigChunkSpec, stream: bytes) -> None:
    dset = f[spec.path]
    dsid = dset.id
    _check(tuple(dset.chunks) == spec.chunks, f"{spec.path} chunks {dset.chunks}")
    _check(int(dsid.get_num_chunks()) == 1, f"{spec.path} should store exactly one chunk")
    info = dsid.get_chunk_info_by_coord((0, 0))
    _check(
        info.byte_offset is not None
        and int(info.size) == len(stream)
        and int(info.filter_mask) == 0,
        f"{spec.path} chunk (0, 0) info {info} does not match the {len(stream)}-byte stream",
    )
    _check(int(dsid.get_storage_size()) == len(stream), f"{spec.path} storage size")
    mask, raw = dsid.read_direct_chunk((0, 0))
    _check(int(mask) == 0 and bytes(raw) == stream, f"{spec.path} stored bytes differ")
    head = zlib.decompressobj().decompress(raw, PIECE_BYTES)
    _check(
        head == np.full(PIECE_BYTES // 8, spec.value, dtype="<f8").tobytes(),
        f"{spec.path} stream does not decode to {spec.value}",
    )
    if spec.chunk_bytes <= 256 * _MIB:
        # End to end through HDF5's deflate filter (decodes the whole 128 MiB chunk once).
        last = spec.chunks[0] - 1
        _check(float(dset[last, last]) == spec.value, f"{spec.path} chunk value")
        _check(float(dset[spec.chunks[0], 0]) == 0.0, f"{spec.path} fill value")


def generate_sparse(ctx: FixtureContext) -> FixtureResult:
    """huge_sparse.h5: a 1.1 TB chunked dataset with a few written chunks, and two datasets
    holding one 128 MiB and one 2 GiB chunk."""
    written = pick_sparse_chunks(ctx.rng(SPARSE_NAME), ctx.profile.sparse_chunks)
    final = ctx.path(SPARSE_FILE)
    streams: dict[str, bytes] = {}
    with atomic_output(final) as partial:
        with h5py.File(partial, "w") as f:
            ctx.log(f"/sparse: writing {len(written)} chunks of {SPARSE_CHUNKS}")
            _write_sparse(f, written)
            for spec in BIG_CHUNKS:
                ctx.log(f"{spec.path}: streaming a {spec.chunk_bytes // _MIB} MiB chunk")
                streams[spec.name] = _write_bigchunk(f, spec)
        with h5py.File(partial, "r") as f:
            _verify_sparse(f, written)
            for spec in BIG_CHUNKS:
                _verify_bigchunk(f, spec, streams[spec.name])
        size = partial.stat().st_size
        _check(size < 64 * _MIB, f"{SPARSE_FILE} is {size} bytes; it should stay small")

    rows, cols = SPARSE_SHAPE
    info: dict[str, Any] = {
        "sparse": {
            "path": SPARSE_PATH,
            "shape": [rows, cols],
            "chunks": list(SPARSE_CHUNKS),
            "chunk_grid": list(sparse_grid()),
            "dtype": "float64",
            "fillvalue": SPARSE_FILL,
            "filters": [2, 1],
            "gzip_level": SPARSE_GZIP_LEVEL,
            "logical_bytes": rows * cols * 8,
            "chunk_bytes": SPARSE_CHUNKS[0] * SPARSE_CHUNKS[1] * 8,
            "written_chunks": [[ci, cj] for ci, cj in written],
            "formula": SPARSE_FORMULA,
        }
    }
    for spec in BIG_CHUNKS:
        info[spec.name] = {
            "path": spec.path,
            "shape": list(spec.shape),
            "chunks": list(spec.chunks),
            "dtype": "float64",
            "fillvalue": 0.0,
            "filters": [1],
            "gzip_level": BIGCHUNK_GZIP_LEVEL,
            "logical_bytes": spec.shape[0] * spec.shape[1] * 8,
            "chunk_bytes": spec.chunk_bytes,
            "stored_bytes": len(streams[spec.name]),
            "value": spec.value,
            "written_chunks": [[0, 0]],
        }
    return FixtureResult(SPARSE_NAME, files=[SPARSE_FILE], info=info)


def _verify_contig(f: h5py.File) -> None:
    for spec in CONTIG_DATASETS:
        dset = f[spec.path]
        dsid = dset.id
        dcpl = dsid.get_create_plist()
        _check(tuple(int(s) for s in dset.shape) == spec.shape, f"{spec.path} shape {dset.shape}")
        _check(dset.dtype == np.dtype(spec.dtype), f"{spec.path} dtype {dset.dtype}")
        _check(int(dcpl.get_layout()) == h5py.h5d.CONTIGUOUS, f"{spec.path} is not contiguous")
        _check(int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_LATE, f"{spec.path} alloc time")
        _check(int(dsid.get_storage_size()) == 0, f"{spec.path} has allocated storage")
        fill = np.zeros((), dtype=spec.dtype)
        dcpl.get_fill_value(fill)
        _check(fill.item() == spec.fill, f"{spec.path} fill value {fill}")
        first = tuple(0 for _ in spec.shape)
        middle = tuple(s // 2 for s in spec.shape)
        last = tuple(s - 1 for s in spec.shape)
        for index in (first, middle, last):
            value = np.asarray(dset[index]).item()
            _check(value == spec.fill, f"{spec.path}{list(index)} reads {value}")
        _check(int(dsid.get_storage_size()) == 0, f"{spec.path}: reading allocated storage")


def generate_contig(ctx: FixtureContext) -> FixtureResult:
    """huge_contig.h5: contiguous 100-400 GB datasets that are never written (storage 0)."""
    final = ctx.path(CONTIG_FILE)
    with atomic_output(final) as partial:
        with h5py.File(partial, "w") as f:
            for spec in CONTIG_DATASETS:
                ctx.log(f"{spec.path}: {human_bytes(spec.logical_bytes)} logical, unallocated")
                dcpl = make_dcpl(
                    None,
                    alloc_time=h5py.h5d.ALLOC_TIME_LATE,
                    fill_value=np.array(spec.fill, dtype=spec.dtype),
                )
                dcpl.set_obj_track_times(False)
                create_with_dcpl(f, spec.name, np.dtype(spec.dtype), spec.shape, dcpl)
        with h5py.File(partial, "r") as f:
            _verify_contig(f)
        size = partial.stat().st_size
        _check(size < _MIB, f"{CONTIG_FILE} is {size} bytes; it should stay tiny")

    info: dict[str, Any] = {
        spec.name: {
            "path": spec.path,
            "shape": list(spec.shape),
            "dtype": str(np.dtype(spec.dtype)),
            "fillvalue": spec.fill,
            "layout": "contiguous",
            "alloc_time": "late",
            "logical_bytes": spec.logical_bytes,
            "storage_bytes": 0,
        }
        for spec in CONTIG_DATASETS
    }
    return FixtureResult(CONTIG_NAME, files=[CONTIG_FILE], info=info)


STANDALONE: Final[dict[str, GeneratorFn]] = {
    SPARSE_NAME: generate_sparse,
    CONTIG_NAME: generate_contig,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Stand-alone runner: both fixtures, or those named with ``--fixture``."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--fixture", choices=sorted(STANDALONE), action="append")
    known, rest = pre.parse_known_args(argv)
    names: list[str] = known.fixture or list(STANDALONE)
    for name in dict.fromkeys(names):
        status = main_for(STANDALONE[name], rest)
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

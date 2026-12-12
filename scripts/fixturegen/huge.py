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
    ``/grid_1e10x1e6``: int64, shape ``(10**10, 10**6)`` (80 PB logical), chunks
    ``(1024, 1024)``, shuffle + gzip 1, fill value -1; the same 12 chunks in every profile (the
    four corners, the middle and its two neighbours, then five more, :data:`GRID_WRITTEN`), every
    written element holding ``row * 10**6 + col`` (at most ``10**16 - 1``, exact in int64). The
    file keeps h5py's default ``libver`` (earliest), so the chunk index is a version 1 B-tree:
    a Fixed Array index (``libver="latest"``) made a 190,858,942,357-byte sparse file and failed
    the write ("chunk index must be less than 2^32"); the apparent-size check below (< 64 MiB)
    catches that.
    ``/series_1e9`` (Milestone 4's 10**9-point column, created last so no earlier object or chunk
    moves): float64, shape ``(10**9,)``, chunks ``(2**19,)`` (4 MiB; 1,908 chunks, the last one
    partial), shuffle + Zstd 3, fill NaN; only the 16 chunks of :data:`SERIES_WRITTEN` are
    written, with the closed-form saw of :func:`series_values`. 4 MiB rather than 8 MiB chunks:
    a worker line scan of 8 MiB chunks at the 256 MiB session budget leaves 0.9 MiB of the
    worker's 38.4 MiB share, 4 MiB chunks leave 5.9 MiB; the 16 written chunks decode 64 MiB,
    more than the I/O thread's 48 MiB scan limit, so the column still takes the worker path.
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
import hdf5plugin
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

GRID_NAME: Final = "grid_1e10x1e6"
GRID_PATH: Final = "/grid_1e10x1e6"
GRID_SHAPE: Final = (10**10, 10**6)
GRID_CHUNKS: Final = (1024, 1024)
GRID_FILL: Final = -1
GRID_GZIP_LEVEL: Final = 1
#: ``value(row, col) = row * GRID_ROW_SCALE + col``.
GRID_ROW_SCALE: Final = 10**6
GRID_FORMULA: Final = "row * 10**6 + col"
#: Chunk-grid shape of ``/grid_1e10x1e6``: 9,765,625 full chunk rows (10**10 is a multiple of
#: 1024) and 977 chunk columns, the last one partial (576 columns).
GRID_CHUNK_GRID: Final = (
    -(-GRID_SHAPE[0] // GRID_CHUNKS[0]),
    -(-GRID_SHAPE[1] // GRID_CHUNKS[1]),
)
#: The chunks written into ``/grid_1e10x1e6``, in every profile: the four corners, the middle,
#: its neighbours below and to the right, then (1, 1), the one before the last corner, a chunk
#: near the start, one a third of the way down and one in the middle of the last chunk row.
GRID_WRITTEN: Final[tuple[tuple[int, int], ...]] = (
    (0, 0),
    (0, GRID_CHUNK_GRID[1] - 1),
    (GRID_CHUNK_GRID[0] - 1, 0),
    (GRID_CHUNK_GRID[0] - 1, GRID_CHUNK_GRID[1] - 1),
    (GRID_CHUNK_GRID[0] // 2, GRID_CHUNK_GRID[1] // 2),
    (GRID_CHUNK_GRID[0] // 2 + 1, GRID_CHUNK_GRID[1] // 2),
    (GRID_CHUNK_GRID[0] // 2, GRID_CHUNK_GRID[1] // 2 + 1),
    (1, 1),
    (GRID_CHUNK_GRID[0] - 2, GRID_CHUNK_GRID[1] - 2),
    (12_345, 17),
    (GRID_CHUNK_GRID[0] // 3, GRID_CHUNK_GRID[1] // 7),
    (GRID_CHUNK_GRID[0] - 1, GRID_CHUNK_GRID[1] // 2),
)
#: A chunk of ``/grid_1e10x1e6`` that is never written (it reads the fill value).
GRID_UNWRITTEN: Final = (2, 2)

SERIES_NAME: Final = "series_1e9"
SERIES_PATH: Final = "/series_1e9"
SERIES_ROWS: Final = 10**9
#: 2**19 float64 rows: 4 MiB decoded per chunk.
SERIES_CHUNK_ROWS: Final = 1 << 19
SERIES_CHUNK_BYTES: Final = SERIES_CHUNK_ROWS * 8
#: 1,908 chunks; the last one (1907) holds 182,784 rows.
SERIES_CHUNK_COUNT: Final = -(-SERIES_ROWS // SERIES_CHUNK_ROWS)
SERIES_ZSTD_LEVEL: Final = 3
#: The filter pipeline in order: shuffle, then Zstandard (hdf5plugin).
SERIES_FILTERS: Final = (2, int(hdf5plugin.Zstd.filter_id))  # 32015
#: The written chunks, the same in every profile: the first four, the last three (1907 is the
#: partial one) and nine spread between them, among them the run 953-956 around the middle.
# fmt: off
SERIES_WRITTEN: Final = (
    0, 1, 2, 3, 270, 424, 953, 954, 955, 956, 1190, 1466, 1568, 1904, 1906, 1907,
)
# fmt: on
#: A chunk of ``/series_1e9`` that is never written (it reads NaN).
SERIES_UNWRITTEN: Final = 4
#: The saw: ``(i % SERIES_SAW_PERIOD) - SERIES_SAW_OFFSET``, then the two spike rules.
SERIES_SAW_PERIOD: Final = 65_536
SERIES_SAW_OFFSET: Final = 32_768
SERIES_SPIKE_UP: Final = (1_000_003, 7, 1e6)  # (modulus, remainder, value)
SERIES_SPIKE_DOWN: Final = (999_983, 11, -1e6)
#: The two spike rules first hold together at i = 599,991,799,977, far beyond the column.
SERIES_FORMULA: Final = (
    "(i % 65536) - 32768; 1e6 where i % 1000003 == 7; -1e6 where i % 999983 == 11"
)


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


def grid_chunk_bounds(ci: int, cj: int) -> tuple[int, int, int, int]:
    """``(row0, row1, col0, col1)`` of chunk ``(ci, cj)`` of ``/grid_1e10x1e6``, clipped to its
    shape."""
    r0 = ci * GRID_CHUNKS[0]
    c0 = cj * GRID_CHUNKS[1]
    return (
        r0,
        min(r0 + GRID_CHUNKS[0], GRID_SHAPE[0]),
        c0,
        min(c0 + GRID_CHUNKS[1], GRID_SHAPE[1]),
    )


def grid_values(r0: int, r1: int, c0: int, c1: int) -> np.ndarray[Any, np.dtype[np.int64]]:
    """The values of ``/grid_1e10x1e6[r0:r1, c0:c1]`` wherever they were written."""
    rows = np.arange(r0, r1, dtype=np.int64) * GRID_ROW_SCALE
    return rows[:, None] + np.arange(c0, c1, dtype=np.int64)[None, :]


def series_chunk_bounds(chunk: int) -> tuple[int, int]:
    """``(row0, row1)`` of chunk ``chunk`` of ``/series_1e9``, clipped to its length."""
    r0 = chunk * SERIES_CHUNK_ROWS
    return r0, min(r0 + SERIES_CHUNK_ROWS, SERIES_ROWS)


def series_values(r0: int, r1: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The values of ``/series_1e9[r0:r1]`` wherever they were written: the saw
    ``(i % 65,536) - 32,768``, ``1e6`` where ``i % 1,000,003 == 7`` and ``-1e6`` where
    ``i % 999,983 == 11`` (the two never coincide below 10**9). Every value is an integer,
    exact in float64."""
    rows = np.arange(r0, r1, dtype=np.int64)
    values = (rows % SERIES_SAW_PERIOD).astype(np.float64) - float(SERIES_SAW_OFFSET)
    for modulus, remainder, value in (SERIES_SPIKE_UP, SERIES_SPIKE_DOWN):
        values[rows % modulus == remainder] = value
    return values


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


def _write_grid(f: h5py.File) -> None:
    dset = f.create_dataset(
        GRID_PATH,
        shape=GRID_SHAPE,
        dtype="<i8",
        chunks=GRID_CHUNKS,
        shuffle=True,
        compression="gzip",
        compression_opts=GRID_GZIP_LEVEL,
        fillvalue=GRID_FILL,
        track_times=False,
    )
    for ci, cj in GRID_WRITTEN:
        r0, r1, c0, c1 = grid_chunk_bounds(ci, cj)
        dset[r0:r1, c0:c1] = grid_values(r0, r1, c0, c1)


def _write_series(f: h5py.File) -> None:
    dset = f.create_dataset(
        SERIES_PATH,
        shape=(SERIES_ROWS,),
        dtype="<f8",
        chunks=(SERIES_CHUNK_ROWS,),
        shuffle=True,
        fillvalue=np.nan,
        track_times=False,
        **hdf5plugin.Zstd(clevel=SERIES_ZSTD_LEVEL),
    )
    for chunk in SERIES_WRITTEN:
        r0, r1 = series_chunk_bounds(chunk)
        dset[r0:r1] = series_values(r0, r1)  # one whole chunk (4 MiB) at a time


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


def _verify_grid(f: h5py.File) -> None:
    dset = f[GRID_PATH]
    dsid = dset.id
    _check(tuple(int(s) for s in dset.shape) == GRID_SHAPE, f"{GRID_PATH} shape {dset.shape}")
    _check(dset.dtype == np.dtype("<i8"), f"{GRID_PATH} dtype {dset.dtype}")
    _check(tuple(dset.chunks) == GRID_CHUNKS, f"{GRID_PATH} chunks {dset.chunks}")
    dcpl = dsid.get_create_plist()
    _check(_filter_ids(dcpl) == [2, 1], f"{GRID_PATH} filters {_filter_ids(dcpl)}")
    _check(int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_INCR, f"{GRID_PATH} alloc time")
    fill = np.zeros((), dtype="<i8")
    dcpl.get_fill_value(fill)
    _check(int(fill) == GRID_FILL, f"{GRID_PATH} fill value {fill}")
    expected = {(ci * GRID_CHUNKS[0], cj * GRID_CHUNKS[1]) for ci, cj in GRID_WRITTEN}
    stored = {
        tuple(int(x) for x in dsid.get_chunk_info(i).chunk_offset)
        for i in range(int(dsid.get_num_chunks()))
    }
    _check(stored == expected, f"{GRID_PATH} stores chunks {sorted(stored)}")
    for ci, cj in GRID_WRITTEN:
        chunk = dsid.get_chunk_info_by_coord((ci * GRID_CHUNKS[0], cj * GRID_CHUNKS[1]))
        _check(
            chunk.byte_offset is not None and int(chunk.size) > 0 and int(chunk.filter_mask) == 0,
            f"{GRID_PATH} chunk {(ci, cj)} is not stored as written: {chunk}",
        )
    # Values of the corners and the middle (each read decodes a whole 8 MiB chunk, about 10 ms;
    # tests/fixturegen/test_huge.py reads every written chunk): their first and last row.
    for ci, cj in GRID_WRITTEN[:5]:
        r0, r1, c0, c1 = grid_chunk_bounds(ci, cj)
        step = max(1, r1 - r0 - 1)
        window = np.asarray(dset[r0:r1:step, c0:c1])
        want = grid_values(r0, r1, c0, c1)[::step]
        _check(
            np.array_equal(window, want),
            f"{GRID_PATH} values in chunk {(ci, cj)} do not follow {GRID_FORMULA}",
        )
    probe = grid_chunk_bounds(*GRID_UNWRITTEN)
    _check(GRID_UNWRITTEN not in GRID_WRITTEN, f"{GRID_PATH}: {GRID_UNWRITTEN} is written")
    _check(
        dsid.get_chunk_info_by_coord((probe[0], probe[2])).byte_offset is None,
        f"{GRID_PATH} chunk {GRID_UNWRITTEN} should not be allocated",
    )
    _check(int(dset[probe[0], probe[2]]) == GRID_FILL, f"{GRID_PATH}: unwritten chunk value")


def _verify_series(f: h5py.File) -> None:
    dset = f[SERIES_PATH]
    dsid = dset.id
    _check(tuple(int(s) for s in dset.shape) == (SERIES_ROWS,), f"{SERIES_PATH} shape")
    _check(dset.dtype == np.dtype("<f8"), f"{SERIES_PATH} dtype {dset.dtype}")
    _check(tuple(dset.chunks) == (SERIES_CHUNK_ROWS,), f"{SERIES_PATH} chunks {dset.chunks}")
    _check(dset.maxshape == (SERIES_ROWS,), f"{SERIES_PATH} maxshape {dset.maxshape}")
    dcpl = dsid.get_create_plist()
    ids = _filter_ids(dcpl)
    _check(ids == list(SERIES_FILTERS), f"{SERIES_PATH} filters {ids}")
    _check(int(dcpl.get_alloc_time()) == h5py.h5d.ALLOC_TIME_INCR, f"{SERIES_PATH} alloc time")
    fill = np.zeros((), dtype="<f8")
    dcpl.get_fill_value(fill)
    _check(bool(np.isnan(fill)), f"{SERIES_PATH} fill value {fill}")
    expected = {(chunk * SERIES_CHUNK_ROWS,) for chunk in SERIES_WRITTEN}
    stored = {
        tuple(int(x) for x in dsid.get_chunk_info(i).chunk_offset)
        for i in range(int(dsid.get_num_chunks()))
    }
    _check(stored == expected, f"{SERIES_PATH} stores chunks {sorted(stored)}")
    for chunk in SERIES_WRITTEN:
        info = dsid.get_chunk_info_by_coord((chunk * SERIES_CHUNK_ROWS,))
        _check(
            info.byte_offset is not None and int(info.size) > 0 and int(info.filter_mask) == 0,
            f"{SERIES_PATH} chunk {chunk} is not stored as written: {info}",
        )
    # Values of the first, a middle and the last (partial) chunk; each read decodes one 4 MiB
    # chunk (tests/fixturegen/test_huge.py reads every written chunk whole).
    for chunk in (SERIES_WRITTEN[0], SERIES_WRITTEN[len(SERIES_WRITTEN) // 2], SERIES_WRITTEN[-1]):
        r0, r1 = series_chunk_bounds(chunk)
        got = np.asarray(dset[r0:r1])
        _check(
            np.array_equal(got, series_values(r0, r1)),
            f"{SERIES_PATH} values in chunk {chunk} do not follow {SERIES_FORMULA}",
        )
    _check(SERIES_UNWRITTEN not in SERIES_WRITTEN, f"{SERIES_PATH}: {SERIES_UNWRITTEN} is written")
    probe = series_chunk_bounds(SERIES_UNWRITTEN)
    _check(
        dsid.get_chunk_info_by_coord((probe[0],)).byte_offset is None,
        f"{SERIES_PATH} chunk {SERIES_UNWRITTEN} should not be allocated",
    )
    _check(bool(np.isnan(dset[probe[0]])), f"{SERIES_PATH}: unwritten chunk value")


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
    """huge_sparse.h5: a 1.1 TB chunked dataset with a few written chunks, two datasets
    holding one 128 MiB and one 2 GiB chunk, a 10**10 x 10**6 int64 grid with 12 written
    chunks and a 10**9-point float64 column with 16 written chunks."""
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
            ctx.log(f"{GRID_PATH}: writing {len(GRID_WRITTEN)} chunks of {GRID_CHUNKS}")
            _write_grid(f)
            # Last, so that no object or chunk written above moves.
            ctx.log(f"{SERIES_PATH}: writing {len(SERIES_WRITTEN)} chunks of {SERIES_CHUNK_ROWS}")
            _write_series(f)
        with h5py.File(partial, "r") as f:
            _verify_sparse(f, written)
            for spec in BIG_CHUNKS:
                _verify_bigchunk(f, spec, streams[spec.name])
            _verify_grid(f)
            _verify_series(f)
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
    info[GRID_NAME] = {
        "path": GRID_PATH,
        "shape": list(GRID_SHAPE),
        "chunks": list(GRID_CHUNKS),
        "chunk_grid": list(GRID_CHUNK_GRID),
        "dtype": "int64",
        "fillvalue": GRID_FILL,
        "filters": [2, 1],
        "gzip_level": GRID_GZIP_LEVEL,
        "logical_bytes": GRID_SHAPE[0] * GRID_SHAPE[1] * 8,
        "chunk_bytes": GRID_CHUNKS[0] * GRID_CHUNKS[1] * 8,
        "written_chunks": [[ci, cj] for ci, cj in GRID_WRITTEN],
        "unwritten_chunk": list(GRID_UNWRITTEN),
        "formula": GRID_FORMULA,
        "chunk_index": "v1 B-tree (default libver)",
    }
    info[SERIES_NAME] = {
        "path": SERIES_PATH,
        "shape": [SERIES_ROWS],
        "chunks": [SERIES_CHUNK_ROWS],
        "chunk_grid": [SERIES_CHUNK_COUNT],
        "dtype": "float64",
        # A string: JSON has no NaN (json.dumps would write the non-standard token NaN).
        "fillvalue": "nan",
        "filters": list(SERIES_FILTERS),
        "zstd_level": SERIES_ZSTD_LEVEL,
        "logical_bytes": SERIES_ROWS * 8,
        "chunk_bytes": SERIES_CHUNK_BYTES,
        # Chunk indices along the only axis (chunk c holds rows [c * 2**19, (c + 1) * 2**19)).
        "written_chunks": list(SERIES_WRITTEN),
        "unwritten_chunk": SERIES_UNWRITTEN,
        "formula": SERIES_FORMULA,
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

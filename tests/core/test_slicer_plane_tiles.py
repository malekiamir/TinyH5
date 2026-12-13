"""``Slicer.plane_tiles`` and ``PlaneTiles`` (Milestone 5a contract 4.1.3, 8.1.1).

For one 2-D plane of a dataset, ``plane_tiles`` says which tiles (the plane's part of each
chunk) hold data, from metadata only:

* ``/sparse`` and ``/grid_1e10x1e6`` list exactly the manifest's written chunks (also
  transposed); ``/images/large`` is fully written (no listing: all 16 tiles count);
  ``/images/gray``, ``/layouts/contiguous`` and the compact layout are unchunked and allocated;
  ``/contig_2d_400g`` is unallocated and constant at its fill value;
* a chunk spanning several planes of a stack counts as written for each plane it covers; the
  colour dimension of an RGB image unites its channel chunks;
* ``decode_bytes`` and ``tiles_in`` equal brute force (unchunked: the box's bytes), also on a
  seeded property test over random chunked datasets;
* virtual datasets, external raw storage, SWMR files and unwritten tiles without a usable fill
  value give ``None``;
* nothing is read (runtime guard), and the chunk listing is walked once per file generation,
  shared with ``fill_runs`` and reads;
* the record's checks, pickling and ``check_plain``.
"""

from __future__ import annotations

import math
import pickle
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore, property_trials
from tests.core.test_filehandle import CRASHED_SWMR_WRITER
from tests.core.test_slicer_fill_runs import (
    guard_unchanged,
    guarded_calls,
    spy_listings,
)
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import NotADatasetError, SelectionError, TinyH5Error
from tinyh5.core.filehandle import open_file
from tinyh5.core.slicer import PlaneTiles, ReadRequest, Slicer
from tinyh5.core.util import MiB, ceil_div

type Tile = tuple[int, int]


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def huge_contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


# ------------------------------------------------------------------------------ helpers
def check_record(tiles: PlaneTiles) -> None:
    """Invariants every record keeps."""
    for name in ("rows", "cols", "tile_rows", "tile_cols", "chunk_bytes", "item_bytes"):
        assert type(getattr(tiles, name)) is int, name
    assert type(tiles.allocated) is bool
    assert tiles.item_bytes >= 1
    if tiles.layout == "chunked":
        assert tiles.tile_rows >= 1
        assert tiles.tile_cols >= 1
        assert tiles.allocated
    else:
        assert (tiles.tile_rows, tiles.tile_cols, tiles.chunk_bytes) == (0, 0, 0)
        assert tiles.written is None
    if tiles.written is not None:
        w = tiles.written
        assert w.dtype == np.int64
        assert w.ndim == 2
        assert w.shape[1] == 2
        assert w.flags.c_contiguous
        assert not w.flags.writeable
        pairs = [tuple(p) for p in w.tolist()]
        assert pairs == sorted(set(pairs))
    assert tiles.fill is None or isinstance(tiles.fill, np.generic)


def all_tiles(tiles: PlaneTiles) -> set[Tile]:
    nr, nc = ceil_div(tiles.rows, tiles.tile_rows), ceil_div(tiles.cols, tiles.tile_cols)
    return {(r, c) for r in range(nr) for c in range(nc)}


def brute_tiles_in(
    written: Iterable[Tile], tiles: PlaneTiles, box: tuple[int, int, int, int]
) -> list[Tile]:
    r0, r1, c0, c1 = box
    lo_r, hi_r = min(max(r0, 0), tiles.rows), min(max(r1, 0), tiles.rows)
    lo_c, hi_c = min(max(c0, 0), tiles.cols), min(max(c1, 0), tiles.cols)
    if hi_r <= lo_r or hi_c <= lo_c:
        return []
    th, tw = tiles.tile_rows, tiles.tile_cols
    return sorted(
        (r, c)
        for r, c in written
        if r * th < hi_r and (r + 1) * th > lo_r and c * tw < hi_c and (c + 1) * tw > lo_c
    )


def random_boxes(rng: np.random.Generator, rows: int, cols: int, n: int) -> list[Any]:
    boxes: list[tuple[int, int, int, int]] = [
        (0, rows, 0, cols),
        (-5, rows + 5, -5, cols + 5),
        (rows, rows + 3, 0, cols),
        (3, 3, 0, cols),
        (5, 2, 0, cols),
    ]
    for _ in range(n):
        a, b = sorted(int(v) for v in rng.integers(-3, rows + 4, size=2))
        c, d = sorted(int(v) for v in rng.integers(-3, cols + 4, size=2))
        boxes.append((a, b, c, d))
    return boxes


def check_boxes(
    tiles: PlaneTiles, written: set[Tile], rng: np.random.Generator, n: int = 20
) -> None:
    for box in random_boxes(rng, tiles.rows, tiles.cols, n):
        expected = brute_tiles_in(written, tiles, box)
        got = tiles.tiles_in(*box)
        assert got.dtype == np.int64
        assert got.ndim == 2
        assert got.shape[1] == 2
        assert [tuple(t) for t in got.tolist()] == expected, box
        assert tiles.decode_bytes(*box) == len(expected) * tiles.chunk_bytes, box


def manifest_tiles(record: dict[str, Any], *, transpose: bool = False) -> list[Tile]:
    pairs = [(int(c[0]), int(c[1])) for c in record["written_chunks"]]
    if transpose:
        pairs = [(c, r) for r, c in pairs]
    return sorted(pairs)


# ---------------------------------------------------------------------- listed fixtures
@pytest.mark.parametrize("name", ["sparse", "grid_1e10x1e6"])
@pytest.mark.parametrize("transpose", [False, True])
def test_listed_planes_hold_the_manifest_chunks(
    fixtures: FixtureStore, huge_sparse: Path, slicer: Slicer, name: str, *, transpose: bool
) -> None:
    record = fixtures.info("huge_sparse")[name]
    shape = tuple(record["shape"])
    chunks = tuple(record["chunks"])
    dims = (1, 0) if transpose else (0, 1)
    with open_file(huge_sparse, slicer.budget) as handle, guard_unchanged():
        tiles = slicer.plane_tiles(handle, f"/{name}", dims=dims, index=(0, 0))
        assert tiles is not None
        check_record(tiles)
        assert (tiles.rows, tiles.cols) == (shape[dims[0]], shape[dims[1]])
        assert (tiles.tile_rows, tiles.tile_cols) == (chunks[dims[0]], chunks[dims[1]])
        assert tiles.layout == "chunked"
        assert tiles.chunk_bytes == record["chunk_bytes"]
        assert tiles.item_bytes == 8
        assert tiles.fill == record["fillvalue"]
        assert not tiles.constant()
        assert tiles.written is not None
        expected = manifest_tiles(record, transpose=transpose)
        assert [tuple(t) for t in tiles.written.tolist()] == expected
        assert tiles.decode_bytes(0, tiles.rows, 0, tiles.cols) == 12 * 8 * MiB
        check_boxes(tiles, set(expected), np.random.default_rng(31))
        # Boxes around each written tile.
        th, tw = tiles.tile_rows, tiles.tile_cols
        for r, c in expected:
            assert tiles.tiles_in(r * th, (r + 1) * th, c * tw, (c + 1) * tw).tolist() == [[r, c]]
            assert tiles.tiles_in(r * th - 1, r * th, c * tw, c * tw + 1).tolist() == [
                t for t in [[r - 1, c]] if tuple(t) in set(expected)
            ]


def test_index_entries_of_the_plane_dims_are_ignored(huge_sparse: Path, slicer: Slicer) -> None:
    with open_file(huge_sparse, slicer.budget) as handle, guard_unchanged():
        a = slicer.plane_tiles(handle, "/sparse", dims=(0, 1), index=(0, 0))
        b = slicer.plane_tiles(handle, "/sparse", dims=(0, 1), index=(1_049_075, -1))
        c = slicer.plane_tiles(handle, "/sparse", dims=(-2, -1), index=(5, 5))
    assert a is not None
    assert b is not None
    assert c is not None
    assert a.written is not None
    assert b.written is not None
    assert c.written is not None
    assert a.written.tolist() == b.written.tolist() == c.written.tolist()


def test_fully_written_image_counts_every_tile(zoo: Path, slicer: Slicer) -> None:
    with open_file(zoo, slicer.budget) as handle, guard_unchanged():
        tiles = slicer.plane_tiles(handle, "/images/large", dims=(0, 1), index=(0, 0))
    assert tiles is not None
    check_record(tiles)
    assert tiles.written is None  # not listed: every chunk holds data
    assert (tiles.rows, tiles.cols, tiles.tile_rows, tiles.tile_cols) == (2048, 2048, 512, 512)
    every = all_tiles(tiles)
    assert len(every) == 16
    assert [tuple(t) for t in tiles.tiles_in(0, 2048, 0, 2048).tolist()] == sorted(every)
    assert tiles.decode_bytes(0, 2048, 0, 2048) == 16 * 512 * 512
    assert not tiles.constant()
    check_boxes(tiles, every, np.random.default_rng(32))


@pytest.mark.parametrize(
    ("path", "dims", "index", "channel_dim", "rows", "cols", "item_bytes", "layout"),
    [
        ("/images/gray", (0, 1), (0, 0), None, 512, 512, 1, "contiguous"),
        ("/layouts/contiguous", (0, 1), (0, 0), None, 100, 100, 8, "contiguous"),
        ("/layouts/compact", (0, 1), (0, 0), None, 4, 5, 4, "compact"),
        ("/images/rgb", (0, 1), (0, 0, 0), 2, 256, 256, 3, "contiguous"),
        ("/images/stack", (1, 2), (7, 0, 0), None, 256, 256, 2, "contiguous"),
    ],
)
def test_unchunked_planes_are_one_allocated_tile(  # noqa: PLR0917  (pytest parameters)
    zoo: Path,
    slicer: Slicer,
    path: str,
    dims: tuple[int, int],
    index: tuple[int, ...],
    channel_dim: int | None,
    rows: int,
    cols: int,
    item_bytes: int,
    layout: str,
) -> None:
    with open_file(zoo, slicer.budget) as handle, guard_unchanged():
        tiles = slicer.plane_tiles(handle, path, dims=dims, index=index, channel_dim=channel_dim)
    assert tiles is not None
    check_record(tiles)
    assert (tiles.rows, tiles.cols, tiles.item_bytes, tiles.layout) == (
        rows,
        cols,
        item_bytes,
        layout,
    )
    assert tiles.allocated
    assert not tiles.constant()
    rng = np.random.default_rng(33)
    for r0, r1, c0, c1 in random_boxes(rng, rows, cols, 30):
        lo_r, hi_r = min(max(r0, 0), rows), min(max(r1, 0), rows)
        lo_c, hi_c = min(max(c0, 0), cols), min(max(c1, 0), cols)
        area = max(0, hi_r - lo_r) * max(0, hi_c - lo_c)
        assert tiles.decode_bytes(r0, r1, c0, c1) == area * item_bytes  # the box's bytes
        expected = [[0, 0]] if area else []
        assert tiles.tiles_in(r0, r1, c0, c1).tolist() == expected


def test_unallocated_contiguous_plane_is_constant(huge_contig: Path, slicer: Slicer) -> None:
    with open_file(huge_contig, slicer.budget) as handle, guard_unchanged():
        tiles = slicer.plane_tiles(handle, "/contig_2d_400g", dims=(0, 1), index=(0, 0))
        transposed = slicer.plane_tiles(handle, "/contig_2d_400g", dims=(1, 0), index=(0, 0))
    assert tiles is not None
    assert transposed is not None
    check_record(tiles)
    assert (tiles.rows, tiles.cols) == (1_000_000, 50_000)
    assert (transposed.rows, transposed.cols) == (50_000, 1_000_000)
    assert not tiles.allocated
    assert tiles.constant()
    assert tiles.fill == -2.0
    assert tiles.decode_bytes(0, 10**6, 0, 50_000) == 0
    assert tiles.tiles_in(0, 10**6, 0, 50_000).shape == (0, 2)


# ---------------------------------------------------------------------- stacks and RGB
def test_a_chunk_spanning_planes_counts_for_each(tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "stack.h5"
    shape, chunks = (13, 40, 50), (4, 16, 16)
    written = {(0, 0, 0), (0, 2, 3), (1, 1, 1), (3, 0, 3), (3, 2, 0)}
    with h5py.File(path, "w") as f:
        d = f.create_dataset("s", shape=shape, chunks=chunks, dtype="<i2", fillvalue=-7)
        for c in written:
            d[tuple(ci * ce for ci, ce in zip(c, chunks, strict=True))] = 1
    with open_file(path, slicer.budget) as handle, guard_unchanged():
        for k in range(shape[0]):
            tiles = slicer.plane_tiles(handle, "/s", dims=(1, 2), index=(k, 0, 0))
            assert tiles is not None
            check_record(tiles)
            assert tiles.written is not None
            expected = sorted((r, c) for z, r, c in written if z == k // 4)
            assert [tuple(t) for t in tiles.written.tolist()] == expected, k
            assert tiles.fill == -7
            assert tiles.chunk_bytes == 4 * 16 * 16 * 2
            assert tiles.item_bytes == 2
            assert tiles.constant() is (not expected)
        # A plane across the stack: rows along dimension 0, columns along 2, at row 20.
        across = slicer.plane_tiles(handle, "/s", dims=(0, 2), index=(0, 20, 0))
        assert across is not None
        assert across.written is not None
        assert [tuple(t) for t in across.written.tolist()] == sorted(
            (z, c) for z, r, c in written if r == 20 // 16
        )


def test_rgb_channel_dimension_unites_channel_chunks(tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "rgb.h5"
    with h5py.File(path, "w") as f:
        split = f.create_dataset("split", shape=(64, 80, 3), chunks=(16, 16, 1), dtype="u1")
        split[0:16, 0:16, 0] = 1  # tile (0, 0): channel 0 only
        split[16:32, 32:48, 1] = 2  # tile (1, 2): channel 1 only
        split[48:64, 64:80, :] = 3  # tile (3, 4): every channel
        whole = f.create_dataset("whole", shape=(64, 80, 4), chunks=(32, 32, 4), dtype="u1")
        whole[40, 70, :] = 5
    with open_file(path, slicer.budget) as handle, guard_unchanged():
        rgb = slicer.plane_tiles(handle, "/split", dims=(0, 1), index=(0, 0, 0), channel_dim=2)
        red = slicer.plane_tiles(handle, "/split", dims=(0, 1), index=(0, 0, 0))
        green = slicer.plane_tiles(handle, "/split", dims=(0, 1), index=(0, 0, 1))
        rgba = slicer.plane_tiles(handle, "/whole", dims=(0, 1), index=(0, 0, 3), channel_dim=-1)
    assert rgb is not None
    assert red is not None
    assert green is not None
    assert rgba is not None
    for tiles in (rgb, red, green, rgba):
        check_record(tiles)
    assert rgb.written is not None
    assert red.written is not None
    assert green.written is not None
    assert rgb.written.tolist() == [[0, 0], [1, 2], [3, 4]]
    assert (rgb.chunk_bytes, rgb.item_bytes) == (16 * 16 * 3, 3)
    assert red.written.tolist() == [[0, 0], [3, 4]]
    assert green.written.tolist() == [[1, 2], [3, 4]]
    assert (red.chunk_bytes, red.item_bytes) == (16 * 16, 1)
    assert rgba.written is not None
    assert rgba.written.tolist() == [[1, 2]]
    assert (rgba.chunk_bytes, rgba.item_bytes) == (32 * 32 * 4, 4)
    assert rgb.decode_bytes(0, 64, 0, 80) == 3 * 16 * 16 * 3


# ------------------------------------------------------------------------- None answers
def test_virtual_external_and_swmr_planes_give_none(
    zoo: Path, tmp_path: Path, slicer: Slicer
) -> None:
    budget = slicer.budget
    with open_file(zoo, budget) as handle, guard_unchanged():
        for path in ("/vds/good", "/vds/missing"):
            assert slicer.plane_tiles(handle, path, dims=(0, 1), index=(0, 0)) is None
        assert slicer.info(handle, "/layouts/external_raw").external_files
        assert (
            slicer.plane_tiles(handle, "/layouts/external_raw", dims=(0, 1), index=(0, 0)) is None
        )
    swmr = tmp_path / "swmr.h5"
    with h5py.File(swmr, "w", libver="latest") as f:
        f.create_dataset("unalloc", shape=(100, 20), dtype="<f8", fillvalue=3.0)
        grow = f.create_dataset(
            "grow", shape=(64, 8), maxshape=(None, 8), chunks=(8, 8), dtype="<f8"
        )
        grow[:8] = 1.0
    with open_file(swmr, budget) as handle:  # not yet in SWMR mode: records
        assert slicer.plane_tiles(handle, "/unalloc", dims=(0, 1), index=(0, 0)) is not None
        assert slicer.plane_tiles(handle, "/grow", dims=(0, 1), index=(0, 0)) is not None
    subprocess.run([sys.executable, "-c", CRASHED_SWMR_WRITER, str(swmr)], check=True, timeout=60)
    swmr_slicer = Slicer(budget)
    try:
        with open_file(swmr, budget) as handle, guard_unchanged():
            assert handle.is_swmr
            for path in ("/unalloc", "/grow"):
                assert swmr_slicer.plane_tiles(handle, path, dims=(0, 1), index=(0, 0)) is None
    finally:
        swmr_slicer.close()


def test_unwritten_tiles_without_a_usable_fill_give_none(tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "fills.h5"
    with h5py.File(path, "w") as f:
        never = f.create_dataset(
            "never", shape=(64, 16), chunks=(8, 8), dtype="<f8", fillvalue=2.0, fill_time="never"
        )
        never[:, 0:8] = 1.0  # tile column 0 written, tile column 1 not
        full = f.create_dataset(
            "never_full", shape=(16, 16), chunks=(8, 8), dtype="<f8", fill_time="never"
        )
        full[...] = 1.0
        stack = f.create_dataset(
            "never_stack", shape=(2, 8, 8), chunks=(1, 8, 8), dtype="<f8", fill_time="never"
        )
        stack[1] = 1.0  # plane 1 written, plane 0 not
        f.create_dataset("never_unalloc", shape=(100, 10), dtype="<f8", fill_time="never")
    with open_file(path, slicer.budget) as handle, guard_unchanged():
        assert slicer.plane_tiles(handle, "/never", dims=(0, 1), index=(0, 0)) is None
        full_tiles = slicer.plane_tiles(handle, "/never_full", dims=(0, 1), index=(0, 0))
        assert full_tiles is not None
        assert full_tiles.fill is None
        assert slicer.plane_tiles(handle, "/never_stack", dims=(1, 2), index=(0, 0, 0)) is None
        written = slicer.plane_tiles(handle, "/never_stack", dims=(1, 2), index=(1, 0, 0))
        assert written is not None
        assert written.written is not None
        assert written.written.tolist() == [[0, 0]]
        assert not written.constant()
        assert slicer.plane_tiles(handle, "/never_unalloc", dims=(0, 1), index=(0, 0)) is None


def test_bad_planes_raise(zoo: Path, tmp_path: Path, slicer: Slicer) -> None:
    path = tmp_path / "odd.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("null", data=h5py.Empty("<f8"))
        f.create_dataset("scalar", data=1.0)
        f.create_dataset("one", data=np.arange(5.0))
        f.create_dataset("cube", data=np.zeros((2, 3, 4)))
        f.create_dataset("empty", shape=(0, 5), maxshape=(None, 5), chunks=(4, 5), dtype="<f8")
        f.create_group("group")
    with open_file(path, slicer.budget) as handle, guard_unchanged():
        for name in ("null", "scalar", "one"):
            with pytest.raises(SelectionError):
                slicer.plane_tiles(handle, f"/{name}", dims=(0, 1), index=(0, 0))
        bad: list[dict[str, Any]] = [
            {"dims": (0, 0), "index": (0, 0, 0)},
            {"dims": (0, 3), "index": (0, 0, 0)},
            {"dims": (0,), "index": (0, 0, 0)},
            {"dims": (0, 1.0), "index": (0, 0, 0)},
            {"dims": (0, 1), "index": (0, 0)},
            {"dims": (0, 1), "index": (0, 0, 4)},
            {"dims": (0, 1), "index": (0, 0, 1.5)},
            {"dims": (0, 1), "index": [0, 0, True]},
            {"dims": (0, 1), "index": (0, 0, 0), "channel_dim": 1},
            {"dims": (0, 1), "index": (0, 0, 0), "channel_dim": 5},
        ]
        for kwargs in bad:
            with pytest.raises(SelectionError):
                slicer.plane_tiles(handle, "/cube", **kwargs)
        assert slicer.plane_tiles(handle, "/cube", dims=(2, 0), index=(0, -3, 0)) is not None
        with pytest.raises(NotADatasetError):
            slicer.plane_tiles(handle, "/group", dims=(0, 1), index=(0, 0))
        empty = slicer.plane_tiles(handle, "/empty", dims=(0, 1), index=(0, 0))
        assert empty is not None
        assert empty.written is not None
        assert len(empty.written) == 0
        assert empty.decode_bytes(0, 1, 0, 1) == 0
    with pytest.raises(TinyH5Error, match="closed"):  # as every read of a closed handle
        slicer.plane_tiles(handle, "/cube", dims=(0, 1), index=(0, 0, 0))


# ------------------------------------------------------------------------- the listing
def test_the_listing_is_shared_with_fill_runs_and_reads(
    huge_sparse: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = spy_listings(monkeypatch)
    slicer = Slicer(budget)
    try:
        with open_file(huge_sparse, budget) as handle:
            before = guarded_calls()
            for dims in ((0, 1), (1, 0)):
                assert slicer.plane_tiles(handle, "/sparse", dims=dims, index=(0, 0)) is not None
            assert counts["/sparse"] == {"chunk_iter": 1}
            assert slicer.fill_runs(handle, "/sparse", axis=0, index=(0, 65_686)) is not None
            assert counts["/sparse"] == {"chunk_iter": 1}
            assert guarded_calls() == before  # metadata only
            handle.refresh()  # a new generation lists once more
            slicer.plane_tiles(handle, "/sparse", dims=(0, 1), index=(0, 0))
            slicer.plane_tiles(handle, "/sparse", dims=(0, 1), index=(0, 0))
            assert counts["/sparse"] == {"chunk_iter": 2}
    finally:
        slicer.close()
    counts.clear()
    slicer = Slicer(budget)
    try:  # a read lists the chunks first; plane_tiles reuses them
        with open_file(huge_sparse, budget) as handle:
            request = ReadRequest("/grid_1e10x1e6", (slice(2048, 2050), slice(2048, 2051)))
            with slicer.read(handle, request) as result:
                assert result.fill_blocks == result.plan_blocks == 1
            assert counts["/grid_1e10x1e6"] == {"chunk_iter": 1}
            tiles = slicer.plane_tiles(handle, "/grid_1e10x1e6", dims=(0, 1), index=(0, 0))
            assert tiles is not None
            assert tiles.written is not None
            assert counts["/grid_1e10x1e6"] == {"chunk_iter": 1}
    finally:
        slicer.close()


# ---------------------------------------------------------------------- property test
@dataclass(frozen=True)
class _Case:
    name: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    written: frozenset[tuple[int, ...]]
    never: bool


def _make_cases(path: Path, trials: int, seed: int) -> list[_Case]:
    rng = np.random.default_rng(seed)
    cases: list[_Case] = []
    with h5py.File(path, "w") as f:
        for t in range(trials):
            ndim = int(rng.integers(2, 5))
            top = {2: 60, 3: 14, 4: 7}[ndim]
            shape = tuple(int(rng.integers(1, top + 1)) for _ in range(ndim))
            chunks = tuple(int(rng.integers(1, s + 1)) for s in shape)
            grid = tuple(ceil_div(s, c) for s, c in zip(shape, chunks, strict=True))
            every = [tuple(int(v) for v in c) for c in np.ndindex(*grid)]
            variant = int(rng.integers(0, 6))
            never = variant == 0
            if variant == 1:
                chosen = set(every)
            elif variant == 2:
                chosen = set()
            else:
                count = int(rng.integers(0, len(every) + 1))
                picks = rng.choice(len(every), size=count, replace=False)
                chosen = {every[int(i)] for i in picks}
            d = f.create_dataset(
                f"d{t}",
                shape=shape,
                chunks=chunks,
                dtype="<i4",
                fillvalue=int(rng.integers(-9, 9)),
                fill_time="never" if never else "ifset",
            )
            for c in sorted(chosen):
                d[tuple(ci * ce for ci, ce in zip(c, chunks, strict=True))] = 1
            cases.append(_Case(f"d{t}", shape, chunks, frozenset(chosen), never))
    return cases


def test_property_tiles_equal_the_written_chunks(tmp_path: Path, budget: MemoryBudget) -> None:
    trials = property_trials()
    path = tmp_path / "random_planes.h5"
    cases = _make_cases(path, trials, seed=521)
    rng = np.random.default_rng(522)
    outcomes: set[str] = set()
    slicer = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            before = guarded_calls()
            for case in cases:
                ndim = len(case.shape)
                grid = tuple(ceil_div(s, c) for s, c in zip(case.shape, case.chunks, strict=True))
                for _ in range(3):
                    rd, cd = (int(d) for d in rng.choice(ndim, size=2, replace=False))
                    others = [d for d in range(ndim) if d not in (rd, cd)]
                    ch = int(rng.choice(others)) if others and rng.random() < 0.3 else None
                    index = tuple(int(rng.integers(0, s)) for s in case.shape)
                    tiles = slicer.plane_tiles(
                        handle, case.name, dims=(rd, cd), index=index, channel_dim=ch
                    )
                    where = f"{case} dims=({rd}, {cd}) ch={ch} index={index}"
                    fixed = [d for d in others if d != ch]
                    plane = {
                        (c[rd], c[cd])
                        for c in case.written
                        if all(c[d] == index[d] // case.chunks[d] for d in fixed)
                    }
                    total = grid[rd] * grid[cd]
                    if case.never and len(plane) < total:
                        assert tiles is None, where
                        outcomes.add("none")
                        continue
                    assert tiles is not None, where
                    check_record(tiles)
                    per_tile = ceil_div(case.shape[ch], case.chunks[ch]) if ch is not None else 1
                    assert tiles.chunk_bytes == math.prod(case.chunks) * 4 * per_tile, where
                    assert tiles.item_bytes == 4 * (case.shape[ch] if ch is not None else 1)
                    if tiles.written is None:  # not listed: every chunk of the dataset written
                        assert len(case.written) == math.prod(grid), where
                        plane = all_tiles(tiles)
                        outcomes.add("unlisted")
                    else:
                        got = [tuple(t) for t in tiles.written.tolist()]
                        assert got == sorted(plane), where
                        outcomes.add("constant" if not plane else "tiles")
                    assert tiles.constant() is (not plane and tiles.fill is not None), where
                    check_boxes(tiles, plane, rng, n=6)
            assert guarded_calls() == before
    finally:
        slicer.close()
    if trials >= 50:
        assert outcomes == {"none", "unlisted", "constant", "tiles"}


# ------------------------------------------------------------------------- the record
def test_record_checks_pickles_and_is_plain() -> None:
    tiles = PlaneTiles(
        10**10, 10**6, 1024, 1024, np.array([[0, 0], [5, 976]]), np.int64(-1), "chunked",
        8 * MiB, 8, True,
    )  # fmt: skip
    check_record(tiles)
    clone = pickle.loads(pickle.dumps(tiles))  # noqa: S301 (our own record)
    assert clone.written is not None
    assert tiles.written is not None
    assert clone.written.tolist() == tiles.written.tolist()
    assert clone.fill == -1
    assert_plain(tiles, max_items=None)
    assert tiles.tiles_in(5000, 6000, 999_000, 10**6).tolist() == [[5, 976]]
    unlisted = PlaneTiles(10**10, 10**6, 1024, 1024, None, None, "chunked", 8 * MiB, 8, True)
    # Arithmetic only: 9.5e9 tiles are never enumerated for a decode estimate.
    assert unlisted.decode_bytes(0, 10**10, 0, 10**6) == 9_765_625 * 977 * 8 * MiB
    with pytest.raises(ValueError, match="at most"):
        unlisted.tiles_in(0, 10**10, 0, 10**6)
    assert unlisted.tiles_in(0, 2048, 1024, 3000).tolist() == [[0, 1], [0, 2], [1, 1], [1, 2]]
    assert not unlisted.constant()
    contiguous = PlaneTiles(5, 6, 0, 0, None, np.float64(1.0), "contiguous", 0, 8, False)
    assert contiguous.constant()
    assert contiguous.decode_bytes(0, 5, 0, 6) == 0
    bad: list[tuple[tuple[Any, ...], type[Exception]]] = [
        ((5, 6, 0, 0, None, None, "chunked", 0, 8, True), ValueError),
        ((5, 6, 2, 2, None, None, "chunked", 32, 8, False), ValueError),
        ((5, 6, 2, 2, np.array([[0, 0]]), None, "contiguous", 0, 8, True), ValueError),
        ((5, 6, 0, 0, None, None, "contiguous", 0, 0, True), ValueError),
        ((5, 6, 2, 2, np.array([[1, 0], [0, 0]]), None, "chunked", 32, 8, True), ValueError),
        ((5, 6, 2, 2, np.array([[0, 0], [0, 0]]), None, "chunked", 32, 8, True), ValueError),
        ((5, 6, 2, 2, np.array([[3, 0]]), None, "chunked", 32, 8, True), ValueError),
        ((5, 6, 2, 2, np.array([[0, -1]]), None, "chunked", 32, 8, True), ValueError),
        ((5, 6, 2, 2, np.array([0, 0]), None, "chunked", 32, 8, True), ValueError),
        ((5, 6, 2, 2, np.array([[0.0, 0.0]]), None, "chunked", 32, 8, True), TypeError),
        ((5.0, 6, 0, 0, None, None, "contiguous", 0, 8, True), TypeError),
        ((-1, 6, 0, 0, None, None, "contiguous", 0, 8, True), ValueError),
        ((5, 6, 0, 0, None, None, "virtual", 0, 8, True), ValueError),
        ((5, 6, 0, 0, None, None, "contiguous", 0, 8, 1), TypeError),
    ]
    for args, error in bad:
        with pytest.raises(error):
            PlaneTiles(*args)

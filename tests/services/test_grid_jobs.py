"""``services.grid_jobs`` (M3 contract 4.2.7, 3.4, 8.1.2): the grid's I/O-thread jobs, run on
the test thread exactly as the I/O thread runs them (``job(ctx, token)``, continuations
included), on the ci fixtures; values are compared with plain h5py reads (under
``guard.allow_direct_reads``)."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tests.timing import limit, ui_limit
from tinyh5.core import slicer as slicer_mod
from tinyh5.core.budget import (
    BLOCK_CACHE,
    DECODED_STRINGS,
    HDF5_CACHES,
    READ_SCRATCH,
    BudgetLease,
    MemoryBudget,
)
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.nodeinfo import child_entries, list_attrs
from tinyh5.core.refs import RefCell
from tinyh5.core.util import MiB, measure_graph_bytes
from tinyh5.services import cells, timefmt
from tinyh5.services import grid_jobs as gj
from tinyh5.services import io_context as ioc
from tinyh5.services.colspec import ColumnSpec, column_specs, convention_names
from tinyh5.services.describe import format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.grid_jobs import (
    COPY_MAX_CELLS,
    FORMAT_PAUSE_S,
    FORMAT_SLICE,
    TILE_SEQ_ITEMS,
    TILE_TEXT_BYTES,
    CopyState,
    convention_attrs,
    job_grid_cell,
    job_grid_clear_caches,
    job_grid_copy,
    job_grid_end_raise,
    job_grid_open,
    job_grid_tiles,
)
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    CopyProgress,
    CopyRequest,
    CopyText,
    GridOpened,
    GridTile,
    GridTiles,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    TILE_COLS,
    CellRange,
    GridSelection,
    SliceSpec,
    TileGeometry,
)
from tinyh5.services.io_context import ATTR_TEXT_MAX, IoContext, attr_text_nbytes, job_open
from tinyh5.services.requests import Cancelled, CancelToken, Continue, Generations

VIEW = ("grid", 0)


# ---------------------------------------------------------------------------------- helpers
def token() -> CancelToken:
    return CancelToken(Generations(), VIEW, 0)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def ctx(budget: MemoryBudget) -> Iterator[IoContext]:
    context = IoContext(budget)
    yield context
    context.close_all()
    assert budget.used() == 0


def open_file(ctx: IoContext, path: Path | str, file_id: int = 1) -> None:
    job_open(ctx, token(), file_id=file_id, path=str(path))


def grid_open(ctx: IoContext, path: str, file_id: int = 1) -> GridOpened:
    opened = job_grid_open(ctx, token(), view=VIEW, gen=0, file_id=file_id, path=path)
    assert isinstance(opened, GridOpened)
    assert_plain(opened, max_items=None)
    return opened


def tile_request(
    opened: GridOpened,
    rows: tuple[int, int],
    cols: tuple[int, int],
    *,
    spec: SliceSpec | None = None,
    geometry: TileGeometry | None = None,
    allowance: int = 0,
    sources: tuple[tuple[int, str, TileGeometry], ...] = (),
) -> TileRequest:
    spec = opened.spec if spec is None else spec
    geometry = opened.geometry if geometry is None else geometry
    keys = tuple(geometry.tiles(rows, cols, spec))
    return TileRequest(
        VIEW, 0, opened.file_id, opened.path, spec, geometry, keys, sources, allowance
    )


def drain(ctx: IoContext, request: TileRequest) -> list[GridTiles]:
    """Every delivery of one tile request (continuations included)."""
    out: list[GridTiles] = []
    job: Callable[..., object] = functools.partial(job_grid_tiles, request=request)
    while True:
        result = job(ctx, token())
        if isinstance(result, Continue):
            assert isinstance(result.value, GridTiles)
            assert not result.value.final
            out.append(result.value)
            job = result.next_job
            continue
        assert isinstance(result, GridTiles)
        assert result.final
        out.append(result)
        return out


def tiles_of(ctx: IoContext, request: TileRequest) -> list[GridTile]:
    deliveries = drain(ctx, request)
    for d in deliveries:
        assert_plain(d, max_items=None)
        assert d.failed == (), [f.error.full_text() for f in d.failed]
    return [t for d in deliveries for t in d.tiles]


def reference(path: Path, dataset: str, selection: Any = ()) -> Any:
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:
        return f[dataset][selection]


def release_all(tiles: list[GridTile]) -> None:
    for tile in tiles:
        tile.release()


def zoo_datasets(path: Path) -> list[str]:
    names: list[str] = []
    with h5py.File(path, "r") as f:

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Dataset):
                names.append("/" + name)

        f.visititems(visit)
    return names


# ---------------------------------------------------------------------------------- open
def test_constants_follow_the_contract() -> None:
    assert gj.GRID_SLICE_MS == 20.0
    assert gj.CELL_TEXT_IO_MAX == 64 * 1024
    assert (TILE_TEXT_BYTES, TILE_SEQ_ITEMS) == (4_096, 256)
    assert gj.CONVENTION_VALUE_LIMIT == 4_096
    assert (COPY_MAX_CELLS, gj.COPY_TEXT_MAX_CHARS) == (100_000, 16_000_000)
    assert (FORMAT_SLICE, FORMAT_PAUSE_S) == (cells.FORMAT_SLICE, cells.FORMAT_PAUSE_S)
    assert (FORMAT_SLICE, FORMAT_PAUSE_S) == (4_096, 0.0002)


def test_open_every_zoo_dataset(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget
) -> None:
    """Every dataset of zoo opens (or fails with a TinyH5Error that is not a bug): plain
    payloads, the default slice, the geometry of 3.4, one spec per leaf, no value held."""
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    handle = ctx.handle(1)
    kinds: set[str] = set()
    refused: list[tuple[str, str]] = []
    opened_count = 0
    for name in zoo_datasets(path):
        try:
            opened = grid_open(ctx, name)
        except TinyH5Error as exc:
            refused.append((name, type(exc).__name__))
            continue
        opened_count += 1
        info = opened.info
        assert info is ctx.slicer.info(handle, name)
        dti = info.dtype_info
        assert dti is not None
        record = dti.hdf5_class == "compound" and not dti.is_complex
        assert opened.spec == SliceSpec.default(info.shape or (), compound=record)
        assert len(opened.columns) == (len(dti.flat_fields) if record else 1)
        extras = (opened.table, opened.table_labels, opened.adapter)  # Milestone 5b
        expected_bytes = measure_graph_bytes((opened.columns, opened.scales))
        if any(extras):
            expected_bytes += measure_graph_bytes(extras)
        assert opened.nbytes == expected_bytes
        assert all(p in {info.path, *(s.path for s in opened.scales)} for p, _ in opened.pending)
        geometry = opened.geometry
        if info.is_empty:
            assert (geometry.kind, geometry.nrows) == ("plain", 0)
        else:
            kinds.add(geometry.kind)
        assert budget.used(READ_SCRATCH) == 0, name
    assert opened_count >= 100
    assert {"plain", "matrix", "record", "scalar"} <= kinds
    assert all(kind == "UnsupportedDtypeError" for _, kind in refused), refused


def test_open_shares_the_inspectors_nodeinfo(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Inspector inspected the dataset first: the grid's open makes no ``inspect_node``
    call and delivers the same NodeInfo object (4.2.8 [RD6][UX2])."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    inspected = ioc.job_inspect(
        ctx, token(), token_id=1, view=("inspector", 0), file_id=1, path="/dtypes/compound_wide"
    )
    calls: list[str] = []
    for module in (ioc, slicer_mod):
        original = module.inspect_node

        def spy(handle: Any, path: str, *args: Any, _o: Any = original, **kw: Any) -> Any:
            calls.append(path)
            return _o(handle, path, *args, **kw)

        monkeypatch.setattr(module, "inspect_node", spy)
    opened = grid_open(ctx, "/dtypes/compound_wide")
    assert calls == []
    assert opened.info is inspected.info
    assert len(opened.columns) == 2_340
    assert opened.geometry.kind == "record"
    groups = opened.geometry.group_fields
    assert groups is not None
    assert all(len(g) <= 64 for g in groups)


def test_open_refuses_what_is_not_a_dataset(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    with pytest.raises(ObjectNotFoundError, match="Nothing exists") as raised:
        job_grid_open(ctx, token(), view=VIEW, gen=0, file_id=1, path="/groups")
    assert "not a dataset" in raised.value.detail
    for path in ("/links/soft_broken", "/no/such"):
        with pytest.raises(TinyH5Error):
            job_grid_open(ctx, token(), view=VIEW, gen=0, file_id=1, path=path)
    with pytest.raises(TinyH5Error, match="no longer open"):
        job_grid_open(ctx, token(), view=VIEW, gen=0, file_id=7, path="/dtypes/int32")
    soft = grid_open(ctx, "/links/soft")  # a soft link to a dataset opens its target
    assert soft.info.is_dataset


def test_open_scales_and_conventions(fixtures: FixtureStore, ctx: IoContext) -> None:
    """The single attached 1-D scale of each dimension [UX29]; fixed-size conventions read here,
    variable-length ones left to the worker (3.5); a netCDF phantom scale gives its name only."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    temperature = grid_open(ctx, "/netcdf/temperature")
    assert [(s.dim, s.path, s.name, s.length, s.phantom) for s in temperature.scales] == [
        (0, "/netcdf/time", "time", 24, False),
        (1, "/netcdf/lat", "lat", 10, False),
        (2, "/netcdf/lon", "lon", 20, False),
    ]
    assert all(s.column is not None for s in temperature.scales)
    pending = dict(temperature.pending)
    assert pending["/netcdf/time"] == ("calendar", "units")
    # Milestone 5b: the variable-length CF ``coordinates`` is a convention the worker reads
    assert pending["/netcdf/temperature"] == ("coordinates", "units")
    assert temperature.columns[0].pending  # its units are read by the worker
    fixed = {(p, n) for p, n, _ in temperature.attrs}
    assert ("/netcdf/temperature", "_FillValue") in fixed
    assert all(n != "coordinates" for _, n, _ in temperature.attrs)  # variable-length: pending
    bounds = grid_open(ctx, "/netcdf/time_bnds")
    phantom = [s for s in bounds.scales if s.phantom]
    assert [(s.dim, s.name, s.column) for s in phantom] == [(1, "nv", None)]
    assert all(p != "/netcdf/nv" for p, _ in bounds.pending)


def test_convention_filter_is_colspecs_rule(fixtures: FixtureStore, ctx: IoContext) -> None:
    """``convention_attrs``' names are exactly ``colspec.convention_names`` of the listing."""
    for fixture, filename, paths in (
        ("zoo", "zoo.h5", ("/netcdf/temperature", "/dtypes/time_cf", "/dtypes/compound_simple")),
        ("big_table", "big_table.h5", ("/table",)),
    ):
        ctx.close_all()
        open_file(ctx, fixtures.path(fixture, filename))
        handle = ctx.handle(1)
        for path in paths:
            info = ctx.slicer.info(handle, path)
            names = [a.name for a in list_attrs(handle, path, value_limit=0, total_limit=0)]
            expected = convention_names(info, names)
            fixed, vlen = convention_attrs(handle, path, gj._convention_filter(info))
            assert set(fixed) | vlen <= expected
            assert not set(fixed) & vlen
    big = grid_open(ctx, "/table")
    assert big.pending == (("/table", ("ts_units",)),)


def test_seed_read_records_the_estimate(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A type holding variable-length data: one read of SEED_ROWS rows, released at once,
    records the Slicer's estimate, which the geometry adds to the itemsize (3.4); the next open
    reads nothing."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    reads: list[Any] = []
    original = slicer_mod.Slicer.read

    def spy(self: Any, handle: Any, request: Any) -> Any:
        reads.append(request)
        return original(self, handle, request)

    monkeypatch.setattr(slicer_mod.Slicer, "read", spy)
    handle = ctx.handle(1)
    assert ctx.slicer.vlen_estimate(handle, "/dtypes/vlen_utf8") is None
    opened = grid_open(ctx, "/dtypes/vlen_utf8")
    assert len(reads) == 1
    assert reads[0].selection == (slice(0, 8),)
    estimate = ctx.slicer.vlen_estimate(handle, "/dtypes/vlen_utf8")
    assert estimate is not None
    assert estimate > 0
    dti = opened.info.dtype_info
    assert dti is not None
    assert dti.read_dtype is not None
    assert opened.geometry.elem_bytes == dti.read_dtype.itemsize + math.ceil(estimate)
    assert budget.used(READ_SCRATCH) == 0
    grid_open(ctx, "/dtypes/vlen_utf8")
    assert len(reads) == 1  # the estimate is known now
    grid_open(ctx, "/dtypes/float64")
    assert len(reads) == 1  # fixed-size types read nothing at open


def test_seed_read_of_a_compound_with_strings(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget
) -> None:
    open_file(ctx, fixtures.path("big_table", "big_table.h5"))
    opened = grid_open(ctx, "/table")
    geometry = opened.geometry
    assert geometry.kind == "record"
    assert geometry.group_fields is None  # 7 fields, one group (3.4)
    assert ctx.slicer.vlen_estimate(ctx.handle(1), "/table") is not None
    assert budget.used(READ_SCRATCH) == 0


BIG_STRING_CHILD = r"""
import json, sys
import h5py
from tinyh5.core.budget import MemoryBudget, READ_SCRATCH
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.util import MiB
from tinyh5.services.grid_jobs import job_grid_open, job_grid_tiles
from tinyh5.services.grid_types import TileRequest
from tinyh5.services.io_context import IoContext, job_open
from tinyh5.services.requests import CancelToken, Continue, Generations

path = sys.argv[1]
with h5py.File(path, "w") as f:
    d = f.create_dataset("s", shape=(3,), dtype=h5py.string_dtype())
    d[0] = "x" * (64 * MiB)
    d[1] = "short"
    d[2] = "also short"
budget = MemoryBudget(64 * MiB)
ctx = IoContext(budget)
token = CancelToken(Generations(), ("grid", 0), 0)
job_open(ctx, token, file_id=1, path=path)
refused = False
try:
    from tinyh5.core.slicer import ReadRequest
    ctx.slicer.plan(ctx.handle(1), ReadRequest("/s", selection=(slice(0, 3),)))
    ctx.slicer.read(ctx.handle(1), ReadRequest("/s", selection=(slice(0, 3),)))
except BudgetExceededError:
    refused = True
ctx.close_all()
ctx = IoContext(budget)
job_open(ctx, token, file_id=1, path=path)
opened = job_grid_open(ctx, token, view=("grid", 0), gen=0, file_id=1, path="/s")
estimate = ctx.slicer.vlen_estimate(ctx.handle(1), "/s")
keys = opened.geometry.tiles((0, 3), (0, 1), opened.spec)
result = job_grid_tiles(ctx, token, request=TileRequest(
    ("grid", 0), 0, 1, "/s", opened.spec, opened.geometry, tuple(keys)))
failed = []
while isinstance(result, Continue):  # a slow computer: the tiles so far, then the rest
    failed += result.value.failed
    result = result.next_job(ctx, token)
failed += result.failed
print(json.dumps({
    "refused": refused,
    "estimate": estimate,
    "tile_rows": opened.geometry.tile_rows,
    "keys": len(keys),
    "read_scratch": budget.used(READ_SCRATCH),
    "failed": [f.error.kind for f in failed],
}))
ctx.close_all()
"""


def test_a_refused_seed_still_leaves_the_estimate(tmp_path: Path) -> None:
    """A 64 MiB string in the first rows (3.4 [V2]): the seed read is refused at a 64 MiB
    budget, but the Slicer probed first, so the geometry still gets 1-row tiles. Run in a
    child process: the 64 MiB read takes about 370 MB of peak memory."""
    repo = Path(__file__).resolve().parents[2]
    child = subprocess.run(
        [sys.executable, "-c", BIG_STRING_CHILD, str(tmp_path / "big_string.h5")],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    result = json.loads(child.stdout.strip().splitlines()[-1])
    assert result["refused"] is True  # the seed's 3 rows do not fit
    assert result["estimate"] >= 64 * MiB
    assert result["tile_rows"] == 1
    assert result["keys"] == 3
    assert result["read_scratch"] == 0
    assert result["failed"] == ["BudgetExceededError"] * 3  # each with the raise action


@pytest.mark.parametrize(("total", "box_cols"), [(64 * MiB, 64), (512 * MiB, 512)])
def test_heavy_geometry_of_the_128_mib_chunk(
    fixtures: FixtureStore, total: int, box_cols: int
) -> None:
    """``/bigchunk_128m``: its chunk cache is bypassed below about 854 MiB, so the dataset is
    heavy and read through bounded boxes (3.3 #3, 3.4 [V3]). The open reads no value."""
    budget = MemoryBudget(total)
    ctx = IoContext(budget)
    try:
        open_file(ctx, fixtures.path("huge_sparse", "huge_sparse.h5"))
        opened = grid_open(ctx, "/bigchunk_128m")
        geometry = opened.geometry
        assert geometry.heavy
        assert (geometry.box_rows, geometry.box_cols) == (4_096, box_cols)
        assert geometry.box_rows * geometry.box_cols * 8 <= budget.limit(BLOCK_CACHE) // 4
        assert budget.used(READ_SCRATCH) == 0
        sparse = grid_open(ctx, "/sparse")
        assert not sparse.geometry.heavy  # 8 MiB chunks: not above DECODE_DEBOUNCE_BYTES
    finally:
        ctx.close_all()
    assert budget.used() == 0


# ---------------------------------------------------------------------------------- tiles
def assert_matrix(tile: GridTile, expected: np.ndarray[Any, Any]) -> None:
    r0, r1 = tile.rows
    c0, c1 = tile.cols
    np.testing.assert_array_equal(tile.data, expected[r0:r1, c0:c1])


def test_sparse_tiles_equal_h5py(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget
) -> None:
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/sparse")
    assert opened.geometry.kind == "matrix"
    assert (opened.geometry.tile_rows, opened.geometry.tile_cols) == (256, TILE_COLS)
    tiles = tiles_of(ctx, tile_request(opened, (1000, 1040), (70, 110)))
    assert len(tiles) == 2  # rows 768-1024 and 1024-1280 of the 64-column tile 1
    expected = reference(path, "/sparse", (slice(768, 1280), slice(64, 128)))
    for tile in tiles:
        r0, r1 = tile.rows
        np.testing.assert_array_equal(tile.data, expected[r0 - 768 : r1 - 768, :])
        assert tile.data.dtype == np.float64
        assert tile.lease is not None
        assert tile.lease.nbytes == tile.nbytes == tile.data.nbytes
    assert budget.used(READ_SCRATCH) == sum(t.nbytes for t in tiles)
    release_all(tiles)
    assert budget.used(READ_SCRATCH) == 0


def test_unallocated_tiles_are_fill(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_file(ctx, fixtures.path("huge_contig", "huge_contig.h5"))
    opened = grid_open(ctx, "/contig_200g")
    n = opened.geometry.nrows
    assert n == 26_843_545_600
    tiles = tiles_of(ctx, tile_request(opened, (n - 40, n), (0, 1)))
    assert len(tiles) == 1
    tile = tiles[0]
    assert tile.rows[1] == n
    assert np.all(tile.data == -2.0)
    assert tile.fill_blocks == tile.plan_blocks >= 1
    assert ctx.budget.used(BLOCK_CACHE) == 0  # fill: no data call, no cache entry
    release_all(tiles)


def test_record_tiles_read_all_fields(fixtures: FixtureStore, ctx: IoContext) -> None:
    path = fixtures.path("big_table", "big_table.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/table")
    tiles = tiles_of(ctx, tile_request(opened, (5_000, 5_040), (0, 7)))
    assert len(tiles) == 1
    tile = tiles[0]
    assert tile.kind == "record"
    assert tile.leaves == tuple(
        (name,) for name in ("id", "value", "flag", "kind", "code", "note", "ts")
    )
    r0, r1 = tile.rows
    expected = reference(path, "/table", slice(r0, r1))
    for i, (name,) in enumerate(tile.leaves):
        np.testing.assert_array_equal(tile.column(i), expected[name])
    release_all(tiles)


def test_wide_compound_reads_aligned_groups(fixtures: FixtureStore, ctx: IoContext) -> None:
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/dtypes/compound_wide")
    geometry = opened.geometry
    groups, group_cols = geometry.group_fields, geometry.group_cols
    assert groups is not None
    assert group_cols is not None
    c0, c1 = group_cols[1]
    tiles = tiles_of(ctx, tile_request(opened, (0, 40), (c0 + 2, c0 + 5)))
    assert [t.key.tc for t in tiles] == [1]
    tile = tiles[0]
    assert tile.cols == (c0, c1)
    assert len(tile.leaves) == c1 - c0
    assert {leaf[0] for leaf in tile.leaves} == set(groups[1])
    assert tile.data.dtype.names == groups[1]  # only that group's fields were read
    expected = reference(path, "/dtypes/compound_wide", slice(*tile.rows))
    for i, leaf in enumerate(tile.leaves):
        want = expected
        for name in leaf:
            want = want[name]
        np.testing.assert_array_equal(tile.column(i), want)
    assert [spec.member_path for spec in opened.columns[c0:c1]] == list(tile.leaves)
    release_all(tiles)


def test_six_d_slider_tiles(fixtures: FixtureStore, ctx: IoContext) -> None:
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/shapes/six_d")
    assert opened.spec.sliders == (0, 1, 2, 3)
    spec = opened.spec.with_index(0, 1).with_index(1, 2).with_index(2, 3).with_index(3, 1)
    geometry = TileGeometry.for_dataset(
        opened.info, spec, block_cache_limit=64 * MiB, elem_bytes=0, cache_bypass=False
    )
    tiles = tiles_of(ctx, tile_request(opened, (0, 3), (0, 4), spec=spec, geometry=geometry))
    expected = reference(path, "/shapes/six_d", (1, 2, 3, 1, slice(None), slice(None)))
    assert tiles
    assert all(t.key.index == spec.index for t in tiles)
    for tile in tiles:
        assert_matrix(tile, expected)
    release_all(tiles)


def test_transposed_tiles(fixtures: FixtureStore, ctx: IoContext) -> None:
    """Rows after columns in the dataset's axis order: the tile is transposed (``.T``, a
    view), values equal plain h5py in grid orientation [UX7]."""
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/netcdf/temperature")
    assert (opened.spec.row_dim, opened.spec.col_dim) == (1, 2)
    spec = opened.spec.with_dims(2, 1).with_index(0, 5)
    assert spec.transposed
    geometry = TileGeometry.for_dataset(
        opened.info, spec, block_cache_limit=64 * MiB, elem_bytes=0, cache_bypass=False
    )
    tiles = tiles_of(ctx, tile_request(opened, (0, 20), (0, 10), spec=spec, geometry=geometry))
    expected = reference(path, "/netcdf/temperature", 5).T
    assert expected.shape == (20, 10)
    for tile in tiles:
        assert_matrix(tile, expected)
    release_all(tiles)


def test_scale_sources_ride_along(fixtures: FixtureStore, ctx: IoContext) -> None:
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/netcdf/temperature")
    lat = TileGeometry.for_scale(10)
    lon = TileGeometry.for_scale(20)
    keys = (
        *opened.geometry.tiles((0, 10), (0, 20), opened.spec),
        *lat.tiles((0, 10), (0, 20), opened.spec, source=1),
        *lon.tiles((0, 10), (0, 20), opened.spec, source=2),
    )
    request = TileRequest(
        VIEW,
        0,
        1,
        "/netcdf/temperature",
        opened.spec,
        opened.geometry,
        keys,
        sources=((1, "/netcdf/lat", lat), (2, "/netcdf/lon", lon)),
    )
    tiles = {t.key.source: t for t in tiles_of(ctx, request)}
    np.testing.assert_array_equal(tiles[1].data, reference(path, "/netcdf/lat"))
    np.testing.assert_array_equal(tiles[2].data, reference(path, "/netcdf/lon"))
    assert tiles[1].key.index == ()
    release_all(list(tiles.values()))


def test_text_and_sequences_are_clipped(fixtures: FixtureStore, ctx: IoContext) -> None:
    """Strings beyond 4,096 bytes and sequences beyond 256 elements are cut on the I/O thread,
    their full lengths kept; the tile holds a few KiB for a 1 MiB value (3.4 [L2])."""
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    long_text = grid_open(ctx, "/dtypes/long_text")
    tiles = tiles_of(ctx, tile_request(long_text, (0, 2), (0, 1)))
    data = np.concatenate([t.data for t in tiles])
    assert len(data[0]) == TILE_TEXT_BYTES
    expected = reference(path, "/dtypes/long_text")
    assert data[0] == expected[0][:TILE_TEXT_BYTES]
    assert data[1] == expected[1]
    lengths = np.concatenate([t.lengths[0] for t in tiles])
    assert lengths.tolist() == [1_048_576, -1]
    assert all(t.lease is not None and t.lease.nbytes == t.nbytes < 64 * 1024 for t in tiles)
    release_all(tiles)

    big = grid_open(ctx, "/dtypes/vlen_f8_big")
    tiles = tiles_of(ctx, tile_request(big, (0, 4), (0, 1)))
    data = np.concatenate([t.data for t in tiles])
    expected = reference(path, "/dtypes/vlen_f8_big")
    assert data[1].shape == (TILE_SEQ_ITEMS,)
    np.testing.assert_array_equal(data[1], expected[1][:TILE_SEQ_ITEMS])
    assert data[1].base is None  # a copy: the 1 MiB sequence is not kept alive
    np.testing.assert_array_equal(data[3], expected[3])
    lengths = np.concatenate([t.lengths[0] for t in tiles])
    assert lengths.tolist() == [-1, 131_072, -1, -1]
    release_all(tiles)

    strings = grid_open(ctx, "/dtypes/vlen_utf8")
    tiles = tiles_of(ctx, tile_request(strings, (0, 8), (0, 1)))
    data = np.concatenate([t.data for t in tiles])
    np.testing.assert_array_equal(data, reference(path, "/dtypes/vlen_utf8"))
    assert all(t.lengths == {} for t in tiles)
    release_all(tiles)


def _addresses(ctx: IoContext, group: str) -> dict[str, int]:
    entries = child_entries(ctx.handle(1), group, 0, 10_000)
    return dict(zip(entries.names, (int(a) for a in entries.addrs), strict=True))


def test_reference_tiles_hold_refcells_only(fixtures: FixtureStore, ctx: IoContext) -> None:
    """References are resolved on the I/O thread (rule 0.21): the tile's reference fields hold
    only ``None``, its ``refs`` only RefCells whose addresses are the tree's addresses."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    dtypes = _addresses(ctx, "/dtypes")
    groups = _addresses(ctx, "/groups")
    types = _addresses(ctx, "/types")
    layouts = _addresses(ctx, "/layouts")

    obj = grid_open(ctx, "/dtypes/obj_refs")
    tiles = tiles_of(ctx, tile_request(obj, (0, 4), (0, 1)))
    assert len(tiles) == 1
    tile = tiles[0]
    assert all(v is None for v in tile.data.tolist())
    cells_ = tile.refs[0]
    assert all(type(c) is RefCell for c in cells_)
    assert [c.kind for c in cells_] == ["object", "object", "object", "null"]
    assert [c.addr for c in cells_[:3]] == [dtypes["int32"], groups["empty"], types["compound_t"]]
    assert [c.obj_type for c in cells_[:3]] == ["dataset", "group", "datatype"]
    release_all(tiles)

    region = grid_open(ctx, "/dtypes/region_refs")
    tiles = tiles_of(ctx, tile_request(region, (0, 5), (0, 1)))
    cells_ = tiles[0].refs[0]
    assert cells_[0].kind == "region"
    assert cells_[0].addr == layouts["contiguous"]
    assert cells_[0].region == "[2:5, 3:4]"
    assert cells_[0].bbox == ((2, 5), (3, 4))
    assert any(c.region is not None and "(3 points)" in c.region for c in cells_)
    assert cells_[-1].kind == "null"
    release_all(tiles)

    compound = grid_open(ctx, "/dtypes/compound_refs")
    tiles = tiles_of(ctx, tile_request(compound, (0, 4), (0, 4)))
    tile = tiles[0]
    assert tile.leaves == (("obj",), ("reg",), ("kind",), ("note",))
    assert set(tile.refs) == {0, 1}
    assert all(v is None for v in tile.column(0).tolist())
    assert all(v is None for v in tile.column(1).tolist())
    assert [c.addr for c in tile.refs[0][:3]] == [
        dtypes["int32"],
        groups["empty"],
        types["compound_t"],
    ]
    assert tile.refs[1][0].region == "[2:5, 3:4]"
    assert tile.column(3).tolist() == [b"first", "ünïcödé".encode(), "emoji 🚀".encode(), b""]
    assert_plain(tiles, max_items=None)
    assert tile.lease is not None
    assert tile.nbytes == tile.lease.nbytes
    release_all(tiles)


def test_box_tiles_are_cut_copies_and_one_decode_serves_the_box(
    fixtures: FixtureStore,
) -> None:
    """``/bigchunk_128m`` at 512 MiB (boxes of 4,096 × 512): the second tile of a box is a
    BlockCache hit [RD7]; every tile is a copy of its own (``base is None``), sharing no memory
    with the box or another tile, under a lease of its own size (3.4 [critic-risk cr1])."""
    budget = MemoryBudget(512 * MiB)
    ctx = IoContext(budget)
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    try:
        open_file(ctx, path)
        opened = grid_open(ctx, "/bigchunk_128m")
        geometry = opened.geometry
        keys = geometry.tiles((0, 40), (0, 130), opened.spec)
        assert len(keys) == 3
        assert len({geometry.box_key(k) for k in keys}) == 1
        request = tile_request(opened, (0, 40), (0, 130))
        tiles = tiles_of(ctx, request)
        assert [t.cache_hits for t in tiles][1:] == [1, 1]
        assert tiles[0].cache_hits == 0
        expected = reference(path, "/bigchunk_128m", (slice(0, 256), slice(0, 192)))
        for tile in tiles:
            assert tile.data.base is None
            assert tile.data.flags.c_contiguous
            assert tile.lease is not None
            assert tile.lease.nbytes == tile.data.nbytes
            assert_matrix(tile, expected)
        for a in tiles:
            for b in tiles:
                assert a is b or not np.shares_memory(a.data, b.data)
        assert budget.used(READ_SCRATCH) == sum(t.nbytes for t in tiles)
        release_all(tiles)
        assert budget.used(READ_SCRATCH) == 0
    finally:
        ctx.close_all()
    assert budget.used() == 0


def test_raised_box_reads_and_end_raise(
    fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/bigchunk_128m`` at 64 MiB: refused without a raise; with the approved allowance the
    box (4,096 × 64) is cut into tiles of their own, the dataset holds a raised one-chunk
    cache, so the chunk is decoded once: the next box read takes < ``limit(5, 25)`` ms (the
    forced cache leaves no room in the budget for the BlockCache, so it is a chunk-cache hit,
    not a BlockCache hit), and ``job_grid_end_raise`` returns ``hdf5_caches`` to its earlier
    value (4.1.3 #7)."""
    budget = MemoryBudget(64 * MiB)
    ctx = IoContext(budget)
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    try:
        open_file(ctx, path)
        opened = grid_open(ctx, "/bigchunk_128m")
        assert (opened.geometry.box_rows, opened.geometry.box_cols) == (4_096, 64)
        refused = drain(ctx, tile_request(opened, (0, 40), (0, 20)))[-1]
        assert [f.error.kind for f in refused.failed] == ["ChunkTooLargeError"]
        allowance = refused.failed[0].error.get("required_raise")
        assert isinstance(allowance, int)
        assert allowance > 0
        before = budget.used(HDF5_CACHES)
        read_ms: list[float] = []
        original = gj.read_tile

        def timed(*args: Any) -> GridTile:
            t0 = time.perf_counter()
            try:
                return original(*args)
            finally:
                read_ms.append((time.perf_counter() - t0) * 1e3)

        monkeypatch.setattr(gj, "read_tile", timed)
        monkeypatch.setattr(gj, "GRID_SLICE_MS", 10_000.0)
        tiles = tiles_of(ctx, tile_request(opened, (0, 300), (0, 20), allowance=allowance))
        assert [t.rows for t in tiles] == [(0, 256), (256, 512)]
        assert read_ms[1] < limit(5, 25), read_ms  # the first decoded the chunk
        assert budget.used(HDF5_CACHES) > before  # the raised one-chunk cache is held
        expected = reference(path, "/bigchunk_128m", (slice(0, 512), slice(0, 64)))
        for tile in tiles:
            assert tile.data.base is None
            assert_matrix(tile, expected)
        release_all(tiles)
        job_grid_end_raise(ctx, token(), file_id=1, path="/bigchunk_128m")
        assert budget.used(HDF5_CACHES) == before
        job_grid_end_raise(ctx, token(), file_id=9, path="/bigchunk_128m")  # not open: nothing
    finally:
        ctx.close_all()
    assert budget.used() == 0


def test_requests_continue_after_their_slice(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After GRID_SLICE_MS the tiles read so far are delivered (``final`` False) and the rest
    continues as a new job, in the request's order."""
    monkeypatch.setattr(gj, "GRID_SLICE_MS", 0.0)
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    opened = grid_open(ctx, "/dtypes/compound_wide")
    request = tile_request(opened, (0, 40), (0, opened.geometry.ncols))
    assert len(request.keys) > 3
    deliveries = drain(ctx, request)
    assert len(deliveries) == len(request.keys)
    assert [d.final for d in deliveries] == [False] * (len(deliveries) - 1) + [True]
    assert [t.key for d in deliveries for t in d.tiles] == list(request.keys)
    for d in deliveries:
        d.release()


def test_tile_failures_and_successes(fixtures: FixtureStore, ctx: IoContext) -> None:
    """A tile that cannot be read is a TileFailure whose ErrorInfo holds strings only, while
    the other tiles of the request are delivered."""
    open_file(ctx, fixtures.path("bad", "bad_corrupt.h5"))
    opened = grid_open(ctx, "/corrupt/gz")
    request = tile_request(opened, (0, opened.geometry.nrows), (0, 1))
    deliveries = drain(ctx, request)
    failed = [f for d in deliveries for f in d.failed]
    tiles = [t for d in deliveries for t in d.tiles]
    assert [f.key.tr for f in failed] == [0]
    assert failed[0].error.kind == "CorruptFileError"
    assert isinstance(failed[0].error, ErrorInfo)
    assert not failed[0].error.internal
    assert_plain(deliveries, max_items=None)
    assert [t.key.tr for t in tiles] == list(range(1, len(request.keys)))
    release_all(tiles)
    ctx.close_all()

    open_file(ctx, fixtures.path("bad", "bad_filter.h5"))
    gz = grid_open(ctx, "/gz")
    deliveries = drain(ctx, tile_request(gz, (0, 1000), (0, 1)))
    assert [f.error.kind for d in deliveries for f in d.failed] == ["FilterUnavailableError"]
    assert ctx.budget.used(READ_SCRATCH) == 0


def test_a_changed_file_fails_the_request(
    fixtures: FixtureStore, tmp_path: Path, ctx: IoContext, budget: MemoryBudget
) -> None:
    path = tmp_path / "zoo.h5"
    shutil.copy(fixtures.path("zoo", "zoo.h5"), path)
    open_file(ctx, path)
    opened = grid_open(ctx, "/dtypes/float64")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    with pytest.raises(FileChangedError):
        job_grid_tiles(ctx, token(), request=tile_request(opened, (0, 10), (0, 1)))
    assert budget.used(READ_SCRATCH) == 0


def test_a_cancel_mid_slice_releases_the_tiles_at_once(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A coalesced request stops at its next ``token.check()``: the tiles of its current slice
    are released before ``Cancelled`` propagates, so ``read_scratch`` is back at its start
    right away (no ``gc.collect()``)."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    opened = grid_open(ctx, "/dtypes/compound_wide")
    request = tile_request(opened, (0, 40), (0, opened.geometry.ncols))
    tok = token()
    read = 0
    original = gj.read_tile

    def read_two_then_cancel(*args: Any) -> GridTile:
        nonlocal read
        tile = original(*args)
        read += 1
        if read == 2:
            tok.cancel()  # a newer request took the key
        return tile

    monkeypatch.setattr(gj, "read_tile", read_two_then_cancel)
    monkeypatch.setattr(gj, "GRID_SLICE_MS", 10_000.0)  # one slice: the cancel lands inside it
    start = budget.used(READ_SCRATCH)
    with pytest.raises(Cancelled):
        job_grid_tiles(ctx, tok, request=request)
    assert read == 2
    assert budget.used(READ_SCRATCH) == start == 0


def test_clear_caches_makes_the_next_read_uncached(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget
) -> None:
    open_file(ctx, fixtures.path("huge_sparse", "huge_sparse.h5"))
    metadata_cache = budget.used(HDF5_CACHES)  # the file's own metadata cache
    opened = grid_open(ctx, "/sparse")
    request = tile_request(opened, (0, 40), (0, 20))
    release_all(tiles_of(ctx, request))
    again = tiles_of(ctx, request)
    assert again[0].cache_hits >= 1
    release_all(again)
    assert budget.used(BLOCK_CACHE) > 0
    job_grid_clear_caches(ctx, token(), file_id=1)
    assert budget.used(BLOCK_CACHE) == 0
    assert budget.used(HDF5_CACHES) == metadata_cache  # pooled chunk caches closed
    cold = tiles_of(ctx, request)
    assert cold[0].cache_hits == 0
    assert cold[0].fill_blocks == 0
    release_all(cold)


# ---------------------------------------------------------------------------------- cells
@pytest.mark.parametrize(
    ("path", "index", "member", "leaf"),
    [
        ("/dtypes/int32", (3,), None, ()),
        ("/dtypes/enum_u16", (3,), None, ()),
        ("/dtypes/long_text", (1,), None, ()),
        ("/dtypes/compound_simple", (2,), "label", ("label",)),
        ("/dtypes/compound_nested", (1,), "pos", ("pos", "err", "sy")),
        ("/dtypes/compound_nested", (2,), "vals", ("vals",)),
        ("/shapes/scalar_str", (), None, ()),
        ("/shapes/six_d", (1, 2, 3, 1, 2, 3), None, ()),
    ],
)
def test_cell_text_equals_format_value(  # noqa: PLR0917  (pytest arguments)
    fixtures: FixtureStore,
    ctx: IoContext,
    budget: MemoryBudget,
    path: str,
    index: tuple[int, ...],
    member: str | None,
    leaf: tuple[str, ...],
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, zoo)
    request = CellRequest(VIEW, 3, 1, path, index, member, leaf, "a cell", 64)
    value = job_grid_cell(ctx, token(), request=request)
    assert isinstance(value, CellValue)
    assert_plain(value, max_items=None)
    assert (value.view, value.gen, value.file_id, value.path, value.title) == (
        VIEW,
        3,
        1,
        path,
        "a cell",
    )
    raw = reference(zoo, path, index)
    dti = ctx.slicer.info(ctx.handle(1), path).dtype_info
    assert dti is not None
    for name in leaf:
        raw = raw[name]
        dti = next(f.type for f in dti.fields if f.name == name)
    assert value.text == format_value(raw, dti, max_chars=ATTR_TEXT_MAX)
    assert not value.clipped
    assert value.nbytes == attr_text_nbytes(value.text)
    assert budget.used(DECODED_STRINGS) == value.nbytes + ctx.slicer.info_nbytes
    value.release()
    assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes


def test_cell_text_needs_room_unless_raised(fixtures: FixtureStore) -> None:
    """The popover's text is reserved without borrowing; an approved raise forces it."""
    budget = MemoryBudget(4 * MiB)  # decoded_strings: 209,715 bytes
    ctx = IoContext(budget)
    try:
        open_file(ctx, fixtures.path("zoo", "zoo.h5"))
        request = CellRequest(VIEW, 0, 1, "/dtypes/long_text", (0,), None, (), "long", 1 << 20)
        with pytest.raises(BudgetExceededError):
            job_grid_cell(ctx, token(), request=request)
        forced = job_grid_cell(
            ctx, token(), request=dataclasses.replace(request, allow_temporary_budget=8 * MiB)
        )
        assert forced.clipped  # 1,048,567 characters: cut at ATTR_TEXT_MAX
        assert forced.nbytes > budget.limit(DECODED_STRINGS)
        forced.release()
    finally:
        ctx.close_all()
    assert budget.used() == 0


# ---------------------------------------------------------------------------------- copy
def copy_request(
    opened: GridOpened,
    ranges: tuple[CellRange, ...],
    *,
    headers: bool = False,
    row_label: str | None = None,
    paths: tuple[tuple[int, str], ...] = (),
    spec: SliceSpec | None = None,
) -> CopyRequest:
    """A CopyRequest in file order (no reordered or hidden column)."""
    spec = opened.spec if spec is None else spec
    visual = [v for a, b in gj.merged_spans((r.c0, r.c1) for r in ranges) for v in range(a, b)]
    if spec.col_dim is not None:
        columns = tuple(opened.columns[0] for _ in visual)
        texts = tuple(f"{v:,}" for v in visual)
        cols: tuple[int, int] | None = (min(visual), max(visual) + 1)
    elif len(opened.columns) > 1:
        columns = tuple(opened.columns[v] for v in visual)
        texts = tuple(c.name for c in columns)
        cols = None
    else:
        columns = (opened.columns[0],)
        texts = (opened.info.name,)
        cols = None
    rows = (min(r.r0 for r in ranges), max(r.r1 for r in ranges))
    selection = GridSelection(spec, rows, cols, None, (), False)
    return CopyRequest(
        view=VIEW,
        gen=0,
        file_id=opened.file_id,
        path=opened.path,
        selection=selection,
        columns=columns,
        column_index=tuple(visual),
        ranges=ranges,
        headers=headers,
        header_texts=texts if headers else (),
        row_label=row_label if headers else None,
        precisions=tuple(None for _ in columns),
        paths=paths,
    )


def run_copy(
    ctx: IoContext, request: CopyRequest, state: CopyState | None = None
) -> tuple[CopyText, list[CopyProgress], list[float]]:
    """Every slice of one copy; the final CopyText, the progress values and slice times."""
    progress: list[CopyProgress] = []
    times: list[float] = []
    job: Callable[..., object] = functools.partial(job_grid_copy, request=request, state=state)
    while True:
        t0 = time.perf_counter()
        result = job(ctx, token())
        times.append((time.perf_counter() - t0) * 1e3)
        if isinstance(result, Continue):
            assert isinstance(result.value, CopyProgress)
            assert_plain(result.value)
            progress.append(result.value)
            job = result.next_job
            continue
        assert isinstance(result, CopyText)
        assert_plain(result)
        return result, progress, times


def float_text(v: float) -> str:
    return repr(float(v))


def test_copy_of_100000_floats_is_the_canonical_tsv(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """10,000 × 10 floats of ``/sparse`` (written chunk): full-precision texts, TAB and LF,
    progress every slice, each slice at most GRID_SLICE_MS plus one row chunk, the borrowed
    lease held by the CopyText until it is released."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/sparse")
    request = copy_request(opened, (CellRange(0, 10_000, 0, 10),))
    chunk_ms: list[float] = []
    original = gj._copy_chunk

    def timed(*args: Any, **kwargs: Any) -> list[str]:
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            chunk_ms.append((time.perf_counter() - t0) * 1e3)

    monkeypatch.setattr(gj, "_copy_chunk", timed)
    text, progress, times = run_copy(ctx, request)
    expected_values = reference(path, "/sparse", (slice(0, 10_000), slice(0, 10)))
    expected = "\n".join("\t".join(float_text(v) for v in row) for row in expected_values)
    assert text.text == expected
    assert (text.rows, text.cols) == (10_000, 10)
    assert text.lease is not None
    assert text.nbytes == text.lease.nbytes > len(expected)
    assert budget.used(DECODED_STRINGS) == text.nbytes + ctx.slicer.info_nbytes
    assert budget.used(READ_SCRATCH) == 0
    assert [p.rows_done for p in progress] == sorted(p.rows_done for p in progress)
    assert all(p.rows_total == 10_000 and 0 < p.fraction < 1 for p in progress)
    assert len(chunk_ms) == math.ceil(10_000 / min(4_096, 65_536 // 10))
    for t in times[:-1]:  # a slice ends after the chunk that passed GRID_SLICE_MS
        assert t <= gj.GRID_SLICE_MS + max(chunk_ms) + ui_limit(5)
    text.release()
    assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes


def test_copy_of_references_with_and_without_paths(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    dtypes = _addresses(ctx, "/dtypes")
    groups = _addresses(ctx, "/groups")
    opened = grid_open(ctx, "/dtypes/compound_refs")
    ranges = (CellRange(0, 3, 0, 2),)
    plain, _, _ = run_copy(ctx, copy_request(opened, ranges))
    types = _addresses(ctx, "/types")
    lines = plain.text.split("\n")
    assert lines[0].split("\t")[0] == f"<dataset at address {dtypes['int32']}>"
    assert lines[1].split("\t")[0] == f"<group at address {groups['empty']}>"
    assert lines[2].split("\t")[0] == f"<datatype at address {types['compound_t']}>"
    assert lines[0].split("\t")[1].endswith("[2:5, 3:4]")
    plain.release()
    snapshot = ((dtypes["int32"], "/dtypes/int32"), (groups["empty"], "/groups/empty"))
    with_paths, _, _ = run_copy(ctx, copy_request(opened, ranges, paths=snapshot))
    first = [line.split("\t") for line in with_paths.text.split("\n")]
    assert [row[0] for row in first] == [
        "/dtypes/int32",
        "/groups/empty",
        f"<datatype at address {types['compound_t']}>",
    ]
    layouts = _addresses(ctx, "/layouts")
    assert first[0][1] == f"<dataset at address {layouts['contiguous']}>[2:5, 3:4]"
    with_paths.release()


def test_a_two_cell_multi_range_copies_two_rows(fixtures: FixtureStore, ctx: IoContext) -> None:
    """Cells (0, 0) and (9,999,999,999, 0): the merged spans give a 2 × 1 TSV, not 10^10
    cells (7 #4)."""
    open_file(ctx, fixtures.path("huge_contig", "huge_contig.h5"))
    opened = grid_open(ctx, "/contig_200g")
    last = 9_999_999_999
    ranges = (CellRange(0, 1, 0, 1), CellRange(last, last + 1, 0, 1))
    text, _, _ = run_copy(ctx, copy_request(opened, ranges))
    assert text.text == "-2.0\n-2.0"
    assert (text.rows, text.cols) == (2, 1)
    text.release()


def test_unselected_cells_of_the_copied_grid_are_empty(
    fixtures: FixtureStore, ctx: IoContext
) -> None:
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/dtypes/compound_simple")
    ranges = (CellRange(0, 2, 0, 1), CellRange(3, 4, 2, 3))  # rows 0-1 col 0, row 3 col 2
    text, _, _ = run_copy(ctx, copy_request(opened, ranges, headers=True, row_label="row"))
    values = reference(path, "/dtypes/compound_simple")
    assert text.text.split("\n") == [
        "row\tid\ty",
        f"0\t{values['id'][0]}\t",
        f"1\t{values['id'][1]}\t",
        f"3\t\t{float_text(values['y'][3])}",
    ]
    assert (text.rows, text.cols) == (3, 2)
    text.release()


def test_copy_with_headers_uses_the_row_scale(fixtures: FixtureStore, ctx: IoContext) -> None:
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/netcdf/temperature")
    spec = opened.spec.with_index(0, 2)
    request = copy_request(
        opened, (CellRange(0, 3, 0, 2),), headers=True, row_label="lat", spec=spec
    )
    text, _, _ = run_copy(ctx, request)
    lat = reference(path, "/netcdf/lat")
    values = reference(path, "/netcdf/temperature", 2)
    lines = text.text.split("\n")
    assert lines[0] == "lat\t0\t1"
    for r in range(3):
        fields = lines[r + 1].split("\t")
        # float32 texts round-trip at their own width (5.1.1)
        assert np.float32(fields[0]) == lat[r]
        assert [np.float32(x) for x in fields[1:]] == list(values[r, :2])
    text.release()


def test_copy_refusals(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_file(ctx, fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = grid_open(ctx, "/sparse")
    too_many = copy_request(opened, (CellRange(0, 10_001, 0, 10),))
    with pytest.raises(BudgetExceededError) as raised:
        job_grid_copy(ctx, token(), request=too_many)
    assert (
        str(raised.value) == "This selection has 100,010 cells. Copy is limited to 100,000 cells."
    )
    assert raised.value.hint is None
    refusal = gj.copy_refusal(100_010)
    assert refusal.user_message == str(raised.value)
    assert (refusal.get("needed"), refusal.get("available")) == (100_010, COPY_MAX_CELLS)
    state = CopyState(0, [], 0, budget.reserve(DECODED_STRINGS, 0))
    with pytest.raises(BudgetExceededError):
        job_grid_copy(ctx, token(), request=too_many, state=state)
    assert state.lease is not None
    assert state.lease.released

    monkeypatch.setattr(gj, "COPY_TEXT_MAX_CHARS", 1_000)
    with pytest.raises(TinyH5Error, match="more than 16,000,000 characters"):
        run_copy(ctx, copy_request(opened, (CellRange(0, 200, 0, 2),)))
    assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes  # the copy's lease is gone
    assert budget.used(READ_SCRATCH) == 0


def test_copy_text_needs_room(fixtures: FixtureStore) -> None:
    budget = MemoryBudget(2 * MiB)
    ctx = IoContext(budget)
    try:
        open_file(ctx, fixtures.path("zoo", "zoo.h5"))
        opened = grid_open(ctx, "/dtypes/long_text")
        with pytest.raises(BudgetExceededError):
            run_copy(ctx, copy_request(opened, (CellRange(0, 2, 0, 1),)))
        assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes
    finally:
        ctx.close_all()
    assert budget.used() == 0


def test_a_copy_with_an_allowance_reads_and_keeps_what_the_budget_refuses(
    fixtures: FixtureStore,
) -> None:
    """``CopyRequest.allowance`` (the raise a copy refused by the budget offers, 4.6; wave-3a
    gate): ``/bigchunk_128m`` at 64 MiB is refused without it and copied with the raise its
    refusal names (``job_grid_end_raise`` then returns ``hdf5_caches``); the text of a copy that
    carries an allowance is kept past the total (``long_text`` at 2 MiB)."""
    budget = MemoryBudget(64 * MiB)
    ctx = IoContext(budget)
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    try:
        open_file(ctx, path)
        opened = grid_open(ctx, "/bigchunk_128m")
        request = copy_request(opened, (CellRange(0, 3, 0, 4),))
        assert request.allowance == 0
        before = budget.used(HDF5_CACHES)
        with pytest.raises(TinyH5Error) as refused:
            run_copy(ctx, request)
        error = error_info(refused.value)
        assert error.kind == "ChunkTooLargeError"
        allowance = error.get("required_raise")
        assert isinstance(allowance, int)
        assert allowance > 0
        assert budget.used(READ_SCRATCH) == 0
        text, _, _ = run_copy(ctx, dataclasses.replace(request, allowance=allowance))
        values = reference(path, "/bigchunk_128m", (slice(0, 3), slice(0, 4)))
        assert text.text == "\n".join("\t".join(float_text(v) for v in row) for row in values)
        text.release()
        assert budget.used(READ_SCRATCH) == 0
        job_grid_end_raise(ctx, token(), file_id=1, path="/bigchunk_128m")
        assert budget.used(HDF5_CACHES) == before
    finally:
        ctx.close_all()
    assert budget.used() == 0
    budget = MemoryBudget(2 * MiB)
    ctx = IoContext(budget)
    try:
        open_file(ctx, fixtures.path("zoo", "zoo.h5"))
        opened = grid_open(ctx, "/dtypes/long_text")
        request = copy_request(opened, (CellRange(0, 2, 0, 1),))
        with pytest.raises(BudgetExceededError):
            run_copy(ctx, request)
        text, _, _ = run_copy(ctx, dataclasses.replace(request, allowance=8 * MiB))
        assert len(text.text) > 1_000_000
        assert text.nbytes > 2 * MiB
        text.release()
        assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes
    finally:
        ctx.close_all()
    assert budget.used() == 0


def test_a_cancelled_copy_releases_its_lease(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget
) -> None:
    open_file(ctx, fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = grid_open(ctx, "/sparse")
    tok = token()
    tok.cancel()
    state = CopyState(0, [], 0, budget.reserve(DECODED_STRINGS, 0))
    with pytest.raises(Cancelled):
        job_grid_copy(
            ctx, tok, request=copy_request(opened, (CellRange(0, 10, 0, 2),)), state=state
        )
    assert state.lease is not None
    assert state.lease.released
    assert state.parts == []


def test_a_copy_whose_lease_its_owner_released_stops_as_cancelled(
    fixtures: FixtureStore, ctx: IoContext, budget: MemoryBudget
) -> None:
    """``GridService.cancel_copy`` releases the copy's lease at once on the UI thread while
    the I/O thread may still be building the text: the job stops with ``Cancelled`` (dropped
    silently), not with an error."""
    open_file(ctx, fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = grid_open(ctx, "/sparse")
    state = CopyState(0, [], 0, budget.reserve(DECODED_STRINGS, 0))
    assert state.lease is not None
    state.lease.release()
    with pytest.raises(Cancelled):
        job_grid_copy(
            ctx, token(), request=copy_request(opened, (CellRange(0, 10, 0, 2),)), state=state
        )
    assert state.parts == []
    assert budget.used(READ_SCRATCH) == 0


class _NumpySpy:
    """A stand-in for a module's ``np`` that records the largest array each call receives."""

    def __init__(self, real: Any, sizes: list[tuple[str, int]]) -> None:
        self._real = real
        self._sizes = sizes

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._real, name)
        if not callable(attr) or isinstance(attr, type):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            arrays = [a for a in (*args, *kwargs.values()) if isinstance(a, np.ndarray)]
            self._sizes.append((name, max((int(a.size) for a in arrays), default=0)))
            return attr(*args, **kwargs)

        return call


def test_copy_formatting_is_bounded(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule 0.16 structurally, on the copy path: no NumPy call of the renderers and no
    ``str.join`` receives more than FORMAT_SLICE elements, and at most FORMAT_SLICE elements
    are formatted between two ``time.sleep(FORMAT_PAUSE_S)``."""
    open_file(ctx, fixtures.path("big_table", "big_table.h5"))
    opened = grid_open(ctx, "/table")
    sizes: list[tuple[str, int]] = []
    events: list[tuple[str, int]] = []
    joins: list[int] = []
    monkeypatch.setattr(cells, "np", _NumpySpy(np, sizes))
    monkeypatch.setattr(timefmt, "np", _NumpySpy(np, sizes))
    original_take = cells._Pacer.take

    def take(self: Any, count: int) -> None:
        original_take(self, count)
        events.append(("take", count))

    monkeypatch.setattr(cells._Pacer, "take", take)
    original_sleep = time.sleep

    def sleep(seconds: float) -> None:
        if seconds == FORMAT_PAUSE_S:
            events.append(("sleep", 0))
        original_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    original_join = gj._str_join

    def join(sep: str, parts: Any) -> str:
        joins.append(len(parts))
        return original_join(sep, parts)

    monkeypatch.setattr(gj, "_str_join", join)
    request = copy_request(opened, (CellRange(0, 14_000, 0, 7),), headers=True, row_label="row")
    text, _, _ = run_copy(ctx, request)
    assert text.text.count("\n") == 14_000
    text.release()
    assert sizes
    assert max(n for _, n in sizes) <= FORMAT_SLICE
    assert joins
    assert max(joins) <= FORMAT_SLICE
    since_sleep = 0
    for kind, count in events:
        if kind == "sleep":
            since_sleep = 0
        else:
            since_sleep += count
            assert since_sleep <= FORMAT_SLICE
    assert any(kind == "sleep" for kind, _ in events)


def _heartbeat_gap(work: Callable[[], None] | None, seconds: float = 0.25) -> float:
    """The largest gap (ms) a 1 ms heartbeat thread saw while ``work`` ran (or while idle).
    The thread beats 5 times before the work starts, so its own start-up is not measured."""
    gaps: list[float] = []
    stop = threading.Event()
    ready = threading.Event()
    measuring = threading.Event()

    def beat() -> None:
        last = time.perf_counter()
        beats = 0
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            if measuring.is_set():
                gaps.append((now - last) * 1e3)
            last = now
            beats += 1
            if beats == 5:
                ready.set()

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        assert ready.wait(10)
        measuring.set()
        if work is None:
            stop.wait(seconds)
        else:
            work()
    finally:
        stop.set()
        thread.join()
    return max(gaps, default=0.0)


def test_copy_lets_a_heartbeat_thread_run(
    fixtures: FixtureStore, ctx: IoContext, record_property: Callable[[str, object], None]
) -> None:
    """A 65,536-row copy on this thread: a 1 ms heartbeat thread's max gap stays within the
    idle max gap + ``ui_limit(8)`` (median of 5 runs; RN21 rerun: Python loops 3.08 / 6.10 ms
    against 1.29-1.33 idle)."""
    open_file(ctx, fixtures.path("big_table", "big_table.h5"))
    opened = grid_open(ctx, "/table")
    value = next(i for i, c in enumerate(opened.columns) if c.name == "value")
    request = copy_request(opened, (CellRange(0, 65_536, value, value + 1),))

    def copy() -> None:
        text, _, _ = run_copy(ctx, request)
        assert text.rows == 65_536
        text.release()

    try:  # the swap in use, for the record (macOS; Windows has no sysctl)
        sysctl = ["sysctl", "vm.swapusage"]
        swap = subprocess.run(sysctl, capture_output=True, text=True, check=False).stdout
    except OSError:
        swap = ""
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    busy = [_heartbeat_gap(copy) for _ in range(5)]
    idle = [_heartbeat_gap(None) for _ in range(5)]
    record_property("copy_heartbeat_max_gap_ms", busy)
    record_property("idle_heartbeat_max_gap_ms", idle)
    record_property("swap", swap.strip())
    record_property("load", load)
    assert statistics.median(busy) <= statistics.median(idle) + ui_limit(8), (busy, idle, load)


def test_copy_of_a_scalar_and_a_one_dimensional_dataset(
    fixtures: FixtureStore, ctx: IoContext
) -> None:
    path = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, path)
    scalar = grid_open(ctx, "/shapes/scalar_compound")
    columns = scalar.columns
    request = CopyRequest(
        view=VIEW,
        gen=0,
        file_id=1,
        path="/shapes/scalar_compound",
        selection=GridSelection(scalar.spec, (0, 1), None, None, (), False),
        columns=columns,
        column_index=tuple(range(len(columns))),
        ranges=(CellRange(0, 1, 0, len(columns)),),
        headers=False,
        header_texts=(),
        row_label=None,
        precisions=tuple(None for _ in columns),
    )
    text, _, _ = run_copy(ctx, request)
    value = reference(path, "/shapes/scalar_compound")
    assert text.text.split("\t")[0] == str(value["id"])
    text.release()
    strings = grid_open(ctx, "/dtypes/vlen_utf8")
    text, _, _ = run_copy(ctx, copy_request(strings, (CellRange(0, 8, 0, 1),)))
    raw = reference(path, "/dtypes/vlen_utf8")
    spec = strings.columns[0]
    one = [cells.copy_texts(np.array([value], dtype=object), spec)[0] for value in raw]
    assert text.text == "\n".join(cells.tsv_field(t) for t in one)
    assert one[0] == raw[0].decode("utf-8")
    text.release()


def test_specs_for_copy_match_column_specs(fixtures: FixtureStore, ctx: IoContext) -> None:
    """The opened columns are ``colspec.column_specs`` of the NodeInfo with the conventions the
    open read (the controller copies with them)."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    opened = grid_open(ctx, "/dtypes/time_cf")
    fixed = {name: value for path, name, value in opened.attrs if path == opened.info.path}
    pending = frozenset(n for p, names in opened.pending if p == opened.info.path for n in names)
    expected: tuple[ColumnSpec, ...] = column_specs(
        opened.info, fixed, dict(opened.root_attrs), pending=pending
    )
    assert opened.columns == expected


# ---------------------------------------------------------------------------------- edge cases
def test_a_wide_request_slices_itself_after_20_ms(fixtures: FixtureStore, ctx: IoContext) -> None:
    """Every column group of the 2,340-field compound, cold: the request delivers what it read
    after GRID_SLICE_MS and goes on; no slice runs much past it (one tile's read at most)."""
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    opened = grid_open(ctx, "/dtypes/compound_wide")
    request = tile_request(opened, (0, 100), (0, opened.geometry.ncols))
    tiles_ms: list[float] = []
    slices_ms: list[float] = []
    original = gj.read_tile
    deliveries: list[GridTiles] = []
    job: Callable[..., object] = functools.partial(job_grid_tiles, request=request)
    with pytest.MonkeyPatch.context() as patch:

        def timed(*args: Any) -> GridTile:
            t0 = time.perf_counter()
            try:
                return original(*args)
            finally:
                tiles_ms.append((time.perf_counter() - t0) * 1e3)

        patch.setattr(gj, "read_tile", timed)
        while True:
            t0 = time.perf_counter()
            result = job(ctx, token())
            slices_ms.append((time.perf_counter() - t0) * 1e3)
            if isinstance(result, Continue):
                assert isinstance(result.value, GridTiles)
                deliveries.append(result.value)
                job = result.next_job
                continue
            assert isinstance(result, GridTiles)
            deliveries.append(result)
            break
    assert [t.key for d in deliveries for t in d.tiles] == list(request.keys)
    if sum(tiles_ms) > 2 * gj.GRID_SLICE_MS:
        assert len(deliveries) >= 2
    for elapsed in slices_ms:
        assert elapsed <= gj.GRID_SLICE_MS + max(tiles_ms) + ui_limit(5)
    for d in deliveries:
        d.release()


def test_the_far_corner_of_ten_billion_rows(fixtures: FixtureStore, ctx: IoContext) -> None:
    """``/grid_1e10x1e6``: the last row and column are read exactly (Python ints all the way,
    rule 0.12); the value is ``row * 10**6 + col``."""
    open_file(ctx, fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = grid_open(ctx, "/grid_1e10x1e6")
    geometry = opened.geometry
    rows, cols = geometry.nrows, geometry.ncols
    assert (rows, cols) == (10**10, 10**6)
    tiles = tiles_of(ctx, tile_request(opened, (rows - 3, rows), (cols - 2, cols)))
    assert len(tiles) == 1
    tile = tiles[0]
    assert tile.rows[1] == rows
    assert tile.cols[1] == cols
    assert all(type(x) is int for x in (*tile.rows, *tile.cols))
    assert int(tile.data[-1, -1]) == (rows - 1) * 10**6 + (cols - 1) == 10**16 - 1
    release_all(tiles)
    last = rows - 1
    text, _, _ = run_copy(ctx, copy_request(opened, (CellRange(last, rows, cols - 1, cols),)))
    assert text.text == str(10**16 - 1)
    text.release()


def test_a_wide_matrix_copy_formats_each_run_of_columns_with_one_call(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W3-B's wide-copy fix, directly (wave-3a gate): the consecutive columns of a matrix that
    share one ``ColumnSpec`` are formatted by one ``cells.copy_texts`` call per row chunk (one
    call per column made "Copy First 100,000 Columns" a single 32 s I/O task), the texts are
    split back per column in order, and rule 0.16 still holds: the call formats at most
    FORMAT_SLICE elements between two pauses, and no join receives more."""
    path = fixtures.path("huge_sparse", "huge_sparse.h5")
    open_file(ctx, path)
    opened = grid_open(ctx, "/grid_1e10x1e6")
    calls: list[int] = []
    original = cells.copy_texts

    def copy_texts(values: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(int(np.asarray(values).size))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(cells, "copy_texts", copy_texts)
    sizes: list[tuple[str, int]] = []
    monkeypatch.setattr(cells, "np", _NumpySpy(np, sizes))
    joins: list[int] = []
    original_join = gj._str_join

    def join(sep: str, parts: Any) -> str:
        joins.append(len(parts))
        return original_join(sep, parts)

    monkeypatch.setattr(gj, "_str_join", join)
    events: list[tuple[str, int]] = []
    original_take = cells._Pacer.take

    def take(self: Any, count: int) -> None:
        original_take(self, count)
        events.append(("take", count))

    monkeypatch.setattr(cells._Pacer, "take", take)
    original_sleep = time.sleep

    def sleep(seconds: float) -> None:
        if seconds == FORMAT_PAUSE_S:
            events.append(("sleep", 0))
        original_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    first = 10**10 - 3
    request = copy_request(opened, (CellRange(first, first + 3, 1_000, 6_000),))
    assert len({id(c) for c in request.columns}) == 1  # one shared spec: one run
    text, _, _ = run_copy(ctx, request)
    assert calls == [3 * 5_000]
    # the corner chunk holds row * 10**6 + col; the unwritten chunks right of it the fill, -1
    values = reference(path, "/grid_1e10x1e6", (slice(first, 10**10), slice(1_000, 6_000)))
    assert int(values[0, 0]) == first * 10**6 + 1_000
    assert int(values[-1, -1]) == -1
    want = "\n".join("\t".join(str(int(v)) for v in row) for row in values)
    assert text.text == want
    text.release()
    # the run's block reaches copy_texts whole (rows × columns ≤ 65,536 per row chunk); only
    # ``np.asarray`` sees it, and of an ndarray that is the array itself, not a formatting call
    assert {name for name, n in sizes if n > FORMAT_SLICE} == {"asarray"}
    assert max(joins) <= FORMAT_SLICE
    # the one call still formats at most FORMAT_SLICE elements between two pauses
    since_sleep = 0
    for kind, count in events:
        since_sleep = 0 if kind == "sleep" else since_sleep + count
        assert since_sleep <= FORMAT_SLICE
    assert sum(count for kind, count in events if kind == "take") == 3 * 5_000
    assert sum(1 for kind, _ in events if kind == "sleep") >= 3


def test_empty_and_zero_size_datasets(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_file(ctx, fixtures.path("zoo", "zoo.h5"))
    for path in ("/shapes/zero_1d", "/shapes/zero_2d", "/shapes/zero_cols", "/shapes/zero_3d"):
        opened = grid_open(ctx, path)
        assert opened.spec.sliders == ()
        request = tile_request(opened, (0, 40), (0, 20))
        assert request.keys == ()
        result = job_grid_tiles(ctx, token(), request=request)
        assert isinstance(result, GridTiles)
        assert (result.tiles, result.failed, result.final) == ((), (), True)
    compound = grid_open(ctx, "/shapes/zero_compound")
    assert [c.name for c in compound.columns] == ["a", "b", "c"]
    assert compound.geometry.nrows == 0
    null = grid_open(ctx, "/shapes/null_f4")
    assert null.info.is_empty
    assert (null.geometry.kind, null.geometry.nrows) == ("plain", 0)
    scalar = grid_open(ctx, "/shapes/scalar_f8")
    tiles = tiles_of(ctx, tile_request(scalar, (0, 1), (0, 1)))
    assert [t.kind for t in tiles] == ["scalar"]
    assert tiles[0].data.shape == ()
    release_all(tiles)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot delete an open file")
def test_a_deleted_file_fails_the_request(
    fixtures: FixtureStore, tmp_path: Path, ctx: IoContext, budget: MemoryBudget
) -> None:
    path = tmp_path / "zoo.h5"
    shutil.copy(fixtures.path("zoo", "zoo.h5"), path)
    open_file(ctx, path)
    opened = grid_open(ctx, "/dtypes/float64")
    path.unlink()
    with pytest.raises(TinyH5Error) as raised:
        job_grid_tiles(ctx, token(), request=tile_request(opened, (0, 10), (0, 1)))
    assert type(raised.value).__name__ == "FileGoneError"
    with pytest.raises(TinyH5Error):
        run_copy(ctx, copy_request(opened, (CellRange(0, 2, 0, 1),)))
    assert budget.used(READ_SCRATCH) == 0
    assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes


def test_unicode_paths(tmp_path: Path, ctx: IoContext) -> None:
    folder = tmp_path / "données é 数据"
    folder.mkdir()
    path = folder / "fichier 数据.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("组 ✓")
        g.create_dataset("值 ü", data=np.arange(12.0).reshape(3, 4))
        g["值 ü"].attrs["units"] = np.bytes_("m")
    open_file(ctx, path)
    opened = grid_open(ctx, "/组 ✓/值 ü")
    assert ("/组 ✓/值 ü", "units", b"m") in opened.attrs
    tiles = tiles_of(ctx, tile_request(opened, (0, 3), (0, 4)))
    np.testing.assert_array_equal(tiles[0].data, np.arange(12.0).reshape(3, 4))
    release_all(tiles)
    request = CellRequest(VIEW, 0, 1, "/组 ✓/值 ü", (2, 3), None, (), "值", 8)
    value = job_grid_cell(ctx, token(), request=request)
    assert value.text == "11.0"
    value.release()
    text, _, _ = run_copy(ctx, copy_request(opened, (CellRange(0, 1, 0, 2),)))
    assert text.text == "0.0\t1.0"
    text.release()


# ---------------------------------------------------------------------------------- M4
def test_describe_columns_is_the_first_half_of_the_open(
    fixtures: FixtureStore, ctx: IoContext
) -> None:
    """``describe_columns`` (M4 4.2.7) gives exactly what ``job_grid_open`` reports of the
    dataset (no behaviour change): NodeInfo, column specs, scales, attributes and pending
    conventions; a group is refused as before."""
    zoo = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, zoo)
    handle = ctx.handle(1)
    for path in ("/dtypes/compound_nested", "/dtypes/time_cf", "/netcdf/temperature"):
        described = gj.describe_columns(ctx, handle, path, token())
        assert isinstance(described, gj.DatasetColumns)
        assert_plain(described, max_items=None)
        opened = grid_open(ctx, path)
        assert described.info is opened.info
        assert described.columns == opened.columns
        assert described.scales == opened.scales
        assert described.attrs == opened.attrs
        assert described.root_attrs == opened.root_attrs
        assert described.pending == opened.pending
    with pytest.raises(ObjectNotFoundError):
        gj.describe_columns(ctx, handle, "/dtypes", token())
    other = IoContext(MemoryBudget(64 * MiB))
    try:
        open_file(other, zoo)
        with pytest.raises(TinyH5Error):  # a handle this context does not hold
            gj.describe_columns(ctx, other.handle(1), "/dtypes/float64", token())
    finally:
        other.close_all()


# ---------------------------------------------------------------------------------- M5a extractions
@dataclasses.dataclass(frozen=True)
class _Group:
    """A ``CopyLike`` that is not a CopyRequest (the export's per-group request)."""

    path: str
    columns: tuple[ColumnSpec, ...]
    column_index: tuple[int, ...]


def test_copy_column_values_without_the_cache(fixtures: FixtureStore, ctx: IoContext) -> None:
    """M5a 4.2.7: ``use_cache=False`` reads the same values and leaves the BlockCache as it
    was; a plain ``CopyLike`` reads matrix runs, records and scalars as the copy does."""
    zoo = fixtures.path("zoo", "zoo.h5")
    open_file(ctx, zoo)
    handle = ctx.handle(1)
    slicer = ctx.slicer
    matrix = grid_open(ctx, "/layouts/chunked_all_builtin")
    logicals = (*range(100, 140), *range(3, 10), 250)
    group = _Group(matrix.path, tuple(matrix.columns[0] for _ in logicals), logicals)
    before = slicer.cache.stats
    leases: list[BudgetLease] = []
    try:
        cold = gj.copy_column_values(
            slicer,
            handle,
            group,
            matrix.spec,
            start=5,
            stop=70,
            allowance=0,
            leases=leases,
            use_cache=False,
        )
        after = slicer.cache.stats
        assert (after.inserts, after.hits, after.entries) == (
            before.inserts,
            before.hits,
            before.entries,
        )
        assert [n for n, _, block in cold] == [40, 7, 1]
        assert all(block for _, _, block in cold)
        reference_box = reference(zoo, "/layouts/chunked_all_builtin")[5:70]
        joined = np.concatenate([values for _, values, _ in cold], axis=1)
        np.testing.assert_array_equal(joined, reference_box[:, list(logicals)])
        warm = gj.copy_column_values(
            slicer, handle, group, matrix.spec, start=5, stop=70, allowance=0, leases=leases
        )
        assert slicer.cache.stats.inserts > after.inserts  # the grid's reads fill the cache
        for (_, a, _), (_, b, _) in zip(cold, warm, strict=True):
            np.testing.assert_array_equal(a, b)
        transposed = gj.copy_column_values(
            slicer,
            handle,
            _Group(matrix.path, (matrix.columns[0],), (12,)),
            matrix.spec.swapped(),
            start=0,
            stop=200,
            allowance=0,
            leases=leases,
            use_cache=False,
        )
        np.testing.assert_array_equal(transposed[0][1][:, 0], reference_column(zoo, 12))
        records = grid_open(ctx, "/dtypes/compound_nested")
        leaves = _Group(
            records.path, records.columns[::-1], tuple(range(len(records.columns)))[::-1]
        )
        got = gj.copy_column_values(
            slicer,
            handle,
            leaves,
            records.spec,
            start=1,
            stop=3,
            allowance=0,
            leases=leases,
            use_cache=False,
        )
        assert len(got) == len(records.columns)
        assert all(n == 1 and not block for n, _, block in got)
        scalar = grid_open(ctx, "/shapes/scalar_f8")
        one = gj.copy_column_values(
            slicer,
            handle,
            _Group(scalar.path, scalar.columns, (0,)),
            scalar.spec,
            start=0,
            stop=1,
            allowance=0,
            leases=leases,
            use_cache=False,
        )
        assert one[0][1].shape == (1,)
    finally:
        for lease in leases:
            lease.release()


def reference_column(path: Path, column: int) -> Any:
    return reference(path, "/layouts/chunked_all_builtin", np.s_[column, 0:200])


def scaled_file(path: Path) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("m", data=np.arange(6 * 500, dtype="<i4").reshape(6, 500))
        cols = f.create_dataset("cols", data=np.linspace(0.0, 1.0, 500) ** 3)
        cols.attrs.create("units", np.bytes_(b"seconds since 2001-01-01"))  # fixed-length
        cols.make_scale("cols")
        rows = f.create_dataset(
            "rows",
            data=np.array([f"r{i}" for i in range(6)], dtype=object),
            dtype=h5py.string_dtype(),
        )
        rows.make_scale("rows")
        f["m"].dims[1].attach_scale(cols)
        f["m"].dims[0].attach_scale(rows)
        f.create_dataset("plain", data=np.zeros((3, 4), dtype="<f8"))


def test_column_header_texts_equal_copy_with_headers(tmp_path: Path, ctx: IoContext) -> None:
    """The worker's header line: the column scale's canonical texts with the scale's own
    conventions (here CF times), as Copy with Headers renders a loaded column-scale tile; any
    order of columns (a dense range or runs); the logical index without a scale."""
    path = tmp_path / "scaled.h5"
    scaled_file(path)
    open_file(ctx, path)
    handle = ctx.handle(1)
    opened = grid_open(ctx, "/m")
    scale = next(s for s in opened.scales if s.dim == 1)
    assert scale.column is not None
    assert scale.column.kind == "cf_time"
    values = reference(path, "/cols")
    # the UI's _copy_header formats each loaded header cell alone
    every = [cells.copy_texts(values[i : i + 1], scale.column)[0] for i in range(500)]
    assert every[0] == "2001-01-01"  # its own precision, not its neighbours'
    for logicals in ([0, 1, 2], [499, 3, 250, 251], [*range(400, 500), *range(10)], [7]):
        got = gj.column_header_texts(ctx.slicer, handle, "/m", opened.spec, logicals)
        assert got == [every[i] for i in logicals]
        quick = gj.column_header_texts(ctx.slicer, handle, "/m", opened.spec, logicals, pace=False)
        assert quick == got
    sparse = [0, 10_000 // 25, 499]
    assert gj.column_header_texts(ctx.slicer, handle, "/m", opened.spec, sparse) == [
        every[i] for i in sparse
    ]
    assert gj.column_header_texts(ctx.slicer, handle, "/m", opened.spec, []) == []
    plain = grid_open(ctx, "/plain")
    assert gj.column_header_texts(ctx.slicer, handle, "/plain", plain.spec, [2, 0]) == ["2", "0"]
    swapped = opened.spec.swapped()  # columns are now the rows' dimension: its text scale
    assert gj.column_header_texts(ctx.slicer, handle, "/m", swapped, [5, 0]) == ["r5", "r0"]


def test_row_label_texts_without_pacing(
    tmp_path: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "scaled.h5"
    scaled_file(path)
    open_file(ctx, path)
    handle = ctx.handle(1)
    opened = grid_open(ctx, "/m")
    paced = gj.row_label_texts(ctx.slicer, handle, "/m", opened.spec, "rows", 1, 4)
    assert paced == ["r1", "r2", "r3"]
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    assert (
        gj.row_label_texts(ctx.slicer, handle, "/m", opened.spec, "rows", 1, 4, pace=False) == paced
    )
    assert sleeps == []
    assert gj.row_label_texts(ctx.slicer, handle, "/m", opened.spec, "row", 2, 5) == ["2", "3", "4"]
    assert gj.row_label_texts(ctx.slicer, handle, "/m", opened.spec, None, 0, 2) == ["0", "1"]
    assert sleeps == []  # row numbers read nothing

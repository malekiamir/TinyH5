"""Grid payloads (M3 contract 4.2.6) are plain and pickle; ``FakeGrid`` (the GridPort fake of
``tests/fakes/grid.py``) builds them as the grid services do; ``FakeWorker`` answers the three
M3 worker operations (contract 3.5) and injects their failures."""

from __future__ import annotations

import dataclasses
import os
import pickle
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests import guard
from tests.conftest import FixtureStore
from tests.fakes import grid as fake_grid_module
from tests.fakes.browse import FakeBrowse
from tests.fakes.grid import (
    CANCELLED,
    COPY_MAX_CELLS,
    TILE_SEQ_ITEMS,
    TILE_TEXT_BYTES,
    FakeGrid,
    linear_values,
)
from tests.fakes.worker import (
    ATTR_TEXT_MAX,
    CONVENTION_TEXT_MAX,
    CONVENTION_TOO_LONG,
    WORKER_CRASHED,
    FakeWorker,
)
from tests.services.plain import assert_plain
from tinyh5.core.budget import DECODED_STRINGS, READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import FileChangedError
from tinyh5.core.filehandle import FileKey, LocalH5File
from tinyh5.core.nodeinfo import ENTRY_DATASET, ENTRY_GROUP, child_entries, inspect_node
from tinyh5.core.refs import RefCell, locate_addresses, resolve_refs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services.cells import copy_texts
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.describe import format_value
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    Conventions,
    CopyProgress,
    CopyRequest,
    CopyText,
    GridFailed,
    GridOpened,
    GridTile,
    GridTiles,
    LocatedAddrs,
    ScaleSpec,
    TileFailure,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    CellRange,
    GridSelection,
    SliceSpec,
    TileGeometry,
    TileKey,
)
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.ports import GridPort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_protocol import WOp, WReply, WRequest

VIEW: ViewKey = ("grid", 0)
VIS = ("grid-vis", VIEW)
ZOO = 1
HUGE = 2
BAD = 3

gui = pytest.mark.gui


def _roundtrip(value: object) -> Any:
    return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def huge(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def bad(fixtures: FixtureStore) -> Path:
    return fixtures.path("bad", "bad_filter.h5")


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def zoo_handle(zoo: Path) -> Iterator[LocalH5File]:
    with LocalH5File(zoo, MemoryBudget(256 * MiB)) as handle:
        handle.open()
        yield handle


class Recorder:
    """Every signal of a FakeGrid (or GridService), in order: ``(name, value)``."""

    NAMES = (
        "opened",
        "tilesReady",
        "conventionsReady",
        "pathsReady",
        "cellReady",
        "copyProgress",
        "copyReady",
        "failed",
    )

    def __init__(self, grid: FakeGrid) -> None:
        self.items: list[tuple[str, Any]] = []
        for name in self.NAMES:
            getattr(grid, name).connect(lambda value, n=name: self.items.append((n, value)))

    def of(self, name: str) -> list[Any]:
        return [v for n, v in self.items if n == name]

    def last(self, name: str) -> Any:
        values = self.of(name)
        assert values, f"no {name} among {[n for n, _ in self.items]}"
        return values[-1]

    def clear(self) -> None:
        self.items.clear()


@pytest.fixture
def grid(
    qtbot: QtBot, budget: MemoryBudget, zoo: Path, huge: Path, bad: Path
) -> Iterator[FakeGrid]:
    fake = FakeGrid(budget, delay_ms=None)
    fake.add_file(ZOO, zoo)
    fake.add_file(HUGE, huge)
    fake.add_file(BAD, bad)
    yield fake
    fake.close()
    assert budget.used(READ_SCRATCH) == 0


def _open(grid: FakeGrid, rec: Recorder, file_id: int, path: str) -> GridOpened:
    rec.clear()
    grid.open(VIEW, file_id, path)
    opened = rec.last("opened")
    assert isinstance(opened, GridOpened)
    return opened


def _request(
    opened: GridOpened,
    keys: list[TileKey],
    *,
    spec: SliceSpec | None = None,
    geometry: TileGeometry | None = None,
    gen: int | None = None,
) -> TileRequest:
    return TileRequest(
        VIEW,
        opened.gen if gen is None else gen,
        opened.file_id,
        opened.path,
        spec or opened.spec,
        geometry or opened.geometry,
        tuple(keys),
    )


def _viewport(opened: GridOpened, rows: int = 40, cols: int = 64) -> list[TileKey]:
    geo = opened.geometry
    return geo.tiles((0, min(rows, geo.nrows)), (0, min(cols, geo.ncols)), opened.spec)


def _read_tiles(grid: FakeGrid, rec: Recorder, request: TileRequest) -> GridTiles:
    rec.clear()
    grid.request_tiles(request, priority=Priority.VISIBLE, key=VIS)
    tiles = rec.last("tilesReady")
    assert isinstance(tiles, GridTiles)
    return tiles


def _direct(path: Path, name: str, selection: Any = ()) -> Any:
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:
        return f[name][selection]


# ================================================================================ payloads
def _payloads(grid: FakeGrid) -> list[object]:
    """One payload of each type, with real metadata and resolved references."""
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/compound_refs")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    temperature = _open(grid, rec, ZOO, "/netcdf/temperature")
    failure = TileFailure(TileKey(0, (0, None), (0,), 1, 0), plain_error("CorruptFileError", "x"))
    spec = opened.spec
    selection = GridSelection(spec, (0, 4), None, ("obj", "note"), (), reordered=True)
    copy = CopyRequest(
        VIEW,
        opened.gen,
        ZOO,
        opened.path,
        selection,
        (opened.columns[0], opened.columns[3]),
        (0, 3),
        (CellRange(0, 4, 0, 2),),
        headers=True,
        header_texts=("obj", "note"),
        row_label="row",
        precisions=(None, None),
        paths=((951, "/dtypes/int32"),),
    )
    for tile in tiles.tiles:
        tile.release()
    bare_tiles = GridTiles(
        VIEW,
        tiles.gen,
        tiles.file_id,
        tiles.path,
        tuple(dataclasses.replace(t, lease=None) for t in tiles.tiles),
        (failure,),
        final=True,
        elapsed_ms=1.5,
    )
    return [
        opened,
        temperature,
        *temperature.scales,
        _request(temperature, _viewport(temperature)),
        bare_tiles,
        *bare_tiles.tiles,
        failure,
        Conventions(VIEW, 3, ZOO, (("/dtypes/time_cf", "units", "seconds since 1970", None),)),
        LocatedAddrs(ZOO, ((951, "/dtypes/int32"),), (77,)),
        CellRequest(VIEW, 3, ZOO, "/dtypes/compound_refs", (2,), "note", ("note",), "note", 9),
        CellValue(VIEW, 3, ZOO, "/dtypes/int32", "int32[2]", "7", False, 0, None),
        copy,
        CopyProgress(VIEW, 5, 10),
        CopyText(VIEW, "a\tb", 1, 2, 0, None),
        GridFailed(VIEW, 3, ZOO, "/dtypes/int32", "tiles", plain_error("FileGoneError", "gone")),
    ]


def _fields(value: object) -> dict[str, object]:
    assert dataclasses.is_dataclass(value)
    assert not isinstance(value, type)
    return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}


@gui
def test_every_payload_is_plain_and_pickles(grid: FakeGrid) -> None:
    payloads = _payloads(grid)
    kinds = {type(p).__name__ for p in payloads}
    assert kinds == {
        "GridOpened", "ScaleSpec", "TileRequest", "GridTiles", "GridTile", "TileFailure",
        "Conventions", "LocatedAddrs", "CellRequest", "CellValue", "CopyRequest",
        "CopyProgress", "CopyText", "GridFailed",
    }  # fmt: skip
    for payload in payloads:
        assert_plain(payload, max_items=None)
        back: Any = _roundtrip(payload)
        assert f"{type(back)}" == f"{type(payload)}"
        if isinstance(payload, GridTile):
            assert back.key == payload.key
            assert back.leaves == payload.leaves
            assert back.data.tobytes() == payload.data.tobytes() or back.data.dtype.hasobject
            assert back.refs == payload.refs
        elif isinstance(payload, (GridOpened, GridTiles)):
            assert back.path == payload.path
            assert back.gen == payload.gen
        else:
            assert _fields(back) == _fields(payload), type(payload).__name__


def _zoo_datasets(handle: LocalH5File) -> list[str]:
    """Every dataset of zoo once (deduplicated by address; the deep chain's groups beyond depth
    6 hold no dataset and would cost O(depth²) to list)."""
    seen: set[int] = set()
    out: list[str] = []
    stack = [("/", 0)]
    while stack:
        group, depth = stack.pop()
        entries = child_entries(handle, group, 0, 10_000)
        for name, kind, addr in zip(entries.names, entries.kinds, entries.addrs, strict=True):
            if addr in seen:
                continue
            seen.add(addr)
            child = f"{group.rstrip('/')}/{name}"
            if kind == ENTRY_GROUP and depth < 6:
                stack.append((child, depth + 1))
            elif kind == ENTRY_DATASET:
                out.append(child)
    return sorted(out)


def _without_leases(value: object) -> object:
    if isinstance(value, GridTiles):
        return dataclasses.replace(
            value, tiles=tuple(dataclasses.replace(t, lease=None) for t in value.tiles)
        )
    if isinstance(value, (GridTile, CellValue, CopyText)):
        return dataclasses.replace(value, lease=None)
    return value


@gui
def test_every_zoo_dataset_gives_plain_payloads(
    qtbot: QtBot, zoo: Path, zoo_handle: LocalH5File
) -> None:
    """Wave 2-0 gate: every dataset of zoo through FakeGrid (open, the first and the last
    viewport with its scale sources, a popover of cell 0, a copy of the corner): every payload
    passes ``assert_plain(max_items=None)`` and pickles once its lease is None; nothing stays
    reserved. The wave-2 agents test against FakeGrid on these datasets."""
    names = _zoo_datasets(zoo_handle)
    assert len(names) >= 113
    budget = MemoryBudget(512 * MiB)
    grid = FakeGrid(budget, delay_ms=None)
    grid.add_file(ZOO, zoo)
    rec = Recorder(grid)
    kinds: set[str] = set()
    try:
        for name in names:
            rec.clear()
            grid.open(VIEW, ZOO, name)
            (signal, opened), *_ = rec.items
            if signal != "opened":
                assert signal == "failed"
                assert opened.op == "open"
                kinds.add("failed open")
                continue
            geo, spec = opened.geometry, opened.spec
            kinds.add(geo.kind)
            if geo.nrows == 0 or geo.ncols == 0:
                kinds.add("empty")
            else:
                for rows, cols in (
                    ((0, min(40, geo.nrows)), (0, min(20, geo.ncols))),
                    ((max(0, geo.nrows - 40), geo.nrows), (max(0, geo.ncols - 20), geo.ncols)),
                ):
                    keys = geo.tiles(rows, cols, spec)
                    sources: list[tuple[int, str, TileGeometry]] = []
                    for scale in opened.scales:
                        if scale.phantom:
                            continue
                        if scale.dim == spec.row_dim:
                            source = 1
                        elif scale.dim == spec.col_dim:
                            source = 2
                        else:
                            source = 3 + scale.dim
                        scale_geometry = TileGeometry.for_scale(scale.length)
                        sources.append((source, scale.path, scale_geometry))
                        keys += scale_geometry.tiles(rows, cols, spec, source=source)
                    request = dataclasses.replace(_request(opened, keys), sources=tuple(sources))
                    grid.request_tiles(request, priority=Priority.VISIBLE, key=VIS)
                index = tuple(0 for _ in spec.shape)
                column = opened.columns[0]
                grid.read_cell(
                    CellRequest(VIEW, opened.gen, ZOO, name, index, column.member,
                                column.member_path, "cell", -1)
                )  # fmt: skip
                if spec.row_dim >= 0:
                    ncols = min(2, geo.ncols)
                    nrows = min(3, geo.nrows)
                    columns = tuple(
                        opened.columns[min(i, len(opened.columns) - 1)] for i in range(ncols)
                    )
                    grid.copy(
                        CopyRequest(
                            VIEW, opened.gen, ZOO, name,
                            GridSelection(spec, (0, nrows), (0, ncols), None, (), reordered=False),
                            columns, tuple(range(ncols)), (CellRange(0, nrows, 0, ncols),),
                            headers=True, header_texts=tuple(c.name for c in columns),
                            row_label="row", precisions=(None,) * ncols,
                            paths=grid.paths_snapshot(ZOO),
                        ),
                        label="copy",
                    )  # fmt: skip
            for signal, value in rec.items:
                kinds.add(signal)
                assert_plain(value, max_items=None)
                back: Any = _roundtrip(_without_leases(value))
                assert type(back) is type(value)
                if signal == "failed":
                    assert value.op in ("tiles", "cell", "copy"), (name, value)
                    kinds.add(f"failed {value.op}")
                release = getattr(value, "release", None)
                if release is not None:
                    release()
    finally:
        grid.close()
    assert budget.used() == 0
    # Every kind of geometry and every result signal of a read was seen.
    assert {"plain", "matrix", "record", "scalar", "empty"} <= kinds
    assert {"opened", "tilesReady", "cellReady", "copyProgress", "copyReady"} <= kinds


@pytest.mark.parametrize(
    ("module", "names"),
    [
        (
            "tinyh5.services.grid_jobs",
            (
                "CELL_TEXT_IO_MAX",
                "TILE_TEXT_BYTES",
                "TILE_SEQ_ITEMS",
                "CONVENTION_VALUE_LIMIT",
                "COPY_MAX_CELLS",
                "COPY_TEXT_MAX_CHARS",
            ),
        ),
        ("tinyh5.services.grid_service", ("ADDR_CACHE_ENTRIES", "DISCARDED")),
    ],
)
def test_fake_grid_constants_match_the_grid_services(module: str, names: tuple[str, ...]) -> None:
    """``tests/fakes/grid.py`` copies the values of contract 4.2.7 and 4.3 (it was written before
    ``grid_jobs`` and ``grid_service`` existed): once they do, the copies must equal theirs."""
    real = pytest.importorskip(module, reason=f"{module} is written in wave 2 (W2-A)")
    for name in names:
        assert getattr(fake_grid_module, name) == getattr(real, name), name


@gui
def test_scale_specs_of_a_netcdf_variable(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/netcdf/temperature")
    assert [(s.dim, s.path, s.name, s.length, s.phantom) for s in opened.scales] == [
        (0, "/netcdf/time", "time", 24, False),
        (1, "/netcdf/lat", "lat", 10, False),
        (2, "/netcdf/lon", "lon", 20, False),
    ]
    assert all(type(s) is ScaleSpec and s.column is not None for s in opened.scales)
    # Their units are variable-length strings: left to the worker (contract 3.5).
    assert ("/netcdf/time", ("calendar", "units")) in opened.pending
    time_column = opened.scales[0].column
    assert time_column is not None
    assert time_column.pending
    assert opened.nbytes > 0


def test_positions_become_python_ints() -> None:
    key = TileKey(0, (0, None), (0,), 0, 0)
    tile = GridTile(key, "plain", (np.int64(0), np.int64(4)), (np.int32(0), 1), np.arange(4))  # type: ignore[arg-type]
    assert tile.rows == (0, 4)
    assert type(tile.rows[0]) is int
    assert type(tile.cols[0]) is int
    request = CellRequest(VIEW, 1, 1, "/x", (np.int64(2**62), np.uint8(3)), None, (), "x", -1)  # type: ignore[arg-type]
    assert request.index == (2**62, 3)
    assert all(type(i) is int for i in request.index)
    progress = CopyProgress(VIEW, np.int64(3), np.int64(9))  # type: ignore[arg-type]
    assert type(progress.rows_done) is int
    assert type(progress.rows_total) is int
    located = LocatedAddrs(1, ((np.uint64(951), "/a"),), (np.int64(77),))  # type: ignore[arg-type]
    assert located.paths == ((951, "/a"),)
    assert type(located.paths[0][0]) is int
    assert located.missing == (77,)
    assert type(located.missing[0]) is int
    with pytest.raises(TypeError):
        GridTile(key, "plain", (0.0, 4.0), (0, 1), np.arange(4))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CellRequest(VIEW, 1, 1, "/x", (1.5,), None, (), "x", -1)  # type: ignore[arg-type]
    # 64-bit positions survive exactly (rule 0.12).
    big = GridTile(key, "plain", (2**63 - 2, 2**63 - 1), (0, 1), np.arange(1))
    assert big.rows == (2**63 - 2, 2**63 - 1)


def test_copy_progress_fraction() -> None:
    assert CopyProgress(VIEW, 0, 0).fraction == 1.0
    assert CopyProgress(VIEW, 5, 10).fraction == 0.5
    assert CopyProgress(VIEW, 12, 10).fraction == 1.0
    assert CopyProgress(VIEW, 0, 10**10).fraction == 0.0


def test_tile_columns_of_every_kind() -> None:
    key = TileKey(0, (0, None), (0,), 0, 0)
    plain = GridTile(key, "plain", (0, 3), (0, 1), np.arange(3))
    assert plain.column(0).tolist() == [0, 1, 2]
    with pytest.raises(IndexError):
        plain.column(1)
    sub = GridTile(key, "plain", (0, 2), (0, 1), np.zeros((2, 3, 4), dtype=np.float32))
    assert sub.column(0).shape == (2, 3, 4)
    matrix = GridTile(key, "matrix", (0, 2), (5, 8), np.arange(6).reshape(2, 3))
    assert matrix.column(2).tolist() == [2, 5]
    with pytest.raises(IndexError):
        matrix.column(3)
    nested = np.dtype([("id", "<i4"), ("pos", [("x", "<f8"), ("err", [("sx", "<f4")])])])
    data = np.zeros(2, dtype=nested)
    data["pos"]["err"]["sx"] = [1.5, 2.5]
    record = GridTile(
        key, "record", (0, 2), (0, 3), data, leaves=(("id",), ("pos", "x"), ("pos", "err", "sx"))
    )
    assert record.column(2).tolist() == [1.5, 2.5]
    with pytest.raises(IndexError):
        record.column(3)
    scalar = GridTile(key, "scalar", (0, 1), (0, 1), np.array(7.5))
    assert scalar.column(0).tolist() == [7.5]
    one = np.zeros((), dtype=[("a", "<i4"), ("b", "<f8")])
    one["b"] = 2.5
    compound_scalar = GridTile(key, "scalar", (0, 1), (0, 2), one, leaves=(("a",), ("b",)))
    assert compound_scalar.column(1).tolist() == [2.5]


def test_release_is_idempotent_and_returns_every_lease() -> None:
    budget = MemoryBudget(64 * MiB)
    key = TileKey(0, (0, None), (0,), 0, 0)
    tiles = [
        GridTile(key, "plain", (0, 1), (0, 1), np.arange(1), nbytes=100,
                 lease=budget.reserve(READ_SCRATCH, 100))
        for _ in range(3)
    ]  # fmt: skip
    batch = GridTiles(VIEW, 1, 1, "/x", tuple(tiles), (), final=True, elapsed_ms=0.0)
    cell = CellValue(VIEW, 1, 1, "/x", "t", "x", False, 64, budget.reserve(DECODED_STRINGS, 64))
    text = CopyText(VIEW, "x", 1, 1, 50, budget.reserve(DECODED_STRINGS, 50))
    assert budget.used() == 414
    for _ in range(2):
        batch.release()
        cell.release()
        text.release()
    assert budget.used() == 0
    GridTile(key, "plain", (0, 1), (0, 1), np.arange(1)).release()  # no lease: nothing to do


def test_unresolved_references_are_not_plain(zoo_handle: LocalH5File) -> None:
    """Rule 0.21: a tile whose data still holds h5py references may not cross threads; the
    structured-array branch of ``check_plain`` sees reference fields [V6]."""
    slicer = Slicer(MemoryBudget(64 * MiB))
    try:
        with slicer.read(zoo_handle, ReadRequest("/dtypes/compound_refs")) as raw:
            data = raw.array.copy()
        with slicer.read(zoo_handle, ReadRequest("/dtypes/obj_refs")) as raw:
            refs = raw.array.copy()
    finally:
        slicer.close()
    key = TileKey(0, (0, None), (0,), 0, 0)
    record = GridTile(key, "record", (0, 4), (0, 4), data, leaves=(("obj",), ("reg",)))
    with pytest.raises(AssertionError, match="Reference"):
        assert_plain(record, max_items=None)
    batch = GridTiles(VIEW, 1, 1, "/x", (record,), (), final=True, elapsed_ms=0.0)
    with pytest.raises(AssertionError, match="Reference"):
        assert_plain(batch, max_items=None)
    plain = GridTile(key, "plain", (0, 4), (0, 1), refs)
    with pytest.raises(AssertionError, match="Reference"):
        assert_plain(plain, max_items=None)
    # Once resolved and replaced by None (what the I/O thread delivers), it is plain.
    cells = resolve_refs(zoo_handle, refs)
    refs[...] = None
    resolved = GridTile(key, "plain", (0, 4), (0, 1), refs, refs={0: cells})
    assert_plain(resolved, max_items=None)


# ================================================================================ FakeGrid
@gui
def test_fake_grid_is_a_grid_port(grid: FakeGrid) -> None:
    port: GridPort = grid  # checked by mypy: FakeGrid implements every GridPort method
    assert port.worker_available()
    assert port.bump(VIEW) == 1
    assert grid.calls("bump")[0].args == {"view": VIEW, "gen": 1}


@gui
def test_open_payloads(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    int32 = _open(grid, rec, ZOO, "/dtypes/int32")
    assert int32.gen == 1
    assert int32.view == VIEW
    assert int32.file_id == ZOO
    assert int32.spec == SliceSpec((5,), 0, None, (0,))
    assert (int32.geometry.kind, int32.geometry.nrows, int32.geometry.ncols) == ("plain", 5, 1)
    assert [c.kind for c in int32.columns] == ["int"]
    assert int32.pending == ()
    assert int32.info is grid.slicer.info(grid._handle(grid._files[ZOO]), "/dtypes/int32")

    time_cf = _open(grid, rec, ZOO, "/dtypes/time_cf")
    assert time_cf.pending == (("/dtypes/time_cf", ("calendar", "units")),)
    assert time_cf.columns[0].pending
    assert time_cf.columns[0].width_chars >= 29

    compound = _open(grid, rec, ZOO, "/shapes/compound_2d")
    assert compound.spec == SliceSpec((1000, 4), 0, None, (0, 0))
    assert compound.geometry.kind == "record"
    assert compound.geometry.ncols == 3

    six = _open(grid, rec, ZOO, "/shapes/six_d")
    assert (six.spec.row_dim, six.spec.col_dim, six.spec.sliders) == (4, 5, (0, 1, 2, 3))

    for path in ("/shapes/null_f4", "/shapes/zero_3d", "/shapes/scalar_compound"):
        assert_plain(_open(grid, rec, ZOO, path), max_items=None)

    rec.clear()
    grid.open(VIEW, ZOO, "/groups")
    failed = rec.last("failed")
    assert isinstance(failed, GridFailed)
    assert failed.op == "open"
    assert failed.error.kind == "ObjectNotFoundError"
    grid.open(VIEW, 99, "/x")
    assert rec.last("failed").error.kind == "FileGoneError"


@gui
def test_seed_read_sizes_variable_length_tiles(grid: FakeGrid, budget: MemoryBudget) -> None:
    rec = Recorder(grid)
    long_text = _open(grid, rec, ZOO, "/dtypes/long_text")
    # One 1 MiB value among two: the seed read recorded the estimate, the tile is byte-bound.
    assert long_text.geometry.elem_bytes > 100_000
    assert long_text.geometry.tile_rows <= 4
    assert budget.used(READ_SCRATCH) == 0  # the seed result was released at once


@gui
def test_tiles_equal_plain_reads_in_grid_orientation(grid: FakeGrid, zoo: Path) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/netcdf/temperature")
    assert (opened.spec.row_dim, opened.spec.col_dim) == (1, 2)
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    (tile,) = tiles.tiles
    assert tiles.final
    assert not tiles.failed
    assert tile.kind == "matrix"
    np.testing.assert_array_equal(tile.data, _direct(zoo, "netcdf/temperature", 0))
    assert tile.nbytes == tile.data.nbytes
    assert tile.lease is not None
    assert tile.lease.nbytes == tile.nbytes
    tile.release()

    # Swapped dimensions: rows are axis 2, columns axis 1 (transposed, as ``.T``).
    swapped = opened.spec.swapped().with_index(0, 5)
    geometry = TileGeometry.for_dataset(
        opened.info, swapped, block_cache_limit=1 << 30, elem_bytes=0, cache_bypass=False
    )
    keys = geometry.tiles((0, 20), (0, 10), swapped)
    tiles = _read_tiles(grid, rec, _request(opened, keys, spec=swapped, geometry=geometry))
    (tile,) = tiles.tiles
    assert tile.rows == (0, 20)
    assert tile.cols == (0, 10)
    np.testing.assert_array_equal(tile.data, _direct(zoo, "netcdf/temperature", 5).T)
    tile.release()

    # Scale sources travel in the same request (row labels: the lat scale).
    lat = opened.scales[1]
    scale_geometry = TileGeometry.for_scale(lat.length)
    scale_keys = scale_geometry.tiles((0, 10), (0, 20), opened.spec, source=1)
    request = dataclasses.replace(
        _request(opened, _viewport(opened) + scale_keys),
        sources=((1, lat.path, scale_geometry),),
    )
    tiles = _read_tiles(grid, rec, request)
    data_tile, scale_tile = tiles.tiles
    assert data_tile.key.source == 0
    assert scale_tile.key.source == 1
    assert scale_tile.kind == "plain"
    np.testing.assert_array_equal(scale_tile.data, _direct(zoo, "netcdf/lat"))
    tiles.release()


@gui
def test_record_tiles_resolve_references(grid: FakeGrid, zoo_handle: LocalH5File) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/compound_refs")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    (tile,) = tiles.tiles
    assert tile.kind == "record"
    assert tile.leaves == (("obj",), ("reg",), ("kind",), ("note",))
    assert_plain(tiles, max_items=None)
    assert set(tile.refs) == {0, 1}
    assert all(isinstance(c, RefCell) for cells in tile.refs.values() for c in cells)
    assert [c.kind for c in tile.refs[0]] == ["object", "object", "object", "null"]
    assert [c.kind for c in tile.refs[1]] == ["region", "region", "region", "null"]
    assert tile.refs[1][0].region == "[2:5, 3:4]"
    assert tile.column(0).tolist() == [None] * 4
    assert tile.column(1).tolist() == [None] * 4
    assert tile.column(3).tolist() == [b"first", "ünïcödé".encode(), "emoji 🚀".encode(), b""]
    found = locate_addresses(zoo_handle, [c.addr for c in tile.refs[0][:3]])
    assert [found[c.addr] for c in tile.refs[0][:3]] == [
        "/dtypes/int32",
        "/groups/empty",
        "/types/compound_t",
    ]
    tiles.release()
    plain = _open(grid, rec, ZOO, "/dtypes/obj_refs")
    tiles = _read_tiles(grid, rec, _request(plain, _viewport(plain)))
    assert [c.kind for c in tiles.tiles[0].refs[0]] == ["object", "object", "object", "null"]
    assert tiles.tiles[0].data.tolist() == [None] * 4
    tiles.release()


@gui
def test_long_values_are_clipped_with_their_lengths(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/long_text")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    (tile,) = tiles.tiles
    assert tile.lengths[0].tolist() == [1_048_576, -1]
    assert len(tile.data[0]) == TILE_TEXT_BYTES
    assert len(tile.data[1]) < TILE_TEXT_BYTES
    assert tile.nbytes < 20_000  # a 1 MiB value costs 4 KiB in the tile store
    tiles.release()
    opened = _open(grid, rec, ZOO, "/dtypes/vlen_f8_big")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    (tile,) = tiles.tiles
    assert tile.lengths[0].tolist() == [-1, 2**17, -1, -1]
    assert tile.data[1].shape == (TILE_SEQ_ITEMS,)
    assert tile.data[1][-1] == 255 * 0.25
    tiles.release()


@gui
def test_tile_and_request_failures(grid: FakeGrid, budget: MemoryBudget) -> None:
    rec = Recorder(grid)
    gz = _open(grid, rec, BAD, "/gz")
    keys = gz.geometry.tiles((0, gz.geometry.nrows), (0, 1), gz.spec)
    tiles = _read_tiles(grid, rec, _request(gz, keys))
    assert not tiles.tiles
    assert [f.error.kind for f in tiles.failed] == ["FilterUnavailableError"]
    assert "mystery" in tiles.failed[0].error.user_message

    matrix = _open(grid, rec, ZOO, "/layouts/contiguous")
    keys = matrix.geometry.tiles((0, 100), (0, 100), matrix.spec)
    assert len(keys) == 2  # 256 x 64 tiles: one tile row, two column tiles
    grid.fail("tile", match=lambda key: key.tc == 1)
    tiles = _read_tiles(grid, rec, _request(matrix, keys))
    assert [t.key.tc for t in tiles.tiles]
    assert all(t.key.tc != 1 for t in tiles.tiles)
    assert [f.key.tc for f in tiles.failed] == [1]
    tiles.release()

    grid.fail("tiles", FileChangedError("zoo.h5"))
    rec.clear()
    grid.request_tiles(_request(matrix, keys), priority=Priority.VISIBLE, key=VIS)
    failed = rec.last("failed")
    assert failed.op == "tiles"
    assert failed.error.kind == "FileChangedError"
    assert not rec.of("tilesReady")
    assert budget.used(READ_SCRATCH) == 0


@gui
def test_heavy_dataset_reads_through_its_box(grid: FakeGrid, budget: MemoryBudget) -> None:
    """At 512 MiB the 128 MiB chunk bypasses its cache: tiles are read through 4,096 × 512
    boxes, one decode serves the box, and each tile is a copy of its own (3.4)."""
    rec = Recorder(grid)
    opened = _open(grid, rec, HUGE, "/bigchunk_128m")
    geo = opened.geometry
    assert geo.heavy
    assert (geo.box_rows, geo.box_cols) == (4096, 512)
    keys = geo.tiles((0, 20), (0, 128), opened.spec)
    assert len(keys) == 2
    assert geo.box_key(keys[0]) == geo.box_key(keys[1])
    tiles = _read_tiles(grid, rec, _request(opened, keys))
    first, second = tiles.tiles
    assert second.cache_hits >= 1
    for tile in (first, second):
        assert tile.data.base is None
        assert tile.data.flags.c_contiguous
        assert tile.lease is not None
        assert tile.lease.nbytes == tile.data.nbytes
    assert not np.shares_memory(first.data, second.data)
    assert budget.used(READ_SCRATCH) == first.nbytes + second.nbytes
    tiles.release()


@gui
def test_delays_partial_deliveries_coalescing_and_bumps(
    qtbot: QtBot, grid: FakeGrid, budget: MemoryBudget
) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/layouts/contiguous")
    keys = opened.geometry.tiles((0, 100), (0, 100), opened.spec)
    grid.delay_ms = 0
    grid.tiles_per_delivery = 1
    rec.clear()
    grid.request_tiles(_request(opened, keys), priority=Priority.VISIBLE, key=VIS)
    assert not rec.items  # delivered from the event loop
    qtbot.waitUntil(lambda: any(t.final for t in rec.of("tilesReady")), timeout=10_000)
    deliveries = rec.of("tilesReady")
    assert [t.final for t in deliveries] == [False] * (len(keys) - 1) + [True]
    assert [t.tiles[0].key for t in deliveries] == keys
    for batch in deliveries:
        batch.release()

    # A newer request with the same key takes over before the older one delivers.
    grid.paused = True
    rec.clear()
    grid.request_tiles(_request(opened, keys[:1]), priority=Priority.VISIBLE, key=VIS)
    grid.request_tiles(_request(opened, keys[1:2]), priority=Priority.VISIBLE, key=VIS)
    grid.request_tiles(_request(opened, keys[:1]), priority=Priority.PREFETCH, key="pre")
    assert grid.pending == 2
    grid.deliver()
    assert [b.tiles[0].key for b in rec.of("tilesReady")] == [keys[1], keys[0]]
    for batch in rec.of("tilesReady"):
        batch.release()

    # A bump drops what was requested before it, without reading.
    rec.clear()
    read_before = len(grid.tiles_read)
    grid.request_tiles(_request(opened, keys), priority=Priority.VISIBLE, key=VIS)
    assert grid.bump(VIEW) == opened.gen + 1
    assert grid.resume() == 0
    assert not rec.items
    assert len(grid.tiles_read) == read_before
    assert budget.used(READ_SCRATCH) == 0
    # A request made with the old generation after the bump is dropped as well.
    grid.request_tiles(_request(opened, keys), priority=Priority.VISIBLE, key=VIS)
    qtbot.waitUntil(lambda: grid.pending == 0, timeout=10_000)
    assert not rec.items


@gui
def test_long_read_tasks(qtbot: QtBot, budget: MemoryBudget, zoo: Path) -> None:
    tasks = TaskRegistry()
    grid = FakeGrid(budget, tasks=tasks, delay_ms=None)
    grid.add_file(ZOO, zoo)
    try:
        rec = Recorder(grid)
        opened = _open(grid, rec, ZOO, "/dtypes/int32")
        grid.paused = True
        label = "Reading int32: decoding one 2 MB chunk; other panels wait until it finishes"
        grid.request_tiles(
            _request(opened, _viewport(opened)),
            priority=Priority.VISIBLE,
            key=VIS,
            task_label=label,
        )
        assert len(tasks) == 1
        grid.deliver()
        assert len(tasks) == 0  # finished with the final outcome
        rec.last("tilesReady").release()
        grid.request_tiles(
            _request(opened, _viewport(opened)),
            priority=Priority.VISIBLE,
            key=VIS,
            task_label=label,
        )
        assert len(tasks) == 1
        grid.bump(VIEW)  # Discard Result
        assert len(tasks) == 0
        grid.request_tiles(
            _request(opened, _viewport(opened), gen=grid.generation(VIEW)),
            priority=Priority.VISIBLE,
            key=VIS,
            task_label=label,
        )
        (task_id,) = list(tasks._tasks)
        discarded_gen = grid.generation(VIEW)
        tasks.cancel(task_id)  # the task's button bumps the view: the result is dropped
        assert grid.generation(VIEW) == opened.gen + 2
        # as GridService: the discarded tiles are reported at the generation they were
        # requested under, so the view's owner takes a new generation
        assert grid.resume() == 1
        failed = rec.last("failed")
        assert (failed.view, failed.gen, failed.op) == (VIEW, discarded_gen, "tiles")
        assert failed.error == fake_grid_module.DISCARDED
    finally:
        grid.close()


@gui
def test_conventions(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/time_cf")
    rec.clear()
    grid.request_conventions(VIEW, opened.gen, ZOO, opened.pending)
    got = rec.last("conventionsReady")
    assert isinstance(got, Conventions)
    assert got.values == (
        ("/dtypes/time_cf", "calendar", "standard", None),
        ("/dtypes/time_cf", "units", "seconds since 1970-01-01 00:00:00", None),
    )
    attrs = {name: text for _, name, text, _ in got.values}
    specs = column_specs(opened.info, attrs, dict(opened.root_attrs))
    assert specs[0].kind == "cf_time"

    grid.fail("conventions")
    grid.request_conventions(VIEW, opened.gen, ZOO, opened.pending)
    assert rec.last("conventionsReady").values == (
        ("/dtypes/time_cf", "calendar", None, "CorruptFileError"),
        ("/dtypes/time_cf", "units", None, "CorruptFileError"),
    )
    grid.set_worker_available(False)
    grid.paused = True  # unavailable: answered at once, not scheduled
    grid.request_conventions(VIEW, opened.gen, ZOO, opened.pending)
    assert rec.last("conventionsReady").values[0][2:] == (None, "WorkerUnavailable")
    assert grid.pending == 0
    grid.set_worker_available(True)
    rec.clear()
    grid.request_conventions(VIEW, opened.gen, ZOO, opened.pending)
    grid.bump(VIEW)  # a reply for an older generation is dropped
    grid.resume()
    assert not rec.of("conventionsReady")


@gui
def test_locate_batches_caches_and_failures(grid: FakeGrid, budget: MemoryBudget) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/compound_refs")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    addrs = [c.addr for c in tiles.tiles[0].refs[0][:3]]
    tiles.release()
    before = budget.used(DECODED_STRINGS)
    grid.paused = True
    grid.locate(ZOO, addrs[:2])
    grid.locate(ZOO, [*addrs, 12345])  # in flight and queued are not sent twice
    assert grid.locate_batches == [(ZOO, tuple(addrs[:2]))]
    grid.deliver()
    assert grid.locate_batches == [(ZOO, tuple(addrs[:2])), (ZOO, (addrs[2], 12345))]
    first, second = rec.of("pathsReady")
    assert first == LocatedAddrs(
        ZOO, ((addrs[0], "/dtypes/int32"), (addrs[1], "/groups/empty")), ()
    )
    assert second == LocatedAddrs(ZOO, ((addrs[2], "/types/compound_t"),), (12345,))
    assert grid.path_of(ZOO, addrs[0]) == "/dtypes/int32"
    assert grid.path_of(ZOO, 12345) is None
    assert grid.is_missing(ZOO, 12345)
    assert not grid.is_missing(ZOO, addrs[0])
    assert dict(grid.paths_snapshot(ZOO)) == {
        addrs[0]: "/dtypes/int32",
        addrs[1]: "/groups/empty",
        addrs[2]: "/types/compound_t",
    }
    assert budget.used(DECODED_STRINGS) > before  # the address LRU is charged (3.6)
    grid.locate(ZOO, [*addrs, 12345])  # known and not-found addresses are never re-sent
    assert len(grid.locate_batches) == 2

    # A failed batch is sent once more; failing again, its addresses are not found.
    grid.fail("locate", times=2)
    grid.locate(ZOO, [777, 778])
    grid.deliver()
    assert grid.locate_batches[2:] == [(ZOO, (777, 778)), (ZOO, (777, 778))]
    assert rec.last("pathsReady") == LocatedAddrs(ZOO, (), (777, 778))
    assert grid.is_missing(ZOO, 777)
    assert grid.is_missing(ZOO, 778)
    grid.set_worker_available(False)
    grid.locate(ZOO, [779])
    assert len(grid.locate_batches) == 4  # degraded mode: nothing is located
    grid.file_changed(ZOO)  # a refresh forgets paths and the not-found set
    assert grid.paths_snapshot(ZOO) == ()
    assert not grid.is_missing(ZOO, 777)
    assert budget.used(DECODED_STRINGS) == grid.slicer.info_nbytes  # the LRU's lease is back


@gui
def test_read_cell_routes_and_cancels(grid: FakeGrid, budget: MemoryBudget) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/compound_refs")
    request = CellRequest(VIEW, opened.gen, ZOO, opened.path, (1,), "note", ("note",), "note", 9)
    grid.read_cell(request)
    value = rec.last("cellReady")
    assert isinstance(value, CellValue)
    assert value.text == "ünïcödé"
    assert not value.clipped
    assert value.nbytes == attr_text_nbytes(value.text)
    assert value.lease is not None
    assert grid.calls("read_cell")[-1].args["route"] == "io"
    value.release()

    long_text = _open(grid, rec, ZOO, "/dtypes/long_text")
    big = CellRequest(VIEW, long_text.gen, ZOO, long_text.path, (0,), None, (), "row 0", 1 << 20)
    used = budget.used(DECODED_STRINGS)
    grid.read_cell(big)
    assert grid.calls("read_cell")[-1].args["route"] == "worker"
    value = rec.last("cellReady")
    assert value.clipped
    assert len(value.text) > ATTR_TEXT_MAX
    assert budget.used(DECODED_STRINGS) == used + value.nbytes
    value.release()

    grid.paused = True
    ready = len(rec.of("cellReady"))
    grid.read_cell(big)
    grid.cancel_cell(VIEW)
    failed = rec.last("failed")
    assert (failed.op, failed.error) == ("cell", CANCELLED)
    grid.read_cell(big)
    grid.bump(VIEW)  # a slice change: the stale reply is dropped before anything is reserved
    assert grid.deliver() == 1
    assert len(rec.of("cellReady")) == ready
    grid.cancel_cell(VIEW)  # nothing in flight: nothing to report
    assert len(rec.of("failed")) == 1

    grid.paused = False
    grid.set_worker_available(False)
    fresh = dataclasses.replace(big, gen=grid.generation(VIEW))
    grid.read_cell(fresh)
    assert rec.last("failed").error.kind == "WorkerUnavailable"
    grid.read_cell(dataclasses.replace(request, gen=grid.generation(VIEW)))  # I/O route
    rec.last("cellReady").release()
    assert budget.used(DECODED_STRINGS) == used


def _copy_request(
    opened: GridOpened,
    ranges: tuple[CellRange, ...],
    columns: tuple[ColumnSpec, ...],
    column_index: tuple[int, ...],
    *,
    headers: bool = False,
    header_texts: tuple[str, ...] = (),
    paths: tuple[tuple[int, str], ...] = (),
) -> CopyRequest:
    r0 = min(r.r0 for r in ranges)
    r1 = max(r.r1 for r in ranges)
    selection = GridSelection(opened.spec, (r0, r1), None, None, (), reordered=False)
    return CopyRequest(
        VIEW,
        opened.gen,
        opened.file_id,
        opened.path,
        selection,
        columns,
        column_index,
        ranges,
        headers=headers,
        header_texts=header_texts,
        row_label="row" if headers else None,
        precisions=(None,) * len(columns),
        paths=paths,
    )


@gui
def test_copy_builds_the_canonical_tsv(grid: FakeGrid, budget: MemoryBudget, zoo: Path) -> None:
    rec = Recorder(grid)
    floats = _open(grid, rec, ZOO, "/dtypes/float64")
    request = _copy_request(floats, (CellRange(0, 10, 0, 1),), floats.columns, (0,))
    grid.copy(request, label="Copying 10 cells")
    text = rec.last("copyReady")
    assert isinstance(text, CopyText)
    assert (text.rows, text.cols) == (10, 1)
    expected = copy_texts(_direct(zoo, "dtypes/float64"), floats.columns[0])
    assert text.text == "\n".join(expected)
    assert text.text.split("\n")[:4] == ["0.0", "-0.0", "1.5", "-2.25"]
    assert text.lease is not None
    assert budget.used(DECODED_STRINGS) >= text.nbytes > 0
    progress = rec.of("copyProgress")
    assert progress
    assert progress[-1] == CopyProgress(VIEW, 10, 10)
    text.release()

    # Two cells 99 rows apart copy as a 2 x 1 grid (7 #4), with headers.
    matrix = _open(grid, rec, ZOO, "/layouts/contiguous")
    column = matrix.columns[0]
    ranges = (CellRange(0, 1, 3, 4), CellRange(99, 100, 3, 4))
    request = _copy_request(matrix, ranges, (column,), (3,), headers=True, header_texts=("3",))
    grid.copy(request, label="Copying 2 cells")
    text = rec.last("copyReady")
    assert text.text == "row\t3\n0\t3.0\n99\t99003.0"
    text.release()

    # A multi-range selection: cells no range selects are empty fields.
    ranges = (CellRange(0, 2, 0, 1), CellRange(1, 2, 1, 2))
    request = _copy_request(matrix, ranges, (column, column), (0, 1))
    grid.copy(request, label="Copying 4 cells")
    text = rec.last("copyReady")
    assert text.text == "0.0\t\n1000.0\t1001.0"
    text.release()

    too_many = _copy_request(
        matrix, (CellRange(0, 100, 0, 100),), (column,) * 100, tuple(range(100))
    )
    big = dataclasses.replace(too_many, ranges=(CellRange(0, 1001, 0, 100),))
    grid.copy(big, label="Copying")
    failed = rec.last("failed")
    assert failed.op == "copy"
    assert failed.error.kind == "BudgetExceededError"
    assert failed.error.get("needed") == 100_100
    assert failed.error.get("available") == COPY_MAX_CELLS
    assert budget.used(DECODED_STRINGS) == grid.slicer.info_nbytes


@gui
def test_copy_references_with_and_without_paths(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/compound_refs")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    target = tiles.tiles[0].refs[0][0].addr
    tiles.release()
    obj = opened.columns[0]
    request = _copy_request(opened, (CellRange(0, 1, 0, 1),), (obj,), (0,))
    grid.copy(request, label="Copying 1 cell")
    without = rec.last("copyReady")
    assert without.text == f"<dataset at address {target}>"
    without.release()
    grid.copy(dataclasses.replace(request, paths=((target, "/dtypes/int32"),)), label="Copy")
    with_paths = rec.last("copyReady")
    assert with_paths.text == "/dtypes/int32"
    with_paths.release()


@gui
def test_copy_progress_cancel_and_tasks(qtbot: QtBot, budget: MemoryBudget, zoo: Path) -> None:
    tasks = TaskRegistry()
    grid = FakeGrid(budget, tasks=tasks, delay_ms=None)
    grid.add_file(ZOO, zoo)
    try:
        rec = Recorder(grid)
        matrix = _open(grid, rec, ZOO, "/layouts/contiguous")
        column = matrix.columns[0]
        request = _copy_request(
            matrix, (CellRange(0, 100, 0, 100),), (column,) * 100, tuple(range(100))
        )
        grid.paused = True
        grid.copy(request, label="Copying 10,000 cells")
        assert len(tasks) == 1
        assert grid.deliver(1) == 1  # 655 rows per chunk of 100 columns: one chunk
        assert rec.last("copyProgress") == CopyProgress(VIEW, 100, 100)
        text = rec.last("copyReady")
        assert len(text.text.split("\n")) == 100
        assert len(tasks) == 0
        text.release()
        grid.copy(request, label="Copying 10,000 cells")
        grid.bump(VIEW)  # a slice change does not touch a copy
        grid.cancel_copy(VIEW)
        failed = rec.last("failed")
        assert (failed.op, failed.error.kind) == ("copy", "Cancelled")
        assert len(tasks) == 0
        assert grid.resume() == 0
        grid.paused = True
        grid.copy(request, label="Copying 10,000 cells")
        (task_id,) = list(tasks._tasks)
        tasks.cancel(task_id)  # the task's Cancel
        assert rec.last("failed").error == CANCELLED
        grid.fail("copy")
        grid.copy(request, label="Copying 10,000 cells")
        grid.resume()
        assert rec.last("failed").error.kind == "CorruptFileError"
        assert budget.used(DECODED_STRINGS) == grid.slicer.info_nbytes
    finally:
        grid.close()


@gui
def test_synthetic_matrices(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    rows, cols = 10**10, 10**6
    info = grid.add_synthetic(9, "/m32", "int32", (rows, cols), chunks=(1024, 1024))
    grid.add_synthetic(9, "/m8", "int8", (rows, cols), chunks=(1024, 1024))
    assert info.shape == (rows, cols)
    assert info.chunk_grid == 9_765_625 * 977
    opened = _open(grid, rec, 9, "/m32")
    geo = opened.geometry
    assert (geo.kind, geo.nrows, geo.ncols) == ("matrix", rows, cols)
    assert opened.columns[0].kind == "int"
    assert opened.columns[0].width_chars == 11
    keys = geo.tiles((rows - 40, rows), (cols - 70, cols), opened.spec)
    tiles = _read_tiles(grid, rec, _request(opened, keys))
    assert len(tiles.tiles) == 2
    assert not tiles.failed
    last = tiles.tiles[-1]
    assert last.rows[1] == rows
    assert last.cols[1] == cols
    expected = (np.uint64(rows - 1) * np.uint64(cols) + np.uint64(cols - 1)).astype(np.int32)
    assert last.data[-1, -1] == expected
    assert last.lease is not None
    assert last.lease.nbytes == last.data.nbytes
    tiles.release()
    int8 = _open(grid, rec, 9, "/m8")
    assert int8.columns[0].width_chars == 4
    grid.read_cell(CellRequest(VIEW, int8.gen, 9, "/m8", (3, 5), None, (), "c", 1))
    expected8 = linear_values((rows, cols), np.dtype("int8"), (3, 5))
    assert rec.last("cellReady").text == format_value(
        expected8[()], int8.info.dtype_info, max_chars=ATTR_TEXT_MAX
    )
    rec.last("cellReady").release()
    grid.locate(9, [5])
    assert rec.last("pathsReady") == LocatedAddrs(9, (), (5,))

    def doubled(selection: tuple[int | slice, ...]) -> np.ndarray[Any, Any]:
        return linear_values((8,), np.dtype("float64"), selection) * 4

    grid.add_synthetic(9, "/v", "float64", (8,), values=doubled, attrs={"units": "K"})
    vector = _open(grid, rec, 9, "/v")
    assert vector.attrs == (("/v", "units", "K"),)
    tiles = _read_tiles(grid, rec, _request(vector, _viewport(vector)))
    assert tiles.tiles[0].data.tolist() == [float(i) for i in range(8)]
    tiles.release()
    with pytest.raises(TypeError):
        grid.add_synthetic(9, "/s", "S8", (3,))


@gui
def test_follows_the_browse_files(qtbot: QtBot, budget: MemoryBudget, zoo: Path) -> None:
    browse = FakeBrowse(budget, delay_ms=None)
    grid = FakeGrid(budget, browse=browse, delay_ms=None)
    try:
        rec = Recorder(grid)
        file_id = browse.open_file(str(zoo))
        opened = _open(grid, rec, file_id, "/dtypes/int32")
        grid.paused = True
        grid.request_tiles(_request(opened, _viewport(opened)), priority=Priority.VISIBLE, key=VIS)
        browse.refresh_file(file_id)  # fileRefreshed: the view is bumped, its results dropped
        assert grid.generation(VIEW) == opened.gen + 1
        assert grid.resume() == 0
        assert not rec.of("tilesReady")
        opened = _open(grid, rec, file_id, "/dtypes/int32")
        browse.set_file_state(file_id, "changed")
        assert grid.generation(VIEW) == opened.gen + 1
        browse.close_file(file_id)
        rec.clear()
        grid.open(VIEW, file_id, "/dtypes/int32")
        assert rec.last("failed").error.kind == "FileGoneError"
    finally:
        grid.close()
        browse.close()


@gui
def test_close_returns_every_reservation(budget: MemoryBudget, zoo: Path, qtbot: QtBot) -> None:
    grid = FakeGrid(budget, delay_ms=None)
    grid.add_file(ZOO, zoo)
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/compound_refs")
    tiles = _read_tiles(grid, rec, _request(opened, _viewport(opened)))
    grid.locate(ZOO, [c.addr for c in tiles.tiles[0].refs[0][:3]])
    tiles.release()
    grid.paused = True
    grid.copy(
        _copy_request(opened, (CellRange(0, 4, 3, 4),), (opened.columns[3],), (3,)), label="c"
    )
    assert budget.used(DECODED_STRINGS) > 0
    grid.close()
    grid.close()  # idempotent
    assert budget.used(DECODED_STRINGS) == 0
    assert budget.used(READ_SCRATCH) == 0


# ================================================================================ FakeWorker
def _key(path: Path) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


class Replies:
    def __init__(self) -> None:
        self.items: list[WReply] = []

    def __call__(self, reply: WReply) -> None:
        self.items.append(reply)


@pytest.fixture
def worker(qtbot: QtBot) -> Iterator[FakeWorker]:
    fake = FakeWorker(MemoryBudget(256 * MiB))
    yield fake
    fake.close()


def _submit(worker: FakeWorker, op: WOp, zoo: Path, got: Replies, **kwargs: Any) -> int:
    return worker.submit(op, file_path=str(zoo), file_key=_key(zoo), on_reply=got, **kwargs)


@gui
def test_fake_worker_conventions(worker: FakeWorker, zoo: Path, tmp_path: Path) -> None:
    got = Replies()
    _submit(
        worker,
        WOp.CONVENTIONS,
        zoo,
        got,
        paths=("/dtypes/time_cf", "/netcdf/time", "/nowhere"),
        names=("units", "calendar", "absent"),
    )
    worker.run_pending()
    (reply,) = got.items
    assert reply.ok
    assert_plain(reply.value, max_items=None)
    rows: Any = reply.value
    values = {(p, n): (t, e) for p, n, t, e in rows}
    assert values[("/dtypes/time_cf", "units")] == ("seconds since 1970-01-01 00:00:00", None)
    assert values[("/dtypes/time_cf", "calendar")] == ("standard", None)
    assert values[("/netcdf/time", "units")] == ("hours since 2000-01-01 00:00:00", None)
    assert values[("/dtypes/time_cf", "absent")] == (None, None)
    text, error = values[("/nowhere", "units")]
    assert text is None
    assert error is not None
    assert "/nowhere" in error
    long_file = tmp_path / "long.h5"
    with h5py.File(long_file, "w") as f:
        f.create_dataset("d", data=[1, 2])
        f["d"].attrs["units"] = "x" * (CONVENTION_TEXT_MAX + 1)
    worker.submit(
        WOp.CONVENTIONS,
        file_path=str(long_file),
        file_key=(0, 0, 0, 0),
        paths=("/d",),
        names=("units",),
        on_reply=got,
    )
    worker.run_pending()
    assert got.items[-1].value == (("/d", "units", None, CONVENTION_TOO_LONG),)


@gui
def test_fake_worker_locate_addrs(worker: FakeWorker, zoo: Path, zoo_handle: LocalH5File) -> None:
    info = inspect_node(zoo_handle, "/dtypes/int32")
    assert info.address is not None
    addr = info.address.addr
    got = Replies()
    _submit(worker, WOp.LOCATE_ADDRS, zoo, got, addrs=(addr, 12345, addr))
    _submit(worker, WOp.LOCATE_ADDRS, zoo, got, addrs=tuple(range(4097)))
    worker.run_pending()
    first, second = got.items
    assert first.ok
    assert first.value == ((addr, "/dtypes/int32"),)
    assert first.value == tuple(locate_addresses(zoo_handle, [addr, 12345]).items())
    assert not second.ok
    assert second.error is not None
    assert second.error.internal


@gui
def test_fake_worker_read_cell(worker: FakeWorker, zoo: Path) -> None:
    got = Replies()
    _submit(worker, WOp.READ_CELL, zoo, got, group="/dtypes/long_text", index=(0,))
    _submit(
        worker,
        WOp.READ_CELL,
        zoo,
        got,
        group="/dtypes/compound_nested",
        index=(1,),
        fields=("pos",),
        name="pos.err.sy",
    )
    _submit(worker, WOp.READ_CELL, zoo, got, group="/dtypes/compound_nested", index=(1,),
            fields=("pos",), name="pos.nope")  # fmt: skip
    worker.run_pending()
    long, leaf, missing = got.items
    value: Any = long.value
    text, clipped = value
    assert clipped
    assert len(text) == ATTR_TEXT_MAX + 1
    assert text.startswith("long text ✓ 日本語")
    assert leaf.value == ("0.25", False)
    assert not missing.ok
    assert missing.error is not None
    assert missing.error.kind == "ObjectNotFoundError"


@gui
def test_fake_worker_failure_injection(worker: FakeWorker, zoo: Path) -> None:
    states: list[object] = []
    worker.stateChanged.connect(states.append)
    got = Replies()
    worker.crash_on(WOp.CONVENTIONS)
    _submit(worker, WOp.CONVENTIONS, zoo, got, paths=("/dtypes/time_cf",), names=("units",))
    other = _submit(worker, WOp.LOCATE_ADDRS, zoo, got, addrs=(1,))
    worker.run_pending(max_jobs=1)
    assert [r.error for r in got.items] == [WORKER_CRASHED, WORKER_CRASHED]
    assert states == ["restarting", "ready"]
    assert worker.crashes == 1
    assert [r.rid for r in got.items][1] == other

    # A kill (a cancelled job ran past WORKER_KILL_AFTER_S): no reply for the cancelled one,
    # the others are answered by the new process; a kill is not a crash.
    got.items.clear()
    states.clear()
    killed = _submit(worker, WOp.LOCATE_ADDRS, zoo, got, addrs=(1,))
    _submit(worker, WOp.READ_CELL, zoo, got, group="/dtypes/int32", index=(0,))
    worker.cancel(killed)
    worker.kill()
    assert states == ["restarting", "ready"]
    assert worker.kills == 1
    assert worker.crashes == 1
    worker.run_pending()
    assert [r.rid for r in got.items] == [killed + 1]
    assert got.items[0].ok

    # Any core error as its ErrorInfo.
    got.items.clear()
    worker.fail(WOp.CONVENTIONS, FileChangedError(str(zoo)))
    _submit(worker, WOp.CONVENTIONS, zoo, got, paths=("/dtypes/time_cf",), names=("units",))
    worker.run_pending()
    error = got.items[0].error
    assert isinstance(error, ErrorInfo)
    assert error.kind == "FileChangedError"

    # A held reply arrives after its consumer moved on (a stale generation); one cancelled
    # meanwhile never arrives.
    got.items.clear()
    worker.hold(WOp.READ_CELL, times=2)
    a = _submit(worker, WOp.READ_CELL, zoo, got, group="/dtypes/int32", index=(3,))
    b = _submit(worker, WOp.READ_CELL, zoo, got, group="/dtypes/int32", index=(2,))
    worker.run_pending()
    assert not got.items
    assert [r.rid for r in worker.held()] == [a, b]
    worker.cancel(b)
    assert worker.release_held() == 1
    assert [(r.rid, r.value) for r in got.items] == [(a, ("1", False))]

    # A changed file is refused by the identity check, as the child does.
    got.items.clear()
    worker.submit(
        WOp.READ_CELL,
        file_path=str(zoo),
        file_key=(1, 2, 3, 4),
        group="/dtypes/int32",
        index=(0,),
        on_reply=got,
    )
    worker.run_pending()
    assert got.items[0].error is not None
    assert got.items[0].error.kind == "FileChangedError"


@gui
def test_fake_worker_requests_carry_the_m3_fields(worker: FakeWorker, zoo: Path) -> None:
    got = Replies()
    _submit(worker, WOp.READ_CELL, zoo, got, group="/g", index=(1, 2), fields=("f",), name="f.x",
            value=5, paths=("/a",), names=("n",), addrs=(9,))  # fmt: skip
    request: WRequest = worker.requests[-1]
    assert (request.index, request.fields, request.name, request.value) == (
        (1, 2),
        ("f",),
        "f.x",
        5,
    )
    assert (request.paths, request.names, request.addrs) == (("/a",), ("n",), (9,))
    assert_plain(request, max_items=None)
    assert _roundtrip(request) == request


def test_a_payload_holding_a_lease_does_not_pickle() -> None:
    """A lease is a reservation in this process's budget: payloads pickle once it is None."""
    budget = MemoryBudget(64 * MiB)
    key = TileKey(0, (0, None), (0,), 0, 0)
    tile = GridTile(
        key, "plain", (0, 1), (0, 1), np.arange(1), lease=budget.reserve(READ_SCRATCH, 8)
    )
    with pytest.raises(TypeError, match="pickle"):
        pickle.dumps(tile)
    tile.release()
    assert _roundtrip(dataclasses.replace(tile, lease=None)).rows == (0, 1)


@gui
def test_slots_may_request_again_while_a_request_delivers(grid: FakeGrid) -> None:
    """A consumer that asks again from inside ``tilesReady`` (the controller does, on every
    arrival) takes the key over: the older request stops, the newer one is read once."""
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/layouts/contiguous")
    keys = opened.geometry.tiles((0, 100), (0, 100), opened.spec)
    grid.tiles_per_delivery = 1
    newer = _request(opened, keys[1:])
    asked: list[TileRequest] = []

    def again(batch: GridTiles) -> None:
        if not asked:
            asked.append(newer)
            grid.request_tiles(newer, priority=Priority.VISIBLE, key=VIS)

    grid.tilesReady.connect(again)
    rec.clear()
    grid.request_tiles(_request(opened, keys), priority=Priority.VISIBLE, key=VIS)
    delivered = rec.of("tilesReady")
    assert [[t.key for t in b.tiles] for b in delivered] == [[keys[0]], [keys[1]]]
    assert [b.final for b in delivered] == [False, True]
    assert grid.tiles_read == [keys[0], keys[1]]  # the older request's second tile was not read
    for batch in delivered:
        batch.release()


@gui
def test_slots_may_start_a_copy_while_one_reports_progress(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    matrix = _open(grid, rec, ZOO, "/layouts/contiguous")
    column = matrix.columns[0]
    first = _copy_request(matrix, (CellRange(0, 100, 0, 1),), (column,), (0,))
    second = _copy_request(matrix, (CellRange(0, 2, 0, 1),), (column,), (0,))
    started: list[CopyRequest] = []

    def again(progress: CopyProgress) -> None:
        if not started:
            started.append(second)
            grid.copy(second, label="Copying 2 cells")

    grid.copyProgress.connect(again)
    grid.copy(first, label="Copying 100 cells")
    (text,) = rec.of("copyReady")  # only the second copy finishes, once
    assert text.text == "0.0\n1000.0"
    text.release()
    assert grid.calls("copy")[-1].args["request"] is second


@gui
def test_address_cache_is_bounded_and_charged(qtbot: QtBot, zoo: Path) -> None:
    from tests.fakes import grid as fake_grid

    small = MemoryBudget(1 * MiB)  # decoded_strings: 5 % = 52,428 bytes
    grid = FakeGrid(small, delay_ms=None)
    grid.add_file(ZOO, zoo)
    try:
        rec = grid._file(ZOO)
        assert rec is not None
        for addr in range(2_000):
            grid._remember(rec, addr, f"/group/dataset_{addr:05d}")
        kept = grid.paths_snapshot(ZOO)
        assert 0 < len(kept) < 2_000
        assert kept[-1] == (1_999, "/group/dataset_01999")  # the oldest entries were evicted
        assert grid.path_of(ZOO, 0) is None
        assert not grid.is_missing(ZOO, 0)
        lease = rec.path_lease
        assert lease is not None
        assert lease.nbytes == sum(rec.path_bytes.values()) <= small.limit(DECODED_STRINGS)
        assert small.used(DECODED_STRINGS) == lease.nbytes
    finally:
        grid.close()
    assert small.used(DECODED_STRINGS) == 0
    large = FakeGrid(MemoryBudget(512 * MiB), delay_ms=None)
    large.add_file(ZOO, zoo)
    try:
        rec = large._file(ZOO)
        assert rec is not None
        for addr in range(fake_grid.ADDR_CACHE_ENTRIES + 5):
            large._remember(rec, addr, "/p")
        assert len(large.paths_snapshot(ZOO)) == fake_grid.ADDR_CACHE_ENTRIES
        assert large.paths_snapshot(ZOO)[0][0] == 5
    finally:
        large.close()


@gui
def test_calls_after_close_deliver_nothing(budget: MemoryBudget, zoo: Path, qtbot: QtBot) -> None:
    grid = FakeGrid(budget, delay_ms=None)
    grid.add_file(ZOO, zoo)
    rec = Recorder(grid)
    opened = _open(grid, rec, ZOO, "/dtypes/int32")
    grid.close()
    rec.clear()
    grid.open(VIEW, ZOO, "/dtypes/int32")
    grid.request_tiles(_request(opened, _viewport(opened)), priority=Priority.VISIBLE, key=VIS)
    grid.cancel_tiles(VIEW)
    grid.cancel_cell(VIEW)
    grid.cancel_copy(VIEW)
    grid.end_raise(VIEW, ZOO, "/dtypes/int32")
    assert not rec.items
    assert grid.pending == 0
    assert budget.used() == 0


@gui
def test_last_tiles_of_the_1e10_by_1e6_grid(grid: FakeGrid) -> None:
    rec = Recorder(grid)
    opened = _open(grid, rec, HUGE, "/grid_1e10x1e6")
    geo = opened.geometry
    rows, cols = 10**10, 10**6
    assert (geo.kind, geo.nrows, geo.ncols) == ("matrix", rows, cols)
    tiles = _read_tiles(
        grid, rec, _request(opened, geo.tiles((rows - 40, rows), (cols - 70, cols), opened.spec))
    )
    assert [t.rows for t in tiles.tiles] == [(rows - 256, rows)] * 2
    assert [t.cols for t in tiles.tiles] == [(cols - 128, cols - 64), (cols - 64, cols)]
    last = tiles.tiles[-1]
    assert int(last.data[-1, -1]) == (rows - 1) * 10**6 + cols - 1  # row * 10**6 + col
    assert type(last.rows[1]) is int
    tiles.release()
    middle = _read_tiles(
        grid, rec, _request(opened, geo.tiles((5_000, 5_040), (5_000, 5_064), opened.spec))
    )
    assert all(int(t.data[0, 0]) == -1 and t.fill_blocks == 1 for t in middle.tiles)
    middle.release()


@gui
def test_a_file_changed_or_deleted_on_disk_fails_the_request(
    grid: FakeGrid, zoo: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "données é 数据" / "zoo copy.h5"
    copy.parent.mkdir()
    copy.write_bytes(zoo.read_bytes())
    grid.add_file(7, copy)
    rec = Recorder(grid)
    opened = _open(grid, rec, 7, "/dtypes/int32")
    request = _request(opened, _viewport(opened))
    if sys.platform == "win32":
        # HDF5's lock is mandatory on Windows: no other program can write the open file, but
        # one can still set its time
        with pytest.raises(PermissionError), copy.open("ab") as f:
            f.write(b"\0" * 16)
        mtime_ns = copy.stat().st_mtime_ns
        os.utime(copy, ns=(mtime_ns, mtime_ns + 5_000_000_000))
    else:
        with copy.open("ab") as f:
            f.write(b"\0" * 16)
    rec.clear()
    grid.request_tiles(request, priority=Priority.VISIBLE, key=VIS)
    failed = rec.last("failed")
    assert (failed.op, failed.error.kind) == ("tiles", "FileChangedError")
    assert not rec.of("tilesReady")
    if sys.platform == "win32":  # nor can it delete the open file: it cannot be gone
        with pytest.raises(PermissionError):
            copy.unlink()
    else:
        copy.unlink()
        grid.request_tiles(request, priority=Priority.VISIBLE, key=VIS)
        assert rec.last("failed").error.kind == "FileGoneError"

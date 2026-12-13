"""Gate 2 (c) of the Milestone 5b contract (section 9, gate duties after wave 2; 3.6.4).

``GridService`` in thread mode (a threaded ``IoService`` doing real I/O, a spawned worker child,
the real ``BrowseService``) on every pandas target: the tiles it delivers equal an h5py oracle;
and the real worker's CSV of ``/fixed`` and ``/table`` equals, byte for byte, the file the same
``ExportSpec`` gives when ``export_jobs`` runs in this process.

The oracle is gate 1 (b)'s (``tests/core/test_m5b_g1_b.py``): it assembles each key from its
source datasets with h5py and was itself checked against the generator's value formulas, so it
shares no code with W1-B's planner or W2-B's services.

Adversarial parts beyond W2-B's in-process tests (``test_tables_helpers.py`` runs the job
functions directly on one ``IoContext``):

* the tiles come through the service's queue, generations, partial deliveries and the I/O
  thread, as the grid controller asks for them: data tiles and the row-scale tiles of the
  index (``sources``), the whole table at VISIBLE, then seeded windows that start and end
  inside tiles at PREFETCH; the grid's column order is pandas' own (``axis0`` /
  ``non_index_axes``); an h5py spy on the I/O thread sees no name holding a NUL;
* the ``"index"`` part of every table-format key;
* a modified copy opened next to the original on the same service (the same key names on two
  files, one Slicer plan cache): a block stored transposed, a 1-D block, big-endian blocks and
  compounds, a block chunked one column per chunk with gzip, permuted ``non_index_axes`` and
  swapped ``values_block_1`` names, a table with no rows, an empty MultiIndex level, values
  and names changed in place; each file's tiles equal its own oracle, views interleaved;
* the CSV: the default export, no header, no row labels, a row window, hidden and moved
  columns (the refused ``label`` and ``obj`` of ``/fixed`` among them), each through the real
  worker (which plans the table itself in the child) and in process, byte for byte, and both
  parsed against the oracle's texts; then every other target and the modified copy's keys.
"""

from __future__ import annotations

import dataclasses
import os
import random
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  (the blosc2 filter of /table, for the h5py oracle)
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests import guard
from tests.conftest import FixtureStore
from tests.core.test_m5b_g1_b import GROUPS, TABLE_KINDS, Oracle, build_oracles
from tests.services.test_export_jobs import read_csv, spec_for
from tinyh5.core.adapters import table_target
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import cells
from tinyh5.services import export_jobs as ej
from tinyh5.services.browse import BrowseService
from tinyh5.services.export_service import ExportService, task_label
from tinyh5.services.export_types import DataExportDone, DataExportFailed, ExportSpec, part_path
from tinyh5.services.grid_service import GridService
from tinyh5.services.grid_types import GridFailed, GridOpened, GridTile, GridTiles, TileRequest
from tinyh5.services.gridgeom import TileGeometry
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient

pytestmark = pytest.mark.gui

WAIT_MS = 120_000
ROW_SCALE = 1  # TileKey.source of the row labels (the grid controller's _ROW_SCALE)
WINDOWS = 6  # seeded row/column windows per target

#: every pandas target: the ``"table"`` part of each key, the ``"index"`` part of table formats
TARGETS: tuple[tuple[str, str], ...] = (
    *((g, "table") for g in GROUPS),
    *(
        (g, "index")
        for g in (
            "/table",
            "/variants/blocks_table",
            "/variants/cat_table",
            "/variants/cat_table/meta/cat/meta",
            "/variants/series_table",
        )
    ),
)
#: keys of the modified copy (``modified`` fixture) checked against their own oracle
MODIFIED_KEYS: tuple[str, ...] = (
    "/variants/tz_T",
    "/variants/tz_1d",
    "/variants/tz_be",
    "/variants/tz_gz",
    "/variants/blocks_perm",
    "/variants/blocks_be",
    "/variants/series_empty",
    "/variants/multicol_gap",
    "/variants/series_table",  # values changed in place
    "/variants/tz_fixed",  # block1 items swapped in place: names map by value
    "/variants/multicol_fixed",  # level codes swapped in place
)


# ============================================================================== the oracle
def _target_id(t: tuple[str, str]) -> str:
    return f"{t[0]}:{t[1]}"


@pytest.fixture(scope="module")
def store_path(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


@pytest.fixture(scope="module")
def oracles(store_path: Path) -> dict[str, Oracle]:
    return build_oracles(store_path, GROUPS)


def _with_attrs(group: h5py.Group, name: str, data: np.ndarray[Any, Any], **extra: Any) -> None:
    attrs = dict(group[name].attrs.items())
    del group[name]
    dset = group.create_dataset(name, data=data)
    for key, value in {**attrs, **extra}.items():
        dset.attrs[key] = value


@pytest.fixture(scope="module")
def modified(store_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_modified(store_path, tmp_path_factory.mktemp("g2c") / "pandas_store_modified.h5")


def build_modified(store_path: Path, path: Path) -> Path:
    """A copy of pandas_store.h5 whose keys disagree with the original (module docstring)."""
    shutil.copyfile(store_path, path)
    with h5py.File(path, "r+") as f, guard.allow_direct_reads():
        f.copy("/variants/tz_fixed", "/variants/tz_T")
        tz_t = f["/variants/tz_T"]
        _with_attrs(tz_t, "block1_values", np.ascontiguousarray(tz_t["block1_values"][()].T),
                    transposed=np.uint8(0))  # fmt: skip
        f.copy("/variants/tz_fixed", "/variants/tz_1d")
        tz_1d = f["/variants/tz_1d"]
        _with_attrs(tz_1d, "block0_values", np.ascontiguousarray(tz_1d["block0_values"][:, 0]))
        f.copy("/variants/tz_fixed", "/variants/tz_be")
        tz_be = f["/variants/tz_be"]
        _with_attrs(tz_be, "block1_values", tz_be["block1_values"][()].astype(">f8"))
        f.copy("/variants/tz_fixed", "/variants/tz_gz")
        tz_gz = f["/variants/tz_gz"]
        attrs = dict(tz_gz["block1_values"].attrs.items())
        values = tz_gz["block1_values"][()]
        del tz_gz["block1_values"]
        gz = tz_gz.create_dataset("block1_values", data=values, chunks=(64, 1),
                                  compression="gzip", shuffle=True)  # fmt: skip
        for name, value in attrs.items():
            gz.attrs[name] = value
        f.copy("/variants/blocks_table", "/variants/blocks_perm")
        perm = f["/variants/blocks_perm"]
        order = ["s", "d", "t_naive", "c", "b2", "b", "a"]
        body = "".join(f"V{name}\np{k + 2}\na" for k, name in enumerate(order))
        perm.attrs["non_index_axes"] = np.bytes_(f"(lp0\n(I1\n(lp1\n{body}tp99\na.".encode())
        perm["table"].attrs["values_block_1_kind"] = np.bytes_(b"(lp0\nVb2\np1\naVb\np2\na.")
        f.copy("/variants/blocks_table", "/variants/blocks_be")
        be = f["/variants/blocks_be"]
        native = be["table"][()]
        swapped = np.dtype([(name, native.dtype.fields[name][0].newbyteorder(">"))
                            for name in native.dtype.names])  # fmt: skip
        _with_attrs(be, "table", native.astype(swapped))
        f.copy("/variants/series_table", "/variants/series_empty")
        empty = f["/variants/series_empty"]
        _with_attrs(empty, "table", empty["table"][()][:0], NROWS=np.int64(0))
        f.copy("/variants/multicol_fixed", "/variants/multicol_gap")
        gap = f["/variants/multicol_gap"]
        gap["axis0_label1"][0] = -1
        gap["block0_items_label1"][0] = -1
        table = f["/variants/series_table/table"]
        rows = table[()]
        rows["x"] = np.arange(len(rows)) * 7.0
        table[...] = rows
        items = f["/variants/tz_fixed/block1_items"]
        items.id.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([b"b2", b"b"], dtype="S2"),
                       mtype=items.id.get_type())  # fmt: skip
        f["/variants/multicol_fixed/block0_items_label0"][...] = np.array([1, 0], np.int8)
    return path


@pytest.fixture(scope="module")
def modified_oracles(modified: Path) -> dict[str, Oracle]:
    return build_oracles(modified, MODIFIED_KEYS)


WIDE_ROWS = 300
WIDE_FRAME_COLS = 2_500  # two blocks of 1,250, their names interleaved in axis0
WIDE_TABLE_ELEMS = (1_200, 40)  # values_block_0 (float64) and values_block_1 (int64) elements
WIDE_KEYS = ("/wide", "/wide_table")


def _p0_list(names: list[str]) -> bytes:
    """A protocol-0 list of str as pandas writes ``*_kind`` (memo puts after each item)."""
    body = "".join(f"V{name}\np{k + 1}\na" for k, name in enumerate(names))
    return f"(lp0\n{body}.".encode()


def _array(group: h5py.Group, dset_name: str, data: np.ndarray[Any, Any], /, **attrs: Any) -> None:
    dset = group.create_dataset(dset_name, data=data)
    dset.attrs["CLASS"] = np.bytes_(b"ARRAY")
    dset.attrs["transposed"] = np.uint8(1)
    for key, value in attrs.items():
        dset.attrs[key] = value


def build_wide(path: Path) -> Path:
    """Two pandas keys written by hand with h5py (L-9): ``/wide``, a fixed frame of 2,500
    columns in two blocks (float64 and int64) whose names interleave in ``axis0`` (so every
    record field group mixes both sources), and ``/wide_table``, a table-format frame whose
    columns are 1,240 elements of two ``values_block_K`` array members, ordered by
    ``non_index_axes`` with the int block first."""
    rows = np.arange(WIDE_ROWS, dtype=np.int64)
    with h5py.File(path, "w") as f:
        g = f.create_group("wide")
        names = [f"c{i:04d}" for i in range(WIDE_FRAME_COLS)]
        even, odd = names[0::2], names[1::2]
        for key, value in {
            "CLASS": b"GROUP", "axis0_variety": b"regular", "axis1_variety": b"regular",
            "block0_items_variety": b"regular", "block1_items_variety": b"regular",
            "encoding": b"UTF-8", "errors": b"strict", "pandas_type": b"frame",
        }.items():  # fmt: skip
            g.attrs[key] = np.bytes_(value)
        g.attrs["nblocks"] = np.int64(2)
        g.attrs["ndim"] = np.int64(2)
        _array(g, "axis0", np.array([n.encode() for n in names], dtype="S5"),
               kind=np.bytes_(b"string"), name=np.bytes_(b"N."))  # fmt: skip
        _array(g, "axis1", rows * 3 + 7, kind=np.bytes_(b"integer"), name=np.bytes_(b"N."))
        _array(g, "block0_items", np.array([n.encode() for n in even], dtype="S5"),
               kind=np.bytes_(b"string"), name=np.bytes_(b"N."))  # fmt: skip
        _array(g, "block1_items", np.array([n.encode() for n in odd], dtype="S5"),
               kind=np.bytes_(b"string"), name=np.bytes_(b"N."))  # fmt: skip
        j0 = np.arange(len(even), dtype=np.float64)
        _array(g, "block0_values", rows[:, None] * 0.5 + j0[None, :] * 1000.0)
        j1 = np.arange(len(odd), dtype=np.int64)
        _array(g, "block1_values", rows[:, None] * -3 + j1[None, :] * 100_000)

        t = f.create_group("wide_table")
        v_names = [f"v{i:04d}" for i in range(WIDE_TABLE_ELEMS[0])]
        w_names = [f"w{i:02d}" for i in range(WIDE_TABLE_ELEMS[1])]
        order = [*w_names, *v_names]
        body = "".join(f"V{name}\np{k + 2}\na" for k, name in enumerate(order))
        for key, value in {
            "CLASS": b"GROUP", "pandas_type": b"frame_table", "table_type": b"appendable_frame",
            "encoding": b"UTF-8", "errors": b"strict", "nan_rep": b"N.",
            "index_cols": b"(lp0\n(I0\nVindex\np1\ntp2\na.",
            "data_columns": b"(lp0\n.",
            "values_cols": b"(lp0\nVvalues_block_0\np1\naVvalues_block_1\np2\na.",
            "non_index_axes": f"(lp0\n(I1\n(lp1\n{body}tp99\na.".encode(),
        }.items():  # fmt: skip
            t.attrs[key] = np.bytes_(value)
        t.attrs["levels"] = np.int64(1)
        dtype = np.dtype([("index", "<i8"), ("values_block_0", "<f8", (WIDE_TABLE_ELEMS[0],)),
                          ("values_block_1", "<i8", (WIDE_TABLE_ELEMS[1],))])  # fmt: skip
        data = np.zeros(WIDE_ROWS, dtype=dtype)
        data["index"] = rows * 11
        data["values_block_0"] = rows[:, None] * 0.25 - np.arange(WIDE_TABLE_ELEMS[0])[None, :]
        data["values_block_1"] = rows[:, None] * 7 + np.arange(WIDE_TABLE_ELEMS[1])[None, :] * 10
        table = t.create_dataset("table", data=data, chunks=(64,))
        for key, value in {
            "CLASS": b"TABLE", "FIELD_0_NAME": b"index", "FIELD_1_NAME": b"values_block_0",
            "FIELD_2_NAME": b"values_block_1", "index_kind": b"integer",
            "values_block_0_dtype": b"float64", "values_block_0_meta": b"N.",
            "values_block_1_dtype": b"int64", "values_block_1_meta": b"N.",
        }.items():  # fmt: skip
            table.attrs[key] = np.bytes_(value)
        table.attrs["values_block_0_kind"] = np.bytes_(_p0_list(v_names))
        table.attrs["values_block_1_kind"] = np.bytes_(_p0_list(w_names))
        table.attrs["NROWS"] = np.int64(WIDE_ROWS)
    return path


@pytest.fixture(scope="module")
def wide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_wide(tmp_path_factory.mktemp("g2c_wide") / "wide_store.h5")


@pytest.fixture(scope="module")
def wide_oracles(wide: Path) -> dict[str, Oracle]:
    return build_oracles(wide, WIDE_KEYS)


# ============================================================================== h5py name spy
def spy_names(monkeypatch: pytest.MonkeyPatch) -> list[bytes | str]:
    """Every name h5py's openers see, on any thread (``h5o``, ``h5g``, ``h5d``, ``h5a``)."""
    seen: list[bytes | str] = []
    for module_name in ("h5o", "h5g", "h5d", "h5a"):
        module = getattr(h5py, module_name)
        real = getattr(module, "open", None)
        if real is None:
            continue

        def wrapper(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            seen.extend(a for a in args if isinstance(a, (bytes, str)))
            seen.extend(v for v in kwargs.values() if isinstance(v, (bytes, str)))
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, "open", wrapper)
    return seen


def assert_no_nul(seen: list[bytes | str]) -> None:
    for name in list(seen):
        nul = b"\x00" if isinstance(name, bytes) else "\x00"
        assert nul not in name, f"a table target reached h5py: {name!r}"  # type: ignore[operator]


# ============================================================================== the services
@dataclass
class Live:
    qtbot: QtBot
    budget: MemoryBudget
    io: IoService
    worker: WorkerClient
    browse: BrowseService
    grid: GridService
    export: ExportService
    opened: list[GridOpened] = field(default_factory=list)
    tiles: list[GridTiles] = field(default_factory=list)
    failed: list[GridFailed] = field(default_factory=list)
    done: list[DataExportDone] = field(default_factory=list)
    export_failed: list[DataExportFailed] = field(default_factory=list)
    _keys: int = 0

    def open_file(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id

    def grid_open(self, view: ViewKey, file_id: int, path: str) -> GridOpened:
        gen = self.grid.open(view, file_id, path)

        def settled() -> bool:
            return any(o.view == view and o.gen == gen for o in self.opened) or any(
                f.view == view and f.gen == gen for f in self.failed
            )

        self.qtbot.waitUntil(settled, timeout=WAIT_MS)
        failures = [f for f in self.failed if f.view == view and f.gen == gen]
        assert not failures, [f.error.full_text() for f in failures]
        return next(o for o in self.opened if o.view == view and o.gen == gen)

    def read(
        self,
        opened: GridOpened,
        rows: tuple[int, int],
        cols: tuple[int, int],
        priority: Priority,
        *,
        with_scale: bool = True,
    ) -> list[GridTile]:
        """The tiles of rows ``[r0, r1)`` and columns ``[c0, c1)`` (and their row labels)
        through ``GridService.request_tiles``, every delivery up to the final one."""
        spec, geometry = opened.spec, opened.geometry
        keys = list(geometry.tiles(rows, cols, spec))
        sources: tuple[tuple[int, str, TileGeometry], ...] = ()
        scale = next((s for s in opened.scales if s.dim == spec.row_dim), None)
        if with_scale and scale is not None and not scale.phantom and scale.column is not None:
            scale_geometry = TileGeometry.for_scale(scale.length)
            keys += scale_geometry.tiles(rows, (0, 1), spec, ROW_SCALE)
            sources = ((ROW_SCALE, scale.path, scale_geometry),)
        request = TileRequest(
            opened.view, opened.gen, opened.file_id, opened.path, spec, geometry,
            tuple(keys), sources, 0,
        )  # fmt: skip
        self._keys += 1
        start = len(self.tiles)
        fails = len(self.failed)
        self.grid.request_tiles(request, priority=priority, key=("g2c", self._keys))

        def final() -> bool:
            mine = self.tiles[start:]
            return any(t.final and t.gen == opened.gen and t.path == opened.path for t in mine) or (
                len(self.failed) > fails
            )

        self.qtbot.waitUntil(final, timeout=WAIT_MS)
        assert len(self.failed) == fails, [f.error.full_text() for f in self.failed[fails:]]
        out: list[GridTile] = []
        for delivery in self.tiles[start:]:
            if delivery.gen != opened.gen or delivery.path != opened.path:
                continue
            assert delivery.failed == (), [f.error.full_text() for f in delivery.failed]
            out.extend(delivery.tiles)
        got = {t.key for t in out}
        assert got == set(keys), f"{len(set(keys) - got)} tiles never delivered"
        return out

    def run_export(self, file_id: int, spec: ExportSpec) -> DataExportDone:
        before = len(self.done) + len(self.export_failed)
        self.export.start(file_id, spec, label=task_label(spec.path, spec.fmt))
        self.qtbot.waitUntil(
            lambda: len(self.done) + len(self.export_failed) > before, timeout=WAIT_MS
        )
        assert self.export_failed == [], [f.error.full_text() for f in self.export_failed]
        return self.done[-1]


@pytest.fixture
def make_live(qtbot: QtBot) -> Iterator[Callable[[], Live]]:
    made: list[tuple[Live, StatProbe, TaskRegistry]] = []

    def make() -> Live:
        budget = MemoryBudget(512 * MiB)
        probe = StatProbe(timeout_s=2.0)
        io = IoService(
            lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True
        )
        worker = WorkerClient(budget)
        worker.start()
        tasks = TaskRegistry()
        browse = BrowseService(io, worker, tasks, budget, probe)
        grid = GridService(io, worker, browse, tasks, budget)
        export = ExportService(worker, io, browse, tasks)
        live = Live(qtbot, budget, io, worker, browse, grid, export)
        grid.opened.connect(live.opened.append)
        grid.tilesReady.connect(live.tiles.append)
        grid.failed.connect(live.failed.append)
        export.finished.connect(live.done.append)
        export.failed.connect(live.export_failed.append)
        made.append((live, probe, tasks))
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        return live

    try:
        yield make
    finally:
        for live, probe, tasks in made:
            for delivery in live.tiles:
                delivery.release()
            live.export.shutdown()
            live.grid.shutdown()
            assert live.browse.shutdown(2.0) is True
            live.worker.close()
            probe.close()
            assert len(tasks) == 0
            live.grid.deleteLater()
            live.export.deleteLater()


# ============================================================================== comparisons
def check_tiles(
    opened: GridOpened, tiles: list[GridTile], oracle: Oracle, part: str, where: str
) -> int:
    """Every tile's values equal the oracle's rows (row labels too); returns cells compared."""
    compared = 0
    for tile in tiles:
        r0, r1 = tile.rows
        if tile.key.source == ROW_SCALE:
            assert oracle.index is not None, f"{where}: row labels for a key without an index"
            got = np.asarray(tile.column(0))
            np.testing.assert_array_equal(got, oracle.index[r0:r1], err_msg=f"{where} labels")
            compared += r1 - r0
            continue
        assert tile.key.source == 0
        c0, c1 = tile.cols
        for i in range(c1 - c0):
            column = opened.columns[c0 + i]
            if part == "index":
                expected = oracle.index
            else:
                assert tile.leaves[i] == (column.name,), (where, tile.leaves[i], column.name)
                expected = oracle.columns[column.name]
            got = np.asarray(tile.column(i))
            assert got.shape[0] == r1 - r0, (where, column.name, got.shape, tile.rows)
            if expected is None:  # pickled: a zero-byte placeholder, never read
                assert column.kind == "refused", (where, column.name, column.kind)
                assert got.dtype.itemsize == 0, (where, column.name, got.dtype)
                continue
            assert column.kind != "refused", (where, column.name)
            assert got.dtype == expected.dtype.newbyteorder("="), (
                where, column.name, got.dtype, expected.dtype,
            )  # fmt: skip
            np.testing.assert_array_equal(
                got, expected[r0:r1], err_msg=f"{where} {column.name!r} rows {r0}..{r1}"
            )
            compared += r1 - r0
    return compared


def check_opened(opened: GridOpened, oracle: Oracle, target: str, part: str) -> None:
    assert opened.path == target
    assert opened.info.path == target
    assert opened.spec.shape[0] == oracle.rows
    if part == "index":
        assert len(opened.columns) == 1
        assert opened.scales == ()
        return
    # pandas' own column order (axis0 / non_index_axes), not block or field order
    assert [c.name for c in opened.columns] == oracle.order, target
    assert [c.kind == "refused" for c in opened.columns] == [
        oracle.columns[n] is None for n in oracle.order
    ], target
    if oracle.index is None:
        assert all(s.dim != opened.spec.row_dim or s.phantom for s in opened.scales), target
    elif oracle.rows == 0:  # an empty frame: no row labels to show (W2-B's golden)
        pass
    else:
        (scale,) = [s for s in opened.scales if s.dim == opened.spec.row_dim]
        assert scale.length == oracle.rows
        assert scale.source is not None


def windows(rows: int, ncols: int, seed: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    rng = random.Random(seed)
    out = []
    for _ in range(WINDOWS):
        r0 = rng.randrange(0, rows)
        r1 = rng.randrange(r0 + 1, rows + 1)
        c0 = rng.randrange(0, ncols)
        c1 = rng.randrange(c0 + 1, ncols + 1)
        out.append(((r0, r1), (c0, c1)))
    return out


def released(live: Live, tiles: list[GridTile]) -> None:
    for tile in tiles:
        tile.release()
    assert live.budget.used(READ_SCRATCH) == 0, live.budget.snapshot()


# ============================================================================== tiles
@pytest.mark.parametrize("target", TARGETS, ids=_target_id)
def test_target_tiles_through_the_service_equal_the_oracle(
    target: tuple[str, str],
    make_live: Callable[[], Live],
    store_path: Path,
    oracles: dict[str, Oracle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group, part = target
    oracle = oracles[group]
    assert (part == "index") <= (oracle.kind in TABLE_KINDS)
    live = make_live()
    file_id = live.open_file(store_path)
    seen = spy_names(monkeypatch)
    path = table_target(group, part)  # type: ignore[arg-type]
    opened = live.grid_open(("grid", 0), file_id, path)
    check_opened(opened, oracle, path, part)
    rows, ncols = opened.spec.shape[0], len(opened.columns)
    if rows == 0:  # /variants/empty_fixed: nothing to read, the names are checked above
        assert_no_nul(seen)
        return
    tiles = live.read(opened, (0, rows), (0, ncols), Priority.VISIBLE)
    try:
        compared = check_tiles(opened, tiles, oracle, part, f"{path!r} whole")
        expected_cells = rows * (sum(1 for n in oracle.order if oracle.columns[n] is not None)
                                 if part == "table" else 1)  # fmt: skip
        if oracle.index is not None and part == "table":
            expected_cells += rows
        assert compared == expected_cells, (compared, expected_cells)
    finally:
        released(live, tiles)
    for (r0, r1), (c0, c1) in windows(rows, ncols, path):
        tiles = live.read(opened, (r0, r1), (c0, c1), Priority.PREFETCH)
        try:
            check_tiles(opened, tiles, oracle, part, f"{path!r} rows {r0}..{r1} cols {c0}..{c1}")
            covered = {tile.key.tr for tile in tiles if tile.key.source == 0}
            first = min(t.rows[0] for t in tiles if t.key.source == 0)
            last = max(t.rows[1] for t in tiles if t.key.source == 0)
            assert first <= r0, (first, last, r0, r1, covered)
            assert last >= r1, (first, last, r0, r1, covered)
        finally:
            released(live, tiles)
    assert seen, "the spy saw no HDF5 open by name"
    assert_no_nul(seen)


def test_two_files_with_the_same_keys_on_one_service(  # noqa: PLR0917  (fixtures)
    make_live: Callable[[], Live],
    store_path: Path,
    modified: Path,
    oracles: dict[str, Oracle],
    modified_oracles: dict[str, Oracle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original and a modified copy open together: views of the same key on both files
    interleave; each file's tiles equal its own oracle (odd storage forms included)."""
    live = make_live()
    original = live.open_file(store_path)
    copy = live.open_file(modified)
    seen = spy_names(monkeypatch)
    for n, key in enumerate(MODIFIED_KEYS):
        theirs = modified_oracles[key]
        view_copy: ViewKey = ("grid", 2 * n + 1)
        opened_copy = live.grid_open(view_copy, copy, table_target(key))
        check_opened(opened_copy, theirs, table_target(key), "table")
        ours: Oracle | None = oracles.get(key)
        opened_orig = None
        if ours is not None:  # the same key of the original, opened after the copy's
            opened_orig = live.grid_open(("grid", 2 * n + 2), original, table_target(key))
            check_opened(opened_orig, ours, table_target(key), "table")
        for opened, oracle, name in ((opened_copy, theirs, "copy"), (opened_orig, ours, "orig")):
            if opened is None or oracle is None:
                continue
            rows, ncols = opened.spec.shape[0], len(opened.columns)
            if rows == 0:
                continue
            tiles = live.read(opened, (0, rows), (0, ncols), Priority.VISIBLE)
            try:
                check_tiles(opened, tiles, oracle, "table", f"{name} {key}")
            finally:
                released(live, tiles)
    assert_no_nul(seen)


# ============================================================================== CSV
def in_process_bytes(
    path: Path, spec: ExportSpec, out: Path, steps: list[int] | None = None
) -> bytes:
    """The same ExportSpec run by ``export_jobs`` in this process (its own Slicer): its bytes
    (``steps`` receives the number of steps it took)."""
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    other = dataclasses.replace(
        spec, out_path=str(out), part_path=part_path(str(out), spec.export_id + 10_000, os.getpid())
    )
    count = 0
    try:
        with LocalH5File(path, budget) as handle:
            state = ej.plan_export(slicer, handle, other, tiles=None)  # a table has no matrix
            try:
                while ej.export_step(state, slicer, handle, check=lambda: None):
                    count += 1
                ej.finish_export(state)
            finally:
                ej.abort_export(state)
    finally:
        slicer.close()
    assert budget.used() == 0, budget.snapshot()
    assert not os.path.exists(other.part_path)
    if steps is not None:
        steps.append(count)
    return out.read_bytes()


def oracle_csv(opened: GridOpened, oracle: Oracle, spec: ExportSpec) -> list[list[str]]:
    """The CSV ``spec`` should give, from the oracle's values written with the grid's
    canonical texts (``cells.copy_texts``): refused columns empty, the index as row labels."""
    ((r0, r1),) = spec.row_spans
    logicals = [a + k for a, n in spec.col_runs for k in range(n)]
    is_index = opened.path.endswith("\x00index")
    columns: list[list[str]] = []
    for logical in logicals:
        column = opened.columns[logical]
        values = oracle.index if is_index else oracle.columns[column.name]
        if values is None:
            columns.append([""] * (r1 - r0))
        else:
            columns.append(cells.copy_texts(np.asarray(values[r0:r1]), column, pace=False))
    lines: list[list[str]] = []
    if spec.header:
        head = [] if spec.row_label is None else [spec.row_label]
        lines.append([*head, *spec.header_texts])
    scale = next((s for s in opened.scales if s.dim == opened.spec.row_dim), None)
    if spec.row_label is None:
        labels: list[str] | None = None
    elif spec.row_label != "row" and scale is not None and scale.column is not None:
        assert oracle.index is not None
        labels = cells.copy_texts(np.asarray(oracle.index[r0:r1]), scale.column, pace=False)
    else:
        labels = [str(r) for r in range(r0, r1)]
    for i in range(r1 - r0):
        lead = [] if labels is None else [labels[i]]
        lines.append([*lead, *(c[i] for c in columns)])
    return lines


@dataclass(frozen=True)
class Variant:
    name: str
    header: bool = True
    labels: bool = True
    rows: tuple[float, float] | None = None  # fractions of the table
    runs: Callable[[int], tuple[tuple[int, int], ...]] | None = None


VARIANTS: tuple[Variant, ...] = (
    Variant("default"),
    Variant("no-header", header=False),
    Variant("row-numbers", labels=False),  # row_label "row": numbers, not the index
    Variant("no-labels", header=True, labels=False, rows=(0.25, 0.30)),
    Variant("window", rows=(0.37, 0.61)),
    # hidden columns, and moved ones (the last column first): refused columns included
    Variant("hidden", runs=lambda n: ((n - 1, 1), (0, 2))),
    Variant("moved", rows=(0.9, 1.0), runs=lambda n: ((n - 2, 2), (1, n - 3))),
)


def variant_spec(opened: GridOpened, variant: Variant, out: Path, export_id: int) -> ExportSpec:
    rows = opened.spec.shape[0]
    window = None
    if variant.rows is not None:
        window = (int(rows * variant.rows[0]), max(int(rows * variant.rows[0]) + 1,
                                                    int(rows * variant.rows[1])))  # fmt: skip
    scale = next((s for s in opened.scales if s.dim == opened.spec.row_dim), None)
    if not variant.labels:
        row_label: str | None = "row" if variant.name == "row-numbers" else None
    else:
        row_label = scale.name if scale is not None else "row"
    runs = None if variant.runs is None else variant.runs(len(opened.columns))
    return spec_for(
        opened,
        out,
        rows=window,
        header=variant.header,
        row_label=row_label,
        runs=runs,
        export_id=export_id,
    )


@pytest.mark.parametrize("group", ["/fixed", "/table"])
def test_real_worker_csv_equals_the_in_process_export_byte_for_byte(
    group: str,
    make_live: Callable[[], Live],
    store_path: Path,
    oracles: dict[str, Oracle],
    tmp_path: Path,
) -> None:
    """The duty: the real worker's CSV of ``/fixed`` and ``/table`` (planned in the child)
    equals the in-process ``export_jobs`` file byte for byte, for every variant; both equal
    the oracle's texts."""
    live = make_live()
    file_id = live.open_file(store_path)
    target = table_target(group)
    opened = live.grid_open(("grid", 0), file_id, target)
    oracle = oracles[group]
    check_opened(opened, oracle, target, "table")
    if group == "/fixed":  # the refused (pickled) columns take part in every variant
        assert [c.name for c in opened.columns if c.kind == "refused"] == ["label", "obj"]
    for n, variant in enumerate(VARIANTS, start=1):
        out = tmp_path / f"{variant.name}.csv"
        spec = variant_spec(opened, variant, out, export_id=n)
        done = live.run_export(file_id, spec)
        assert done.out_path == str(out)
        assert done.rows == sum(b - a for a, b in spec.row_spans)
        got = out.read_bytes()
        assert done.nbytes == len(got)
        reference = in_process_bytes(store_path, spec, tmp_path / f"{variant.name}.ref.csv")
        assert got == reference, f"{group} {variant.name}: the worker's CSV differs"
        assert read_csv(out) == oracle_csv(opened, oracle, spec), f"{group} {variant.name}"
        assert b"\x00" not in got
        assert [p for p in os.listdir(tmp_path) if "tinyh5-part" in p] == []


def test_real_worker_csv_of_every_other_target_equals_in_process(  # noqa: PLR0917  (fixtures)
    make_live: Callable[[], Live],
    store_path: Path,
    modified: Path,
    oracles: dict[str, Oracle],
    modified_oracles: dict[str, Oracle],
    tmp_path: Path,
) -> None:
    """Every other target (``"index"`` parts too) and the modified copy's keys: the worker's
    default CSV equals the in-process bytes and the oracle's texts."""
    live = make_live()
    ids = {store_path: live.open_file(store_path), modified: live.open_file(modified)}
    cases: list[tuple[Path, str, str, Oracle]] = [
        (store_path, g, p, oracles[g]) for g, p in TARGETS if g not in ("/fixed", "/table")
    ]
    cases += [(modified, k, "table", modified_oracles[k]) for k in MODIFIED_KEYS]
    mismatches: list[str] = []
    for n, (path, group, part, oracle) in enumerate(cases, start=1):
        target = table_target(group, part)  # type: ignore[arg-type]
        opened = live.grid_open(("grid", n), ids[path], target)
        check_opened(opened, oracle, target, part)
        scale = next((s for s in opened.scales if s.dim == opened.spec.row_dim), None)
        out = tmp_path / f"t{n}.csv"
        spec = spec_for(opened, out, row_label=scale.name if scale is not None else "row",
                        export_id=n)  # fmt: skip
        live.run_export(ids[path], spec)
        got = out.read_bytes()
        reference = in_process_bytes(path, spec, tmp_path / f"t{n}.ref.csv")
        if got != reference:
            mismatches.append(f"{path.name} {group} {part}: worker bytes differ")
        if read_csv(out) != oracle_csv(opened, oracle, spec):
            mismatches.append(f"{path.name} {group} {part}: differs from the oracle")
        out.unlink()
    assert mismatches == []


# ============================================================================== wide tables
@pytest.mark.parametrize("key", WIDE_KEYS)
def test_wide_tables_through_the_service(  # noqa: PLR0917  (fixtures)
    key: str,
    make_live: Callable[[], Live],
    wide: Path,
    wide_oracles: dict[str, Oracle],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thousands of columns: the record geometry cuts them into field groups, each mixing two
    source datasets (interleaved block names; elements of two array members in
    ``non_index_axes`` order); every tile equals the oracle, then the worker's CSV equals the
    in-process bytes and the oracle's texts (whole, and a moved/hidden column subset)."""
    oracle = wide_oracles[key]
    live = make_live()
    file_id = live.open_file(wide)
    seen = spy_names(monkeypatch)
    target = table_target(key)
    opened = live.grid_open(("grid", 0), file_id, target)
    check_opened(opened, oracle, target, "table")
    rows, ncols = opened.spec.shape[0], len(opened.columns)
    assert ncols == (WIDE_FRAME_COLS if key == "/wide" else sum(WIDE_TABLE_ELEMS))
    sources = {c.source.path for c in opened.columns if c.source is not None}
    assert len(sources) == (2 if key == "/wide" else 1)
    tiles = live.read(opened, (0, rows), (0, ncols), Priority.VISIBLE)
    try:
        assert len({t.key.tc for t in tiles if t.key.source == 0}) > 1, "one field group only"
        compared = check_tiles(opened, tiles, oracle, "table", f"{key} whole")
        assert compared == rows * (ncols + 1)
    finally:
        released(live, tiles)
    for (r0, r1), (c0, c1) in windows(rows, ncols, key):
        tiles = live.read(opened, (r0, r1), (c0, c1), Priority.PREFETCH)
        try:
            check_tiles(opened, tiles, oracle, "table", f"{key} {r0}..{r1} x {c0}..{c1}")
        finally:
            released(live, tiles)
    assert_no_nul(seen)
    for n, runs in enumerate((None, ((ncols - 5, 5), (3, 17), (1_000, 2))), start=1):
        out = tmp_path / f"wide{n}.csv"
        scale = next(s for s in opened.scales if s.dim == opened.spec.row_dim)
        spec = spec_for(opened, out, row_label=scale.name, runs=runs, export_id=n)
        live.run_export(file_id, spec)
        reference = in_process_bytes(wide, spec, tmp_path / f"wide{n}.ref.csv")
        assert out.read_bytes() == reference, f"{key} {runs}: the worker's CSV differs"
        assert read_csv(out) == oracle_csv(opened, oracle, spec), f"{key} {runs}"


# ============================================================================== band sizes
BAND_ROWS = 7  # export_jobs' band rows in this process only: band edges inside every chunk
#: /table keeps all its rows in one 25,575-row blosc2 chunk: every band decodes it, so bands of
#: 7 rows would be refused by the decode limit (1.1 GB); 997 rows still end inside the chunk
TABLE_BAND_ROWS = 997


def small_bands(monkeypatch: pytest.MonkeyPatch, band_rows: int = BAND_ROWS) -> None:
    """Cut this process's exports into bands of at most ``band_rows`` rows (``_band_rows``
    sizes every band; the worker child keeps its own, default bands)."""
    real = ej._band_rows

    def banded(*args: Any, **kwargs: Any) -> int:
        return min(real(*args, **kwargs), band_rows)

    monkeypatch.setattr(ej, "_band_rows", banded)


@pytest.mark.parametrize("group", ["/fixed", "/table"])
def test_worker_csv_equals_an_in_process_export_cut_into_small_bands(  # noqa: PLR0917  (fixtures)
    group: str,
    make_live: Callable[[], Live],
    store_path: Path,
    oracles: dict[str, Oracle],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker writes ``/fixed`` and ``/table`` in its default bands (one band each: the
    tables are small, ``/table``'s one chunk holds every row); in this process the same specs
    are read and written in bands of 7 rows (``/table``: 997), whose edges fall inside the
    chunk and inside the row windows. The bytes must not depend on where the bands end (the
    default export, a row window with moved columns, the refused columns included)."""
    live = make_live()
    file_id = live.open_file(store_path)
    target = table_target(group)
    opened = live.grid_open(("grid", 0), file_id, target)
    check_opened(opened, oracles[group], target, "table")
    band_rows = TABLE_BAND_ROWS if group == "/table" else BAND_ROWS
    small_bands(monkeypatch, band_rows)
    for n, variant in enumerate((VARIANTS[0], VARIANTS[-1]), start=1):
        out = tmp_path / f"{variant.name}.csv"
        spec = variant_spec(opened, variant, out, export_id=n)
        live.run_export(file_id, spec)
        steps: list[int] = []
        reference = in_process_bytes(store_path, spec, tmp_path / f"{variant.name}.ref.csv", steps)
        rows = sum(b - a for a, b in spec.row_spans)
        assert steps[0] >= rows // band_rows, (group, variant.name, steps, "too few bands")
        assert out.read_bytes() == reference, f"{group} {variant.name}: bytes depend on the bands"


def test_wide_table_csv_cut_into_small_bands(
    make_live: Callable[[], Live],
    wide: Path,
    wide_oracles: dict[str, Oracle],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``/wide_table`` rows are about 10 KB (1,240 elements of two array members in 64-row
    chunks): in-process bands of 7 rows over a window starting and ending inside chunks; the
    worker's file and the oracle's texts are equal to it."""
    live = make_live()
    file_id = live.open_file(wide)
    target = table_target("/wide_table")
    opened = live.grid_open(("grid", 0), file_id, target)
    oracle = wide_oracles["/wide_table"]
    check_opened(opened, oracle, target, "table")
    small_bands(monkeypatch)
    out = tmp_path / "wide.csv"
    scale = next(s for s in opened.scales if s.dim == opened.spec.row_dim)
    spec = spec_for(opened, out, row_label=scale.name, rows=(17, 211), export_id=1)
    live.run_export(file_id, spec)
    steps: list[int] = []
    reference = in_process_bytes(wide, spec, tmp_path / "wide.ref.csv", steps)
    assert steps[0] >= (211 - 17) // BAND_ROWS, steps
    assert out.read_bytes() == reference
    assert read_csv(out) == oracle_csv(opened, oracle, spec)

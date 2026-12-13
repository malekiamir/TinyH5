"""``GridService`` (M3 contract 4.3, 3.3, 3.5, 3.9, 8.1.2) with a manual-mode ``IoService``
(jobs run when the test calls ``run``), a queued ``FakeWorker`` (replies when the test calls its
``run_pending``) and the real ``BrowseService`` for files: request routing, views and
generations, coalescing, stale results, tasks, reference paths and their LRU, worker failures,
popovers, copies, file events and shutdown; references end to end; and the cross-check of the
service's payloads against ``FakeGrid``'s on identical requests (W2-0 gate notes, LD2-8)."""

from __future__ import annotations

import functools
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.grid import FakeGrid
from tests.fakes.worker import FakeWorker
from tests.services.plain import assert_plain
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import FileChangedError
from tinyh5.core.nodeinfo import child_entries
from tinyh5.core.util import MiB
from tinyh5.services import cells
from tinyh5.services import grid_jobs as gj
from tinyh5.services import grid_service as gs
from tinyh5.services.browse import BrowseService
from tinyh5.services.grid_service import ADDR_CACHE_ENTRIES, ADDR_ENTRY_OVERHEAD, GridService
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    Conventions,
    CopyRequest,
    CopyText,
    GridOpened,
    GridTile,
    GridTiles,
    LocatedAddrs,
    TileRequest,
)
from tinyh5.services.gridgeom import CellRange, GridSelection, SliceSpec, TileGeometry
from tinyh5.services.io_context import IoContext, attr_text_nbytes
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import GridPort, WorkerPort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileStateEvent
from tinyh5.services.worker_protocol import WOp

pytestmark = pytest.mark.gui

VIEW: ViewKey = ("grid", 0)
SIGNALS = (
    "opened",
    "tilesReady",
    "conventionsReady",
    "pathsReady",
    "cellReady",
    "copyProgress",
    "copyReady",
    "failed",
)


# ---------------------------------------------------------------------------------- harness
class FakeStatProbe:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        self.requests.append((list(paths), done, timeout_s))

    def key_now(self, path: str, timeout_s: float) -> KeyResult:
        del path, timeout_s
        return "timeout"

    def close(self) -> None:
        pass


@dataclass
class Rig:
    grid: GridService
    browse: BrowseService
    io: IoService
    worker: FakeWorker
    tasks: TaskRegistry
    budget: MemoryBudget
    contexts: list[IoContext]
    events: list[tuple[str, Any]] = field(default_factory=list)

    def run(self) -> int:
        return self.io.run_pending()

    def open(self, path: Path | str) -> int:
        file_id = self.browse.open_file(str(path))
        self.run()
        assert self.browse.file_info(file_id) is not None
        return file_id

    def of(self, name: str) -> list[Any]:
        return [value for signal, value in self.events if signal == name]

    @property
    def ctx(self) -> IoContext:
        return self.contexts[0]

    def opened(self, file_id: int, path: str, view: ViewKey = VIEW) -> GridOpened:
        gen = self.grid.open(view, file_id, path)
        self.run()
        opened = [o for o in self.of("opened") if o.path == path and o.gen == gen]
        assert opened, [f.error.full_text() for f in self.of("failed")]
        return cast(GridOpened, opened[-1])

    def release(self) -> None:
        """Release every held payload (the test's consumer)."""
        for _, value in self.events:
            release = getattr(value, "release", None)
            if callable(release):
                release()


def _record(events: list[tuple[str, Any]], name: str, value: object) -> None:
    assert_plain(value, max_items=None)
    events.append((name, value))


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def make(qapp: Any, budget: MemoryBudget) -> Iterator[Callable[..., Rig]]:
    del qapp
    made: list[Rig] = []

    def factory(*, worker_mode: str = "queued", total: MemoryBudget | None = None) -> Rig:
        use = total if total is not None else budget
        contexts: list[IoContext] = []

        def context() -> IoContext:
            ctx = IoContext(use)
            contexts.append(ctx)
            return ctx

        io = IoService(context, mode="manual", check_payloads=True)
        worker = FakeWorker(MemoryBudget(256 * MiB), mode=worker_mode)  # type: ignore[arg-type]
        tasks = TaskRegistry()
        browse = BrowseService(
            io, cast(WorkerPort, worker), tasks, use, cast(StatProbe, FakeStatProbe())
        )
        grid = GridService(io, cast(WorkerPort, worker), browse, tasks, use)
        rig = Rig(grid, browse, io, worker, tasks, use, contexts)
        for name in SIGNALS:
            getattr(grid, name).connect(functools.partial(_record, rig.events, name))
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.release()
        rig.grid.shutdown()
        rig.browse.shutdown()
        rig.worker.close()
        assert len(rig.tasks) == 0
        assert rig.budget.used() == 0, rig.budget.snapshot()
        rig.grid.deleteLater()
        rig.browse.deleteLater()
        rig.tasks.deleteLater()


@pytest.fixture
def rig(make: Callable[..., Rig]) -> Rig:
    return make()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


def tile_request(
    opened: GridOpened,
    rows: tuple[int, int],
    cols: tuple[int, int],
    *,
    gen: int | None = None,
    spec: SliceSpec | None = None,
    sources: tuple[tuple[int, str, TileGeometry], ...] = (),
    allowance: int = 0,
) -> TileRequest:
    spec = opened.spec if spec is None else spec
    geometry = opened.geometry
    keys = tuple(geometry.tiles(rows, cols, spec))
    for source, _, scale in sources:
        keys += tuple(scale.tiles(rows, cols, spec, source=source))
    return TileRequest(
        opened.view,
        opened.gen if gen is None else gen,
        opened.file_id,
        opened.path,
        spec,
        geometry,
        keys,
        sources,
        allowance,
    )


def copy_request(
    opened: GridOpened,
    ranges: tuple[CellRange, ...],
    *,
    paths: tuple[tuple[int, str], ...] = (),
    headers: bool = False,
) -> CopyRequest:
    visual = [v for a, b in gj.merged_spans((r.c0, r.c1) for r in ranges) for v in range(a, b)]
    if opened.spec.col_dim is not None:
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
    return CopyRequest(
        view=opened.view,
        gen=opened.gen,
        file_id=opened.file_id,
        path=opened.path,
        selection=GridSelection(opened.spec, rows, cols, None, (), False),
        columns=columns,
        column_index=tuple(visual),
        ranges=ranges,
        headers=headers,
        header_texts=texts if headers else (),
        row_label="row" if headers else None,
        precisions=tuple(None for _ in columns),
        paths=paths,
    )


def addresses(rig: Rig, file_id: int, group: str) -> dict[str, int]:
    entries = child_entries(rig.ctx.handle(file_id), group, 0, 100_000)
    return dict(zip(entries.names, (int(a) for a in entries.addrs), strict=True))


# ---------------------------------------------------------------------------------- basics
def _as_port(service: GridService) -> GridPort:
    """Static check (mypy): GridService implements every GridPort method (4.3)."""
    return service


def test_the_service_is_a_grid_port_with_the_contract_constants() -> None:
    assert _as_port.__annotations__["return"] in ("GridPort", GridPort)
    for name in (
        "bump",
        "open",
        "request_tiles",
        "cancel_tiles",
        "request_conventions",
        "locate",
        "path_of",
        "is_missing",
        "paths_snapshot",
        "read_cell",
        "cancel_cell",
        "copy",
        "cancel_copy",
        "end_raise",
        "clear_caches",
        "worker_available",
    ):
        assert callable(getattr(GridService, name)), name
        assert callable(getattr(GridPort, name)), name
    assert ADDR_CACHE_ENTRIES == 10_000
    assert gs.LOCATE_BATCH == 4_096


def test_open_delivers_the_shared_nodeinfo(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/compound_simple")
    assert opened.info is rig.ctx.slicer.info(rig.ctx.handle(file_id), "/dtypes/compound_simple")
    assert [c.name for c in opened.columns] == ["id", "x", "y", "ok", "label"]
    assert rig.io.generation(VIEW) == opened.gen == 1
    gen = rig.grid.open(VIEW, file_id, "/groups")
    assert gen == 2
    rig.run()
    failed = rig.of("failed")
    assert [(f.op, f.gen, f.error.kind) for f in failed] == [("open", 2, "ObjectNotFoundError")]
    rig.grid.open(VIEW, 99, "/dtypes/int32")  # not an open file: nothing at all
    rig.run()
    assert len(rig.of("failed")) == 1


def test_an_older_open_is_dropped(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    rig.grid.open(VIEW, file_id, "/dtypes/int32")
    newer = rig.grid.open(VIEW, file_id, "/dtypes/int16")
    rig.run()
    assert [(o.path, o.gen) for o in rig.of("opened")] == [("/dtypes/int16", newer)]


def test_job_labels_are_short(rig: Rig, tmp_path: Path) -> None:
    """Job labels keep at most 120 characters, the end of the path (the I/O trace keeps 4,096
    labels, uncharged)."""
    path = tmp_path / "deep.h5"
    deep = "/" + "/".join(f"level_{i:03d}" for i in range(40))
    with h5py.File(path, "w") as f:
        f.create_dataset(deep + "/values", data=np.arange(3))
    file_id = rig.open(path)
    rig.opened(file_id, deep + "/values")
    label = rig.io.trace()[-1].label
    assert label.startswith("grid open ...")
    assert label.endswith("/values")
    assert len(label) == gs.LABEL_CHARS


# ---------------------------------------------------------------------------------- tiles
def test_tiles_are_delivered_and_a_newer_request_of_the_key_stops_the_older(
    rig: Rig, zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coalescing by ``("grid-vis", view)``: the older request stops at its next tile (its
    tiles already delivered stay delivered); the newer is read."""
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/compound_wide")
    monkeypatch.setattr(gj, "GRID_SLICE_MS", 0.0)  # one tile per slice
    reads: list[Any] = []
    original = gj.read_tile

    def counting(*args: Any) -> GridTile:
        reads.append(args[3])
        return original(*args)

    monkeypatch.setattr(gj, "read_tile", counting)
    key = ("grid-vis", VIEW)
    old = tile_request(opened, (0, 40), (0, opened.geometry.ncols))
    assert len(old.keys) > 3
    rig.grid.request_tiles(old, priority=Priority.VISIBLE, key=key)
    assert rig.io.run_pending(max_jobs=1) == 1
    first = rig.of("tilesReady")
    assert [len(d.tiles) for d in first] == [1]
    assert not first[0].final
    new = tile_request(opened, (40, 80), (0, 70))
    rig.grid.request_tiles(new, priority=Priority.VISIBLE, key=key)
    rig.run()
    delivered = [t.key for d in rig.of("tilesReady") for t in d.tiles]
    assert delivered == [old.keys[0], *new.keys]
    assert reads == delivered  # the rest of the older request was never read
    assert rig.of("tilesReady")[-1].final


def test_stale_tiles_are_released(rig: Rig, zoo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/float64")
    request = tile_request(opened, (0, 10), (0, 1))
    rig.grid.request_tiles(request, priority=Priority.VISIBLE, key=("grid-vis", VIEW))
    original = gj.read_tile

    def bump_while_reading(*args: Any) -> GridTile:
        tile = original(*args)
        rig.grid.bump(VIEW)  # a slice change while the I/O thread reads
        return tile

    monkeypatch.setattr(gj, "read_tile", bump_while_reading)
    rig.run()
    assert rig.of("tilesReady") == []
    assert rig.budget.used(READ_SCRATCH) == 0  # released where it was dropped
    rig.grid.request_tiles(request, priority=Priority.VISIBLE, key=("grid-vis", VIEW))
    rig.run()  # a request made for an older generation is not even read
    assert rig.of("tilesReady") == []


def test_cancel_tiles(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/float64")
    request = tile_request(opened, (0, 10), (0, 1))
    rig.grid.request_tiles(request, priority=Priority.VISIBLE, key=("grid-vis", VIEW))
    rig.grid.request_tiles(request, priority=Priority.PREFETCH, key=("grid-pre", VIEW))
    rig.grid.cancel_tiles(VIEW)
    rig.run()
    assert rig.of("tilesReady") == []
    assert rig.budget.used(READ_SCRATCH) == 0


def test_a_failed_tile_request(rig: Rig, fixtures: FixtureStore, tmp_path: Path) -> None:
    path = tmp_path / "zoo.h5"
    path.write_bytes(fixtures.path("zoo", "zoo.h5").read_bytes())
    file_id = rig.open(path)
    opened = rig.opened(file_id, "/dtypes/float64")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    rig.grid.request_tiles(
        tile_request(opened, (0, 10), (0, 1)), priority=Priority.VISIBLE, key=("grid-vis", VIEW)
    )
    rig.run()
    failed = rig.of("failed")
    assert [(f.op, f.error.kind, f.path, f.gen) for f in failed] == [
        ("tiles", "FileChangedError", "/dtypes/float64", opened.gen)
    ]


def test_a_long_read_registers_a_task_that_discards(rig: Rig, zoo: Path, qtbot: QtBot) -> None:
    """``task_label`` (heavy datasets, raised reads): a task shown after 300 ms whose button
    discards the result (a bump); it finishes with the final outcome or a bump."""
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/float64")
    request = tile_request(opened, (0, 10), (0, 1))
    label = "Reading float64: decoding one 8.0 MB chunk; other panels wait until it finishes"
    rig.grid.request_tiles(
        request, priority=Priority.VISIBLE, key=("grid-vis", VIEW), task_label=label
    )
    assert len(rig.tasks) == 1
    assert rig.tasks.tasks() == []  # hidden for 300 ms
    qtbot.waitUntil(lambda: len(rig.tasks.tasks()) == 1, timeout=10_000)
    assert rig.tasks.tasks()[0].label == label
    assert rig.tasks.tasks()[0].cancellable
    rig.run()
    assert len(rig.tasks) == 0  # finished with the final outcome
    assert len(rig.of("tilesReady")) == 1
    # Discard Result: the task's cancel bumps the view and nothing is delivered.
    gen = rig.io.generation(VIEW)
    request = replace(request, gen=gen)
    rig.grid.request_tiles(
        request, priority=Priority.VISIBLE, key=("grid-vis", VIEW), task_label=label
    )
    task_id = next(iter(rig.tasks._tasks))
    rig.tasks.cancel(task_id)
    assert rig.io.generation(VIEW) == gen + 1
    rig.run()
    assert len(rig.of("tilesReady")) == 1
    assert len(rig.tasks) == 0
    # A bump finishes the task of a running request too.
    rig.grid.request_tiles(
        replace(request, gen=gen + 1),
        priority=Priority.VISIBLE,
        key=("grid-vis", VIEW),
        task_label=label,
    )
    assert len(rig.tasks) == 1
    rig.grid.bump(VIEW)
    assert len(rig.tasks) == 0
    rig.run()


# ---------------------------------------------------------------------------------- copy
def test_a_copy_survives_a_slice_change_and_reports_progress(
    rig: Rig, fixtures: FixtureStore, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy runs on ``("grid-copy", v)``: a bump of ``("grid", v)`` (a slice change) does
    not touch it; its task is shown after 300 ms with progress and finished at the end."""
    file_id = rig.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = rig.opened(file_id, "/sparse")
    monkeypatch.setattr(gj, "GRID_SLICE_MS", 0.0)  # one row chunk per slice
    request = copy_request(opened, (CellRange(0, 9_000, 0, 10),))
    rig.grid.copy(request, label="Copying 90,000 cells")
    assert len(rig.tasks) == 1
    rig.io.run_pending(max_jobs=1)
    rig.grid.bump(VIEW)
    qtbot.waitUntil(lambda: len(rig.tasks.tasks()) == 1, timeout=10_000)
    rig.io.run_pending(max_jobs=1)
    progress = rig.of("copyProgress")
    assert [p.rows_done for p in progress] == [4_096, 8_192]
    assert rig.tasks.tasks()[0].progress == pytest.approx(progress[-1].fraction)
    rig.run()
    texts = rig.of("copyReady")
    assert len(texts) == 1
    text = texts[0]
    assert isinstance(text, CopyText)
    assert text.text.count("\n") == 8_999
    assert len(rig.tasks) == 0
    assert text.lease is not None
    assert not text.lease.released
    assert rig.budget.used(DECODED_STRINGS) >= text.nbytes
    text.release()


def test_cancel_copy_finishes_its_task(
    rig: Rig, fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_id = rig.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = rig.opened(file_id, "/sparse")
    monkeypatch.setattr(gj, "GRID_SLICE_MS", 0.0)
    rig.grid.copy(copy_request(opened, (CellRange(0, 9_000, 0, 10),)), label="Copying")
    rig.io.run_pending(max_jobs=1)
    assert rig.budget.used(DECODED_STRINGS) > rig.ctx.slicer.info_nbytes  # the text so far
    rig.grid.cancel_copy(VIEW)
    # Released at once: only the Slicer's NodeInfo cache stays charged.
    assert rig.budget.used(DECODED_STRINGS) == rig.ctx.slicer.info_nbytes
    assert len(rig.tasks) == 0
    failed = rig.of("failed")
    assert [(f.op, f.error.kind) for f in failed] == [("copy", "Cancelled")]
    rig.run()
    assert rig.of("copyReady") == []
    rig.grid.cancel_copy(VIEW)  # nothing running: nothing emitted
    assert len(rig.of("failed")) == 1


def test_a_copy_task_cancel_and_a_replacing_copy(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/compound_simple")
    rig.grid.copy(copy_request(opened, (CellRange(0, 6, 0, 5),)), label="Copying 30 cells")
    task_id = next(iter(rig.tasks._tasks))
    rig.tasks.cancel(task_id)  # the task's button
    assert [(f.op, f.error.kind) for f in rig.of("failed")] == [("copy", "Cancelled")]
    rig.grid.copy(copy_request(opened, (CellRange(0, 6, 0, 5),)), label="Copying 30 cells")
    rig.grid.copy(copy_request(opened, (CellRange(0, 2, 0, 1),)), label="Copying 2 cells")
    assert len(rig.tasks) == 1  # the replaced copy ended silently
    rig.run()
    assert [t.text.count("\n") for t in rig.of("copyReady")] == [1]
    assert len(rig.of("failed")) == 1


def test_a_copy_above_the_limit_is_refused_at_once(
    rig: Rig, fixtures: FixtureStore, qtbot: QtBot
) -> None:
    file_id = rig.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = rig.opened(file_id, "/sparse")
    rig.grid.copy(copy_request(opened, (CellRange(0, 10_001, 0, 10),)), label="Copying")
    assert rig.of("failed") == []  # never inside the call
    assert len(rig.tasks) == 0
    assert rig.io.pending_count() == 0  # no read at all
    qtbot.waitUntil(lambda: len(rig.of("failed")) == 1, timeout=10_000)
    failure = rig.of("failed")[0]
    assert failure.op == "copy"
    assert failure.error == gj.copy_refusal(100_010)
    assert failure.error.user_message == (
        "This selection has 100,010 cells. Copy is limited to 100,000 cells."
    )


# ---------------------------------------------------------------------------------- cells
def test_popovers_route_by_stored_size(rig: Rig, zoo: Path) -> None:
    """Up to 64 KiB of stored bytes on the I/O thread, larger (or unknown) in the worker,
    whose text is reserved on arrival (``attr_text_nbytes``)."""
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/long_text")
    small = CellRequest(VIEW, opened.gen, file_id, "/dtypes/long_text", (1,), None, (), "t", 300)
    rig.grid.read_cell(small)
    assert rig.worker.pending() == []
    rig.run()
    value = rig.of("cellReady")[0]
    assert isinstance(value, CellValue)
    assert value.nbytes == attr_text_nbytes(value.text)
    value.release()
    large = replace(small, index=(0,), stored_bytes=1 << 20)
    rig.grid.read_cell(large)
    assert rig.run() == 0
    pending = rig.worker.pending()
    assert [(r.op, r.group, r.index, r.fields, r.name) for r in pending] == [
        (WOp.READ_CELL, "/dtypes/long_text", (0,), (), "")
    ]
    before = rig.budget.used(DECODED_STRINGS)
    rig.worker.run_pending()
    big = rig.of("cellReady")[1]
    assert big.clipped
    assert big.nbytes == attr_text_nbytes(big.text)
    assert rig.budget.used(DECODED_STRINGS) == before + big.nbytes
    big.release()
    compound = CellRequest(
        VIEW,
        opened.gen,
        file_id,
        "/dtypes/compound_nested",
        (1,),
        "pos",
        ("pos", "err", "sy"),
        "sy",
        -1,
    )
    rig.grid.read_cell(compound)
    request = rig.worker.pending()[0]
    assert (request.fields, request.name) == (("pos",), "pos.err.sy")
    rig.worker.run_pending()
    assert rig.of("cellReady")[2].text
    rig.of("cellReady")[2].release()


def test_cancel_cell(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/int32")
    for stored in (4, -1):  # the I/O route, then the worker route
        rig.grid.read_cell(
            CellRequest(VIEW, opened.gen, file_id, "/dtypes/int32", (1,), None, (), "x", stored)
        )
        rig.grid.cancel_cell(VIEW)
        rig.run()
        rig.worker.run_pending()
    assert rig.of("cellReady") == []
    assert [(f.op, f.error.kind) for f in rig.of("failed")] == [("cell", "Cancelled")] * 2
    rig.grid.cancel_cell(VIEW)  # nothing running
    assert len(rig.of("failed")) == 2


def test_a_popover_reply_of_an_older_generation_is_dropped_unreserved(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/long_text")
    rig.worker.hold(WOp.READ_CELL)
    rig.grid.read_cell(
        CellRequest(VIEW, opened.gen, file_id, "/dtypes/long_text", (0,), None, (), "t", -1)
    )
    rig.worker.run_pending()
    assert len(rig.worker.held()) == 1
    rig.grid.bump(VIEW)  # a slice change
    before = rig.budget.used(DECODED_STRINGS)
    assert rig.worker.release_held() == 1
    assert rig.of("cellReady") == []
    assert rig.budget.used(DECODED_STRINGS) == before
    # The I/O route checks the generation of ("grid", v) itself (LD2-8 #5).
    rig.grid.read_cell(
        CellRequest(VIEW, opened.gen + 1, file_id, "/dtypes/long_text", (1,), None, (), "t", 300)
    )
    rig.grid.bump(VIEW)
    rig.run()
    assert rig.of("cellReady") == []
    assert rig.budget.used(DECODED_STRINGS) == before


def test_a_popover_the_worker_cannot_take(rig: Rig, zoo: Path, qtbot: QtBot) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/long_text")
    rig.worker.state = "unavailable"
    rig.grid.read_cell(
        CellRequest(VIEW, opened.gen, file_id, "/dtypes/long_text", (0,), None, (), "t", -1)
    )
    assert rig.of("failed") == []
    qtbot.waitUntil(lambda: len(rig.of("failed")) == 1, timeout=10_000)
    assert rig.of("failed")[0].error.kind == "WorkerUnavailable"
    assert not rig.grid.worker_available()


def test_a_popover_that_does_not_fit(make: Callable[..., Rig], zoo: Path) -> None:
    rig = make(total=MemoryBudget(16 * MiB))
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/long_text")
    rig.grid.read_cell(
        CellRequest(VIEW, opened.gen, file_id, "/dtypes/long_text", (0,), None, (), "t", -1)
    )
    rig.worker.run_pending()
    failed = rig.of("failed")
    assert [(f.op, f.error.kind) for f in failed] == [("cell", "BudgetExceededError")]
    assert failed[0].error.get("needed") is not None
    assert failed[0].error.get("available") is not None
    raised = CellRequest(
        VIEW,
        opened.gen,
        file_id,
        "/dtypes/long_text",
        (0,),
        None,
        (),
        "t",
        -1,
        allow_temporary_budget=64 * MiB,
    )
    rig.grid.read_cell(raised)
    rig.worker.run_pending()
    assert len(rig.of("cellReady")) == 1  # forced under an approved raise


# ---------------------------------------------------------------------------------- conventions
def test_conventions_from_the_worker(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/netcdf/temperature")
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    requests = rig.worker.pending()
    assert len(requests) == 1  # one CONVENTIONS per call
    assert requests[0].op is WOp.CONVENTIONS
    rig.worker.run_pending()
    replies = rig.of("conventionsReady")
    assert len(replies) == 1
    conventions = replies[0]
    assert isinstance(conventions, Conventions)
    assert (conventions.view, conventions.gen, conventions.file_id) == (VIEW, opened.gen, file_id)
    wanted = [(p, n) for p, names in opened.pending for n in names]
    assert [(p, n) for p, n, _, _ in conventions.values] == wanted
    values = {(p, n): t for p, n, t, _ in conventions.values}
    assert values[("/netcdf/time", "units")] == "hours since 2000-01-01 00:00:00"
    assert all(e is None for *_, e in conventions.values)


@pytest.mark.parametrize("failure", ["crash", "kill", "changed"])
def test_conventions_when_the_worker_fails(rig: Rig, zoo: Path, failure: str) -> None:
    """A failed reply gives every value ``None`` with the error's kind, so the columns render
    as numbers (3.5); a killed worker answers from its new process."""
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/netcdf/temperature")
    if failure == "crash":
        rig.worker.crash_on(WOp.CONVENTIONS)
    elif failure == "changed":
        rig.worker.fail(WOp.CONVENTIONS, FileChangedError(str(zoo)))
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    if failure == "kill":
        rig.worker.kill()
    rig.worker.run_pending()
    replies = rig.of("conventionsReady")
    assert len(replies) == 1
    errors = {e for *_, e in replies[0].values}
    if failure == "kill":
        assert errors == {None}
        assert any(t is not None for _, _, t, _ in replies[0].values)
    else:
        kind = {"crash": "WorkerCrashed", "changed": "FileChangedError"}[failure]
        assert errors == {kind}
        assert all(t is None for _, _, t, _ in replies[0].values)


def test_conventions_without_a_worker_answer_at_once(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/netcdf/temperature")
    rig.worker.state = "unavailable"
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    replies = rig.of("conventionsReady")  # inside the call
    assert len(replies) == 1
    assert {(t, e) for *_, t, e in replies[0].values} == {(None, "WorkerUnavailable")}
    assert rig.worker.pending() == []


def test_conventions_of_an_older_generation_are_not_asked(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/netcdf/temperature")
    rig.grid.bump(VIEW)
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    assert rig.worker.pending() == []
    rig.worker.state = "unavailable"
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    assert rig.of("conventionsReady") == []


def test_stale_conventions_are_dropped(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/netcdf/temperature")
    rig.worker.hold(WOp.CONVENTIONS)
    rig.grid.request_conventions(VIEW, opened.gen, file_id, opened.pending)
    rig.worker.run_pending()
    rig.grid.bump(VIEW)
    rig.worker.release_held()
    assert rig.of("conventionsReady") == []


# ---------------------------------------------------------------------------------- locate
def test_locate_keeps_one_request_in_flight_per_file(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    dtypes = addresses(rig, file_id, "/dtypes")
    first = [dtypes["int32"], dtypes["int16"]]
    rig.grid.locate(file_id, first)
    rig.grid.locate(file_id, [dtypes["int8"], dtypes["int32"]])  # int32 is in flight
    pending = rig.worker.pending()
    assert [r.addrs for r in pending] == [tuple(first)]
    assert pending[0].priority == int(Priority.PREFETCH)
    rig.worker.run_pending(max_jobs=1)
    assert [r.addrs for r in rig.worker.pending()] == [(dtypes["int8"],)]
    rig.worker.run_pending()
    located = rig.of("pathsReady")
    assert [type(p) for p in located] == [LocatedAddrs, LocatedAddrs]
    assert dict(located[0].paths) == {
        dtypes["int32"]: "/dtypes/int32",
        dtypes["int16"]: "/dtypes/int16",
    }
    assert rig.grid.path_of(file_id, dtypes["int8"]) == "/dtypes/int8"
    snapshot = dict(rig.grid.paths_snapshot(file_id))
    assert snapshot[dtypes["int32"]] == "/dtypes/int32"
    rig.grid.locate(file_id, first)  # known: nothing sent
    assert rig.worker.pending() == []
    charge = sum(
        sys.getsizeof(p) + ADDR_ENTRY_OVERHEAD
        for p in ("/dtypes/int32", "/dtypes/int16", "/dtypes/int8")
    )
    assert rig.budget.used(DECODED_STRINGS) == charge + rig.ctx.slicer.info_nbytes


def test_addresses_no_link_leads_to_are_cached_as_missing(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    rig.grid.locate(file_id, [1, 2])
    rig.worker.run_pending()
    located = rig.of("pathsReady")
    assert [(p.paths, p.missing) for p in located] == [((), (1, 2))]
    assert rig.grid.is_missing(file_id, 1)
    assert rig.grid.path_of(file_id, 1) is None
    assert rig.grid.paths_snapshot(file_id) == ()
    rig.grid.locate(file_id, [1, 2])
    assert rig.worker.pending() == []  # never re-sent
    assert not rig.grid.is_missing(file_id, 3)


def test_a_failed_locate_is_retried_once_after_the_respawn(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    dtypes = addresses(rig, file_id, "/dtypes")
    addr = dtypes["int32"]
    rig.worker.crash_on(WOp.LOCATE_ADDRS, times=2)
    rig.grid.locate(file_id, [addr])
    rig.worker.run_pending(max_jobs=1)  # crash, respawn: the batch is sent again
    assert [r.addrs for r in rig.worker.pending()] == [(addr,)]
    assert rig.of("pathsReady") == []
    rig.worker.run_pending()  # crash again: given up
    assert [(p.paths, p.missing) for p in rig.of("pathsReady")] == [((), (addr,))]
    assert rig.grid.is_missing(file_id, addr)
    assert rig.worker.pending() == []
    rig.grid.locate(file_id, [addr])
    assert rig.worker.pending() == []
    assert rig.worker.crashes == 2


def test_a_failed_locate_while_the_worker_is_ready_is_sent_again_at_once(
    rig: Rig, zoo: Path
) -> None:
    file_id = rig.open(zoo)
    addr = addresses(rig, file_id, "/dtypes")["int32"]
    rig.worker.fail(WOp.LOCATE_ADDRS, times=1)
    rig.grid.locate(file_id, [addr])
    rig.worker.run_pending()
    assert [dict(p.paths) for p in rig.of("pathsReady")] == [{addr: "/dtypes/int32"}]


def test_nothing_is_located_without_a_worker(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    rig.worker.state = "unavailable"
    rig.grid.locate(file_id, [1, 2, 3])
    assert rig.worker.pending() == []
    assert rig.of("pathsReady") == []


def test_the_address_lru_is_bounded_and_charged(
    make: Callable[..., Rig], fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At most ADDR_CACHE_ENTRIES per file, the oldest evicted; each entry charges
    ``getsizeof(path) + 64`` to ``decoded_strings`` without borrowing, and a refused growth
    evicts the oldest (3.6)."""
    monkeypatch.setattr(gs, "ADDR_CACHE_ENTRIES", 1_000)
    rig = make()
    zoo = fixtures.path("zoo", "zoo.h5")
    file_id = rig.open(zoo)
    dense = addresses(rig, file_id, "/groups/dense_5000")  # 5,000 distinct groups
    addrs = list(dense.values())[:1_500]
    rig.grid.locate(file_id, addrs)
    rig.worker.run_pending()
    kept = rig.grid.paths_snapshot(file_id)
    assert len(kept) == 1_000
    assert [a for a, _ in kept] == addrs[500:]  # the oldest went first
    charge = sum(sys.getsizeof(p) + ADDR_ENTRY_OVERHEAD for _, p in kept)
    assert rig.budget.used(DECODED_STRINGS) == charge + rig.ctx.slicer.info_nbytes
    assert rig.grid.path_of(file_id, addrs[0]) is None
    rig.browse.close_file(file_id)
    assert rig.budget.used(DECODED_STRINGS) == 0  # dropped with the file

    small = make(total=MemoryBudget(4 * MiB))  # decoded_strings 209,715 bytes
    file_id = small.open(zoo)
    addrs = list(addresses(small, file_id, "/groups/dense_5000").values())[:3_000]
    small.grid.locate(file_id, addrs)
    small.worker.run_pending()
    kept = small.grid.paths_snapshot(file_id)
    assert 0 < len(kept) < 3_000
    assert kept[-1][0] == addrs[-1]  # the newest are kept
    assert small.budget.used(DECODED_STRINGS) <= small.budget.limit(DECODED_STRINGS)


# ---------------------------------------------------------------------------------- references
@pytest.mark.parametrize(
    "path", ["/dtypes/obj_refs", "/dtypes/region_refs", "/dtypes/compound_refs"]
)
def test_references_end_to_end(rig: Rig, zoo: Path, path: str) -> None:
    """Tiles carry RefCells; their addresses go to LOCATE; the paths that come back render as
    links and copy as paths (5.1, 5.1.1)."""
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, path)
    width = len(opened.columns)
    rows = opened.geometry.nrows
    rig.grid.request_tiles(
        tile_request(opened, (0, rows), (0, width)),
        priority=Priority.VISIBLE,
        key=("grid-vis", VIEW),
    )
    rig.run()
    tile = rig.of("tilesReady")[0].tiles[0]
    assert tile.refs
    wanted = {c.addr for refs in tile.refs.values() for c in refs if c.kind != "null"}
    rig.grid.locate(file_id, wanted)
    rig.worker.run_pending()
    paths = {a: p for a in wanted if (p := rig.grid.path_of(file_id, a)) is not None}
    assert set(paths) == wanted  # every target has a link in zoo
    for column, refs in tile.refs.items():
        texts, styles = cells.format_column(
            tile.column(column),
            opened.columns[column],
            cells.NumberFormat(),
            refs=refs,
            paths=paths,
        )
        for ref, text, style in zip(refs, texts, styles, strict=True):
            if ref.kind == "null":
                assert text == "null"
                assert style & cells.STYLE_MASK == cells.MUTED
            else:
                assert text == "→ " + paths[ref.addr] + (ref.region or "")
                assert style & cells.STYLE_MASK == cells.LINK
    columns = sorted(tile.refs)
    request = copy_request(
        opened,
        (CellRange(0, rows, columns[0], columns[-1] + 1),),
        paths=rig.grid.paths_snapshot(file_id),
    )
    rig.grid.copy(request, label="Copying")
    rig.run()
    text = rig.of("copyReady")[0]
    lines = text.text.split("\n")
    assert len(lines) == rows
    for r, line in enumerate(lines):
        for k, copied in enumerate(line.split("\t")):
            ref = tile.refs[columns[0] + k][r]
            expected = "" if ref.kind == "null" else paths[ref.addr] + (ref.region or "")
            assert copied == expected
    if path == "/dtypes/compound_refs":
        assert lines[:2] == [
            "/dtypes/int32\t/layouts/contiguous[2:5, 3:4]",
            "/groups/empty\t/layouts/contiguous[1:8, 0:1] (3 points)",
        ]


# ---------------------------------------------------------------------------------- files
def test_closing_a_file_drops_its_results(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/float64")
    gen = rig.io.generation(VIEW)
    rig.grid.request_tiles(
        tile_request(opened, (0, 10), (0, 1)), priority=Priority.VISIBLE, key=("grid-vis", VIEW)
    )
    rig.grid.read_cell(CellRequest(VIEW, gen, file_id, "/dtypes/float64", (1,), None, (), "x", -1))
    rig.grid.request_conventions(VIEW, gen, file_id, (("/dtypes/float64", ("units",)),))
    rig.grid.copy(copy_request(opened, (CellRange(0, 4, 0, 1),)), label="Copying")
    rig.grid.locate(file_id, [1])
    rig.browse.close_file(file_id)
    assert rig.io.generation(VIEW) == gen + 1
    assert len(rig.tasks) == 0
    rig.run()
    rig.worker.run_pending()
    for name in (
        "tilesReady",
        "cellReady",
        "conventionsReady",
        "copyReady",
        "pathsReady",
        "failed",
    ):
        assert rig.of(name) == [], name
    assert rig.grid.paths_snapshot(file_id) == ()


def test_a_changed_file_bumps_its_views(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/float64")
    rig.grid.locate(file_id, [addresses(rig, file_id, "/dtypes")["int32"]])
    rig.worker.run_pending()
    assert rig.grid.paths_snapshot(file_id) != ()
    gen = rig.io.generation(VIEW)
    rig.grid.request_tiles(
        tile_request(opened, (0, 10), (0, 1)), priority=Priority.VISIBLE, key=("grid-vis", VIEW)
    )
    rig.browse.fileStateChanged.emit(FileStateEvent(file_id, "unreachable", None))
    assert rig.io.generation(VIEW) == gen  # only changed or gone count
    rig.browse.fileStateChanged.emit(FileStateEvent(file_id, "changed", None))
    assert rig.io.generation(VIEW) == gen + 1
    assert rig.grid.paths_snapshot(file_id) == ()
    rig.run()
    assert rig.of("tilesReady") == []


def test_a_refreshed_file_starts_afresh(rig: Rig, zoo: Path) -> None:
    file_id = rig.open(zoo)
    rig.opened(file_id, "/dtypes/float64")
    rig.grid.locate(file_id, [1])
    rig.worker.run_pending()
    assert rig.grid.is_missing(file_id, 1)
    gen = rig.io.generation(VIEW)
    rig.browse.refresh_file(file_id)
    rig.run()
    assert rig.io.generation(VIEW) == gen + 1
    assert not rig.grid.is_missing(file_id, 1)  # per file generation


def test_end_raise_and_clear_caches_submit_their_jobs(
    rig: Rig, fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_id = rig.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = rig.opened(file_id, "/sparse")
    calls: list[tuple[str, dict[str, Any]]] = []
    for name in ("job_grid_end_raise", "job_grid_clear_caches"):
        original = getattr(gs, name)

        def spy(ctx: Any, token: Any, *, _o: Any = original, _n: str = name, **kw: Any) -> Any:
            calls.append((_n, kw))
            return _o(ctx, token, **kw)

        monkeypatch.setattr(gs, name, spy)
    rig.grid.request_tiles(
        tile_request(opened, (0, 10), (0, 10)), priority=Priority.VISIBLE, key=("grid-vis", VIEW)
    )
    rig.run()
    rig.release()
    assert rig.budget.used("block_cache") > 0
    rig.grid.end_raise(VIEW, file_id, "/sparse")
    rig.grid.bump(VIEW)  # Stop Raise bumps right after: the end of the raise still runs
    rig.grid.clear_caches(file_id)
    rig.run()
    assert sorted(calls, key=lambda c: c[0]) == [  # VISIBLE before METADATA
        ("job_grid_clear_caches", {"file_id": file_id}),
        ("job_grid_end_raise", {"file_id": file_id, "path": "/sparse"}),
    ]
    assert rig.budget.used("block_cache") == 0


def test_shutdown_cancels_and_releases_everything(
    rig: Rig, zoo: Path, fixtures: FixtureStore
) -> None:
    file_id = rig.open(zoo)
    opened = rig.opened(file_id, "/dtypes/float64")
    rig.grid.request_tiles(
        tile_request(opened, (0, 10), (0, 1)),
        priority=Priority.VISIBLE,
        key=("grid-vis", VIEW),
        task_label="Reading",
    )
    rig.grid.read_cell(
        CellRequest(VIEW, opened.gen, file_id, "/dtypes/float64", (1,), None, (), "x", -1)
    )
    rig.grid.copy(copy_request(opened, (CellRange(0, 4, 0, 1),)), label="Copying")
    rig.grid.locate(file_id, [addresses(rig, file_id, "/dtypes")["int32"]])
    rig.grid.shutdown()
    assert len(rig.tasks) == 0
    rig.run()
    rig.worker.run_pending()
    assert rig.events[-1][0] == "opened"  # nothing after the open
    rig.grid.open(VIEW, file_id, "/dtypes/int8")  # calls after shutdown do nothing
    rig.grid.locate(file_id, [1])
    assert rig.io.pending_count() == 0
    assert rig.worker.pending() == []
    rig.grid.shutdown()


# ---------------------------------------------------------------------------------- FakeGrid
CROSS_CHECK = [
    ("/dtypes/int32", (0, 5), (0, 1)),
    ("/dtypes/compound_refs", (0, 4), (0, 4)),
    ("/dtypes/obj_refs", (0, 4), (0, 1)),
    ("/dtypes/region_refs", (0, 5), (0, 1)),
    ("/dtypes/long_text", (0, 2), (0, 1)),
    ("/dtypes/vlen_f8_big", (0, 4), (0, 1)),
    ("/dtypes/compound_nested", (0, 4), (0, 6)),
    ("/dtypes/compound_wide", (0, 30), (60, 200)),
    ("/shapes/six_d", (0, 3), (0, 4)),
    ("/shapes/compound_2d", (990, 1000), (0, 3)),
    ("/shapes/scalar_compound", (0, 1), (0, 3)),
    ("/netcdf/temperature", (0, 10), (0, 20)),
]


def _same_array(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> None:
    """Equal arrays, field by field and element by element for object data."""
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    if a.dtype.names is not None:
        for name in a.dtype.names:
            _same_array(a[name], b[name])
    elif a.dtype.hasobject:
        for x, y in zip(a.reshape(-1).tolist(), b.reshape(-1).tolist(), strict=True):
            if isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y)
            else:
                assert x == y
    else:
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("path", "rows", "cols"), CROSS_CHECK, ids=[p for p, *_ in CROSS_CHECK])
def test_payloads_equal_fakegrids(
    rig: Rig, zoo: Path, path: str, rows: tuple[int, int], cols: tuple[int, int]
) -> None:
    """The same open, tile request and copy request give equal payloads from FakeGrid (which
    the UI agents test against) and from the service (W2-0 gate notes, LD2-8 #7)."""
    fake_budget = MemoryBudget(512 * MiB)
    fake = FakeGrid(fake_budget, delay_ms=None)
    fake_events: list[tuple[str, Any]] = []
    for name in SIGNALS:
        getattr(fake, name).connect(functools.partial(_record, fake_events, name))
    try:
        file_id = rig.open(zoo)
        fake.add_file(file_id, zoo)
        mine = rig.opened(file_id, path)
        fake.open(VIEW, file_id, path)
        theirs = next(v for n, v in fake_events if n == "opened")
        assert mine.spec == theirs.spec
        assert mine.geometry == theirs.geometry
        assert mine.columns == theirs.columns
        assert mine.scales == theirs.scales
        assert mine.pending == theirs.pending
        assert [(p, n) for p, n, _ in mine.attrs] == [(p, n) for p, n, _ in theirs.attrs]
        assert [k for k, _ in mine.root_attrs] == [k for k, _ in theirs.root_attrs]
        assert mine.nbytes == theirs.nbytes

        sources: tuple[tuple[int, str, TileGeometry], ...] = ()
        if path == "/netcdf/temperature":
            sources = (
                (1, "/netcdf/lat", TileGeometry.for_scale(10)),
                (2, "/netcdf/lon", TileGeometry.for_scale(20)),
            )
        request = tile_request(mine, rows, cols, sources=sources)
        rig.grid.request_tiles(request, priority=Priority.VISIBLE, key=("grid-vis", VIEW))
        rig.run()
        fake.request_tiles(
            replace(request, gen=fake.generation(VIEW)),
            priority=Priority.VISIBLE,
            key=("grid-vis", VIEW),
        )
        my_tiles = [t for d in rig.of("tilesReady") for t in d.tiles]
        their_tiles = [t for n, d in fake_events if n == "tilesReady" for t in d.tiles]
        assert [t.key for t in my_tiles] == [t.key for t in their_tiles] == list(request.keys)
        for a, b in zip(my_tiles, their_tiles, strict=True):
            assert (a.kind, a.rows, a.cols, a.leaves) == (b.kind, b.rows, b.cols, b.leaves)
            _same_array(a.data, b.data)
            assert a.lengths.keys() == b.lengths.keys()
            for k, v in a.lengths.items():
                np.testing.assert_array_equal(v, b.lengths[k])
            assert a.refs == b.refs

        width = mine.geometry.ncols if mine.geometry.kind != "scalar" else len(mine.columns)
        c0, c1 = min(cols[0], width - 1), min(cols[1], width)
        if mine.spec.row_dim >= 0:
            copy = copy_request(mine, (CellRange(rows[0], rows[1], c0, c1),), headers=True)
            rig.grid.copy(copy, label="Copying")
            rig.run()
            fake.copy(replace(copy, gen=fake.generation(VIEW)), label="Copying")
            mine_text = rig.of("copyReady")[0].text
            their_text = next(v for n, v in fake_events if n == "copyReady").text
            assert mine_text == their_text
    finally:
        for _, value in fake_events:
            release = getattr(value, "release", None)
            if callable(release):
                release()
        fake.close()
        fake.deleteLater()
    assert fake_budget.used() == 0


def test_the_raise_lifecycle(make: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """A tile request with an approved allowance holds the raised one-chunk cache until
    ``end_raise`` (4.1.3 #7)."""
    rig = make(total=MemoryBudget(64 * MiB))
    file_id = rig.open(fixtures.path("huge_sparse", "huge_sparse.h5"))
    opened = rig.opened(file_id, "/bigchunk_128m")
    rig.grid.request_tiles(
        tile_request(opened, (0, 40), (0, 20)), priority=Priority.VISIBLE, key=("grid-vis", VIEW)
    )
    rig.run()
    refused = rig.of("tilesReady")[0].failed[0].error
    assert refused.kind == "ChunkTooLargeError"
    allowance = refused.get("required_raise")
    assert isinstance(allowance, int)
    before = rig.budget.used(HDF5_CACHES)
    rig.grid.bump(VIEW)
    request = tile_request(
        opened, (0, 40), (0, 20), gen=rig.io.generation(VIEW), allowance=allowance
    )
    rig.grid.request_tiles(
        request, priority=Priority.VISIBLE, key=("grid-vis", VIEW), task_label="Reading"
    )
    rig.run()
    assert len(rig.of("tilesReady")[1].tiles) == 1
    assert rig.budget.used(HDF5_CACHES) > before
    rig.release()
    rig.grid.end_raise(VIEW, file_id, "/bigchunk_128m")
    rig.run()
    assert rig.budget.used(HDF5_CACHES) == before


# ---------------------------------------------------------------------------------- threads
def test_the_real_io_thread(qapp: Any, budget: MemoryBudget, zoo: Path, qtbot: QtBot) -> None:
    """The same service on a real I/O thread: results arrive through IoService's queued
    bridge on this (UI) thread."""
    del qapp
    io = IoService(lambda: IoContext(budget), mode="thread", check_payloads=True)
    worker = FakeWorker(MemoryBudget(256 * MiB), mode="deferred")
    tasks = TaskRegistry()
    browse = BrowseService(
        io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, FakeStatProbe())
    )
    grid = GridService(io, cast(WorkerPort, worker), browse, tasks, budget)
    try:
        with qtbot.waitSignal(browse.fileOpened, timeout=30_000) as opened_file:
            file_id = browse.open_file(str(zoo))
        assert opened_file.args is not None
        with qtbot.waitSignal(grid.opened, timeout=30_000) as opened_signal:
            grid.open(VIEW, file_id, "/dtypes/compound_refs")
        assert opened_signal.args is not None
        opened = opened_signal.args[0]
        with qtbot.waitSignal(grid.tilesReady, timeout=30_000) as tiles_signal:
            grid.request_tiles(
                tile_request(opened, (0, 4), (0, 4)),
                priority=Priority.VISIBLE,
                key=("grid-vis", VIEW),
            )
        assert tiles_signal.args is not None
        tiles: GridTiles = tiles_signal.args[0]
        refs = tiles.tiles[0].refs[0]
        with qtbot.waitSignal(grid.pathsReady, timeout=30_000):
            grid.locate(file_id, {c.addr for c in refs if c.kind == "object"})
        with qtbot.waitSignal(grid.copyReady, timeout=30_000) as copied:
            grid.copy(
                copy_request(opened, (CellRange(0, 2, 0, 1),), paths=grid.paths_snapshot(file_id)),
                label="Copying 2 cells",
            )
        assert copied.args is not None
        text: CopyText = copied.args[0]
        assert text.text == "/dtypes/int32\n/groups/empty"
        text.release()
        tiles.release()
    finally:
        grid.shutdown()
        assert browse.shutdown(timeout=10.0)
        worker.close()
        grid.deleteLater()
        browse.deleteLater()
        tasks.deleteLater()
    assert budget.used() == 0

"""``GridController`` (M3 contract 4.4.4, 3.3; section 8.2's W2-D row), driven like the view
drives it (axes, ``viewport_changed``, the selection) on ci fixtures and synthetic datasets.

Every test that reads a ci fixture runs twice: on ``FakeGrid`` and on the real ``GridService``
in thread mode (``IoService`` thread, ``BrowseService``, ``FakeWorker`` in deferred mode). Tests
that need failure injection, paused delivery or 10^10 × 10^6 synthetic data use ``FakeGrid``
only. A recording proxy (:class:`Port`) logs every ``GridPort`` call the controller makes.

Covered: missing-tile computation and one visible request per change of the missing set; failed
keys not requested again until Retry; prefetch only in the scroll direction and never after a
jump; heavy datasets waiting ``QUIET_MS`` unless their read box was delivered; generation bumps
only for dataset, slice, dimensions, refresh and raise; epochs after a refresh; tile-store caps
and protected tiles; the text cache charge and floor; ``GridOpened.nbytes`` reserved while open;
number formats without I/O; the ``/netcdf/temperature`` slider and dimension swap; the two-cell
multi-range copy; references resolved, located and repainted, the no-path text and no re-send;
conventions and their failure; the degraded worker; popovers; raise and stop; empty, scalar and
failing datasets; keyboard column commands, go-to, select-all, state snapshots.
"""

from __future__ import annotations

import csv
import gc
import io
import os
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtGui import QGuiApplication
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.browse import FakeBrowse
from tests.fakes.grid import FakeGrid
from tests.fakes.worker import FakeWorker
from tests.guard import allow_direct_reads
from tests.timing import ui_limit
from tinyh5.core.adapters import table_target
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import FileChangedError
from tinyh5.core.util import GiB, MiB
from tinyh5.services import cells
from tinyh5.services.browse import BrowseService
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import TIME_KINDS, UNREAD_CONVENTION_NOTE
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.export_types import ExportSpec, part_path
from tinyh5.services.goto import GotoTarget
from tinyh5.services.grid_types import (
    CellValue,
    CopyText,
    GridOpened,
    GridTile,
    GridTiles,
    RowLabels,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    MIN_COLUMN_PX,
    QUIET_MS,
    CellMetrics,
    CellRange,
    GridSelection,
    TileKey,
)
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_types import MAX_SERIES, ColumnRef
from tinyh5.services.ports import GridPort, WorkerPort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_types import STATS_MAX_COLUMNS
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import TaskInfo
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui.grid.controller import (
    COPY_MAX_CELLS,
    CopyDecision,
    GridController,
    GridViewState,
    PaintTrace,
    PlotSelection,
    StatsSelection,
)
from tinyh5.ui.grid.tilestore import TILE_STORE_MAX_TILES
from tinyh5.ui.widgets.tasks import DISCARD_RESULT, cancel_text

pytestmark = pytest.mark.gui

#: Menlo 11.5 pt: 7.22 px per character, 24 px rows (contract 4.4.2).
METRICS = CellMetrics(7.22, 24, 40)
VIEW: ViewKey = ("grid", 0)
WAIT_MS = 30_000
KINDS = ["fake", "service"]
#: Ops of the GridPort that start or change I/O (``path_of`` and friends only read caches).
IO_OPS = frozenset(
    {
        "bump",
        "open",
        "request_tiles",
        "request_conventions",
        "locate",
        "read_cell",
        "copy",
        "clear_caches",
        "end_raise",
    }
)
SYN = 90  # file id of FakeGrid's synthetic datasets


# =================================================================================== harness
class Port:
    """Records every GridPort call of the controller, then forwards it (signals and caches
    pass through)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.log: list[tuple[str, dict[str, Any], float]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _rec(self, op: str, **args: Any) -> None:
        self.log.append((op, args, time.monotonic()))

    def calls(self, op: str) -> list[dict[str, Any]]:
        return [args for name, args, _ in self.log if name == op]

    def io_calls(self) -> int:
        return sum(1 for name, _, _ in self.log if name in IO_OPS)

    def tile_requests(self) -> list[TileRequest]:
        return [args["request"] for args in self.calls("request_tiles")]

    def bump(self, view: ViewKey) -> int:
        self._rec("bump", view=view)
        gen = int(self.inner.bump(view))
        self.log[-1][1]["gen"] = gen
        return gen

    def open(self, view: ViewKey, file_id: int, path: str) -> int:
        self._rec("open", view=view, file_id=file_id, path=path)
        gen = int(self.inner.open(view, file_id, path))
        self.log[-1][1]["gen"] = gen
        return gen

    def request_tiles(
        self, request: TileRequest, *, priority: Priority, key: Any, task_label: str | None = None
    ) -> None:
        self._rec("request_tiles", request=request, priority=priority, key=key, label=task_label)
        self.inner.request_tiles(request, priority=priority, key=key, task_label=task_label)

    def cancel_tiles(self, view: ViewKey) -> None:
        self._rec("cancel_tiles", view=view)
        self.inner.cancel_tiles(view)

    def request_conventions(self, view: ViewKey, gen: int, file_id: int, pending: Any) -> None:
        self._rec("request_conventions", view=view, gen=gen, file_id=file_id, pending=pending)
        self.inner.request_conventions(view, gen, file_id, pending)

    def locate(self, file_id: int, addrs: Any) -> None:
        addrs = tuple(addrs)
        self._rec("locate", file_id=file_id, addrs=addrs)
        self.inner.locate(file_id, addrs)

    def read_cell(self, request: Any) -> None:
        self._rec("read_cell", request=request)
        self.inner.read_cell(request)

    def cancel_cell(self, view: ViewKey) -> None:
        self._rec("cancel_cell", view=view)
        self.inner.cancel_cell(view)

    def copy(self, request: Any, *, label: str) -> None:
        self._rec("copy", request=request, label=label)
        self.inner.copy(request, label=label)

    def cancel_copy(self, view: ViewKey) -> None:
        self._rec("cancel_copy", view=view)
        self.inner.cancel_copy(view)

    def end_raise(self, view: ViewKey, file_id: int, path: str) -> None:
        self._rec("end_raise", view=view, file_id=file_id, path=path)
        self.inner.end_raise(view, file_id, path)

    def clear_caches(self, file_id: int) -> None:
        self._rec("clear_caches", file_id=file_id)
        self.inner.clear_caches(file_id)


@dataclass
class Rig:
    qtbot: QtBot
    kind: str
    port: Port
    controller: GridController
    budget: MemoryBudget  #: the controller's
    grid_budget: MemoryBudget  #: the port's (tiles' read_scratch leases, the I/O context)
    browse: Any
    fake: FakeGrid | None = None
    worker: FakeWorker | None = None
    service: Any = None
    owned: tuple[Any, ...] = ()
    ids: dict[str, int] = field(default_factory=dict)

    def file(self, path: Path | str) -> int:
        key = str(path)
        if key in self.ids:
            return self.ids[key]
        if self.fake is not None:
            file_id = len(self.ids) + 1
            self.fake.add_file(file_id, path)
        else:
            file_id = self.browse.open_file(key)
            self.qtbot.waitUntil(
                lambda: self.browse.file_info(file_id) is not None, timeout=WAIT_MS
            )
        self.ids[key] = file_id
        return file_id

    def show(
        self,
        file_id: int,
        path: str,
        *,
        width: int = 1200,
        height: int = 800,
        state: GridViewState | None = None,
        settle: bool = True,
    ) -> GridController:
        c = self.controller
        c.set_viewport(width, height)
        c.open(file_id, path, state)
        self.wait_open()
        if settle:
            self.settle()
        return c

    def wait_open(self) -> None:
        self.qtbot.waitUntil(lambda: self.controller.phase != "opening", timeout=WAIT_MS)

    def settle(self) -> None:
        c = self.controller
        self.qtbot.waitUntil(lambda: c.filled and not c.in_flight, timeout=WAIT_MS)

    def texts(self, logical: int, r0: int, r1: int) -> list[str | None]:
        return self.controller.column_cells(0, logical, r0, r1).texts

    def styles(self, logical: int, r0: int, r1: int) -> list[int]:
        return list(self.controller.column_cells(0, logical, r0, r1).styles)

    def scroll_rows(self, rows: int, *, jump: bool = False) -> None:
        c = self.controller
        c.rows.set_offset(c.rows.offset + rows * c.rows.item_px)
        c.viewport_changed(jump=jump)

    def teardown(self) -> None:
        c = self.controller
        c.close()
        assert self.budget.used(DECODED_STRINGS) == 0, "the controller kept decoded_strings"
        if self.fake is not None:
            self.fake.close()
            assert self.grid_budget.used(READ_SCRATCH) == 0, "a tile lease was not released"
            self.browse.close()
        else:
            self.service.shutdown()
            assert self.browse.shutdown(2.0) is True
            for obj in self.owned:
                close = getattr(obj, "close", None)
                if close is not None and not isinstance(obj, (TaskRegistry, IoService)):
                    close()
            assert self.grid_budget.used(HDF5_CACHES) == 0
        for obj in (c, self.fake, self.service, self.browse, self.worker, *self.owned):
            if isinstance(obj, shiboken6.Shiboken.Object) and shiboken6.isValid(obj):
                shiboken6.delete(obj)


@pytest.fixture
def make_rig(qtbot: QtBot) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(
        kind: str = "fake",
        *,
        grid_budget_mib: int = 512,
        ui_budget_mib: int = 512,
        delay_ms: int | None = 0,
    ) -> Rig:
        ui_budget = MemoryBudget(ui_budget_mib * MiB)
        grid_budget = MemoryBudget(grid_budget_mib * MiB)
        if kind == "fake":
            fake = FakeGrid(grid_budget, delay_ms=delay_ms)
            port = Port(fake)
            fake_browse = FakeBrowse()
            controller = GridController(
                cast(GridPort, port), fake_browse, ui_budget, metrics=METRICS
            )
            rig = Rig(qtbot, kind, port, controller, ui_budget, grid_budget, fake_browse, fake=fake)
        else:
            module = pytest.importorskip("tinyh5.services.grid_service")
            probe = StatProbe(timeout_s=2.0)
            io = IoService(
                lambda: IoContext(grid_budget, stat_probe=probe), mode="thread", check_payloads=True
            )
            worker = FakeWorker(MemoryBudget(256 * MiB), mode="deferred")
            tasks = TaskRegistry()
            browse = BrowseService(io, cast(WorkerPort, worker), tasks, grid_budget, probe)
            service = module.GridService(io, cast(WorkerPort, worker), browse, tasks, grid_budget)
            port = Port(service)
            controller = GridController(cast(GridPort, port), browse, ui_budget, metrics=METRICS)
            rig = Rig(
                qtbot,
                kind,
                port,
                controller,
                ui_budget,
                grid_budget,
                browse,
                worker=worker,
                service=service,
                owned=(probe, tasks, io),
            )
        made.append(rig)
        return rig

    try:
        yield make
    finally:
        for rig in made:
            rig.teardown()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def huge(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def bad(fixtures: FixtureStore) -> Path:
    return fixtures.path("bad", "bad_filter.h5")


class Signals:
    """Every signal of a controller, in order: ``(name, value, time)``."""

    NAMES = (
        "opened",
        "phaseChanged",
        "rectsDirty",
        "headersDirty",
        "warningsChanged",
        "tileErrorsChanged",
        "fatalError",
        "sliceShown",
        "selectionChanged",
        "currentChanged",
        "valueReady",
        "valueFailed",
        "copyFinished",
        "raiseChanged",
    )

    def __init__(self, controller: GridController) -> None:
        self.events: list[tuple[str, Any, float]] = []
        for name in self.NAMES:
            getattr(controller, name).connect(self._slot(name))

    def _slot(self, name: str) -> Callable[..., None]:
        def record(*args: Any) -> None:
            self.events.append((name, args[0] if args else None, time.monotonic()))

        return record

    def of(self, name: str) -> list[Any]:
        return [value for n, value, _ in self.events if n == name]

    def clear(self) -> None:
        self.events.clear()


def plain_texts(path: Path, dataset: str, r0: int, r1: int, column: int) -> list[str | None]:
    """The auto float texts of rows ``[r0, r1)`` of one column, read with plain h5py."""
    with allow_direct_reads(), h5py.File(path, "r") as f:
        values = f[dataset][r0:r1, column]
    return [repr(float(v)) for v in values]


def phase_of(controller: GridController) -> str:
    """The phase, read afresh (mypy narrows a property across calls)."""
    return str(controller.phase)


def wheel_steps(rig: Rig, count: int, rows: int = 3) -> None:
    for _ in range(count):
        rig.scroll_rows(rows)


# =================================================================================== requests
@pytest.mark.parametrize("kind", KINDS)
def test_one_visible_request_per_change_of_the_missing_set(
    make_rig: Callable[..., Rig], huge: Path, kind: str
) -> None:
    rig = make_rig(kind)
    c = rig.show(rig.file(huge), "/sparse")
    requests = rig.port.tile_requests()
    assert len(requests) == 1
    first = rig.port.calls("request_tiles")[0]
    assert first["priority"] is Priority.VISIBLE
    assert first["key"] == ("grid-vis", VIEW)
    assert first["label"] is None  # 8 MiB chunks: not heavy
    assert requests[0].keys == (TileKey(0, (0, 1), (0, 0), 0, 0),)
    assert c.rows.visible_range() == (0, 34)
    # Small scrolls inside the stored tile need nothing.
    wheel_steps(rig, 10)
    assert len(rig.port.tile_requests()) == 1
    # A jump to rows 1,000-1,034 needs tile rows 3 and 4: one request with both.
    c.rows.scroll_to_item(1_000)
    c.viewport_changed(jump=True)
    requests = rig.port.tile_requests()
    assert len(requests) == 2
    assert {(k.tr, k.tc) for k in requests[1].keys} == {(3, 0), (4, 0)}
    # The same viewport again (in flight, then stored) asks for nothing more.
    c.viewport_changed(jump=False)
    assert len(rig.port.tile_requests()) == 2
    rig.settle()
    c.viewport_changed(jump=True)
    assert len(rig.port.tile_requests()) == 2
    assert rig.texts(0, 1_000, 1_002) == plain_texts(huge, "/sparse", 1_000, 1_002, 0)


def test_a_new_visible_request_keeps_the_tiles_still_needed(
    make_rig: Callable[..., Rig], huge: Path
) -> None:
    rig = make_rig("fake")
    assert rig.fake is not None
    c = rig.show(rig.file(huge), "/sparse")
    rig.fake.paused = True
    c.rows.scroll_to_item(5_000)  # tile row 19 (4,864-5,120)
    c.viewport_changed(jump=True)
    third = rig.port.tile_requests()[-1]
    assert [(k.tr, k.tc) for k in third.keys] == [(19, 0)]
    assert c.in_flight == frozenset(third.keys)
    c.viewport_changed(jump=False)  # unchanged and in flight: no request
    assert rig.port.tile_requests()[-1] is third
    # 100 rows further the viewport also needs tile row 20; the new request (which coalesces
    # the old one) asks for row 19 too, because the old one stops at its next tile.
    rig.scroll_rows(100)
    fourth = rig.port.tile_requests()[-1]
    assert fourth is not third
    assert {(k.tr, k.tc) for k in fourth.keys} == {(19, 0), (20, 0)}
    rig.fake.resume()
    rig.settle()
    assert rig.texts(0, 5_100, 5_101) == plain_texts(huge, "/sparse", 5_100, 5_101, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_failed_keys_are_not_requested_again_until_retry(
    make_rig: Callable[..., Rig], bad: Path, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(bad), "/gz", height=200)
    rig.qtbot.waitUntil(lambda: c.phase == "error", timeout=WAIT_MS)
    assert [e.kind for e in signals.of("fatalError")] == ["FilterUnavailableError"]
    assert len(rig.port.tile_requests()) == 1
    for i in range(20):
        c.rows.set_offset(i * 24 * 37)
        c.viewport_changed(jump=i % 2 == 0)
    assert len(rig.port.tile_requests()) == 1
    c.retry()
    assert c.phase == "ready"
    rig.qtbot.waitUntil(lambda: c.phase == "error", timeout=WAIT_MS)
    assert len(rig.port.tile_requests()) == 2
    assert len(signals.of("fatalError")) == 2


def test_a_failing_tile_paints_errors_and_waits_for_retry(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake", delay_ms=None)
    fake = rig.fake
    assert fake is not None
    fake.add_synthetic(SYN, "/m", "int32", (10**10, 10**6), chunks=(1024, 1024))
    error = plain_error("CorruptFileError", "Part of this file is damaged.")
    fake.fail("tile", error, times=1_000, match=lambda k: k.source == 0 and k.tr == 1)
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/m")

    def asked_for_row_1() -> int:
        return sum(1 for r in rig.port.tile_requests() for k in r.keys if k.tr == 1)

    for _ in range(20):  # down over tile row 1 and back up, 120 rows per step
        for step in (120, 120, 120, -120, -120, -120):
            rig.scroll_rows(step)
    assert asked_for_row_1() == 1
    assert c.phase == "ready"  # the first viewport was readable: a partial failure
    c.rows.scroll_to_item(250)
    c.viewport_changed(jump=True)
    assert rig.texts(0, 255, 259) == ["255000000", "⚠", "⚠", "⚠"]
    assert rig.styles(0, 256, 258) == [cells.ERROR, cells.ERROR]
    assert c.cell_flags(256, 0) == cells.ERROR
    tip = c.tooltip(256, 3)
    assert tip is not None
    assert "row 256 · c3" in tip
    assert "Part of this file is damaged." in tip
    assert c.tile_errors
    assert c.tile_errors[0].key.tr == 1
    assert signals.of("tileErrorsChanged")[-1] == c.tile_errors
    assert signals.of("fatalError") == []
    c.retry()
    assert asked_for_row_1() == 2
    # the retry asked only for tile row 1, which failed again; tile row 0 of this viewport is
    # stored, so the dataset stays readable: still a partial failure, not the error state
    assert c.phase == "ready"
    assert signals.of("fatalError") == []
    assert rig.texts(0, 255, 259) == ["255000000", "⚠", "⚠", "⚠"]
    assert c.tile_errors
    assert c.tile_errors[0].key.tr == 1


def test_the_first_request_failing_entirely_is_a_dataset_error(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig("fake", delay_ms=None)
    fake = rig.fake
    assert fake is not None
    fake.add_synthetic(SYN, "/m", "int32", (10**10, 10**6), chunks=(1024, 1024))
    error = plain_error("ChunkTooLargeError", "Chunk too large for memory budget (2.0 GB chunk)")
    fake.fail("tile", error, times=1)
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/m")
    assert c.phase == "error"
    assert signals.of("fatalError") == [error]
    rig.qtbot.waitUntil(lambda: bool(signals.of("sliceShown")), timeout=WAIT_MS)


# =================================================================================== prefetch
def test_prefetch_follows_the_scroll_direction_and_skips_jumps(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int32", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m")
    assert c.layout.width(0) == 96  # int32: 11 characters
    assert c.geometry is not None
    assert (c.geometry.tile_rows, c.geometry.tile_cols) == (256, 64)

    def prefetches() -> list[TileRequest]:
        return [
            args["request"]
            for args in rig.port.calls("request_tiles")
            if args["priority"] is Priority.PREFETCH
        ]

    # Down: the next tile row once the far edge is within max(40, 34) rows of row 256.
    while not prefetches():
        rig.scroll_rows(3)
        assert c.rows.first_item < 256
    _r0, r1 = c.rows.visible_range()
    assert 256 - 40 <= r1 < 256 - 40 + 3
    pre = rig.port.calls("request_tiles")[-1]
    assert pre["key"] == ("grid-pre", VIEW)
    assert pre["priority"] is Priority.PREFETCH
    assert [(k.tr, k.tc) for k in pre["request"].keys] == [(1, 0)]
    # Up, far from there: the previous tile row only.
    c.rows.scroll_to_item(99_900)  # tile row 390 starts at 99,840
    c.viewport_changed(jump=True)
    n = len(prefetches())
    assert n == 1  # a jump makes no prefetch
    while len(prefetches()) == n:
        rig.scroll_rows(-3)
    assert c.rows.first_item <= 99_840 + 40
    assert [(k.tr, k.tc) for k in prefetches()[-1].keys] == [(389, 0)]
    # Right: the next column tile once the far edge is within one viewport width (13 columns).
    c.rows.scroll_to_item(0)
    c.cols.set_offset(0)
    c.viewport_changed(jump=True)
    n = len(prefetches())
    while len(prefetches()) == n:
        c.cols.set_offset(c.cols.offset + 3 * 96)
        c.viewport_changed(jump=False)
        assert c.cols.offset < 64 * 96
    first_col = c.cols.offset // 96
    assert first_col + 13 >= 64 - 13
    assert [(k.tr, k.tc) for k in prefetches()[-1].keys] == [(0, 1)]
    # No prefetch after jumps, flagged or not: a thumb jump of 300 columns, then 5,000 rows.
    n = len(prefetches())
    c.cols.set_offset(300 * 96 + 60 * 96)
    c.viewport_changed(jump=True)
    c.rows.set_offset(c.rows.offset + 5_000 * 24 - 200)
    c.viewport_changed(jump=False)
    assert len(prefetches()) == n


def test_prefetch_through_the_real_service_fills_the_next_tile_row(
    make_rig: Callable[..., Rig], huge: Path
) -> None:
    """The prefetch request of the real ``GridService`` (thread mode) delivers the next tile
    row before the viewport reaches it; scrolling into it then asks for nothing visible."""
    rig = make_rig("service")
    c = rig.show(rig.file(huge), "/grid_1e10x1e6")
    assert c.geometry is not None
    assert not c.geometry.heavy
    tile_rows = c.geometry.tile_rows
    assert tile_rows == 256

    def requests(priority: Priority) -> list[TileRequest]:
        return [a["request"] for a in rig.port.calls("request_tiles") if a["priority"] is priority]

    assert len(requests(Priority.VISIBLE)) == 1
    while not requests(Priority.PREFETCH):
        rig.scroll_rows(3)
        assert c.rows.first_item < tile_rows
    pre = requests(Priority.PREFETCH)[-1]
    assert [(k.tr, k.tc) for k in pre.keys] == [(1, 0)]
    rig.qtbot.waitUntil(lambda: all(k in c.store for k in pre.keys), timeout=WAIT_MS)
    visible = len(requests(Priority.VISIBLE))
    while c.rows.first_item < tile_rows + 10:
        rig.scroll_rows(3)
    assert len(requests(Priority.VISIBLE)) == visible  # the prefetched tile was stored
    row = c.rows.first_item
    assert rig.texts(0, row, row + 2) == [str(row * 10**6), str((row + 1) * 10**6)]
    assert rig.texts(5, row, row + 1) == [str(row * 10**6 + 5)]


# =================================================================================== heavy
@pytest.mark.parametrize("kind", KINDS)
def test_heavy_datasets_wait_for_a_quiet_viewport_unless_the_box_was_delivered(
    make_rig: Callable[..., Rig], huge: Path, kind: str
) -> None:
    rig = make_rig(kind, grid_budget_mib=512)
    c = rig.controller
    opened_at: list[float] = []
    c.opened.connect(lambda _o: opened_at.append(time.monotonic()))
    added: list[str] = []  # task labels the real service registers
    for owned in rig.owned:
        if isinstance(owned, TaskRegistry):
            register = owned.add

            def spy(
                label: str, cancel: Any, *, show_after_ms: int = 300, _add: Any = register
            ) -> int:
                added.append(label)
                return int(_add(label, cancel, show_after_ms=show_after_ms))

            owned.add = spy  # type: ignore[method-assign]
    c.set_viewport(1200, 800)
    c.open(rig.file(huge), "/bigchunk_128m")
    rig.wait_open()
    assert c.geometry is not None
    assert c.geometry.heavy
    assert (c.geometry.box_rows, c.geometry.box_cols) == (4_096, 512)
    for _ in range(5):  # the viewport keeps moving: the quiet wait restarts
        c.viewport_changed(jump=False)
    rig.qtbot.waitUntil(lambda: bool(rig.port.tile_requests()), timeout=WAIT_MS)
    (_, args, asked_at) = next(e for e in rig.port.log if e[0] == "request_tiles")
    assert asked_at - opened_at[0] >= (QUIET_MS - 2) / 1e3
    assert args["label"] == (
        "Reading bigchunk_128m: decoding one 128 MB chunk; other panels wait until it finishes"
    )
    if kind == "service":  # the service registers that label; the task popup's button discards
        assert added == [args["label"]]
        assert cancel_text(TaskInfo(1, added[0], 0, True)) == DISCARD_RESULT
    rig.settle()
    assert len(rig.port.tile_requests()) == 1
    # Columns 64-127 are another tile of the same delivered read box: asked for at once.
    c.cols.set_offset(64 * c.layout.width(0))
    c.viewport_changed(jump=True)
    assert len(rig.port.tile_requests()) == 2
    assert [(k.tr, k.tc) for k in rig.port.tile_requests()[1].keys] == [(0, 1)]
    rig.settle()
    # A box never delivered waits again.
    c.rows.scroll_to_item(5_000)
    c.viewport_changed(jump=True)
    assert len(rig.port.tile_requests()) == 2
    rig.qtbot.waitUntil(lambda: len(rig.port.tile_requests()) == 3, timeout=WAIT_MS)
    rig.settle()


# =================================================================================== generations
@pytest.mark.parametrize("kind", KINDS)
def test_generations_change_only_with_the_meaning_of_the_cells(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    c = rig.show(rig.file(zoo), "/netcdf/temperature", width=300, height=120)

    def bumps() -> int:
        return len(rig.port.calls("bump")) + len(rig.port.calls("open"))

    n = bumps()
    for i in range(50):
        c.rows.set_offset((i % 6) * 24)
        c.cols.set_offset((i % 9) * 100)
        c.viewport_changed(jump=i % 7 == 0)
    rig.settle()
    assert bumps() == n
    spec = c.spec
    assert spec is not None
    c.set_slice(spec.with_index(0, 3))  # slider
    assert bumps() == n + 1
    c.set_slice(c.spec.swapped() if c.spec else spec)  # dimensions
    assert bumps() == n + 2
    rig.settle()
    epoch = c.epoch
    assert epoch is not None
    c.refresh()  # closes (bump) and opens again (open bumps)
    assert bumps() == n + 4
    rig.wait_open()
    assert c.epoch == (epoch[0], epoch[1] + 1, epoch[2])
    assert c.spec is not None
    assert c.spec.index[0] == 3


@pytest.mark.parametrize("kind", KINDS)
def test_after_a_refresh_tiles_of_the_old_epoch_are_never_shown(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    fake = rig.fake
    file_id = rig.file(zoo)
    c = rig.show(file_id, "/dtypes/int32")
    assert rig.texts(0, 0, 3) == ["-2147483648", "-1", "0"]
    epoch = c.epoch
    assert epoch == (file_id, 0, "/dtypes/int32")
    if fake is not None:
        fake.paused = True
    c.refresh()
    assert c.phase == "opening"
    assert rig.texts(0, 0, 3) == [None, None, None]
    assert rig.grid_budget.used(READ_SCRATCH) == 0  # the old tiles were released
    if fake is not None:
        fake.resume()
    rig.wait_open()
    rig.settle()
    assert c.epoch == (file_id, 1, "/dtypes/int32")
    assert rig.texts(0, 0, 3) == ["-2147483648", "-1", "0"]
    # A delivery of an older generation is dropped and released.
    lease = rig.grid_budget.reserve(READ_SCRATCH, 4_096, force=True)
    stale = GridTile(
        TileKey(0, (0, None), (0,), 0, 0),
        "plain",
        (0, 5),
        (0, 1),
        np.zeros(5, dtype=np.int32),
        nbytes=4_096,
        lease=lease,
    )
    gen = rig.port.calls("open")[-1]["gen"]
    source = fake if fake is not None else rig.service
    stale_tiles = GridTiles(VIEW, gen - 1, file_id, "/dtypes/int32", (stale,), (), True, 0)
    source.tilesReady.emit(stale_tiles)
    assert lease.released
    assert c.store.peek(stale.key) is not stale
    assert rig.texts(0, 0, 3) == ["-2147483648", "-1", "0"]


# =================================================================================== stores
def test_tile_store_caps_with_the_viewport_protected(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int8", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m", width=2400, height=1400)
    assert c.layout.width(0) == METRICS.width_for(7)  # "999,999" is wider than int8's 4
    for i in range(100):
        c.rows.scroll_to_item(i * 1_000 + 250)  # straddles two tile rows
        c.cols.set_offset((i % 5) * 64 * c.layout.width(0) - 40)
        c.viewport_changed(jump=True)
        assert all(k in c.store for k in c.needed)
        assert len(c.store) <= max(TILE_STORE_MAX_TILES, len(c.needed))
    assert len(c.store) == TILE_STORE_MAX_TILES
    assert rig.grid_budget.used(READ_SCRATCH) == c.store.nbytes
    assert len(rig.fake.tiles_read) > TILE_STORE_MAX_TILES  # older tiles were evicted


def test_text_cache_charges_and_keeps_visible_chunks_at_the_floor(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig("fake", delay_ms=None, ui_budget_mib=64)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "float64", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m")
    opened = c.opened_payload
    assert opened is not None
    assert rig.budget.used(DECODED_STRINGS) == opened.nbytes  # nothing formatted yet
    calls: list[int] = []
    original = cells.format_column

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cells, "format_column", counting)

    def paint() -> None:
        r0, r1 = c.rows.visible_range()
        for visual, logical, _x, _w in c.layout.visible(c.cols.offset, c.cols.view_px):
            c.column_cells(visual, logical, r0, r1)

    paint()
    visible_columns = len(c.layout.visible(c.cols.offset, c.cols.view_px))
    assert len(calls) == visible_columns  # one 128-row chunk per visible column
    assert c.text_cache.nbytes > 0
    assert rig.budget.used(DECODED_STRINGS) == opened.nbytes + c.text_cache.nbytes
    paint()
    assert len(calls) == visible_columns  # cached: a repaint formats nothing
    # The account is full: visible chunks still stay cached (forced up to the floor).
    c.text_cache.clear()
    other = rig.budget.reserve(DECODED_STRINGS, rig.budget.available(DECODED_STRINGS))
    assert rig.budget.available(DECODED_STRINGS) == 0
    calls.clear()
    paint()
    paint()
    assert len(calls) == visible_columns
    assert 0 < c.text_cache.nbytes <= 1536 * 1024
    assert rig.budget.used(DECODED_STRINGS) > rig.budget.limit(DECODED_STRINGS)  # forced
    other.release()
    c.close()
    assert rig.budget.used(DECODED_STRINGS) == 0


@pytest.mark.parametrize("kind", KINDS)
def test_grid_opened_is_reserved_while_the_view_is_open(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/dtypes/compound_wide", settle=False)
    opened = signals.of("opened")[0]
    assert isinstance(opened, GridOpened)
    assert opened.nbytes > 0
    assert c.text_cache.nbytes == 0
    assert rig.budget.used(DECODED_STRINGS) == opened.nbytes
    rig.settle()
    c.close()
    assert rig.budget.used(DECODED_STRINGS) == 0
    assert c.phase == "idle"
    assert signals.of("selectionChanged")[-1] is None


# =================================================================================== formats
@pytest.mark.parametrize("kind", KINDS)
def test_a_number_format_change_reformats_stored_tiles_without_io(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/dtypes/int64")
    assert rig.texts(0, 0, 2) == ["-9223372036854775808", "-1"]
    assert c.layout.width(0) == METRICS.width_for(20)
    before = rig.port.io_calls()
    signals.clear()
    c.set_number_format(NumberFormat(int_mode="grouped"))
    assert rig.port.io_calls() == before
    assert c.layout.width(0) == METRICS.width_for(26)
    assert rig.texts(0, 0, 2) == ["-9,223,372,036,854,775,808", "-1"]
    assert signals.of("rectsDirty")
    assert signals.of("headersDirty")
    # A column the user resized keeps its width through format changes.
    c.resize_column(+2)
    user = METRICS.width_for(26) + 2 * 8
    assert c.layout.width(0) == user
    c.set_number_format(NumberFormat(int_mode="hex"))
    assert c.layout.width(0) == user
    assert rig.texts(0, 0, 1) == ["0x8000000000000000"]
    c.set_number_format(NumberFormat(int_mode="plain"))
    assert c.layout.width(0) == user
    assert rig.port.io_calls() == before


# =================================================================================== slices
@pytest.mark.parametrize("kind", KINDS)
def test_temperature_slider_keeps_the_view_and_a_swap_transposes_it(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/netcdf/temperature", width=300, height=120)
    spec = c.spec
    assert spec is not None
    assert (spec.row_dim, spec.col_dim, spec.sliders) == (1, 2, (0,))
    assert (c.rows.count, c.layout.count) == (10, 20)
    assert c.corner_text() == "lat"
    rig.qtbot.waitUntil(lambda: c.header(0)[0] == "-180.0", timeout=WAIT_MS)
    c.rows.set_offset(2 * 24)
    c.cols.set_offset(3 * c.layout.width(0))
    c.viewport_changed(jump=True)
    c.selection.click(3, 4)
    c.selection.shift_click(4, 6)
    rig.settle()
    offsets = (c.rows.offset, c.cols.offset)
    texts_slice0 = rig.texts(4, 2, 5)
    # A slider change keeps offsets, layout, current cell and selection.
    signals.clear()
    c.set_slice(spec.with_index(0, 5))
    assert (c.rows.offset, c.cols.offset) == offsets
    assert c.selection.current == (4, 6)
    assert c.selection.ranges == [CellRange(3, 5, 4, 7)]
    assert (c.rows.count, c.layout.count) == (10, 20)
    rig.settle()
    rig.qtbot.waitUntil(lambda: bool(signals.of("sliceShown")), timeout=WAIT_MS)
    assert rig.texts(4, 2, 5) != texts_slice0
    readout = c.slider_readout(0)
    assert readout is not None
    assert readout.startswith("time = ")
    # A dimension swap rebuilds axes and layout and transposes the current cell.
    c.set_slice(c.spec.swapped() if c.spec else spec)
    assert c.spec is not None
    assert (c.spec.row_dim, c.spec.col_dim) == (2, 1)
    assert (c.rows.count, c.layout.count) == (20, 10)
    assert c.selection.current == (6, 4)
    assert c.selection.ranges == [CellRange(6, 7, 4, 5)]
    assert c.index_width == METRICS.width_for(2)
    assert c.corner_text() == "lon"
    rig.settle()
    labels = c.row_labels(0, 2)
    assert labels is not None
    assert labels.texts == ["-180.0", "-162.0"]
    assert c.header(0)[0] == "-45.0"


# =================================================================================== copy
@pytest.mark.parametrize("kind", KINDS)
def test_the_two_cell_multi_range_copy(make_rig: Callable[..., Rig], huge: Path, kind: str) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(huge), "/grid_1e10x1e6")
    assert (c.rows.count, c.layout.count) == (10**10, 10**6)
    assert c.index_width == METRICS.width_for(13)
    c.selection.click(0, 0)
    c.selection.ctrl_click(9_999_999_999, 0)
    decision = c.copy(headers=False)
    assert decision == CopyDecision("started", 2, 0, 0, 2)
    request = rig.port.calls("copy")[-1]["request"]
    assert request.ranges == (CellRange(0, 1, 0, 1), CellRange(9_999_999_999, 10**10, 0, 1))
    assert request.column_index == (0,)
    assert rig.port.calls("copy")[-1]["label"] == "Copying 2 cells"
    rig.qtbot.waitUntil(lambda: bool(signals.of("copyFinished")), timeout=WAIT_MS)
    done = signals.of("copyFinished")[0]
    assert isinstance(done, CopyText)
    assert done.text.splitlines() == ["0", "9999999999000000"]
    assert QGuiApplication.clipboard().text().splitlines() == ["0", "9999999999000000"]
    assert done.lease is None or done.lease.released


def test_copy_decisions_beyond_the_limit(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int64", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m")
    rig.fake.paused = True  # no copy runs: only the requests matter here
    c.select_all()
    assert c.selection.count() == 10**16
    assert c.copy(headers=False) == CopyDecision("too_many", 10**16, 0, COPY_MAX_CELLS, 1)
    assert rig.port.calls("copy") == []
    c.copy_first_rows(headers=True)  # one row is wider: its first 100,000 columns
    request = rig.port.calls("copy")[-1]["request"]
    assert request.ranges == (CellRange(0, 1, 0, COPY_MAX_CELLS),)
    assert len(request.columns) == COPY_MAX_CELLS
    assert request.headers
    assert request.row_label == "row"
    assert request.header_texts[:3] == ("0", "1", "2")
    c.selection.click(0, 0)
    c.selection.shift_click(100_000, 0)  # 100,001 cells
    assert c.copy(headers=False) == CopyDecision("too_many", 100_001, COPY_MAX_CELLS, 0, 1)
    c.copy_first_rows(headers=False)
    request = rig.port.calls("copy")[-1]["request"]
    assert request.ranges == (CellRange(0, COPY_MAX_CELLS, 0, 1),)
    c.selection.click(7, 3)
    assert c.copy(headers=False) == CopyDecision("started", 1, 0, 0, 1)
    c.selection.ranges = []
    assert c.copy(headers=False).action == "nothing"


# =================================================================================== references
@pytest.mark.parametrize("kind", KINDS)
def test_references_are_located_and_link_cells_repaint(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    if rig.fake is not None:
        rig.fake.op_delays["locate"] = 60_000  # delivered below, after the tiles
    signals = Signals(rig.controller)
    file_id = rig.file(zoo)
    c = rig.show(file_id, "/dtypes/obj_refs")
    if rig.fake is not None:
        assert rig.texts(0, 0, 1) == ["→ dataset (locating…)"]
        assert rig.styles(0, 0, 1) == [cells.MUTED]
        signals.clear()
        rig.fake.op_delays.pop("locate")
        rig.fake.deliver()
        assert signals.of("rectsDirty") == [((0, 4, 0, 1),)]
    rig.qtbot.waitUntil(lambda: rig.texts(0, 0, 1) == ["→ /dtypes/int32"], timeout=WAIT_MS)
    assert rig.texts(0, 0, 4) == [
        "→ /dtypes/int32",
        "→ /groups/empty",
        "→ /types/compound_t",
        "null",
    ]
    assert rig.styles(0, 0, 4) == [cells.LINK, cells.LINK, cells.LINK, cells.MUTED]
    located = rig.port.calls("locate")
    assert len(located) == 1
    assert len(located[0]["addrs"]) == 3
    assert c.reference(0, 0) == (file_id, "/dtypes/int32", None)
    assert c.reference(3, 0) is None  # null
    tip = c.tooltip(0, 0)
    assert tip is not None
    assert "→ /dtypes/int32 (dataset, address" in tip
    # Region references carry their bounding box.
    c.open(file_id, "/dtypes/region_refs")
    rig.wait_open()
    rig.settle()
    rig.qtbot.waitUntil(lambda: c.reference(0, 0) is not None, timeout=WAIT_MS)
    assert c.reference(0, 0) == (file_id, "/layouts/contiguous", ((2, 5), (3, 4)))


@pytest.mark.parametrize("kind", KINDS)
def test_an_object_no_link_leads_to_is_not_located_again(
    make_rig: Callable[..., Rig], tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "orphan.h5"
    with h5py.File(path, "w") as f:
        hidden = f.create_group("hidden")
        orphan = hidden.create_dataset("x", data=np.arange(3))
        f["visible"] = np.arange(4)
        hidden["self"] = hidden  # a hard link to itself keeps the group (and x) alive
        refs = f.create_dataset("refs", (2,), dtype=h5py.ref_dtype)
        refs[0] = orphan.ref
        refs[1] = f["visible"].ref
        del f["hidden"]
    rig = make_rig(kind)
    file_id = rig.file(path)
    c = rig.show(file_id, "/refs")
    rig.qtbot.waitUntil(lambda: rig.texts(0, 1, 2) == ["→ /visible"], timeout=WAIT_MS)
    rig.qtbot.waitUntil(lambda: "(no path)" in (rig.texts(0, 0, 1)[0] or ""), timeout=WAIT_MS)
    text = rig.texts(0, 0, 1)[0]
    assert text is not None
    assert text.startswith("→ dataset at address ")
    assert rig.styles(0, 0, 1) == [cells.MUTED]
    assert c.reference(0, 0) is None
    tip = c.tooltip(0, 0)
    assert tip is not None
    assert "No link in this file leads to this object" in tip
    sent = [a for call in rig.port.calls("locate") for a in call["addrs"]]
    assert len(sent) == 2
    # Read again (cold tiles, a repaint): the missing address is never sent again.
    c.drop_tiles()
    c.viewport_changed(jump=True)
    rig.settle()
    rig.texts(0, 0, 2)
    assert [a for call in rig.port.calls("locate") for a in call["addrs"]] == sent


@pytest.mark.parametrize("kind", KINDS)
def test_a_stopped_worker_gives_the_degraded_reference_text(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    file_id = rig.file(zoo)
    if rig.fake is not None:
        rig.fake.set_worker_available(False)
    else:
        assert rig.worker is not None
        rig.worker.state = "unavailable"
    c = rig.show(file_id, "/dtypes/obj_refs")
    texts = rig.texts(0, 0, 4)
    kinds = ("dataset", "group", "datatype")  # /dtypes/int32, /groups/empty, /types/compound_t
    assert all(
        (t or "").startswith(f"→ {kind} at address ") for t, kind in zip(texts, kinds, strict=False)
    )
    assert not any("no path" in (t or "") or "locating" in (t or "") for t in texts)
    assert texts[3] == "null"
    assert rig.styles(0, 0, 3) == [cells.MUTED] * 3
    assert rig.port.calls("locate") == []
    assert c.reference(0, 0) is None


# =================================================================================== conventions
@pytest.mark.parametrize("kind", KINDS)
def test_conventions_turn_numbers_into_times(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    if rig.fake is not None:
        rig.fake.op_delays["conventions"] = 60_000  # delivered below, after the tiles
    c = rig.show(rig.file(zoo), "/dtypes/time_cf", settle=False)
    assert c.columns[0].pending or c.columns[0].kind == "cf_time"
    width = c.layout.width(0)
    assert width == METRICS.width_for(29)  # the pending width, reserved at open (5.2)
    if rig.fake is not None:
        rig.settle()
        assert c.columns[0].pending
        assert rig.texts(0, 0, 2) == [None, None]  # placeholders until the reply
        assert c.store.keys()
        rig.fake.deliver()
    rig.qtbot.waitUntil(lambda: c.columns[0].kind == "cf_time", timeout=WAIT_MS)
    rig.settle()
    assert rig.texts(0, 0, 2) == ["1970-01-01 00:00:00", "2000-02-29 00:00:00"]
    assert c.header(0)[1] == "datetime (UTC)"
    assert c.layout.width(0) == width  # widths stay (they were reserved)


@pytest.mark.parametrize("kind", ["fake", "service", "service-crash"])
def test_a_failed_conventions_reply_renders_numbers(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind.removesuffix("-crash"))
    if rig.fake is not None:
        rig.fake.fail("conventions")
    else:
        assert rig.worker is not None
        if kind == "service-crash":
            rig.worker.crash_on(WOp.CONVENTIONS)
        else:
            rig.worker.fail(WOp.CONVENTIONS, FileChangedError("/dtypes/time_cf"))
    c = rig.show(rig.file(zoo), "/dtypes/time_cf")
    rig.qtbot.waitUntil(lambda: not c.columns[0].pending, timeout=WAIT_MS)
    assert c.columns[0].kind == "int"
    assert rig.texts(0, 0, 4) == ["0", "951782400", "1700000000", "-86400"]
    assert UNREAD_CONVENTION_NOTE in c.header_tooltip(0)


@pytest.mark.parametrize("kind", KINDS)
def test_conventions_with_the_worker_unavailable_render_numbers(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    file_id = rig.file(zoo)
    if rig.fake is not None:
        rig.fake.set_worker_available(False)
    else:
        assert rig.worker is not None
        rig.worker.state = "unavailable"
    c = rig.show(file_id, "/dtypes/time_cf")
    rig.qtbot.waitUntil(lambda: not c.columns[0].pending, timeout=WAIT_MS)
    assert rig.texts(0, 0, 1) == ["0"]
    assert UNREAD_CONVENTION_NOTE in c.header_tooltip(0)


@pytest.mark.parametrize("kind", KINDS)
def test_times_as_numbers(make_rig: Callable[..., Rig], zoo: Path, kind: str) -> None:
    rig = make_rig(kind)
    c = rig.show(rig.file(zoo), "/dtypes/time_cf")
    rig.qtbot.waitUntil(lambda: c.columns[0].kind == "cf_time", timeout=WAIT_MS)
    assert c.is_time_column(0)
    before = rig.port.io_calls()
    c.set_times_as_numbers(0, True)
    assert c.times_as_numbers == frozenset({0})
    assert rig.texts(0, 0, 2) == ["0", "951782400"]
    assert c.header(0)[1] == "int64"
    assert c.is_time_column(0)
    c.set_times_as_numbers(0, False)
    assert rig.texts(0, 0, 1) == ["1970-01-01 00:00:00"]
    assert rig.port.io_calls() == before
    c.open(rig.file(zoo), "/dtypes/int32")
    rig.wait_open()
    c.set_times_as_numbers(0, True)  # not a time column: nothing happens
    assert c.times_as_numbers == frozenset()
    assert not c.is_time_column(0)


# =================================================================================== popovers
@pytest.mark.parametrize("kind", KINDS)
def test_popovers_read_cut_values_and_show_tooltips_of_others(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    file_id = rig.file(zoo)
    c = rig.show(file_id, "/dtypes/long_text")
    flags = c.cell_flags(0, 0)
    assert flags is not None
    assert flags & cells.F_TRUNC
    c.show_value(0, 0)
    read = rig.port.calls("read_cell")[-1]["request"]
    assert read.index == (0,)
    assert read.stored_bytes == 1_048_576  # the full size of the clipped string
    assert read.title == "long_text[0]"
    rig.qtbot.waitUntil(lambda: bool(signals.of("valueReady")), timeout=WAIT_MS)
    value = signals.of("valueReady")[0]
    assert isinstance(value, CellValue)
    assert value.clipped
    assert value.text.startswith("long text ✓ 日本語")
    value.release()
    # An enum cell is not cut: its tooltip text, with no I/O.
    c.open(file_id, "/dtypes/enum_i1")
    rig.wait_open()
    rig.settle()
    before = rig.port.io_calls()
    signals.clear()
    c.show_value(0, 0)
    assert rig.port.io_calls() == before
    value = signals.of("valueReady")[0]
    assert isinstance(value, CellValue)
    assert "RED = 0" in value.text
    assert rig.budget.used(DECODED_STRINGS) >= value.nbytes > 0
    value.release()


def test_a_slice_change_cancels_the_popover_read(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake")
    fake = rig.fake
    assert fake is not None

    def long_strings(selection: tuple[Any, ...]) -> np.ndarray[Any, Any]:
        shape = tuple(s.stop - s.start for s in selection if isinstance(s, slice))
        return np.full(shape, b"x" * 300, dtype="S300")

    fake.add_synthetic(SYN, "/s", "S300", (3, 4, 10), values=long_strings)
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/s")
    spec = c.spec
    assert spec is not None
    assert spec.sliders == (0,)
    fake.paused = True
    c.show_value(1, 2)
    assert rig.port.calls("read_cell")
    c.set_slice(spec.with_index(0, 2))
    failed = signals.of("valueFailed")
    assert len(failed) == 1
    assert isinstance(failed[0], ErrorInfo)
    assert failed[0].kind == "Cancelled"
    fake.resume()
    assert signals.of("valueReady") == []


# =================================================================================== raise
def test_raise_budget_and_stop_raise(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake", delay_ms=None)
    fake = rig.fake
    assert fake is not None
    fake.add_synthetic(SYN, "/m", "int32", (10**10, 10**6), chunks=(1024, 1024))
    fake.fail("tile", plain_error("ChunkTooLargeError", "Chunk too large"), times=1)
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/m")
    assert phase_of(c) == "error"
    bumps = len(rig.port.calls("bump"))
    c.raise_budget(3 * GiB)
    assert phase_of(c) == "ready"
    assert c.raised == 3 * GiB
    assert signals.of("raiseChanged") == [3 * GiB]
    assert len(rig.port.calls("bump")) == bumps + 1
    last = rig.port.calls("request_tiles")[-1]
    assert last["request"].allow_temporary_budget == 3 * GiB
    assert last["label"] == (
        "Reading m: decoding one 4.0 MB chunk; other panels wait until it finishes"
    )
    assert rig.texts(0, 0, 1) == ["0"]
    rig.scroll_rows(1_000, jump=True)  # every request of the view carries the raise
    assert rig.port.calls("request_tiles")[-1]["request"].allow_temporary_budget == 3 * GiB
    c.stop_raise()
    assert rig.port.calls("end_raise") == [{"view": VIEW, "file_id": SYN, "path": "/m"}]
    assert c.raised == 0
    assert signals.of("raiseChanged") == [3 * GiB, 0]
    rig.scroll_rows(1_000, jump=True)
    assert rig.port.calls("request_tiles")[-1]["request"].allow_temporary_budget == 0
    assert rig.port.calls("request_tiles")[-1]["label"] is None


# =================================================================================== states
@pytest.mark.parametrize(
    ("path", "rows", "columns"),
    [
        ("/shapes/null_f4", 0, 0),
        ("/shapes/zero_1d", 0, 1),
        ("/shapes/zero_2d", 0, 5),
        ("/shapes/zero_cols", 5, 0),
        ("/shapes/zero_3d", 2, 0),  # (2, 0, 3) is RGB-like: rows axis 0, columns axis 1
        ("/shapes/zero_compound", 0, 3),
    ],
)
@pytest.mark.parametrize("kind", KINDS)
def test_empty_datasets_open_without_reads(  # noqa: PLR0917  (pytest parameters)
    make_rig: Callable[..., Rig], zoo: Path, path: str, rows: int, columns: int, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), path)
    assert c.phase == "empty"
    assert rig.port.tile_requests() == []
    assert (c.rows.count, c.layout.count) == (rows, columns)
    assert c.spec is None or c.spec.sliders == ()
    if columns:
        assert c.header(0)[1]  # headers are known
    assert c.grid_selection() is None
    assert c.copy(headers=False).action == "nothing"
    rig.qtbot.waitUntil(lambda: bool(signals.of("sliceShown")), timeout=WAIT_MS)


@pytest.mark.parametrize("kind", KINDS)
def test_scalars_deliver_their_tile_and_copy_synchronously(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    file_id = rig.file(zoo)
    c = rig.show(file_id, "/shapes/scalar_f8")
    rig.qtbot.waitUntil(lambda: c.scalar_tile() is not None, timeout=WAIT_MS)
    assert c.phase == "ready"
    assert c.copy(headers=False) == CopyDecision("copied", 1, 0, 0, 1)
    assert QGuiApplication.clipboard().text() == rig.texts(0, 0, 1)[0]
    c.open(file_id, "/shapes/scalar_compound")
    rig.wait_open()
    rig.qtbot.waitUntil(lambda: c.scalar_tile() is not None, timeout=WAIT_MS)
    decision = c.copy(headers=False)
    assert decision.action == "copied"
    lines = QGuiApplication.clipboard().text().split("\n")
    assert len(lines) == len(c.columns) > 1
    assert all("\t" in line for line in lines)
    assert c.grid_selection() is None


@pytest.mark.parametrize("kind", KINDS)
def test_a_group_cannot_open(make_rig: Callable[..., Rig], zoo: Path, kind: str) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/groups", settle=False)
    assert c.phase == "error"
    assert [e.kind for e in signals.of("fatalError")] == ["ObjectNotFoundError"]
    assert c.info is None
    c.retry()  # opens again
    rig.wait_open()
    assert c.phase == "error"
    assert len(signals.of("fatalError")) == 2


def test_a_changed_file_drops_the_stored_cells(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig("fake")
    assert rig.fake is not None
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/dtypes/float64", height=96)
    assert rig.texts(0, 0, 1) == ["0.0"]
    rig.fake.fail("tiles", plain_error("FileChangedError", "The file changed on disk."))
    c.drop_tiles()
    c.viewport_changed(jump=True)
    rig.qtbot.waitUntil(lambda: c.phase == "error", timeout=WAIT_MS)
    assert [e.kind for e in signals.of("fatalError")] == ["FileChangedError"]
    assert len(c.store) == 0
    assert rig.texts(0, 0, 1) == [None]
    assert isinstance(rig.browse, FakeBrowse)
    assert rig.browse.calls("check_files")


@pytest.mark.parametrize("kind", KINDS)
def test_read_warnings_are_reported_once(
    make_rig: Callable[..., Rig], zoo: Path, kind: str
) -> None:
    rig = make_rig(kind)
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/vds/missing")
    assert c.warnings
    assert signals.of("warningsChanged") == [c.warnings]
    rig.scroll_rows(300, jump=True)
    rig.settle()
    assert len(signals.of("warningsChanged")) == 1


# =================================================================================== commands
def test_goto_select_all_and_the_grid_selection(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int64", (10**10, 10**6), chunks=(1024, 1024))
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/m")
    signals.clear()
    c.goto(GotoTarget(9_999_999_999, 999_999))
    assert c.selection.current == (9_999_999_999, 999_999)
    assert c.selection.ranges == [CellRange(9_999_999_999, 10**10, 999_999, 10**6)]
    assert c.rows.offset == c.rows.max_offset
    x = c.layout.x(999_999)
    assert c.cols.offset <= x
    assert x + c.layout.width(999_999) <= c.cols.offset + c.cols.view_px
    assert signals.of("currentChanged") == [(9_999_999_999, 999_999)]
    assert rig.texts(999_999, 9_999_999_998, 10**10) == ["9999999998999999", "9999999999999999"]
    c.goto(GotoTarget(4_999_999_999, None))  # keeps the column
    assert c.selection.current == (4_999_999_999, 999_999)
    r0, r1 = c.rows.visible_range()
    assert r0 < 4_999_999_999 < r1
    assert abs((r0 + r1) // 2 - 4_999_999_999) <= 1
    c.select_all()
    assert c.selection.count() == 10**16
    selection = c.grid_selection()
    assert isinstance(selection, GridSelection)
    assert (selection.rows, selection.cols, selection.fields) == ((0, 10**10), (0, 10**6), None)
    assert selection.cells == 10**16
    assert signals.of("selectionChanged")[-1] == selection


def test_keyboard_column_commands_and_the_compound_selection(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig("fake")
    c = rig.show(rig.file(zoo), "/shapes/compound_2d")
    assert [c.header(i)[0] for i in range(3)] == ["a", "b", "c"]
    width_a = c.layout.width(0)
    c.move_column(+1)
    assert [c.layout.logical(v) for v in range(3)] == [1, 0, 2]
    assert c.selection.current == (0, 1)  # still on column a
    assert c.layout.reordered()
    c.move_column(-5)
    assert [c.layout.logical(v) for v in range(3)] == [0, 1, 2]
    assert c.selection.current == (0, 0)
    c.resize_column(+1)
    assert c.layout.width(0) == width_a + 8  # ceil(7.22) px per character
    assert c.layout.user_resized(0)
    c.resize_column(-1_000)
    assert c.layout.width(0) == MIN_COLUMN_PX
    c.selection.click(5, 1)
    c.selection.shift_click(9, 2)
    selection = c.grid_selection()
    assert selection is not None
    assert (selection.rows, selection.cols, selection.fields, selection.leaves) == (
        (5, 10),
        None,
        ("b", "c"),
        (),
    )
    c.select_all()
    selection = c.grid_selection()
    assert selection is not None
    assert selection.fields is None


def test_snapshots_restore_the_view(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig("fake")
    file_id = rig.file(zoo)
    c = rig.show(file_id, "/netcdf/temperature", width=300, height=120)
    spec = c.spec
    assert spec is not None
    c.set_slice(spec.with_index(0, 7))
    c.layout.move(0, 3)
    c.layout.set_width(5, 77)
    c.rows.set_offset(3 * 24)
    c.cols.set_offset(500)
    c.viewport_changed(jump=True)
    c.selection.click(4, 2)
    c.selection.ctrl_click(6, 1)
    state = c.snapshot()
    assert state is not None
    c.close()
    assert c.snapshot() is None
    c.open(file_id, "/netcdf/temperature", state)
    rig.wait_open()
    assert c.snapshot() == state
    assert c.spec is not None
    assert c.spec.index == (7, 0, 0)
    assert c.layout.width(5) == 77
    rig.settle()


def test_selection_signals_follow_every_change(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig("fake")
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/dtypes/float64")
    signals.clear()
    c.selection.click(3, 0)  # what the view does on a click or an arrow key
    assert signals.of("currentChanged") == [(3, 0)]
    assert len(signals.of("selectionChanged")) == 1
    c.selection.click(3, 0)  # nothing changed
    assert len(signals.of("selectionChanged")) == 1
    c.selection.shift_click(7, 0)
    assert signals.of("currentChanged") == [(3, 0), (7, 0)]
    selection = signals.of("selectionChanged")[-1]
    assert isinstance(selection, GridSelection)
    assert selection.rows == (3, 8)
    c.selection.current = (5, 0)  # an assignment is seen too
    assert signals.of("currentChanged")[-1] == (5, 0)


def test_cell_queries_never_start_io(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig("fake")
    c = rig.show(rig.file(zoo), "/netcdf/temperature")
    before = len(rig.port.log)
    for i in range(1_000):
        row, col = i % 10, i % 20
        c.column_cells(col, col, 0, 10)
        c.tooltip(row, col)
        c.cell_flags(row, col)
        c.reference(row, col)
        c.header(col)
        c.row_labels(0, 10)
        c.corner_text()
        c.slider_readout(0)
        c.grid_selection()
    assert len(rig.port.log) == before


def test_paint_trace_is_a_ring(make_rig: Callable[..., Rig], zoo: Path) -> None:
    trace = PaintTrace(3)
    for i in range(5):
        trace.record(f"p{i}", i, float(i))
    assert trace.entries() == [("p2", 2, 2.0), ("p3", 3, 3.0), ("p4", 4, 4.0)]
    rig = make_rig("fake")
    c = rig.show(rig.file(zoo), "/dtypes/int32")
    parts = [part for part, _, _ in c.paint_trace.entries()]
    assert "open" in parts
    assert "tiles" in parts


# =================================================================================== edge cases
def long_strings(selection: tuple[Any, ...]) -> np.ndarray[Any, Any]:
    """Values of a synthetic ``S300`` dataset: 300-character cells (their text is cut)."""
    shape = tuple(s.stop - s.start for s in selection if isinstance(s, slice))
    return np.full(shape, b"x" * 300, dtype="S300")


def test_closing_while_busy_cancels_and_releases_everything(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig("fake")
    fake = rig.fake
    assert fake is not None
    fake.add_synthetic(SYN, "/s", "S300", (3, 4, 10), values=long_strings)
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/s")
    fake.paused = True
    c.show_value(1, 2)  # a popover read in flight
    c.selection.click(0, 0)
    c.selection.shift_click(3, 9)
    assert c.copy(headers=False).action == "started"  # a copy in flight
    c.raise_budget(GiB)  # a raise held
    c.drop_tiles()
    c.viewport_changed(jump=True)  # and a visible request in flight
    assert c.in_flight
    signals.clear()
    c.close()
    ops = [op for op, _, _ in rig.port.log[-6:]]
    assert {"bump", "cancel_tiles", "cancel_cell", "cancel_copy", "end_raise"} <= set(ops)
    assert signals.of("valueFailed") == []  # the view is gone: nothing is reported
    assert signals.of("copyFinished") == []
    assert signals.of("raiseChanged") == [0]
    assert c.phase == "idle"
    assert len(c.store) == 0
    assert rig.budget.used(DECODED_STRINGS) == 0
    fake.resume()  # whatever was scheduled is dropped
    assert signals.of("valueReady") == []
    assert rig.grid_budget.used(READ_SCRATCH) == 0
    assert c.copy(headers=False).action == "nothing"
    c.close()  # closing twice is harmless


def test_a_slice_change_closes_the_popover_even_when_the_port_answers_late(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig("fake")
    fake = rig.fake
    assert fake is not None
    fake.add_synthetic(SYN, "/s", "S300", (3, 4, 10), values=long_strings)
    signals = Signals(rig.controller)
    c = rig.show(SYN, "/s")
    spec = c.spec
    assert spec is not None
    fake.paused = True
    c.show_value(0, 0)
    port = rig.port

    def late_cancel(view: ViewKey) -> None:  # a port that does not answer at once
        port.log.append(("cancel_cell", {"view": view}, time.monotonic()))

    port.cancel_cell = late_cancel  # type: ignore[method-assign]
    c.set_slice(spec.with_index(0, 1))
    failed = signals.of("valueFailed")
    assert [e.kind for e in failed] == ["Cancelled"]
    fake.resume()  # the read was not cancelled; its reply is for an older generation
    assert signals.of("valueReady") == []
    assert rig.budget.used(DECODED_STRINGS) == c.text_cache.nbytes + (
        c.opened_payload.nbytes if c.opened_payload else 0
    )


def test_a_metrics_change_recomputes_widths_and_keeps_the_first_row(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig("fake")
    signals = Signals(rig.controller)
    c = rig.show(rig.file(zoo), "/shapes/compound_2d", height=240)
    c.rows.scroll_to_item(500)
    c.viewport_changed(jump=True)
    c.selection.click(0, 1)
    c.resize_column(+3)  # column b is the user's now
    user_b = c.layout.width(1)
    bigger = CellMetrics(8.4, 30, 48)
    signals.clear()
    c.set_metrics(bigger)
    assert c.rows.item_px == 30
    assert c.rows.first_item == 500
    assert c.layout.width(0) == bigger.width_for(11)  # int32 a
    assert c.layout.width(1) == user_b
    assert c.index_width == bigger.width_for(len("999"))
    assert c.metrics == bigger
    assert signals.of("headersDirty")
    assert signals.of("rectsDirty")


def test_header_names_are_escaped_and_wide_characters_count_twice(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig("fake", delay_ms=None)
    fake = rig.fake
    assert fake is not None
    dtype = np.dtype([("temp\tC", "f8"), ("日本語の列の名前", "i1")])

    def values(selection: tuple[Any, ...]) -> np.ndarray[Any, Any]:
        out = np.zeros(selection[0].stop - selection[0].start, dtype=dtype)
        out["temp\tC"] = 1.5
        return out

    fake.add_synthetic(SYN, "/c", dtype, (6,), values=values)
    c = rig.show(SYN, "/c")
    assert c.header(0) == ("temp\\tC", "float64")
    assert c.header(1)[0] == "日本語の列の名前"
    assert c.layout.width(1) == METRICS.width_for(16)  # 8 wide characters, wider than int8's 4
    assert rig.texts(0, 0, 2) == ["1.5", "1.5"]
    assert c.corner_text() == "row"


def test_times_as_numbers_on_a_matrix_switch_one_column(
    make_rig: Callable[..., Rig], tmp_path: Path
) -> None:
    path = tmp_path / "times.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("t", data=np.arange(40, dtype=np.int64).reshape(10, 4) * 3_600)
        ds.attrs["units"] = np.bytes_(b"seconds since 1970-01-01 00:00:00")  # fixed-size
    rig = make_rig("fake")
    c = rig.show(rig.file(path), "/t")
    assert c.columns[0].kind == "cf_time"
    assert rig.texts(1, 1, 2) == ["1970-01-01 05:00:00"]
    c.set_times_as_numbers(1, True)
    assert rig.texts(1, 1, 2) == ["18000"]
    assert rig.texts(0, 1, 2) == ["1970-01-01 04:00:00"]  # the other columns keep their times
    assert c.header(1)[1] == "int64"
    assert c.header(0)[1] == "datetime (UTC)"
    assert c.is_time_column(1)
    assert c.is_time_column(0)
    state = c.snapshot()
    assert state is not None
    assert state.times_as_numbers == frozenset({1})
    c.refresh()  # the switch survives a refresh (GridViewState)
    rig.wait_open()
    rig.settle()
    assert rig.texts(1, 1, 2) == ["18000"]


def test_the_copy_limit_matches_the_grid_jobs() -> None:
    """The controller keeps its own copy of 4.2.7's limit (it was written alongside
    ``grid_jobs`` in wave 2); this guard keeps the two equal."""
    grid_jobs = pytest.importorskip("tinyh5.services.grid_jobs")
    assert grid_jobs.COPY_MAX_CELLS == COPY_MAX_CELLS == 100_000


def test_a_failing_first_request_made_from_a_slot_is_still_an_error(
    make_rig: Callable[..., Rig],
) -> None:
    """The view sets the viewport from its ``opened`` slot (and repaints from the header
    signals): the first visible request is then made inside the signal, and its failure must
    still reach the error state."""
    rig = make_rig("fake", delay_ms=None)
    fake = rig.fake
    assert fake is not None
    fake.add_synthetic(SYN, "/n", "int16", (3, 500, 70), chunks=(1, 256, 64))
    error = plain_error("FilterUnavailableError", "Filter 32767 (mystery) is not available.")
    fake.fail("tile", error, times=1_000, match=lambda k: k.source == 0 and k.index[0] == 2)
    signals = Signals(rig.controller)
    c = rig.controller
    c.opened.connect(lambda _opened: c.set_viewport(900, 500))
    c.headersDirty.connect(lambda: c.viewport_changed(jump=True))
    c.set_viewport(1200, 800)
    c.open(SYN, "/n")
    assert c.phase == "ready"  # slice 0 reads
    spec = c.spec
    assert spec is not None
    assert spec.sliders == (0,)
    c.set_slice(spec.with_index(0, 2))  # every tile of slice 2 fails
    assert phase_of(c) == "error"
    assert signals.of("fatalError") == [error]
    c.set_slice(spec.with_index(0, 1))  # another slice reads again
    assert phase_of(c) == "ready"
    assert rig.texts(0, 0, 1) == ["-30536"]  # 1 × 500 × 70 = 35,000 wraps in int16


# =================================================================================== Plot Selected
def _header_ctrl_click(c: GridController, visual: int) -> None:
    """A Ctrl-click on a column header (``DataGrid._header_press``): one more full-height
    range [UX5]."""
    sel = c.selection
    sel.ranges = [*sel.ranges, CellRange(0, c.rows.count, visual, visual + 1)]
    sel.anchor = sel.current = (sel.current[0], visual)


def _timed(fn: Callable[[], object], repeats: int = 7) -> tuple[float, float]:
    """Median and max wall ms of ``fn`` with the collector frozen (rule 44)."""
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    return statistics.median(times), max(times)


def _compound_dtype(numeric: int, text: int) -> np.dtype[Any]:
    """``numeric`` plottable fields of mixed kinds, then ``text`` string fields, interleaved
    so the unplottable ones sit between plottable ones."""
    kinds = ["<f8", "<i4", "<u8", "<f4", "|b1", "<i8", "<u2", "<f2", "<c16", "<M8[s]"]
    fields: list[tuple[str, str]] = []
    for i in range(numeric):
        fields.append((f"n{i}", kinds[i % len(kinds)]))
        if i in (2, 5) and text:
            fields.append((f"s{len(fields)}", "S8"))
            text -= 1
    fields += [(f"t{i}", "S8") for i in range(text)]
    return np.dtype(fields)


def _structured_values(dtype: np.dtype[Any]) -> Callable[[tuple[Any, ...]], np.ndarray[Any, Any]]:
    def values(selection: tuple[Any, ...]) -> np.ndarray[Any, Any]:
        (sel,) = selection
        rows = np.arange(sel.start, sel.stop) if isinstance(sel, slice) else np.array([sel])
        out = np.zeros(rows.shape, dtype=dtype)
        for name in dtype.names or ():
            kind = dtype[name].kind
            if kind == "S":
                out[name] = b"txt"
            elif kind == "M":
                out[name] = rows.astype("M8[s]")
            elif kind != "b":
                out[name] = rows.astype(dtype[name])
        return out if isinstance(sel, slice) else out[0]

    return values


def test_plot_selection_of_ctrl_clicked_columns_in_file_order(
    make_rig: Callable[..., Rig],
) -> None:
    """M4 4.5.3 [UX5]: Ctrl-clicks on the headers of columns 2, 5 and 7 give (2, 5, 7); after
    a column move the columns are listed in logical (file) order; whole columns leave
    ``rows`` None, and only the selection's distinct columns count."""
    rig = make_rig("fake")
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "float64", (1_000, 10), chunks=(100, 10))
    c = rig.show(SYN, "/m")
    c.selection.select_cols(2, 2)
    _header_ctrl_click(c, 5)
    _header_ctrl_click(c, 7)
    _header_ctrl_click(c, 5)  # the same column twice: counted once
    assert c.plot_selection() == PlotSelection((2, 5, 7), 3, 0, None)
    c.layout.move(1, 6)  # visual order 0, 2, 3, 4, 5, 6, 1, 7, 8, 9
    assert [c.layout.logical(v) for v in range(10)] == [0, 2, 3, 4, 5, 6, 1, 7, 8, 9]
    c.selection.select_cols(2, 2)
    _header_ctrl_click(c, 5)
    assert c.plot_selection() == PlotSelection((3, 6), 2, 0, None)
    c.selection.select_cols(5, 6)  # visual 5..6: logical 6 and 1
    assert c.plot_selection() == PlotSelection((1, 6), 2, 0, None)
    c.selection.select_cols(0, 9)
    selected = c.plot_selection()
    assert selected == PlotSelection(None, 10, 0, None)  # more than 8: not listed
    assert c.plot_selection(limit=10) == PlotSelection(tuple(range(10)), 10, 0, None)
    assert MAX_SERIES == 8
    c.layout.hide(4)  # a hidden column is never selected
    c.selection.select_all()
    assert c.plot_selection(limit=9) == PlotSelection((0, 1, 2, 3, 5, 6, 7, 8, 9), 9, 0, None)
    with pytest.raises(ValueError, match="limit"):
        c.plot_selection(limit=-1)


def test_plot_selection_of_some_rows_reports_their_span(make_rig: Callable[..., Rig]) -> None:
    """7 #2: a selection covering only some rows plots the whole columns and zooms X to
    (min r0, max r1) of the ranges."""
    rig = make_rig("fake")
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int16", (1_000, 6), chunks=(100, 6))
    c = rig.show(SYN, "/m")
    c.selection.click(10, 2)
    c.selection.shift_click(20, 3)
    assert c.plot_selection() == PlotSelection((2, 3), 2, 0, (10, 21))
    c.selection.ctrl_click(500, 5)
    assert c.plot_selection() == PlotSelection((2, 3, 5), 3, 0, (10, 501))
    c.selection.select_rows(0, 999)  # every row of every column
    assert c.plot_selection() == PlotSelection((0, 1, 2, 3, 4, 5), 6, 0, None)
    c.selection.click(999, 0)  # one cell: the last row
    assert c.plot_selection() == PlotSelection((0,), 1, 0, (999, 1000))


def test_plot_selection_of_a_million_columns_is_counted_not_listed(
    make_rig: Callable[..., Rig],
) -> None:
    """[UX5] Select All of 10^10 × 10^6: ``columns`` None and count 10^6, in at most
    ``ui_limit(1)`` ms (median of 7 with the collector frozen, rule 44); a reordered layout
    with a hidden column is counted from its runs."""
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int64", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m")
    c.select_all()
    assert c.plot_selection() == PlotSelection(None, 10**6, 0, None)
    median, worst = _timed(c.plot_selection)
    assert median <= ui_limit(1), (median, worst)
    c.layout.move(10, 999_000)
    c.layout.hide(500_000)
    c.select_all()
    assert c.plot_selection() == PlotSelection(None, 10**6 - 1, 0, None)
    median, worst = _timed(c.plot_selection)
    assert median <= ui_limit(1), (median, worst)
    moved = c.layout.visual(10)
    assert moved is not None
    assert moved > 990_000
    c.selection.select_cols(moved - 4, moved + 4)  # the moved column among its new neighbours
    expected = tuple(sorted(c.layout.logical(v) for v in range(moved - 4, moved + 5)))
    assert expected[0] == 10
    assert c.plot_selection(limit=9) == PlotSelection(expected, 9, 0, None)


def test_plot_selection_skips_unplottable_compound_fields(make_rig: Callable[..., Rig]) -> None:
    """M4 4.5.3: 10 selected columns of which 8 are plottable give those 8 and ``skipped``
    2; only the plottable ones count against the limit; a complex and a time field are
    plottable, strings are not."""
    rig = make_rig("fake")
    assert rig.fake is not None
    dtype = _compound_dtype(8, 2)
    assert len(dtype.names or ()) == 10
    rig.fake.add_synthetic(SYN, "/c", dtype, (200,), chunks=(50,), values=_structured_values(dtype))
    c = rig.show(SYN, "/c")
    names = [c.header(i)[0] for i in range(10)]
    text = [i for i, name in enumerate(names) if name is not None and name.startswith("s")]
    plottable_columns = tuple(i for i in range(10) if i not in text)
    assert len(text) == 2
    assert text == [3, 7]  # between plottable fields
    c.select_all()
    assert c.plot_selection() == PlotSelection(plottable_columns, 8, 2, None)
    assert c.plot_selection(limit=7) == PlotSelection(None, 8, 2, None)
    c.selection.select_cols(3, 3)  # a text field alone
    assert c.plot_selection() == PlotSelection((), 0, 1, None)
    c.selection.click(5, 2)
    c.selection.shift_click(9, 4)  # columns 2, 3 (text), 4 on rows 5..9
    assert c.plot_selection() == PlotSelection((2, 4), 2, 1, (5, 10))
    c.move_column(+1)  # keyboard move of the current column: logical order is kept
    c.selection.select_all()
    assert c.plot_selection() == PlotSelection(plottable_columns, 8, 2, None)


def test_plot_selection_of_values_that_cannot_be_plotted(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """A matrix of strings: every selected column skipped; scalars, empty datasets and a
    closed view select nothing to plot; a 1-D dataset is its one column."""
    rig = make_rig("fake")
    assert rig.fake is not None
    c = rig.controller
    assert c.plot_selection() == PlotSelection((), 0, 0, None)  # nothing open

    def strings(selection: tuple[Any, ...]) -> np.ndarray[Any, Any]:
        rows, cols = selection
        n = (rows.stop - rows.start) if isinstance(rows, slice) else 1
        m = (cols.stop - cols.start) if isinstance(cols, slice) else 1
        return np.full((n, m), b"abc", dtype="S8").reshape(
            [k for k, s in ((n, rows), (m, cols)) if isinstance(s, slice)]
        )

    rig.fake.add_synthetic(SYN, "/s", "S8", (40, 5), chunks=(10, 5), values=strings)
    rig.show(SYN, "/s")
    c.selection.select_cols(1, 3)
    assert c.plot_selection() == PlotSelection((), 0, 3, None)
    fid = rig.file(zoo)
    rig.show(fid, "/shapes/scalar_f8")
    assert c.plot_selection() == PlotSelection((), 0, 0, None)
    rig.show(fid, "/dtypes/float64")
    c.select_all()
    assert c.plot_selection() == PlotSelection((0,), 1, 0, None)
    c.close()
    assert c.plot_selection() == PlotSelection((), 0, 0, None)


# =================================================================== M5a: statistics and export
def _expand(runs: tuple[tuple[int, int], ...]) -> list[int]:
    """The logical columns of ``(start, length)`` runs, in order."""
    return [a + k for a, n in runs for k in range(n)]


def _fit_extent(c: GridController) -> None:
    """What the view does after it hides or shows columns: the selection follows the layout."""
    c.selection.set_extent(c.rows.count, c.layout.visual_count)


def test_column_ref_follows_the_window_rule(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """M5a 4.5 #3 (M4 7 #6): a matrix column along the row dimension at the grid's slice, a
    compound's leaf by its member path, a 1-D dataset's one column; None for a scalar, a column
    outside the grid, an empty path or no dataset."""
    rig = make_rig("fake")
    assert rig.fake is not None
    c = rig.controller
    assert c.column_ref(0, "/m") is None  # nothing open
    rig.fake.add_synthetic(SYN, "/m", "float64", (1_000, 10), chunks=(100, 10))
    rig.show(SYN, "/m")
    assert c.column_ref(3, "/m") == ColumnRef("/m", (), 0, (0, 3))
    assert c.column_ref(np.int64(9), "/m") == ColumnRef("/m", (), 0, (0, 9))  # type: ignore[arg-type]
    for outside in (-1, 10, 10**12):
        assert c.column_ref(outside, "/m") is None
    assert c.column_ref(0, "") is None
    spec = c.spec
    assert spec is not None
    c.set_slice(spec.swapped())  # the dataset's columns are the grid's rows now
    assert c.column_ref(7, "/m") == ColumnRef("/m", (), 1, (7, 0))
    assert c.column_ref(999, "/m") == ColumnRef("/m", (), 1, (999, 0))
    fid = rig.file(zoo)
    rig.show(fid, "/dtypes/compound_nested")
    for i, column in enumerate(c.columns):
        ref = c.column_ref(i, "/dtypes/compound_nested")
        assert ref == ColumnRef("/dtypes/compound_nested", column.member_path, 0, (0,))
    assert c.column_ref(1, "/dtypes/compound_nested") == ColumnRef(
        "/dtypes/compound_nested", ("pos", "x")
    )
    rig.show(fid, "/dtypes/float64")
    assert c.column_ref(0, "/dtypes/float64") == ColumnRef("/dtypes/float64")
    assert c.column_ref(1, "/dtypes/float64") is None
    rig.show(fid, "/shapes/scalar_f8")
    assert c.column_ref(0, "/shapes/scalar_f8") is None
    rig.show(fid, "/netcdf/temperature")  # sliders: the ref carries their indices
    spec = c.spec
    assert spec is not None
    assert spec.sliders
    assert spec.col_dim is not None
    slider = spec.sliders[0]
    c.set_slice(spec.with_index(slider, 2))
    ref = c.column_ref(1, "/netcdf/temperature")
    assert ref is not None
    assert (ref.axis, ref.index[slider], ref.index[spec.col_dim]) == (spec.row_dim, 2, 1)
    c.close()
    assert c.column_ref(0, "/netcdf/temperature") is None


def test_stats_selection_is_the_current_column_or_the_selected_columns(
    make_rig: Callable[..., Rig],
) -> None:
    """M5a 4.5 #3, 7 #10: the current column alone unless the selection spans two or more
    columns; the selected columns in visible order (a moved column where it is shown, a hidden
    one never); more than the limit are counted, not listed; labels are the header names."""
    rig = make_rig("fake")
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "float64", (1_000, 10), chunks=(100, 10))
    c = rig.show(SYN, "/m")

    def ref(logical: int) -> ColumnRef:
        return ColumnRef("/m", (), 0, (0, logical))

    c.selection.click(5, 2)
    assert c.stats_selection() == StatsSelection((ref(2),), ("2",), 1, 0)
    c.selection.shift_click(40, 2)  # one column over many rows: still the current column
    assert c.stats_selection() == StatsSelection((ref(2),), ("2",), 1, 0)
    c.selection.select_cols(1, 3)
    assert c.stats_selection() == StatsSelection((ref(1), ref(2), ref(3)), ("1", "2", "3"), 3, 0)
    c.layout.move(1, 6)  # visual order 0, 2, 3, 4, 5, 6, 1, 7, 8, 9
    _fit_extent(c)
    c.selection.select_cols(5, 6)
    assert c.stats_selection() == StatsSelection((ref(6), ref(1)), ("6", "1"), 2, 0)
    c.selection.select_cols(0, 9)
    assert c.stats_selection() == StatsSelection(None, (), 10, 0)
    assert STATS_MAX_COLUMNS == 8
    every = c.stats_selection(limit=10)
    assert every.refs is not None
    assert [r.index[1] for r in every.refs] == [0, 2, 3, 4, 5, 6, 1, 7, 8, 9]
    c.layout.hide(4)
    _fit_extent(c)
    c.select_all()
    nine = c.stats_selection(limit=9)
    assert nine.refs is not None
    assert [r.index[1] for r in nine.refs] == [0, 2, 3, 5, 6, 1, 7, 8, 9]
    assert nine.count == 9
    with pytest.raises(ValueError, match="limit"):
        c.stats_selection(limit=-1)


def test_stats_selection_skips_text_and_reads_complex_magnitudes(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """Only numeric columns are listed (``plottable``'s rule: numbers, booleans, enums,
    times, complex); complex ones through ``Selector.ABS``; text columns are counted as
    skipped; nothing for a scalar, an empty dataset or no dataset."""
    rig = make_rig("fake")
    assert rig.fake is not None
    c = rig.controller
    assert c.stats_selection() == StatsSelection((), (), 0, 0)
    dtype = np.dtype([("a", "<f8"), ("t", "S8"), ("z", "<c16"), ("b", "<i4"), ("s", "S4")])
    rig.fake.add_synthetic(SYN, "/c", dtype, (200,), chunks=(50,), values=_structured_values(dtype))
    rig.show(SYN, "/c")
    c.select_all()
    selected = c.stats_selection()
    assert selected.refs == (
        ColumnRef("/c", ("a",)),
        ColumnRef("/c", ("z",), part=Selector.ABS),
        ColumnRef("/c", ("b",)),
    )
    assert (selected.labels, selected.count, selected.skipped) == (("a", "z", "b"), 3, 2)
    c.selection.click(3, 1)  # the text field alone
    assert c.stats_selection() == StatsSelection((), (), 0, 1)
    assert c.stats_selection(limit=0) == StatsSelection((), (), 0, 1)
    c.select_all()
    assert c.stats_selection(limit=2) == StatsSelection(None, (), 3, 2)
    rig.fake.add_synthetic(SYN, "/z", "complex64", (50, 3), chunks=(50, 3))
    rig.show(SYN, "/z")
    c.selection.click(0, 1)
    assert c.stats_selection().refs == (ColumnRef("/z", (), 0, (0, 1), Selector.ABS),)
    fid = rig.file(zoo)
    for empty in ("/shapes/scalar_f8", "/shapes/zero_2d", "/shapes/null_f4"):
        rig.show(fid, empty)
        assert c.stats_selection() == StatsSelection((), (), 0, 0), empty
    rig.show(fid, "/dtypes/compound_simple")  # id, x, y, ok, label
    c.select_all()
    simple = c.stats_selection()
    assert simple.labels == ("id", "x", "y", "ok")
    assert simple.skipped == 1


def test_stats_selection_of_a_million_columns_is_counted_not_listed(
    make_rig: Callable[..., Rig],
) -> None:
    """10^10 × 10^6 with a moved and a hidden column, Select All: ``refs`` None and the count
    from the layout's runs, in well under 5 ms (median of 7, rule 44)."""
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int64", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m")
    c.layout.move(10, 999_000)
    c.layout.hide(500_000)
    _fit_extent(c)
    c.select_all()
    assert c.stats_selection() == StatsSelection(None, (), 10**6 - 1, 0)
    median, worst = _timed(c.stats_selection)
    assert median <= ui_limit(5), (median, worst)


def test_export_selection_equals_copy(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """M5a 4.5 #3: ``export_selection`` holds the spans, ranges, columns, header texts and
    precisions Copy sends for the same selection (Copy with Headers), the columns as runs:
    a matrix with a moved and a hidden column and a two-range selection (one shared spec,
    no header texts), a compound with moved leaves, a 1-D dataset."""
    rig = make_rig("fake")
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "float64", (1_000, 12), chunks=(100, 12))
    c = rig.show(SYN, "/m")
    c.layout.move(1, 6)
    c.layout.hide(9)
    _fit_extent(c)
    c.selection.click(2, 1)
    c.selection.shift_click(5, 3)
    c.selection.ctrl_click(40, 6)
    c.selection.shift_click(42, 8)
    fid = rig.file(zoo)

    def moved_leaves(g: GridController) -> None:
        g.layout.move(0, 3)
        g.select_all()

    def some_rows(g: GridController) -> None:
        g.selection.click(2, 0)
        g.selection.shift_click(9, 0)

    cases: list[tuple[int, str, Callable[[GridController], None] | None]] = [
        (SYN, "/m", None),
        (fid, "/dtypes/compound_simple", moved_leaves),
        (fid, "/dtypes/float64", some_rows),
    ]
    for file_id, path, edit in cases:
        if edit is not None:
            rig.show(file_id, path)
            edit(c)
        selected = c.export_selection()
        assert selected is not None
        decision = c.copy(headers=True)
        assert decision.action == "started"
        request = rig.port.calls("copy")[-1]["request"]
        rows, cols = c.selection.spans()
        assert (selected.row_spans, selected.col_spans) == (rows, cols)
        assert selected.ranges == tuple(request.ranges)
        assert _expand(selected.col_runs) == list(request.column_index), path
        assert selected.cells == decision.cells
        if path == "/m":
            assert all(spec == selected.columns[0] for spec in request.columns)
            assert len(selected.columns) == 1
            assert selected.header_texts == ()
            assert selected.precisions == (None,)
            # visual order 0, 2, 3, 4, 5, 6, 1, 7, 8, 10, 11: visual 1-3 and 6-8 selected
            assert selected.col_runs == ((2, 3), (1, 1), (7, 2))
            assert not selected.rectangular
        else:
            assert selected.columns == tuple(request.columns)
            assert selected.header_texts == tuple(request.header_texts)
            assert selected.precisions == tuple(request.precisions)
        rig.qtbot.waitUntil(lambda: not c._copy_active, timeout=WAIT_MS)


def test_export_selection_says_whether_the_cells_form_a_rectangle(
    make_rig: Callable[..., Rig],
) -> None:
    """``rectangular``: the ranges cover the whole product of their merged spans (NPY needs
    it): one range, two ranges side by side, or overlapping ones do; an L shape or two
    diagonal cells do not."""
    rig = make_rig("fake")
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int32", (100, 8), chunks=(50, 8))
    c = rig.show(SYN, "/m")
    sel = c.selection

    def rect() -> bool:
        selected = c.export_selection()
        assert selected is not None
        return selected.rectangular

    sel.click(0, 0)
    sel.shift_click(9, 1)
    assert rect()
    sel.ctrl_click(0, 2)
    sel.shift_click(9, 3)  # side by side: a 10 × 4 rectangle
    assert rect()
    sel.ctrl_click(3, 1)  # inside it
    assert rect()
    sel.click(0, 0)
    sel.shift_click(9, 0)
    sel.ctrl_click(9, 1)  # an L
    assert not rect()
    sel.click(0, 0)
    sel.ctrl_click(1, 1)  # diagonal
    assert not rect()
    selected = c.export_selection()
    assert selected is not None
    assert selected.cells == 4  # Copy's rule: rows {0, 1} × columns {0, 1}
    sel.ranges = []
    assert c.export_selection() is None


def test_export_rows_of_a_million_columns_is_runs_not_tuples(
    make_rig: Callable[..., Rig],
) -> None:
    """M5a 4.5 #3, 8.2 (review M7): 10^10 × 10^6 with moved and hidden columns: every visible
    column as at most a handful of runs, one shared spec, no header texts, in under 5 ms
    (median of 7, rule 44); Select All's ``export_selection`` is the same and as cheap; an
    ``ExportSpec`` accepts it."""
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int64", (10**10, 10**6), chunks=(1024, 1024))
    c = rig.show(SYN, "/m")
    c.layout.move(10, 999_000)
    c.layout.move(500_000, 3)
    c.layout.hide(250_000)
    _fit_extent(c)
    rows = c.export_rows(0, 10**10)
    assert rows.row_spans == ((0, 10**10),)
    assert rows.col_spans == ((0, 10**6 - 1),)
    assert rows.col_runs == c.layout.logical_runs(0, c.layout.visual_count)
    assert len(rows.col_runs) <= 8
    assert sum(n for _, n in rows.col_runs) == 10**6 - 1
    assert rows.columns == (c.columns[0],)
    assert (rows.header_texts, rows.precisions, rows.ranges) == ((), (None,), ())
    assert rows.cells == 10**10 * (10**6 - 1)
    assert rows.rectangular
    pos = 0
    for a, n in rows.col_runs:  # every run starts and ends where the layout says
        assert (c.layout.logical(pos), c.layout.logical(pos + n - 1)) == (a, a + n - 1)
        pos += n
    median, worst = _timed(lambda: c.export_rows(0, 10**10))
    assert median <= ui_limit(5), (median, worst)
    c.select_all()
    selected = c.export_selection()
    assert selected is not None
    assert (selected.col_runs, selected.cells) == (rows.col_runs, rows.cells)
    median, worst = _timed(c.export_selection)
    assert median <= ui_limit(5), (median, worst)
    spec = ExportSpec(
        export_id=1,
        path="/m",
        out_path="/tmp/m.npy",
        part_path=part_path("/tmp/m.npy", 1, 1),
        open_paths=(),
        fmt="npy",
        scope="dataset",
        slice_spec=c.spec,  # type: ignore[arg-type]
        row_spans=rows.row_spans,
        col_spans=rows.col_spans,
        col_runs=rows.col_runs,
        ranges=rows.ranges,
        columns=rows.columns,
        header_texts=rows.header_texts,
        row_label=None,
        header=False,
        precisions=rows.precisions,
    )
    assert (spec.rows_total, spec.ncols) == (10**10, 10**6 - 1)


def test_export_rows_of_scalars_empty_datasets_and_closed_views(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """Rows are clamped to the grid; a scalar is one row of its one value (of each leaf of a
    compound); an empty dataset exports no row; without an open dataset ``export_rows``
    raises and ``export_selection`` is None."""
    rig = make_rig("fake")
    c = rig.controller
    with pytest.raises(RuntimeError):
        c.export_rows(0, 1)
    assert c.export_selection() is None
    fid = rig.file(zoo)
    rig.show(fid, "/dtypes/float64")
    n = c.rows.count
    assert c.export_rows(-5, 3).row_spans == ((0, 3),)
    assert c.export_rows(0, 10**20).row_spans == ((0, n),)
    assert c.export_rows(5, 2).row_spans == ()
    assert c.export_rows(5, 2).cells == 0
    one = c.export_rows(0, n)
    assert (one.col_spans, one.col_runs) == (((0, 1),), ((0, 1),))
    assert one.header_texts == ("float64",)
    rig.show(fid, "/shapes/scalar_f8")
    scalar = c.export_rows(0, 1)
    assert (scalar.row_spans, scalar.col_runs, len(scalar.columns)) == (((0, 1),), ((0, 1),), 1)
    assert c.export_selection() is None  # a scalar has no grid selection
    rig.show(fid, "/shapes/scalar_compound")
    leaves = c.export_rows(0, 1)
    assert len(leaves.columns) == len(c.columns) == sum(n for _, n in leaves.col_runs)
    assert leaves.header_texts == tuple(c.header(i)[0] for i in range(len(c.columns)))
    rig.show(fid, "/shapes/zero_2d")
    assert c.phase == "empty"
    empty = c.export_rows(0, 10)
    assert (empty.row_spans, empty.col_spans, empty.cells) == ((), ((0, 5),), 0)
    assert c.export_selection() is None
    rig.show(fid, "/shapes/null_f4")
    null = c.export_rows(0, 10)
    assert (null.row_spans, null.col_spans, null.col_runs) == ((), (), ())
    c.close()
    with pytest.raises(RuntimeError):
        c.export_rows(0, 1)


def test_a_time_matrix_exports_with_one_spec_and_the_finest_precision(
    make_rig: Callable[..., Rig], tmp_path: Path
) -> None:
    """A matrix's columns share one spec: the times the grid shows, or the numbers when every
    exported column is switched to "Show Times as Numbers"; its precision is the finest the
    grid has seen in the exported columns."""
    path = tmp_path / "times.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("t", data=np.arange(40, dtype=np.int64).reshape(10, 4) * 3_600)
        ds.attrs["units"] = np.bytes_(b"seconds since 1970-01-01 00:00:00")
    rig = make_rig("fake")
    c = rig.show(rig.file(path), "/t")
    whole = c.export_rows(0, 10)
    assert whole.columns[0].kind == "cf_time"
    assert whole.precisions == (c._precision.get((0, 0)),)
    assert whole.precisions[0] is not None
    c.set_times_as_numbers(1, True)
    assert c.export_rows(0, 10).columns[0].kind == "cf_time"  # not every column is a number
    c.selection.select_cols(1, 1)
    alone = c.export_selection()
    assert alone is not None
    assert alone.columns[0].kind == "int"
    assert alone.precisions == (None,)
    for logical in (0, 2, 3):
        c.set_times_as_numbers(logical, True)
    assert c.export_rows(0, 10).columns[0].kind == "int"


def test_an_export_of_the_selection_writes_what_copy_copies(
    make_rig: Callable[..., Rig], zoo: Path, tmp_path: Path
) -> None:
    """M5a gate 2 (f), checked here: ``export_selection`` → ``ExportSpec`` → the worker's CSV
    (``export_jobs`` in process) equals Copy with Headers of the same selection through the
    real ``GridService``, with moved and hidden columns and a two-range selection (empty fields
    where Copy has them), for a matrix, a compound, a matrix with dimension scales and a 1-D
    dataset."""
    from tinyh5.core.filehandle import open_file
    from tinyh5.core.slicer import Slicer
    from tinyh5.services import export_jobs as ej

    rig = make_rig("service")
    fid = rig.file(zoo)

    def matrix(g: GridController) -> None:
        g.layout.move(2, 7)
        g.layout.hide(5)
        _fit_extent(g)
        g.selection.click(3, 1)
        g.selection.shift_click(8, 4)
        g.selection.ctrl_click(20, 9)
        g.selection.shift_click(22, 10)

    def compound(g: GridController) -> None:
        g.layout.move(0, 3)
        g.layout.hide(2)
        _fit_extent(g)
        g.select_all()

    def whole(g: GridController) -> None:
        g.select_all()

    def some_rows(g: GridController) -> None:
        g.selection.click(2, 0)
        g.selection.shift_click(30, 0)

    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    handle = open_file(str(zoo), budget)
    try:
        for path, edit in (
            ("/layouts/contiguous", matrix),
            ("/dtypes/compound_simple", compound),
            ("/netcdf/station_obs", whole),
            ("/dtypes/float64", some_rows),
        ):
            c = rig.show(fid, path)
            edit(c)
            selected = c.export_selection()
            assert selected is not None
            QGuiApplication.clipboard().setText("")
            with rig.qtbot.waitSignal(c.copyFinished, timeout=WAIT_MS):
                assert c.copy(headers=True).action == "started"
            request = rig.port.calls("copy")[-1]["request"]
            expected = list(
                csv.reader(io.StringIO(QGuiApplication.clipboard().text()), delimiter="\t")
            )
            out = tmp_path / "selection.csv"
            spec = ExportSpec(
                export_id=7,
                path=path,
                out_path=str(out),
                part_path=part_path(str(out), 7, os.getpid()),
                open_paths=(),
                fmt="csv",
                scope="selection",
                slice_spec=c.spec,  # type: ignore[arg-type]
                row_spans=selected.row_spans,
                col_spans=selected.col_spans,
                col_runs=selected.col_runs,
                ranges=selected.ranges,
                columns=selected.columns,
                header_texts=selected.header_texts,
                row_label=request.row_label,
                header=True,
                precisions=selected.precisions,
            )
            state = ej.plan_export(slicer, handle, spec, tiles=None)
            try:
                while ej.export_step(state, slicer, handle, check=lambda: None):
                    pass
                ej.finish_export(state)
            finally:
                ej.abort_export(state)
            with open(out, encoding="utf-8", newline="") as fh:
                assert list(csv.reader(fh)) == expected, path
            out.unlink()
    finally:
        handle.close()
        slicer.close()
    assert budget.used() == 0


# =================================================================================== Milestone 5b
# Prefetch screens (3.5.4), table targets (4.5 #3, 3.6.4, rule 65), late row labels (3.6.5).
PANDAS_KEYS = (
    "/fixed",
    "/multi",
    "/series",
    "/table",
    "/variants/tz_fixed",
    "/variants/blocks_table",
    "/variants/cat_table",
    "/variants/strindex_fixed",
    "/variants/series_table",
    "/variants/multirow_fixed",
    "/variants/multicol_fixed",
    "/variants/empty_fixed",
)


@pytest.fixture
def pandas_store(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


def _prefetch_row(rig: Rig, limit: int) -> tuple[int, int] | None:
    """Scroll down 3 rows at a time until the first prefetch request: the visible rows then
    (``(r0, r1)``), or None when none came before ``limit``."""
    c = rig.controller

    def prefetches() -> int:
        return sum(1 for a in rig.port.calls("request_tiles") if a["priority"] is Priority.PREFETCH)

    while not prefetches():
        if c.rows.first_item >= limit:
            return None
        rig.scroll_rows(3)
    return c.rows.visible_range()


@pytest.mark.parametrize("screens", [0, 1, 2, 4])
def test_prefetch_screens_set_the_margin(make_rig: Callable[..., Rig], screens: int) -> None:
    """``set_prefetch_screens(n)`` (5b 3.5.4): the next tile row is asked for once the far
    edge is within ``max(PREFETCH_MIN_ROWS, n × visible rows)`` of the tile's edge; 0 asks for
    nothing ahead (visible tiles are still read)."""
    rig = make_rig("fake", delay_ms=None)
    assert rig.fake is not None
    rig.fake.add_synthetic(SYN, "/m", "int32", (10**7, 8), chunks=(1024, 8))
    c = rig.controller
    assert c.prefetch_screens == 1  # M3's margin of one screen
    c.set_prefetch_screens(screens)
    assert c.prefetch_screens == screens
    c = rig.show(SYN, "/m")
    assert c.geometry is not None
    tile_rows = c.geometry.tile_rows
    found = _prefetch_row(rig, 3 * tile_rows)
    if screens == 0:
        assert found is None
        assert all(a["priority"] is Priority.VISIBLE for a in rig.port.calls("request_tiles")), (
            "Prefetch off asked for tiles ahead"
        )
        return
    assert found is not None
    r0, r1 = found
    margin = max(40, screens * (r1 - r0))
    assert tile_rows - margin <= r1 < tile_rows - margin + 3, (screens, r0, r1, margin)


def test_set_prefetch_screens_refuses_other_values(make_rig: Callable[..., Rig]) -> None:
    c = make_rig("fake").controller
    for bad in (3, -1, 8):
        with pytest.raises(ValueError, match=r"Choose Off, 1 screen, 2 screens or 4 screens\."):
            c.set_prefetch_screens(bad)
    assert c.prefetch_screens == 1


@pytest.mark.parametrize("group", PANDAS_KEYS)
def test_a_table_target_opens_with_its_names_sources_and_index(
    make_rig: Callable[..., Rig], pandas_store: Path, group: str
) -> None:
    """A pandas key's table target in the grid (4.5 #3): headers carry the frame's column
    names, every series is a ref of its source dataset named by the column (rule 65: no NUL,
    a pickled column and a table without rows have none), the index labels the rows, and
    Show Times as Numbers keeps the sources and the names (the specs come from the plan)."""
    rig = make_rig("service")
    target = table_target(group)
    c = rig.show(rig.file(pandas_store), target)
    opened = c.opened_payload
    assert opened is not None
    assert opened.table is not None
    plan = opened.table
    names = [col.name for col in plan.columns]
    assert [display_text(c.header(i)[0] or "") for i in range(len(names))] == [
        display_text(n) for n in names
    ]
    refs = [c.column_ref(i, target) for i in range(len(names))]
    for i, (col, ref) in enumerate(zip(plan.columns, refs, strict=True)):
        if col.refused is not None or plan.rows == 0:
            assert ref is None, (group, col.name)
            continue
        assert ref is not None, (group, col.name)
        assert "\x00" not in ref.path
        assert ref.path == col.source
        assert ref.name == col.name
        assert ref.label() == display_text(col.name)
        assert ref.element == (col.sub if col.member else None)
        assert c.header_tooltip(i).startswith(display_text(col.name))
    if plan.rows and plan.index is not None:
        assert c.row_label_width > 0
        assert c.row_labels(0, 2) is not None
        rig.settle()
        labels = c.row_labels(0, 2)
        assert labels is not None
        assert all(t for t in labels.texts), (group, labels.texts)
        assert c.row_scale_tooltip() != ""
    else:
        assert c.row_labels(0, 2) is None
        assert c.row_scale_tooltip() == ""
    stats = c.stats_selection()
    if stats.refs:
        assert all("\x00" not in r.path for r in stats.refs)
        assert all(r.name is not None for r in stats.refs)
        assert list(stats.labels) == [r.name for r in stats.refs]
    # a rebuild (Show Times as Numbers) keeps every source, kind hint and name
    times = [i for i, s in enumerate(c.columns) if s.kind in TIME_KINDS]
    before = [s.source for s in c.columns]
    if times:
        c.set_times_as_numbers(times[0], True)
        assert c.columns[times[0]].kind not in TIME_KINDS
        assert [s.source for s in c.columns] == before
        assert c.column_ref(times[0], target) == refs[times[0]]
        c.set_times_as_numbers(times[0], False)
        assert c.columns[times[0]].kind in TIME_KINDS


def test_table_cells_rows_and_refused_columns(
    make_rig: Callable[..., Rig], pandas_store: Path
) -> None:
    """``/fixed``: the values of the frame's columns with its integer index as row labels,
    the pickled ``label`` and ``obj`` columns "not loaded" (5.4), Go to Row, Copy with
    headers (canonical TSV: the column names)."""
    rig = make_rig("service")
    target = table_target("/fixed")
    c = rig.show(rig.file(pandas_store), target)
    with allow_direct_reads(), h5py.File(pandas_store, "r") as f:
        values = f["/fixed/block1_values"][0:3, 0]
        index = f["/fixed/axis1"][0:3]
    names = [c.header(i)[0] for i in range(c.layout.count)]
    assert names == ["id", "value", "flag", "when", "label", "obj"]
    assert rig.texts(1, 0, 3) == [repr(float(v)) for v in values]
    assert rig.texts(4, 0, 2) == ["not loaded", "not loaded"]
    assert c.header(4)[1] == "Python objects"
    labels = c.row_labels(0, 3)
    assert labels is not None
    assert labels.texts == [f"{int(v):,}" if abs(int(v)) >= 1000 else str(int(v)) for v in index]
    c.goto(GotoTarget(5_000, None))
    assert c.selection.current[0] == 5_000
    c.selection.click(0, 0)
    c.selection.shift_click(1, 1)
    done: list[Any] = []
    c.copyFinished.connect(done.append)
    decision = c.copy(headers=True)
    assert decision.action in ("started", "copied")
    rig.qtbot.waitUntil(lambda: bool(done), timeout=WAIT_MS)
    copied = done[-1]
    assert isinstance(copied, CopyText), copied
    assert copied.text.splitlines()[0].split("\t")[-2:] == ["id", "value"]


def test_tz_index_labels_show_their_zone(make_rig: Callable[..., Rig], pandas_store: Path) -> None:
    """``/variants/tz_fixed``: the index is a time in Europe/Berlin (a plain-text zone); its
    labels cross the 2024-03-31 change from CET to CEST at row 120 (wave 1-0 A-4)."""
    rig = make_rig("service")
    c = rig.show(rig.file(pandas_store), table_target("/variants/tz_fixed"))
    c.goto(GotoTarget(119, None))
    rig.settle()
    labels = c.row_labels(119, 121)
    assert labels is not None
    before, after = labels.texts
    assert before is not None
    assert after is not None
    assert "2024-03-31" in before
    assert "2024-03-31" in after
    assert before != after
    assert "Europe/Berlin" in c.row_scale_tooltip() or "Times in" in c.row_scale_tooltip()


def test_pytables_notes_survive_a_rebuild(make_rig: Callable[..., Rig], pandas_store: Path) -> None:
    """``/native/table`` (PyTables): the header tooltips' PyTables lines (3.6.5) stay when the
    specs are built again (conventions, Show Times as Numbers)."""
    rig = make_rig("service")
    c = rig.show(rig.file(pandas_store), "/native/table")
    opened = c.opened_payload
    assert opened is not None
    assert opened.adapter is not None
    noted = {name for name, _ in opened.adapter.column_notes}
    assert noted
    tips = {c.columns[i].member: c.header_tooltip(i) for i in range(len(c.columns))}
    assert any("PyTables column" in tips[m] for m in noted if m in tips)
    c._rebuild_specs()  # what a conventions reply or Show Times as Numbers does
    again = {c.columns[i].member: c.header_tooltip(i) for i in range(len(c.columns))}
    assert again == tips


def test_late_row_labels_apply_to_the_open_view(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """``/netcdf_dsg/pressure``'s variable-length ``coordinates`` ("lat lon") is read by the
    worker; the grid service then finds ``lat`` (3.6.5) and ``apply_row_labels`` makes it the
    row scale of the open view: labels equal ``lat``'s values, the corner names the auxiliary
    coordinate, a repeat or another generation changes nothing, a dimension scale is never
    replaced."""
    rig = make_rig("service")
    got: list[RowLabels] = []
    service = rig.service
    service.rowLabelsReady.connect(got.append)
    service.rowLabelsReady.connect(rig.controller.apply_row_labels)
    fid = rig.file(zoo)
    c = rig.show(fid, "/netcdf_dsg/pressure")
    assert c.row_labels(0, 2) is None or c.scales.get(0) is not None
    rig.qtbot.waitUntil(lambda: bool(got), timeout=WAIT_MS)
    labels = got[-1]
    assert labels.scale is not None
    assert labels.scale.auxiliary
    assert labels.scale.path == "/netcdf_dsg/lat"
    assert labels.coordinates == ("lat", "lon")
    rig.qtbot.waitUntil(lambda: c.scales.get(0) is not None, timeout=WAIT_MS)
    rig.settle()
    with allow_direct_reads(), h5py.File(zoo, "r") as f:
        lat = f["/netcdf_dsg/lat"][0:3]
    shown = c.row_labels(0, 3)
    assert shown is not None
    assert shown.texts == [repr(float(v)) for v in lat]
    assert c.row_scale_tooltip().startswith("Row labels from the auxiliary coordinate lat")
    version = c._scales_version
    c.apply_row_labels(labels)  # the same labels again: nothing changes
    assert c._scales_version == version
    stale = RowLabels(labels.view, labels.gen - 1, labels.path, labels.scale, ())
    c.apply_row_labels(stale)
    assert c._scales_version == version
    other = RowLabels(("grid", 9), labels.gen, labels.path, labels.scale, ())
    c.apply_row_labels(other)
    assert c._scales_version == version
    # a dataset whose rows a dimension scale labels keeps it
    c = rig.show(fid, "/netcdf/temperature")
    before = dict(c.scales)
    gen = c._gen
    assert gen is not None
    fake = RowLabels(c.view_key, gen, "/netcdf/temperature", labels.scale, ("lat",))
    c.apply_row_labels(fake)
    assert dict(c.scales) == before


def test_late_row_labels_survive_a_bump_before_they_arrive(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """Review finding 5 (gate 3): a bump of the view between the conventions reply and the row
    labels (here a granted raise, made by a slot that runs right after the controller applied
    the conventions) makes the service's answer stale and the service drops it; the controller
    asks again for its new generation, so the auxiliary coordinate still labels the rows."""
    rig = make_rig("service")
    service = rig.service
    c = rig.controller
    got: list[RowLabels] = []
    service.rowLabelsReady.connect(got.append)
    service.rowLabelsReady.connect(c.apply_row_labels)
    gens: list[int | None] = []

    def bump_once(_conventions: object) -> None:
        if not gens:
            gens.append(c._gen)
            c.raise_budget(MiB)
            gens.append(c._gen)

    service.conventionsReady.connect(bump_once)
    try:
        rig.show(rig.file(zoo), "/netcdf_dsg/pressure", settle=False)
        rig.qtbot.waitUntil(lambda: len(gens) == 2, timeout=WAIT_MS)
        assert gens[0] != gens[1]
        rig.qtbot.waitUntil(
            lambda: c.scales.get(0) is not None and c.scales[0].auxiliary, timeout=WAIT_MS
        )
        assert [labels.gen for labels in got] == [gens[1]]
        assert c.scales[0].path == "/netcdf_dsg/lat"
        assert c._labels_wanted is None
        rig.settle()
        with allow_direct_reads(), h5py.File(zoo, "r") as f:
            lat = f["/netcdf_dsg/lat"][0:3]
        shown = c.row_labels(0, 3)
        assert shown is not None
        assert shown.texts == [repr(float(v)) for v in lat]
        c.stop_raise()  # a later bump asks nothing more (the labels were answered)
        rig.settle()
        assert len(got) == 1
    finally:
        service.conventionsReady.disconnect(bump_once)


def test_fixed_coordinates_label_rows_at_open(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """``/netcdf_dsg/temperature`` (fixed-length ``coordinates``): the time-like ``time``
    labels its rows from the open (3.6.5), and the corner's tooltip says so."""
    rig = make_rig("service")
    c = rig.show(rig.file(zoo), "/netcdf_dsg/temperature")
    scale = c.scales.get(0)
    assert scale is not None
    assert scale.auxiliary
    assert scale.path == "/netcdf_dsg/time"
    assert c.row_scale_tooltip().startswith("Row labels from the auxiliary coordinate time")
    labels = c.row_labels(0, 2)
    assert labels is not None
    assert all(labels.texts)

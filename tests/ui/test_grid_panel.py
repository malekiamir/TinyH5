"""``GridPanel`` (M3 contract 4.5.4, 4.6; section 8.2's W3-B row), on a harness of the panel with
the real ``GridService`` and ``BrowseService`` (thread-mode ``IoService``, ``FakeWorker`` in
deferred mode), not ``MainWindow``. The 300 ms opening and the copy failures use ``FakeGrid``.

Covered: the 4.6 matrix with its exact strings (opening, null, the five zero-size fixtures,
scalar card, errors with the three temporary-raise bands of 13 L-1, partial failures, the VDS
banner, conversion notes, a held raise and Stop Raise, the long-read task and Discard Result,
copy refused / finished / cancelled / failed); no layout jump (open-time banners known before
the first tile, late banners that shorten the grid at its bottom only); the position line and
the selection strings; the go bar's focus; copy (canonical TSV, the 100,000-cell banner, Copy
First Rows); popovers (I/O thread, worker, tooltip text with no I/O, worker unavailable);
``pending_bbox``; ``GridState`` through ``clear()``/``show_dataset()``; ``release()``; file
refresh and close; the slice bar and its readouts.
"""

from __future__ import annotations

import gc
import statistics
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import X87_NUMPY, FixtureStore, make_gone, vanishing_folder
from tests.fakes.browse import FakeBrowse
from tests.fakes.grid import FakeGrid
from tests.fakes.worker import FakeWorker
from tests.guard import allow_direct_reads
from tests.timing import limit, ui_limit
from tests.ui.conftest import IconsTheme
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.util import GiB, MiB, fmt_bytes
from tinyh5.services import cells, describe
from tinyh5.services.errorinfo import error_info
from tinyh5.services.goto import GotoTarget
from tinyh5.services.grid_service import GridService
from tinyh5.services.grid_types import CellRequest, GridTiles
from tinyh5.services.gridgeom import CellRange, LayoutState, SliceSpec
from tinyh5.services.io_context import ATTR_TEXT_MAX, IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import GridPort, WorkerPort
from tinyh5.services.requests import Priority
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileStateEvent
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui import errors
from tinyh5.ui.grid.controller import GridViewState
from tinyh5.ui.grid.panel import (
    COPY_CANCELLED_NOTICE,
    COPY_LIMIT_TEXT,
    EXPORT_SELECTION_TEXT,
    GRID_STATE_ENTRY_MAX,
    NULL_MESSAGE,
    NULL_TITLE,
    PARTIAL_TEXT,
    GridPanel,
    GridState,
    vds_missing_text,
    zero_size_text,
)
from tinyh5.ui.grid.scrollbar import SCROLLBAR_PX
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.widgets.banner import Banner
from tinyh5.ui.widgets.tasks import DISCARD_RESULT, cancel_text

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
VIEW = ("grid", 0)
WIDTH, HEIGHT = 1200, 800


# =================================================================================== harness
class TaskSpy(TaskRegistry):
    """A task registry that remembers every label added (tasks are listed only after 300 ms)."""

    def __init__(self) -> None:
        super().__init__()
        self.added: list[tuple[int, str]] = []

    def add(self, label: str, cancel: Any, *, show_after_ms: int = 300) -> int:
        task_id = super().add(label, cancel, show_after_ms=show_after_ms)
        self.added.append((task_id, label))
        return task_id


@dataclass
class Rig:
    qtbot: QtBot
    panel: GridPanel
    budget: MemoryBudget  #: the services' budget (I/O context, tiles, worker)
    ui_budget: MemoryBudget  #: the panel's (the same object unless a test asks otherwise)
    io: IoService
    worker: FakeWorker
    tasks: TaskSpy
    browse: Any
    service: GridService
    probe: StatProbe
    ids: dict[str, int] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)
    deliveries: list[GridTiles] = field(default_factory=list)

    @property
    def c(self) -> Any:
        return self.panel.controller

    def file(self, path: Path | str) -> int:
        key = str(path)
        if key not in self.ids:
            file_id = self.browse.open_file(key)
            self.qtbot.waitUntil(
                lambda: self.browse.file_info(file_id) is not None, timeout=WAIT_MS
            )
            self.ids[key] = file_id
        return self.ids[key]

    def show(self, file_id: int, path: str, *, settle: bool = True, **kwargs: Any) -> GridPanel:
        self.panel.show_dataset(file_id, path, **kwargs)
        self.wait_open()
        if settle:
            self.settle()
        return self.panel

    def wait_open(self) -> None:
        self.qtbot.waitUntil(lambda: self.c.phase not in ("opening", "idle"), timeout=WAIT_MS)

    def settle(self) -> None:
        c = self.c
        self.qtbot.waitUntil(lambda: c.filled and not c.in_flight, timeout=WAIT_MS)

    def texts(self, logical: int, r0: int, r1: int) -> list[str | None]:
        return self.c.column_cells(0, logical, r0, r1).texts


@pytest.fixture
def make_rig(
    qtbot: QtBot, settings: Settings, icons_theme: IconsTheme
) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(*, budget_mib: int = 512, ui_budget_mib: int | None = None) -> Rig:
        budget = MemoryBudget(budget_mib * MiB)
        ui_budget = budget if ui_budget_mib is None else MemoryBudget(ui_budget_mib * MiB)
        probe = StatProbe(timeout_s=2.0)
        io = IoService(
            lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True
        )
        worker = FakeWorker(MemoryBudget(256 * MiB), mode="deferred")
        tasks = TaskSpy()
        from tinyh5.services.browse import BrowseService

        browse = BrowseService(io, cast(WorkerPort, worker), tasks, budget, probe)
        service = GridService(io, cast(WorkerPort, worker), browse, tasks, budget)
        panel = GridPanel(
            cast(GridPort, service),
            browse,
            ui_budget,
            settings,
            icons_theme.theme,
            fallback_data_font(),
        )
        panel.gobar.set_locale(",", ".")
        panel.resize(WIDTH, HEIGHT)
        panel.show()
        qtbot.waitExposed(panel)
        rig = Rig(qtbot, panel, budget, ui_budget, io, worker, tasks, browse, service, probe)
        panel.noticeRequested.connect(rig.notices.append)
        service.tilesReady.connect(rig.deliveries.append)
        made.append(rig)
        return rig

    try:
        yield make
    finally:
        for rig in made:
            rig.panel.release()
            assert rig.ui_budget.used(DECODED_STRINGS) == 0 or rig.ui_budget is rig.budget
            rig.panel.close()
            rig.service.shutdown()
            assert rig.browse.shutdown(5.0) is True
            rig.worker.close()
            rig.probe.close()
            assert rig.budget.used(HDF5_CACHES) == 0, "an HDF5 handle was left open"
            assert rig.budget.used(READ_SCRATCH) == 0, "a tile lease was not released"
            for obj in (rig.panel, rig.service, rig.browse, rig.worker, rig.tasks):
                if shiboken6.isValid(obj):
                    shiboken6.delete(obj)


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def huge(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def contig(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_contig", "huge_contig.h5")


def plain(path: Path, dataset: str, index: Any) -> Any:
    with allow_direct_reads(), h5py.File(path, "r") as f:
        return f[dataset][index]


def visible_rects(panel: GridPanel) -> dict[tuple[int, int], QRect]:
    """The rectangles of the visible cells (rows × visual columns) in the cells' viewport."""
    c = panel.controller
    r0, r1 = c.rows.visible_range()
    out: dict[tuple[int, int], QRect] = {}
    for row in range(r0, r1):
        for visual in range(min(c.layout.visual_count, 12)):
            rect = panel.grid.cell_rect(row, visual)
            if rect is not None:
                out[(row, visual)] = QRect(rect)
    return out


def cells_top_left(panel: GridPanel) -> QPoint:
    return panel.grid.cells.mapTo(panel, QPoint(0, 0))


def unchanged_cells(before: dict[tuple[int, int], QRect], panel: GridPanel) -> None:
    """Every cell still fully visible has the rect it had (only bottom rows may leave)."""
    after = visible_rects(panel)
    height = panel.grid.cells.viewport().height()
    kept = [k for k, r in after.items() if r.bottom() < height]
    assert kept, "no cell is visible any more"
    for key in kept:
        assert key in before, key
        assert after[key] == before[key], (key, before[key], after[key])


# =================================================================================== texts
def test_zero_size_and_vds_texts() -> None:
    assert vds_missing_text(1) == (
        "1 source file of this virtual dataset is missing or cannot be read; its part "
        "shows the fill value."
    )
    assert vds_missing_text(3).startswith("3 source files of this virtual dataset are missing")
    assert zero_size_text((0, 5), SliceSpec.default((0, 5), compound=False), compound=False) == (
        "No rows (shape 0 × 5)"
    )
    assert zero_size_text((5, 0), None, compound=False) == "No columns (shape 5 × 0)"
    assert zero_size_text((0,), None, compound=True) == "No rows (shape 0)"
    assert zero_size_text((2, 0, 3), None, compound=False) == "No values (shape 2 × 0 × 3)"
    assert zero_size_text((0,), None, compound=False) == "No values (shape 0)"


# =================================================================================== GridState
def state_of(rows: int, *, ranges: int = 1, widths: int = 0) -> GridViewState:
    return GridViewState(
        spec=SliceSpec.default((rows, 10**6), compound=False),
        row_offset=24 * 5,
        col_offset=96 * 3,
        current=(5, 3),
        ranges=tuple(CellRange(i, i + 1, 0, 1) for i in range(ranges)),
        layout=LayoutState(((0, 10**6),), tuple((i, 60) for i in range(widths))),
        times_as_numbers=frozenset(),
    )


def test_grid_state_is_an_lru_charged_to_decoded_strings() -> None:
    budget = MemoryBudget(256 * MiB)
    states = GridState(budget, limit=3)
    for i in range(5):
        states.put(1, 0, f"/d{i}", state_of(100 + i))
    assert len(states) == 3
    assert states.get(1, 0, "/d0") is None
    assert states.get(1, 0, "/d1") is None
    assert states.get(1, 0, "/d4") == state_of(104)
    assert states.get(1, 1, "/d4") is None  # another file generation: a refreshed file
    assert budget.used(DECODED_STRINGS) == states.nbytes > 0
    states.put(1, 0, "/d2", state_of(7))  # get() made /d4 recent: /d3 is the oldest now
    states.put(2, 0, "/x", state_of(9))
    assert (1, 0, "/d3") not in states
    assert (1, 0, "/d4") in states
    states.drop_file(1)
    assert len(states) == 1
    states.release()
    assert len(states) == 0
    assert budget.used(DECODED_STRINGS) == 0


def test_grid_state_drops_a_layout_that_does_not_fit() -> None:
    budget = MemoryBudget(256 * MiB)
    states = GridState(budget)
    wide = state_of(10, widths=5_000)  # 5,000 user widths: far above 64 KiB
    states.put(1, 0, "/w", wide)
    kept = states.get(1, 0, "/w")
    assert kept is not None
    assert kept.layout == LayoutState((), ())  # not saved; position, selection, slice kept
    assert (kept.row_offset, kept.current, kept.ranges) == (
        wide.row_offset,
        wide.current,
        wide.ranges,
    )
    many = state_of(10, ranges=5_000, widths=5_000)
    states.put(1, 0, "/m", many)
    kept = states.get(1, 0, "/m")
    assert kept is not None
    assert kept.ranges == (CellRange(5, 6, 3, 4),)
    assert states.nbytes <= 2 * GRID_STATE_ENTRY_MAX
    states.release()


def test_grid_state_refusal_evicts_then_gives_up() -> None:
    budget = MemoryBudget(256 * MiB)
    limit_ = budget.limit(DECODED_STRINGS)
    states = GridState(budget)
    states.put(1, 0, "/a", state_of(1))
    hog = budget.reserve(DECODED_STRINGS, limit_ - budget.used(DECODED_STRINGS) - 40)
    states.put(1, 0, "/b", state_of(2))  # refused: /a is evicted, then /b fits
    assert (1, 0, "/a") not in states
    assert (1, 0, "/b") in states
    hog.resize(limit_ - 10)
    states.put(1, 0, "/c", state_of(3))  # nothing left to evict: not kept
    assert (1, 0, "/c") not in states
    hog.release()
    states.release()
    assert budget.used(DECODED_STRINGS) == 0


# =================================================================================== 4.6 matrix
def test_opening_shows_skeleton_rows_after_120_ms(
    qtbot: QtBot, settings: Settings, icons_theme: IconsTheme, zoo: Path
) -> None:
    budget = MemoryBudget(512 * MiB)
    fake = FakeGrid(budget, delay_ms=0)
    fake.op_delays["open"] = 300
    browse = FakeBrowse()
    fake.add_file(1, zoo)
    panel = GridPanel(
        cast(GridPort, fake), browse, budget, settings, icons_theme.theme, fallback_data_font()
    )
    try:
        panel.resize(WIDTH, HEIGHT)
        panel.show()
        qtbot.waitExposed(panel)
        started = time.monotonic()
        panel.show_dataset(1, "/dtypes/float64")
        assert panel.controller.phase == "opening"
        assert panel.state.state() == "content"
        assert panel.state.loading_pending()
        qtbot.waitUntil(lambda: panel.state.state() == "loading", timeout=WAIT_MS)
        shown_ms = (time.monotonic() - started) * 1e3
        assert shown_ms >= 115, shown_ms  # LOADING_DELAY_MS = 120 (a precise timer)
        assert panel.controller.phase == "opening"
        qtbot.waitUntil(lambda: panel.controller.phase == "ready", timeout=WAIT_MS)
        assert panel.state.state() == "content"
        assert panel.grid.isVisible()
        qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        assert panel.controller.column_cells(0, 0, 0, 1).texts[0] is not None
    finally:
        panel.release()
        fake.close()
        assert budget.used() == 0
        browse.close()
        shiboken6.delete(panel)


def test_null_dataspace(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/shapes/null_f4")
    assert rig.c.phase == "empty"
    assert panel.state.state() == "empty"
    assert panel.empty_state.title() == NULL_TITLE == "This dataset is empty"
    assert panel.empty_state.message() == NULL_MESSAGE
    assert NULL_MESSAGE == "It has a null dataspace: a type and attributes, no values."
    assert panel.slicebar is None
    assert panel.position_text() == ""
    assert panel.copy_code() is not None  # the code view still has the dataset


@pytest.mark.parametrize(
    ("path", "text", "headers"),
    [
        ("/shapes/zero_1d", "No values (shape 0)", ["zero_1d"]),
        ("/shapes/zero_2d", "No rows (shape 0 × 5)", ["0", "1", "2", "3", "4"]),
        ("/shapes/zero_cols", "No columns (shape 5 × 0)", []),
        ("/shapes/zero_3d", "No values (shape 2 × 0 × 3)", []),
        ("/shapes/zero_compound", "No rows (shape 0)", ["a", "b", "c"]),
    ],
)
def test_zero_size_datasets(
    make_rig: Callable[..., Rig], zoo: Path, path: str, text: str, headers: list[str]
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), path)
    c = rig.c
    assert c.phase == "empty"
    assert panel.state.state() == "content"
    assert panel.zero_label.isVisible()
    assert panel.zero_label.text() == text
    assert panel.slicebar is None  # no slice bar, no sliders for a shape containing 0
    assert panel.grid.isVisible()
    assert panel.grid.height() == panel.grid.metrics.header_px + SCROLLBAR_PX
    assert [c.header(i)[0] for i in range(c.layout.count)] == headers
    assert panel.position_text() == ""
    assert rig.deliveries == []
    assert c.needed == ()


def test_scalar_value_card(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    fid = rig.file(zoo)
    panel = rig.show(fid, "/shapes/scalar_compound")
    rig.qtbot.waitUntil(panel.card.has_value, timeout=WAIT_MS)
    assert panel.card.isVisible()
    assert not panel.grid.isVisible()
    assert panel.card.accessibleName() == "Value of scalar_compound"
    value = plain(zoo, "/shapes/scalar_compound", ())
    names = [name for name, _ in panel.card.texts()]
    assert names == ["id", "value", "tag"]
    expected = "\n".join(
        [
            f"id\t{int(value['id'])}",
            f"value\t{float(value['value'])!r}",
            f"tag\t{value['tag'].decode()}",
        ]
    )
    assert panel.card.copy_text() == expected
    QGuiApplication.clipboard().setText("")
    panel.copy(headers=False)
    assert QGuiApplication.clipboard().text() == expected
    assert panel.position_text() == ""
    # a number format change formats the card again, without a read
    panel.show_dataset(fid, "/shapes/scalar_f8")
    rig.wait_open()
    rig.qtbot.waitUntil(panel.card.has_value, timeout=WAIT_MS)
    auto = panel.card.texts()[0][1]
    panel.set_number_format(cells.NumberFormat(float_mode="scientific", float_decimals=2))
    assert panel.card.texts()[0][1] != auto
    assert "e" in panel.card.texts()[0][1]


def test_filter_unavailable_error_state(
    make_rig: Callable[..., Rig], fixtures: FixtureStore
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(fixtures.path("bad", "bad_filter.h5")), "/gz")
    assert rig.c.phase == "error"
    assert panel.state.state() == "error"
    es = panel.state.error_state
    assert es.title() == "Filter not available"
    assert es.message() == (
        "Filter 32767 (mystery) is not available, so this dataset's values cannot be decoded."
    )
    assert es.hint()  # the install hint
    assert "Settings" not in es.hint()
    assert [b.text() for b in es.action_buttons()] == []


@pytest.mark.parametrize(
    ("ceiling_gib", "band"),
    [(8, "offer"), (5, "warn"), (4, "refused")],
)
def test_chunk_too_large_raise_bands(
    make_rig: Callable[..., Rig],
    huge: Path,
    monkeypatch: pytest.MonkeyPatch,
    ceiling_gib: int,
    band: str,
) -> None:
    """``/bigchunk_2g`` at 512 MiB with this computer's memory patched (13 L-1); the 2 GiB
    read itself is never run."""
    monkeypatch.setattr(errors, "memory_ceiling_bytes", lambda: ceiling_gib * GiB)
    rig = make_rig(budget_mib=512)
    panel = rig.show(rig.file(huge), "/bigchunk_2g")
    assert panel.state.state() == "error"
    es = panel.state.error_state
    assert es.title() == "Chunk too large for memory budget"
    message = "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    buttons = [b.text() for b in es.action_buttons()]
    if band == "offer":
        assert es.message() == message
        assert buttons == ["Read with a temporary 3.5 GB raise"]
    elif band == "warn":
        assert es.message() == (
            f"{message}. This raise uses most of this computer's memory (5.0 GB); other apps "
            "may slow down until you stop it."
        )
        assert buttons == ["Read with a temporary 3.5 GB raise"]
    else:
        assert es.message() == message
        assert buttons == []
        assert es.hint().startswith("Reading one chunk needs ")
        assert es.hint().endswith("; this computer has 4.0 GB.")


def test_partial_failure_banner_and_no_layout_jump(
    make_rig: Callable[..., Rig], fixtures: FixtureStore
) -> None:
    """``/corrupt/gz`` (chunk 0 damaged) restored at row 4,080: tile 0 fails, tile 1 reads.
    The banner goes to the late strip; no cell that stays visible moves."""
    rig = make_rig()
    path = "/corrupt/gz"
    fid = rig.file(fixtures.path("bad", "bad_corrupt.h5"))
    panel = rig.panel
    row_px = panel.grid.metrics.row_px
    state = GridViewState(
        spec=SliceSpec.default((8192,), compound=False),
        row_offset=4_080 * row_px,
        col_offset=0,
        current=(4_090, 0),
        ranges=(CellRange(4_090, 4_091, 0, 1),),
        layout=LayoutState(((0, 1),), ()),
        times_as_numbers=frozenset(),
    )
    panel.states.put(fid, 0, path, state)
    before: dict[str, Any] = {}
    rig.c.opened.connect(
        lambda _o: before.update(rects=visible_rects(panel), top=cells_top_left(panel))
    )
    rig.show(fid, path)
    assert rig.c.phase == "ready"
    assert panel.late_kinds() == ["partial"]
    banner = panel.late_banner("partial")
    assert banner is not None
    assert banner.message() == PARTIAL_TEXT
    assert [b.text() for b in banner.buttons()] == ["Details", "Copy", "Retry"]
    assert rig.texts(0, 4_080, 4_096) == ["⚠"] * 16
    values = plain(fixtures.path("bad", "bad_corrupt.h5"), path, slice(4_096, 4_100))
    assert rig.texts(0, 4_096, 4_100) == [repr(float(v)) for v in values]
    assert "4,080" in (rig.c.tooltip(4_080, 0) or "")
    rig.qtbot.waitUntil(lambda: panel.late_strip.height() > 0, timeout=WAIT_MS)
    assert cells_top_left(panel) == before["top"]
    unchanged_cells(before["rects"], panel)
    # Details and Copy give the error; Retry reads again (and fails again)
    QGuiApplication.clipboard().setText("")
    banner.buttons()[1].click()
    copied = QGuiApplication.clipboard().text()
    assert copied
    banner.buttons()[0].click()
    assert panel.popup.isVisible()
    assert panel.popup.text() == copied
    panel.popup.close()
    requests = len(rig.deliveries)
    banner.buttons()[2].click()
    rig.qtbot.waitUntil(lambda: len(rig.deliveries) > requests, timeout=WAIT_MS)
    rig.settle()
    # Retry asks only for the failed tile, which fails again; tile 1 of this view read fine,
    # so the view stays partial (4.6: the error state is for a first request failing entirely)
    assert rig.c.phase == "ready"
    assert panel.late_kinds() == ["partial"]
    assert rig.texts(0, 4_080, 4_096) == ["⚠"] * 16
    assert rig.texts(0, 4_096, 4_100) == [repr(float(v)) for v in values]
    assert cells_top_left(panel) == before["top"]


def test_vds_banner_with_show_sources_and_no_layout_jump(
    make_rig: Callable[..., Rig], zoo: Path, qtbot: QtBot
) -> None:
    rig = make_rig()
    panel = rig.panel
    before: dict[str, Any] = {}
    rig.c.opened.connect(
        lambda _o: before.update(
            rects=visible_rects(panel),
            geometry=QRect(panel.grid.cells.geometry()),
            top=cells_top_left(panel),
            texts=panel.open_banner_texts(),
        )
    )
    rig.show(rig.file(zoo), "/vds/missing")
    assert before["texts"] == [vds_missing_text(1)]  # shown with the first skeleton frame
    assert panel.open_banner_texts() == [
        (
            "1 source file of this virtual dataset is missing or cannot be read; its part "
            "shows the fill value."
        )
    ]
    assert panel.late_kinds() == []  # the tile's own VDS warning adds nothing
    assert visible_rects(panel) == before["rects"]
    assert panel.grid.cells.geometry() == before["geometry"]
    assert cells_top_left(panel) == before["top"]
    banner = panel.open_box.findChild(Banner)
    assert banner is not None
    with qtbot.waitSignal(panel.showSummaryRequested, timeout=WAIT_MS):
        banner.buttons()[0].click()
    assert banner.buttons()[0].text() == "Show Sources"


@pytest.mark.parametrize(
    ("path", "note"),
    [
        # x86_64 Linux reads the x87 type as np.longdouble, as it is: no note, no banner
        (
            "/dtypes/float80_raw",
            "80-bit long double shown as float64" if X87_NUMPY is None else None,
        ),
        ("/dtypes/time_unix_d64", "time values shown as raw bytes"),
    ],
)
def test_conversion_notes_are_open_time_banners(
    make_rig: Callable[..., Rig], zoo: Path, path: str, note: str | None
) -> None:
    rig = make_rig()
    panel = rig.panel
    before: dict[str, Any] = {}
    rig.c.opened.connect(
        lambda _o: before.update(
            rects=visible_rects(panel), geometry=QRect(panel.grid.cells.geometry())
        )
    )
    rig.show(rig.file(zoo), path)
    assert panel.open_banner_texts() == ([] if note is None else [note])
    assert panel.late_kinds() == []  # the read's own conversion warning is not repeated
    if note is None:
        assert "shown as" not in rig.c.header_tooltip(0)
    else:
        assert note in rig.c.header_tooltip(0)
    assert visible_rects(panel) == before["rects"]
    assert panel.grid.cells.geometry() == before["geometry"]


def test_raise_held_banner_and_stop_raise(make_rig: Callable[..., Rig], huge: Path) -> None:
    """``/bigchunk_128m`` at 64 MiB: refused; the approved raise reads it with a one-chunk
    cache (the next box is read from it in < limit(5, 25) ms); Stop Raise gives the cache
    back."""
    rig = make_rig(budget_mib=64, ui_budget_mib=512)
    panel = rig.show(rig.file(huge), "/bigchunk_128m")
    c = rig.c
    assert panel.state.state() == "error"
    es = panel.state.error_state
    assert es.title() == "Chunk too large for memory budget"
    (button,) = es.action_buttons()
    assert button.text().startswith("Read with a temporary ")
    assert button.text().endswith(" raise")
    hdf5_before = rig.budget.used(HDF5_CACHES)
    button.click()
    rig.qtbot.waitUntil(lambda: c.phase == "ready", timeout=WAIT_MS)
    rig.settle()
    assert panel.state.state() == "content"
    amount = c.raised
    assert amount > 0
    banner = panel.late_banner("raise")
    assert banner is not None
    assert banner.message() == f"Reading with a temporary {fmt_bytes(amount)} memory raise."
    assert [b.text() for b in banner.buttons()] == ["Stop Raise"]
    assert banner.close_button() is None
    assert rig.budget.used(HDF5_CACHES) > hdf5_before  # the raised one-chunk cache
    values = plain(huge, "/bigchunk_128m", (slice(0, 3), slice(0, 2)))
    expected = [[cells.format_cell(v, c.columns[0], c.number_format)[0] for v in r] for r in values]
    assert [rig.texts(col, 0, 3) for col in range(2)] == [
        list(x) for x in zip(*expected, strict=True)
    ]
    # the long read's task: the controller's label, with "Discard Result"
    labels = [label for _, label in rig.tasks.added]
    chunk = fmt_bytes(4_096 * 4_096 * 8)
    assert labels[-1] == (
        f"Reading bigchunk_128m: decoding one {chunk} chunk; other panels wait until it finishes"
    )
    # the next box (columns 64-127 of the same chunk) comes from the raised chunk cache
    rig.deliveries.clear()
    c.goto(GotoTarget(0, 64))
    rig.settle()
    boxed = [d for d in rig.deliveries if any(t.cols[0] >= 64 for t in d.tiles)]
    assert boxed
    elapsed = sum(d.elapsed_ms for d in boxed)
    assert elapsed < limit(5, 25), elapsed
    # a copy while the raise is held carries it through the real service (4.6; wave-3a gate)
    notices: list[str] = []
    panel.noticeRequested.connect(notices.append)
    c.selection.click(0, 64)
    c.selection.shift_click(2, 66)
    QGuiApplication.clipboard().setText("")
    panel.copy(headers=False)
    rig.qtbot.waitUntil(
        lambda: bool(notices) or panel.late_banner("copy") is not None, timeout=WAIT_MS
    )
    assert panel.late_banner("copy") is None
    assert notices == ["Copied 3 × 3 cells."]
    block = plain(huge, "/bigchunk_128m", (slice(0, 3), slice(64, 67)))
    tsv = "\n".join("\t".join(repr(float(v)) for v in row) for row in block)
    assert QGuiApplication.clipboard().text() == tsv
    # Stop Raise
    banner.buttons()[0].click()
    assert c.raised == 0
    assert panel.late_banner("raise") is None
    rig.qtbot.waitUntil(lambda: rig.budget.used(HDF5_CACHES) == hdf5_before, timeout=WAIT_MS)


def test_long_read_task_discard_result(make_rig: Callable[..., Rig], huge: Path) -> None:
    """A heavy dataset's visible read registers the long-read task; its button says
    "Discard Result" and drops the result; the cells show it and Retry reads them."""
    rig = make_rig(budget_mib=512)
    c = rig.c
    gate = threading.Event()
    held: list[Any] = []

    def hold(_ctx: Any, _token: Any) -> None:
        gate.wait(20.0)

    def block(_opened: object) -> None:  # the I/O thread is busy before the visible request
        if not held:
            held.append(rig.io.submit(Priority.VISIBLE, ("test", 0), hold, lambda _o: None))

    c.opened.connect(block)
    rig.panel.show_dataset(rig.file(huge), "/bigchunk_128m")
    rig.wait_open()
    try:
        rig.qtbot.waitUntil(lambda: len(rig.tasks.tasks()) == 1, timeout=WAIT_MS)
        info = rig.tasks.tasks()[0]
        chunk = fmt_bytes(4_096 * 4_096 * 8)
        assert info.label == (
            f"Reading bigchunk_128m: decoding one {chunk} chunk; other panels wait until it "
            "finishes"
        )
        assert cancel_text(info) == DISCARD_RESULT == "Discard Result"
        rig.tasks.cancel(info.task_id)  # the button
    finally:
        gate.set()
    rig.qtbot.waitUntil(lambda: bool(c.store.failed_keys()), timeout=WAIT_MS)
    rig.qtbot.waitUntil(lambda: not c.in_flight, timeout=WAIT_MS)
    assert len(c.store) == 0  # the discarded result was dropped
    assert rig.texts(0, 0, 3) == ["⚠"] * 3
    assert "The read was discarded before it finished." in (c.tooltip(0, 0) or "")
    banner = rig.panel.late_banner("partial")
    assert banner is not None
    banner.buttons()[2].click()  # Retry: the view's requests are not stale
    rig.settle()
    values = plain(huge, "/bigchunk_128m", (slice(0, 3), 0))
    assert rig.texts(0, 0, 3) == [
        cells.format_cell(v, c.columns[0], c.number_format)[0] for v in values
    ]
    assert rig.panel.late_banner("partial") is None


def test_position_line_and_selection_strings(
    make_rig: Callable[..., Rig], huge: Path, contig: Path, zoo: Path, qtbot: QtBot
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(contig), "/contig_200g")
    assert panel.position_text() == "Row 0 of 0–26,843,545,599"
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_End)
    assert panel.position_text() == "Row 26,843,545,599 of 0–26,843,545,599"
    assert panel.position.accessibleDescription() == panel.position_text()
    # a matrix: column and selection
    panel = rig.show(rig.file(huge), "/sparse")
    c = rig.c
    c.selection.click(0, 0)
    c.selection.shift_click(1_999, 49)
    assert panel.position_text() == (
        "Row 1,999 of 0–1,049,075 · Column 49 of 0–131,371 · Selected 2,000 × 50 (100,000 cells)"
    )
    c.selection.ctrl_click(5_000, 7)
    assert panel.position_text() == (
        "Row 5,000 of 0–1,049,075 · Column 7 of 0–131,371 · Selected 100,001 cells in 2 ranges"
    )
    c.select_all()
    assert panel.position_text().endswith("Selected 1,049,076 × 131,372 (137,819,212,272 cells)")
    # a compound: the column's name
    panel = rig.show(rig.file(zoo), "/dtypes/compound_simple")
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Right)
    assert panel.position_text() == "Row 0 of 0–5 · Column x"
    del qtbot


def test_go_bar_returns_the_focus_to_the_cells(make_rig: Callable[..., Rig], huge: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(huge), "/sparse")
    c = rig.c
    panel.open_goto()
    assert panel.gobar.is_open()
    assert panel.gobar.field.hasFocus()
    QTest.keyClicks(panel.gobar.field, "1000")
    assert panel.gobar.preview_text().startswith("Row 1,000")
    QTest.keyClick(panel.gobar.field, Qt.Key.Key_Return)
    assert not panel.gobar.is_open()
    assert panel.grid.cells.hasFocus()
    assert c.selection.current[0] == 1_000
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Down)
    assert c.selection.current[0] == 1_001
    # a digit typed in the grid opens the bar prefilled; Escape gives the focus back
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_7)
    assert panel.gobar.is_open()
    assert panel.gobar.field.text() == "7"
    QTest.keyClick(panel.gobar.field, Qt.Key.Key_Escape)
    assert not panel.gobar.is_open()
    assert panel.grid.cells.hasFocus()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Down)
    assert c.selection.current[0] == 1_002


def test_copy_small_selection_and_the_100000_cell_banner(
    make_rig: Callable[..., Rig], zoo: Path, huge: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/layouts/contiguous")
    c = rig.c
    c.selection.click(0, 0)
    c.selection.shift_click(2, 1)
    QGuiApplication.clipboard().setText("")
    panel.copy(headers=False)
    rig.qtbot.waitUntil(lambda: bool(rig.notices), timeout=WAIT_MS)
    assert rig.notices[-1] == "Copied 3 × 2 cells."
    values = plain(zoo, "/layouts/contiguous", (slice(0, 3), slice(0, 2)))
    assert QGuiApplication.clipboard().text() == "\n".join(
        "\t".join(repr(float(v)) for v in row) for row in values
    )
    # 9,091 rows × 11 columns = 100,001 cells: refused, with Copy First 9,090 Rows
    panel = rig.show(rig.file(huge), "/sparse")
    c = rig.c
    rects, top = visible_rects(panel), cells_top_left(panel)
    c.selection.click(0, 0)
    c.selection.shift_click(9_090, 10)
    panel.copy(headers=False)
    banner = panel.late_banner("copy")
    assert banner is not None
    assert banner.message() == "This selection has 100,001 cells. Copy is limited to 100,000 cells."
    assert [b.text() for b in banner.buttons()] == ["Copy First 9,090 Rows", "Export Selection…"]
    dismiss = banner.close_button()
    assert dismiss is not None
    assert dismiss.accessibleName() == "Dismiss"
    rig.qtbot.waitUntil(lambda: panel.late_strip.height() > 0, timeout=WAIT_MS)
    assert cells_top_left(panel) == top
    unchanged_cells(rects, panel)
    rig.notices.clear()
    banner.buttons()[0].click()
    assert panel.late_banner("copy") is None
    rig.qtbot.waitUntil(lambda: bool(rig.notices), timeout=WAIT_MS)
    assert rig.notices[-1] == "Copied 9,090 × 11 cells."
    lines = QGuiApplication.clipboard().text().split("\n")
    assert len(lines) == 100_000 // 11 == 9_090
    assert {len(line.split("\t")) for line in lines} == {11}
    # Dismiss removes the banner
    panel.copy(headers=False)
    banner = panel.late_banner("copy")
    assert banner is not None
    banner.dismiss()
    assert panel.late_banner("copy") is None
    rig.qtbot.waitUntil(lambda: not panel.late_strip.isVisible(), timeout=WAIT_MS)


def test_copy_cancelled_and_failed(
    qtbot: QtBot, settings: Settings, icons_theme: IconsTheme, zoo: Path
) -> None:
    budget = MemoryBudget(512 * MiB)
    fake = FakeGrid(budget, delay_ms=0)
    browse = FakeBrowse()
    fake.add_file(1, zoo)
    panel = GridPanel(
        cast(GridPort, fake), browse, budget, settings, icons_theme.theme, fallback_data_font()
    )
    notices: list[str] = []
    panel.noticeRequested.connect(notices.append)
    try:
        panel.resize(WIDTH, HEIGHT)
        panel.show()
        qtbot.waitExposed(panel)
        panel.show_dataset(1, "/layouts/contiguous")
        qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        c = panel.controller
        c.selection.click(0, 0)
        c.selection.shift_click(4, 4)
        fake.op_delays["copy"] = 5_000
        panel.copy(headers=False)
        fake.cancel_copy(VIEW)
        qtbot.waitUntil(lambda: bool(notices), timeout=WAIT_MS)
        assert notices == [COPY_CANCELLED_NOTICE] == ["Copy cancelled."]
        fake.op_delays["copy"] = 0
        refusal = error_info(BudgetExceededError(9 * MiB, 1 * MiB, account=DECODED_STRINGS))
        fake.fail("copy", refusal)
        panel.copy(headers=True)
        qtbot.waitUntil(lambda: panel.late_banner("copy") is not None, timeout=WAIT_MS)
        banner = panel.late_banner("copy")
        assert banner is not None
        assert banner.message() == refusal.user_message
        raise_text = errors.raise_label(8 * MiB)  # needed 9 MiB, 1 MiB available
        assert [b.text() for b in banner.buttons()] == ["Details", "Copy", raise_text]
        QGuiApplication.clipboard().setText("")
        banner.buttons()[1].click()
        assert refusal.user_message in QGuiApplication.clipboard().text()
        banner.buttons()[0].click()
        assert panel.popup.isVisible()
        assert refusal.user_message in panel.popup.text()
        panel.popup.close()
        # a budget refusal offers the temporary raise (4.6): the view holds it and the copy
        # runs again carrying it (wave-3a gate)
        QGuiApplication.clipboard().setText("")
        notices.clear()
        copies = len(fake.calls("copy"))
        banner.buttons()[2].click()
        assert panel.late_banner("copy") is None
        assert c.raised == 8 * MiB
        assert panel.late_kinds() == ["raise"]
        calls = fake.calls("copy")
        assert len(calls) == copies + 1
        assert calls[-1].args["request"].allowance == 8 * MiB
        assert calls[-1].args["request"].headers is True
        qtbot.waitUntil(lambda: bool(notices), timeout=WAIT_MS)
        assert notices == ["Copied 5 × 5 cells."]
        assert QGuiApplication.clipboard().text().count("\n") == 5  # header line + 5 rows
        c.stop_raise()
        assert c.raised == 0
        # without a held raise a copy carries no allowance
        panel.copy(headers=False)
        assert fake.calls("copy")[-1].args["request"].allowance == 0
    finally:
        panel.release()
        fake.close()
        browse.close()
        shiboken6.delete(panel)
    assert budget.used() == 0


# =================================================================================== popovers
def test_popover_of_a_cut_text_reads_it_on_the_io_thread(
    make_rig: Callable[..., Rig], zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/long_text")
    reads: list[CellRequest] = []
    real = rig.service.read_cell

    def spy(request: CellRequest) -> None:
        reads.append(request)
        real(request)

    monkeypatch.setattr(rig.service, "read_cell", spy)
    raw = plain(zoo, "/dtypes/long_text", 1)
    assert len(raw.decode("utf-8")) == 300
    shown = rig.texts(0, 1, 2)[0]
    assert shown is not None
    assert shown.endswith("…")  # cut in the cell: the popover reads it
    panel.grid.valueRequested.emit((1, 0))
    assert panel.popup.isVisible()
    rig.qtbot.waitUntil(lambda: panel.popup.value() is not None, timeout=WAIT_MS)
    info = rig.c.info
    assert info is not None
    expected = describe.format_value(raw, info.dtype_info, max_chars=ATTR_TEXT_MAX)
    assert panel.popup.text() == expected
    assert panel.popup.title().startswith("long_text[1]")
    assert len(reads) == 1
    assert 0 <= reads[0].stored_bytes <= 64 * 1024
    assert not any(r.op == WOp.READ_CELL for r in rig.worker.requests)
    held = rig.budget.used(DECODED_STRINGS)
    panel.popup.close()
    assert rig.budget.used(DECODED_STRINGS) < held  # the popup released its lease


def test_popover_of_a_mebibyte_value_goes_through_the_worker(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/long_text")
    panel.grid.valueRequested.emit((0, 0))
    rig.qtbot.waitUntil(lambda: panel.popup.value() is not None, timeout=WAIT_MS)
    assert [r.op for r in rig.worker.requests if r.op == WOp.READ_CELL] == [WOp.READ_CELL]
    value = panel.popup.value()
    assert value is not None
    assert value.clipped
    assert len(panel.popup.text()) == 1_000_001
    assert panel.popup.text().endswith("…")
    assert panel.popup.text().startswith("long text ✓ 日本語 · The quick brown fox")
    assert panel.popup.note().startswith("Value clipped at 1,000,000 characters.")
    held = rig.budget.used(DECODED_STRINGS)
    panel.popup.close()
    assert rig.budget.used(DECODED_STRINGS) <= held - value.nbytes


def test_popover_of_an_enum_cell_is_its_tooltip_with_no_io(
    make_rig: Callable[..., Rig], zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/enum_i1")
    reads: list[Any] = []
    monkeypatch.setattr(rig.service, "read_cell", reads.append)
    submitted = len(rig.worker.requests)
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Space)
    assert panel.popup.isVisible()
    assert "RED = 0" in panel.popup.text()
    assert reads == []
    assert len(rig.worker.requests) == submitted
    panel.popup.close()


def test_popover_with_the_worker_unavailable(
    make_rig: Callable[..., Rig], zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/long_text")
    rig.worker.state = "unavailable"
    restarts: list[int] = []
    monkeypatch.setattr(rig.browse, "restart_worker", lambda: restarts.append(1))
    panel.grid.valueRequested.emit((0, 0))
    rig.qtbot.waitUntil(lambda: panel.popup.error() is not None, timeout=WAIT_MS)
    es = panel.popup.state.error_state
    assert es.title() == "Background work stopped"
    (button,) = es.action_buttons()
    assert button.text() == "Restart Background Worker"
    button.click()
    assert restarts == [1]
    panel.popup.close()


# =================================================================================== navigation
def test_pending_bbox_selects_the_region(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    fid = rig.file(zoo)
    panel = rig.show(fid, "/layouts/contiguous", pending_bbox=((2, 5), (3, 4)))
    c = rig.c
    assert c.selection.ranges == [CellRange(2, 5, 3, 4)]
    assert c.selection.current == (2, 3)
    assert panel.position_text().endswith("Selected 3 × 1 (3 cells)")
    # N-D: sliders at the box's start, the box selected on the row and column dimensions
    panel = rig.show(fid, "/shapes/five_d", pending_bbox=((1, 2), (2, 4), (0, 1), (1, 3), (5, 6)))
    spec = rig.c.spec
    assert spec is not None
    assert (spec.row_dim, spec.col_dim) == (3, 4)
    assert spec.index[:3] == (1, 2, 0)
    assert panel.slicebar is not None
    assert {d: row.index for d, row in panel.slicebar.rows.items()} == {0: 1, 1: 2, 2: 0}
    assert rig.c.selection.ranges == [CellRange(1, 3, 5, 6)]
    rig.settle()
    expected = plain(zoo, "/shapes/five_d", (1, 2, 0, slice(1, 3), 5))
    assert rig.texts(5, 1, 3) == [str(int(v)) for v in expected]


def test_grid_state_through_clear_and_show_dataset(
    make_rig: Callable[..., Rig], huge: Path, zoo: Path
) -> None:
    rig = make_rig()
    fid = rig.file(huge)
    panel = rig.show(fid, "/sparse")
    c = rig.c
    c.goto(GotoTarget(50_000, 100))
    c.selection.shift_click(50_010, 104)
    panel.grid.hide_current_column()
    panel.grid.resize_current_column(3)
    snapshot = c.snapshot()
    assert snapshot is not None
    panel.clear()
    assert c.phase == "idle"
    assert panel.current() is None
    assert len(panel.states) == 1
    assert rig.ui_budget.used(DECODED_STRINGS) >= panel.states.nbytes
    rig.show(rig.file(zoo), "/dtypes/float64")  # elsewhere, then back
    assert len(panel.states) == 1
    rig.show(fid, "/sparse")
    assert len(panel.states) == 2
    assert (c.rows.offset, c.cols.offset) == (snapshot.row_offset, snapshot.col_offset)
    assert c.selection.current == snapshot.current
    assert tuple(c.selection.ranges) == snapshot.ranges
    assert c.layout.snapshot() == snapshot.layout
    assert c.layout.hidden_count == 1


def test_release_returns_decoded_strings(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig(ui_budget_mib=512)  # the panel's own budget: its reservations alone
    before = rig.ui_budget.used(DECODED_STRINGS)
    fid = rig.file(zoo)
    panel = rig.show(fid, "/dtypes/compound_wide")
    panel.show_dataset(fid, "/dtypes/enum_i1")  # the first one's state is saved
    rig.wait_open()
    rig.settle()
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Space)  # a tooltip-text popover (a lease)
    assert panel.popup.isVisible()
    assert rig.ui_budget.used(DECODED_STRINGS) > before
    panel.release()
    assert rig.ui_budget.used(DECODED_STRINGS) == before
    assert not panel.popup.isVisible()
    assert len(panel.states) == 0
    assert rig.c.phase == "idle"


def test_refresh_and_close_of_the_file(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    fid = rig.file(zoo)
    panel = rig.show(fid, "/dtypes/float64")
    c = rig.c
    c.goto(GotoTarget(7, None))
    rig.show(fid, "/dtypes/int32")  # /dtypes/float64's state is saved
    assert len(panel.states) == 1
    rig.browse.refresh_file(fid)
    rig.qtbot.waitUntil(lambda: c.epoch is not None and c.epoch[1] == 1, timeout=WAIT_MS)
    rig.settle()
    assert len(panel.states) == 0  # the states of the old file are dropped
    assert c.phase == "ready"
    assert panel.current() == (fid, "/dtypes/int32")
    assert rig.texts(0, 0, 1)[0] is not None
    rig.browse.close_file(fid)
    rig.qtbot.waitUntil(lambda: panel.current() is None, timeout=WAIT_MS)
    assert c.phase == "idle"
    # the I/O thread releases the Slicer's NodeInfos when it closes the handle
    rig.qtbot.waitUntil(lambda: rig.budget.used(DECODED_STRINGS) == 0, timeout=WAIT_MS)


def test_slice_bar_readouts_steps_and_tab_order(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/netcdf/temperature")
    bar = panel.slicebar
    assert bar is not None
    assert list(bar.rows) == [0]
    row = bar.rows[0]
    assert row.label == "time"
    rig.qtbot.waitUntil(lambda: row.readout.text() != "", timeout=WAIT_MS)
    assert row.readout.text() == "time = 2000-01-01 00:00:00"
    assert row.slider.accessibleDescription() == row.readout.text()
    order = bar.tab_order()
    assert order[-1].nextInFocusChain() is panel.grid.cells
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Period)  # "." steps the first slider
    rig.qtbot.waitUntil(lambda: rig.c.spec.index[0] == 1, timeout=WAIT_MS)
    rig.settle()
    rig.qtbot.waitUntil(lambda: row.readout.text() == "time = 2000-01-01 01:00:00", timeout=WAIT_MS)
    panel.step_slice(1)
    rig.qtbot.waitUntil(lambda: rig.c.spec.index[0] == 2, timeout=WAIT_MS)
    assert bar.rows[0].index == 2
    # Swap Row and Column Dimensions keeps the bar in step
    spec = rig.c.spec
    panel.swap_dims()
    assert rig.c.spec == spec.swapped()
    assert bar.spec == spec.swapped()


def test_swap_dims_of_a_matrix_without_a_slice_bar(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/layouts/contiguous")
    assert panel.slicebar is None
    spec = rig.c.spec
    panel.swap_dims()
    assert rig.c.spec == spec.swapped()
    assert rig.c.spec.transposed
    rig.settle()
    # grid cell (row r, column c) is dataset element [c, r] now
    values = plain(zoo, "/layouts/contiguous", (0, slice(5, 7)))
    assert rig.texts(0, 5, 7) == [repr(float(v)) for v in values]


def test_copy_code_follows_the_selection(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    fid = rig.file(zoo)
    panel = rig.panel
    panel.show_dataset(fid, "/layouts/contiguous")
    assert panel.copy_code() is None  # before the dataset opened
    rig.wait_open()
    selections: list[Any] = []
    panel.selectionChanged.connect(selections.append)
    rig.c.selection.click(2, 3)
    rig.c.selection.shift_click(4, 5)
    assert selections
    assert selections[-1].rows == (2, 5)
    assert selections[-1].cols == (3, 6)
    code = panel.copy_code()
    assert code is not None
    assert "[2:5, 3:6]" in code
    panel.clear()
    assert selections[-1] is None


def test_focus_select_all_and_reference_relay(
    make_rig: Callable[..., Rig], zoo: Path, qtbot: QtBot
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/obj_refs")
    panel.grid.focus_cells()
    assert panel.has_focus_within()
    panel.open_goto()
    assert not panel.has_focus_within()  # the go bar's field is not the grid
    QTest.keyClick(panel.gobar.field, Qt.Key.Key_Escape)
    assert panel.has_focus_within()
    panel.select_all()
    assert rig.c.selection.count() == rig.c.rows.count
    rig.qtbot.waitUntil(lambda: rig.c.reference(0, 0) is not None, timeout=WAIT_MS)
    rig.c.selection.click(0, 0)
    with qtbot.waitSignal(panel.referenceActivated, timeout=WAIT_MS) as signal:
        QTest.keyClick(panel.grid.cells, Qt.Key.Key_Return)
    assert signal.args is not None
    assert signal.args[0][1] == "/dtypes/int32"


def test_a_file_deleted_on_disk_shows_the_presenters_state(
    make_rig: Callable[..., Rig], tmp_path: Path
) -> None:
    """The open file's path names no file any more (deleted; on Windows, which refuses to delete
    an open file, the folder link on its path removed): the grid shows the gone state."""
    path = vanishing_folder(tmp_path) / "gone.h5"
    with allow_direct_reads(), h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(100.0))
    rig = make_rig()
    fid = rig.file(path)
    panel = rig.show(fid, "/x")
    assert rig.texts(0, 0, 2) == ["0.0", "1.0"]
    make_gone(path)
    rig.browse.check_files()
    rig.qtbot.waitUntil(lambda: rig.c.phase == "error", timeout=WAIT_MS)
    es = panel.state.error_state
    assert es.title() == "'gone.h5' is no longer there"
    assert [b.text() for b in es.action_buttons()] == ["Close File"]
    assert len(rig.c.store) == 0  # the stored cells may be stale: dropped
    es.action_buttons()[0].click()
    rig.qtbot.waitUntil(lambda: panel.current() is None, timeout=WAIT_MS)
    assert rig.browse.file_info(fid) is None


def test_a_file_state_change_reopens_the_view(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """``fileStateChanged`` "changed"/"gone" for the view's file: GridService drops the
    view's work and the panel re-opens it under a new epoch (else its requests were stale)."""
    rig = make_rig()
    fid = rig.file(zoo)
    rig.show(fid, "/dtypes/float64")
    c = rig.c
    epoch = c.epoch
    assert epoch is not None
    rig.browse.fileStateChanged.emit(FileStateEvent(fid, "unreachable", None))
    assert c.epoch == epoch  # not a change of the file
    rig.browse.fileStateChanged.emit(FileStateEvent(fid, "changed", None))
    rig.qtbot.waitUntil(lambda: c.epoch is not None and c.epoch[1] == epoch[1] + 1, timeout=WAIT_MS)
    rig.settle()
    assert rig.texts(0, 0, 1)[0] == repr(float(plain(zoo, "/dtypes/float64", 0)))


def test_popover_refused_by_the_budget_offers_a_raise(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """At 32 MiB the 1 MiB value's text does not fit ``decoded_strings``: the popover shows
    the refusal with the temporary raise, and the raise reads it."""
    rig = make_rig(budget_mib=32)
    panel = rig.show(rig.file(zoo), "/dtypes/long_text")
    panel.grid.valueRequested.emit((0, 0))
    rig.qtbot.waitUntil(lambda: panel.popup.error() is not None, timeout=WAIT_MS)
    es = panel.popup.state.error_state
    assert es.title() == "Not enough memory budget"
    (button,) = es.action_buttons()
    assert button.text().startswith("Read with a temporary ")
    button.click()
    rig.qtbot.waitUntil(lambda: panel.popup.value() is not None, timeout=WAIT_MS)
    assert panel.popup.text().startswith("long text ✓ 日本語")
    panel.popup.close()


def test_compound_2d_slice_bar_and_play(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/shapes/compound_2d")
    bar = panel.slicebar
    assert bar is not None
    assert list(bar.rows) == [1]
    assert bar.picker is not None
    assert bar.picker.columns is None
    assert [rig.c.header(i)[0] for i in range(3)] == ["a", "b", "c"]
    assert rig.texts(0, 0, 3) == ["0", "10", "20"]  # a = row·10 + col at col 0

    def playing() -> bool:  # read afresh (mypy narrows a property across statements)
        return panel.playing

    assert not playing()
    panel.set_playing(True)
    assert playing()
    rig.qtbot.waitUntil(lambda: not playing(), timeout=WAIT_MS)  # stops at index 3
    spec = rig.c.spec
    assert spec is not None
    assert spec.index[1] == 3
    rig.settle()
    assert rig.texts(0, 0, 3) == ["3", "13", "23"]
    panel.step_slice(-1)
    rig.qtbot.waitUntil(lambda: rig.c.spec.index[1] == 2, timeout=WAIT_MS)
    rig.settle()
    assert rig.texts(0, 0, 3) == ["2", "12", "22"]


def test_ten_billion_rows_and_a_million_columns(make_rig: Callable[..., Rig], huge: Path) -> None:
    """``/grid_1e10x1e6``: the last cell by Ctrl+End, the go bar's clamp and the copy banner of
    a selection wider than 100,000 columns. Rows and columns stay Python ints."""
    rig = make_rig()
    panel = rig.show(rig.file(huge), "/grid_1e10x1e6")
    c = rig.c
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_End, Qt.KeyboardModifier.ControlModifier)
    assert c.selection.current == (9_999_999_999, 999_999)
    assert panel.position_text() == (
        "Row 9,999,999,999 of 0–9,999,999,999 · Column 999,999 of 0–999,999"
    )
    rig.settle()
    assert rig.texts(999_999, 9_999_999_999, 10_000_000_000) == ["9999999999999999"]
    panel.open_goto("1e11")
    assert panel.gobar.preview_text() == (
        "Row 9,999,999,999 — Past the end: goes to the last row, 9,999,999,999."
    )
    QTest.keyClick(panel.gobar.field, Qt.Key.Key_Return)
    assert c.selection.current[0] == 9_999_999_999
    assert panel.grid.cells.hasFocus()
    panel.select_all()
    assert panel.position_text().endswith(
        "Selected 10,000,000,000 × 1,000,000 (10,000,000,000,000,000 cells)"
    )
    panel.copy(headers=False)
    banner = panel.late_banner("copy")
    assert banner is not None
    assert banner.message() == (
        "This selection has 10,000,000,000,000,000 cells. Copy is limited to 100,000 cells."
    )
    assert [b.text() for b in banner.buttons()] == [
        "Copy First 100,000 Columns",
        "Export Selection…",
    ]
    rig.notices.clear()
    started = time.monotonic()
    banner.buttons()[0].click()
    rig.qtbot.waitUntil(lambda: bool(rig.notices), timeout=WAIT_MS)
    copied_ms = (time.monotonic() - started) * 1e3
    assert rig.notices[-1] == "Copied 1 × 100,000 cells."
    # 8.5: a 100,000-cell copy is on the clipboard within 2 s (one formatting call per
    # column made this one row a 32 s I/O task before the wave-3a fix of grid_jobs)
    assert copied_ms <= limit(2_000, 10_000), copied_ms
    (line,) = QGuiApplication.clipboard().text().split("\n")
    fields = line.split("\t")
    assert len(fields) == 100_000
    assert fields[:2] == ["0", "1"]


def test_a_slice_change_closes_the_popover(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/netcdf/temperature")
    # its cells have no text before the worker has sent the attributes that say how to show them
    rig.qtbot.waitUntil(lambda: rig.c.cell_flags(0, 0) is not None, timeout=WAIT_MS)
    panel.grid.focus_cells()
    QTest.keyClick(panel.grid.cells, Qt.Key.Key_Space)
    assert panel.popup.isVisible()
    held = rig.ui_budget.used(DECODED_STRINGS)
    panel.step_slice(1)
    rig.qtbot.waitUntil(lambda: not panel.popup.isVisible(), timeout=WAIT_MS)
    assert rig.ui_budget.used(DECODED_STRINGS) < held  # its value was released


def test_release_while_a_read_is_in_flight(make_rig: Callable[..., Rig], huge: Path) -> None:
    """Closing while the I/O thread decodes a 128 MiB chunk: nothing is left reserved once
    its result arrives (and is dropped)."""
    rig = make_rig()
    panel = rig.panel
    panel.show_dataset(rig.file(huge), "/bigchunk_128m")
    rig.wait_open()
    rig.qtbot.waitUntil(lambda: bool(rig.c.in_flight), timeout=WAIT_MS)
    panel.release()
    assert rig.c.phase == "idle"
    assert panel.current() is None
    assert panel.late_kinds() == []
    rig.qtbot.waitUntil(lambda: rig.budget.used(READ_SCRATCH) == 0, timeout=WAIT_MS)
    panel.show_dataset(rig.file(huge), "/sparse")  # usable again after release()
    rig.wait_open()
    rig.settle()
    assert rig.texts(0, 0, 1)[0] is not None


def test_show_full_value_of_a_scalar(make_rig: Callable[..., Rig], tmp_path: Path) -> None:
    path = tmp_path / "scalar.h5"
    text = "scalar " + "0123456789" * 50  # 507 characters: cut in the card
    with allow_direct_reads(), h5py.File(path, "w") as f:
        f.create_dataset("s", data=text, dtype=h5py.string_dtype("utf-8"))
    rig = make_rig()
    panel = rig.show(rig.file(path), "/s")
    rig.qtbot.waitUntil(panel.card.has_value, timeout=WAIT_MS)
    assert panel.card.full_button.isVisible()
    panel.card.full_button.click()
    assert panel.popup.isVisible()
    rig.qtbot.waitUntil(lambda: panel.popup.value() is not None, timeout=WAIT_MS)
    assert panel.popup.text() == text
    panel.popup.close()


def test_a_value_after_the_popover_closed_is_released(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/long_text")
    # The grid caches its texts as it paints, on the same account (TextCache): paint first, or
    # a first paint during the wait below adds them (CI run 11 on Windows: 946 B).
    panel.grid.cells.viewport().repaint()
    assert rig.c.text_cache.nbytes > 0
    base = rig.budget.used(DECODED_STRINGS)
    # the worker answers on a later event-loop pass (FakeWorker "deferred")
    with rig.qtbot.waitSignal(rig.service.cellReady, timeout=WAIT_MS):
        panel.grid.valueRequested.emit((0, 0))
        assert panel.popup.isVisible()
        panel.popup.close()
    assert any(r.op == WOp.READ_CELL for r in rig.worker.requests)
    assert panel.popup.value() is None
    assert rig.budget.used(DECODED_STRINGS) == base


def test_grid_state_restores_slider_indices_and_dimensions(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig()
    fid = rig.file(zoo)
    panel = rig.show(fid, "/shapes/six_d")
    bar = panel.slicebar
    assert bar is not None
    first = next(iter(bar.rows))
    bar.rows[first].move_to(1)  # a user change: through the throttle to the controller
    rig.qtbot.waitUntil(
        lambda: rig.c.spec is not None and rig.c.spec.index[first] == 1, timeout=WAIT_MS
    )
    spec = rig.c.spec
    assert spec is not None
    panel.swap_dims()
    swapped = rig.c.spec
    assert swapped == spec.swapped()
    rig.settle()
    rig.show(fid, "/dtypes/float64")
    rig.show(fid, "/shapes/six_d")
    assert rig.c.spec == swapped
    bar = panel.slicebar
    assert bar is not None
    assert bar.spec == swapped
    assert bar.rows[first].index == 1


# =================================================================================== linked cursor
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


@pytest.mark.parametrize("shown", [True, False], ids=["shown", "hidden"])
def test_show_point_goes_to_a_plotted_row(
    make_rig: Callable[..., Rig], huge: Path, shown: bool
) -> None:
    """M4 4.5.3 [UX7]: ``show_point`` makes the row current (centred) and its cell alone
    selected, shown or hidden, in at most ``ui_limit(5)`` ms (median of 7 with the collector
    frozen, rule 44); ``logical`` None keeps the current column; rows above 2^31 stay Python
    ints."""
    rig = make_rig()
    panel = rig.show(rig.file(huge), "/grid_1e10x1e6")
    c = rig.c
    if not shown:
        panel.hide()
    assert panel.show_point((9_999_999_999, 0), 999_999) is True
    assert c.selection.current == (9_999_999_999, 999_999)
    assert c.selection.ranges == [CellRange(9_999_999_999, 10**10, 999_999, 10**6)]
    assert panel.show_point((4_999_999_999, 123), None) is True  # the column is kept
    assert c.selection.current == (4_999_999_999, 999_999)
    r0, r1 = c.rows.visible_range()
    assert r0 < 4_999_999_999 < r1
    assert type(c.selection.current[0]) is int
    rows = iter(range(1_000_000_007, 10**10, 997_000_001))
    median, worst = _timed(lambda: panel.show_point((next(rows), 0), 77))
    assert median <= ui_limit(5), (median, worst)
    assert c.selection.current[1] == 77
    assert panel.position_text().startswith(f"Row {c.selection.current[0]:,} of")
    rig.settle()


def test_show_point_sets_the_sliders_of_an_nd_dataset(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """N-D: the sliders move to the point's index on every other dimension, then the row of
    the row dimension becomes current; its cells read the plotted slice."""
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/shapes/five_d")  # (3, 4, 5, 6, 7): rows 3, columns 4
    spec = rig.c.spec
    assert spec is not None
    assert (spec.row_dim, spec.col_dim, spec.sliders) == (3, 4, (0, 1, 2))
    assert panel.show_point((2, 3, 4, 5, 0), 6) is True
    spec = rig.c.spec
    assert spec is not None
    assert spec.index == (2, 3, 4, 0, 0)
    assert panel.slicebar is not None
    assert {d: row.index for d, row in panel.slicebar.rows.items()} == {0: 2, 1: 3, 2: 4}
    assert rig.c.selection.current == (5, 6)
    rig.settle()
    expected = plain(zoo, "/shapes/five_d", (2, 3, 4, slice(4, 6), 6))
    assert rig.texts(6, 4, 6) == [str(int(v)) for v in expected]
    # the same slice: no slice change, only the row
    assert panel.show_point((2, 3, 4, 1, 0), None) is True
    assert rig.c.selection.current == (1, 6)
    assert rig.c.spec == spec
    # a point whose index does not fit the dataset changes nothing
    assert panel.show_point((1, 1), 0) is False
    assert rig.c.selection.current == (1, 6)


def test_show_point_makes_the_plotted_field_current(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/shapes/compound_2d")  # fields a, b, c (S8)
    spec = rig.c.spec
    assert spec is not None
    assert panel.show_point((640, 2), 1) is True
    spec = rig.c.spec
    assert spec is not None
    assert spec.index[spec.sliders[0]] == 2
    assert rig.c.selection.current == (640, 1)
    assert rig.c.selection.ranges == [CellRange(640, 641, 1, 2)]
    rig.c.layout.move(1, 2)  # field b moved after c: the logical column is found
    assert panel.show_point((10, 2), 1) is True
    assert rig.c.selection.current == (10, 2)


def test_show_point_before_the_dataset_is_ready_leaves_it_pending(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    """Not shown, opening, empty or a scalar: False, and nothing changes (the caller keeps
    a pending target)."""
    rig = make_rig()
    panel = rig.panel
    assert panel.show_point((3,), 0) is False  # nothing shown
    fid = rig.file(zoo)
    panel.show_dataset(fid, "/layouts/contiguous")
    assert rig.c.phase == "opening"
    assert panel.show_point((3, 4), 0) is False
    rig.wait_open()
    assert panel.show_point((3, 4), 0) is True
    rig.show(fid, "/shapes/scalar_f8")
    assert panel.show_point((), None) is False
    rig.show(fid, "/shapes/zero_1d")
    assert panel.show_point((0,), None) is False
    panel.clear()
    assert panel.show_point((0, 0), 0) is False


def test_pending_column_makes_the_plotted_field_current_on_open(
    make_rig: Callable[..., Rig], huge: Path, zoo: Path, fixtures: FixtureStore
) -> None:
    """M4 4.5.3, 4.5.5 [UX7]: a pending point (``pending_bbox`` of its one cell plus
    ``pending_column``) opens the grid at that row with the plotted field current and only
    that cell selected; ``pending_column`` alone keeps the restored row; a dataset already
    shown applies it at once."""
    rig = make_rig()
    fid = rig.file(zoo)
    panel = rig.show(
        fid, "/shapes/compound_2d", pending_bbox=((700, 701), (3, 4)), pending_column=1
    )
    c = rig.c
    spec = c.spec
    assert spec is not None
    assert spec.index[spec.sliders[0]] == 3
    assert c.selection.current == (700, 1)
    assert c.selection.ranges == [CellRange(700, 701, 1, 2)]
    assert panel.position_text().startswith("Row 700 of")
    # shown already: applied at once, no new open
    rig.show(fid, "/shapes/compound_2d", pending_bbox=((20, 21), (3, 4)), pending_column=0)
    assert c.selection.current == (20, 0)
    # pending_column alone: the restored row, that column
    hid = rig.file(huge)
    rig.show(hid, "/sparse")
    c.goto(GotoTarget(300, 7))
    rig.show(fid, "/dtypes/float64")
    rig.show(hid, "/sparse", pending_column=12)
    assert c.selection.current == (300, 12)
    # a 1-D compound: the field of the plotted point
    table = rig.file(fixtures.path("big_table", "big_table.h5"))
    rig.show(table, "/table", pending_bbox=((131_072, 131_073),), pending_column=6)
    assert c.selection.current == (131_072, 6)
    assert c.header(6)[0] == "ts"


# =================================================================== M5a: export and statistics
def test_the_copy_banner_offers_export_selection(make_rig: Callable[..., Rig], huge: Path) -> None:
    """M5a 4.5 #4, 5.3: the copy-limit banner keeps its text and gains "Export Selection…",
    which asks the window for the export dialog (``exportRequested("selection")``) and leaves
    the strip; the grid's cells keep their place."""
    rig = make_rig()
    panel = rig.show(rig.file(huge), "/sparse")
    c = rig.c
    scopes: list[str] = []
    panel.exportRequested.connect(scopes.append)
    c.selection.click(0, 0)
    c.selection.shift_click(9_090, 10)
    panel.copy(headers=True)
    banner = panel.late_banner("copy")
    assert banner is not None
    assert banner.message() == COPY_LIMIT_TEXT.format(n=100_001)
    assert [b.text() for b in banner.buttons()][1] == EXPORT_SELECTION_TEXT == "Export Selection…"
    rig.qtbot.waitUntil(lambda: panel.late_strip.height() > 0, timeout=WAIT_MS)
    top = cells_top_left(panel)
    banner.buttons()[1].click()
    assert scopes == ["selection"]
    assert panel.late_banner("copy") is None
    assert cells_top_left(panel) == top
    assert not rig.notices  # nothing was copied
    assert c.selection.ranges == [CellRange(0, 9_091, 0, 11)]  # the selection stays for it


def test_the_stats_pane_sits_below_the_grid(
    make_rig: Callable[..., Rig], zoo: Path, settings: Settings
) -> None:
    """M5a 4.5 #4, 7 #17: ``stats_host()`` is a vertical splitter, the grid first; the
    window's pane added below shows and hides with ``set_stats_visible`` (sizes of
    ``grid/stats_sizes`` the first time), the grid giving up height at its bottom only;
    dragging the handle saves the sizes; the pane moves with the panel."""
    settings.set_stats_sizes(500, 200)
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/layouts/contiguous")
    splitter = panel.stats_host()
    assert splitter is panel.stats_splitter
    assert splitter.orientation() == Qt.Orientation.Vertical
    assert splitter.widget(0) is panel.grid_area
    assert panel.grid_area.isAncestorOf(panel.grid)
    assert not panel.stats_visible()
    assert panel.stats_sizes() == (500, 200)
    pane = QWidget()
    pane.setObjectName("statsPane")
    splitter.addWidget(pane)
    assert pane.parent() is splitter
    rig.qtbot.waitUntil(pane.isHidden, timeout=WAIT_MS)  # added while off: hidden
    assert pane.minimumHeight() > 0
    panel.set_stats_visible(False)
    assert pane.isHidden()
    rects, top = visible_rects(panel), cells_top_left(panel)
    rig.qtbot.waitUntil(lambda: bool(rects), timeout=WAIT_MS)
    panel.set_stats_visible(True)
    assert panel.stats_visible()
    rig.qtbot.waitUntil(lambda: pane.isVisible() and pane.height() > 0, timeout=WAIT_MS)
    rig.qtbot.waitUntil(  # laid out: the two parts and the handle fill the splitter
        lambda: sum(splitter.sizes()) + splitter.handleWidth() == splitter.height(),
        timeout=WAIT_MS,
    )
    grid_h, pane_h = splitter.sizes()
    assert pane_h == 200  # the saved pane height; the grid takes the rest (stretch)
    assert grid_h + pane_h + splitter.handleWidth() == splitter.height()
    assert cells_top_left(panel) == top
    assert panel.grid_area.height() + pane.height() < HEIGHT
    rig.qtbot.waitUntil(lambda: panel.stats_sizes() == (grid_h, pane_h), timeout=WAIT_MS)
    splitter.moveSplitter(grid_h - 40, 1)  # the user drags the handle up
    sizes = splitter.sizes()
    assert sizes[1] > pane_h
    assert settings.stats_sizes() == (sizes[0], sizes[1])
    panel.set_stats_visible(False)
    rig.qtbot.waitUntil(lambda: not pane.isVisible(), timeout=WAIT_MS)
    assert not panel.stats_visible()
    assert panel.stats_sizes() == settings.stats_sizes()
    splitter.moveSplitter(10, 1)  # hidden: nothing is saved
    assert settings.stats_sizes() == (sizes[0], sizes[1])
    panel.set_stats_visible(True)  # shown again: the size the user left, not the saved one
    rig.qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    assert cells_top_left(panel) == top


# =================================================================================== Milestone 5b
def test_prefetch_screens_start_from_the_setting_and_follow_it(
    make_rig: Callable[..., Rig], settings: Settings
) -> None:
    """Settings > Data > Prefetch (3.5.4): the panel starts with ``grid/prefetch_screens`` and
    ``set_prefetch_screens`` passes a new value to its controller; another value is refused."""
    settings.set_prefetch_screens(4)
    rig = make_rig()
    assert rig.panel.prefetch_screens() == 4
    assert rig.c.prefetch_screens == 4
    rig.panel.set_prefetch_screens(0)
    assert rig.c.prefetch_screens == 0
    with pytest.raises(ValueError, match="Choose Off"):
        rig.panel.set_prefetch_screens(3)
    assert rig.panel.prefetch_screens() == 0


def test_late_row_labels_show_a_label_column(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """``/netcdf_dsg/pressure`` (a variable-length ``coordinates``): the panel listens to the
    port's ``rowLabelsReady`` and applies it (3.6.5): the label column appears beside the index
    with ``lat``'s values, without a re-open; ``apply_row_labels`` of the same labels again
    changes nothing."""
    rig = make_rig()
    labels_seen: list[Any] = []
    rig.service.rowLabelsReady.connect(labels_seen.append)
    opens: list[Any] = []
    rig.service.opened.connect(opens.append)
    panel = rig.show(rig.file(zoo), "/netcdf_dsg/pressure")
    rig.qtbot.waitUntil(lambda: bool(labels_seen), timeout=WAIT_MS)
    grid = panel.grid
    rig.qtbot.waitUntil(grid.labels.isVisible, timeout=WAIT_MS)
    rig.settle()
    assert len(opens) == 1  # no re-open
    with allow_direct_reads(), h5py.File(zoo, "r") as f:
        lat = f["/netcdf_dsg/lat"][0:2]
    shown = rig.c.row_labels(0, 2)
    assert shown is not None
    assert shown.texts == [repr(float(v)) for v in lat]
    assert grid.labels.accessibleName() == "Row labels: lat"
    version = rig.c._scales_version
    panel.apply_row_labels(labels_seen[-1])
    assert rig.c._scales_version == version

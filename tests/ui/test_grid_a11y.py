"""``WindowA11yModel``: the visible window as an accessible table (M3 contract 4.4.5, 8.2) [GR11].

The model sits on the ``QTableView`` cells shell of ``test_grid_paint.GridHarness`` (configured as
``parts.CellView``) and reads a local fake controller (the painter's ``CellSource`` plus the
controller's cell queries), never W2-D's controller. Offscreen ``QAccessible.isActive()`` is
False, so Qt does not drop the accessible table's cached cells on a model reset (it does when a
screen reader is active); the tests therefore read a fresh interface after each sync.
"""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from typing import Any

import pytest
from PySide6.QtCore import QModelIndex, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QAccessible, QAccessibleInterface, QWheelEvent
from PySide6.QtTest import QAbstractItemModelTester
from PySide6.QtWidgets import QAbstractItemView, QApplication, QTableView

from tests.ui.test_grid_paint import GridHarness, TextSource, dispose, new_harness
from tinyh5.core.scrollmap import Axis
from tinyh5.services.cells import F_NUM, F_TRUNC, LINK, NORMAL
from tinyh5.services.gridgeom import CellRange, ColumnCells, Selection64
from tinyh5.ui.grid.a11y import (
    LOADING_TEXT,
    SETTLE_MS,
    WINDOW_ROWS_MAX,
    A11ySource,
    WindowA11yModel,
)

pytestmark = pytest.mark.gui

#: /contig_200g's row count: the last rows have 11-digit grouped numbers.
NROWS = 26_843_545_600
NCOLS = 5_000
COL_PX = 96
LINK_COLUMN = 3
LOADING_COLUMN = 4


def _cell(row: int, logical: int) -> tuple[str | None, int]:
    if logical == LOADING_COLUMN:
        return None, NORMAL
    if logical == LINK_COLUMN:
        return "→ /dtypes/int32", LINK
    if logical == 2 and row % 2:
        return "a long text…", NORMAL | F_TRUNC
    return f"{row % 1000}.{logical}", F_NUM


class FakeController:
    """The parts of ``GridController`` the window model reads (4.4.4), over the harness."""

    def __init__(self, grid: GridHarness, source: TextSource) -> None:
        self.grid, self.source = grid, source
        self.calls = 0

    @property
    def rows(self) -> Axis:
        return self.grid.rows

    @property
    def selection(self) -> Selection64:
        return self.grid.selection

    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:
        self.calls += 1
        return self.source.column_cells(visual, logical, r0, r1)

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:
        return self.source.row_labels(r0, r1)

    def header(self, logical: int) -> tuple[str | None, str]:
        return self.source.header(logical)

    def corner_text(self) -> str:
        return self.source.corner_text()

    def cell_flags(self, row: int, logical: int) -> int | None:
        text, style = _cell(row, logical)
        return None if text is None else style

    def reference(
        self,
        row: int,  # noqa: ARG002 - every row of the link column holds the same reference
        logical: int,
    ) -> tuple[int, str, tuple[tuple[int, int], ...] | None] | None:
        return (1, "/dtypes/int32", None) if logical == LINK_COLUMN else None


def _headers(logical: int) -> tuple[str | None, str]:
    if logical == 1:
        return None, "int32"  # its column-scale tile is loading
    return f"col {logical:,}", "float64"


class Env:
    def __init__(self, grid: GridHarness, controller: FakeController, model: WindowA11yModel):
        self.grid, self.controller, self.model = grid, controller, model

    def window(self) -> tuple[int, int, Sequence[tuple[int, int, int, int]]]:
        g = self.grid
        nrows = g.cells.viewport().height() // g.rows.item_px + 2
        return g.rows.first_item, nrows, g.visible_columns()

    def sync(self) -> None:
        self.model.sync(*self.window())


@pytest.fixture
def env(qtbot: Any, icons_theme: Any) -> Any:
    source = TextSource(_cell, headers=_headers, right=lambda lg: lg not in (2, LINK_COLUMN))
    grid = new_harness(
        source, icons_theme.theme, nrows=NROWS, ncols=NCOLS, col_px=COL_PX, size=(700, 420)
    )
    qtbot.waitExposed(grid)
    qtbot.waitUntil(lambda: bool(grid.cells.paints) and grid.rows.view_px > 0, timeout=10_000)
    controller = FakeController(grid, source)
    a11y: A11ySource = controller  # the fake satisfies the model's protocol (mypy)
    model = WindowA11yModel(a11y)
    model.attach(grid.cells)
    e = Env(grid, controller, model)
    model.set_window_provider(e.window)
    grid.scrolled.append(model.schedule)
    yield e
    model.cancel()
    dispose(grid)


def fresh(view: QTableView) -> QAccessibleInterface:
    """The view's accessible table built anew (offscreen nothing invalidates the cached one)."""
    old = QAccessible.queryAccessibleInterface(view)
    QAccessible.deleteAccessibleInterface(QAccessible.uniqueId(old))
    return QAccessible.queryAccessibleInterface(view)


def child(iface: QAccessibleInterface, row: int, column: int, ncols: int) -> QAccessibleInterface:
    """Window cell (row, column); row -1 is the column header row, column -1 the row header."""
    return iface.child((row + 1) * (ncols + 1) + column + 1)


def sentinel(qtbot: Any, ms: int) -> None:
    """Let the event loop run ``ms`` (a timer that must fire: whatever was posted runs first)."""
    fired: list[bool] = []
    QTimer.singleShot(ms, lambda: fired.append(True))
    qtbot.waitUntil(lambda: bool(fired), timeout=10_000)


def test_window_is_a_table_with_64_bit_row_headers(qtbot: Any, env: Env) -> None:
    grid, model = env.grid, env.model
    grid.jump(26_843_545_550)
    env.sync()
    first, nrows, cols = env.window()
    assert model.first_row == 26_843_545_550 == first
    assert model.rowCount() == min(nrows, NROWS - first)
    assert model.columnCount() == len(cols)
    assert model.rowCount() < 64  # never 64-bit
    assert model.columnCount() < 64
    iface = fresh(grid.cells)
    assert iface.role() == QAccessible.Role.Table
    n, m = model.rowCount(), model.columnCount()
    assert iface.childCount() == (n + 1) * (m + 1)  # window rows × columns plus headers
    assert child(iface, 0, -1, m).text(QAccessible.Text.Name) == "26,843,545,550"
    assert child(iface, n - 1, -1, m).text(QAccessible.Text.Name) == f"{first + n - 1:,}"
    assert child(iface, -1, 0, m).text(QAccessible.Text.Name) == "col 0\nfloat64"
    assert child(iface, -1, 1, m).text(QAccessible.Text.Name) == f"{LOADING_TEXT}\nint32"
    # cell names are the cell texts; placeholders read "Loading"
    assert child(iface, 0, 0, m).text(QAccessible.Text.Name) == f"{first % 1000}.0"
    assert child(iface, 0, LOADING_COLUMN, m).text(QAccessible.Text.Name) == LOADING_TEXT
    assert child(iface, 0, LINK_COLUMN, m).text(QAccessible.Text.Name) == "→ /dtypes/int32"
    # descriptions: the type, then truncated / link / not loaded
    desc = QAccessible.Text.Description
    assert child(iface, 0, 0, m).text(desc) == "float64"
    assert child(iface, 0, LOADING_COLUMN, m).text(desc) == "float64, not loaded"
    assert child(iface, 0, LINK_COLUMN, m).text(desc) == "float64, link to /dtypes/int32"
    odd = 1 if (first + 1) % 2 else 0
    assert child(iface, odd, 2, m).text(desc) == "float64, truncated"
    assert child(iface, 0, 1, m).text(desc) == "int32"


def test_roles_and_header_data(env: Env) -> None:
    model = env.model
    env.grid.jump(1_000)
    env.sync()
    idx = model.index(0, 0)
    assert model.data(idx, Qt.ItemDataRole.DisplayRole) == "0.0"
    assert model.data(idx, Qt.ItemDataRole.AccessibleTextRole) == "0.0"
    for role in (
        Qt.ItemDataRole.ToolTipRole,
        Qt.ItemDataRole.EditRole,
        Qt.ItemDataRole.DecorationRole,
        Qt.ItemDataRole.TextAlignmentRole,
        Qt.ItemDataRole.SizeHintRole,
    ):
        assert model.data(idx, role) is None  # no other role
    assert model.data(model.index(0, LOADING_COLUMN)) == LOADING_TEXT
    assert model.data(QModelIndex()) is None
    assert model.headerData(0, Qt.Orientation.Vertical) == "1,000"
    assert model.headerData(10_000, Qt.Orientation.Vertical) is None
    assert model.headerData(0, Qt.Orientation.Horizontal) == "col 0\nfloat64"
    assert model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole) is None
    assert model.flags(idx) & Qt.ItemFlag.ItemIsSelectable
    assert model.flags(QModelIndex()) == Qt.ItemFlag.NoItemFlags
    assert model.rowCount(idx) == 0
    assert model.columnCount(idx) == 0
    # data() has no side effect beyond the text-cache read of the one cell
    calls = env.controller.calls
    for _ in range(1_000):
        model.data(idx, Qt.ItemDataRole.DisplayRole)
    assert env.controller.calls == calls + 1_000


def test_sync_does_not_repaint_the_cells(qtbot: Any, env: Env) -> None:
    grid, model = env.grid, env.model
    grid.jump(5_000_000_000)
    qtbot.waitUntil(lambda: model.sync_count >= 1, timeout=10_000)  # the settle after the jump
    sentinel(qtbot, 50)
    painted = len(grid.cells.paints)
    grid.layout_.set_width(grid.visible_columns()[1][1], 150)  # a section size changes too
    for _ in range(3):
        env.sync()
    sentinel(qtbot, 60)
    assert len(grid.cells.paints) == painted  # 0 paint events from a sync (setAttribute) [V5]
    assert not grid.cells.viewport().testAttribute(Qt.WidgetAttribute.WA_UpdatesDisabled)
    # control: the same reset without the attribute does repaint (the test can see paints)
    model.beginResetModel()
    model.endResetModel()
    qtbot.waitUntil(lambda: len(grid.cells.paints) > painted, timeout=10_000)


def test_wheel_storm_syncs_once_after_settling(qtbot: Any, env: Env) -> None:
    grid, model = env.grid, env.model
    grid.jump(NROWS // 2)
    qtbot.waitUntil(lambda: model.sync_count >= 1, timeout=10_000)
    sentinel(qtbot, SETTLE_MS + 50)
    before = model.sync_count
    vp = grid.cells.viewport()
    sent: list[float] = []
    syncs_during: list[int] = []
    timer = QTimer()
    timer.setInterval(8)

    def send() -> None:
        if len(sent) >= 60:
            timer.stop()
            return
        syncs_during.append(model.sync_count - before)
        ev = QWheelEvent(
            QPointF(50, 50),
            QPointF(vp.mapToGlobal(QPoint(50, 50))),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        sent.append(time.perf_counter())
        QApplication.sendEvent(vp, ev)

    timer.timeout.connect(send)
    timer.start()
    qtbot.waitUntil(lambda: len(sent) >= 60 and not timer.isActive(), timeout=10_000)
    assert model.sync_count == before  # 0 syncs during the 60 wheel events
    assert set(syncs_during) == {0}
    qtbot.waitUntil(lambda: model.sync_count > before, timeout=10_000)
    settled_after_ms = (time.perf_counter() - sent[-1]) * 1000.0
    assert settled_after_ms >= SETTLE_MS * 0.9  # a coarse timer may fire up to 5 % early
    sentinel(qtbot, 2 * SETTLE_MS)
    assert model.sync_count == before + 1  # exactly 1 sync, about 100 ms after
    assert model.first_row == grid.rows.first_item == NROWS // 2 + 3 * 60


def test_rects_current_cell_and_selection_are_mirrored(qtbot: Any, env: Env) -> None:
    grid, model = env.grid, env.model
    view = grid.cells
    grid.rows.set_offset(1_000_000 * grid.rows.item_px + 9)  # a sub-row shift
    grid.cols.set_offset(COL_PX * 7 + 30)  # the first column partly hidden
    first = grid.rows.first_item
    sel = grid.selection
    sel.click(first + 2, 8)
    sel.shift_click(first + 4, 10)  # 3 × 3 cells
    sel.ctrl_click(first + 6, 9)  # a second range, one cell: now current
    sel.ranges.append(CellRange(0, 2, 0, NCOLS))  # a range outside the window
    env.sync()
    cols = model.columns
    assert cols[0][0] == 7
    # every accessible cell rect is the painted cell rect
    for i in (0, 3, model.rowCount() - 1):
        for j in (0, 2, model.columnCount() - 1):
            v = cols[j][0]
            assert view.visualRect(model.index(i, j)) == grid.cell_rect(first + i, v), (i, j)
    sm = view.selectionModel()
    assert sm.currentIndex() == model.index(6, 9 - 7)
    picked = {(ix.row(), ix.column()) for ix in sm.selectedIndexes()}
    want = {(r, c - 7) for r in range(2, 5) for c in range(8, 11)} | {(6, 2)}
    assert picked == want
    iface = fresh(view)
    m = model.columnCount()
    assert child(iface, 3, 2, m).tableCellInterface().isSelected()
    assert not child(iface, 0, 0, m).tableCellInterface().isSelected()
    # the current cell scrolled out of the window: no current index
    grid.jump(5)
    env.sync()
    assert not sm.currentIndex().isValid()
    assert sm.selectedIndexes() == []


def test_model_tester_on_small_windows(qtbot: Any, env: Env) -> None:
    """``QAbstractItemModelTester`` (Warning mode: a failure is a Qt warning, which fails the
    test) over 30 window moves of at most 1,000 cells [TS14]."""
    model = env.model
    tester = QAbstractItemModelTester(model, QAbstractItemModelTester.FailureReportingMode.Warning)
    rnd = random.Random(30)
    grid = env.grid
    for _ in range(30):
        row = rnd.randrange(0, NROWS)
        nrows = rnd.randrange(0, 40)
        start = rnd.randrange(0, NCOLS - 30)
        ncols = rnd.randrange(0, 25)
        cols = [(v, v, (v - start) * COL_PX, COL_PX) for v in range(start, start + ncols)]
        assert nrows * ncols <= 1_000
        grid.rows.set_offset(row * grid.rows.item_px)
        model.sync(row, nrows, cols)
        assert model.rowCount() == min(nrows, NROWS - row)
        assert model.columnCount() == (ncols if model.rowCount() else 0)
    model.clear()
    assert (model.rowCount(), model.columnCount()) == (0, 0)
    del tester


def test_an_empty_dataset_gives_an_empty_table(qtbot: Any, env: Env) -> None:
    model, grid = env.model, env.grid
    grid.rows.resize(count=0)
    model.sync(0, 20, env.window()[2])
    assert (model.rowCount(), model.columnCount()) == (0, 0)
    iface = fresh(grid.cells)
    assert iface.role() == QAccessible.Role.Table
    assert iface.childCount() == 1  # the corner only
    assert model.data(model.index(0, 0)) is None
    # rows the dataset lost since the last sync read as nothing, not as stale cells
    grid.rows.resize(count=NROWS)
    model.sync(100, 5, env.window()[2])
    grid.rows.resize(count=102)
    assert model.data(model.index(1, 0)) == "101.0"
    assert model.data(model.index(3, 0)) is None


def test_window_bounds_and_attach_by_discovery(qtbot: Any, env: Env) -> None:
    model = env.model
    # never 64-bit, whatever a caller passes
    model.sync(0, 10**12, env.window()[2])
    assert model.rowCount() == WINDOW_ROWS_MAX
    model.sync(NROWS - 3, 50, env.window()[2])
    assert model.rowCount() == 3
    model.sync(NROWS + 5, 50, env.window()[2])
    assert model.rowCount() == 0
    with pytest.raises(TypeError):
        model.sync(1.5, 10, ())  # type: ignore[arg-type]
    # a second model that was never attached finds its view itself (once)
    view = QTableView()
    qtbot.addWidget(view)
    view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    other = WindowA11yModel(env.controller)
    view.setModel(other)
    view.resize(300, 200)
    view.show()
    env.grid.selection.click(env.grid.rows.first_item, env.window()[2][0][0])
    other.sync(*env.window())
    assert view.selectionModel().currentIndex() == other.index(0, 0)
    assert other.sync_count == 1

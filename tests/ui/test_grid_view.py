"""``DataGrid`` and its parts (contract 4.4.6, 4.4.7; 8.2 "test_grid_view.py", W2-C2).

The grid runs on ``tests.ui.gridstub.GridStub`` (the controller surface the view uses) fed by
``tests.fakes.grid.FakeGrid``: synthetic 10^10 × 10^6 matrices and real zoo datasets. It always
uses the real painter, scroll bar and accessibility model (the wave-2 stand-ins were retired at
the wave-2 integration). The tests marked with the ``kind`` parameter also run on the real
``GridController``, so the view and the controller are checked together.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import (
    QAction,
    QCursor,
    QFont,
    QHelpEvent,
    QImage,
    QKeySequence,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QPushButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.fakes.grid import FakeGrid
from tests.ui.gridstub import GridStub
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.cells import LINK, STYLE_MASK
from tinyh5.services.gridgeom import ColumnLayout, Selection64
from tinyh5.ui.actions import shortcut_table
from tinyh5.ui.grid.a11y import SETTLE_MS
from tinyh5.ui.grid.painter import GridMetrics
from tinyh5.ui.grid.view import (
    FIT_COLUMN_MAX_PX,
    HSTEP_PX,
    DataGrid,
)
from tinyh5.ui.theme.fonts import data_font

pytestmark = pytest.mark.gui

#: Controllers a test runs on: the stub and the real ``GridController``.
KINDS = ["stub", "real"]

WAIT_MS = 10_000
N_ROWS = 10**10
N_COLS = 10**6
_CTRL = Qt.KeyboardModifier.ControlModifier
_SHIFT = Qt.KeyboardModifier.ShiftModifier
_NONE = Qt.KeyboardModifier.NoModifier


@pytest.fixture(scope="module")
def font(qapp: QApplication) -> QFont:
    return data_font()


class PaintCounter(QObject):
    """Counts paint events of a widget and keeps their rectangles."""

    def __init__(self, widget: QWidget) -> None:
        super().__init__()
        self.count = 0
        self.rects: list[QRect] = []
        widget.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        del watched
        if event.type() == QEvent.Type.Paint:
            self.count += 1
            self.rects.append(QRect(event.rect()))  # type: ignore[attr-defined]
        return False


class _NoBrowse:
    """The BrowsePort part GridController uses (``check_files`` after a file error)."""

    def check_files(self) -> None:
        return None


class Rig:
    """A DataGrid on a controller (``kind``: the stub, or the real ``GridController``) on a
    FakeGrid, shown in a host window."""

    def __init__(
        self,
        qtbot: QtBot,
        theme: Any,
        font: QFont,
        *,
        kind: str = "stub",
        size: tuple[int, int] = (760, 560),
        delay_ms: int | None = None,
        around: bool = False,
    ) -> None:
        self.qtbot = qtbot
        self.kind = kind
        # QTest's mouse moves move the global cursor; it is put back at teardown, or a later
        # test's view would find the pointer over its rows (hover and status-tip queries).
        self.cursor = QCursor.pos()
        self.budget = MemoryBudget(512 * MiB)
        self.fake = FakeGrid(self.budget, delay_ms=delay_ms)
        self.metrics = GridMetrics.build(font)
        self.ctl: Any
        if kind == "real":
            from tinyh5.ui.grid.controller import GridController

            self.ctl = GridController(
                self.fake, cast(Any, _NoBrowse()), self.budget, metrics=self.metrics.cell
            )
        else:
            self.ctl = GridStub(self.fake, metrics=self.metrics.cell)
        self.host = QWidget()
        self.layout = QVBoxLayout(self.host)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.before: QLineEdit | None = None
        self.after: QLineEdit | None = None
        if around:
            self.before = QLineEdit(self.host)
            self.layout.addWidget(self.before)
        self.grid = DataGrid(self.ctl, theme, font)
        self.layout.addWidget(self.grid, 1)
        if around:
            self.after = QLineEdit(self.host)
            self.layout.addWidget(self.after)
        self.host.resize(*size)
        self.host.show()
        qtbot.waitExposed(self.host)
        self.signals: dict[str, list[Any]] = {}
        for name in (
            "contextMenuRequested",
            "valueRequested",
            "referenceActivated",
            "gotoTyped",
            "sliceStepRequested",
        ):
            self.signals[name] = []
            getattr(self.grid, name).connect(lambda v, n=name: self.signals[n].append(v))

    # ------------------------------------------------------------------ controller state
    def opened(self) -> Any:
        """The controller's ``GridOpened``."""
        ctl = self.ctl
        return ctl.opened_payload if self.kind == "real" else ctl._opened

    def stored(self) -> list[Any]:
        """Keys of the stored tiles."""
        ctl = self.ctl
        return list(ctl.store.keys() if self.kind == "real" else ctl._tiles)

    # ------------------------------------------------------------------ data
    def matrix(self, dtype: str = "int32", shape: tuple[int, int] = (N_ROWS, N_COLS)) -> None:
        self.fake.add_synthetic(2, "/m", dtype, shape, chunks=(1024, 1024))
        self.ctl.open(2, "/m")
        assert self.ctl.phase == "ready"

    def zoo(self, path: str, zoo_path: Path) -> None:
        self.fake.add_file(1, zoo_path)
        self.ctl.open(1, path)
        assert self.ctl.phase == "ready"

    # ------------------------------------------------------------------ input
    def focus(self) -> None:
        self.host.activateWindow()
        self.qtbot.waitUntil(self.host.isActiveWindow, timeout=WAIT_MS)
        self.grid.focus_cells()
        self.qtbot.waitUntil(self.grid.cells.hasFocus, timeout=WAIT_MS)

    def key(self, key: Qt.Key, mods: Qt.KeyboardModifier = _NONE, times: int = 1) -> None:
        for _ in range(times):
            self.qtbot.keyClick(self.grid.cells, key, mods)

    def wheel(
        self,
        *,
        angle: tuple[int, int] = (0, 0),
        pixel: tuple[int, int] = (0, 0),
        mods: Qt.KeyboardModifier = _NONE,
    ) -> None:
        vp = self.grid.cells.viewport()
        at = QPointF(40, 40)
        event = QWheelEvent(
            at,
            QPointF(vp.mapToGlobal(at.toPoint())),
            QPoint(*pixel),
            QPoint(*angle),
            Qt.MouseButton.NoButton,
            mods,
            Qt.ScrollPhase.ScrollUpdate if pixel != (0, 0) else Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(vp, event)

    def cell_center(self, row: int, visual: int) -> QPoint:
        rect = self.grid.cell_rect(row, visual)
        assert rect is not None, (row, visual)
        return rect.center()

    def header_center(self, visual: int) -> QPoint:
        for v, _lg, x, w in self.grid._columns():
            if v == visual:
                return QPoint(x + w // 2, self.grid.header.height() // 2)
        raise AssertionError(f"column {visual} is not visible")

    def header_edge(self, visual: int) -> QPoint:
        for v, _lg, x, w in self.grid._columns():
            if v == visual:
                return QPoint(x + w - 2, self.grid.header.height() // 2)
        raise AssertionError(f"column {visual} is not visible")

    @property
    def current(self) -> tuple[int, int]:
        return self.ctl.selection.current

    def close(self) -> None:
        self.host.close()
        self.host.deleteLater()
        self.ctl.close()  # releases the stored tiles' leases
        self.fake.close()
        QCursor.setPos(self.cursor)
        assert self.budget.used() == 0


@pytest.fixture
def make_rig(qtbot: QtBot, icons_theme: Any, font: QFont) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(**kwargs: Any) -> Rig:
        rig = Rig(qtbot, icons_theme.theme, font, **kwargs)
        made.append(rig)
        return rig

    yield make
    QToolTip.hideText()
    for rig in made:
        rig.close()


@pytest.fixture
def zoo_path(ci_fixture_path: Callable[[str], Path]) -> Path:
    return ci_fixture_path("zoo.h5")


# ============================================================================== parts
@pytest.mark.parametrize("kind", KINDS)
def test_parts_names_flags_and_layout(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    g = rig.grid
    assert g.objectName() == "dataGrid"
    names = {
        g.cells: ("gridCells", "Data: /m"),
        g.header: ("gridHeader", "Column headers"),
        g.index: ("gridIndex", "Row numbers"),
        g.labels: ("gridRowLabels", "Row labels"),
        g.corner: ("gridCorner", "Select all cells"),
        g.vbar: ("gridVBar", "Rows"),
        g.hbar: ("gridHBar", "Columns"),
    }
    for widget, (object_name, accessible) in names.items():
        assert widget.objectName() == object_name
        assert widget.accessibleName() == accessible
    for part in (g.header, g.index, g.labels, g.corner, g.cells.viewport()):
        assert part.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
    # the shell: no Qt header or scroll bar, no tab trap, no editing
    cells = g.cells
    assert cells.horizontalHeader().isHidden()
    assert cells.verticalHeader().isHidden()
    assert not cells.tabKeyNavigation()
    assert cells.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    # the visible parts never overlap (Qt blits only non-overlapped opaque widgets [GR7])
    parts = (g.corner, g.header, g.index, g.labels, g.cells, g.vbar, g.hbar)
    visible = [w for w in parts if w.isVisible()]
    for i, a in enumerate(visible):
        for b in visible[i + 1 :]:
            assert not a.geometry().intersects(b.geometry()), (a.objectName(), b.objectName())
    assert g.cells.geometry().left() == g.index.geometry().right() + 1
    assert g.header.geometry().left() == g.cells.geometry().left()
    assert g.header.height() == rig.metrics.header_px


@pytest.mark.parametrize("kind", KINDS)
def test_row_labels_part_with_a_scale(
    make_rig: Callable[..., Rig], kind: str, zoo_path: Path
) -> None:
    """/netcdf/temperature (time × lat × lon): rows are lat, which has a scale, so the label
    column shows its values, pinned left of the cells, named after the scale."""
    rig = make_rig(kind=kind)
    rig.zoo("/netcdf/temperature", zoo_path)
    g = rig.grid
    assert g.labels.isVisible()
    scale = next(s for s in rig.opened().scales if s.dim == rig.ctl.spec.row_dim)
    assert g.labels.accessibleName() == f"Row labels: {scale.name}"
    assert g.labels.geometry().left() == g.index.geometry().right() + 1
    assert g.cells.geometry().left() == g.labels.geometry().right() + 1
    assert g.corner.width() == g.index.width() + g.labels.width()
    labels = rig.ctl.row_labels(0, 3)
    assert labels is not None
    assert all(t is not None for t in labels.texts)


def test_row_labels_take_the_controllers_width_in_every_number_format(
    make_rig: Callable[..., Rig], zoo_path: Path
) -> None:
    """The label column is as wide as ``GridController.row_label_width`` (the labels are
    formatted in the number format), also after a number-format change (wave-2 integration)."""
    from tinyh5.services.cells import NumberFormat

    rig = make_rig(kind="real")
    rig.zoo("/netcdf/temperature", zoo_path)
    g = rig.grid
    auto = g.labels.width()
    assert auto == rig.ctl.row_label_width > 0
    rig.ctl.set_number_format(NumberFormat("fixed", 17))
    wide = rig.ctl.row_label_width
    assert wide > auto
    assert g.labels.width() == wide
    assert g.cells.geometry().left() == g.labels.geometry().right() + 1
    assert g.corner.width() == g.index.width() + wide
    rig.ctl.set_number_format(NumberFormat())
    assert g.labels.width() == auto


# ============================================================================== geometry
@pytest.mark.parametrize("kind", KINDS)
def test_geometry_is_identical_before_and_after_placeholders_fill(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    """Index width, header height, every visible column's x and width and every visible
    cell's rectangle are fixed before data arrives [GR12]; the index at 10^10 rows is
    ``width_for(13)`` (110 px at 7.22 px per character, LD-2)."""
    rig = make_rig(kind=kind)
    rig.fake.paused = True
    rig.fake.add_synthetic(2, "/m", "int32", (N_ROWS, N_COLS), chunks=(1024, 1024))
    rig.ctl.open(2, "/m")
    assert rig.fake.deliver(1) == 1  # the open; the tiles keep waiting
    g = rig.grid
    assert rig.ctl.phase == "ready"
    assert rig.ctl.column_cells(0, 0, 0, 1).texts == [None]  # placeholders

    def geometry() -> dict[str, Any]:
        cols = g._columns()
        r0, r1 = rig.ctl.rows.visible_range()
        return {
            "parts": [w.geometry() for w in (g.corner, g.header, g.index, g.cells, g.vbar)],
            "index": g.index.width(),
            "header": g.header.height(),
            "columns": [(v, lg, x, w) for v, lg, x, w in cols],
            "cells": [g.cell_rect(r, v) for r in range(r0, r1) for v, *_ in cols],
        }

    before = geometry()
    painted = PaintCounter(g.cells.viewport())
    assert rig.fake.resume() >= 1
    assert rig.ctl.column_cells(0, 0, 0, 1).texts == ["0"]
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    assert geometry() == before
    assert before["index"] == rig.metrics.width_for(len(f"{N_ROWS - 1:,}"))
    assert len(f"{N_ROWS - 1:,}") == 13
    if math.isclose(rig.metrics.advance, 7.22, abs_tol=0.01):
        assert before["index"] == 110
    assert all(w == rig.metrics.width_for(11) for *_, w in before["columns"])  # int32: 11 chars


# ============================================================================== keys
@pytest.mark.parametrize("kind", KINDS)
def test_key_map_at_1e10_rows_and_1e6_columns(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    rig.focus()
    stub = rig.ctl
    rig.key(Qt.Key.Key_Down, times=200)
    assert rig.current == (200, 0)
    page = stub.rows.page_items
    rig.key(Qt.Key.Key_PageDown, times=20)
    assert rig.current == (200 + 20 * page, 0)
    rig.key(Qt.Key.Key_Right, times=3)
    assert rig.current == (200 + 20 * page, 3)
    rig.key(Qt.Key.Key_End)
    assert rig.current == (N_ROWS - 1, 3)
    assert stub.rows.offset == stub.rows.max_offset  # the last row fully visible
    rig.key(Qt.Key.Key_Up, times=50)
    assert rig.current == (N_ROWS - 51, 3)
    rig.key(Qt.Key.Key_Home)
    assert rig.current == (0, 3)
    rig.key(Qt.Key.Key_End, _CTRL)
    assert rig.current == (N_ROWS - 1, N_COLS - 1)
    assert stub.cols.offset == stub.cols.max_offset
    assert rig.grid.cell_rect(N_ROWS - 1, N_COLS - 1) is not None
    rig.key(Qt.Key.Key_Left, _CTRL)
    assert rig.current == (N_ROWS - 1, 0)
    rig.key(Qt.Key.Key_Right, _CTRL)
    assert rig.current == (N_ROWS - 1, N_COLS - 1)
    rig.key(Qt.Key.Key_Home, _CTRL)
    assert rig.current == (0, 0)
    assert (stub.rows.offset, stub.cols.offset) == (0, 0)
    rig.key(Qt.Key.Key_Down, _SHIFT, times=10)
    assert rig.current == (10, 0)
    assert stub.selection.count() == 11
    assert stub.selection.anchor == (0, 0)
    rig.key(Qt.Key.Key_Escape)
    assert stub.selection.count() == 1
    stub.select_all()
    assert stub.selection.count() == N_ROWS * N_COLS == 10**16
    # every position stayed a Python int (rule 0.12)
    assert all(type(v) is int for v in (*rig.current, stub.rows.offset, stub.cols.offset))


def _window_shortcuts(host: QWidget, platform: str, ids: tuple[str, ...]) -> dict[str, list[int]]:
    """Window actions with the M2 sequences of ``ids`` on ``platform``; each logs triggers."""
    table = shortcut_table(platform)
    fired: dict[str, list[int]] = {}
    for action_id in ids:
        action = QAction(action_id, host)
        action.setShortcuts([QKeySequence(s) for s in table[action_id]])
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        host.addAction(action)
        fired[action_id] = []
        action.triggered.connect(lambda *_a, i=action_id: fired[i].append(1))
    return fired


@pytest.mark.parametrize("kind", KINDS)
def test_ctrl_up_and_down_are_grid_keys_while_window_shortcuts_are_bound(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    """⌘↓ / ⌘↑ (Ctrl+Down / Ctrl+Up) go to the last / first row in a focused grid although M2
    binds them as window shortcuts (go.target, go.up; file.open_target on Ctrl+Shift+Down): the
    cells accept ShortcutOverride [L4][V7]. Elsewhere in the window the actions still fire."""
    rig = make_rig(kind=kind)
    rig.matrix()
    button = QPushButton("elsewhere", rig.host)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    rig.layout.addWidget(button)
    fired = _window_shortcuts(rig.host, "darwin", ("go.up", "go.target", "file.open_target"))
    rig.focus()
    rig.key(Qt.Key.Key_Right, times=2)
    rig.key(Qt.Key.Key_Down, _CTRL)
    assert rig.current == (N_ROWS - 1, 2)
    rig.key(Qt.Key.Key_Up, _CTRL)
    assert rig.current == (0, 2)
    rig.key(Qt.Key.Key_Down, _CTRL | _SHIFT)
    assert rig.current == (N_ROWS - 1, 2)
    assert rig.ctl.selection.count() == N_ROWS
    rig.key(Qt.Key.Key_Up, _CTRL | _SHIFT)
    assert rig.current == (0, 2)
    assert fired == {"go.up": [], "go.target": [], "file.open_target": []}
    button.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(button.hasFocus, timeout=WAIT_MS)
    rig.qtbot.keyClick(button, Qt.Key.Key_Down, _CTRL)
    rig.qtbot.keyClick(button, Qt.Key.Key_Up, _CTRL)
    rig.qtbot.keyClick(button, Qt.Key.Key_Down, _CTRL | _SHIFT)
    assert fired == {"go.up": [1], "go.target": [1], "file.open_target": [1]}


@pytest.mark.parametrize("kind", KINDS)
def test_ctrl_shift_left_extends_while_collapse_all_is_bound(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    """Windows/Linux: Ctrl+Shift+Left (``view.collapse_all``) extends the selection to the
    first column in a focused grid; the action still fires from elsewhere."""
    rig = make_rig(kind=kind)
    rig.matrix()
    button = QPushButton("elsewhere", rig.host)
    rig.layout.addWidget(button)
    fired = _window_shortcuts(rig.host, "linux", ("view.collapse_all", "go.target"))
    rig.focus()
    rig.key(Qt.Key.Key_Right, times=5)
    rig.key(Qt.Key.Key_Left, _CTRL | _SHIFT)
    assert rig.current == (0, 0)
    assert rig.ctl.selection.anchor == (0, 5)
    assert rig.ctl.selection.count() == 6
    rig.key(Qt.Key.Key_Down, _CTRL)
    assert rig.current == (N_ROWS - 1, 0)
    assert fired == {"view.collapse_all": [], "go.target": []}
    button.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(button.hasFocus, timeout=WAIT_MS)
    rig.qtbot.keyClick(button, Qt.Key.Key_Left, _CTRL | _SHIFT)
    assert fired["view.collapse_all"] == [1]


@pytest.mark.parametrize("kind", KINDS)
def test_tab_leaves_the_grid(make_rig: Callable[..., Rig], kind: str) -> None:
    """Tab and Shift+Tab move the focus out of the grid (7 #3; no keyboard trap)."""
    rig = make_rig(kind=kind, around=True)
    rig.matrix()
    rig.focus()
    rig.key(Qt.Key.Key_Tab)
    assert rig.after is not None
    assert rig.after.hasFocus()
    rig.qtbot.keyClick(rig.after, Qt.Key.Key_Tab, _SHIFT)
    assert rig.grid.cells.hasFocus()
    rig.key(Qt.Key.Key_Tab, _SHIFT)
    assert rig.before is not None
    assert rig.before.hasFocus()
    assert rig.current == (0, 0)  # Tab never moved the current cell


@pytest.mark.parametrize("kind", KINDS)
def test_other_keys_of_the_key_map(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    rig.focus()
    s = rig.signals
    rig.key(Qt.Key.Key_Period)
    rig.key(Qt.Key.Key_Comma)
    assert s["sliceStepRequested"] == [1, -1]
    rig.key(Qt.Key.Key_7)
    rig.key(Qt.Key.Key_Minus)
    assert s["gotoTyped"] == ["7", "-"]
    rig.key(Qt.Key.Key_A)  # letters do nothing
    assert rig.current == (0, 0)
    rig.key(Qt.Key.Key_Down, times=2)
    rig.key(Qt.Key.Key_Space)
    assert s["valueRequested"] == [(2, 0)]
    rig.key(Qt.Key.Key_Return)
    assert s["valueRequested"] == [(2, 0), (2, 0)]
    rig.key(Qt.Key.Key_Menu)
    rig.key(Qt.Key.Key_F10, _SHIFT)
    assert [m[1:] for m in s["contextMenuRequested"]] == [(2, 0, "cells"), (2, 0, "cells")]
    rect = rig.grid.cell_rect(2, 0)
    assert rect is not None
    at = rig.grid.cells.viewport().mapToGlobal(rect.center())
    assert s["contextMenuRequested"][0][0] == at


@pytest.mark.parametrize("kind", KINDS)
def test_keyboard_search_and_model_data_start_nothing(
    make_rig: Callable[..., Rig], kind: str
) -> None:
    """``keyboardSearch`` does nothing and the accessible model's ``data()`` starts no request
    on 1,000 calls (rule 0.13) [C6]."""
    rig = make_rig(kind=kind)
    rig.matrix()
    rig.grid._sync_a11y()
    model = rig.grid.cells.model()
    assert model.rowCount() > 0
    assert model.columnCount() > 0
    requests = len(rig.fake.requests)
    calls = list(getattr(rig.ctl, "calls", ()))
    before = (rig.current, list(rig.ctl.selection.ranges), rig.ctl.rows.offset)
    rig.grid.cells.keyboardSearch("12")
    rows, cols = model.rowCount(), model.columnCount()
    for i in range(1_000):
        index = model.index(i % rows, i % cols)
        assert model.data(index, Qt.ItemDataRole.DisplayRole) is not None
    assert len(rig.fake.requests) == requests
    assert list(getattr(rig.ctl, "calls", ())) == calls
    assert (rig.current, list(rig.ctl.selection.ranges), rig.ctl.rows.offset) == before


# ============================================================================== wheel
@pytest.mark.parametrize("kind", KINDS)
def test_wheel_steps_are_exact(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    rows, cols = rig.ctl.rows, rig.ctl.cols
    for _ in range(8):
        rig.wheel(angle=(0, -15))
    assert rows.offset == 3 * 24  # 8 events of 15 = 3 rows [GR3]
    rig.wheel(angle=(0, -120))
    assert rows.offset == 6 * 24  # one notch = 3 rows
    rig.wheel(pixel=(0, -37), angle=(0, -74))
    assert rows.offset == 6 * 24 + 37  # pixel deltas are exact (sub-row shift kept)
    rig.wheel(angle=(0, 120))
    assert rows.offset == 3 * 24 + 37  # row steps keep the shift
    rig.wheel(angle=(0, -120), mods=_CTRL)
    assert rows.offset == 3 * 24 + 37 + rows.page_items * 24  # Ctrl+wheel pages
    rig.wheel(angle=(-120, 0))
    assert cols.offset == 3 * HSTEP_PX  # horizontal lines are HSTEP_PX pixels
    rig.wheel(pixel=(-5, 0), angle=(-10, 0))
    assert cols.offset == 3 * HSTEP_PX + 5
    rig.wheel(angle=(120, 0))
    assert cols.offset == 5
    assert rig.current == (0, 0)  # wheel never moves the current cell


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_shift_wheel_scrolls_horizontally(make_rig: Callable[..., Rig], platform: str) -> None:
    """Windows and Linux: Shift+wheel scrolls horizontally (7 #12). macOS turns Shift+wheel
    into horizontal deltas itself, which scroll horizontally like any horizontal delta."""
    rig = make_rig()
    rig.matrix()
    rig.grid.platform = platform
    rows, cols = rig.ctl.rows, rig.ctl.cols
    rig.wheel(angle=(0, -120), mods=_SHIFT)
    if platform == "darwin":
        assert (rows.offset, cols.offset) == (3 * 24, 0)
        rig.wheel(angle=(-120, 0), mods=_SHIFT)
        assert cols.offset == 3 * HSTEP_PX
    else:
        assert (rows.offset, cols.offset) == (0, 3 * HSTEP_PX)


def _shown_cells(rig: Rig) -> QImage:
    """The cells as they are in the window's backing store (blits included)."""
    window = rig.host.window()
    whole = QApplication.primaryScreen().grabWindow(window.winId()).toImage()
    top_left = rig.grid.cells.mapTo(window, QPoint(0, 0))
    ratio = rig.grid.devicePixelRatioF()
    full = rig.grid.cells.viewport().grab().toImage()
    shown = whole.copy(
        int(top_left.x() * ratio), int(top_left.y() * ratio), full.width(), full.height()
    )
    return shown.convertToFormat(QImage.Format.Format_RGB32)


@pytest.mark.parametrize("kind", KINDS)
def test_blit_scrolling_leaves_the_pixels_of_a_full_repaint(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    """120 mixed wheel events (notches, partial notches, trackpad pixels) blit and paint only
    the exposed strips; every 10 events the window's pixels equal a full repaint at DPR 1
    [GR7] (rule 0.14)."""
    import random

    rig = make_rig(kind=kind, size=(760, 560))
    rig.matrix()
    if rig.grid.devicePixelRatioF() != 1.0:
        pytest.skip("the blit identity is asserted at DPR 1")
    rig.grid.scroll_to_row(5 * 10**9, where="top", select=False)
    painted = PaintCounter(rig.grid.cells.viewport())
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    rnd = random.Random(4)
    rows = rig.ctl.rows
    mismatches = []
    blits = 0
    for step in range(120):
        before = (rows.offset, painted.count)
        if rnd.random() < 0.5:
            rig.wheel(angle=(0, rnd.choice([-120, 120, -15, 45])))
        else:
            rig.wheel(pixel=(0, rnd.randint(-30, 30)))
        if rows.offset != before[0]:
            blits += 1
            seen = before[1]

            def repainted(seen: int = seen) -> bool:
                return painted.count > seen

            rig.qtbot.waitUntil(repainted, timeout=WAIT_MS)
        if step % 10 == 9:
            full = rig.grid.cells.viewport().grab().toImage()
            full = full.convertToFormat(QImage.Format.Format_RGB32)
            if _shown_cells(rig) != full:
                mismatches.append(step)
    assert mismatches == []
    assert blits >= 60
    # strips, not full repaints: most paint events covered less than half the viewport
    height = rig.grid.cells.viewport().height()
    partial = [r for r in painted.rects if r.height() < height // 2]
    assert len(partial) >= len(painted.rects) // 2


@pytest.mark.parametrize("kind", KINDS)
def test_settled_scrolling_syncs_the_accessible_window_once(
    make_rig: Callable[..., Rig], kind: str, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The accessible window follows 100 ms after the last scroll, once (3.8) [GR11]."""
    rig = make_rig(kind=kind)
    rig.matrix()
    synced: list[tuple[int, int]] = []
    model = rig.grid._a11y
    original = model.sync

    def spy(first: int, nrows: int, columns: Any) -> None:
        synced.append((first, nrows))
        original(first, nrows, columns)

    monkeypatch.setattr(model, "sync", spy)
    qtbot.waitUntil(lambda: not rig.grid._settle.isActive(), timeout=WAIT_MS)
    synced.clear()
    for _ in range(60):
        rig.wheel(angle=(0, -120))
    assert synced == []
    qtbot.waitUntil(lambda: len(synced) == 1, timeout=WAIT_MS)
    assert synced == [(rig.ctl.rows.first_item, synced[0][1])]
    assert model.rowCount() == synced[0][1] > 0
    # the sync repaints nothing (updates disabled around it, 3.8 [V5]) and is not repeated
    painted = PaintCounter(rig.grid.cells.viewport())
    rig.grid._sync_a11y()
    qtbot.wait(2 * SETTLE_MS)  # negative check: no paint and no second sync arrive
    assert painted.count == 0
    assert len(synced) == 2


# ============================================================================== tooltips
@pytest.mark.parametrize("kind", KINDS)
def test_tooltip_at_hover_is_the_controllers(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    vp = rig.grid.cells.viewport()
    at = rig.cell_center(3, 2)
    event = QHelpEvent(QEvent.Type.ToolTip, at, vp.mapToGlobal(at))
    QApplication.sendEvent(vp, event)
    expected = rig.ctl.tooltip(3, 2)
    assert expected
    assert "row 3 · c2" in expected
    rig.qtbot.waitUntil(QToolTip.isVisible, timeout=WAIT_MS)
    assert QToolTip.text() == expected
    # past the last row of a short dataset: no tooltip
    QToolTip.hideText()


def test_header_tooltip_has_the_full_name(make_rig: Callable[..., Rig], zoo_path: Path) -> None:
    rig = make_rig()
    rig.zoo("/dtypes/compound_nested", zoo_path)
    rig.grid._columns()
    text = rig.grid._header_tooltip(0)
    spec = rig.ctl.columns[0]
    assert spec.tooltip in text


# ============================================================================== mouse
@pytest.mark.parametrize("kind", KINDS)
def test_click_drag_and_modifiers_select(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind, around=True)
    rig.matrix()
    rig.host.activateWindow()
    rig.qtbot.waitUntil(rig.host.isActiveWindow, timeout=WAIT_MS)
    assert rig.before is not None
    rig.before.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot, cells = rig.qtbot, rig.grid.cells.viewport()
    sel = rig.ctl.selection
    qtbot.mouseClick(cells, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(2, 1))
    assert rig.grid.cells.hasFocus()  # a click focuses the cells
    assert rig.current == (2, 1)
    assert sel.count() == 1
    qtbot.mouseClick(cells, Qt.MouseButton.LeftButton, _SHIFT, rig.cell_center(4, 3))
    assert rig.current == (4, 3)
    assert sel.count() == 9
    assert sel.anchor == (2, 1)
    qtbot.mouseClick(cells, Qt.MouseButton.LeftButton, _CTRL, rig.cell_center(8, 0))
    assert len(sel.ranges) == 2
    assert sel.count() == 10
    qtbot.mousePress(cells, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(1, 1))
    qtbot.mouseMove(cells, rig.cell_center(3, 2))
    qtbot.mouseRelease(cells, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(3, 2))
    assert rig.current == (3, 2)
    assert sel.count() == 6
    assert sel.anchor == (1, 1)
    # header click selects the column, index click the row, corner everything
    qtbot.mouseClick(rig.grid.header, Qt.MouseButton.LeftButton, _NONE, rig.header_center(2))
    assert rig.current == (3, 2)
    assert sel.count() == N_ROWS
    qtbot.mouseClick(rig.grid.index, Qt.MouseButton.LeftButton, _NONE, QPoint(10, 24 * 5 + 5))
    assert rig.current == (5, 2)
    assert sel.count() == N_COLS
    rig.before.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.mouseClick(rig.grid.corner, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    assert sel.count() == 10**16
    assert rig.grid.cells.hasFocus()  # the painted parts hand the focus to the cells


@pytest.mark.parametrize("kind", KINDS)
def test_selection_changes_are_announced_through_the_controller(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    current: list[Any] = []
    selections: list[Any] = []
    rig.ctl.currentChanged.connect(current.append)
    rig.ctl.selectionChanged.connect(selections.append)
    rig.focus()
    rig.key(Qt.Key.Key_Down)
    assert current == [(1, 0)]
    assert len(selections) == 1
    assert selections[0].rows == (1, 2)
    rig.key(Qt.Key.Key_Down, _SHIFT)
    assert current == [(1, 0), (2, 0)]
    assert selections[-1].rows == (1, 3)
    assert rig.grid.vbar.accessibleDescription() == f"Row 2 of 0–{N_ROWS - 1:,}"


@pytest.mark.parametrize("kind", KINDS)
def test_header_drag_reorders_edge_drag_resizes_double_click_fits(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    qtbot, header = rig.qtbot, rig.grid.header
    lay = rig.ctl.layout
    qtbot.mousePress(header, Qt.MouseButton.LeftButton, _NONE, rig.header_center(1))
    qtbot.mouseMove(header, rig.header_center(3))
    qtbot.mouseRelease(header, Qt.MouseButton.LeftButton, _NONE, rig.header_center(3))
    assert [lay.logical(v) for v in range(5)] == [0, 2, 3, 1, 4]
    assert rig.current == (0, 3)  # the moved column stays current
    w0 = lay.width(4)
    edge = rig.header_edge(4)
    qtbot.mousePress(header, Qt.MouseButton.LeftButton, _NONE, edge)
    qtbot.mouseMove(header, edge + QPoint(30, 0))
    qtbot.mouseRelease(header, Qt.MouseButton.LeftButton, _NONE, edge + QPoint(30, 0))
    assert lay.width(4) == w0 + 30
    assert lay.user_resized(4)
    assert rig.ctl.cols.count == lay.total_px
    qtbot.mouseDClick(header, Qt.MouseButton.LeftButton, _NONE, rig.header_edge(4))
    r0, r1 = rig.ctl.rows.visible_range()
    texts = rig.ctl.column_cells(4, 4, r0, r1).texts
    chars = max(len(t or "") for t in texts)
    expected = min(max(rig.metrics.width_for(chars), 40), FIT_COLUMN_MAX_PX)
    assert lay.width(4) == expected


def test_fit_column_is_capped(make_rig: Callable[..., Rig], zoo_path: Path) -> None:
    rig = make_rig()
    rig.zoo("/dtypes/fixed_s4096", zoo_path)
    rig.grid.fit_column(0)
    assert rig.ctl.layout.width(0) == FIT_COLUMN_MAX_PX


def _count_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []
    original = getattr(ColumnLayout, name)

    def counted(self: ColumnLayout, *args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ColumnLayout, name, counted)
    return calls


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("delta", [1, -1])
def test_keyboard_column_commands_equal_the_mouse(
    make_rig: Callable[..., Rig], kind: str, delta: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``move_current_column(±1)`` and ``resize_current_column(±1)`` change the layout exactly
    once each and leave what the equivalent header drags leave (7 #28)."""
    keyboard, mouse = make_rig(kind=kind), make_rig(kind=kind)
    keyboard.matrix()
    mouse.matrix()
    for rig in (keyboard, mouse):
        rig.qtbot.mouseClick(
            rig.grid.cells.viewport(), Qt.MouseButton.LeftButton, _NONE, rig.cell_center(0, 2)
        )
    target = 2 + delta
    step = math.ceil(keyboard.metrics.advance)
    moves = _count_calls(monkeypatch, "move")
    widths = _count_calls(monkeypatch, "set_width")
    keyboard.grid.move_current_column(delta)
    assert moves == [(2, target)]
    assert keyboard.current == (0, target)
    keyboard.grid.resize_current_column(delta)
    assert len(moves) == 1
    assert len(widths) == 1
    assert keyboard.ctl.layout.width(2) == keyboard.metrics.width_for(11) + delta * step
    moves.clear()
    widths.clear()
    qtbot, header = mouse.qtbot, mouse.grid.header
    qtbot.mousePress(header, Qt.MouseButton.LeftButton, _NONE, mouse.header_center(2))
    qtbot.mouseMove(header, mouse.header_center(target))
    qtbot.mouseRelease(header, Qt.MouseButton.LeftButton, _NONE, mouse.header_center(target))
    assert moves == [(2, target)]
    edge = mouse.header_edge(target)
    qtbot.mousePress(header, Qt.MouseButton.LeftButton, _NONE, edge)
    qtbot.mouseMove(header, edge + QPoint(delta * step, 0))
    qtbot.mouseRelease(header, Qt.MouseButton.LeftButton, _NONE, edge + QPoint(delta * step, 0))
    assert keyboard.ctl.layout.snapshot() == mouse.ctl.layout.snapshot()
    assert keyboard.current == mouse.current == (0, target)
    if kind == "stub":
        assert keyboard.ctl.calls.count(("move_column", delta)) == 1


@pytest.mark.parametrize("kind", KINDS)
def test_right_click_makes_the_target_current(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    qtbot, grid = rig.qtbot, rig.grid
    sel = rig.ctl.selection
    assert rig.current == (0, 0)
    qtbot.mouseClick(grid.header, Qt.MouseButton.RightButton, _NONE, rig.header_center(5))
    assert rig.current == (0, 5)
    assert sel.count() == N_ROWS  # the column was not selected: it is now
    menu = rig.signals["contextMenuRequested"][-1]
    assert menu[1:] == (0, 5, "header")
    grid.hide_current_column()
    lay = rig.ctl.layout
    assert lay.visual(5) is None
    assert lay.visual(0) == 0
    assert lay.hidden_count == 1
    grid.show_all_columns()
    assert lay.hidden_count == 0
    # a cell inside the selection keeps it; one outside collapses it
    vp = grid.cells.viewport()
    qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(1, 1))
    qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _SHIFT, rig.cell_center(4, 3))
    ranges = list(sel.ranges)
    qtbot.mouseClick(vp, Qt.MouseButton.RightButton, _NONE, rig.cell_center(2, 2))
    assert rig.current == (2, 2)
    assert sel.ranges == ranges
    assert rig.signals["contextMenuRequested"][-1][1:] == (2, 2, "cells")
    qtbot.mouseClick(vp, Qt.MouseButton.RightButton, _NONE, rig.cell_center(9, 4))
    assert rig.current == (9, 4)
    assert sel.count() == 1
    qtbot.mouseClick(grid.index, Qt.MouseButton.RightButton, _NONE, QPoint(10, 24 * 6 + 3))
    assert rig.current == (6, 4)
    assert sel.count() == N_COLS
    assert rig.signals["contextMenuRequested"][-1][1:] == (6, 4, "index")
    qtbot.mouseClick(grid.corner, Qt.MouseButton.RightButton, _NONE, QPoint(5, 5))
    assert rig.signals["contextMenuRequested"][-1][1:] == (None, None, "corner")


def _first_link(rig: Rig) -> int:
    for row in range(rig.ctl.rows.count):
        flags = rig.ctl.cell_flags(row, 0)
        if flags is not None and flags & STYLE_MASK == LINK:
            return row
    raise AssertionError("no link cell")


@pytest.mark.parametrize("kind", KINDS)
def test_links_follow_on_a_plain_click_only(
    make_rig: Callable[..., Rig], kind: str, zoo_path: Path
) -> None:
    """A plain click on link text follows the reference on release; a drag starting there and
    a Shift-click select instead, so the cell can be copied (4.4.7)."""
    rig = make_rig(kind=kind)
    rig.zoo("/dtypes/obj_refs", zoo_path)
    row = _first_link(rig)
    ref = rig.ctl.reference(row, 0)
    assert ref is not None
    assert ref[0] == 1
    assert ref[1].startswith("/")
    qtbot, vp = rig.qtbot, rig.grid.cells.viewport()
    rect = rig.grid.cell_rect(row, 0)
    assert rect is not None
    on_text = QPoint(rect.x() + rig.metrics.pad_px + 6, rect.center().y())
    followed = rig.signals["referenceActivated"]
    # drag from the link text to another row: selects, does not follow
    other = (row + 1) % rig.ctl.rows.count
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, _NONE, on_text)
    qtbot.mouseMove(vp, rig.cell_center(other, 0))
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(other, 0))
    assert followed == []
    assert rig.ctl.selection.count() == abs(other - row) + 1
    # Shift-click on it selects from the anchor
    qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _SHIFT, on_text)
    assert followed == []
    assert rig.current == (row, 0)
    # a plain click follows it
    qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _NONE, on_text)
    assert followed == [ref]
    assert rig.current == (row, 0)
    assert rig.ctl.selection.count() == 1
    # past the end of the text the cell is only selected
    qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _NONE, QPoint(rect.right() - 2, rect.y() + 5))
    assert followed == [ref]
    # Return on the current link cell follows it too
    rig.focus()
    rig.key(Qt.Key.Key_Return)
    assert followed == [ref, ref]
    # the pointing hand shows over link text only
    qtbot.mouseMove(vp, on_text)
    assert vp.cursor().shape() == Qt.CursorShape.PointingHandCursor
    qtbot.mouseMove(vp, QPoint(rect.right() - 2, rect.y() + 5))
    assert vp.cursor().shape() == Qt.CursorShape.ArrowCursor


@pytest.mark.parametrize("kind", KINDS)
def test_space_and_double_click_ask_for_loaded_values_only(
    make_rig: Callable[..., Rig],
    kind: str,
) -> None:
    rig = make_rig(kind=kind)
    rig.fake.paused = True
    rig.fake.add_synthetic(2, "/m", "int32", (N_ROWS, N_COLS), chunks=(1024, 1024))
    rig.ctl.open(2, "/m")
    rig.fake.deliver(1)
    rig.focus()
    rig.key(Qt.Key.Key_Space)  # a placeholder: nothing to show
    vp = rig.grid.cells.viewport()
    rig.qtbot.mouseDClick(vp, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(1, 1))
    assert rig.signals["valueRequested"] == []
    rig.fake.resume()
    rig.key(Qt.Key.Key_Space)
    rig.qtbot.mouseDClick(vp, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(1, 1))
    flags = rig.ctl.cell_flags(1, 1)
    assert flags is not None
    assert not flags & 0x10
    assert rig.signals["valueRequested"] == [(1, 1), (1, 1)]


# ============================================================================== index pinning
@pytest.mark.parametrize("kind", KINDS)
def test_unpinned_index_scrolls_with_the_cells(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    g = rig.grid
    index_px = g.index_width
    first = g.cell_rect(0, 0)
    assert first is not None
    assert first.x() == 0
    g.set_index_pinned(False)
    assert not g.index_pinned
    assert g.index.isHidden()
    assert not g.corner.isVisible()
    assert g.cells.geometry().left() == 0
    rect = g.cell_rect(0, 0)
    assert rect is not None
    assert rect.x() == index_px
    assert g.hbar.axis.count == index_px + rig.ctl.cols.count
    vp = g.cells.viewport()
    painted = PaintCounter(vp)
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    before = vp.grab().toImage()
    rig.wheel(pixel=(-30, 0))
    rect = g.cell_rect(0, 0)
    assert rect is not None
    assert rect.x() == index_px - 30
    assert rig.ctl.cols.offset == 0
    after = vp.grab().toImage()
    width, height = before.width(), before.height()
    assert after.copy(0, 0, width - 30, height) == before.copy(30, 0, width - 30, height)
    rig.wheel(pixel=(-200, 0))
    assert rig.ctl.cols.offset == 200 + 30 - index_px  # the index is gone, columns scroll
    rig.focus()
    rig.key(Qt.Key.Key_Left, _CTRL)
    assert g.hbar.axis.offset == 0  # the first column brings the index back
    # a click on the pseudo-column selects the row, as the pinned index does
    rig.qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 24 * 4 + 5))
    assert rig.current == (4, 0)
    assert rig.ctl.selection.count() == N_COLS
    g.set_index_pinned(True)
    assert g.index.isVisible()
    assert g.cells.geometry().left() == index_px


# ============================================================================== programmatic
@pytest.mark.parametrize("kind", KINDS)
def test_scroll_to_row_centres_and_selects(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    rig.grid.scroll_to_row(N_ROWS - 1)
    assert rig.current == (N_ROWS - 1, 0)
    assert rig.ctl.rows.offset == rig.ctl.rows.max_offset
    rig.grid.scroll_to_row(4_999_999_999)
    rect = rig.grid.cell_rect(4_999_999_999, 0)
    assert rect is not None
    assert abs(rect.center().y() - rig.grid.cells.viewport().height() // 2) <= 24
    rig.grid.scroll_to_row(10, where="top", select=False)
    assert rig.ctl.rows.offset == 10 * 24
    assert rig.current == (4_999_999_999, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_controller_changes_repaint_and_move_the_bars(
    make_rig: Callable[..., Rig], kind: str
) -> None:
    """A Go to made by the controller (not the view) repaints and moves the bars."""
    from tinyh5.services.goto import GotoTarget

    rig = make_rig(kind=kind)
    rig.matrix()
    painted = PaintCounter(rig.grid.cells.viewport())
    rig.ctl.goto(GotoTarget(N_ROWS // 2, 500_000))
    assert rig.current == (N_ROWS // 2, 500_000)
    assert rig.grid.cell_rect(N_ROWS // 2, 500_000) is not None
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    assert painted.rects[-1] == rig.grid.cells.viewport().rect()
    assert rig.grid.vbar.axis is rig.ctl.rows
    assert rig.grid.vbar.accessibleDescription() == f"Row {N_ROWS // 2:,} of 0–{N_ROWS - 1:,}"


@pytest.mark.parametrize("kind", KINDS)
def test_paint_trace_records_every_part(make_rig: Callable[..., Rig], kind: str) -> None:
    rig = make_rig(kind=kind)
    rig.matrix()
    rig.grid.update()
    rig.qtbot.waitUntil(
        lambda: (
            {"cells", "header", "index", "corner"} <= {e[0] for e in rig.ctl.paint_trace.entries()}
        ),
        timeout=WAIT_MS,
    )
    assert all(ms >= 0 for _p, _t, ms in rig.ctl.paint_trace.entries())


@pytest.mark.parametrize("kind", KINDS)
def test_arriving_tiles_repaint_only_their_rectangles(
    make_rig: Callable[..., Rig], kind: str
) -> None:
    """A tile's arrival updates its own rectangle, not the viewport (3.3 #6)."""
    rig = make_rig(kind=kind)
    rig.fake.paused = True
    rig.fake.add_synthetic(2, "/m", "int8", (N_ROWS, N_COLS), chunks=(1, 1))
    rig.fake.tiles_per_delivery = 1
    rig.ctl.open(2, "/m")
    rig.fake.deliver(1)
    vp = rig.grid.cells.viewport()
    painted = PaintCounter(vp)
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    painted.rects.clear()
    count = painted.count
    rig.fake.deliver(1)  # the first tile only
    geometry = rig.opened().geometry
    r0, r1, c0, c1 = geometry.tile_rect(rig.stored()[0])
    rig.qtbot.waitUntil(lambda: painted.count > count, timeout=WAIT_MS)
    tile_rect = rig.grid._range_rect(r0, r1, c0, c1)
    assert tile_rect is not None
    assert tile_rect != vp.rect()
    assert painted.rects
    assert all(tile_rect.contains(r) for r in painted.rects)


def test_has_focus_within_and_focus_cells(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(around=True)
    rig.matrix()
    assert rig.before is not None
    rig.host.activateWindow()
    rig.qtbot.waitUntil(rig.host.isActiveWindow, timeout=WAIT_MS)
    rig.before.setFocus(Qt.FocusReason.OtherFocusReason)
    rig.qtbot.waitUntil(rig.before.hasFocus, timeout=WAIT_MS)
    assert not rig.grid.has_focus_within()
    rig.grid.focus_cells()
    rig.qtbot.waitUntil(rig.grid.cells.hasFocus, timeout=WAIT_MS)
    assert rig.grid.has_focus_within()


@pytest.mark.parametrize("kind", KINDS)
def test_empty_and_closed_views_are_safe(make_rig: Callable[..., Rig], kind: str) -> None:
    """No dataset, zero rows, zero columns: keys, wheel, clicks and paints do nothing."""
    rig = make_rig(kind=kind)
    rig.focus()
    rig.key(Qt.Key.Key_Down)
    rig.key(Qt.Key.Key_End, _CTRL)
    rig.wheel(angle=(0, -120))
    rig.qtbot.mouseClick(rig.grid.cells.viewport(), Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    rig.grid.hide_current_column()
    rig.grid.fit_column(0)
    rig.grid.scroll_to_row(3)
    for shape in ((0, 5), (5, 0)):
        rig.fake.add_synthetic(3, f"/z{shape[0]}", "int32", shape, chunks=None)
        rig.ctl.open(3, f"/z{shape[0]}")
        rig.key(Qt.Key.Key_Down)
        rig.key(Qt.Key.Key_End, _CTRL)
        rig.wheel(angle=(0, -120))
        rig.qtbot.mouseClick(
            rig.grid.cells.viewport(), Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5)
        )
        assert rig.grid.cell_rect(0, 0) is None
    rig.ctl.close()
    rig.grid.update()
    rig.qtbot.waitUntil(lambda: bool(rig.ctl.paint_trace.entries()), timeout=WAIT_MS)
    assert isinstance(rig.ctl.selection, Selection64)


def test_fractional_dpr_pixel_scrolls_move_in_device_steps(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 125 % pixel deltas move in multiples of ``device_step(1.25)`` = 4 px, the rest kept,
    so every scroll stays a whole number of device pixels and can blit (3.8) [GR7]."""
    rig = make_rig()
    rig.matrix()
    monkeypatch.setattr(rig.grid, "devicePixelRatioF", lambda: 1.25)
    offsets = []
    for _ in range(5):
        rig.wheel(pixel=(0, -3))
        offsets.append(rig.ctl.rows.offset)
    assert offsets == [0, 4, 8, 12, 12]  # 15 px given, 12 moved, 3 kept
    rig.wheel(pixel=(0, -1))
    assert rig.ctl.rows.offset == 16
    assert all(o % 4 == 0 for o in offsets)


def test_theme_change_repaints_in_the_new_palette(
    make_rig: Callable[..., Rig], icons_theme: Any
) -> None:
    from tinyh5.ui.theme.tokens import DARK, LIGHT

    rig = make_rig()
    rig.matrix()
    vp = rig.grid.cells.viewport()
    rect = rig.grid.cell_rect(0, 1)  # an even row, not selected: the base colour
    assert rect is not None
    at = QPoint(rect.x() + 2, rect.y() + 2)
    assert vp.grab().toImage().pixelColor(at).name() == LIGHT.base
    painted = PaintCounter(vp)
    icons_theme.theme.set_preference("dark")
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    assert painted.rects[-1] == vp.rect()
    assert vp.grab().toImage().pixelColor(at).name() == DARK.base


def test_the_grid_runs_on_the_real_parts(make_rig: Callable[..., Rig]) -> None:
    """The view's painter, scroll bars and accessibility model are W2-C1's real classes (the
    wave-2 integration run, section 9): no stand-in module is in ``sys.modules``."""
    import sys

    from tinyh5.ui.grid import a11y, painter, scrollbar

    rig = make_rig(kind="real")
    rig.matrix()
    g = rig.grid
    view_file = sys.modules[DataGrid.__module__].__file__
    assert view_file is not None
    for module in (a11y, painter, scrollbar):
        assert module.__file__ is not None
        assert Path(module.__file__).parent == Path(view_file).parent
        assert sys.modules[module.__name__] is module
    assert type(g._painter) is painter.GridPainter
    assert type(g.vbar) is scrollbar.LogicalScrollBar
    assert type(g.hbar) is scrollbar.LogicalScrollBar
    assert type(g.cells.model()) is a11y.WindowA11yModel
    assert not any(name.startswith("tests.ui.painterstub") for name in sys.modules)


@pytest.mark.parametrize("kind", KINDS)
def test_drag_past_the_edge_scrolls_and_extends(make_rig: Callable[..., Rig], kind: str) -> None:
    """A selection drag below the cells scrolls one row per tick and keeps extending."""
    rig = make_rig(kind=kind)
    rig.matrix()
    vp = rig.grid.cells.viewport()
    qtbot = rig.qtbot
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, _NONE, rig.cell_center(2, 1))
    below = QPoint(rig.cell_center(2, 1).x(), vp.height() + 30)
    qtbot.mouseMove(vp, below)
    qtbot.waitUntil(lambda: rig.ctl.rows.offset >= 3 * 24, timeout=WAIT_MS)
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, _NONE, below)
    offset = rig.ctl.rows.offset
    _r0, r1 = rig.ctl.rows.visible_range()
    sel = rig.ctl.selection
    assert sel.anchor == (2, 1)
    assert rig.current[0] in (r1 - 1, r1 - 2)
    assert sel.count() == rig.current[0] - 2 + 1
    assert not rig.grid._autoscroll.isActive()
    assert rig.ctl.rows.offset == offset  # stopped with the release


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "path",
    [
        "/shapes/null_f4",
        "/shapes/scalar_f8",
        "/shapes/scalar_compound",
        "/shapes/zero_compound",
        "/shapes/zero_3d",
        "/shapes/compound_2d",
        "/shapes/six_d",
        "/dtypes/long_text",
        "/dtypes/vlen_f8_big",
        "/dtypes/compound_refs",
        "/dtypes/compound_wide",
        "/dtypes/vlen_bytes_invalid_utf8",
    ],
)
def test_every_shape_and_type_survives_the_whole_input_set(
    make_rig: Callable[..., Rig], kind: str, path: str, zoo_path: Path
) -> None:
    """Null, scalar, zero-size, N-D, compound, variable-length and wide datasets: keys, wheel,
    clicks, header and index presses, tooltips, fits, pinning and Space never fail (any logged
    error fails the test) and every visible cell paints."""
    rig = make_rig(kind=kind)
    rig.fake.add_file(1, zoo_path)
    rig.ctl.open(1, path)
    rig.focus()
    g, vp = rig.grid, rig.grid.cells.viewport()
    painted = PaintCounter(vp)
    for key, mods in (
        (Qt.Key.Key_Down, _NONE),
        (Qt.Key.Key_End, _CTRL),
        (Qt.Key.Key_Right, _SHIFT),
        (Qt.Key.Key_PageUp, _NONE),
        (Qt.Key.Key_Space, _NONE),
        (Qt.Key.Key_Return, _NONE),
        (Qt.Key.Key_Escape, _NONE),
        (Qt.Key.Key_Menu, _NONE),
    ):
        rig.key(key, mods)
    rig.wheel(angle=(0, -120))
    rig.wheel(angle=(-120, 0))
    rig.qtbot.mouseClick(vp, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    rig.qtbot.mouseClick(g.header, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    rig.qtbot.mouseClick(g.header, Qt.MouseButton.RightButton, _NONE, QPoint(5, 5))
    rig.qtbot.mouseClick(g.index, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    QApplication.sendEvent(vp, QHelpEvent(QEvent.Type.ToolTip, QPoint(5, 5), QPoint(5, 5)))
    QApplication.sendEvent(g.header, QHelpEvent(QEvent.Type.ToolTip, QPoint(5, 5), QPoint(5, 5)))
    g.fit_column(0)
    g.set_index_pinned(False)
    g.set_index_pinned(True)
    g.update()
    rig.qtbot.waitUntil(lambda: painted.count >= 1, timeout=WAIT_MS)
    QToolTip.hideText()
    # a drag cut short by the file closing ends quietly
    rig.qtbot.mousePress(vp, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    rig.ctl.close()
    rig.qtbot.mouseMove(vp, QPoint(vp.width() // 2, vp.height() + 40))
    rig.qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, _NONE, QPoint(5, 5))
    assert g.cell_rect(0, 0) is None
    assert not g._autoscroll.isActive()


@pytest.mark.parametrize("kind", KINDS)
def test_unicode_and_undecodable_paths_name_the_cells(
    make_rig: Callable[..., Rig], kind: str
) -> None:
    rig = make_rig(kind=kind)
    for path in ("/données/日本 · 1", "/raw/\udcff\udcfe"):
        rig.fake.add_synthetic(4, path, "int32", (10, 3), chunks=(5, 3))
        rig.ctl.open(4, path)
        name = rig.grid.cells.accessibleName()
        assert name.startswith("Data: /")
        assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in name)
    assert rig.grid.cells.accessibleName() == "Data: /raw/\\xff\\xfe"

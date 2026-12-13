"""The painted parts of the data grid (contract 4.4.6; UI thread).

``DataGrid`` (``view.py``) is a composite of opaque parts that never overlap, so Qt can blit each
of them when it scrolls (``QWidget.scroll`` moves pixels only in opaque widgets no sibling covers,
``qwidgetrepaintmanager.cpp:459-520`` [GR7]):

* :class:`CellView`: the cells. A ``QTableView`` used only as a shell for keyboard focus and
  accessibility: its model is the visible window (``a11y.WindowA11yModel``), so screen readers see
  a real table of what is on screen [GR11]; Qt's headers and scroll bars are hidden, it never
  scrolls itself and never searches (``scrollContentsBy`` / ``scrollTo`` / ``keyboardSearch`` do
  nothing [C6]), its viewport is painted by ``GridPainter.paint_cells``, and every key, wheel and
  mouse event goes to the grid.
* :class:`HeaderStrip`, :class:`IndexColumn`, :class:`RowLabelColumn`, :class:`CornerWidget`: the
  column headers, the pinned row numbers, the row-scale labels and the corner, each a plain
  painted ``QWidget``.

Each part only forwards: what an event means is decided by the grid. Every Qt override catches
and logs (contract 3.8) and returns a safe default; each ``paintEvent`` records its duration in
the controller's paint trace. Thread: UI.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QModelIndex, QPersistentModelIndex, Qt
from PySide6.QtGui import (
    QFocusEvent,
    QHelpEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QAbstractItemView, QFrame, QTableView, QWidget

from tinyh5.ui.errors import guarded
from tinyh5.ui.theme import log_override_error

if TYPE_CHECKING:
    from tinyh5.ui.grid.view import DataGrid

__all__ = ["CellView", "CornerWidget", "HeaderStrip", "IndexColumn", "RowLabelColumn"]

_HOVER_EVENTS = frozenset(
    {
        QEvent.Type.HoverEnter,
        QEvent.Type.HoverMove,
        QEvent.Type.HoverLeave,
    }
)


def _paint(widget: QWidget, grid: DataGrid, part: str, event: QPaintEvent, target: Any) -> None:
    """Open a painter on ``target``, let the grid paint ``part`` into the event's rectangle and
    record the paint in the trace."""
    t0 = time.perf_counter_ns()
    p = QPainter(target)
    try:
        grid._paint_part(part, p, event.rect(), widget)
    finally:
        p.end()
    grid._traced(part, t0)


# ============================================================================== cells
class CellView(QTableView):
    """The cells part (objectName ``gridCells``; accessibleName ``"Data: {path}"``). UI thread."""

    def __init__(self, grid: DataGrid) -> None:
        super().__init__(grid)
        self._grid = grid
        self.setObjectName("gridCells")
        self.setAccessibleName("Data")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.horizontalHeader().hide()
        self.verticalHeader().hide()
        self.setCornerButtonEnabled(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setTabKeyNavigation(False)  # Tab leaves the grid (7 #3)
        self.setAutoScroll(False)
        self.setDragEnabled(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Right-button presses reach mousePressEvent and no context-menu event follows: the
        # grid makes the clicked cell current first, then asks for the menu (4.4.7).
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        vp = self.viewport()
        vp.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        vp.setAutoFillBackground(False)
        vp.setAttribute(Qt.WidgetAttribute.WA_Hover, False)
        vp.setMouseTracking(True)  # the pointing-hand cursor over link text

    # ------------------------------------------------------------------ the shell never moves
    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        """The grid moves the pixels itself (``QWidget.scroll`` on the viewport)."""

    def scrollTo(  # noqa: N802
        self,
        index: QModelIndex | QPersistentModelIndex,
        hint: QAbstractItemView.ScrollHint = QAbstractItemView.ScrollHint.EnsureVisible,
    ) -> None:
        """Nothing: the window model always shows what is on screen."""

    def keyboardSearch(self, search: str) -> None:  # noqa: N802
        """No type-ahead in the grid (letters do nothing, 6.2) and no ``data()`` scan [C6]."""

    # ------------------------------------------------------------------ events
    def event(self, e: QEvent) -> bool:
        try:
            kind = e.type()
            if kind == QEvent.Type.ShortcutOverride:
                if self._grid._takes_shortcut(e):  # type: ignore[arg-type]
                    e.accept()
                    return True
            elif kind == QEvent.Type.ToolTip:
                help_event: QHelpEvent = e  # type: ignore[assignment]
                pos = self.viewport().mapFrom(self, help_event.pos())
                self._grid._cell_tooltip(pos, help_event.globalPos())
                return True
        except Exception:
            log_override_error(self, "event")
        return super().event(e)

    def viewportEvent(self, e: QEvent) -> bool:  # noqa: N802
        try:
            kind = e.type()
            if kind == QEvent.Type.ToolTip:
                help_event: QHelpEvent = e  # type: ignore[assignment]
                self._grid._cell_tooltip(help_event.pos(), help_event.globalPos())
                return True
            if kind in _HOVER_EVENTS:
                return False  # no hover index: it would repaint cells under the pointer
            if kind == QEvent.Type.Leave:
                self._grid._cells_leave()
        except Exception:
            log_override_error(self, "viewportEvent")
            return False
        return super().viewportEvent(e)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            _paint(self, self._grid, "cells", event, self.viewport())
        except Exception:
            log_override_error(self, "paintEvent")

    @guarded
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if self._grid._key(event):
            event.accept()
        else:
            event.ignore()

    @guarded
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self._grid._wheel(event)

    @guarded
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._cells_press(event)

    @guarded
    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._cells_move(event)

    @guarded
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._cells_release(event)

    @guarded
    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._cells_double_click(event)

    @guarded
    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.viewport().update()  # selection and ring colours follow the focus

    @guarded
    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.viewport().update()


# ============================================================================== painted strips
class _Part(QWidget):
    """An opaque painted part that forwards its events to the grid."""

    _part = ""

    def __init__(self, grid: DataGrid) -> None:
        super().__init__(grid)
        self._grid = grid
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAutoFillBackground(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            _paint(self, self._grid, self._part, event, self)
        except Exception:
            log_override_error(self, "paintEvent")

    @guarded
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self._grid._wheel(event)

    @guarded
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._part_press(self._part, event)

    @guarded
    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._part_move(self._part, event)

    @guarded
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._part_release(self._part, event)

    @guarded
    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._grid._part_double_click(self._part, event)

    def event(self, e: QEvent) -> bool:
        try:
            if e.type() == QEvent.Type.ToolTip:
                help_event: QHelpEvent = e  # type: ignore[assignment]
                self._grid._part_tooltip(self._part, help_event.pos(), help_event.globalPos())
                return True
            if e.type() == QEvent.Type.Leave:
                self.unsetCursor()
        except Exception:
            log_override_error(self, "event")
        return super().event(e)


class HeaderStrip(_Part):
    """Column headers (objectName ``gridHeader``; accessibleName "Column headers"): click
    selects the column, drag reorders, edge drag resizes, edge double-click fits."""

    _part = "header"

    def __init__(self, grid: DataGrid) -> None:
        super().__init__(grid)
        self.setObjectName("gridHeader")
        self.setAccessibleName("Column headers")
        self.setMouseTracking(True)  # the resize cursor over column edges


class IndexColumn(_Part):
    """The pinned row numbers (objectName ``gridIndex``; accessibleName "Row numbers"): click
    and drag select rows."""

    _part = "index"

    def __init__(self, grid: DataGrid) -> None:
        super().__init__(grid)
        self.setObjectName("gridIndex")
        self.setAccessibleName("Row numbers")


class RowLabelColumn(_Part):
    """The row dimension's scale values (objectName ``gridRowLabels``; accessibleName
    ``"Row labels: {scale}"``), shown when the row dimension has a scale; click and drag select
    rows as on the index."""

    _part = "labels"

    def __init__(self, grid: DataGrid) -> None:
        super().__init__(grid)
        self.setObjectName("gridRowLabels")
        self.setAccessibleName("Row labels")


class CornerWidget(_Part):
    """The corner above the index (objectName ``gridCorner``; accessibleName "Select all
    cells"): shows the row dimension's label; a click selects all cells."""

    _part = "corner"

    def __init__(self, grid: DataGrid) -> None:
        super().__init__(grid)
        self.setObjectName("gridCorner")
        self.setAccessibleName("Select all cells")

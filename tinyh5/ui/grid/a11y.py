"""``WindowA11yModel``: the visible window of the data grid as a real table for screen readers.

PySide6 cannot implement ``QAccessibleTableInterface`` (it is not bound), and cocoa builds an
accessible table only from that interface, so a custom-painted grid would expose nothing [GR11].
The grid's cells part is therefore a ``QTableView`` shell (``parts.CellView``) whose model is
this window: the rows and columns currently on screen, at most a viewport of rows plus two by the
visible columns, never a 64-bit count (rule 0.12; ``QHeaderView`` overflows above 89,478,485 rows
[GR1]). Screen readers then see a table whose row headers carry the 64-bit row numbers
(``"26,843,545,550"``), whose column headers carry the column name and type, and whose cells
carry the texts the grid paints ("Loading" for a placeholder) [UX20].

:meth:`WindowA11yModel.sync` moves the window. It runs once scrolling has settled
(:data:`SETTLE_MS` after the last scroll; :meth:`WindowA11yModel.schedule` restarts that timer),
not per wheel event, and always, not only when ``QAccessible.isActive()`` (False offscreen, so
tests could not cover it; 0.09-0.12 ms per sync) [GR11]. It resets the model between
``viewport.setAttribute(Qt.WA_UpdatesDisabled, True)`` and ``setAttribute(…, False)`` on every
attached view, so the reset does not repaint the cells the grid already painted (never
``setUpdatesEnabled``: re-enabling posts a full repaint, 18-27 ms at 2560×1440 DPR 2) [V5]. It
then sizes the view's (hidden) header sections to the painted rows and columns and mirrors the
current cell and the selection clipped to the window into the view's selection model, so the
accessible cells' rectangles and selected states match what is painted.

``data`` and ``headerData`` read the controller's text cache and tile store only (rule 0.13):
``DisplayRole`` and ``AccessibleTextRole`` are the cell text, ``AccessibleDescriptionRole`` the
column's type plus ", truncated", ", link to {path}" or ", not loaded"; no other role, no side
effect. UI thread.
"""

from __future__ import annotations

import operator
import weakref
from collections.abc import Callable, Sequence
from typing import Any, Final, Protocol

import shiboken6
from PySide6.QtCore import (
    QAbstractTableModel,
    QItemSelection,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import QAbstractItemView, QApplication, QTableView

from tinyh5.core.scrollmap import Axis
from tinyh5.services.cells import F_TRUNC
from tinyh5.services.gridgeom import CellSource, Selection64
from tinyh5.ui.theme import log_override_error

__all__ = [
    "LOADING_TEXT",
    "SETTLE_MS",
    "WINDOW_COLUMNS_MAX",
    "WINDOW_ROWS_MAX",
    "A11ySource",
    "WindowA11yModel",
]

#: Quiet time after the last scroll before the window follows [GR11].
SETTLE_MS: Final = 100
#: Text of a cell whose tile has not arrived.
LOADING_TEXT: Final = "Loading"
#: Bounds of the window whatever a caller passes (a 1440 px viewport holds 61 rows of 24 px and
#: 64 columns of the 40 px minimum width).
WINDOW_ROWS_MAX: Final = 1_024
WINDOW_COLUMNS_MAX: Final = 1_024

_DISPLAY: Final = Qt.ItemDataRole.DisplayRole
_ACCESSIBLE_TEXT: Final = Qt.ItemDataRole.AccessibleTextRole
_ACCESSIBLE_DESCRIPTION: Final = Qt.ItemDataRole.AccessibleDescriptionRole
_UPDATES_DISABLED: Final = Qt.WidgetAttribute.WA_UpdatesDisabled

type Window = tuple[int, int, Sequence[tuple[int, int, int, int]]]


class A11ySource(CellSource, Protocol):
    """What the window model reads: the painter's :class:`CellSource` plus the controller's cell
    queries, row axis and selection (``GridController`` implements all of it; no I/O)."""

    @property
    def rows(self) -> Axis: ...

    @property
    def selection(self) -> Selection64: ...

    def cell_flags(self, row: int, logical: int) -> int | None: ...

    def reference(
        self, row: int, logical: int
    ) -> tuple[int, str, tuple[tuple[int, int], ...] | None] | None: ...


class WindowA11yModel(QAbstractTableModel):
    """The grid's visible window as a table model (UI thread). ``synced`` is emitted after
    every :meth:`sync`."""

    synced = Signal()

    def __init__(self, controller: A11ySource, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._first = 0
        self._nrows = 0
        self._columns: tuple[tuple[int, int, int, int], ...] = ()
        self._views: list[weakref.ref[QAbstractItemView]] = []
        self._looked_up = False
        self._window: Callable[[], Window] | None = None
        self._syncs = 0
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._on_settled)

    # ------------------------------------------------------------------ window
    @property
    def controller(self) -> A11ySource:
        return self._controller

    @property
    def first_row(self) -> int:
        """The 64-bit row of window row 0."""
        return self._first

    @property
    def columns(self) -> tuple[tuple[int, int, int, int], ...]:
        """``(visual, logical, x in view, width)`` of the window's columns."""
        return self._columns

    @property
    def sync_count(self) -> int:
        """How many times :meth:`sync` ran (tests, debug overlay)."""
        return self._syncs

    def attach(self, view: QAbstractItemView) -> None:
        """The view whose viewport :meth:`sync` keeps from repainting and whose selection model
        it mirrors (the grid's ``CellView``). Without one, :meth:`sync` finds the views showing
        this model once by itself."""
        if view.model() is not self:
            view.setModel(self)
        if not any(ref() is view for ref in self._views):
            self._views.append(weakref.ref(view))
        self._prepare(view)

    def set_window_provider(self, provider: Callable[[], Window] | None) -> None:
        """``provider()`` gives ``(first_row, nrows, columns)`` of the viewport when the settle
        timer fires (:meth:`schedule`)."""
        self._window = provider

    def schedule(self) -> None:
        """Restart the settle timer: :meth:`sync` runs :data:`SETTLE_MS` after the last call
        (each scroll calls it; nothing happens per wheel event)."""
        self._settle.start()

    def cancel(self) -> None:
        """Stop a pending settle (dataset closed)."""
        self._settle.stop()

    def clear(self) -> None:
        """An empty window (no dataset)."""
        self._settle.stop()
        self.sync(0, 0, ())

    def sync(
        self, first_row: int, nrows: int, columns: Sequence[tuple[int, int, int, int]]
    ) -> None:
        """Move the window to rows ``[first_row, first_row + nrows)`` and ``columns``
        (``ColumnLayout.visible`` tuples), without repainting the attached views, and mirror the
        current cell and the visible part of the selection into their selection models."""
        first = max(0, operator.index(first_row))
        count = self._controller.rows.count
        n = max(0, min(operator.index(nrows), WINDOW_ROWS_MAX, count - first))
        cols = tuple(
            (operator.index(v), operator.index(lg), operator.index(x), operator.index(w))
            for v, lg, x, w in columns[:WINDOW_COLUMNS_MAX]
        )
        views = self._live_views()
        disabled: list[QAbstractItemView] = []
        for view in views:
            vp = view.viewport()
            if not vp.testAttribute(_UPDATES_DISABLED):
                vp.setAttribute(_UPDATES_DISABLED, True)
                disabled.append(view)
        try:
            self.beginResetModel()
            self._first = first if n else 0
            self._nrows = n
            self._columns = cols if n else ()
            self.endResetModel()
            for view in views:
                self._mirror(view)
        finally:
            for view in disabled:
                if shiboken6.isValid(view):
                    view.viewport().setAttribute(_UPDATES_DISABLED, False)
        self._syncs += 1
        self.synced.emit()

    # ------------------------------------------------------------------ views
    def _prepare(self, view: QAbstractItemView) -> None:
        if isinstance(view, QTableView):
            view.horizontalHeader().setMinimumSectionSize(1)
            view.verticalHeader().setMinimumSectionSize(1)

    def _live_views(self) -> list[QAbstractItemView]:
        live = [v for v in (ref() for ref in self._views) if v is not None and _valid(v)]
        live = [v for v in live if v.model() is self]
        if not live and not self._looked_up:
            # attach() was not called: find the views of this model once (a widget scan)
            self._looked_up = True
            for widget in QApplication.allWidgets():
                if isinstance(widget, QAbstractItemView) and widget.model() is self:
                    self._views.append(weakref.ref(widget))
                    self._prepare(widget)
                    live.append(widget)
        self._views = [weakref.ref(v) for v in live]
        return live

    def _mirror(self, view: QAbstractItemView) -> None:
        """Header sections as painted, current cell and selection, scroll position as painted
        (last: a new current index may scroll the view)."""
        rows = self._controller.rows
        cols = self._columns
        table = view if isinstance(view, QTableView) else None
        if table is not None:
            h = rows.item_px
            vh = table.verticalHeader()
            if vh.defaultSectionSize() != h:
                vh.setDefaultSectionSize(h)
            hh = table.horizontalHeader()
            # Resizing sections tells the view through sectionResized, which repaints the
            # viewport on a later timer (after updates are enabled again); size them silently
            # and lay the view out now instead.
            blocked = hh.blockSignals(True)
            try:
                for i, (_v, _lg, _x, w) in enumerate(cols):
                    if hh.sectionSize(i) != w:
                        hh.resizeSection(i, w)
            finally:
                hh.blockSignals(blocked)
            table.updateGeometries()
        sm: QItemSelectionModel | None = view.selectionModel()  # None without a model
        if sm is not None and sm.model() is self:
            self._mirror_selection(sm)
        if table is not None:
            dy = rows.first_item_shift if self._nrows else 0
            dx = -cols[0][2] if cols else 0
            table.verticalScrollBar().setValue(dy)
            table.horizontalScrollBar().setValue(dx)
            # The grid's CellView ignores scrollContentsBy (it blits its own pixels), which is
            # where QTableView moves its headers: place them directly so that every cell's
            # visualRect is the painted cell.
            table.verticalHeader().setOffset(dy)
            table.horizontalHeader().setOffset(dx)

    def _mirror_selection(self, sm: QItemSelectionModel) -> None:
        cols = self._columns
        selection = self._controller.selection
        where = {v: j for j, (v, _lg, _x, _w) in enumerate(cols)}
        cr, cv = selection.current
        if self._first <= cr < self._first + self._nrows and cv in where:
            sm.setCurrentIndex(
                self.index(cr - self._first, where[cv]),
                QItemSelectionModel.SelectionFlag.NoUpdate,
            )
        else:
            sm.clearCurrentIndex()
        picked = QItemSelection()
        if cols and self._nrows:
            visual = [c[0] for c in cols]
            for g in selection.clipped(
                self._first, self._first + self._nrows, min(visual), max(visual) + 1
            ):
                js = sorted(where[v] for v in range(g.c0, g.c1) if v in where)
                for j0, j1 in _runs(js):
                    picked.select(
                        self.index(g.r0 - self._first, j0), self.index(g.r1 - 1 - self._first, j1)
                    )
        sm.select(picked, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _on_settled(self) -> None:
        try:
            provider = self._window
            if provider is not None:
                self.sync(*provider())
        except Exception:
            log_override_error(self, "_on_settled")

    # ------------------------------------------------------------------ Qt model API
    def rowCount(self, parent: QModelIndex | QPersistentModelIndex | None = None) -> int:  # noqa: N802
        try:
            if parent is not None and parent.isValid():
                return 0
            return self._nrows
        except Exception:
            log_override_error(self, "rowCount")
            return 0

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex | None = None) -> int:  # noqa: N802
        try:
            if parent is not None and parent.isValid():
                return 0
            return len(self._columns)
        except Exception:
            log_override_error(self, "columnCount")
            return 0

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        try:
            if not self._cell(index):
                return Qt.ItemFlag.NoItemFlags
            return (
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemNeverHasChildren
            )
        except Exception:
            log_override_error(self, "flags")
            return Qt.ItemFlag.NoItemFlags

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = _DISPLAY) -> object:
        try:
            if role not in (_DISPLAY, _ACCESSIBLE_TEXT, _ACCESSIBLE_DESCRIPTION):
                return None
            if not self._cell(index):
                return None
            row = self._first + index.row()
            if row >= self._controller.rows.count:  # the dataset changed since the last sync
                return None
            visual, logical, _x, _w = self._columns[index.column()]
            cells = self._controller.column_cells(visual, logical, row, row + 1)
            text = cells.texts[0] if cells.texts else None
            if role != _ACCESSIBLE_DESCRIPTION:
                return LOADING_TEXT if text is None else text
            parts = [self._controller.header(logical)[1]]
            if text is None:
                parts.append("not loaded")
            else:
                flags = self._controller.cell_flags(row, logical)
                if flags is not None and flags & F_TRUNC:
                    parts.append("truncated")
                ref = self._controller.reference(row, logical)
                if ref is not None:
                    parts.append(f"link to {ref[1]}")
            return ", ".join(p for p in parts if p)
        except Exception:
            log_override_error(self, "data")
            return None

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = _DISPLAY
    ) -> object:
        try:
            if role not in (_DISPLAY, _ACCESSIBLE_TEXT):
                return None
            if orientation == Qt.Orientation.Vertical:
                if 0 <= section < self._nrows:
                    return f"{self._first + section:,}"
                return None
            if 0 <= section < len(self._columns):
                line1, line2 = self._controller.header(self._columns[section][1])
                name = LOADING_TEXT if line1 is None else line1
                return f"{name}\n{line2}" if line2 else name
            return None
        except Exception:
            log_override_error(self, "headerData")
            return None

    def _cell(self, index: QModelIndex | QPersistentModelIndex) -> bool:
        return (
            index.isValid()
            and not index.parent().isValid()
            and 0 <= index.row() < self._nrows
            and 0 <= index.column() < len(self._columns)
        )


def _valid(obj: Any) -> bool:
    return bool(shiboken6.isValid(obj))


def _runs(sorted_items: Sequence[int]) -> list[tuple[int, int]]:
    """Consecutive runs ``(first, last)`` of sorted ints."""
    out: list[tuple[int, int]] = []
    for j in sorted_items:
        if out and j == out[-1][1] + 1:
            out[-1] = (out[-1][0], j)
        else:
            out.append((j, j))
    return out

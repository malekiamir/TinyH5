"""The object tree's view: a ``QTableView`` with tree conventions (contract 4.6). UI thread.

* Keys: Right expands (or moves to the first child), Left collapses (or moves to the parent),
  Return/Enter activates (toggle a group, retry an ERROR row, show a MORE window, otherwise
  ``activatedRef`` for navigation), Space toggles groups and file rows, Ctrl/Cmd+C copies the
  row's path, the Menu key and Shift+F10 request the context menu at the current row. These
  keys reach :meth:`FlatTreeView.keyPressEvent` only when no action shortcut takes them: the
  registry's ``tree.activate`` / ``tree.toggle`` / ``edit.copy`` handlers call
  :meth:`~FlatTreeView.activate_current`, :meth:`~FlatTreeView.toggle_current` and
  :meth:`~FlatTreeView.copy_path`, the same code.
* Mouse: a click on the arrow toggles; a double click toggles groups and activates others; a
  right click selects the row and requests the context menu (``contextRequested``; the menu
  itself is built by ``ActionRegistry.context_menu`` from registry actions only).
* Scroll anchoring: ``QTableView`` keeps the pixel offset when rows are inserted or removed
  above the top row, so the content would jump; the view moves the scroll bar by the rows
  that changed above it [T19].
* Painting reports the rows in the viewport to the model (``rows_painted``): pages and badges
  follow what is painted, never ``data()`` [C6].
* Type-ahead searches the current row's loaded sibling names, never ``model.match``: Qt's
  default scans every row through ``data()``, 64-71 ms per keystroke at 20,004 rows [C6].
"""

from __future__ import annotations

import contextlib
import time
from typing import Any, Literal

from PySide6.QtCore import (
    QAbstractItemModel,
    QItemSelectionModel,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    Qt,
    Signal,
)
from PySide6.QtGui import QContextMenuEvent, QGuiApplication, QKeyEvent, QMouseEvent, QPaintEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHeaderView,
    QTableView,
    QWidget,
)

from tinyh5.services.types import Kind
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.tree.delegate import arrow_rect
from tinyh5.ui.tree.filter import FILTER_SLICE_ROWS
from tinyh5.ui.tree.model import FlatTreeModel, RowRef, RowState

__all__ = ["BADGE_COLUMN_WIDTH", "SIZE_COLUMN_WIDTH", "FlatTreeView", "Reason"]

type Reason = Literal["mouse", "keyboard", "program"]

#: Initial widths of the Type (badge) and Size columns (px); the Name column stretches.
BADGE_COLUMN_WIDTH = 170
SIZE_COLUMN_WIDTH = 80

_MORE = frozenset({int(Kind.MORE_BEFORE), int(Kind.MORE_AFTER)})
_TOGGLE_KINDS = frozenset({int(Kind.GROUP), int(Kind.FILE)})
_ARROW_STATES = frozenset({int(RowState.COLLAPSED), int(RowState.EXPANDED), int(RowState.LOADING)})
_MOD_MASK = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)


class FlatTreeView(QTableView):
    """Tree keyboard and mouse conventions on a flat table (UI thread)."""

    activatedRef = Signal(object)  # noqa: N815  RowRef: Enter / double click on a leaf or link
    #: One object: the tuple ``(RowRef | None, reason)``, reason "mouse", "keyboard" or
    #: "program" (contract 4.6).
    currentRefChanged = Signal(object)  # noqa: N815
    contextRequested = Signal(object, QPoint)  # noqa: N815  (RowRef, global position)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("treeView")
        self.setAccessibleName("Object tree")
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setCornerButtonEnabled(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setTabKeyNavigation(False)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setAlternatingRowColors(True)  # the delegate paints the stripe itself
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.DefaultContextMenu)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        vh = self.verticalHeader()
        vh.hide()
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setMinimumSectionSize(Space.ROW)
        vh.setDefaultSectionSize(Space.ROW)
        vh.setAccessibleName("Tree rows")
        hh = self.horizontalHeader()
        hh.setAccessibleName("Tree columns")
        hh.setHighlightSections(False)
        hh.setStretchLastSection(False)
        self._reason: Reason = "program"
        self._anchor_rows = 0
        self._select_after_remove: int | None = None
        self._saved_ref: RowRef | None = None
        self._last_ref: RowRef | None = None
        self._ta_text = ""
        self._ta_time = 0.0
        self._connected: QAbstractItemModel | None = None

    # ------------------------------------------------------------------ model
    def flat_model(self) -> FlatTreeModel | None:
        model = self.model()
        return model if isinstance(model, FlatTreeModel) else None

    def setModel(self, model: QAbstractItemModel | None) -> None:  # noqa: N802
        old = self._connected
        if old is not None:
            for signal, slot in self._model_slots(old):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(slot)
            self._connected = None
        # Row slots are connected before QAbstractItemView's own connections (made in
        # setModel): Qt calls slots in connection order, and the selection model moves the
        # current index in its rowsAboutToBeRemoved handler, so the view must see a removal
        # first. Reset slots are connected after: the view clears the selection on reset, and
        # the selection is restored after that.
        if model is not None:
            for signal, slot in self._model_slots(model)[:4]:
                signal.connect(slot)
            self._connected = model
        super().setModel(model)
        if model is None:
            return
        for signal, slot in self._model_slots(model)[4:]:
            signal.connect(slot)
        selection: QItemSelectionModel | None = self.selectionModel()
        if selection is not None:
            selection.currentRowChanged.connect(self._on_current_changed)
        hh = self.horizontalHeader()
        if hh.count() >= 3:
            hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
            hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
            hh.resizeSection(1, BADGE_COLUMN_WIDTH)
            hh.resizeSection(2, SIZE_COLUMN_WIDTH)

    def _model_slots(self, model: QAbstractItemModel) -> list[tuple[Any, Any]]:
        return [
            (model.rowsAboutToBeInserted, self._before_insert),
            (model.rowsInserted, self._after_insert),
            (model.rowsAboutToBeRemoved, self._before_remove),
            (model.rowsRemoved, self._after_remove),
            (model.modelAboutToBeReset, self._before_reset),
            (model.modelReset, self._after_reset),
        ]

    # ------------------------------------------------------------------ public API
    def select_flat(self, flat: int, *, center: bool = True) -> None:
        """Make row ``flat`` current and selected, scrolled into view (centred)."""
        model: QAbstractItemModel | None = self.model()
        selection: QItemSelectionModel | None = self.selectionModel()
        if model is None or selection is None or not 0 <= flat < model.rowCount():
            return
        index = model.index(flat, 0)
        selection.setCurrentIndex(
            index,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        hint = (
            QAbstractItemView.ScrollHint.PositionAtCenter
            if center
            else QAbstractItemView.ScrollHint.EnsureVisible
        )
        self.scrollTo(index, hint)

    def current_ref(self) -> RowRef | None:
        model = self.flat_model()
        current = self.currentIndex()
        if model is None or not current.isValid():
            return None
        return model.ref_at(current.row())

    def toggle_current(self) -> None:
        """``tree.toggle``: expand or collapse the current group or file row."""
        model = self.flat_model()
        current = self.currentIndex()
        if model is None or not current.isValid() or model.filtering:
            return
        info = model.paint_info(current.row())
        if info is not None and info.kind in _TOGGLE_KINDS:
            model.toggle_row(current.row())

    def activate_current(self) -> None:
        """``tree.activate``: toggle a group, retry an ERROR row, show a MORE row's links,
        otherwise emit ``activatedRef`` (links and leaves navigate)."""
        model = self.flat_model()
        current = self.currentIndex()
        if model is None or not current.isValid():
            return
        self._activate(model, current.row(), double_click=False)

    def copy_path(self) -> None:
        """``edit.copy`` on a row: the object's path (a file row: the file's path)."""
        model = self.flat_model()
        ref = self.current_ref()
        if model is None or ref is None:
            return
        text = ref.path
        if ref.kind in (Kind.FILE, Kind.FILE_OPENING, Kind.FILE_ERROR):
            text = model.file_path(ref.file_id) or ref.path
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def open_context_menu(self) -> None:
        """Request the context menu at the bottom-left of the current row (Menu key,
        Shift+F10)."""
        model = self.flat_model()
        current = self.currentIndex()
        if model is None or not current.isValid():
            return
        ref = model.ref_at(current.row())
        if ref is None:
            return
        rect = self.visualRect(current.siblingAtColumn(0))
        self.contextRequested.emit(ref, self.viewport().mapToGlobal(rect.bottomLeft()))

    # ------------------------------------------------------------------ helpers
    def _activate(self, model: FlatTreeModel, flat: int, *, double_click: bool) -> None:
        info = model.paint_info(flat)
        if info is None:
            return
        kind = info.kind
        if kind in _MORE or kind == Kind.FILE_ERROR or info.state == RowState.ERROR:
            model.activate_row(flat)
            return
        if kind in _TOGGLE_KINDS:
            if not model.filtering:
                model.activate_row(flat)
            return
        if kind == Kind.FILE_OPENING:
            return
        ref = model.ref_at(flat)
        if ref is not None:
            self.activatedRef.emit(ref)
        del double_click

    def _arrow_hit(self, model: FlatTreeModel, index: QModelIndex, x: float) -> bool:
        if index.column() != 0 or model.filtering:
            return False
        info = model.paint_info(index.row())
        if info is None or info.state not in _ARROW_STATES:
            return False
        arrow = arrow_rect(self.visualRect(index), info.level)
        return arrow.left() - Space.HALF <= x < arrow.right() + 1 + Space.HALF

    def _key_right(self, model: FlatTreeModel, flat: int) -> None:
        info = model.paint_info(flat)
        if info is None:
            return
        if info.state == RowState.COLLAPSED and info.kind in _TOGGLE_KINDS:
            if not model.filtering:
                model.expand_row(flat)
            return
        if info.state == RowState.EXPANDED:
            nxt = model.paint_info(flat + 1)
            if nxt is not None and nxt.level > info.level:
                self._reason = "keyboard"
                self.select_flat(flat + 1, center=False)

    def _key_left(self, model: FlatTreeModel, flat: int) -> None:
        info = model.paint_info(flat)
        if info is None:
            return
        if (
            info.kind in _TOGGLE_KINDS
            and info.state in (RowState.EXPANDED, RowState.LOADING)
            and not model.filtering
        ):
            model.collapse_row(flat)
            return
        parent = model.parent_flat(flat)
        if parent is not None:
            self._reason = "keyboard"
            self.select_flat(parent, center=False)

    # ------------------------------------------------------------------ events
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            model = self.flat_model()
            if model is None:
                super().keyPressEvent(event)
                return
            key = event.key()
            mods = event.modifiers()
            plain = not (mods & _MOD_MASK)
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            if key == Qt.Key.Key_Menu or (key == Qt.Key.Key_F10 and shift and plain):
                self.open_context_menu()
                event.accept()
                return
            current = self.currentIndex()
            if current.isValid():
                flat = current.row()
                if key == Qt.Key.Key_Right and plain and not shift:
                    self._key_right(model, flat)
                    event.accept()
                    return
                if key == Qt.Key.Key_Left and plain and not shift:
                    self._key_left(model, flat)
                    event.accept()
                    return
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and plain:
                    self.activate_current()
                    event.accept()
                    return
                if key == Qt.Key.Key_Space and plain and not shift:
                    self.toggle_current()
                    event.accept()
                    return
                ctrl_only = (mods & _MOD_MASK) == Qt.KeyboardModifier.ControlModifier
                if key == Qt.Key.Key_C and ctrl_only and not shift:
                    self.copy_path()
                    event.accept()
                    return
            self._reason = "keyboard"
            super().keyPressEvent(event)
        except Exception:
            log_override_error(self, "keyPressEvent")
        finally:
            self._reason = "program"

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            model = self.flat_model()
            pos = event.position().toPoint()
            index = self.indexAt(pos)
            if (
                model is not None
                and index.isValid()
                and event.button() == Qt.MouseButton.LeftButton
                and self._arrow_hit(model, index, event.position().x())
            ):
                model.toggle_row(index.row())
                event.accept()
                return
            self._reason = "mouse"
            super().mousePressEvent(event)
        except Exception:
            log_override_error(self, "mousePressEvent")
        finally:
            self._reason = "program"

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            model = self.flat_model()
            index = self.indexAt(event.position().toPoint())
            if model is None or not index.isValid() or event.button() != Qt.MouseButton.LeftButton:
                super().mouseDoubleClickEvent(event)
                return
            if self._arrow_hit(model, index, event.position().x()):
                model.toggle_row(index.row())
            else:
                self._activate(model, index.row(), double_click=True)
            event.accept()
        except Exception:
            log_override_error(self, "mouseDoubleClickEvent")

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        try:
            if event.reason() == QContextMenuEvent.Reason.Keyboard:
                self.open_context_menu()
                event.accept()
                return
            model = self.flat_model()
            index = self.indexAt(event.pos())
            if model is None or not index.isValid():
                return
            if self.currentIndex().row() != index.row():
                self._reason = "mouse"
                self.select_flat(index.row(), center=False)
            ref = model.ref_at(index.row())
            if ref is not None:
                self.contextRequested.emit(ref, event.globalPos())
            event.accept()
        except Exception:
            log_override_error(self, "contextMenuEvent")
        finally:
            self._reason = "program"

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        try:
            model = self.flat_model()
            if model is None:
                return
            count = model.rowCount()
            if count == 0:
                return
            first = self.rowAt(0)
            if first < 0:
                return
            last = self.rowAt(self.viewport().height() - 1)
            if last < 0:
                last = count - 1
            model.rows_painted(first, last)
        except Exception:
            log_override_error(self, "paintEvent")

    def keyboardSearch(self, search: str) -> None:  # noqa: N802
        """Type-ahead over the current row's loaded siblings (prefix, case-insensitive,
        starting after the current row and wrapping, at most 50,000 names); never
        ``model.match`` or ``data()``, never a page or badge request [C6]."""
        try:
            model = self.flat_model()
            if model is None or not search:
                return
            # perf_counter: Python 3.12's monotonic steps by 15.6 ms on Windows, so two quick
            # keystrokes there could look simultaneous (no interval passed between them)
            now = time.perf_counter()
            interval = QApplication.keyboardInputInterval() / 1000.0
            if now - self._ta_time > interval:
                self._ta_text = ""
            self._ta_time = now
            self._ta_text += search
            text = self._ta_text.casefold()
            repeated = len(set(text)) == 1
            query = text[0] if repeated else text
            current = self.currentIndex()
            flat = current.row() if current.isValid() else 0
            found = model.sibling_names(flat)
            if found is None:
                return
            names, local, _first = found
            count = len(names)
            if local < 0 or local >= count:
                start = 0
            elif repeated or not current.isValid():
                start = local + 1 if current.isValid() else 0
            else:
                start = local
            width = len(query)
            for step in range(min(count, FILTER_SLICE_ROWS)):
                i = (start + step) % count
                if names[i][:width].casefold().startswith(query):
                    target = model.flat_of_sibling(flat, i)
                    if target is not None:
                        self._reason = "keyboard"
                        self.select_flat(target, center=False)
                        return
        except Exception:
            log_override_error(self, "keyboardSearch")
        finally:
            self._reason = "program"

    # ------------------------------------------------------------------ model signals
    def _on_current_changed(
        self, current: QModelIndex | QPersistentModelIndex, _previous: object
    ) -> None:
        try:
            model = self.flat_model()
            ref = model.ref_at(current.row()) if model is not None and current.isValid() else None
            if ref is not None:
                self._last_ref = ref
            self.currentRefChanged.emit((ref, self._reason))
        except Exception:
            log_override_error(self, "_on_current_changed")

    def _top_row(self) -> int:
        return self.rowAt(0)

    def _before_insert(self, _parent: QModelIndex, first: int, last: int) -> None:
        try:
            top = self._top_row()
            self._anchor_rows = (last - first + 1) if (top >= 0 and first <= top) else 0
        except Exception:
            log_override_error(self, "_before_insert")

    def _after_insert(self, _parent: QModelIndex, _first: int, _last: int) -> None:
        try:
            if self._anchor_rows:
                self._shift(self._anchor_rows)
                self._anchor_rows = 0
        except Exception:
            log_override_error(self, "_after_insert")

    def _before_remove(self, _parent: QModelIndex, first: int, last: int) -> None:
        try:
            top = self._top_row()
            self._anchor_rows = -(min(last, top - 1) - first + 1) if 0 <= first < top else 0
            current = self.currentIndex()
            self._select_after_remove = None
            if current.isValid() and first <= current.row() <= last:
                self._select_after_remove = self._replacement_row(first)
        except Exception:
            log_override_error(self, "_before_remove")

    def _replacement_row(self, first: int) -> int:
        """Where the selection goes when its row is removed: the row above the removed
        range (the collapsed group), or for a removed file row the previous file row."""
        model = self.flat_model()
        if model is None or first <= 0:
            return 0
        info = model.paint_info(first)
        if info is not None and info.level == 0:
            parent = first - 1
            while parent > 0:
                above = model.paint_info(parent)
                if above is None or above.level == 0:
                    break
                parent -= 1
            return parent
        return first - 1

    def _after_remove(self, _parent: QModelIndex, _first: int, _last: int) -> None:
        try:
            if self._anchor_rows:
                self._shift(self._anchor_rows)
                self._anchor_rows = 0
            target = self._select_after_remove
            self._select_after_remove = None
            if target is not None:
                model: QAbstractItemModel | None = self.model()
                if model is not None and model.rowCount():
                    self.select_flat(min(target, model.rowCount() - 1), center=False)
        except Exception:
            log_override_error(self, "_after_remove")

    def _shift(self, rows: int) -> None:
        self.updateGeometries()  # the scroll range must include the new rows first
        bar = self.verticalScrollBar()
        bar.setValue(bar.value() + rows * self.verticalHeader().defaultSectionSize())

    def _before_reset(self) -> None:
        try:
            self._saved_ref = self.current_ref() or self._last_ref
        except Exception:
            log_override_error(self, "_before_reset")

    def _after_reset(self) -> None:
        """Keep the selection across a filter apply or clear when its row still exists. When
        the filter is cleared and the row is inside a collapsed group, its nearest visible
        group is selected instead."""
        try:
            ref = self._saved_ref
            self._saved_ref = None
            model = self.flat_model()
            if ref is None or model is None:
                return
            flat = model.flat_row_of(ref.file_id, ref.path)
            path = ref.path
            while flat is None and not model.filtering and path not in ("", "/"):
                path = path.rpartition("/")[0] or "/"
                flat = model.flat_row_of(ref.file_id, path)
            if flat is not None:
                self.select_flat(flat, center=True)
        except Exception:
            log_override_error(self, "_after_reset")

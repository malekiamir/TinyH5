"""``StatsPane``: the Column Statistics pane under the data grid (Milestone 5a contract 4.4.4,
5.2, 5.4).

Top to bottom: the title "Column Statistics" with the note of skipped columns beside it; the
table (accessible name "Column statistics table") with the columns "Column", "Values", "NaN",
"Min", "Max", "Mean", "Std" and "Status", one row per column of the
:class:`~tinyh5.ui.stats.controller.StatsController`, or in its place the controller's empty
text; and, under the table, the details of a failed row when its Details button is down
(the presented error's full text with Copy).

* **Cells.** Numbers are right-aligned; the NaN cell's tooltip counts NaN, +Inf and −Inf; the
  Std header's tooltip says "Population standard deviation"; every cell of a failed row has
  the presented message as its tooltip. The Status cell holds the status text and, when the
  row has some, its buttons: Compute Again (stopped), Restart Background Worker (unavailable,
  ``restartWorkerRequested``), Details and the presenter's Retry or temporary raise (failed).
* **Copy.** :meth:`StatsPane.copy_text` is the table as TSV with its header line; Copy
  (⌘C / Ctrl+C) with the table focused puts it on the clipboard.
* **Keyboard.** The table takes focus (Tab leaves it: Tab does not walk its cells), the row
  buttons follow it in the Tab chain.

The pane reads only the controller (no I/O, no pyqtgraph) and uses palette roles only, so a
theme switch needs nothing from it. Thread: UI.
"""

from __future__ import annotations

from typing import Final

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QFont, QGuiApplication, QKeyEvent, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.cells import tsv_field
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.stats_types import ColumnStatsState
from tinyh5.ui.errors import guarded
from tinyh5.ui.stats.controller import (
    ACTION_COMPUTE_AGAIN,
    ACTION_DETAILS,
    ACTION_RAISE,
    ACTION_RESTART,
    ACTION_RETRY,
    STATS_EMPTY_TEXT,
    StatsController,
)
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.tokens import Space

__all__ = ["COPY_TEXT", "HEADERS", "STATS_TITLE", "STD_TOOLTIP", "StatsPane"]

# Exact strings of contract 5.2 and 5.4.
STATS_TITLE: Final = "Column Statistics"
HEADERS: Final = ("Column", "Values", "NaN", "Min", "Max", "Mean", "Std", "Status")
STD_TOOLTIP: Final = "Population standard deviation"
COPY_TEXT: Final = "Copy"
_PANE_NAME: Final = "Column statistics"
_TABLE_NAME: Final = "Column statistics table"
_DETAILS_NAME: Final = "Error details"

_COL_LABEL: Final = 0
_COL_NAN: Final = 2
_COL_STATUS: Final = 7
#: Columns of numbers (right-aligned).
_NUMBER_COLS: Final = frozenset({1, 2, 3, 4, 5, 6})
#: Lines of a failed row's details shown before the text scrolls.
_DETAILS_LINES: Final = 6


class _StatusCell(QWidget):
    """A Status cell with buttons: the status text and one button per row action."""

    def __init__(
        self,
        text: str,
        actions: tuple[tuple[str, str], ...],
        ref: ColumnRef,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.row_actions = actions
        self.ref = ref  #: the column its buttons act on
        self.setAutoFillBackground(True)
        self.setBackgroundRole(QPalette.ColorRole.Base)
        self.label = QLabel(text, self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(Space.HALF, 0, Space.HALF, 0)
        layout.setSpacing(Space.HALF)
        layout.addWidget(self.label)
        self.buttons: list[QPushButton] = []
        for action_id, label in actions:
            button = QPushButton(label, self)
            button.setObjectName(f"action:{action_id}")
            button.setAutoDefault(False)
            if action_id == ACTION_DETAILS:
                button.setCheckable(True)
            layout.addWidget(button)
            self.buttons.append(button)
        layout.addStretch(1)

    def button(self, action_id: str) -> QPushButton | None:
        for (a, _), button in zip(self.row_actions, self.buttons, strict=True):
            if a == action_id:
                return button
        return None


class StatsPane(QWidget):
    """The Column Statistics pane (module notes). ``restartWorkerRequested()`` for a row's
    Restart Background Worker. objectName ``statsPane``. UI thread."""

    restartWorkerRequested = Signal()  # noqa: N815

    def __init__(self, controller: StatsController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("statsPane")
        self.setAccessibleName(_PANE_NAME)
        self.controller = controller
        #: The ref whose failure details are shown (None: hidden).
        self._details_ref: ColumnRef | None = None
        self._cells: dict[int, _StatusCell] = {}

        self.title = QLabel(STATS_TITLE, self)
        self.title.setObjectName("statsTitle")
        font = QFont(self.title.font())
        font.setBold(True)
        self.title.setFont(font)
        self.note = QLabel(self)
        self.note.setObjectName("statsNote")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.note.hide()

        self.empty = QLabel(STATS_EMPTY_TEXT, self)
        self.empty.setObjectName("statsEmpty")
        self.empty.setTextFormat(Qt.TextFormat.PlainText)
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setForegroundRole(QPalette.ColorRole.PlaceholderText)

        self.table = QTableWidget(0, len(HEADERS), self)
        self.table.setObjectName("statsTable")
        self.table.setAccessibleName(_TABLE_NAME)
        self.table.setHorizontalHeaderLabels(list(HEADERS))
        std = self.table.horizontalHeaderItem(HEADERS.index("Std"))
        if std is not None:
            std.setToolTip(STD_TOOLTIP)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setTabKeyNavigation(False)
        self.table.setWordWrap(False)
        self.table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        self.table.installEventFilter(self)
        self.table.hide()

        self.details = QWidget(self)
        self.details.setObjectName("statsDetails")
        self.details_title = QLabel(self.details)
        self.details_title.setTextFormat(Qt.TextFormat.PlainText)
        self.details_text = QPlainTextEdit(self.details)
        self.details_text.setReadOnly(True)
        self.details_text.setAccessibleName(_DETAILS_NAME)
        self.details_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        line = self.details_text.fontMetrics().lineSpacing()
        self.details_text.setMaximumHeight(_DETAILS_LINES * line + 2 * Space.S1)
        self.details_copy = QPushButton(COPY_TEXT, self.details)
        self.details_copy.setObjectName("statsDetailsCopy")
        self.details_copy.setAutoDefault(False)
        self.details_copy.clicked.connect(self._copy_details)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(Space.S1)
        top.addWidget(self.details_title, 1)
        top.addWidget(self.details_copy)
        box = QVBoxLayout(self.details)
        box.setContentsMargins(0, Space.HALF, 0, 0)
        box.setSpacing(Space.HALF)
        box.addLayout(top)
        box.addWidget(self.details_text)
        self.details.hide()
        self._details_copy_text = ""

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(Space.S1)
        head.addWidget(self.title)
        head.addWidget(self.note, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.HALF, Space.S1, Space.HALF)
        layout.setSpacing(Space.HALF)
        layout.addLayout(head)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.empty, 1)
        layout.addWidget(self.details)

        controller.changed.connect(self._refresh)
        self._refresh()

    # ================================================================== API (4.4.4)
    def copy_text(self) -> str:
        """The table as TSV, its header line first (fields quoted where they hold a TAB, a
        line break or a quote)."""
        c = self.controller
        rows = c.rows if c.empty_text is None else ()
        lines = ["\t".join(HEADERS)]
        lines.extend("\t".join(tsv_field(text) for text in self._row_texts(row)) for row in rows)
        return "\n".join(lines)

    def has_focus_within(self) -> bool:
        """The keyboard focus is on the pane or one of its parts (Copy acts on the pane)."""
        focus = QApplication.focusWidget()
        return focus is not None and (focus is self or self.isAncestorOf(focus))

    def status_cell(self, row: int) -> _StatusCell | None:
        """The Status cell widget of ``row`` when it has buttons (tests, the window)."""
        return self._cells.get(row)

    # ================================================================== rendering
    def _row_texts(self, row: ColumnStatsState) -> list[str]:
        """The eight cells of ``row``: its label, the statistics (empty while it has none) and
        the status."""
        c = self.controller
        texts = c.texts(row)
        if texts is None:
            values = ["", "", "", "", "", ""]
        else:
            values = [texts.values, texts.nan, texts.min, texts.max, texts.mean, texts.std]
        return [row.label, *values, c.status_text(row)]

    def _item(self, r: int, j: int) -> QTableWidgetItem:
        item = self.table.item(r, j)
        if item is None:
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            if j in _NUMBER_COLS:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(r, j, item)
        return item

    @guarded
    def _refresh(self) -> None:
        c = self.controller
        rows = c.rows
        note = c.note
        self.note.setText(note or "")
        self.note.setVisible(bool(note) and bool(rows))
        if c.empty_text is not None or not rows:
            self.empty.setText(c.empty_text or STATS_EMPTY_TEXT)
            self.table.hide()
            self._clear_cells()
            self.table.setRowCount(0)
            self.empty.show()
            self._show_details(None)
            return
        self.empty.hide()
        self.table.show()
        table = self.table
        if table.rowCount() != len(rows):
            self._clear_cells()
            table.setRowCount(len(rows))
        shown_details = False
        for r, row in enumerate(rows):
            texts = c.texts(row)
            cells = self._row_texts(row)
            tip = c.tooltip(row)
            for j, text in enumerate(cells):
                item = self._item(r, j)
                if item.text() != text:
                    item.setText(text)
                if j == _COL_NAN and texts is not None and tip is None:
                    item.setToolTip(texts.nan_tooltip)
                elif j == _COL_LABEL and tip is None:
                    item.setToolTip(row.label)
                else:
                    item.setToolTip(tip or "")
            self._place_status(r, row, cells[_COL_STATUS])
            if row.ref == self._details_ref and row.phase == "failed":
                shown_details = True
                self._fill_details(row)
        if not shown_details:
            self._show_details(None)
        for j in range(len(HEADERS) - 1):
            table.resizeColumnToContents(j)

    def _place_status(self, r: int, row: ColumnStatsState, text: str) -> None:
        """The Status cell's widget when the row has buttons (kept while they stay the same)."""
        actions = self.controller.row_actions(row)
        old = self._cells.get(r)
        if not actions:
            if old is not None:
                self._drop_cell(r)
            return
        if old is not None and old.row_actions == actions and old.ref == row.ref:
            old.label.setText(text)
            old.setToolTip(self.controller.tooltip(row) or "")
            details = old.button(ACTION_DETAILS)
            if details is not None:
                details.setChecked(self._details_ref == row.ref)
            return
        if old is not None:
            self._drop_cell(r)
        cell = _StatusCell(text, actions, row.ref)
        cell.setToolTip(self.controller.tooltip(row) or "")
        for (action_id, _), button in zip(actions, cell.buttons, strict=True):
            button.clicked.connect(
                lambda _checked=False, a=action_id, ref=row.ref: self._on_action(a, ref)
            )
            if action_id == ACTION_DETAILS:
                button.setChecked(self._details_ref == row.ref)
        self.table.setCellWidget(r, _COL_STATUS, cell)
        self._cells[r] = cell

    def _drop_cell(self, r: int) -> None:
        cell = self._cells.pop(r, None)
        if cell is not None:
            self.table.removeCellWidget(r, _COL_STATUS)  # the table deletes it later

    def _clear_cells(self) -> None:
        for r in list(self._cells):
            self._drop_cell(r)

    def _row_of(self, ref: ColumnRef) -> ColumnStatsState | None:
        for row in self.controller.rows:
            if row.ref == ref:
                return row
        return None

    # ================================================================== details
    def _fill_details(self, row: ColumnStatsState) -> None:
        presented = self.controller.presentation(row)
        if presented is None:
            self._show_details(None)
            return
        self.details_title.setText(f"{row.label}: {presented.title}")
        if self.details_text.toPlainText() != presented.copy_text:
            self.details_text.setPlainText(presented.copy_text)
        self._details_copy_text = presented.copy_text
        self.details.show()

    def _show_details(self, row: ColumnStatsState | None) -> None:
        if row is None:
            self._details_ref = None
            self._details_copy_text = ""
            self.details.hide()
            for cell in self._cells.values():
                details = cell.button(ACTION_DETAILS)
                if details is not None:
                    details.setChecked(False)
            return
        self._details_ref = row.ref
        self._fill_details(row)

    @guarded
    def _copy_details(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._details_copy_text)

    # ================================================================== slots
    @guarded
    def _on_action(self, action_id: str, ref: ColumnRef) -> None:
        c = self.controller
        row = self._row_of(ref)
        if action_id == ACTION_RESTART:
            self.restartWorkerRequested.emit()
        elif action_id in (ACTION_COMPUTE_AGAIN, ACTION_RETRY):
            c.compute_again()
        elif action_id == ACTION_RAISE and row is not None:
            amount = c.raise_amount(row)
            if amount is None:
                c.compute_again()
            else:
                c.raise_budget(amount)
        elif action_id == ACTION_DETAILS and row is not None:
            self._show_details(None if self._details_ref == ref else row)
            for r, cell in self._cells.items():
                button = cell.button(ACTION_DETAILS)
                if button is not None and r < len(c.rows):
                    button.setChecked(self._details_ref == c.rows[r].ref)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Copy with the table focused copies the whole table as TSV (not one cell)."""
        try:
            if (
                watched is self.table
                and event.type() == QEvent.Type.KeyPress
                and isinstance(event, QKeyEvent)
                and event.matches(QKeySequence.StandardKey.Copy)
            ):
                clipboard = QGuiApplication.clipboard()
                if clipboard is not None:
                    clipboard.setText(self.copy_text())
                event.accept()
                return True
        except Exception:
            log_override_error(self, "eventFilter")
        return super().eventFilter(watched, event)

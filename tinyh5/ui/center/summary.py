"""The center's object summary: a header and kind-specific cards (contract 4.8).

``show_object(file_id, path)`` bumps ``("summary", 0)`` and inspects the object; the cards come
from ``describe.summary_cards(info, group_stats, budget_total=...)``:

* **Header**: kind icon (32 px), name, path (data font, selectable, copy button), badge. The
  name and the path wrap (break opportunities, :func:`breakable`) and are shortened in the
  middle above ``DISPLAY_TEXT_MAX`` characters (:func:`elide_middle`); copying and the
  accessible description keep them whole. A name without spaces set the header's minimum
  width (the center scrolled sideways above about 57 characters), and a 100,000-character name
  laid out whole cost 650 ms per selection (review). The path is laid out left-to-right
  (:func:`left_to_right`) and the name left-aligned whatever their script.
* **Dataset**: Dimensions table, Type (``DtypeInfo.long`` in a data-font view that grows to 12
  lines, then scrolls), Storage (logical vs stored with a ratio bar in ``accent``, chunk grid,
  chunk-budget warning), Virtual sources and External files tables with their warning banners.
  A dataset of more than 25,000 chunks is sized by the worker: Stored size reads "Computing…"
  until ``storageSizeReady`` (``request_storage_size(view=("summary", 0))``), then the size,
  the compression ratio and the bar; "Not computed (background worker stopped)" while the
  worker is unavailable, computed again when it is back.
* **Group**: link count ("2,000,004 links", "1,000+ links (counting...)", "Empty group"),
  attributes, index, what the tree has loaded (``GroupStatsSource``, no I/O), "Expand in Tree".
  While the count is unknown the page asks the browse service for it (``request_count``) and
  shows the exact number when ``countReady`` arrives; "(count unavailable)" while the worker is
  unavailable. A group whose page failed (``show_page_error``) shows the presented page error
  as a ``Banner`` with Details, Copy and the presentation's actions (Retry emits
  ``retryPageRequested``).
* **Link**: target, kind, resolution or broken reason, "Go to Target" (soft links:
  ``navigateRequested`` with the normalised target) and "Open Target File" (external links:
  ``openFileRequested`` with the target file resolved next to the open file; disabled when the
  open file's path is unknown).
* **Named datatype**: the Type card.
* **File** (the root): path, size on disk, mode (normal / SWMR read / no locking), the core
  notice as an info banner, and "Refresh" (``refreshRequested(file_id)``), then the root group.

**Tables** (Milestone 5b, 5.4, 3.6.4): a pandas key's group (its ``NodeInfo.table_kind`` set
by the I/O inspect) gets the Table card first: the Table row, "Index", "Stored in" and every
plan note as a banner (a key shown as raw HDF5: its kind and the "Shown as raw HDF5: …" note).
The page describes the key's table target itself (one more inspect: the rows, the columns,
where they are stored and the index name); while the data grid holds that table (or a
dataset) the page also uses what the grid's open found (:meth:`ObjectSummaryPage.
set_grid_facts`: the plan's index type and zone, PyTables facts, CF coordinates) and builds
its cards again when the grid opens it. A table target given to :meth:`show_object` is
summarised as its group (rule 64: a path holding a NUL is never shown).

Loading shows skeleton cards after 120 ms; a failed inspect (or a failed open:
``show_error``) fills the page with an ``ErrorState``. Tables stripe their rows. The shown
``NodeInfo`` reserves its producer-measured ``Inspected.nbytes`` in ``decoded_strings`` without
borrow while it is shown (contract 3.6; the summary's copy is not the Inspector's cached one: a
2,340-field compound held 1.9 MB uncharged, review); a refused reservation still shows it, as
the Inspector shows an entry it cannot cache. UI thread only.
"""

from __future__ import annotations

import dataclasses
import ntpath
import os
import posixpath
from collections.abc import Callable
from typing import Final, cast

from PySide6.QtCore import QEvent, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QKeyEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.adapters import (
    TableColumn,
    TableKind,
    TablePlan,
    split_target,
    table_target,
)
from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, normalize_path
from tinyh5.core.util import fmt_bytes
from tinyh5.services.describe import (
    ACTION_EXPAND,
    ACTION_GOTO_TARGET,
    ACTION_OPEN_TARGET_FILE,
    CARD_GROUP,
    CARD_STORAGE,
    AdapterFacts,
    Card,
    CardBanner,
    CardTable,
    OverviewRow,
    display_text,
    link_target_path,
    summary_cards,
)
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.grid_types import GridOpened
from tinyh5.services.ports import BrowsePort, WorkerState
from tinyh5.services.requests import ViewKey
from tinyh5.services.types import (
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    GroupCount,
    GroupHint,
    GroupStats,
    GroupStatsSource,
    Inspected,
    PageData,
    RequestFailed,
    StorageSize,
)
from tinyh5.ui.errors import (
    CLOSE,
    COPY_DETAILS,
    GOTO_PARENT,
    REFRESH,
    REMOVE,
    REOPEN,
    RESTART_WORKER,
    RETRY,
    Context,
    ErrorPresenter,
    Presentation,
    guarded,
)
from tinyh5.ui.inspector.attributes import display_lines
from tinyh5.ui.inspector.overview import (
    OverviewSection,
    TokenLabel,
    breakable,
    elide_middle,
    fit_to_current,
    left_to_right,
)
from tinyh5.ui.inspector.panel import STORAGE_WORKER_STOPPED
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.banner import Banner
from tinyh5.ui.widgets.focus import chain_after, tab_stops
from tinyh5.ui.widgets.skeleton import BAR_HEIGHT, paint_skeleton_bar
from tinyh5.ui.widgets.states import IconLabel, StatePage, scaled_font

__all__ = [
    "ACTION_REFRESH",
    "CARD_FILE",
    "TEXT_MAX_LINES",
    "VIEW",
    "CardTableWidget",
    "ObjectSummaryPage",
    "PageErrorPanel",
    "StorageBar",
    "SummaryCard",
    "file_card",
    "kind_icon",
    "table_plan_of",
]

VIEW: Final[ViewKey] = ("summary", 0)
#: Key of the File card (the root of a file); not one of describe's cards.
CARD_FILE: Final = "file"
#: Action id of the File card's Refresh button.
ACTION_REFRESH: Final = "refresh"
#: The Type card's text view grows to this many lines, then scrolls.
TEXT_MAX_LINES: Final = 12
#: Table rows shown before a card's table scrolls.
TABLE_MAX_ROWS: Final = 12
#: Debounce of the group card refresh after the tree loaded pages of the shown group (ms).
STATS_REFRESH_MS: Final = 100
#: Columns ``table_plan_of`` describes one by one; a wider table's are only counted.
_PLAN_COLUMNS_MAX: Final = 4_096
_TABLE_KINDS: Final = frozenset(
    {"pandas_frame", "pandas_series", "pandas_frame_table", "pandas_series_table"}
)
_DETAILS: Final = "details"
_LINK_ROLE: Final = int(Qt.ItemDataRole.UserRole) + 1
_COLOR_ROLE: Final = int(Qt.ItemDataRole.UserRole) + 2

_KIND_ICONS: Final[dict[NodeKind, str]] = {
    NodeKind.GROUP: "group",
    NodeKind.DATASET: "dataset",
    NodeKind.DATATYPE: "datatype",
    NodeKind.SOFT_LINK: "soft_link",
    NodeKind.EXTERNAL_LINK: "external_link",
    NodeKind.BROKEN_LINK: "broken_link",
    NodeKind.UNKNOWN_LINK: "broken_link",
}


def _refused_member(field_type: DtypeInfo) -> bool:
    """A table target's member holding a pickled column: the zero-byte opaque type of
    ``core.tables`` (never read)."""
    return field_type.hdf5_class == "opaque" and field_type.size == 0


def table_plan_of(info: NodeInfo) -> TablePlan | None:
    """What a table target's synthetic ``NodeInfo`` says of its plan, as a ``TablePlan`` for
    ``describe.summary_cards`` (5.4's Table card): its kind, rows, columns (names, where each is
    stored, pickled ones refused), its index (name and source), notes and source datasets. Kind
    hints and zones are not in a NodeInfo, so its Index line names no type; the grid's own plan
    replaces it when the grid has opened the table. ``None`` for anything but a table target."""
    target = split_target(info.path)
    dti = info.dtype_info
    kind = info.table_kind
    if target is None or kind is None or dti is None or not info.shape:
        return None
    fields = dti.fields
    if len(fields) != len(info.sources):
        return None
    if len(fields) <= _PLAN_COLUMNS_MAX:
        columns = tuple(
            TableColumn(
                name=f.name,
                source=src.path,
                member=tuple(src.member),
                sub=src.sub,
                hint=None,
                tz=None,
                tz_note=False,
                categories=None,
                refused="pickled" if _refused_member(f.type) else None,
                axis=src.axis,
            )
            for f, src in zip(fields, info.sources, strict=True)
        )
    else:  # the card counts them only: one record stands for each (no 100,000 records here)
        first = info.sources[0]
        stand_in = TableColumn("", first.path, (), None, None, None, False, None, None)
        columns = (stand_in,) * len(fields)
    index: TableColumn | None = None
    name = "index"
    refs = info.dim_scales[0] if info.dim_scales else ()
    if len(refs) == 1 and refs[0].name:
        name = refs[0].name
    source = info.index_source
    if source is not None:
        index = TableColumn(
            name, source.path, tuple(source.member), source.sub, None, None, False, None, None,
            axis=source.axis,
        )  # fmt: skip
    sources = tuple(dict.fromkeys(src.path for src in info.sources))
    if kind not in _TABLE_KINDS:
        return None
    return TablePlan(
        target[0],
        cast("TableKind", kind),
        int(info.shape[0]),
        columns,
        index,
        name,
        info.table_notes,
        sources,
    )


def _shown_path(path: str) -> str:
    """The path the page shows for ``path``: a table target's group (5b rule 64)."""
    target = split_target(path)
    return normalize_path(path) if target is None else target[0]


def _index_type(opened: GridOpened) -> str | None:
    """The type text of a table's index as the grid shows it (its row scale's column)."""
    for scale in opened.scales:
        if scale.source is not None and scale.column is not None:
            return scale.column.type_text
    return None


def kind_icon(info: NodeInfo) -> str:
    """Icon name of the header: ``file`` for a file's root, else the node kind's icon."""
    if info.path == "/":
        return "file"
    return _KIND_ICONS.get(info.kind, "dataset")


def _mode_text(opened: FileOpened) -> str:
    parts = []
    if opened.is_swmr:
        parts.append("SWMR read")
    if not opened.locking:
        parts.append("no locking")
    return ", ".join(parts) if parts else "normal"


def file_card(opened: FileOpened) -> Card:
    """The File card of an open file's root."""
    rows = (
        OverviewRow("Path", display_text(opened.path), mono=True),
        OverviewRow(
            "Size on disk", f"{fmt_bytes(opened.size_bytes)} ({opened.size_bytes:,} bytes)"
        ),
        OverviewRow("Mode", _mode_text(opened)),
        OverviewRow(
            "Locking",
            "on" if opened.locking else "off: the file was opened without HDF5 file locking",
        ),
        OverviewRow(
            "SWMR",
            "reading while a writer may still append"
            if opened.is_swmr
            else ("possible (the file supports it)" if opened.swmr_capable else "no"),
        ),
    )
    banners = (CardBanner("info", opened.notice),) if opened.notice else ()
    return Card(
        "File",
        rows,
        key=CARD_FILE,
        banners=banners,
        actions=((ACTION_REFRESH, "Refresh"),),
    )


class _CardFrame(QFrame):
    """A rounded ``border`` outline on ``base`` (tokens read at paint time)."""

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self.setFrameShape(QFrame.Shape.NoFrame)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                pen = painter.pen()
                pen.setColor(QColor(tokens.border))
                pen.setWidthF(1.0)
                painter.setPen(pen)
                painter.setBrush(QColor(tokens.base))
                rect = self.rect().toRectF().adjusted(0.5, 0.5, -0.5, -0.5)
                painter.drawRoundedRect(rect, Space.RADIUS, Space.RADIUS)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class StorageBar(QWidget):
    """Stored size as a fraction of the logical size: ``accent`` fill on a ``border`` track."""

    def __init__(self, ratio: float, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self.ratio = max(0.0, min(1.0, ratio))
        self.setFixedHeight(BAR_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        percent = f"{100 * self.ratio:.1f} %"
        self.setAccessibleName("Stored size relative to logical size")
        self.setAccessibleDescription(percent)
        self.setToolTip(f"Stored size is {percent} of the logical size")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(200, BAR_HEIGHT)

    def fill_rect(self) -> QRect:
        rect = self.rect()
        return QRect(rect.left(), rect.top(), round(rect.width() * self.ratio), rect.height())

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            painter = QPainter(self)
            try:
                paint_skeleton_bar(painter, self.rect(), QColor(tokens.border))
                fill = self.fill_rect()
                if fill.width() > 0:
                    paint_skeleton_bar(painter, fill, QColor(tokens.accent))
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class CardTableWidget(QTableWidget):
    """A card's table: numeric columns right-aligned, problem rows' status in ``warning``,
    link cells in ``accent_fg`` and underlined (click, or Return on the cell, emits
    ``linkActivated(path)``); zebra rows; at most ``TABLE_MAX_ROWS`` rows tall."""

    linkActivated = Signal(str)  # noqa: N815

    def __init__(
        self,
        table: CardTable,
        title: str,
        theme: ThemeManager,
        data_font: QFont,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(len(table.rows), len(table.columns), parent)
        self._theme = theme
        self._themed: object = None
        self.setAccessibleName(f"{title} table")
        self.setHorizontalHeaderLabels(list(table.columns))
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setTabKeyNavigation(False)
        vheader = self.verticalHeader()
        vheader.setVisible(False)
        vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vheader.setDefaultSectionSize(Space.ROW)
        header = self.horizontalHeader()
        header.setAccessibleName(f"{title} columns")
        header.setStretchLastSection(True)
        header.setHighlightSections(False)
        link_font = QFont(self.font())
        link_font.setUnderline(True)
        for r, cells in enumerate(table.rows):
            severity = table.severities[r] if r < len(table.severities) else "normal"
            links = table.links[r] if r < len(table.links) else ()
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                align = (
                    Qt.AlignmentFlag.AlignRight
                    if c in table.numeric_columns
                    else Qt.AlignmentFlag.AlignLeft
                )
                item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
                if c in table.numeric_columns:
                    item.setFont(data_font)
                link = links[c] if c < len(links) else None
                if link:
                    item.setData(_LINK_ROLE, link)
                    item.setData(_COLOR_ROLE, "accent_fg")
                    item.setFont(link_font)
                    item.setToolTip(f"Go to {link}")
                elif severity != "normal" and c == len(cells) - 1:
                    item.setData(_COLOR_ROLE, "warning" if severity == "warning" else "error")
                self.setItem(r, c, item)
        self.resizeColumnsToContents()
        self.cellClicked.connect(self._on_cell)
        self._retheme()
        shown = max(1, min(TABLE_MAX_ROWS, len(table.rows)))
        height = header.sizeHint().height() + shown * Space.ROW + 2 * self.frameWidth()
        self.setFixedHeight(height + self.horizontalScrollBar().sizeHint().height())

    def link_at(self, row: int, column: int) -> str | None:
        item = self.item(row, column)
        link = item.data(_LINK_ROLE) if item is not None else None
        return link if isinstance(link, str) else None

    @guarded
    def _on_cell(self, row: int, column: int) -> None:
        link = self.link_at(row, column)
        if link:
            self.linkActivated.emit(link)

    def _retheme(self) -> None:
        tokens = self._theme.tokens
        if self._themed is tokens:
            return
        self._themed = tokens
        for r in range(self.rowCount()):
            for c in range(self.columnCount()):
                item = self.item(r, c)
                role = item.data(_COLOR_ROLE) if item is not None else None
                if item is not None and isinstance(role, str):
                    item.setForeground(QColor(getattr(tokens, role)))

    def event(self, e: QEvent) -> bool:
        try:
            if e.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
                self._retheme()
        except Exception:
            log_override_error(self, "event")
        return super().event(e)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                index = self.currentIndex()
                link = self.link_at(index.row(), index.column()) if index.isValid() else None
                if link is None and index.isValid():  # any cell of a row with one link
                    links = [self.link_at(index.row(), c) for c in range(self.columnCount())]
                    link = next((x for x in links if x), None)
                if link:
                    event.accept()
                    self.linkActivated.emit(link)
                    return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)


class SummaryCard(_CardFrame):
    """One card: title, banners, key/value rows, tables, a text block, a ratio bar and action
    buttons (``actionTriggered(id)``); links emit ``linkActivated(path)``."""

    actionTriggered = Signal(str)  # noqa: N815
    linkActivated = Signal(str)  # noqa: N815

    def __init__(
        self,
        card: Card,
        theme: ThemeManager,
        data_font: QFont,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(theme, parent)
        self.card = card
        self.setObjectName(f"card:{card.key or card.title}")
        self.setAccessibleName(f"{card.title} card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S2, Space.S2, Space.S2, Space.S2)
        layout.setSpacing(Space.S1)
        self.layout_ = layout
        self.title = TokenLabel(card.title, theme, parent=self)
        font = QFont(self.title.font())
        font.setBold(True)
        self.title.setFont(font)
        layout.addWidget(self.title)
        self.banners: list[Banner] = []
        for cb in card.banners:
            banner = Banner(cb.severity, cb.message, closable=False, icons=theme.icons, parent=self)
            layout.addWidget(banner)
            self.banners.append(banner)
        self.rows: OverviewSection | None = None
        if card.rows:
            self.rows = OverviewSection(theme, data_font, self)
            self.rows.set_rows(card.rows)
            self.rows.linkActivated.connect(self.linkActivated)
            layout.addWidget(self.rows)
        self.bar: StorageBar | None = None
        if card.bar is not None:
            self.bar = StorageBar(card.bar, theme, self)
            layout.addWidget(self.bar)
        self.tables: list[CardTableWidget] = []
        self.table_notes: list[TokenLabel] = []
        for table in card.tables:
            if not table.rows and table.empty_text:
                note = TokenLabel(table.empty_text, theme, secondary=True, parent=self)
                note.setWordWrap(True)
                layout.addWidget(note)
                self.table_notes.append(note)
                continue
            widget = CardTableWidget(table, card.title, theme, data_font, self)
            widget.linkActivated.connect(self.linkActivated)
            layout.addWidget(widget)
            self.tables.append(widget)
            if table.note:
                note = TokenLabel(table.note, theme, secondary=True, parent=self)
                note.setWordWrap(True)
                layout.addWidget(note)
                self.table_notes.append(note)
        self.text: QPlainTextEdit | None = None
        if card.text is not None:
            self.text = QPlainTextEdit(self)
            self.text.setReadOnly(True)
            self.text.setFont(data_font)
            self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.text.setAccessibleName(f"{card.title} description")
            shown, _breaks = display_lines(card.text)
            self.text.setPlainText(shown)
            lines = max(1, min(TEXT_MAX_LINES, self.text.blockCount()))
            line = self.text.fontMetrics().lineSpacing()
            scroll = self.text.horizontalScrollBar().sizeHint().height()
            self.text.setFixedHeight(lines * line + 2 * Space.S1 + scroll)
            layout.addWidget(self.text)
        self.buttons: dict[str, QPushButton] = {}
        if card.actions:
            row = QHBoxLayout()
            row.setContentsMargins(0, Space.HALF, 0, 0)
            row.setSpacing(Space.S1)
            for action_id, label in card.actions:
                button = QPushButton(label, self)
                button.setObjectName(f"action:{action_id}")
                button.clicked.connect(
                    lambda _checked=False, a=action_id: self.actionTriggered.emit(a)
                )
                row.addWidget(button)
                self.buttons[action_id] = button
            row.addStretch(1)
            layout.addLayout(row)

    def add_widget(self, widget: QWidget, index: int = 1) -> None:
        """Insert ``widget`` under the title (the page error banner of a group card)."""
        self.layout_.insertWidget(index, widget)


class PageErrorPanel(QWidget):
    """A group's page error on its card: an error ``Banner`` (message and hint) with Details,
    Copy and the presentation's first action, further actions as buttons below, and the
    collapsed Details text. ``actionTriggered(id)`` for the presentation's actions."""

    actionTriggered = Signal(str)  # noqa: N815

    def __init__(
        self,
        p: Presentation,
        theme: ThemeManager,
        data_font: QFont,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.presentation = p
        own = [(a, label) for a, label in p.actions if a != COPY_DETAILS]
        message = f"{p.title}: {p.message}" if p.title else p.message
        if p.hint:
            message = f"{message} {p.hint}"
        actions = [(_DETAILS, "Details"), (COPY_DETAILS, "Copy"), *own[:1]]
        self.banner = Banner("error", message, actions, closable=False, icons=theme.icons)
        self.banner.actionTriggered.connect(self._on_banner)
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setFont(data_font)
        self.details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.details.setAccessibleName("Error details")
        self.details.setPlainText(p.details)
        self.details.setVisible(False)
        line = self.details.fontMetrics().lineSpacing()
        self.details.setMaximumHeight(TEXT_MAX_LINES * line + 2 * Space.S1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        layout.addWidget(self.banner)
        self.extra_buttons: list[QPushButton] = []
        if len(own) > 1:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(Space.S1)
            for action_id, label in own[1:]:
                button = QPushButton(label, self)
                button.setObjectName(f"action:{action_id}")
                button.clicked.connect(
                    lambda _checked=False, a=action_id: self.actionTriggered.emit(a)
                )
                row.addWidget(button)
                self.extra_buttons.append(button)
            row.addStretch(1)
            layout.addLayout(row)
        layout.addWidget(self.details)

    def details_visible(self) -> bool:
        return not self.details.isHidden()

    @guarded
    def _on_banner(self, action_id: str) -> None:
        if action_id == _DETAILS:
            self.details.setVisible(self.details.isHidden())
        elif action_id == COPY_DETAILS:
            clipboard = QGuiApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(self.presentation.copy_text)
        else:
            self.actionTriggered.emit(action_id)


class _Header(QWidget):
    """Kind icon, name, path (selectable, copy button) and badge."""

    def __init__(self, theme: ThemeManager, data_font: QFont, parent: QWidget | None = None):
        super().__init__(parent)
        self.icon = IconLabel(theme.icons, "dataset", "icon", Space.ICON_LARGE, self)
        self.name = TokenLabel("", theme, parent=self)
        self.name.setFont(scaled_font(self.font(), Type.TITLE_DELTA))
        self.name.setWordWrap(True)
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # left whatever the script: a right-to-left name sat at the far right, away from its icon
        self.name.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute)
        self.name.setAccessibleName("Object name")
        self.path = TokenLabel("", theme, parent=self)
        self.path.setFont(data_font)
        self.path.setWordWrap(True)
        self.path.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.path.setAccessibleName("Object path")
        self.copy = QToolButton(self)
        self.copy.setIcon(theme.icons.icon("copy"))
        self.copy.setIconSize(QSize(Space.ICON, Space.ICON))
        self.copy.setAutoRaise(True)
        self.copy.setAccessibleName("Copy path")
        self.copy.setToolTip("Copy path")
        self.copy.clicked.connect(self.copy_path)
        self.badge = TokenLabel("", theme, secondary=True, parent=self)
        self.badge.setWordWrap(True)
        self._raw_path = ""
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(Space.HALF)
        text.addWidget(self.name)
        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(Space.HALF)
        path_row.addWidget(self.path, 1)
        path_row.addWidget(self.copy, 0, Qt.AlignmentFlag.AlignTop)
        text.addLayout(path_row)
        text.addWidget(self.badge)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.S2)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(text, 1)

    def set_object(self, icon: str, name: str, path: str, badge: str) -> None:
        self.icon.set_icon(icon)
        # wraps and is shortened like the path (module notes); copied and described whole
        self.name.setText(breakable(elide_middle(name)))
        self.name.copy_text = name
        self.name.setAccessibleDescription(name)
        self._raw_path = path
        shown = display_text(path)
        # a 1,024-level path (5,039 characters) is shortened in the middle: laying it out in
        # this word-wrapped label stalled every deep selection (wave-4 integration); the copy
        # button, "Copy value" and the accessible description keep the whole path
        self.path.setText(left_to_right(breakable(elide_middle(shown))))
        self.path.copy_text = shown
        self.path.setAccessibleDescription(shown)
        self.badge.setText(badge)
        self.badge.setVisible(bool(badge))
        self.setAccessibleName(f"{name}, {badge}" if badge else name)

    def raw_path(self) -> str:
        return self._raw_path

    @guarded
    def copy_path(self, _checked: bool = False) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(display_text(self._raw_path))


class _SkeletonCards(QWidget):
    """Loading placeholder: three card outlines with skeleton bars (fixed geometry)."""

    CARD_HEIGHT: Final = 4 * Space.ROW

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self.setAccessibleName("Loading")
        self.setMinimumHeight(3 * (self.CARD_HEIGHT + Space.S2) + Space.S4)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(480, 3 * (self.CARD_HEIGHT + Space.S2) + Space.S4)

    def card_rects(self) -> list[QRect]:
        width = self.width() - 2 * Space.S2
        top = Space.S4
        rects = []
        for _ in range(3):
            rects.append(QRect(Space.S2, top, width, self.CARD_HEIGHT))
            top += self.CARD_HEIGHT + Space.S2
        return rects

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            painter = QPainter(self)
            try:
                color = QColor(tokens.skeleton)
                header = QRect(Space.S2, Space.S1, Space.ICON_LARGE, Space.ICON_LARGE)
                paint_skeleton_bar(painter, header, color)
                paint_skeleton_bar(
                    painter,
                    QRect(header.right() + Space.S2, Space.S1 + Space.S1, 180, BAR_HEIGHT * 2),
                    color,
                )
                for rect in self.card_rects():
                    painter.setPen(QColor(tokens.border))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(rect, Space.RADIUS, Space.RADIUS)
                    for i, fraction in enumerate((0.3, 0.6, 0.45)):
                        bar = QRect(
                            rect.left() + Space.S2,
                            rect.top() + Space.S2 + i * Space.ROW,
                            int((rect.width() - 2 * Space.S2) * fraction),
                            BAR_HEIGHT,
                        )
                        paint_skeleton_bar(painter, bar, color)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class _Pending:
    """One outstanding request (see the Inspector's ``_Pending``)."""

    __slots__ = ("token",)

    def __init__(self) -> None:
        self.token = 0

    def start(self) -> None:
        self.token = -1

    def started(self, token: int) -> None:
        if self.token == -1:
            self.token = token

    def matches(self, token: int) -> bool:
        return self.token == -1 or (self.token != 0 and token == self.token)

    def clear(self) -> None:
        self.token = 0

    @property
    def active(self) -> bool:
        return self.token != 0


class ObjectSummaryPage(QWidget):
    """Header and cards of the selected object (objectName "summaryPage")."""

    navigateRequested = Signal(object)  # (file_id, path)  # noqa: N815
    openFileRequested = Signal(str)  # external link target file  # noqa: N815
    expandRequested = Signal(object)  # (file_id, path)  # noqa: N815
    refreshRequested = Signal(object)  # file_id (rule R10: no Signal(int))  # noqa: N815
    #: Retry of a page error shown by ``show_page_error``: (file_id, path).
    retryPageRequested = Signal(object)  # noqa: N815

    def __init__(
        self,
        browse: BrowsePort,
        stats: GroupStatsSource,
        theme: ThemeManager,
        icons: IconSet,
        data_font: QFont,
        *,
        budget: MemoryBudget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("summaryPage")
        self.setAccessibleName("Object summary")
        self._browse = browse
        self._stats = stats
        #: the tree's GroupStats the shown cards were built from (refresh_stats compares)
        self._shown_stats: GroupStats | None = None
        self._theme = theme
        self._icons = icons
        self._data_font = data_font
        self._budget = budget
        self._current: tuple[int, str] | None = None
        self._info: NodeInfo | None = None
        self._page_error: ErrorInfo | None = None
        self._error: tuple[int | None, ErrorInfo, Context] | None = None
        self._count: int | None = None
        self._count_failed = False
        self._count_requested = False
        self._waiting = False
        self._inspect = _Pending()
        #: Milestone 5b: the inspect of a pandas key's table target (its synthetic NodeInfo)
        self._table_inspect = _Pending()
        self._table_info: NodeInfo | None = None
        self._table_lease: BudgetLease | None = None
        #: Milestone 5b: what the data grid's open found (``GridController.opened_payload``)
        self._grid_facts: Callable[[], GridOpened | None] | None = None
        self._storage = _Pending()
        self._storage_failure: str | None = None
        self._info_lease: BudgetLease | None = None
        self._open_failures: dict[int, ErrorInfo] = {}
        self._cards: list[SummaryCard] = []
        self.page_error_panel: PageErrorPanel | None = None

        self.header = _Header(theme, data_font)
        self._cards_box = QVBoxLayout()
        self._cards_box.setContentsMargins(0, 0, 0, 0)
        self._cards_box.setSpacing(Space.S2)
        body = QWidget()
        body.setObjectName("summaryBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S3)
        layout.setSpacing(Space.S2)
        layout.addWidget(self.header)
        layout.addLayout(self._cards_box)
        layout.addStretch(1)
        self._body = body
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("summaryScroll")
        self.scroll_area.setAccessibleName("Summary contents")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidget(body)
        self.state = StatePage(
            self.scroll_area,
            icons=icons,
            theme=theme,
            loading=_SkeletonCards(theme),
            data_font=data_font,
        )
        self.state.actionTriggered.connect(self._on_error_action)
        fit_to_current(self.state)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.state)
        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(STATS_REFRESH_MS)
        self._stats_timer.timeout.connect(self._refresh_stats)
        self._connect(browse)

    # ------------------------------------------------------------------ API
    def show_object(self, file_id: int, path: str) -> None:
        """Summarise ``path`` of file ``file_id`` (bumps ``("summary", 0)`` and inspects); a
        table target is summarised as its group (5b rule 64)."""
        self._select(file_id, _shown_path(path), None)

    def set_grid_facts(self, source: Callable[[], GridOpened | None] | None) -> None:
        """Where the page finds what the data grid's open of the shown object found (5b: a
        table's plan with its index type and zone, PyTables and CF coordinate facts): the
        grid's ``GridController.opened_payload`` (``CenterStack`` sets it); ``None`` uses
        none. Nothing is kept: it is asked each time the cards are built."""
        self._grid_facts = source

    @guarded
    def grid_opened(self, opened: object) -> None:
        """The data grid opened ``opened`` (a ``GridOpened``): when it is the object shown,
        or the shown pandas key's table, the cards are built again with its facts."""
        if not isinstance(opened, GridOpened) or self._info is None or self._current is None:
            return
        if self._facts_path() == normalize_path(opened.path) and opened.file_id == self._current[0]:
            self._build()

    def show_page_error(self, file_id: int, path: str, error: ErrorInfo) -> None:
        """A group whose page failed: its group card with the page error as a banner."""
        self._select(file_id, _shown_path(path), error)

    def show_error(
        self,
        error: ErrorInfo,
        *,
        context: Context | None = None,
        file_id: int | None = None,
    ) -> None:
        """Fill the page with ``error``'s ``ErrorState``. A failed open (recognised from
        ``fileOpenFailed``) is presented in context "file", anything else in "object" unless
        ``context`` says otherwise."""
        self._browse.bump(VIEW)
        self._reset()
        owner = self._open_failure_id(error)
        if context is None:
            context = "file" if owner is not None else "object"
        if file_id is None:
            file_id = owner if owner is not None else (self._current or (None, ""))[0]
        path = normalize_path(error.object_path) if error.object_path else "/"
        self._current = (file_id, path) if file_id is not None else None
        self._error = (file_id, error, context)
        shown = error
        if not error.file_path and file_id is not None:
            known = self._browse.file_path(file_id)
            if known is not None:  # name the file in "Cannot open '...'"
                shown = dataclasses.replace(error, file_path=known)
        self.state.show_error(ErrorPresenter.present(shown, context=context))

    def clear(self) -> None:
        self._browse.bump(VIEW)
        self._reset()
        self._current = None
        self._clear_cards()
        self.state.show_content()

    def current(self) -> tuple[int, str] | None:
        return self._current

    def info(self) -> NodeInfo | None:
        return self._info

    def cards(self) -> list[SummaryCard]:
        return list(self._cards)

    def card(self, key: str) -> SummaryCard | None:
        return next((c for c in self._cards if c.card.key == key), None)

    def refresh_stats(self) -> None:
        """Rebuild the cards of the shown group if what the tree knows about it changed (the
        window calls it when the group's row is expanded or collapsed: "Expand in Tree"
        follows the row)."""
        info = self._info
        if info is None or not info.is_group or self._current is None:
            return
        file_id, path = self._current
        if self._stats.group_stats(file_id, path) != self._shown_stats:
            self._build()

    def release_memory(self) -> None:
        """Release the shown NodeInfo's reservation (the window calls it before the services
        shut down); the page then shows nothing."""
        self.clear()

    # ------------------------------------------------------------------ selection
    def _select(self, file_id: int, path: str, page_error: ErrorInfo | None) -> None:
        self._browse.bump(VIEW)
        self._reset()
        self._current = (file_id, path)
        self._page_error = page_error
        if self._browse.file_info(file_id) is None:
            failure = self._open_failures.get(file_id)
            if failure is not None:
                self.show_error(failure, context="file", file_id=file_id)
            elif self._browse.file_path(file_id) is None:
                self.clear()
            else:  # still opening
                self._waiting = True
                self.state.show_loading()
            return
        self._issue(file_id, path)

    def _issue(self, file_id: int, path: str) -> None:
        self.state.show_loading()
        self._inspect.start()
        self._inspect.started(self._browse.inspect(VIEW, file_id, path))

    def _reset(self) -> None:
        self._inspect.clear()
        self._table_inspect.clear()
        self._table_info = None
        self._hold_table(None)
        self._storage.clear()
        self._storage_failure = None
        self._hold(None)
        self._info = None
        self._page_error = None
        self._error = None
        self._count = None
        self._count_failed = False
        self._count_requested = False
        self._waiting = False
        self._stats_timer.stop()

    # ------------------------------------------------------------------ results
    def _connect(self, browse: object) -> None:
        for name, slot in (
            ("inspected", self._on_inspected),
            ("requestFailed", self._on_request_failed),
            ("countReady", self._on_count),
            ("storageSizeReady", self._on_storage_size),
            ("workerStateChanged", self._on_worker_state),
            ("pageReady", self._on_page),
            ("fileOpening", self._on_file_opening),
            ("fileOpened", self._on_file_opened),
            ("fileOpenFailed", self._on_file_open_failed),
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_refreshed),
            ("displayNameChanged", self._on_display_name),
        ):
            signal = getattr(browse, name, None)
            if signal is not None:
                signal.connect(slot)

    def _matches(self, file_id: int, path: str) -> bool:
        return self._current is not None and self._current == (file_id, normalize_path(path))

    @guarded
    def _on_inspected(self, ev: Inspected) -> None:
        if ev.view == VIEW and self._table_inspect.matches(ev.token):
            self._on_table_inspected(ev)
            return
        if ev.view != VIEW or not self._inspect.matches(ev.token):
            return
        if not self._matches(ev.file_id, ev.path):
            return
        self._inspect.clear()
        self._hold(ev.nbytes)
        self._info = ev.info
        self._build()
        self.state.show_content()
        self._maybe_count()
        self._maybe_storage()
        self._maybe_table()

    def _maybe_table(self) -> None:
        """Describe the shown pandas key's table target (5b 5.4: rows, columns, index, where
        they are stored) unless the grid's open already says it."""
        info, current = self._info, self._current
        if info is None or current is None or not info.is_group or info.table_kind is None:
            return
        if self._grid_opened() is not None or self._table_inspect.active:
            return
        file_id, path = current
        self._table_inspect.start()
        self._table_inspect.started(self._browse.inspect(VIEW, file_id, table_target(path)))

    def _on_table_inspected(self, ev: Inspected) -> None:
        current = self._current
        self._table_inspect.clear()
        if current is None or self._info is None or ev.file_id != current[0]:
            return
        if normalize_path(ev.path) != self._facts_path():
            return
        self._hold_table(ev.nbytes)
        self._table_info = ev.info
        self._build()

    @guarded
    def _on_request_failed(self, ev: RequestFailed) -> None:
        if self._current is None or ev.file_id != self._current[0]:
            return
        if ev.view == VIEW and ev.op == "inspect" and self._table_inspect.matches(ev.token):
            self._table_inspect.clear()  # the group's own card stays (kind and notes)
        elif ev.view == VIEW and ev.op == "inspect" and self._inspect.matches(ev.token):
            self._inspect.clear()
            file_id, _path = self._current
            self._error = (file_id, ev.error, "object")
            self.state.show_error(ErrorPresenter.present(ev.error, context="object"))
        elif ev.op == "count" and self._matches(ev.file_id, ev.path) and self._info is not None:
            self._count_failed = True
            self._build()
        elif ev.view == VIEW and ev.op == "storage" and self._storage.matches(ev.token):
            self._storage.clear()
            if ev.error.kind == "WorkerUnavailable":
                self._storage_failure = STORAGE_WORKER_STOPPED
            else:
                self._storage_failure = f"Not computed: {ev.error.user_message}"
            self._build()

    @guarded
    def _on_storage_size(self, ev: StorageSize) -> None:
        if ev.view != VIEW or not self._storage.matches(ev.token):
            return
        if self._info is None or not self._matches(ev.file_id, ev.path):
            return
        self._storage.clear()
        self._info = dataclasses.replace(self._info, storage_bytes=ev.nbytes, storage_pending=False)
        self._build()

    @guarded
    def _on_worker_state(self, state: WorkerState) -> None:
        if (
            state == "ready"
            and self._storage_failure == STORAGE_WORKER_STOPPED
            and self._info is not None
            and self._info.storage_pending
        ):  # the restarted worker sizes it
            self._storage_failure = None
            self._build()
            self._maybe_storage()

    @guarded
    def _on_count(self, ev: GroupCount) -> None:
        if self._info is None or not self._matches(ev.file_id, ev.path):
            return
        self._count = ev.count
        self._count_failed = False
        self._build()

    @guarded
    def _on_page(self, ev: PageData) -> None:
        if (
            self._info is not None
            and self._info.is_group
            and self._current is not None
            and ev.file_id == self._current[0]
            and not self._stats_timer.isActive()
        ):
            self._stats_timer.start()

    @guarded
    def _refresh_stats(self) -> None:
        if self._info is not None and self._info.is_group:
            self._build()

    def _maybe_storage(self) -> None:
        """Ask the worker for the stored size of a dataset whose chunk index is too large to
        walk on the I/O thread (``NodeInfo.storage_pending``)."""
        info = self._info
        if (
            info is None
            or not info.storage_pending
            or not info.is_dataset
            or self._current is None
            or self._storage.active
            or self._storage_failure is not None
        ):
            return
        file_id, path = self._current
        self._storage.start()
        self._storage.started(self._browse.request_storage_size(file_id, path, view=VIEW))

    def _hold(self, nbytes: int | None) -> None:
        """Reserve ``nbytes`` for the shown NodeInfo (``None``: release the reservation)."""
        old, self._info_lease = self._info_lease, None
        if old is not None:
            old.release()
        if nbytes is None or self._budget is None:
            return
        lease = self._budget.reserve(DECODED_STRINGS, 0)
        if lease.grow(max(0, nbytes)):
            self._info_lease = lease
        else:  # shown, not charged (module notes)
            lease.release()

    def _hold_table(self, nbytes: int | None) -> None:
        """Reserve ``nbytes`` for the table target's NodeInfo (``None``: release)."""
        old, self._table_lease = self._table_lease, None
        if old is not None:
            old.release()
        if nbytes is None or self._budget is None:
            return
        lease = self._budget.reserve(DECODED_STRINGS, 0)
        if lease.grow(max(0, nbytes)):
            self._table_lease = lease
        else:  # shown, not charged (as the shown NodeInfo)
            lease.release()

    def _facts_path(self) -> str | None:
        """The path whose grid facts the shown object uses: a pandas key's table target, the
        object's own path otherwise (None without an object)."""
        info, current = self._info, self._current
        if info is None or current is None:
            return None
        if info.is_group and info.table_kind is not None:
            return normalize_path(table_target(current[1]))
        return current[1]

    def _grid_opened(self) -> GridOpened | None:
        """The grid's ``GridOpened`` of the shown object (or of its table), else None."""
        source, current = self._grid_facts, self._current
        if source is None or current is None:
            return None
        opened = source()
        if opened is None or opened.file_id != current[0]:
            return None
        return opened if normalize_path(opened.path) == self._facts_path() else None

    def _facts(self) -> tuple[TablePlan | None, str | None, AdapterFacts | None]:
        """``(table, index_type, adapter)`` for ``summary_cards``: the grid's open of the shown
        object when it holds it, else what the table target's NodeInfo says (no type)."""
        opened = self._grid_opened()
        if opened is not None:
            return opened.table, _index_type(opened) if opened.table else None, opened.adapter
        if self._table_info is not None:
            return table_plan_of(self._table_info), None, None
        return None, None, None

    def _maybe_count(self) -> None:
        info = self._info
        if info is None or not info.is_group or self._current is None or self._count_requested:
            return
        file_id, path = self._current
        stats = self._stats.group_stats(file_id, path)
        if info.child_count is not None:
            return
        if stats is not None and (stats.total is not None or stats.exhausted):
            return
        self._count_requested = True
        hint = GroupHint(info.index_type) if info.index_type is not None else None
        self._browse.request_count(file_id, path, hint)

    # ------------------------------------------------------------------ building
    def _clear_cards(self) -> None:
        for card in self._cards:
            card.hide()
            card.setParent(None)
            card.deleteLater()
        self._cards = []
        self.page_error_panel = None

    def _build(self) -> None:
        info = self._info
        if info is None or self._current is None:
            return
        file_id, path = self._current
        opened = self._browse.file_info(file_id)
        stats = self._stats.group_stats(file_id, path) if info.is_group else None
        self._shown_stats = stats
        if self._count is not None:
            info = dataclasses.replace(info, child_count=self._count)
        budget_total = self._budget.total if self._budget is not None else None
        table, index_type, adapter = self._facts()
        cards: list[Card] = summary_cards(
            info,
            stats,
            budget_total=budget_total,
            table=table,
            index_type=index_type,
            adapter=adapter,
        )
        if self._count_failed and info.child_count is None:
            cards = [self._count_unavailable(c, stats) for c in cards]
        if info.storage_pending and self._storage_failure is not None:
            cards = [self._storage_unavailable(c, self._storage_failure) for c in cards]
        if path == "/" and opened is not None:
            cards.insert(0, file_card(opened))
        name = info.name
        if path == "/" and opened is not None:
            name = opened.display_name
        badge_info = info
        if info.is_group and info.child_count is None and stats is not None:
            known = stats.total
            if known is None and stats.exhausted:
                known = stats.base + stats.loaded
            if known is not None:  # the tree knows the count: "12 items", not "group"
                badge_info = dataclasses.replace(info, child_count=known)
        self.header.set_object(
            kind_icon(info), display_text(name), path, display_text(badge_info.badge)
        )
        self._clear_cards()
        for card in cards:
            widget = SummaryCard(card, self._theme, self._data_font, self._body)
            widget.actionTriggered.connect(self._on_card_action)
            widget.linkActivated.connect(self._on_link)
            if card.key == CARD_GROUP and self._page_error is not None:
                p = ErrorPresenter.present(self._page_error, context="page")
                panel = PageErrorPanel(p, self._theme, self._data_font, widget)
                panel.actionTriggered.connect(self._on_page_error_action)
                widget.add_widget(panel)
                self.page_error_panel = panel
            if card.key == "link" and ACTION_OPEN_TARGET_FILE in widget.buttons:
                target = self._target_file(info)
                button = widget.buttons[ACTION_OPEN_TARGET_FILE]
                button.setEnabled(target is not None)
                button.setToolTip(
                    f"Open {target}"
                    if target is not None
                    else "The target file's location is not known."
                )
            self._cards_box.addWidget(widget)
            self._cards.append(widget)
        # New cards join the window's focus chain at its end (after the status bar): Tab goes
        # from the header's Copy path through them in visual order (review ui-4).
        chain_after(self.header.copy, tab_stops(self._cards))

    @staticmethod
    def _count_unavailable(card: Card, stats: GroupStats | None) -> Card:
        if card.key != CARD_GROUP:
            return card
        known = stats.base + stats.loaded if stats is not None else 0
        text = f"{known:,}+ links (count unavailable)" if known else "Count unavailable"
        rows = tuple(
            dataclasses.replace(r, value=text, severity="warning") if r.label == "Links" else r
            for r in card.rows
        )
        return dataclasses.replace(card, rows=rows)

    @staticmethod
    def _storage_unavailable(card: Card, text: str) -> Card:
        if card.key != CARD_STORAGE:
            return card
        rows = tuple(
            dataclasses.replace(r, value=text, severity="warning")
            if r.label == "Stored size"
            else r
            for r in card.rows
        )
        return dataclasses.replace(card, rows=rows)

    def _target_file(self, info: NodeInfo) -> str | None:
        link = info.link
        if link is None or link.kind != "external" or not link.filename or self._current is None:
            return None
        filename = link.filename
        if os.path.isabs(filename) or ntpath.isabs(filename):
            return filename
        source = self._browse.file_path(self._current[0])
        if source is None:
            return None
        return os.path.normpath(os.path.join(os.path.dirname(source), filename))

    # ------------------------------------------------------------------ actions
    @guarded
    def _on_link(self, target: str) -> None:
        if self._current is not None:
            self.navigateRequested.emit((self._current[0], target))

    @guarded
    def _on_card_action(self, action_id: str) -> None:
        if self._current is None:
            return
        file_id, path = self._current
        info = self._info
        if action_id == ACTION_EXPAND:
            self.expandRequested.emit((file_id, path))
        elif action_id == ACTION_GOTO_TARGET and info is not None:
            target = link_target_path(info)
            if target is not None:
                self.navigateRequested.emit((file_id, target))
        elif action_id == ACTION_OPEN_TARGET_FILE and info is not None:
            target = self._target_file(info)
            if target is not None:
                self.openFileRequested.emit(target)
        elif action_id == ACTION_REFRESH:
            self.refreshRequested.emit(file_id)

    @guarded
    def _on_page_error_action(self, action_id: str) -> None:
        if action_id == RETRY and self._current is not None:
            self.retryPageRequested.emit(self._current)
        else:
            self._common_action(action_id)

    @guarded
    def _on_error_action(self, action_id: str) -> None:
        error = self._error
        if error is None:
            return
        file_id, _info, context = error
        if file_id is None:
            return
        if context == "file":
            if action_id == RETRY:
                self._browse.refresh_file(file_id)  # a failed open is opened again
            elif action_id in (REMOVE, CLOSE):
                self._browse.close_file(file_id)
            else:
                self._common_action(action_id)
            return
        if action_id == RETRY and self._current is not None:
            self.show_object(*self._current)
            return
        self._common_action(action_id)

    def _common_action(self, action_id: str) -> None:
        if self._current is None:
            return
        file_id, path = self._current
        if action_id == REFRESH:
            self.refreshRequested.emit(file_id)
        elif action_id in (CLOSE, REMOVE):
            self._browse.close_file(file_id)
        elif action_id == REOPEN:
            file_path = self._browse.file_path(file_id)
            self._browse.close_file(file_id)
            if file_path is not None:
                self._browse.open_file(file_path)
        elif action_id == RESTART_WORKER:
            self._browse.restart_worker()
        elif action_id == GOTO_PARENT:
            self.navigateRequested.emit((file_id, posixpath.dirname(path) or "/"))

    # ------------------------------------------------------------------ files
    def _open_failure_id(self, error: ErrorInfo) -> int | None:
        for file_id, failure in self._open_failures.items():
            if failure is error or failure == error:
                return file_id
        return None

    @guarded
    def _on_file_opening(self, ev: FileOpening) -> None:
        self._open_failures.pop(ev.file_id, None)
        if self._error is not None and self._error[0] == ev.file_id and self._error[2] == "file":
            self._reset()
            self._current = (ev.file_id, "/")
            self._waiting = True
            self.state.show_loading()

    @guarded
    def _on_file_opened(self, ev: FileOpened) -> None:
        self._open_failures.pop(ev.file_id, None)
        if self._waiting and self._current is not None and self._current[0] == ev.file_id:
            self._waiting = False
            self._issue(*self._current)

    @guarded
    def _on_file_open_failed(self, ev: FileOpenFailed) -> None:
        self._open_failures[ev.file_id] = ev.error
        waiting = self._waiting and self._current is not None
        if waiting and self._current is not None and self._current[0] == ev.file_id:
            self.show_error(ev.error, context="file", file_id=ev.file_id)

    @guarded
    def _on_file_closed(self, ev: FileClosed) -> None:
        self._open_failures.pop(ev.file_id, None)
        shown = self._current[0] if self._current is not None else None
        if self._error is not None and self._error[0] == ev.file_id:
            shown = ev.file_id
        if shown == ev.file_id:
            self.clear()

    @guarded
    def _on_file_refreshed(self, ev: FileOpened) -> None:
        if self._error is not None and self._error[0] == ev.file_id and self._error[2] == "file":
            self.show_object(ev.file_id, "/")
            return
        if self._current is not None and self._current[0] == ev.file_id:
            file_id, path = self._current
            if self._page_error is not None:
                self.show_page_error(file_id, path, self._page_error)
            else:
                self.show_object(file_id, path)

    @guarded
    def _on_display_name(self, ev: tuple[int, str]) -> None:
        file_id, _name = ev
        if self._current is not None and self._current == (file_id, "/") and self._info:
            self._build()

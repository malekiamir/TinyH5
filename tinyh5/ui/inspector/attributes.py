"""The Inspector's attribute table and the "Show more" value popup (contract 4.7).

* :class:`AttributesModel` holds one :class:`~tinyh5.services.types.AttrList`'s rows
  (Name, Type, Value); ``data()`` is O(1) and side-effect free.
* :class:`AttributesView` paints the Value column itself: the preview, then a "Show more" link
  for values the listing did not keep (``AttrRow.truncated``), or the error icon, the error text
  in the error colour and a "Details" link for attributes that cannot be read. Links are
  ``accent_fg`` and always underlined [C8]. Return/Enter (or a double-click) on a row does the
  same as its link; a click on the link text too. Zebra rows (``alternate_base``). Name and
  Type are as wide as their text (measured over the first ``COLUMN_FIT_ROWS`` rows) but at
  most ``COLUMN_SHARE_MAX`` of the table each, and Value takes the rest: with a fixed 120 px
  each, the default 320 px Inspector left Value 10 px and every "Show more" link out of view
  (review). Once the user drags a column, the widths are theirs.
* :class:`AttrValuePopup` (a ``Qt.Popup``) shows a full value in a read-only data-font view
  with "Copy value" (also Ctrl/Cmd+C with nothing selected) and a "Value clipped at 1,000,000
  characters" note, an ``ErrorState`` (budget refusal with its temporary-raise action, worker
  errors, unreadable attributes), or a long text such as a compound's fields. It releases the
  value's budget lease when it closes; Escape closes it. Since M3 it is a thin subclass of
  :class:`~tinyh5.ui.widgets.valuepopup.ValuePopup`, which the data grid shares (display lines
  and their limits live there and are re-exported here). UI thread only.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Final

from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QRect,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPalette,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from tinyh5.core.util import fmt_bytes
from tinyh5.services.describe import display_text
from tinyh5.services.types import AttrList, AttrRow, AttrValue
from tinyh5.ui.errors import guarded
from tinyh5.ui.inspector.overview import elide_middle
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.valuepopup import (
    ATTR_TEXT_MAX,
    DISPLAY_BLOCKS_MAX,
    DISPLAY_LINE_CHARS,
    ValuePopup,
    display_lines,
)
from tinyh5.ui.widgets.valuepopup import (
    _first_display_lines as _first_display_lines,  # noqa: PLC0414  re-export (M2 tests)
)

__all__ = [
    "ATTR_TEXT_MAX",
    "COLUMN_FIT_ROWS",
    "COLUMN_MIN_WIDTH",
    "COLUMN_SHARE_MAX",
    "DISPLAY_BLOCKS_MAX",
    "DISPLAY_LINE_CHARS",
    "ROW_ROLE",
    "AttrValuePopup",
    "AttributesModel",
    "AttributesView",
    "display_lines",
]

log = logging.getLogger(__name__)

#: Rows whose Name and Type text set those columns' widths.
COLUMN_FIT_ROWS: Final = 200
#: Largest share of the table's width the Name column, and the Type column, start with.
COLUMN_SHARE_MAX: Final = 0.3
#: Narrowest column.
COLUMN_MIN_WIDTH: Final = 48
_MEASURED_CHARS: Final = 256
#: ``AttributesModel.data(index, ROW_ROLE)``: the row's :class:`AttrRow`.
ROW_ROLE: Final = int(Qt.ItemDataRole.UserRole) + 1
#: Visible rows of the attribute table before it scrolls.
VIEW_MAX_ROWS: Final = 12
SHOW_MORE: Final = "Show more"
DETAILS: Final = "Details"

_COLUMNS: Final = ("Name", "Type", "Value")
_NAME, _TYPE, _VALUE = 0, 1, 2


def _opt_rect(option: QStyleOptionViewItem) -> QRect:
    rect: QRect = option.rect  # type: ignore[attr-defined]  # PySide6 stub gap
    return rect


def _opt_font(option: QStyleOptionViewItem) -> QFont:
    return QFont(option.font)  # type: ignore[attr-defined]  # PySide6 stub gap


def _type_text(row: AttrRow) -> str:
    if not row.shape or row.shape == "scalar":
        return row.dtype
    if not row.dtype:
        return row.shape
    return f"{row.dtype} · {row.shape}"


class AttributesModel(QAbstractTableModel):
    """Rows of one attribute listing. Thread: UI."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._list: AttrList | None = None
        self._rows: tuple[AttrRow, ...] = ()

    # -- API ------------------------------------------------------------------------------------
    def set_list(self, attrs: AttrList | None) -> None:
        """Show ``attrs`` (``None``: empty)."""
        self.beginResetModel()
        self._list = attrs
        self._rows = attrs.rows if attrs is not None else ()
        self.endResetModel()

    def update_list(self, attrs: AttrList) -> None:
        """Show ``attrs``, a newer version of the shown listing (the same rows by name, e.g. with
        the worker's previews filled in): the rows change in place, so the view keeps its
        selection and current row. Any other list is shown as :meth:`set_list` does."""
        old = self._rows
        new = attrs.rows
        if (
            not old
            or len(old) != len(new)
            or any(a.name != b.name for a, b in zip(old, new, strict=True))
        ):
            self.set_list(attrs)
            return
        self._list = attrs
        self._rows = new
        self.dataChanged.emit(self.index(0, 0), self.index(len(new) - 1, len(_COLUMNS) - 1))

    def attr_list(self) -> AttrList | None:
        return self._list

    def row(self, i: int) -> AttrRow:
        return self._rows[i]

    def find(self, name: str) -> int | None:
        """The row of the attribute named ``name`` (linear: at most 10,000 rows, on demand)."""
        for i, row in enumerate(self._rows):
            if row.name == name:
                return i
        return None

    # -- Qt model -------------------------------------------------------------------------------
    def rowCount(self, parent: QModelIndex | QPersistentModelIndex | None = None) -> int:  # noqa: N802
        try:
            if parent is not None and parent.isValid():
                return 0
            return len(self._rows)
        except Exception:
            log_override_error(self, "rowCount")
            return 0

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex | None = None) -> int:  # noqa: N802
        try:
            if parent is not None and parent.isValid():
                return 0
            return len(_COLUMNS)
        except Exception:
            log_override_error(self, "columnCount")
            return 0

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> object:
        try:
            if (
                orientation == Qt.Orientation.Horizontal
                and 0 <= section < len(_COLUMNS)
                and role
                in (
                    Qt.ItemDataRole.DisplayRole,
                    Qt.ItemDataRole.AccessibleTextRole,
                    Qt.ItemDataRole.ToolTipRole,
                )
            ):
                return _COLUMNS[section]
            return None
        except Exception:
            log_override_error(self, "headerData")
            return None

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        try:
            if not index.isValid():
                return Qt.ItemFlag.NoItemFlags
            return (
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemNeverHasChildren
            )
        except Exception:
            log_override_error(self, "flags")
            return Qt.ItemFlag.NoItemFlags

    def data(
        self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> object:
        try:
            if not index.isValid() or not 0 <= index.row() < len(self._rows):
                return None
            row = self._rows[index.row()]
            col = index.column()
            if role == ROW_ROLE:
                return row
            if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
                if col == _NAME:  # shortened in the middle when huge (laid out at each paint)
                    return elide_middle(display_text(row.name))
                if col == _TYPE:
                    return _type_text(row)
                if row.error is not None:
                    return row.error
                if row.truncated:
                    if row.vlen:  # storage_bytes counts 16-byte heap ids, not the value
                        return row.preview
                    size = f"{fmt_bytes(row.storage_bytes)} value" if row.storage_bytes else ""
                    return row.preview or size
                return row.preview
            if role == Qt.ItemDataRole.AccessibleTextRole:
                return f"{display_text(row.name)}, {_type_text(row)}"
            if role == Qt.ItemDataRole.AccessibleDescriptionRole:
                if row.error is not None:
                    return f"cannot be read: {row.error}. Press Return for Details."
                if row.truncated:
                    if row.vlen:
                        size = "variable-length value"
                    else:
                        size = f"{fmt_bytes(row.storage_bytes)} value" if row.storage_bytes else ""
                    shown = row.preview or size or "value not listed"
                    return f"{shown}. Press Return for Show more."
                return row.preview
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            return None
        except Exception:
            log_override_error(self, "data")
            return None


class _ValueDelegate(QStyledItemDelegate):
    """Paints the Value column: preview + "Show more", or error icon + text + "Details"."""

    linkClicked = Signal(object)  # row (rule R10: no Signal(int))  # noqa: N815

    def __init__(
        self, theme: ThemeManager, data_font: QFont | None, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._data_font = data_font

    def _value_font(self, option: QStyleOptionViewItem) -> QFont:
        """Values in the data font (contract 5.3); links keep the interface font."""
        return QFont(self._data_font) if self._data_font is not None else _opt_font(option)

    @staticmethod
    def _row(index: QModelIndex | QPersistentModelIndex) -> AttrRow | None:
        row = index.data(ROW_ROLE)
        return row if isinstance(row, AttrRow) else None

    def link_rect(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QRect | None:
        """Where the row's link text is painted (``None``: the row has no link)."""
        row = self._row(index)
        if row is None or index.column() != _VALUE or not (row.truncated or row.error):
            return None
        return self._layout(option, index, row)[2]

    def _layout(
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
        row: AttrRow,
    ) -> tuple[QRect, str, QRect | None, QRect | None]:
        """(text rect, elided text, link rect, icon rect) of a Value cell."""
        rect = _opt_rect(option).adjusted(Space.HALF, 0, -Space.HALF, 0)
        fm = QFontMetrics(self._value_font(option))
        link_fm = QFontMetrics(_opt_font(option))
        link_text = DETAILS if row.error is not None else (SHOW_MORE if row.truncated else "")
        icon: QRect | None = None
        if row.error is not None:
            icon = QRect(rect.left(), rect.center().y() - Space.ICON // 2, Space.ICON, Space.ICON)
            rect = rect.adjusted(Space.ICON + Space.HALF, 0, 0, 0)
        link: QRect | None = None
        if link_text:
            width = link_fm.horizontalAdvance(link_text)
            link = QRect(rect.right() - width + 1, rect.top(), width, rect.height())
            rect = rect.adjusted(0, 0, -(width + Space.S1), 0)
        value = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        elided = fm.elidedText(value, Qt.TextElideMode.ElideRight, max(0, rect.width()))
        if link is not None:  # the link follows the text, not the cell's right edge
            left = rect.left() + fm.horizontalAdvance(elided) + (Space.S1 if elided else 0)
            link.moveLeft(min(link.left(), left))
        return rect, elided, link, icon

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        try:
            row = self._row(index)
            if index.column() != _VALUE or row is None:
                super().paint(painter, option, index)
                return
            opt = QStyleOptionViewItem(option)
            self.initStyleOption(opt, index)
            opt.text = ""  # type: ignore[attr-defined]  # PySide6 stub gap
            widget = opt.widget  # type: ignore[attr-defined]
            style = widget.style() if widget is not None else None
            if style is not None:
                style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
            tokens = self._theme.tokens
            selected = bool(opt.state & QStyle.StateFlag.State_Selected)  # type: ignore[attr-defined]
            text_rect, elided, link, icon = self._layout(option, index, row)
            painter.save()
            try:
                painter.setFont(self._value_font(option))
                if icon is not None:
                    color = tokens.selection_text if selected else tokens.error
                    pm = self._theme.icons.pixmap(
                        "error", color, icon.size(), painter.device().devicePixelRatioF()
                    )
                    painter.drawPixmap(icon, pm)
                if row.error is not None:
                    color = tokens.selection_text if selected else tokens.error
                elif selected:
                    color = opt.palette.color(QPalette.ColorRole.HighlightedText)  # type: ignore[attr-defined]
                    color = color.name()
                else:
                    color = tokens.text
                painter.setPen(QColor(color))
                align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                painter.drawText(text_rect, int(align), elided)
                if link is not None:
                    font = _opt_font(option)
                    font.setUnderline(True)
                    painter.setFont(font)
                    painter.setPen(QColor(tokens.selection_text if selected else tokens.accent_fg))
                    label = DETAILS if row.error is not None else SHOW_MORE
                    painter.drawText(link, int(align), label)
            finally:
                painter.restore()
        except Exception:
            log_override_error(self, "paint")

    def sizeHint(  # noqa: N802
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        try:
            size = super().sizeHint(option, index)
            return QSize(size.width(), Space.ROW)
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(0, Space.ROW)

    def editorEvent(self, event: QEvent, model, option, index) -> bool:  # noqa: N802
        try:
            if (
                event.type() == QEvent.Type.MouseButtonRelease
                and isinstance(event, QMouseEvent)
                and event.button() == Qt.MouseButton.LeftButton
            ):
                link = self.link_rect(option, index)
                if link is not None and link.contains(event.position().toPoint()):
                    self.linkClicked.emit(index.row())
                    return True
        except Exception:
            log_override_error(self, "editorEvent")
        return super().editorEvent(event, model, option, index)


class AttributesView(QTableView):
    """The attribute table (accessibleName "Attributes"). ``showMoreRequested(name)`` for a
    truncated row's link or Return; ``detailsRequested(name)`` for an unreadable one."""

    showMoreRequested = Signal(str)  # attribute name  # noqa: N815
    detailsRequested = Signal(str)  # attribute name  # noqa: N815

    def __init__(
        self,
        theme: ThemeManager,
        data_font: QFont | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("attributesView")
        self.setAccessibleName("Attributes")
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setTabKeyNavigation(False)
        vheader = self.verticalHeader()
        vheader.setVisible(False)
        vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vheader.setDefaultSectionSize(Space.ROW)
        header = self.horizontalHeader()
        header.setAccessibleName("Attribute columns")
        header.setStretchLastSection(True)
        header.setHighlightSections(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setMinimumSectionSize(COLUMN_MIN_WIDTH)
        # The stretched last section never shrinks below the default size (measured).
        header.setDefaultSectionSize(COLUMN_MIN_WIDTH)
        self._text_widths = (0, 0)  # widest Name and Type text of the shown rows
        self._fitting = False
        self._user_sized = False
        header.sectionResized.connect(self._on_section_resized)
        self._delegate = _ValueDelegate(theme, data_font, self)
        self.setItemDelegate(self._delegate)
        self._delegate.linkClicked.connect(self._activate_row)
        self.doubleClicked.connect(lambda index: self._activate_row(index.row()))

    def attributes_model(self) -> AttributesModel | None:
        model = self.model()
        return model if isinstance(model, AttributesModel) else None

    def setModel(self, model) -> None:  # noqa: N802
        old = self.model()
        if old is not None:
            with contextlib.suppress(RuntimeError, TypeError):  # not connected
                old.modelReset.disconnect(self._on_model_reset)
        super().setModel(model)
        if model is not None:
            model.modelReset.connect(self._on_model_reset)
        self._on_model_reset()

    def fit_columns(self) -> None:
        """Name and Type as wide as their text, at most ``COLUMN_SHARE_MAX`` of the table each
        (Value, the last section, stretches over the rest); nothing once the user resized one."""
        if self._user_sized:
            return
        width = self.viewport().width()
        if width <= 0:
            return
        header = self.horizontalHeader()
        cap = max(COLUMN_MIN_WIDTH, int(width * COLUMN_SHARE_MAX))
        pad = 2 * Space.S1
        self._fitting = True
        try:
            for column, text in zip((_NAME, _TYPE), self._text_widths, strict=True):
                title = header.fontMetrics().horizontalAdvance(_COLUMNS[column])
                wanted = max(COLUMN_MIN_WIDTH, text + pad, title + pad)
                if header.sectionSize(column) != min(wanted, cap):
                    header.resizeSection(column, min(wanted, cap))
        finally:
            self._fitting = False

    @guarded
    def _on_model_reset(self) -> None:
        model = self.attributes_model()
        name = type_ = 0
        if model is not None:
            fm = QFontMetrics(self.font())
            for i in range(min(model.rowCount(), COLUMN_FIT_ROWS)):
                row = model.row(i)  # more text than a capped column shows is not measured
                name = max(name, fm.horizontalAdvance(display_text(row.name[:_MEASURED_CHARS])))
                type_ = max(type_, fm.horizontalAdvance(_type_text(row)[:_MEASURED_CHARS]))
        self._text_widths = (name, type_)
        self.fit_columns()

    @guarded
    def _on_section_resized(self, index: int, _old: int, _new: int) -> None:
        if not self._fitting and index in (_NAME, _TYPE):
            self._user_sized = True  # dragged by the user: keep their widths

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        try:
            self.fit_columns()
        except Exception:
            log_override_error(self, "resizeEvent")

    def link_rect(self, row: int) -> QRect | None:
        """Viewport rect of ``row``'s link ("Show more" / "Details"), for tests and a11y."""
        model = self.model()
        if not isinstance(model, AttributesModel):
            return None
        index = model.index(row, _VALUE)
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        option.rect = self.visualRect(index)  # type: ignore[attr-defined]
        option.font = self.font()  # type: ignore[attr-defined]
        return self._delegate.link_rect(option, index)

    def fit_height(self) -> None:
        """Height for up to ``VIEW_MAX_ROWS`` rows (the table scrolls beyond)."""
        rows = self.model().rowCount() if self.model() is not None else 0
        shown = max(1, min(VIEW_MAX_ROWS, rows))
        header = self.horizontalHeader().sizeHint().height()
        frame = 2 * self.frameWidth()
        scroll = self.horizontalScrollBar().sizeHint().height()
        self.setFixedHeight(header + shown * Space.ROW + frame + scroll)

    @guarded
    def _activate_row(self, row: int) -> None:
        model = self.attributes_model()
        if model is None or not 0 <= row < model.rowCount():
            return
        attr = model.row(row)
        if attr.error is not None:
            self.detailsRequested.emit(attr.name)
        elif attr.truncated:
            self.showMoreRequested.emit(attr.name)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                index = self.currentIndex()
                if index.isValid():
                    event.accept()
                    self._activate_row(index.row())
                    return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)


class AttrValuePopup(ValuePopup):
    """The Inspector's "Show more" popup: :class:`ValuePopup` with its M2 names (object name
    ``attrValuePopup``, accessible name "Attribute value"), titled with the attribute's name."""

    def __init__(
        self, theme: ThemeManager, data_font: QFont, parent: QWidget | None = None
    ) -> None:
        super().__init__(
            theme,
            data_font,
            parent,
            object_name="attrValuePopup",
            accessible_name="Attribute value",
        )

    def set_value(self, v: AttrValue) -> None:  # type: ignore[override]  # attribute values only
        """Show ``v`` (titled with its name); the popup now owns its lease."""
        super().set_value(v, title=v.name)

    def value(self) -> AttrValue | None:
        value = super().value()
        return value if isinstance(value, AttrValue) else None

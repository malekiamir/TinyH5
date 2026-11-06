"""The value card: what the Data tab shows for a scalar dataset (M3 contract 4.5.3, 4.6).

:class:`ValueCard` shows the dataset's type on one line and its value in the data font,
selectable; a compound scalar shows one name / value row per leaf (dotted names, nested members
flattened, as the grid's columns). The texts are the grid's cell texts
(:func:`tinyh5.services.cells.format_column` with the current number format), styled the same
way (NaN and NaT in italics, unlabelled enum values in the warning colour, references as links).
"Copy Value" puts :meth:`ValueCard.copy_text` on the clipboard: the canonical full-precision
text of :func:`tinyh5.services.cells.copy_texts`, or for a compound one ``name<TAB>value`` line
per leaf (each part TSV-quoted, :func:`tinyh5.services.cells.tsv_field`). A value whose text is
cut (``F_TRUNC``: longer than a cell shows, or clipped at 4,096 bytes on the I/O thread) gets
"Show Full Value", which emits ``valueRequested``; :meth:`ValueCard.requested_column` says
which leaf the user asked for. A value the I/O thread clipped copies as the part the tile holds
followed by "…" (the popover has the whole value).

The card keeps the :class:`~tinyh5.services.grid_types.GridTile` it shows for Copy; it does not
own its lease (the grid's tile store does). A compound with more than :data:`FIELD_ROWS_MAX`
leaves shows the first ones and says so; Copy Value copies all of them. UI thread only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.cells import (
    ERROR,
    F_TRUNC,
    LINK,
    MUTED,
    SPECIAL,
    STYLE_MASK,
    WARN,
    NumberFormat,
    copy_texts,
    format_column,
    tsv_field,
)
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_text
from tinyh5.services.grid_types import GridTile
from tinyh5.ui.errors import guarded
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Palette, Space
from tinyh5.ui.widgets.states import LoadingState, StatePage, StatePane

__all__ = ["FIELD_ROWS_MAX", "SHOW_FULL_VALUE", "ValueCard"]

#: Leaves of a compound scalar shown as rows (Copy Value copies every leaf).
FIELD_ROWS_MAX: Final = 500
#: The button text of a cut value.
SHOW_FULL_VALUE: Final = "Show Full Value"
_ELLIPSIS: Final = "…"


def _role(style: int) -> str:
    """The colour token of a cell style (painter rule 4.4.2)."""
    code = style & STYLE_MASK
    if code in (SPECIAL, MUTED):
        return "secondary_text"
    if code == LINK:
        return "accent_fg"
    if code == ERROR:
        return "error"
    if code == WARN:
        return "warning"
    return "text"


class _Field:
    """One shown value: its label, style and whether it is cut."""

    __slots__ = ("column", "label", "name", "style", "text")

    def __init__(self, column: int, name: str, text: str, style: int, label: QLabel) -> None:
        self.column, self.name, self.text, self.style, self.label = (
            column,
            name,
            text,
            style,
            label,
        )


class ValueCard(QWidget):
    """A scalar dataset's value (objectName "valueCard", accessible name "Value of {name}").
    Thread: UI."""

    valueRequested = Signal()  # noqa: N815  Show Full Value (requested_column() says which)

    def __init__(
        self, theme: ThemeManager, data_font: QFont, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("valueCard")
        self.setAccessibleName("Value")
        self._theme = theme
        self._data_font = QFont(data_font)
        self._columns: tuple[ColumnSpec, ...] = ()
        self._tile: GridTile | None = None
        self._paths: Mapping[int, str] | None = None
        self._fields: list[_Field] = []
        self._buttons: list[QPushButton] = []
        self._requested = 0
        self._name = ""

        content = StatePane(self)
        self._type = QLabel(content)
        self._type.setObjectName("valueCardType")
        self._type.setTextFormat(Qt.TextFormat.PlainText)
        self._type.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        self._body = QWidget()
        self._grid = QGridLayout(self._body)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(Space.S2)
        self._grid.setVerticalSpacing(Space.HALF)
        self._scroll = QScrollArea(content)
        self._scroll.setWidget(self._body)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._note = QLabel(content)
        self._note.setTextFormat(Qt.TextFormat.PlainText)
        self._note.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self._note.hide()
        self.copy_button = QPushButton("Copy Value", content)
        self.copy_button.setIcon(theme.icons.icon("copy"))
        self.copy_button.setToolTip("Copy the value at full precision")
        self.copy_button.clicked.connect(self._copy)
        self.full_button = QPushButton(SHOW_FULL_VALUE, content)
        self.full_button.setToolTip("Show the whole value")
        self.full_button.clicked.connect(lambda _checked=False: self._request(0))
        self.full_button.hide()
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(Space.S1)
        buttons.addWidget(self.copy_button)
        buttons.addWidget(self.full_button)
        buttons.addStretch(1)
        inner = QVBoxLayout(content)
        inner.setContentsMargins(Space.S3, Space.S2, Space.S3, Space.S2)
        inner.setSpacing(Space.S1)
        inner.addWidget(self._type)
        inner.addWidget(self._scroll, 1)
        inner.addWidget(self._note)
        inner.addLayout(buttons)
        self.state = StatePage(
            content, icons=theme.icons, theme=theme, loading=LoadingState(3, theme=theme)
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.state)
        self.copy_button.setEnabled(False)
        theme.changed.connect(self._on_theme)

    # ------------------------------------------------------------------ API
    def set_loading(self, *, name: str = "") -> None:
        """Wait for the value of the dataset named ``name`` (the skeleton appears after the
        loading delay)."""
        self._set_name(name)
        self._clear()
        self.copy_button.setEnabled(False)
        self.state.show_loading()

    def set_value(
        self,
        columns: Sequence[ColumnSpec],
        tile: GridTile,
        fmt: NumberFormat,
        *,
        name: str | None = None,
        paths: Mapping[int, str] | None = None,
    ) -> None:
        """Show the scalar ``tile`` of a dataset whose columns are ``columns`` in the number
        format ``fmt``. ``name``: the dataset's name for the accessible name (kept from
        :meth:`set_loading` when ``None``). ``paths``: reference targets by address, as the
        grid's address cache knows them (``None``: shown as addresses, without links)."""
        if name is not None:
            self._set_name(name)
        if not columns:
            raise ValueError("a value card needs at least one column")
        width = tile.cols[1] - tile.cols[0]
        if width != len(columns):
            raise ValueError(f"a tile of {width} columns for {len(columns)} column specs")
        self._clear()
        self._columns = tuple(columns)
        self._tile = tile
        self._paths = paths
        compound = self._compound()
        self._type.setText(self._type_text())
        shown = columns if not compound else columns[:FIELD_ROWS_MAX]
        for i, spec in enumerate(shown):
            texts, styles = format_column(
                tile.column(i),
                spec,
                fmt,
                lengths=tile.lengths.get(i),
                refs=tile.refs.get(i),
                paths=paths,
            )
            text, style = (texts[0], styles[0]) if texts else ("", MUTED)
            leaf = display_text(spec.name)
            label = QLabel(self._body)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setFont(self._data_font)
            label.setText(text)
            label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            label.setAccessibleName(f"{leaf} value" if compound else "Value")
            label.setAccessibleDescription(spec.type_text)
            label.setToolTip(spec.tooltip if compound else "")
            field = _Field(i, leaf, text, style, label)
            self._style(field)
            self._fields.append(field)
            if compound:
                caption = QLabel(leaf, self._body)
                caption.setTextFormat(Qt.TextFormat.PlainText)
                caption.setToolTip(spec.tooltip)
                caption.setBuddy(label)
                self._grid.addWidget(caption, i, 0, Qt.AlignmentFlag.AlignTop)
                self._grid.addWidget(label, i, 1, Qt.AlignmentFlag.AlignTop)
                if style & F_TRUNC:
                    button = QPushButton(SHOW_FULL_VALUE, self._body)
                    button.setAccessibleName(f"{SHOW_FULL_VALUE} of {leaf}")
                    button.clicked.connect(lambda _checked=False, c=i: self._request(c))
                    self._grid.addWidget(button, i, 2, Qt.AlignmentFlag.AlignTop)
                    self._buttons.append(button)
            else:
                label.setWordWrap(True)
                self._grid.addWidget(label, 0, 0, Qt.AlignmentFlag.AlignTop)
        self._grid.setColumnStretch(1 if compound else 0, 1)
        self._grid.setRowStretch(len(shown), 1)
        hidden = len(columns) - len(shown)
        if hidden > 0:
            self._note.setText(
                f"Showing the first {len(shown):,} of {len(columns):,} fields. "
                "Copy Value copies all of them."
            )
            self._note.show()
        self.full_button.setVisible(
            not compound and bool(self._fields) and bool(self._fields[0].style & F_TRUNC)
        )
        self.copy_button.setEnabled(True)
        self.state.show_content()

    def copy_text(self) -> str:
        """What Copy puts on the clipboard: the value's canonical full-precision text (5.1.1),
        or one ``name<TAB>value`` line per leaf of a compound; ``""`` before a value is shown."""
        tile = self._tile
        if tile is None or not self._columns:
            return ""
        texts = [self._copy_one(tile, i, spec) for i, spec in enumerate(self._columns)]
        if not self._compound():
            return texts[0]
        lines = [
            f"{tsv_field(display_text(spec.name))}\t{tsv_field(text)}"
            for spec, text in zip(self._columns, texts, strict=True)
        ]
        return "\n".join(lines)

    def requested_column(self) -> int:
        """The column (leaf index) whose Show Full Value was used last (0 for a plain value)."""
        return self._requested

    def truncated_columns(self) -> tuple[int, ...]:
        """The columns whose shown text is cut (they have Show Full Value)."""
        return tuple(f.column for f in self._fields if f.style & F_TRUNC)

    def texts(self) -> list[tuple[str, str]]:
        """``(leaf name, shown text)`` per shown value ("" as the name of a plain value)."""
        return [(f.name, f.text) for f in self._fields]

    def styles(self) -> list[int]:
        """The cell style (``cells`` codes and flags) of each shown value."""
        return [f.style for f in self._fields]

    def value_labels(self) -> list[QLabel]:
        return [f.label for f in self._fields]

    def type_text(self) -> str:
        return self._type.text()

    def has_value(self) -> bool:
        return self._tile is not None

    # ------------------------------------------------------------------ internals
    def _set_name(self, name: str) -> None:
        self._name = display_text(name)
        self.setAccessibleName(f"Value of {self._name}" if self._name else "Value")

    def _compound(self) -> bool:
        return len(self._columns) > 1 or (
            bool(self._columns) and self._columns[0].member is not None
        )

    def _type_text(self) -> str:
        if not self._compound():
            return self._columns[0].type_text
        members = {spec.member for spec in self._columns}
        n = len(members)
        return f"compound ({n:,} field{'' if n == 1 else 's'})"

    def _copy_one(self, tile: GridTile, i: int, spec: ColumnSpec) -> str:
        values = tile.column(i)
        texts = copy_texts(values, spec, refs=tile.refs.get(i), paths=self._paths)
        text = texts[0] if texts else ""
        lengths = tile.lengths.get(i)
        if lengths is not None:
            full = np.asarray(lengths).reshape(-1)
            if full.size and int(full[0]) >= 0:
                text += _ELLIPSIS  # the I/O thread clipped it: the tile holds only its start
        return text

    def _clear(self) -> None:
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        for row in range(self._grid.rowCount()):  # a compound's layout must not stay behind
            self._grid.setRowStretch(row, 0)
        for column in range(self._grid.columnCount()):
            self._grid.setColumnStretch(column, 0)
        self._fields = []
        self._buttons = []
        self._tile = None
        self._columns = ()
        self._paths = None
        self._requested = 0
        self._type.clear()
        self._note.hide()
        self.full_button.hide()

    def _style(self, field: _Field) -> None:
        tokens: Palette = self._theme.tokens
        role = _role(field.style)
        pal = QPalette(field.label.palette())
        color = QColor(getattr(tokens, role))
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            pal.setColor(group, QPalette.ColorRole.WindowText, color)
        field.label.setPalette(pal)
        font = QFont(self._data_font)
        code = field.style & STYLE_MASK
        font.setItalic(code == SPECIAL)
        font.setUnderline(code == LINK)
        field.label.setFont(font)
        field.label.setProperty("tokenRole", role)

    @guarded
    def _on_theme(self, _tokens: object) -> None:
        for field in self._fields:
            self._style(field)

    @guarded
    def _request(self, column: int) -> None:
        self._requested = column
        self.valueRequested.emit()

    @guarded
    def _copy(self, _checked: bool = False) -> None:
        text = self.copy_text()
        clipboard = QGuiApplication.clipboard()
        if text and clipboard is not None:
            clipboard.setText(text)

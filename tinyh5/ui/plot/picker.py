"""The Plot tab's series panel and the Add Dataset dialog (contract 4.4.10, 4.6) [UX3][UX16].

:class:`SeriesPanel` (objectName ``plotSeries``) holds, top to bottom:

* the **X combo** (accessible name "X axis"): "Row index", "{name} (dimension scale)" for the
  row dimension's scale, "{name} ({type})" for every X-capable column (bool, enum and bitfield
  included, complex not), and "Other Dataset…";
* the **Y list** (accessible name "Y series"), checkable and filterable: one item per column,
  the plotted ones checked with their colour swatch; columns that cannot be plotted are
  disabled with the tooltip "'{name}' holds {kind}, which cannot be plotted.". Above
  :data:`PICKER_LIST_MAX` columns a **Columns** field (``goto.parse_index``'s grammar,
  comma-separated: ``0, 17, 1e5, end-1``; its errors are Go to Row's texts) chooses them and
  the list shows only the plotted series [UX16];
* [Add Dataset…];
* the **Chart type** radios (Line, Scatter, Density, Histogram), the **Complex part** radios
  (Magnitude, Phase, Real Part, Imaginary Part; only for complex series), a **Bins** spin box
  stepping through ``BIN_CHOICES`` (histograms only), and the checkboxes Log X, Log Y, Grid
  Lines and Legend (a histogram's Log Y is its count axis; there is no Log Count control).

The series rows are the checked items. Their keys (not actions, rule 20): Space toggles the
current series' visibility, Delete and Backspace remove it (never the last series), and the
Menu key, Shift+F10 or a right-click open its row menu: "Colour" (the 8 palette slots by name),
"Show on Right Axis" and "Remove". More than ``MAX_SERIES`` Y columns are refused with the
notice of 4.6.

The panel only edits: it emits ``specEdited(PlotSpec)``, ``styleEdited((series,
SeriesStyle))``, ``currentSeriesChanged(int)``, ``seriesRemoved(int)``, ``binsEdited(int)``,
``togglesEdited({"log_x", "log_y", "grid", "legend"})``, ``addDatasetRequested()`` and the
additions ``xDatasetRequested()`` (the X combo's "Other Dataset…") and
``noticeRequested(str)``; the owner applies them to the controller and calls
:meth:`SeriesPanel.set_spec` back.

:class:`AddDatasetDialog` (non-modal, shown with ``open()``; objectName ``plotAddDataset``)
lists the row dimension's scale first, then the equal-length siblings ``PlotPort.siblings``
finds among the first 1,000 links [UX4], then a Path field. It never picks a dataset by
itself [UX3]. [Add] (or [Use as X]) emits ``chosen(path)`` and keeps the dialog open: the
owner calls :meth:`AddDatasetDialog.finish` once the dataset was added, or
:meth:`AddDatasetDialog.show_mismatch` with 4.2.4's message to show it under the field.

Milestone 5b (4.5 #4, rule 65): every ``ColumnRef`` built from a column spec or a scale goes
through ``services.tables.column_ref`` / ``scale_ref``: for a pandas table target
(``set_columns(..., path=target)``) a column is a ref of its source dataset named by the
column, a pickled ("refused") column has no ref and is listed disabled with M4's words for
pickles ("'{name}' holds pandas Python objects (pickles), which cannot be plotted."), and the
table's index is an X choice "{name} (index)".

No pyqtgraph (rule 26). Thread: UI only.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import Any, Final, cast, overload

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.decimate import Selector
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.stats import BIN_CHOICES, snap_bins
from tinyh5.services import plot_axes as pa
from tinyh5.services import tables
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_text
from tinyh5.services.goto import GotoError, parse_index
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.plot_types import (
    MAX_SERIES,
    ChartType,
    ColumnRef,
    PlotFailed,
    PlotOpened,
    Siblings,
    SiblingsRequest,
)
from tinyh5.services.ports import PlotPort
from tinyh5.services.requests import ViewKey
from tinyh5.ui.errors import guarded
from tinyh5.ui.plot.controller import PlotSpec
from tinyh5.ui.plot.model import SERIES_SLOTS, SeriesStyle
from tinyh5.ui.plot.theme import DARK_SERIES, LIGHT_SERIES, SERIES_NAMES

__all__ = [
    "CHART_TEXTS",
    "PART_TEXTS",
    "PICKER_LIST_MAX",
    "AddDatasetDialog",
    "SeriesPanel",
    "refused_reason",
]

log = logging.getLogger(__name__)

#: Above this many columns the Y list gives way to the Columns field [UX16].
PICKER_LIST_MAX: Final = 4_096
#: The chart radios, in 6.1's cycle order.
CHART_TEXTS: Final[tuple[tuple[ChartType, str], ...]] = (
    ("line", "Line"),
    ("scatter", "Scatter"),
    ("density", "Density"),
    ("histogram", "Histogram"),
)
#: The complex part radios (Magnitude is also the stored default ``Selector.VALUE``).
PART_TEXTS: Final[tuple[tuple[Selector, str], ...]] = (
    (Selector.ABS, "Magnitude"),
    (Selector.PHASE, "Phase"),
    (Selector.REAL, "Real Part"),
    (Selector.IMAG, "Imaginary Part"),
)
_ROW_INDEX: Final = "Row index"
_OTHER: Final = "Other Dataset…"
_X_ROW: Final = "row"
_X_OTHER: Final = "other"
_SWATCH_PX: Final = 12
_REF_ROLE: Final = Qt.ItemDataRole.UserRole + 1
_MENU_KEYS: Final = frozenset({Qt.Key.Key_Menu})
#: Why a table column without a ref cannot be plotted when no kind says it (no rows).
_NO_VALUES: Final = "no values"


def _too_many(n: int) -> str:
    return f"Plot at most {MAX_SERIES} series at once ({n:,} columns are selected)."


def refused_reason(spec: ColumnSpec) -> str:
    """Why a column cannot be plotted, in 4.6's kind words (``""`` when it can): a pickled
    pandas column (``"refused"``, 5b) has M4's words for pickles, "pandas Python objects
    (pickles)"; any other column ``plot_axes.plottable``'s."""
    if spec.kind == "refused":
        spec = dataclasses.replace(spec, kind="pickled")
    return pa.plottable(spec) or ""


def _swatch(color: str, *, hidden: bool = False) -> QIcon:
    pm = QPixmap(_SWATCH_PX, _SWATCH_PX)
    c = QColor(color)
    if hidden:
        c.setAlpha(70)
    pm.fill(c)
    return QIcon(pm)


type _Choice = tuple[ColumnRef | None, str, str | None]


class _MatrixChoices(Sequence[_Choice]):
    """The Y choices of a matrix's columns ``(ref, "column {c:,}", reason)``, made when asked
    for: building them all at once took 0.28 s for the 131,372 columns of ``/sparse`` and
    would take about 2 s and 300 MB for a 10^6-column matrix, on the UI thread."""

    __slots__ = ("_count", "_path", "_reason")

    def __init__(self, path: str, count: int, reason: str | None) -> None:
        self._path = path
        self._count = max(0, int(count))
        self._reason = reason

    def __len__(self) -> int:
        return self._count

    def _item(self, c: int) -> _Choice:
        return (ColumnRef(self._path, (), 0, (0, c)), f"column {c:,}", self._reason)

    @overload
    def __getitem__(self, index: int) -> _Choice: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[_Choice]: ...
    def __getitem__(self, index: int | slice) -> _Choice | Sequence[_Choice]:
        if isinstance(index, slice):
            return [self._item(c) for c in range(*index.indices(self._count))]
        c = int(index)
        if c < 0:
            c += self._count
        if not 0 <= c < self._count:
            raise IndexError(index)
        return self._item(c)


class _BinsSpin(QSpinBox):
    """A spin box whose steps walk through ``BIN_CHOICES`` (divisors of 72,000)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setRange(BIN_CHOICES[0], BIN_CHOICES[-1])
        self.setValue(100)
        self.setAccessibleName("Bins")
        self.setKeyboardTracking(False)

    @guarded
    def stepBy(self, steps: int) -> None:  # noqa: N802
        choices = list(BIN_CHOICES)
        current = snap_bins(self.value())
        i = choices.index(current) if current in choices else 0
        j = max(0, min(len(choices) - 1, i + steps))
        self.setValue(choices[j])

    @guarded
    def fixup(self, text: str) -> str:
        return text


class _SeriesList(QListWidget):
    """The Y list: Space, Delete/Backspace and the Menu key belong to the panel."""

    keyAction = Signal(str)  # noqa: N815

    @guarded
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key.Key_Space and not mods:
            self.keyAction.emit("visibility")
            return
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.keyAction.emit("remove")
            return
        if key in _MENU_KEYS or (
            key == Qt.Key.Key_F10 and mods & Qt.KeyboardModifier.ShiftModifier
        ):
            self.keyAction.emit("menu")
            return
        super().keyPressEvent(event)


class SeriesPanel(QWidget):
    """The Plot tab's series panel (4.4.10). UI thread."""

    specEdited = Signal(object)  # noqa: N815
    addDatasetRequested = Signal()  # noqa: N815
    styleEdited = Signal(object)  # noqa: N815
    currentSeriesChanged = Signal(object)  # noqa: N815  # an int (R10: never Signal(int))
    seriesRemoved = Signal(object)  # noqa: N815  # an int (R10: never Signal(int))
    binsEdited = Signal(object)  # noqa: N815  # an int (R10: never Signal(int))
    togglesEdited = Signal(object)  # noqa: N815
    xDatasetRequested = Signal()  # noqa: N815
    noticeRequested = Signal(str)  # noqa: N815

    def __init__(self, parent: QWidget | None = None, *, dark: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("plotSeries")
        self._dark = dark
        self._spec: PlotSpec | None = None
        self._styles: tuple[SeriesStyle, ...] = ()
        self._path = ""
        #: the plotted dataset's path the column refs are built from (a table target, 5b)
        self._dataset = ""
        self._base: ColumnRef | None = None
        self._columns: tuple[ColumnSpec, ...] = ()
        self._choices: Sequence[_Choice] = ()  # (ref, label, reason)
        self._large = False
        self._ncols = 0
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        x_label = QLabel("X", self)
        self.x_combo = QComboBox(self)
        self.x_combo.setAccessibleName("X axis")
        x_label.setBuddy(self.x_combo)
        layout.addWidget(x_label)
        layout.addWidget(self.x_combo)

        y_label = QLabel("Y", self)
        layout.addWidget(y_label)
        self.filter_field = QLineEdit(self)
        self.filter_field.setPlaceholderText("Filter")
        self.filter_field.setAccessibleName("Filter Y series")
        self.filter_field.setClearButtonEnabled(True)
        layout.addWidget(self.filter_field)
        self.columns_field = QLineEdit(self)
        self.columns_field.setAccessibleName("Columns")
        self.columns_field.setPlaceholderText("0, 17, 1e5, end-1")
        self.columns_field.setVisible(False)
        layout.addWidget(self.columns_field)
        self.columns_error = QLabel("", self)
        self.columns_error.setWordWrap(True)
        self.columns_error.setVisible(False)
        layout.addWidget(self.columns_error)
        self.y_list = _SeriesList(self)
        self.y_list.setAccessibleName("Y series")
        self.y_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.y_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        y_label.setBuddy(self.y_list)
        layout.addWidget(self.y_list, 1)
        self.add_button = QPushButton("Add Dataset…", self)
        layout.addWidget(self.add_button)

        self.chart_box = QGroupBox("Chart type", self)
        self.chart_box.setAccessibleName("Chart type")
        chart_layout = QVBoxLayout(self.chart_box)
        self.chart_group = QButtonGroup(self)
        self.chart_buttons: dict[ChartType, QRadioButton] = {}
        for chart, text in CHART_TEXTS:
            button = QRadioButton(text, self.chart_box)
            self.chart_group.addButton(button)
            chart_layout.addWidget(button)
            self.chart_buttons[chart] = button
        layout.addWidget(self.chart_box)

        self.part_box = QGroupBox("Complex part", self)
        self.part_box.setAccessibleName("Complex part")
        part_layout = QVBoxLayout(self.part_box)
        self.part_group = QButtonGroup(self)
        self.part_buttons: dict[Selector, QRadioButton] = {}
        for part, text in PART_TEXTS:
            button = QRadioButton(text, self.part_box)
            self.part_group.addButton(button)
            part_layout.addWidget(button)
            self.part_buttons[part] = button
        self.part_box.setVisible(False)
        layout.addWidget(self.part_box)

        bins_row = QHBoxLayout()
        self.bins_label = QLabel("Bins", self)
        self.bins_spin = _BinsSpin(self)
        self.bins_label.setBuddy(self.bins_spin)
        bins_row.addWidget(self.bins_label)
        bins_row.addWidget(self.bins_spin, 1)
        layout.addLayout(bins_row)
        self.bins_label.setVisible(False)
        self.bins_spin.setVisible(False)

        self.log_x = QCheckBox("Log X", self)
        self.log_x.setAccessibleName("Log X axis")
        self.log_y = QCheckBox("Log Y", self)
        self.log_y.setAccessibleName("Log Y axis")
        self.grid_lines = QCheckBox("Grid Lines", self)
        self.grid_lines.setAccessibleName("Grid lines")
        self.legend = QCheckBox("Legend", self)
        self.legend.setAccessibleName("Legend")
        for box in (self.log_x, self.log_y, self.grid_lines, self.legend):
            layout.addWidget(box)
        layout.addStretch(0)

        self.x_combo.activated.connect(self._on_x_chosen)
        self.filter_field.textChanged.connect(self._apply_filter)
        self.columns_field.returnPressed.connect(self._on_columns_entered)
        self.y_list.itemChanged.connect(self._on_item_changed)
        self.y_list.currentItemChanged.connect(self._on_current_item)
        self.y_list.keyAction.connect(self._on_key_action)
        self.y_list.customContextMenuRequested.connect(self._on_context_menu)
        self.add_button.clicked.connect(self._on_add_clicked)
        self.chart_group.buttonClicked.connect(self._on_chart_clicked)
        self.part_group.buttonClicked.connect(self._on_part_clicked)
        self.bins_spin.valueChanged.connect(self._on_bins)
        for box in (self.log_x, self.log_y, self.grid_lines, self.legend):
            box.toggled.connect(self._on_toggle)
        self._menu: QMenu | None = None

    # ------------------------------------------------------------------ contents
    def set_columns(
        self,
        opened: PlotOpened,
        columns: Sequence[ColumnSpec],
        scales: Sequence[ScaleSpec],
        *,
        matrix_columns: int | None = None,
        path: str | None = None,
    ) -> None:
        """Fill the X combo and the Y list for the plotted dataset of ``opened``: its column
        specs ``columns`` (a compound's fields, or the one spec of a plain dataset), its
        dimension ``scales``, and for a 2-D plain dataset the number of matrix columns
        (``matrix_columns``, an addition: the Y list then lists "column {c:,}"). ``path`` (an
        addition, 5b) is the plotted dataset's path when it is not the first series' (a table
        target, whose columns carry their sources): the refs are built from it."""
        self._updating = True
        try:
            base = opened.ys[0].ref if opened.ys else None
            self._base = base
            self._path = normalize_path(base.path) if base is not None else ""
            self._dataset = path if path is not None else (base.path if base is not None else "")
            self._columns = tuple(columns)
            self._choices = self._build_choices(base, self._columns, matrix_columns, self._dataset)
            self._ncols = len(self._choices)
            self._large = self._ncols > PICKER_LIST_MAX
            self.columns_field.setVisible(self._large)
            self.filter_field.setVisible(not self._large)
            self.columns_error.setVisible(False)
            self._fill_x(base, self._columns, scales, matrix_columns)
            self._fill_y()
        finally:
            self._updating = False

    @staticmethod
    def _column_ref(path: str, spec: ColumnSpec, base: ColumnRef) -> ColumnRef | None:
        """The ref of a compound's (or a table's) column: ``services.tables.column_ref``
        (rule 65); None for a pickled column or a malformed source."""
        try:
            return tables.column_ref(path, spec, base.axis, base.index)
        except ValueError:
            return None

    @staticmethod
    def _build_choices(
        base: ColumnRef | None,
        columns: tuple[ColumnSpec, ...],
        matrix_columns: int | None,
        path: str = "",
    ) -> Sequence[_Choice]:
        if base is None:
            return []
        out: list[_Choice] = []
        compound = any(spec.member_path for spec in columns)
        if compound:
            for spec in columns:
                ref = SeriesPanel._column_ref(path or base.path, spec, base)
                name = display_text(spec.name)
                reason = refused_reason(spec) or None
                if ref is None and reason is None:
                    reason = _NO_VALUES
                out.append((ref, name, reason))
            return out
        plain = columns[0] if columns else None
        reason = pa.plottable(plain) if plain is not None else None
        if len(base.index) == 2 and matrix_columns is not None and base.axis == 0:
            return _MatrixChoices(base.path, matrix_columns, reason)
        out.append((base, base.label(columns), reason))
        return out

    def _fill_x(
        self,
        base: ColumnRef | None,
        columns: tuple[ColumnSpec, ...],
        scales: Sequence[ScaleSpec],
        matrix_columns: int | None,
    ) -> None:
        combo = self.x_combo
        combo.clear()
        combo.addItem(_ROW_INDEX, _X_ROW)
        row_dim = base.axis if base is not None else 0
        for scale in scales:
            if scale.phantom or scale.column is None or not pa.x_capable(scale.column):
                continue
            if scale.source is None and scale.dim != row_dim:
                continue  # (a table's index labels the table's rows, whatever its source's axis)
            try:
                x = tables.scale_ref(scale)
            except ValueError:
                x = None
            if x is None:
                continue
            kind = "index" if scale.source is not None else "dimension scale"
            combo.addItem(f"{display_text(scale.name)} ({kind})", x)
        if base is not None:
            compound = any(spec.member_path for spec in columns)
            if compound:
                for spec in columns:
                    if spec.kind != "refused" and pa.x_capable(spec):
                        ref = self._column_ref(self._dataset or base.path, spec, base)
                        if ref is not None:
                            combo.addItem(f"{display_text(spec.name)} ({spec.type_text})", ref)
            elif (
                len(base.index) == 2
                and matrix_columns is not None
                and 0 < matrix_columns <= PICKER_LIST_MAX
                and columns
                and pa.x_capable(columns[0])
            ):
                for c in range(matrix_columns):
                    ref = ColumnRef(base.path, (), 0, (0, c))
                    combo.addItem(f"column {c:,} ({columns[0].type_text})", ref)
        combo.addItem(_OTHER, _X_OTHER)

    def _fill_y(self) -> None:
        lst = self.y_list
        lst.blockSignals(True)
        try:
            lst.clear()
            spec = self._spec
            plotted = set(spec.ys) if spec is not None else set()
            entries: list[_Choice]
            if self._large:
                entries = [
                    (ref, ref.label(self._columns), None)
                    for ref in (spec.ys if spec is not None else ())
                ]
            else:
                entries = list(self._choices)
                if spec is not None:  # series of other datasets (Add Dataset…) come last
                    known = {ref for ref, _, _ in entries}
                    entries.extend((ref, ref.label(), None) for ref in spec.ys if ref not in known)
            for ref, label, reason in entries:
                item = QListWidgetItem(label)
                item.setData(_REF_ROLE, ref)
                flags = item.flags() | Qt.ItemFlag.ItemIsUserCheckable
                if reason is not None:
                    flags &= ~Qt.ItemFlag.ItemIsEnabled
                    item.setToolTip(f"'{label}' holds {reason}, which cannot be plotted.")
                item.setFlags(flags)
                item.setCheckState(
                    Qt.CheckState.Checked if ref in plotted else Qt.CheckState.Unchecked
                )
                lst.addItem(item)
            self._decorate()
            self._apply_filter(self.filter_field.text())
        finally:
            lst.blockSignals(False)

    def _decorate(self) -> None:
        """Swatches, labels and hidden marks of the plotted series; the current series."""
        spec = self._spec
        palette = DARK_SERIES if self._dark else LIGHT_SERIES
        current_ref = spec.ys[spec.current] if spec is not None and spec.ys else None
        lst = self.y_list
        for k in range(lst.count()):
            item = lst.item(k)
            ref = item.data(_REF_ROLE)
            series = self._series_of(ref)
            if series is None:
                item.setIcon(QIcon())
                font = item.font()
                font.setItalic(False)
                item.setFont(font)
                continue
            style = self._styles[series] if series < len(self._styles) else None
            if style is not None:
                item.setIcon(_swatch(palette[style.slot % SERIES_SLOTS], hidden=not style.visible))
                text = style.label or item.text()
                if style.right:
                    text = f"{text} (right axis)"
                item.setText(text)
                font = item.font()
                font.setItalic(not style.visible)
                item.setFont(font)
                item.setToolTip("Hidden" if not style.visible else "")
            if ref == current_ref:
                lst.setCurrentItem(item)

    def _series_of(self, ref: object) -> int | None:
        spec = self._spec
        if spec is None or not isinstance(ref, ColumnRef):
            return None
        try:
            return spec.ys.index(ref)
        except ValueError:
            return None

    def set_spec(self, spec: PlotSpec, styles: Sequence[SeriesStyle]) -> None:
        """Show ``spec`` and the series ``styles`` (checks, swatches, X, chart, part)."""
        self._updating = True
        try:
            self._spec = spec
            self._styles = tuple(styles)
            self._fill_y()
            combo = self.x_combo
            target: object = _X_ROW if spec.x is None else spec.x
            index = next((k for k in range(combo.count()) if combo.itemData(k) == target), -1)
            if index < 0 and spec.x is not None:  # an X dataset chosen through Other Dataset…
                combo.insertItem(combo.count() - 1, spec.x.label(), spec.x)
                index = combo.count() - 2
            combo.setCurrentIndex(max(index, 0))
            button = self.chart_buttons.get(spec.chart)
            if button is not None:
                button.setChecked(True)
            part = Selector.ABS if spec.part is Selector.VALUE else spec.part
            if part in self.part_buttons:
                self.part_buttons[part].setChecked(True)
            histogram = spec.chart == "histogram"
            self.bins_label.setVisible(histogram)
            self.bins_spin.setVisible(histogram)
        finally:
            self._updating = False

    def set_chart_options(
        self, *, line: str | None, scatter: str | None, log_x: str | None, complex_part: bool
    ) -> None:
        """Disable the Line or Scatter radio or Log X with the tooltip of 4.6 (``None``:
        enabled); show the complex part radios for complex series."""
        for button, tip in (
            (self.chart_buttons["line"], line),
            (self.chart_buttons["scatter"], scatter),
            (self.log_x, log_x),
        ):
            button.setEnabled(tip is None)
            button.setToolTip(tip or "")
        self.part_box.setVisible(bool(complex_part))

    def set_toggles(self, *, log_x: bool, log_y: bool, grid: bool, legend: bool) -> None:
        """Show the toggles' states (an addition; no ``togglesEdited``)."""
        self._updating = True
        try:
            self.log_x.setChecked(log_x)
            self.log_y.setChecked(log_y)
            self.grid_lines.setChecked(grid)
            self.legend.setChecked(legend)
        finally:
            self._updating = False

    def set_bins(self, bins: int) -> None:
        """Show the histogram's bins (an addition; no ``binsEdited``)."""
        self._updating = True
        try:
            self.bins_spin.setValue(snap_bins(bins))
        finally:
            self._updating = False

    def set_dark(self, dark: bool) -> None:
        """The theme's palette for the swatches (a theme switch)."""
        self._dark = bool(dark)
        self._decorate()

    def series_menu(self, series: int) -> QMenu:
        """The row menu of a series (Colour, Show on Right Axis, Remove); parented to the
        panel and replaced by the next one (rule 25)."""
        if self._menu is not None:
            self._menu.deleteLater()
        menu = QMenu(self)
        self._menu = menu
        style = self._styles[series] if 0 <= series < len(self._styles) else None
        colours = QMenu("Colour", menu)  # parented: addMenu(title) leaves it to Python
        menu.addMenu(colours)
        palette = DARK_SERIES if self._dark else LIGHT_SERIES
        for slot, name in enumerate(SERIES_NAMES):
            action = colours.addAction(_swatch(palette[slot]), name)
            action.setCheckable(True)
            action.setChecked(style is not None and style.slot == slot)
            action.triggered.connect(lambda _c=False, s=series, k=slot: self._edit_slot(s, k))
        right = menu.addAction("Show on Right Axis")
        right.setCheckable(True)
        right.setChecked(style is not None and style.right)
        right.triggered.connect(lambda on, s=series: self._edit_right(s, bool(on)))
        remove = menu.addAction("Remove")
        remove.setEnabled(self._spec is not None and len(self._spec.ys) > 1)
        remove.triggered.connect(lambda _c=False, s=series: self._remove(s))
        return menu

    # ------------------------------------------------------------------ slots
    @guarded
    def _on_x_chosen(self, index: int) -> None:
        if self._updating or self._spec is None:
            return
        data = self.x_combo.itemData(index)
        if data == _X_OTHER:
            self.set_spec(self._spec, self._styles)  # back to the current X until one is chosen
            self.xDatasetRequested.emit()
            return
        x = None if data == _X_ROW else data
        if not (x is None or isinstance(x, ColumnRef)) or x == self._spec.x:
            return
        self.specEdited.emit(dataclasses.replace(self._spec, x=x))

    @guarded
    def _apply_filter(self, text: str) -> None:
        needle = text.strip().casefold()
        lst = self.y_list
        for k in range(lst.count()):
            item = lst.item(k)
            item.setHidden(bool(needle) and needle not in item.text().casefold())

    @guarded
    def _on_item_changed(self, item: QListWidgetItem) -> None:
        if self._updating or self._spec is None:
            return
        ref = item.data(_REF_ROLE)
        if not isinstance(ref, ColumnRef):
            return
        spec = self._spec
        on = item.checkState() == Qt.CheckState.Checked
        if on and ref not in spec.ys:
            if len(spec.ys) >= MAX_SERIES:
                self.noticeRequested.emit(_too_many(len(spec.ys) + 1))
                self._revert(item, on=False)
                return
            self.specEdited.emit(dataclasses.replace(spec, ys=(*spec.ys, ref)))
        elif not on and ref in spec.ys:
            if len(spec.ys) <= 1:
                self._revert(item, on=True)
                return
            self.seriesRemoved.emit(spec.ys.index(ref))

    def _revert(self, item: QListWidgetItem, *, on: bool) -> None:
        self._updating = True
        try:
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        finally:
            self._updating = False

    @guarded
    def _on_current_item(self, current: QListWidgetItem | None, _previous: object) -> None:
        if self._updating or current is None:
            return
        series = self._series_of(current.data(_REF_ROLE))
        if series is not None and self._spec is not None and series != self._spec.current:
            self.currentSeriesChanged.emit(series)

    def _current_item(self) -> QListWidgetItem | None:
        return cast("QListWidgetItem | None", self.y_list.currentItem())

    def _current_series(self) -> int | None:
        item = self._current_item()
        return self._series_of(item.data(_REF_ROLE)) if item is not None else None

    @guarded
    def _on_key_action(self, action: str) -> None:
        series = self._current_series()
        if series is None:
            return
        if action == "visibility":
            style = self._styles[series]
            self.styleEdited.emit((series, dataclasses.replace(style, visible=not style.visible)))
        elif action == "remove":
            self._remove(series)
        elif action == "menu":
            item = self._current_item()
            pos = self.y_list.visualItemRect(item).bottomLeft() if item is not None else QPoint()
            self.series_menu(series).popup(self.y_list.viewport().mapToGlobal(pos))

    @guarded
    def _on_context_menu(self, pos: QPoint) -> None:
        item = cast("QListWidgetItem | None", self.y_list.itemAt(pos))
        series = self._series_of(item.data(_REF_ROLE)) if item is not None else None
        if series is None:
            return
        self.series_menu(series).popup(self.y_list.viewport().mapToGlobal(pos))

    def _edit_slot(self, series: int, slot: int) -> None:
        if 0 <= series < len(self._styles):
            self.styleEdited.emit((series, dataclasses.replace(self._styles[series], slot=slot)))

    def _edit_right(self, series: int, on: bool) -> None:
        if 0 <= series < len(self._styles):
            self.styleEdited.emit((series, dataclasses.replace(self._styles[series], right=on)))

    def _remove(self, series: int) -> None:
        spec = self._spec
        if spec is None or len(spec.ys) <= 1 or not 0 <= series < len(spec.ys):
            return
        self.seriesRemoved.emit(series)

    @guarded
    def _on_add_clicked(self) -> None:
        self.addDatasetRequested.emit()

    @guarded
    def _on_chart_clicked(self, button: QRadioButton) -> None:
        if self._updating or self._spec is None:
            return
        chart = next((c for c, b in self.chart_buttons.items() if b is button), None)
        if chart is None:
            return
        self.specEdited.emit(dataclasses.replace(self._spec, chart=chart, chart_auto=False))

    @guarded
    def _on_part_clicked(self, button: QRadioButton) -> None:
        if self._updating or self._spec is None:
            return
        part = next((p for p, b in self.part_buttons.items() if b is button), None)
        if part is None:
            return
        ys = tuple(
            dataclasses.replace(ref, part=part) if self._is_complex(ref) else ref
            for ref in self._spec.ys
        )
        self.specEdited.emit(dataclasses.replace(self._spec, part=part, ys=ys))

    def _is_complex(self, ref: ColumnRef) -> bool:
        if ref.part is not Selector.VALUE:
            return True
        for spec in self._columns:
            if spec.source is not None:  # a table's column: matched by its ref (5b)
                base = self._base
                if base is not None and self._column_ref(self._dataset, spec, base) == ref:
                    return spec.kind == "complex"
                continue
            if normalize_path(ref.path) == self._path and spec.member_path == ref.member:
                return spec.kind == "complex"
        return False

    @guarded
    def _on_bins(self, value: int) -> None:
        if self._updating:
            return
        bins = snap_bins(value)
        if bins != value:
            self.set_bins(bins)
        self.binsEdited.emit(bins)

    @guarded
    def _on_toggle(self, _checked: bool) -> None:
        if self._updating:
            return
        self.togglesEdited.emit(
            {
                "log_x": self.log_x.isChecked(),
                "log_y": self.log_y.isChecked(),
                "grid": self.grid_lines.isChecked(),
                "legend": self.legend.isChecked(),
            }
        )

    @guarded
    def _on_columns_entered(self) -> None:
        """The Columns field: comma-separated column numbers in Go to Row's grammar."""
        spec = self._spec
        if spec is None:
            return
        text = self.columns_field.text()
        parts = [p for p in text.split(",") if p.strip()]
        try:
            if not parts:
                raise GotoError("Type a column number.")
            indices: list[int] = []
            for part in parts:
                index, _note = parse_index(part, self._ncols, what="column")
                if index not in indices:
                    indices.append(index)
        except GotoError as err:
            self.columns_error.setText(str(err))
            self.columns_error.setVisible(True)
            return
        self.columns_error.setVisible(False)
        if len(indices) > MAX_SERIES:
            self.noticeRequested.emit(_too_many(len(indices)))
            return
        refs: list[ColumnRef] = []
        for index in indices:
            ref, label, reason = self._choices[index]
            if reason is not None or ref is None:
                why = reason or _NO_VALUES
                self.columns_error.setText(f"'{label}' holds {why}, which cannot be plotted.")
                self.columns_error.setVisible(True)
                return
            refs.append(ref)
        self.specEdited.emit(dataclasses.replace(spec, ys=tuple(refs), current=0))


class AddDatasetDialog(QDialog):
    """Add Dataset… / Other Dataset… (4.4.10, 4.6). Non-modal (``open()``). UI thread.
    ``view`` and ``gen`` (additions) are the plot view's key and generation for its
    ``SiblingsRequest``."""

    chosen = Signal(str)

    def __init__(  # noqa: PLR0917 (the contract's positional signature, 4.4.10)
        self,
        plots: PlotPort,
        file_id: int,
        group: str,
        length: int,
        exclude: str,
        scales: Sequence[ScaleSpec],
        parent: QWidget,
        *,
        for_x: bool = False,
        view: ViewKey = ("plot", 0),
        gen: int = 0,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("plotAddDataset")
        self.setWindowTitle("Choose X Dataset" if for_x else "Add Dataset")
        self.setModal(False)
        self._plots = plots
        self._group = group
        self._length = int(length)
        self._view = view
        self._gen = int(gen)
        self._exclude = normalize_path(exclude) if exclude else ""
        layout = QVBoxLayout(self)
        list_label = QLabel("Datasets of the same length", self)
        self.list = QListWidget(self)
        self.list.setAccessibleName("Datasets of the same length")
        list_label.setBuddy(self.list)
        layout.addWidget(list_label)
        layout.addWidget(self.list, 1)
        self.status = QLabel("Looking for datasets of the same length…", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        path_label = QLabel("Path", self)
        self.path_field = QLineEdit(self)
        self.path_field.setAccessibleName("Path")
        path_label.setBuddy(self.path_field)
        layout.addWidget(path_label)
        layout.addWidget(self.path_field)
        self.message = QLabel("", self)
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.add_button = QPushButton("Use as X" if for_x else "Add", self)
        self.add_button.setDefault(True)
        self.add_button.setEnabled(False)
        self.cancel_button = QPushButton("Cancel", self)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self._paths: list[str] = []
        for scale in scales:
            if scale.phantom or scale.length != self._length:
                continue
            path = normalize_path(scale.path)
            if path == self._exclude or path in self._paths:
                continue
            self._paths.append(path)
            item = QListWidgetItem(f"{display_text(scale.name)} (dimension scale)")
            item.setData(_REF_ROLE, path)
            item.setToolTip(display_text(path))
            self.list.addItem(item)
        self.list.currentItemChanged.connect(self._on_current)
        self.list.itemDoubleClicked.connect(self._on_double_click)
        self.path_field.textChanged.connect(self._on_text)
        self.path_field.returnPressed.connect(self._on_add)
        self.add_button.clicked.connect(self._on_add)
        self.cancel_button.clicked.connect(self.reject)
        self._connected: list[tuple[Any, Any]] = []
        for name, slot in (("siblingsReady", self._on_siblings), ("failed", self._on_failed)):
            signal = getattr(plots, name, None)
            if signal is not None:
                signal.connect(slot)
                self._connected.append((signal, slot))
        self.finished.connect(self._disconnect)
        plots.siblings(
            SiblingsRequest(self._view, self._gen, int(file_id), group, self._length, exclude)
        )

    @guarded
    def _disconnect(self, _result: int = 0) -> None:
        for signal, slot in self._connected:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                log.debug("plot: a dialog slot was already disconnected")
        self._connected.clear()

    @guarded
    def _on_siblings(self, result: Siblings) -> None:
        if result.view != self._view:
            return
        for path in result.paths:
            norm = normalize_path(path)
            if norm == self._exclude or norm in self._paths:
                continue
            self._paths.append(norm)
            item = QListWidgetItem(display_text(norm))
            item.setData(_REF_ROLE, norm)
            self.list.addItem(item)
        texts: list[str] = []
        if not self._paths:
            texts.append(
                f"No dataset of {self._length:,} values among the first 1,000 links of "
                f"'{display_text(self._group)}'. Type a path."
            )
        if result.truncated:
            texts.append(
                f"Only the first 1,000 links of '{display_text(self._group)}' were searched."
            )
        self.status.setText(" ".join(texts))
        self.status.setVisible(bool(texts))

    @guarded
    def _on_failed(self, failed: PlotFailed) -> None:
        if failed.view != self._view or failed.op != "siblings":
            return
        self.status.setText(failed.error.user_message)

    @guarded
    def _on_current(self, current: QListWidgetItem | None, _previous: object) -> None:
        if current is not None:
            self.path_field.setText(str(current.data(_REF_ROLE)))

    @guarded
    def _on_double_click(self, item: QListWidgetItem) -> None:
        self.path_field.setText(str(item.data(_REF_ROLE)))
        self._on_add()

    @guarded
    def _on_text(self, text: str) -> None:
        self.add_button.setEnabled(bool(text.strip()))
        self.message.setVisible(False)

    @guarded
    def _on_add(self) -> None:
        text = self.path_field.text().strip()
        if not text:
            return
        self.message.setVisible(False)
        self.chosen.emit(normalize_path(text))

    def show_mismatch(self, text: str) -> None:
        """Show 4.2.4's length message (or another reason) under the Path field."""
        self.message.setText(text)
        self.message.setVisible(True)

    def finish(self) -> None:
        """The chosen dataset was added: close."""
        self.accept()

    @property
    def paths(self) -> tuple[str, ...]:
        """The datasets listed (scale first, then siblings)."""
        return tuple(self._paths)

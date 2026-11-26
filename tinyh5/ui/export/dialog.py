"""``ExportDialog``: Data > Export Data… (Milestone 5a contract 4.4.4, 5.3, 5.4).

The window builds an :class:`ExportContext` from the data grid (tests build their own): the
dataset, its slice and orientation, every visible column as ``(logical start, length)`` runs
(``ColumnLayout.logical_runs``) sharing one column spec for a matrix, the number of hidden
columns, Copy's header texts, row label and precisions, the grid's selection
(``GridController.export_selection()``) and every open HDF5 file. Everything is O(runs +
leaves): a context, a dialog and the spec it emits for 10^6 matrix columns in 3 runs hold three
pairs, never one entry per column (review M7).

The dialog (objectName "exportDialog", shown with ``open()``, deleted when it closes) offers:

* **Format:** "CSV (comma-separated text)" or "NumPy array (.npy)" (``export/format``).
* **Rows:** "Selection ({cells:,} cells)" (only with a selection of more than one cell);
  "Rows" from / to (inclusive, the Go to Row grammar of :mod:`tinyh5.services.goto`, parsed on
  every keystroke; under each field the row it names, a clamping note or the parser's sentence
  in the error colour, as M3's go bar, and "The last row must not come before the first.";
  typing in a field chooses Rows); the whole dataset ("Whole dataset ({rows:,} rows ×
  {cols:,} columns)", a 1-D dataset's "Whole dataset ({rows:,} values)", an N-D dataset's
  "Whole slice (…)", a scalar's "The value"). A scalar offers neither a selection nor rows; a
  dataset without rows offers no row range.
* **Options:** "Row numbers" and "Column names" (CSV; ``export/row_numbers``,
  ``export/header``); "All dimensions ({shape})" (NPY of an N-D dataset: the dataset's shape
  and dtype whatever the slice, so the row choice is set aside).
* **Notes:** the hidden columns left out; NPY's refusals (``export_jobs.npy_refusal`` of the
  exported columns, a selection that is not rectangular); the worker down, with [Restart
  Background Worker] (``restartWorkerRequested``). A refusal, a worker down and a row range
  that names no rows disable Export….

[Export…] opens the save dialog: a ``QFileDialog`` shown with ``open()`` ("Export Data as CSV" /
"Export Data as NPY", "CSV file (*.csv)" / "NumPy array (*.npy)", ``{dataset}.csv`` with M4's
name sanitising, the ``export/dir`` folder else Documents, the native overwrite prompt on). The
chosen file (:meth:`ExportDialog.export_to`) is refused under the buttons, the dialog staying
open, when it is an open HDF5 file ("'{file}' is the open HDF5 file; choose another name.",
``normcase(abspath)`` strings; the worker re-checks with ``samefile``) or the target of a
running export (``is_target``: "'{file}' is being exported already; choose another name.").
Otherwise the dialog builds the :class:`~tinyh5.services.export_types.ExportSpec` (an id from
``next_id``, the part file ``part_path(out, id, os.getpid())``), remembers the format, the
options and the folder, emits ``exportRequested`` with an :class:`ExportRequest` ``(spec,
label)`` whose label is the task's "Exporting '{name}' to CSV", and closes. A slot that cannot
start it (``ExportPort.start`` raising ``ValueError``: another export of that target started
first) calls :meth:`ExportDialog.refuse` with the text before it returns, and the dialog stays
open with that text under its buttons.

A pandas table target (Milestone 5b, ``"<group>\x00table"``) is exported like any dataset (the
worker's Slicer reads it); the dialog names it by its group (``describe.display_path``, rule
64): the heading "Export '{group name}'", the proposed ``{group name}.csv`` and the task label.

No file-system call on the UI thread (rule 60) beyond the one ``stat`` of the remembered folder
when the save dialog opens (``Settings.data_export_dir``) and Qt's own dialog. Colours are the
theme's tokens, read through the application style (``TinyStyle.tokens``) again on every
palette change, so a theme switch recolours the notes. Thread: UI.
"""

from __future__ import annotations

import itertools
import operator
import os
import posixpath
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple, get_args

import shiboken6
from PySide6.QtCore import QEvent, QLocale, QStandardPaths, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.adapters import split_target
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_path, display_text
from tinyh5.services.export_jobs import npy_refusal
from tinyh5.services.export_service import busy_text, target_key, task_label
from tinyh5.services.export_types import ExportFormat, ExportScope, ExportSpec, part_path
from tinyh5.services.goto import GotoError, GotoTarget, parse_index, preview
from tinyh5.services.gridgeom import SliceSpec
from tinyh5.services.settings import Settings
from tinyh5.ui.errors import guarded
from tinyh5.ui.grid.controller import ExportSelection
from tinyh5.ui.grid.gobar import GOTO_PLACEHOLDER
from tinyh5.ui.theme.fonts import ui_numeric_font
from tinyh5.ui.theme.tokens import LIGHT, Palette, Space

__all__ = [
    "ACCESSIBLE_NAMES",
    "ALL_DIMS_TEXT",
    "CANCEL_TEXT",
    "COLUMN_NAMES_TEXT",
    "DIALOG_TITLE",
    "EXPORT_TEXT",
    "FORMAT_TEXTS",
    "FORMAT_TITLE",
    "FROM_TEXT",
    "HEADING_TEXT",
    "HIDDEN_TEXT",
    "NAME_MAX",
    "ORDER_TEXT",
    "RECTANGLE_TEXT",
    "RESTART_TEXT",
    "ROWS_TEXT",
    "ROWS_TITLE",
    "ROW_NUMBERS_TEXT",
    "SAME_FILE_TEXT",
    "SAVE_FILTERS",
    "SAVE_TITLES",
    "SCALAR_TEXT",
    "SELECTION_TEXT",
    "TO_TEXT",
    "WHOLE_SLICE_TEXT",
    "WHOLE_TABLE_TEXT",
    "WHOLE_VALUES_TEXT",
    "WORKER_DOWN_TEXT",
    "ContextKind",
    "ExportContext",
    "ExportDialog",
    "ExportRequest",
    "dataset_name",
    "default_file_name",
    "shape_text",
]

type ContextKind = Literal["scalar", "vector", "matrix", "record"]

# Exact strings of contract 5.3.
DIALOG_TITLE: Final = "Export Data"
HEADING_TEXT: Final = "Export '{dataset}'"
FORMAT_TITLE: Final = "Format"
FORMAT_TEXTS: Final[Mapping[ExportFormat, str]] = {
    "csv": "CSV (comma-separated text)",
    "npy": "NumPy array (.npy)",
}
ROWS_TITLE: Final = "Rows"
SELECTION_TEXT: Final = "Selection ({cells:,} cells)"
ROWS_TEXT: Final = "Rows"
FROM_TEXT: Final = "from"
TO_TEXT: Final = "to"
ORDER_TEXT: Final = "The last row must not come before the first."
WHOLE_TABLE_TEXT: Final = "Whole dataset ({rows:,} rows × {cols:,} columns)"
WHOLE_VALUES_TEXT: Final = "Whole dataset ({rows:,} values)"
WHOLE_SLICE_TEXT: Final = "Whole slice ({rows:,} rows × {cols:,} columns)"
SCALAR_TEXT: Final = "The value"
ROW_NUMBERS_TEXT: Final = "Row numbers"
COLUMN_NAMES_TEXT: Final = "Column names"
ALL_DIMS_TEXT: Final = "All dimensions ({shape})"
HIDDEN_TEXT: Final = "{k:,} hidden columns are left out."
RECTANGLE_TEXT: Final = "NPY needs a rectangular selection; the selected cells do not form one."
SAME_FILE_TEXT: Final = "'{file}' is the open HDF5 file; choose another name."
WORKER_DOWN_TEXT: Final = "Background work stopped, so data cannot be exported."
RESTART_TEXT: Final = "Restart Background Worker"
CANCEL_TEXT: Final = "Cancel"
EXPORT_TEXT: Final = "Export…"
SAVE_TITLES: Final[Mapping[ExportFormat, str]] = {
    "csv": "Export Data as CSV",
    "npy": "Export Data as NPY",
}
SAVE_FILTERS: Final[Mapping[ExportFormat, str]] = {
    "csv": "CSV file (*.csv)",
    "npy": "NumPy array (*.npy)",
}
#: Accessible names of 5.4, by the widget's role in the dialog.
ACCESSIBLE_NAMES: Final[Mapping[str, str]] = {
    "format": "Export format",
    "rows": "Rows to export",
    "from": "From row",
    "to": "To row",
    "row_numbers": "Row numbers",
    "column_names": "Column names",
    "all_dims": "All dimensions",
}
#: Longest proposed file name (M4's ``NAME_MAX``).
NAME_MAX: Final = 120

_KINDS: Final = frozenset(get_args(ContextKind.__value__))
_FORMATS: Final[tuple[ExportFormat, ...]] = ("csv", "npy")
_SCOPES: Final[tuple[ExportScope, ...]] = ("selection", "rows", "dataset")
#: M4's ``default_name`` sanitising: everything but ``[A-Za-z0-9._-]`` becomes ``_``.
_NAME_BAD: Final = re.compile(r"[^A-Za-z0-9._-]+")
_NAME_FALLBACK: Final = "data"
_ROLE: Final = "tokenRole"
_SECONDARY: Final = "secondary_text"
_ERROR: Final = "error"
_MIN_WIDTH_PX: Final = 440
#: Longest dataset name in the heading (a longer one is cut in its middle; the tooltip has it).
_HEADING_NAME_CHARS: Final = 120
_ELLIPSIS: Final = "…"
_FIELD_MIN_PX: Final = 120
_PALETTE_EVENTS: Final = frozenset(
    {
        QEvent.Type.PaletteChange,
        QEvent.Type.ApplicationPaletteChange,
        QEvent.Type.StyleChange,
    }
)


# ---------------------------------------------------------------------------------- helpers
def _count(name: str, value: object) -> int:
    """``value`` as a non-negative Python int (``TypeError`` for a float or other type)."""
    try:
        out = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}") from None
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return int(out)


def _base(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


def _shorten(text: str, limit: int) -> str:
    """``text`` cut in its middle with an ellipsis to at most ``limit`` characters."""
    if len(text) <= limit:
        return text
    head = (limit - len(_ELLIPSIS)) // 2
    tail = limit - len(_ELLIPSIS) - head
    return text[:head] + _ELLIPSIS + text[len(text) - tail :]


def shape_text(shape: Iterable[int]) -> str:
    """A shape as M3 writes it: ``"3 × 4 × 5 × 6 × 7"`` (thousands grouped)."""
    return " × ".join(f"{int(n):,}" for n in shape)


def default_file_name(dataset: str, fmt: ExportFormat) -> str:
    """``{dataset}.csv`` / ``{dataset}.npy`` (5.3) with M4's ``default_name`` sanitising: the
    last component of a path (a table target's group, 5b rule 64), runs of characters outside
    ``[A-Za-z0-9._-]`` become one ``_``, no leading dot (never a hidden file), at most
    :data:`NAME_MAX` characters; an empty result is ``data``."""
    if fmt not in _FORMATS:
        raise ValueError(f"unknown export format {fmt!r}")
    base = display_path(dataset).rstrip("/").rsplit("/", 1)[-1]  # a table target: its group
    stem = _NAME_BAD.sub("_", base).strip("._-") or _NAME_FALLBACK
    stem = stem[: NAME_MAX - len(fmt) - 1].rstrip("._-") or _NAME_FALLBACK
    return f"{stem}.{fmt}"


def dataset_name(ctx: ExportContext) -> str:
    """The name the dialog shows for ``ctx``'s dataset (heading, proposed file, task label):
    ``ctx.name``, or for a pandas table target (5b) its group's last component, never a NUL."""
    if split_target(ctx.path) is None and "\x00" not in ctx.name:
        return ctx.name
    group = display_path(ctx.path) if split_target(ctx.path) is not None else display_path(ctx.name)
    return posixpath.basename(group.rstrip("/")) or "/"


def _tokens() -> Palette:
    """The theme's tokens: the application style's (``TinyStyle``, which the theme manager
    updates before it sets the palette), else the light theme's."""
    tokens = getattr(QApplication.style(), "tokens", None)
    return tokens if isinstance(tokens, Palette) else LIGHT


# ---------------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class ExportContext:
    """What the Export Data dialog exports from (contract 4.4.4), built by the window from the
    data grid, in O(runs + leaves).

    * ``file_id``, ``file_path``: the open file; ``path`` and ``name``: the dataset.
    * ``shape``: the dataset's shape (``None`` for a null dataspace); ``slice_spec`` the grid's
      orientation and slice; ``kind`` the grid's kind ("vector" for a plain 1-D dataset).
    * ``columns``: one spec per visible leaf of a compound, else exactly one; ``col_runs``
      every visible column as ``(logical start, length)`` runs in visible order; ``ncols`` the
      visible columns (the runs' total); ``hidden`` the hidden ones.
    * ``header_texts``, ``row_label``, ``precisions``: as ``ExportSpec`` (Copy with Headers'
      names, "row" or the row scale's name, the datetime precision of each entry of
      ``columns``).
    * ``selection``: ``GridController.export_selection()`` (``None``: no selection).
    * ``open_paths``: every open HDF5 file (absolute paths).

    Positions are Python ints; a float raises ``TypeError``, an inconsistent context
    ``ValueError``. Thread: any (built and read on the UI thread)."""

    file_id: int
    file_path: str
    path: str
    name: str
    shape: tuple[int, ...] | None
    slice_spec: SliceSpec
    kind: ContextKind
    columns: tuple[ColumnSpec, ...]
    col_runs: tuple[tuple[int, int], ...]
    ncols: int
    hidden: int
    header_texts: tuple[str, ...]
    row_label: str
    precisions: tuple[str | None, ...]
    selection: ExportSelection | None
    open_paths: tuple[str, ...]

    def __post_init__(self) -> None:
        put = object.__setattr__
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}, not {self.kind!r}")
        given: object = self.slice_spec
        if not isinstance(given, SliceSpec):
            raise TypeError(f"slice_spec must be a SliceSpec, not {type(given).__name__}")
        for name in ("file_path", "path", "name", "row_label"):
            put(self, name, str(getattr(self, name)))
        put(self, "file_id", _count("file_id", self.file_id))
        put(self, "ncols", _count("ncols", self.ncols))
        put(self, "hidden", _count("hidden", self.hidden))
        runs = tuple((_count("col_runs", a), _count("col_runs", n)) for a, n in self.col_runs)
        put(self, "col_runs", runs)
        if sum(n for _, n in runs) != self.ncols:
            raise ValueError("col_runs must name exactly ncols columns")
        if self.shape is not None:
            shape = tuple(_count("shape", s) for s in self.shape)
            put(self, "shape", shape)
            if shape != self.slice_spec.shape:
                raise ValueError(f"shape {shape} is not the slice's {self.slice_spec.shape}")
        put(self, "columns", tuple(self.columns))
        put(self, "precisions", tuple(self.precisions))
        put(self, "header_texts", tuple(str(t) for t in self.header_texts))
        put(self, "open_paths", tuple(str(p) for p in self.open_paths))
        if len(self.precisions) != len(self.columns):
            raise ValueError("precisions must hold one entry per column spec")
        if self.kind in ("vector", "matrix") and len(self.columns) != 1:
            raise ValueError(f"a {self.kind} exports with exactly one column spec")
        if self.kind == "matrix" and self.slice_spec.col_dim is None:
            raise ValueError("a matrix needs a column dimension")
        if self.kind == "record" and len(self.columns) != self.ncols:
            raise ValueError("a compound has one column spec per visible leaf")
        selection: object = self.selection
        if selection is not None:
            if not isinstance(selection, ExportSelection):
                raise TypeError(f"selection must be an ExportSelection, not {type(selection)}")
            spans = sum(b - a for a, b in selection.col_spans)
            if spans != sum(n for _, n in selection.col_runs):
                raise ValueError("the selection's col_spans and col_runs disagree")

    @property
    def nrows(self) -> int:
        """Grid rows: 0 for a null dataspace, 1 for a scalar."""
        return 0 if self.shape is None else self.slice_spec.nrows

    @property
    def sliced(self) -> bool:
        """The grid shows a slice: the dataset has dimensions the grid does not show (N-D)."""
        if self.shape is None:
            return False
        ss = self.slice_spec
        shown = 0 if ss.row_dim < 0 else (1 if ss.col_dim is None else 2)
        return len(self.shape) > shown


class ExportRequest(NamedTuple):
    """What ``ExportDialog.exportRequested`` carries: the spec and the task's label (the
    ``(ExportSpec, label)`` pair of 4.4.4; a tuple)."""

    spec: ExportSpec
    label: str


# ---------------------------------------------------------------------------------- the dialog
class ExportDialog(QDialog):
    """The Export Data dialog (module docstring). Thread: UI."""

    exportRequested = Signal(object)  # noqa: N815  ExportRequest (ExportSpec, label)
    restartWorkerRequested = Signal()  # noqa: N815

    def __init__(
        self,
        context: ExportContext,
        settings: Settings,
        *,
        worker_available: bool,
        next_id: Callable[[], int],
        is_target: Callable[[str], bool],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._built = False
        self.setObjectName("exportDialog")
        self.setWindowTitle(DIALOG_TITLE)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMinimumWidth(_MIN_WIDTH_PX)
        self._context = context
        self._settings = settings
        self._worker = bool(worker_available)
        self._next_id = next_id
        self._is_target = is_target
        system = QLocale.system()
        self._group = system.groupSeparator() or ","
        self._decimal = system.decimalPoint() or "."
        self._range: tuple[int, int] | None = None
        self._rows_problem: str | None = None
        self._refusal: str | None = None
        self._emitting = False
        self._refused_now = False
        self._requested = False  #: an export was requested: the dialog is closing
        self._save: QFileDialog | None = None
        self._has_selection = context.selection is not None and context.selection.cells > 1
        self._has_rows = context.kind != "scalar" and context.nrows > 0
        self._build()
        self._initial_state()
        self._built = True
        self._parse_rows()
        self._repaint_roles()
        self._refresh()

    # ------------------------------------------------------------------ construction
    def _build(self) -> None:
        ctx = self._context
        shown = display_text(dataset_name(ctx))
        self.heading = QLabel(
            HEADING_TEXT.format(dataset=_shorten(shown, _HEADING_NAME_CHARS)), self
        )
        self.heading.setObjectName("exportHeading")
        if len(shown) > _HEADING_NAME_CHARS:
            self.heading.setToolTip(shown)
        self.heading.setTextFormat(Qt.TextFormat.PlainText)
        self.heading.setWordWrap(True)
        font = self.heading.font()
        font.setBold(True)
        self.heading.setFont(font)

        # Format
        self.format_box = QGroupBox(FORMAT_TITLE, self)
        self.format_box.setObjectName("exportFormat")
        self.format_box.setAccessibleName(ACCESSIBLE_NAMES["format"])
        self._format_group = QButtonGroup(self)
        self.format_buttons: dict[ExportFormat, QRadioButton] = {}
        row = QHBoxLayout(self.format_box)
        row.setSpacing(Space.S2)
        for fmt in _FORMATS:
            button = QRadioButton(FORMAT_TEXTS[fmt], self.format_box)
            button.setObjectName(f"exportFormat:{fmt}")
            self._format_group.addButton(button)
            self.format_buttons[fmt] = button
            row.addWidget(button)
        row.addStretch(1)

        # Rows
        self.rows_box = QGroupBox(ROWS_TITLE, self)
        self.rows_box.setObjectName("exportRows")
        self.rows_box.setAccessibleName(ACCESSIBLE_NAMES["rows"])
        self._scope_group = QButtonGroup(self)
        grid = QGridLayout(self.rows_box)
        grid.setHorizontalSpacing(Space.S1)
        grid.setVerticalSpacing(Space.HALF)
        cells = ctx.selection.cells if ctx.selection is not None else 0
        selection = QRadioButton(SELECTION_TEXT.format(cells=cells), self.rows_box)
        rows = QRadioButton(ROWS_TEXT, self.rows_box)
        whole = QRadioButton(self._whole_text(), self.rows_box)
        self.scope_buttons: dict[ExportScope, QRadioButton] = {
            "selection": selection,
            "rows": rows,
            "dataset": whole,
        }
        for scope, button in self.scope_buttons.items():
            button.setObjectName(f"exportScope:{scope}")
            self._scope_group.addButton(button)
        self.from_label = QLabel(FROM_TEXT, self.rows_box)
        self.to_label = QLabel(TO_TEXT, self.rows_box)
        self.from_field = self._row_field("exportFrom", ACCESSIBLE_NAMES["from"])
        self.to_field = self._row_field("exportTo", ACCESSIBLE_NAMES["to"])
        self.from_label.setBuddy(self.from_field)
        self.to_label.setBuddy(self.to_field)
        self.from_preview = self._note("exportFromPreview", self.rows_box)
        self.to_preview = self._note("exportToPreview", self.rows_box)
        grid.addWidget(selection, 0, 0, 1, 5)
        grid.addWidget(rows, 1, 0)
        grid.addWidget(self.from_label, 1, 1)
        grid.addWidget(self.from_field, 1, 2)
        grid.addWidget(self.to_label, 1, 3)
        grid.addWidget(self.to_field, 1, 4)
        grid.addWidget(self.from_preview, 2, 1, 1, 2)
        grid.addWidget(self.to_preview, 2, 3, 1, 2)
        grid.addWidget(whole, 3, 0, 1, 5)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(4, 1)
        self._row_widgets: tuple[QWidget, ...] = (
            rows,
            self.from_label,
            self.from_field,
            self.to_label,
            self.to_field,
            self.from_preview,
            self.to_preview,
        )

        # Options
        self.row_numbers_box = QCheckBox(ROW_NUMBERS_TEXT, self)
        self.row_numbers_box.setObjectName("exportRowNumbers")
        self.row_numbers_box.setAccessibleName(ACCESSIBLE_NAMES["row_numbers"])
        self.column_names_box = QCheckBox(COLUMN_NAMES_TEXT, self)
        self.column_names_box.setObjectName("exportColumnNames")
        self.column_names_box.setAccessibleName(ACCESSIBLE_NAMES["column_names"])
        shown_shape = shape_text(ctx.shape) if ctx.shape is not None else ""
        self.all_dims_box = QCheckBox(ALL_DIMS_TEXT.format(shape=shown_shape), self)
        self.all_dims_box.setObjectName("exportAllDims")
        self.all_dims_box.setAccessibleName(ACCESSIBLE_NAMES["all_dims"])
        options = QHBoxLayout()
        options.setSpacing(Space.S2)
        options.addWidget(self.row_numbers_box)
        options.addWidget(self.column_names_box)
        options.addStretch(1)

        # Notes
        self.hidden_note = self._note("exportHiddenNote", self)
        self.npy_note = self._note("exportNpyNote", self)
        self.worker_note = QWidget(self)
        self.worker_note.setObjectName("exportWorkerNote")
        self.worker_label = self._note("exportWorkerText", self.worker_note)
        self.worker_label.setText(WORKER_DOWN_TEXT)
        self.restart_button = QPushButton(RESTART_TEXT, self.worker_note)
        self.restart_button.setObjectName("exportRestartWorker")
        self.restart_button.setAutoDefault(False)
        worker_row = QHBoxLayout(self.worker_note)
        worker_row.setContentsMargins(0, 0, 0, 0)
        worker_row.setSpacing(Space.S1)
        worker_row.addWidget(self.worker_label, 1)
        worker_row.addWidget(self.restart_button)

        # Buttons, and the refusals of a chosen file under them
        self.buttons = QDialogButtonBox(self)
        self.buttons.setObjectName("exportButtons")
        self.cancel_button = self.buttons.addButton(
            CANCEL_TEXT, QDialogButtonBox.ButtonRole.RejectRole
        )
        self.cancel_button.setObjectName("exportCancel")
        self.export_button = self.buttons.addButton(
            EXPORT_TEXT, QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.export_button.setObjectName("exportExport")
        self.export_button.setDefault(True)
        self.refusal_label = self._note("exportRefusal", self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S2)
        layout.setSpacing(Space.S1)
        layout.addWidget(self.heading)
        layout.addWidget(self.format_box)
        layout.addWidget(self.rows_box)
        layout.addLayout(options)
        layout.addWidget(self.all_dims_box)
        layout.addWidget(self.hidden_note)
        layout.addWidget(self.npy_note)
        layout.addWidget(self.worker_note)
        layout.addSpacing(Space.HALF)
        layout.addWidget(self.buttons)
        layout.addWidget(self.refusal_label)

        # Tab follows the reading order (the row fields right after Rows, before Whole).
        chain: list[QWidget] = [
            *self.format_buttons.values(),
            selection,
            rows,
            self.from_field,
            self.to_field,
            whole,
            self.row_numbers_box,
            self.column_names_box,
            self.all_dims_box,
            self.restart_button,
            *self.buttons.buttons(),
        ]
        for first, second in itertools.pairwise(chain):
            QWidget.setTabOrder(first, second)

        self._format_group.buttonToggled.connect(self._on_toggled)
        self._scope_group.buttonToggled.connect(self._on_toggled)
        self.all_dims_box.toggled.connect(self._on_option)
        self.from_field.textChanged.connect(self._on_row_text)
        self.to_field.textChanged.connect(self._on_row_text)
        self.from_field.textEdited.connect(self._on_row_edited)
        self.to_field.textEdited.connect(self._on_row_edited)
        self.export_button.clicked.connect(self._on_export_clicked)
        self.cancel_button.clicked.connect(self._on_cancel_clicked)
        self.restart_button.clicked.connect(self._on_restart_clicked)

    def _row_field(self, name: str, accessible: str) -> QLineEdit:
        field = QLineEdit(self.rows_box)
        field.setObjectName(name)
        field.setAccessibleName(accessible)
        field.setToolTip(GOTO_PLACEHOLDER)
        field.setFont(ui_numeric_font())
        field.setMinimumWidth(_FIELD_MIN_PX)
        field.setFixedHeight(Space.CONTROL)
        return field

    def _note(self, name: str, parent: QWidget) -> QLabel:
        label = QLabel(parent)
        label.setObjectName(name)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setProperty(_ROLE, _SECONDARY)
        return label

    def _whole_text(self) -> str:
        ctx = self._context
        rows, cols = ctx.nrows, ctx.ncols
        if ctx.shape is None:  # a null dataspace: no values at all
            if ctx.kind == "record":
                return WHOLE_TABLE_TEXT.format(rows=0, cols=cols)
            return WHOLE_VALUES_TEXT.format(rows=0)
        if ctx.kind == "scalar":
            return SCALAR_TEXT
        if ctx.sliced:
            return WHOLE_SLICE_TEXT.format(rows=rows, cols=cols)
        if ctx.kind == "vector":
            return WHOLE_VALUES_TEXT.format(rows=rows)
        return WHOLE_TABLE_TEXT.format(rows=rows, cols=cols)

    def _initial_state(self) -> None:
        ctx = self._context
        settings = self._settings
        self.format_buttons[settings.export_format()].setChecked(True)
        self.row_numbers_box.setChecked(settings.export_row_numbers())
        self.column_names_box.setChecked(settings.export_header())
        self.all_dims_box.setVisible(ctx.sliced)
        self.scope_buttons["selection"].setVisible(self._has_selection)
        if ctx.kind == "scalar":
            for widget in self._row_widgets:
                widget.setVisible(False)
        elif not self._has_rows:
            for widget in self._row_widgets:
                widget.setEnabled(False)
        if self._has_rows:
            first, last = 0, ctx.nrows - 1
            selection = ctx.selection
            if self._has_selection and selection is not None and selection.row_spans:
                first = selection.row_spans[0][0]
                last = max(first, selection.row_spans[-1][1] - 1)
            self.from_field.setText(str(first))
            self.to_field.setText(str(last))
        default: ExportScope = "selection" if self._has_selection else "dataset"
        self.scope_buttons[default].setChecked(True)

    # ------------------------------------------------------------------ API
    @property
    def context(self) -> ExportContext:
        return self._context

    def scopes(self) -> tuple[ExportScope, ...]:
        """The scopes this dataset offers, in the dialog's order."""
        offered = {"selection": self._has_selection, "rows": self._has_rows, "dataset": True}
        return tuple(s for s in _SCOPES if offered[s])

    def scope(self) -> ExportScope:
        """The chosen scope (the radio checked)."""
        for scope, button in self.scope_buttons.items():
            if button.isChecked():
                return scope
        return "dataset"

    def set_scope(self, scope: ExportScope) -> None:
        """Choose ``scope`` ("selection", "rows" or "dataset"); ``ValueError`` for one this
        dataset does not offer (:meth:`scopes`)."""
        if scope not in self.scopes():
            raise ValueError(f"scope {scope!r} is not offered here (offered: {self.scopes()})")
        self.scope_buttons[scope].setChecked(True)

    def fmt(self) -> ExportFormat:
        """The chosen format."""
        return "npy" if self.format_buttons["npy"].isChecked() else "csv"

    def all_dims(self) -> bool:
        """NPY of every dimension: an N-D dataset, NPY chosen and "All dimensions" checked."""
        return self._context.sliced and self.fmt() == "npy" and self.all_dims_box.isChecked()

    def row_range(self) -> tuple[int, int] | None:
        """The first and last row (inclusive) the row fields name, or None while they name
        none."""
        return self._range

    def set_worker_available(self, on: bool) -> None:
        """The worker is running (``True``) or stopped: the note, its Restart button and
        Export…'s state follow."""
        self._worker = bool(on)
        self._refresh()

    def set_locale(self, group: str, decimal: str) -> None:
        """The digit-group and decimal separators typed row numbers use (``QLocale.system()``'s
        by default; offscreen that is the C locale, so tests pass the locale they mean)."""
        self._group, self._decimal = group, decimal
        self._parse_rows()
        self._refresh()

    def problem(self) -> str | None:
        """Why Export… is disabled now (a note or a row error), or None."""
        if not self._worker:
            return WORKER_DOWN_TEXT
        scope = self._effective_scope()
        if scope == "rows" and self._range is None:
            return self._rows_problem or ORDER_TEXT
        if self.fmt() == "npy":
            return self._npy_problem(scope)
        return None

    def refusal_text(self) -> str | None:
        """The refusal of the chosen file shown under the buttons, or None."""
        return self._refusal

    def refuse(self, text: str) -> None:
        """Show ``text`` under the buttons and keep the dialog open: called by an
        ``exportRequested`` slot that could not start the export (``ExportPort.start`` raised
        ``ValueError``) before it returns."""
        self._refused_now = self._emitting
        self._set_refusal(str(text))

    def save_dialog(self) -> QFileDialog | None:
        """The save dialog Export… opened last, while it exists."""
        dialog = self._save
        if dialog is None or not shiboken6.isValid(dialog):
            return None
        return dialog

    def open_save_dialog(self) -> QFileDialog | None:
        """What Export… does: open the save dialog (see the module docstring), or nothing while
        Export… is disabled or the export was requested. A save dialog already showing is
        raised instead."""
        self._set_refusal(None)
        if self._requested or self.problem() is not None:
            return None
        current = self.save_dialog()
        if current is not None and current.isVisible():
            current.raise_()
            current.activateWindow()
            return current
        fmt = self.fmt()
        folder = self._settings.data_export_dir() or QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        dialog = QFileDialog(self, SAVE_TITLES[fmt])
        dialog.setObjectName("exportSaveDialog")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setFileMode(QFileDialog.FileMode.AnyFile)
        dialog.setNameFilter(SAVE_FILTERS[fmt])
        dialog.setDefaultSuffix(fmt)
        if folder:
            dialog.setDirectory(folder)
        dialog.selectFile(default_file_name(dataset_name(self._context), fmt))
        dialog.fileSelected.connect(self._on_file_selected)
        self._save = dialog
        dialog.open()
        return dialog

    def export_to(self, out_path: str) -> bool:
        """The save dialog's choice: refuse an open HDF5 file or a busy target under the
        buttons (the dialog stays open), else build the spec, remember the settings, emit
        ``exportRequested`` and close; True when the export was requested and not refused.
        Once an export was requested, a later choice (a second ``fileSelected``) does
        nothing."""
        if self._requested:
            return False
        self._set_refusal(None)
        if self.problem() is not None:
            return False  # Export… is disabled and the notes say why
        ctx = self._context
        out = os.path.abspath(out_path)  # the chosen spelling; compared as normcase strings
        target = target_key(out)
        if any(target == target_key(p) for p in (ctx.file_path, *ctx.open_paths) if p):
            self._set_refusal(SAME_FILE_TEXT.format(file=_base(out)))
            return False
        if self._is_target(out):
            self._set_refusal(busy_text(out))
            return False
        spec = self._spec(out)
        request = ExportRequest(spec, task_label(display_text(dataset_name(ctx)), spec.fmt))
        self._refused_now = False
        self._emitting = True
        try:
            self.exportRequested.emit(request)
        finally:
            self._emitting = False
        if self._refused_now:
            self._refused_now = False
            return False
        self._requested = True
        self._remember(spec)
        self.accept()
        return True

    # ------------------------------------------------------------------ the spec
    def _effective_scope(self) -> ExportScope:
        return "dataset" if self.all_dims() else self.scope()

    def _columns(self, scope: ExportScope) -> tuple[ColumnSpec, ...]:
        selection = self._context.selection
        if scope == "selection" and selection is not None:
            return selection.columns
        return self._context.columns

    def _npy_problem(self, scope: ExportScope) -> str | None:
        selection = self._context.selection
        if scope == "selection" and selection is not None and not selection.rectangular:
            return RECTANGLE_TEXT
        return npy_refusal(self._columns(scope))

    def _spec(self, out_path: str) -> ExportSpec:
        """The spec of the current choices for ``out_path`` (absolute); O(runs + leaves)."""
        ctx = self._context
        fmt = self.fmt()
        all_dims = self.all_dims()
        scope = self._effective_scope()
        selection = ctx.selection
        if scope == "selection" and selection is not None:
            row_spans = selection.row_spans
            col_spans = selection.col_spans
            col_runs = selection.col_runs
            ranges = selection.ranges
            columns = selection.columns
            texts = selection.header_texts
            precisions = selection.precisions
        else:
            if scope == "rows" and self._range is not None:
                first, last = self._range
                row_spans = ((first, last + 1),)
            else:
                row_spans = ((0, ctx.nrows),) if ctx.nrows > 0 else ()
            col_spans = ((0, ctx.ncols),) if ctx.ncols > 0 else ()
            col_runs = ctx.col_runs
            ranges = ()
            columns = ctx.columns
            texts = ctx.header_texts
            precisions = ctx.precisions
        export_id = self._next_id()
        csv = fmt == "csv"
        return ExportSpec(
            export_id=export_id,
            path=ctx.path,
            out_path=out_path,
            part_path=part_path(out_path, export_id, os.getpid()),
            open_paths=ctx.open_paths,
            fmt=fmt,
            scope=scope,
            slice_spec=ctx.slice_spec,
            row_spans=row_spans,
            col_spans=col_spans,
            col_runs=col_runs,
            ranges=ranges,
            columns=columns,
            header_texts=texts,
            row_label=ctx.row_label if csv and self.row_numbers_box.isChecked() else None,
            header=csv and self.column_names_box.isChecked(),
            precisions=precisions,
            all_dims=all_dims,
        )

    def _remember(self, spec: ExportSpec) -> None:
        """Keep the format, the CSV options and the folder for the next export (4.6)."""
        settings = self._settings
        settings.set_export_format(spec.fmt)
        settings.set_export_row_numbers(self.row_numbers_box.isChecked())
        settings.set_export_header(self.column_names_box.isChecked())
        folder = os.path.dirname(spec.out_path)
        if folder and os.path.isabs(folder):
            settings.set_data_export_dir(folder)

    # ------------------------------------------------------------------ rows
    def _parse_rows(self) -> None:
        """Parse both row fields (4.4 µs each [M3:UX10]) and show what they name."""
        self._range = None
        self._rows_problem = None
        if not self._has_rows:
            return
        first = self._parse_field(self.from_field, self.from_preview)
        last = self._parse_field(self.to_field, self.to_preview)
        if first is None or last is None:
            return
        if last < first:
            self._rows_problem = ORDER_TEXT
            self._show(self.to_preview, ORDER_TEXT, _ERROR)
            self.to_field.setAccessibleDescription(ORDER_TEXT)
            return
        self._range = (first, last)

    def _parse_field(self, field: QLineEdit, line: QLabel) -> int | None:
        text = field.text()
        try:
            row, note = parse_index(
                text,
                self._context.nrows,
                what="row",
                locale_group=self._group,
                locale_decimal=self._decimal,
            )
        except GotoError as exc:
            message = str(exc)
            if self._rows_problem is None:
                self._rows_problem = message
            # An empty field only asks for a row: not an error (M3's go bar).
            self._show(line, message, _ERROR if text.strip() else _SECONDARY)
            field.setAccessibleDescription(message)
            return None
        shown = preview(GotoTarget(row, None, note))
        self._show(line, shown, _SECONDARY)
        field.setAccessibleDescription(shown)
        return row

    # ------------------------------------------------------------------ display
    def _show(self, label: QLabel, text: str, role: str) -> None:
        label.setText(text)
        if label.property(_ROLE) != role:
            label.setProperty(_ROLE, role)
            self._paint(label, role)

    def _paint(self, label: QLabel, role: str) -> None:
        palette = QPalette(label.palette())
        color = QColor(getattr(_tokens(), role))
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            palette.setColor(group, QPalette.ColorRole.WindowText, color)
        label.setPalette(palette)

    def _repaint_roles(self) -> None:
        for label in self.findChildren(QLabel):
            role = label.property(_ROLE)
            if isinstance(role, str):
                self._paint(label, role)

    def _set_refusal(self, text: str | None) -> None:
        self._refusal = text
        self._show(self.refusal_label, text or "", _ERROR)
        self.refusal_label.setVisible(text is not None)

    def _refresh(self) -> None:
        """Options, notes and Export… after any change (O(runs + leaves))."""
        if not self._built:
            return
        ctx = self._context
        csv = self.fmt() == "csv"
        all_dims = self.all_dims()
        scope = self._effective_scope()
        self.row_numbers_box.setEnabled(csv)
        self.column_names_box.setEnabled(csv)
        self.all_dims_box.setEnabled(not csv)
        self.rows_box.setEnabled(not all_dims)
        hidden = ctx.hidden > 0 and not all_dims
        self.hidden_note.setText(HIDDEN_TEXT.format(k=ctx.hidden) if hidden else "")
        self.hidden_note.setVisible(hidden)
        npy = None if csv else self._npy_problem(scope)
        self._show(self.npy_note, npy or "", _ERROR)
        self.npy_note.setVisible(npy is not None)
        self.worker_note.setVisible(not self._worker)
        self.restart_button.setEnabled(not self._worker)
        self.export_button.setEnabled(self.problem() is None)

    # ------------------------------------------------------------------ slots
    @guarded
    def _on_toggled(self, _button: QRadioButton, checked: bool) -> None:
        if checked:
            self._set_refusal(None)
            self._refresh()

    @guarded
    def _on_option(self, _checked: bool) -> None:
        self._refresh()

    @guarded
    def _on_row_text(self, _text: str) -> None:
        if not self._built:
            return
        self._parse_rows()
        self._refresh()

    @guarded
    def _on_row_edited(self, _text: str) -> None:
        if self._has_rows and not self.scope_buttons["rows"].isChecked():
            self.scope_buttons["rows"].setChecked(True)

    @guarded
    def _on_export_clicked(self, _checked: bool = False) -> None:
        self.open_save_dialog()

    @guarded
    def _on_cancel_clicked(self, _checked: bool = False) -> None:
        self.reject()

    @guarded
    def _on_restart_clicked(self, _checked: bool = False) -> None:
        self.restartWorkerRequested.emit()

    @guarded
    def _on_file_selected(self, path: str) -> None:
        self.export_to(path)

    # ------------------------------------------------------------------ Qt overrides
    @guarded
    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if self._built and event.type() in _PALETTE_EVENTS:
            self._repaint_roles()

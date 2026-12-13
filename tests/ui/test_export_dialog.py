"""``ExportDialog`` and ``ExportContext`` (Milestone 5a contract 4.4.4, 5.3, 5.4; section 8.2's
``test_export_dialog.py`` row), with ``FakeExport`` as the export port.

Covered: the 5.3 strings and the 5.4 accessible names; the scopes each context offers (no
selection, a one-cell selection, 1-D, N-D, scalar, scalar compound, compound, null, zero-size,
no columns); the row range in the Go to Row grammar (``1e9``, ``50%``, ``-1``, ``end-5``,
clamping notes, the parser's errors, an empty field, the order error) and typing choosing Rows;
NPY's refusals (variable-length strings, references, a selection that is not rectangular);
the hidden-columns note; the same-file refusal (open files compared as ``normcase(abspath)``
strings) and the busy-target refusal (``is_target``, and a start that loses the race,
``refuse``); the worker down (note, Restart, a late file choice refused); a 10^6-column
context in 3 runs opening and emitting its spec in under 5 ms with no per-column tuple
(timed, and its allocations measured); the save dialog (``open()`` patched: titles, filters,
suffixes, folders, default names, the overwrite prompt) and the emitted ``ExportSpec`` for each
scope, ``all_dims`` included; the settings remembered; the real save dialog end to end with
the export written by ``FakeExport`` and compared with h5py; keyboard (Return, Escape) and
lifetime (deleted when closed); the theme switch recolouring the error texts; the context's
validation and the default file names.
"""

from __future__ import annotations

import csv
import gc
import itertools
import os
import statistics
import time
import tracemalloc
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QDir, QObject, QStandardPaths, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.export import FakeExport
from tests.fakes.plot_steps import column_specs_of
from tests.guard import allow_direct_reads
from tests.services.plain import assert_plain
from tests.timing import ui_limit
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import export_jobs as ej
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.export_service import busy_text
from tinyh5.services.export_types import DataExportDone, ExportSpec, part_path
from tinyh5.services.gridgeom import CellRange, ColumnLayout, Selection64, SliceSpec
from tinyh5.services.settings import Settings
from tinyh5.ui.export.dialog import (
    ACCESSIBLE_NAMES,
    ALL_DIMS_TEXT,
    COLUMN_NAMES_TEXT,
    DIALOG_TITLE,
    FORMAT_TEXTS,
    HIDDEN_TEXT,
    NAME_MAX,
    ORDER_TEXT,
    RECTANGLE_TEXT,
    RESTART_TEXT,
    ROW_NUMBERS_TEXT,
    SAME_FILE_TEXT,
    SAVE_FILTERS,
    SAVE_TITLES,
    WORKER_DOWN_TEXT,
    ExportContext,
    ExportDialog,
    ExportRequest,
    default_file_name,
)
from tinyh5.ui.grid.controller import ExportSelection

pytestmark = pytest.mark.gui

WAIT_MS = 10_000
FILE = 1


# =============================================================================================
# contexts (from the real metadata of the ci fixtures)
# =============================================================================================
@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


def _metadata(file: Path, dataset: str) -> tuple[Any, tuple[ColumnSpec, ...]]:
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(str(file), budget) as handle:
            info = slicer.info(handle, dataset)
            columns = column_specs_of(handle, slicer, dataset)
    finally:
        slicer.close()
    assert budget.used() == 0
    return info, columns


def make_context(
    file: Path,
    dataset: str,
    *,
    runs: tuple[tuple[int, int], ...] | None = None,
    hidden: int = 0,
    selection: ExportSelection | None = None,
    open_paths: tuple[str, ...] | None = None,
    slice_spec: SliceSpec | None = None,
    row_label: str = "row",
) -> ExportContext:
    """The context the window builds from a dataset's grid (default slice, every column in
    file order unless ``runs`` says otherwise), from metadata only."""
    info, columns = _metadata(file, dataset)
    record = len(columns) > 1 or bool(columns and columns[0].member)
    ss = (
        slice_spec
        if slice_spec is not None
        else SliceSpec.default(info.shape or (), compound=record)
    )
    if ss.row_dim < 0:
        kind = "scalar"
    elif record:
        kind = "record"
    elif ss.col_dim is None:
        kind = "vector"
    else:
        kind = "matrix"
    if record:
        total = len(columns)
    elif ss.col_dim is not None:
        total = ss.shape[ss.col_dim]
    else:
        total = 1
    if runs is None:
        runs = ((0, total),) if total else ()
    chosen: tuple[ColumnSpec, ...]
    if record:
        chosen = tuple(columns[a + k] for a, n in runs for k in range(n))
        texts: tuple[str, ...] = tuple(c.name for c in chosen)
    elif kind == "matrix":
        chosen, texts = (columns[0],), ()
    else:
        chosen, texts = (columns[0],), (info.name,)
    return ExportContext(
        file_id=FILE,
        file_path=str(file),
        path=info.path,
        name=info.name,
        shape=info.shape,
        slice_spec=ss,
        kind=kind,  # type: ignore[arg-type]
        columns=chosen,
        col_runs=runs,
        ncols=sum(n for _, n in runs),
        hidden=hidden,
        header_texts=texts,
        row_label=row_label,
        precisions=tuple(None for _ in chosen),
        selection=selection,
        open_paths=open_paths if open_paths is not None else (str(file),),
    )


def matrix_selection(
    layout: ColumnLayout, nrows: int, ranges: list[CellRange], column: ColumnSpec
) -> ExportSelection:
    """``GridController.export_selection``'s record of ``ranges`` (Copy's merged spans) for a
    matrix with ``layout``'s visible columns."""
    box = Selection64(nrows, layout.visual_count)
    box.ranges = list(ranges)
    row_spans, col_spans = box.spans()
    runs: list[tuple[int, int]] = []
    for a, b in col_spans:
        runs.extend(layout.logical_runs(a, b))
    cells = box.copy_cells()
    return ExportSelection(
        row_spans=tuple(row_spans),
        ranges=tuple(ranges),
        col_spans=tuple(col_spans),
        col_runs=tuple(runs),
        columns=(column,),
        header_texts=(),
        precisions=(None,),
        cells=cells,
        rectangular=len(ranges) == 1 or box.count() == cells,
    )


def _moved_layout() -> ColumnLayout:
    layout = ColumnLayout(100, 80)
    layout.move(2, 7)
    layout.hide(5)
    return layout


# =============================================================================================
# the dialog harness (as the window wires it, with FakeExport as the port)
# =============================================================================================
class Browse(QObject):
    """What ``FakeExport`` needs of the browse port: file paths and the file events."""

    fileClosed = Signal(object)  # noqa: N815
    fileRefreshed = Signal(object)  # noqa: N815
    fileStateChanged = Signal(object)  # noqa: N815

    def __init__(self, paths: dict[int, Path]) -> None:
        super().__init__()
        self.paths = paths

    def file_path(self, file_id: int) -> str | None:
        path = self.paths.get(file_id)
        return None if path is None else str(path)


@dataclass
class Harness:
    dialog: ExportDialog
    port: FakeExport
    settings: Settings
    requests: list[ExportRequest] = field(default_factory=list)
    restarts: list[int] = field(default_factory=list)
    ids: list[int] = field(default_factory=list)

    @property
    def specs(self) -> list[ExportSpec]:
        return [r.spec for r in self.requests]


@pytest.fixture
def make_dialog(qtbot: QtBot, settings: Settings) -> Iterator[Callable[..., Harness]]:
    made: list[Harness] = []
    ports: list[QObject] = []
    counter = itertools.count(1)

    def make(
        context: ExportContext,
        *,
        worker: bool = True,
        port: FakeExport | None = None,
        start: bool = True,
        is_target: Callable[[str], bool] | None = None,
        own_settings: Settings | None = None,
        show: bool = True,
    ) -> Harness:
        if port is None:
            port = FakeExport(delay_ms=None)
            ports.append(port)
        used = own_settings if own_settings is not None else settings
        ids: list[int] = []

        def next_id() -> int:
            ids.append(next(counter))
            return ids[-1]

        dialog = ExportDialog(
            context,
            used,
            worker_available=worker,
            next_id=next_id,
            is_target=is_target if is_target is not None else port.is_target,
        )
        harness = Harness(dialog, port, used, ids=ids)

        def on_request(request: ExportRequest) -> None:
            assert isinstance(request, ExportRequest)
            assert_plain(request.spec, max_items=None)
            harness.requests.append(request)
            if start:
                try:
                    port.start(context.file_id, request.spec, label=request.label)
                except ValueError as exc:
                    dialog.refuse(str(exc))

        dialog.exportRequested.connect(on_request)
        dialog.restartWorkerRequested.connect(lambda: harness.restarts.append(1))
        if show:
            dialog.open()
        made.append(harness)
        return harness

    yield make
    for harness in made:
        if shiboken6.isValid(harness.dialog):
            harness.dialog.close()
    qtbot.waitUntil(lambda: not any(shiboken6.isValid(h.dialog) for h in made), timeout=WAIT_MS)
    for port in ports:
        port.deleteLater()


@pytest.fixture
def no_save_window(monkeypatch: pytest.MonkeyPatch) -> list[QFileDialog]:
    """``QFileDialog.open`` patched: the save dialogs are built but never shown."""
    opened: list[QFileDialog] = []
    monkeypatch.setattr(QFileDialog, "open", lambda self: opened.append(self))  # noqa: PLW0108
    return opened


def _visible(widget: Any) -> bool:
    return not widget.isHidden()


def _focus() -> QWidget:
    widget = QApplication.focusWidget()
    assert widget is not None
    return widget


def _color(label: QLabel) -> str:
    return label.palette().color(QPalette.ColorRole.WindowText).name()


# =============================================================================================
# strings and accessible names (5.3, 5.4)
# =============================================================================================
def test_texts_and_accessible_names_of_a_matrix(
    make_dialog: Callable[..., Harness], zoo: Path
) -> None:
    h = make_dialog(make_context(zoo, "/layouts/contiguous"))
    d = h.dialog
    assert (d.objectName(), d.windowTitle()) == ("exportDialog", DIALOG_TITLE)
    assert DIALOG_TITLE == "Export Data"
    assert d.heading.text() == "Export 'contiguous'"
    assert d.format_box.title() == "Format"
    assert d.format_box.accessibleName() == "Export format"
    assert [b.text() for b in d.format_buttons.values()] == [
        "CSV (comma-separated text)",
        "NumPy array (.npy)",
    ]
    assert d.rows_box.title() == "Rows"
    assert d.rows_box.accessibleName() == "Rows to export"
    assert d.scope_buttons["rows"].text() == "Rows"
    assert d.scope_buttons["dataset"].text() == "Whole dataset (100 rows × 100 columns)"
    assert not _visible(d.scope_buttons["selection"])  # no selection: absent
    assert (d.from_label.text(), d.to_label.text()) == ("from", "to")
    assert (d.from_field.accessibleName(), d.to_field.accessibleName()) == ("From row", "To row")
    assert (d.from_field.text(), d.to_field.text()) == ("0", "99")
    assert (d.from_preview.text(), d.to_preview.text()) == ("Row 0", "Row 99")
    assert d.to_field.accessibleDescription() == "Row 99"
    assert (d.row_numbers_box.text(), d.column_names_box.text()) == (
        "Row numbers",
        "Column names",
    )
    assert d.row_numbers_box.accessibleName() == ROW_NUMBERS_TEXT
    assert d.column_names_box.accessibleName() == COLUMN_NAMES_TEXT
    assert d.all_dims_box.accessibleName() == "All dimensions"
    assert not _visible(d.all_dims_box)  # 2-D: no "All dimensions"
    assert (d.cancel_button.text(), d.export_button.text()) == ("Cancel", "Export…")
    assert d.export_button.isDefault()
    assert set(ACCESSIBLE_NAMES.values()) == {
        "Export format",
        "Rows to export",
        "From row",
        "To row",
        "Row numbers",
        "Column names",
        "All dimensions",
    }
    for note in (d.hidden_note, d.npy_note, d.worker_note, d.refusal_label):
        assert not _visible(note)
    # Defaults: CSV with row numbers and column names, the whole dataset, Export… enabled.
    assert (d.fmt(), d.scope(), d.scopes()) == ("csv", "dataset", ("rows", "dataset"))
    assert d.row_numbers_box.isChecked()
    assert d.column_names_box.isChecked()
    assert d.export_button.isEnabled()
    assert d.problem() is None
    assert d.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)


@pytest.mark.parametrize(
    ("dataset", "whole", "scopes", "all_dims"),
    [
        ("/dtypes/float64", "Whole dataset (10 values)", ("rows", "dataset"), None),
        (
            "/dtypes/compound_simple",
            "Whole dataset (6 rows × {n} columns)",
            ("rows", "dataset"),
            None,
        ),
        (
            "/shapes/five_d",
            "Whole slice (6 rows × 7 columns)",
            ("rows", "dataset"),
            "3 × 4 × 5 × 6 × 7",
        ),
        (
            "/netcdf/temperature",
            "Whole slice (10 rows × 20 columns)",
            ("rows", "dataset"),
            "24 × 10 × 20",
        ),
        (
            "/shapes/compound_2d",
            "Whole slice (1,000 rows × 3 columns)",
            ("rows", "dataset"),
            "1,000 × 4",
        ),
        ("/shapes/scalar_f8", "The value", ("dataset",), None),
        ("/shapes/scalar_compound", "The value", ("dataset",), None),
        ("/shapes/null_f4", "Whole dataset (0 values)", ("dataset",), None),
        ("/shapes/zero_1d", "Whole dataset (0 values)", ("dataset",), None),
        ("/shapes/zero_cols", "Whole dataset (5 rows × 0 columns)", ("rows", "dataset"), None),
    ],
)
def test_scopes_follow_the_context(  # noqa: PLR0917  (fixtures and parameters)
    make_dialog: Callable[..., Harness],
    zoo: Path,
    dataset: str,
    whole: str,
    scopes: tuple[str, ...],
    all_dims: str | None,
) -> None:
    context = make_context(zoo, dataset)
    d = make_dialog(context).dialog
    assert d.scope_buttons["dataset"].text() == whole.format(n=context.ncols)
    assert d.scopes() == scopes
    assert d.scope() == "dataset"
    assert not _visible(d.scope_buttons["selection"])
    if context.kind == "scalar":  # a scalar (or a null dataspace shown as one): no row range
        for widget in (d.scope_buttons["rows"], d.from_field, d.to_field, d.from_label):
            assert not _visible(widget)
    elif "rows" not in scopes:  # no rows: the range is shown but cannot be chosen
        assert _visible(d.scope_buttons["rows"])
        assert not d.scope_buttons["rows"].isEnabled()
        assert not d.from_field.isEnabled()
        assert (d.from_preview.text(), d.to_preview.text()) == ("", "")
        with pytest.raises(ValueError, match="not offered"):
            d.set_scope("rows")
    else:
        assert d.scope_buttons["rows"].isEnabled()
        last = context.nrows - 1
        assert (d.from_field.text(), d.to_field.text()) == ("0", str(last))
        assert d.to_preview.text() == f"Row {last:,}"
    if all_dims is None:
        assert not _visible(d.all_dims_box)
    else:
        assert _visible(d.all_dims_box)
        assert d.all_dims_box.text() == ALL_DIMS_TEXT.format(shape=all_dims)
        assert not d.all_dims_box.isEnabled()  # CSV: NPY only
    assert d.export_button.isEnabled()
    with pytest.raises(ValueError, match="not offered"):
        d.set_scope("selection")
    with pytest.raises(ValueError, match="not offered"):
        d.set_scope("bogus")  # type: ignore[arg-type]


def test_a_selection_is_offered_and_chosen_first(
    make_dialog: Callable[..., Harness], zoo: Path
) -> None:
    layout = _moved_layout()
    probe = make_context(zoo, "/layouts/contiguous")
    column = probe.columns[0]
    selection = matrix_selection(layout, 100, [CellRange(3, 7, 1, 4)], column)
    context = make_context(
        zoo, "/layouts/contiguous", runs=layout.logical_runs(0, 99), hidden=1, selection=selection
    )
    d = make_dialog(context).dialog
    assert selection.cells == 12
    assert d.scope_buttons["selection"].text() == "Selection (12 cells)"
    assert _visible(d.scope_buttons["selection"])
    assert (d.scope(), d.scopes()) == ("selection", ("selection", "rows", "dataset"))
    assert (d.from_field.text(), d.to_field.text()) == ("3", "6")  # the selection's rows
    assert d.scope_buttons["dataset"].text() == "Whole dataset (100 rows × 99 columns)"
    d.set_scope("dataset")
    assert d.scope() == "dataset"
    d.set_scope("selection")
    assert d.scope() == "selection"

    one = matrix_selection(layout, 100, [CellRange(5, 6, 2, 3)], column)
    single = make_dialog(replace(context, selection=one)).dialog
    assert one.cells == 1
    assert not _visible(single.scope_buttons["selection"])  # one cell: absent
    assert (single.scope(), single.scopes()) == ("dataset", ("rows", "dataset"))
    with pytest.raises(ValueError, match="not offered"):
        single.set_scope("selection")


# =============================================================================================
# the row range (the Go to Row grammar)
# =============================================================================================
def _tall(zoo: Path, rows: int = 10**10) -> ExportContext:
    base = make_context(zoo, "/dtypes/float64")
    return replace(base, shape=(rows,), slice_spec=SliceSpec((rows,), 0, None, (0,)))


def test_row_range_grammar_previews_and_errors(
    make_dialog: Callable[..., Harness], zoo: Path, qtbot: QtBot
) -> None:
    d = make_dialog(_tall(zoo)).dialog
    d.set_locale(",", ".")
    assert d.scope_buttons["dataset"].text() == "Whole dataset (10,000,000,000 values)"
    qtbot.keyClicks(d.from_field, "")  # nothing typed: Rows stays unchosen
    assert d.scope() == "dataset"
    d.from_field.selectAll()
    qtbot.keyClicks(d.from_field, "1e9")  # typing chooses Rows
    assert d.scope() == "rows"
    d.to_field.setText("-1")
    assert d.from_preview.text() == "Row 1,000,000,000"
    assert d.to_preview.text() == "Row 9,999,999,999"
    assert d.row_range() == (10**9, 10**10 - 1)
    assert d.export_button.isEnabled()
    d.to_field.setText("50%")
    assert d.to_preview.text() == "Row 5,000,000,000"
    d.to_field.setText("end-5")
    assert d.row_range() == (10**9, 10**10 - 6)
    d.from_field.setText("1,000")
    assert d.row_range() == (1_000, 10**10 - 6)
    d.to_field.setText("2e10")  # clamped, with M3's note
    assert d.to_preview.text() == (
        "Row 9,999,999,999 — Past the end: goes to the last row, 9,999,999,999."
    )
    assert d.to_preview.property("tokenRole") == "secondary_text"
    assert d.row_range() == (1_000, 10**10 - 1)
    # Errors under the fields, in the error colour; Export… disabled while Rows is chosen.
    for text, message in (
        ("abc", "'abc' is not a row number."),
        ("1.5", "Row numbers are whole numbers; '1.5' is not."),
    ):
        d.from_field.setText(text)
        assert d.from_preview.text() == message
        assert d.from_field.accessibleDescription() == message
        assert d.from_preview.property("tokenRole") == "error"
        assert d.row_range() is None
        assert d.problem() == message
        assert not d.export_button.isEnabled()
    d.from_field.setText("")  # an empty field asks for a row: not shown as an error
    assert d.from_preview.text() == "Type a row number."
    assert d.from_preview.property("tokenRole") == "secondary_text"
    assert not d.export_button.isEnabled()
    d.from_field.setText("10")
    d.to_field.setText("9")
    assert d.to_preview.text() == ORDER_TEXT == "The last row must not come before the first."
    assert d.to_preview.property("tokenRole") == "error"
    assert d.problem() == ORDER_TEXT
    assert not d.export_button.isEnabled()
    assert d.open_save_dialog() is None  # Export… does nothing while disabled
    d.set_scope("dataset")  # the bad range does not matter for the whole dataset
    assert d.export_button.isEnabled()
    assert d.problem() is None
    d.to_field.setText("10")  # a one-row range
    assert d.row_range() == (10, 10)
    # Locales: "1.000.000" is a row in de_DE, not in en_US.
    d.from_field.setText("1.000.000")
    assert d.from_preview.text() == "'1.000.000' is not a row number."
    d.set_locale(".", ",")
    assert d.from_preview.text() == "Row 1,000,000"


def test_rows_scope_spec_is_inclusive(make_dialog: Callable[..., Harness], zoo: Path) -> None:
    h = make_dialog(make_context(zoo, "/dtypes/float64"))
    d = h.dialog
    d.from_field.setText("2")
    d.to_field.setText("-3")
    d.set_scope("rows")
    assert d.export_to("/tmp/tinyh5-w3c/never/float64.csv")
    (spec,) = h.specs
    assert (spec.scope, spec.row_spans, spec.rows_total) == ("rows", ((2, 8),), 6)
    assert (spec.col_spans, spec.col_runs, spec.ranges) == (((0, 1),), ((0, 1),), ())
    assert spec.header_texts == ("float64",)


# =============================================================================================
# NPY refusals, hidden columns
# =============================================================================================
@pytest.mark.parametrize(
    ("dataset", "text"),
    [
        (
            "/dtypes/vlen_utf8",
            (
                "NPY cannot hold variable-length strings ('values'); export as CSV or hide that "
                "column."
            ),
        ),
        (
            "/dtypes/vlen_int32",
            (
                "NPY cannot hold variable-length sequences ('values'); export as CSV or hide that "
                "column."
            ),
        ),
        (
            "/dtypes/compound_refs",
            "NPY cannot hold object references ('obj'); export as CSV or hide that column.",
        ),
    ],
)
def test_npy_refuses_object_columns(
    make_dialog: Callable[..., Harness], zoo: Path, dataset: str, text: str
) -> None:
    context = make_context(zoo, dataset)
    assert ej.npy_refusal(context.columns) == text
    h = make_dialog(context)
    d = h.dialog
    assert d.export_button.isEnabled()
    assert not _visible(d.npy_note)
    d.format_buttons["npy"].setChecked(True)
    assert _visible(d.npy_note)
    assert d.npy_note.text() == text
    assert d.npy_note.property("tokenRole") == "error"
    assert d.problem() == text
    assert not d.export_button.isEnabled()
    assert not d.row_numbers_box.isEnabled()
    assert not d.column_names_box.isEnabled()
    assert not d.export_to("/tmp/tinyh5-w3c/never/x.npy")
    assert h.requests == []
    assert h.ids == []
    d.format_buttons["csv"].setChecked(True)
    assert not _visible(d.npy_note)
    assert d.export_button.isEnabled()


def test_npy_needs_a_rectangular_selection(make_dialog: Callable[..., Harness], zoo: Path) -> None:
    layout = _moved_layout()
    column = make_context(zoo, "/layouts/contiguous").columns[0]
    ranges = [CellRange(3, 9, 1, 5), CellRange(20, 23, 9, 11)]
    selection = matrix_selection(layout, 100, ranges, column)
    assert not selection.rectangular
    context = make_context(
        zoo, "/layouts/contiguous", runs=layout.logical_runs(0, 99), hidden=1, selection=selection
    )
    d = make_dialog(context).dialog
    d.format_buttons["npy"].setChecked(True)
    assert d.npy_note.text() == RECTANGLE_TEXT == ej._NPY_RECTANGLE
    assert not d.export_button.isEnabled()
    d.set_scope("rows")  # the rows of every visible column form a rectangle
    assert not _visible(d.npy_note)
    assert d.export_button.isEnabled()
    d.set_scope("selection")
    assert not d.export_button.isEnabled()
    d.format_buttons["csv"].setChecked(True)  # CSV writes empty fields where Copy has them
    assert d.export_button.isEnabled()


def test_hidden_columns_note_and_all_dimensions(
    make_dialog: Callable[..., Harness], zoo: Path
) -> None:
    runs = ((0, 3), (5, 2))  # columns 3 and 4 hidden
    context = make_context(zoo, "/shapes/five_d", runs=runs, hidden=2)
    h = make_dialog(context)
    d = h.dialog
    assert _visible(d.hidden_note)
    assert d.hidden_note.text() == HIDDEN_TEXT.format(k=2) == "2 hidden columns are left out."
    assert d.scope_buttons["dataset"].text() == "Whole slice (6 rows × 5 columns)"
    d.format_buttons["npy"].setChecked(True)
    assert d.all_dims_box.isEnabled()
    assert not d.all_dims()
    d.set_scope("rows")
    d.all_dims_box.setChecked(True)
    assert d.all_dims()
    assert not d.rows_box.isEnabled()  # every dimension: the row choice is set aside
    assert not _visible(d.hidden_note)  # nothing is left out
    assert d.export_to("/tmp/tinyh5-w3c/never/five_d.npy")
    (spec,) = h.specs
    assert (spec.fmt, spec.all_dims, spec.scope) == ("npy", True, "dataset")
    assert (spec.row_label, spec.header) == (None, False)
    assert spec.slice_spec == context.slice_spec
    thousand = make_dialog(replace(context, hidden=1_000, ncols=5)).dialog
    assert thousand.hidden_note.text() == "1,000 hidden columns are left out."


# =============================================================================================
# refused targets
# =============================================================================================
def test_the_open_hdf5_file_is_refused(
    make_dialog: Callable[..., Harness], zoo: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.h5"
    context = make_context(zoo, "/dtypes/float64", open_paths=(str(zoo), str(other)))
    h = make_dialog(context)
    d = h.dialog
    for chosen, name in (
        (str(zoo), zoo.name),
        (str(zoo.parent / "." / zoo.name), zoo.name),
        (str(tmp_path / "sub" / ".." / "other.h5"), "other.h5"),
    ):
        assert not d.export_to(chosen)
        assert d.refusal_text() == SAME_FILE_TEXT.format(file=name)
        assert d.refusal_label.text() == f"'{name}' is the open HDF5 file; choose another name."
        assert _visible(d.refusal_label)
        assert d.refusal_label.property("tokenRole") == "error"
        assert d.isVisible()  # the dialog stays open
    assert h.requests == []
    assert h.ids == []
    out = tmp_path / "float64.csv"
    assert d.export_to(str(out))
    assert d.refusal_text() is None
    assert [s.out_path for s in h.specs] == [str(out)]


def test_a_busy_target_is_refused_and_a_lost_race_keeps_the_dialog_open(
    make_dialog: Callable[..., Harness], zoo: Path, tmp_path: Path, settings: Settings
) -> None:
    port = FakeExport(delay_ms=None)
    port.paused = True  # the first export keeps running
    try:
        out = tmp_path / "float64.csv"
        first = make_dialog(make_context(zoo, "/dtypes/float64"), port=port)
        assert first.dialog.export_to(str(out))
        assert port.is_target(str(out))
        assert len(port.started) == 1
        second = make_dialog(make_context(zoo, "/dtypes/float64"), port=port)
        second.dialog.format_buttons["npy"].setChecked(True)
        assert not second.dialog.export_to(str(out))
        assert second.dialog.refusal_text() == busy_text(str(out))
        assert (
            busy_text(str(out)) == "'float64.csv' is being exported already; choose another name."
        )
        assert second.requests == []
        assert second.ids == []
        assert second.dialog.isVisible()
        assert settings.export_format() == "csv"  # a refused export is not remembered
        # The race: is_target said no, then the port's start refused (another export began).
        racing = make_dialog(
            make_context(zoo, "/dtypes/float64"), port=port, is_target=lambda _p: False
        )
        racing.dialog.format_buttons["npy"].setChecked(True)
        assert not racing.dialog.export_to(str(out))
        assert len(racing.requests) == 1
        assert len(port.started) == 1
        assert racing.dialog.refusal_text() == busy_text(str(out))
        assert racing.dialog.isVisible()
        assert settings.export_format() == "csv"
        port.resume()
        assert not port.is_target(str(out))
        assert racing.dialog.export_to(str(out))  # free again
        assert settings.export_format() == "npy"
    finally:
        port.deleteLater()


def test_a_late_refusal_shows_without_reopening(
    make_dialog: Callable[..., Harness], zoo: Path
) -> None:
    d = make_dialog(make_context(zoo, "/dtypes/float64"), start=False).dialog
    d.refuse("Something else went wrong.")
    assert d.refusal_text() == "Something else went wrong."
    assert d.isVisible()


# =============================================================================================
# the worker down
# =============================================================================================
def test_worker_unavailable_disables_export_and_offers_a_restart(
    make_dialog: Callable[..., Harness], zoo: Path, qtbot: QtBot, no_save_window: list[QFileDialog]
) -> None:
    h = make_dialog(make_context(zoo, "/dtypes/float64"), worker=False)
    d = h.dialog
    assert _visible(d.worker_note)
    assert d.worker_label.text() == WORKER_DOWN_TEXT
    assert WORKER_DOWN_TEXT == "Background work stopped, so data cannot be exported."
    assert d.restart_button.text() == RESTART_TEXT == "Restart Background Worker"
    assert not d.export_button.isEnabled()
    assert d.problem() == WORKER_DOWN_TEXT
    qtbot.mouseClick(d.restart_button, Qt.MouseButton.LeftButton)
    assert h.restarts == [1]
    assert d.isVisible()
    d.set_worker_available(True)
    assert not _visible(d.worker_note)
    assert d.export_button.isEnabled()
    save = d.open_save_dialog()
    assert save is not None
    assert no_save_window == [save]
    d.set_worker_available(False)  # the worker stops while the save dialog is open
    save.fileSelected.emit("/tmp/tinyh5-w3c/never/float64.csv")
    assert h.requests == []
    assert d.isVisible()
    d.set_worker_available(True)
    save.fileSelected.emit("/tmp/tinyh5-w3c/never/float64.csv")
    assert len(h.requests) == 1


# =============================================================================================
# 10^6 columns in 3 runs (review M7)
# =============================================================================================
def _million_context(fixtures: FixtureStore) -> ExportContext:
    huge = fixtures.path("huge_sparse", "huge_sparse.h5")
    info, columns = _metadata(huge, "/grid_1e10x1e6")
    assert info.shape == (10**10, 10**6)
    ss = SliceSpec.default(info.shape, compound=False)
    runs = ((0, 400_000), (700_000, 300_000), (400_000, 300_000))
    selection = ExportSelection(
        row_spans=((0, 10**10),),
        ranges=(CellRange(0, 10**10, 0, 10**6),),
        col_spans=((0, 10**6),),
        col_runs=runs,
        columns=(columns[0],),
        header_texts=(),
        precisions=(None,),
        cells=10**16,
        rectangular=True,
    )
    return ExportContext(
        file_id=FILE,
        file_path=str(huge),
        path=info.path,
        name=info.name,
        shape=info.shape,
        slice_spec=ss,
        kind="matrix",
        columns=(columns[0],),
        col_runs=runs,
        ncols=10**6,
        hidden=0,
        header_texts=(),
        row_label="row",
        precisions=(None,),
        selection=selection,
        open_paths=(str(huge),),
    )


def test_a_million_columns_in_three_runs_open_and_emit_in_under_5_ms(
    fixtures: FixtureStore,
    settings: Settings,
    tmp_path: Path,
    qtbot: QtBot,
    record_property: Callable[[str, object], None],
) -> None:
    """8.2: a context of 10^6 columns in 3 runs: the dialog opens and emits its spec in < 5 ms
    (median of 7 with the collector frozen, rule 44) with no per-column tuple (the spec holds
    the 3 runs; one open and emit allocates far less than one 10^6-entry tuple)."""
    context = _million_context(fixtures)
    out = str(tmp_path / "grid.npy")
    got: list[ExportRequest] = []
    made: list[ExportDialog] = []
    counter = itertools.count(1)

    def open_and_emit() -> None:
        d = ExportDialog(
            context,
            settings,
            worker_available=True,
            next_id=lambda: next(counter),
            is_target=lambda _p: False,
        )
        made.append(d)
        d.exportRequested.connect(got.append)
        d.open()
        d.set_scope("selection")
        d.format_buttons["npy"].setChecked(True)
        assert d.export_to(out), d.problem()

    open_and_emit()  # warm: fonts, styles, the first window
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            open_and_emit()
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    median, worst = statistics.median(times), max(times)
    record_property("open_and_emit_ms", {"median": round(median, 3), "max": round(worst, 3)})
    assert median <= ui_limit(5), (median, worst)
    tracemalloc.start()
    try:
        open_and_emit()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    record_property("open_and_emit_traced_peak_bytes", peak)
    assert peak < 1 * MiB, peak  # a tuple of 10^6 ints alone is 8 MB
    assert len(got) == 9
    for request in got:
        spec = request.spec
        assert spec.col_runs == context.col_runs
        assert len(spec.col_runs) == 3
        assert (spec.ncols, spec.rows_total) == (10**6, 10**10)
        assert spec.columns == context.columns
        assert len(spec.columns) == 1
        assert (spec.header_texts, spec.precisions) == ((), (None,))
        assert spec.col_spans == ((0, 10**6),)
        assert context.selection is not None
        assert spec.ranges == context.selection.ranges
        assert (spec.fmt, spec.scope) == ("npy", "selection")
        assert request.label == "Exporting 'grid_1e10x1e6' to NPY"
    assert len({r.spec.export_id for r in got}) == 9
    qtbot.waitUntil(lambda: not any(shiboken6.isValid(d) for d in made), timeout=WAIT_MS)


# =============================================================================================
# the save dialog and the emitted spec, per scope
# =============================================================================================
def test_save_dialog_and_the_spec_of_every_scope(
    make_dialog: Callable[..., Harness],
    zoo: Path,
    tmp_path: Path,
    settings: Settings,
    no_save_window: list[QFileDialog],
) -> None:
    layout = _moved_layout()
    column = make_context(zoo, "/layouts/contiguous").columns[0]
    ranges = [CellRange(3, 9, 1, 5), CellRange(20, 23, 9, 11)]
    selection = matrix_selection(layout, 100, ranges, column)
    runs = layout.logical_runs(0, layout.visual_count)
    other = str(tmp_path / "other.h5")
    context = make_context(
        zoo,
        "/layouts/contiguous",
        runs=runs,
        hidden=1,
        selection=selection,
        open_paths=(str(zoo), other),
    )
    documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    if not os.path.isdir(documents):  # Qt names ~/Documents on Linux even when there is none
        documents = QDir.homePath()

    # 1. The selection to CSV: the save dialog in Documents (nothing remembered yet; the home
    # folder when there is no Documents folder).
    h = make_dialog(context)
    d = h.dialog
    d.export_button.click()
    assert d.isVisible()  # Export… opens the save dialog; the dialog stays until a file
    (save,) = no_save_window
    assert d.save_dialog() is save
    assert save.parent() is d
    assert save.objectName() == "exportSaveDialog"
    assert save.windowTitle() == SAVE_TITLES["csv"] == "Export Data as CSV"
    assert save.nameFilters() == [SAVE_FILTERS["csv"]] == ["CSV file (*.csv)"]
    assert save.defaultSuffix() == "csv"
    assert save.acceptMode() == QFileDialog.AcceptMode.AcceptSave
    assert save.fileMode() == QFileDialog.FileMode.AnyFile
    assert not save.testOption(QFileDialog.Option.DontConfirmOverwrite)
    assert save.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    assert Path(save.directory().absolutePath()).resolve() == Path(documents).resolve()
    assert [Path(p).name for p in save.selectedFiles()] == ["contiguous.csv"]
    out1 = tmp_path / "sel.csv"
    save.fileSelected.emit(str(out1))
    (r1,) = h.requests
    s1 = r1.spec
    assert r1.label == "Exporting 'contiguous' to CSV"
    assert (s1.export_id, h.ids) == (1, [1])
    assert (s1.path, s1.out_path) == ("/layouts/contiguous", str(out1))
    assert s1.part_path == part_path(str(out1), 1, os.getpid())
    assert s1.part_path == f"{out1}.{os.getpid()}-1.tinyh5-part"
    assert s1.open_paths == (str(zoo), other)
    assert (s1.fmt, s1.scope, s1.slice_spec) == ("csv", "selection", context.slice_spec)
    assert (s1.row_spans, s1.col_spans) == (selection.row_spans, selection.col_spans)
    assert (s1.col_runs, s1.ranges) == (selection.col_runs, tuple(ranges))
    assert (s1.columns, s1.header_texts, s1.precisions) == ((column,), (), (None,))
    assert (s1.row_label, s1.header, s1.all_dims, s1.allow_temporary_budget) == (
        "row",
        True,
        False,
        0,
    )
    assert s1.rows_total == 9
    assert s1.ncols == 6
    assert not shiboken6.isValid(d) or not d.isVisible()  # requested: the dialog closed

    # 2. Rows 3..7 of every visible column to CSV without row numbers: the remembered folder.
    no_save_window.clear()
    h2 = make_dialog(replace(context, row_label="time"))
    d2 = h2.dialog
    d2.from_field.setText("3")
    d2.to_field.setText("7")
    d2.set_scope("rows")
    d2.row_numbers_box.setChecked(False)
    d2.export_button.click()
    (save2,) = no_save_window
    assert Path(save2.directory().absolutePath()).resolve() == tmp_path.resolve()
    out2 = tmp_path / "rows.csv"
    save2.fileSelected.emit(str(out2))
    (r2,) = h2.requests
    s2 = r2.spec
    assert (s2.export_id, s2.scope, s2.row_spans) == (2, "rows", ((3, 8),))
    assert (s2.col_spans, s2.col_runs, s2.ranges) == (((0, 99),), runs, ())
    assert (s2.row_label, s2.header) == (None, True)

    # 3. The whole dataset to NPY: the NPY dialog texts.
    no_save_window.clear()
    h3 = make_dialog(replace(context, row_label="time"))
    d3 = h3.dialog
    assert not d3.row_numbers_box.isChecked()  # remembered from 2.
    d3.format_buttons["npy"].setChecked(True)
    d3.set_scope("dataset")
    d3.export_button.click()
    (save3,) = no_save_window
    assert save3.windowTitle() == "Export Data as NPY"
    assert save3.nameFilters() == ["NumPy array (*.npy)"]
    assert save3.defaultSuffix() == "npy"
    assert [Path(p).name for p in save3.selectedFiles()] == ["contiguous.npy"]
    out3 = tmp_path / "whole.npy"
    save3.fileSelected.emit(str(out3))
    (r3,) = h3.requests
    s3 = r3.spec
    assert r3.label == "Exporting 'contiguous' to NPY"
    assert (s3.fmt, s3.scope, s3.row_spans, s3.col_spans) == (
        "npy",
        "dataset",
        ((0, 100),),
        ((0, 99),),
    )
    assert (s3.row_label, s3.header, s3.all_dims) == (None, False, False)
    assert [s.export_id for s in (s1, s2, s3)] == [1, 2, 3]
    assert settings.export_format() == "npy"


def test_settings_are_remembered_on_export_only(
    make_dialog: Callable[..., Harness], zoo: Path, tmp_path: Path, settings: Settings
) -> None:
    assert (settings.export_format(), settings.export_row_numbers(), settings.export_header()) == (
        "csv",
        True,
        True,
    )
    assert settings.data_export_dir() == ""
    context = make_context(zoo, "/dtypes/float64")
    d = make_dialog(context).dialog
    d.format_buttons["npy"].setChecked(True)
    d.row_numbers_box.setChecked(False)
    d.column_names_box.setChecked(False)
    assert settings.export_format() == "csv"  # nothing is kept before an export
    d.reject()
    folder = tmp_path / "exports"
    folder.mkdir()
    d2 = make_dialog(context).dialog
    assert (d2.fmt(), d2.row_numbers_box.isChecked()) == ("csv", True)
    d2.format_buttons["npy"].setChecked(True)
    d2.row_numbers_box.setChecked(False)
    d2.column_names_box.setChecked(False)
    assert d2.export_to(str(folder / "a.npy"))
    assert (settings.export_format(), settings.export_row_numbers(), settings.export_header()) == (
        "npy",
        False,
        False,
    )
    assert settings.data_export_dir() == str(folder)
    d3 = make_dialog(context).dialog
    assert d3.fmt() == "npy"
    assert not d3.row_numbers_box.isChecked()
    assert not d3.column_names_box.isChecked()
    assert not d3.row_numbers_box.isEnabled()  # NPY: the CSV options are off


# =============================================================================================
# the real save dialog, end to end
# =============================================================================================
def test_the_real_save_dialog_requests_an_export_that_writes_the_grid(
    make_dialog: Callable[..., Harness], zoo: Path, tmp_path: Path, qtbot: QtBot
) -> None:
    layout = _moved_layout()
    runs = layout.logical_runs(0, layout.visual_count)
    context = make_context(zoo, "/layouts/contiguous", runs=runs, hidden=1)
    browse = Browse({FILE: zoo})
    port = FakeExport(delay_ms=None, write=True, browse=browse)
    done: list[DataExportDone] = []
    port.finished.connect(done.append)
    try:
        h = make_dialog(context, port=port)
        d = h.dialog
        d.from_field.setText("2")
        d.to_field.setText("5")
        d.set_scope("rows")
        d.export_button.click()
        save = d.save_dialog()
        assert save is not None
        assert save.isVisible()
        out = tmp_path / "contiguous.csv"
        save.selectFile(str(out))
        save.accept()
        assert len(h.requests) == 1
        qtbot.waitUntil(lambda: len(done) == 1, timeout=WAIT_MS)
        assert done[0].out_path == str(out)
        assert done[0].rows == 4
        qtbot.waitUntil(lambda: not shiboken6.isValid(d), timeout=WAIT_MS)
        with allow_direct_reads(), h5py.File(zoo, "r") as f:
            data = np.asarray(f["/layouts/contiguous"][2:6])
        order = [a + k for a, n in runs for k in range(n)]
        with open(out, encoding="utf-8", newline="") as fh:
            lines = list(csv.reader(fh))
        assert lines[0] == ["row", *(str(c) for c in order)]
        assert len(lines) == 5
        for i, line in enumerate(lines[1:]):
            assert line[0] == str(2 + i)
            assert [float(t) for t in line[1:]] == [float(data[i, c]) for c in order]
        assert not list(tmp_path.glob("*.tinyh5-part"))
    finally:
        port.deleteLater()
        browse.deleteLater()


# =============================================================================================
# keyboard, lifetime, theme
# =============================================================================================
def test_return_opens_the_save_dialog_and_escape_closes(
    make_dialog: Callable[..., Harness], zoo: Path, qtbot: QtBot, no_save_window: list[QFileDialog]
) -> None:
    d = make_dialog(make_context(zoo, "/dtypes/float64")).dialog
    d.to_field.setFocus()
    QTest.keyClick(d.to_field, Qt.Key.Key_Return)
    assert len(no_save_window) == 1
    QTest.keyClick(d, Qt.Key.Key_Escape)
    assert not d.isVisible()
    qtbot.waitUntil(lambda: not shiboken6.isValid(d), timeout=WAIT_MS)


def test_tab_follows_the_reading_order(
    make_dialog: Callable[..., Harness], zoo: Path, qtbot: QtBot
) -> None:
    """Tab: the format, Rows and its two fields, then the CSV options and the buttons (radios of
    one group are one stop, arrows move within it, Qt's rule)."""
    d = make_dialog(make_context(zoo, "/layouts/contiguous")).dialog
    d.activateWindow()
    qtbot.waitUntil(d.isActiveWindow, timeout=WAIT_MS)
    d.scope_buttons["rows"].setFocus(Qt.FocusReason.TabFocusReason)
    seen = []
    for _ in range(4):
        QTest.keyClick(_focus(), Qt.Key.Key_Tab)
        seen.append(QApplication.focusWidget())
    assert seen == [d.from_field, d.to_field, d.row_numbers_box, d.column_names_box]
    QTest.keyClick(_focus(), Qt.Key.Key_Backtab)
    assert QApplication.focusWidget() is d.row_numbers_box
    d.scope_buttons["rows"].setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(d.scope_buttons["rows"], Qt.Key.Key_Down)
    assert QApplication.focusWidget() is d.scope_buttons["dataset"]


def test_the_dialog_is_deleted_when_it_closes_with_its_save_dialog(
    make_dialog: Callable[..., Harness], zoo: Path, qtbot: QtBot, no_save_window: list[QFileDialog]
) -> None:
    h = make_dialog(make_context(zoo, "/dtypes/float64"))
    d = h.dialog
    d.export_button.click()
    (save,) = no_save_window
    assert d.open_save_dialog() is not save  # the first was never shown: a new one
    save.fileSelected.emit("/tmp/tinyh5-w3c/never/float64.csv")
    assert len(h.requests) == 1
    save.fileSelected.emit("/tmp/tinyh5-w3c/never/again.csv")  # requested once only
    assert not d.export_to("/tmp/tinyh5-w3c/never/again.csv")
    assert d.open_save_dialog() is None
    assert len(h.requests) == 1
    assert h.ids == [h.requests[0].spec.export_id]
    qtbot.waitUntil(
        lambda: not shiboken6.isValid(d) and not any(shiboken6.isValid(s) for s in no_save_window),
        timeout=WAIT_MS,
    )
    cancelled = make_dialog(make_context(zoo, "/dtypes/float64")).dialog
    cancelled.cancel_button.click()
    qtbot.waitUntil(lambda: not shiboken6.isValid(cancelled), timeout=WAIT_MS)
    assert not any(isinstance(w, ExportDialog) for w in QApplication.topLevelWidgets())


def test_error_texts_follow_the_theme(
    make_dialog: Callable[..., Harness], zoo: Path, icons_theme: Any, qtbot: QtBot
) -> None:
    """The palette change of a theme switch reaches the dialog on the event loop (Qt posts
    it), and the notes take the new theme's tokens."""
    theme = icons_theme.theme
    d = make_dialog(make_context(zoo, "/dtypes/float64")).dialog
    d.from_field.setText("x")
    assert not d.export_to(str(zoo))
    assert _color(d.from_preview) == theme.tokens.error
    assert _color(d.refusal_label) == theme.tokens.error
    assert _color(d.to_preview) == theme.tokens.secondary_text
    light = theme.tokens.error
    theme.set_preference("dark")
    assert theme.tokens.error != light
    qtbot.waitUntil(lambda: _color(d.from_preview) == theme.tokens.error, timeout=WAIT_MS)
    assert _color(d.refusal_label) == theme.tokens.error
    assert _color(d.to_preview) == theme.tokens.secondary_text
    d.from_field.setText("1")
    assert _color(d.from_preview) == theme.tokens.secondary_text


# =============================================================================================
# the context and the names
# =============================================================================================
def test_the_context_is_checked_and_holds_python_ints(zoo: Path) -> None:
    good = make_context(zoo, "/layouts/contiguous")
    numpy_ints = replace(
        good,
        file_id=np.int64(3),  # type: ignore[arg-type]
        ncols=np.int64(100),  # type: ignore[arg-type]
        col_runs=((np.int64(0), np.int64(100)),),  # type: ignore[arg-type]
    )
    assert type(numpy_ints.file_id) is int
    assert type(numpy_ints.ncols) is int
    assert all(type(v) is int for run in numpy_ints.col_runs for v in run)
    assert (good.nrows, good.sliced) == (100, False)
    bad: list[tuple[dict[str, Any], type[Exception]]] = [
        ({"kind": "plain"}, ValueError),
        ({"ncols": 99}, ValueError),
        ({"ncols": 100.0}, TypeError),
        ({"hidden": -1}, ValueError),
        ({"shape": (100, 99)}, ValueError),
        ({"precisions": ()}, ValueError),
        ({"columns": (good.columns[0], good.columns[0]), "precisions": (None, None)}, ValueError),
        ({"slice_spec": SliceSpec((100, 100), 0, None, (0, 0))}, ValueError),
        ({"slice_spec": (100, 100)}, TypeError),
        ({"selection": "all"}, TypeError),
    ]
    for change, error in bad:
        with pytest.raises(error):
            replace(good, **change)
    compound = make_context(zoo, "/dtypes/compound_simple")
    with pytest.raises(ValueError, match="one column spec per visible leaf"):
        replace(compound, ncols=compound.ncols - 1, col_runs=((0, compound.ncols - 1),))
    null = make_context(zoo, "/shapes/null_f4")
    assert (null.shape, null.nrows, null.sliced) == (None, 0, False)
    assert make_context(zoo, "/shapes/scalar_f8").nrows == 1
    assert make_context(zoo, "/shapes/five_d").sliced


@pytest.mark.parametrize(
    ("dataset", "fmt", "want"),
    [
        ("/series_1e9", "csv", "series_1e9.csv"),
        ("/a/b/my data (v2)", "npy", "my_data_v2.npy"),
        ("/温度", "csv", "data.csv"),
        ("/.hidden", "npy", "hidden.npy"),
        ("", "csv", "data.csv"),
        ("/group/", "csv", "group.csv"),
        ("x" * 300, "npy", "x" * (NAME_MAX - 4) + ".npy"),
    ],
)
def test_default_file_names(dataset: str, fmt: str, want: str) -> None:
    assert default_file_name(dataset, fmt) == want  # type: ignore[arg-type]
    assert len(want) <= NAME_MAX


def test_default_file_name_refuses_other_formats() -> None:
    with pytest.raises(ValueError, match="unknown export format"):
        default_file_name("x", "pdf")  # type: ignore[arg-type]


def test_a_long_name_is_shortened_in_the_heading(
    make_dialog: Callable[..., Harness], zoo: Path
) -> None:
    long = "n" * 60 + "\x01" + "m" * 5_000
    d = make_dialog(replace(make_context(zoo, "/dtypes/float64"), name=long)).dialog
    text = d.heading.text()
    assert text.startswith("Export 'nnn")
    assert text.endswith("mmm'")
    assert "…" in text
    assert len(text) == len("Export ''") + 120
    assert d.heading.toolTip() == "n" * 60 + "\\x01" + "m" * 5_000  # control characters escaped
    assert d.heading.sizeHint().width() < 2_000


def test_format_texts_are_the_two_formats() -> None:
    assert tuple(FORMAT_TEXTS) == ("csv", "npy")

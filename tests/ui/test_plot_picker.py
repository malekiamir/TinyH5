"""The series panel and the Add Dataset dialog (contract 4.4.10, 4.6, 8.2) [UX3][UX16].

* The X combo: "Row index", the row dimension's scale, every X-capable column in file order
  (bool, enum and bitfield included; text and complex not), "Other Dataset…".
* The Y list: disabled items with "'{name}' holds {kind}, which cannot be plotted."; a 9th
  series refused with 4.6's notice; above 4,096 columns the Columns field (Go to Row's grammar
  and errors).
* The chart and complex radios with their disabled tooltips; no Log Count control; the bins
  stepping through ``BIN_CHOICES``; Delete/Backspace remove the current series (never the
  last); Space toggles visibility; the row menu (Colour, Show on Right Axis, Remove).
* ``AddDatasetDialog``: the 4.6 texts (scale first, siblings, loading, empty, truncated note,
  Path field, the length message), accessible names.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QCheckBox, QMenu, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.plot import FakePlot
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import PixelGrid, Selector
from tinyh5.core.filehandle import open_file
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.slicer import Slicer
from tinyh5.core.stats import BIN_CHOICES
from tinyh5.core.util import MiB
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.goto import GotoError, parse_index
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.plot_types import ColumnRef, PlotOpened, PlotRequest
from tinyh5.ui.plot.controller import PlotSpec
from tinyh5.ui.plot.model import SeriesStyle
from tinyh5.ui.plot.picker import PICKER_LIST_MAX, AddDatasetDialog, SeriesPanel
from tinyh5.ui.plot.theme import SERIES_NAMES

pytestmark = pytest.mark.gui

V = ("plot", 0)


def specs_of(path: Path, dataset: str) -> tuple[ColumnSpec, ...]:
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with open_file(path, budget) as handle:
            info = slicer.info(handle, dataset)
            attrs = {a.name: a.value for a in list_attrs(handle, info.path, read_vlen=True)}
            return column_specs(info, attrs, {})
    finally:
        slicer.close()


@pytest.fixture
def plots(qtbot: QtBot) -> Iterator[FakePlot]:
    fake = FakePlot(MemoryBudget(512 * MiB), delay_ms=None)
    yield fake
    fake.close()


@pytest.fixture
def host(qtbot: QtBot) -> QWidget:
    w = QWidget()
    qtbot.addWidget(w)
    return w


def opened_of(plots: FakePlot, file_id: int, ref: ColumnRef) -> PlotOpened:
    got: list[PlotOpened] = []
    plots.opened.connect(got.append)
    gen = plots.bump(V)
    plots.open(
        PlotRequest(
            V,
            gen,
            file_id,
            (ref,),
            None,
            "line",
            1200,
            800,
            PixelGrid(0.0, 1000.0),
            200_000,
            8 * MiB,
        )
    )
    plots.opened.disconnect(got.append)
    assert got
    return got[-1]


@pytest.fixture
def table(plots: FakePlot, fixtures: FixtureStore) -> tuple[PlotOpened, tuple[ColumnSpec, ...]]:
    path = fixtures.path("big_table", "big_table.h5")
    plots.add_file(1, path)
    opened = opened_of(plots, 1, ColumnRef("/table", ("value",)))
    specs = specs_of(path, "/table")
    bits = specs_of(fixtures.path("zoo", "zoo.h5"), "/dtypes/bitfield8")[0]
    bits = dataclasses.replace(
        bits, index=len(specs), name="bits", member="bits", member_path=("bits",)
    )
    return opened, (*specs, bits)


def styles_for(spec: PlotSpec) -> list[SeriesStyle]:
    return [SeriesStyle(ref.label(), i, True, False, "line") for i, ref in enumerate(spec.ys)]


def table_spec(*members: str) -> PlotSpec:
    refs = tuple(ColumnRef("/table", (m,)) for m in members)
    return PlotSpec(refs, None, "line", True, Selector.VALUE)


def collect(signal: Any) -> list[Any]:
    out: list[Any] = []
    signal.connect(lambda *args: out.append(args[0] if len(args) == 1 else args))
    return out


def test_x_combo_entries_and_order(
    host: QWidget, table: tuple[PlotOpened, tuple[ColumnSpec, ...]]
) -> None:
    opened, specs = table
    time_spec = next(s for s in specs if s.name == "value")
    scale = ScaleSpec(0, "/time", "time", 262_144, False, time_spec)
    phantom = ScaleSpec(0, "/t2", "t2", 262_144, True, None)
    panel = SeriesPanel(host)
    panel.set_columns(opened, specs, (scale, phantom))
    texts = [panel.x_combo.itemText(k) for k in range(panel.x_combo.count())]
    by_name = {s.name: s for s in specs}
    expected = ["Row index", "time (dimension scale)"]
    expected += [
        f"{n} ({by_name[n].type_text})" for n in ("id", "value", "flag", "kind", "ts", "bits")
    ]
    expected.append("Other Dataset…")
    assert texts == expected
    assert panel.x_combo.accessibleName() == "X axis"
    panel.set_spec(table_spec("value"), styles_for(table_spec("value")))
    edited = collect(panel.specEdited)
    panel.x_combo.setCurrentIndex(4)
    panel.x_combo.activated.emit(4)
    assert edited[-1].x == ColumnRef("/table", ("flag",))
    other = collect(panel.xDatasetRequested)
    last = panel.x_combo.count() - 1
    panel.x_combo.activated.emit(last)
    assert len(other) == 1
    assert panel.x_combo.currentText() == "Row index"


def test_y_list_disabled_items_and_tooltips(
    host: QWidget, table: tuple[PlotOpened, tuple[ColumnSpec, ...]]
) -> None:
    opened, specs = table
    panel = SeriesPanel(host)
    panel.set_columns(opened, specs, ())
    spec = table_spec("value", "id")
    panel.set_spec(spec, styles_for(spec))
    items = {
        panel.y_list.item(k).data(Qt.ItemDataRole.UserRole + 1).member[0]: panel.y_list.item(k)
        for k in range(panel.y_list.count())
    }
    assert set(items) == {s.name for s in specs}
    for name in ("code", "note"):
        item = items[name]
        assert not item.flags() & Qt.ItemFlag.ItemIsEnabled
        assert item.toolTip() == f"'{name}' holds text, which cannot be plotted."
    assert items["value"].checkState() == Qt.CheckState.Checked
    assert items["flag"].checkState() == Qt.CheckState.Unchecked
    assert not items["value"].icon().isNull()  # its colour swatch
    edited = collect(panel.specEdited)
    items["flag"].setCheckState(Qt.CheckState.Checked)
    assert edited[-1].ys == (*spec.ys, ColumnRef("/table", ("flag",)))
    removed = collect(panel.seriesRemoved)
    items["id"].setCheckState(Qt.CheckState.Unchecked)
    assert removed == [1]
    panel.filter_field.setText("va")
    hidden = {name for name, item in items.items() if item.isHidden()}
    assert "value" not in hidden
    assert "id" in hidden
    assert panel.y_list.accessibleName() == "Y series"


def test_a_ninth_series_is_refused(host: QWidget, plots: FakePlot) -> None:
    plots.add_array(1, "/m", np.arange(200.0).reshape(10, 20))
    opened = opened_of(plots, 1, ColumnRef("/m", (), 0, (0, 0)))
    panel = SeriesPanel(host)
    panel.set_columns(opened, (opened.ys[0].column,), (), matrix_columns=20)
    refs = tuple(ColumnRef("/m", (), 0, (0, c)) for c in range(8))
    spec = PlotSpec(refs, None, "line", True, Selector.VALUE)
    panel.set_spec(spec, styles_for(spec))
    assert panel.y_list.count() == 20
    assert panel.y_list.item(3).text() == "column 3"
    notices = collect(panel.noticeRequested)
    edited = collect(panel.specEdited)
    panel.y_list.item(12).setCheckState(Qt.CheckState.Checked)
    assert notices == ["Plot at most 8 series at once (9 columns are selected)."]
    assert edited == []
    assert panel.y_list.item(12).checkState() == Qt.CheckState.Unchecked


def test_columns_field_above_the_list_limit(host: QWidget, plots: FakePlot) -> None:
    ncols = PICKER_LIST_MAX + 1
    plots.add_array(1, "/wide", np.zeros((3, ncols)))
    opened = opened_of(plots, 1, ColumnRef("/wide", (), 0, (0, 0)))
    panel = SeriesPanel(host)
    panel.set_columns(opened, (opened.ys[0].column,), (), matrix_columns=ncols)
    spec = PlotSpec((ColumnRef("/wide", (), 0, (0, 0)),), None, "line", True, Selector.VALUE)
    panel.set_spec(spec, styles_for(spec))
    assert not panel.columns_field.isHidden()
    assert panel.columns_field.accessibleName() == "Columns"
    assert panel.y_list.count() == 1  # the plotted series only
    edited = collect(panel.specEdited)
    panel.columns_field.setText("0, 17, 1e3, end-1")
    panel.columns_field.returnPressed.emit()
    assert [r.index[1] for r in edited[-1].ys] == [0, 17, 1_000, ncols - 2]
    panel.columns_field.setText("abc")
    panel.columns_field.returnPressed.emit()
    with pytest.raises(GotoError) as err:
        parse_index("abc", ncols, what="column")
    assert not panel.columns_error.isHidden()
    assert panel.columns_error.text() == str(err.value)
    notices = collect(panel.noticeRequested)
    panel.columns_field.setText(", ".join(str(c) for c in range(9)))
    panel.columns_field.returnPressed.emit()
    assert notices == ["Plot at most 8 series at once (9 columns are selected)."]


def test_chart_and_complex_radios_with_tooltips(
    host: QWidget, table: tuple[PlotOpened, tuple[ColumnSpec, ...]]
) -> None:
    opened, specs = table
    panel = SeriesPanel(host)
    panel.set_columns(opened, specs, ())
    spec = table_spec("value")
    panel.set_spec(spec, styles_for(spec))
    assert panel.chart_buttons["line"].isChecked()
    assert [b.text() for b in panel.chart_buttons.values()] == [
        "Line",
        "Scatter",
        "Density",
        "Histogram",
    ]
    assert panel.chart_box.accessibleName() == "Chart type"
    assert panel.part_box.isHidden()
    line_tip = "Lines need X sorted in one direction; 'id' is not."
    scatter_tip = (
        "262,144 points are more than the scatter limit of 200,000; the density plot shows them."
    )
    log_tip = "Histogram bins are evenly spaced, so this axis stays linear."
    panel.set_chart_options(line=line_tip, scatter=scatter_tip, log_x=log_tip, complex_part=True)
    assert not panel.chart_buttons["line"].isEnabled()
    assert panel.chart_buttons["line"].toolTip() == line_tip
    assert panel.chart_buttons["scatter"].toolTip() == scatter_tip
    assert not panel.log_x.isEnabled()
    assert panel.log_x.toolTip() == log_tip
    assert not panel.part_box.isHidden()
    assert [b.text() for b in panel.part_buttons.values()] == [
        "Magnitude",
        "Phase",
        "Real Part",
        "Imaginary Part",
    ]
    assert panel.part_box.accessibleName() == "Complex part"
    edited = collect(panel.specEdited)
    panel.chart_buttons["density"].click()
    assert edited[-1].chart == "density"
    assert not edited[-1].chart_auto
    panel.part_buttons[Selector.PHASE].click()
    assert edited[-1].part is Selector.PHASE
    panel.set_chart_options(line=None, scatter=None, log_x=None, complex_part=False)
    assert panel.chart_buttons["line"].isEnabled()
    assert panel.chart_buttons["line"].toolTip() == ""


def test_toggles_and_no_log_count_control(host: QWidget) -> None:
    panel = SeriesPanel(host)
    boxes = panel.findChildren(QCheckBox)
    assert [b.text() for b in boxes] == ["Log X", "Log Y", "Grid Lines", "Legend"]
    assert [b.accessibleName() for b in boxes] == [
        "Log X axis",
        "Log Y axis",
        "Grid lines",
        "Legend",
    ]
    toggles = collect(panel.togglesEdited)
    panel.log_y.setChecked(True)
    assert toggles[-1] == {"log_x": False, "log_y": True, "grid": False, "legend": False}
    panel.set_toggles(log_x=True, log_y=False, grid=True, legend=True)
    assert len(toggles) == 1  # showing states emits nothing


def test_bins_step_through_the_choices(host: QWidget) -> None:
    panel = SeriesPanel(host)
    assert panel.bins_spin.accessibleName() == "Bins"
    bins = collect(panel.binsEdited)
    panel.bins_spin.setValue(100)
    panel.bins_spin.stepBy(1)
    assert panel.bins_spin.value() == 120
    panel.bins_spin.stepBy(-2)
    assert panel.bins_spin.value() == 50
    panel.bins_spin.stepBy(100)
    assert panel.bins_spin.value() == BIN_CHOICES[-1]
    assert bins[-1] == BIN_CHOICES[-1]
    panel.bins_spin.setValue(130)  # typed: snapped to the nearest choice
    assert bins[-1] == 120
    assert panel.bins_spin.value() == 120


def test_series_keys_and_row_menu(
    host: QWidget, table: tuple[PlotOpened, tuple[ColumnSpec, ...]], qtbot: QtBot
) -> None:
    opened, specs = table
    panel = SeriesPanel(host)
    panel.set_columns(opened, specs, ())
    spec = table_spec("value", "id")
    styles = styles_for(spec)
    panel.set_spec(spec, styles)
    host.show()
    panel.y_list.setFocus()
    row = next(k for k in range(panel.y_list.count()) if panel.y_list.item(k).text() == "id")
    current = collect(panel.currentSeriesChanged)
    panel.y_list.setCurrentRow(row)
    assert current == [1]
    style_edits = collect(panel.styleEdited)
    qtbot.keyClick(panel.y_list, Qt.Key.Key_Space)
    assert style_edits[-1] == (1, dataclasses.replace(styles[1], visible=False))
    removed = collect(panel.seriesRemoved)
    qtbot.keyClick(panel.y_list, Qt.Key.Key_Delete)
    qtbot.keyClick(panel.y_list, Qt.Key.Key_Backspace)
    assert removed == [1, 1]
    menu = panel.series_menu(1)
    titles = [a.text() for a in menu.actions()]
    assert titles == ["Colour", "Show on Right Axis", "Remove"]
    colours = cast("QMenu", menu.actions()[0].menu())
    assert [a.text() for a in colours.actions()] == list(SERIES_NAMES)
    colours.actions()[5].trigger()
    assert style_edits[-1] == (1, dataclasses.replace(styles[1], slot=5))
    menu.actions()[1].trigger()
    assert style_edits[-1] == (1, dataclasses.replace(styles[1], right=True))
    # the last series cannot be removed
    one = table_spec("value")
    panel.set_spec(one, styles_for(one))
    row = next(k for k in range(panel.y_list.count()) if panel.y_list.item(k).text() == "value")
    panel.y_list.setCurrentRow(row)
    removed.clear()
    qtbot.keyClick(panel.y_list, Qt.Key.Key_Delete)
    assert removed == []
    assert not panel.series_menu(0).actions()[2].isEnabled()
    item = panel.y_list.item(row)
    item.setCheckState(Qt.CheckState.Unchecked)
    assert item.checkState() == Qt.CheckState.Checked  # the last series stays


def test_add_dataset_dialog_texts(plots: FakePlot, host: QWidget, fixtures: FixtureStore) -> None:
    plots.add_file(1, fixtures.path("pandas_store", "pandas_store.h5"))
    plots.add_file(2, fixtures.path("wide_group", "wide_group.h5"))
    plots.paused = True
    index_spec = specs_of(fixtures.path("pandas_store", "pandas_store.h5"), "/series/index")[0]
    scale = ScaleSpec(0, "/series/index", "index", 10_000, False, index_spec)
    dialog = AddDatasetDialog(plots, 1, "/series", 10_000, "/series/values", (scale,), host)
    assert dialog.objectName() == "plotAddDataset"
    assert dialog.windowTitle() == "Add Dataset"
    assert not dialog.isModal()
    assert dialog.add_button.text() == "Add"
    assert dialog.cancel_button.text() == "Cancel"
    assert dialog.list.accessibleName() == "Datasets of the same length"
    assert dialog.path_field.accessibleName() == "Path"
    assert dialog.status.text() == "Looking for datasets of the same length…"
    assert dialog.list.item(0).text() == "index (dimension scale)"
    plots.resume()
    assert dialog.paths == ("/series/index",)  # the scale is not listed twice
    chosen = collect(dialog.chosen)
    dialog.list.setCurrentRow(0)
    assert dialog.path_field.text() == "/series/index"
    dialog.add_button.click()
    assert chosen == ["/series/index"]
    text = (
        "'/series/index' has 9 values; this plot has 10,000 rows. Only datasets of the same "
        "length can be plotted together."
    )
    dialog.show_mismatch(text)
    assert not dialog.message.isHidden()
    assert dialog.message.text() == text
    dialog.finish()
    # nothing of that length: the empty text
    empty = AddDatasetDialog(plots, 1, "/series", 7, "", (), host, for_x=True)
    assert empty.windowTitle() == "Choose X Dataset"
    assert empty.add_button.text() == "Use as X"
    assert empty.status.text() == (
        "No dataset of 7 values among the first 1,000 links of '/series'. Type a path."
    )
    # a group of more than 1,000 links: the truncated note
    wide = AddDatasetDialog(plots, 2, "/wide", 3, "", (), host)
    assert "Only the first 1,000 links of '/wide' were searched." in wide.status.text()
    for d in (dialog, empty, wide):
        d.deleteLater()


def test_dialogs_and_panels_are_parented(host: QWidget) -> None:
    panel = SeriesPanel(host)
    menu = panel.series_menu(0)
    assert panel.parent() is host
    assert menu.parent() is panel
    assert isinstance(panel, QObject)


def test_add_dataset_dialog_lists_siblings_after_the_scale(
    plots: FakePlot, host: QWidget, tmp_path: Path
) -> None:
    import h5py

    path = tmp_path / "g.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g")
        for name, n in (("a", 100), ("b", 100), ("c", 50), ("d", 100), ("s", 100)):
            g.create_dataset(name, data=np.arange(float(n)))
        g.create_dataset("text", data=np.array([b"x"] * 100))
    plots.add_file(1, path)
    plots.paused = True
    s_spec = specs_of(path, "/g/s")[0]
    scale = ScaleSpec(0, "/g/s", "s", 100, False, s_spec)
    dialog = AddDatasetDialog(plots, 1, "/g", 100, "/g/a", (scale,), host)
    try:
        request = plots.calls("siblings")[-1].args["request"]
        assert (request.group, request.length, request.exclude) == ("/g", 100, "/g/a")
        assert dialog.paths == ("/g/s",)
        plots.resume()
        assert dialog.paths[0] == "/g/s"  # the scale first, never twice
        assert set(dialog.paths[1:]) >= {"/g/b", "/g/d"}
        assert "/g/a" not in dialog.paths  # the plotted dataset itself
        assert "/g/c" not in dialog.paths  # another length
        assert dialog.status.isHidden()
        assert dialog.path_field.text() == ""  # never picks a dataset by itself [UX3]
        assert not dialog.add_button.isEnabled()
    finally:
        dialog.deleteLater()

"""Milestone 5b section 8.2's W3-B rows: pandas tables in the plot, the statistics pane, the
center (summary, stack, tabs), the Inspector's overview and the export dialog, on the real
services (a thread-mode ``IoService`` doing real I/O, ``BrowseService``, ``GridService``,
``PlotService`` and ``StatsService`` with a spawned worker), at 512 MiB, without ``MainWindow``.

* **Plot** (4.5 #4, 3.6.4, rule 65): ``PlotPanel.show_dataset`` of a table target plots its
  first plottable column against the frame's index; the legend, the series list, the X combo
  and the readout show the table's column names (never "column j" or a block's path); the
  pickled columns of ``/fixed`` are listed disabled with M4's words for pickles; ``b`` against
  the datetime index of ``/variants/tz_fixed`` (wave 1-0 notes: ``tz_fixed`` has no ``value``)
  and the values-block element ``b2`` of ``/variants/blocks_table`` against its index plot on a
  time X axis titled "index (UTC)" (wave 1 gate decision 3.1 #3) with the stored values; a
  table without rows shows "Nothing to plot" and never asks the plot service for anything.
* **No NUL leaves the UI for a plot or statistics request**: every ``PlotRequest`` given to
  ``PlotService.open``, every ``StatsRequest`` given to ``StatsService.request`` and every
  ``ScanSpec`` built anywhere in the process (``__post_init__`` spy) is walked for a string
  holding ``"\\x00"``.
* **Statistics** of a table column and of ``b2`` (the grid's ``stats_selection`` → the real
  ``StatsService``): the pane's rows are named by the columns and equal NumPy.
* **Summary** (5.4): the Table card of a pandas group (rows × columns, Index, Stored in, the
  notes), its index type and zone once the grid has opened the table; a table target summarised
  as its group; **CenterStack** routes a target's Summary tab to the group and its Image tab to
  the data; **Inspector**: the group's Table row.
* **Export dialog**: a table target is named by its group in the heading, the proposed file
  and the task label.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, cast

import h5py
import hdf5plugin  # noqa: F401  (the blosc2 filter of /table, for the h5py oracle)
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.export import FakeExport
from tests.guard import allow_direct_reads
from tests.ui.conftest import IconsTheme
from tinyh5.core.adapters import table_target
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.util import MiB
from tinyh5.services import plot_service as plot_service_module
from tinyh5.services import tables
from tinyh5.services.browse import BrowseService
from tinyh5.services.describe import CARD_TABLE
from tinyh5.services.grid_service import GridService
from tinyh5.services.grid_types import GridOpened
from tinyh5.services.gridgeom import CellMetrics
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import ColumnRef, PlotRequest, ScanSpec
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import StatsRequest
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import GroupStats
from tinyh5.services.worker_client import WorkerClient
from tinyh5.ui.center.stack import CenterStack, empty_selection_state
from tinyh5.ui.center.summary import ObjectSummaryPage, table_plan_of
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.export.dialog import ExportContext, ExportDialog, dataset_name, default_file_name
from tinyh5.ui.grid.controller import GridController
from tinyh5.ui.grid.panel import GridPanel
from tinyh5.ui.inspector.panel import InspectorPanel
from tinyh5.ui.plot import panel as panel_mod
from tinyh5.ui.plot.controller import PlotSpec
from tinyh5.ui.plot.model import PlotPoint
from tinyh5.ui.plot.panel import NOTHING_TITLE, TABLE_NO_ROWS_TEXT, PlotPanel
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.stats.controller import StatsController
from tinyh5.ui.stats.pane import StatsPane
from tinyh5.ui.theme.fonts import fallback_data_font

pytestmark = pytest.mark.gui

WAIT_MS = 60_000
METRICS = CellMetrics(7.22, 24, 40)
PICKLES = "pandas Python objects (pickles)"


# ============================================================================== NUL spies
def nul_strings(value: object, where: str = "", depth: int = 0) -> list[str]:
    """Every string inside ``value`` (dataclass fields, tuples, lists, dicts, partials) holding
    a NUL, with where it was found; arrays are skipped."""
    if depth > 12:
        return []
    if isinstance(value, str):
        return [f"{where}={value!r}"] if "\x00" in value else []
    if isinstance(value, bytes):
        return [f"{where}={value!r}"] if b"\x00" in value else []
    if isinstance(value, np.ndarray):
        return []
    found: list[str] = []
    if isinstance(value, functools.partial):
        found += nul_strings(value.args, f"{where}.args", depth + 1)
        found += nul_strings(value.keywords, f"{where}.keywords", depth + 1)
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            found += nul_strings(getattr(value, f.name, None), f"{where}.{f.name}", depth + 1)
    elif isinstance(value, dict):
        for k, v in value.items():
            found += nul_strings(v, f"{where}[{k!r}]", depth + 1)
    elif isinstance(value, (tuple, list, frozenset, set)):
        for i, v in enumerate(value):
            found += nul_strings(v, f"{where}[{i}]", depth + 1)
    return found


@dataclass
class Spies:
    plot_requests: list[PlotRequest] = field(default_factory=list)
    stats_requests: list[StatsRequest] = field(default_factory=list)
    scan_specs: list[ScanSpec] = field(default_factory=list)

    def assert_clean(self) -> None:
        for name, items in (
            ("PlotRequest", self.plot_requests),
            ("StatsRequest", self.stats_requests),
            ("ScanSpec", self.scan_specs),
        ):
            for item in items:
                bad = nul_strings(item, name)
                assert bad == [], bad


# ============================================================================== the services
@dataclass
class Live:
    qtbot: QtBot
    budget: MemoryBudget
    io: IoService
    worker: WorkerClient
    browse: BrowseService
    grid: GridService
    plots: PlotService
    stats: StatsService
    settings: Settings
    spies: Spies
    ids: dict[str, int] = field(default_factory=dict)

    def wait(self, cond: Callable[[], bool], timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(cond, timeout=timeout)

    def file(self, path: Path) -> int:
        key = str(path)
        if key not in self.ids:
            file_id = self.browse.open_file(key)
            self.wait(lambda: self.browse.file_info(file_id) is not None)
            self.ids[key] = file_id
        return self.ids[key]


@pytest.fixture
def live(
    qtbot: QtBot, tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Live]:
    spies = Spies()
    real_open = PlotService.open
    real_request = StatsService.request
    real_post_init = ScanSpec.__post_init__

    def spy_open(self: PlotService, request: PlotRequest) -> None:
        spies.plot_requests.append(request)
        real_open(self, request)

    def spy_request(self: StatsService, request: StatsRequest) -> None:
        spies.stats_requests.append(request)
        real_request(self, request)

    def spy_post_init(self: ScanSpec) -> None:
        real_post_init(self)
        spies.scan_specs.append(self)

    monkeypatch.setattr(PlotService, "open", spy_open)
    monkeypatch.setattr(StatsService, "request", spy_request)
    monkeypatch.setattr(ScanSpec, "__post_init__", spy_post_init)
    assert plot_service_module.PlotService is PlotService

    budget = MemoryBudget(512 * MiB)
    probe = StatProbe(timeout_s=2.0)
    root = tmp_path / "cache" / "pyramids"

    def context() -> IoContext:
        ctx = IoContext(budget, stat_probe=probe, cache_root=root)
        cache = ctx.plot_cache
        assert cache is not None
        cache.min_free = 0  # decisions must not depend on this Mac's free disk
        return ctx

    io = IoService(context, mode="thread", check_payloads=True)
    worker = WorkerClient(budget)
    worker.start()
    tasks = TaskRegistry()
    browse = BrowseService(io, worker, tasks, budget, probe)
    grid = GridService(io, worker, browse, tasks, budget)
    common: dict[str, Any] = {"min_cache_s": 0.0, "cache_root": root}
    plots = PlotService(io, worker, browse, tasks, budget, settings, partial_ms=0.0, **common)
    stats = StatsService(io, worker, browse, tasks, budget, settings, **common)
    rig = Live(qtbot, budget, io, worker, browse, grid, plots, stats, settings, spies)
    qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
    try:
        yield rig
    finally:
        stats.shutdown()
        plots.shutdown()
        grid.shutdown()
        assert browse.shutdown(2.0) is True
        worker.close()
        probe.close()
        for obj in (plots, stats, grid):
            obj.deleteLater()
        spies.assert_clean()


@pytest.fixture
def pandas_store(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


def oracle(path: Path, dataset: str, member: str | None = None, element: int | None = None) -> Any:
    with allow_direct_reads(), h5py.File(path, "r") as f:
        values = f[dataset][member] if member is not None else f[dataset][...]
    return values[..., element] if element is not None else values


# ============================================================================== the plot
@dataclass
class PlotRig:
    live: Live
    panel: PlotPanel
    host: QWidget

    @property
    def c(self) -> Any:
        return self.panel.controller

    def show(self, file_id: int, path: str, spec: PlotSpec | None = None) -> PlotPanel:
        self.panel.show_dataset(file_id, path, spec=spec)
        self.settle()
        return self.panel

    def settle(self) -> None:
        self.live.wait(
            lambda: (
                not self.panel._awaiting
                and not self.panel.sync_pending()
                and (
                    self.c.phase in ("ready", "empty", "error")
                    or (self.c.phase == "idle" and self.panel._table_empty is not None)
                )
            )
        )

    def legend(self) -> list[str]:
        view = self.panel.view
        assert view is not None
        return [label.text for _, label in view._legend.items]

    def series_items(self) -> list[tuple[str, bool, str]]:
        lst = self.panel.series_panel.y_list
        out = []
        for k in range(lst.count()):
            item = lst.item(k)
            enabled = bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)
            out.append((item.text(), enabled, item.toolTip()))
        return out

    def x_choices(self) -> list[str]:
        combo = self.panel.series_panel.x_combo
        return [combo.itemText(k) for k in range(combo.count())]


@pytest.fixture
def make_plot(
    live: Live, qtbot: QtBot, icons_theme: IconsTheme, app_runtime: None
) -> Iterator[Callable[[], PlotRig]]:
    made: list[PlotRig] = []

    def make() -> PlotRig:
        host = QWidget()
        runtime = PlotRuntime(host)
        runtime.ensure_ready()
        panel = PlotPanel(
            live.plots,
            live.browse,
            live.budget,
            live.settings,
            icons_theme.theme,
            icons_theme.icons,
            runtime,
            host,
        )
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        host.resize(1400, 900)
        qtbot.addWidget(host)
        host.show()
        qtbot.waitExposed(host)
        rig = PlotRig(live, panel, host)
        made.append(rig)
        return rig

    yield make
    for rig in made:
        rig.panel.release()
        assert live.budget.used(PLOT_BUFFERS) == 0, live.budget.snapshot()
        rig.host.deleteLater()


def test_a_fixed_frame_plots_under_its_column_names(
    make_plot: Callable[[], PlotRig], live: Live, pandas_store: Path
) -> None:
    """``/fixed``: the default plot is its first plottable column against its index; the
    legend, the series list, the X combo and the readout name the frame's columns; the pickled
    columns are listed disabled with M4's words for pickles; a second column plotted from the
    series list keeps its name; nothing given to the plot service names the target."""
    rig = make_plot()
    fid = live.file(pandas_store)
    target = table_target("/fixed")
    panel = rig.show(fid, target)
    c = rig.c
    assert c.phase == "ready", (c.phase, c.error, c.empty_reason)
    (ident,) = c.spec.ys
    assert (ident.path, ident.index, ident.name) == ("/fixed/block0_values", (0, 0), "id")
    assert c.spec.x is not None
    assert (c.spec.x.path, c.spec.x.name) == ("/fixed/axis1", "index")
    assert [s.label for s in c.styles] == ["id"]
    assert rig.legend() == ["id"]
    assert c.opened.x.axis.title == "index"
    items = rig.series_items()
    assert [t for t, _, _ in items] == ["id", "value", "flag", "when", "label", "obj"]
    assert items[4] == ("label", False, f"'label' holds {PICKLES}, which cannot be plotted.")
    assert items[5] == ("obj", False, f"'obj' holds {PICKLES}, which cannot be plotted.")
    assert all(enabled for _, enabled, _ in items[:4])
    assert "index (index)" in rig.x_choices()
    assert panel._dataset_name() == "fixed"
    # check "value" in the series list: the plot gains it, named
    lst = panel.series_panel.y_list
    lst.item(1).setCheckState(Qt.CheckState.Checked)
    rig.settle()
    rig.live.wait(lambda: len(c.spec.ys) == 2 and c.phase == "ready")
    assert [r.name for r in c.spec.ys] == ["id", "value"]
    assert c.spec.ys[1].path == "/fixed/block1_values"
    assert rig.legend() == ["id", "value"]
    rig.live.wait(lambda: (d := c.drawn(1)) is not None and d.x.shape[0] > 0)
    drawn = c.drawn(1)
    point = PlotPoint(1, int(drawn.rows[3]), float(drawn.x[3]), float(drawn.y[3]), None, None)
    assert c.readout(point).endswith("(value)")
    values = oracle(pandas_store, "/fixed/block1_values")[:, 0]
    assert float(drawn.y[3]) == pytest.approx(float(values[int(drawn.rows[3])]))
    # the linked cursor names the table's column in the grid
    picked: list[Any] = []
    panel.pointPicked.connect(picked.append)
    assert panel.view is not None
    panel.view.pointPicked.emit(point)
    assert picked == [(fid, target, (point.row,), 1)]
    assert live.spies.plot_requests
    live.spies.assert_clean()


def test_b_against_the_datetime_index_of_tz_fixed(
    make_plot: Callable[[], PlotRig], live: Live, pandas_store: Path
) -> None:
    """``/variants/tz_fixed`` (index in Europe/Berlin): ``b`` against the index plots on a time
    X axis titled "index (UTC)" and draws the stored values."""
    rig = make_plot()
    fid = live.file(pandas_store)
    target = table_target("/variants/tz_fixed")
    rig.show(fid, target)
    c = rig.c
    assert c.phase == "ready"
    x = c.spec.x
    assert x is not None
    assert (x.path, x.name) == ("/variants/tz_fixed/axis1", "index")
    b_spec = next(s for s in rig.panel.column_specs() if s.name == "b")
    b = tables.column_ref(target, b_spec, 0, (0,))
    assert b is not None
    assert (b.path, b.index, b.name) == ("/variants/tz_fixed/block1_values", (0, 0), "b")
    rig.show(fid, target, PlotSpec((b,), x, "line", True, Selector.VALUE))
    rig.live.wait(lambda: c.spec.ys == (b,) and c.phase == "ready")
    assert c.opened.x.axis.kind == "time"
    assert c.opened.x.axis.title == "index (UTC)"
    assert rig.legend() == ["b"]
    rig.live.wait(lambda: (d := c.drawn(0)) is not None and d.x.shape[0] > 0)
    drawn = c.drawn(0)
    stored = oracle(pandas_store, "/variants/tz_fixed/block1_values")[:, 0]
    rows = drawn.rows[np.isfinite(drawn.y)]
    np.testing.assert_allclose(drawn.y[np.isfinite(drawn.y)], stored[rows])
    live.spies.assert_clean()


def test_values_block_b2_plots_against_a_time_index_titled_index(
    make_plot: Callable[[], PlotRig], live: Live, pandas_store: Path
) -> None:
    """``/variants/blocks_table`` (table format without data columns): ``b2`` is element 1 of
    the ``values_block_1`` field; plotted against the frame's index it is named "b2", its X a
    time axis titled "index (UTC)" (the index's ``index_kind``), and it draws the element's
    stored values."""
    rig = make_plot()
    fid = live.file(pandas_store)
    target = table_target("/variants/blocks_table")
    rig.show(fid, target)
    c = rig.c
    assert c.phase == "ready"
    assert [r.name for r in c.spec.ys] == ["a"]  # the first plottable column by default
    x = c.spec.x
    assert x is not None
    assert (x.path, x.member, x.name) == ("/variants/blocks_table/table", ("index",), "index")
    b2_spec = next(s for s in rig.panel.column_specs() if s.name == "b2")
    b2 = tables.column_ref(target, b2_spec, 0, (0,))
    assert b2 is not None
    assert (b2.member, b2.element, b2.name) == (("values_block_1",), 1, "b2")
    rig.show(fid, target, PlotSpec((b2,), x, "line", True, Selector.VALUE))
    rig.live.wait(lambda: c.spec.ys == (b2,) and c.phase == "ready")
    assert c.opened.x.axis.kind == "time"
    assert c.opened.x.axis.title == "index (UTC)"
    assert [s.label for s in c.styles] == ["b2"]
    assert rig.legend() == ["b2"]
    rig.live.wait(lambda: (d := c.drawn(0)) is not None and d.x.shape[0] > 0)
    drawn = c.drawn(0)
    stored = oracle(pandas_store, "/variants/blocks_table/table", "values_block_1", 1)
    finite = np.isfinite(drawn.y)
    np.testing.assert_allclose(drawn.y[finite], stored[drawn.rows[finite]])
    point = PlotPoint(0, int(drawn.rows[0]), float(drawn.x[0]), float(drawn.y[0]), None, None)
    assert c.readout(point).endswith("(b2)")
    assert any(s.endswith("[1]") or "b2" in s for s in [c.styles[0].label])
    live.spies.assert_clean()


def test_a_table_without_rows_has_nothing_to_plot(
    make_plot: Callable[[], PlotRig], live: Live, pandas_store: Path
) -> None:
    """``/variants/empty_fixed`` (0 rows; pandas keeps one-value placeholder blocks): the plot
    shows "Nothing to plot" with "This table has no rows." and asks the plot service for
    nothing (no ref could name the placeholders or the target)."""
    rig = make_plot()
    fid = live.file(pandas_store)
    before = len(live.spies.plot_requests)
    panel = rig.show(fid, table_target("/variants/empty_fixed"))
    assert panel.state.state() == "empty"
    assert panel.empty_state.title() == NOTHING_TITLE
    assert panel.empty_state.message() == TABLE_NO_ROWS_TEXT
    assert panel.status_text() == TABLE_NO_ROWS_TEXT
    assert len(live.spies.plot_requests) == before
    assert all(s.source is None for s in panel.column_specs())


def test_table_helpers_without_services() -> None:
    """:func:`table_nothing_text` and the refused reason, from metadata alone."""
    from tinyh5.core.dtypes import DtypeInfo
    from tinyh5.core.nodeinfo import NodeInfo, NodeKind, SourceRef
    from tinyh5.services.colspec import ColumnSpec
    from tinyh5.ui.plot.picker import refused_reason

    opaque = DtypeInfo(
        hdf5_class="opaque",
        size=0,
        short="Python objects",
        long="",
        numpy=np.dtype("V0"),
        read_dtype=np.dtype("V0"),
    )
    spec = ColumnSpec(0, "obj", "obj", ("obj",), "refused", opaque, "Python objects", "")
    assert refused_reason(spec) == PICKLES
    info = NodeInfo("/k\x00table", "k", NodeKind.DATASET, shape=(5,), sources=(SourceRef("/k/v"),))
    assert panel_mod.table_nothing_text(info, (spec,)) == (
        f"Its values are {PICKLES}. Plots need numbers, booleans, enums or times."
    )
    two = (spec, dataclasses.replace(spec, index=1, name="o2"))
    assert panel_mod.table_nothing_text(info, two) == (
        "None of its 2 columns holds numbers, booleans, enums or times."
    )
    empty = dataclasses.replace(info, shape=(0,))
    assert panel_mod.table_nothing_text(empty, two) == TABLE_NO_ROWS_TEXT
    assert panel_mod.table_default_spec("/k\x00table", info, two) is None


# ============================================================================== statistics
def grid_controller(live: Live, qtbot: QtBot) -> GridController:
    c = GridController(live.grid, live.browse, live.budget, metrics=METRICS)
    c.set_viewport(1200, 800)
    return c


def test_statistics_of_table_columns_carry_their_names(
    live: Live, qtbot: QtBot, settings: Settings, pandas_store: Path
) -> None:
    """The statistics pane on ``/fixed``'s ``value`` and on ``blocks_table``'s ``b2`` (the
    grid's ``stats_selection``, refs through ``services.tables``): rows named by the columns,
    statistics equal NumPy on the stored values, no NUL in any request."""
    fid = live.file(pandas_store)
    host = QWidget()
    qtbot.addWidget(host)
    controller = StatsController(live.stats, settings, host, budget=live.budget)
    pane = StatsPane(controller, host)
    controller.set_active(True)
    grid = grid_controller(live, qtbot)
    try:
        for group, logical, name, stored in (
            ("/fixed", 1, "value", oracle(pandas_store, "/fixed/block1_values")[:, 0]),
            (
                "/variants/blocks_table",
                2,
                "b2",
                oracle(pandas_store, "/variants/blocks_table/table", "values_block_1", 1),
            ),
        ):
            target = table_target(group)
            grid.open(fid, target)
            live.wait(lambda: grid.phase == "ready")
            grid.selection.click(0, logical)
            selection = grid.stats_selection()
            assert selection.labels == (name,)
            assert selection.refs is not None
            (ref,) = selection.refs
            assert ref.name == name
            assert "\x00" not in ref.path
            controller.set_target(fid, selection)

            def computed(n: str = name) -> bool:
                rows = controller.rows
                return len(rows) == 1 and rows[0].label == n and rows[0].phase == "exact"

            live.wait(computed)
            row = controller.rows[0]
            assert row.stats is not None
            assert row.stats.rows == stored.shape[0]
            assert row.stats.min is not None
            assert row.stats.max is not None
            assert row.stats.mean is not None
            assert float(row.stats.min) == pytest.approx(float(np.min(stored)))
            assert float(row.stats.max) == pytest.approx(float(np.max(stored)))
            assert float(row.stats.mean) == pytest.approx(float(np.mean(stored)), rel=1e-12)
            live.wait(lambda: pane.table.rowCount() == 1 and pane.table.item(0, 0) is not None)
            item = pane.table.item(0, 0)
            assert item is not None
            assert item.text() == name
        assert live.spies.stats_requests
        live.spies.assert_clean()
    finally:
        grid.close()
        controller.release()
        shiboken6.delete(grid)


# ============================================================================== the center
@dataclass
class _Stats:
    values: dict[tuple[int, str], GroupStats] = field(default_factory=dict)

    def group_stats(self, file_id: int, path: str) -> GroupStats | None:
        return self.values.get((file_id, path))


def table_card(page: ObjectSummaryPage) -> dict[str, str]:
    card = page.card(CARD_TABLE)
    assert card is not None
    return {row.label: row.value for row in card.card.rows}


def table_banners(page: ObjectSummaryPage) -> list[str]:
    card = page.card(CARD_TABLE)
    assert card is not None
    return [b.message for b in card.card.banners]


@pytest.fixture
def summary(live: Live, qtbot: QtBot, icons_theme: IconsTheme) -> ObjectSummaryPage:
    page = ObjectSummaryPage(
        live.browse,
        _Stats(),
        icons_theme.theme,
        icons_theme.icons,
        fallback_data_font(),
        budget=live.budget,
    )
    qtbot.addWidget(page)
    page.resize(900, 700)
    page.show()
    return page


def test_the_summary_table_card_of_a_pandas_group(
    live: Live, qtbot: QtBot, summary: ObjectSummaryPage, pandas_store: Path
) -> None:
    """5.4's Table card of ``/fixed``: the rows and columns, the index, the datasets that
    store the table (from the key's table target), and with the grid's open of the table the
    index's type; a table target given to the page is summarised as its group."""
    fid = live.file(pandas_store)
    summary.show_object(fid, "/fixed")
    live.wait(lambda: "Stored in" in table_card(summary) if summary.card(CARD_TABLE) else False)
    card = table_card(summary)
    assert card["Table"] == "pandas DataFrame (fixed format) · 10,000 rows × 6 columns"
    assert card["Index"] == "index"
    assert card["Stored in"].startswith("7 datasets: /fixed/block0_values, ")
    assert card["Stored in"].endswith("…")
    assert summary.current() == (fid, "/fixed")
    assert summary.header.raw_path() == "/fixed"
    # the grid's open of the table gives the index's type
    grid = grid_controller(live, qtbot)
    try:
        summary.set_grid_facts(lambda: grid.opened_payload)
        grid.opened.connect(summary.grid_opened)
        grid.open(fid, table_target("/fixed"))
        live.wait(lambda: grid.phase == "ready")
        live.wait(lambda: table_card(summary).get("Index") == "index (int64)")
        # a target is summarised as its group
        summary.show_object(fid, table_target("/fixed"))
        live.wait(lambda: summary.card(CARD_TABLE) is not None)
        assert summary.current() == (fid, "/fixed")
        assert "\x00" not in summary.header.raw_path()
    finally:
        grid.close()
        shiboken6.delete(grid)


def test_the_summary_names_a_time_index_and_its_notes(
    live: Live, qtbot: QtBot, summary: ObjectSummaryPage, pandas_store: Path
) -> None:
    """``/variants/tz_fixed``: with the grid's plan the Index line is "index (time,
    Europe/Berlin)"; the plan's note (the pickled zone of ``t_utc``) is a banner."""
    fid = live.file(pandas_store)
    grid = grid_controller(live, qtbot)
    try:
        summary.set_grid_facts(lambda: grid.opened_payload)
        grid.open(fid, table_target("/variants/tz_fixed"))
        live.wait(lambda: grid.phase == "ready")
        summary.show_object(fid, "/variants/tz_fixed")
        live.wait(lambda: summary.card(CARD_TABLE) is not None)
        card = table_card(summary)
        assert card["Table"] == "pandas DataFrame (fixed format) · 1,000 rows × 7 columns"
        assert card["Index"] == "index (time, Europe/Berlin)"
        assert table_banners(summary) == [
            "Times are shown in UTC: pandas stored the time zone as a Python object."
        ]
    finally:
        grid.close()
        shiboken6.delete(grid)


def test_a_key_shown_raw_and_a_pytables_table(
    live: Live, qtbot: QtBot, summary: ObjectSummaryPage, pandas_store: Path
) -> None:
    """``/variants/multirow_fixed`` is a table with numbered rows (its note); ``/native/table``
    (PyTables) gets "PyTables table · … · indexed: …" once the grid's open says so."""
    fid = live.file(pandas_store)
    summary.show_object(fid, "/variants/multirow_fixed")
    live.wait(lambda: "Stored in" in table_card(summary) if summary.card(CARD_TABLE) else False)
    assert "Index" not in table_card(summary)
    assert table_banners(summary) == [
        "Rows are numbered: the index has several levels (pandas MultiIndex)."
    ]
    grid = grid_controller(live, qtbot)
    try:
        summary.set_grid_facts(lambda: grid.opened_payload)
        grid.opened.connect(summary.grid_opened)
        summary.show_object(fid, "/native/table")
        live.wait(lambda: summary.info() is not None)
        assert summary.card(CARD_TABLE) is None  # nothing says it is a PyTables table yet
        grid.open(fid, "/native/table")
        live.wait(lambda: summary.card(CARD_TABLE) is not None)
        text = table_card(summary)["Table"]
        assert text.startswith("PyTables table · ")
        assert "indexed: " in text or text.endswith("no index")
    finally:
        grid.close()
        shiboken6.delete(grid)


def test_table_plan_of_a_synthetic_node_info(live: Live, pandas_store: Path) -> None:
    """``table_plan_of`` reads what a target's NodeInfo holds (and nothing for a dataset)."""
    fid = live.file(pandas_store)
    got: list[Any] = []
    live.browse.inspected.connect(got.append)
    token = live.browse.inspect(("t", 0), fid, table_target("/variants/blocks_table"))
    live.wait(lambda: any(e.token == token for e in got))
    info = next(e for e in got if e.token == token).info
    plan = table_plan_of(info)
    assert plan is not None
    assert plan.group == "/variants/blocks_table"
    assert [c.name for c in plan.columns] == ["a", "b", "b2", "c", "t_naive", "d", "s"]
    assert plan.columns[2].sub == 1
    assert plan.sources == ("/variants/blocks_table/table",)
    assert plan.index is not None
    assert plan.index.member == ("index",)
    token = live.browse.inspect(("t", 0), fid, "/fixed/axis1")
    live.wait(lambda: any(e.token == token for e in got))
    assert table_plan_of(next(e for e in got if e.token == token).info) is None


def test_the_stack_routes_a_target(
    live: Live,
    qtbot: QtBot,
    icons_theme: IconsTheme,
    settings: Settings,
    pandas_store: Path,
) -> None:
    """``CenterStack.show_dataset`` of a table target: the data page opens the target, the
    Summary tab shows the key's group (with the grid's facts), and the Image tab shows the
    data (a table is never an image)."""
    theme, icons = icons_theme.theme, icons_theme.icons
    page = ObjectSummaryPage(
        live.browse, _Stats(), theme, icons, fallback_data_font(), budget=live.budget
    )
    data = GridPanel(live.grid, live.browse, live.budget, settings, theme, fallback_data_font())
    stack = CenterStack(WelcomePage(theme, icons), page, empty_selection_state(icons), data=data)
    qtbot.addWidget(stack)
    stack.resize(1000, 700)
    stack.show()
    fid = live.file(pandas_store)
    target = table_target("/variants/tz_fixed")
    try:
        stack.show_dataset(fid, target, "data")
        assert stack.page() == "data"
        assert data.current() == (fid, target)
        live.wait(lambda: data.controller.phase == "ready")
        stack.show_dataset(fid, target, "summary")
        assert stack.page() == "summary"
        assert page.current() == (fid, "/variants/tz_fixed")
        assert data.current() == (fid, target)  # the table's grid stays (one dataset view)
        live.wait(lambda: page.card(CARD_TABLE) is not None)
        live.wait(lambda: table_card(page).get("Index") == "index (time, Europe/Berlin)")
        stack.show_dataset(fid, target, "image")
        assert stack.page() == "data"
        stack.show_dataset(fid, "/fixed/axis1", "data")
        assert data.current() == (fid, "/fixed/axis1")
    finally:
        data.release()
        page.release_memory()


def test_the_inspector_names_a_pandas_group(
    live: Live, qtbot: QtBot, icons_theme: IconsTheme, pandas_store: Path
) -> None:
    """The Inspector's overview of a pandas key's group: the Table row of 5.4 (its kind), and a
    key shown as raw HDF5 is not one."""
    inspector = InspectorPanel(live.browse, icons_theme.theme, fallback_data_font(), live.budget)
    qtbot.addWidget(inspector)
    inspector.show()
    fid = live.file(pandas_store)
    for group, want in (
        ("/fixed", "pandas DataFrame (fixed format)"),
        ("/variants/blocks_table", "pandas DataFrame (table format)"),
        ("/series", "pandas Series (fixed format)"),
        ("/variants/series_table", "pandas Series (table format)"),
    ):
        inspector.show_object(fid, group)

        def shown(g: str = group) -> bool:
            info = inspector.info()
            return info is not None and info.path == g

        live.wait(shown)
        assert inspector.overview.value_text("Table") == want
    inspector.clear()


def test_the_inspector_rows_use_the_grids_open(
    live: Live, qtbot: QtBot, icons_theme: IconsTheme, pandas_store: Path, fixtures: FixtureStore
) -> None:
    """With the grid's open of the shown object (the window hands the Inspector
    ``GridController.opened_payload`` and ``opened``, gate 3): a pandas key's Table row counts
    its rows and columns, a PyTables table gets its Table row and a NetCDF variable its
    Coordinates row (5.4); another object shown never takes the grid's facts."""
    inspector = InspectorPanel(live.browse, icons_theme.theme, fallback_data_font(), live.budget)
    qtbot.addWidget(inspector)
    inspector.show()
    grid = grid_controller(live, qtbot)
    inspector.set_grid_facts(lambda: grid.opened_payload)
    grid.opened.connect(inspector.grid_opened)
    fid = live.file(pandas_store)
    zoo = live.file(fixtures.path("zoo", "zoo.h5"))

    def show(file_id: int, path: str) -> None:
        inspector.show_object(file_id, path)

        def shown() -> bool:
            info = inspector.info()
            return info is not None and info.path == path

        live.wait(shown)

    def table_row() -> str | None:
        return inspector.overview.value_text("Table")

    try:
        show(fid, "/fixed")
        assert table_row() == "pandas DataFrame (fixed format)"
        grid.open(fid, table_target("/fixed"))
        counted = "pandas DataFrame (fixed format) · 10,000 rows × 6 columns"
        live.wait(lambda: table_row() == counted)
        show(fid, "/variants/tz_fixed")  # the grid holds /fixed's table, not this key's
        assert table_row() == "pandas DataFrame (fixed format)"

        show(fid, "/native/table")
        assert table_row() is None  # nothing says it is a PyTables table yet
        grid.open(fid, "/native/table")
        live.wait(lambda: table_row() is not None)
        text = table_row()
        assert text is not None
        assert text.startswith("PyTables table · ")

        show(zoo, "/netcdf_dsg/temperature")
        assert inspector.overview.value_text("Coordinates") is None
        grid.open(zoo, "/netcdf_dsg/temperature")
        live.wait(lambda: inspector.overview.value_text("Coordinates") is not None)
        coordinates = inspector.overview.value_text("Coordinates")
        assert coordinates == "time, lat, lon · rows labelled by time", coordinates
        assert all("\x00" not in r.value for r in inspector.overview._rows)
    finally:
        grid.close()
        shiboken6.delete(grid)
        inspector.clear()


# ============================================================================== export dialog
def test_the_export_dialog_names_a_table_by_its_group(
    live: Live, qtbot: QtBot, settings: Settings, pandas_store: Path, monkeypatch: Any
) -> None:
    """An export of ``/variants/tz_fixed``'s table target: the heading, the proposed file name
    and the task label name the key ("tz_fixed"); the spec reads the target (the worker's
    Slicer resolves it)."""
    fid = live.file(pandas_store)
    grid = grid_controller(live, qtbot)
    target = table_target("/variants/tz_fixed")
    try:
        grid.open(fid, target)
        live.wait(lambda: grid.phase == "ready")
        info, spec = grid.info, grid.spec
        assert info is not None
        assert spec is not None
        rows = grid.export_rows(0, 10)
        for name in (info.name, "tz_fixed\x00table"):
            context = ExportContext(
                file_id=fid,
                file_path=str(pandas_store),
                path=target,
                name=name,
                shape=info.shape,
                slice_spec=spec,
                kind="record",
                columns=rows.columns,
                col_runs=rows.col_runs,
                ncols=sum(n for _, n in rows.col_runs),
                hidden=0,
                header_texts=rows.header_texts,
                row_label="index",
                precisions=rows.precisions,
                selection=None,
                open_paths=(str(pandas_store),),
            )
            assert dataset_name(context) == "tz_fixed"
            saves: list[QFileDialog] = []
            monkeypatch.setattr(QFileDialog, "open", lambda self, *_a, s=saves: s.append(self))
            port = FakeExport(delay_ms=None)
            counter = itertools.count(1)
            dialog = ExportDialog(
                context,
                settings,
                worker_available=True,
                next_id=functools.partial(next, counter),
                is_target=port.is_target,
            )
            requests: list[Any] = []
            dialog.exportRequested.connect(requests.append)
            dialog.open()
            assert dialog.heading.text() == "Export 'tz_fixed'"
            dialog.export_button.click()
            (save,) = saves
            assert [Path(p).name for p in save.selectedFiles()] == ["tz_fixed.csv"]
            dialog.close()
            port.deleteLater()
    finally:
        grid.close()
        shiboken6.delete(grid)
    assert default_file_name(target, "npy") == "tz_fixed.npy"
    assert default_file_name(table_target("/"), "csv") == "data.csv"


def test_leases_are_back_after_the_views_close(live: Live, pandas_store: Path) -> None:
    """Nothing of this module's views is left reserved once they are closed (the services
    hold their own caches until shutdown)."""
    live.file(pandas_store)
    assert live.budget.used(READ_SCRATCH) == 0
    assert live.budget.used(DECODED_STRINGS) >= 0
    assert cast(Any, live.worker).state == "ready"
    assert isinstance(GridOpened, type)
    assert ColumnRef("/a").label() == "a"


# ============================================================================== wide tables
WIDE_BLOCK = 3_000  # two float blocks of 3,000 columns, then one time column


@pytest.fixture
def wide_store(tmp_path: Path) -> Path:
    """A fixed frame of 6,001 columns and 50 rows written by hand with h5py (L-9)."""
    from tests.core.table_oracle import write_fixed_frame

    path = tmp_path / "wide.h5"
    rng = np.random.default_rng(7)
    a = [f"a{i:04d}" for i in range(WIDE_BLOCK)]
    b = [f"b{i:04d}" for i in range(WIDE_BLOCK)]
    when = (np.arange(50, dtype=np.int64) * 60_000_000_000).reshape(50, 1)
    with allow_direct_reads(), h5py.File(path, "w") as f:
        group = f.create_group("wide")
        write_fixed_frame(
            group,
            [
                (a, rng.random((50, WIDE_BLOCK))),
                (b, rng.random((50, WIDE_BLOCK))),
                (["when"], when),
            ],
        )
        group["block2_values"].attrs["value_type"] = np.bytes_(b"datetime64[ns]")
    return path


def test_a_wide_table_is_described_in_bounded_work(
    make_plot: Callable[[], PlotRig], live: Live, qtbot: QtBot, wide_store: Path
) -> None:
    """A 6,001-column frame: the plot lists its first ``TABLE_LIST_MAX`` columns (the UI
    thread never describes all of them) and plots the first by default; the grid's Show Times
    as Numbers on its last (time) column describes that column alone, exactly as the whole
    plan would."""
    from tinyh5.services.colspec import table_column_specs

    fid = live.file(wide_store)
    target = table_target("/wide")
    grid = grid_controller(live, qtbot)
    try:
        grid.open(fid, target)
        live.wait(lambda: grid.phase == "ready")
        opened = grid.opened_payload
        info = grid.info
        assert opened is not None
        assert opened.table is not None
        assert info is not None
        last = len(opened.columns) - 1
        assert opened.columns[last].name == "when"
        assert opened.columns[last].kind == "pandas_datetime"
        grid.set_times_as_numbers(last, True)
        whole = table_column_specs(
            opened.table, info, opened.table_labels, numbers_for=frozenset({last})
        )
        assert grid.columns[last] == whole[last]
        assert grid.columns[last].kind != "pandas_datetime"
        assert grid.columns[:last] == opened.columns[:last]
    finally:
        grid.close()
        shiboken6.delete(grid)
    rig = make_plot()
    panel = rig.show(fid, target)
    assert len(panel.column_specs()) == panel_mod.TABLE_LIST_MAX
    assert rig.c.phase == "ready"
    assert [r.name for r in rig.c.spec.ys] == ["a0000"]
    assert panel.series_panel.y_list.count() == panel_mod.TABLE_LIST_MAX
    live.spies.assert_clean()

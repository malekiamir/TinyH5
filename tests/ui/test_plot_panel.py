"""``PlotPanel`` (contract 4.4.11, 4.6, 8.2): a harness of the panel with the real
``PlotService``, ``BrowseService`` and worker process at 512 MiB (no ``MainWindow``).

* the states of 4.6 with their exact strings on ci fixtures: null, zero-size, scalar, one value
  (a 1 × N matrix column), text values (``vlen_utf8``), a compound of strings, the ``/vds``
  banner, the ``/bigchunk_2g`` raise offer (``memory_ceiling_bytes`` patched), the unavailable
  filter of ``bad_filter.h5:/gz``, the worker unavailable (flow E and the histogram state), a
  worker killed during the ``/series_1e9`` scan, "Cannot show plots" with a failing runtime;
* the loading state until ``PlotRuntime.ready``; the "Approximate" chip outside the scene;
* the defaults of 5.2 (compound field, row-dimension scale as X), the saved state, the series
  panel, Add Dataset (and its length mismatch), the linked cursor, the row marker, Copy;
* Show Data Below Plot's host and its splitter sizes;
* exports: PNG (2400 × 1600 for a 1200 × 800 plot, PNG magic bytes [CR3]), SVG (parses, paths,
  no "nan"; a density SVG merged to at most 131,072 bins with its notice), CSV (one line per
  drawn point) [TS16]; a scatter SVG above 10,000 points refused; failed exports;
* ``release()`` returns ``plot_buffers`` and ``decoded_strings`` to their values before the
  dataset was shown.
"""

from __future__ import annotations

import gc
import json
import logging
import re
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import psutil
import pytest
import shiboken6
from PySide6.QtCore import QThread
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import QFileDialog, QVBoxLayout, QWidget
from pytestqt.exceptions import TimeoutError as QtTimeoutError
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.timing import ui_limit
from tests.ui import plotdriver
from tests.ui.conftest import IconsTheme, kill_now
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.util import GiB, MiB
from tinyh5.services.io_context import IoContext
from tinyh5.services.plot_jobs import vds_missing_text
from tinyh5.services.plot_service import PlotService
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.settings import Settings
from tinyh5.ui import errors
from tinyh5.ui.plot import panel as panel_mod
from tinyh5.ui.plot.controller import (
    NOTICE_RAISE_HELD,
    NOTICE_READ_FAILURE,
    NOTICE_WORKER_CRASHED,
    PlotSpec,
)
from tinyh5.ui.plot.model import PlotPoint
from tinyh5.ui.plot.panel import PlotPanel
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.theme.tokens import DARK

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
NULL = "This dataset has a null dataspace: a type and attributes, no values."
SCALAR = "This dataset holds a single value. Plots need at least two values."
ONE_VALUE = "The plotted series has one value. Plots need at least two values."
IDLE_LINE = "Point at a value to read it; click to select its row."
VALUE = ColumnRef("/table", ("value",))
IDENT = ColumnRef("/table", ("id",))


def spec(
    *ys: ColumnRef, x: ColumnRef | None = None, chart: str = "line", auto: bool = True
) -> PlotSpec:
    return PlotSpec(tuple(ys), x, chart, auto, Selector.VALUE)  # type: ignore[arg-type]


# ========================================================================================= the rig
@dataclass
class Rig:
    qtbot: QtBot
    services: Any
    plots: PlotService
    panel: PlotPanel
    budget: MemoryBudget
    runtime: PlotRuntime
    host: QWidget
    settings: Settings
    ids: dict[str, int] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)
    picked: list[Any] = field(default_factory=list)
    shown_in_data: list[Any] = field(default_factory=list)
    exported: list[str] = field(default_factory=list)
    signals: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        p = self.panel
        p.noticeRequested.connect(self.notices.append)
        p.pointPicked.connect(self.picked.append)
        p.showInDataRequested.connect(self.shown_in_data.append)
        p.exportFinished.connect(self.exported.append)
        for name in (
            "showDataRequested",
            "restartWorkerRequested",
            "showSummaryRequested",
        ):
            getattr(p, name).connect(lambda *_a, n=name: self._count(n))

    def _count(self, name: str) -> None:
        self.signals[name] = self.signals.get(name, 0) + 1

    @property
    def c(self) -> Any:
        return self.panel.controller

    def wait(
        self,
        cond: Callable[[], bool],
        timeout: int = WAIT_MS,
        *,
        explain: Callable[[], str] | None = None,
    ) -> None:
        """Wait until ``cond()``; a timeout's message ends with ``explain()``, if given."""
        try:
            self.qtbot.waitUntil(cond, timeout=timeout)
        except QtTimeoutError as exc:
            if explain is None:
                raise
            raise QtTimeoutError(f"{exc}; {explain()}") from None

    def file(self, path: Path | str) -> int:
        key = str(path)
        if key not in self.ids:
            browse = self.services.browse
            file_id: int = browse.open_file(key)
            self.wait(lambda: browse.file_info(file_id) is not None)
            self.ids[key] = file_id
        return self.ids[key]

    def show(self, file_id: int, path: str, sp: PlotSpec | None = None) -> PlotPanel:
        self.panel.show_dataset(file_id, path, spec=sp)
        self.wait_settled()
        return self.panel

    def wait_settled(self) -> None:
        """The plot opened: ready (scans ended), empty or in error."""
        self.wait(
            lambda: (
                self.c.phase in ("ready", "empty", "error")
                and not self.panel._awaiting
                and not self.panel.sync_pending()
            )
        )

    def wait_drawn(self, series: int = 0) -> None:
        """The view's points of a line series arrived (what a CSV export writes)."""
        self.wait(lambda: (d := self.c.drawn(series)) is not None and d.x.shape[0] > 0)

    def page(self) -> str:
        return str(self.panel.state.state())

    def wait_page(self, name: str) -> None:
        self.wait(lambda: self.page() == name)

    def worker_pid(self) -> int:
        worker = self.services.worker
        self.wait(lambda: bool(worker.available) and worker.pid is not None)
        pid: int = worker.pid
        return pid


@pytest.fixture
def make_rig(
    qtbot: QtBot,
    tmp_path: Path,
    settings: Settings,
    icons_theme: IconsTheme,
    app_runtime: None,
) -> Iterator[Callable[..., Rig]]:
    from tinyh5.app import build_services
    from tinyh5.services.paths import AppPaths

    made: list[Rig] = []

    def make(*, ready: bool = True, runtime: PlotRuntime | None = None, **kw: Any) -> Rig:
        budget = MemoryBudget(512 * MiB)
        root = tmp_path / f"cache{len(made)}" / "pyramids"

        def context(b: MemoryBudget, stat: Any) -> IoContext:
            ctx = IoContext(b, stat_probe=stat, cache_root=root)
            cache = ctx.plot_cache
            assert cache is not None
            cache.min_free = 0  # decisions must not depend on this Mac's free disk
            return ctx

        paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")
        services = build_services(
            budget, paths, start_worker=True, check_payloads=True, io_context=context
        )
        kw.setdefault("partial_ms", 0.0)
        kw.setdefault("min_cache_s", 0.0)
        plots = PlotService(
            services.io, services.worker, services.browse, services.tasks, budget, settings, **kw
        )
        host = QWidget()
        if runtime is None:
            runtime = PlotRuntime(host)
            if ready:
                runtime.ensure_ready()
        panel = PlotPanel(
            plots,
            services.browse,
            budget,
            settings,
            icons_theme.theme,
            icons_theme.icons,
            runtime,
            host,
        )
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        host.resize(1500, 1000)
        qtbot.addWidget(host)
        host.show()
        qtbot.waitExposed(host)
        rig = Rig(qtbot, services, plots, panel, budget, runtime, host, settings)
        made.append(rig)
        return rig

    yield make
    for rig in made:
        rig.panel.release()
        assert rig.budget.used(PLOT_BUFFERS) == 0, rig.budget.snapshot()
        rig.plots.shutdown()
        assert rig.services.shutdown(5.0), "the I/O thread did not stop within 5 s"
        assert rig.budget.used(DECODED_STRINGS) == 0, rig.budget.snapshot()
        assert rig.budget.used(READ_SCRATCH) == 0, rig.budget.snapshot()
        rig.plots.deleteLater()
        rig.host.deleteLater()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def bad_filter(fixtures: FixtureStore) -> Path:
    return fixtures.path("bad", "bad_filter.h5")


@pytest.fixture(scope="module")
def odd_shapes(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 1 × 1,000 matrix (one value per column), a compound of strings, an unsorted X with
    its Y, two series of very different scales, and 20,000 scatter points."""
    path = tmp_path_factory.mktemp("plot_panel") / "odd.h5"
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as f:
        f["row_matrix"] = np.arange(1_000, dtype=np.float64).reshape(1, 1_000)
        strings = np.zeros(4, dtype=[("name", "S8"), ("code", "S4")])
        f["strings"] = strings
        f["x"] = rng.permutation(5_000).astype(np.float64)
        f["y"] = rng.standard_normal(5_000)
        f["small"] = rng.standard_normal(5_000)
        f["large"] = rng.standard_normal(5_000) * 1e6
        f["cloud"] = rng.standard_normal(20_000)
    return path


@pytest.fixture(scope="module")
def gzip_column(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """float64 in 8 MiB gzip chunks, 16 of them (128 MiB decoded: a worker scan)."""
    chunk = 1 << 20
    path = tmp_path_factory.mktemp("plot_panel_gz") / "gzip_8m.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "/col", shape=(16 * chunk,), dtype="f8", chunks=(chunk,),
            compression="gzip", compression_opts=1, shuffle=True,
        )  # fmt: skip
        for k in range(16):
            rows = np.arange(k * chunk, (k + 1) * chunk, dtype=np.int64)
            ds[k * chunk : (k + 1) * chunk] = (rows % 65_536).astype(np.float64)
    return path


def empty_texts(panel: PlotPanel) -> tuple[str, str, str]:
    es = panel.empty_state
    button = es.button()
    return es.title(), es.message(), button.text() if button is not None else ""


# =============================================================================== 4.6: empty states
@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/shapes/null_f4", NULL),
        ("/shapes/zero_2d", "This dataset has no values (shape 0 × 5)."),
        ("/shapes/zero_1d", "This dataset has no values (shape 0)."),
        ("/shapes/scalar_f8", SCALAR),
        ("/dtypes/vlen_utf8", "Its values are text. Plots need numbers, booleans, enums or times."),
    ],
)
def test_empty_states_of_zoo_datasets(
    make_rig: Callable[..., Rig], zoo: Path, path: str, message: str
) -> None:
    rig = make_rig()
    rig.show(rig.file(zoo), path)
    assert rig.c.phase == "empty"
    rig.wait_page("empty")
    assert empty_texts(rig.panel) == ("Nothing to plot", message, "Show Data")
    assert rig.panel.status_text() == message
    assert rig.panel.readout_text() == ""
    button = rig.panel.empty_state.button()
    assert button is not None
    button.click()
    assert rig.signals.get("showDataRequested") == 1


def test_one_value_and_a_compound_of_strings(
    make_rig: Callable[..., Rig], odd_shapes: Path
) -> None:
    rig = make_rig()
    fid = rig.file(odd_shapes)
    rig.show(fid, "/row_matrix")
    rig.wait_page("empty")
    assert empty_texts(rig.panel) == ("Nothing to plot", ONE_VALUE, "Show Data")
    # the default of a matrix is its column 0 along the row dimension (5.2)
    assert rig.c.spec.ys == (ColumnRef("/row_matrix", (), 0, (0, 0)),)
    rig.show(fid, "/strings")
    rig.wait_page("empty")
    assert empty_texts(rig.panel)[1] == (
        "None of its 2 fields holds numbers, booleans, enums or times."
    )


# ========================================================================= 4.6: banners and errors
def test_vds_with_missing_sources_shows_the_open_time_banner(
    make_rig: Callable[..., Rig], zoo: Path
) -> None:
    rig = make_rig()
    rig.show(rig.file(zoo), "/vds/missing")
    assert rig.c.phase == "ready"
    texts = rig.panel.banner_texts()
    assert texts, "no open-time banner"
    count = int(texts[0].split(" ", 1)[0])
    assert texts[0] == vds_missing_text(count)
    box = rig.panel.open_box
    assert box.isVisibleTo(rig.panel)
    buttons = [b for b in box.findChildren(QWidget) if b.objectName() == "action:show_sources"]
    assert len(buttons) == 1
    buttons[0].click()  # type: ignore[attr-defined]
    assert rig.signals.get("showSummaryRequested") == 1


@pytest.mark.parametrize(("ceiling_gib", "offer"), [(8, True), (4, False)])
def test_bigchunk_2g_offers_the_temporary_raise(
    make_rig: Callable[..., Rig],
    huge_sparse: Path,
    monkeypatch: pytest.MonkeyPatch,
    ceiling_gib: int,
    offer: bool,
) -> None:
    """The 2 GiB chunk is refused by the worker's budget before any decode (never read)."""
    monkeypatch.setattr(errors, "memory_ceiling_bytes", lambda: ceiling_gib * GiB)
    rig = make_rig()
    rig.show(rig.file(huge_sparse), "/bigchunk_2g")
    assert rig.c.phase == "error", (rig.c.phase, rig.c.error)
    rig.wait_page("error")
    es = rig.panel.state.error_state
    assert es.title() == "Chunk too large for memory budget"
    assert es.message().startswith("Chunk too large for memory budget (2.0 GB chunk, ")
    buttons = [b.text() for b in es.action_buttons()]
    if offer:
        assert len(buttons) == 1
        assert buttons[0].startswith("Plot with a temporary ")
        assert buttons[0].endswith(" raise")
    else:
        assert buttons == []
        assert es.hint().endswith(f"this computer has {ceiling_gib}.0 GB.")


def test_an_unavailable_filter_gives_its_error_state(
    make_rig: Callable[..., Rig], bad_filter: Path
) -> None:
    rig = make_rig()
    rig.show(rig.file(bad_filter), "/gz")
    rig.wait_page("error")
    es = rig.panel.state.error_state
    assert es.title() == "Filter not available"
    assert es.copy_button().isVisible()


def test_worker_unavailable_banner_and_histogram_state(
    make_rig: Callable[..., Rig], huge_sparse: Path
) -> None:
    rig = make_rig()
    rig.services.worker.close()  # "stopped": scans cannot run
    rig.show(rig.file(huge_sparse), "/series_1e9")
    assert rig.c.opened.flow == "coarse_only"
    rig.wait(lambda: rig.panel.late_banner("worker_unavailable") is not None)
    banner = rig.panel.late_banner("worker_unavailable")
    assert banner is not None
    assert banner.message() == "Background work stopped, so the plot stays approximate."
    assert [b.text() for b in banner.buttons()] == ["Restart Background Worker"]
    assert rig.panel.chip.isVisible()
    banner.buttons()[0].click()
    assert rig.signals.get("restartWorkerRequested") == 1
    # a histogram needs the worker: the state of 4.6 replaces the plot area
    rig.c.set_chart("histogram")
    rig.wait_page("empty")
    assert empty_texts(rig.panel) == (
        "Background work stopped",
        "Histograms and density plots are computed in the background.",
        "Restart Background Worker",
    )
    button = rig.panel.empty_state.button()
    assert button is not None
    button.click()
    assert rig.signals.get("restartWorkerRequested") == 2
    rig.c.set_chart("line")  # back to lines: the plot shows again
    rig.wait_settled()
    rig.wait_page("content")


def test_a_worker_killed_during_the_series_1e9_scan(
    make_rig: Callable[..., Rig], huge_sparse: Path
) -> None:
    rig = make_rig()
    fid = rig.file(huge_sparse)
    pid = rig.worker_pid()
    killed: list[int] = []
    seen: list[str] = []  # what the service delivered, for a timeout's message

    def kill_once(update: Any) -> None:
        part = "coarse" if update.coarse is not None else "partial" if update.partial else ""
        seen.append(f"{update.phase}:{part or ('result' if update.result else '-')}")
        if not killed and update.coarse is not None:
            kill_now(pid)
            killed.append(pid)

    def failed(failure: Any) -> None:
        seen.append(f"failed {failure.op}: {failure.error.kind}")

    def explain() -> str:
        worker = rig.services.worker
        info = worker.worker_info or {}
        return (
            f"killed {killed}, pid {pid} exists {psutil.pid_exists(pid)}, worker {worker.state} "
            f"pid {worker.pid} (its own: {info.get('pid')}), controller {rig.c.phase} "
            f"approximate {rig.c.approximate}, "
            f"banners {rig.panel.banner_texts()}, deliveries {seen[:12]} ... {seen[-12:]}"
        )

    rig.plots.updated.connect(kill_once)
    rig.plots.failed.connect(failed)
    rig.panel.show_dataset(fid, "/series_1e9")
    rig.wait(lambda: rig.panel.late_banner(NOTICE_WORKER_CRASHED) is not None, explain=explain)
    banner = rig.panel.late_banner(NOTICE_WORKER_CRASHED)
    assert banner is not None
    assert banner.message() == (
        "The background worker stopped while scanning 'series_1e9'. The plot stays approximate."
    )
    assert [b.text() for b in banner.buttons()] == ["Retry", "Details", "Copy"]
    rig.wait(lambda: rig.c.phase == "ready")
    assert rig.c.approximate
    rig.wait_page("content")
    assert rig.panel.chip.isVisible()
    banner.buttons()[2].click()  # Copy: the crash's text
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert "worker" in clipboard.text().lower()
    rig.plots.updated.disconnect(kill_once)
    rig.plots.failed.disconnect(failed)
    new_pid = rig.worker_pid()
    assert new_pid != pid
    banner.buttons()[0].click()  # Retry: a new scan on the new process
    rig.wait(lambda: rig.panel.late_banner(NOTICE_WORKER_CRASHED) is None)
    rig.wait(lambda: rig.c.phase == "ready" and not rig.c.approximate)
    assert not rig.panel.chip.isVisible()


def test_cannot_show_plots_when_the_import_fails(
    make_rig: Callable[..., Rig], zoo: Path, monkeypatch: pytest.MonkeyPatch, qtbot: QtBot
) -> None:
    holder = QWidget()
    qtbot.addWidget(holder)
    runtime = PlotRuntime(holder)
    monkeypatch.setitem(sys.modules, "pyqtgraph", None)  # the helper thread's import fails
    failures: list[str] = []
    runtime.failed.connect(failures.append)
    runtime.start()
    qtbot.waitUntil(lambda: bool(failures), timeout=WAIT_MS)
    monkeypatch.undo()
    rig = make_rig(runtime=runtime)
    rig.panel.show_dataset(rig.file(zoo), "/dtypes/float64")
    rig.wait_page("error")
    es = rig.panel.state.error_state
    assert (es.title(), es.message()) == (
        "Cannot show plots",
        "The plotting library could not be loaded.",
    )
    assert es.action_buttons() == []
    assert es.details_button().isVisibleTo(es)
    assert "pyqtgraph" in es.details_widget().toPlainText()
    assert rig.panel.view is None


def test_loading_until_the_runtime_is_ready(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig(ready=False)
    rig.panel.show_dataset(rig.file(zoo), "/dtypes/float64")
    rig.wait(lambda: rig.c.phase == "ready")
    rig.wait_page("loading")  # after LOADING_DELAY_MS, the skeleton of the plot area
    assert rig.panel.view is None
    rig.runtime.ensure_ready()
    assert rig.panel.view is None  # built one pass after the runtime's ready
    assert rig.panel.sync_pending()
    rig.wait(lambda: rig.panel.view is not None and not rig.panel.sync_pending())
    rig.wait_page("content")
    assert rig.panel.status_text() == "10 rows · 2 infinite values not drawn"
    assert rig.panel.readout_text() == IDLE_LINE


def test_the_view_is_built_in_a_pass_of_its_own(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """CI runs 30 and 42 on macOS: the first plot's show, the view's build, its layout and its
    first drawing in one go froze the window for up to 180 ms. Showing a plot builds nothing (nor
    does the panel's own show); the build draws nothing; the drawing comes a pass later."""
    rig = make_rig()
    panel = rig.panel
    fid = rig.file(zoo)
    built: list[tuple[bool, int, bool]] = []

    def on_built() -> None:
        view: Any = panel.view
        built.append((view is not None, len(view.series_styles()), panel.sync_pending()))

    panel.viewBuilt.connect(on_built)
    panel.show_dataset(fid, "/dtypes/float64")
    assert panel.view is None
    panel.hide()
    panel.show()
    assert panel.view is None
    assert panel.sync_pending()
    rig.wait_settled()
    view: Any = panel.view
    assert built == [(True, 0, True)]  # an empty view, and the drawing still to come
    assert len(view.series_styles()) == 1
    assert panel.state.state() == "content"
    assert view.accessibleName() == "Plot of float64"
    rig.show(fid, "/dtypes/float32")
    assert panel.view is view  # built once
    assert len(built) == 1


def test_nothing_is_read_before_the_view_is_built(make_rig: Callable[..., Rig], zoo: Path) -> None:
    """CI run 44: the plot's data scan started before the view's build and competed with it for
    the GIL (Linux: the longest freeze of the first plot 55-58 ms before the build had a pass of
    its own, 119 ms after). From the show to the end of the build the I/O thread starts no job."""
    rig = make_rig()
    panel, io = rig.panel, rig.services.io
    fid = rig.file(zoo)
    rig.wait(lambda: io.pending_count() == 0 and io.busy() is None)
    built: list[int] = []
    make_view = panel._make_view

    def slow_build() -> Any:
        assert io.held
        QThread.msleep(50)  # without the GIL: time for a job that waits to start
        view = make_view()
        built.append(time.perf_counter_ns())
        return view

    panel._make_view = slow_build  # type: ignore[method-assign]
    shown = time.perf_counter_ns()
    panel.show_dataset(fid, "/dtypes/float64")
    assert io.held
    assert io.pending_count() > 0  # the plot's own jobs wait
    rig.wait_settled()
    assert not io.held
    jobs = [t for t in io.trace() if t.t_start_ns >= shown]
    assert any(t.label.startswith("plot ") for t in jobs)
    assert min(t.t_start_ns for t in jobs) >= built[0]
    rig.panel.show_dataset(fid, "/dtypes/float32")
    assert not io.held  # the view exists: nothing to wait for
    rig.wait_settled()


@pytest.mark.parametrize("how", ["clear", "release", "error"])
def test_the_hold_ends_with_the_build(
    make_rig: Callable[..., Rig],
    zoo: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    how: str,
) -> None:
    """A plot left or released before its view was built, and a build that fails, let the I/O
    thread go on: a hold left behind would stop every read of the window."""
    rig = make_rig()
    panel, io = rig.panel, rig.services.io
    fid = rig.file(zoo)

    def broken(_self: PlotPanel) -> Any:
        raise RuntimeError("simulated: the view cannot be built")

    if how == "error":
        monkeypatch.setattr(PlotPanel, "_make_view", broken)
    panel.show_dataset(fid, "/dtypes/float64")
    assert io.held
    if how == "error":
        with caplog.at_level(logging.CRITICAL + 1):  # the simulated error is logged
            rig.wait(lambda: not io.held)
    else:
        getattr(panel, how)()
    assert not io.held
    assert panel.view is None


def test_the_view_modules_are_imported_with_pyqtgraph(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left to the first plot, importing (and on a fresh checkout compiling) the view's modules
    was 18 ms of its 35 ms build. The panel hands their import to the runtime."""
    events: list[str] = []
    monkeypatch.setattr(panel_mod, "_import_view", lambda: events.append("import"))
    rig = make_rig(ready=False)
    rig.runtime.ready.connect(lambda: events.append("ready"))
    assert events == []
    rig.runtime.ensure_ready()
    assert events == ["import", "ready"]


def test_a_plot_left_before_its_view_was_built(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.panel
    fid = rig.file(zoo)
    panel.show_dataset(fid, "/dtypes/float64")
    panel.clear()
    assert not panel.sync_pending()
    rig.qtbot.wait(20)
    assert panel.view is None
    rig.show(fid, "/dtypes/float32")
    view: Any = panel.view
    assert view is not None
    assert view.accessibleName() == "Plot of float32"


# ========================================================================= defaults, picker, state
def test_defaults_of_5_2(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    fid = rig.file(zoo)
    rig.show(fid, "/netcdf/temperature")  # 3-D: rows along lat, the lat scale as X
    assert rig.c.spec.ys == (ColumnRef("/netcdf/temperature", (), 1, (0, 0, 0)),)
    assert rig.c.spec.x == ColumnRef("/netcdf/lat")
    assert rig.c.phase == "ready"
    rig.show(fid, "/netcdf/station_obs")  # 2-D: column 0 against the time scale
    assert rig.c.spec.ys == (ColumnRef("/netcdf/station_obs", (), 0, (0, 0)),)
    assert rig.c.spec.x == ColumnRef("/netcdf/time")
    combo = rig.panel.series_panel.x_combo
    assert combo.currentText() == "time (dimension scale)"
    rig.show(fid, "/dtypes/compound_nested")  # the first float field
    assert rig.c.spec.ys[0].member == ("pos", "x")
    assert rig.c.spec.x is None
    assert rig.panel.series_panel.y_list.count() == len(rig.panel.column_specs())
    rig.show(fid, "/dtypes/float32")
    assert rig.c.spec.ys == (ColumnRef("/dtypes/float32"),)
    assert rig.panel.view is not None
    assert rig.panel.view.accessibleName() == "Plot of float32"


def test_status_readout_description_and_saved_state(
    make_rig: Callable[..., Rig], big_table: Path
) -> None:
    rig = make_rig()
    fid = rig.file(big_table)
    panel = rig.show(fid, "/table", spec(VALUE))
    assert rig.c.opened.flow == "io_scan"
    assert panel.status_text() == "262,144 rows"
    assert panel.readout_text() == IDLE_LINE
    assert panel.status.accessibleName() == "Plot status"
    assert panel.readout.accessibleName() == ""
    assert panel.chip.accessibleName() == "Approximate plot"
    assert not panel.chip.isVisible()
    view = panel.view
    assert view is not None
    assert view.accessibleName() == "Plot of table"
    assert view.accessibleDescription() == (
        "Line chart of value against Row; 262,144 rows; 262,144 rows"
    )
    # zoom: the status names how the view was drawn; the saved state keeps the range
    rig.c.on_range((1_000.0, 2_000.0), rig.c.ranges[1])
    rig.wait(lambda: "every value drawn" in panel.status_text())
    assert panel.status_text() == "Rows 1,000–2,000 of 262,144 · every value drawn"
    panel.clear()
    assert panel.current() is None
    assert panel.status_text() == ""
    rig.show(fid, "/table")
    assert rig.c.spec.ys == (VALUE,)
    x_range = rig.c.ranges[0]
    assert x_range == (1_000.0, 2_000.0)


def test_histogram_texts_and_one_series_notice(
    make_rig: Callable[..., Rig], big_table: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE, IDENT))
    rig.c.set_chart("histogram")
    rig.wait(lambda: panel.status_text().endswith("NaN skipped"))
    assert panel.readout_text() == "Point at a bar to read its count."
    assert (
        "A histogram shows one series at a time; choose it in the series list."
        in panel.banner_texts()
    )
    sp = panel.series_panel
    assert sp.chart_buttons["histogram"].isChecked()
    assert not sp.log_x.isEnabled()
    assert sp.log_x.toolTip() == "Histogram bins are evenly spaced, so this axis stays linear."
    assert sp.bins_spin.isVisibleTo(sp)


def test_x_not_sorted_and_right_axis_banners(
    make_rig: Callable[..., Rig], odd_shapes: Path
) -> None:
    rig = make_rig()
    fid = rig.file(odd_shapes)
    panel = rig.show(fid, "/y", spec(ColumnRef("/y"), x=ColumnRef("/x")))
    rig.wait(lambda: rig.c.chart == "scatter")
    texts = panel.banner_texts()
    assert any(
        t.startswith("'x' is not sorted (its value at row ")
        and t.endswith("so this plot shows points instead of lines.")
        for t in texts
    ), texts
    line = panel.series_panel.chart_buttons["line"]
    assert not line.isEnabled()
    assert line.toolTip() == "Lines need X sorted in one direction; 'x' is not."
    panel.show_dataset(fid, "/small", spec=spec(ColumnRef("/small"), ColumnRef("/large")))
    rig.wait_settled()
    rig.wait(lambda: panel.late_banner("right_axis") is not None)
    banner = panel.late_banner("right_axis")
    assert banner is not None
    assert banner.message().startswith("'large' and 'small' differ in scale by about ")
    assert [b.text() for b in banner.buttons()] == ["Show 'small' on Right Axis", "Dismiss"]
    banner.buttons()[0].click()
    assert rig.c.styles[0].right
    assert panel.late_banner("right_axis") is None


def test_series_panel_edits_reach_the_controller(
    make_rig: Callable[..., Rig], big_table: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE))
    sp = panel.series_panel
    sp.grid_lines.setChecked(False)
    assert rig.settings.plot_grid_lines() is False
    sp.legend.setChecked(False)
    assert rig.settings.plot_legend() is False
    sp.log_y.setChecked(True)
    assert rig.c.log_y
    rig.wait(lambda: panel.status_text().endswith("values ≤ 0 are not drawn on a log axis"))
    sp.log_y.setChecked(False)
    # a second series through the Y list's check
    items = [sp.y_list.item(k) for k in range(sp.y_list.count())]
    ident = next(i for i in items if i.text() == "id")
    from PySide6.QtCore import Qt

    ident.setCheckState(Qt.CheckState.Checked)
    rig.wait_settled()
    assert rig.c.spec.ys == (VALUE, IDENT)
    sp.seriesRemoved.emit(1)
    rig.wait_settled()
    assert rig.c.spec.ys == (VALUE,)
    sp.noticeRequested.emit("Plot at most 8 series at once (9 columns are selected).")
    assert rig.notices[-1] == "Plot at most 8 series at once (9 columns are selected)."


def test_add_dataset_and_its_length_mismatch(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/float32")
    dialog = panel.open_add_dataset()
    assert dialog is not None
    assert dialog.isVisible()
    assert dialog.windowTitle() == "Add Dataset"
    dialog.chosen.emit("/netcdf/lon")  # 20 values, the plot has 10
    rig.wait(lambda: dialog.message.isVisibleTo(dialog))
    assert dialog.message.text() == (
        "'/netcdf/lon' has 20 values; this plot has 10 rows. Only datasets of the same "
        "length can be plotted together."
    )
    rig.wait_settled()
    assert rig.c.phase == "ready"
    assert rig.c.spec.ys == (ColumnRef("/dtypes/float32"),)
    dialog.chosen.emit("/dtypes/float64")
    rig.wait(lambda: not shiboken6.isValid(dialog) or not dialog.isVisible())
    rig.wait_settled()
    assert rig.c.spec.ys == (ColumnRef("/dtypes/float32"), ColumnRef("/dtypes/float64"))
    assert [s.label for s in rig.c.styles] == ["float32", "float64"]


def test_linked_cursor_row_marker_and_copy(make_rig: Callable[..., Rig], big_table: Path) -> None:
    rig = make_rig()
    fid = rig.file(big_table)
    panel = rig.show(fid, "/table", spec(VALUE))
    view = panel.view
    assert view is not None
    rig.wait(lambda: (d := rig.c.drawn(0)) is not None and int(np.isfinite(d.y).sum()) > 100)
    drawn = rig.c.drawn(0)
    k = int(np.flatnonzero(np.isfinite(drawn.y))[10])
    point = PlotPoint(0, int(drawn.rows[k]), float(drawn.x[k]), float(drawn.y[k]), None, None)
    view.pointSelected.emit(point)
    assert view.selected() is not None
    rig.wait(lambda: rig.c.selected is not None and rig.c.selected.yv is not None)
    assert panel.readout_text().startswith(f"Selected: Row {point.row:,} · x ")
    text = panel.copy_readout()
    assert text is not None
    assert text.split("\t")[0] == str(point.row)
    view.pointPicked.emit(point)
    logical = rig.c.opened.ys[0].column.index
    assert rig.picked == [(fid, "/table", (point.row,), logical)]
    assert panel.show_selected_in_data()
    assert rig.shown_in_data == [(fid, "/table", (point.row,), logical)]
    panel.set_grid_row(4_096)
    marker = view._row_marker
    assert marker.isVisible()
    assert marker.value() == 4_096.0
    panel.set_grid_row(None)
    assert not marker.isVisible()


def test_synthetic_notices_map_to_their_banners(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/float64")
    c = rig.c
    c.noticeRaised.emit(
        (
            NOTICE_RAISE_HELD,
            "Plotting with a temporary 64 MB memory raise.",
            (("stop_raise", "Stop Raise"),),
        )
    )
    c.noticeRaised.emit(
        (
            NOTICE_READ_FAILURE,
            "Some values could not be read; the plot leaves gaps there.",
            (("retry", "Retry"), ("details", "Details"), ("copy", "Copy")),
        )
    )
    assert panel.banner_texts() == [
        "Plotting with a temporary 64 MB memory raise.",
        "Some values could not be read; the plot leaves gaps there.",
    ]
    raised = panel.late_banner(NOTICE_RAISE_HELD)
    assert raised is not None
    assert raised.close_button() is None
    raised.buttons()[0].click()  # Stop Raise
    assert panel.late_banner(NOTICE_RAISE_HELD) is None
    failure = panel.late_banner(NOTICE_READ_FAILURE)
    assert failure is not None
    failure.buttons()[0].click()  # Retry: the plot opens again, the banner goes
    assert panel.late_banner(NOTICE_READ_FAILURE) is None
    rig.wait_settled()
    assert c.phase == "ready"


# ======================================================================== stopped, density, hover
def test_a_stopped_overview_and_build_overview_again(
    make_rig: Callable[..., Rig], gzip_column: Path, tmp_path: Path
) -> None:
    rig = make_rig()
    panel = rig.panel
    fid = rig.file(gzip_column)
    tasks = rig.services.tasks
    cancelled: list[int] = []

    def cancel_once(update: Any) -> None:
        if cancelled or update.partial is None:
            return
        # every task, also one younger than its show_after_ms (tasks() hides those)
        for task in list(tasks._tasks.values()):
            if task.label.startswith("Building plot overview of "):
                cancelled.append(task.task_id)
                tasks.cancel(task.task_id)

    rig.plots.updated.connect(cancel_once)
    panel.show_dataset(fid, "/col")
    rig.wait(lambda: panel.late_banner("stopped") is not None)
    rig.plots.updated.disconnect(cancel_once)
    assert cancelled
    banner = panel.late_banner("stopped")
    assert banner is not None
    match = re.fullmatch(
        r"The plot overview stopped at (\d+)%; zooming in reads values directly\.",
        banner.message(),
    )
    assert match is not None, banner.message()
    percent = int(match.group(1))
    assert [b.text() for b in banner.buttons()] == ["Build Overview Again"]
    rig.wait(lambda: rig.c.phase == "ready" and not panel.sync_pending())
    assert panel.status_text() == f"Approximate · stopped at {percent}% scanned"
    assert panel.chip.isVisible()
    # an export of the stopped overview says so
    rig.wait_drawn()
    png = tmp_path / "stopped.png"
    panel.export_to("png", str(png))
    rig.wait(lambda: bool(rig.notices))
    assert rig.notices == [
        f"Exported 'stopped.png' from the approximate preview ({percent}% scanned)."
    ]
    banner.buttons()[0].click()  # Build Overview Again: a new scan from row 0
    assert panel.late_banner("stopped") is None
    rig.wait(lambda: rig.c.phase == "ready" and not rig.c.approximate, timeout=60_000)
    rig.wait(lambda: panel.status_text() == "16,777,216 rows")
    assert not panel.chip.isVisible()


def test_automatic_density_notice_and_scatter_tooltip(
    make_rig: Callable[..., Rig], odd_shapes: Path, settings: Settings
) -> None:
    settings.set_density_threshold(1_000)
    rig = make_rig()
    cloud = ColumnRef("/cloud")
    panel = rig.show(rig.file(odd_shapes), "/cloud", spec(cloud, chart="scatter"))
    rig.wait(lambda: rig.c.chart == "density" and not panel.sync_pending())
    assert (
        "20,000 points are too many to draw one by one, so the plot shows how many fall in "
        "each area (log colour scale). The limit is 1,000 points." in panel.banner_texts()
    )
    scatter = panel.series_panel.chart_buttons["scatter"]
    assert not scatter.isEnabled()
    assert scatter.toolTip() == (
        "20,000 points are more than the scatter limit of 1,000; the density plot shows them."
    )
    assert panel.series_panel.chart_buttons["density"].isChecked()
    rig.wait(lambda: panel.readout_text() == "Point at a bin to read its count.")


def test_a_density_of_two_series_shows_one(make_rig: Callable[..., Rig], big_table: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE, IDENT, chart="density", auto=False))
    assert (
        "A density plot shows one series at a time; choose it in the series list."
        in panel.banner_texts()
    )
    rig.wait(lambda: rig.c.density() is not None)
    assert panel.view is not None
    assert panel.view.accessibleDescription().startswith("Density plot of value against Row; ")


def test_hover_readout_and_back(make_rig: Callable[..., Rig], big_table: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE))
    view = panel.view
    assert view is not None
    rig.wait_drawn()
    drawn = rig.c.drawn(0)
    k = int(np.flatnonzero(np.isfinite(drawn.y))[5])
    row = int(drawn.rows[k])
    point = PlotPoint(0, row, float(drawn.x[k]), float(drawn.y[k]), row, drawn.values[k])
    view.pointHovered.emit(point)
    assert panel.readout_text().startswith(f"Row {row:,} · x {row:,} · y ")
    assert panel.readout_text().endswith(" (value)")
    view.pointHovered.emit(None)
    assert panel.readout_text() == IDLE_LINE


def test_a_matrix_of_a_million_columns_lists_them_lazily(
    make_rig: Callable[..., Rig], huge_sparse: Path
) -> None:
    """``/grid_1e10x1e6``: the series panel offers its 10^6 columns through the Columns field
    without building 10^6 entries on the UI thread (the picker's choices are made on demand)."""
    rig = make_rig()
    panel = rig.show(rig.file(huge_sparse), "/grid_1e10x1e6")
    assert rig.c.phase == "ready", (rig.c.phase, rig.c.error)
    assert rig.c.spec.ys == (ColumnRef("/grid_1e10x1e6", (), 0, (0, 0)),)
    sp = panel.series_panel
    assert not sp.columns_field.isHidden()
    assert sp.y_list.count() == 1  # the plotted series only
    opened = rig.c.opened
    columns = panel.column_specs()
    times: list[float] = []
    gc.collect()
    gc.freeze()
    try:
        for _ in range(5):
            t0 = time.perf_counter()
            sp.set_columns(opened, columns, opened.scales, matrix_columns=1_000_000)
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    sys.stderr.write(
        f"set_columns, 10^6 matrix columns: median {statistics.median(times):.2f} ms, "
        f"max {max(times):.2f} ms\n"
    )
    assert statistics.median(times) <= ui_limit(20)
    sp.set_spec(rig.c.spec, rig.c.styles)
    sp.columns_field.setText("0, end-1")
    sp.columns_field.returnPressed.emit()
    rig.wait_settled()
    assert [r.index[1] for r in rig.c.spec.ys] == [0, 999_998]


# ========================================================================= chip, data below, theme
def test_the_approximate_chip_is_outside_the_scene(
    make_rig: Callable[..., Rig], huge_sparse: Path
) -> None:
    rig = make_rig()
    seen: list[tuple[str, bool]] = []
    panel = rig.panel
    statuses: list[str] = []
    rig.c.phaseChanged.connect(lambda ph: seen.append((str(ph), panel.chip.isVisible())))
    rig.c.statusChanged.connect(lambda _t: statuses.append(panel.status_text()))
    panel.show_dataset(rig.file(huge_sparse), "/series_1e9")
    rig.wait(lambda: rig.c.phase == "ready" and not rig.c.approximate)
    assert ("coarse", True) in seen, seen
    preview = [t for t in statuses if t.startswith("Preview from ")]
    assert preview, statuses
    assert re.fullmatch(r"Preview from [\d,]+ sampled rows · approximate", preview[-1])
    scanning = [t for t in statuses if t.startswith("Approximate · ")]
    assert all(re.fullmatch(r"Approximate · \d+% scanned", t) for t in scanning), scanning
    view = panel.view
    assert view is not None
    assert panel.chip.parentWidget() is panel.plot_area
    assert not view.isAncestorOf(panel.chip)
    assert panel.chip.text() == "Approximate"
    assert not panel.chip.isVisible()
    assert panel.status_text() == "1,000,000,000 rows"


def test_show_data_below_plot_host_and_sizes(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/float64")
    host = panel.grid_host()
    assert not host.isVisible()
    assert not panel.data_below_shown()
    panel.set_data_below(True)
    assert host.isVisible()
    grid = QWidget()
    layout = host.layout()
    assert layout is not None
    layout.addWidget(grid)  # what CenterStack does with the GridPanel
    assert panel.data_below_shown()
    rig.wait(lambda: min(panel.below_splitter.sizes()) > 0)
    plot_px, grid_px = panel.below_splitter.sizes()
    assert grid_px == 300  # (600, 300) by default: the plot takes the rest
    assert plot_px >= 600
    panel.below_splitter.setSizes([500, 250])
    panel.below_splitter.splitterMoved.emit(500, 1)
    assert rig.settings.below_sizes() == tuple(panel.below_splitter.sizes())
    grid.setParent(None)  # moved back to the data page
    grid.deleteLater()
    assert not panel.data_below_shown()
    panel.set_data_below(False)
    assert not host.isVisible()


def test_series_panel_width_is_persisted(make_rig: Callable[..., Rig], zoo: Path) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/float64")
    rig.wait(lambda: panel.side_splitter.sizes()[1] > 0)
    assert abs(panel.side_splitter.sizes()[1] - 240) <= 2
    total = sum(panel.side_splitter.sizes())
    panel.side_splitter.setSizes([total - 300, 300])
    panel.side_splitter.splitterMoved.emit(total - 300, 1)
    assert rig.settings.series_panel() == (300, False)
    panel.side_splitter.setSizes([total, 0])
    panel.side_splitter.splitterMoved.emit(total, 1)
    assert rig.settings.series_panel() == (300, True)


def test_a_theme_switch_recolours_the_plot(
    make_rig: Callable[..., Rig], zoo: Path, icons_theme: IconsTheme
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(zoo), "/dtypes/float64")
    view = panel.view
    assert view is not None
    icons_theme.theme.set_preference("dark")
    assert view.backgroundBrush().color() == QColor(DARK.base)
    assert panel.series_panel._dark


# =========================================================================================== files
def test_file_closed_and_refreshed(make_rig: Callable[..., Rig], big_table: Path) -> None:
    rig = make_rig()
    fid = rig.file(big_table)
    panel = rig.show(fid, "/table", spec(VALUE))
    opened = rig.c.opened
    rig.services.browse.refresh_file(fid)
    rig.wait(lambda: rig.c.opened is not None and rig.c.opened is not opened)
    rig.wait_settled()
    assert panel.current() == (fid, "/table")
    assert rig.c.phase == "ready"
    rig.services.browse.close_file(fid)
    rig.wait(lambda: panel.current() is None)
    assert rig.c.phase == "idle"
    assert panel.status_text() == ""


# ========================================================================================= exports
def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def test_export_png_svg_and_csv(
    make_rig: Callable[..., Rig], big_table: Path, tmp_path: Path, qtbot: QtBot
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE))
    view = panel.view
    assert view is not None
    rig.host.resize(1900, 1200)
    view.setFixedSize(1200, 800)
    rig.wait(lambda: view.viewport().width() == 1200 and view.viewport().height() == 800)
    # PNG at 2x, written on tinyh5-export
    png = tmp_path / "plot.png"
    panel.export_to("png", str(png))
    rig.wait(lambda: len(rig.notices) == 1)
    assert rig.notices[0] == f"Exported 'plot.png' ({_fmt(png)})."
    assert rig.exported == [str(png)]
    assert _png_size(png.read_bytes()) == (2400, 1600)
    assert rig.settings.export_dir() == str(tmp_path)
    # SVG: parses, has paths, no "nan"
    svg = tmp_path / "plot.svg"
    panel.export_to("svg", str(svg))
    rig.wait(lambda: len(rig.notices) == 2)
    assert rig.notices[1] == f"Exported 'plot.svg' ({_fmt(svg)})."
    data = svg.read_bytes()
    root = ET.fromstring(data)  # noqa: S314  (our own output)
    paths = [e for e in root.iter() if e.tag.endswith("path")]
    assert paths
    assert b"nan" not in data.lower()
    # CSV of the drawn points, written on the I/O thread
    rig.wait_drawn()
    csv_path = tmp_path / "plot.csv"
    panel.export_to("csv", str(csv_path))
    rig.wait(lambda: len(rig.notices) == 3)
    assert rig.notices[2] == f"Exported 'plot.csv' ({_fmt(csv_path)})."
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "series,row,x,y"
    drawn = rig.c.drawn(0)
    assert len(lines) - 1 == drawn.rows.shape[0]
    assert not Path(str(csv_path) + ".tinyh5-part").exists()


def _fmt(path: Path) -> str:
    from tinyh5.core.util import fmt_bytes

    return fmt_bytes(path.stat().st_size)


def test_the_export_dialog_and_a_failed_export(
    make_rig: Callable[..., Rig],
    big_table: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE))
    rig.wait_drawn()
    panel.export("png")
    dialogs = [d for d in panel.findChildren(QFileDialog) if d.isVisible()]
    assert len(dialogs) == 1
    assert dialogs[0].windowTitle() == "Export Plot as PNG"
    dialogs[0].reject()
    missing = tmp_path / "gone" / "plot.png"
    panel.export_to("png", str(missing))
    rig.wait(lambda: panel.late_banner("export") is not None)
    banner = panel.late_banner("export")
    assert banner is not None
    assert banner.message() == (
        "Could not export 'plot.png': No such file or directory. Choose another folder."
    )
    assert [b.text() for b in banner.buttons()] == ["Retry", "Details", "Copy"]
    caplog.set_level(logging.WARNING)
    panel.export_to("csv", str(tmp_path / "gone" / "plot.csv"))
    rig.wait(lambda: (b := panel.late_banner("export")) is not None and "plot.csv" in b.message())
    banner = panel.late_banner("export")
    assert banner is not None
    assert banner.message() == (
        "Could not export 'plot.csv': No such file or directory. Choose another folder."
    )
    (tmp_path / "gone").mkdir()
    banner.buttons()[0].click()  # Retry: now the folder exists
    rig.wait(lambda: any("plot.csv" in n for n in rig.notices))
    assert (tmp_path / "gone" / "plot.csv").exists()
    assert panel.late_banner("export") is None


def test_density_svg_is_merged_and_says_so(
    make_rig: Callable[..., Rig], big_table: Path, tmp_path: Path
) -> None:
    rig = make_rig()
    panel = rig.show(rig.file(big_table), "/table", spec(VALUE, chart="density", auto=False))
    view = panel.view
    assert view is not None
    rig.host.resize(1900, 1200)
    view.setFixedSize(1200, 800)

    def merged_due() -> bool:
        shown, held = view.density_snapshot(), rig.c.density()
        if shown is None or held is None:
            return False
        return held.counts.size > 131_072 and shown.counts.shape == held.counts.shape

    rig.wait(merged_due)
    snap = view.density_snapshot()
    assert snap is not None
    py, px = snap.counts.shape
    svg = tmp_path / "density.svg"
    panel.export_to("svg", str(svg))
    rig.wait(lambda: bool(rig.notices))
    factor = 2
    while -(-px // factor) * -(-py // factor) > 131_072:
        factor *= 2
    nx, ny = -(-px // factor), -(-py // factor)
    assert nx * ny <= 131_072
    assert rig.notices[0] == (
        f"Exported 'density.svg' ({_fmt(svg)}) with {nx:,} × {ny:,} density bins (the plot "
        f"shows {px:,} × {py:,}); export as PNG for every bin."
    )
    assert panel.readout_text() == "Point at a bin to read its count."


def test_scatter_svg_above_10000_points_is_refused(
    make_rig: Callable[..., Rig], odd_shapes: Path, tmp_path: Path, qtbot: QtBot
) -> None:
    rig = make_rig()
    cloud = ColumnRef("/cloud")
    panel = rig.show(rig.file(odd_shapes), "/cloud", spec(cloud, chart="scatter", auto=False))
    view = panel.view
    assert view is not None
    rig.wait(lambda: view.scatter_points() > 10_000)
    n = view.scatter_points()
    panel.export_to("svg", str(tmp_path / "cloud.svg"))
    banner = panel.late_banner("svg")
    assert banner is not None
    assert banner.message() == panel_mod.svg_scatter_text(n)
    assert banner.message() == (
        f"SVG export of a scatter plot is limited to 10,000 points (this one has {n:,}). "
        "Export as PNG instead, or zoom in."
    )
    assert not (tmp_path / "cloud.svg").exists()
    assert [b.text() for b in banner.buttons()] == ["Export as PNG…"]
    banner.buttons()[0].click()
    dialogs = [d for d in panel.findChildren(QFileDialog) if d.isVisible()]
    assert [d.windowTitle() for d in dialogs] == ["Export Plot as PNG"]
    dialogs[0].reject()
    # the scatter's points carry their source rows (the grid link)
    result = rig.c.points_result(0)
    assert result is not None
    assert result.rows.shape[0] == rig.c.scatter(0)[0].shape[0]


# ========================================================================================= release
def test_release_returns_the_budget(make_rig: Callable[..., Rig], big_table: Path) -> None:
    rig = make_rig()
    fid = rig.file(big_table)
    panel = rig.show(fid, "/table", spec(VALUE, IDENT))  # the Slicer's NodeInfo is now cached
    panel.release()
    before = (rig.budget.used(PLOT_BUFFERS), rig.budget.used(DECODED_STRINGS))
    assert before[0] == 0
    panel = rig.show(fid, "/table", spec(VALUE, IDENT))
    assert rig.budget.used(PLOT_BUFFERS) > 0
    assert rig.budget.used(DECODED_STRINGS) > before[1]
    panel.clear()  # the state is kept (decoded_strings) until release
    assert rig.budget.used(PLOT_BUFFERS) == 0
    assert len(panel.states) == 1
    panel.release()
    assert len(panel.states) == 0
    assert (rig.budget.used(PLOT_BUFFERS), rig.budget.used(DECODED_STRINGS)) == before
    assert panel.current() is None


# ================================================================================== DPR 2
def test_at_dpr_2_the_view_hands_device_pixels_to_the_controller(
    tmp_path: Path, big_table: Path
) -> None:
    """In a child at ``QT_SCALE_FACTOR=2`` (rule 18: the factor is read when the
    ``QApplication`` starts): the pixel grid the panel gives the controller spans the plot's
    device columns (twice its logical width, 3.6 #2 [CS1]); the PNG is still 2× the logical
    plot."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.ui.test_plot_panel",
            "--child",
            str(big_table),
            str(tmp_path),
        ],
        cwd=plotdriver.REPO,
        env=plotdriver.offscreen_env(tmp_path, scale=2),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["dpr"] == 2.0
    width = result["plot_width"]
    assert width > 500
    assert abs(result["grid_width_dev"] - 2 * width) <= 4
    assert result["columns"] >= 2 * width - 4
    assert result["png"] == [2 * result["viewport"][0], 2 * result["viewport"][1]]
    assert result["status"] == "262,144 rows"


def _child_wait(cond: Callable[[], bool], timeout_ms: int = 30_000) -> None:
    """Run the event loop until ``cond()`` (as ``qtbot.waitUntil``; never processEvents)."""
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(5)
    deadline = time.monotonic() + timeout_ms / 1e3

    def check() -> None:
        if cond() or time.monotonic() > deadline:
            loop.quit()

    timer.timeout.connect(check)
    timer.start()
    loop.exec()
    timer.stop()
    if not cond():
        raise TimeoutError("the child's condition was not met in time")


def _child(table: str, scratch: str) -> int:
    from PySide6.QtWidgets import QApplication

    from tinyh5.app import build_services
    from tinyh5.services.paths import AppPaths
    from tinyh5.services.runtime import configure_runtime
    from tinyh5.ui.plot import export as ex
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager

    app = QApplication.instance() or QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    configure_runtime()
    root = Path(scratch)
    budget = MemoryBudget(512 * MiB)
    paths = AppPaths(root / "config", root / "log", root / "cache")
    services = build_services(
        budget,
        paths,
        start_worker=False,  # flow C: the I/O thread scans big_table
        check_payloads=True,
        io_context=lambda b, s: IoContext(b, stat_probe=s),
    )
    settings = Settings(root / "child.ini")
    plots = PlotService(
        services.io, services.worker, services.browse, services.tasks, budget, settings
    )
    icons = IconSet()
    theme = ThemeManager(app, icons, preference="light")
    host = QWidget()
    runtime = PlotRuntime(host)
    runtime.ensure_ready()
    panel = PlotPanel(plots, services.browse, budget, settings, theme, icons, runtime, host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(panel)
    host.resize(1500, 1000)
    host.show()
    browse = services.browse
    fid = browse.open_file(table)
    _child_wait(lambda: browse.file_info(fid) is not None)
    panel.show_dataset(fid, "/table", spec=spec(VALUE))
    c = panel.controller

    def drawn() -> bool:
        grid = c.grid
        d = c.drawn(0)
        return (
            c.phase == "ready"
            and not panel.sync_pending()
            and grid is not None
            and grid.width_dev > 0
            and d is not None
            and d.x.shape[0] > 0
        )

    _child_wait(drawn)
    view = panel.view  # built one pass after the show
    assert view is not None

    def device_grid() -> bool:
        grid = c.grid
        return grid is not None and abs(grid.width_dev - 2 * view.plot_size_px()[0]) <= 4

    _child_wait(device_grid)
    image = ex.render_png(view)
    grid = c.grid
    assert grid is not None
    vp = view.viewport()
    result = {
        "dpr": float(view.devicePixelRatioF()),
        "plot_width": view.plot_size_px()[0],
        "grid_width_dev": grid.width_dev,
        "columns": c.columns(),
        "viewport": [vp.width(), vp.height()],
        "png": [image.width(), image.height()],
        "status": panel.status_text(),
    }
    panel.release()
    plots.shutdown()
    services.shutdown(5.0)
    host.deleteLater()
    theme.deleteLater()
    sys.stdout.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        raise SystemExit(_child(sys.argv[2], sys.argv[3]))
    raise SystemExit("usage: python -m tests.ui.test_plot_panel --child TABLE SCRATCH")

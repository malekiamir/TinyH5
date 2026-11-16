"""Milestone 5a gate cross tests after wave 3 on the UI side (contract 9, "Gate duties").

* (b) A detail region of ``/sparse`` at ``kr = kc = 2`` on the worker route, asked for by the
  real ``ImageController`` through the real ``ImageService`` and a spawned worker: at 384 MiB
  (the smallest round budget at which the child's share holds one 8 MiB gzip chunk read, priced
  at 24 MiB, beside its open file and one band accumulator) it streams one ``RegionPart`` per
  band, the assembled detail equals the I/O route's read, and through the swap
  ``plot_buffers.used`` covers every layer held at each mapping slice; at 256 MiB the child
  refuses it, the controller retries once at twice the stride, and the image is drawn from the
  overview with 5.1's "not enough memory" status (no raise offer, no banner).
* (c) ``ExportDialog`` (W3-C) on a context built from the real ``GridController`` and the real
  ``ExportService`` with a spawned worker: a CSV of a big_table selection (equal to the grid's
  Copy with Headers and to the in-process export), an NPY of a rectangular selection (equal to
  the stored fields), a cancel that leaves no part file, then a worker killed mid-export whose
  part file the I/O thread deletes.
* The wave's local Protocols (``ImagePortLike``, ``ImagePage``) are the real classes, and
  ``CenterStack`` shows the real ``ImagePanel`` (W3-D with W3-A and W3-B).
* (d) The 6.3 enablement table (``tests/ui/test_actions.expected_enabled``, the full table)
  against the context the real panels give: a live ``ImagePanel`` building, stopped, ready,
  RGB, complex, a stack, with and without a selected pixel and focus, and a focused
  ``StatsPane``.

The other wave-3 duty, (a), is in ``tests/ui/test_image_panel.py`` (its live section).
"""

from __future__ import annotations

import csv
import dataclasses
import io
import itertools
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMainWindow, QVBoxLayout
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.guard import allow_direct_reads
from tests.services import child_slow
from tests.services.test_image_service import region_in_process, sparse_box
from tests.ui.conftest import IconsTheme
from tests.ui.imagelive import LiveRig, live_rigs
from tests.ui.test_actions import context, expected_enabled, ref_of
from tinyh5.core import imaging
from tinyh5.core.budget import PLOT_BUFFERS, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.export_service import ExportService
from tinyh5.services.export_types import DataExportDone, DataExportFailed, ExportSpec
from tinyh5.services.gridgeom import CellMetrics
from tinyh5.services.image_types import ImageShape, RegionRequest, image_shape
from tinyh5.services.io_context import IoContext
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.settings import Settings
from tinyh5.services.stats_service import StatsService
from tinyh5.services.types import Kind
from tinyh5.ui.actions import ActionContext, ActionRegistry
from tinyh5.ui.center.stack import CenterStack, ImagePage, empty_selection_state
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.export.dialog import ExportContext, ExportDialog, ExportRequest
from tinyh5.ui.grid.controller import GridController, StatsSelection
from tinyh5.ui.image.controller import ImagePortLike
from tinyh5.ui.image.model import ViewRect
from tinyh5.ui.stats.controller import StatsController
from tinyh5.ui.stats.pane import StatsPane
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.watchdog import UiTraceSource

pytestmark = pytest.mark.gui

WAIT_MS = 60_000
METRICS = CellMetrics(7.22, 24, 40)
NOT_ENOUGH = " · drawn from the overview (not enough memory for a sharper view)"


@pytest.fixture
def make_live(  # noqa: PLR0917  (fixtures)
    qtbot: QtBot,
    tmp_path: Path,
    settings: Settings,
    icons_theme: IconsTheme,
    monkeypatch: pytest.MonkeyPatch,
    app_runtime: None,
) -> Iterator[Callable[..., LiveRig]]:
    yield from live_rigs(qtbot, tmp_path, settings, icons_theme, monkeypatch)


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def huge_sparse(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


# =============================================================================================
# (b) a streamed worker region and the swap's accounts
# =============================================================================================
def _held(c: Any) -> int:
    """Bytes of every layer the controller holds: the overview, the drawn detail and the one
    being filled (values and indices)."""
    held = 0
    flight = getattr(c, "_flight", None)
    for layer in (c.overview, c.detail, flight.layer if flight is not None else None):
        if layer is not None:
            held += layer.values.nbytes + (0 if layer.index is None else layer.index.nbytes)
    return held


class SwapSpy:
    """``imaging.map_to_index`` spied: ``plot_buffers.used`` and the bytes held at each
    mapping slice of the controller."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, live: LiveRig) -> None:
        self.seen: list[tuple[int, int, int]] = []
        real = imaging.map_to_index

        def spy(  # noqa: PLR0917  (map_to_index's own signature)
            values: Any, lo: float, hi: float, out: Any, start: int, stop: int
        ) -> None:
            frame: FrameType = sys._getframe(1)
            assert frame.f_code.co_name == "_map_slice", frame.f_code.co_name
            self.seen.append((live.budget.used(PLOT_BUFFERS), _held(live.c), stop - start))
            real(values, lo, hi, out, start, stop)

        monkeypatch.setattr(imaging, "map_to_index", spy)


def _sparse_view(
    live: LiveRig, huge_sparse: Path, monkeypatch: pytest.MonkeyPatch
) -> list[RegionRequest]:
    """``/sparse`` shown and complete; the controller's region requests recorded."""
    requests: list[RegionRequest] = []
    real = live.image.request_region

    def record(request: RegionRequest) -> None:
        requests.append(request)
        real(request)

    monkeypatch.setattr(live.image, "request_region", record)
    live.show(huge_sparse, "/sparse")
    live.wait_phase("ready")
    live.settle()
    assert live.c.opened.flow == "worker_build"
    return requests


def test_a_streamed_worker_region_of_sparse_swaps_in_with_every_layer_reserved(
    make_live: Callable[..., LiveRig],
    huge_sparse: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    live = make_live(total=384 * MiB, io_region_max_bytes=8 * MiB)
    requests = _sparse_view(live, huge_sparse, monkeypatch)
    parts: list[Any] = []
    results: list[Any] = []
    failed: list[Any] = []
    live.image.regionPart.connect(parts.append)
    live.image.regionReady.connect(results.append)
    live.image.failed.connect(failed.append)
    spy = SwapSpy(monkeypatch, live)
    r0, r1, c0, c1 = sparse_box(4)  # 4 x 4 chunks of 1,024², three written (24 MiB decoded)
    before = len(requests)
    t0 = time.perf_counter()
    live.c.on_view(ViewRect(r0, r1, c0, c1), (2048, 2048))  # 2^22 device pixels: kr = kc = 2
    live.wait(lambda: live.c.detail is not None and not live.c.mapping_pending())
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert failed == []
    (request,) = requests[before:]
    assert (request.r0, request.r1, request.c0, request.c1) == (r0, r1, c0, c1)
    assert (request.kr, request.kc) == (2, 2)
    assert [r.route for r in results] == ["worker"]
    assert results[0].values is None
    assert len(parts) == 4  # one RegionPart per band of 1,024 data rows (512 output rows)
    assert sum(int(p.values.shape[0]) for p in parts) == (r1 - r0) // 2
    detail = live.c.detail
    assert (detail.r0, detail.c0, detail.kr, detail.kc) == (r0, c0, 2, 2)
    want = region_in_process(huge_sparse, request)
    assert detail.offset == want.offset
    assert want.values is not None
    assert np.array_equal(detail.values, want.values, equal_nan=True)
    assert spy.seen, "the streamed detail was mapped"
    assert all(n <= imaging.MAP_SLICE_PIXELS for _u, _h, n in spy.seen)
    assert all(used >= held for used, held, _n in spy.seen), spy.seen
    ov = live.c.overview
    assert live.budget.used(PLOT_BUFFERS) == (
        ov.values.nbytes + ov.index.nbytes + detail.values.nbytes + detail.index.nbytes
    )
    assert live.c.status_text().endswith(" · 1 pixel per 2 × 2 pixels (mean)"), live.c.status_text()
    record_property(
        "gate3_b_stream",
        {
            "parts": len(parts),
            "slices": len(spy.seen),
            "max_used": max(u for u, _h, _n in spy.seen),
            "ms": round(elapsed_ms, 1),
        },
    )


def test_a_worker_region_of_sparse_at_256_mib_is_refused_then_drawn_from_the_overview(
    make_live: Callable[..., LiveRig], huge_sparse: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 256 MiB the child's 38.4 MiB share holds its open file (12.5 MiB) and cannot also hold
    one 8 MiB gzip chunk read (24 MiB: the chunk does not fit the child's chunk cache, so it is
    decoded beside its output) and a band accumulator: the region is refused, retried once at
    twice the stride (refused again: the same chunks), then the overview stays with 5.1's
    status. No raise offer, no banner; the worker lives on."""
    live = make_live(total=256 * MiB, io_region_max_bytes=8 * MiB)
    requests = _sparse_view(live, huge_sparse, monkeypatch)
    failed: list[Any] = []
    live.image.failed.connect(failed.append)
    pid = live.worker_pid()
    r0, r1, c0, c1 = sparse_box(4)
    before = len(requests)
    live.c.on_view(ViewRect(r0, r1, c0, c1), (2048, 2048))
    live.wait(lambda: live.c.status_text().endswith(NOT_ENOUGH) and not live.c.mapping_pending())
    asked = requests[before:]
    assert [(r.kr, r.kc) for r in asked] == [(2, 2), (4, 4)]
    assert [(f.op, f.error.kind) for f in failed] == [("region", "BudgetExceededError")] * 2
    assert live.c.detail is None
    assert live.panel.banner_texts() == []
    assert live.panel.state.state() == "content"
    assert live.worker.pid == pid


# =============================================================================================
# (c) the export dialog on the real export service and worker
# =============================================================================================
@dataclass
class ExportLive:
    qtbot: QtBot
    services: Any
    grid: GridController
    export: ExportService
    settings: Settings
    finished: list[DataExportDone] = field(default_factory=list)
    failed: list[DataExportFailed] = field(default_factory=list)
    requests: list[ExportRequest] = field(default_factory=list)
    ids: Iterator[int] = field(default_factory=lambda: itertools.count(1))

    def wait(self, condition: Callable[[], bool], timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(condition, timeout=timeout)

    def show(self, path: Path, dataset: str) -> int:
        browse = self.services.browse
        file_id: int = browse.open_file(str(path))
        self.wait(lambda: browse.file_info(file_id) is not None)
        c = self.grid
        c.set_viewport(1200, 800)
        c.open(file_id, dataset, None)
        self.wait(lambda: c.phase != "opening")
        self.wait(lambda: c.filled and not c.in_flight)
        return file_id

    def context(self, file_id: int, file_path: Path) -> ExportContext:
        """What the window builds from the grid (W3-C's notes for W4-A), in O(runs)."""
        c = self.grid
        info, spec, geometry = c.info, c.spec, c.geometry
        assert info is not None
        assert spec is not None
        assert geometry is not None
        rows = c.export_rows(0, c.rows.count)
        kind = "vector" if geometry.kind == "plain" else geometry.kind
        return ExportContext(
            file_id=file_id,
            file_path=str(file_path),
            path=info.path,
            name=info.name,
            shape=info.shape,
            slice_spec=spec,
            kind=kind,
            columns=rows.columns,
            col_runs=rows.col_runs,
            ncols=sum(n for _a, n in rows.col_runs),
            hidden=c.layout.hidden_count,
            header_texts=rows.header_texts,
            row_label="row",
            precisions=rows.precisions,
            selection=c.export_selection(),
            open_paths=(os.path.abspath(file_path),),
        )

    def dialog(self, ctx: ExportContext) -> ExportDialog:
        dialog = ExportDialog(
            ctx,
            self.settings,
            worker_available=bool(self.services.worker.available),
            next_id=lambda: next(self.ids),
            is_target=self.export.is_target,
        )

        def on_request(request: ExportRequest) -> None:
            self.requests.append(request)
            try:
                self.export.start(ctx.file_id, request.spec, label=request.label)
            except ValueError as exc:
                dialog.refuse(str(exc))

        dialog.exportRequested.connect(on_request)
        dialog.open()
        return dialog


@pytest.fixture
def export_live(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_runtime: None
) -> Iterator[ExportLive]:
    from tinyh5.app import build_services
    from tinyh5.services.paths import AppPaths

    # every export step sleeps 40 ms in the child, so a cancel and a kill land mid-export
    monkeypatch.setenv("TINYH5_CHILD_HOOK", child_slow.HOOK)
    monkeypatch.setenv(child_slow.EXPORT_STEP_MS_ENV, "40")
    budget = MemoryBudget(512 * MiB)
    paths = AppPaths(tmp_path / "config", tmp_path / "log", tmp_path / "cache")
    services = build_services(
        budget,
        paths,
        start_worker=True,
        check_payloads=True,
        io_context=lambda b, stat: IoContext(b, stat_probe=stat),
    )
    grid = GridController(services.grid, services.browse, MemoryBudget(512 * MiB), metrics=METRICS)
    export = ExportService(services.worker, services.io, services.browse, services.tasks)
    live = ExportLive(qtbot, services, grid, export, Settings(tmp_path / "settings.ini"))
    export.finished.connect(live.finished.append)
    export.failed.connect(live.failed.append)
    try:
        live.wait(lambda: services.worker.state == "ready")
        yield live
    finally:
        grid.close()
        export.shutdown()
        assert services.shutdown(5.0)
        assert len(services.tasks) == 0
        for obj in (grid, export):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.tinyh5-part"))


def _copy_fields(live: ExportLive) -> list[list[str]]:
    c = live.grid
    QGuiApplication.clipboard().setText("")
    with live.qtbot.waitSignal(c.copyFinished, timeout=WAIT_MS):
        assert c.copy(headers=True).action == "started"
    return list(csv.reader(io.StringIO(QGuiApplication.clipboard().text()), delimiter="\t"))


def _in_process(path: Path, spec: ExportSpec, out: Path) -> bytes:
    from tinyh5.core.filehandle import open_file
    from tinyh5.core.slicer import Slicer
    from tinyh5.services import export_jobs as ej

    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    handle = open_file(str(path), budget)
    mine = dataclasses.replace(spec, out_path=str(out), part_path=str(out) + ".part")
    try:
        state = ej.plan_export(slicer, handle, mine, tiles=None)
        try:
            while ej.export_step(state, slicer, handle, check=lambda: None):
                pass
            ej.finish_export(state)
        finally:
            ej.abort_export(state)
    finally:
        handle.close()
        slicer.close()
    data = out.read_bytes()
    out.unlink()
    return data


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL (POSIX)")
def test_export_dialog_on_the_real_service_csv_npy_cancel_and_kill(
    export_live: ExportLive,
    big_table: Path,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    live = export_live
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    file_id = live.show(big_table, "/table")
    c = live.grid
    # --- CSV of a selection: rows 10..2,009 of id, value, flag, kind, code, note
    c.selection.click(10, 0)
    c.selection.shift_click(2009, 5)
    ctx = live.context(file_id, big_table)
    assert ctx.selection is not None
    assert ctx.selection.cells == 2000 * 6
    d = live.dialog(ctx)
    assert d.scope() == "selection"
    d.format_buttons["csv"].click()
    d.row_numbers_box.setChecked(True)
    d.column_names_box.setChecked(True)
    out = out_dir / "selection.csv"
    assert d.export_to(str(out))
    live.wait(lambda: len(live.finished) + len(live.failed) == 1)
    assert live.failed == []
    assert live.finished[0].rows == 2000
    spec = live.requests[-1].spec
    with open(out, encoding="utf-8", newline="") as fh:
        fields = list(csv.reader(fh))
    assert fields == _copy_fields(live)  # the grid's Copy with Headers of the same cells
    assert out.read_bytes() == _in_process(big_table, spec, tmp_path / "ref.csv")
    # --- NPY of a rectangular selection of the fixed fields id, value, flag, kind
    c.selection.click(100, 0)
    c.selection.shift_click(4099, 3)
    d = live.dialog(live.context(file_id, big_table))
    d.format_buttons["npy"].click()
    assert d.problem() is None
    out_npy = out_dir / "selection.npy"
    assert d.export_to(str(out_npy))
    live.wait(lambda: len(live.finished) + len(live.failed) == 2)
    assert live.failed == []
    got = np.load(out_npy)
    with allow_direct_reads(), h5py.File(big_table, "r") as f:
        want = f["/table"][100:4100]
    assert got.shape == (4000,)
    assert got.dtype.names == ("id", "value", "flag", "kind")
    for name in got.dtype.names:
        assert np.array_equal(got[name], want[name]), name
    # --- a cancel of a whole-table CSV leaves no part file and no target
    d = live.dialog(live.context(file_id, big_table))
    d.set_scope("dataset")
    d.format_buttons["csv"].click()
    target = out_dir / "whole.csv"
    assert d.export_to(str(target))
    spec = live.requests[-1].spec
    live.wait(lambda: os.path.exists(spec.part_path))
    live.export.cancel(spec.export_id)
    live.wait(lambda: len(live.failed) == 1)
    assert live.failed[0].cancelled
    assert _parts(out_dir) == []
    assert not target.exists()
    # --- the worker killed mid-export: the I/O thread deletes the part file
    d = live.dialog(live.context(file_id, big_table))
    d.set_scope("dataset")
    assert d.export_to(str(target))
    spec = live.requests[-1].spec
    live.wait(lambda: os.path.exists(spec.part_path))
    pid = live.services.worker.pid
    assert pid is not None
    os.kill(pid, signal.SIGKILL)
    live.wait(lambda: len(live.failed) == 2)
    assert not live.failed[1].cancelled
    assert live.failed[1].error.kind == "WorkerCrashed"
    live.wait(lambda: spec.part_path in live.export.cleanups and not os.path.exists(spec.part_path))
    assert _parts(out_dir) == []
    assert not target.exists()
    assert len(live.services.tasks) == 0
    record_property("gate3_c", {"csv_rows": 2000, "npy_rows": 4000})


# =============================================================================================
# (d) the 6.3 enablement table against the real panels' context
# =============================================================================================
def image_fields(live: LiveRig) -> dict[str, bool]:
    """The 6.3 fields of the Image tab, from the panel's public state (what W4-A's window
    computes)."""
    c = live.c
    info = c.info
    shape = c.shape
    dti = info.dtype_info if info is not None else None
    return {
        "image_available": info is not None and isinstance(image_shape(info), ImageShape),
        "image_shown": live.panel.current() is not None,
        "image_ready": live.canvas is not None and c.phase in ("building", "ready", "stopped"),
        "image_focus": live.panel.has_focus_within(),
        "image_rgb": bool(c.rgb),
        "image_complex": dti is not None and bool(dti.is_complex),
        "image_stack": shape is not None and shape.kind == "stack",
        "image_pixel": c.selected is not None,
    }


def _check_all(registry: ActionRegistry, ctx: ActionContext) -> int:
    registry.update_state(ctx)
    n = 0
    for action_id, action in registry.all().items():
        assert action.isEnabled() == expected_enabled(action_id, ctx), (action_id, ctx)
        n += 1
    return n


def test_the_enablement_table_against_the_real_panels(  # noqa: PLR0917  (fixtures)
    make_live: Callable[..., LiveRig],
    zoo: Path,
    huge_sparse: Path,
    big_table: Path,
    tmp_path: Path,
    qtbot: QtBot,
    icons_theme: IconsTheme,
    record_property: Callable[[str, object], None],
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    registry = ActionRegistry(icons_theme.icons, window)
    a = registry.action
    dataset_row = ref_of(Kind.DATASET)
    checked = 0

    def check(live: LiveRig, **extra: Any) -> ActionContext:
        nonlocal checked
        fields = {**image_fields(live), **extra}
        for selected in (None, dataset_row):
            ctx = context(selected=selected, file_open=selected is not None, files=1, **fields)
            checked += _check_all(registry, ctx)
        return context(**fields)

    complex_file = tmp_path / "complex.h5"
    with h5py.File(complex_file, "w") as f:
        f.create_dataset("z", data=(np.arange(128 * 128).reshape(128, 128) * (1 + 1j)).astype("c8"))
    live = make_live(step_ms=150)
    # nothing shown
    ctx = check(live)
    registry.update_state(ctx)
    assert not a("plot.zoom_in").isEnabled()
    assert not a("image.actual_pixels").isEnabled()
    # building, then stopped: the canvas draws what is built
    live.show(huge_sparse, "/sparse")
    live.wait(lambda: live.c.phase == "building" and live.c.overview is not None)
    ctx = check(live)
    assert ctx.image_ready
    assert ctx.image_shown
    assert ctx.image_available
    registry.update_state(ctx)
    assert a("image.cycle_colormap").isEnabled()
    assert not a("image.cycle_complex").isEnabled()
    live.c.stop_overview()
    live.wait_phase("stopped")
    ctx = check(live)
    assert ctx.image_ready
    # a ready gray image; a selected pixel; the canvas focused
    live.show(zoo, "/images/gray")
    live.wait_phase("ready")
    live.settle()
    ctx = check(live)
    registry.update_state(ctx)
    assert not a("image.show_in_data").isEnabled()
    assert not a("edit.copy").isEnabled()
    live.canvas.pixelClicked.emit((3, 4))
    live.wait(lambda: live.c.selected == (3, 4))
    live.canvas.setFocus()
    live.wait(live.panel.has_focus_within)
    ctx = check(live)
    assert ctx.image_pixel
    assert ctx.image_focus
    registry.update_state(ctx)
    assert a("image.show_in_data").isEnabled()
    assert a("edit.copy").isEnabled()
    # RGB: no colormap, contrast or color bar
    live.show(zoo, "/images/rgb")
    live.wait_phase("ready")
    ctx = check(live)
    assert ctx.image_rgb
    registry.update_state(ctx)
    assert a("image.export_png").isEnabled()
    assert not a("image.cmap_viridis").isEnabled()
    # a stack: the slice actions act on it
    live.show(zoo, "/images/stack")
    live.wait_phase("ready")
    ctx = check(live)
    assert ctx.image_stack
    registry.update_state(ctx)
    assert a("data.next_slice").isEnabled()
    assert a("data.play").isEnabled()
    # complex: Cycle Complex Part
    live.show(complex_file, "/z")
    live.wait_phase("ready")
    ctx = check(live)
    assert ctx.image_complex
    registry.update_state(ctx)
    assert a("image.cycle_complex").isEnabled()
    # nothing shown again
    live.panel.clear()
    ctx = check(live)
    assert not any(getattr(ctx, f) for f in ("image_shown", "image_ready", "image_pixel"))
    # the statistics pane (the real StatsService on the same services) with focus: Copy
    stats = StatsService(
        live.services.io, live.worker, live.services.browse, live.tasks, live.budget, live.settings
    )
    controller = StatsController(stats, live.settings, live.host, budget=live.budget)
    pane = StatsPane(controller, live.host)
    layout = live.host.layout()
    assert isinstance(layout, QVBoxLayout)
    layout.addWidget(pane)  # under the image, in the active window
    try:
        controller.set_active(True)
        names = ("id", "value")
        refs = tuple(ColumnRef("/table", (n,)) for n in names)
        controller.set_target(live.file(big_table), StatsSelection(refs, names, 2, 0))
        live.wait(lambda: len(controller.rows) == 2 and pane.table.isVisible())
        pane.table.setFocus(Qt.FocusReason.TabFocusReason)
        live.wait(pane.has_focus_within)
        ctx = check(live, stats_focus=pane.has_focus_within())
        assert ctx.stats_focus
        assert not ctx.image_focus
        registry.update_state(ctx)
        assert a("edit.copy").isEnabled()
    finally:
        controller.release()
        stats.shutdown()
    record_property("gate3_d_checked", checked)


# =============================================================================================
# the wave's local Protocols are the real classes; the stack shows the real image panel
# =============================================================================================
class _NoGroupStats:
    def group_stats(self, file_id: int, path: str) -> None:
        del file_id, path  # no group statistics are known


def test_the_center_stack_shows_the_real_image_panel(
    make_live: Callable[..., LiveRig], zoo: Path, qtbot: QtBot, icons_theme: IconsTheme
) -> None:
    """``ImageService`` is the controller's ``ImagePortLike``, ``ImagePanel`` the stack's
    ``ImagePage`` and its ``paint_trace.entries`` a watchdog and overlay ``UiTraceSource``
    (rule 62's local Protocols, checked by mypy here); ``CenterStack`` shows the
    real panel on the Image tab, keeps it while the tab of the same dataset changes, and clears
    it for another dataset."""
    live = make_live()
    port: ImagePortLike = live.image
    page: ImagePage = live.panel
    trace: UiTraceSource = live.panel.paint_trace.entries  # watchdog and overlay sources
    assert port is live.image
    icons, theme = icons_theme.icons, icons_theme.theme
    summary = ObjectSummaryPage(
        live.services.browse,
        _NoGroupStats(),
        theme,
        icons,
        fallback_data_font(),
        budget=live.budget,
    )
    stack = CenterStack(
        WelcomePage(theme, icons), summary, empty_selection_state(icons), image=page
    )
    try:
        stack.show()
        opens: list[object] = []
        live.image.opened.connect(opens.append)
        file_id = live.file(zoo)
        stack.show_dataset(file_id, "/images/gray", "image")
        assert stack.page() == "image"
        live.wait_phase("ready")
        assert live.panel.current() == (file_id, "/images/gray")
        stack.show_dataset(file_id, "/images/gray", "summary")
        assert stack.page() == "summary"
        stack.show_dataset(file_id, "/images/gray", "image")  # the same dataset: kept, not reopened
        assert stack.page() == "image"
        assert len(opens) == 1
        assert live.c.phase == "ready"
        stack.show_dataset(file_id, "/images/large", "summary")  # another dataset: the image goes
        assert live.panel.current() is None
        assert live.budget.used(PLOT_BUFFERS) == 0
        assert [part for part, _ns, _ms in trace()].count("image") >= 1  # frames were recorded
    finally:
        layout = live.host.layout()
        assert isinstance(layout, QVBoxLayout)
        layout.addWidget(live.panel)  # the rig releases its panel: take it back from the stack
        shiboken6.delete(stack)

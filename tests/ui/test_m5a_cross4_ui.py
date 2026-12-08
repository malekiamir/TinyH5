"""Milestone 5a gate cross tests after wave 4 (contract 9, "Gate duties", after wave 4 (a)).

All on the real ``MainWindow`` (W4-A) over the real services of ``app.build_services``
(thread-mode I/O, a spawned worker, 512 MiB):

* **The tab-visibility walk.** Every dataset of ``zoo.h5``, ``huge_sparse.h5``,
  ``huge_contig.h5``, ``pandas_store.h5``, ``big_table.h5`` and ``wide_group.h5`` (289) is
  selected in turn: the Image tab and
  View > Show Image are offered exactly for 1.1's golden datasets (``test_image_types.GOLDEN``)
  and for ``image_shape`` of the Inspector's ``NodeInfo``. Once the Image tab is chosen it is
  remembered: every later image opens on it and reaches a settled phase (its first paint, its
  designed state or its error), every other dataset shows Data and keeps the setting.
* **The statistics pane in the window** on big_table with a hidden and a moved column: the
  selected columns in visual order, exact and equal to the ``core.stats`` oracle; then
  ``/series_1e9`` through the worker's scan, equal to its closed form.
* **Export from the copy banner** with the real ``ExportService``: a 50,000 × 3 selection too
  large for Copy, its banner's Export Selection…, a CSV equal byte for byte to the in-process
  export of the emitted spec (visual column order, the hidden column left out, the done notice
  with its size), then an NPY of the same selection whose fields follow the visual order.
* **Quitting during an export and an image build** through ``app.shutdown_app`` (the
  ``aboutToQuit`` path): both run in the worker, slowed by the child hook; the quit saves the
  layout, releases the window, stops the services, ends the worker, leaves no part file and no
  target, no task, no lease, and nothing reaches the window afterwards.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import ZOO_LONGDOUBLE, FixtureStore
from tests.guard import allow_direct_reads
from tests.services import child_slow
from tests.services.test_image_types import GOLDEN
from tests.services.test_stats_service import assert_stats, series_closed_form, table_oracle
from tests.ui.conftest import IMAGE_SETTLED
from tests.ui.test_m5a_cross3_ui import _in_process
from tinyh5.core.budget import PLOT_BUFFERS, READ_SCRATCH
from tinyh5.core.util import fmt_bytes
from tinyh5.services.export_types import ExportSpec
from tinyh5.services.goto import GotoTarget
from tinyh5.services.image_types import image_shape

WAIT_MS = 30_000
#: The ci fixture files walked: every dataset of each (the ``bad`` files are left out).
WALK_FILES = (
    "zoo.h5",
    "huge_sparse.h5",
    "huge_contig.h5",
    "pandas_store.h5",
    "big_table.h5",
    "wide_group.h5",
)


def _wait_enabled(qtbot: QtBot, w: Any, action_id: str, enabled: bool) -> None:
    action = w.registry.action(action_id)
    qtbot.waitUntil(lambda: action.isEnabled() == enabled, timeout=WAIT_MS)


def _trigger(w: Any, action_id: str) -> None:
    action = w.registry.action(action_id)
    assert action.isEnabled(), action_id
    action.trigger()


def _datasets(path: Path) -> list[str]:
    found: list[str] = []
    with allow_direct_reads(), h5py.File(path, "r") as f:
        f.visititems(
            lambda name, obj: found.append("/" + name) if isinstance(obj, h5py.Dataset) else None
        )
    return sorted(found)


def _wait_dialog(qtbot: QtBot, w: Any) -> Any:
    qtbot.waitUntil(lambda: (d := w.export_dialog()) is not None and d.isVisible(), timeout=WAIT_MS)
    return w.export_dialog()


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.tinyh5-part"))


# ----------------------------------------------------------------------- (a) the walk
@pytest.mark.slow  # about 16 s
def test_the_image_tab_follows_image_shape_over_every_ci_dataset(image_window: Any) -> None:
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    settings = w._settings
    tabs = w.center_tabs()
    image_action = w.registry.action("view.center_image")
    remembered = False
    walked = images = 0
    seen_golden: set[tuple[str, str]] = set()
    for filename in WALK_FILES:
        datasets = _datasets(iw.fixture_path(filename))
        file_id = iw.open(filename)
        for dataset in datasets:
            iw.go(file_id, dataset)
            qtbot.waitUntil(
                lambda ds=dataset: (info := w.inspector().info()) is not None and info.path == ds,
                timeout=WAIT_MS,
            )
            info = w.inspector().info()
            expected = (filename, dataset) in GOLDEN
            assert (image_shape(info) is not None) == expected, (filename, dataset)
            want = ("data", "plot", "summary", "image") if expected else ("data", "plot", "summary")
            qtbot.waitUntil(lambda want=want: tabs.tabs() == want, timeout=WAIT_MS)
            qtbot.waitUntil(lambda e=expected: image_action.isEnabled() == e, timeout=WAIT_MS)
            walked += 1
            if expected:
                images += 1
                seen_golden.add((filename, dataset))
                if not remembered:
                    image_action.trigger()
                    remembered = True
                panel = iw.wait_image(file_id, dataset)
                assert panel.controller.phase in IMAGE_SETTLED, (dataset, panel.controller.phase)
                assert tabs.tab() == "image"
            else:
                qtbot.waitUntil(lambda: w.center().page() == "data", timeout=WAIT_MS)
                assert tabs.tab() == "data"
                assert iw.image_panel.current() is None  # another dataset's image was closed
            assert settings.dataset_tab() == ("image" if remembered else "data"), dataset
    assert seen_golden == set(GOLDEN), set(GOLDEN) - seen_golden
    assert images == len(GOLDEN) == 28
    # 289 before Milestone 5b's /netcdf_dsg (6) and /variants (72); x86_64 Linux's zoo.h5 also
    # has /dtypes/longdouble
    assert walked == 367 + ZOO_LONGDOUBLE


# ------------------------------------------------------------- (a) the stats pane
def test_the_stats_pane_in_the_window_equals_the_oracle_with_moved_and_hidden_columns(
    image_window: Any, fixtures: FixtureStore
) -> None:
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    pane, ctl = w.stats_pane(), w.stats_controller()
    big = iw.fixture_path("big_table.h5")
    bt = iw.open("big_table.h5")
    grid = iw.show(bt, "/table")
    gc = grid.controller
    gc.goto(GotoTarget(0, "flag"))
    grid.grid.hide_current_column()
    gc.goto(GotoTarget(0, "ts"))
    grid.grid.move_current_column(-gc.selection.current[1])  # ts to the front
    assert [gc.layout.logical(v) for v in range(3)] == [6, 0, 1]  # ts, id, value
    _trigger(w, "view.column_stats")
    qtbot.waitUntil(lambda: pane.isVisible() and ctl.active, timeout=WAIT_MS)
    gc.selection.click(0, 0)
    gc.selection.shift_click(9, 2)

    def exact(labels: list[str]) -> bool:
        return [r.label for r in ctl.rows] == labels and all(r.phase == "exact" for r in ctl.rows)

    qtbot.waitUntil(lambda: exact(["ts", "id", "value"]), timeout=WAIT_MS)
    oracle = table_oracle(big, "ts", "id", "value")
    for row, name in zip(ctl.rows, ("ts", "id", "value"), strict=True):
        assert_stats(row.stats, oracle[name])
    # the hidden column is never a target: a selection over its old place skips it
    gc.selection.click(0, 2)
    gc.selection.shift_click(0, 3)
    qtbot.waitUntil(lambda: exact(["value", "kind"]), timeout=WAIT_MS)
    # a 1-D dataset of 10^9 rows through the worker's scan
    hs = iw.open("huge_sparse.h5")
    iw.show(hs, "/series_1e9")
    qtbot.waitUntil(lambda: len(ctl.rows) == 1 and ctl.rows[0].phase == "exact", timeout=WAIT_MS)
    assert_stats(ctl.rows[0].stats, series_closed_form(fixtures))
    _trigger(w, "view.column_stats")
    qtbot.waitUntil(lambda: not pane.isVisible() and not ctl.active, timeout=WAIT_MS)


# ------------------------------------------------------- (a) export from the copy banner
@pytest.fixture
def started_specs(image_window: Any, monkeypatch: pytest.MonkeyPatch) -> list[ExportSpec]:
    """Every spec the window hands to the real ``ExportService.start``."""
    export = image_window.window.services.export
    real = export.start
    specs: list[ExportSpec] = []

    def spy(file_id: int, spec: ExportSpec, *, label: str) -> int:
        specs.append(spec)
        return int(real(file_id, spec, label=label))

    monkeypatch.setattr(export, "start", spy)
    return specs


def test_export_from_the_copy_banner_on_the_real_service(
    image_window: Any, started_specs: list[ExportSpec], tmp_path: Path
) -> None:
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    big = iw.fixture_path("big_table.h5")
    bt = iw.open("big_table.h5")
    grid = iw.show(bt, "/table")
    gc = grid.controller
    gc.goto(GotoTarget(0, "flag"))
    grid.grid.hide_current_column()
    gc.goto(GotoTarget(0, "kind"))
    grid.grid.move_current_column(-gc.selection.current[1])  # kind to the front
    assert [gc.layout.logical(v) for v in range(3)] == [3, 0, 1]  # kind, id, value
    gc.selection.click(0, 0)
    gc.selection.shift_click(49_999, 2)  # 150,000 cells: more than Copy's 100,000
    grid.grid.cells.setFocus()
    qtbot.waitUntil(grid.grid.cells.hasFocus, timeout=WAIT_MS)
    _wait_enabled(qtbot, w, "edit.copy", True)
    _trigger(w, "edit.copy")
    qtbot.waitUntil(lambda: grid.late_banner("copy") is not None, timeout=WAIT_MS)
    banner = grid.late_banner("copy")
    (button,) = [b for b in banner.buttons() if b.text() == "Export Selection…"]
    button.click()
    dialog = _wait_dialog(qtbot, w)
    assert dialog.scope() == "selection"
    assert dialog.context.hidden == 1
    assert dialog.context.selection.cells == 150_000
    dialog.format_buttons["csv"].click()
    dialog.row_numbers_box.setChecked(True)
    dialog.column_names_box.setChecked(True)
    out = tmp_path / "selection.csv"
    assert dialog.export_to(str(out))
    qtbot.waitUntil(
        lambda: (w.status().notice_text() or "").startswith("Exported "), timeout=WAIT_MS
    )
    size = out.stat().st_size
    assert (
        w.status().notice_text() == f"Exported 50,000 rows to 'selection.csv' ({fmt_bytes(size)})."
    )
    (spec,) = started_specs
    assert spec.out_path == str(out)
    assert spec.row_spans == ((0, 50_000),)
    data = out.read_bytes()
    assert data == _in_process(big, spec, tmp_path / "oracle.csv")
    lines = data.decode("utf-8").splitlines()
    assert lines[0] == "row,kind,id,value"
    assert len(lines) == 50_001
    assert not _parts(tmp_path)
    qtbot.waitUntil(lambda: w.export_dialog() is None, timeout=WAIT_MS)
    w.activateWindow()
    qtbot.waitUntil(w.isActiveWindow, timeout=10_000)
    # the same selection as NPY: a structured array in the grid's visual order
    _wait_enabled(qtbot, w, "data.export", True)
    _trigger(w, "data.export")
    dialog = _wait_dialog(qtbot, w)
    assert dialog.scope() == "selection"
    dialog.format_buttons["npy"].click()
    npy = tmp_path / "selection.npy"
    assert dialog.export_to(str(npy))
    qtbot.waitUntil(
        lambda: (w.status().notice_text() or "").startswith(
            "Exported 50,000 rows to 'selection.npy'"
        ),
        timeout=WAIT_MS,
    )
    assert w.status().notice_text() == (
        f"Exported 50,000 rows to 'selection.npy' ({fmt_bytes(npy.stat().st_size)})."
    )
    got = np.load(npy, mmap_mode="r")
    assert got.dtype.names == ("kind", "id", "value")
    assert got.shape == (50_000,)
    with allow_direct_reads(), h5py.File(big, "r") as f:
        stored = f["/table"].fields(["kind", "id", "value"])[:50_000]
    for name in ("kind", "id", "value"):
        np.testing.assert_array_equal(np.asarray(got[name]), stored[name])
    del got
    assert not _parts(tmp_path)


# ------------------------------------------- (a) quitting during an export and a build
@pytest.fixture
def slow_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """Slow the spawned worker's overview (150 ms) and export (40 ms) steps; set before the
    ``services`` fixture starts the worker (listed first in the test's arguments)."""
    monkeypatch.setenv("TINYH5_CHILD_HOOK", child_slow.HOOK)
    monkeypatch.setenv(child_slow.STEP_MS_ENV, "150")
    monkeypatch.setenv(child_slow.EXPORT_STEP_MS_ENV, "40")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie child of this process: reap it
        done, _status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    return done == 0


def test_quitting_during_an_export_and_an_image_build(  # noqa: PLR0917  (fixtures)
    slow_child: None,
    image_window: Any,
    started_specs: list[ExportSpec],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    from tinyh5.app import shutdown_app
    from tinyh5.services.worker_client import WorkerClient

    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    services = w.services
    worker = services.worker
    assert isinstance(worker, WorkerClient)
    qtbot.waitUntil(lambda: bool(worker.available) and worker.pid is not None, timeout=WAIT_MS)
    pid = worker.pid
    assert pid is not None
    exits: list[int] = []
    monkeypatch.setattr(os, "_exit", exits.append)  # never leave the test process
    # the export: the whole table to CSV, from the window's dialog
    bt = iw.open("big_table.h5")
    iw.show(bt, "/table")
    _trigger(w, "data.export")
    dialog = _wait_dialog(qtbot, w)
    dialog.set_scope("dataset")
    dialog.format_buttons["csv"].click()
    out = tmp_path / "out"
    out.mkdir()
    target = out / "table.csv"
    assert dialog.export_to(str(target))
    (spec,) = started_specs
    qtbot.waitUntil(lambda: os.path.exists(spec.part_path), timeout=WAIT_MS)
    # the build: /sparse's overview in the worker, from the Image tab
    hs = iw.open("huge_sparse.h5")
    iw.show_image(hs, "/sparse", phases=("building",))
    assert iw.image.phase == "building"
    assert services.export.running() == (spec.export_id,)
    assert len(services.tasks) == 2
    after: list[object] = []
    for signal in (
        services.export.finished,
        services.export.failed,
        services.image.updated,
        services.image.failed,
    ):
        signal.connect(after.append)
    notice = w.status().notice_text()
    t0 = time.perf_counter()
    assert shutdown_app(w, services, w._settings, timeout=5.0) is True
    quit_ms = (time.perf_counter() - t0) * 1e3
    assert exits == []
    qtbot.wait(200)  # queued deliveries get their pass (nothing may arrive)
    assert after == []
    assert w.status().notice_text() == notice
    assert w.export_boxes() == []
    assert w.export_dialog() is None
    assert len(services.tasks) == 0
    qtbot.waitUntil(lambda: not _alive(pid), timeout=10_000)
    qtbot.waitUntil(lambda: not os.path.exists(spec.part_path), timeout=10_000)
    assert sorted(p.name for p in out.iterdir()) == []
    assert services.budget.used(PLOT_BUFFERS) == 0, services.budget.snapshot()
    assert services.budget.used(READ_SCRATCH) == 0, services.budget.snapshot()
    record_property("m5a_quit_ms", round(quit_ms, 1))

# mypy: disable-error-code="unreachable"
# (the panel's properties are read again after each step; mypy keeps their narrowing)
"""``ImagePanel`` (Milestone 5a contract 4.4.3, 5.1, 5.4, 8.2), first on ``FakeImage`` and a
browse fake that serves its ``NodeInfo``\\ s (every state on demand, fault injection), then, in
the last section, on the real ``ImageService``, ``BrowseService`` and a spawned worker
(``tests/ui/imagelive.py``, 512 MiB; gate 3 (a)): the 5.1 matrix on ci fixtures and tmp files
(each reason text, loading until the runtime is ready, building with the chip, stopped and
Build Overview Again, a worker restart and a crash during the ``/sparse`` build, the worker
unavailable and restarted, ``/bigchunk_128m``'s raise offer and the raise held, an unavailable
filter, the VDS banner), ``/images/stack``'s Play, RGB controls, the PNG export and
``release()``.

* **The 5.1 matrix with exact strings:** loading until the runtime is ready, "Cannot show
  images", every empty-state reason (wrong rank, null, scalar, not numeric, zero-size) with Show
  Data, building with the "Approximate" chip outside the scene and the skeleton backdrop,
  complete (status line with min and max), stopped and Build Overview Again, the worker
  unavailable and Restart Background Worker, a crash during a build, a partial failure, the
  error state with the "Show with a temporary … raise" offer and the raise held banner, an
  unavailable filter, the VDS banner with Show Sources, the readout lines.
* **Controls:** colormap, contrast and Low/High (a refused Low ≥ High), the color bar, the
  complex part; RGB disables the colour controls with their tooltip; a stack's slice bar steps
  and plays through every slice.
* **Show Pixel in Data**, Copy, the PNG export at 2× and its dialog, focus order and accessible
  names; ``release()`` returns ``plot_buffers`` and ``decoded_strings``.
"""

from __future__ import annotations

import dataclasses
import os
import re
import signal
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import QFileDialog, QPushButton, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.browse import FakeBrowse, SGroup
from tests.fakes.grid import synthetic_info
from tests.fakes.image import FakeImage, Linear
from tests.guard import allow_direct_reads
from tests.ui.conftest import IconsTheme
from tests.ui.imagelive import LiveRig, live_rigs
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError, FilterUnavailableError
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.util import GiB, MiB
from tinyh5.services.errorinfo import error_info
from tinyh5.services.plot_jobs import vds_missing_text
from tinyh5.services.settings import Settings
from tinyh5.services.tasks import TaskRegistry
from tinyh5.ui import errors
from tinyh5.ui.image import colormaps
from tinyh5.ui.image.controller import (
    BANNER_RAISE_HELD,
    BANNER_STOPPED,
    BANNER_WORKER_CRASHED,
    BANNER_WORKER_UNAVAILABLE,
)
from tinyh5.ui.image.model import READOUT_IDLE
from tinyh5.ui.image.panel import (
    APPROXIMATE_NAME,
    DIALOG_FILTER,
    DIALOG_TITLE,
    ImagePanel,
)
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.widgets.banner import Banner

pytestmark = pytest.mark.gui

WAIT_MS = 15_000
FILE_PATH = "/virtual/images.h5"
EMPTY_TITLE = "Cannot show this image"


# =============================================================================================
# the rig
# =============================================================================================
class ImageBrowse(FakeBrowse):
    """``FakeBrowse`` whose ``inspect`` answers the ``NodeInfo`` of ``FakeImage``'s datasets
    (and of datasets registered with :meth:`add_info`)."""

    def __init__(self, budget: MemoryBudget, image: FakeImage) -> None:
        super().__init__(budget, delay_ms=0)
        self.image = image
        self.infos: dict[tuple[int, str], NodeInfo] = {}

    def add_info(self, file_id: int, info: NodeInfo) -> None:
        self.infos[(file_id, info.path)] = info

    def _inspect(self, rec: Any, path: str) -> NodeInfo:
        key = (int(rec.file_id), normalize_path(path))
        if key in self.infos:
            return self.infos[key]
        try:
            return self.image.info(*key)
        except KeyError:
            return super()._inspect(rec, path)


@dataclass
class Rig:
    qtbot: QtBot
    image: FakeImage
    browse: ImageBrowse
    panel: ImagePanel
    budget: MemoryBudget
    runtime: PlotRuntime
    host: QWidget
    settings: Settings
    tasks: TaskRegistry
    file_id: int = 0
    notices: list[str] = field(default_factory=list)
    picked: list[Any] = field(default_factory=list)
    exported: list[str] = field(default_factory=list)
    signals: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        p = self.panel
        p.noticeRequested.connect(self.notices.append)
        p.pixelPicked.connect(self.picked.append)
        p.exportFinished.connect(self.exported.append)
        for name in ("showDataRequested", "restartWorkerRequested", "showSummaryRequested"):
            getattr(p, name).connect(lambda *_a, n=name: self._count(n))

    def _count(self, name: str) -> None:
        self.signals[name] = self.signals.get(name, 0) + 1

    @property
    def c(self) -> Any:
        return self.panel.controller

    @property
    def canvas(self) -> Any:
        return self.panel.canvas()

    def show(self, path: str) -> None:
        self.panel.show_dataset(self.file_id, path)

    def wait(self, condition: Callable[[], bool], timeout: int = WAIT_MS) -> None:
        self.qtbot.waitUntil(condition, timeout=timeout)

    def settle(self) -> None:
        c, image = self.c, self.image
        self.wait(lambda: not c.mapping_pending() and image.pending() == 0)

    def wait_page(self, name: str) -> None:
        self.wait(lambda: self.panel.state.state() == name)

    def wait_phase(self, *phases: str) -> None:
        self.wait(lambda: self.c.phase in phases)


@pytest.fixture
def make_rig(
    qtbot: QtBot, settings: Settings, icons_theme: IconsTheme, app_runtime: None
) -> Iterator[Callable[..., Rig]]:
    made: list[tuple[Rig, int, int]] = []

    def make(*, ready: bool = True, runtime: PlotRuntime | None = None, **kw: Any) -> Rig:
        budget = MemoryBudget(512 * MiB)
        plot0, strings0 = budget.used(PLOT_BUFFERS), budget.used(DECODED_STRINGS)
        tasks = TaskRegistry()
        kw.setdefault("delay_ms", 0)
        image = FakeImage(tasks=tasks, **kw)
        browse = ImageBrowse(budget, image)
        browse.add_synthetic(FILE_PATH, SGroup({}))
        host = QWidget()
        if runtime is None:
            runtime = PlotRuntime(host)
            if ready:
                runtime.ensure_ready()
        panel = ImagePanel(
            image,
            browse,
            budget,
            settings,
            runtime,
            icons_theme.icons,
            host,
            theme=icons_theme.theme,
        )
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        host.resize(1400, 900)
        qtbot.addWidget(host)
        host.show()
        qtbot.waitExposed(host)
        rig = Rig(qtbot, image, browse, panel, budget, runtime, host, settings, tasks)
        opened: list[object] = []
        browse.fileOpened.connect(opened.append)
        rig.file_id = browse.open_file(FILE_PATH)
        qtbot.waitUntil(lambda: bool(opened), timeout=WAIT_MS)
        made.append((rig, plot0, strings0))
        return rig

    yield make
    for rig, plot0, strings0 in made:
        rig.panel.release()
        assert rig.budget.used(PLOT_BUFFERS) == plot0, rig.budget.snapshot()
        assert rig.budget.used(DECODED_STRINGS) == strings0, rig.budget.snapshot()
        rig.image.shutdown()
        rig.browse.close()
        rig.host.deleteLater()
        rig.image.deleteLater()
        rig.browse.deleteLater()
        rig.tasks.deleteLater()


@pytest.fixture
def rig(make_rig: Callable[..., Rig]) -> Rig:
    return make_rig()


def _marked(path: str, dtype: str, shape: tuple[int, ...] | None) -> NodeInfo:
    return dataclasses.replace(synthetic_info(path, dtype, shape), class_name="IMAGE")


# =============================================================================================
# 5.1: loading, cannot, empty states
# =============================================================================================
def test_loading_until_the_runtime_is_ready(make_rig: Callable[..., Rig]) -> None:
    r = make_rig(ready=False)
    r.image.add_image(r.file_id, "/gray", shape=(256, 256), dtype="u1")
    r.show("/gray")
    r.wait_phase("ready")
    r.wait_page("loading")  # pyqtgraph not ready: the skeleton, never a frozen spinner
    assert r.canvas is None
    r.runtime.ensure_ready()
    assert r.canvas is not None
    r.wait_page("content")
    r.settle()
    assert r.panel.status_text() == "256 × 256 pixels · min 0 · max 255 · every pixel drawn"
    assert r.panel.readout_text() == READOUT_IDLE


def test_cannot_show_images_when_the_import_fails(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch, qtbot: QtBot
) -> None:
    holder = QWidget()
    qtbot.addWidget(holder)
    runtime = PlotRuntime(holder)
    monkeypatch.setitem(sys.modules, "pyqtgraph", None)
    failures: list[str] = []
    runtime.failed.connect(failures.append)
    runtime.start()
    qtbot.waitUntil(lambda: bool(failures), timeout=WAIT_MS)
    monkeypatch.undo()
    r = make_rig(runtime=runtime)
    r.image.add_image(r.file_id, "/gray", shape=(128, 128), dtype="f4")
    r.show("/gray")
    r.wait_page("error")
    es = r.panel.state.error_state
    assert (es.title(), es.message()) == (
        "Cannot show images",
        "The plotting library could not be loaded.",
    )
    assert es.action_buttons() == []
    assert "pyqtgraph" in es.details_widget().toPlainText()
    assert r.canvas is None


@pytest.mark.parametrize(
    ("dtype", "shape", "message"),
    [
        (
            "u1",
            (4, 4, 4, 4),
            (
                "This dataset is marked as an image (CLASS=IMAGE) but has 4 dimensions; images "
                "need 2 or 3."
            ),
        ),
        (
            "u1",
            None,
            (
                "This dataset is marked as an image (CLASS=IMAGE) but has a null dataspace: no "
                "pixels."
            ),
        ),
        ("u1", (), "This dataset is marked as an image (CLASS=IMAGE) but holds a single value."),
        ("S8", (64, 64), "Its values are text. Images need numbers, booleans or enums."),
        ("f4", (0, 64), "This image has no pixels (shape 0 × 64)."),
    ],
)
def test_empty_states_with_show_data(
    rig: Rig, dtype: str, shape: tuple[int, ...] | None, message: str
) -> None:
    rig.browse.add_info(rig.file_id, _marked("/marked", dtype, shape))
    rig.show("/marked")
    rig.wait_page("empty")
    es = rig.panel.empty_state
    assert (es.title(), es.message()) == (EMPTY_TITLE, message)
    button = es.button()
    assert button is not None
    assert button.text() == "Show Data"
    button.click()
    assert rig.signals.get("showDataRequested") == 1
    assert rig.panel.status_text() == ""
    assert rig.image.calls("open") == []  # nothing to read


# =============================================================================================
# 5.1: building, complete, stopped, worker, crash, failures
# =============================================================================================
def test_building_with_the_chip_then_complete(make_rig: Callable[..., Rig]) -> None:
    r = make_rig(overview_parts=4)
    r.image.op_delays["overview"] = 150
    r.image.add_image(r.file_id, "/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
    r.show("/big")
    r.wait_phase("building")
    r.wait(r.panel.chip.isVisible)
    chip = r.panel.chip
    assert chip.text() == "Approximate"
    assert chip.objectName() == "imageApproximate"
    assert chip.accessibleName() == APPROXIMATE_NAME
    assert chip.parent() is r.panel.image_area  # outside the scene
    assert r.panel.status_text().startswith("Overview ")
    assert "% built" in r.panel.status_text()
    assert len(r.tasks) == 1  # the worker build's task "Building image overview of big"
    r.wait(lambda: bool(r.tasks.tasks()) or r.c.phase == "ready")
    assert r.canvas._backdrop.isVisible()  # unbuilt rows over the skeleton colour
    r.wait_phase("ready")
    r.settle()
    assert not r.panel.chip.isVisible()
    assert not r.canvas._backdrop.isVisible()
    fr, fc = r.c.factors
    assert r.panel.status_text() == (
        "1,048,576 × 4,096 pixels · min 0.0 · max 1056765.0 · drawn from the overview "
        f"(1 pixel per {fr:,} × {fc:,} pixels) · stretched to fit"
    )


def test_stopped_and_build_overview_again(make_rig: Callable[..., Rig]) -> None:
    r = make_rig(overview_parts=5)
    r.image.op_delays["overview"] = 200
    r.image.add_image(r.file_id, "/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
    r.show("/big")
    r.wait(lambda: r.c.overview is not None)  # one partial drawn
    r.c.stop_overview()
    r.wait_phase("stopped")
    status = r.panel.status_text()
    assert status.startswith("Overview stopped at ")
    assert status.endswith("%")
    percent = status.removeprefix("Overview stopped at ").removesuffix("%")
    banner = r.panel.late_banner(BANNER_STOPPED)
    assert banner is not None
    assert banner.message() == (
        f"The image overview stopped at {percent}%; zooming in reads pixels directly."
    )
    assert r.panel.chip.isVisible()
    banner.actionTriggered.emit("build_again")
    r.wait_phase("ready")
    r.settle()
    assert r.panel.late_banner(BANNER_STOPPED) is None
    assert len(r.image.calls("rebuild_overview")) == 1


def test_worker_unavailable_banner_and_restart(make_rig: Callable[..., Rig]) -> None:
    r = make_rig()
    r.image.set_worker_available(False)
    r.image.add_image(r.file_id, "/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
    r.show("/big")
    r.wait_phase("ready")
    r.wait(lambda: bool(r.panel.banner_texts()))
    assert r.panel.banner_texts() == [
        (
            "Background work stopped, so the image overview cannot be built. Zoomed-in views still "
            "read pixels directly."
        )
    ]
    banner = r.panel.late_banner("worker_unavailable")
    assert banner is not None
    banner.actionTriggered.emit("restart_worker")
    assert r.signals.get("restartWorkerRequested") == 1
    r.image.set_worker_available(True)
    r.browse.set_worker_state("ready")  # the window restarted it
    r.wait(lambda: r.c.opened is not None and r.c.opened.flow == "worker_build")
    r.wait_phase("ready")
    r.wait(lambda: r.panel.banner_texts() == [])


def test_a_crash_during_the_build(make_rig: Callable[..., Rig]) -> None:
    r = make_rig(overview_parts=5)
    r.image.op_delays["overview"] = 200
    r.image.add_image(r.file_id, "/sparse", shape=(2**20, 2**12), dtype="f8", linear=Linear())
    r.show("/sparse")
    r.wait(lambda: r.c.overview is not None)
    r.image.crash_worker()
    r.wait(lambda: bool(r.panel.banner_texts()))
    assert r.panel.banner_texts() == [
        "The background worker stopped while building the overview of 'sparse'."
    ]
    banner = r.panel.late_banner("worker_crashed")
    assert banner is not None
    texts = [b.text() for b in banner.findChildren(QPushButton)]
    assert {"Retry", "Details", "Copy"} <= set(texts)
    banner.actionTriggered.emit("copy")
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert "worker" in clipboard.text().lower()
    banner.actionTriggered.emit("retry")
    r.wait_phase("ready")
    r.wait(lambda: r.panel.banner_texts() == [])


def test_partial_failure_banner(make_rig: Callable[..., Rig]) -> None:
    r = make_rig(overview_parts=4)
    r.image.add_image(r.file_id, "/img", shape=(1024, 1024), dtype="f4")
    r.image.fail("overview", after=2)
    r.show("/img")
    r.wait(lambda: bool(r.panel.banner_texts()))
    assert r.panel.banner_texts() == ["Some pixels could not be read; they are left blank."]


def test_raise_offer_and_raise_held(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(errors, "memory_ceiling_bytes", lambda: 16 * GiB)
    exc = BudgetExceededError(200 * MiB, 50 * MiB, account="read_scratch")
    exc.required_raise = 150 * MiB
    rig.image.add_image(rig.file_id, "/bigchunk", shape=(8192, 8192), dtype="f4", linear=Linear())
    rig.image.fail("open", error_info(exc))
    rig.show("/bigchunk")
    rig.wait_page("error")
    es = rig.panel.state.error_state
    assert es.title() == "Not enough memory budget"
    (button,) = es.action_buttons()
    assert button.text() == "Show with a temporary 150 MB raise"
    button.click()
    rig.wait_phase("ready", "building")
    opens = [c.args["request"] for c in rig.image.calls("open")]
    assert opens[-1].allow_temporary_budget == 150 * MiB
    rig.wait(lambda: bool(rig.panel.banner_texts()))
    assert rig.panel.banner_texts()[0] == "Showing with a temporary 150 MB memory raise."
    banner = rig.panel.late_banner("raise_held")
    assert banner is not None
    banner.actionTriggered.emit("stop_raise")
    assert rig.panel.late_banner("raise_held") is None
    assert rig.image.calls("end_raise")


def test_unavailable_filter_and_vds_banner(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/filtered", shape=(256, 256), dtype="f4")
    rig.image.fail("open", error_info(FilterUnavailableError(32008, "bitshuffle")))
    rig.show("/filtered")
    rig.wait_page("error")
    assert rig.panel.state.error_state.title() == "Filter not available"
    text = vds_missing_text(2)
    rig.image.add_image(rig.file_id, "/vds", shape=(400, 128), dtype="f4", warnings=(text,))
    rig.show("/vds")
    rig.wait_phase("ready")
    rig.wait(lambda: text in rig.panel.banner_texts())
    box = rig.panel.open_box
    assert box.isVisible()
    (vds,) = box.findChildren(Banner)
    vds.actionTriggered.emit("show_sources")
    assert rig.signals.get("showSummaryRequested") == 1


# =============================================================================================
# controls, readout, selection
# =============================================================================================
def test_controls_colormap_contrast_and_colorbar(rig: Rig) -> None:
    values = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
    rig.image.add_image(rig.file_id, "/img", shape=(256, 256), dtype="f4", values=values)
    rig.show("/img")
    rig.wait_phase("ready")
    rig.settle()
    ct = rig.panel.controls
    canvas = rig.canvas
    assert ct.colormap.currentText() == "Viridis"  # f4: the setting's map
    assert np.array_equal(canvas.lut(), colormaps.lut("viridis"))
    ct.colormap.setCurrentIndex(ct.colormap.findData("magma"))
    ct.colormap.activated.emit(ct.colormap.currentIndex())
    assert rig.c.colormap == "magma"
    assert np.array_equal(canvas.lut(), colormaps.lut("magma"))
    assert rig.settings.image_colormap() == "magma"
    # Low/High typed: Custom; Low >= High refused
    ct.low.setText("10")
    ct.low.setModified(True)
    ct.high.setText("5")
    ct.high.setModified(True)
    ct.low.editingFinished.emit()
    assert ct.error.isVisibleTo(ct)
    assert ct.error.text() == "Low must be below High."
    assert rig.c.contrast == "auto"
    ct.high.setText("1000")
    ct.high.setModified(True)
    ct.high.editingFinished.emit()
    assert not ct.error.isVisibleTo(ct)
    assert rig.c.contrast == "custom"
    assert ct.contrast.currentText() == "Custom"
    rig.settle()
    assert canvas.colorbar_texts() == ("10.0", "1000.0") or canvas.colorbar_texts() == (
        "10",
        "1000",
    )
    # the color bar
    ct.colorbar.click()
    assert not rig.c.colorbar
    assert not canvas.colorbar_visible()
    assert rig.settings.image_colorbar() is False
    rig.panel.set_colorbar(True)
    assert canvas.colorbar_visible()
    # cycle through the menus' commands
    rig.panel.cycle_colormap()
    assert rig.c.colormap == "gray"
    rig.panel.cycle_contrast()
    assert rig.c.contrast == "auto"
    rig.panel.set_contrast("minmax")
    rig.settle()
    assert ct.contrast.currentText() == "Min to Max"
    assert ct.low.text()
    assert ct.high.text()
    shown = rig.c.levels
    custom = ct.contrast.findData("custom")
    ct.contrast.setCurrentIndex(custom)
    ct.contrast.activated.emit(custom)  # Custom from the list keeps the levels shown
    assert rig.c.contrast == "custom"
    assert rig.c.levels == shown
    assert not ct.error.isVisibleTo(ct)


def test_rgb_disables_the_colour_controls(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/rgb", shape=(256, 256, 3), dtype="u1", class_name="IMAGE")
    rig.show("/rgb")
    rig.wait_phase("ready")
    rig.settle()
    ct = rig.panel.controls
    for widget in (ct.colormap, ct.contrast, ct.low, ct.high, ct.colorbar):
        assert not widget.isEnabled()
        assert widget.toolTip() == "Colour images are shown as stored."
    assert not rig.canvas.colorbar_visible()
    assert rig.panel.status_text().startswith("256 × 256 pixels · RGB")


def test_readout_selection_copy_and_show_in_data(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/img", shape=(256, 256), dtype="i2")
    rig.show("/img")
    rig.wait_phase("ready")
    rig.settle()
    canvas = rig.canvas
    assert rig.panel.readout_text() == READOUT_IDLE
    canvas.pixelHovered.emit((10, 20))
    assert rig.panel.readout_text() == "Row 10 · Column 20 · 50"
    canvas.pixelHovered.emit(None)
    canvas.pixelClicked.emit((3, 4))
    rig.settle()
    rig.wait(lambda: rig.panel.readout_text() == "Selected: Row 3 · Column 4 · 11")
    assert canvas.selected() == (3, 4)
    assert rig.panel.copy_readout() == "3\t4\t11"
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert clipboard.text() == "3\t4\t11"
    assert rig.panel.show_selected_in_data()
    assert rig.picked == [(rig.file_id, "/img", (3, 4))]
    description = canvas.accessibleDescription()
    assert description.startswith("256 × 256 pixels; Viridis; contrast ")
    assert description.endswith("; Selected: Row 3 · Column 4 · 11")
    assert canvas.accessibleName() == "Image of img"


def test_stack_slider_and_play(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/stack", shape=(16, 128, 128), dtype="i2")
    rig.show("/stack")
    rig.wait_phase("ready")
    rig.settle()
    bar = rig.panel.controls.slice_bar
    assert bar is not None
    assert list(bar.rows) == [0]
    rig.panel.step_slice(1)
    rig.wait(lambda: rig.c.index == (1, 0, 0))
    rig.wait_phase("ready")
    shown: list[tuple[int, ...]] = []
    rig.c.planeShown.connect(lambda: shown.append(rig.c.index))
    rig.panel.play(True)
    rig.wait(lambda: rig.c.index == (15, 0, 0) and not bar.playing, timeout=30_000)
    rig.settle()
    assert [i[0] for i in shown] == list(range(2, 16))  # every slice drawn once
    canvas = rig.canvas
    canvas.pixelHovered.emit((1, 1))
    assert rig.panel.readout_text() == "Row 1 · Column 1 · 15003"  # 1 + 2 + 1000·15


def test_complex_part_control(rig: Rig) -> None:
    values = (np.arange(128 * 128).reshape(128, 128) * (1 + 1j)).astype("c8")
    rig.image.add_image(rig.file_id, "/z", shape=(128, 128), dtype="c8", values=values)
    rig.show("/z")
    rig.wait_phase("ready")
    ct = rig.panel.controls
    assert ct.part.isVisibleTo(ct)
    assert ct.part.currentText() == "Magnitude"
    rig.panel.cycle_complex()
    rig.wait(lambda: rig.c.part == Selector.PHASE)
    assert ct.part.currentText() == "Phase"


# =============================================================================================
# export, focus, release
# =============================================================================================
def test_png_export_at_twice_the_size(rig: Rig, tmp_path: Path) -> None:
    rig.image.add_image(rig.file_id, "/img", shape=(256, 256), dtype="f4")
    rig.show("/img")
    rig.wait_phase("ready")
    rig.settle()
    target = tmp_path / "img.png"
    rig.panel.export_to(str(target))
    rig.wait(lambda: bool(rig.notices))
    size = target.stat().st_size
    assert rig.notices[-1].startswith("Exported 'img.png' (")
    assert rig.exported == [str(target)]
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    image = QImage(str(target))
    viewport = rig.canvas.viewport()
    assert (image.width(), image.height()) == (viewport.width() * 2, viewport.height() * 2)
    assert size > 0
    assert rig.settings.export_dir() == str(tmp_path)
    # a folder that does not exist: the late banner
    rig.panel.export_to(str(tmp_path / "missing" / "x.png"))
    rig.wait(lambda: rig.panel.late_banner("export") is not None)
    message = rig.panel.banner_texts()[-1]
    assert message.startswith("Could not export 'x.png': ")


def test_png_export_dialog(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/group/frame", shape=(128, 128), dtype="f4")
    rig.show("/group/frame")
    rig.wait_phase("ready")
    rig.panel.export_png()
    dialog = rig.panel.findChild(QFileDialog, "imageExportPNG")
    assert dialog is not None
    try:
        assert dialog.windowTitle() == DIALOG_TITLE
        assert dialog.nameFilters() == [DIALOG_FILTER]
        assert not dialog.testOption(QFileDialog.Option.DontConfirmOverwrite)
        selected = dialog.selectedFiles()
        assert selected
        assert selected[0].endswith("frame.png")
        assert not dialog.isModal() or dialog.windowModality() != Qt.WindowModality.ApplicationModal
    finally:
        dialog.close()


def test_focus_order_and_accessible_names(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/stack", shape=(4, 128, 128), dtype="i2")
    rig.show("/stack")
    rig.wait_phase("ready")
    order = rig.panel.tab_order()
    ct = rig.panel.controls
    assert order[0] is rig.canvas
    names = [w.accessibleName() for w in order[1:6]]
    assert names == ["Colormap", "Contrast", "Low", "High", "Color bar"]
    bar = ct.slice_bar
    assert bar is not None
    assert bar.accessibleName() == "Slice controls"
    assert set(bar.tab_order()) <= set(order)
    rig.canvas.setFocus()
    assert rig.panel.has_focus_within()
    chain: list[QWidget] = [rig.canvas]
    widget: QWidget | None = rig.canvas
    for _ in range(len(order) * 4):
        widget = widget.nextInFocusChain() if widget is not None else None
        if widget is not None and widget in order and widget not in chain:
            chain.append(widget)
    assert chain[: len(order)] == order  # Tab goes canvas -> controls -> slice bar


def test_show_again_keeps_the_image_and_the_state_comes_back(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/a", shape=(256, 256), dtype="f4")
    rig.image.add_image(rig.file_id, "/b", shape=(256, 256), dtype="f4")
    rig.show("/a")
    rig.wait_phase("ready")
    opens = len(rig.image.calls("open"))
    rig.show("/a")  # the same dataset: kept
    assert len(rig.image.calls("open")) == opens
    rig.panel.set_colormap("magma")
    rig.show("/b")
    rig.wait_phase("ready")
    assert rig.c.colormap == "magma"  # the setting followed the last choice
    rig.panel.set_colormap("gray")
    rig.show("/a")
    rig.wait_phase("ready")
    assert rig.c.colormap == "magma"  # /a's session state
    rig.panel.clear()
    assert rig.panel.current() is None
    assert rig.c.phase == "idle"


def test_a_closed_file_leaves_the_image(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/img", shape=(256, 256), dtype="f4")
    rig.show("/img")
    rig.wait_phase("ready")
    rig.browse.close_file(rig.file_id)
    assert rig.panel.current() is None
    assert rig.budget.used(PLOT_BUFFERS) == 0


def test_a_refreshed_file_opens_the_image_again(rig: Rig) -> None:
    rig.image.add_image(rig.file_id, "/img", shape=(256, 256), dtype="f4")
    rig.show("/img")
    rig.wait_phase("ready")
    rig.panel.set_colormap("magma")
    inspects = len(rig.browse.calls("inspect"))
    opens = len(rig.image.calls("open"))
    rig.browse.set_file_state(rig.file_id, "changed")
    rig.wait(lambda: len(rig.image.calls("open")) > opens)
    rig.wait_phase("ready")
    assert len(rig.browse.calls("inspect")) == inspects + 1  # described afresh
    assert rig.c.colormap == "magma"  # the view's choices are kept


def test_theme_switch_recolours_the_canvas(rig: Rig, icons_theme: IconsTheme) -> None:
    rig.image.add_image(rig.file_id, "/img", shape=(256, 256), dtype="f4")
    rig.show("/img")
    rig.wait_phase("ready")
    before = rig.canvas.backgroundBrush().color().name()
    icons_theme.theme.set_preference("dark")
    after = rig.canvas.backgroundBrush().color().name()
    assert after != before
    icons_theme.theme.set_preference("light")
    assert rig.canvas.backgroundBrush().color().name() == before


def test_release_while_building(make_rig: Callable[..., Rig]) -> None:
    r = make_rig(overview_parts=6)
    r.image.op_delays["overview"] = 200
    r.image.add_image(r.file_id, "/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
    r.show("/big")
    r.wait(lambda: r.c.overview is not None)
    r.panel.release()
    assert r.budget.used(PLOT_BUFFERS) == 0
    assert len(r.tasks) == 0
    r.qtbot.wait(300)
    assert r.c.phase == "idle"


def test_a_chunk_too_large_offers_a_raise(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from tinyh5.core.errors import ChunkTooLargeError

    monkeypatch.setattr(errors, "memory_ceiling_bytes", lambda: 64 * GiB)
    rig.image.add_image(
        rig.file_id, "/bigchunk_2g", shape=(16384, 32768), dtype="f4", linear=Linear()
    )
    exc = ChunkTooLargeError(2 * GiB, 77 * MiB)
    exc.required_raise = 2 * GiB
    rig.image.fail("open", error_info(exc))
    rig.show("/bigchunk_2g")
    rig.wait_page("error")
    es = rig.panel.state.error_state
    assert es.title() == "Chunk too large for memory budget"
    (button,) = es.action_buttons()
    assert button.text() == "Show with a temporary 2.0 GB raise"


# =============================================================================================
# the real ImageService, BrowseService and worker (8.2's harness; gate 3 (a))
# =============================================================================================
SPARSE_SIZE = "1,049,076 × 131,372 pixels"
#: The child sleeps this long before each overview step: ``/sparse``'s dozen read steps then
#: take about two seconds, long enough to stop, restart or kill the build in the middle.
SLOW_STEP_MS = 150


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


def _stored(path: Path, dataset: str, selection: Any = ()) -> Any:
    with allow_direct_reads(), h5py.File(path, "r") as f:
        return f[dataset][selection]


def _building(live: LiveRig) -> None:
    """The ``/sparse`` worker build is under way: its task shown, at least one part drawn."""
    live.wait(lambda: live.c.phase == "building" and live.c.overview is not None)
    live.wait(
        lambda: any(t.label == "Building image overview of sparse" for t in live.tasks.tasks())
    )


def test_live_empty_states_with_exact_texts(
    make_live: Callable[..., LiveRig], tmp_path: Path
) -> None:
    """Each 5.1 reason text from a real file through ``BrowseService.inspect``; Show Data;
    nothing opened in the service."""
    path = tmp_path / "marked.h5"
    with h5py.File(path, "w") as f:
        made = {
            "rank4": f.create_dataset("rank4", shape=(4, 4, 4, 4), dtype="u1"),
            "null": f.create_dataset("null", data=h5py.Empty("u1")),
            "scalar": f.create_dataset("scalar", data=np.uint8(3)),
            "text": f.create_dataset("text", shape=(64, 64), dtype="S8"),
            "zero": f.create_dataset("zero", shape=(0, 64), dtype="f4"),
        }
        for dataset in made.values():
            dataset.attrs["CLASS"] = np.bytes_(b"IMAGE")
    prefix = "This dataset is marked as an image (CLASS=IMAGE) but "
    cases = {
        "/rank4": prefix + "has 4 dimensions; images need 2 or 3.",
        "/null": prefix + "has a null dataspace: no pixels.",
        "/scalar": prefix + "holds a single value.",
        "/text": "Its values are text. Images need numbers, booleans or enums.",
        "/zero": "This image has no pixels (shape 0 × 64).",
    }
    live = make_live()
    opens: list[object] = []
    live.image.opened.connect(opens.append)
    for n, (dataset, message) in enumerate(cases.items(), start=1):
        live.show(path, dataset)
        want = (live.ids[str(path)], dataset)

        def shown(want: tuple[int, str] = want) -> bool:
            return (
                live.panel.state.state() == "empty"
                and live.c.empty_reason is not None
                and live.panel.current() == want
            )

        live.wait(shown)
        es = live.panel.empty_state
        assert (es.title(), es.message()) == (EMPTY_TITLE, message), dataset
        button = es.button()
        assert button is not None
        assert button.text() == "Show Data"
        button.click()
        assert live.signals.get("showDataRequested") == n
    assert opens == []  # nothing to read


def test_live_loading_until_the_runtime_is_ready_then_an_io_build(
    make_live: Callable[..., LiveRig], zoo: Path
) -> None:
    """Loading while pyqtgraph is not ready, then ``/images/large`` built on the I/O thread
    (no task) with the exact minimum and maximum of the stored pixels."""
    live = make_live(ready=False)
    live.show(zoo, "/images/large")
    live.wait_phase("ready")
    live.wait_page("loading")
    assert live.canvas is None
    live.runtime.ensure_ready()
    live.wait_page("content")
    live.settle()
    assert live.c.opened.flow == "io_build"
    values = _stored(zoo, "/images/large")
    status = live.panel.status_text()
    assert status.startswith(
        f"2,048 × 2,048 pixels · min {values.min()} · max {values.max()} · "
    ), status
    assert live.panel.readout_text() == READOUT_IDLE
    assert len(live.tasks) == 0


def test_live_building_with_the_chip_stopped_and_built_again(
    make_live: Callable[..., LiveRig], huge_sparse: Path
) -> None:
    """``/sparse`` in the worker: building with the "Approximate" chip, the task and "Overview
    p% built"; the task's Cancel stops it ("Overview stopped at p%", the banner, the chip
    stays); Build Overview Again completes it."""
    live = make_live(step_ms=SLOW_STEP_MS)
    live.show(huge_sparse, "/sparse")
    _building(live)
    assert live.c.opened.flow == "worker_build"
    chip = live.panel.chip
    live.wait(chip.isVisible)
    assert chip.text() == "Approximate"
    assert chip.objectName() == "imageApproximate"
    status = live.panel.status_text()
    assert re.fullmatch(r"Overview \d+% built", status), status
    (task,) = [t for t in live.tasks.tasks() if t.label == "Building image overview of sparse"]
    live.tasks.cancel(task.task_id)
    live.wait_phase("stopped")
    status = live.panel.status_text()
    assert re.fullmatch(r"Overview stopped at \d+%", status), status
    percent = status.removeprefix("Overview stopped at ").removesuffix("%")
    banner = live.panel.late_banner(BANNER_STOPPED)
    assert banner is not None
    assert banner.message() == (
        f"The image overview stopped at {percent}%; zooming in reads pixels directly."
    )
    assert [b.text() for b in banner.findChildren(QPushButton)][:1] == ["Build Overview Again"]
    assert chip.isVisible()
    assert len(live.tasks) == 0
    banner.actionTriggered.emit("build_again")
    live.wait_phase("ready")
    live.settle()
    assert live.panel.late_banner(BANNER_STOPPED) is None
    assert not chip.isVisible()
    assert live.panel.status_text().startswith(SPARSE_SIZE + " · min ")
    assert len(live.tasks) == 0


def test_live_worker_restart_during_the_sparse_build(
    make_live: Callable[..., LiveRig], huge_sparse: Path
) -> None:
    """Gate 3 (a): the worker restarted while it builds ``/sparse``: the service resubmits the
    build once to the new process, the panel ends complete with no banner, and its overview
    equals the in-process build."""
    from tests.services.test_image_service import build_in_process, spec_of

    live = make_live(step_ms=SLOW_STEP_MS)
    updates: list[Any] = []
    live.image.updated.connect(updates.append)
    live.show(huge_sparse, "/sparse")
    _building(live)
    pid = live.worker_pid()
    first = updates[-1].build_id
    live.worker.restart()
    live.respawned(pid)
    live.wait_phase("ready")
    live.settle()
    resumed = [u for u in updates if u.build_id != first]
    assert resumed
    assert resumed[0].restarted
    assert resumed[-1].phase == "complete"
    assert live.panel.banner_texts() == []
    assert live.panel.state.state() == "content"
    assert live.panel.status_text().startswith(SPARSE_SIZE + " · min ")
    ov = live.c.overview
    assert ov is not None
    want, offset, _stats = build_in_process(huge_sparse, spec_of(live.c.opened))
    assert ov.offset == offset
    assert np.array_equal(ov.values, want, equal_nan=True)
    assert len(live.tasks) == 0


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL (POSIX)")
def test_live_crash_during_the_sparse_build_and_retry(
    make_live: Callable[..., LiveRig], huge_sparse: Path
) -> None:
    """The worker killed during the ``/sparse`` build: the crash banner with Retry, Details and
    Copy; Retry (after the client respawned it) builds the overview."""
    live = make_live(step_ms=SLOW_STEP_MS)
    live.show(huge_sparse, "/sparse")
    _building(live)
    pid = live.kill_worker()
    live.wait(lambda: live.panel.late_banner(BANNER_WORKER_CRASHED) is not None)
    assert live.panel.banner_texts() == [
        "The background worker stopped while building the overview of 'sparse'."
    ]
    banner = live.panel.late_banner(BANNER_WORKER_CRASHED)
    assert banner is not None
    assert {"Retry", "Details", "Copy"} <= {b.text() for b in banner.findChildren(QPushButton)}
    assert len(live.tasks) == 0
    live.respawned(pid)
    live.qtbot.wait(200)
    # the respawned worker does not retry by itself: a crash the data causes would repeat
    assert live.panel.late_banner(BANNER_WORKER_CRASHED) is banner
    assert live.c.phase != "building"
    banner.actionTriggered.emit("retry")
    live.wait_phase("ready")
    live.settle()
    live.wait(lambda: live.panel.banner_texts() == [])
    assert live.panel.status_text().startswith(SPARSE_SIZE + " · min ")


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL (POSIX)")
def test_live_worker_unavailable_then_restarted(
    make_live: Callable[..., LiveRig], huge_sparse: Path
) -> None:
    """After four crashes the worker is unavailable: ``/sparse`` shows the detail-only banner
    with Restart Background Worker; once restarted the panel builds the overview by itself."""
    live = make_live()
    pid = live.worker_pid()
    for _ in range(3):
        os.kill(pid, signal.SIGKILL)
        pid = live.respawned(pid)
    os.kill(pid, signal.SIGKILL)
    live.wait(lambda: live.worker.state == "unavailable")
    live.show(huge_sparse, "/sparse")
    live.wait(lambda: live.panel.late_banner(BANNER_WORKER_UNAVAILABLE) is not None)
    assert live.c.opened.flow == "detail_only"
    assert live.panel.banner_texts() == [
        (
            "Background work stopped, so the image overview cannot be built. Zoomed-in views still "
            "read pixels directly."
        )
    ]
    banner = live.panel.late_banner(BANNER_WORKER_UNAVAILABLE)
    assert banner is not None
    assert [b.text() for b in banner.findChildren(QPushButton)][:1] == ["Restart Background Worker"]
    live.panel.restartWorkerRequested.connect(live.worker.restart)  # as the window wires it
    banner.actionTriggered.emit("restart_worker")
    assert live.signals.get("restartWorkerRequested") == 1
    live.wait(lambda: live.c.opened is not None and live.c.opened.flow == "worker_build")
    live.wait_phase("ready")
    live.wait(lambda: live.panel.banner_texts() == [])
    assert live.panel.status_text().startswith(SPARSE_SIZE + " · min ")


def test_live_bigchunk_raise_offer_and_raise_held(
    make_live: Callable[..., LiveRig], huge_sparse: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/bigchunk_128m`` at 512 MiB: its 128 MiB chunk does not fit the worker's share, so
    the error state offers "Show with a temporary … raise"; the raise builds it and holds the
    banner with Stop Raise, which ends the raise."""
    monkeypatch.setattr(errors, "memory_ceiling_bytes", lambda: 16 * GiB)
    live = make_live()
    calls: list[Any] = []
    real_end = live.image.end_raise

    def end_raise(view: Any) -> None:
        calls.append(view)
        real_end(view)

    monkeypatch.setattr(live.image, "end_raise", end_raise)
    live.show(huge_sparse, "/bigchunk_128m")
    live.wait_page("error")
    es = live.panel.state.error_state
    assert es.title() == "Chunk too large for memory budget", (es.title(), es.message())
    (button,) = es.action_buttons()
    assert button.text().startswith("Show with a temporary ")
    assert button.text().endswith(" raise")
    size = button.text().removeprefix("Show with a temporary ").removesuffix(" raise")
    button.click()
    live.wait_phase("ready")
    live.settle()
    live.wait(lambda: live.panel.late_banner(BANNER_RAISE_HELD) is not None)
    assert live.panel.banner_texts()[0] == f"Showing with a temporary {size} memory raise."
    banner = live.panel.late_banner(BANNER_RAISE_HELD)
    assert banner is not None
    banner.actionTriggered.emit("stop_raise")
    assert live.panel.late_banner(BANNER_RAISE_HELD) is None
    assert calls


def test_live_unavailable_filter_and_vds_banner(
    make_live: Callable[..., LiveRig], tmp_path: Path
) -> None:
    """An image stored with a filter this HDF5 lacks (every zoo filter is available with
    hdf5plugin 7.1, so a tmp file with filter 32767) shows "Filter not available"; a virtual
    image with a missing source draws its fill and the M3 banner with Show Sources."""
    path = tmp_path / "filter.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "img", shape=(128, 128), dtype="f4", chunks=(64, 64), compression=32767,
            allow_unknown_filter=True,
        )  # fmt: skip
        d.id.write_direct_chunk((0, 0), np.ones((64, 64), dtype="f4").tobytes(), filter_mask=0)
    vds = tmp_path / "vds.h5"
    with h5py.File(tmp_path / "here.h5", "w") as f:
        f.create_dataset("data", data=np.arange(64 * 128, dtype="f4").reshape(64, 128))
    with h5py.File(vds, "w") as f:
        layout = h5py.VirtualLayout(shape=(128, 128), dtype="f4")
        layout[0:64] = h5py.VirtualSource(str(tmp_path / "here.h5"), "data", shape=(64, 128))
        layout[64:128] = h5py.VirtualSource(str(tmp_path / "gone.h5"), "data", shape=(64, 128))
        f.create_virtual_dataset("img", layout, fillvalue=-1.0)
    live = make_live()
    live.show(path, "/img")
    live.wait_page("error")
    assert live.panel.state.error_state.title() == "Filter not available"
    live.show(vds, "/img")
    live.wait_phase("ready")
    text = vds_missing_text(1)
    live.wait(lambda: text in live.panel.banner_texts())
    box = live.panel.open_box
    assert box.isVisible()
    (banner,) = box.findChildren(Banner)
    banner.actionTriggered.emit("show_sources")
    assert live.signals.get("showSummaryRequested") == 1
    live.settle()
    assert live.panel.status_text().startswith("128 × 128 pixels · min -1.0 · max 8191.0")


def test_live_stack_slider_and_play(make_live: Callable[..., LiveRig], zoo: Path) -> None:
    """``/images/stack`` (16 planes): Play draws every plane once, and the readout of a pixel
    is the stored value of the plane shown."""
    live = make_live()
    live.show(zoo, "/images/stack")
    live.wait_phase("ready")
    live.settle()
    bar = live.panel.controls.slice_bar
    assert bar is not None
    shown: list[tuple[int, ...]] = []
    live.c.planeShown.connect(lambda: shown.append(live.c.index))
    live.panel.play(True)
    live.wait(lambda: live.c.index[0] == 15 and not bar.playing)
    live.wait_phase("ready")
    live.settle()
    assert [i[0] for i in shown] == list(range(1, 16))
    live.canvas.pixelHovered.emit((7, 9))
    assert (
        live.panel.readout_text()
        == f"Row 7 · Column 9 · {_stored(zoo, '/images/stack', (15, 7, 9))}"
    )


def test_live_rgb_controls_disabled_and_png_export(
    make_live: Callable[..., LiveRig], zoo: Path, tmp_path: Path
) -> None:
    """``/images/rgb``: the colour controls disabled with their tooltip and the RGB status;
    the PNG export at twice the canvas size; ``release()`` gives back every lease."""
    live = make_live()
    live.show(zoo, "/images/rgb")
    live.wait_phase("ready")
    live.settle()
    ct = live.panel.controls
    for widget in (ct.colormap, ct.contrast, ct.low, ct.high, ct.colorbar):
        assert not widget.isEnabled()
        assert widget.toolTip() == "Colour images are shown as stored."
    assert live.panel.status_text().startswith("256 × 256 pixels · RGB")
    stored = _stored(zoo, "/images/rgb", (5, 6))
    live.canvas.pixelHovered.emit((5, 6))
    r, g, b = (int(v) for v in stored)
    assert live.panel.readout_text() == f"Row 5 · Column 6 · R {r} · G {g} · B {b}"
    target = tmp_path / "rgb.png"
    live.panel.export_to(str(target))
    live.wait(lambda: bool(live.notices))
    assert live.notices[-1].startswith("Exported 'rgb.png' (")
    image = QImage(str(target))
    viewport = live.canvas.viewport()
    assert (image.width(), image.height()) == (viewport.width() * 2, viewport.height() * 2)
    assert live.budget.used(PLOT_BUFFERS) > 0
    live.panel.release()
    assert live.budget.used(PLOT_BUFFERS) == 0


def test_live_release_while_building(make_live: Callable[..., LiveRig], huge_sparse: Path) -> None:
    """``release()`` during the worker build: no lease, no task, nothing more drawn."""
    live = make_live(step_ms=SLOW_STEP_MS)
    live.show(huge_sparse, "/sparse")
    _building(live)
    live.panel.release()
    assert live.budget.used(PLOT_BUFFERS) == 0
    assert len(live.tasks) == 0
    live.qtbot.wait(2 * SLOW_STEP_MS)
    assert live.c.phase == "idle"
    assert live.budget.used(PLOT_BUFFERS) == 0

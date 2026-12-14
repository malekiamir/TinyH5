# mypy: disable-error-code="unreachable, comparison-overlap"
# (the controller's properties are read again after each step; mypy keeps their narrowing)
"""``ImageController`` with ``FakeImage`` (Milestone 5a contract 4.4.3, 3.3, 3.4, 3.8, 8.2).

* **Flows and phases:** constant, I/O build, worker build, detail only, the empty text, a failed
  open, a stopped build and Build Overview Again, a crash and a worker that went away.
* **Overview:** partials placed by ``row0`` (every row once), values mapped only through
  ``imaging.map_to_index`` in slices of at most ``MAP_SLICE_PIXELS`` and never more in one
  event-loop turn (spied, grouped by the mapping turn); the previous plane's overview stays
  drawn until the new one has pixels; a refused reservation halves ``overview_max_pixels`` (the
  factors double), down to the error with a raise offer.
* **Detail (3.4):** single flight (60 wheel events: at most one region in flight, the last range
  always asked for); results of an old range or with coarser factors dropped; no request when the
  overview is as fine; the stride from the smaller of the ``plot_buffers`` and ``read_scratch``
  rooms; **``plot_buffers.used`` at least the bytes of every layer held at each mapping slice of a
  swap**; a refused grow clears the old detail first; worker ``RegionPart``\\ s placed by ``row0``;
  a refused region retried once at stride 2s, then the "not enough memory" status, no raise.
* **Levels:** across layers with different offsets (``ImageLevels.for_layer``); Auto recomputed per
  partial only when it moves by at least 1/255; Min to Max from exact statistics; Visible Area
  once; Custom refusing Low ≥ High; diverging symmetric; RGB has none.
* **Readout:** exact at 1:1 for int16 and for int64 within 2**24 of the offset, "≈" for f8 at 1:1
  and for reduced views; int64 nanosecond times exact; a click asks for the stored value; Copy.
* **Planes:** a slice change bumps and rebuilds; ``close()`` returns ``plot_buffers`` and
  ``decoded_strings`` to their start values.
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import FrameType
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QObject
from pytestqt.qtbot import QtBot

from tests.fakes.image import FakeImage, Linear
from tinyh5.core import imaging
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import NodeInfo
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import error_info
from tinyh5.services.image_types import (
    IMAGE_VIEW,
    ImageShape,
    RegionRequest,
    image_shape,
)
from tinyh5.services.settings import Settings
from tinyh5.services.tasks import TaskRegistry
from tinyh5.ui import errors
from tinyh5.ui.errors import ErrorPresenter
from tinyh5.ui.image import controller as ctl
from tinyh5.ui.image.controller import (
    BANNER_RAISE_HELD,
    BANNER_READ_FAILURE,
    BANNER_STOPPED,
    BANNER_WORKER_CRASHED,
    BANNER_WORKER_UNAVAILABLE,
    LOW_HIGH_TEXT,
    NO_ROOM_SUFFIX,
    REGION_VIEW,
    ImageController,
)
from tinyh5.ui.image.model import (
    READOUT_IDLE,
    ImageLevels,
    ImageViewState,
    ViewRect,
)

pytestmark = pytest.mark.gui

FILE = 7
WAIT_MS = 10_000
TARGET = (800, 1200)  # device rows, cols of a 1200 x 800 view box at DPR 1


# =============================================================================================
# the rig
# =============================================================================================
@dataclass
class Rig:
    qtbot: QtBot
    fake: FakeImage
    budget: MemoryBudget
    settings: Settings
    host: QObject
    controller: ImageController
    phases: list[str] = field(default_factory=list)
    levels: list[ImageLevels] = field(default_factory=list)
    layers: int = 0
    planes: int = 0

    def __post_init__(self) -> None:
        c = self.controller
        c.phaseChanged.connect(self.phases.append)
        c.levelsChanged.connect(self.levels.append)
        c.layersChanged.connect(self._layer)
        c.planeShown.connect(self._plane)

    def _layer(self) -> None:
        self.layers += 1

    def _plane(self) -> None:
        self.planes += 1

    def add(self, path: str, **kw: Any) -> NodeInfo:
        return self.fake.add_image(FILE, path, **kw)

    def open(self, path: str, *, state: ImageViewState | None = None, settle: bool = True) -> None:
        info = self.fake.info(FILE, path)
        shape = image_shape(info)
        assert shape is not None
        self.controller.open(FILE, path, info, shape, state=state)
        if settle:
            self.settle()

    def settle(self) -> None:
        c, fake = self.controller, self.fake
        self.qtbot.waitUntil(
            lambda: not c.mapping_pending() and fake.pending() == 0, timeout=WAIT_MS
        )

    def view(self, r0: float, r1: float, c0: float, c1: float, target: tuple[int, int] = TARGET,
             *, settle: bool = True) -> None:  # fmt: skip
        self.controller.on_view(ViewRect(r0, r1, c0, c1), target)
        if settle:
            self.settle()

    def regions(self) -> list[RegionRequest]:
        return [r.args["request"] for r in self.fake.calls("request_region")]


@pytest.fixture
def tasks(qapp: Any) -> Iterator[TaskRegistry]:
    del qapp
    registry = TaskRegistry()
    yield registry
    registry.deleteLater()


def _make(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry, budget: MemoryBudget | None = None,
    **fake_kw: Any,
) -> Rig:  # fmt: skip
    fake_kw.setdefault("delay_ms", None)
    host = QObject()
    fake = FakeImage(tasks=tasks, parent=host, **fake_kw)
    budget = budget if budget is not None else MemoryBudget(512 * MiB)
    controller = ImageController(fake, budget, settings, host)
    return Rig(qtbot, fake, budget, settings, host, controller)


@pytest.fixture
def rig(qtbot: QtBot, settings: Settings, tasks: TaskRegistry) -> Iterator[Rig]:
    r = _make(qtbot, settings, tasks)
    yield r
    r.controller.release()
    r.host.deleteLater()


class MapSpy:
    """``imaging.map_to_index`` spied: every call's element count, grouped by the mapping turn
    (the ``_map_slice`` frame that made it), and the ``plot_buffers`` used at each call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, budget: MemoryBudget) -> None:
        self.calls: list[int] = []
        self.turns: list[tuple[FrameType, int]] = []
        self.used: list[int] = []
        self.on_call: Callable[[], None] | None = None
        real = imaging.map_to_index
        self._budget = budget

        def spy(  # noqa: PLR0917  (map_to_index's own signature)
            values: Any, lo: float, hi: float, out: Any, start: int, stop: int
        ) -> None:
            frame = sys._getframe(1)
            assert frame.f_code.co_name == "_map_slice", frame.f_code.co_name
            n = stop - start
            self.calls.append(n)
            if self.turns and self.turns[-1][0] is frame:
                self.turns[-1] = (frame, self.turns[-1][1] + n)
            else:
                self.turns.append((frame, n))
            self.used.append(budget.used(PLOT_BUFFERS))
            if self.on_call is not None:
                self.on_call()
            real(values, lo, hi, out, start, stop)

        monkeypatch.setattr(imaging, "map_to_index", spy)

    def max_turn(self) -> int:
        return max((n for _f, n in self.turns), default=0)


def _shape(info: NodeInfo) -> ImageShape:
    found = image_shape(info)
    assert isinstance(found, ImageShape)
    return found


# =============================================================================================
# flows and phases
# =============================================================================================
def test_io_build_places_partials_by_row0_and_maps_in_slices(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.fake.overview_parts = 5
    rig.add("/img", shape=(2048, 2048), dtype="u2")
    spy = MapSpy(monkeypatch, rig.budget)
    rig.open("/img")
    c = rig.controller
    assert rig.phases[-2:] == ["building", "ready"] or rig.phases[-1] == "ready"
    assert "loading" in rig.phases
    opened = c.opened
    assert opened is not None
    assert opened.flow == "io_build"
    ov = c.overview
    assert ov is not None
    assert ov.index is not None
    fr, fc = opened.factors
    want = rig.fake._means(  # the fake's own block means (brute force over the plane)
        rig.fake._plane(FILE, "/img", opened.shape, opened.index, opened.part),
        0, 2048, 0, 2048, fr, fc, 0,
    )  # fmt: skip
    assert np.array_equal(ov.values, want)  # every row placed once, by row0
    assert int(ov.index.min()) >= 1  # every pixel mapped (finite: no transparent slot)
    assert spy.calls
    assert max(spy.calls) <= imaging.MAP_SLICE_PIXELS
    assert spy.max_turn() <= imaging.MAP_SLICE_PIXELS
    assert c.status_text().startswith("2,048 × 2,048 pixels · min 0 · max ")
    assert c.status_text().endswith(" · drawn from the overview (1 pixel per 2 × 2 pixels)")
    assert not c.approximate
    assert rig.planes == 1


def test_constant_flow_is_ready_at_once_and_maps_over_several_turns(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add("/c", shape=(4096, 512), dtype="f4", flow="constant")
    spy = MapSpy(monkeypatch, rig.budget)
    rig.open("/c")
    c = rig.controller
    assert rig.phases[-1] == "ready"
    assert "building" not in rig.phases
    assert c.overview is not None
    assert c.levels is not None
    # a 2**21-pixel overview: mapped in turns of at most MAP_SLICE_PIXELS
    rig.add("/c2", shape=(2048, 1024), dtype="f4", flow="constant")
    spy.calls.clear()
    spy.turns.clear()
    rig.open("/c2", settle=False)
    ov_layer = c._ov.layer if c._ov is not None else None
    assert ov_layer is not None
    assert ov_layer.values.size == 1 << 21
    assert c.overview is None  # nothing drawable before its first mapping turn ends
    rig.settle()
    assert len(spy.turns) >= 2
    assert spy.max_turn() <= imaging.MAP_SLICE_PIXELS
    assert sum(spy.calls) == 1 << 21
    assert c.overview is ov_layer


def test_worker_build_has_a_task_and_a_building_status(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, delay_ms=0, overview_parts=4)
    try:
        r.add("/big", shape=(10**6, 10**4), dtype="f8", linear=Linear(base=1e9, per_row=0.5))
        r.fake.paused = True
        r.open("/big", settle=False)
        r.fake.deliver(1)  # opened
        c = r.controller
        assert c.phase == "building"
        assert c.approximate
        assert c.status_text() == "Overview 0% built"
        r.fake.deliver(1)  # the first partial
        qtbot.waitUntil(lambda: not c.mapping_pending(), timeout=WAIT_MS)
        assert c.status_text().startswith("Overview ")
        assert c.status_text().endswith("% built")
        assert c.overview is not None
        r.fake.resume()
        r.settle()
        assert c.phase == "ready"
        assert not c.approximate
        assert len(tasks) == 0
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_detail_only_shows_the_worker_banner(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks)
    try:
        r.fake.set_worker_available(False)
        r.add("/big", shape=(10**6, 10**4), dtype="f8", linear=Linear())
        r.open("/big")
        c = r.controller
        assert c.phase == "ready"
        assert c.overview is None
        (banner,) = c.banners()
        assert banner.kind == BANNER_WORKER_UNAVAILABLE
        assert banner.text == (
            "Background work stopped, so the image overview cannot be built. Zoomed-in views "
            "still read pixels directly."
        )
        assert banner.actions == (("restart_worker", "Restart Background Worker"),)
        assert c.needs_worker()
        # a zoomed-in view still reads its pixels directly (I/O route)
        r.view(1000, 1100, 2000, 2150)
        d = c.detail
        assert d is not None
        assert d.kr == 1
        assert d.kc == 1
        assert c.status_text() == (
            "1,000,000 × 10,000 pixels · every pixel drawn · stretched to fit"
        )
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_empty_text_and_failed_open(rig: Rig) -> None:
    c = rig.controller
    info = rig.add("/marked", shape=(4, 4, 4, 4), dtype="u1", class_name="IMAGE")
    shape = image_shape(info)
    assert isinstance(shape, str)
    c.open(FILE, "/marked", info, shape)
    assert c.phase == "empty"
    assert c.empty_reason == (
        "This dataset is marked as an image (CLASS=IMAGE) but has 4 dimensions; images need 2 or 3."
    )
    rig.add("/img", shape=(128, 128), dtype="f4")
    rig.fake.fail("open")
    rig.open("/img")
    assert c.phase == "error"
    assert c.error is not None
    assert c.error.kind == "CorruptFileError"
    assert c.overview is None


def test_stop_and_build_again(qtbot: QtBot, settings: Settings, tasks: TaskRegistry) -> None:
    r = _make(qtbot, settings, tasks, delay_ms=0, overview_parts=4)
    try:
        r.add("/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
        r.fake.paused = True
        r.open("/big", settle=False)
        r.fake.deliver(2)  # opened, one partial
        c = r.controller
        c.stop_overview()
        r.fake.resume()
        r.settle()
        assert c.phase == "stopped"
        assert c.approximate
        assert c.status_text().startswith("Overview stopped at ")
        (banner,) = c.banners()
        assert banner.kind == BANNER_STOPPED
        assert banner.text.startswith("The image overview stopped at ")
        assert banner.text.endswith("%; zooming in reads pixels directly.")
        assert banner.actions == (("build_again", "Build Overview Again"),)
        c.banner_action(BANNER_STOPPED, "build_again")
        r.settle()
        assert c.phase == "ready"
        assert c.banners() == ()
        assert len(r.fake.calls("rebuild_overview")) == 1
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_crash_and_worker_gone_during_a_build(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, delay_ms=0, overview_parts=4)
    try:
        r.add("/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
        r.fake.paused = True
        r.open("/big", settle=False)
        r.fake.deliver(2)
        r.fake.crash_worker()
        r.fake.resume()
        r.settle()
        c = r.controller
        assert c.phase == "stopped"
        (banner,) = c.banners()
        assert banner.kind == BANNER_WORKER_CRASHED
        assert banner.text == "The background worker stopped while building the overview of 'big'."
        assert [a for a, _ in banner.actions] == ["retry", "details", "copy"]
        assert banner.error is not None
        assert banner.error.kind == "WorkerCrashed"
        c.banner_action(BANNER_WORKER_CRASHED, "retry")
        r.settle()
        assert c.phase == "ready"
        # the worker goes away during a build
        r.fake.paused = True
        c.retry()
        r.fake.deliver(2)
        r.fake.set_worker_available(False)
        r.fake.resume()
        r.settle()
        assert c.phase == "stopped"
        assert [b.kind for b in c.banners()] == [BANNER_WORKER_UNAVAILABLE]
        assert c.needs_worker()
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_a_failed_build_at_once_is_the_error_state(rig: Rig) -> None:
    rig.add("/img", shape=(256, 256), dtype="f4")
    rig.fake.fail("overview", error_info(BudgetExceededError(64 * MiB, MiB, account=READ_SCRATCH)))
    rig.open("/img")
    c = rig.controller
    assert c.phase == "error"
    assert c.error is not None
    assert c.error.kind == "BudgetExceededError"
    p = ErrorPresenter.present(c.error, context="image")
    assert any(action == errors.RAISE_BUDGET for action, _ in p.actions)
    assert any(label.startswith("Show with a temporary ") for _, label in p.actions)


def test_a_late_tile_failure_is_the_read_failure_banner(rig: Rig) -> None:
    rig.fake.overview_parts = 4
    rig.add("/img", shape=(1024, 1024), dtype="f4")
    rig.fake.fail("overview", after=2)
    rig.open("/img")
    c = rig.controller
    assert c.phase == "stopped"
    (banner,) = c.banners()
    assert banner.kind == BANNER_READ_FAILURE
    assert banner.text == "Some pixels could not be read; they are left blank."


# =============================================================================================
# overview reservation
# =============================================================================================
def test_overview_refusal_halves_the_pixels_then_offers_a_raise(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add("/img", shape=(4096, 4096), dtype="f4")
    budget = rig.budget
    real = budget.reserve
    cap = {"bytes": 1 << 20}

    def reserve(account: str, nbytes: int, **kw: Any) -> Any:
        if account == PLOT_BUFFERS and nbytes > cap["bytes"]:
            raise BudgetExceededError(nbytes, cap["bytes"], account=account)
        return real(account, nbytes, **kw)

    monkeypatch.setattr(budget, "reserve", reserve)
    rig.open("/img")
    c = rig.controller
    opens = [r.args["request"] for r in rig.fake.calls("open")]
    pixels = [o.overview_max_pixels for o in opens]
    assert pixels == sorted(pixels, reverse=True)
    assert len(pixels) >= 2
    assert all(b == a // 2 for a, b in itertools.pairwise(pixels))
    opened = c.opened
    assert opened is not None
    fr, fc = opened.factors
    orows, ocols = imaging.reduced_shape(4096, 4096, fr, fc)
    assert orows * ocols * 5 <= cap["bytes"]
    assert fr > imaging.overview_factors(4096, 4096, square=True)[0]  # the factors doubled
    # below OVERVIEW_MIN_PIXELS: the error state with a raise offer
    cap["bytes"] = 1000
    c.retry()
    rig.settle()
    assert c.phase == "error"
    err = c.error
    assert err is not None
    assert err.kind == "BudgetExceededError"
    p = ErrorPresenter.present(err, context="image")
    labels = [label for action, label in p.actions if action == errors.RAISE_BUDGET]
    assert labels
    assert labels[0].startswith("Show with a temporary ")
    amount = errors.budget_raise(err)
    assert amount is not None
    monkeypatch.setattr(budget, "reserve", real)
    c.raise_budget(amount)
    rig.settle()
    assert c.phase == "ready"
    assert [b.kind for b in c.banners()] == [BANNER_RAISE_HELD]
    assert c.banners()[0].text.startswith("Showing with a temporary ")
    c.banner_action(BANNER_RAISE_HELD, "stop_raise")
    assert c.banners() == ()
    assert rig.fake.calls("end_raise")


# =============================================================================================
# detail
# =============================================================================================
def test_no_request_when_the_overview_is_as_fine(rig: Rig) -> None:
    rig.add("/img", shape=(2048, 2048), dtype="u1")
    rig.open("/img")
    rig.view(0, 2048, 0, 2048)  # fit: 2048 rows on 800 device rows, kr 3 >= fr 2
    assert rig.regions() == []
    rig.view(0, 400, 0, 600)  # kr 1 < fr: a detail
    (req,) = rig.regions()
    assert (req.kr, req.kc) == (1, 1)
    assert req.view == REGION_VIEW
    c = rig.controller
    assert c.detail is not None
    assert c.status_text().endswith(" · every pixel drawn")


def test_single_flight_last_range_always_requested(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _make(qtbot, settings, tasks, delay_ms=None)
    try:
        r.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
        r.open("/big")
        r.fake.op_delays["region"] = 30
        r.fake.delay_ms = 30
        c = r.controller
        in_flight = {"n": 0, "max": 0}
        real_request = r.fake.request_region

        def request(req: RegionRequest) -> None:
            in_flight["n"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["n"])
            real_request(req)

        monkeypatch.setattr(r.fake, "request_region", request)
        r.fake.regionReady.connect(lambda _res: in_flight.__setitem__("n", in_flight["n"] - 1))
        span = 1000.0
        for _ in range(60):  # a wheel event every few ms, zooming in
            span *= 0.95
            r.controller.on_view(ViewRect(5000, 5000 + span, 300, 300 + span * 1.5), TARGET)
            qtbot.wait(2)
        r.settle()
        assert in_flight["max"] <= 2
        last = r.regions()[-1]
        rect = c._rect
        assert rect is not None
        assert last.r0 <= rect.r0
        assert last.r1 >= min(10**6, rect.r1)
        d = c.detail
        assert d is not None
        assert (d.r0, d.c0) == (last.r0, last.c0)
        assert len(r.regions()) < 60
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_old_ranges_and_coarser_results_are_dropped(rig: Rig) -> None:
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    fake, c = rig.fake, rig.controller
    fake.paused = True
    rig.view(0, 4000, 0, 6000, settle=False)  # coarse: kr 5
    first = rig.regions()[-1]
    rig.view(100, 300, 100, 400, settle=False)  # finer: kr 1 (pending)
    assert len(rig.regions()) == 1
    fake.deliver(1)  # the coarser result arrives: dropped, the pending one goes out
    rig.qtbot.waitUntil(lambda: len(rig.regions()) == 2, timeout=WAIT_MS)
    assert c.detail is None
    second = rig.regions()[-1]
    assert (second.kr, second.kc) == (1, 1)
    assert first.kr > 1
    rig.view(900_000, 900_100, 500, 600, settle=False)  # pans far away (pending)
    fake.deliver(1)  # the result of (100, 300) no longer overlaps the view: dropped
    rig.qtbot.waitUntil(lambda: len(rig.regions()) == 3, timeout=WAIT_MS)
    assert c.detail is None
    fake.resume()
    rig.settle()
    d = c.detail
    assert d is not None
    assert d.r0 >= 900_000 - 1


def test_stride_from_the_smaller_room(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    budget = rig.budget
    real = budget.available
    rooms = {PLOT_BUFFERS: 5 * 240_000, READ_SCRATCH: ctl.SCRATCH_RESERVE + 4 * 10**9}

    def available(account: str | None = None, *, borrow: bool = False) -> int:
        if account in rooms:
            return rooms[account]
        return real(account, borrow=borrow)

    monkeypatch.setattr(budget, "available", available)
    rig.view(0, 8000, 0, 12000)
    (req,) = rig.regions()
    rows, cols = imaging.reduced_shape(req.r1 - req.r0, req.c1 - req.c0, req.kr, req.kc)
    assert rows * cols <= 240_000 * 1.1  # stride 2 for the plot room: 400 x 600 target
    assert req.kr >= 8000 // 400
    # now the read_scratch room is the smaller one
    rooms[PLOT_BUFFERS] = 5 * 10**8
    rooms[READ_SCRATCH] = ctl.SCRATCH_RESERVE + 4 * 120_000
    rig.view(0, 7000, 0, 11000)
    req2 = rig.regions()[-1]
    rows, cols = imaging.reduced_shape(req2.r1 - req2.r0, req2.c1 - req2.c0, req2.kr, req2.kc)
    assert rows * cols <= 120_000 * 1.1
    # no room at all: no request, the status says so
    n = len(rig.regions())
    rooms[READ_SCRATCH] = ctl.SCRATCH_RESERVE
    rig.view(0, 6000, 0, 9000)
    assert len(rig.regions()) == n
    assert rig.controller.status_text().endswith(NO_ROOM_SUFFIX)


def test_plot_buffers_cover_every_layer_held_through_a_swap(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    c = rig.controller
    rig.view(0, 1000, 0, 1500)
    first = c.detail
    assert first is not None
    spy = MapSpy(monkeypatch, rig.budget)
    seen: list[tuple[int, int]] = []

    def check() -> None:
        held = 0
        ov = c.overview
        if ov is not None:
            held += ov.values.nbytes + (0 if ov.index is None else ov.index.nbytes)
        for layer in (c.detail, c._flight.layer if c._flight is not None else None):
            if layer is not None:
                held += layer.values.nbytes + (0 if layer.index is None else layer.index.nbytes)
        seen.append((rig.budget.used(PLOT_BUFFERS), held))

    spy.on_call = check
    rig.view(2000, 2600, 3000, 3900)  # a new 1:1 detail swaps in
    assert c.detail is not None
    assert c.detail is not first
    assert seen, "the new layer was mapped"
    assert all(used >= held for used, held in seen), seen
    # after the swap only the new layer is reserved beside the overview
    ov = c.overview
    assert ov is not None
    d = c.detail
    assert rig.budget.used(PLOT_BUFFERS) == ov.values.nbytes + ov.index.nbytes + (  # type: ignore[union-attr]
        d.values.nbytes + d.index.nbytes  # type: ignore[union-attr]
    )


def test_a_refused_grow_clears_the_old_detail_first(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    c = rig.controller
    rig.view(0, 1000, 0, 1500)
    assert c.detail is not None
    lease = c._lease
    assert lease is not None
    real_grow = type(lease).grow
    refused = {"n": 0}

    def grow(self: Any, nbytes: int, **kw: Any) -> bool:
        if refused["n"] == 0 and self is lease:
            refused["n"] += 1
            return False
        return bool(real_grow(self, nbytes, **kw))

    monkeypatch.setattr(type(lease), "grow", grow)
    cleared: list[bool] = []
    c.layersChanged.connect(lambda: cleared.append(c.detail is None))
    rig.view(5000, 5600, 3000, 3900)
    assert refused["n"] == 1
    assert cleared
    assert cleared[0], "the old detail was cleared before the second grow"
    assert c.detail is not None
    assert c.detail.r0 <= 5000


def test_worker_region_parts_are_placed_by_row0(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, region_bands=4, io_region_max_bytes=1 << 16)
    try:
        r.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear(base=3, per_row=2, per_col=1))
        r.open("/big")
        r.view(1000, 1400, 2000, 2600)
        c = r.controller
        assert r.fake.calls("request_region")
        d = c.detail
        assert d is not None
        assert (d.kr, d.kc) == (1, 1)
        rows = np.arange(d.r0, d.r0 + d.values.shape[0])[:, None]
        cols = np.arange(d.c0, d.c0 + d.values.shape[1])[None, :]
        want = 3 + 2 * rows + cols - d.offset
        assert np.array_equal(d.values, want.astype(np.float32))
        assert int(d.index.min()) >= 1  # type: ignore[union-attr]
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_a_refused_region_retries_at_twice_the_stride_then_says_so(rig: Rig) -> None:
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    refusal = error_info(BudgetExceededError(64 * MiB, MiB, account=READ_SCRATCH))
    rig.fake.fail("region", refusal, times=2)
    rig.view(0, 1000, 0, 1500)
    reqs = rig.regions()
    assert len(reqs) == 2  # once more, then no more
    sizes = [imaging.reduced_shape(q.r1 - q.r0, q.c1 - q.c0, q.kr, q.kc) for q in reqs]
    # stride 1 on 800 x 1200 device pixels, then stride 2: at most 400 x 600 pixels
    assert sizes[0][0] * sizes[0][1] > 400 * 600
    assert sizes[1][0] <= 400 + 1
    assert sizes[1][1] <= 600 + 1
    assert reqs[1].kr > reqs[0].kr
    c = rig.controller
    assert c.detail is None
    assert c.no_room
    assert c.status_text().endswith(NO_ROOM_SUFFIX)
    assert c.banners() == ()  # never a raise offer or a failure banner for a refusal
    assert c.phase == "ready"
    rig.view(0, 1000, 0, 1500)  # the same view again: not asked again
    assert len(rig.regions()) == 2


def test_a_failed_region_shows_the_read_failure_banner_and_retries(rig: Rig) -> None:
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    rig.fake.fail("region")
    rig.view(0, 1000, 0, 1500)
    c = rig.controller
    assert [b.kind for b in c.banners()] == [BANNER_READ_FAILURE]
    c.banner_action(BANNER_READ_FAILURE, "retry")
    rig.settle()
    assert c.banners() == ()
    assert c.detail is not None


# =============================================================================================
# levels
# =============================================================================================
def test_levels_across_layers_with_different_offsets(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    """A region asked before the overview's offset is known fixes its own: the levels (of the
    first layer, the detail) map the overview through ``for_layer``; int64 times read exactly."""
    r = _make(qtbot, settings, tasks, delay_ms=0)
    try:
        _levels_across_layers(r)
    finally:
        r.controller.release()
        r.host.deleteLater()


def _levels_across_layers(rig: Rig) -> None:
    base = 1_700_000_000_000_000_000
    lin = Linear(base=base, per_row=1000, per_col=1)
    rig.add("/ns", shape=(10**6, 10**4), dtype="i8", linear=lin)
    fake, c = rig.fake, rig.controller
    fake.op_delays["overview"] = 300  # the build's rows come after the region
    rig.open("/ns", settle=False)
    rig.qtbot.waitUntil(lambda: c.phase == "building", timeout=WAIT_MS)
    rig.view(500_000, 500_100, 5000, 5150, settle=False)
    (req,) = rig.regions()
    assert req.offset is None  # the image's offset is not known yet
    rig.qtbot.waitUntil(lambda: c.detail is not None, timeout=WAIT_MS)
    assert c.overview is None  # no overview row yet
    d = c.detail
    assert d is not None
    assert d.offset == base + 1000 * 500_000 + 5000  # its first value
    levels = c.levels
    assert levels is not None
    assert levels.base == d.offset
    fake.resume()
    rig.settle()
    ov = c.overview
    assert ov is not None
    assert ov.offset == base != d.offset
    final = c.levels
    assert final is not None
    assert final.base == d.offset
    for layer in (ov, c.detail):
        assert layer is not None
        assert layer.index is not None
        lo, hi = final.for_layer(layer.offset)
        assert lo == pytest.approx(final.lo + float(final.base - layer.offset))
        want = np.zeros_like(layer.index)
        imaging.map_to_index(layer.values, lo, hi, want, 0, layer.values.size)
        assert np.array_equal(layer.index, want)
    # an int64 time at 1:1 reads exactly (Python ints, no float64 rounding)
    c.hover((500_050, 5100))
    stored = base + 1000 * 500_050 + 5100
    assert c.readout_text() == f"Row 500,050 · Column 5,100 · {stored}"
    c.set_contrast("custom", (str(base), str(base + 10**12)))
    cl = c.levels
    assert cl is not None
    assert cl.base == d.offset
    assert cl.texts(c.axis, rig.settings.number_format()) == (
        str(base),
        str(base + 10**12),
    )


def test_a_build_end_with_many_parts_takes_the_levels_once(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build whose end brings every part at once (a worker build that finished out of order
    sends a part per run of rows) takes the Auto levels once for the batch, not once per part:
    CI run 19's I1 stalled 211 ms on Linux with the UI thread in those per-part percentiles.
    Every row is still placed and mapped."""
    r = _make(qtbot, settings, tasks, overview_parts=7, overview_done_parts=8)
    try:
        values = np.arange(1024 * 512, dtype=np.float32).reshape(1024, 512)
        r.add("/img", shape=(1024, 512), dtype="f4", values=values)
        calls: list[int] = []
        percentile = imaging.percentile_levels

        def counted(values: Any, *args: Any, **kwargs: Any) -> tuple[float, float] | None:
            calls.append(int(values.size))
            return percentile(values, *args, **kwargs)

        monkeypatch.setattr(imaging, "percentile_levels", counted)
        ends: list[int] = []
        r.fake.updated.connect(
            lambda u: ends.append(len(u.done.parts)) if u.done is not None else None
        )
        r.open("/img")
        assert ends == [8]  # the end brought all eight parts
        assert len(calls) <= 2  # the open's pass (an empty overview) and the end's one
        c = r.controller
        ov = c.overview
        assert ov is not None
        assert ov.index is not None
        assert np.isfinite(ov.values).all()  # every row placed
        assert int(ov.index.min()) >= 1  # and mapped
        assert c.levels is not None
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_auto_follows_partials_only_when_it_moves(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, overview_parts=6)
    try:
        bands = np.repeat(np.arange(7), 147)[:1024]  # the fake's 7 delivery chunks
        steady = np.arange(512, dtype=np.float32)[None, :] + 0.1 * bands[:, None]
        r.add("/steady", shape=(1024, 512), dtype="f4", values=steady.astype(np.float32))
        r.open("/steady")
        assert len(r.levels) == 1  # later bands move the percentiles by < 1/255: no re-map
        wide = steady.copy()
        wide[bands == 6] *= 100.0  # the last band (delivered second) widens the range
        r.add("/wide", shape=(1024, 512), dtype="f4", values=wide.astype(np.float32))
        r.levels.clear()
        r.open("/wide")
        assert len(r.levels) >= 2
        c = r.controller
        assert c.levels is not None
        assert c.levels.hi > 1000
        ov = c.overview
        assert ov is not None
        assert ov.index is not None
        lo, hi = c.levels.for_layer(ov.offset)
        want = np.zeros_like(ov.index)
        imaging.map_to_index(ov.values, lo, hi, want, 0, ov.values.size)
        assert np.array_equal(ov.index, want)  # the last adopted levels drew everything
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_minmax_visible_custom_and_diverging(rig: Rig) -> None:
    values = (np.arange(256 * 256, dtype=np.float64).reshape(256, 256) - 10_000.0).astype("f8")
    rig.add("/img", shape=(256, 256), dtype="f8", values=values)
    rig.open("/img")
    c = rig.controller
    c.set_contrast("minmax")
    rig.settle()
    lv = c.levels
    assert lv is not None
    assert lv.base + lv.lo == pytest.approx(-10_000.0)
    assert lv.base + lv.hi == pytest.approx(55_535.0)
    assert rig.settings.image_contrast() == "minmax"
    # visible: once, from what is shown
    rig.view(0, 10, 0, 10, target=(10, 10))
    c.fit_contrast_visible()
    rig.settle()
    vis = c.levels
    assert vis is not None
    assert vis.base + vis.hi < 0
    rig.view(200, 256, 0, 256, target=(56, 256))  # a pan: the levels stay
    assert c.levels == vis
    assert rig.settings.image_contrast() == "minmax"  # visible is session only
    # custom
    with pytest.raises(ValueError, match=LOW_HIGH_TEXT):
        c.set_contrast("custom", ("5", "5"))
    assert c.contrast == "visible"
    c.set_contrast("custom", ("-100", "1,000"))
    rig.settle()
    cl = c.levels
    assert cl is not None
    assert (cl.base + cl.lo, cl.base + cl.hi) == (-100.0, 1000.0)
    # diverging: symmetric about 0 (not for Custom)
    c.set_contrast("minmax")
    c.set_colormap("diverging")
    rig.settle()
    dl = c.levels
    assert dl is not None
    assert dl.base + dl.lo == pytest.approx(-(dl.base + dl.hi))
    assert dl.base + dl.hi == pytest.approx(55_535.0)
    assert rig.settings.image_colormap() == "diverging"
    c.set_colormap("viridis")
    back = c.levels
    assert back is not None
    assert back.base + back.lo == pytest.approx(-10_000.0)


def test_rgb_has_no_levels_and_ignores_contrast(rig: Rig) -> None:
    rig.add("/rgb", shape=(128, 96, 3), dtype="u1")
    rig.open("/rgb")
    c = rig.controller
    assert c.rgb
    assert c.levels is None
    c.set_contrast("minmax")
    assert c.contrast != "minmax" or c.levels is None
    ov = c.overview
    assert ov is not None
    assert ov.rgb
    assert c.status_text().startswith("128 × 96 pixels · RGB")
    c.hover((5, 7))
    assert c.readout_text() == "Row 5 · Column 7 · R 19 · G 104 · B 189"


# =============================================================================================
# readouts and selection
# =============================================================================================
def test_readouts_exact_or_approximate(rig: Rig) -> None:
    rig.add("/i2", shape=(512, 512), dtype="i2")
    rig.open("/i2")
    c = rig.controller
    rig.view(0, 100, 0, 150)
    c.hover((10, 20))
    assert c.readout_text() == "Row 10 · Column 20 · 50"
    c.hover(None)
    assert c.readout_text() == READOUT_IDLE
    # f8 at 1:1: "≈" (float32 residuals), no "mean of"
    rig.add("/f8", shape=(512, 512), dtype="f8", values=np.full((512, 512), 0.1) + np.arange(512))
    rig.open("/f8")
    rig.view(0, 100, 0, 150)
    c.hover((3, 4))
    assert c.readout_text().startswith("Row 3 · Column 4 · ≈ ")
    assert "mean of" not in c.readout_text()
    # a reduced view: the overview's block mean
    rig.add("/big", shape=(4096, 4096), dtype="f8", linear=Linear(base=0.5))
    rig.open("/big")
    rig.view(0, 4096, 0, 4096, target=(800, 800))
    assert all(q.path != "/big" for q in rig.regions())  # the fit view needs no detail
    c.hover((300, 301))
    assert c.readout_text() == "Row 300 · Column 301 · ≈ 905.0 (mean of 4 × 4 pixels)"


def test_int64_near_the_offset_is_exact_beyond_it_approximate(rig: Rig) -> None:
    values = np.full((256, 256), 10**15, dtype=np.int64)
    values[0, 0] = 10**15 + 5
    values[0, 1] = 10**15 + 2**25 + 1
    rig.add("/i8", shape=(256, 256), dtype="i8", values=values)
    rig.open("/i8")
    c = rig.controller
    ov = c.overview
    assert ov is not None
    assert ov.offset == 10**15 + 5
    c.hover((0, 0))
    assert c.readout_text() == f"Row 0 · Column 0 · {10**15 + 5}"
    c.hover((5, 5))  # residual -5: exact
    assert c.readout_text() == f"Row 5 · Column 5 · {10**15}"
    c.hover((0, 1))  # residual 2**25 - 4: beyond float32's integers
    assert "≈" in c.readout_text()


def test_select_asks_for_the_stored_value_and_copies(rig: Rig) -> None:
    values = np.arange(512.0 * 512).reshape(512, 512) / 3
    rig.add("/img", shape=(512, 512), dtype="f8", values=values)
    rig.open("/img")
    c = rig.controller
    c.select((100, 200))
    rig.settle()
    (req,) = [r.args["request"] for r in rig.fake.calls("request_pixel")]
    assert req.index == (100, 200)
    assert req.view == IMAGE_VIEW
    stored = (100 * 512 + 200) / 3
    assert c.readout_text().startswith("Selected: Row 100 · Column 200 · ")
    assert c.copy_text() == f"100\t200\t{stored!r}"
    assert c.selected_index() == (100, 200)
    c.select(None)
    assert c.copy_text() is None


def test_a_slice_change_bumps_and_rebuilds(rig: Rig) -> None:
    rig.add("/stack", shape=(4, 128, 128), dtype="i2")
    rig.open("/stack")
    c = rig.controller
    first = c.overview
    assert first is not None
    assert c.index == (0, 0, 0)
    c.select((5, 6))
    rig.settle()
    gens_before = len(rig.fake.calls("bump"))
    planes = rig.planes
    c.set_index((2, 0, 0))
    assert c.overview is first  # the previous plane stays drawn until the new one has pixels
    rig.settle()
    assert len(rig.fake.calls("bump")) == gens_before + 2  # the image and the region views
    assert c.index == (2, 0, 0)
    second = c.overview
    assert second is not None
    assert second is not first
    assert rig.planes == planes + 1
    pixels = [r.args["request"] for r in rig.fake.calls("request_pixel")]
    assert pixels[-1].index == (2, 5, 6)
    assert c.readout_text() == "Selected: Row 5 · Column 6 · 2017"  # 5 + 2·6 + 1000·2


def test_close_returns_the_budget(rig: Rig) -> None:
    budget = rig.budget
    plot0, strings0 = budget.used(PLOT_BUFFERS), budget.used(DECODED_STRINGS)
    rig.add("/big", shape=(10**6, 10**5), dtype="f4", linear=Linear())
    rig.open("/big")
    rig.view(0, 1000, 0, 1500)
    c = rig.controller
    c.set_contrast("custom", ("0", "10"))
    assert budget.used(PLOT_BUFFERS) > plot0
    assert budget.used(DECODED_STRINGS) > strings0
    state = c.close()
    assert budget.used(PLOT_BUFFERS) == plot0
    assert budget.used(DECODED_STRINGS) == strings0
    assert state is not None
    assert state.contrast == "custom"
    assert state.levels is not None
    assert state.rect == ViewRect(0, 1000, 0, 1500)
    # the state comes back
    rig.open("/big", state=state)
    assert c.contrast == "custom"
    assert c.restore_rect() == ViewRect(0, 1000, 0, 1500)
    assert c.restore_rect() is None
    c.close()
    assert budget.used(PLOT_BUFFERS) == plot0


def test_complex_part_rebuilds(rig: Rig) -> None:
    values = (np.arange(128 * 128).reshape(128, 128) * (1 + 1j)).astype("c8")
    rig.add("/z", shape=(128, 128), dtype="c8", values=values)
    rig.open("/z")
    c = rig.controller
    assert c.part == Selector.ABS
    c.set_part(Selector.REAL)
    rig.settle()
    opens = [r.args["request"] for r in rig.fake.calls("open")]
    assert opens[-1].part == Selector.REAL
    c.hover((1, 1))
    assert c.readout_text() == "Row 1 · Column 1 · Re z 129.0"  # complex64 parts are exact


def test_square_choice_and_stretched_status(rig: Rig) -> None:
    rig.add("/tall", shape=(10**6, 128), dtype="f4", linear=Linear())
    rig.open("/tall")
    c = rig.controller
    assert not c.square  # 10**6 : 128 is beyond 16:1
    assert c.status_text().endswith(" · stretched to fit")
    c.set_square(True)
    assert c.square
    assert not c.status_text().endswith(" · stretched to fit")
    state = c.close()
    assert state is not None
    assert state.square is True


# =============================================================================================
# edge cases
# =============================================================================================
def test_uint64_near_two_to_the_64_stays_exact(rig: Rig) -> None:
    top = 2**64 - 1
    values = np.full((128, 128), top - 1000, dtype=np.uint64)
    values[0, 0] = top
    values[5, 7] = top - 1
    rig.add("/u8", shape=(128, 128), dtype="u8", values=values)
    rig.open("/u8")
    c = rig.controller
    ov = c.overview
    assert ov is not None
    assert ov.offset == top
    c.hover((5, 7))
    assert c.readout_text() == f"Row 5 · Column 7 · {top - 1}"
    c.hover((0, 0))
    assert c.readout_text() == f"Row 0 · Column 0 · {top}"
    assert f"min {top - 1000} · max {top}" in c.status_text()
    c.set_contrast("minmax")
    levels = c.levels
    assert levels is not None
    assert levels.texts(c.axis, rig.settings.number_format()) == (  # type: ignore[arg-type]
        str(top - 1000),
        str(top),
    )


def test_all_nan_and_infinite_pixels(rig: Rig) -> None:
    rig.add("/nan", shape=(128, 128), dtype="f4", values=np.full((128, 128), np.nan, "f4"))
    rig.open("/nan")
    c = rig.controller
    assert c.phase == "ready"
    assert c.levels is None
    ov = c.overview
    assert ov is not None
    assert ov.index is not None
    assert int(ov.index.max()) == imaging.NAN_INDEX  # every pixel transparent
    assert rig.planes == 1  # the plane counts as shown (the slice bar goes on)
    assert c.status_text() == "128 × 128 pixels · every pixel drawn"
    c.hover((3, 3))
    assert c.readout_text() == "Row 3 · Column 3 · NaN"
    values = np.arange(128 * 128, dtype="f4").reshape(128, 128)
    values[2, 2] = np.inf
    values[2, 3] = -np.inf
    values[2, 4] = np.nan
    rig.add("/inf", shape=(128, 128), dtype="f4", values=values)
    rig.open("/inf")
    ov = c.overview
    assert ov is not None
    assert ov.index is not None
    assert ov.index[2, 2] == ov.index[2, 3] == ov.index[2, 4] == imaging.NAN_INDEX
    assert int(ov.index[2, 5]) >= 1
    levels = c.levels
    assert levels is not None
    assert np.isfinite(levels.lo)
    assert np.isfinite(levels.hi)


def test_a_restarted_worker_build_goes_on(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, overview_parts=4)
    try:
        r.add("/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
        r.fake.restart_build(after=1)
        r.open("/big")
        c = r.controller
        assert c.phase == "ready"
        assert c.banners() == ()
        builds = [b for b in r.fake.builds if b[0] == IMAGE_VIEW]
        assert len(builds) == 2  # resubmitted once with a new build id
        ov = c.overview
        assert ov is not None
        assert not bool(np.isnan(ov.values).any())
        r.fake.restart_build(after=0)
        r.fake.restart_build(after=0)
        c.retry()
        r.settle()
        assert c.phase == "stopped"  # restarted twice: the crash banner
        assert [b.kind for b in c.banners()] == [BANNER_WORKER_CRASHED]
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_stale_results_of_a_previous_image_are_dropped(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, delay_ms=0, overview_parts=3)
    try:
        r.add("/a", shape=(512, 512), dtype="f4")
        r.add("/b", shape=(256, 128), dtype="f4")
        r.fake.paused = True
        r.open("/a", settle=False)
        r.open("/b", settle=False)
        r.fake.resume()
        r.settle()
        c = r.controller
        opened = c.opened
        assert opened is not None
        assert opened.path == "/b"
        ov = c.overview
        assert ov is not None
        assert ov.values.shape == (256, 128)
    finally:
        r.controller.release()
        r.host.deleteLater()


def test_close_while_building_cancels_and_releases(
    qtbot: QtBot, settings: Settings, tasks: TaskRegistry
) -> None:
    r = _make(qtbot, settings, tasks, delay_ms=0, overview_parts=6)
    try:
        budget = r.budget
        plot0 = budget.used(PLOT_BUFFERS)
        r.fake.op_delays["overview"] = 100
        r.add("/big", shape=(2**20, 2**12), dtype="f4", linear=Linear())
        r.open("/big", settle=False)
        qtbot.waitUntil(lambda: r.controller.overview is not None, timeout=WAIT_MS)
        r.view(0, 2000, 0, 3000, settle=False)
        r.controller.release()
        assert budget.used(PLOT_BUFFERS) == plot0
        cancels = [x.args["view"] for x in r.fake.calls("cancel")]
        assert IMAGE_VIEW in cancels
        assert REGION_VIEW in cancels
        qtbot.wait(300)  # late deliveries are dropped
        assert r.controller.phase == "idle"
        assert budget.used(PLOT_BUFFERS) == plot0
        assert len(tasks) == 0
    finally:
        r.host.deleteLater()


def test_big_endian_values(rig: Rig) -> None:
    values = (np.arange(128 * 128, dtype=np.int64).reshape(128, 128) - 5000).astype(">i2")
    rig.add("/be", shape=(128, 128), dtype=">i2", values=values)
    rig.open("/be")
    c = rig.controller
    ov = c.overview
    assert ov is not None
    assert ov.values.dtype == np.float32
    assert ov.values.dtype.isnative
    assert np.array_equal(ov.values, values.astype(np.float32))
    c.hover((1, 2))
    assert c.readout_text() == f"Row 1 · Column 2 · {128 + 2 - 5000}"
    assert "min -5000 · max 11383" in c.status_text()

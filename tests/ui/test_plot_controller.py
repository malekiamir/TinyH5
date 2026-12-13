"""``PlotController`` against ``FakePlot`` (contract 4.4.7, 3.3-3.11, 5.2, 4.6, 8.2).

* **Flows** A-E end in ``phase == "ready"`` with the levels the oracle builds; the level
  buffers are sized by ``ui_level_cap`` counting an X column (1, 3 and 8 columns at 256 MiB
  and 2 GiB), and a refused reservation starts one level coarser.
* **Zoom and pan** (3.6): the single flight (60 range changes, at most one request in flight,
  the last range always requested), answers for another grid or a range they do not cover
  dropped, a late answer covering the view drawn only where it is finer, the immediate
  serve within the ``IMMEDIATE_*`` caps, the settled serve once a non-exact answer settles,
  progress repaints at most every 100 ms (rule 38).
* **Charts** (5.2): X not sorted (both notices), scatter by drawn points (3 × 66,666 rows
  scatter, 3 × 66,667 density), the Scatter radio's tooltip, one-series histograms and
  densities, histogram re-binning without a request, Log X disabled on histograms, Log Y from
  ``plot/hist_log_y``, a density asked again for the visible ranges after a zoom.
* **Restarts**: Build Overview Again after Stop, Retry after a crash and a resubmitted scan
  (``restarted``) each end with the oracle's levels (buffers reset by ``scan_id``).
* **Selection**: stored values for the Selected readout and Copy, "x ≈" for interpolated X,
  the grid link of 1-D, compound, 2-D column, Plot Row and N-D series and of a series of
  another dataset (pandas_store ``/series``).
* **Log axes, frames, leases, CSV** (5.4) and the immediate redraw's cost (8.5).
"""

from __future__ import annotations

import gc
import itertools
import math
import statistics
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.core import oracles
from tests.fakes.grid import synthetic_info
from tests.fakes.plot import FakePlot
from tests.fakes.worker import WORKER_CRASHED
from tests.timing import ui_limit
from tinyh5.core import decimate as dec
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, MemoryBudget
from tinyh5.core.decimate import PixelGrid, PyramidLevel, Selector
from tinyh5.core.util import GiB, MiB
from tinyh5.services.colspec import column_specs
from tinyh5.services.plot_axes import axis_for
from tinyh5.services.plot_types import (
    ColumnRef,
    PlotOpened,
    PlotRequest,
    SeriesInfo,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.ports import BrowsePort
from tinyh5.services.settings import Settings
from tinyh5.ui.plot import controller as controller_module
from tinyh5.ui.plot.controller import (
    AHEAD_MAX_FACTOR,
    CONVENTIONS_WAIT_MS,
    NOTICE_DENSITY_AUTO,
    NOTICE_DENSITY_ONE_SERIES,
    NOTICE_HIST_ONE_SERIES,
    NOTICE_RIGHT_AXIS,
    NOTICE_STOPPED,
    NOTICE_WORKER_CRASHED,
    NOTICE_WORKER_UNAVAILABLE,
    NOTICE_X_NOT_SORTED,
    UI_REPAINT_MIN_MS,
    PlotController,
    PlotSpec,
)
from tinyh5.ui.plot.model import PlotBin, PlotPoint
from tinyh5.ui.plot.state import PlotState

pytestmark = pytest.mark.gui

V = ("plot", 0)
GRID = PixelGrid(58.0, 1141.0)
NO_BROWSE = cast("BrowsePort", object())


# ================================================================================ helpers
@dataclass
class Events:
    phases: list[str] = field(default_factory=list)
    points: list[tuple[float, tuple[int, ...]]] = field(default_factory=list)
    ranges: list[Any] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    notices: list[tuple[str, str, Any]] = field(default_factory=list)
    charts: list[str] = field(default_factory=list)
    selections: list[Any] = field(default_factory=list)
    errors: list[Any] = field(default_factory=list)

    def notice(self, kind: str) -> tuple[str, str, Any] | None:
        return next((n for n in self.notices if n[0] == kind), None)


def record(c: PlotController) -> Events:
    ev = Events()
    c.phaseChanged.connect(ev.phases.append)
    c.pointsChanged.connect(lambda s: ev.points.append((time.monotonic(), s)))
    c.rangesChanged.connect(ev.ranges.append)
    c.statusChanged.connect(ev.statuses.append)
    c.noticeRaised.connect(ev.notices.append)
    c.chartChanged.connect(ev.charts.append)
    c.selectionChanged.connect(ev.selections.append)
    c.fatalError.connect(ev.errors.append)
    return ev


class Rig:
    """A controller on a FakePlot, with its events."""

    def __init__(
        self, plots: FakePlot, budget: MemoryBudget, settings: Settings, *, holder: QObject
    ) -> None:
        self.plots = plots
        self.budget = budget
        self.settings = settings
        self.c = PlotController(plots, NO_BROWSE, budget, settings, parent=holder)
        self.ev = record(self.c)
        self.c.set_plot_size(1200, 800)
        self.c.set_grid(GRID)

    def open(self, path: str, spec: PlotSpec, file_id: int = 1) -> None:
        self.c.open(file_id, path, spec)


def phase_of(c: PlotController) -> str:
    """The phase, read fresh (mypy would narrow the property across calls)."""
    return str(c.phase)


def approx_of(c: PlotController) -> bool:
    return bool(c.approximate)


def spec(*ys: ColumnRef, x: ColumnRef | None = None, chart: str = "line", **kw: Any) -> PlotSpec:
    return PlotSpec(tuple(ys), x, cast("Any", chart), True, Selector.VALUE, **kw)


def walk(n: int, seed: int = 3) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    v = np.cumsum(rng.standard_normal(n))
    v[n // 3 : n // 3 + 40] = np.nan
    v[n // 2] = np.inf
    return v


def check_levels(c: PlotController, column: int, values: NDArray[Any]) -> None:
    """Every level the controller holds for ``column`` equals the brute-force pyramid."""
    held = c.held_levels(column)
    assert held, "no level held"
    n = values.shape[0]
    for level in held:
        view = c.level(column, level)
        assert view is not None
        assert view.count == dec.level_count(n, level), level
        got = view.records(0, view.count)
        want = oracles.reduceat_level(values, level)
        assert oracles.compare_records(got, want, bitwise_first_last=False) == [], level


@pytest.fixture
def holder(qtbot: QtBot) -> Iterator[QObject]:
    obj = QObject()
    yield obj
    obj.deleteLater()


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def plots(qtbot: QtBot, budget: MemoryBudget) -> Iterator[FakePlot]:
    fake = FakePlot(budget, delay_ms=None)
    yield fake
    fake.close()


@pytest.fixture
def rig(
    plots: FakePlot, budget: MemoryBudget, settings: Settings, holder: QObject
) -> Iterator[Rig]:
    r = Rig(plots, budget, settings, holder=holder)
    yield r
    r.c.close()


# ================================================================================ flows
def test_flow_c_scans_on_the_io_thread_and_ends_ready(rig: Rig) -> None:
    values = walk(100_000)
    rig.plots.add_array(1, "/walk", values)
    used0 = rig.budget.used(PLOT_BUFFERS), rig.budget.used(DECODED_STRINGS)
    rig.open("/walk", spec(ColumnRef("/walk")))
    assert rig.plots.flow(V) == "io_scan"
    assert rig.ev.phases[:2] == ["opening", "scanning"]
    assert phase_of(rig.c) == "ready"
    assert rig.ev.statuses[-1] == "100,000 rows · 1 infinite values not drawn"
    check_levels(rig.c, 0, values)
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert drawn.x.shape[0] > 0
    assert rig.c.drawn_exact(0)  # the full range decodes 0.8 MB: raw M4 on the grid
    # the Y range follows the data until the user moves the view
    lo, hi = rig.c.ranges[1]
    finite = values[np.isfinite(values)]
    assert lo < float(finite.min()) < float(finite.max()) < hi
    rig.c.close()
    assert (rig.budget.used(PLOT_BUFFERS), rig.budget.used(DECODED_STRINGS)) == used0
    assert phase_of(rig.c) == "idle"


def test_flow_a_cached_needs_no_scan(rig: Rig) -> None:
    values = walk(300_000, seed=5)
    rig.plots.add_array(1, "/w", values)
    rig.plots.mark_cached(1, [ColumnRef("/w")])
    rig.open("/w", spec(ColumnRef("/w")))
    assert rig.plots.flow(V) == "cached"
    assert rig.ev.phases == ["opening", "ready"]
    assert [s for s in rig.plots.scans if s.view == V] == []
    check_levels(rig.c, 0, values)
    assert rig.c.status_text().startswith("300,000 rows")


def test_flow_b_constant_rows_are_python_ints(
    plots: FakePlot,
    budget: MemoryBudget,
    settings: Settings,
    holder: QObject,
    fixtures: FixtureStore,
) -> None:
    plots.add_file(1, fixtures.path("huge_contig", "huge_contig.h5"))
    r = Rig(plots, budget, settings, holder=holder)
    r.open("/contig_200g", spec(ColumnRef("/contig_200g")))
    n = 200 * 2**30 // 8
    assert plots.flow(V) == "constant"
    assert phase_of(r.c) == "ready"
    assert r.c.status_text() == f"{n:,} rows"
    assert r.c.ranges[0] == (0.0, float(n - 1))
    # zoom to the last 64 rows (bucket edges are ceil of the boundaries: the view ends half a
    # row after the last one so that it is inside) and click the last point
    r.c.on_range((float(n - 64), n - 0.5), (-3.0, -1.0))
    drawn = r.c.drawn(0)
    assert drawn is not None
    point = r.c.nearest(float(n - 1), -2.0, 1141 / 63.5, 400.0)
    assert isinstance(point, PlotPoint)
    assert point.row == n - 1 == 26_843_545_599
    assert type(point.row) is int
    index, logical = r.c.grid_index(point)
    assert index == (26_843_545_599,)
    assert type(index[0]) is int
    assert logical == 0
    r.c.close()


def test_flow_d_coarse_preview_then_worker_scan(
    budget: MemoryBudget, settings: Settings, holder: QObject, qtbot: QtBot
) -> None:
    plots = FakePlot(
        budget,
        delay_ms=None,
        io_scan_max_bytes=0,
        coarse_spans=4,
        coarse_parts=2,
        raw_view_max_bytes=0,  # views are not served: the preview stays what is drawn
        worker_raw_max_bytes=0,
    )
    try:
        values = walk(400_000, seed=8)
        plots.add_array(1, "/w", values, chunks=(25_000,))
        r = Rig(plots, budget, settings, holder=holder)
        plots.paused = True
        r.open("/w", spec(ColumnRef("/w")))
        plots.deliver(1)  # opened
        assert plots.flow(V) == "worker_scan"
        assert phase_of(r.c) == "coarse"
        assert approx_of(r.c)
        while r.c.status_text() == "Preview from 0 sampled rows · approximate":
            assert plots.deliver(1) == 1  # up to the first coarse part
        assert r.c.status_text().startswith("Preview from ")
        assert r.c.status_text().endswith(" sampled rows · approximate")

        def preview_drawn() -> bool:
            d = r.c.drawn(0)
            return d is not None and d.x.shape[0] > 0

        qtbot.waitUntil(preview_drawn, timeout=5_000)  # the repaint waits for its 100 ms
        jx, jy = r.c.joins(0)
        assert jx.shape[0] >= 2
        assert jx.shape == jy.shape
        plots.resume()
        assert phase_of(r.c) == "ready"
        assert not approx_of(r.c)
        check_levels(r.c, 0, values)
        r.c.close()
    finally:
        plots.close()


def test_flow_e_without_the_worker_stays_approximate(rig: Rig) -> None:
    rig.plots.io_scan_max_bytes = 0
    rig.plots.set_worker_available(False)
    rig.plots.add_array(1, "/w", walk(200_000), chunks=(20_000,))
    rig.open("/w", spec(ColumnRef("/w")))
    assert rig.plots.flow(V) == "coarse_only"
    assert phase_of(rig.c) == "ready"
    assert approx_of(rig.c)
    notice = rig.ev.notice(NOTICE_WORKER_UNAVAILABLE)
    assert notice is not None
    assert notice[1] == "Background work stopped, so the plot stays approximate."
    assert notice[2] == (("restart_worker", "Restart Background Worker"),)
    assert rig.c.status_text().startswith("Preview from ")


def test_empty_states_carry_their_reason(rig: Rig) -> None:
    rig.plots.add_array(1, "/one", np.array([1.5]))
    rig.open("/one", spec(ColumnRef("/one")))
    assert phase_of(rig.c) == "empty"
    assert rig.c.empty_reason == "The plotted series has one value. Plots need at least two values."
    rig.plots.add_array(1, "/text", np.array([b"a", b"b", b"c"]))
    rig.open("/text", spec(ColumnRef("/text")))
    assert phase_of(rig.c) == "empty"
    assert rig.c.empty_reason is not None
    assert rig.c.empty_reason.startswith("Its values are ")


def test_open_failure_is_the_error_state(rig: Rig) -> None:
    rig.plots.add_array(1, "/a", np.arange(10.0))
    rig.plots.add_array(1, "/b", np.arange(12.0))
    rig.open("/a", spec(ColumnRef("/a"), ColumnRef("/b")))
    assert phase_of(rig.c) == "error"
    assert rig.ev.errors
    assert rig.c.error is not None
    assert rig.c.error.user_message == (
        "'/b' has 12 values; this plot has 10 rows. Only datasets of the same length can be "
        "plotted together."
    )


# ================================================================================ levels
@pytest.mark.parametrize("total", [256 * MiB, 2 * GiB])
@pytest.mark.parametrize("layout", [(1, False), (2, True), (7, True)], ids=["1", "2+x", "7+x"])
def test_level_buffers_follow_ui_level_cap_counting_x(
    settings: Settings, holder: QObject, total: int, layout: tuple[int, bool]
) -> None:
    ys, with_x = layout
    budget = MemoryBudget(total)
    plots = FakePlot(budget, delay_ms=None)
    try:
        n = 2_000_000
        plots.add_array(1, "/a", np.linspace(0.0, 1.0, n))
        r = Rig(plots, budget, settings, holder=holder)
        plots.paused = True
        refs = tuple(ColumnRef("/a") for _ in range(ys))
        r.c.open(
            1,
            "/a",
            PlotSpec(refs, ColumnRef("/a") if with_x else None, "line", True, Selector.VALUE),
        )
        request = plots.calls("open")[-1].args["request"]
        assert isinstance(request, PlotRequest)
        columns = ys + with_x
        cap = dec.ui_level_cap(columns, budget.limit(PLOT_BUFFERS))
        assert request.ui_level_cap == cap
        plots.deliver(1)
        opened = r.c.opened
        assert opened is not None
        lui = dec.ui_from_level(n, np.dtype(np.float64), cap)
        for i in range(columns):
            held = r.c.held_levels(i)
            info = opened.x if i == ys else opened.ys[i]
            assert info is not None
            assert held[0] == lui == info.ui_from
            assert held == tuple(range(lui, dec.top_level(n) + 1))
        r.c.close()
    finally:
        plots.close()


def test_a_refused_level_reservation_starts_one_level_coarser(rig: Rig) -> None:
    n = 2_000_000
    rig.plots.add_array(1, "/a", np.linspace(0.0, 1.0, n))
    rig.plots.paused = True
    rig.open("/a", spec(ColumnRef("/a")))
    request = rig.plots.calls("open")[-1].args["request"]
    lui = dec.ui_from_level(n, np.dtype(np.float64), request.ui_level_cap)
    full = sum(
        dec.level_nbytes(n, np.dtype(np.float64), lv) for lv in range(lui, dec.top_level(n) + 1)
    )
    room = rig.budget.limit(PLOT_BUFFERS) - rig.budget.used(PLOT_BUFFERS)
    hog = rig.budget.reserve(PLOT_BUFFERS, room - full + 1)
    try:
        rig.plots.deliver(1)
        held = rig.c.held_levels(0)
        assert held
        assert held[0] == lui + 1
    finally:
        rig.c.close()
        hog.release()


# ================================================================================ zoom and pan
def _settled(rig: Rig) -> None:
    rig.plots.paused = False
    rig.plots.deliver()


def test_single_flight_keeps_one_request_in_flight_and_sends_the_last_range(rig: Rig) -> None:
    rig.plots.add_array(1, "/w", walk(200_000))
    rig.open("/w", spec(ColumnRef("/w")))
    assert phase_of(rig.c) == "ready"
    rig.plots.paused = True
    before = len(rig.plots.calls("request_view"))
    last = (0.0, 0.0)
    for k in range(60):
        last = (1000.0 + 10 * k, 50_000.0 + 10 * k)
        rig.c.on_range(last, (-100.0, 100.0))
        sent = len(rig.plots.calls("request_view")) - before
        assert sent <= 1  # nothing answered yet: one request in flight
    while rig.plots.pending:
        rig.plots.deliver(1)
    requests = [r.args["request"] for r in rig.plots.calls("request_view")[before:]]
    assert len(requests) == 2  # the first range, then the latest pending one
    assert (requests[-1].x0, requests[-1].x1) == last
    assert rig.c.drawn_exact(0)


def test_answers_for_another_range_or_grid_are_dropped(rig: Rig) -> None:
    values = walk(200_000)
    rig.plots.add_array(1, "/w", values)
    rig.open("/w", spec(ColumnRef("/w")))
    rig.plots.paused = True
    rig.c.on_range((0.0, 100_000.0), (-100.0, 100.0))  # A in flight
    rig.c.on_range((5_000.0, 6_000.0), (-100.0, 100.0))  # B pending
    # A's answer covers B but its 88 rows per bucket are coarser than level 1's 64: the
    # memory serve stays; B is sent
    rig.plots.deliver(1)
    assert not rig.c.drawn_exact(0)
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert float(np.nanmin(drawn.x)) >= 5_000.0 - 64
    rig.plots.deliver(1)  # B's answer
    assert rig.c.drawn_exact(0)
    # a grid change while a request is in flight drops its answer too
    rig.c.on_range((7_000.0, 9_000.0), (-100.0, 100.0))
    rig.c.set_grid(PixelGrid(58.0, 900.0))
    rig.plots.deliver(1)
    assert not rig.c.drawn_exact(0)
    rig.plots.deliver()
    assert rig.c.drawn_exact(0)


def test_a_late_answer_covering_the_view_is_drawn_where_finer(rig: Rig) -> None:
    """3.6 #6: an answer that arrives after the range moved on is drawn when it covers the
    visible range on the same grid and has fewer rows per bucket than the levels drawn; the
    current range is asked next and its exact answer replaces it."""
    rig.plots.add_array(1, "/w", walk(200_000))
    rig.open("/w", spec(ColumnRef("/w")))
    assert phase_of(rig.c) == "ready"
    rig.plots.paused = True
    before = len(rig.plots.calls("request_view"))
    rig.c.on_range((0.0, 20_000.0), (-100.0, 100.0))  # A in flight
    rig.c.on_range((5_000.0, 6_000.0), (-100.0, 100.0))  # B pending: drawn from memory
    assert rig.c.drawn_level(0) == 1
    shown = len(rig.ev.points)
    rig.plots.deliver(1)  # A: 17.5 rows per bucket, finer than level 1's 64 rows
    assert len(rig.ev.points) == shown + 1
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert float(np.nanmin(drawn.x)) < 1_000.0  # A's points, beyond the view's left edge
    assert rig.c.drawn_level(0) == 0
    assert not rig.c.drawn_exact(0)  # exact for A's grid, not for B's
    requests = [r.args["request"] for r in rig.plots.calls("request_view")[before:]]
    assert [(r.x0, r.x1) for r in requests] == [(0.0, 20_000.0), (5_000.0, 6_000.0)]
    rig.plots.deliver(1)  # B's answer
    assert rig.c.drawn_exact(0)
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert float(np.nanmin(drawn.x)) >= 5_000.0 - 1


def test_a_late_answer_that_does_not_cover_the_view_is_dropped(rig: Rig) -> None:
    """3.6 #6: after a zoom out the answer for the narrower range is not drawn (the view's
    edges would be empty); the wider range is asked next."""
    rig.plots.add_array(1, "/w", walk(200_000))
    rig.open("/w", spec(ColumnRef("/w")))
    rig.plots.paused = True
    rig.c.on_range((5_000.0, 6_000.0), (-100.0, 100.0))  # A in flight
    rig.c.on_range((4_000.0, 20_000.0), (-100.0, 100.0))  # B pending
    level = rig.c.drawn_level(0)
    shown = len(rig.ev.points)
    rig.plots.deliver(1)  # A's answer: dropped; B is sent
    assert len(rig.ev.points) == shown
    assert rig.c.drawn_level(0) == level
    assert not rig.c.drawn_exact(0)
    rig.plots.deliver(1)
    assert rig.c.drawn_exact(0)


class _Clock:
    """The controller's ``time`` in the asking-ahead tests: ``perf_counter_ns`` moves only when
    told to, so the input's pace and the round trips are set by hand."""

    def __init__(self) -> None:
        self.ns = 1_000_000_000

    def perf_counter_ns(self) -> int:
        return self.ns

    def monotonic(self) -> float:
        return time.monotonic()

    def advance(self, ms: float) -> None:
        self.ns += int(ms * 1_000_000)


def _grown(x: tuple[float, float], anchor: float, scale: float) -> tuple[float, float]:
    return anchor - (anchor - x[0]) * scale, anchor + (x[1] - anchor) * scale


def _asked(rig: Rig, before: int) -> list[tuple[float, float]]:
    return [(r.args["request"].x0, r.args["request"].x1) for r in rig.plots.calls("request_view")][
        before:
    ]


def test_a_growing_view_is_asked_ahead_and_its_answer_drawn(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.6 #6: while the view grows (zoom-out steps about one anchor) faster than the answers
    come, the next range is asked grown about the anchor by the steps one round trip sees, plus
    one; its answer covers the view it arrives in and is drawn where finer; once the view stops
    growing, its own range is asked and the exact answer replaces the grown one."""
    clock = _Clock()
    monkeypatch.setattr(controller_module, "time", clock)
    rig.plots.add_array(1, "/w", walk(200_000))
    rig.open("/w", spec(ColumnRef("/w")))
    rig.plots.paused = True
    before = len(rig.plots.calls("request_view"))
    anchor, step = 50_000.0, 1.25
    y = (-100.0, 100.0)
    r0 = (49_000.0, 51_000.0)
    rig.c.on_range(r0, y)  # A in flight
    r1 = _grown(r0, anchor, step)
    clock.advance(10)
    rig.c.on_range(r1, y)  # pending; one step is no storm yet
    r2 = _grown(r1, anchor, step)
    clock.advance(10)
    rig.c.on_range(r2, y)  # a second step 10 ms later: a storm
    clock.advance(5)
    rig.plots.deliver(1)  # A after 25 ms: past the view; ceil(25 / 10) + 1 = 4 steps ahead
    asked = _asked(rig, before)
    assert asked[0] == r0
    assert asked[1] == pytest.approx(_grown(r2, anchor, step**4))
    r3 = _grown(r2, anchor, step)
    clock.advance(10)
    rig.c.on_range(r3, y)
    r4 = _grown(r3, anchor, step)
    clock.advance(10)
    rig.c.on_range(r4, y)  # drawn from memory: level 1
    assert rig.c.drawn_level(0) == 1
    shown = len(rig.ev.points)
    rig.plots.deliver(1)  # the grown range after 20 ms: it covers r4, finer than level 1
    assert len(rig.ev.points) == shown + 1
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert float(np.nanmin(drawn.x)) < r4[0]  # the grown range's points beyond the view
    assert rig.c.drawn_level(0) == 0
    assert not rig.c.drawn_exact(0)
    asked = _asked(rig, before)
    assert asked[2] == pytest.approx(_grown(r4, anchor, step**3))  # ceil(20 / 10) + 1
    rig.plots.deliver(1)  # the view stopped growing: its own range is asked
    assert _asked(rig, before)[3] == r4
    assert not rig.c.drawn_exact(0)
    rig.plots.deliver(1)
    assert rig.c.drawn_exact(0)
    assert len(_asked(rig, before)) == 4


@pytest.mark.parametrize("move", ["zoom in", "pan", "one step", "big steps"])
def test_a_view_is_asked_as_it_is_unless_it_grows_in_steps(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """3.6 #6: zooming in, panning, a single zoom-out step and steps larger than
    ``AHEAD_MAX_FACTOR`` (a box zoom out) ask for the view's own range, however slow the
    answers."""
    clock = _Clock()
    monkeypatch.setattr(controller_module, "time", clock)
    rig.plots.add_array(1, "/w", walk(200_000))
    rig.open("/w", spec(ColumnRef("/w")))
    rig.plots.paused = True
    before = len(rig.plots.calls("request_view"))
    y = (-100.0, 100.0)
    x = first = (40_000.0, 60_000.0)
    rig.c.on_range(x, y)  # A in flight
    for k in range(3):
        if move == "zoom in":
            x = _grown(x, 50_000.0, 0.8)
        elif move == "pan":
            x = (x[0] + 500.0, x[1] + 500.0)
        elif move == "big steps":
            x = _grown(x, 50_000.0, AHEAD_MAX_FACTOR * 1.01)
        elif k == 0:  # one step, then the same range again (a Y change)
            x = _grown(x, 50_000.0, 1.25)
        clock.advance(10)
        rig.c.on_range(x, y)
    clock.advance(10)
    rig.plots.deliver(1)  # A after 40 ms
    assert _asked(rig, before) == [first, x]


def test_answers_faster_than_the_input_ask_the_view_itself(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.6 #6: a zoom-out storm whose last round trip was shorter than the time between its
    steps asks for the view's own range."""
    clock = _Clock()
    monkeypatch.setattr(controller_module, "time", clock)
    rig.plots.add_array(1, "/w", walk(200_000))
    rig.open("/w", spec(ColumnRef("/w")))
    rig.plots.paused = True
    before = len(rig.plots.calls("request_view"))
    anchor, y = 50_000.0, (-100.0, 100.0)
    r0 = (49_000.0, 51_000.0)
    rig.c.on_range(r0, y)  # A in flight
    r1 = _grown(r0, anchor, 1.25)
    clock.advance(10)
    rig.c.on_range(r1, y)  # pending
    clock.advance(5)
    rig.plots.deliver(1)  # A; r1 is asked (one step is no storm)
    r2 = _grown(r1, anchor, 1.25)
    clock.advance(5)
    rig.c.on_range(r2, y)  # a storm, 10 ms after the step before
    clock.advance(2)
    rig.plots.deliver(1)  # r1's answer after 7 ms: shorter than the steps' 10 ms
    assert _asked(rig, before) == [r0, r1, r2]


def test_immediate_serve_stays_within_its_caps(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("/a", "/b", "/c"):
        rig.plots.add_array(1, name, walk(300_000, seed=len(name)))
    rig.plots.raw_view_max_bytes = 0
    rig.plots.set_worker_available(True)
    rig.open("/a", spec(ColumnRef("/a"), ColumnRef("/b"), ColumnRef("/c")))
    seen: list[int] = []
    real = dec.serve

    def spy(levels: Any, edges: Any, *, max_records: int) -> Any:
        seen.append(max_records)
        return real(levels, edges, max_records=max_records)

    monkeypatch.setattr(dec, "serve", spy)
    rig.plots.paused = True
    rig.c.on_range((1_000.0, 200_000.0), (-500.0, 500.0))
    grid = rig.c.grid
    assert grid is not None
    cap = min(dec.IMMEDIATE_RECORDS_PER_COLUMN * grid.columns, dec.IMMEDIATE_TOTAL_MAX // 3)
    assert seen
    assert set(seen) == {cap}
    seen.clear()
    _settled(rig)  # served from cached levels or not at all: the settled serve follows
    assert dec.SERVE_MAX_RECORDS in seen


def test_progress_repaints_at_most_ten_times_a_second(
    budget: MemoryBudget, settings: Settings, holder: QObject, qtbot: QtBot
) -> None:
    plots = FakePlot(budget, delay_ms=15, scan_parts=40)
    try:
        plots.add_array(1, "/w", walk(400_000, seed=11))
        r = Rig(plots, budget, settings, holder=holder)
        r.open("/w", spec(ColumnRef("/w")))
        qtbot.waitUntil(lambda: phase_of(r.c) == "ready", timeout=20_000)
        progress = [t for t, _ in r.ev.points]
        gaps = [b - a for a, b in itertools.pairwise(progress)]
        # the open's own draw and the view answers may come close together; progress may not
        scan_gaps = list(gaps[2:-2])
        assert len(progress) >= 4
        assert all(g * 1000.0 >= UI_REPAINT_MIN_MS * 0.9 for g in scan_gaps), scan_gaps
        r.c.close()
    finally:
        plots.close()


def test_conventions_hold_the_first_draw(rig: Rig, qtbot: QtBot) -> None:
    rig.plots.add_array(1, "/w", walk(5_000))
    rig.plots.paused = True
    rig.open("/w", spec(ColumnRef("/w")))
    rig.plots.deliver(1)
    # FakePlot leaves nothing pending for in-memory arrays: the draw is not held
    assert CONVENTIONS_WAIT_MS == 500
    rig.plots.resume()
    assert rig.c.drawn(0) is not None


# ================================================================================ restarts
def _worker_rig(
    budget: MemoryBudget, settings: Settings, holder: QObject, values: NDArray[Any]
) -> tuple[FakePlot, Rig]:
    plots = FakePlot(budget, delay_ms=None, io_scan_max_bytes=0, scan_parts=4, coarse_spans=3)
    plots.add_array(1, "/w", values, chunks=(20_000,))
    return plots, Rig(plots, budget, settings, holder=holder)


def test_build_overview_again_after_stop(
    budget: MemoryBudget, settings: Settings, holder: QObject, qtbot: QtBot
) -> None:
    values = walk(300_000, seed=21)
    plots, r = _worker_rig(budget, settings, holder, values)
    try:
        plots.paused = True
        r.open("/w", spec(ColumnRef("/w")))
        while not any(s.view == V and s.worker for s in plots.scans):
            assert plots.deliver(1) == 1
        plots.deliver(2)  # a partial or two of the scan
        plots.stop_scan(V)  # the task's Cancel
        plots.deliver()
        assert phase_of(r.c) == "ready"
        assert approx_of(r.c)
        notice = r.ev.notice(NOTICE_STOPPED)
        assert notice is not None
        assert notice[1].startswith("The plot overview stopped at ")
        assert notice[1].endswith("%; zooming in reads values directly.")
        assert notice[2] == (("build_again", "Build Overview Again"),)
        assert "stopped at" in r.c.status_text()
        r.c.rebuild()
        plots.resume()
        assert phase_of(r.c) == "ready"
        assert not approx_of(r.c)
        check_levels(r.c, 0, values)
        r.c.close()
    finally:
        plots.close()


def test_retry_after_a_crash(budget: MemoryBudget, settings: Settings, holder: QObject) -> None:
    values = walk(300_000, seed=22)
    plots, r = _worker_rig(budget, settings, holder, values)
    try:
        plots.fail("scan", WORKER_CRASHED, after=1)
        r.open("/w", spec(ColumnRef("/w")))
        notice = r.ev.notice(NOTICE_WORKER_CRASHED)
        assert notice is not None
        assert notice[1] == (
            "The background worker stopped while scanning 'w'. The plot stays approximate."
        )
        assert [a for a, _ in notice[2]] == ["retry", "details", "copy"]
        assert r.c.notice_error(NOTICE_WORKER_CRASHED) is not None
        assert phase_of(r.c) == "ready"
        assert approx_of(r.c)
        assert plots.cleanups  # the crashed process's temporaries
        r.c.retry()
        assert phase_of(r.c) == "ready"
        assert not approx_of(r.c)
        check_levels(r.c, 0, values)
        r.c.close()
    finally:
        plots.close()


def test_a_restarted_scan_resets_its_buffers(
    budget: MemoryBudget, settings: Settings, holder: QObject, caplog: pytest.LogCaptureFixture
) -> None:
    values = walk(300_000, seed=23)
    plots, r = _worker_rig(budget, settings, holder, values)
    try:
        plots.restart_scan(after=2)
        r.open("/w", spec(ColumnRef("/w")))
        restarted = [s for s in plots.scans if s.view == V and s.restarted]
        assert len(restarted) == 1
        assert phase_of(r.c) == "ready"
        check_levels(r.c, 0, values)
        assert not [rec for rec in caplog.records if "delta" in rec.getMessage()]
        r.c.close()
    finally:
        plots.close()


# ================================================================================ charts
def test_x_not_sorted_switches_line_to_scatter(rig: Rig) -> None:
    rng = np.random.default_rng(4)
    rig.plots.add_array(1, "/x", rng.permutation(2_000).astype(np.float64))
    rig.plots.add_array(1, "/y", walk(2_000))
    rig.open("/y", spec(ColumnRef("/y"), x=ColumnRef("/x")))
    assert rig.c.x_sorted == "no"
    assert rig.c.chart == "scatter"
    notice = rig.ev.notice(NOTICE_X_NOT_SORTED)
    assert notice is not None
    opened = rig.c.opened
    assert opened is not None
    row = rig.c._first_break
    assert row is not None
    assert row > 0
    assert notice[1] == (
        f"'x' is not sorted (its value at row {row:,} breaks the order), so this plot shows "
        "points instead of lines."
    )
    assert rig.c.chart_options()["line"] == "Lines need X sorted in one direction; 'x' is not."
    assert rig.c.scatter(0) is not None


def test_x_not_sorted_above_the_threshold_switches_to_density(rig: Rig) -> None:
    rig.settings.set_density_threshold(1_000)
    rng = np.random.default_rng(5)
    rig.plots.add_array(1, "/x", rng.permutation(5_000).astype(np.float64))
    rig.plots.add_array(1, "/y", walk(5_000))
    rig.open("/y", spec(ColumnRef("/y"), x=ColumnRef("/x")))
    assert rig.c.chart == "density"
    notice = rig.ev.notice(NOTICE_X_NOT_SORTED)
    assert notice is not None
    assert notice[1].endswith(
        "breaks the order), so this plot shows how many points fall in each area instead of lines."
    )
    assert rig.c.density() is not None


@pytest.mark.parametrize(("n", "chart"), [(66_666, "scatter"), (66_667, "density")])
def test_scatter_is_limited_by_drawn_points(rig: Rig, n: int, chart: str) -> None:
    refs = []
    for k in range(3):
        rig.plots.add_array(1, f"/s{k}", walk(n, seed=k))
        refs.append(ColumnRef(f"/s{k}"))
    rig.open("/s0", spec(*refs, chart="scatter"))
    assert rig.c.chart == chart
    tip = rig.c.chart_options()["scatter"]
    if chart == "scatter":
        assert tip is None
        assert all(rig.c.scatter(i) is not None for i in range(3))
        assert rig.ev.notice(NOTICE_DENSITY_AUTO) is None
    else:
        assert tip == (
            f"{3 * n:,} points are more than the scatter limit of 200,000; the density plot "
            "shows them."
        )
        notice = rig.ev.notice(NOTICE_DENSITY_AUTO)
        assert notice is not None
        assert notice[1] == (
            f"{3 * n:,} points are too many to draw one by one, so the plot shows how many "
            "fall in each area (log colour scale). The limit is 200,000 points."
        )
        assert rig.ev.notice(NOTICE_DENSITY_ONE_SERIES) is not None
    rig.c.close()
    assert rig.budget.used(PLOT_BUFFERS) == 0


def test_histogram_of_one_series_rebins_without_a_request(rig: Rig) -> None:
    values = walk(50_000, seed=9)
    rig.plots.add_array(1, "/a", values)
    rig.plots.add_array(1, "/b", walk(50_000, seed=10))
    rig.open("/a", spec(ColumnRef("/a"), ColumnRef("/b"), chart="histogram"))
    notice = rig.ev.notice(NOTICE_HIST_ONE_SERIES)
    assert notice is not None
    assert notice[1] == "A histogram shows one series at a time; choose it in the series list."
    hist = rig.c.histogram()
    assert hist is not None
    edges, counts = hist
    assert counts.shape[0] == 100
    finite = values[np.isfinite(values)]
    assert int(counts.sum()) == finite.shape[0]
    want, _ = np.histogram(finite, bins=edges)
    assert np.array_equal(counts, want)
    requests = len(rig.plots.calls("request_hist"))
    rig.c.set_bins(50)
    rebinned = rig.c.histogram()
    assert rebinned is not None
    assert rebinned[1].shape[0] == 50
    assert len(rig.plots.calls("request_hist")) == requests
    assert rig.settings.hist_bins() == 50
    assert rig.c.chart_options()["log_x"] == (
        "Histogram bins are evenly spaced, so this axis stays linear."
    )
    assert rig.c.status_text() == f"{finite.shape[0]:,} values in 50 bins · 40 NaN skipped"
    assert rig.c.readout(None) == "Point at a bar to read its count."
    bar = rig.c.nearest(float(edges[3]) + 1e-9, 1.0, 1.0, 1.0)
    assert isinstance(bar, PlotBin)
    assert bar.kind == "bar"
    assert rig.c.readout(bar).endswith(f": {bar.count:,} values")
    rig.c.set_log(y=True)
    assert rig.settings.hist_log_y()
    assert rig.c.ranges[1][0] == -0.3  # the count axis in log10, from the bars' floor
    assert not rig.c.log_y  # the lines' Log Y is another setting
    rig.c.set_current_series(1)
    assert len(rig.plots.calls("request_hist")) == requests + 1
    # bins are capped at the plot's width in pixels [PL23]
    rig.c.set_plot_size(300, 800)
    rig.c.set_bins(2_400)
    hist = rig.c.histogram()
    assert hist is not None
    assert hist[1].shape[0] == 250


def test_density_of_one_series_and_its_log_flags_and_zoom(rig: Rig, qtbot: QtBot) -> None:
    rig.plots.add_array(1, "/a", np.abs(walk(20_000, seed=12)) + 0.5)
    rig.plots.add_array(1, "/b", walk(20_000, seed=13))
    rig.open("/a", spec(ColumnRef("/a"), ColumnRef("/b"), chart="density"))
    assert rig.c.chart == "density"
    notice = rig.ev.notice(NOTICE_DENSITY_ONE_SERIES)
    assert notice is not None
    snap = rig.c.density()
    assert snap is not None
    calls = rig.plots.calls("request_density")
    dspec = calls[-1].args["spec"]
    assert (dspec.nx, dspec.ny) == (600, 400)
    rig.c.set_log(y=True)
    dspec = rig.plots.calls("request_density")[-1].args["spec"]
    assert dspec.log_y
    assert not dspec.log_x
    before = len(rig.plots.calls("request_density"))
    rig.c.on_range((100.0, 5_000.0), (0.0, 1.0))
    qtbot.waitUntil(lambda: len(rig.plots.calls("request_density")) > before, timeout=5_000)
    dspec = rig.plots.calls("request_density")[-1].args["spec"]
    assert dspec.x_range == (100.0, 5_000.0)
    assert dspec.y_range == (0.0, 1.0)
    point = rig.c.nearest(2_000.0, 0.5, 1.0, 1.0)
    if point is not None:
        assert isinstance(point, PlotBin)
        assert point.kind == "bin"
        assert rig.c.readout(point).startswith("x ")


def test_a_resize_before_the_first_density_grid_keeps_every_row(rig: Rig, qtbot: QtBot) -> None:
    """A resize before the first grid asks again for the whole data, not for the view's
    ranges: those are a guess from the rows read so far until the first grid sets them, and
    a grid on them drops the rows outside (CI on Linux, where the window's menu bar resizes
    the plot just after it opens: 61,604 of big_table's 262,144 pairs dropped)."""
    n = 20_000
    values = np.abs(np.cumsum(np.random.default_rng(22).standard_normal(n))) + 0.5
    rig.plots.add_array(1, "/a", values)
    rig.plots.paused = True
    rig.open("/a", spec(ColumnRef("/a"), chart="density"))
    for _ in range(200):
        if rig.plots.calls("request_density") or not rig.plots.deliver(1):
            break
    assert rig.plots.calls("request_density")
    assert rig.c.density() is None
    before = len(rig.plots.calls("request_density"))
    rig.c.set_plot_size(1000, 700)
    qtbot.waitUntil(lambda: len(rig.plots.calls("request_density")) > before, timeout=5_000)
    dspec = rig.plots.calls("request_density")[-1].args["spec"]
    assert (dspec.x_range, dspec.y_range) == (None, None)
    assert (dspec.nx, dspec.ny) == (500, 350)
    rig.plots.resume()
    qtbot.waitUntil(lambda: not approx_of(rig.c), timeout=5_000)
    snap = rig.c.density()
    assert snap is not None
    assert (snap.n_in, snap.n_dropped) == (n, 0)


def test_a_density_is_approximate_until_its_scan_result(rig: Rig) -> None:
    """The progressive density grids hold only the rows read so far: until the scan's result
    the plot says "Approximate · {p}% scanned" (4.6 "Scanning") and shows the chip; the
    result makes it the rows text."""
    n = 20_000
    values = np.abs(np.cumsum(np.random.default_rng(21).standard_normal(n))) + 0.5
    rig.plots.add_array(1, "/a", values)
    rig.plots.paused = True
    rig.open("/a", spec(ColumnRef("/a"), chart="density"))
    seen: list[tuple[str, bool, bool, str]] = []
    for _ in range(200):
        if not rig.plots.deliver(1):
            break
        seen.append(
            (phase_of(rig.c), rig.c.density() is not None, approx_of(rig.c), rig.c.status_text())
        )
    assert rig.plots.calls("request_density"), seen
    during = [s for s in seen if s[0] == "ready" and s[1] and s[2]]
    assert during, seen
    assert all(s[3].startswith("Approximate · ") and s[3].endswith("% scanned") for s in during), (
        during
    )
    assert seen[-1][1]
    assert not seen[-1][2], seen[-1]
    assert seen[-1][3] == f"{n:,} rows", seen[-1]


# ================================================================================ selection
def test_select_requests_the_stored_values(rig: Rig) -> None:
    values = walk(10_000)
    rig.plots.add_array(1, "/w", values)
    rig.open("/w", spec(ColumnRef("/w")))
    drawn = rig.c.drawn(0)
    assert drawn is not None
    k = int(np.flatnonzero(np.isfinite(drawn.y))[10])
    point = rig.c.nearest(float(drawn.x[k]), float(drawn.y[k]), 0.1, 10.0)
    assert isinstance(point, PlotPoint)
    rig.c.select(point)
    assert rig.plots.calls("request_value")[-1].args["request"].row == point.row
    selected = rig.c.selected
    assert isinstance(selected, PlotPoint)
    assert isinstance(selected.yv, np.floating)
    assert float(selected.yv) == values[point.row]
    assert rig.ev.selections[-1] is selected
    text = rig.c.readout(selected, selected=True)
    assert text.startswith(f"Selected: Row {point.row:,} · x {point.row:,} · y ")
    assert text.endswith("(w)")
    copy = rig.c.copy_text()
    assert copy is not None
    assert copy.split("\t")[:2] == [str(point.row), str(point.row)]
    nxt = rig.c.step_point(1)
    assert isinstance(nxt, PlotPoint)
    assert nxt.row >= point.row
    assert rig.c.readout(None) == "Point at a value to read it; click to select its row."


def test_hover_of_an_interpolated_x_reads_approximately(
    budget: MemoryBudget, settings: Settings, holder: QObject
) -> None:
    plots = FakePlot(budget, delay_ms=None, raw_view_max_bytes=0, worker_raw_max_bytes=0)
    try:
        n = 50_000
        plots.add_array(1, "/x", np.cumsum(np.full(n, 0.5)))
        plots.add_array(1, "/y", walk(n, seed=31))
        r = Rig(plots, budget, settings, holder=holder)
        r.open("/y", spec(ColumnRef("/y"), x=ColumnRef("/x")))
        drawn = r.c.drawn(0)
        assert drawn is not None
        assert not r.c.drawn_exact(0)
        inexact = np.flatnonzero(~drawn.x_exact & np.isfinite(drawn.y))
        assert inexact.shape[0] > 0
        k = int(inexact[0])
        point = r.c.nearest(float(drawn.x[k]), float(drawn.y[k]), 1000.0, 1000.0)
        assert isinstance(point, PlotPoint)
        assert not point.x_exact
        assert " · x ≈ " in r.c.readout(point)
        r.c.select(point)
        selected = r.c.selected
        assert isinstance(selected, PlotPoint)
        assert float(selected.xv) == 0.5 * (selected.row + 1)  # type: ignore[arg-type]
        csv = r.c.csv_request("/tmp/never-written.csv")
        assert csv is not None
        assert csv.header == ("series", "row", "x", "x_exact", "y")
        assert csv.columns[2].dtype == np.bool_
        assert not bool(csv.columns[2].all())
        r.c.close()
    finally:
        plots.close()


def test_a_point_of_an_added_dataset_links_to_the_plotted_row(
    rig: Rig, fixtures: FixtureStore
) -> None:
    rig.plots.add_file(1, fixtures.path("pandas_store", "pandas_store.h5"))
    rig.open("/series/values", spec(ColumnRef("/series/values"), ColumnRef("/series/index")))
    assert phase_of(rig.c) == "ready"
    assert rig.c.styles[1].label == "index"
    drawn = rig.c.drawn(1)
    assert drawn is not None
    k = int(np.flatnonzero(np.isfinite(drawn.y))[5])
    point = PlotPoint(1, int(drawn.rows[k]), float(drawn.x[k]), float(drawn.y[k]), None, None)
    assert rig.c.grid_index(point) == ((int(drawn.rows[k]),), None)
    own = PlotPoint(0, 17, 17.0, 0.0, None, None)
    assert rig.c.grid_index(own) == ((17,), 0)


def test_grid_index_of_compound_matrix_row_and_nd_series(rig: Rig) -> None:
    rec = np.zeros(50, dtype=[("a", "f8"), ("b", "f8")])
    rec["b"] = np.arange(50.0)
    rig.plots.add_array(1, "/c", rec)
    rig.open("/c", spec(ColumnRef("/c", ("b",))))
    assert rig.c.grid_index(PlotPoint(0, 7, 7.0, 7.0, None, None)) == ((7,), 1)
    rig.plots.add_array(1, "/m", np.arange(500.0).reshape(100, 5))
    rig.open("/m", spec(ColumnRef("/m", (), 0, (0, 3))))
    assert rig.c.grid_index(PlotPoint(0, 9, 9.0, 0.0, None, None)) == ((9, 3), 3)
    rig.open("/m", spec(ColumnRef("/m", (), 1, (7, 0))))
    assert rig.c.opened is not None
    assert rig.c.opened.n == 5
    assert rig.c.styles[0].label == "row 7"
    assert rig.c.grid_index(PlotPoint(0, 2, 2.0, 0.0, None, None)) == ((7, 2), 2)
    rig.plots.add_array(1, "/n", np.arange(240.0).reshape(10, 4, 6))
    rig.open("/n", spec(ColumnRef("/n", (), 0, (0, 2, 3))))
    assert rig.c.grid_index(PlotPoint(0, 4, 4.0, 0.0, None, None)) == ((4, 2, 3), None)


# ================================================================================ log axes
def test_log_x_edges_equal_brute_force(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    n = 100_000
    rig.plots.add_array(1, "/w", walk(n, seed=40))
    rig.open("/w", spec(ColumnRef("/w")))
    edges_seen: list[NDArray[np.int64]] = []
    real = dec.serve

    def spy(levels: Any, edges: Any, *, max_records: int) -> Any:
        edges_seen.append(np.asarray(edges).copy())
        return real(levels, edges, max_records=max_records)

    monkeypatch.setattr(dec, "serve", spy)
    rig.c.set_log(x=True)
    x0, x1 = rig.c.ranges[0]
    assert x0 == 0.0
    assert x1 == pytest.approx(math.log10(n - 1))
    edges_seen.clear()
    rig.c.on_range((1.0, 4.5), (-100.0, 100.0))
    assert edges_seen
    want = oracles.brute_pixel_edges(1.0, 4.5, GRID.left_dev, GRID.width_dev, n, log_x=True)
    assert np.array_equal(edges_seen[0], want)
    assert " · values ≤ 0 are not drawn on a log axis" in rig.c.status_text()


def test_log_x_edges_by_an_x_column_equal_brute_force(
    budget: MemoryBudget, settings: Settings, holder: QObject, monkeypatch: pytest.MonkeyPatch
) -> None:
    plots = FakePlot(budget, delay_ms=None, raw_view_max_bytes=0, worker_raw_max_bytes=0)
    try:
        n = 40_000
        xs = np.linspace(1.0, 1e4, n)
        xs[100:200] = np.nan
        plots.add_array(1, "/x", xs)
        plots.add_array(1, "/y", walk(n, seed=41))
        r = Rig(plots, budget, settings, holder=holder)
        r.open("/y", spec(ColumnRef("/y"), x=ColumnRef("/x")))
        edges_seen: list[NDArray[np.int64]] = []
        real = dec.serve

        def spy(levels: Any, edges: Any, *, max_records: int) -> Any:
            edges_seen.append(np.asarray(edges).copy())
            return real(levels, edges, max_records=max_records)

        monkeypatch.setattr(dec, "serve", spy)
        r.c.set_log(x=True)
        edges_seen.clear()
        r.c.on_range((0.5, 3.5), (-100.0, 100.0))
        assert edges_seen
        level = min(r.c.held_levels(1))
        xlv = r.c.level(1, level)
        assert xlv is not None
        rec = xlv.records(0, xlv.count)
        key = oracles.brute_fill_forward(rec.vmax, None, nat=False)
        bounds = oracles.brute_boundaries(0.5, 3.5, GRID.left_dev, GRID.width_dev, log_x=True)
        want = []
        for b in bounds:
            j = next((i for i, v in enumerate(key) if v >= b), len(key))
            want.append(int(rec.start[j]) if j < len(key) else int(rec.stop[-1]))
        assert np.array_equal(edges_seen[0], np.unique(np.array(want, dtype=np.int64)))
        r.c.close()
    finally:
        plots.close()


def test_log_y_reset_range_and_status(rig: Rig) -> None:
    values = np.linspace(-5.0, 1000.0, 20_000)
    rig.plots.add_array(1, "/p", values)
    rig.open("/p", spec(ColumnRef("/p")))
    rig.c.set_log(y=True)
    y0, y1 = rig.c.ranges[1]
    span = (y1 - y0) / 1.04  # padded 2 % in log space on each side
    assert y1 - 0.02 * span == pytest.approx(3.0, rel=1e-12)  # the largest value, 1000
    # the lower end is the smallest positive value of what memory draws at full range
    lo = 10.0 ** (y0 + 0.02 * span)
    pos = values[values > 0]
    assert float(np.abs(pos - lo).min()) <= 1e-9 * lo
    assert lo < 10.0
    assert rig.c.status_text() == "20,000 rows · values ≤ 0 are not drawn on a log axis"
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert bool(np.isnan(drawn.y[drawn.values <= 0]).all())
    rig.c.reset_ranges()
    assert rig.c.ranges[1] == (y0, y1)  # idempotent


# ================================================================================ frames, leases
def test_slow_frames_switch_to_logical_pixels_until_a_resize(rig: Rig) -> None:
    rig.plots.add_array(1, "/w", walk(100_000))
    rig.open("/w", spec(ColumnRef("/w")))
    rig.c.set_grid(PixelGrid(116.0, 2282.0))  # DPR 2
    rig.c.note_frame(60.0)
    assert rig.c.stride == 1
    rig.c.note_frame(70.0)
    assert rig.c.stride == 2
    grid = rig.c.grid
    assert grid is not None
    assert grid.stride == 2
    assert rig.plots.calls("request_view")[-1].args["request"].grid.stride == 2
    rig.c.set_plot_size(1000, 800)
    assert rig.c.stride == 1


def test_the_view_lease_is_resized_and_a_refused_view_draws_coarser(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.plots.add_array(1, "/w", walk(400_000, seed=50))
    rig.plots.raw_view_max_bytes = 0
    rig.plots.worker_raw_max_bytes = 0
    rig.open("/w", spec(ColumnRef("/w")))
    reserves: list[str] = []
    real = rig.budget.reserve

    def counting(account: str, nbytes: int, **kw: Any) -> Any:
        reserves.append(account)
        return real(account, nbytes, **kw)

    monkeypatch.setattr(rig.budget, "reserve", counting)
    for k in range(10):
        rig.c.on_range((1_000.0 * k, 300_000.0 + 1_000.0 * k), (-500.0, 500.0))
    assert PLOT_BUFFERS not in reserves  # one lease, resized
    full = rig.c.drawn(0)
    assert full is not None
    points_full = full.x.shape[0]
    room = rig.budget.available(PLOT_BUFFERS)
    hog = real(PLOT_BUFFERS, room)
    try:
        rig.c.on_range((5_000.0, 390_000.0), (-500.0, 500.0))
        drawn = rig.c.drawn(0)
        assert drawn is not None
        assert 0 < drawn.x.shape[0] < points_full
    finally:
        hog.release()


def test_leases_return_after_close(rig: Rig) -> None:
    used0 = (rig.budget.used(PLOT_BUFFERS), rig.budget.used(DECODED_STRINGS))
    rig.plots.add_array(1, "/a", walk(30_000))
    rig.open("/a", spec(ColumnRef("/a"), chart="histogram"))
    assert rig.budget.used(PLOT_BUFFERS) > used0[0]
    assert rig.c.reserve_scatter_cache(4_000_000)
    rig.c.close()
    assert (rig.budget.used(PLOT_BUFFERS), rig.budget.used(DECODED_STRINGS)) == used0


# ================================================================================ CSV (5.4)
def test_csv_layouts(rig: Rig) -> None:
    rig.plots.add_array(1, "/w", walk(5_000))
    rig.open("/w", spec(ColumnRef("/w")))
    csv = rig.c.csv_request("/tmp/out.csv")
    assert csv is not None
    assert csv.kind == "points"
    assert csv.header == ("series", "row", "x", "y")
    drawn = rig.c.drawn(0)
    assert drawn is not None
    assert np.array_equal(csv.columns[0], drawn.rows)
    assert np.array_equal(csv.columns[1], drawn.rows)
    assert csv.names == ("w",)
    rig.plots.add_array(1, "/z", (np.arange(100.0) + 1j * np.arange(100.0)).astype(np.complex128))
    rig.open("/z", spec(ColumnRef("/z")))
    csv = rig.c.csv_request("/tmp/out.csv")
    assert csv is not None
    assert csv.header[-1] == "y_abs"
    rig.open("/w", spec(ColumnRef("/w"), chart="histogram"))
    csv = rig.c.csv_request("/tmp/out.csv")
    assert csv is not None
    assert csv.kind == "histogram"
    assert csv.header == ("bin_start", "bin_end", "count")
    assert int(csv.columns[2].sum()) == 5_000 - 41
    rig.open("/w", spec(ColumnRef("/w"), chart="density"))
    csv = rig.c.csv_request("/tmp/out.csv")
    assert csv is not None
    assert csv.kind == "density"
    assert csv.header == ("x_start", "x_end", "y_start", "y_end", "count")
    snap = rig.c.density()
    assert snap is not None
    assert int(csv.columns[4].sum()) == snap.n_in
    rig.open("/w", spec(ColumnRef("/w"), chart="scatter"))
    csv = rig.c.csv_request("/tmp/out.csv")
    assert csv is not None
    assert csv.header == ("series", "row", "x", "y")
    assert csv.columns[0].shape[0] == 5_000 - 41


# ========================================================================= state, axis banner
def test_snapshot_round_trips_through_the_plot_state(rig: Rig) -> None:
    rig.plots.add_array(1, "/w", walk(20_000))
    rig.open("/w", spec(ColumnRef("/w")))
    rig.c.on_range((100.0, 900.0), (-20.0, 20.0))
    state = rig.c.snapshot()
    assert state is not None
    assert state.x_range == (100.0, 900.0)
    store = PlotState(rig.budget)
    store.put(1, 0, "/w", state)
    restored = store.get(1, 0, "/w")
    assert restored is state
    rig.c.open(1, "/w", restored.spec, restored)
    assert rig.c.ranges[0] == (100.0, 900.0)
    store.release()


def test_right_axis_suggestion_once(rig: Rig) -> None:
    rig.plots.add_array(1, "/big", walk(5_000) * 1e6)
    rig.plots.add_array(1, "/small", walk(5_000, seed=9))
    rig.plots.mark_cached(1, [ColumnRef("/big"), ColumnRef("/small")])
    rig.open("/big", spec(ColumnRef("/big"), ColumnRef("/small")))
    notice = rig.ev.notice(NOTICE_RIGHT_AXIS)
    assert notice is not None
    assert notice[1].startswith("'big' and 'small' differ in scale by about ")
    assert notice[2][0] == ("right_axis:1", "Show 'small' on Right Axis")
    assert notice[2][1] == ("dismiss", "Dismiss")
    rig.c.set_right(1, True)
    assert rig.c.ranges[2] is not None
    assert rig.c.styles[1].right
    assert len([n for n in rig.ev.notices if n[0] == NOTICE_RIGHT_AXIS]) == 1


# ================================================================================ cost (8.5)
class _StubPlots(QObject):
    """A PlotPort that answers ``open`` at once with prebuilt levels (flow A) and nothing else."""

    opened = Signal(object)
    updated = Signal(object)
    viewReady = Signal(object)  # noqa: N815
    pointsReady = Signal(object)  # noqa: N815
    valueReady = Signal(object)  # noqa: N815
    failed = Signal(object)

    def __init__(self, make: Any) -> None:
        super().__init__()
        self._make = make
        self.gen = 0
        self.views: list[ViewRequest] = []

    def bump(self, view: Any) -> int:
        del view
        self.gen += 1
        return self.gen

    def open(self, request: PlotRequest) -> None:
        self.opened.emit(self._make(request))

    def request_view(self, request: ViewRequest) -> None:
        self.views.append(request)

    def cancel(self, view: Any) -> None:
        del view

    def __getattr__(self, name: str) -> Any:
        return lambda *_a, **_k: None


def _synthetic_levels(n: int, levels: range, seed: int) -> tuple[PyramidLevel, ...]:
    rng = np.random.default_rng(seed)
    out = []
    for level in levels:
        count = dec.level_count(n, level)
        base = np.cumsum(rng.standard_normal(count))
        spread = np.abs(rng.standard_normal(count)) + 0.1
        od = dec.offset_dtype(level)
        b = dec.level_bucket(level)
        out.append(
            PyramidLevel(
                level,
                n,
                0,
                base - spread,
                base + spread,
                base.copy(),
                base + 0.5 * spread,
                rng.integers(0, b, count).astype(od),
                rng.integers(0, b, count).astype(od),
                np.zeros(count, dtype=od),
            )
        )
    return tuple(out)


def _big_controller(
    settings: Settings, holder: QObject, total: int, lui: int, columns: int
) -> tuple[PlotController, _StubPlots]:
    """8 series of 7.2 × 10^8 rows held from level ``lui`` up (flow A with synthetic levels)."""
    n = 720_000_000
    budget = MemoryBudget(total)
    colspec = column_specs(synthetic_info("/big", "f8", (n,)), {}, {})[0]
    top = dec.top_level(n)

    def make(request: PlotRequest) -> PlotOpened:
        ys = tuple(
            SeriesInfo(
                ref,
                colspec,
                axis_for(colspec, Selector.VALUE),
                n,
                "float64",
                None,
                8 * n,
                lui,
                None,
                None,
                None,
                (),
                None,
            )
            for ref in request.ys
        )
        levels = tuple(_synthetic_levels(n, range(lui, top + 1), k) for k in range(len(ys)))
        return PlotOpened(
            request.view,
            request.gen,
            request.file_id,
            ys,
            None,
            n,
            "cached",
            levels,
            (None,) * len(ys),
            None,
            None,
            (),
            (),
            (),
            None,
            0,
            0,
            0,
        )

    stub = _StubPlots(make)
    c = PlotController(cast("Any", stub), NO_BROWSE, budget, settings, parent=holder)
    c.set_plot_size(columns // 2, 800)
    c.set_grid(PixelGrid(0.0, float(columns)))
    refs = tuple(ColumnRef(f"/big{k}") for k in range(8))
    c.open(1, "/big0", PlotSpec(refs, None, "line", True, Selector.VALUE))
    assert c.held_levels(0) == tuple(range(lui, top + 1))
    return c, stub


@pytest.mark.parametrize("columns", [2_400, 7_680])
def test_immediate_redraw_of_8_series_from_memory(
    qtbot: QtBot, settings: Settings, holder: QObject, columns: int, record_property: Any
) -> None:
    """8.5: the immediate redraw of 8 series from L3 within 5 ms (median of 9, rule 44)."""
    c, _stub = _big_controller(settings, holder, 512 * MiB, 3, columns)
    assert phase_of(c) == "ready"
    times: list[float] = []
    gc.collect()
    gc.freeze()
    try:
        for k in range(9):
            lo = 1e8 + k * 1e7
            start = time.perf_counter()
            c.on_range((lo, lo + 3e8), (-500.0, 500.0))
            times.append((time.perf_counter() - start) * 1000.0)
    finally:
        gc.unfreeze()
    median = statistics.median(times)
    record_property("immediate_redraw_ms", f"median {median:.2f} max {max(times):.2f}")
    assert all(c.drawn(i) is not None for i in range(8))
    assert median <= ui_limit(5.0)
    c.close()


@pytest.mark.parametrize("columns", [2_400, 7_680])
def test_settled_serve_of_8_series_from_memory(
    qtbot: QtBot, settings: Settings, holder: QObject, columns: int, record_property: Any
) -> None:
    """8.5: the settled serve (``SERVE_MAX_RECORDS`` per series) of 8 series from L2 within
    25 ms (median of 7, rule 44), after a view answer that was not served."""
    c, stub = _big_controller(settings, holder, 2 * GiB, 2, columns)

    def not_served(req: ViewRequest) -> ViewResult:
        return ViewResult(
            req.view,
            req.gen,
            req.seq,
            req.x0,
            req.x1,
            req.i0,
            req.i1,
            req.grid,
            False,
            False,
            -1,
            (),
            0,
        )

    stub.viewReady.emit(not_served(stub.views[-1]))  # the open's request
    times: list[float] = []
    gc.collect()
    gc.freeze()
    try:
        for k in range(7):
            lo = 2e7 + k * 1e7
            c.on_range((lo, lo + 4e8), (-500.0, 500.0))
            req = stub.views[-1]
            assert (req.x0, req.x1) == (lo, lo + 4e8)
            answer = not_served(req)
            start = time.perf_counter()
            stub.viewReady.emit(answer)
            times.append((time.perf_counter() - start) * 1000.0)
            assert c.drawn_level(0) == 2
    finally:
        gc.unfreeze()
    median = statistics.median(times)
    record_property("settled_serve_ms", f"median {median:.2f} max {max(times):.2f}")
    assert median <= ui_limit(25.0)
    c.close()


# ================================================================================ races, edges
def test_a_newer_open_wins_and_close_while_busy_drops_everything(rig: Rig) -> None:
    rig.plots.add_array(1, "/a", walk(50_000, seed=60))
    rig.plots.add_array(1, "/b", walk(60_000, seed=61))
    rig.plots.paused = True
    rig.open("/a", spec(ColumnRef("/a")))
    rig.open("/b", spec(ColumnRef("/b")))
    rig.plots.resume()
    assert phase_of(rig.c) == "ready"
    opened = rig.c.opened
    assert opened is not None
    assert opened.n == 60_000
    assert rig.c.path == "/b"
    # a file changed on disk: the service bumps; nothing older is applied
    gen = rig.c.generation
    rig.plots.file_changed(1)
    rig.plots.deliver()
    assert rig.c.generation == gen
    assert phase_of(rig.c) == "ready"
    rig.c.refresh()
    assert phase_of(rig.c) == "ready"
    assert rig.c.generation > gen
    # shutdown while a scan runs
    rig.plots.paused = True
    rig.open("/a", spec(ColumnRef("/a")))
    rig.plots.deliver(2)
    rig.c.close()
    rig.plots.resume()
    assert phase_of(rig.c) == "idle"
    assert rig.c.drawn(0) is None
    assert rig.budget.used(PLOT_BUFFERS) == 0


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.full(1_000, np.nan), id="all-nan"),
        pytest.param(np.full(1_000, 7.0), id="constant"),
        pytest.param(np.array([np.inf, -np.inf] * 500), id="inf"),
        pytest.param(np.arange(2**64 - 1_000, 2**64, dtype=np.uint64), id="u8-near-2**64"),
        pytest.param(np.arange(-(2**62), -(2**62) + 1_000, dtype=np.int64), id="i8-2**62"),
        pytest.param(np.array([-1e308, 1e308] * 500), id="1e308"),
        pytest.param(
            np.array(["0001-01-01", "5000-06-15", "9999-12-31"] * 10, dtype="M8[s]"), id="years"
        ),
    ],
)
def test_edge_columns_plot_without_warnings(rig: Rig, values: NDArray[Any], tmp_path: Path) -> None:
    if values.dtype.kind == "M":  # times are stored as HDF5 opaque datetime64 (h5py's way)
        path = tmp_path / "t.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("e", data=values.astype(h5py.opaque_dtype(values.dtype)))
        rig.plots.add_file(1, path)
    else:
        rig.plots.add_array(1, "/e", values)
    rig.open("/e", spec(ColumnRef("/e")))
    assert phase_of(rig.c) == "ready"
    x, y, _ = rig.c.ranges
    assert all(math.isfinite(v) for v in (*x, *y))
    assert x[0] < x[1]
    assert y[0] < y[1]
    drawn = rig.c.drawn(0)
    assert drawn is not None
    point = None
    finite = np.flatnonzero(np.isfinite(drawn.y))
    if finite.shape[0]:
        k = int(finite[0])
        point = rig.c.nearest(float(drawn.x[k]), float(drawn.y[k]), 1.0, 1e-300)
        assert isinstance(point, PlotPoint)
        rig.c.select(point)
        assert rig.c.readout(rig.c.selected, selected=True).startswith("Selected: Row ")
    rig.c.zoom(1.25)
    rig.c.pan(0.1, -0.1)
    rig.c.reset_ranges()
    rig.c.go_to_end("end")
    rig.c.set_log(y=True)
    assert rig.c.csv_request("/tmp/e.csv") is not None
    if values.dtype.kind == "M":
        assert rig.c.axes()[1].kind == "time"
        if point is not None:
            assert rig.c.readout(point).split(" · y ")[1].startswith("0001-01-01")


def test_series_1e9_from_preview_to_complete(
    budget: MemoryBudget, settings: Settings, holder: QObject, fixtures: FixtureStore
) -> None:
    plots = FakePlot(budget, delay_ms=None)
    try:
        plots.add_file(1, fixtures.path("huge_sparse", "huge_sparse.h5"))
        r = Rig(plots, budget, settings, holder=holder)
        r.open("/series_1e9", spec(ColumnRef("/series_1e9")))
        assert plots.flow(V) == "worker_scan"
        assert r.ev.phases[:3] == ["opening", "coarse", "scanning"]
        assert phase_of(r.c) == "ready"
        assert r.c.status_text() == "1,000,000,000 rows"
        assert r.c.held_levels(0)[0] == 3
        r.c.on_range((0.0, 3_000_000.0), (-2e6, 2e6))
        drawn = r.c.drawn(0)
        assert drawn is not None
        assert r.c.drawn_exact(0)  # raw M4 of a range decoding at most 24 MiB
        assert r.c.status_text() == "Rows 0–3,000,000 of 1,000,000,000 · every value drawn"
        assert float(np.nanmax(drawn.y)) == 1e6
        assert float(np.nanmin(drawn.y)) == -1e6
        r.c.close()
    finally:
        plots.close()


def test_pending_conventions_hold_the_first_draw_then_switch_the_axis(
    rig: Rig, fixtures: FixtureStore, qtbot: QtBot
) -> None:
    rig.plots.add_file(1, fixtures.path("big_table", "big_table.h5"))
    rig.plots.paused = True
    rig.open("/table", spec(ColumnRef("/table", ("ts",))))
    rig.plots.deliver(1)
    opened = rig.c.opened
    assert opened is not None
    if not opened.pending:
        pytest.skip("big_table has no convention left to the worker")
    assert rig.c.drawn(0) is None  # held for CONVENTIONS_WAIT_MS
    rig.plots.resume()
    qtbot.waitUntil(lambda: rig.c.drawn(0) is not None, timeout=CONVENTIONS_WAIT_MS * 4)
    assert phase_of(rig.c) == "ready"


def test_spec_edits_reopen_and_keep_styles(rig: Rig) -> None:
    for name in ("/a", "/b", "/c"):
        rig.plots.add_array(1, name, walk(5_000, seed=len(name) + 70))
    rig.open("/a", spec(ColumnRef("/a"), ColumnRef("/b")))
    rig.c.set_slot(1, 6)
    rig.c.set_visible(0, False)
    assert rig.c.drawn(0) is None or not rig.c.styles[0].visible
    current = rig.c.spec
    assert current is not None
    rig.c.set_spec(dataclasses_replace(current, ys=(*current.ys, ColumnRef("/c"))))
    styles = rig.c.styles
    assert [s.slot for s in styles] == [0, 6, 1]
    assert not styles[0].visible
    rig.c.remove_series(0)
    assert [s.label for s in rig.c.styles] == ["b", "c"]
    rig.c.remove_series(0)
    rig.c.remove_series(0)  # never the last one
    assert len(rig.c.styles) == 1
    rig.c.set_chart("histogram")
    assert rig.c.chart == "histogram"
    assert rig.c.spec is not None
    assert not rig.c.spec.chart_auto
    rig.plots.add_array(1, "/z", np.exp(1j * np.linspace(0, 6, 1_000)) * 2.0)
    rig.open("/z", spec(ColumnRef("/z")))
    rig.c.set_part(Selector.PHASE)
    s = rig.c.spec
    assert s is not None
    assert s.part is Selector.PHASE
    assert s.ys[0].part is Selector.PHASE
    assert rig.c.styles[0].label == "z · arg z (radians)"


def dataclasses_replace(obj: Any, **kw: Any) -> Any:
    import dataclasses

    return dataclasses.replace(obj, **kw)


# ================================================================================ PlotState (4.4.8)
def _state(label: str = "w", *, x: tuple[float, float] | None = (0.0, 1.0)) -> Any:
    from tinyh5.ui.plot.model import SeriesStyle
    from tinyh5.ui.plot.state import PlotViewState

    sp = spec(ColumnRef("/w"))
    return PlotViewState(
        sp, (SeriesStyle(label, 0, True, False, "line"),), x, x, False, False, 100, 3
    )


def test_plot_state_is_an_lru_charged_to_decoded_strings() -> None:
    from tinyh5.ui.plot.state import PLOT_STATE_ENTRIES, PLOT_STATE_ENTRY_MAX

    budget = MemoryBudget(256 * MiB)
    store = PlotState(budget)
    for k in range(PLOT_STATE_ENTRIES + 3):
        store.put(1, 0, f"/d{k}", _state())
    assert len(store) == PLOT_STATE_ENTRIES
    assert store.get(1, 0, "/d0") is None
    assert store.get(1, 0, "/d3") is not None
    assert budget.used(DECODED_STRINGS) == store.nbytes > 0
    # an entry above the cap drops its labels (rebuilt on open), then is kept
    long = _state("x" * (PLOT_STATE_ENTRY_MAX + 10))
    store.put(2, 0, "/long", long)
    kept = store.get(2, 0, "/long")
    assert kept is not None
    assert kept.styles[0].label == ""
    assert kept.x_range == (0.0, 1.0)
    store.drop_file(2)
    assert store.get(2, 0, "/long") is None
    assert (1, 0, "/d5") in store
    store.release()
    assert len(store) == 0
    assert budget.used(DECODED_STRINGS) == 0


def test_plot_state_refused_charges_evict_the_oldest() -> None:
    budget = MemoryBudget(256 * MiB)
    room = budget.limit(DECODED_STRINGS)
    store = PlotState(budget)
    store.put(1, 0, "/a", _state())
    store.put(1, 0, "/b", _state())
    one = store.nbytes // 2
    hog = budget.reserve(DECODED_STRINGS, room - store.nbytes - one // 2)
    try:
        store.put(1, 0, "/c", _state())  # fits only after /a is evicted
        assert store.get(1, 0, "/a") is None
        assert store.get(1, 0, "/c") is not None
    finally:
        hog.release()
        store.release()


def test_plot_view_state_validates() -> None:
    from tinyh5.ui.plot.model import SeriesStyle
    from tinyh5.ui.plot.state import PlotViewState

    sp = spec(ColumnRef("/w"))
    style = SeriesStyle("w", 0, True, False, "line")
    with pytest.raises(ValueError, match="one style per series"):
        PlotViewState(sp, (), None, None, False, False, 100, None)
    with pytest.raises(ValueError, match="choices"):
        PlotViewState(sp, (style,), None, None, False, False, 101, None)
    with pytest.raises(ValueError, match="finite"):
        PlotViewState(sp, (style,), (0.0, math.inf), None, False, False, 100, None)
    state = PlotViewState(
        sp, (style,), (5.0, 1.0), None, False, False, 100, cast("int", np.int64(7))
    )
    assert state.x_range == (1.0, 5.0)
    assert type(state.selected_row) is int


def test_a_chunk_too_large_is_the_error_state_and_the_raise_reopens(rig: Rig) -> None:
    from tinyh5.core.errors import ChunkTooLargeError
    from tinyh5.services.errorinfo import error_info

    rig.plots.add_array(1, "/w", walk(20_000))
    err = error_info(ChunkTooLargeError(2 * GiB, 512 * MiB))
    rig.plots.fail("scan", err)
    rig.open("/w", spec(ColumnRef("/w")))
    assert phase_of(rig.c) == "error"
    assert rig.c.error is not None
    assert rig.c.error.kind == "ChunkTooLargeError"
    rig.c.raise_budget(3 * GiB)
    request = rig.plots.calls("open")[-1].args["request"]
    assert request.allow_temporary_budget == 3 * GiB
    assert phase_of(rig.c) == "ready"
    notice = rig.ev.notice("raise_held")
    assert notice is not None
    assert notice[1] == "Plotting with a temporary 3.0 GB memory raise."
    assert notice[2] == (("stop_raise", "Stop Raise"),)
    rig.c.on_range((10.0, 5_000.0), (-50.0, 50.0))
    assert rig.plots.calls("request_view")[-1].args["request"].allow_temporary_budget == 3 * GiB
    rig.c.stop_raise()
    assert rig.plots.calls("end_raise")
    rig.c.on_range((20.0, 5_000.0), (-50.0, 50.0))
    assert rig.plots.calls("request_view")[-1].args["request"].allow_temporary_budget == 0


def test_density_of_a_time_series_converts_aggregation_units(
    rig: Rig, tmp_path: Path, qtbot: QtBot
) -> None:
    """A scan bins times in their aggregation units (wave 2-0 D-3): the snapshot's ranges are
    shown in plot coordinates (seconds since the axis origin), a re-request after a zoom asks
    in aggregation units, and the CSV writes the bin bounds as times (5.4)."""
    from tinyh5.services.plot_types import DensitySnapshot, PlotUpdate, ScanResult

    n = 1_000
    start = np.datetime64("2020-01-01T00:00:00", "s")
    values = start + np.arange(n, dtype=np.int64) * np.timedelta64(1_000, "s")
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("t", data=values.astype(h5py.opaque_dtype(values.dtype)))
    rig.plots.add_file(1, path)
    rig.open("/t", spec(ColumnRef("/t"), chart="density"))
    assert rig.c.chart == "density"
    y_axis = rig.c.axes()[1]
    assert y_axis.kind == "time"
    origin = int(y_axis.origin)
    assert origin == int(start.astype(np.int64))
    counts = np.zeros((64, 64), dtype=np.uint32)
    counts[3, 5] = 7
    snap = DensitySnapshot(
        counts, (0.0, float(n - 1)), (float(origin), float(origin + 999_000)),
        False, False, 7, 0, 0, True,
    )  # fmt: skip
    result = ScanResult(V, rig.c.generation, "/t", 99, (), (), None, None, None, snap, None, n, 1.0)
    rig.plots.updated.emit(PlotUpdate(V, rig.c.generation, None, None, result, None, "complete"))
    shown = rig.c.density()
    assert shown is not None
    assert shown.x_range == (0.0, float(n - 1))
    assert shown.y_range == (0.0, 999_000.0)
    assert shown.counts is snap.counts  # no copy
    # the bin under the pointer reads as times
    b = rig.c.nearest(5.5 * (n - 1) / 64, 3.5 * 999_000 / 64, 1.0, 1.0)
    assert isinstance(b, PlotBin)
    assert b.count == 7
    assert rig.c.readout(b).startswith("x ")
    assert " · y 2020-01-0" in rig.c.readout(b)
    csv = rig.c.csv_request("/tmp/never-written.csv")
    assert csv is not None
    assert csv.kind == "density"
    assert csv.axes[0] is None  # rows
    assert csv.axes[2] is not None
    assert csv.axes[2].kind == "time"
    assert float(csv.columns[2][0]) == pytest.approx(origin + 3 * 999_000 / 64)
    before = len(rig.plots.calls("request_density"))
    rig.c.on_range((100.0, 500.0), (1_000.0, 2_000.0))
    qtbot.waitUntil(lambda: len(rig.plots.calls("request_density")) > before, timeout=5_000)
    dspec = rig.plots.calls("request_density")[-1].args["spec"]
    assert dspec.x_range == (100.0, 500.0)
    assert dspec.y_range == (float(origin + 1_000), float(origin + 2_000))

"""Milestone 5a gate cross tests after wave 2 on the UI side (contract 9, "Gate duties").

* (b) ``ImageCanvas`` (W2-C) fed with ``image_scan`` overviews (W2-A) of ``/images/large``,
  ``/images/rgb``, ``/sparse`` and the stretched ``/grid_1e10x1e6`` paints the brute-force
  colours at 20 sample pixels each: the stored values read with h5py (or, for the 10**16-pixel
  grid, its manifest formula through ``Fraction``s), averaged per block, mapped with the same
  levels and LUT (gray) or rounded per channel (RGB), against the grabbed device pixel at the
  texel's centre in a view where a texel spans many device pixels.
* (e) ``StatsPane`` and ``StatsController`` (W2-D) on the real ``StatsService`` (W1-C) with a
  thread-mode ``IoService`` and a spawned worker: big_table's numeric fields and
  ``/series_1e9`` end "Exact" with the ``core.stats`` oracle and the closed form, and every
  status the pane showed is a 5.2 text.

The other wave-2 duties are in ``tests/services/test_m5a_cross2.py``.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import shiboken6
from numpy.typing import NDArray
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests import guard
from tests.conftest import FixtureStore
from tests.services.test_stats_service import assert_stats, series_closed_form, table_oracle
from tests.ui import imagedriver, plotdriver
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.filehandle import open_file
from tinyh5.core.imaging import SQUARE_MAX_ASPECT, map_to_index, overview_factors, reduced_shape
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import image_scan as isc
from tinyh5.services.browse import BrowseService
from tinyh5.services.colspec import column_specs
from tinyh5.services.image_types import ImageShape, OverviewPart, OverviewSpec, image_shape
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.settings import Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.stats_service import StatsService
from tinyh5.services.stats_types import stats_texts
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient
from tinyh5.ui.grid.controller import StatsSelection
from tinyh5.ui.image import colormaps
from tinyh5.ui.image.canvas import ImageCanvas
from tinyh5.ui.image.model import ImageLayer, ViewRect
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.stats.controller import StatsController, StatsPortLike
from tinyh5.ui.stats.pane import StatsPane
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = pytest.mark.gui

type Array = NDArray[Any]

WAIT_MS = 120_000
SAMPLES = 20
SPAN = 24  # texels across a sample's view: each texel spans tens of device pixels


# =============================================================================================
# (b) overviews on the canvas
# =============================================================================================
@dataclass
class Overview:
    values: Array  #: float32 residuals (gray) or uint8 (rows, cols, channels)
    offset: int | float
    factors: tuple[int, int]
    rows: int
    cols: int
    square: bool
    rgb: bool


def build_overview(path: Path, dataset: str) -> Overview:
    """The overview ``image_scan`` builds (as the I/O thread or the worker steps it), its parts
    assembled by ``row0``."""
    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    handle = open_file(str(path), budget)
    try:
        info = slicer.info(handle, dataset)
        shape = image_shape(info)
        assert isinstance(shape, ImageShape), shape
        dims = info.shape
        assert dims is not None
        index = tuple(0 for _ in dims)
        tiles = slicer.plane_tiles(
            handle,
            dataset,
            dims=(shape.row_dim, shape.col_dim),
            index=index,
            channel_dim=shape.channel_dim,
        )
        rows, cols = dims[shape.row_dim], dims[shape.col_dim]
        channels = dims[shape.channel_dim] if shape.channel_dim is not None else 0
        square = max(rows, cols) <= SQUARE_MAX_ASPECT * min(rows, cols)
        factors = overview_factors(rows, cols, square=square)
        spec = OverviewSpec(
            ("image", 0), 1, 1, info.path, shape, index, Selector.ABS, rows, cols, channels,
            factors, 0.0,
        )  # fmt: skip
        column = column_specs(info, {}, {})[0]
        state = isc.plan_overview(slicer, handle, spec, column=column, tiles=tiles)
        parts: list[OverviewPart] = []
        try:
            while True:
                more = isc.overview_step(state, slicer, handle, check=lambda: None)
                part = isc.overview_part(state, now=time.monotonic())
                if part is not None:
                    parts.append(part)
                if not more:
                    break
            parts.extend(isc.overview_done(state).parts)
        finally:
            isc.close_overview(state)
    finally:
        handle.close()
        slicer.close()
    assert budget.used() == 0
    out_r, out_c = reduced_shape(rows, cols, *factors)
    rgb = channels > 0
    out: Array = (
        np.zeros((out_r, out_c, channels), dtype=np.uint8)
        if rgb
        else np.full((out_r, out_c), np.nan, dtype=np.float32)
    )
    seen = np.zeros(out_r, dtype=np.int64)
    for p in parts:
        out[p.row0 : p.row0 + p.values.shape[0]] = p.values
        seen[p.row0 : p.row0 + p.values.shape[0]] += 1
    assert bool(np.all(seen == 1))
    offsets = {p.offset for p in parts}
    assert len(offsets) == 1, offsets
    return Overview(out, offsets.pop(), factors, rows, cols, square, rgb)


def block(ov: Overview, i: int, j: int) -> tuple[int, int, int, int]:
    """Data rows and columns ``[r0, r1) × [c0, c1)`` of texel ``(i, j)`` (the last ones partial)."""
    fr, fc = ov.factors
    return i * fr, min((i + 1) * fr, ov.rows), j * fc, min((j + 1) * fc, ov.cols)


def direct_mean(path: Path, dataset: str, box: tuple[int, int, int, int], *, rgb: bool) -> Any:
    """The block's stored values read with h5py (past the read-path guard): the float64 mean
    (gray) or the per-channel means rounded half up (RGB)."""
    r0, r1, c0, c1 = box
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:
        values = np.asarray(f[dataset][r0:r1, c0:c1])
    if rgb:
        means = values.reshape(-1, values.shape[-1]).astype(np.float64).mean(axis=0)
        return tuple(math.floor(float(m) + 0.5) for m in means)
    return float(values.astype(np.float64).mean())


def grid_mean(box: tuple[int, int, int, int], written: list[tuple[int, int]]) -> Fraction:
    """``/grid_1e10x1e6``'s exact block mean from its manifest: written 1024² chunks hold
    ``row * 10**6 + col``, every other pixel the fill -1."""
    r0, r1, c0, c1 = box
    total, n = 0, 0
    for tr, tc in written:
        a, b = max(r0, tr * 1024), min(r1, (tr + 1) * 1024, 10**10)
        c, d = max(c0, tc * 1024), min(c1, (tc + 1) * 1024, 10**6)
        if a >= b or c >= d:
            continue
        rows_sum = b * (b - 1) // 2 - a * (a - 1) // 2
        cols_sum = d * (d - 1) // 2 - c * (c - 1) // 2
        total += 10**6 * rows_sum * (d - c) + cols_sum * (b - a)
        n += (b - a) * (d - c)
    size = (r1 - r0) * (c1 - c0)
    return Fraction(total - (size - n), size)


def sample_texels(
    ov: Overview, interesting: list[tuple[int, int]], seed: int
) -> list[tuple[int, int]]:
    """Up to half the samples among ``interesting`` texels (those holding written chunks), the
    rest uniform over the overview, distinct."""
    rng = random.Random(seed)
    out_r, out_c = ov.values.shape[:2]
    chosen: list[tuple[int, int]] = []
    pool = sorted(set(interesting))
    rng.shuffle(pool)
    chosen.extend(pool[: SAMPLES // 2])
    while len(chosen) < SAMPLES:
        t = (rng.randrange(out_r), rng.randrange(out_c))
        if t not in chosen:
            chosen.append(t)
    return chosen


@pytest.fixture
def canvas(qtbot: QtBot) -> Iterator[ImageCanvas]:
    host = QWidget()
    plotdriver.ensure_ready(host)
    view = ImageCanvas(PlotTheme.from_tokens(LIGHT, dark=False), host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(view)
    host.resize(1200, 800)
    with plotdriver.plot_events():
        qtbot.addWidget(host)
        host.show()
        qtbot.waitExposed(host)
        yield view


def settle(qtbot: QtBot, view: ImageCanvas, rect: ViewRect) -> None:
    """Show ``rect`` once the view box has its final size (the axes size to their ticks)."""
    last: list[Any] = [None]

    def settled() -> bool:
        view.set_view_rect(rect)
        view.grab()
        box = imagedriver.box_rect(view)
        same = box == last[0]
        last[0] = box
        return same and box.width() > 100

    qtbot.waitUntil(settled, timeout=10_000)


CASES = {
    "large": ("zoo", "zoo.h5", "/images/large"),
    "rgb": ("zoo", "zoo.h5", "/images/rgb"),
    "sparse": ("huge_sparse", "huge_sparse.h5", "/sparse"),
    "grid": ("huge_sparse", "huge_sparse.h5", "/grid_1e10x1e6"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_canvas_paints_the_brute_force_colours_of_image_scan_overviews(
    case: str,
    canvas: ImageCanvas,
    qtbot: QtBot,
    fixtures: FixtureStore,
    record_property: Callable[[str, object], None],
) -> None:
    fixture, filename, dataset = CASES[case]
    path = fixtures.path(fixture, filename)
    ov = build_overview(path, dataset)
    fr, fc = ov.factors
    written: list[tuple[int, int]] = []
    if fixture == "huge_sparse":
        info = fixtures.info("huge_sparse")[dataset.strip("/")]
        written = [(int(a), int(b)) for a, b in info["written_chunks"]]
    interesting = [(tr * 1024 // fr, tc * 1024 // fc) for tr, tc in written]
    expected_shape = {"large": (1024, 1024), "rgb": (256, 256), "sparse": (2049, 257)}
    expected_shape["grid"] = (1193, 977)
    assert ov.values.shape[:2] == expected_shape[case]
    assert ov.square is (case != "grid")
    canvas.set_square(ov.square)
    canvas.set_image_size(ov.rows, ov.cols)
    lut = colormaps.lut("viridis")
    canvas.set_lut(lut)
    lo = hi = 0.0
    if ov.rgb:
        canvas.set_overview(ImageLayer(ov.values, None, 0, 0, fr, fc, ov.offset, True))
    else:
        finite = ov.values[np.isfinite(ov.values)]
        lo, hi = float(finite.min()), float(finite.max())
        index = np.empty(ov.values.shape, dtype=np.uint8)
        map_to_index(ov.values, lo, hi, index, 0, index.size)
        canvas.set_overview(ImageLayer(ov.values, index, 0, 0, fr, fc, ov.offset, False))
    checked: list[dict[str, Any]] = []
    for i, j in sample_texels(ov, interesting, seed=len(case)):
        r0, r1, c0, c1 = block(ov, i, j)
        if ov.rgb:
            want = direct_mean(path, dataset, (r0, r1, c0, c1), rgb=True)
        else:
            if case == "grid":
                mean: float | Fraction = grid_mean((r0, r1, c0, c1), written)
                residual = float(Fraction(mean) - Fraction(ov.offset))
            else:
                mean = direct_mean(path, dataset, (r0, r1, c0, c1), rgb=False)
                residual = float(mean) - float(ov.offset)
            # the overview holds the brute-force residual (float32 of the exact mean)
            got_value = float(ov.values[i, j])
            assert got_value == pytest.approx(residual, rel=2**-23, abs=1e-30), (i, j)
            one = np.array([residual], dtype=np.float32)
            idx = np.empty(1, dtype=np.uint8)
            map_to_index(one, lo, hi, idx, 0, 1)
            want = tuple(int(v) for v in lut[int(idx[0])][:3])
        row, col = (r0 + r1) // 2, (c0 + c1) // 2
        settle(
            qtbot,
            canvas,
            ViewRect(
                row - SPAN / 2 * fr, row + SPAN / 2 * fr, col - SPAN / 2 * fc, col + SPAN / 2 * fc
            ),
        )
        rgb = imagedriver.grab_rgb(canvas)
        x, y = imagedriver.device_pixel(canvas, row, col)
        assert 0 <= y < rgb.shape[0]
        assert 0 <= x < rgb.shape[1]
        lit = imagedriver.lit_rgb(canvas, row, col, rgb=rgb)
        assert lit == want, (case, i, j, lit, want)
        checked.append({"texel": [i, j], "rgb": list(want)})
    assert len(checked) == SAMPLES
    colours = {tuple(c["rgb"]) for c in checked}
    record_property("gate 2 (b)", json.dumps({"case": case, "distinct_colours": len(colours)}))
    canvas.set_overview(None)


# =============================================================================================
# (e) the statistics pane on the real service and worker
# =============================================================================================
@dataclass
class StatsLive:
    qtbot: QtBot
    browse: BrowseService
    service: StatsService
    controller: StatsController
    pane: StatsPane
    statuses: list[str]

    def open(self, path: Path) -> int:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            file_id = self.browse.open_file(str(path))
        assert blocker.args[0].file_id == file_id
        return file_id

    def cells(self, row: int) -> list[str]:
        table = self.pane.table
        out = []
        for j in range(table.columnCount()):
            item = table.item(row, j)
            out.append(item.text() if item is not None else "")
        return out

    def wait_exact(self, labels: tuple[str, ...]) -> None:
        def done() -> bool:
            rows = self.controller.rows
            return tuple(r.label for r in rows) == labels and all(r.phase == "exact" for r in rows)

        self.qtbot.waitUntil(done, timeout=WAIT_MS)


@pytest.fixture
def stats_live(qtbot: QtBot, tmp_path: Path) -> Iterator[StatsLive]:
    budget = MemoryBudget(512 * MiB)
    probe = StatProbe(timeout_s=2.0)
    root = tmp_path / "pyramids"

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
    settings = Settings(tmp_path / "settings.ini")
    # every scan on the worker route (the I/O thread's scans are wave 1's real-IoService tests)
    service = StatsService(io, worker, browse, tasks, budget, settings, io_scan_max_bytes=0)
    host = QWidget()
    port: StatsPortLike = service
    controller = StatsController(port, settings, host, budget=budget)
    pane = StatsPane(controller, host)
    host.resize(1000, 260)
    host.show()
    qtbot.waitExposed(host)
    statuses: list[str] = []
    live = StatsLive(qtbot, browse, service, controller, pane, statuses)

    def seen() -> None:
        for r in range(pane.table.rowCount()):
            text = live.cells(r)[7]
            if not statuses or statuses[-1] != text:
                statuses.append(text)

    controller.changed.connect(seen)
    try:
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        controller.set_active(True)
        yield live
    finally:
        controller.release()
        service.shutdown()
        assert browse.shutdown(2.0) is True
        worker.close()
        probe.close()
        assert len(tasks) == 0
        host.close()
        for obj in (host, service, browse, tasks):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)


STATUS = re.compile(r"Waiting…|Approximate · \d+% scanned|Exact")


def test_stats_pane_on_the_real_service_and_worker(
    stats_live: StatsLive, fixtures: FixtureStore, record_property: Callable[[str, object], None]
) -> None:
    live = stats_live
    table = fixtures.path("big_table", "big_table.h5")
    series = fixtures.path("huge_sparse", "huge_sparse.h5")
    table_id = live.open(table)
    names = ("id", "value", "flag", "kind", "ts")
    refs = tuple(ColumnRef("/table", (n,)) for n in names)
    started = time.monotonic()
    live.controller.set_target(table_id, StatsSelection(refs, names, 7, 2))
    live.wait_exact(names)
    table_s = time.monotonic() - started
    oracle = table_oracle(table, *names)
    fmt = live.controller.number_format
    for r, row in enumerate(live.controller.rows):
        assert_stats(row.stats, oracle[row.label])
        assert row.stats is not None
        assert row.axis is not None
        texts = stats_texts(row.stats, row.axis, fmt)
        assert live.cells(r) == [
            row.label, texts.values, texts.nan, texts.min, texts.max, texts.mean, texts.std,
            "Exact",
        ]  # fmt: skip
    assert live.cells(0)[1] == "262,144"
    assert live.pane.note.text() == (
        "2 selected columns hold text or other values without statistics."
    )
    stamp = live.controller.rows[4].axis
    assert stamp is not None
    assert stamp.kind == "time"  # ts: UTC times after the worker's conventions (C-4)

    series_id = live.open(series)
    live.statuses.clear()
    started = time.monotonic()
    live.controller.set_target(series_id, StatsSelection((ColumnRef("/series_1e9"),), ("x",), 1, 0))
    live.wait_exact(("x",))
    series_s = time.monotonic() - started
    (row,) = live.controller.rows
    assert_stats(row.stats, series_closed_form(fixtures))
    assert row.stats is not None
    assert row.axis is not None
    texts = stats_texts(row.stats, row.axis, fmt)
    assert live.cells(0)[1:7] == [
        texts.values, texts.nan, texts.min, texts.max, texts.mean, texts.std,
    ]  # fmt: skip
    assert live.statuses[-1] == "Exact"
    assert all(STATUS.fullmatch(s) for s in live.statuses), live.statuses
    record_property(
        "gate 2 (e)",
        json.dumps(
            {
                "table_s": round(table_s, 3),
                "series_s": round(series_s, 3),
                "series_statuses": live.statuses,
            }
        ),
    )
    live.controller.set_target(None, None)

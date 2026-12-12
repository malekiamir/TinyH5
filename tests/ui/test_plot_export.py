"""Plot exports on a synthetic view (contract 4.4.9, 4.6, 8.2, 8.5) [PL24][PL25][CS4][CR3].

* PNG: the plot at 2× (2400 × 1600 for a 1200 × 800 plot), antialiased, without the focus ring
  or the crosshair, rendered within 30 ms (strict); encoded and written on ``tinyh5-export``
  through the part file (a file that starts with the PNG magic bytes [CR3]), ``done`` on the UI
  thread, the UI thread's heartbeat undisturbed (max gap ≤ idle + ``ui_limit(5)``).
* SVG: parses, holds a path per series, no "nan"; scatter points as circles up to 10,000
  points and refused above; a density grid merged 2 × 2 until at most 131,072 bins (exact count
  sums) with its factor; lines and the largest density within 50 ms (strict).
* Failures: ``done`` gets the ``strerror`` and no part file is left; ``write_bytes`` replaces a
  file atomically; ``export_mode`` restores every item; the dialog's titles, filters and name;
  ``default_name``.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import os
import statistics
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QDir, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QFileDialog, QVBoxLayout, QWidget

from tests.timing import ui_limit
from tests.ui import plotdriver
from tests.ui.plotdriver import plot_events, send_hover
from tinyh5.core.decimate import aggregate, even_edges, line_points
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
from tinyh5.services.plot_types import DensitySnapshot
from tinyh5.ui import folders
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.plot import export
from tinyh5.ui.plot.export import (
    DIALOG_FILTERS,
    DIALOG_TITLES,
    EXPORT_THREAD,
    NAME_MAX,
    PART_SUFFIX,
    PNG_SCALE,
    SVG_DENSITY_MAX_BINS,
    SVG_SCATTER_MAX,
    SvgScatterTooLarge,
    default_name,
    encode_png,
    export_dialog,
    merge_density,
    render_png,
    render_svg,
    write_bytes,
)
from tinyh5.ui.plot.model import SeriesStyle
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.plot.view import TRACE_EXPORT, PlotView
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = pytest.mark.gui

THEME = PlotTheme.from_tokens(LIGHT, dark=False)
SIZE = (1200, 800)
REPEATS = 7  # rule 44
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SVG_NS = "{http://www.w3.org/2000/svg}"


# =============================================================================================
# a synthetic view
# =============================================================================================
@pytest.fixture
def view(qtbot: Any) -> Iterator[PlotView]:
    host = QWidget()
    plotdriver.ensure_ready(host)
    plot = PlotView(THEME, PaintTrace(), host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(plot)
    host.resize(*SIZE)
    qtbot.addWidget(host)  # the host, never the PlotWidget [PL27]
    with plot_events():
        host.show()
        qtbot.waitExposed(host)
        qtbot.waitUntil(lambda: plot.viewport().size().width() == SIZE[0], timeout=5_000)
        yield plot


def eight_lines(view: PlotView, *, right: bool = True) -> None:
    n = 100_000
    view.set_series(
        [SeriesStyle(f"series {i}", i, True, right and i == 7, "line") for i in range(8)]
    )
    view.set_axes(ROW_AXIS, AxisSpec("number", "y"), AxisSpec("number", "r") if right else None)
    edges = even_edges(0, n, 1_150)
    rng = np.random.default_rng(1)
    for i in range(8):
        y = np.cumsum(rng.standard_normal(n))
        y[5_000:5_100] = np.nan  # gaps: no "nan" may reach the SVG
        view.set_line_points(i, line_points(aggregate(y, 0, edges)), columns=1_150)
    view.set_ranges((0.0, float(n)), (-500.0, 500.0), (-500.0, 500.0))


def scatter(view: PlotView, n: int, *, inside: float = 1.0) -> None:
    view.set_series([SeriesStyle("points", 3, True, False, "scatter")])
    rng = np.random.default_rng(2)
    x = rng.random(n) * (100.0 / inside)  # a share 1 - inside lies beyond the view
    view.set_scatter(0, x, rng.random(n) * 100.0)
    view.set_ranges((0.0, 100.0), (0.0, 100.0))


def density(nx: int, ny: int, seed: int = 3) -> DensitySnapshot:
    counts = np.random.default_rng(seed).integers(0, 50, (ny, nx)).astype(np.uint32)
    return DensitySnapshot(
        counts, (0.0, 1.0), (0.0, 1.0), False, False, int(counts.sum()), 0, 0, True
    )


def timed(fn: Callable[[], object]) -> list[float]:
    import gc

    gc.collect()
    gc.freeze()
    try:
        out = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    return out


def report(record: Callable[[str, object], None], name: str, values: list[float]) -> None:
    text = f"{name}: median {statistics.median(values):.2f} ms, max {max(values):.2f} ms"
    record(name, text)
    sys.stderr.write(text + "\n")


def wait_done(qtbot: Any, start: Callable[[Callable[[str | None], None]], None]) -> list[Any]:
    """Start an export with a ``done`` that records its argument and its thread; wait for it."""
    calls: list[Any] = []

    def done(error: str | None) -> None:
        calls.append((error, threading.current_thread() is threading.main_thread()))

    start(done)
    qtbot.waitUntil(lambda: calls != [], timeout=10_000)
    return calls


# =============================================================================================
# PNG
# =============================================================================================
def test_render_png_is_the_plot_at_twice_its_size(
    view: PlotView, qtbot: Any, record_property: Any
) -> None:
    eight_lines(view)
    view.setFocus()
    qtbot.waitUntil(view.hasFocus, timeout=5_000)
    send_hover(view, [plotdriver.viewport_pos(view, 50_000.0, 0.0)])
    crosshair = view._crosshair.position
    assert crosshair is not None
    trace_before = len([e for e in view.paint_trace.entries() if e[0] == TRACE_EXPORT])
    image = render_png(view)
    assert (image.width(), image.height()) == (SIZE[0] * PNG_SCALE, SIZE[1] * PNG_SCALE)
    assert image.devicePixelRatio() == 2.0
    # no focus ring (the screen shows one) and the background colour at the corners
    top = image.pixelColor(image.width() // 2, 0)
    assert top != QColor(THEME.focus_ring)
    assert image.pixelColor(1, 1) == QColor(THEME.background)
    # antialiased curves: intermediate colours between a series colour and the background
    colours = {
        image.pixelColor(x, y).rgb() for x in range(600, 1_800, 7) for y in range(200, 1_400, 7)
    }
    assert len(colours) > 50
    # everything restored
    assert view._crosshair.position == crosshair
    assert view.curve(0)._exportOpts is False
    assert not view.renderHints() & view.renderHints().Antialiasing
    assert len([e for e in view.paint_trace.entries() if e[0] == TRACE_EXPORT]) > trace_before
    times = timed(functools.partial(render_png, view))
    report(record_property, "PNG render 1200x800 at 2x, 8 series", times)
    assert statistics.median(times) <= ui_limit(30)


def heartbeat_gaps(qtbot: Any, *, until: Callable[[], bool], min_ms: float) -> float:
    """The largest gap of a 1 ms UI-thread timer while waiting for ``until()`` (and at least
    ``min_ms``)."""
    stamps: list[float] = []
    timer = QTimer()
    timer.setInterval(1)
    timer.timeout.connect(lambda: stamps.append(time.perf_counter()))
    t0 = time.perf_counter()
    timer.start()
    try:
        qtbot.waitUntil(
            lambda: until() and (time.perf_counter() - t0) * 1e3 >= min_ms, timeout=10_000
        )
    finally:
        timer.stop()
        timer.deleteLater()
    gaps = np.diff(np.asarray(stamps)) * 1e3
    return float(gaps.max()) if gaps.size else 0.0


def test_encode_png_writes_on_the_export_thread(
    view: PlotView,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Any,
) -> None:
    eight_lines(view)
    image = render_png(view)
    threads: list[str] = []
    original = export._write_file

    def spy(*args: Any) -> None:
        threads.append(threading.current_thread().name)
        original(*args)

    monkeypatch.setattr(export, "_write_file", spy)
    idle = heartbeat_gaps(qtbot, until=lambda: True, min_ms=300)
    target = tmp_path / "plot.png"
    calls: list[Any] = []

    def done(error: str | None) -> None:
        calls.append((error, threading.current_thread() is threading.main_thread()))

    encode_png(image, str(target), done)
    busy = heartbeat_gaps(qtbot, until=lambda: calls != [], min_ms=0)
    assert calls == [(None, True)]
    assert threads == [EXPORT_THREAD]
    assert target.read_bytes()[:8] == PNG_MAGIC
    assert not Path(str(target) + PART_SUFFIX).exists()
    assert QImage(str(target)).size().width() == SIZE[0] * PNG_SCALE
    text = f"UI heartbeat max gap: idle {idle:.2f} ms, during the PNG encode {busy:.2f} ms"
    record_property("png_encode_heartbeat", text)
    sys.stderr.write(text + "\n")
    assert busy <= idle + ui_limit(5)


def test_export_failures_report_strerror_and_leave_no_part_file(
    view: PlotView, qtbot: Any, tmp_path: Path
) -> None:
    eight_lines(view, right=False)
    image = render_png(view)
    missing = tmp_path / "missing" / "plot.png"
    calls = wait_done(qtbot, functools.partial(encode_png, image, str(missing)))
    assert calls == [("No such file or directory", True)]
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if os.access(locked, os.W_OK):  # running as a user that may write anyway
            pytest.skip("this user can write to a read-only folder")
        calls = wait_done(qtbot, functools.partial(write_bytes, b"<svg/>", str(locked / "p.svg")))
        assert calls == [("Permission denied", True)]
        assert list(locked.iterdir()) == []
    finally:
        locked.chmod(0o700)
    assert not missing.parent.exists()


def test_write_bytes_replaces_a_file_atomically(qtbot: Any, tmp_path: Path) -> None:
    target = tmp_path / "plot.svg"
    target.write_text("old")
    calls = wait_done(qtbot, functools.partial(write_bytes, b"<svg>new</svg>", str(target)))
    assert calls == [(None, True)]
    assert target.read_bytes() == b"<svg>new</svg>"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plot.svg"]


def test_a_failed_encoding_reports_and_removes_the_part_file(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = QImage(4, 4, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    monkeypatch.setattr(QImage, "save", lambda *_a, **_k: False)
    target = tmp_path / "plot.png"
    calls = wait_done(qtbot, functools.partial(encode_png, image, str(target)))
    assert calls == [("The image could not be encoded as PNG", True)]
    assert list(tmp_path.iterdir()) == []


# =============================================================================================
# SVG
# =============================================================================================
def svg_tree(data: bytes) -> ET.Element:
    return ET.fromstring(data.decode("utf-8"))  # noqa: S314  (our own output)


def test_svg_of_lines_parses_has_the_paths_and_no_nan(view: PlotView, record_property: Any) -> None:
    eight_lines(view)
    view.set_dataset("/walks")
    data, factor = render_svg(view)
    assert factor == 1
    root = svg_tree(data)
    paths = root.iter(f"{SVG_NS}path")
    polylines = root.iter(f"{SVG_NS}polyline")
    assert len(list(paths)) + len(list(polylines)) >= 8
    assert b"nan" not in data.lower()
    assert root.find(f"{SVG_NS}title") is not None
    assert root.findtext(f"{SVG_NS}title") == "Plot of /walks"
    assert b"<image" not in data  # the background drawn, not a cached screen pixmap
    assert view._scatter_item is None
    times = timed(functools.partial(render_svg, view))
    report(record_property, "SVG of 8 line series with a right axis", times)
    assert statistics.median(times) <= ui_limit(50)


def test_scatter_svg_draws_circles_up_to_10000_points(view: PlotView) -> None:
    scatter(view, SVG_SCATTER_MAX)
    assert view.scatter_points() == SVG_SCATTER_MAX
    data, _ = render_svg(view)
    assert data.count(b"<circle") == SVG_SCATTER_MAX
    item = view._scatter_item
    assert item is not None
    assert item._vector is False  # back to the cached image


def test_scatter_svg_above_10000_points_is_refused(view: PlotView) -> None:
    scatter(view, SVG_SCATTER_MAX + 1)
    with pytest.raises(SvgScatterTooLarge, match="limited to 10,000 points") as caught:
        render_svg(view)
    assert caught.value.points == SVG_SCATTER_MAX + 1
    # points beyond the view range are not drawn, so they do not count
    scatter(view, 2 * SVG_SCATTER_MAX, inside=0.5)
    assert view.scatter_points() <= SVG_SCATTER_MAX + 300
    hidden = SeriesStyle("points", 3, False, False, "scatter")
    view.set_series([hidden])
    assert view.scatter_points() == 0


def svg_image_sizes(data: bytes) -> list[tuple[int, int]]:
    """The pixel sizes of the raster images embedded in an SVG."""
    sizes = []
    for element in svg_tree(data).iter(f"{SVG_NS}image"):
        href = element.get("{http://www.w3.org/1999/xlink}href") or element.get("href") or ""
        payload = href.split(",", 1)[1] if "," in href else ""
        image = QImage.fromData(base64.b64decode(payload))
        sizes.append((image.width(), image.height()))
    return sizes


def test_density_svg_merges_bins_until_the_cap(view: PlotView, record_property: Any) -> None:
    snap = density(587, 384)  # the default grid of a 1200 x 800 plot [CS4]
    view.set_density(snap)
    view.set_ranges((0.0, 1.0), (0.0, 1.0))
    data, factor = render_svg(view)
    assert factor == 2
    sizes = svg_image_sizes(data)  # the density grid and the colour bar's gradient
    assert (294, 192) in sizes  # 587 x 384 merged 2 x 2, the odd column padded
    assert (587, 384) not in sizes
    assert SVG_DENSITY_MAX_BINS >= 294 * 192
    assert view.density_snapshot() is snap  # the shown grid is restored
    assert view._density is not None
    assert view._density.image.image.shape == (384, 587)
    largest = density(512, 256)  # exactly SVG_DENSITY_MAX_BINS: drawn as it is
    assert largest.counts.size == SVG_DENSITY_MAX_BINS
    view.set_density(largest)
    _, factor = render_svg(view)
    assert factor == 1
    times = timed(functools.partial(render_svg, view))
    report(record_property, "SVG of a density plot, 131,072 bins", times)
    assert statistics.median(times) <= ui_limit(50)


def test_merge_density_sums_exactly() -> None:
    snap = density(5, 3)
    merged, factor = merge_density(snap, 6)
    assert factor == 2
    assert merged.counts.shape == (2, 3)
    padded = np.zeros((4, 6), dtype=np.uint64)
    padded[:3, :5] = snap.counts
    want = padded.reshape(2, 2, 3, 2).sum(axis=(1, 3))
    assert np.array_equal(merged.counts, want)
    assert int(merged.counts.sum()) == int(snap.counts.sum())
    assert merged.counts.dtype == np.uint32
    assert merged.x_range == pytest.approx((0.0, 6 / 5))  # one padded source column
    assert merged.y_range == pytest.approx((0.0, 4 / 3))
    assert (merged.n_in, merged.log_x, merged.exact) == (snap.n_in, snap.log_x, snap.exact)
    same, one = merge_density(snap, 15)
    assert (same, one) == (snap, 1)
    big = density(1024, 1024)
    merged, factor = merge_density(big, SVG_DENSITY_MAX_BINS)
    assert factor == 4
    assert merged.counts.shape == (256, 256)
    assert merged.x_range == (0.0, 1.0)
    assert int(merged.counts.sum()) == int(big.counts.sum())
    full = np.full((2, 2), np.iinfo(np.uint32).max, dtype=np.uint32)
    sat = DensitySnapshot(full, (0.0, 1.0), (0.0, 1.0), False, False, 0, 0, 0, True)
    merged, _ = merge_density(sat, 1)
    assert int(merged.counts[0, 0]) == int(np.iinfo(np.uint32).max)  # saturating, as snapshots
    with pytest.raises(ValueError, match="at least 1"):
        merge_density(snap, 0)


def test_export_mode_restores_every_item(view: PlotView) -> None:
    view.set_series(
        [SeriesStyle("a", 0, True, False, "line"), SeriesStyle("b", 1, True, False, "scatter")]
    )
    view.set_line_points(
        0, line_points(aggregate(np.arange(100.0), 0, even_edges(0, 100, 10))), columns=10
    )
    view.set_scatter(1, np.arange(10.0), np.arange(10.0))
    view.set_ranges((0.0, 100.0), (0.0, 100.0))
    cache = view.cacheMode()
    with view.export_mode(antialias=True, vector=True):
        assert view.curve(0)._exportOpts == {"antialias": True}
        item = view._scatter_item
        assert item is not None
        assert item._vector is True
        assert view._crosshair.position is None
    assert view.curve(0)._exportOpts is False
    assert view._scatter_item is not None
    assert view._scatter_item._vector is False
    assert view.cacheMode() == cache
    with contextlib.suppress(RuntimeError), view.export_mode(antialias=True, vector=False):
        raise RuntimeError("an export failed")
    assert view.curve(0)._exportOpts is False


# =============================================================================================
# dialogs and names
# =============================================================================================
@pytest.mark.parametrize("kind", ["png", "svg", "csv"])
def test_export_dialog_texts_and_choice(
    view: PlotView, qtbot: Any, tmp_path: Path, kind: str
) -> None:
    chosen: list[str] = []
    dialog = export_dialog(view, kind, str(tmp_path), f"table_value.{kind}", chosen.append)  # type: ignore[arg-type]
    assert dialog.windowTitle() == DIALOG_TITLES[kind]
    assert dialog.nameFilters() == [DIALOG_FILTERS[kind]]
    assert dialog.acceptMode() == QFileDialog.AcceptMode.AcceptSave
    assert dialog.defaultSuffix() == kind
    assert dialog.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    assert dialog.isVisible()
    assert Path(dialog.directory().absolutePath()).resolve() == tmp_path.resolve()
    assert not dialog.testOption(QFileDialog.Option.DontConfirmOverwrite)
    target = tmp_path / f"table_value.{kind}"
    dialog.selectFile(str(target))
    dialog.accept()
    assert [Path(p).resolve() for p in chosen] == [target.resolve()]
    qtbot.waitUntil(lambda: not shiboken6.isValid(dialog), timeout=5_000)


def documents_or_home() -> Path:
    """The folder an export dialog starts in with no folder remembered: Documents, or the home
    folder where Qt names a Documents folder that does not exist (a Linux CI runner)."""
    documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return Path(documents if os.path.isdir(documents) else QDir.homePath()).resolve()


def test_export_dialog_defaults_to_the_documents_folder(view: PlotView, qtbot: Any) -> None:
    dialog = export_dialog(view, "png", "", "plot.png", lambda _p: None)
    assert Path(dialog.directory().absolutePath()).resolve() == documents_or_home()
    dialog.reject()
    qtbot.waitUntil(lambda: not shiboken6.isValid(dialog), timeout=5_000)
    with pytest.raises(ValueError, match="unknown export kind"):
        export_dialog(view, "pdf", "", "plot.pdf", lambda _p: None)  # type: ignore[arg-type]


def test_export_dialog_without_a_documents_folder_starts_in_the_home_folder(
    view: PlotView, qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qt names ``~/Documents`` on Linux whether or not it exists; a dialog asked to open a
    missing folder would stay in the last folder any file dialog showed (CI run 1: another
    test's temporary folder)."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    first = export_dialog(view, "png", str(elsewhere), "plot.png", lambda _p: None)
    first.reject()
    qtbot.waitUntil(lambda: not shiboken6.isValid(first), timeout=5_000)
    monkeypatch.setattr(folders, "_documents_location", lambda: str(tmp_path / "Documents"))
    assert folders.default_save_folder() == QDir.homePath()
    dialog = export_dialog(view, "svg", "", "plot.svg", lambda _p: None)
    assert Path(dialog.directory().absolutePath()).resolve() == Path(QDir.homePath()).resolve()
    dialog.reject()
    qtbot.waitUntil(lambda: not shiboken6.isValid(dialog), timeout=5_000)
    monkeypatch.setattr(folders, "_documents_location", lambda: str(elsewhere))
    assert folders.default_save_folder() == str(elsewhere)


@pytest.mark.parametrize(
    ("dataset", "series", "ext", "want"),
    [
        ("/table", "value", "png", "table_value.png"),
        ("/group/temperature", "temperature", ".svg", "temperature_temperature.svg"),
        ("/data/matrix", "column 1,234", "csv", "matrix_column_1_234.csv"),
        ("/zoo/größe", "pos.err · |z|", "png", "gr_e_pos.err_z.png"),
        ("/.hidden", "", "png", "hidden.png"),
        ("/", "", "csv", "plot.csv"),
        ("", "αβγ", "svg", "plot.svg"),
    ],
)
def test_default_name(dataset: str, series: str, ext: str, want: str) -> None:
    assert default_name(dataset, series, ext) == want


def test_default_name_is_at_most_120_characters() -> None:
    name = default_name("/" + "d" * 200, "s" * 200, "png")
    assert len(name) == NAME_MAX
    assert name.endswith(".png")
    assert set(name) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def test_hover_after_an_export_still_moves_the_crosshair(view: PlotView) -> None:
    eight_lines(view, right=False)
    render_png(view)
    render_svg(view)
    send_hover(view, [plotdriver.viewport_pos(view, 30_000.0, 0.0)])
    position = view._crosshair.position
    assert position is not None
    assert position[0] == pytest.approx(30_000.0, rel=1e-2)

"""The grid painter (M3 contract 4.4.2, 8.2 and the paint limits of 8.5).

The tests drive :class:`~tinyh5.ui.grid.painter.GridPainter` through :class:`GridHarness`, a
small composite of the grid's parts (a ``QTableView`` cells shell, index, header, corner and two
``LogicalScrollBar``\\ s) that scrolls the way contract 4.4.7 says (wheel steps blit cells and
index with ``scroll(0, dy)``, jumps update fully). Its data comes from small local
:class:`~tinyh5.services.gridgeom.CellSource` fakes, not from the controller (section 9, W2-C1):

* :class:`MatrixSource`: FakeGrid's synthetic matrix values (``tests.fakes.grid.linear_values``:
  ``row * ncols + col`` cast with wraparound) formatted by the real renderer
  (``cells.format_column``) per (column, 128-row chunk) and cached, as the text cache does;
* :class:`TextSource`: given texts and styles per cell.

Paint costs of 8.5 are measured on the int32 matrix (96 px columns) and the int8 matrix (45 px):
DPR 1 in this process, DPR 2 in a child process (``QT_SCALE_FACTOR=2`` with an offscreen screen
twice as large, rule 0.18) that runs this module as a script. Strict limits apply with
``TINYH5_STRICT_TIMING=1`` (``tests.timing.ui_limit``); every paint is timed inside the parts'
``paintEvent``, and the event loop is driven with ``qtbot.waitUntil`` (in the child with a
``QEventLoop``), never ``processEvents``.

The harness, the sources and :class:`RecordingPainter` are imported by ``test_grid_a11y.py``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QPoint, QPointF, QRect, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QGridLayout,
    QTableView,
    QWidget,
)

from tests.fakes.grid import linear_values, synthetic_info
from tests.timing import ui_limit
from tests.ui import plotdriver
from tinyh5.core.scrollmap import Axis, Wheel
from tinyh5.services.cells import (
    ERROR,
    F_NUM,
    LINK,
    MUTED,
    NORMAL,
    SPECIAL,
    WARN,
    NumberFormat,
    fit_number,
    format_column,
    width_chars,
)
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.gridgeom import CellRange, ColumnCells, ColumnLayout, Selection64
from tinyh5.ui.grid.painter import (
    ELLIPSIS,
    SKELETON_PX,
    GridMetrics,
    GridPainter,
    GridPalette,
    fit_cell_text,
)
from tinyh5.ui.grid.scrollbar import LogicalScrollBar
from tinyh5.ui.theme.tokens import DARK, LIGHT, Palette

REPO = Path(__file__).resolve().parents[2]
TEXT_CHUNK = 128  #: rows the sources format at once (the text cache's chunk)
TEN_E10 = 10**10
MILLION = 10**6

type Wait = Callable[[Callable[[], bool]], None]


# ============================================================================== colours
def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(color: QColor) -> float:
    return (
        0.2126 * _lin(color.redF()) + 0.7152 * _lin(color.greenF()) + 0.0722 * _lin(color.blueF())
    )


def contrast(a: QColor, b: QColor) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# ============================================================================== cell sources
class MatrixSource:
    """FakeGrid's synthetic ``nrows × ncols`` matrix of ``dtype`` (``linear_values``), formatted
    per (logical column, 128-row chunk) by ``cells.format_column`` and cached. ``loaded`` (row,
    logical) -> bool marks cells whose tile has not arrived (placeholders)."""

    def __init__(self, dtype: str, nrows: int, ncols: int, fmt: NumberFormat | None = None) -> None:
        self.shape = (nrows, ncols)
        self.dtype = np.dtype(dtype)
        info = synthetic_info("/m", dtype, self.shape, chunks=(1024, 1024))
        self.spec: ColumnSpec = column_specs(info, {}, {})[0]
        self.fmt = fmt or NumberFormat()
        self.cache: dict[tuple[int, int], tuple[list[str], bytearray]] = {}
        self.format_calls = 0
        self.column_calls: list[tuple[int, int, int, int]] = []
        self.loaded: Callable[[int, int], bool] | None = None

    def width_chars(self) -> int:
        return width_chars(self.spec, self.fmt)

    def _chunk(self, logical: int, k: int) -> tuple[list[str], bytearray]:
        hit = self.cache.get((logical, k))
        if hit is None:
            r0 = k * TEXT_CHUNK
            r1 = min(r0 + TEXT_CHUNK, self.shape[0])
            values = linear_values(self.shape, self.dtype, (slice(r0, r1), logical))
            hit = format_column(values, self.spec, self.fmt)
            self.format_calls += 1
            if len(self.cache) > 50_000:
                self.cache.clear()
            self.cache[(logical, k)] = hit
        return hit

    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:
        self.column_calls.append((visual, logical, r0, r1))
        texts: list[str | None] = []
        styles = bytearray()
        for k in range(r0 // TEXT_CHUNK, (r1 - 1) // TEXT_CHUNK + 1):
            chunk_texts, chunk_styles = self._chunk(logical, k)
            a = max(r0, k * TEXT_CHUNK) - k * TEXT_CHUNK
            b = min(r1, (k + 1) * TEXT_CHUNK) - k * TEXT_CHUNK
            texts.extend(chunk_texts[a:b])
            styles += chunk_styles[a:b]
        if self.loaded is not None:
            texts = [t if self.loaded(r0 + i, logical) else None for i, t in enumerate(texts)]
        return ColumnCells(texts, styles, True)

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:  # noqa: ARG002
        return None

    def header(self, logical: int) -> tuple[str | None, str]:
        return f"{logical:,}", self.spec.type_text

    def corner_text(self) -> str:
        return "dim 0"


class TextSource:
    """Cells from a function ``cell(row, logical) -> (text | None, style)``; ``right(logical)``
    aligns numbers; headers, row labels and the corner text are given."""

    def __init__(
        self,
        cell: Callable[[int, int], tuple[str | None, int]],
        *,
        right: Callable[[int], bool] = lambda _lg: True,
        headers: Callable[[int], tuple[str | None, str]] = lambda lg: (f"c{lg}", "int32"),
        labels: Callable[[int], tuple[str | None, int]] | None = None,
        corner: str = "row",
    ) -> None:
        self.cell, self.right, self.headers, self.labels, self.corner = (
            cell,
            right,
            headers,
            labels,
            corner,
        )
        self.column_calls: list[tuple[int, int, int, int]] = []

    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:
        self.column_calls.append((visual, logical, r0, r1))
        pairs = [self.cell(r, logical) for r in range(r0, r1)]
        return ColumnCells(
            [t for t, _ in pairs], bytearray(s for _, s in pairs), self.right(logical)
        )

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:
        if self.labels is None:
            return None
        pairs = [self.labels(r) for r in range(r0, r1)]
        return ColumnCells([t for t, _ in pairs], bytearray(s for _, s in pairs), False)

    def header(self, logical: int) -> tuple[str | None, str]:
        return self.headers(logical)

    def corner_text(self) -> str:
        return self.corner


def _one(_row: int, _logical: int) -> tuple[str | None, int]:
    """Every cell reads "1"."""
    return "1", F_NUM


class RecordingPainter(QPainter):
    """A QPainter on an image that records every ``drawText`` (text, position, pen colour)."""

    def __init__(self, image: QImage) -> None:
        super().__init__(image)
        self.texts: list[tuple[str, float, float, str]] = []

    def drawText(self, *args: Any) -> None:  # type: ignore[override]  # noqa: N802
        if len(args) == 2 and isinstance(args[0], QPointF):
            self.texts.append((args[1], args[0].x(), args[0].y(), self.pen().color().name()))
        super().drawText(*args)


def blank_image(width: int, height: int) -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#ff00ff"))
    return image


def data_font() -> QFont:
    """A monospaced data font the tests can afford (``fonts.data_font`` takes 50-150 ms)."""
    from tinyh5.ui.theme.fonts import fallback_data_font

    return fallback_data_font()


# ============================================================================== the harness
class _Part(QWidget):
    """An opaque painted part; every paint is timed: ``paints`` holds (rect, start, end)."""

    def __init__(self, grid: GridHarness, kind: str) -> None:
        super().__init__(grid)
        self.grid, self.kind = grid, kind
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.paints: list[tuple[QRect, float, float]] = []

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        t0 = time.perf_counter()
        p = QPainter(self)
        try:
            self.grid.paint_part(self.kind, p, event.rect())
        finally:
            p.end()
        self.paints.append((QRect(event.rect()), t0, time.perf_counter()))

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self.grid.wheel(event)


class _Cells(QTableView):
    """The cells part: a ``QTableView`` shell configured as ``parts.CellView`` (4.4.6) whose
    viewport the harness paints with ``GridPainter.paint_cells``."""

    def __init__(self, grid: GridHarness) -> None:
        super().__init__(grid)
        self.grid = grid
        self.paints: list[tuple[QRect, float, float]] = []
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.horizontalHeader().hide()
        self.verticalHeader().hide()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setShowGrid(False)
        self.setTabKeyNavigation(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        t0 = time.perf_counter()
        p = QPainter(self.viewport())
        try:
            self.grid.paint_part("cells", p, event.rect())
        finally:
            p.end()
        self.paints.append((QRect(event.rect()), t0, time.perf_counter()))

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        """The grid scrolls the pixels itself (blit)."""

    def keyboardSearch(self, search: str) -> None:  # noqa: N802
        """No type-ahead in the grid."""

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.grid.sync_geometry()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self.grid.wheel(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.grid.press(event)
        self.setFocus(Qt.FocusReason.MouseFocusReason)


class _Bar(LogicalScrollBar):
    """A scroll bar whose paints are timed too."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.paints: list[tuple[QRect, float, float]] = []

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        t0 = time.perf_counter()
        super().paintEvent(event)
        self.paints.append((QRect(event.rect()), t0, time.perf_counter()))


class GridHarness(QFrame):
    """corner | header / index | cells | vbar / hbar, over ``source`` with ``nrows`` ×
    ``ncols`` cells of ``col_px`` (all columns equal). UI thread."""

    def __init__(
        self,
        source: Any,
        theme: Any,
        font: QFont,
        *,
        nrows: int,
        ncols: int,
        col_px: int,
    ) -> None:
        super().__init__()
        self.source = source
        self.metrics = GridMetrics.build(font)
        self.painter = GridPainter(self.metrics, GridPalette.from_tokens(theme.tokens))
        self.rows = Axis(nrows, self.metrics.row_px, 0)
        self.layout_ = ColumnLayout(ncols, col_px)
        self.cols = Axis(self.layout_.total_px, 1, 0)
        self.selection = Selection64(nrows, ncols)
        self.wheel_v = Wheel()
        self.scrolled: list[Callable[[], None]] = []  #: called after every scroll or jump
        self.index_px = self.metrics.width_for(len(f"{max(0, nrows - 1):,}"))
        self.cells = _Cells(self)
        self.index = _Part(self, "index")
        self.header = _Part(self, "header")
        self.corner = _Part(self, "corner")
        self.vbar = _Bar(self.rows, Qt.Orientation.Vertical, theme, self)
        self.hbar = _Bar(self.cols, Qt.Orientation.Horizontal, theme, self)
        self.vbar.moved.connect(self._v_moved)
        self.hbar.moved.connect(self._h_moved)
        self.index.setFixedWidth(self.index_px)
        self.header.setFixedHeight(self.metrics.header_px)
        self.corner.setFixedSize(self.index_px, self.metrics.header_px)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.addWidget(self.corner, 0, 0)
        grid.addWidget(self.header, 0, 1)
        grid.addWidget(self.index, 1, 0)
        grid.addWidget(self.cells, 1, 1)
        grid.addWidget(self.vbar, 1, 2)
        grid.addWidget(self.hbar, 2, 1)
        theme.changed.connect(self._on_theme)

    # ------------------------------------------------------------------ geometry
    def sync_geometry(self) -> None:
        vp = self.cells.viewport()
        self.rows.resize(view_px=vp.height())
        self.cols.resize(count=self.layout_.total_px, view_px=vp.width())

    def visible_columns(self) -> list[tuple[int, int, int, int]]:
        return self.layout_.visible(self.cols.offset, self.cells.viewport().width())

    def cell_rect(self, row: int, visual: int) -> QRect:
        x = self.layout_.x(visual) - self.cols.offset
        y = row * self.rows.item_px - self.rows.offset
        return QRect(x, y, self.layout_.width(self.layout_.logical(visual)), self.rows.item_px)

    def parts(self) -> list[Any]:
        return [self.cells, self.index, self.header, self.corner, self.vbar, self.hbar]

    # ------------------------------------------------------------------ painting
    def paint_part(self, kind: str, p: QPainter, clip: QRect) -> None:
        if kind == "cells":
            focused = self.cells.hasFocus()
            self.painter.paint_cells(
                p, clip, self.rows, self.visible_columns(), self.source, self.selection, focused
            )
        elif kind == "index":
            self.painter.paint_index(p, clip, self.rows, self.index.width())
        elif kind == "header":
            cols = self.layout_.visible(self.cols.offset, self.header.width())
            self.painter.paint_header(p, clip, cols, self.source)
        elif kind == "corner":
            self.painter.paint_corner(p, clip, self.source)

    def _on_theme(self, tokens: Palette) -> None:
        self.painter.set_palette(GridPalette.from_tokens(tokens))
        for part in (self.cells.viewport(), self.index, self.header, self.corner):
            part.update()

    # ------------------------------------------------------------------ scrolling
    def wheel(self, event: QWheelEvent) -> None:
        old = self.rows.offset
        new = self.wheel_v.apply(self.rows, event.pixelDelta().y(), event.angleDelta().y())
        self._after_v(old, new)
        event.accept()

    def _after_v(self, old: int, new: int) -> None:
        dy = old - new
        if dy == 0:
            return
        vp = self.cells.viewport()
        if abs(dy) < vp.height():  # blit; only the exposed strip is painted (rule 0.14)
            vp.scroll(0, dy)
            self.index.scroll(0, dy)
        else:
            vp.update()
            self.index.update()
        self.vbar.sync()
        for hook in self.scrolled:
            hook()

    def jump(self, row: int) -> None:
        """A jump (Go to Row, a thumb drag): the whole cells part repaints."""
        self.rows.set_offset(row * self.rows.item_px)
        self._v_moved(self.rows.offset)

    def _v_moved(self, _offset: int) -> None:
        self.cells.viewport().update()
        self.index.update()
        self.vbar.sync()
        for hook in self.scrolled:
            hook()

    def _h_moved(self, _offset: int) -> None:
        self.cells.viewport().update()
        self.header.update()
        self.hbar.sync()

    def press(self, event: QMouseEvent) -> None:
        pos = event.position()
        row = self.rows.item_at(int(pos.y()))
        if row is None:
            return
        visual = self.layout_.column_at(self.cols.offset + int(pos.x()))
        self.selection.click(row, visual)
        self.cells.viewport().update()

    def tile_arrived(self, r0: int, r1: int, v0: int, v1: int) -> QRect:
        """``update(rect)`` of the cells a tile covers (rows [r0, r1), visual [v0, v1)),
        clipped to the viewport, as the controller's ``rectsDirty`` does; returns the rect."""
        h = self.rows.item_px
        x0 = self.layout_.x(v0) - self.cols.offset
        x1 = self.layout_.x(v1) - self.cols.offset
        rect = QRect(x0, r0 * h - self.rows.offset, x1 - x0, (r1 - r0) * h)
        rect = rect.intersected(self.cells.viewport().rect())
        if not rect.isEmpty():
            self.cells.viewport().update(rect)
        return rect


def new_harness(
    source: Any, theme: Any, *, nrows: int, ncols: int, col_px: int, size: tuple[int, int]
) -> GridHarness:
    grid = GridHarness(source, theme, data_font(), nrows=nrows, ncols=ncols, col_px=col_px)
    grid.resize(*size)
    grid.show()
    return grid


def dispose(widget: QWidget) -> None:
    """Free a measured widget at once (rule 0.18: leaked big windows grow the process)."""
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


# ============================================================================== measurements
def full_repaints(grid: GridHarness, wait: Wait, *, frames: int = 25, seed: int = 7) -> list[float]:
    """Paint time (ms, the sum of the paintEvent bodies of cells, index and vertical bar) of a
    full repaint after each of ``frames`` random jumps (the first three are warm-up)."""
    parts: list[Any] = [grid.cells, grid.index, grid.vbar]
    rnd = random.Random(seed)
    out: list[float] = []
    nrows = grid.rows.count
    gc.collect()
    for _ in range(frames):
        before = [len(part.paints) for part in parts]
        grid.jump(rnd.randrange(0, max(1, nrows - 200)))

        def painted(b: list[int] = before) -> bool:
            return all(len(pt.paints) > n for pt, n in zip(parts, b, strict=True))

        wait(painted)
        out.append(
            sum(
                sum(t1 - t0 for _r, t0, t1 in part.paints[n:])
                for part, n in zip(parts, before, strict=True)
            )
            * 1000.0
        )
    return out[3:]


def wheel_latencies(
    grid: GridHarness, wait: Wait, *, events: int = 125, interval_ms: int = 8
) -> list[float]:
    """Event → painted (ms) of a 125 Hz stream of mouse-notch wheel events (angle -120: three
    rows each) sent to the cells viewport: from just before ``sendEvent`` to the end of the
    last paint (cells, index, bar) that started before the next event [GR6][V8]."""
    grid.jump(grid.rows.count // 2)
    parts: list[Any] = [grid.cells, grid.index, grid.vbar]
    wait(lambda: all(part.paints for part in parts))
    target = grid.cells.viewport()
    sent: list[float] = []
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(interval_ms)

    def send() -> None:
        if len(sent) >= events:
            timer.stop()
            return
        pos = QPointF(200, 200)
        gpos = QPointF(target.mapToGlobal(QPoint(200, 200)))
        ev = QWheelEvent(
            pos,
            gpos,
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        sent.append(time.perf_counter())
        QApplication.sendEvent(target, ev)

    starts = [len(part.paints) for part in parts]
    timer.timeout.connect(send)
    gc.collect()
    timer.start()
    wait(lambda: len(sent) >= events and not timer.isActive())
    last = sent[-1]
    wait(lambda: any(t0 >= last for part in parts for _r, t0, _t1 in part.paints))
    paints = sorted(
        (t0, t1) for part, n in zip(parts, starts, strict=True) for _r, t0, t1 in part.paints[n:]
    )
    out: list[float] = []
    for k, t_event in enumerate(sent):
        t_next = sent[k + 1] if k + 1 < len(sent) else float("inf")
        ends = [t1 for t0, t1 in paints if t_event <= t0 < t_next]
        if ends:
            out.append((max(ends) - t_event) * 1000.0)
    return out


def summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "n": float(len(values)),
        "median": round(statistics.median(values), 3),
        "max": round(max(values), 3),
    }


# ============================================================================== DPR-2 child
#: (case, kind, window size, dtype) the child can measure; DPR 2 unless the child runs with
#: ``QT_SCALE_FACTOR`` unset (``wheel_1200_int32`` is the in-process DPR-1 case, for reports).
CASES: tuple[tuple[str, str, tuple[int, int], str], ...] = (
    ("wheel_1200_int32", "wheel", (1200, 800), "int32"),
    ("repaint_1200_int32", "repaint", (1200, 800), "int32"),
    ("repaint_1200_int8", "repaint", (1200, 800), "int8"),
    ("repaint_2560_int32", "repaint", (2560, 1440), "int32"),
    ("repaint_2560_int8", "repaint", (2560, 1440), "int8"),
    ("wheel_2560_int32", "wheel", (2560, 1440), "int32"),
    ("wheel_2560_int8", "wheel", (2560, 1440), "int8"),
)
#: The cases of 8.5 measured at DPR 2.
DPR2_CASES: tuple[str, ...] = tuple(c[0] for c in CASES if c[0] != "wheel_1200_int32")
#: Strict local limits of 8.5 (median, max) per case; None: not limited.
DPR2_LIMITS: dict[str, tuple[float | None, float]] = {
    "repaint_1200_int32": (8.0, 12.0),
    "repaint_1200_int8": (9.0, 14.0),
    "repaint_2560_int32": (None, 25.0),
    "repaint_2560_int8": (None, 35.0),
    "wheel_2560_int32": (6.0, 16.7),
    "wheel_2560_int8": (7.0, 16.7),
}


def _loop_wait(pred: Callable[[], bool], timeout_ms: int = 30_000) -> None:
    """The child's wait: an event loop (no processEvents) until ``pred()``."""
    if pred():
        return
    loop = QEventLoop()
    deadline = time.perf_counter() + timeout_ms / 1000.0
    timer = QTimer()
    timer.setInterval(1)

    def check() -> None:
        if pred() or time.perf_counter() > deadline:
            loop.quit()

    timer.timeout.connect(check)
    timer.start()
    loop.exec()
    timer.stop()
    if not pred():
        raise TimeoutError("the grid did not paint in time")


def measure_case(
    theme: Any, wait: Wait, kind: str, size: tuple[int, int], dtype: str
) -> dict[str, Any]:
    source = MatrixSource(dtype, TEN_E10, MILLION)
    metrics = GridMetrics.build(data_font())
    col_px = metrics.width_for(source.width_chars())
    harness = GridHarness(source, theme, data_font(), nrows=TEN_E10, ncols=MILLION, col_px=col_px)
    harness.resize(*size)
    harness.show()
    wait(lambda: harness.cells.viewport().height() > 0 and bool(harness.cells.paints))
    values = full_repaints(harness, wait) if kind == "repaint" else wheel_latencies(harness, wait)
    cells = (harness.cells.viewport().height() // harness.rows.item_px + 1) * len(
        harness.visible_columns()
    )
    result = {
        "col_px": col_px,
        "dpr": harness.devicePixelRatioF(),
        "viewport": [harness.cells.viewport().width(), harness.cells.viewport().height()],
        "cells": cells,
        **summary(values),
        "values": [round(v, 3) for v in values],
    }
    dispose(harness)
    return result


def _child_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--cases", default=",".join(DPR2_CASES))
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager

    theme = ThemeManager(app, IconSet(), preference="light")
    wanted = set(args.cases.split(","))
    out: dict[str, Any] = {}
    for name, kind, size, dtype in CASES:
        if name in wanted:
            out[name] = measure_case(theme, _loop_wait, kind, size, dtype)
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


def offscreen_dpr2_env(tmp: Path) -> dict[str, str]:
    """Environment of a DPR-2 child: ``QT_SCALE_FACTOR=2`` and a 2600 × 1500 logical screen
    (twice as large in device pixels; the config's ``dpr`` key reaches only QScreen) [GR14]."""
    config = tmp / "dpr2_screen.json"
    config.write_text(
        json.dumps(
            {
                "screens": [
                    {
                        "name": "dpr2",
                        "x": 0,
                        "y": 0,
                        "width": 5200,
                        "height": 3000,
                        "logicalDpi": 96,
                        "logicalBaseDpi": 96,
                        "dpr": 1,
                    }
                ]
            }
        )
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = plotdriver.offscreen_platform(config)
    env["QT_SCALE_FACTOR"] = "2"
    return env


def run_dpr2_child(tmp: Path, cases: Sequence[str] | None = None) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "tests.ui.test_grid_paint", "--child"]
    if cases:
        cmd += ["--cases", ",".join(cases)]
    done = subprocess.run(
        cmd,
        cwd=REPO,
        env=offscreen_dpr2_env(tmp),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


# ============================================================================== fixtures
@pytest.fixture
def theme(icons_theme: Any) -> Any:
    return icons_theme.theme


@pytest.fixture
def make_grid(qtbot: Any, theme: Any) -> Any:
    made: list[GridHarness] = []

    def make(
        source: Any, *, nrows: int, ncols: int, col_px: int, size: tuple[int, int] = (800, 400)
    ) -> GridHarness:
        grid = new_harness(source, theme, nrows=nrows, ncols=ncols, col_px=col_px, size=size)
        made.append(grid)
        qtbot.waitExposed(grid)
        qtbot.waitUntil(lambda: bool(grid.cells.paints) and grid.rows.view_px > 0, timeout=10_000)
        return grid

    yield make
    for grid in made:
        dispose(grid)


def qt_wait(qtbot: Any) -> Wait:
    def wait(pred: Callable[[], bool]) -> None:
        qtbot.waitUntil(pred, timeout=30_000)

    return wait


def render_cells(
    painter: GridPainter,
    source: Any,
    *,
    rows: Axis,
    columns: Sequence[tuple[int, int, int, int]],
    selection: Selection64,
    focused: bool,
    size: tuple[int, int],
) -> tuple[QImage, RecordingPainter]:
    image = blank_image(*size)
    p = RecordingPainter(image)
    painter.paint_cells(p, QRect(0, 0, *size), rows, columns, source, selection, focused)
    p.end()
    return image, p


def painter_for(palette: Palette = LIGHT) -> GridPainter:
    return GridPainter(GridMetrics.build(data_font()), GridPalette.from_tokens(palette))


# ============================================================================== metrics
@pytest.mark.gui
def test_metrics_of_the_data_font(qapp: Any) -> None:
    m = GridMetrics.build(data_font())
    assert m.monospaced
    assert m.row_px == 24  # Space.ROW
    assert m.pad_px == 4  # Space.HALF
    assert m.header_px == math.ceil(2 * m.line_px) + 8  # two lines + Space.S1
    cell = m.cell
    assert (cell.advance, cell.row_px, cell.header_px, cell.pad_px) == (
        m.advance,
        m.row_px,
        m.header_px,
        m.pad_px,
    )
    assert m.width_for(11) == cell.width_for(11)
    assert m.max_chars(96) == cell.max_chars(96)
    assert m.italic.italic()
    assert not m.font.italic()
    assert m.underline.underline()
    assert not m.font.underline()
    # the 8.5 data: an int32 column is 96 px, an int8 column 45 px, the 10^10 index 110 px
    if abs(m.advance - 7.22) < 0.01:
        assert m.width_for(11) == 96
        assert m.width_for(4) == 45
        assert m.width_for(len(f"{TEN_E10 - 1:,}")) == 110


@pytest.mark.gui
def test_a_proportional_platform_fixed_font_falls_back_to_a_data_family(
    qapp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offscreen Qt on Windows names ``monospace`` as its fixed font, a family its FreeType font
    database does not have, and draws a proportional face: ``fallback_data_font`` then takes
    the first data family present that draws monospaced, at the platform font's size."""
    from PySide6.QtGui import QFontDatabase, QFontInfo

    from tinyh5.ui.theme import fonts
    from tinyh5.ui.theme.tokens import Type

    # the face the UI font resolves to, by name: a style hint cannot swap a family Qt has
    general = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    proportional = QFont(QFontInfo(general).family())
    proportional.setPointSizeF(9.5)
    hinted = QFont(proportional)
    hinted.setStyleHint(QFont.StyleHint.Monospace)
    hinted.setFeature(QFont.Tag("tnum"), 1)
    if GridMetrics.build(hinted).monospaced:
        pytest.skip(f"the UI font resolved to {QFontInfo(general).family()!r}, monospaced")
    present = set(QFontDatabase.families())
    if not present.intersection(Type.DATA_FAMILIES):
        pytest.skip("no data family on this system")

    class PlatformWithAProportionalFixedFont:
        SystemFont = QFontDatabase.SystemFont
        families = staticmethod(QFontDatabase.families)

        @staticmethod
        def systemFont(kind: QFontDatabase.SystemFont) -> QFont:  # noqa: N802
            assert kind == QFontDatabase.SystemFont.FixedFont
            return QFont(proportional)

    monkeypatch.setattr(fonts, "QFontDatabase", PlatformWithAProportionalFixedFont)
    font = fonts.fallback_data_font()
    assert font.family() in Type.DATA_FAMILIES
    assert font.family() in present
    assert font.pointSizeF() == 9.5
    assert font.featureValue(QFont.Tag("tnum")) == 1
    assert GridMetrics.build(font).monospaced


@pytest.mark.gui
def test_a_proportional_font_takes_the_measured_path(qapp: Any) -> None:
    font = QFont("Helvetica")
    font.setPointSizeF(12)
    m = GridMetrics.build(font)
    if m.monospaced:
        pytest.skip("Helvetica resolved to a monospaced face here")
    painter = GridPainter(m, GridPalette.from_tokens(LIGHT))
    source = TextSource(
        lambda _r, lg: (
            ("1234567890.123456789", F_NUM) if lg == 0 else ("WWWWWWWWWWWWWWWWWWWW", NORMAL)
        )
    )
    rows = Axis(10, m.row_px, 240)
    columns = [(0, 0, 0, 60), (1, 1, 60, 60)]
    _image, p = render_cells(
        painter,
        source,
        rows=rows,
        columns=columns,
        selection=Selection64(10, 2),
        focused=False,
        size=(120, 240),
    )
    numbers = [t for t, x, _y, _c in p.texts if x < 60]
    words = [t for t, x, _y, _c in p.texts if x >= 60]
    assert numbers
    assert all(not t.endswith(ELLIPSIS) for t in numbers)
    assert words
    assert all(t.endswith(ELLIPSIS) for t in words)


# ============================================================================== text fitting
def test_fit_cell_text_numbers_and_text() -> None:
    assert fit_cell_text("12345", F_NUM, 5) == ("12345", 5, False)
    text, n, cut = fit_cell_text("-2.2250738585072014e-308", F_NUM, 20)
    assert (text, n, cut) == ("-2.225073858507e-308", 20, True)
    assert fit_cell_text("-9223372036854775808", F_NUM, 6) == ("######", 6, True)
    assert fit_cell_text("abcdefghij", NORMAL, 5) == ("abcd…", 5, True)
    # East Asian wide characters count two cells
    text, n, cut = fit_cell_text("日本語のテキスト", NORMAL, 7)
    assert (text, n, cut) == ("日本語…", 7, True)
    assert fit_cell_text("x", NORMAL, 1) == ("x", 1, False)
    assert fit_cell_text("xy", NORMAL, 1) == (ELLIPSIS, 1, True)


#: Extreme values per float type (critic-spec float_widths): the widest auto texts, the
#: smallest subnormals, the largest finite values, values just below 1e16 and specials.
FLOAT_EXTREMES: dict[str, list[float]] = {
    "float64": [
        -2.2250738585072014e-308,
        -1.7976931348623157e308,
        5e-324,
        -0.00012345678901234567,
        -9999999999999998.0,
        1e16,
        -1.655686177552963,
        0.0,
        float("nan"),
        float("-inf"),
    ],
    "float32": [-3.4028235e38, 1.1754944e-38, -9999999.0, 1.4e-45, -0.33333334, float("inf")],
    "float16": [-65504.0, 6e-08, 0.0001, -0.3333, float("nan")],
}
FLOAT_MODES: list[NumberFormat] = [
    NumberFormat(),
    NumberFormat(float_mode="fixed", float_decimals=0),
    NumberFormat(float_mode="fixed", float_decimals=6),
    NumberFormat(float_mode="fixed", float_decimals=17),
    NumberFormat(float_mode="scientific", float_decimals=0),
    NumberFormat(float_mode="scientific", float_decimals=6),
    NumberFormat(float_mode="scientific", float_decimals=17),
]


@pytest.mark.gui
@pytest.mark.parametrize("dtype", sorted(FLOAT_EXTREMES))
def test_no_painted_number_ends_in_an_ellipsis(qapp: Any, dtype: str) -> None:
    """Every float mode, the default width of 5.2 and narrower ones: numbers are fitted
    (scientific with fewer digits keeping the whole exponent, or ``#``), never cut."""
    painter = painter_for()
    m = painter.metrics
    values = np.array(FLOAT_EXTREMES[dtype], dtype=dtype)
    info = synthetic_info("/f", dtype, (len(values),))
    spec = column_specs(info, {}, {})[0]
    n = len(values)
    for fmt in FLOAT_MODES:
        texts, styles = format_column(values, spec, fmt)
        assert all(s & F_NUM for s in styles)
        default_px = min(m.width_for(width_chars(spec, fmt)), 320)
        for width in sorted({default_px, 40, 60, 90, 130}):

            def cell(
                r: int, _lg: int, t: list[str] = texts, s: bytearray = styles
            ) -> tuple[str | None, int]:
                return t[r], s[r]

            source = TextSource(cell)
            rows = Axis(n, m.row_px, n * m.row_px)
            _image, p = render_cells(
                painter,
                source,
                rows=rows,
                columns=[(0, 0, 0, width)],
                selection=Selection64(n, 1),
                focused=False,
                size=(width, n * m.row_px),
            )
            drawn = [t for t, *_ in p.texts]
            assert len(drawn) == n
            mc = m.max_chars(width)
            for full, shown in zip(texts, drawn, strict=True):
                assert not shown.endswith(ELLIPSIS), (fmt, width, full, shown)
                assert len(shown) <= mc
                assert shown == (full if len(full) <= mc else fit_number(full, mc))
                if shown != full and not shown.startswith("#"):
                    # scientific with fewer digits: the whole exponent, the same value rounded
                    mantissa, exponent = shown.split("e")
                    assert exponent[0] in "+-", shown
                    assert exponent[1:].isdigit(), shown
                    digits = len(mantissa.split(".")[1]) if "." in mantissa else 0
                    want, got = Decimal(full), Decimal(shown)  # "-2e+308" overflows a float
                    assert abs(got - want) <= abs(want) * Decimal(10) ** -digits, shown
            if width == default_px and fmt.float_mode != "fixed":
                assert drawn == texts, (fmt, "the default width holds every value")


@pytest.mark.gui
def test_int64_grouped_is_26_characters_wide_and_drawn_whole(qapp: Any) -> None:
    painter = painter_for()
    m = painter.metrics
    values = np.array([-(2**63), 2**63 - 1, 0, 7919], dtype="int64")
    spec = column_specs(synthetic_info("/i", "int64", (4,)), {}, {})[0]
    plain = NumberFormat()
    grouped = NumberFormat(int_mode="grouped")
    assert width_chars(spec, plain) == 20
    assert width_chars(spec, grouped) == 26
    texts, styles = format_column(values, spec, grouped)
    assert texts[0] == "-9,223,372,036,854,775,808"
    width = m.width_for(width_chars(spec, grouped))
    source = TextSource(lambda r, _lg: (texts[r], styles[r]))
    _image, p = render_cells(
        painter,
        source,
        rows=Axis(4, m.row_px, 96),
        columns=[(0, 0, 0, width)],
        selection=Selection64(4, 1),
        focused=False,
        size=(width, 96),
    )
    assert [t for t, *_ in p.texts] == texts
    # right-aligned: every text ends at x + w - pad
    for t, x, _y, _c in p.texts:
        assert abs(x + len(t) * m.advance - (width - m.pad_px)) < 1e-6


@pytest.mark.gui
def test_text_is_cut_by_character_cells_and_numbers_are_right_aligned(qapp: Any) -> None:
    painter = painter_for()
    m = painter.metrics
    w = 96
    cells = {
        0: ("A long text value that does not fit", NORMAL),
        1: ("日本語のテキストはとても長いです", NORMAL),
        2: ("short", NORMAL),
    }
    source = TextSource(
        lambda r, lg: cells[r] if lg == 0 else (f"{r}", F_NUM), right=lambda lg: lg == 1
    )
    _image, p = render_cells(
        painter,
        source,
        rows=Axis(3, m.row_px, 72),
        columns=[(0, 0, 0, w), (1, 1, w, w)],
        selection=Selection64(3, 2),
        focused=False,
        size=(2 * w, 72),
    )
    left = {round(y): t for t, x, y, _c in p.texts if x < w}
    mc = m.max_chars(w)
    ys = sorted(left)
    assert left[ys[0]].endswith(ELLIPSIS)
    assert len(left[ys[0]]) == mc
    assert left[ys[1]].endswith(ELLIPSIS)
    from tinyh5.services.cells import char_cells

    assert char_cells(left[ys[1]]) <= mc
    assert left[ys[2]] == "short"
    for t, x, _y, _c in p.texts:
        if x >= w:
            assert abs(x + len(t) * m.advance - (2 * w - m.pad_px)) < 1e-6
        else:
            assert x == m.pad_px


# ============================================================================== pixels
def _pixel(image: QImage, x: int, y: int) -> str:
    return image.pixelColor(x, y).name()


@pytest.mark.gui
@pytest.mark.parametrize("palette", [LIGHT, DARK], ids=["light", "dark"])
def test_zebra_follows_logical_row_parity_at_ten_billion_rows(qapp: Any, palette: Palette) -> None:
    painter = painter_for(palette)
    m = painter.metrics
    h = m.row_px
    rows = Axis(TEN_E10, h, 10 * h)
    rows.set_offset((TEN_E10 - 10) * h + 7)  # the last rows, with a sub-row shift
    source = TextSource(lambda r, _lg: (f"{r:,}", F_NUM))
    image, _p = render_cells(
        painter,
        source,
        rows=rows,
        columns=[(0, 0, 0, 200)],
        selection=Selection64(TEN_E10, 1),
        focused=False,
        size=(200, 10 * h),
    )
    first = rows.first_item
    for i in range(10):
        r = first + i
        y = r * h - rows.offset + 2
        if not 0 <= y < 10 * h:
            continue
        want = palette.alternate_base if r % 2 else palette.base
        assert _pixel(image, 2, y) == want, (r, y)
    # the text of each row is its own 64-bit number
    assert f"{TEN_E10 - 1:,}" in [t for t, *_ in _p.texts]


@pytest.mark.gui
@pytest.mark.parametrize("palette", [LIGHT, DARK], ids=["light", "dark"])
def test_selection_fill_focused_and_unfocused(qapp: Any, palette: Palette) -> None:
    painter = painter_for(palette)
    m = painter.metrics
    h, w = m.row_px, 96
    sel = Selection64(100, 4)
    sel.click(1, 1)
    sel.shift_click(3, 2)
    source = TextSource(lambda r, lg: (f"{r * 10 + lg}", F_NUM))
    for focused, fill, pen in (
        (True, palette.selection, palette.selection_text),
        (False, palette.selection_inactive, palette.selection_inactive_text),
    ):
        image, p = render_cells(
            painter,
            source,
            rows=Axis(100, h, 6 * h),
            columns=[(v, v, v * w, w) for v in range(4)],
            selection=sel,
            focused=focused,
            size=(4 * w, 6 * h),
        )
        assert _pixel(image, 2 * w + 10, 2 * h + 10) == fill  # selected, not current
        assert _pixel(image, 0 * w + 10, 2 * h + 10) in (palette.base, palette.alternate_base)
        colours = {t: c for t, _x, _y, c in p.texts}
        assert colours["22"] == pen  # selected texts
        assert colours["11"] == pen
        assert colours["20"] == palette.text  # unselected


@pytest.mark.gui
def test_styles_use_their_pens_and_fonts(qapp: Any) -> None:
    painter = painter_for()
    styles = [NORMAL, SPECIAL, MUTED, LINK, ERROR, WARN]
    source = TextSource(lambda r, _lg: (f"s{r}", styles[r] | F_NUM), right=lambda _lg: False)
    h = painter.metrics.row_px
    _image, p = render_cells(
        painter,
        source,
        rows=Axis(6, h, 6 * h),
        columns=[(0, 0, 0, 96)],
        selection=Selection64(6, 1),
        focused=False,
        size=(96, 6 * h),
    )
    pens = {t: c for t, _x, _y, c in p.texts}
    assert pens == {
        "s0": LIGHT.text,
        "s1": LIGHT.secondary_text,
        "s2": LIGHT.secondary_text,
        "s3": LIGHT.accent_fg,
        "s4": LIGHT.error,
        "s5": LIGHT.warning,
    }


@pytest.mark.gui
def test_placeholders_paint_skeleton_bars_with_the_cells_geometry(qapp: Any) -> None:
    painter = painter_for()
    m = painter.metrics
    h, w = m.row_px, 96
    source = TextSource(lambda r, _lg: (None, NORMAL) if r % 2 == 0 else ("7", F_NUM))
    image, p = render_cells(
        painter,
        source,
        rows=Axis(4, h, 4 * h),
        columns=[(0, 0, 0, w)],
        selection=Selection64(4, 1),
        focused=False,
        size=(w, 4 * h),
    )
    y = (h - SKELETON_PX) // 2
    assert _pixel(image, 8, y) == LIGHT.skeleton
    assert _pixel(image, 8 + w // 2 - 1, y + SKELETON_PX - 1) == LIGHT.skeleton
    assert _pixel(image, 8 + w // 2 + 1, y) == LIGHT.base
    assert _pixel(image, 7, y) == LIGHT.base
    assert [t for t, *_ in p.texts] == ["7", "7"]


def _ring_band(rect: QRect, width: int) -> list[tuple[int, int]]:
    """The pixels of ``rect``'s outer band ``width`` pixels wide."""
    return [
        (x, y)
        for y in range(rect.top(), rect.bottom() + 1)
        for x in range(rect.left(), rect.right() + 1)
        if x < rect.left() + width
        or x > rect.right() - width
        or y < rect.top() + width
        or y > rect.bottom() - width
    ]


def _ring_pixels(image: QImage, rect: QRect, fill: str, width: int = 2) -> int:
    bg = QColor(fill)
    return sum(contrast(image.pixelColor(x, y), bg) >= 3.0 for x, y in _ring_band(rect, width))


@pytest.mark.gui
@pytest.mark.parametrize("pref", ["light", "dark"])
def test_focus_ring_is_visible_on_selected_and_unselected_current_cells(
    qtbot: Any, theme: Any, make_grid: Any, pref: str
) -> None:
    theme.set_preference(pref)
    tokens = theme.tokens
    source = TextSource(lambda r, lg: (f"{r * 100 + lg}", F_NUM))
    grid = make_grid(source, nrows=1_000, ncols=20, col_px=96)
    target = grid.cell_rect(2, 1)
    # click a cell: it becomes current and selected; focus the grid
    qtbot.mouseClick(grid.cells.viewport(), Qt.MouseButton.LeftButton, pos=target.center())
    assert grid.selection.current == (2, 1)
    assert grid.selection.is_selected(2, 1)
    window = grid.window()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    grid.cells.setFocus(Qt.FocusReason.MouseFocusReason)
    qtbot.waitUntil(grid.cells.hasFocus, timeout=10_000)
    image = grid.cells.viewport().grab().toImage()
    assert _ring_pixels(image, target, tokens.selection) >= 20
    assert image.pixelColor(target.left(), target.center().y()).name() == tokens.selection_text
    # an unselected current cell: the focus_ring colour on the cell's own fill
    grid.selection.ranges = [CellRange(5, 6, 3, 4)]
    grid.cells.viewport().update()
    qtbot.waitUntil(
        lambda: (
            grid.cells.viewport()
            .grab()
            .toImage()
            .pixelColor(target.left(), target.center().y())
            .name()
            == tokens.focus_ring
        ),
        timeout=10_000,
    )
    image = grid.cells.viewport().grab().toImage()
    fill = tokens.alternate_base if 2 % 2 else tokens.base
    assert _ring_pixels(image, target, fill) >= 20
    # unfocused: a 1 px secondary_text ring inside the cell's border
    grid.cells.clearFocus()
    qtbot.waitUntil(lambda: not grid.cells.hasFocus(), timeout=10_000)
    grid.cells.viewport().update()
    qtbot.waitUntil(
        lambda: (
            grid.cells.viewport()
            .grab()
            .toImage()
            .pixelColor(target.left() + 1, target.center().y())
            .name()
            == tokens.secondary_text
        ),
        timeout=10_000,
    )
    image = grid.cells.viewport().grab().toImage()
    y = target.center().y()
    assert image.pixelColor(target.left() + 1, y).name() == tokens.secondary_text
    assert image.pixelColor(target.left() + 2, y).name() == fill
    assert image.pixelColor(target.left(), y).name() == fill


# ============================================================================== header, corner
@pytest.mark.gui
def test_long_header_is_cut_and_a_loading_scale_paints_a_skeleton(qapp: Any) -> None:
    painter = painter_for()
    m = painter.metrics
    long_name = "measurement_of_the_surface_temperature_anomaly"
    source = TextSource(
        _one,
        headers=lambda lg: {0: (long_name, "float64"), 1: (None, "int32"), 2: ("ok", "")}[lg],
    )
    w = 96
    image = blank_image(3 * w, m.header_px)
    p = RecordingPainter(image)
    painter.paint_header(
        p, QRect(0, 0, 3 * w, m.header_px), [(v, v, v * w, w) for v in range(3)], source
    )
    p.end()
    texts = [(t, x, c) for t, x, _y, c in p.texts]
    mc = m.max_chars(w)
    cut = [t for t, x, _c in texts if x < w and t.startswith("measure")]
    assert cut == [long_name[: mc - 1] + ELLIPSIS]
    assert fit_cell_text(long_name, NORMAL, mc)[2]  # the header knows it was cut (tooltip)
    assert ("float64", float(m.pad_px), LIGHT.secondary_text) in texts
    # column 1: no line 1 while its scale tile loads, a skeleton bar instead; line 2 drawn
    assert not [t for t, x, _c in texts if w <= x < 2 * w and t != "int32"]
    assert ("int32", float(w + m.pad_px), LIGHT.secondary_text) in texts
    skel_y = round(4 + (m.line_px - SKELETON_PX) / 2)
    assert _pixel(image, w + 8, skel_y + 1) == LIGHT.skeleton
    assert _pixel(image, 8, skel_y + 1) != LIGHT.skeleton
    assert ("ok", float(2 * w + m.pad_px), LIGHT.text) in texts


@pytest.mark.gui
def test_corner_and_index_texts(qapp: Any) -> None:
    painter = painter_for()
    m = painter.metrics
    source = TextSource(_one, corner="time")
    width = m.width_for(len(f"{TEN_E10 - 1:,}"))
    image = blank_image(width, m.header_px)
    p = RecordingPainter(image)
    painter.paint_corner(p, QRect(0, 0, width, m.header_px), source)
    p.end()
    assert [(t, c) for t, _x, _y, c in p.texts] == [("time", LIGHT.secondary_text)]
    t, x, _y, _c = p.texts[0]
    assert abs(x + len(t) * m.advance - (width - m.pad_px)) < 1e-6
    rows = Axis(TEN_E10, m.row_px, 4 * m.row_px)
    rows.set_offset(rows.max_offset)
    image = blank_image(width, 4 * m.row_px)
    p = RecordingPainter(image)
    painter.paint_index(p, QRect(0, 0, width, 4 * m.row_px), rows, width)
    p.end()
    assert [t for t, *_ in p.texts] == [f"{r:,}" for r in range(TEN_E10 - 4, TEN_E10)]
    assert {c for *_r, c in p.texts} == {LIGHT.secondary_text}
    assert _pixel(image, 2, 2) == LIGHT.window
    assert _pixel(image, width - 1, 2) == LIGHT.border


@pytest.mark.gui
def test_row_labels_paint_their_texts_and_skeletons(qapp: Any) -> None:
    painter = painter_for()
    m = painter.metrics
    source = TextSource(
        _one,
        labels=lambda r: (None, NORMAL) if r == 1 else (f"2000-01-01 0{r}:00:00", NORMAL),
    )
    width = m.width_for(19)
    image = blank_image(width, 3 * m.row_px)
    p = RecordingPainter(image)
    painter.paint_row_labels(
        p, QRect(0, 0, width, 3 * m.row_px), Axis(3, m.row_px, 72), width, source
    )
    p.end()
    assert [t for t, *_ in p.texts] == ["2000-01-01 00:00:00", "2000-01-01 02:00:00"]
    assert _pixel(image, 8, m.row_px + (m.row_px - SKELETON_PX) // 2) == LIGHT.skeleton
    # no row scale: the column stays blank
    plain = TextSource(_one)
    image = blank_image(width, 3 * m.row_px)
    p = RecordingPainter(image)
    painter.paint_row_labels(
        p, QRect(0, 0, width, 3 * m.row_px), Axis(3, m.row_px, 72), width, plain
    )
    p.end()
    assert p.texts == []


@pytest.mark.gui
def test_empty_axes_and_clips_paint_only_the_background(qapp: Any) -> None:
    """Zero rows, zero columns, a zero-width column and a clip below the last row: the parts
    fill their clip and draw nothing else (zero-size datasets keep their headers, 4.6)."""
    painter = painter_for()
    m = painter.metrics
    source = TextSource(_one)
    cases = [
        (Axis(0, m.row_px, 96), [(0, 0, 0, 96)]),  # no rows
        (Axis(10, m.row_px, 96), []),  # no columns
        (Axis(10, m.row_px, 96), [(0, 0, 0, 0)]),  # a zero-width column
        (Axis(2, m.row_px, 96), [(0, 0, 0, 96)]),  # rows end above the clip's bottom
    ]
    for rows, columns in cases:
        image, p = render_cells(
            painter,
            source,
            rows=rows,
            columns=columns,
            selection=Selection64(rows.count, 1),
            focused=True,
            size=(96, 96),
        )
        assert len(p.texts) == min(rows.count, 4) if columns and columns[0][3] else not p.texts
        assert _pixel(image, 50, 90) == LIGHT.base
    image = blank_image(96, 96)
    p = RecordingPainter(image)
    painter.paint_index(p, QRect(0, 0, 96, 96), Axis(0, m.row_px, 96), 96)
    painter.paint_header(p, QRect(0, 0, 96, m.header_px), [], source)
    p.end()
    assert p.texts == []
    assert _pixel(image, 10, 80) == LIGHT.window


@pytest.mark.gui
def test_set_palette_switches_every_colour(qapp: Any) -> None:
    painter = painter_for(LIGHT)
    painter.set_palette(GridPalette.from_tokens(DARK))
    source = TextSource(_one)
    image, p = render_cells(
        painter,
        source,
        rows=Axis(2, 24, 48),
        columns=[(0, 0, 0, 96)],
        selection=Selection64(2, 1),
        focused=False,
        size=(96, 48),
    )
    assert _pixel(image, 2, 2) == DARK.base
    assert {c for *_r, c in p.texts} == {DARK.text}


# ============================================================================== repaint behaviour
@pytest.mark.gui
def test_a_repaint_reads_the_text_cache_only(qtbot: Any, make_grid: Any) -> None:
    source = MatrixSource("int32", TEN_E10, MILLION)
    grid = make_grid(source, nrows=TEN_E10, ncols=MILLION, col_px=96, size=(900, 500))
    grid.jump(TEN_E10 // 3)
    n = len(grid.cells.paints)
    qtbot.waitUntil(lambda: len(grid.cells.paints) > n, timeout=10_000)
    formats = source.format_calls
    assert formats > 0
    source.column_calls.clear()
    n = len(grid.cells.paints)
    grid.cells.viewport().update()
    qtbot.waitUntil(lambda: len(grid.cells.paints) > n, timeout=10_000)
    assert source.format_calls == formats  # no formatting on a repaint
    visible = grid.visible_columns()
    r0, r1 = grid.rows.visible_range()
    assert len(source.column_calls) == len(visible)  # one lookup per visible column
    assert {(v, lg) for v, lg, _a, _b in source.column_calls} == {
        (v, lg) for v, lg, _x, _w in visible
    }
    assert all((a, b) == (r0, r1) for _v, _lg, a, b in source.column_calls)


@pytest.mark.gui
def test_an_arriving_tile_repaints_only_its_rectangle(qtbot: Any, make_grid: Any) -> None:
    source = MatrixSource("int32", TEN_E10, MILLION)
    tile_rows, tile_cols = (256, 512), (2, 5)  # rows [256, 512), visual columns [2, 5)

    def loaded(row: int, logical: int) -> bool:
        return not (tile_rows[0] <= row < tile_rows[1] and tile_cols[0] <= logical < tile_cols[1])

    source.loaded = loaded
    grid = make_grid(source, nrows=TEN_E10, ncols=MILLION, col_px=96, size=(900, 500))
    grid.jump(250)
    n = len(grid.cells.paints)
    qtbot.waitUntil(lambda: len(grid.cells.paints) > n, timeout=10_000)
    image = grid.cells.viewport().grab().toImage()
    sk = grid.cell_rect(260, 3)
    assert (
        image.pixelColor(sk.left() + 8, sk.top() + (sk.height() - SKELETON_PX) // 2).name()
        == LIGHT.skeleton
    )
    source.loaded = None
    source.column_calls.clear()
    before = {id(part): len(part.paints) for part in grid.parts()}
    rect = grid.tile_arrived(tile_rows[0], tile_rows[1], tile_cols[0], tile_cols[1])
    qtbot.waitUntil(lambda: len(grid.cells.paints) > before[id(grid.cells)], timeout=10_000)
    painted = [r for r, _t0, _t1 in grid.cells.paints[before[id(grid.cells)] :]]
    assert painted == [rect]
    assert rect != grid.cells.viewport().rect()
    # only the tile's columns and rows were read, and no other part repainted
    assert {lg for _v, lg, _a, _b in source.column_calls} == set(range(*tile_cols))
    assert all(tile_rows[0] <= a and b <= tile_rows[1] for _v, _lg, a, b in source.column_calls)
    for part in grid.parts():
        if part is not grid.cells:
            assert len(part.paints) == before[id(part)]
    image = grid.cells.viewport().grab().toImage()
    assert (
        image.pixelColor(sk.left() + 8, sk.top() + (sk.height() - SKELETON_PX) // 2).name()
        != LIGHT.skeleton
    )


@pytest.mark.gui
def test_wheel_steps_blit_and_paint_only_the_exposed_strip(qtbot: Any, make_grid: Any) -> None:
    source = MatrixSource("int32", TEN_E10, MILLION)
    grid = make_grid(source, nrows=TEN_E10, ncols=MILLION, col_px=96, size=(900, 500))
    grid.jump(1_000)
    n = len(grid.cells.paints)
    qtbot.waitUntil(lambda: len(grid.cells.paints) > n, timeout=10_000)
    vp = grid.cells.viewport()
    n = len(grid.cells.paints)
    ev = QWheelEvent(
        QPointF(100, 100),
        QPointF(vp.mapToGlobal(QPoint(100, 100))),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(vp, ev)
    assert grid.rows.first_item == 1_003
    qtbot.waitUntil(lambda: len(grid.cells.paints) > n, timeout=10_000)
    rects = [r for r, _t0, _t1 in grid.cells.paints[n:]]
    strip = 3 * grid.rows.item_px
    assert all(r.height() <= strip + grid.rows.item_px for r in rects), rects
    assert all(r.bottom() == vp.height() - 1 for r in rects), rects


# ============================================================================== paint limits (8.5)
@pytest.mark.gui
def test_full_repaint_1200x800_dpr1_int32(qtbot: Any, theme: Any, record_property: Any) -> None:
    source = MatrixSource("int32", TEN_E10, MILLION)
    col_px = GridMetrics.build(data_font()).width_for(source.width_chars())
    grid = new_harness(source, theme, nrows=TEN_E10, ncols=MILLION, col_px=col_px, size=(1200, 800))
    try:
        qtbot.waitExposed(grid)
        qtbot.waitUntil(lambda: bool(grid.cells.paints), timeout=10_000)
        assert grid.cells.viewport().width() > 1000
        times = full_repaints(grid, qt_wait(qtbot))
    finally:
        dispose(grid)
    stats = summary(times)
    record_property("full_repaint_1200_dpr1_int32_ms", json.dumps(stats))
    assert stats["max"] <= ui_limit(12.0), stats


@pytest.mark.gui
def test_wheel_event_to_painted_1200x800_dpr1_int32(
    qtbot: Any, theme: Any, record_property: Any
) -> None:
    source = MatrixSource("int32", TEN_E10, MILLION)
    col_px = GridMetrics.build(data_font()).width_for(source.width_chars())
    grid = new_harness(source, theme, nrows=TEN_E10, ncols=MILLION, col_px=col_px, size=(1200, 800))
    try:
        qtbot.waitExposed(grid)
        qtbot.waitUntil(lambda: bool(grid.cells.paints), timeout=10_000)
        latencies = wheel_latencies(grid, qt_wait(qtbot))
    finally:
        dispose(grid)
    stats = summary(latencies)
    record_property("wheel_1200_dpr1_int32_ms", json.dumps(stats))
    assert stats["n"] >= 100
    assert stats["median"] <= ui_limit(3.0), stats


@pytest.fixture(scope="module")
def dpr2_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The DPR-2 cases of 8.5, measured once in a child process (rule 0.18)."""
    return run_dpr2_child(tmp_path_factory.mktemp("grid-dpr2"))


@pytest.mark.gui
@pytest.mark.parametrize("case", DPR2_CASES)
def test_dpr2_paint_limits(
    qapp: Any, dpr2_results: dict[str, Any], case: str, record_property: Any
) -> None:
    result = dpr2_results[case]
    record_property(f"{case}_ms", json.dumps({k: result[k] for k in ("median", "max", "cells")}))
    assert result["dpr"] == 2.0
    # the data the limits name: the dtype's default width in this process's data font
    dtype = case.rsplit("_", 1)[1]
    metrics = GridMetrics.build(data_font())
    assert result["col_px"] == metrics.width_for(MatrixSource(dtype, 1, 1).width_chars())
    median_limit, max_limit = DPR2_LIMITS[case]
    if median_limit is not None:
        assert result["median"] <= ui_limit(median_limit), result
    assert result["max"] <= ui_limit(max_limit), result
    if case.startswith("wheel"):
        assert result["n"] >= 100


if __name__ == "__main__":
    sys.exit(_child_main(sys.argv[1:]))

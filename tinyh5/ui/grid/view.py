"""``DataGrid``: the data grid's composite widget (contract 4.4.7; UI thread).

The grid is painted, not an item view [GR4][GR6]: a corner, a header strip, the pinned index
(row numbers), an optional row-label column, the cells (``parts.CellView``, a ``QTableView``
shell for focus and accessibility [GR11]) and two 64-bit logical scroll bars. The parts are
opaque and never overlap, so scrolling moves pixels (``QWidget.scroll``) and paints only the
exposed strip (rule 0.14) [GR7]; a full repaint happens only for jumps (thumb drag, Go to Row,
Home/End, resize, theme, layout changes). What the cells show comes from the controller (the
``CellSource``: tile store and text cache only, no I/O, rule 0.13); arriving tiles repaint only
their rectangles (``GridController.rectsDirty``).

Positions are Python ints throughout (rule 0.12): rows and content pixels up to 2**63 - 1 rows
are held by the controller's ``core.scrollmap.Axis`` objects; only coordinates inside a widget
(a few thousand pixels) reach Qt. A scroll bar position never feeds back into an offset.

Input (6.2, 6.3):

* **Wheel**: the axis with the larger delta; ``core.scrollmap.Wheel`` per axis (exact remainders,
  one page per event at most); Shift+wheel scrolls horizontally on Windows and Linux (macOS sends
  horizontal deltas itself), Ctrl+wheel pages (7 #12); horizontal angle steps are
  :data:`HSTEP_PX` pixels per line; pixel deltas on a fractional device pixel ratio move in
  multiples of ``device_step(dpr)`` pixels, the rest kept, so Qt can still blit [GR3][GR7].
* **Keys** (handled here, not by actions, rule 0.20): arrows, Page keys, Home/End (first/last
  row), Ctrl/Cmd+Up/Down (first/last row), Ctrl/Cmd+Home/End (first/last cell), Ctrl/Cmd+
  Left/Right (first/last column), Shift extends from the anchor; Space shows the full value of a
  loaded cell, Return follows a link cell (else shows the value), Escape collapses the
  selection, ``.``/``,`` step the first slider, a digit or ``-`` opens the go bar, the Menu key
  and Shift+F10 ask for the current cell's menu; Tab leaves the grid; letters do nothing. The
  cells accept ``ShortcutOverride`` for Ctrl(+Shift)+navigation keys, which M2 binds as window
  shortcuts (``go.up``, ``go.target``, ``file.open_target``, ``view.collapse_all``) [L4][V7].
* **Mouse**: press selects (Shift extends, Ctrl/Cmd adds a range), drag extends (with
  auto-scroll outside the cells), a header press selects its column, drag reorders, edge drag
  resizes, edge double-click fits; an index press selects rows; the corner selects all; a link
  cell's link is followed on release when press and release hit the same link text without a
  drag or a modifier; double-click opens a loaded cell's value; right-click makes the clicked
  cell (header: that column in the current row; index: that row in the current column) current,
  keeping the selection only when the target is inside it, then asks for the menu.

Selection changes made here are announced through the controller's ``currentChanged`` and
``selectionChanged`` signals (the panel and the Inspector listen there); changes the controller
makes itself (Go to Row, Select All, column moves) arrive through the same signals and repaint.
The accessible window (``a11y.WindowA11yModel``) is synced :data:`~tinyh5.ui.grid.a11y.SETTLE_MS`
after the last scroll or selection change, with the cells' updates disabled (3.8).
"""

from __future__ import annotations

import contextlib
import operator
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPalette,
    QRegion,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QFrame, QToolTip, QWidget

from tinyh5.core.scrollmap import Axis, Wheel, device_step, div_trunc, key_step
from tinyh5.services.cells import LINK, STYLE_MASK, TOOLTIP_CHARS, char_cells
from tinyh5.services.describe import display_text
from tinyh5.services.gridgeom import MIN_COLUMN_PX, CellRange
from tinyh5.ui.errors import guarded
from tinyh5.ui.grid.a11y import SETTLE_MS, WindowA11yModel
from tinyh5.ui.grid.painter import GridMetrics, GridPainter, GridPalette
from tinyh5.ui.grid.parts import CellView, CornerWidget, HeaderStrip, IndexColumn, RowLabelColumn
from tinyh5.ui.grid.scrollbar import SCROLLBAR_PX, LogicalScrollBar
from tinyh5.ui.theme import log_override_error

if TYPE_CHECKING:
    from tinyh5.services.colspec import ColumnSpec
    from tinyh5.services.grid_types import GridOpened, ScaleSpec
    from tinyh5.ui.grid.controller import GridController
    from tinyh5.ui.theme.manager import ThemeManager
    from tinyh5.ui.theme.tokens import Palette

__all__ = [
    "AUTOSCROLL_MS",
    "EDGE_GRAB_PX",
    "FIT_COLUMN_MAX_PX",
    "HSTEP_PX",
    "Area",
    "DataGrid",
]

#: Pixels one horizontal wheel line scrolls (two row heights; product decision 7 #12).
HSTEP_PX: Final = 48
#: Widest width Fit Column Width gives (4.4.7).
FIT_COLUMN_MAX_PX: Final = 640
#: A header press this close to a column's right edge resizes the column.
EDGE_GRAB_PX: Final = 4
#: Interval of the auto-scroll while a selection drag is outside the cells.
AUTOSCROLL_MS: Final = 50
#: Selections of more ranges than this repaint the whole cells part when they change.
_REPAINT_RANGES_MAX: Final = 16

type Area = Literal["cells", "header", "index", "corner"]
type _Snapshot = tuple[tuple[CellRange, ...], tuple[int, int], tuple[int, int]]

_SHIFT = Qt.KeyboardModifier.ShiftModifier
_CTRL = Qt.KeyboardModifier.ControlModifier  # Cmd on macOS
_ALT = Qt.KeyboardModifier.AltModifier
_META = Qt.KeyboardModifier.MetaModifier  # the Control key on macOS
_MODS = _SHIFT | _CTRL | _ALT | _META  # KeypadModifier (set on macOS arrows) is ignored
_K = Qt.Key
_NAV_KEYS: Final = frozenset(
    {
        _K.Key_Up,
        _K.Key_Down,
        _K.Key_Left,
        _K.Key_Right,
        _K.Key_PageUp,
        _K.Key_PageDown,
        _K.Key_Home,
        _K.Key_End,
    }
)
_LEFT = Qt.MouseButton.LeftButton
_RIGHT = Qt.MouseButton.RightButton


@dataclass(slots=True)
class _Press:
    """A mouse press in progress on one part."""

    part: str  #: "cells", "header" or "index" (the index, the row labels, the pseudo index)
    pos: QPoint  #: press position in the part (cells: viewport) coordinates
    link: tuple[int, int] | None = None  #: (row, logical) of the link text pressed
    mode: str = ""  #: header: "pending", "reorder" or "resize"
    visual: int = 0  #: header: the pressed column
    logical: int = -1  #: header resize: the column being resized
    start_w: int = 0  #: header resize: its width at the press
    target: int = -1  #: header reorder: the drop column so far
    anchor_row: int = 0  #: index: the row the drag extends from


class DataGrid(QFrame):
    """The grid composite (objectName ``dataGrid``). UI thread.

    Signals (each one object): ``contextMenuRequested`` ``(global QPoint, row | None, logical
    column | None, area)``; ``valueRequested`` ``(row, logical)``; ``referenceActivated``
    ``(file_id, path, bbox | None)``; ``gotoTyped`` the first character typed; and
    ``sliceStepRequested`` ``+1`` / ``-1``.
    """

    contextMenuRequested = Signal(object)  # noqa: N815
    valueRequested = Signal(object)  # noqa: N815
    referenceActivated = Signal(object)  # noqa: N815
    gotoTyped = Signal(str)  # noqa: N815
    sliceStepRequested = Signal(object)  # noqa: N815

    def __init__(
        self,
        controller: GridController,
        theme: ThemeManager,
        data_font: QFont,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("dataGrid")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAutoFillBackground(True)
        self.setBackgroundRole(QPalette.ColorRole.Window)
        #: The platform whose wheel convention applies (Shift+wheel); tests set it.
        self.platform: str = sys.platform
        self._controller = controller
        self._theme = theme
        self._metrics = GridMetrics.build(data_font)
        self._painter = GridPainter(self._metrics, GridPalette.from_tokens(theme.tokens))
        self._accent = QColor(theme.tokens.accent)
        self._pinned = True
        self._index_px = self._metrics.width_for(1)
        self._labels_px = 0
        self._scales: tuple[ScaleSpec, ...] = ()
        self._row_scale: ScaleSpec | None = None
        self._hx: Axis | None = None  # the horizontal axis while the index is unpinned
        self._view_size = (0, 0)  # the cells part's width and height
        self._shown = (0, 0)  # (row offset, horizontal offset) the pixels show
        self._seen: tuple[object, ...] = ()
        self._spec_seen: object = None
        self._vwheel = Wheel()
        self._hwheel = Wheel()
        self._px_rest = [0, 0]  # horizontal, vertical pixel remainders (fractional DPR)
        self._press: _Press | None = None
        self._drag_pos = QPoint()
        self._own = 0  # > 0 while the view changes the selection itself (_changing)
        self._heard = False  # the controller announced a change meanwhile
        self._laying_out = False

        self.cells = CellView(self)
        self.header = HeaderStrip(self)
        self.index = IndexColumn(self)
        self.labels = RowLabelColumn(self)
        self.corner = CornerWidget(self)
        self.vbar = LogicalScrollBar(controller.rows, Qt.Orientation.Vertical, theme, self)
        self.hbar = LogicalScrollBar(controller.cols, Qt.Orientation.Horizontal, theme, self)
        self.vbar.setObjectName("gridVBar")
        self.hbar.setObjectName("gridHBar")
        self.labels.hide()
        # A Qt child of the grid, so it is destroyed with it on the UI thread. Parentless, Python
        # owned it and its settle timer's slot made a reference cycle: the cyclic GC then
        # destroyed it on whichever thread collected (the I/O thread too), against rule [C3],
        # and its destructor deadlocked there with the UI thread (wave-3b gate).
        self._a11y = WindowA11yModel(controller, self)
        self._a11y.attach(self.cells)  # sets the model; sync then needs no widget scan
        self.setFocusProxy(self.cells)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._sync_a11y)
        self._autoscroll = QTimer(self)
        self._autoscroll.setInterval(AUTOSCROLL_MS)
        self._autoscroll.timeout.connect(self._on_autoscroll)

        self.vbar.moved.connect(self._on_vbar_moved)
        self.hbar.moved.connect(self._on_hbar_moved)
        controller.opened.connect(self._on_opened)
        controller.phaseChanged.connect(self._on_phase)
        controller.rectsDirty.connect(self._on_rects_dirty)
        controller.headersDirty.connect(self._on_headers_dirty)
        controller.selectionChanged.connect(self._on_selection_changed)
        controller.currentChanged.connect(self._on_current_changed)
        theme.changed.connect(self._on_theme)
        self._relayout(request=False)

    # ================================================================== public API
    @property
    def controller(self) -> GridController:
        return self._controller

    @property
    def metrics(self) -> GridMetrics:
        """The data font's metrics the grid paints with."""
        return self._metrics

    @property
    def index_pinned(self) -> bool:
        return self._pinned

    @property
    def index_width(self) -> int:
        """Width of the index (pinned part or leading pseudo-column): ``width_for`` of the
        characters of the last row number, fixed for the dataset [GR12]."""
        return self._index_px

    def scroll_to_row(
        self, row: int, *, where: Literal["top", "center"] = "center", select: bool = True
    ) -> None:
        """Show ``row`` (at the top or in the centre) and, with ``select``, make its cell in the
        current column current with the selection collapsed to it. Also the linked-cursor entry
        point of Milestone 4."""
        c = self._controller
        rows = c.rows
        if rows.count == 0:
            return
        row = min(max(operator.index(row), 0), rows.count - 1)
        with self._changing():
            rows.scroll_to_item(row, where)
            self._vwheel.reset()
            if select:
                c.selection.click(row, c.selection.current[1])
            self._scrolled(jump=True)

    def set_index_pinned(self, pinned: bool) -> None:
        """Pinned: the index is a fixed column at the left. Unpinned: it is hidden and the cells
        draw it as a leading pseudo-column that scrolls horizontally with them."""
        pinned = bool(pinned)
        if pinned == self._pinned:
            return
        self._pinned = pinned
        self._hx = None
        self._relayout()

    def fit_column(self, logical: int) -> None:
        """Width of the widest loaded text of the visible rows (and of the header), at most
        :data:`FIT_COLUMN_MAX_PX`; a user width."""
        c = self._controller
        lay = c.layout
        logical = operator.index(logical)
        if not 0 <= logical < lay.count:
            return
        v = lay.visual(logical)
        if v is None:
            return
        r0, r1 = c.rows.visible_range()
        chars = 0
        if r1 > r0:
            cells = c.column_cells(v, logical, r0, r1)
            chars = max((char_cells(t) for t in cells.texts if t), default=0)
        line1, line2 = c.header(logical)
        chars = max(chars, char_cells(line1 or ""), char_cells(line2))
        width = min(max(self._metrics.width_for(chars), MIN_COLUMN_PX), FIT_COLUMN_MAX_PX)
        lay.set_width(logical, width, user=True)
        self._columns_changed()

    def hide_current_column(self) -> None:
        """Hide the current column (never the last visible one)."""
        c = self._controller
        lay, sel = c.layout, c.selection
        if lay.visual_count <= 1:
            return
        with self._changing():
            r, v = sel.current
            v = min(v, lay.visual_count - 1)
            lay.hide(lay.logical(v))
            sel.set_extent(c.rows.count, lay.visual_count)
            sel.click(r, min(v, lay.visual_count - 1))
            self._columns_changed()

    def show_all_columns(self) -> None:
        """Show every hidden column (appended after the visible ones in logical order); the
        current cell stays on its column."""
        c = self._controller
        lay, sel = c.layout, c.selection
        if lay.hidden_count == 0:
            return
        with self._changing():
            r, v = sel.current
            logical = lay.logical(v) if 0 <= v < lay.visual_count else None
            lay.show_all()
            sel.set_extent(c.rows.count, lay.visual_count)
            target = lay.visual(logical) if logical is not None else None
            sel.click(r, target or 0)
            self._columns_changed()

    def move_current_column(self, delta: int) -> None:
        """Move the current column ``delta`` visual places (``data.move_column_left/right``):
        exactly what dragging its header there does."""
        c = self._controller
        if c.layout.visual_count == 0:
            return
        c.move_column(operator.index(delta))
        self._ensure_col_visible(c.selection.current[1])
        self._columns_changed()

    def resize_current_column(self, delta_chars: int) -> None:
        """Widen (+1) or narrow (-1) the current column by one character (``ceil(advance)``
        px, ``data.widen_column/narrow_column``): exactly what dragging its edge does."""
        c = self._controller
        if c.layout.visual_count == 0:
            return
        c.resize_column(operator.index(delta_chars))
        self._columns_changed()

    def focus_cells(self) -> None:
        """Give the keyboard focus to the cells."""
        self.cells.setFocus(Qt.FocusReason.OtherFocusReason)

    def has_focus_within(self) -> bool:
        """True when the focus is on a part of the grid (cells, header, index, labels,
        corner)."""
        fw = QApplication.focusWidget()
        return fw is not None and (fw is self or self.isAncestorOf(fw))

    def cell_rect(self, row: int, visual: int) -> QRect | None:
        """The rectangle of a cell in the cells part's coordinates (it may be partly outside),
        or ``None`` when no pixel of it is visible."""
        c = self._controller
        rows, lay = c.rows, c.layout
        if not (0 <= row < rows.count and 0 <= visual < lay.visual_count):
            return None
        h = rows.item_px
        y = row * h - rows.offset
        shift = self._shift()
        x = lay.x(visual) - c.cols.offset + shift
        w = lay.width(lay.logical(visual))
        vw, vh = self._view_size
        if y + h <= 0 or y >= vh or x + w <= shift or x >= vw:
            return None
        return QRect(x, y, w, h)

    # ================================================================== geometry
    def _h_axis(self) -> Axis:
        """The axis the horizontal bar, wheel and keys move: the controller's columns, or the
        index plus the columns while the index is unpinned."""
        hx = self._hx
        if hx is not None and not self._pinned:
            return hx
        return self._controller.cols

    def _shift(self) -> int:
        """x where the data columns start in the cells part: the visible width of the
        unpinned index pseudo-column (0 when pinned)."""
        hx = self._hx
        if self._pinned or hx is None:
            return 0
        return max(0, self._index_px - hx.offset)

    def _columns(self) -> list[tuple[int, int, int, int]]:
        """``(visual, logical, x, width)`` of the data columns with a visible pixel."""
        c = self._controller
        shift = self._shift()
        width = self._view_size[0] - shift
        if width <= 0:
            return []
        cols = c.layout.visible(c.cols.offset, width)
        if shift:
            return [(v, lg, x + shift, w) for v, lg, x, w in cols]
        return cols

    def _signature(self) -> tuple[object, ...]:
        c = self._controller
        spec = c.spec
        dims = None if spec is None else (spec.row_dim, spec.col_dim)
        rows = c.rows
        return (id(rows), rows.count, rows.item_px, id(c.cols), id(c.layout), id(c.selection), dims)

    def _find_row_scale(self) -> ScaleSpec | None:
        spec = self._controller.spec
        if spec is None or spec.row_dim < 0:
            return None
        for scale in self._scales:
            if scale.dim == spec.row_dim and scale.column is not None:
                return scale
        return None

    def _relayout(self, *, request: bool = True) -> None:
        """Place the parts (index width from the row count, the label column when the row
        dimension has a scale), tell the controller the cells' size, repaint everything; with
        ``request`` the controller computes its tiles for the new viewport."""
        if self._laying_out:
            return  # a controller signal sent while the controller takes the new size
        self._laying_out = True
        try:
            self._place_parts(request=request)
        finally:
            self._laying_out = False

    def _place_parts(self, *, request: bool) -> None:
        c = self._controller
        m = self._metrics
        rows = c.rows
        self._index_px = m.width_for(len(f"{max(rows.count - 1, 0):,}"))
        scale = self._find_row_scale()
        self._row_scale = scale
        # the controller's width: it follows the number format the labels are formatted in
        self._labels_px = c.row_label_width if scale is not None else 0
        width, height = max(0, self.width()), max(0, self.height())
        hdr, bar = m.header_px, SCROLLBAR_PX
        idx = self._index_px if self._pinned else 0
        lab = self._labels_px
        left = idx + lab
        cw, ch = max(0, width - left - bar), max(0, height - hdr - bar)
        self._view_size = (cw, ch)
        self.corner.setGeometry(0, 0, left, hdr)
        self.corner.setVisible(left > 0)
        self.header.setGeometry(left, 0, cw, hdr)
        self.index.setGeometry(0, hdr, idx, ch)
        self.index.setVisible(idx > 0)
        self.labels.setGeometry(idx, hdr, lab, ch)
        self.labels.setVisible(lab > 0)
        self.cells.setGeometry(left, hdr, cw, ch)
        self.vbar.setGeometry(left + cw, hdr, bar, ch)
        self.hbar.setGeometry(left, hdr + ch, cw, bar)
        self._update_names()
        self._seen = self._signature()
        self._spec_seen = c.spec
        c.set_viewport(cw, ch)
        self._sync_hx()
        self._bind_bars()
        self._shown = (c.rows.offset, self._h_axis().offset)
        self._update_all()
        if request:
            c.viewport_changed(jump=True)
        self._position_text()
        self._settle.start()

    def _sync_hx(self) -> None:
        """Keep the unpinned horizontal axis (index + columns) in step with the controller's
        column axis (which may have moved on its own: Go to, a column move)."""
        if self._pinned:
            self._hx = None
            return
        cols = self._controller.cols
        count = self._index_px + cols.count
        hx = self._hx
        if hx is None:
            start = cols.offset + self._index_px if cols.offset else 0
            self._hx = Axis(count, 1, cols.view_px, start)
            return
        hx.resize(count=count, view_px=cols.view_px)
        if max(0, hx.offset - self._index_px) != cols.offset:
            hx.set_offset(
                cols.offset + self._index_px if cols.offset else min(hx.offset, self._index_px)
            )

    def _bind_bars(self) -> None:
        c = self._controller
        if self.vbar.axis is not c.rows:
            self.vbar.set_axis(c.rows)
        hx = self._h_axis()
        if self.hbar.axis is not hx:
            self.hbar.set_axis(hx)

    def _sync(self) -> None:
        """Adopt what the controller changed on its own (a new dataset or dimensions, Go to,
        a column move): parts, bars and a full repaint when the offsets or the slice moved."""
        c = self._controller
        if self._laying_out:
            return
        if self._signature() != self._seen:
            self._relayout(request=False)
            return
        self._sync_hx()
        self._bind_bars()
        shown = (c.rows.offset, self._h_axis().offset)
        if shown != self._shown or c.spec != self._spec_seen:
            self._shown = shown
            self._spec_seen = c.spec
            self._update_all()
            self._settle.start()
        self.vbar.sync()
        self.hbar.sync()

    def _update_all(self) -> None:
        self.cells.viewport().update()
        for part in (self.header, self.index, self.labels, self.corner):
            if part.isVisible():
                part.update()
        self.vbar.sync()
        self.hbar.sync()

    def _update_names(self) -> None:
        info = self._controller.info
        path = display_text(info.path) if info is not None else ""
        self.cells.setAccessibleName(f"Data: {path}" if path else "Data")
        scale = self._row_scale
        name = f"Row labels: {display_text(scale.name)}" if scale is not None else "Row labels"
        self.labels.setAccessibleName(name)

    def _position_text(self) -> None:
        c = self._controller
        n = c.rows.count
        text = ""
        if n > 0:
            r = min(max(c.selection.current[0], 0), n - 1)
            text = f"Row {r:,} of 0–{n - 1:,}"
        self.vbar.set_position_text(text)

    def _column_spec(self, logical: int) -> ColumnSpec | None:
        cols = self._controller.columns
        if not cols:
            return None
        return cols[logical] if len(cols) > 1 and 0 <= logical < len(cols) else cols[0]

    # ================================================================== scrolling
    def _scrolled(self, *, jump: bool) -> None:
        """The view moved the offsets: blit what is still visible and paint the exposed strips
        (rule 0.14), or repaint everything for a jump; then the controller computes its
        requests (3.3) and the bars and the a11y settle timer follow."""
        c = self._controller
        rows, hx = c.rows, self._h_axis()
        if not self._pinned:
            c.cols.set_offset(max(0, hx.offset - self._index_px))
        dy = rows.offset - self._shown[0]
        dx = hx.offset - self._shown[1]
        if dx == 0 and dy == 0:
            return
        self._shown = (rows.offset, hx.offset)
        vw, vh = self._view_size
        if not jump and abs(dy) < vh and abs(dx) < vw:
            self.cells.viewport().scroll(-dx, -dy)
            if dy:
                for part in (self.index, self.labels):
                    if part.isVisible():
                        part.scroll(0, -dy)
            if dx:
                self.header.scroll(-dx, 0)
        else:
            self._update_all()
        c.viewport_changed(jump=jump)
        self.vbar.sync()
        self.hbar.sync()
        self._settle.start()

    def _ensure_col_visible(self, visual: int) -> None:
        """Scroll horizontally (no repaint yet) so that visual column ``visual`` is fully shown
        when it fits (its start otherwise)."""
        c = self._controller
        lay = c.layout
        if not 0 <= visual < lay.visual_count:
            return
        hx = self._h_axis()
        lead = 0 if self._pinned else self._index_px
        if visual == 0 and lead:
            hx.set_offset(0)  # the first column brings the unpinned index back
        else:
            x = lay.x(visual) + lead
            w = lay.width(lay.logical(visual))
            if x < hx.offset:
                hx.set_offset(x)
            elif x + w > hx.offset + hx.view_px:
                hx.set_offset(min(x, x + w - hx.view_px))
        if not self._pinned:
            c.cols.set_offset(max(0, hx.offset - self._index_px))

    def _quantize(self, axis: int, delta: int) -> int:
        """Pixel delta in whole multiples of ``device_step(dpr)`` (the rest kept) [GR7]."""
        step = device_step(self.devicePixelRatioF())
        if step == 1:
            return delta
        total = self._px_rest[axis] + delta
        moved = div_trunc(total, step) * step
        self._px_rest[axis] = total - moved
        return moved

    def _wheel(self, event: QWheelEvent) -> None:
        """A wheel event on any part (or passed on by a scroll bar)."""
        pixel, angle = event.pixelDelta(), event.angleDelta()
        px, py, ax, ay = pixel.x(), pixel.y(), angle.x(), angle.y()
        mods = event.modifiers()
        if mods & _SHIFT and self.platform != "darwin" and ax == 0 and px == 0:
            ax, ay, px, py = ay, 0, py, 0  # Shift+wheel scrolls horizontally (7 #12)
        if not (px or py or ax or ay):
            event.ignore()
            return
        horizontal = abs(ax) > abs(ay) if (ax or ay) else abs(px) > abs(py)
        page = bool(mods & _CTRL)
        lines = max(1, QApplication.wheelScrollLines())
        if horizontal:
            wheel, axis, p, a, i = self._hwheel, self._h_axis(), px, ax, 0
            wheel.lines = lines * HSTEP_PX
        else:
            wheel, axis, p, a, i = self._vwheel, self._controller.rows, py, ay, 1
            wheel.lines = lines
        if p:
            moved = self._quantize(i, p)
            if moved:
                wheel.apply(axis, moved, 0)
        else:
            wheel.apply(axis, 0, a, page=page)
        self._scrolled(jump=False)
        event.accept()

    @guarded
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self._wheel(event)

    def _on_vbar_moved(self, offset: int) -> None:
        try:
            self._controller.rows.set_offset(operator.index(offset))
            self._vwheel.reset()
            self._scrolled(jump=True)
        except Exception:
            log_override_error(self, "_on_vbar_moved")

    def _on_hbar_moved(self, offset: int) -> None:
        try:
            self._h_axis().set_offset(operator.index(offset))
            self._hwheel.reset()
            self._scrolled(jump=True)
        except Exception:
            log_override_error(self, "_on_hbar_moved")

    # ================================================================== selection
    def _snapshot(self) -> _Snapshot:
        s = self._controller.selection
        return (tuple(s.ranges), s.current, s.anchor)

    def _range_rect(self, r0: int, r1: int, c0: int, c1: int) -> QRect | None:
        """Rows ``[r0, r1)`` × visual columns ``[c0, c1)`` in the cells part, clipped."""
        c = self._controller
        rows, lay = c.rows, c.layout
        vw, vh = self._view_size
        h = rows.item_px
        y0 = max(0, r0 * h - rows.offset)
        y1 = min(vh, r1 * h - rows.offset)
        c0, c1 = max(0, c0), min(c1, lay.visual_count)
        if y1 <= y0 or c1 <= c0:
            return None
        shift = self._shift()
        base = shift - c.cols.offset
        x0 = max(shift, lay.x(c0) + base)
        x1 = min(vw, lay.x(c1) + base)
        if x1 <= x0:
            return None
        return QRect(x0, y0, x1 - x0, y1 - y0)

    @contextlib.contextmanager
    def _changing(self) -> Iterator[None]:
        """Wrap a change the view makes to the selection: afterwards only the cells whose
        selection state or ring changed are repainted, and the change is announced through the
        controller's ``currentChanged``/``selectionChanged`` unless the controller announced it
        itself meanwhile (``GridController`` watches its selection; a plain ``Selection64``
        says nothing). The view's own slots ignore what is announced during the change."""
        before = self._snapshot()
        outer = self._heard
        self._own += 1
        self._heard = False
        try:
            yield
        finally:
            self._own -= 1
            heard, self._heard = self._heard, outer
            self._selection_moved(before, announced=heard)

    def _selection_moved(self, before: _Snapshot, *, announced: bool) -> None:
        after = self._snapshot()
        if after == before:
            return
        vp = self.cells.viewport()
        ranges = before[0] + after[0]
        if len(ranges) > _REPAINT_RANGES_MAX:
            vp.update()
        else:
            region = QRegion()
            for g in ranges:
                rect = self._range_rect(g.r0, g.r1, g.c0, g.c1)
                if rect is not None:
                    region += rect
            for r, v in (before[1], after[1]):
                rect = self._range_rect(r, r + 1, v, v + 1)
                if rect is not None:
                    region += rect
            if not region.isEmpty():
                vp.update(region)
        if not announced and after[:2] != before[:2]:
            c = self._controller
            self._own += 1
            try:
                if after[1] != before[1]:
                    c.currentChanged.emit(after[1])
                c.selectionChanged.emit(c.grid_selection())
            finally:
                self._own -= 1
        self._position_text()
        self._settle.start()

    # ================================================================== controller signals
    @guarded
    def _on_opened(self, opened: GridOpened) -> None:
        self._scales = tuple(opened.scales)
        self._vwheel.reset()
        self._hwheel.reset()
        self._px_rest = [0, 0]
        self._end_press()
        self._hx = None
        self._relayout(request=False)

    @guarded
    def _on_phase(self, phase: object) -> None:
        if phase in ("idle", "opening"):
            self._scales = ()
            self._end_press()
        self._relayout(request=False)

    @guarded
    def _on_rects_dirty(self, rects: object) -> None:
        if self._laying_out:
            return  # the layout ends with a full repaint
        self._sync()
        c = self._controller
        rows = c.rows
        cols = self._columns()
        vw, vh = self._view_size
        h = rows.item_px
        vp = self.cells.viewport()
        labels = self.labels if self.labels.isVisible() else None
        for r0, r1, c0, c1 in rects:  # type: ignore[attr-defined]
            y0 = max(0, r0 * h - rows.offset)
            y1 = min(vh, r1 * h - rows.offset)
            if y1 <= y0:
                continue
            xs = [(x, w) for _v, lg, x, w in cols if c0 <= lg < c1]
            if xs:
                x0 = max(0, min(x for x, _w in xs))
                x1 = min(vw, max(x + w for x, w in xs))
                if x1 > x0:
                    vp.update(QRect(x0, y0, x1 - x0, y1 - y0))
            if labels is not None:
                labels.update(QRect(0, y0, labels.width(), y1 - y0))
        self._settle.start()

    @guarded
    def _on_headers_dirty(self) -> None:
        scales = getattr(self._controller, "scales", None)
        if scales is not None and getattr(self._controller, "phase", None) in ("ready", "empty"):
            # a late row-label change (5b GridController.apply_row_labels) replaces the scales
            self._scales = tuple(scales.values())
        scale = self._find_row_scale()
        if (self._controller.row_label_width if scale is not None else 0) != self._labels_px:
            self._relayout(request=False)  # a number-format change widened the row labels
            return
        self._sync()
        self._update_all()

    @guarded
    def _on_selection_changed(self, _selection: object) -> None:
        if self._own:
            self._heard = True
            return
        self._sync()
        self.cells.viewport().update()
        self._position_text()
        self._settle.start()

    @guarded
    def _on_current_changed(self, _current: object) -> None:
        if self._own:
            self._heard = True
            return
        self._sync()
        self.cells.viewport().update()
        self._position_text()
        self._settle.start()

    @guarded
    def _on_theme(self, tokens: Palette) -> None:
        self._painter.set_palette(GridPalette.from_tokens(tokens))
        self._accent = QColor(tokens.accent)
        self._update_all()

    @guarded
    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout()

    # ================================================================== painting
    def _paint_part(self, part: str, p: QPainter, clip: QRect, widget: QWidget) -> None:
        """Paint one part (called by the parts' ``paintEvent``)."""
        c = self._controller
        painter = self._painter
        if part == "cells":
            painter.paint_cells(
                p, clip, c.rows, self._columns(), c, c.selection, self.cells.hasFocus()
            )
            shift = self._shift()
            if shift > 0:
                rows, width = c.rows, self._index_px
                self._paint_pseudo(
                    p,
                    clip,
                    shift,
                    widget.height(),
                    lambda q, r: painter.paint_index(q, r, rows, width),
                )
        elif part == "header":
            painter.paint_header(p, clip, self._columns(), c)
            shift = self._shift()
            if shift > 0:
                self._paint_pseudo(
                    p, clip, shift, widget.height(), lambda q, r: painter.paint_corner(q, r, c)
                )
            self._paint_drop_mark(p, widget.height())
        elif part == "index":
            painter.paint_index(p, clip, c.rows, widget.width())
        elif part == "labels":
            painter.paint_row_labels(p, clip, c.rows, widget.width(), c)
        elif part == "corner":
            painter.paint_corner(p, clip, c)

    def _paint_pseudo(
        self,
        p: QPainter,
        clip: QRect,
        shift: int,
        height: int,
        paint: Callable[[QPainter, QRect], None],
    ) -> None:
        """Paint the unpinned index (or its corner) as a leading pseudo-column whose visible
        part is ``[0, shift)``: the painter's window is the column's own rectangle, so the
        index paints as it does in its own widget."""
        x = shift - self._index_px
        area = clip.intersected(QRect(0, 0, shift, height))
        if area.isEmpty():
            return
        p.save()
        try:
            p.setViewport(QRect(x, 0, self._index_px, height))
            p.setWindow(QRect(0, 0, self._index_px, height))
            local = area.translated(-x, 0)
            p.setClipRect(local)
            paint(p, local)
        finally:
            p.restore()

    def _paint_drop_mark(self, p: QPainter, height: int) -> None:
        """The drop position of a header drag (a 2 px accent line)."""
        press = self._press
        if press is None or press.part != "header" or press.mode != "reorder":
            return
        rect = None
        for v, _lg, x, w in self._columns():
            if v == press.target:
                rect = QRect(x + w - 1 if press.target > press.visual else x - 1, 0, 2, height)
                break
        if rect is not None:
            p.fillRect(rect, self._accent)

    def _traced(self, part: str, started_ns: int) -> None:
        self._controller.paint_trace.record(
            part, started_ns, (time.perf_counter_ns() - started_ns) / 1e6
        )

    # ================================================================== hit testing
    def _hit(self, pos: QPoint) -> tuple[str, int | None, int | None]:
        """``(area, row, visual column)`` under a point of the cells part: area ``"cells"``,
        ``"index"`` (the unpinned pseudo-column) or ``"none"``; row/column ``None`` past the
        data."""
        c = self._controller
        vw, vh = self._view_size
        x, y = pos.x(), pos.y()
        if x < 0 or y < 0 or x >= vw or y >= vh:
            return ("none", None, None)
        row = c.rows.item_at(y)
        shift = self._shift()
        if x < shift:
            return ("index", row, None)
        lay = c.layout
        content = c.cols.offset + x - shift
        v = lay.column_at(content) if lay.visual_count and 0 <= content < lay.total_px else None
        return ("cells", row, v)

    def _hit_clamped(self, pos: QPoint) -> tuple[int, int] | None:
        """The cell nearest to a point (drags past the edges)."""
        c = self._controller
        rows, lay = c.rows, c.layout
        if rows.count == 0 or lay.visual_count == 0:
            return None
        vw, vh = self._view_size
        y = min(max(pos.y(), 0), max(vh - 1, 0))
        row = min((rows.offset + y) // rows.item_px, rows.count - 1)
        shift = self._shift()
        x = min(max(pos.x(), shift), max(vw - 1, shift))
        content = min(max(c.cols.offset + x - shift, 0), max(lay.total_px - 1, 0))
        return row, lay.column_at(content)

    def _link_at(self, pos: QPoint, row: int, visual: int) -> tuple[int, int] | None:
        """``(row, logical)`` when ``pos`` is on the text of a LINK cell."""
        c = self._controller
        logical = c.layout.logical(visual)
        flags = c.cell_flags(row, logical)
        if flags is None or flags & STYLE_MASK != LINK:
            return None
        cells = c.column_cells(visual, logical, row, row + 1)
        text = cells.texts[0] if cells.texts else None
        rect = self.cell_rect(row, visual)
        if not text or rect is None:
            return None
        m = self._metrics
        width = min(char_cells(text), m.max_chars(rect.width())) * m.advance
        if cells.right:
            right = float(rect.x() + rect.width() - m.pad_px)
            left = right - width
        else:
            left = float(rect.x() + m.pad_px)
            right = left + width
        return (row, logical) if left <= pos.x() < right else None

    # ================================================================== keys
    def _takes_shortcut(self, event: QKeyEvent) -> bool:
        """Ctrl/Cmd(+Shift) navigation keys are grid keys while the cells have focus, though M2
        binds some as window shortcuts (go.up, go.target, file.open_target, view.collapse_all)
        [L4][V7]."""
        mods = event.modifiers() & _MODS
        return bool(mods & _CTRL) and not mods & (_ALT | _META) and event.key() in _NAV_KEYS

    def _key(self, event: QKeyEvent) -> bool:
        """The grid's key map (6.2); False for keys it does not use (they propagate)."""
        key = event.key()
        mods = event.modifiers() & _MODS
        if mods & (_ALT | _META):
            return False
        shift, ctrl = bool(mods & _SHIFT), bool(mods & _CTRL)
        if key in _NAV_KEYS:
            self._navigate(key, ctrl=ctrl, shift=shift)
            return True
        if key in (_K.Key_Return, _K.Key_Enter) and not ctrl:
            self._activate_current(follow=True)
            return True
        if key == _K.Key_Space and not ctrl:
            self._activate_current(follow=False)
            return True
        if key == _K.Key_Escape and not ctrl and not shift:
            return self._collapse()
        if key == _K.Key_Menu or (key == _K.Key_F10 and shift and not ctrl):
            self._context_current()
            return True
        if ctrl:
            return False
        text = event.text()
        if text in (".", ","):
            self.sliceStepRequested.emit(1 if text == "." else -1)
            return True
        if len(text) == 1 and (text.isdecimal() or text == "-"):
            self.gotoTyped.emit(text)
            return True
        return False

    def _navigate(self, key: int, *, ctrl: bool, shift: bool) -> None:
        c = self._controller
        rows, lay, sel = c.rows, c.layout, c.selection
        if rows.count == 0 or lay.visual_count == 0:
            return
        r = min(max(sel.current[0], 0), rows.count - 1)
        v = min(max(sel.current[1], 0), lay.visual_count - 1)
        jump = False
        if key == _K.Key_Up:
            r = key_step(rows, r, "home" if ctrl else "up")
            jump = ctrl
        elif key == _K.Key_Down:
            r = key_step(rows, r, "end" if ctrl else "down")
            jump = ctrl
        elif key == _K.Key_PageUp:
            r = key_step(rows, r, "pageup")
        elif key == _K.Key_PageDown:
            r = key_step(rows, r, "pagedown")
        elif key == _K.Key_Home:
            r = key_step(rows, r, "home")
            v = 0 if ctrl else v
            jump = True
        elif key == _K.Key_End:
            r = key_step(rows, r, "end")
            v = lay.visual_count - 1 if ctrl else v
            jump = True
        elif key == _K.Key_Left:
            v = 0 if ctrl else max(0, v - 1)
        elif key == _K.Key_Right:
            v = lay.visual_count - 1 if ctrl else min(lay.visual_count - 1, v + 1)
        rows.ensure_visible(r)
        self._ensure_col_visible(v)
        if jump:
            self._vwheel.reset()
        with self._changing():
            if shift:
                sel.shift_click(r, v)
            else:
                sel.click(r, v)
            self._scrolled(jump=jump)

    def _activate_current(self, *, follow: bool) -> None:
        """Return (``follow``): a link cell's reference is followed; otherwise (and for Space)
        a loaded cell's value is requested."""
        c = self._controller
        lay, sel = c.layout, c.selection
        r, v = sel.current
        if not (0 <= r < c.rows.count and 0 <= v < lay.visual_count):
            return
        logical = lay.logical(v)
        flags = c.cell_flags(r, logical)
        if flags is None:
            return
        if follow and flags & STYLE_MASK == LINK:
            ref = c.reference(r, logical)
            if ref is not None:
                self.referenceActivated.emit(ref)
                return
        self.valueRequested.emit((r, logical))

    def _collapse(self) -> bool:
        """Escape: the selection becomes the current cell; False when it already is."""
        before = self._snapshot()
        with self._changing():
            self._controller.selection.collapse()
        return self._snapshot() != before

    # ================================================================== context menus
    def _context_current(self) -> None:
        """The Menu key / Shift+F10: the menu of the current cell, at the cell."""
        c = self._controller
        lay = c.layout
        r, v = c.selection.current
        vp = self.cells.viewport()
        rect = self.cell_rect(r, v)
        at = rect.center() if rect is not None else vp.rect().center()
        row = r if 0 <= r < c.rows.count else None
        logical = lay.logical(v) if 0 <= v < lay.visual_count else None
        self.contextMenuRequested.emit((vp.mapToGlobal(at), row, logical, "cells"))

    def _context_cell(self, row: int, visual: int, global_pos: QPoint) -> None:
        c = self._controller
        sel = c.selection
        with self._changing():
            if sel.is_selected(row, visual):
                sel.current = (row, visual)
            else:
                sel.click(row, visual)
        self.contextMenuRequested.emit((global_pos, row, c.layout.logical(visual), "cells"))

    def _context_header(self, visual: int, global_pos: QPoint) -> None:
        c = self._controller
        sel = c.selection
        r = sel.current[0]
        with self._changing():
            if sel.is_selected(r, visual):
                sel.current = (r, visual)
            else:
                sel.select_cols(visual, visual)
                sel.anchor = sel.current = (r, visual)
        row = r if 0 <= r < c.rows.count else None
        self.contextMenuRequested.emit((global_pos, row, c.layout.logical(visual), "header"))

    def _context_index(self, row: int, global_pos: QPoint) -> None:
        c = self._controller
        lay, sel = c.layout, c.selection
        logical = None
        if lay.visual_count:
            v = min(max(sel.current[1], 0), lay.visual_count - 1)
            logical = lay.logical(v)
            with self._changing():
                if sel.is_selected(row, v):
                    sel.current = (row, v)
                else:
                    sel.select_rows(row, row)
                    sel.anchor = sel.current = (row, v)
        self.contextMenuRequested.emit((global_pos, row, logical, "index"))

    # ================================================================== mouse: cells
    def _cells_press(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        area, row, v = self._hit(pos)
        if area == "index":
            self._index_press(event, pos)
            return
        if area != "cells" or row is None or v is None:
            return
        button = event.button()
        if button == _RIGHT:
            self._context_cell(row, v, event.globalPosition().toPoint())
            return
        if button != _LEFT:
            return
        mods = event.modifiers()
        sel = self._controller.selection
        link = None
        with self._changing():
            if mods & _SHIFT:
                sel.shift_click(row, v)
            elif mods & _CTRL:
                sel.ctrl_click(row, v)
            else:
                link = self._link_at(pos, row, v)
                sel.click(row, v)
        self._press = _Press("cells", pos, link=link)
        self._drag_pos = pos

    def _cells_move(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        press = self._press
        if press is None or not event.buttons() & _LEFT:
            self._hover(pos)
            return
        self._drag_pos = pos
        if press.part == "index":
            self._index_drag(pos)
            return
        if press.part != "cells":
            return
        if press.link is not None:
            if (pos - press.pos).manhattanLength() < QApplication.startDragDistance():
                return
            press.link = None  # a drag starting on link text selects
        self._extend_drag(pos)

    def _cells_release(self, event: QMouseEvent) -> None:
        press = self._press
        self._end_press()
        if press is None or press.part != "cells" or event.button() != _LEFT:
            return
        if press.link is None or event.modifiers() & (_SHIFT | _CTRL):
            return
        pos = event.position().toPoint()
        if (pos - press.pos).manhattanLength() >= QApplication.startDragDistance():
            return
        area, row, v = self._hit(pos)
        if area != "cells" or row is None or v is None:
            return
        if self._link_at(pos, row, v) != press.link:
            return
        ref = self._controller.reference(*press.link)
        if ref is not None:
            self.referenceActivated.emit(ref)

    def _cells_double_click(self, event: QMouseEvent) -> None:
        self._end_press()
        if event.button() != _LEFT:
            return
        area, row, v = self._hit(event.position().toPoint())
        if area != "cells" or row is None or v is None:
            return
        c = self._controller
        if c.selection.current != (row, v):  # a double-click without its first press
            with self._changing():
                c.selection.click(row, v)
        logical = c.layout.logical(v)
        if c.cell_flags(row, logical) is not None:
            self.valueRequested.emit((row, logical))

    def _cells_leave(self) -> None:
        if self._press is None:
            self.cells.viewport().unsetCursor()

    def _hover(self, pos: QPoint) -> None:
        """The pointing hand over link text."""
        area, row, v = self._hit(pos)
        vp = self.cells.viewport()
        if area == "cells" and row is not None and v is not None and self._link_at(pos, row, v):
            vp.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            vp.unsetCursor()

    def _extend_drag(self, pos: QPoint) -> None:
        """Extend a selection drag to the cell nearest ``pos`` (cells coordinates)."""
        vw, vh = self._view_size
        outside = pos.x() < self._shift() or pos.y() < 0 or pos.x() >= vw or pos.y() >= vh
        if outside and not self._autoscroll.isActive():
            self._autoscroll.start()
        elif not outside:
            self._autoscroll.stop()
        cell = self._hit_clamped(pos)
        if cell is None:
            return
        with self._changing():
            self._controller.selection.drag(*cell)

    def _on_autoscroll(self) -> None:
        """While a drag is outside the cells: one row (and :data:`HSTEP_PX`) per tick."""
        try:
            press = self._press
            if press is None or press.part not in ("cells", "index"):
                self._autoscroll.stop()
                return
            c = self._controller
            pos = self._drag_pos
            vw, vh = self._view_size
            dy = -1 if pos.y() < 0 else (1 if pos.y() >= vh else 0)
            dx = 0
            if press.part == "cells":
                dx = -1 if pos.x() < self._shift() else (1 if pos.x() >= vw else 0)
            if dx == 0 and dy == 0:
                self._autoscroll.stop()
                return
            if dy:
                c.rows.set_offset(c.rows.offset + dy * c.rows.item_px)
            if dx:
                hx = self._h_axis()
                hx.set_offset(hx.offset + dx * HSTEP_PX)
            self._scrolled(jump=False)
            if press.part == "index":
                self._index_drag(pos)
            else:
                self._extend_drag(pos)
        except Exception:
            log_override_error(self, "_on_autoscroll")

    def _end_press(self) -> None:
        self._press = None
        self._autoscroll.stop()

    # ================================================================== mouse: other parts
    def _part_press(self, part: str, event: QMouseEvent) -> None:
        self.focus_cells()
        pos = event.position().toPoint()
        if part == "header":
            self._header_press(event, pos)
        elif part in ("index", "labels"):
            self._index_press(event, pos)
        elif part == "corner":
            self._corner_press(event)

    def _part_move(self, part: str, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        if part == "header":
            self._header_move(event, pos)
            return
        press = self._press
        if press is not None and press.part == "index" and event.buttons() & _LEFT:
            self._drag_pos = pos
            self._index_drag(pos)

    def _part_release(self, part: str, event: QMouseEvent) -> None:
        if part == "header":
            self._header_release(event, event.position().toPoint())
            return
        self._end_press()

    def _part_double_click(self, part: str, event: QMouseEvent) -> None:
        if part == "header" and event.button() == _LEFT:
            pos = event.position().toPoint()
            if not self._pinned and pos.x() < self._shift():
                return
            _v, edge = self._header_hit(pos.x())
            if edge is not None:
                self._end_press()
                self.fit_column(edge)

    def _corner_press(self, event: QMouseEvent) -> None:
        if event.button() == _RIGHT:
            self.contextMenuRequested.emit((event.globalPosition().toPoint(), None, None, "corner"))
            return
        if event.button() != _LEFT:
            return
        self._controller.select_all()  # the controller announces it; the view repaints
        self.cells.viewport().update()

    # ---------------------------------------------------------------- index (and row labels)
    def _index_press(self, event: QMouseEvent, pos: QPoint) -> None:
        c = self._controller
        row = c.rows.item_at(pos.y())
        if row is None:
            return
        if event.button() == _RIGHT:
            self._context_index(row, event.globalPosition().toPoint())
            return
        lay, sel = c.layout, c.selection
        if event.button() != _LEFT or lay.visual_count == 0:
            return
        v = min(max(sel.current[1], 0), lay.visual_count - 1)
        mods = event.modifiers()
        with self._changing():
            if mods & _SHIFT:
                sel.select_rows(sel.anchor[0], row)
                sel.current = (row, v)
            elif mods & _CTRL:
                sel.ranges = [*sel.ranges, CellRange(row, row + 1, 0, lay.visual_count)]
                sel.anchor = sel.current = (row, v)
            else:
                sel.select_rows(row, row)
                sel.anchor = sel.current = (row, v)
        self._press = _Press("index", pos, anchor_row=sel.anchor[0])
        self._drag_pos = pos

    def _index_drag(self, pos: QPoint) -> None:
        press = self._press
        c = self._controller
        rows, lay, sel = c.rows, c.layout, c.selection
        if press is None or rows.count == 0 or lay.visual_count == 0:
            return
        vh = self._view_size[1]
        outside = pos.y() < 0 or pos.y() >= vh
        if outside and not self._autoscroll.isActive():
            self._autoscroll.start()
        elif not outside:
            self._autoscroll.stop()
        y = min(max(pos.y(), 0), max(vh - 1, 0))
        row = min((rows.offset + y) // rows.item_px, rows.count - 1)
        v = min(max(sel.current[1], 0), lay.visual_count - 1)
        with self._changing():
            sel.select_rows(press.anchor_row, row)
            sel.current = (row, v)

    # ---------------------------------------------------------------- header
    def _header_hit(self, x: int) -> tuple[int | None, int | None]:
        """``(visual column under x, logical column whose right edge is within
        EDGE_GRAB_PX of x)``."""
        at = edge = None
        best = EDGE_GRAB_PX + 1
        for v, lg, cx, w in self._columns():
            if cx <= x < cx + w:
                at = v
            d = abs(x - (cx + w))
            if d < best:
                edge, best = lg, d
        return at, edge

    def _drop_target(self, x: int) -> int:
        c = self._controller
        lay = c.layout
        shift = self._shift()
        content = min(max(c.cols.offset + x - shift, 0), max(lay.total_px - 1, 0))
        return lay.column_at(content)

    def _header_press(self, event: QMouseEvent, pos: QPoint) -> None:
        if not self._pinned and pos.x() < self._shift():
            self._corner_press(event)  # the unpinned index's header is the corner
            return
        c = self._controller
        lay, sel = c.layout, c.selection
        at, edge = self._header_hit(pos.x())
        button = event.button()
        if button == _RIGHT:
            if at is not None:
                self._context_header(at, event.globalPosition().toPoint())
            return
        if button != _LEFT:
            return
        if edge is not None:
            self._press = _Press(
                "header", pos, mode="resize", logical=edge, start_w=lay.width(edge)
            )
            return
        if at is None:
            return
        r = sel.current[0]
        mods = event.modifiers()
        with self._changing():
            if mods & _SHIFT:
                sel.select_cols(sel.anchor[1], at)
                sel.current = (r, at)
            elif mods & _CTRL:
                if c.rows.count:
                    sel.ranges = [*sel.ranges, CellRange(0, c.rows.count, at, at + 1)]
                sel.anchor = sel.current = (r, at)
            else:
                sel.select_cols(at, at)
                sel.anchor = sel.current = (r, at)
        self._press = _Press("header", pos, mode="pending", visual=at, target=at)

    def _header_move(self, event: QMouseEvent, pos: QPoint) -> None:
        press = self._press
        if press is None or press.part != "header" or not event.buttons() & _LEFT:
            pseudo = not self._pinned and pos.x() < self._shift()
            _at, edge = self._header_hit(pos.x())
            if edge is not None and not pseudo:
                self.header.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.header.unsetCursor()
            return
        if press.mode == "resize":
            width = press.start_w + (pos.x() - press.pos.x())
            self._controller.layout.set_width(press.logical, width, user=True)
            self._columns_changed()
            return
        moved = abs(pos.x() - press.pos.x()) >= QApplication.startDragDistance()
        if press.mode == "pending" and moved:
            press.mode = "reorder"
        if press.mode == "reorder":
            target = self._drop_target(pos.x())
            if target != press.target:
                press.target = target
                self.header.update()

    def _header_release(self, event: QMouseEvent, pos: QPoint) -> None:
        press = self._press
        self._end_press()
        if press is None or press.part != "header" or event.button() != _LEFT:
            return
        if press.mode != "reorder":
            return
        target = self._drop_target(pos.x())
        self.header.update()
        if target == press.visual:
            return
        c = self._controller
        sel = c.selection
        with self._changing():
            c.layout.move(press.visual, target)
            r = sel.current[0]
            sel.select_cols(target, target)
            sel.anchor = sel.current = (r, target)
            self._ensure_col_visible(target)
            self._columns_changed()

    def _columns_changed(self) -> None:
        """The column layout changed (move, resize, hide, show, fit): the axes follow, the
        controller computes its tiles, everything repaints."""
        c = self._controller
        lay = c.layout
        c.cols.resize(count=lay.total_px)
        c.selection.set_extent(c.rows.count, lay.visual_count)
        self._sync_hx()
        self._bind_bars()
        self._shown = (c.rows.offset, self._h_axis().offset)
        self._update_all()
        c.viewport_changed(jump=True)
        self._settle.start()

    # ================================================================== tooltips
    def _cell_tooltip(self, pos: QPoint, global_pos: QPoint) -> None:
        area, row, v = self._hit(pos)
        text = None
        rect = QRect()
        if area == "cells" and row is not None and v is not None:
            text = self._controller.tooltip(row, self._controller.layout.logical(v))
            rect = self.cell_rect(row, v) or QRect()
        if text:
            QToolTip.showText(global_pos, text[:TOOLTIP_CHARS], self.cells.viewport(), rect)
        else:
            QToolTip.hideText()

    def _part_tooltip(self, part: str, pos: QPoint, global_pos: QPoint) -> None:
        text = None
        widget: QWidget = self.header
        if part == "header" and not (not self._pinned and pos.x() < self._shift()):
            at, _edge = self._header_hit(pos.x())
            if at is not None:
                text = self._header_tooltip(self._controller.layout.logical(at))
        elif part == "labels":
            widget = self.labels
            row = self._controller.rows.item_at(pos.y())
            labels = self._controller.row_labels(row, row + 1) if row is not None else None
            if labels is not None and labels.texts and labels.texts[0]:
                text = labels.texts[0]
        elif part == "corner":
            # the row labels' header: their spec's tooltip (an auxiliary coordinate's names it)
            widget = self.corner
            tooltip = getattr(self._controller, "row_scale_tooltip", None)
            text = tooltip() if tooltip is not None else None
        if text:
            QToolTip.showText(global_pos, text[:TOOLTIP_CHARS], widget)
        else:
            QToolTip.hideText()

    def _header_tooltip(self, logical: int) -> str:
        """The column's full name and its spec's tooltip (type, offsets, notes)."""
        line1, line2 = self._controller.header(logical)
        spec = self._column_spec(logical)
        parts = [line1] if line1 else []
        tip = spec.tooltip if spec is not None else ""
        if tip:
            if parts and tip.split("\n", 1)[0] == parts[0]:
                parts = []
            parts.append(tip)
        elif line2:
            parts.append(line2)
        return "\n".join(parts)

    # ================================================================== accessibility
    def _sync_a11y(self) -> None:
        """Move the accessible window to the viewport (3.8): the cells' updates are disabled
        around it, so the reset repaints nothing (``setAttribute``, never
        ``setUpdatesEnabled`` [V5])."""
        try:
            c = self._controller
            rows = c.rows
            first = rows.first_item if rows.count else 0
            per_view = self._view_size[1] // rows.item_px + 2
            nrows = max(0, min(per_view, rows.count - first))
            vp = self.cells.viewport()
            disabled = Qt.WidgetAttribute.WA_UpdatesDisabled
            vp.setAttribute(disabled, True)
            try:
                self._a11y.sync(first, nrows, self._columns())
            finally:
                vp.setAttribute(disabled, False)
        except Exception:
            log_override_error(self, "_sync_a11y")

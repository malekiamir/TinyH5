"""The data grid's painter: metrics, colours and the paint routines of every grid part (UI thread).

The grid is a painted composite (contract 4.4, design B with a ``QTableView`` shell for
accessibility [GR4][GR6][GR11]). Each part's ``paintEvent`` hands its ``QPainter`` and the
event's clip rectangle to one :class:`GridPainter` method; the painter reads texts through a
:class:`~tinyh5.services.gridgeom.CellSource` (the controller: tile store and text cache only,
never I/O, rule 0.13) and draws only what intersects the clip (rule 0.14), so the exposed strip of
a blit scroll and the rectangle of an arriving tile cost what they cover.

* :class:`GridMetrics`: the data font and its three variants, the character advance of the
  monospaced data font and the fixed row and header heights. Column widths are character counts
  times the advance (``.cell`` is the Qt-free :class:`~tinyh5.services.gridgeom.CellMetrics`), so
  no ``QFontMetrics`` call happens per column or per cell [RN24].
* :class:`GridPalette`: ``QColor`` objects of the theme tokens the grid paints with; no new token
  [RN7].
* :class:`GridPainter`: cells (background, zebra by logical row parity, selection, skeleton
  bars, text in one pass per style with one ``setPen`` each, column separators in one
  ``drawLines``, the current cell's ring), the pinned index, the row-label column, the header
  strip and the corner.

Text is drawn with ``QPainter.drawText(QPointF, str)`` at ``x + w - pad - n × advance`` (right)
or ``x + pad`` (left) in the monospaced data font: no ``QStaticText``, no item delegate and no
``QFontMetrics`` call per cell (rule 0.15) [GR5]. A text wider than its column is fitted by
:func:`fit_cell_text`: numbers (``F_NUM``) through ``cells.fit_number`` (scientific with fewer
digits, else ``#`` fill: numbers are never cut at the end, 5.1), every other text cut by
character cells with "…" (East Asian wide characters count 2). When the data font is not
monospaced (no monospaced face on the system) every text is measured with ``QFontMetricsF`` and
cut with ``elidedText`` instead (the slow path, logged once).

The 64-bit rule (0.12): rows, offsets and positions are Python ints; only coordinates inside the
widget (a few thousand pixels) reach Qt.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from PySide6.QtCore import QLineF, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen

from tinyh5.core.scrollmap import Axis
from tinyh5.services.cells import (
    ERROR,
    F_NUM,
    LINK,
    MUTED,
    NORMAL,
    SPECIAL,
    STYLE_MASK,
    WARN,
    char_cells,
    fit_number,
)
from tinyh5.services.gridgeom import CellMetrics, CellSource, ColumnCells, Selection64
from tinyh5.ui.theme.tokens import Palette, Space

__all__ = [
    "ELLIPSIS",
    "SKELETON_PX",
    "GridMetrics",
    "GridPainter",
    "GridPalette",
    "fit_cell_text",
]

log = logging.getLogger(__name__)

#: The mark of a cut text.
ELLIPSIS: Final = "…"
#: Height of a skeleton bar; its left inset is ``SKELETON_INSET_PX`` and its width half the cell.
SKELETON_PX: Final = 8
_SKELETON_INSET_PX: Final = 8
#: Width of the current cell's ring while the grid has focus (Space.FOCUS_WIDTH).
_RING_PX: Final = Space.FOCUS_WIDTH
#: Tolerance of the monospace check (advances are floats).
_MONO_EPS: Final = 0.01
#: The style byte's selected bit inside the painter's draw groups (above STYLE_MASK).
_SELECTED: Final = 0x100
#: Rows a row height must leave around the text line (one pixel above and below).
_ROW_TEXT_SLACK_PX: Final = 2
#: Row heights other than Space.ROW are multiples of this, so they stay whole device pixels at
#: 125 %, 150 % and 175 % (as 24 does) [GR7].
_ROW_QUANTUM_PX: Final = 8

_slow_path_logged = False


# ============================================================================== metrics
@dataclass(frozen=True, slots=True)
class GridMetrics:
    """Font metrics of the grid (UI thread; built once per data font).

    ``row_px`` is ``Space.ROW`` (24); only a data font whose line does not fit in it (about
    19 pt Menlo) gets taller rows, rounded up to a multiple of 8 so that rows stay whole device
    pixels at fractional scale factors [GR7]. ``header_px`` holds two lines plus ``Space.S1``.
    """

    font: QFont
    italic: QFont
    underline: QFont
    advance: float  #: horizontalAdvance("0") of the data font (7.22 px Menlo 11.5 pt)
    ascent: float
    line_px: float
    row_px: int  #: Space.ROW = 24
    header_px: int  #: 2 lines + Space.S1
    pad_px: int  #: Space.HALF
    monospaced: bool  #: "0", "W" and "i" have one advance

    @staticmethod
    def build(font: QFont) -> GridMetrics:
        """Metrics of ``font`` (one ``QFontMetricsF``; call it when the data font changes)."""
        base = QFont(font)
        italic = QFont(base)
        italic.setItalic(True)
        underline = QFont(base)
        underline.setUnderline(True)
        fm = QFontMetricsF(base)
        advance = fm.horizontalAdvance("0")
        widths = (advance, fm.horizontalAdvance("W"), fm.horizontalAdvance("i"))
        monospaced = advance > 0 and max(widths) - min(widths) <= _MONO_EPS
        line_px = fm.height()
        need = math.ceil(line_px) + _ROW_TEXT_SLACK_PX
        row_px = Space.ROW if need <= Space.ROW else -(-need // _ROW_QUANTUM_PX) * _ROW_QUANTUM_PX
        return GridMetrics(
            font=base,
            italic=italic,
            underline=underline,
            advance=advance if advance > 0 else 1.0,
            ascent=fm.ascent(),
            line_px=line_px,
            row_px=row_px,
            header_px=math.ceil(2 * line_px) + Space.S1,
            pad_px=Space.HALF,
            monospaced=monospaced,
        )

    @property
    def cell(self) -> CellMetrics:
        """The Qt-free part, for the controller's widths (``gridgeom.CellMetrics``)."""
        return CellMetrics(self.advance, self.row_px, self.header_px, self.pad_px)

    def width_for(self, chars: int) -> int:
        """Column width for ``chars`` character cells: ``ceil(chars × advance) + 16`` px."""
        return self.cell.width_for(chars)

    def max_chars(self, width_px: int) -> int:
        """Character cells a column of ``width_px`` shows (at least 1)."""
        return self.cell.max_chars(width_px)

    @property
    def text_top(self) -> float:
        """Baseline offset of a cell's text from the top of its row (vertically centred)."""
        return (self.row_px - self.line_px) / 2 + self.ascent


# ============================================================================== palette
@dataclass(frozen=True, slots=True)
class GridPalette:
    """``QColor`` objects of the theme tokens the grid paints with (contract 4.4.2)."""

    base: QColor
    alternate_base: QColor
    window: QColor
    text: QColor
    secondary_text: QColor
    accent_fg: QColor
    error: QColor
    warning: QColor
    skeleton: QColor
    border: QColor
    selection: QColor
    selection_text: QColor
    selection_inactive: QColor
    selection_inactive_text: QColor
    focus_ring: QColor

    @staticmethod
    def from_tokens(p: Palette) -> GridPalette:
        """The grid's colours of one theme palette."""
        return GridPalette(
            base=QColor(p.base),
            alternate_base=QColor(p.alternate_base),
            window=QColor(p.window),
            text=QColor(p.text),
            secondary_text=QColor(p.secondary_text),
            accent_fg=QColor(p.accent_fg),
            error=QColor(p.error),
            warning=QColor(p.warning),
            skeleton=QColor(p.skeleton),
            border=QColor(p.border),
            selection=QColor(p.selection),
            selection_text=QColor(p.selection_text),
            selection_inactive=QColor(p.selection_inactive),
            selection_inactive_text=QColor(p.selection_inactive_text),
            focus_ring=QColor(p.focus_ring),
        )


# ============================================================================== text fitting
def _cut(text: str, cells: int, max_chars: int) -> tuple[str, int]:
    """``text`` (``cells`` character cells) cut to at most ``max_chars`` cells, "…" included."""
    budget = max_chars - 1
    if budget <= 0:
        return ELLIPSIS, 1
    if text.isascii():
        return text[:budget] + ELLIPSIS, budget + 1
    used = 0
    for i, ch in enumerate(text):
        w = char_cells(ch)
        if used + w > budget:
            return text[:i] + ELLIPSIS, used + 1
        used += w
    return text, cells  # pragma: no cover - only reached when the text fits


def fit_cell_text(text: str, style: int, max_chars: int) -> tuple[str, int, bool]:
    """``(text as drawn, its character cells, cut)`` for a column showing ``max_chars`` cells.

    A text that fits is returned as it is. A number text (``style & F_NUM``) wider than the
    column becomes ``cells.fit_number(text, max_chars)`` (scientific with fewer digits, else
    ``#`` fill; never "…"); any other text is cut by character cells and ends in "…". ``cut``
    is True when the text changed: the tooltip and the popover then hold the exact value.
    """
    cells = len(text) if text.isascii() else char_cells(text)
    if cells <= max_chars:
        return text, cells, False
    if style & F_NUM:
        fitted = fit_number(text, max_chars)
        return fitted, len(fitted), True
    out, n = _cut(text, cells, max_chars)
    return out, n, True


def _in_spans(row: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(a <= row < b for a, b in spans)


# ============================================================================== painter
class GridPainter:
    """Paint routines of the grid's parts (UI thread). Every routine fills its ``clip`` first
    and draws only what intersects it; coordinates are those of the part being painted (the
    view translates the painter when it draws a part elsewhere, e.g. the unpinned index as a
    leading pseudo-column of the cells)."""

    def __init__(self, metrics: GridMetrics, palette: GridPalette) -> None:
        self._m = metrics
        self._pal = palette
        self._fm: QFontMetricsF | None = None
        self._style_pens: dict[int, QColor] = {}
        self._border_pen = QPen()
        self._set_metrics(metrics)
        self.set_palette(palette)

    # ------------------------------------------------------------------ configuration
    @property
    def metrics(self) -> GridMetrics:
        return self._m

    @property
    def palette(self) -> GridPalette:
        return self._pal

    def set_palette(self, palette: GridPalette) -> None:
        """New colours (theme change); the parts repaint on their own."""
        self._pal = palette
        self._style_pens = {
            NORMAL: palette.text,
            SPECIAL: palette.secondary_text,
            MUTED: palette.secondary_text,
            LINK: palette.accent_fg,
            ERROR: palette.error,
            WARN: palette.warning,
        }
        pen = QPen(palette.border)
        pen.setWidthF(1.0)
        self._border_pen = pen

    def set_metrics(self, metrics: GridMetrics) -> None:
        """New font metrics (data font change)."""
        self._set_metrics(metrics)

    def _set_metrics(self, metrics: GridMetrics) -> None:
        global _slow_path_logged  # noqa: PLW0603 - one log line per process
        self._m = metrics
        self._fm = None if metrics.monospaced else QFontMetricsF(metrics.font)
        if not metrics.monospaced and not _slow_path_logged:
            _slow_path_logged = True
            log.warning(
                "the data font %r is not monospaced: the grid measures every text it paints",
                metrics.font.family(),
            )

    # ------------------------------------------------------------------ helpers
    def _font(self, style: int) -> QFont:
        s = style & STYLE_MASK
        if s == SPECIAL:
            return self._m.italic
        if s == LINK:
            return self._m.underline
        return self._m.font

    def _pen(self, key: int, focused: bool) -> QColor:
        if key & _SELECTED:
            return self._pal.selection_text if focused else self._pal.selection_inactive_text
        return self._style_pens.get(key & STYLE_MASK, self._pal.text)

    def _row_span(self, clip: QRect, rows: Axis) -> tuple[int, int]:
        """``[r0, r1)``: the logical rows with a pixel inside ``clip``."""
        h = rows.item_px
        if rows.count <= 0 or h <= 0:
            return 0, 0
        top = max(0, clip.top())
        bottom = clip.bottom() + 1
        if bottom <= top:
            return 0, 0
        off = rows.offset
        r0 = (off + top) // h
        r1 = min(rows.count, -(-(off + bottom) // h))
        return (r0, r1) if r0 < r1 else (0, 0)

    def _place(self, text: str, style: int, x: int, w: int, right: bool) -> tuple[str, float]:
        """The text as drawn in a column at ``x`` of width ``w`` and its x position."""
        m = self._m
        fm = self._fm
        if fm is None:
            drawn, n, _cut = fit_cell_text(text, style, m.max_chars(w))
            return drawn, (x + w - m.pad_px - n * m.advance) if right else float(x + m.pad_px)
        # slow path: a proportional data font
        avail = max(0.0, w - 2.0 * m.pad_px)
        width = fm.horizontalAdvance(text)
        if width > avail:
            if style & F_NUM:
                text = fit_number(text, m.max_chars(w))
                width = fm.horizontalAdvance(text)
            if width > avail:
                text = fm.elidedText(text, Qt.TextElideMode.ElideRight, avail)
                width = fm.horizontalAdvance(text)
        return text, (x + w - m.pad_px - width) if right else float(x + m.pad_px)

    def _draw_groups(
        self,
        p: QPainter,
        groups: dict[int, list[tuple[float, float, str]]],
        focused: bool,
    ) -> None:
        """One ``setPen`` (and font) per style group, then its texts."""
        for key, items in groups.items():
            p.setPen(self._pen(key, focused))
            p.setFont(self._font(key))
            for tx, ty, t in items:
                p.drawText(QPointF(tx, ty), t)

    def _column_texts(  # noqa: PLR0917  (the hot path: positional on purpose)
        self,
        p: QPainter,
        cc: ColumnCells,
        x: int,
        w: int,
        y0: int,
        h: int,
        first_row: int,
        sel_spans: Sequence[tuple[int, int]] | None,
        groups: dict[int, list[tuple[float, float, str]]],
        *,
        direct: bool,
    ) -> None:
        """Skeleton bars of one column now; its texts into ``groups`` (NORMAL texts of
        unselected cells are drawn at once when ``direct``: the painter's pen and font are the
        NORMAL ones then). ``y0`` is the top of row ``first_row``, ``h`` the row height."""
        m = self._m
        texts = cc.texts
        styles: bytes | bytearray = cc.styles
        if len(styles) < len(texts):  # a short style array reads as NORMAL
            styles = bytes(styles) + bytes(len(texts) - len(styles))
        right = cc.right
        adv = m.advance
        base = (h - m.line_px) / 2 + m.ascent
        skel = self._pal.skeleton
        skel_dy = (h - SKELETON_PX) // 2
        skel_w = w // 2
        skel_x = x + _SKELETON_INSET_PX
        mc = m.max_chars(w)
        mono = self._fm is None
        xr = x + w - m.pad_px
        xl = float(x + m.pad_px)
        draw = p.drawText
        point = QPointF
        row = first_row - 1
        y = y0 - h
        for raw, st in zip(texts, styles, strict=False):
            row += 1
            y += h
            if raw is None:
                if skel_w > 0:
                    p.fillRect(skel_x, y + skel_dy, skel_w, SKELETON_PX, skel)
                continue
            if mono:
                t = raw
                n = len(t) if t.isascii() else char_cells(t)
                if n > mc:
                    t, n, _c = fit_cell_text(t, st, mc)
                tx = xr - n * adv if right else xl
            else:
                t, tx = self._place(raw, st, x, w, right)
            key = st & STYLE_MASK
            if sel_spans is not None and _in_spans(row, sel_spans):
                key |= _SELECTED
            if key == NORMAL and direct:
                draw(point(tx, y + base), t)
            else:
                groups.setdefault(key, []).append((tx, y + base, t))

    # ------------------------------------------------------------------ cells
    def paint_cells(  # noqa: PLR0917  (the signature is contract 4.4.2's)
        self,
        p: QPainter,
        clip: QRect,
        rows: Axis,
        columns: Sequence[tuple[int, int, int, int]],
        source: CellSource,
        selection: Selection64,
        focused: bool,
    ) -> None:
        """The cells part: ``columns`` are ``(visual, logical, x in view, width)`` of the visible
        columns (``ColumnLayout.visible``), ``rows`` the row axis, ``focused`` whether the grid
        has keyboard focus (selection and ring colours)."""
        pal = self._pal
        m = self._m
        p.fillRect(clip, pal.base)
        r0, r1 = self._row_span(clip, rows)
        if r0 >= r1:
            return
        left = clip.left()
        right = clip.right() + 1
        cols = [c for c in columns if c[3] > 0 and c[2] < right and c[2] + c[3] > left]
        if not cols:
            return
        h = rows.item_px
        off = rows.offset
        top = max(0, clip.top())
        bottom = clip.bottom() + 1
        x_lo = max(left, min(c[2] for c in cols))
        x_hi = min(right, max(c[2] + c[3] for c in cols))
        # zebra by logical row parity (decorative; odd rows)
        alt = pal.alternate_base
        for r in range(r0 | 1, r1, 2):
            p.fillRect(x_lo, r * h - off, x_hi - x_lo, h, alt)
        # selection fills
        visual = [c[0] for c in cols]
        geo = {c[0]: (c[2], c[3]) for c in cols}
        sel_by_col: dict[int, list[tuple[int, int]]] = {}
        ranges = selection.clipped(r0, r1, min(visual), max(visual) + 1)
        if ranges:
            fill = pal.selection if focused else pal.selection_inactive
            for g in ranges:
                xs = [geo[v] for v in range(g.c0, g.c1) if v in geo]
                if not xs:
                    continue
                xa = max(x_lo, min(x for x, _w in xs))
                xb = min(x_hi, max(x + w for x, w in xs))
                if xb > xa:
                    p.fillRect(xa, g.r0 * h - off, xb - xa, (g.r1 - g.r0) * h, fill)
                for v in range(g.c0, g.c1):
                    if v in geo:
                        sel_by_col.setdefault(v, []).append((g.r0, g.r1))
        # skeleton bars and texts: NORMAL unselected texts at once, the rest grouped per style
        p.setFont(m.font)
        p.setPen(pal.text)
        y0 = r0 * h - off
        groups: dict[int, list[tuple[float, float, str]]] = {}
        for v, lg, x, w in cols:
            cc = source.column_cells(v, lg, r0, r1)
            spans = sel_by_col.get(v)
            if cc.right:
                self._column_texts(p, cc, x, w, y0, h, r0, spans, groups, direct=True)
                continue
            # text columns: one clip rectangle per column (wide glyphs never spill over)
            own: dict[int, list[tuple[float, float, str]]] = {}
            self._column_texts(p, cc, x, w, y0, h, r0, spans, own, direct=False)
            if own:
                p.save()
                p.setClipRect(QRect(x, top, w, bottom - top), Qt.ClipOperation.IntersectClip)
                self._draw_groups(p, own, focused)
                p.restore()
        self._draw_groups(p, groups, focused)
        # column separators in one call
        data_bottom = min(bottom, rows.count * h - off)
        if data_bottom > top:
            p.setPen(self._border_pen)
            lines = [
                QLineF(x + w - 0.5, top, x + w - 0.5, data_bottom)
                for _v, _lg, x, w in cols
                if left <= x + w - 1 < right
            ]
            if lines:
                p.drawLines(lines)
        # the current cell's ring, inset by 1 px so that no neighbouring fill covers it
        cr, cv = selection.current
        if r0 <= cr < r1 and cv in geo:
            x, w = geo[cv]
            y = cr * h - off
            p.setBrush(Qt.BrushStyle.NoBrush)
            if focused:
                selected = selection.is_selected(cr, cv)
                ring = QPen(pal.selection_text if selected else pal.focus_ring)
                ring.setWidthF(float(_RING_PX))
                p.setPen(ring)
                p.drawRect(QRectF(x + 1, y + 1, w - 2, h - 2))
            else:
                ring = QPen(pal.secondary_text)
                ring.setWidthF(1.0)
                p.setPen(ring)
                p.drawRect(QRectF(x + 1.5, y + 1.5, w - 3, h - 3))

    # ------------------------------------------------------------------ index and labels
    def paint_index(self, p: QPainter, clip: QRect, rows: Axis, width: int) -> None:
        """The row numbers (``f"{row:,}"``, 64-bit) right-aligned in ``secondary_text`` over
        ``window``, with a border at the right edge of ``width``."""
        pal = self._pal
        m = self._m
        p.fillRect(clip, pal.window)
        r0, r1 = self._row_span(clip, rows)
        h = rows.item_px
        off = rows.offset
        if r0 < r1:
            p.setFont(m.font)
            p.setPen(pal.secondary_text)
            base = (h - m.line_px) / 2 + m.ascent
            for r in range(r0, r1):
                t, tx = self._place(f"{r:,}", F_NUM, 0, width, True)
                p.drawText(QPointF(tx, r * h - off + base), t)
        self._right_border(p, clip, width)

    def paint_row_labels(
        self, p: QPainter, clip: QRect, rows: Axis, width: int, source: CellSource
    ) -> None:
        """The row dimension's scale values (``CellSource.row_labels``) over ``window``;
        skeleton bars while their tile loads; a border at the right edge of ``width``."""
        pal = self._pal
        m = self._m
        p.fillRect(clip, pal.window)
        r0, r1 = self._row_span(clip, rows)
        if r0 < r1 and width > 0:
            labels = source.row_labels(r0, r1)
            if labels is not None:
                p.setFont(m.font)
                p.setPen(pal.text)
                groups: dict[int, list[tuple[float, float, str]]] = {}
                h = rows.item_px
                y0 = r0 * h - rows.offset
                self._column_texts(p, labels, 0, width, y0, h, r0, None, groups, direct=True)
                self._draw_groups(p, groups, True)
        self._right_border(p, clip, width)

    def _right_border(self, p: QPainter, clip: QRect, width: int) -> None:
        if clip.left() <= width - 1 <= clip.right():
            p.setPen(self._border_pen)
            p.drawLine(QLineF(width - 0.5, clip.top(), width - 0.5, clip.bottom() + 1))

    # ------------------------------------------------------------------ header and corner
    def _line_baselines(self) -> tuple[float, float]:
        m = self._m
        top = Space.S1 / 2
        return top + m.ascent, top + m.line_px + m.ascent

    def paint_header(
        self,
        p: QPainter,
        clip: QRect,
        columns: Sequence[tuple[int, int, int, int]],
        source: CellSource,
    ) -> None:
        """Two lines per column (contract 7 #9): line 1 (name, column index or scale value; a
        skeleton bar while its scale tile loads) in ``text``, line 2 (the type) in
        ``secondary_text``; both cut with "…" (the full text is in the header tooltip)."""
        pal = self._pal
        m = self._m
        p.fillRect(clip, pal.window)
        left = clip.left()
        right = clip.right() + 1
        cols = [c for c in columns if c[3] > 0 and c[2] < right and c[2] + c[3] > left]
        b1, b2 = self._line_baselines()
        lines: list[QLineF] = []
        firsts: list[tuple[float, float, str, int, int]] = []
        seconds: list[tuple[float, float, str, int, int]] = []
        skel_y = round(Space.S1 / 2 + (m.line_px - SKELETON_PX) / 2)
        for _v, lg, x, w in cols:
            line1, line2 = source.header(lg)
            if line1 is None:
                if w // 2 > 0:
                    p.fillRect(x + _SKELETON_INSET_PX, skel_y, w // 2, SKELETON_PX, pal.skeleton)
            elif line1:
                t, tx = self._place(line1, NORMAL, x, w, False)
                firsts.append((tx, b1, t, x, w))
            if line2:
                t, tx = self._place(line2, NORMAL, x, w, False)
                seconds.append((tx, b2, t, x, w))
            if left <= x + w - 1 < right:
                lines.append(QLineF(x + w - 0.5, 0, x + w - 0.5, m.header_px))
        p.setFont(m.font)
        for pen, items in ((pal.text, firsts), (pal.secondary_text, seconds)):
            if not items:
                continue
            p.setPen(pen)
            for tx, ty, t, x, w in items:
                if t.isascii():
                    p.drawText(QPointF(tx, ty), t)
                    continue
                p.save()
                p.setClipRect(QRect(x, 0, w, m.header_px), Qt.ClipOperation.IntersectClip)
                p.drawText(QPointF(tx, ty), t)
                p.restore()
        p.setPen(self._border_pen)
        y = m.header_px - 0.5
        lines.append(QLineF(left, y, right, y))
        p.drawLines(lines)

    def paint_corner(self, p: QPainter, clip: QRect, source: CellSource) -> None:
        """The corner above the index: ``CellSource.corner_text()`` (the row dimension's label)
        right-aligned on the header's first line in ``secondary_text``."""
        pal = self._pal
        m = self._m
        p.fillRect(clip, pal.window)
        width = p.window().width()
        text = source.corner_text()
        if text and width > 0:
            b1, _b2 = self._line_baselines()
            t, tx = self._place(text, NORMAL, 0, width, True)
            p.setFont(m.font)
            p.setPen(pal.secondary_text)
            p.drawText(QPointF(tx, b1), t)
        p.setPen(self._border_pen)
        y = m.header_px - 0.5
        p.drawLines(
            [
                QLineF(width - 0.5, clip.top(), width - 0.5, clip.bottom() + 1),
                QLineF(clip.left(), y, clip.right() + 1, y),
            ]
        )

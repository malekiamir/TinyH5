"""Loading placeholders: fixed-geometry skeleton bars, never a spinner.

A skeleton has the size of what it stands for, so nothing moves when the real content arrives
(fact T13: the badge cell rect stayed (160, 72, 170, 24) before and after arrival). The colour
is the ``skeleton`` token (1.20:1 light / 1.23:1 dark against ``base``: decorative, it never
carries text). UI thread only.
"""

from __future__ import annotations

from typing import Final

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space

#: Height of every skeleton bar (px); the tree uses 90x8 badge and 40x8 size bars.
BAR_HEIGHT: Final = 8
#: Bar widths of ``SkeletonRows`` as fractions of the row width, cycled: rows of different
#: lengths read as a list, not a block.
_ROW_FRACTIONS: Final = (0.62, 0.44, 0.71, 0.53, 0.66, 0.38, 0.58, 0.49)
#: Width of the short second bar of each ``SkeletonRows`` row (a badge or a size).
_DETAIL_WIDTH: Final = 40


def paint_skeleton_bar(painter: QPainter, rect: QRect, color: QColor) -> None:
    """Fill ``rect`` with a rounded bar in ``color``; the painter's state is left unchanged.

    An empty or invalid rect paints nothing. Cost is one antialiased rounded rect.
    """
    if rect.width() <= 0 or rect.height() <= 0:
        return
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        radius = min(float(Space.RADIUS), rect.height() / 2)
        painter.drawRoundedRect(QRectF(rect), radius, radius)
    finally:
        painter.restore()


def bar_rect(
    cell: QRect,
    width: int,
    *,
    height: int = BAR_HEIGHT,
    right: bool = False,
    inset: int = Space.HALF,
) -> QRect:
    """A ``width`` x ``height`` bar vertically centred in ``cell``, ``inset`` from its left edge
    (or right edge with ``right=True``), clamped to the cell so it never paints outside it."""
    avail = max(0, cell.width() - 2 * inset)
    w = max(0, min(width, avail))
    h = max(0, min(height, cell.height()))
    top = cell.top() + (cell.height() - h) // 2
    left = cell.right() + 1 - inset - w if right else cell.left() + inset
    return QRect(left, top, w, h)


class SkeletonRows(QWidget):
    """``rows`` placeholder rows of ``Space.ROW`` px: a long bar and a short one per row."""

    def __init__(
        self, rows: int = 6, *, theme: ThemeManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._rows = max(0, rows)
        self._theme = theme
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self._rows * Space.ROW)
        self.setAccessibleName("Loading")

    def rows(self) -> int:
        return self._rows

    def sizeHint(self) -> QSize:  # noqa: N802
        try:
            return QSize(15 * Space.ROW, self._rows * Space.ROW)
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize()

    def row_bars(self, row: int) -> tuple[QRect, QRect]:
        """The two bar rects of ``row`` at the current width (the geometry is deterministic)."""
        cell = QRect(0, row * Space.ROW, self.width(), Space.ROW)
        detail = bar_rect(cell, _DETAIL_WIDTH, right=True, inset=Space.S1)
        room = max(0, cell.width() - 3 * Space.S1 - detail.width())
        frac = _ROW_FRACTIONS[row % len(_ROW_FRACTIONS)]
        main = bar_rect(cell, int(room * frac), inset=Space.S1)
        return main, detail

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            color = QColor(self._theme.tokens.skeleton)
            painter = QPainter(self)
            try:
                clip = event.rect()
                first = max(0, clip.top() // Space.ROW)
                last = min(self._rows - 1, clip.bottom() // Space.ROW)
                for row in range(first, last + 1):
                    main, detail = self.row_bars(row)
                    paint_skeleton_bar(painter, main, color)
                    paint_skeleton_bar(painter, detail, color)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")

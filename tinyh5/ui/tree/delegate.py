"""Row painting for the object tree (contract 4.6). UI thread only.

The delegate paints every cell itself and never calls ``style.drawControl(CE_ItemViewItem)``:
with TinyStyle that path cost 5.98 ms per 30-row frame against 2.59 ms here [H6]. It reads a
row in one call (``FlatTreeModel.paint_info``) instead of one role lookup per element.

Column 0: zebra or selection fill, indentation of 16 px per level, clamped at 24 levels [T12]
and where the arrow, the icon and :data:`MIN_NAME_PX` of name still fit in the cell (at the
first-start 142 px Name column, rows below level 6 had no name left, review spec-05); a row
indented less than its level draws its depth number in the indentation. Then the expand arrow
(the error icon on failed rows), the kind icon and the name with the filter match drawn bold and
underlined (the match must survive a selected row's colours: weight and underline carry it, not
colour [C8]). Column 1: the badge (after the warning or error icon when the row has one), or a
90 x 8 px skeleton while it is unknown. Column 2: the size with tabular digits, or a 40 x 8 px
skeleton. Skeletons have the geometry of what they stand for, so nothing moves when the real
text arrives [T13]. MORE rows are accent-coloured and underlined (they act like links). Inside
a selected row, match spans and MORE text take the selection's text colour: accent_fg on
selection_inactive is 3.95:1 in the light theme (review ui-8). Colours come from the theme at
paint time.
"""

from __future__ import annotations

from typing import Final

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

from tinyh5.core.util import fmt_bytes
from tinyh5.services.types import Kind
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Palette, Space, Type
from tinyh5.ui.tree.model import (
    INDENT_PX,
    MAX_INDENT_LEVELS,
    SIZE_PENDING,
    FlatTreeModel,
    PaintInfo,
    RowState,
)
from tinyh5.ui.widgets.skeleton import bar_rect, paint_skeleton_bar

__all__ = [
    "BADGE_SKELETON_WIDTH",
    "MIN_NAME_PX",
    "SIZE_SKELETON_WIDTH",
    "TreeDelegate",
    "arrow_rect",
    "depth_label_rect",
    "depth_shown",
    "icon_rect",
    "indent_levels",
    "indent_px",
    "text_left",
]

#: Skeleton bars of the badge and size columns (px).
BADGE_SKELETON_WIDTH: Final = 90
SIZE_SKELETON_WIDTH: Final = 40
#: Left padding of the name column before the indentation (px).
_PAD: Final = Space.HALF
#: Name text a row keeps in its cell: deeper rows stop indenting before it is squeezed (px).
MIN_NAME_PX: Final = 5 * Space.S1
#: Width a row at level 0 uses in its name cell besides the name: padding, arrow, icon, gaps.
_ROW_CHROME: Final = _PAD + Space.ICON + Space.HALF + Space.ICON + Space.HALF + Space.HALF

_KIND_ICONS: Final[dict[int, str]] = {
    int(Kind.UNKNOWN): "warning",
    int(Kind.GROUP): "group",
    int(Kind.DATASET): "dataset",
    int(Kind.DATATYPE): "datatype",
    int(Kind.SOFT): "soft_link",
    int(Kind.EXTERNAL): "external_link",
    int(Kind.BROKEN): "broken_link",
    int(Kind.USER_LINK): "soft_link",
    int(Kind.CYCLE): "cycle",
    int(Kind.FILE): "file",
    int(Kind.FILE_ERROR): "file",  # in the error colour; the arrow slot has the error icon
    int(Kind.FILE_OPENING): "file",
    int(Kind.MORE_BEFORE): "more",
    int(Kind.MORE_AFTER): "more",
}
_MORE: Final = frozenset({int(Kind.MORE_BEFORE), int(Kind.MORE_AFTER)})


def _label_levels(level: int) -> int:
    """Indentation steps that hold the depth number of a row at ``level``: two give a 34 px
    label, and four digits measure 27-29 px in the small font (offscreen, 8 pt); five digits
    (34 px) get one step more."""
    return 2 if level < 10_000 else 3


def indent_levels(cell: QRect, level: int) -> int:
    """Indentation steps drawn for a row at ``level`` in its name ``cell``: ``level``, clamped
    at :data:`MAX_INDENT_LEVELS` [T12] and where the arrow, the icon and :data:`MIN_NAME_PX` of
    name still fit. A clamped row keeps enough indentation for its depth number."""
    level = max(level, 0)
    room = max(0, (cell.width() - _ROW_CHROME - MIN_NAME_PX) // INDENT_PX)
    shown = min(level, MAX_INDENT_LEVELS, room)
    if shown < level:
        shown = max(shown, min(level, _label_levels(level)))
    return shown


def depth_shown(cell: QRect, level: int) -> bool:
    """A row at ``level`` is indented less than its level in ``cell``: it draws its depth."""
    return indent_levels(cell, level) < level


def indent_px(cell: QRect, level: int) -> int:
    """Indentation of a row at ``level`` in its name ``cell`` (see :func:`indent_levels`)."""
    return indent_levels(cell, level) * INDENT_PX


def arrow_rect(cell: QRect, level: int) -> QRect:
    """Where the expand arrow of a row at ``level`` is drawn (and clicked) in its name cell."""
    x = cell.left() + _PAD + indent_px(cell, level)
    return QRect(x, cell.top() + (cell.height() - Space.ICON) // 2, Space.ICON, Space.ICON)


def icon_rect(cell: QRect, level: int) -> QRect:
    arrow = arrow_rect(cell, level)
    return QRect(arrow.right() + 1 + Space.HALF, arrow.top(), Space.ICON, Space.ICON)


def text_left(cell: QRect, level: int) -> int:
    return icon_rect(cell, level).right() + 1 + Space.HALF


def depth_label_rect(cell: QRect, level: int) -> QRect:
    """The indentation area left of the arrow, where a row indented less than its level draws
    its depth number (right-aligned against the arrow)."""
    arrow = arrow_rect(cell, level)
    return QRect(cell.left(), cell.top(), max(0, arrow.left() - cell.left() - 2), cell.height())


def _scaled(base: QFont, delta_pt: float) -> QFont:
    f = QFont(base)
    if f.pointSizeF() > 0:
        f.setPointSizeF(max(1.0, f.pointSizeF() + delta_pt))
    elif f.pixelSize() > 0:
        f.setPixelSize(max(1, f.pixelSize() + round(delta_pt * 4 / 3)))
    return f


class TreeDelegate(QStyledItemDelegate):
    """Paints the tree's rows from the model's ``paint_info`` (UI thread)."""

    def __init__(
        self,
        icons: IconSet,
        theme: ThemeManager,
        ui_font: QFont,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icons = icons
        self._theme = theme
        self.set_font(ui_font)

    def set_font(self, ui_font: QFont) -> None:
        """Fonts of names (and the bold match), badges and sizes."""
        self._font = QFont(ui_font)
        self._bold = QFont(ui_font)
        self._bold.setBold(True)
        self._bold.setUnderline(True)
        self._link = QFont(ui_font)
        self._link.setUnderline(True)
        self._small = _scaled(ui_font, Type.SMALL_DELTA)
        self._numeric = QFont(ui_font)
        self._numeric.setFeature(QFont.Tag("tnum"), 1)
        self._fm = QFontMetrics(self._font)
        #: measured once: ``averageCharWidth()`` costs 15 µs per call, twice an ``elidedText``
        self._avg_char = max(1, self._fm.averageCharWidth())
        self._fm_bold = QFontMetrics(self._bold)
        self._fm_small = QFontMetrics(self._small)
        self._fm_numeric = QFontMetrics(self._numeric)

    # ------------------------------------------------------------------ Qt overrides
    def sizeHint(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,  # noqa: ARG002  (uniform rows)
    ) -> QSize:
        try:
            width = option.rect.width()  # type: ignore[attr-defined]  # PySide6 stub gap
            return QSize(max(width, Space.S4), Space.ROW)
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(Space.S4, Space.ROW)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        try:
            model = index.model()
            if not isinstance(model, FlatTreeModel):
                return
            info = model.paint_info(index.row())
            if info is None:
                return
            painter.save()
            try:
                # A narrow Name column must not paint its indent, arrow and icon over the
                # Type column (seen in W3-A's screenshots).
                painter.setClipRect(option.rect, Qt.ClipOperation.IntersectClip)  # type: ignore[attr-defined]  # PySide6 stub gap
                self._paint(painter, option, index, info)
            finally:
                painter.restore()
        except Exception:
            log_override_error(self, "paint")

    # ------------------------------------------------------------------ painting
    def _paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
        info: PaintInfo,
    ) -> None:
        t: Palette = self._theme.tokens
        rect = QRect(option.rect)  # type: ignore[attr-defined]  # PySide6 stub gap
        view = option.widget  # type: ignore[attr-defined]  # PySide6 stub gap
        focused = view is not None and view.hasFocus()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)  # type: ignore[attr-defined]
        if selected:
            painter.fillRect(rect, QColor(t.selection if focused else t.selection_inactive))
        elif index.row() % 2:
            painter.fillRect(rect, QColor(t.alternate_base))
        if selected and focused:
            fg, fg2, icon_color = t.selection_text, t.selection_secondary_text, t.selection_text
        elif selected:
            fg, fg2, icon_color = t.selection_inactive_text, t.secondary_text, t.icon
        else:
            fg, fg2, icon_color = t.text, t.secondary_text, t.icon
        col = index.column()
        if col == 0:
            self._paint_name(
                painter, rect, info, t, fg, fg2, icon_color, selected and focused, selected
            )
        elif col == 1:
            self._paint_badge(painter, rect, info, t, fg2, selected and focused)
        else:
            self._paint_size(painter, rect, info, t, fg2)
        if focused and view.currentIndex().row() == index.row():
            self._paint_focus(painter, rect, col, model_columns=3, t=t, on_selection=selected)

    def _pixmap(self, painter: QPainter, name: str, color: str, target: QRect) -> None:
        dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
        painter.drawPixmap(target, self._icons.pixmap(name, color, target.size(), dpr))

    def _paint_name(  # noqa: PLR0917
        self,
        painter: QPainter,
        rect: QRect,
        info: PaintInfo,
        t: Palette,
        fg: str,
        fg2: str,
        icon_color: str,
        on_accent: bool,
        selected: bool,
    ) -> None:
        level = info.level
        if depth_shown(rect, level):
            painter.setFont(self._small)
            painter.setPen(QColor(fg2))
            painter.drawText(
                depth_label_rect(rect, level),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                str(level),
            )
        arrow = arrow_rect(rect, level)
        state = info.state
        if state == RowState.ERROR:
            self._pixmap(painter, "error", icon_color if on_accent else t.error, arrow)
        elif state == RowState.COLLAPSED:
            self._pixmap(painter, "chevron_right", icon_color, arrow)
        elif state in (RowState.EXPANDED, RowState.LOADING):
            color = icon_color if state == RowState.EXPANDED else fg2
            self._pixmap(painter, "chevron_down", color, arrow)
        kind = info.kind
        more = kind in _MORE
        icon_name = _KIND_ICONS.get(kind, "dataset")
        if kind == Kind.FILE_ERROR:
            kind_color = icon_color if on_accent else t.error
        elif more:
            kind_color = icon_color if on_accent else t.accent_fg
        else:
            kind_color = icon_color
        self._pixmap(painter, icon_name, kind_color, icon_rect(rect, level))
        left = text_left(rect, level)
        avail = rect.right() - Space.HALF - left + 1
        if avail <= 0:
            return
        text_rect = QRect(left, rect.top(), avail, rect.height())
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        # accent_fg is 3.95:1 on selection_inactive: a selected row draws link and match text
        # in its own text colour (underline and weight still mark them)
        accent = fg if selected else t.accent_fg
        # Measure only what can show: Qt lays the whole string out in elidedText and
        # horizontalAdvance (a row with a 1 MB name stalled 344-359 ms per paint, review).
        # Four times the characters of average width that fit is more than any text shows.
        cut = min(len(info.text), 4 * avail // self._avg_char + 2)
        text = info.text if cut == len(info.text) else info.text[:cut] + "…"
        if more:
            painter.setFont(self._link)
            painter.setPen(QColor(accent))
            painter.drawText(
                text_rect,
                flags,
                QFontMetrics(self._link).elidedText(text, Qt.TextElideMode.ElideRight, avail),
            )
            return
        match = info.match
        if match is None or not 0 <= match[0] < cut or match[1] <= 0:
            painter.setFont(self._font)
            painter.setPen(QColor(fg))
            painter.drawText(
                text_rect, flags, self._fm.elidedText(text, Qt.TextElideMode.ElideRight, avail)
            )
            return
        a, n = match
        n = min(n, cut - a)  # the cut ends the match too
        parts = (
            (text[:a], self._font, self._fm, fg),
            (text[a : a + n], self._bold, self._fm_bold, accent),
            (text[a + n :], self._font, self._fm, fg),
        )
        x = left
        remaining = avail
        for part, font, fm, color in parts:
            if not part or remaining <= 0:
                continue
            width = fm.horizontalAdvance(part)
            painter.setFont(font)
            painter.setPen(QColor(color))
            if width <= remaining:
                painter.drawText(QRect(x, rect.top(), width + 1, rect.height()), flags, part)
                x += width
                remaining -= width
            else:
                shown = fm.elidedText(part, Qt.TextElideMode.ElideRight, remaining)
                painter.drawText(QRect(x, rect.top(), remaining, rect.height()), flags, shown)
                remaining = 0

    def _paint_badge(  # noqa: PLR0917
        self,
        painter: QPainter,
        rect: QRect,
        info: PaintInfo,
        t: Palette,
        fg2: str,
        on_accent: bool,
    ) -> None:
        badge = info.badge
        if badge is None:
            paint_skeleton_bar(painter, bar_rect(rect, BADGE_SKELETON_WIDTH), QColor(t.skeleton))
            return
        if not badge:
            return
        left = rect.left() + Space.HALF
        if info.warning or info.error_icon:
            target = QRect(
                left, rect.top() + (rect.height() - Space.ICON) // 2, Space.ICON, Space.ICON
            )
            if info.error_icon:
                self._pixmap(painter, "error", fg2 if on_accent else t.error, target)
            else:
                self._pixmap(painter, "warning", fg2 if on_accent else t.warning, target)
            left = target.right() + 1 + Space.HALF
        avail = rect.right() - Space.HALF - left + 1
        if avail <= 0:
            return
        painter.setFont(self._small)
        painter.setPen(QColor(fg2))
        painter.drawText(
            QRect(left, rect.top(), avail, rect.height()),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            self._fm_small.elidedText(badge, Qt.TextElideMode.ElideRight, avail),
        )

    def _paint_size(
        self, painter: QPainter, rect: QRect, info: PaintInfo, t: Palette, fg2: str
    ) -> None:
        size = info.size
        if size == SIZE_PENDING or (info.badge is None and size < 0 and info.kind not in _MORE):
            paint_skeleton_bar(
                painter, bar_rect(rect, SIZE_SKELETON_WIDTH, right=True), QColor(t.skeleton)
            )
            return
        if size < 0:
            return
        avail = rect.width() - 2 * Space.HALF
        if avail <= 0:
            return
        painter.setFont(self._numeric)
        painter.setPen(QColor(fg2))
        painter.drawText(
            rect.adjusted(Space.HALF, 0, -Space.HALF, 0),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            self._fm_numeric.elidedText(fmt_bytes(size), Qt.TextElideMode.ElideLeft, avail),
        )

    def _paint_focus(
        self,
        painter: QPainter,
        rect: QRect,
        col: int,
        *,
        model_columns: int,
        t: Palette,
        on_selection: bool,
    ) -> None:
        """A 2 px ring around the current row while the view has focus (drawn per cell:
        top and bottom edges everywhere, the left edge in the first column and the right edge
        in the last) [H5]."""
        width = Space.FOCUS_WIDTH
        color = QColor(t.selection_text if on_selection else t.focus_ring)
        pen = QPen(color, width)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        painter.setPen(pen)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        inner = rect.adjusted(0, 1, 0, -1)
        top = inner.top()
        bottom = inner.bottom()
        left = inner.left() + (1 if col == 0 else 0)
        right = inner.right() - (1 if col == model_columns - 1 else 0)
        painter.drawLine(inner.left(), top, inner.right(), top)
        painter.drawLine(inner.left(), bottom, inner.right(), bottom)
        if col == 0:
            painter.drawLine(left, top, left, bottom)
        if col == model_columns - 1:
            painter.drawLine(right, top, right, bottom)

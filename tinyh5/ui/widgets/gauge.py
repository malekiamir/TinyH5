"""Status-bar memory gauge: used vs budget, live, with a per-account tooltip and popup.

``MemoryGauge`` paints a 96 x 8 px bar (``accent`` fill on a ``border`` track; ``warning``
above 90 % of the total; ``error`` while any account is over its limit) and the label
"312 MB / 2.0 GB" in the tabular-digit UI font in ``secondary_text``. Colour is never the only
cue: the warning and error states also draw the warning / error icon before the bar, and the
accessible description says the state in words. The gauge is focusable, paints the 2 px
``focus_ring`` itself, and opens :class:`MemoryPopup` (Account | Used | Limit | Peak) on click,
Enter, Return or Space. It receives snapshots only through ``set_snapshot`` (the status bar
connects ``BudgetBridge.changed`` to it [Q15]). UI thread only.
"""

from __future__ import annotations

import logging
from typing import Final, Literal

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFocusEvent,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.budget import BudgetSnapshot
from tinyh5.core.util import fmt_bytes
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_numeric_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.states import scaled_font
from tinyh5.ui.widgets.tasks import place_above

__all__ = [
    "ACCOUNT_LABELS",
    "BAR_HEIGHT",
    "BAR_WIDTH",
    "WARN_FRACTION",
    "GaugeLevel",
    "MemoryGauge",
    "MemoryPopup",
    "account_label",
    "gauge_label",
    "gauge_level",
    "gauge_tooltip",
]

log = logging.getLogger(__name__)

BAR_WIDTH: Final = 96
BAR_HEIGHT: Final = 8
#: Above this fraction of the total the bar turns ``warning``.
WARN_FRACTION: Final = 0.9
#: Human names of the budget accounts (``tinyh5.core.budget.ACCOUNTS``).
ACCOUNT_LABELS: Final[dict[str, str]] = {
    "block_cache": "block cache",
    "hdf5_caches": "HDF5 caches",
    "read_scratch": "read scratch",
    "plot_buffers": "plot buffers",
    "decoded_strings": "decoded strings",
    "worker": "worker",
}
_POPUP_COLUMNS: Final = ("Account", "Used", "Limit", "Peak")
#: Widest text one fmt_bytes value can take ("1023 MB"): the label width stays stable.
_WIDEST_VALUE: Final = "1023 MB"

GaugeLevel = Literal["normal", "warning", "error"]
_LEVEL_ROLE: Final[dict[GaugeLevel, str]] = {
    "normal": "accent",
    "warning": "warning",
    "error": "error",
}
_LEVEL_WORDS: Final[dict[GaugeLevel, str]] = {
    "normal": "",
    "warning": "almost full",
    "error": "over limit",
}


def account_label(name: str) -> str:
    return ACCOUNT_LABELS.get(name, name.replace("_", " "))


def gauge_level(snap: BudgetSnapshot) -> GaugeLevel:
    """``error`` while any account (or the total) is over its limit, ``warning`` above 90 % of
    the total, else ``normal``."""
    if snap.over_limit:
        return "error"
    if snap.total > 0 and snap.used > WARN_FRACTION * snap.total:
        return "warning"
    return "normal"


def gauge_label(snap: BudgetSnapshot) -> str:
    return f"{fmt_bytes(snap.used)} / {fmt_bytes(snap.total)}"


def gauge_tooltip(snap: BudgetSnapshot) -> str:
    """One line per account ("block cache 12 MB of 819 MB"), over-limit accounts marked."""
    lines = [f"Memory used: {gauge_label(snap)}"]
    for acc in snap.accounts:
        line = f"{account_label(acc.name)} {fmt_bytes(acc.used)} of {fmt_bytes(acc.limit)}"
        if acc.name in snap.over_limit:
            line += " (over limit)"
        lines.append(line)
    if "total" in snap.over_limit:
        lines.append("The total budget is exceeded.")
    return "\n".join(lines)


def _bar_fraction(snap: BudgetSnapshot) -> float:
    if snap.total <= 0:
        return 0.0
    return min(1.0, max(0.0, snap.used / snap.total))


class MemoryGauge(QWidget):
    """Bar + label; focusable; click/Enter opens the per-account popup. Thread: UI."""

    def __init__(self, theme: ThemeManager, icons: IconSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._icons = icons
        self._snap: BudgetSnapshot | None = None
        self._label = "–"
        self._level: GaugeLevel = "normal"
        self._popup: MemoryPopup | None = None
        self._font = scaled_font(ui_numeric_font(), Type.SMALL_DELTA)
        self._label_width = QFontMetrics(self._font).horizontalAdvance(self._label)
        self.setObjectName("memoryGauge")
        self.setAccessibleName("Memory used")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    # ------------------------------------------------------------------ API
    def set_snapshot(self, snap: BudgetSnapshot) -> None:
        """Show ``snap`` (UI thread; the status bar connects ``BudgetBridge.changed``)."""
        try:
            first = self._snap is None
            old_total = self._snap.total if self._snap is not None else None
            self._snap = snap
            self._label = gauge_label(snap)
            self._level = gauge_level(snap)
            if first or snap.total != old_total:
                fm = QFontMetrics(self._font)
                widest = f"{_WIDEST_VALUE} / {fmt_bytes(snap.total)}"
                self._label_width = max(
                    fm.horizontalAdvance(widest), fm.horizontalAdvance(self._label)
                )
                self.updateGeometry()
            words = _LEVEL_WORDS[self._level]
            self.setAccessibleDescription(f"{self._label}, {words}" if words else self._label)
            self.setToolTip(gauge_tooltip(snap))
            if self._popup is not None and self._popup.isVisible():
                self._popup.set_snapshot(snap)
            self.update()
        except Exception:
            log.exception("updating the memory gauge failed")

    def snapshot(self) -> BudgetSnapshot | None:
        return self._snap

    def label_text(self) -> str:
        return self._label

    def level(self) -> GaugeLevel:
        return self._level

    def bar_rect(self) -> QRect:
        """Where the 96 x 8 px track is painted (widget coordinates)."""
        x = Space.HALF + Space.ICON + Space.HALF
        y = (self.height() - BAR_HEIGHT) // 2
        return QRect(x, y, BAR_WIDTH, BAR_HEIGHT)

    def fill_color(self) -> str:
        """The bar's fill colour now (token value)."""
        color: str = getattr(self._theme.tokens, _LEVEL_ROLE[self._level])
        return color

    def show_details(self) -> None:
        """Open the per-account popup above the gauge (``view.memory`` also calls this)."""
        try:
            if self._popup is None:
                self._popup = MemoryPopup(self._theme, self)
            if self._snap is not None:
                self._popup.set_snapshot(self._snap)
            self._popup.open_at(self)
        except Exception:
            log.exception("opening the memory popup failed")

    def details_popup(self) -> MemoryPopup | None:
        return self._popup

    # ------------------------------------------------------------------ Qt overrides
    def sizeHint(self) -> QSize:  # noqa: N802
        try:
            fm = QFontMetrics(self._font)
            width = (
                Space.HALF
                + Space.ICON
                + Space.HALF
                + BAR_WIDTH
                + Space.S1
                + self._label_width
                + Space.HALF
            )
            return QSize(width, max(Space.CONTROL, fm.height() + Space.HALF))
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(BAR_WIDTH, Space.CONTROL)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                bar = self.bar_rect()
                if self._level != "normal":
                    icon = "error" if self._level == "error" else "warning"
                    size = QSize(Space.ICON, Space.ICON)
                    pm = self._icons.pixmap(icon, self.fill_color(), size, self.devicePixelRatioF())
                    painter.drawPixmap(Space.HALF, (self.height() - Space.ICON) // 2, pm)
                radius = BAR_HEIGHT / 2
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(tokens.border))
                painter.drawRoundedRect(QRectF(bar), radius, radius)
                fraction = _bar_fraction(self._snap) if self._snap is not None else 0.0
                fill_w = round(BAR_WIDTH * fraction)
                if fill_w > 0:
                    painter.setBrush(QColor(self.fill_color()))
                    fill = QRectF(bar.left(), bar.top(), max(fill_w, BAR_HEIGHT), BAR_HEIGHT)
                    painter.drawRoundedRect(fill, radius, radius)
                painter.setFont(self._font)
                painter.setPen(QColor(tokens.secondary_text))
                text_rect = QRect(
                    bar.right() + 1 + Space.S1, 0, self._label_width + Space.HALF, self.height()
                )
                painter.drawText(
                    text_rect,
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    self._label,
                )
                if self.hasFocus():
                    pen = QPen(QColor(tokens.focus_ring), Space.FOCUS_WIDTH)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    half = Space.FOCUS_WIDTH / 2
                    ring = QRectF(self.rect()).adjusted(half, half, -half, -half)
                    painter.drawRoundedRect(ring, Space.RADIUS, Space.RADIUS)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            if event.button() == Qt.MouseButton.LeftButton:
                event.accept()
                self.show_details()
                return
        except Exception:
            log_override_error(self, "mousePressEvent")
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                event.accept()
                self.show_details()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.update()


class MemoryPopup(QFrame):
    """``Qt.Popup`` table Account | Used | Limit | Peak, plus a Total row; live while open;
    Escape closes it. Thread: UI."""

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self._theme = theme
        self.setObjectName("memoryPopup")
        self.setAccessibleName("Memory details")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        font = ui_numeric_font()
        title = QLabel("Memory budget", self)
        title.setFont(scaled_font(font, Type.BODY_DELTA))
        title.setTextFormat(Qt.TextFormat.PlainText)
        self._title = title
        self._note = QLabel(self)
        self._note.setTextFormat(Qt.TextFormat.PlainText)
        self._note.setWordWrap(True)
        self._note.hide()
        table = QTableWidget(0, len(_POPUP_COLUMNS), self)
        table.setHorizontalHeaderLabels(list(_POPUP_COLUMNS))
        table.setAccessibleName("Memory accounts")
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setFont(font)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(Space.ROW)
        header = table.horizontalHeader()
        header.setAccessibleName("Memory account columns")
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._table = table
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
        layout.setSpacing(Space.HALF)
        layout.addWidget(title)
        layout.addWidget(table)
        layout.addWidget(self._note)

    def table(self) -> QTableWidget:
        return self._table

    def set_snapshot(self, snap: BudgetSnapshot) -> None:
        tokens = self._theme.tokens
        table = self._table
        rows = [
            (account_label(a.name), a.used, a.limit, a.peak, a.name in snap.over_limit)
            for a in snap.accounts
        ]
        table.setRowCount(len(rows) + 1)
        numeric = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for r, (name, used, lim, peak, over) in enumerate(rows):
            cells = (
                f"{name} (over limit)" if over else name,
                fmt_bytes(used),
                fmt_bytes(lim),
                fmt_bytes(peak),
            )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(numeric)
                if over:
                    item.setForeground(QBrush(QColor(tokens.error)))
                table.setItem(r, c, item)
        total_over = "total" in snap.over_limit
        total_cells = (
            "Total (over limit)" if total_over else "Total",
            fmt_bytes(snap.used),
            fmt_bytes(snap.total),
            "",
        )
        for c, text in enumerate(total_cells):
            item = QTableWidgetItem(text)
            if c:
                item.setTextAlignment(numeric)
            bold = QFont(table.font())
            bold.setBold(True)
            item.setFont(bold)
            if total_over:
                item.setForeground(QBrush(QColor(tokens.error)))
            table.setItem(len(rows), c, item)
        if snap.over_limit:
            self._note.setText(
                "An account over its limit borrowed free memory from the total budget."
            )
            self._note.show()
        else:
            self._note.hide()
        table.resizeColumnsToContents()
        frame = 2 * table.frameWidth()
        width = table.horizontalHeader().length() + frame
        height = table.horizontalHeader().height() + table.verticalHeader().length() + frame
        table.setFixedSize(width, height)
        self.adjustSize()

    def open_at(self, anchor: QWidget) -> None:
        """Show above ``anchor`` (the status bar sits at the bottom), kept on its screen."""
        self.adjustSize()
        place_above(self, anchor)
        self.show()
        self._table.setFocus(Qt.FocusReason.PopupFocusReason)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() == Qt.Key.Key_Escape:
                event.accept()
                self.close()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

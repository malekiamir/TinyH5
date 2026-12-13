"""``LogicalScrollBar``: the grid's 64-bit scroll bars, painted by hand (UI thread).

A ``QScrollBar`` holds an ``int`` range and value, which wrap above 2**31 - 1 (rule 0.12): at
24 px rows a Qt scroll range ends at 89,478,485 rows [GR1]. This bar holds no range at all. It
paints a groove and a proportional thumb over a :class:`~tinyh5.core.scrollmap.Axis` (the
controller's row axis, or its column axis in content pixels) and maps the mouse through
``core.scrollmap`` with exact integer arithmetic [GR2]:

* a press on the thumb records where it was grabbed and changes nothing;
* each motion of a grabbed thumb calls ``drag_to(round(pos - grab), travel, axis)``, which sets the
  axis to the nearest item start (the end of the track is the last item, fully visible, exactly)
  and emits :attr:`LogicalScrollBar.moved` when the offset changed;
* a press in the groove pages towards the click, and keeps paging (after 500 ms, every 50 ms,
  like ``QScrollBar``) while the button is held and the thumb has not reached the pointer.

The bar never takes focus (keyboard users scroll with the grid's keys) and passes wheel events
on to its parent, the grid. Its accessible name is "Rows" or "Columns"; the panel puts the
position line ("Row 1,234 of 0–9,999,999,999") into its accessible description
(:meth:`LogicalScrollBar.set_position_text`). Colours: the groove in ``window``, the thumb in
``control_border`` and in ``accent`` while it is dragged (both 3:1 on ``window`` [H7]).
"""

from __future__ import annotations

from typing import Final

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QHideEvent, QMouseEvent, QPainter, QPaintEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QSizePolicy, QWidget

from tinyh5.core.scrollmap import (
    MIN_THUMB_PX,
    Axis,
    drag_to,
    offset_to_thumb,
    thumb_length,
    thumb_travel,
)
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Palette

__all__ = ["PAGE_REPEAT_DELAY_MS", "PAGE_REPEAT_MS", "SCROLLBAR_PX", "LogicalScrollBar"]

#: Thickness of the bar.
SCROLLBAR_PX: Final = 12
#: Auto-repeat of a held press in the groove (QScrollBar's: about 500 ms, then 50 ms [UX12]).
PAGE_REPEAT_DELAY_MS: Final = 500
PAGE_REPEAT_MS: Final = 50
#: Inset of the thumb from the bar's long edges and its corner radius.
_THUMB_INSET_PX: Final = 3
_THUMB_RADIUS: Final = 3.0


class LogicalScrollBar(QWidget):
    """A painted scroll bar over a 64-bit :class:`Axis` (objectName ``gridVBar`` /
    ``gridHBar``). ``moved`` carries the new offset (a Python int) after a thumb drag or a page
    click; the axis has been set to it already. UI thread."""

    moved = Signal(object)  # new offset (Python int): thumb drag or page click

    def __init__(
        self,
        axis: Axis,
        orientation: Qt.Orientation,
        theme: ThemeManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._axis = axis
        self._vertical = orientation == Qt.Orientation.Vertical
        self._theme = theme
        self._tokens: Palette | None = None
        self._groove = QColor()
        self._thumb = QColor()
        self._thumb_pressed = QColor()
        self._grab: float | None = None  # pointer offset inside the thumb while dragging
        self._page_dir = 0  # +1 / -1 while a groove press repeats
        self._page_at = 0.0  # where the groove press is, along the bar
        self._repeat = QTimer(self)
        self._repeat.setSingleShot(True)
        self._repeat.timeout.connect(self._on_repeat)
        self.setObjectName("gridVBar" if self._vertical else "gridHBar")
        self.setAccessibleName("Rows" if self._vertical else "Columns")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        if self._vertical:
            self.setFixedWidth(SCROLLBAR_PX)
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        else:
            self.setFixedHeight(SCROLLBAR_PX)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        theme.changed.connect(self._on_theme)

    # ------------------------------------------------------------------ public API
    @property
    def axis(self) -> Axis:
        return self._axis

    def set_axis(self, axis: Axis) -> None:
        """Show another axis (a new dataset or new dimensions); a drag in progress ends."""
        self._axis = axis
        self._end_press()
        self.update()

    def sync(self) -> None:
        """Repaint after the axis offset (or count, or view length) changed elsewhere."""
        self.update()

    def set_position_text(self, text: str) -> None:
        """The accessible description, e.g. ``"Row 1,234 of 0–9,999,999,999"``."""
        if text != self.accessibleDescription():
            self.setAccessibleDescription(text)

    @property
    def pressed(self) -> bool:
        """True while the thumb is being dragged."""
        return self._grab is not None

    def groove_px(self) -> int:
        """Length of the groove along the bar (the widget's length)."""
        return self.height() if self._vertical else self.width()

    def thumb_rect(self) -> QRectF:
        """The thumb's rectangle in widget coordinates (empty when nothing scrolls)."""
        groove = self.groove_px()
        axis = self._axis
        if axis.max_offset == 0 or groove <= 0:
            return QRectF()
        length = thumb_length(groove, axis)
        start = offset_to_thumb(axis, thumb_travel(groove, axis))
        if self._vertical:
            return QRectF(0.0, start, float(self.width()), float(length))
        return QRectF(start, 0.0, float(length), float(self.height()))

    def sizeHint(self) -> QSize:  # noqa: N802
        return (
            QSize(SCROLLBAR_PX, 4 * MIN_THUMB_PX)
            if self._vertical
            else QSize(4 * MIN_THUMB_PX, SCROLLBAR_PX)
        )

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(SCROLLBAR_PX, SCROLLBAR_PX)

    # ------------------------------------------------------------------ painting
    def _colors(self) -> None:
        tokens = self._theme.tokens
        if tokens is self._tokens:
            return
        self._tokens = tokens
        self._groove = QColor(tokens.window)
        self._thumb = QColor(tokens.control_border)
        self._thumb_pressed = QColor(tokens.accent)

    def _on_theme(self, _palette: object) -> None:
        try:
            self._tokens = None
            self.update()
        except Exception:
            log_override_error(self, "_on_theme")

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            self._colors()
            p = QPainter(self)
            try:
                p.fillRect(event.rect(), self._groove)
                rect = self.thumb_rect()
                if rect.isEmpty():
                    return
                inset = float(_THUMB_INSET_PX)
                if self._vertical:
                    rect.adjust(inset, 0.0, -inset, 0.0)
                else:
                    rect.adjust(0.0, inset, 0.0, -inset)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self._thumb_pressed if self._grab is not None else self._thumb)
                p.drawRoundedRect(rect, _THUMB_RADIUS, _THUMB_RADIUS)
            finally:
                p.end()
        except Exception:
            log_override_error(self, "paintEvent")

    # ------------------------------------------------------------------ mouse
    def _along(self, event: QMouseEvent) -> float:
        pos = event.position()
        return pos.y() if self._vertical else pos.x()

    def _page(self, direction: int) -> bool:
        """Scroll one page in ``direction``; True if the offset changed (``moved`` emitted)."""
        axis = self._axis
        old = axis.offset
        step = axis.page_items * axis.item_px
        new = axis.set_offset(old + direction * step)
        if new == old:
            return False
        self.update()
        self.moved.emit(new)
        return True

    def _thumb_span(self) -> tuple[float, float]:
        rect = self.thumb_rect()
        if self._vertical:
            return rect.top(), rect.top() + rect.height()
        return rect.left(), rect.left() + rect.width()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            event.accept()  # never handed on to the grid (it would select cells)
            if event.button() != Qt.MouseButton.LeftButton or self._axis.max_offset == 0:
                return
            at = self._along(event)
            start, end = self._thumb_span()
            if start <= at < end:
                self._grab = at - start  # a press alone moves nothing [GR2]
                self.update()
                return
            self._page_dir = 1 if at >= end else -1
            self._page_at = at
            self._page(self._page_dir)
            self._repeat.start(PAGE_REPEAT_DELAY_MS)
        except Exception:
            log_override_error(self, "mousePressEvent")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            event.accept()
            if self._grab is None:
                if self._page_dir:
                    self._page_at = self._along(event)
                return
            axis = self._axis
            old = axis.offset
            travel = thumb_travel(self.groove_px(), axis)
            new = drag_to(round(self._along(event) - self._grab), travel, axis)
            if new != old:
                self.update()
                self.moved.emit(new)
        except Exception:
            log_override_error(self, "mouseMoveEvent")

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            if event.button() == Qt.MouseButton.LeftButton:
                self._end_press()
                self.update()
            event.accept()
        except Exception:
            log_override_error(self, "mouseReleaseEvent")

    def _end_press(self) -> None:
        self._grab = None
        self._page_dir = 0
        self._repeat.stop()

    def _on_repeat(self) -> None:
        """A held groove press: page again until the thumb reaches the pointer."""
        try:
            if not self._page_dir:
                return
            start, end = self._thumb_span()
            beyond = self._page_at >= end if self._page_dir > 0 else self._page_at < start
            if beyond and self._page(self._page_dir):
                self._repeat.start(PAGE_REPEAT_MS)
        except Exception:
            log_override_error(self, "_on_repeat")

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Handed to the grid (the nearest ancestor that accepts it), which scrolls. Sent
        explicitly: Qt propagates only spontaneous wheel events to parents."""
        try:
            parent = self.parentWidget()
            while parent is not None:
                fwd = QWheelEvent(
                    self.mapTo(parent, event.position()),
                    event.globalPosition(),
                    event.pixelDelta(),
                    event.angleDelta(),
                    event.buttons(),
                    event.modifiers(),
                    event.phase(),
                    event.inverted(),
                )
                fwd.setAccepted(False)
                QApplication.sendEvent(parent, fwd)
                if fwd.isAccepted() or parent.isWindow():
                    break
                parent = parent.parentWidget()
            event.accept()
        except Exception:
            log_override_error(self, "wheelEvent")

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        try:
            self._end_press()
            super().hideEvent(event)
        except Exception:
            log_override_error(self, "hideEvent")

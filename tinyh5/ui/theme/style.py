"""Fusion plus WCAG-visible control boundaries and focus ring.

Fusion draws control outlines from Window.darker(140) (qfusionstyle_p_p.h, ``outline()``),
which measures 2.01:1 on the light window and 1.12-1.79:1 on the dark one, and its focus
indicator is a 1 px Highlight.darker(125) line at alpha 80/255 (qfusionstyle.cpp:688-707),
1.55-1.87:1. This proxy keeps Fusion's geometry and overdraws a 1 px ``control_border``
outline (3:1 or more) and, for keyboard focus, a 2 px ``focus_ring``.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QProxyStyle, QStyle, QStyleFactory, QStyleOptionTab

from .tokens import LIGHT, Palette, Space

# Measured cost of this proxy (probe-theme/paint_cost_offscreen_1x.json): the Python draw*
# overrides add about 3 us per call. Item views must paint rows in their delegates (no
# style.drawControl(CE_ItemViewItem) per cell): 2.6 ms per 30-row tree frame instead of 6.9 ms.

_PE = QStyle.PrimitiveElement
_CE = QStyle.ControlElement
_CC = QStyle.ComplexControl
_S = QStyle.StateFlag


class TinyStyle(QProxyStyle):
    def __init__(self) -> None:
        super().__init__(QStyleFactory.create("Fusion"))
        self.tokens: Palette = LIGHT

    # -- helpers -----------------------------------------------------------------------------
    def _stroke(self, painter: QPainter, rect, color: str, width: float, radius: float) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(color), width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        half = width / 2
        painter.drawRoundedRect(QRectF(rect).adjusted(half, half, -half, -half), radius, radius)
        painter.restore()

    def _ring(
        self, painter: QPainter, rect, radius: float = Space.RADIUS, color: str | None = None
    ) -> None:
        self._stroke(painter, rect, color or self.tokens.focus_ring, Space.FOCUS_WIDTH, radius)

    def _outline(self, painter: QPainter, rect, option, radius: float = 2) -> None:
        enabled = bool(option.state & _S.State_Enabled)
        color = self.tokens.control_border if enabled else self.tokens.border
        self._stroke(painter, rect, color, 1, radius)

    @staticmethod
    def _kbd_focus(option) -> bool:
        return bool(option.state & _S.State_HasFocus) and bool(
            option.state & _S.State_KeyboardFocusChange
        )

    # -- overrides ---------------------------------------------------------------------------
    def drawPrimitive(self, element, option, painter, widget=None) -> None:  # noqa: N802
        state = option.state
        if element == _PE.PE_FrameFocusRect:
            if state & _S.State_KeyboardFocusChange:
                # On a selected item the accent ring would vanish into the accent fill (1:1 in
                # light): draw it in the selection text colour instead (4.94:1 on the accent).
                color = self.tokens.selection_text if state & _S.State_Selected else None
                self._ring(painter, option.rect, radius=2, color=color)
            return
        super().drawPrimitive(element, option, painter, widget)
        if element == _PE.PE_FrameLineEdit:
            self._outline(painter, option.rect, option)
            if state & _S.State_HasFocus:
                self._ring(painter, option.rect)
        elif element == _PE.PE_PanelButtonCommand:
            if not (state & _S.State_Sunken and widget is None):
                self._outline(painter, option.rect.adjusted(0, 1, 0, 0), option)
            if self._kbd_focus(option):
                self._ring(painter, option.rect)
        elif element == _PE.PE_PanelButtonTool and self._kbd_focus(option):
            self._ring(painter, option.rect)
        elif element == _PE.PE_IndicatorCheckBox:
            self._outline(painter, option.rect, option, radius=1)
            if self._kbd_focus(option):
                self._ring(painter, option.rect.adjusted(-2, -2, 2, 2), radius=3)

    def drawComplexControl(self, control, option, painter, widget=None) -> None:  # noqa: N802
        super().drawComplexControl(control, option, painter, widget)
        if control == _CC.CC_ComboBox:
            self._outline(painter, option.rect.adjusted(0, 0, 0, 0), option)
            if self._kbd_focus(option):
                self._ring(painter, option.rect)

    def drawControl(self, element, option, painter, widget=None) -> None:  # noqa: N802
        # QCommonStyle's CE_TabBarTabLabel calls drawPrimitive(PE_FrameFocusRect) on itself,
        # not through proxy() (qcommonstyle.cpp:2030 in Qt 6.9.3), so the override above
        # never sees tab focus. Draw the label without focus, then the ring.
        if element == _CE.CE_TabBarTabLabel and option.state & _S.State_HasFocus:
            opt = QStyleOptionTab(option)
            opt.state &= ~_S.State_HasFocus  # type: ignore[attr-defined]  # PySide6 stub gap
            super().drawControl(element, opt, painter, widget)
            if option.state & _S.State_KeyboardFocusChange:
                self._ring(painter, option.rect.adjusted(2, 2, -2, -2))
            return
        super().drawControl(element, option, painter, widget)
        if element == _CE.CE_ProgressBarGroove:
            self._outline(painter, option.rect, option)

    # No pixelMetric override: a Python pixelMetric is called on every layout and paint and
    # measured +0.8 ms (tree) / +3.1 ms (40x12 table) per frame. Set icon sizes on widgets.

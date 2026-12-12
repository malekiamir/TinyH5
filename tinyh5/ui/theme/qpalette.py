"""Map design tokens to a complete QPalette (every role in every group is set explicitly).

Explicit roles matter: when the OS scheme changes, Qt rebuilds the default palette but keeps
entries the application set (QStyleHints::colorScheme docs), so a partially set palette ends
up half light, half dark.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette

from .tokens import Palette

_G = QPalette.ColorGroup
_R = QPalette.ColorRole


def build_qpalette(t: Palette) -> QPalette:
    pal = QPalette()

    def put(
        role: _R, normal: str, inactive: str | None = None, disabled: str | None = None
    ) -> None:
        pal.setColor(_G.Active, role, QColor(normal))
        pal.setColor(_G.Inactive, role, QColor(inactive or normal))
        pal.setColor(_G.Disabled, role, QColor(disabled or normal))

    put(_R.Window, t.window)
    put(_R.WindowText, t.text, disabled=t.disabled_text)
    put(_R.Base, t.base, disabled=t.window)
    put(_R.AlternateBase, t.alternate_base)
    put(_R.ToolTipBase, t.tooltip_bg)
    put(_R.ToolTipText, t.tooltip_text)
    put(_R.PlaceholderText, t.secondary_text, disabled=t.disabled_text)
    put(_R.Text, t.text, disabled=t.disabled_text)
    put(_R.Button, t.window)
    put(_R.ButtonText, t.text, disabled=t.disabled_text)
    put(_R.BrightText, t.accent_text)
    # Bevel roles. Fusion draws most outlines from window.darker(140); these feed QFrame lines.
    put(_R.Light, t.base)
    put(_R.Midlight, t.alternate_base)
    put(_R.Mid, t.border)
    put(_R.Dark, t.control_border)
    put(_R.Shadow, t.control_border)
    put(_R.Highlight, t.selection, inactive=t.selection_inactive, disabled=t.selection_inactive)
    put(
        _R.HighlightedText,
        t.selection_text,
        inactive=t.selection_inactive_text,
        disabled=t.disabled_text,
    )
    put(_R.Link, t.accent_fg)
    put(_R.LinkVisited, t.accent_fg)
    put(_R.Accent, t.accent, disabled=t.disabled_text)
    return pal

"""UI and data fonts. The data font is monospaced, x-height matched to the UI font, with tnum.

Measured on cocoa (fact H8): the UI font is ``.AppleSystemUIFont`` 13 pt; ``data_font()`` costs
49 ms on its first call (``QFontInfo.fixedPitch`` alone is 44.7 ms on cocoa, 156 ms offscreen),
so ``app.main()`` calls it once and passes the result down. ``ui_numeric_font()`` is cheap.
"""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QFontMetricsF

from .tokens import Type

_TNUM = QFont.Tag("tnum")


def ui_font() -> QFont:
    """The platform's interface font (UI thread)."""
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)


def ui_numeric_font() -> QFont:
    """The UI font with tabular digits, for sizes, counts and the gauge (UI thread).

    ``tnum`` brings the spread of digit advances from 2.33 px to 0 px on the macOS UI font.
    """
    f = ui_font()
    f.setFeature(_TNUM, 1)
    return f


def _fixed_candidates() -> list[str]:
    present = set(QFontDatabase.families())
    system = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    names: list[str] = []
    # The platform's fixed font first, unless it is Windows' default Courier New
    # (qwindowstheme.cpp:750) or an alias that did not resolve to a fixed-pitch face.
    if QFontInfo(system).fixedPitch() and system.family() != "Courier New":
        names.append(system.family())
    names += [f for f in Type.DATA_FAMILIES if f in present and f not in names]
    return names


def data_font(ui: QFont | None = None) -> QFont:
    """Monospaced data font sized to the UI font's x-height, with tnum (UI thread; slow once)."""
    ui = ui or ui_font()
    target = QFontMetricsF(ui).xHeight()
    for family in _fixed_candidates():
        f = QFont(family)
        if not QFontInfo(f).fixedPitch():
            continue
        best_pt, best_err = ui.pointSizeF(), float("inf")
        pt = max(6.0, ui.pointSizeF() - 4)
        while pt <= ui.pointSizeF() + 2:
            f.setPointSizeF(pt)
            err = abs(QFontMetricsF(f).xHeight() - target)
            if err < best_err:
                best_pt, best_err = pt, err
            pt += 0.5
        f.setPointSizeF(best_pt)
        break
    else:  # no monospaced face at all: tabular digits in the UI font still align columns
        f = QFont(ui)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setFeature(_TNUM, 1)
    return f


def fallback_data_font() -> QFont:
    """A cheap monospaced font for widgets built without the startup ``data_font()`` result.

    The platform's fixed font with tnum; it skips the x-height search and the ``fixedPitch``
    checks that make ``data_font()`` slow (offscreen it may resolve to a proportional face).
    """
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setFeature(_TNUM, 1)
    return f

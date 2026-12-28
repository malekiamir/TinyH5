"""UI and data fonts. The data font is monospaced, x-height matched to the UI font, with tnum.

Measured on cocoa (fact H8): the UI font is ``.AppleSystemUIFont`` 13 pt; ``data_font()`` costs
49 ms on its first call (``QFontInfo.fixedPitch`` alone is 44.7 ms on cocoa, 156 ms offscreen),
so ``app.main()`` calls it once and passes the result down. ``ui_numeric_font()`` is cheap.
``warm_fallback_fonts()`` finds the fallback fonts for scripts the fonts lack (CJK, Hangul,
emoji) while the main window is built, not in the first paint that shows such text.
"""

from __future__ import annotations

import time
from typing import Final

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QFontMetricsF, QImage, QPainter

from .tokens import Type

_TNUM = QFont.Tag("tnum")
#: A face draws monospaced when these characters have one advance, within this tolerance
#: (advances are floats): the data grid's own check (``GridMetrics.monospaced``).
_MONO_PROBE: Final = ("0", "W", "i")
_MONO_EPS: Final = 0.01
#: Text in scripts the data and UI fonts usually lack (Han, kana, Hangul, symbols, emoji) and
#: in some they have: :func:`warm_fallback_fonts` draws it once. Qt lists the fallback fonts per
#: script and counts a symbol as text of the script before it, so the symbols come once after
#: Latin (on Windows its list is every installed font), once after Han and once after Hangul.
FALLBACK_SAMPLE: Final = "a → ★ ✓ € 🌍 Ωж 日本語 → ★ ✓ € のメモ・東京 中文 한국어 → ★ ✓ € 😀🚀"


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


def _draws_monospaced(font: QFont) -> bool:
    """``font``, as Qt resolves it, draws "0", "W" and "i" with one advance."""
    fm = QFontMetricsF(font)
    widths = [fm.horizontalAdvance(c) for c in _MONO_PROBE]
    return widths[0] > 0 and max(widths) - min(widths) <= _MONO_EPS


def fallback_data_font() -> QFont:
    """A cheap monospaced font for widgets built without the startup ``data_font()`` result.

    The platform's fixed font with tnum; it skips the x-height search and the ``fixedPitch``
    checks that make ``data_font()`` slow. Three advances confirm that it draws monospaced;
    when it does not (offscreen Qt on Windows names ``monospace``, a family its FreeType font
    database does not have, and draws a proportional face), the first of
    ``Type.DATA_FAMILIES`` present that does is taken at the same size, else the platform's
    font as is (the grid then measures every text).
    """
    system = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    system.setStyleHint(QFont.StyleHint.Monospace)
    system.setFeature(_TNUM, 1)
    if _draws_monospaced(system):
        return system
    present = set(QFontDatabase.families())
    for family in Type.DATA_FAMILIES:
        if family in present:
            f = QFont(system)
            f.setFamily(family)
            if _draws_monospaced(f):
                return f
    return system


def warm_fallback_fonts(*fonts: QFont) -> float:
    """Draw :data:`FALLBACK_SAMPLE` once in each of ``fonts`` into a small image (UI thread) and
    return the milliseconds it took.

    Qt finds the fallback font for a character a font lacks the first time a process draws
    one: the first CJK character costs 31-93 ms on the development Mac (the platform's fallback
    list and the CJK face; 0.1-3 ms for each script after it) and 235-258 ms on CI's macOS
    runner, where it was the memory session's largest stall (one cells paint of big_table's
    ``/table``, CI runs 21 and 24). The main window pays it while it is built, before it takes
    input. A background thread would not spare the UI thread: PySide holds the GIL while it
    draws text.

    On Windows Qt's list for a script is every installed font that supports it, and Qt opens
    them in turn until one has the character. Until CI run 40 the sample had symbols after
    Hangul only, so the first "★" after a Latin letter searched again: the likely cause of a
    cells paint of 119.7 ms in that run's Windows memory session."""
    t0 = time.perf_counter()
    image = QImage(256, 32, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    try:
        for font in fonts:
            painter.setFont(font)
            painter.drawText(QRectF(image.rect()), Qt.AlignmentFlag.AlignLeft, FALLBACK_SAMPLE)
    finally:
        painter.end()
    return (time.perf_counter() - t0) * 1000.0

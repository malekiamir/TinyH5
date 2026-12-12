"""The plot's colours: token mapping, the two validated series palettes and the density colour
range per theme (contract 4.4.2) [UX15][PL32][CS5].

Qt only (``QColor``), no pyqtgraph (rule 26): ``items.py`` looks the colour map
:data:`DENSITY_COLORMAP` up with ``pg.colormap.get`` when it builds a density image.

* **Token mapping** [PL32]: background ``base``, axis ``control_border``, tick text
  ``secondary_text``, labels ``text``, grid ``border``, crosshair ``secondary_text``, legend
  ``window`` / ``border`` / ``text``, focus ``focus_ring``.
* **Series palettes** [UX15]: 8 slots per theme, assigned in a fixed order and never cycled; a
  series keeps its slot whatever the theme, so colour follows the entity (7 #8). Both palettes
  pass every check of the data-viz validator against their plot background
  (``tests/ui/test_plot_theme.py`` ports it): light on ``#ffffff`` every slot >= 3:1, worst
  adjacent colour-blind ΔE 8.0, normal-vision ΔE 17.1; dark on ``#16171a`` >= 3:1, 8.4 / 19.3.
* **Density colours** [CS5]: viridis keeps 3:1 against the plot background only on part of its
  range, so each theme uses that part: on light ``#ffffff`` positions 0.00-0.59 (the top of
  viridis is 1.26:1 there), on dark ``#16171a`` 0.34-1.00 (its bottom is 1.18:1). A bin holding
  one row, the bottom of the log scale, stays visible in both themes.

Thread: UI (``QColor``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from PySide6.QtGui import QColor

from tinyh5.ui.plot.model import SERIES_SLOTS
from tinyh5.ui.theme.tokens import Palette

__all__ = [
    "DARK_SERIES",
    "DENSITY_COLORMAP",
    "DENSITY_RANGE_DARK",
    "DENSITY_RANGE_LIGHT",
    "LIGHT_SERIES",
    "SERIES_NAMES",
    "PlotTheme",
]

#: Series colours on the light plot background ``#ffffff`` [UX15]: the reference palette with
#: three slots darkened to reach 3:1 (its ``#1baf7a``, ``#eda100`` and ``#e87ba4`` measure 2.82,
#: 2.17 and 2.69:1 on white [PL32]).
LIGHT_SERIES: Final = (
    "#2a78d6",
    "#d9531f",
    "#148a62",
    "#a87000",
    "#cc4a7e",
    "#008300",
    "#6250d6",
    "#d93b3a",
)
#: Series colours on the dark plot background ``#16171a`` [UX15].
DARK_SERIES: Final = (
    "#3987e5",
    "#d95926",
    "#199e70",
    "#c98500",
    "#d55181",
    "#008300",
    "#9085e9",
    "#e66767",
)
#: The names of the slots, as the series list's "Colour" menu shows them (4.4.10).
SERIES_NAMES: Final = ("Blue", "Orange", "Green", "Ochre", "Pink", "Dark Green", "Violet", "Red")
#: The density colour map, looked up with ``pg.colormap.get`` where it is used (7 #14).
DENSITY_COLORMAP: Final = "viridis"
#: The part of viridis at least 3:1 against ``#ffffff``, lowest count first [CS5]. The contract
#: wrote 0.60, the two-decimal rounding of CS5's measured 0.00..0.60; pyqtgraph's viridis at
#: exactly 0.60 is (34, 168, 132), 2.999:1, so the slice stops at 0.59 (33, 165, 133), 3.09:1.
DENSITY_RANGE_LIGHT: Final = (0.0, 0.59)
#: The part of viridis at least 3:1 against ``#16171a``, lowest count first [CS5]: at 0.34
#: viridis is (48, 105, 142), 3.02:1.
DENSITY_RANGE_DARK: Final = (0.34, 1.0)


@dataclass(frozen=True, slots=True)
class PlotTheme:
    """The colours of one theme's plots. Built with :meth:`from_tokens` whenever the window's
    theme changes; a theme switch re-applies pens and brushes (0.51 ms, next frame 6.4 ms
    [PL32]). Not hashable (``QColor`` is not)."""

    background: QColor
    axis: QColor
    tick_text: QColor
    label_text: QColor
    grid: QColor
    crosshair: QColor
    legend_bg: QColor
    legend_border: QColor
    legend_text: QColor
    focus_ring: QColor
    series: tuple[QColor, ...]  # SERIES_SLOTS slots, in palette order
    density_range: tuple[float, float]  # the slice of DENSITY_COLORMAP used (lowest .. highest)

    @staticmethod
    def from_tokens(palette: Palette, *, dark: bool) -> PlotTheme:
        """The plot colours of ``palette`` (``ThemeManager.tokens``): the token mapping of
        [PL32], and the series palette and density range of the light or dark theme."""
        hexes = DARK_SERIES if dark else LIGHT_SERIES
        return PlotTheme(
            background=QColor(palette.base),
            axis=QColor(palette.control_border),
            tick_text=QColor(palette.secondary_text),
            label_text=QColor(palette.text),
            grid=QColor(palette.border),
            crosshair=QColor(palette.secondary_text),
            legend_bg=QColor(palette.window),
            legend_border=QColor(palette.border),
            legend_text=QColor(palette.text),
            focus_ring=QColor(palette.focus_ring),
            series=tuple(QColor(h) for h in hexes),
            density_range=DENSITY_RANGE_DARK if dark else DENSITY_RANGE_LIGHT,
        )

    def series_color(self, slot: int) -> QColor:
        """A copy of the colour of palette ``slot`` (0-7); IndexError outside the palette."""
        if not 0 <= slot < SERIES_SLOTS:
            raise IndexError(f"slot {slot} is not a palette slot (0-{SERIES_SLOTS - 1})")
        return QColor(self.series[slot])

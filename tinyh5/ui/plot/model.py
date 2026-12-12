"""The records the plot's widgets and its controller share (contract 4.4.6, revision 2 R2-5).

``view.py`` (pyqtgraph), ``controller.py``, ``state.py``, ``picker.py`` and ``panel.py`` all name
these records, and only ``view.py`` may import pyqtgraph (rule 26), so they live here: no
pyqtgraph, no Qt widgets, no Qt at all.

* :class:`SeriesStyle`: how one series is drawn (legend label, palette slot, visibility, axis
  side, line or scatter).
* :class:`PlotPoint`: a drawn point of a line or scatter series, with the source row and the
  values the readout shows. Rows are Python ints (rule 12): the record crosses ``Signal(object)``
  and a row such as 26,843,545,599 must arrive unchanged.
* :class:`PlotBin`: a histogram bar or a density bin (no row, no grid link).
* :data:`HIT_RADIUS_PX`: how near the pointer a point must be to be hovered or clicked.

Thread: any (plain frozen records).
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "HIT_RADIUS_PX",
    "SERIES_SLOTS",
    "PlotBin",
    "PlotPoint",
    "SeriesStyle",
]

#: A click or hover within this many logical pixels of a drawn point selects it (6.3).
HIT_RADIUS_PX: Final = 8
#: Palette slots per theme (``theme.LIGHT_SERIES`` / ``DARK_SERIES``) and so at most this many
#: series per plot (``plot_types.MAX_SERIES``, deviation 11.1 #17) [UX15].
SERIES_SLOTS: Final = 8

_STYLE_KINDS: Final = ("line", "scatter")
_BIN_KINDS: Final = ("bar", "bin")


@dataclass(frozen=True, slots=True)
class SeriesStyle:
    """How one series is drawn: its legend and readout label (5.3), its palette slot (0-7; the
    slot follows the series across themes, 7 #8), whether it is shown, whether it uses the right
    Y axis (dashed pen, legend suffix " (right axis)", 5.2), and its mark."""

    label: str
    slot: int
    visible: bool
    right: bool
    kind: Literal["line", "scatter"]

    def __post_init__(self) -> None:
        slot = operator.index(self.slot)
        if not 0 <= slot < SERIES_SLOTS:
            raise ValueError(f"slot {slot} is not a palette slot (0-{SERIES_SLOTS - 1})")
        if self.kind not in _STYLE_KINDS:
            raise ValueError(f"kind {self.kind!r} is neither 'line' nor 'scatter'")
        object.__setattr__(self, "slot", slot)
        object.__setattr__(self, "visible", bool(self.visible))
        object.__setattr__(self, "right", bool(self.right))


@dataclass(frozen=True, slots=True)
class PlotPoint:
    """A drawn point of series ``series``: its source ``row`` (a Python int, rule 12), its plot
    coordinates ``x``/``y`` (float64, log10 under a log axis), and the values the readout and
    Copy show: ``xv``/``yv`` are the drawn values until the stored values of that row arrive
    (``PlotController.select``), then those (NumPy scalars, exact for int64 and uint64).
    ``x_exact`` is False when ``x`` was interpolated on the overview's levels (readout
    "x ≈ …", 3.6 #9)."""

    series: int
    row: int
    x: float
    y: float
    xv: object
    yv: object
    x_exact: bool = True

    def __post_init__(self) -> None:
        # np.int64 rows become Python ints, so the record never carries a fixed-width integer
        # across a signal; a float row (a lost int64 cast) is refused by operator.index.
        row = operator.index(self.row)
        if row < 0:
            raise ValueError(f"row {row} is negative")
        series = operator.index(self.series)
        if series < 0:
            raise ValueError(f"series {series} is negative")
        object.__setattr__(self, "row", row)
        object.__setattr__(self, "series", series)
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))
        object.__setattr__(self, "x_exact", bool(self.x_exact))


@dataclass(frozen=True, slots=True)
class PlotBin:
    """A histogram bar (``kind="bar"``: value range ``x0``..``x1``, ``y0`` 0 and ``y1`` the
    count) or a density bin (``kind="bin"``: x range ``x0``..``x1``, y range ``y0``..``y1``, in
    data units also on log axes). ``count`` is a Python int. Bars and bins have no row: they
    never move the data grid (4.4.6, R2-14)."""

    kind: Literal["bar", "bin"]
    x0: float
    x1: float
    y0: float
    y1: float
    count: int

    def __post_init__(self) -> None:
        if self.kind not in _BIN_KINDS:
            raise ValueError(f"kind {self.kind!r} is neither 'bar' nor 'bin'")
        count = operator.index(self.count)
        if count < 0:
            raise ValueError(f"count {count} is negative")
        object.__setattr__(self, "count", count)
        for name in ("x0", "x1", "y0", "y1"):
            value = float(getattr(self, name))
            if math.isnan(value):
                raise ValueError(f"{name} is NaN")
            object.__setattr__(self, name, value)

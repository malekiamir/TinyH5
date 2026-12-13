"""The plot theme's colours and the plot's shared records (contract 4.4.2, 4.4.6, 8.2)
[UX15][PL32][CS5].

* Both 8-slot series palettes pass every check of the data-viz palette validator against their
  plot background (``validate_palette.js``, ported below with its thresholds and the Machado
  2009 colour-vision simulation): lightness band, chroma floor, adjacent-pair colour-blind
  separation, normal-vision floor, and WCAG 3:1 against the surface; the measured worst pairs
  reproduce [UX15] (light 8.0 / 17.1, dark 8.4 / 19.3). Negative controls: the reference light
  palette (3 slots below 3:1 [PL32]) and Okabe-Ito (lightness band and chroma [PL32]).
* The token mapping of [PL32], and the plot's text and line colours against WCAG 2.2 AA.
* The density colour range: every colour of pyqtgraph's viridis between the range's ends keeps
  3:1 against the theme's background, the range is the widest such slice to 0.01, and the
  contract's 0.60 light end measures 2.999:1 (why it is 0.59) [CS5].
* ``model.py``: ``SeriesStyle``, ``PlotPoint``, ``PlotBin`` validate and normalise their
  fields; a 64-bit row crosses ``Signal(object)`` as the same Python int (rule 12).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import pickle
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor

from tinyh5.ui.plot.model import HIT_RADIUS_PX, SERIES_SLOTS, PlotBin, PlotPoint, SeriesStyle
from tinyh5.ui.plot.theme import (
    DARK_SERIES,
    DENSITY_COLORMAP,
    DENSITY_RANGE_DARK,
    DENSITY_RANGE_LIGHT,
    LIGHT_SERIES,
    SERIES_NAMES,
    PlotTheme,
)
from tinyh5.ui.theme.tokens import DARK, LIGHT, Palette

pytestmark = pytest.mark.gui

TEXT, UI = 4.5, 3.0  # WCAG 1.4.3 (text) and 1.4.11 (graphics and UI components)

# ---------------------------------------------------------------------------------------------
# a port of the data-viz skill's validate_palette.js (thresholds and simulation unchanged)
# ---------------------------------------------------------------------------------------------
BAND: Final = {"light": (0.43, 0.77), "dark": (0.48, 0.67)}  # OKLCH L
CHROMA_FLOOR: Final = 0.10  # OKLCH C
CVD_TARGET, CVD_FLOOR = 8.0, 6.0  # OKLab ΔE × 100, min(protan, deutan), adjacent pairs
NORMAL_FLOOR: Final = 15.0  # OKLab ΔE × 100, unsimulated vision
CONTRAST_MIN: Final = 3.0
#: Machado, Oliveira & Fernandes (2009) at severity 1.0, on linear RGB.
MACHADO: Final = {
    "protan": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deutan": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "tritan": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}


def _s2lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin(hex_: str) -> tuple[float, float, float]:
    h = hex_.lstrip("#")
    r, g, b = (_s2lin(int(h[i : i + 2], 16) / 255) for i in (0, 2, 4))
    return r, g, b


def _lin_rgb(rgb: Any) -> tuple[float, float, float]:
    r, g, b = (_s2lin(int(c) / 255) for c in rgb[:3])
    return r, g, b


def luminance_of(lin: tuple[float, float, float]) -> float:
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    return ratio(luminance_of(_lin(a)), luminance_of(_lin(b)))


def ratio(la: float, lb: float) -> float:
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _oklab(lin: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = lin
    lc = math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    mc = math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    sc = math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (
        0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc,
        1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc,
        0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc,
    )


def oklch(hex_: str) -> tuple[float, float]:
    lab = _oklab(_lin(hex_))
    return lab[0], math.hypot(lab[1], lab[2])


def _simulate(hex_: str, kind: str) -> tuple[float, float, float]:
    r, g, b = _lin(hex_)
    m = MACHADO[kind]

    def row(i: int) -> float:
        return min(1.0, max(0.0, m[i][0] * r + m[i][1] * g + m[i][2] * b))

    return row(0), row(1), row(2)


def delta_e(a: str, b: str, kind: str | None = None) -> float:
    la = _oklab(_simulate(a, kind) if kind else _lin(a))
    lb = _oklab(_simulate(b, kind) if kind else _lin(b))
    return 100 * math.dist(la, lb)


@dataclass(frozen=True)
class Report:
    off_band: tuple[str, ...]
    low_chroma: tuple[str, ...]
    cvd_worst: float  # adjacent pairs, min over protan and deutan
    cvd_state: str  # "pass" (>= 8), "floor" (6-8), "fail"
    tritan_worst: float
    normal_worst: float  # adjacent pairs, unsimulated
    low_contrast: tuple[tuple[str, float], ...]

    @property
    def ok(self) -> bool:
        """Every check passes outright (no WARN band either)."""
        return (
            not self.off_band
            and not self.low_chroma
            and self.cvd_state == "pass"
            and self.normal_worst >= NORMAL_FLOOR
            and not self.low_contrast
        )


def validate(palette: tuple[str, ...], *, mode: str, surface: str) -> Report:
    lo, hi = BAND[mode]
    pairs = list(itertools.pairwise(palette))
    cvd = min(delta_e(a, b, kind) for kind in ("protan", "deutan") for a, b in pairs)
    return Report(
        off_band=tuple(c for c in palette if not lo <= oklch(c)[0] <= hi),
        low_chroma=tuple(c for c in palette if oklch(c)[1] < CHROMA_FLOOR),
        cvd_worst=cvd,
        cvd_state="pass" if cvd >= CVD_TARGET else "floor" if cvd >= CVD_FLOOR else "fail",
        tritan_worst=min(delta_e(a, b, "tritan") for a, b in pairs),
        normal_worst=min(delta_e(a, b) for a, b in pairs),
        low_contrast=tuple(
            (c, round(contrast(c, surface), 2))
            for c in palette
            if contrast(c, surface) < CONTRAST_MIN
        ),
    )


THEMES: Final = {"light": (LIGHT, False), "dark": (DARK, True)}


def theme_of(name: str) -> PlotTheme:
    palette, dark = THEMES[name]
    return PlotTheme.from_tokens(palette, dark=dark)


# ============================================================================== palettes
def test_series_palettes_are_the_validated_ones() -> None:
    assert LIGHT_SERIES == (
        "#2a78d6",
        "#d9531f",
        "#148a62",
        "#a87000",
        "#cc4a7e",
        "#008300",
        "#6250d6",
        "#d93b3a",
    )
    assert DARK_SERIES == (
        "#3987e5",
        "#d95926",
        "#199e70",
        "#c98500",
        "#d55181",
        "#008300",
        "#9085e9",
        "#e66767",
    )
    for series in (LIGHT_SERIES, DARK_SERIES):
        assert len(series) == SERIES_SLOTS
        assert len(set(series)) == SERIES_SLOTS
    assert SERIES_NAMES == (
        "Blue",
        "Orange",
        "Green",
        "Ochre",
        "Pink",
        "Dark Green",
        "Violet",
        "Red",
    )


@pytest.mark.parametrize(
    ("name", "series", "cvd", "normal"),
    [("light", LIGHT_SERIES, 8.0, 17.1), ("dark", DARK_SERIES, 8.4, 19.3)],
)
def test_each_palette_passes_every_validator_check(
    name: str, series: tuple[str, ...], cvd: float, normal: float
) -> None:
    surface = theme_of(name).background.name()
    report = validate(series, mode=name, surface=surface)
    assert report.ok, report
    assert round(report.cvd_worst, 1) == cvd  # [UX15]
    assert round(report.normal_worst, 1) == normal  # [UX15]
    assert theme_of(name).series == tuple(QColor(h) for h in series)


def test_the_validator_catches_what_it_should() -> None:
    """Negative controls [PL32][UX15]: the skill's reference light palette has three slots
    below 3:1 on white; Okabe-Ito leaves the lightness band and the chroma floor."""
    reference: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
    reference += ("#008300", "#6250d6", "#e34948")
    report = validate(reference, mode="light", surface="#ffffff")
    assert report.low_contrast == (("#1baf7a", 2.82), ("#eda100", 2.17), ("#e87ba4", 2.69))
    assert not report.ok
    okabe_ito: tuple[str, ...] = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2")
    okabe_ito += ("#D55E00", "#CC79A7", "#000000")
    report = validate(okabe_ito, mode="light", surface="#ffffff")
    assert set(report.off_band) == {"#F0E442", "#000000"}
    assert report.low_chroma == ("#000000",)
    assert not report.ok
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)


@pytest.mark.parametrize("name", ["light", "dark"])
def test_token_mapping(name: str) -> None:
    palette: Palette = THEMES[name][0]
    theme = theme_of(name)
    expected = {
        "background": palette.base,
        "axis": palette.control_border,
        "tick_text": palette.secondary_text,
        "label_text": palette.text,
        "grid": palette.border,
        "crosshair": palette.secondary_text,
        "legend_bg": palette.window,
        "legend_border": palette.border,
        "legend_text": palette.text,
        "focus_ring": palette.focus_ring,
    }
    for field, token in expected.items():
        assert getattr(theme, field) == QColor(token), field
    assert theme.density_range == (DENSITY_RANGE_DARK if THEMES[name][1] else DENSITY_RANGE_LIGHT)


@pytest.mark.parametrize("name", ["light", "dark"])
def test_plot_text_and_lines_meet_wcag(name: str) -> None:
    theme = theme_of(name)
    bg = theme.background.name()
    assert contrast(theme.tick_text.name(), bg) >= TEXT
    assert contrast(theme.label_text.name(), bg) >= TEXT
    assert contrast(theme.legend_text.name(), theme.legend_bg.name()) >= TEXT
    assert contrast(theme.axis.name(), bg) >= UI
    assert contrast(theme.crosshair.name(), bg) >= UI
    assert contrast(theme.focus_ring.name(), bg) >= UI
    assert theme.grid != theme.background  # decorative, but visible
    for color in theme.series:
        assert contrast(color.name(), bg) >= UI, color.name()


def test_series_color_and_frozen_theme() -> None:
    theme = theme_of("light")
    color = theme.series_color(3)
    assert color == QColor(LIGHT_SERIES[3])
    color.setAlpha(10)  # a copy: the theme keeps its colour
    assert theme.series[3].alpha() == 255
    for bad in (-1, SERIES_SLOTS):
        with pytest.raises(IndexError):
            theme.series_color(bad)
    with pytest.raises(dataclasses.FrozenInstanceError):
        theme.background = QColor("#000000")  # type: ignore[misc]
    assert theme == theme_of("light")
    assert theme != theme_of("dark")


# ============================================================================== density range
def viridis_contrast(position: float, background: QColor) -> float:
    rgb = pg.colormap.get(DENSITY_COLORMAP).map(position, mode="byte")
    bg = (background.red(), background.green(), background.blue())
    return ratio(luminance_of(_lin_rgb(rgb)), luminance_of(_lin_rgb(bg)))


@pytest.mark.parametrize("name", ["light", "dark"])
def test_density_colours_keep_3_to_1_against_the_background(name: str) -> None:
    theme = theme_of(name)
    lo, hi = theme.density_range
    bg = theme.background
    assert viridis_contrast(lo, bg) >= UI
    assert viridis_contrast(hi, bg) >= UI
    lut = pg.colormap.get(DENSITY_COLORMAP).getLookupTable(lo, hi, 256, alpha=False)
    bgl = luminance_of(_lin_rgb((bg.red(), bg.green(), bg.blue())))
    worst = min(ratio(luminance_of(_lin_rgb(c)), bgl) for c in np.asarray(lut))
    assert worst >= UI
    whole = pg.colormap.get(DENSITY_COLORMAP).getLookupTable(0.0, 1.0, 256, alpha=False)
    assert min(ratio(luminance_of(_lin_rgb(c)), bgl) for c in np.asarray(whole)) < UI


def test_density_ranges_are_the_widest_safe_slices() -> None:
    """Light keeps the dark end of viridis (0.00 ..), dark keeps its light end (.. 1.00); one
    step of 0.01 further crosses below 3:1 [CS5]. The contract's light end 0.60 is (34, 168,
    132) in pyqtgraph's viridis: 2.999:1 on white, so the range ends at 0.59."""
    light, dark = theme_of("light"), theme_of("dark")
    assert DENSITY_RANGE_LIGHT[0] == 0.0
    assert DENSITY_RANGE_DARK[1] == 1.0
    assert viridis_contrast(DENSITY_RANGE_LIGHT[1] + 0.01, light.background) < UI
    assert viridis_contrast(DENSITY_RANGE_DARK[0] - 0.01, dark.background) < UI
    assert viridis_contrast(0.60, light.background) == pytest.approx(2.999, abs=5e-4)
    assert viridis_contrast(DENSITY_RANGE_LIGHT[1], light.background) == pytest.approx(
        3.09, abs=0.01
    )
    assert viridis_contrast(DENSITY_RANGE_DARK[0], dark.background) == pytest.approx(3.02, abs=0.01)


# ============================================================================== model.py
def test_hit_radius() -> None:
    assert HIT_RADIUS_PX == 8


def test_series_style_validates_slot_and_kind() -> None:
    style = SeriesStyle("value", np.int64(7), True, False, "line")  # type: ignore[arg-type]
    assert style.slot == 7
    assert type(style.slot) is int
    for slot in (-1, SERIES_SLOTS):
        with pytest.raises(ValueError, match="palette slot"):
            SeriesStyle("v", slot, True, False, "line")
    with pytest.raises(ValueError, match="kind"):
        SeriesStyle("v", 0, True, False, "bars")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SeriesStyle("v", 1.0, True, False, "line")  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        style.visible = False  # type: ignore[misc]
    flags = SeriesStyle("v", 0, np.bool_(False), np.bool_(True), "scatter")  # type: ignore[arg-type]
    assert flags.visible is False
    assert flags.right is True


def test_plot_point_rows_are_python_ints() -> None:
    row = np.int64(26_843_545_599)
    xv, yv = np.int64(2**62 + 1), np.uint64(2**64 - 1)
    point = PlotPoint(np.int64(2), row, np.float32(1.5), 2, xv, yv)  # type: ignore[arg-type]
    assert point.row == 26_843_545_599
    assert type(point.row) is int
    assert type(point.series) is int
    assert type(point.x) is float
    assert type(point.y) is float
    assert point.x_exact is True
    assert point.xv == 2**62 + 1  # stored values are kept as given (exact NumPy scalars)
    assert point.yv == np.uint64(2**64 - 1)
    with pytest.raises(TypeError):
        PlotPoint(0, 3.0, 0.0, 0.0, None, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="row -1 is negative"):
        PlotPoint(0, -1, 0.0, 0.0, None, None)
    with pytest.raises(ValueError, match="series -1 is negative"):
        PlotPoint(-1, 0, 0.0, 0.0, None, None)
    nan_point = PlotPoint(0, 5, math.nan, math.nan, None, None, x_exact=False)
    assert math.isnan(nan_point.y)
    assert nan_point.x_exact is False


def test_plot_bin_validates() -> None:
    bar = PlotBin("bar", 0, 1, 0, np.int64(10**15), np.int64(10**15))  # type: ignore[arg-type]
    assert type(bar.count) is int
    assert bar.count == 10**15
    assert type(bar.x0) is float
    with pytest.raises(ValueError, match="kind"):
        PlotBin("cell", 0.0, 1.0, 0.0, 1.0, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NaN"):
        PlotBin("bin", 0.0, math.nan, 0.0, 1.0, 1)
    with pytest.raises(ValueError, match="negative"):
        PlotBin("bin", 0.0, 1.0, 0.0, 1.0, -1)


def test_records_pickle_and_replace() -> None:
    """``PlotViewState`` keeps styles; points travel through ``dataclasses.replace`` when
    their stored values arrive (``replace`` validates again)."""
    records: tuple[Any, ...] = (
        SeriesStyle("value · |z|", 3, True, True, "line"),
        PlotPoint(1, 2**40, 1.0, 2.0, np.uint64(2**64 - 1), None, x_exact=False),
        PlotBin("bin", -1.0, 1.0, 1e-300, 1e300, 0),
    )
    for record in records:
        back = pickle.loads(pickle.dumps(record))  # noqa: S301 (data made right here)
        assert back == record
        assert type(back) is type(record)
    point = dataclasses.replace(records[1], row=np.int64(7), yv=np.float64(0.5))
    assert type(point.row) is int
    assert point.yv == 0.5
    with pytest.raises(ValueError, match="palette slot"):
        dataclasses.replace(records[0], slot=8)


class _Carrier(QObject):
    sent = Signal(object)


def test_a_64_bit_row_crosses_a_signal_unchanged(qtbot: Any) -> None:
    carrier = _Carrier()
    got: list[Any] = []
    carrier.sent.connect(got.append)
    point = PlotPoint(0, 26_843_545_599, 1.0, 2.0, np.float64(1.0), np.float64(2.0))
    big = PlotPoint(0, 2**63 - 1, 1.0, 2.0, None, None)
    carrier.sent.emit(point)
    carrier.sent.emit(big)
    assert got[0] is point
    assert got[0].row == 26_843_545_599
    assert got[1].row == 2**63 - 1
    carrier.deleteLater()

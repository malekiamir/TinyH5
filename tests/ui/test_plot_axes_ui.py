"""The plot's axis items (contract 4.4.3, 5.1, 8.2) [PL15][PL16][UX13].

* ``RowAxis`` at 10^10 rows draws exact integer ticks with thousands separators
  ("9,999,999,992") and no "(x1e+09)" or SI prefix, where pyqtgraph's own axis writes
  "(x1e+09)" [PL15]; it never ticks a fraction or a negative row.
* ``TimeAxis`` draws UTC ticks at round instants of the calendar (whole hours, firsts of months,
  January 1), through ``plot_axes.tick_texts`` in the column's own unit, for year 1, year 9999,
  a 1 µs span and a CF "days since 0001-01-01" column, where ``DateAxisItem`` gives none
  [PL16][UX13]; duration axes tick round clock steps. Its origin arithmetic equals
  ``plot_axes.offset_s``.
* ``ValueAxis``: numbers without an SI prefix (5.1 keeps it for columns with units, and M4 has
  none, M4_WAVE_1b section 3), integer kinds tick whole values, bool ticks "False"/"True",
  enum labels.
* Log axes tick decades (and 2..9 times a decade with room) of log10 coordinates and write
  ``10 ** v`` through the same formatting (4.4.3).
* Tick placement equals pyqtgraph's major spacing rule, is bounded, and never warns or raises
  for extreme, inverted, NaN or empty ranges; theme colours and titles.

Texts are read from what the axis would draw (``AxisItem.generateDrawSpecs``) on a shown
``PlotWidget``, so pyqtgraph's own text placement is part of every check.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QVBoxLayout, QWidget

from tests.ui import plotdriver
from tinyh5.services import plot_axes as pa
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
from tinyh5.services.timefmt import TimeAxis as CfAxis
from tinyh5.services.timefmt import parse_cf_units
from tinyh5.ui.plot.axes import (
    MINOR_MIN_PX,
    TICKS_MAX,
    PlotAxis,
    RowAxis,
    TimeAxis,
    ValueAxis,
    axis_item,
    linear_levels,
    log_levels,
    origin_seconds,
    time_levels,
)
from tinyh5.ui.plot.items import axis_length_px
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.plot.viewbox import MIN_SPAN_ULPS
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

LIGHT_THEME = PlotTheme.from_tokens(LIGHT, dark=False)
DARK_THEME = PlotTheme.from_tokens(DARK, dark=True)
NUMBER = AxisSpec("number", "Value")
GROUPED = re.compile(r"^\d{1,3}(,\d{3})*$")
EPOCH = dt.datetime(1970, 1, 1)


def seconds_of(text: str) -> Fraction:
    """A tick text ("YYYY-MM-DD", "... HH:MM:SS", "... .fffffffff") as exact seconds since
    1970-01-01 (proleptic Gregorian, years 1-9999)."""
    date, _, rest = text.partition(" ")
    y, m, d = (int(v) for v in date.split("-"))
    days = (dt.date(y, m, d) - EPOCH.date()).days
    total = Fraction(days * 86_400)
    if rest:
        clock, _, frac = rest.partition(".")
        hh, mm, ss = (int(v) for v in clock.split(":"))
        total += hh * 3_600 + mm * 60 + ss
        if frac:
            total += Fraction(int(frac), 10 ** len(frac))
    return total


# ---------------------------------------------------------------------------------------------
# a shown plot with given axes
# ---------------------------------------------------------------------------------------------
@dataclass
class Axes:
    host: QWidget
    pw: Any
    bottom: PlotAxis
    left: PlotAxis

    def set_ranges(self, x: tuple[float, float], y: tuple[float, float] = (0.0, 1.0)) -> None:
        self.pw.getPlotItem().getViewBox().setRange(xRange=x, yRange=y, padding=0)
        self.pw.grab()

    def drawn(self, axis: PlotAxis) -> list[tuple[float, str]]:
        """``(value, text)`` of every tick text the axis would draw now: the values and texts
        of its levels (``tickValues`` with the arguments the axis draws with, then
        ``tickStrings``), kept when ``generateDrawSpecs`` draws that text (it drops texts that
        do not fit)."""
        texts = set(drawn_texts(axis))
        pairs: list[tuple[float, str]] = []
        size = axis_length_px(axis)
        for spacing, level in axis.tickValues(axis.range[0], axis.range[1], size):
            strings = axis.tickStrings(level, 1.0, spacing)
            pairs.extend(
                (float(v), t) for v, t in zip(level, strings, strict=True) if t and t in texts
            )
        return pairs


def drawn_texts(axis: PlotAxis) -> list[str]:
    image = QImage(16, 16, QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(image)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    assert specs is not None
    return [str(t[2]) for t in specs[2]]


@pytest.fixture
def make_axes(qtbot: Any) -> Callable[..., Axes]:
    def make(
        bottom: AxisSpec = ROW_AXIS,
        left: AxisSpec = NUMBER,
        *,
        width: int = 1200,
        theme: PlotTheme | None = LIGHT_THEME,
    ) -> Axes:
        host = QWidget()
        plotdriver.ensure_ready(host)
        b = axis_item(bottom, "bottom", theme=theme)
        lft = axis_item(left, "left", theme=theme)
        pw = pg.PlotWidget(enableMenu=False, axisItems={"bottom": b, "left": lft})
        pw.getPlotItem().hideButtons()
        pw.getPlotItem().getViewBox().disableAutoRange()
        QVBoxLayout(host).addWidget(pw)
        host.resize(width, 600)
        qtbot.addWidget(host)  # the host, never the PlotWidget [PL27]
        host.show()
        qtbot.waitExposed(host)
        pw.grab()
        return Axes(host, pw, b, lft)

    return make


# ============================================================================== row axis
def test_row_axis_at_ten_billion_rows_writes_exact_grouped_integers(make_axes: Any) -> None:
    axes = make_axes()
    axes.set_ranges((0.0, 1e10))
    texts = drawn_texts(axes.bottom)
    assert texts, "no tick text drawn"
    assert all(GROUPED.match(t) for t in texts), texts
    assert "e+" not in "".join(texts)
    label = axes.bottom.labelString()
    assert "x1e" not in label
    assert "Row" in label
    for value, text in axes.drawn(axes.bottom):
        assert int(text.replace(",", "")) == value
    # zoomed to the last ten rows: every text is the exact row it marks
    axes.set_ranges((9_999_999_990.0, 10_000_000_000.0))
    pairs = axes.drawn(axes.bottom)
    assert len(pairs) >= 3
    for value, text in pairs:
        assert GROUPED.match(text)
        assert int(text.replace(",", "")) == int(value) == value
    assert any(t.startswith("9,999,999,99") for _, t in pairs)
    # 2.68 x 10^10 rows (/contig_200g) zoomed to 64 rows: every row exact [CR9]
    top = 26_843_545_600.0
    axes.set_ranges((top - 64.0, top))
    pairs = axes.drawn(axes.bottom)
    assert len(pairs) >= 3
    for value, text in pairs:
        assert int(text.replace(",", "")) == int(value) == value
        assert text.startswith("26,843,545,5")


def test_pyqtgraphs_own_axis_would_write_a_scale_factor(make_axes: Any) -> None:
    """The negative control of [PL15]: pyqtgraph's default axis titled "Row" at 10^10 rows."""
    host = make_axes().host
    plain = pg.AxisItem("bottom")
    plain.setLabel("Row")
    pw = pg.PlotWidget(enableMenu=False, axisItems={"bottom": plain})
    host.layout().addWidget(pw)
    pw.getPlotItem().getViewBox().disableAutoRange()
    pw.getPlotItem().getViewBox().setRange(xRange=(0.0, 1e10), padding=0)
    pw.grab()
    assert "x1e+09" in plain.labelString()


def test_row_axis_never_ticks_fractions_or_negative_rows(make_axes: Any) -> None:
    axes = make_axes(width=1600)
    axes.set_ranges((-5.0, 3.5))
    levels = axes.bottom.tickValues(-5.0, 3.5, 1600.0)
    assert levels
    for spacing, values in levels:
        assert spacing >= 1.0
        assert all(v == int(v) for v in values)
    texts = axes.bottom.tickStrings([-2.0, -1.0, 0.0, 1.5, 3.0], 1.0, 1.0)
    assert texts == ["", "", "0", "", "3"]
    assert set(drawn_texts(axes.bottom)) <= {"0", "1", "2", "3"}


# ============================================================================== time axes
def time_spec(text: str, unit: str = "s") -> AxisSpec:
    """The axis of a ``datetime64[unit]`` column whose first value is ``text``."""
    origin = int(np.array([text], dtype=f"M8[{unit}]").view(np.int64)[0])
    ns = int(np.array([1], dtype=f"m8[{unit}]").astype("m8[ns]").view(np.int64)[0])
    num, den = Fraction(ns, 10**9).as_integer_ratio()
    return AxisSpec("time", "t (UTC)", origin=origin, unit_s=(num, den), dt_unit=unit)


def check_time_ticks(axes: Axes, spec: AxisSpec) -> list[tuple[float, str]]:
    """Every drawn tick text is the UTC instant of its coordinate, to the text's last digit
    (the coordinate is a float64 number of seconds; its text is exact to that digit)."""
    base = origin_seconds(spec)
    assert base is not None
    pairs = axes.drawn(axes.bottom)
    assert len(pairs) >= 2, pairs
    for value, text in pairs:
        digits = len(text.partition(".")[2])
        half = Fraction(1, 2 * 10**digits)
        assert abs(seconds_of(text) - (base + Fraction(value))) <= half, (value, text)
    return pairs


def test_time_axis_ticks_year_1_at_round_instants(make_axes: Any) -> None:
    spec = time_spec("0001-01-01T00:00:00")
    axes = make_axes(spec)
    assert isinstance(axes.bottom, TimeAxis)
    axes.set_ranges((0.0, 3 * 365.25 * 86_400))
    pairs = check_time_ticks(axes, spec)
    for _, text in pairs:  # months or years: firsts of months, dates only
        assert re.match(r"^000[1-4]-\d\d-01$", text), text
    assert axes.bottom.labelString().count("UTC") == 1


def test_time_axis_from_year_1_to_9999(make_axes: Any) -> None:
    spec = time_spec("0001-01-01T00:00:00")
    end = float(np.array(["9999-12-31T23:59:59"], dtype="M8[s]").view(np.int64)[0] - spec.origin)
    axes = make_axes(spec)
    axes.set_ranges((0.0, end))
    pairs = check_time_ticks(axes, spec)
    for _, text in pairs:  # January 1 of round years
        assert re.match(r"^\d{4}-01-01$", text), text
        assert int(text[:4]) % 1000 == 0


def test_time_axis_ticks_year_9999_and_a_microsecond(make_axes: Any) -> None:
    spec = time_spec("9999-12-31T00:00:00")
    axes = make_axes(spec)
    axes.set_ranges((0.0, 86_399.0))  # one day: round hours
    for _, text in check_time_ticks(axes, spec):
        assert re.match(r"^9999-12-31 \d\d:00:00$", text), text
    axes.set_ranges((0.0, 1e-6))  # 1 µs: nanosecond digits
    pairs = check_time_ticks(axes, spec)
    assert all(re.match(r"^9999-12-31 00:00:00\.\d{9}$", t) for _, t in pairs), pairs


def test_time_axis_of_a_nanosecond_column_near_2020(make_axes: Any) -> None:
    spec = time_spec("2020-01-01T00:00:00.000903106", "ns")
    axes = make_axes(spec)
    axes.set_ranges((0.0, 2.5e-3))  # milli- and microsecond ticks from a ns origin
    pairs = check_time_ticks(axes, spec)
    assert all(t.startswith("2020-01-01 00:00:00.00") for _, t in pairs), pairs


def test_cf_days_since_year_1_axis(make_axes: Any) -> None:
    cf = parse_cf_units("days since 0001-01-01", "proleptic_gregorian")
    assert isinstance(cf, CfAxis)
    spec = AxisSpec("time", "t (UTC)", origin=730_000, unit_s=(86_400, 1), cf=cf)
    axes = make_axes(spec)
    axes.set_ranges((0.0, 400 * 86_400.0))
    pairs = check_time_ticks(axes, spec)
    assert all(re.match(r"^\d{4}-\d\d-01$", t) for _, t in pairs), pairs


def test_origin_seconds_agrees_with_offset_s() -> None:
    cf = parse_cf_units("hours since 1970-01-01 00:00:00")
    assert isinstance(cf, CfAxis)
    specs = [
        time_spec("2020-01-01T00:00:00.000903106", "ns"),
        time_spec("0001-01-01T00:00:00"),
        time_spec("9999-12-31", "D"),
        time_spec("1500-01-01T00:00:00", "us"),
        AxisSpec("time", "t", origin=12, unit_s=(86_400, 1), dt_unit="M"),  # calendar months
        AxisSpec("time", "t", origin=-3, unit_s=(86_400, 1), dt_unit="Y"),
        AxisSpec("time", "t", origin=1_000, unit_s=(3_600, 1), cf=cf),
        AxisSpec("duration", "d", origin=5, unit_s=(1, 1_000), dt_unit="ms"),
    ]
    for a in specs:
        for b in specs:
            if a.kind != b.kind:
                continue
            sa, sb = origin_seconds(a), origin_seconds(b)
            assert sa is not None
            assert sb is not None
            assert float(sa - sb) == pa.offset_s(a, b), (a, b)
    assert origin_seconds(NUMBER) is None
    assert origin_seconds(ROW_AXIS) is None


def test_duration_axis_ticks_round_clock_steps(make_axes: Any) -> None:
    spec = AxisSpec("duration", "elapsed", origin=0, unit_s=(1, 1), dt_unit="s")
    axes = make_axes(spec)
    axes.set_ranges((0.0, 3 * 86_400.0))
    pairs = axes.drawn(axes.bottom)
    assert pairs
    for value, text in pairs:
        assert value % 3_600 == 0, (value, text)  # whole hours (or days)
        assert re.match(r"^(\d+ d )?\d\d:\d\d:\d\d$|^\d+ d 00:00:00$", text), text
    axes.set_ranges((0.0, 4.5))
    assert all(t.endswith(" s") for _, t in axes.drawn(axes.bottom))


def test_time_levels_minors_divide_majors_and_stay_apart() -> None:
    base = Fraction(0)
    for span in (1e-6, 0.5, 90.0, 4_000.0, 86_400.0 * 3, 86_400.0 * 100, 86_400.0 * 3_000):
        for size in (300.0, 1_200.0, 3_000.0):
            levels = time_levels(0.0, span, size, base)
            assert levels, (span, size)
            majors = set(levels[0][1])
            if len(levels) > 1:
                minor_spacing, minors = levels[1]
                assert not majors & set(minors)
                assert minor_spacing * size / span >= MINOR_MIN_PX * 0.999
    assert time_levels(0.0, 1e-12, 1_000.0, base) in ([], [(1e-9, [0.0])])  # below 1 ns
    assert time_levels(5.0, 5.0, 1_000.0, base) == []


# ============================================================================== value axes
def test_value_axis_has_no_si_prefix(make_axes: Any) -> None:
    axes = make_axes()
    axes.set_ranges((0.0, 10.0), (-2e-3, 2e-3))  # pyqtgraph would write "mV" with units [PL15]
    texts = drawn_texts(axes.left)
    assert texts
    assert all(re.match(r"^-?0\.00\d*$|^0$|^-?0\.\d+$", t) for t in texts), texts
    label = axes.left.labelString()
    assert "(" not in label
    assert "x1e" not in label
    axes.set_ranges((0.0, 10.0), (-1e300, 1e300))
    assert all("e+" in t or t == "0" for t in drawn_texts(axes.left))


def test_integer_bool_and_enum_axes(make_axes: Any) -> None:
    axes = make_axes(left=AxisSpec("integer", "id", exact_ints=True))
    assert isinstance(axes.left, ValueAxis)
    axes.set_ranges((0.0, 10.0), (-0.7, 2.6))
    for spacing, values in axes.left.tickValues(-0.7, 2.6, 500.0):
        assert spacing >= 1.0
        assert all(v == int(v) for v in values)
    axes.left.set_spec(AxisSpec("bool", "flag"))
    axes.pw.grab()
    assert axes.left.tickValues(-0.2, 1.2, 500.0) == [(1.0, [0.0, 1.0])]
    assert drawn_texts(axes.left) == ["False", "True"]
    labels = {0: "RED", 1: "GREEN", 2: "BLUE"}
    axes.left.set_spec(AxisSpec("enum", "colour", labels=labels))
    axes.set_ranges((0.0, 10.0), (-0.5, 2.5))
    assert set(drawn_texts(axes.left)) <= {"RED", "GREEN", "BLUE"}
    assert "GREEN" in drawn_texts(axes.left)
    many = {i: f"L{i}" for i in range(pa.ENUM_TICKS_MAX + 1)}  # too many labels: integers
    axes.left.set_spec(AxisSpec("enum", "code", labels=many))
    axes.pw.grab()
    assert all(re.match(r"^-?\d+$", t) for t in drawn_texts(axes.left))


# ============================================================================== log axes
def test_log_axis_ticks_decades_and_writes_ten_to_the_v(make_axes: Any) -> None:
    axes = make_axes()
    axes.left.set_log(True)
    assert axes.left.log
    axes.set_ranges((0.0, 10.0), (-5.0, 3.0))
    pairs = axes.drawn(axes.left)
    assert len(pairs) >= 4
    for value, text in pairs:
        assert value == int(value)
        assert float(text) == pytest.approx(10.0**value, rel=1e-12)
    # 2..9 times a decade on a tall axis with few decades
    axes.set_ranges((0.0, 10.0), (0.0, 2.0))
    values = [v for _, level in axes.left.tickValues(0.0, 2.0, 550.0) for v in level]
    for wanted in (2.0, 50.0):
        assert any(abs(v - math.log10(wanted)) < 1e-12 for v in values), wanted
    # less than two decades: round data values placed at their log10
    axes.set_ranges((0.0, 10.0), (0.2, 1.1))
    for value, text in axes.drawn(axes.left):
        assert float(text) == pytest.approx(10.0**value, rel=1e-9)
    axes.left.set_log(False)
    assert not axes.left.log


def test_log_row_axis_writes_grouped_rows(make_axes: Any) -> None:
    axes = make_axes()
    axes.bottom.set_log(True)
    axes.set_ranges((0.0, 10.4))
    pairs = axes.drawn(axes.bottom)
    assert pairs
    for value, text in pairs:
        assert GROUPED.match(text), text
        assert int(text.replace(",", "")) == round(10.0**value)


def test_log_levels_beyond_float_range_use_decades() -> None:
    levels, texts = log_levels(-320.0, -290.0, 800.0)
    assert levels
    assert all(v == int(v) for v in levels[0][1])
    assert all(texts[v][0] == float(f"1e{round(v)}") for v in levels[0][1])
    assert log_levels(1.0, 1.0, 800.0) == ([], {})


# ============================================================================== placement
def nice_steps(raw: float) -> list[float]:
    e = math.floor(math.log10(raw))
    return sorted(m * 10.0**k for k in (e - 1, e, e + 1) for m in (1, 2, 5))


def test_major_spacing_rule() -> None:
    """``linear_levels``: the major step is the largest 1, 2 or 5 times a power of ten that
    leaves pyqtgraph's number of intervals (``2.25 * sqrt(size / 300)``, at least 2.25)
    [``AxisItem.tickSpacing``]; majors are its multiples inside the range; minors (a half or a
    fifth of it) are at least ``MINOR_MIN_PX`` apart and never on a major."""
    rng = np.random.default_rng(5)
    for _ in range(400):
        lo = float(rng.uniform(-1e6, 1e6)) * 10.0 ** int(rng.integers(-8, 8))
        span = float(rng.uniform(1e-3, 1e3)) * 10.0 ** int(rng.integers(-6, 6))
        size = float(rng.uniform(100, 3_000))
        if span < MIN_SPAN_ULPS * math.ulp(abs(lo) + span):
            continue  # narrower than the view's zoom floor (TinyViewBox)
        levels = linear_levels(lo, lo + span, size)
        assert levels, (lo, span, size)
        step, majors = levels[0]
        raw = span / max(2.25, 2.25 * math.sqrt(size / 300.0))
        candidates = nice_steps(raw)
        fitting = [c for c in candidates if c <= raw * (1 + 1e-12)]
        assert step == pytest.approx(max(fitting), rel=1e-12), (lo, span, size)
        assert all(lo <= v <= lo + span for v in majors)
        for v in majors:  # multiples of the step (to float64 precision beyond 2**53 steps)
            assert math.isclose(v, round(v / step) * step, rel_tol=1e-12, abs_tol=step * 1e-6)
        if len(levels) > 1:
            minor, values = levels[1]
            assert minor * size / span >= MINOR_MIN_PX * (1 - 1e-9)
            assert not set(values) & set(majors)


def test_tick_placement_is_bounded_and_never_warns() -> None:
    cases = [
        (0.0, 1.0),
        (1.0, 0.0),  # inverted
        (-1.7e308, 1.7e308),  # the span overflows
        (1e300, 1e300 * (1 + 1e-15)),
        (1e15, 1e15 + 64 * math.ulp(1e15)),
        (-1e-300, 1e-300),
        (math.nan, 1.0),
        (0.0, math.inf),
        (3.0, 3.0),
    ]
    specs = [ROW_AXIS, NUMBER, AxisSpec("integer", "i"), time_spec("2020-01-01T00:00:00")]
    axes = [axis_item(spec, "bottom") for spec in specs]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for lo, hi in cases:
            for size in (0.0, 1.0, 700.0, 4_000.0):
                for axis in axes:
                    for log in (False, True):
                        axis.set_log(log)
                        levels = axis.tickValues(lo, hi, size)
                        assert isinstance(levels, list)
                        for spacing, values in levels:
                            assert len(values) <= TICKS_MAX
                            assert all(math.isfinite(v) for v in values)
                            texts = axis.tickStrings(values, 1.0, spacing)
                            assert len(texts) == len(values)


def test_tick_strings_are_plot_axes_texts(make_axes: Any) -> None:
    spec = time_spec("2020-06-01T12:00:00")
    axes = make_axes(spec)
    values = [0.0, 3_600.0, 7_200.0]
    assert axes.bottom.tickStrings(values, 1.0, 3_600.0) == pa.tick_texts(values, spec, 3_600.0)
    assert axes.left.tickStrings([0.25, 0.5], 1.0, 0.25) == pa.tick_texts([0.25, 0.5], NUMBER, 0.25)


# ============================================================================== items
def test_axis_item_picks_the_class_of_the_kind() -> None:
    assert type(axis_item(ROW_AXIS, "bottom")) is RowAxis
    for kind in ("number", "integer", "bool", "enum"):
        assert type(axis_item(AxisSpec(kind, kind), "left")) is ValueAxis
    for kind in ("time", "duration"):
        assert type(axis_item(AxisSpec(kind, kind), "right")) is TimeAxis  # type: ignore[arg-type]
    row = axis_item(ROW_AXIS, "bottom")
    with pytest.raises(ValueError, match="RowAxis draws"):
        row.set_spec(NUMBER)
    with pytest.raises(ValueError, match="orientation"):
        RowAxis("middle")  # type: ignore[arg-type]
    value = ValueAxis("left")
    assert value.spec.kind == "number"
    assert not value.autoSIPrefix
    assert value.autoSIPrefixScale == 1.0


def test_set_spec_changes_ticks_and_title(make_axes: Any) -> None:
    axes = make_axes(left=AxisSpec("number", "speed"))
    axes.set_ranges((0.0, 10.0), (0.0, 3.0))
    assert "speed" in axes.left.labelString()
    before = axes.left.tickValues(0.0, 3.0, 500.0)
    axes.left.set_spec(AxisSpec("integer", "count"))
    assert "count" in axes.left.labelString()
    after = axes.left.tickValues(0.0, 3.0, 500.0)
    assert all(v == int(v) for _, values in after for v in values)
    assert before != after
    axes.left.set_spec(AxisSpec("number", ""))  # no title: the label is hidden
    assert not axes.left.label.isVisible()
    axes.left.set_spec(AxisSpec("number", "a < b & c"))  # escaped HTML
    assert "a &lt; b &amp; c" in axes.left.labelString()


@pytest.mark.parametrize("theme", [LIGHT_THEME, DARK_THEME], ids=["light", "dark"])
def test_theme_colours_and_title_colour(make_axes: Any, theme: PlotTheme) -> None:
    axes = make_axes(theme=None)
    axis = axes.left
    axis.apply_theme(theme)
    assert axis.pen().color() == theme.axis
    assert axis.textPen().color() == theme.tick_text
    assert theme.label_text.name() in axis.labelString()
    red = QColor("#d93b3a")
    axis.set_title_color(red)  # a right-axis series' colour (5.2)
    assert red.name() in axis.labelString()
    axis.apply_theme(theme)  # the title keeps its own colour
    assert red.name() in axis.labelString()
    axis.set_title_color(None)
    assert theme.label_text.name() in axis.labelString()
    assert axis.pen().isCosmetic()
    assert axis.pen().width() == 1

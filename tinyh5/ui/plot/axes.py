"""The plot's axes (contract 4.4.3, 5.1) [PL15][PL16][UX13]. (pg): imports pyqtgraph.

Every axis is a :class:`PlotAxis` (a ``pg.AxisItem``) that carries a
:class:`~tinyh5.services.plot_axes.AxisSpec` and writes every tick text through
:func:`plot_axes.tick_texts <tinyh5.services.plot_axes.tick_texts>`, never through pyqtgraph's
own formatting:

* :class:`RowAxis`: the row index. Exact integer ticks with thousands separators
  ("9,999,999,999", "10,000,000,000"); pyqtgraph's default reads "9.99999e+09" and titles an
  axis "Row (x1e+09)" at 10^10 rows [PL15].
* :class:`ValueAxis`: numbers, integers, booleans and enums. Integer kinds tick only whole
  values; a bool axis ticks "False" and "True" at 0 and 1; an enum axis writes its labels when
  it has at most :data:`~tinyh5.services.plot_axes.ENUM_TICKS_MAX` (4.4.3's "EnumAxis", which
  2.3 lists, is this class with an enum spec). The SI prefix of 5.1 applies "only with units",
  and no ``ColumnSpec`` carries units for a non-time column in this milestone, so no axis ever
  uses it (M4_WAVE_1b, section 3).
* :class:`TimeAxis`: times and durations. A plot coordinate is seconds since the axis origin
  (``AxisSpec.origin`` in the column's own unit, never nanoseconds, rule 28); ticks are UTC
  instants that fall on round values of the calendar: whole seconds, minutes, hours, days, the
  first of a month, January 1 of a year (any year: computed with Python integers, so year 1,
  9999, -2000 and 12000 get ticks where pyqtgraph's ``DateAxisItem`` gives none [PL16][UX13]).

**Log axes.** The controller maps the data (``log10``, values <= 0 dropped) and pyqtgraph's
own log mode is never switched on (4.4.6). :meth:`PlotAxis.set_log` makes the axis place its
ticks at decades (and at 2..9 times a decade when they have room) of the log10 coordinates and
write ``10 ** v`` through the same formatting (4.4.3).

**Robustness.** Tick placement is overflow-safe (a span beyond ``DBL_MAX`` is taken in halves,
as 3.6 sets ranges [TS11]), never emits a NumPy warning, never raises into Qt (a failure is
logged once and the axis draws no ticks), and bounds every level to :data:`TICKS_MAX` ticks.

Thread: UI.
"""

from __future__ import annotations

import html
import math
import re
from fractions import Fraction
from typing import ClassVar, Final, Literal

import pyqtgraph as pg
from PySide6.QtGui import QColor, QPainter, QPicture

from tinyh5.services.plot_axes import ROW_AXIS, AxisKind, AxisSpec, tick_texts
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.theme import log_override_error

__all__ = [
    "MINOR_MIN_PX",
    "TICKS_MAX",
    "Orientation",
    "PlotAxis",
    "RowAxis",
    "TimeAxis",
    "ValueAxis",
    "axis_item",
    "linear_levels",
    "log_levels",
    "origin_seconds",
    "time_levels",
]

type Orientation = Literal["bottom", "left", "right"]
#: Tick levels as pyqtgraph's ``AxisItem.tickValues`` returns them: ``(spacing, values)``,
#: major ticks first.
type Levels = list[tuple[float, list[float]]]

#: At most this many ticks per level; a finer level is dropped (a safety bound, never reached
#: by the spacings chosen here).
TICKS_MAX: Final = 1_000
#: Minor ticks are drawn only when they are at least this many logical pixels apart.
MINOR_MIN_PX: Final = 8.0
#: Minor decades (2..9 times a power of ten) on a log axis need this many pixels per decade.
LOG_MINOR_DECADE_PX: Final = 60.0

_ORIENTATIONS: Final = frozenset({"bottom", "left", "right", "top"})
_INTEGER_KINDS: Final[frozenset[str]] = frozenset({"row", "integer", "bool", "enum"})
_TIME_KINDS: Final[frozenset[str]] = frozenset({"time", "duration"})
_DAY: Final = 86_400
#: Mean lengths used only to choose a calendar spacing and to report it to pyqtgraph.
_MONTH_S: Final = 2_629_746.0  # 365.2425 / 12 days
_YEAR_S: Final = 31_556_952.0  # 365.2425 days
#: The finest time step: 1 ns, the finest unit any column (or ``timefmt``) writes.
_FINEST_EXP: Final = -9
#: Steps of whole seconds up to two days, then weeks (times) or decimal days (durations).
_SECOND_STEPS: Final = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1_800, 3_600, 7_200)
_HOUR_STEPS: Final = (10_800, 21_600, 43_200, _DAY, 2 * _DAY)
_WEEK_STEPS: Final = (7 * _DAY, 14 * _DAY)
_MONTH_STEPS: Final = (1, 2, 3, 6)
_UNIT_RE: Final = re.compile(r"^(\d*)([A-Za-z]+)$")
_CALENDAR_UNITS: Final = frozenset({"Y", "M"})


# =============================================================================================
# tick placement (pure functions; the axes and GridLines call them through tickValues)
# =============================================================================================
def _intervals(size: float, density: float) -> float:
    """pyqtgraph's number of major intervals for an axis ``size`` pixels long
    (``AxisItem.tickSpacing``): at least 2.25, growing with the square root of the length."""
    return max(2.25, 2.25 * density * math.sqrt(max(size, 0.0) / 300.0))


def _decimal(mantissa: int, exponent: int) -> float:
    """``mantissa * 10 ** exponent`` correctly rounded (inf or 0.0 out of range, never an
    exception)."""
    return float(f"{mantissa}e{exponent}")


def _nice(raw: float) -> tuple[float, int, int]:
    """The largest ``m * 10 ** e`` (m in 1, 2, 5) not above ``raw``: ``(step, m, e)``;
    ``(0.0, 0, 0)`` when ``raw`` is not a positive finite number."""
    if not (raw > 0.0 and math.isfinite(raw)):
        return 0.0, 0, 0
    exp = math.floor(math.log10(raw))
    for e in (exp + 1, exp, exp - 1):
        for m in (5, 2, 1):
            step = _decimal(m, e)
            if 0.0 < step <= raw:
                return step, m, e
    return 0.0, 0, 0


def _multiples(lo: float, hi: float, step: float, *, skip_every: int = 0) -> list[float]:
    """``k * step`` for every integer ``k`` with ``lo <= k * step <= hi`` (empty when there
    would be more than :data:`TICKS_MAX`), leaving out every ``k`` divisible by
    ``skip_every`` when it is given (the minors that fall on a major tick, decided on the
    integer ``k``: far from 0 the float quotient cannot tell)."""
    if not step > 0.0:
        return []
    a, b = lo / step, hi / step
    if not (math.isfinite(a) and math.isfinite(b)):
        return []
    k0, k1 = math.ceil(a), math.floor(b)
    if k1 - k0 + 1 > TICKS_MAX:
        return []
    return [k * step for k in range(k0, k1 + 1) if not (skip_every and k % skip_every == 0)]


def _half_span(lo: float, hi: float) -> float:
    """Half of ``hi - lo``, finite for every pair of finite floats."""
    return hi / 2 - lo / 2


def linear_levels(
    lo: float, hi: float, size: float, *, density: float = 1.0, integer: bool = False
) -> Levels:
    """Ticks of the range ``[lo, hi]`` on an axis ``size`` pixels long, like pyqtgraph's
    (majors at the largest 1, 2 or 5 times a power of ten that leaves pyqtgraph's
    ``2.25 * sqrt(size / 300)`` intervals, at least 2.25; pyqtgraph's own estimate can pick a
    step one decade finer near a power of ten),
    plus one level of minor ticks (a half or a fifth of the major step) at least
    :data:`MINOR_MIN_PX` apart. ``integer``: both steps are whole numbers (row, integer, bool
    and enum axes never tick between values). Overflow-safe for any finite range."""
    lo, hi = (lo, hi) if lo <= hi else (hi, lo)
    if not (math.isfinite(lo) and math.isfinite(hi)) or not hi > lo or not size > 0.0:
        return []
    half = _half_span(lo, hi)
    major, m, e = _nice(half / _intervals(size, density) * 2.0)
    if integer and major < 1.0:
        major, m, e = 1.0, 1, 0
    if major == 0.0:
        return []
    majors = _multiples(lo, hi, major)
    if not majors:
        return []
    levels: Levels = [(major, majors)]
    px_per_unit = (size / 2.0) / half
    # finer candidates first: m = 1 -> 2e-1, 5e-1; m = 2 -> 1e0; m = 5 -> 1e0
    candidates = {1: ((2, e - 1), (5, e - 1)), 2: ((1, e),), 5: ((1, e),)}[m]
    for cm, ce in candidates:
        minor = _decimal(cm, ce)
        if integer and minor < 1.0:
            continue
        if minor * px_per_unit >= MINOR_MIN_PX:
            values = _multiples(lo, hi, minor, skip_every=round(major / minor))
            if values:
                levels.append((minor, values))
            break
    return levels


def log_levels(
    lo: float, hi: float, size: float, *, density: float = 1.0
) -> tuple[Levels, dict[float, tuple[float, float]]]:
    """Ticks of a log axis whose coordinates ``[lo, hi]`` are ``log10`` of the data.

    Returns the levels and, for every tick, ``(data value, text spacing)``: the value its text
    shows and the spacing that text is written at. With two or more decades in view the majors
    are decades (every 1, 2, 5, 10 … decades) and the minors 2..9 times each decade when a
    decade spans at least :data:`LOG_MINOR_DECADE_PX` (else the decades between the majors);
    with less, ticks fall at round data values (``linear_levels`` of ``10 ** lo .. 10 ** hi``,
    placed at their ``log10``)."""
    lo, hi = (lo, hi) if lo <= hi else (hi, lo)
    texts: dict[float, tuple[float, float]] = {}
    if not (math.isfinite(lo) and math.isfinite(hi)) or not hi > lo or not size > 0.0:
        return [], texts
    span = hi - lo
    if span >= 2.0 or not (lo > -300.0 and hi < 300.0):
        step, _, _ = _nice(span / _intervals(size, density))
        step = max(step, 1.0)
        majors = _multiples(lo, hi, step)
        if not majors:
            return [], texts
        levels: Levels = [(step, majors)]
        for v in majors:
            texts[v] = (_decimal(1, round(v)), _decimal(1, round(v)))
        decade_px = size / span
        if step == 1.0 and decade_px >= LOG_MINOR_DECADE_PX:
            minors: list[float] = []
            for d in range(math.floor(lo), math.ceil(hi) + 1):
                for k in range(2, 10):
                    v = d + math.log10(k)
                    if lo <= v <= hi and len(minors) < TICKS_MAX:
                        minors.append(v)
                        texts[v] = (k * _decimal(1, d), _decimal(1, d))
            if minors:
                levels.append((1.0, minors))
        elif step > 1.0 and decade_px >= MINOR_MIN_PX:
            minors = _multiples(lo, hi, 1.0, skip_every=round(step))
            for v in minors:
                texts[v] = (_decimal(1, round(v)), _decimal(1, round(v)))
            if minors:
                levels.append((1.0, minors))
        return levels, texts
    # less than two decades: round data values, placed at their log10
    a, b = 10.0**lo, 10.0**hi
    data = linear_levels(a, b, size, density=density)
    levels = []
    for spacing, values in data:
        placed = []
        for value in values:
            if value > 0.0:
                v = math.log10(value)
                placed.append(v)
                texts[v] = (value, spacing)
        if placed:
            levels.append((spacing, placed))
    return levels, texts


# -- calendar arithmetic (proleptic Gregorian, any year, Python integers) ----------------------
def _days_from_civil(y: int, m: int, d: int) -> int:
    """Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's algorithm)."""
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146_097 + doe - 719_468


def _civil_from_days(z: int) -> tuple[int, int, int]:
    """The (year, month, day) of day ``z`` since 1970-01-01."""
    z += 719_468
    era = z // 146_097
    doe = z - era * 146_097
    yoe = (doe - doe // 1_460 + doe // 36_524 - doe // 146_096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return yoe + era * 400 + (m <= 2), m, d


def _month_start(index: int) -> Fraction:
    """Seconds since 1970-01-01 of the first of month ``index`` (``year * 12 + month - 1``)."""
    year, month0 = divmod(index, 12)
    return Fraction(_days_from_civil(year, month0 + 1, 1) * _DAY)


def origin_seconds(axis: AxisSpec) -> Fraction | None:
    """The axis origin in exact seconds: since 1970-01-01 UTC for a time axis, of duration for
    a duration axis; None for other kinds or an origin no calendar can place. The same
    arithmetic as ``plot_axes`` (CF epoch plus origin times step; calendar units Y and M as
    days; else origin times ``unit_s``), so ``float(origin_seconds(a) - origin_seconds(b))``
    equals ``plot_axes.offset_s(a, b)``."""
    if axis.kind not in _TIME_KINDS:
        return None
    try:
        origin = Fraction(axis.origin)
        if axis.cf is not None:
            return Fraction(axis.cf.epoch_us, 10**6) + origin * Fraction(axis.cf.step_ns, 10**9)
        match = _UNIT_RE.match(axis.dt_unit) if axis.dt_unit else None
        if axis.kind == "time" and match is not None and match[2] in _CALENDAR_UNITS:
            count = int(match[1]) if match[1] else 1
            value = int(axis.origin) * count
            if match[2] == "Y":
                return Fraction(_days_from_civil(1970 + value, 1, 1) * _DAY)
            return _month_start(1970 * 12 + value)
        return origin * Fraction(*axis.unit_s)
    except (ValueError, OverflowError, TypeError, ZeroDivisionError):
        return None


def _fixed_ticks(lo: float, hi: float, base: Fraction, step: Fraction) -> list[float]:
    """Plot coordinates of the instants ``k * step`` (seconds from the epoch, or of duration)
    whose coordinate ``instant - base`` lies in ``[lo, hi]``."""
    a, b = (base + Fraction(lo)) / step, (base + Fraction(hi)) / step
    k0, k1 = math.ceil(a), math.floor(b)
    if k1 - k0 + 1 > TICKS_MAX:
        return []
    return [float(k * step - base) for k in range(k0, k1 + 1)]


def _month_ticks(lo: float, hi: float, base: Fraction, months: int) -> list[float]:
    """Coordinates of the firsts of months whose index is a multiple of ``months``."""
    start, stop = base + Fraction(lo), base + Fraction(hi)
    y, m, _ = _civil_from_days(math.floor(start / _DAY))
    index = y * 12 + m - 1
    index -= index % months
    out: list[float] = []
    while len(out) <= TICKS_MAX:
        instant = _month_start(index)
        if instant > stop:
            return out
        if instant >= start:
            out.append(float(instant - base))
        index += months
    return []


def _year_ticks(lo: float, hi: float, base: Fraction, years: int) -> list[float]:
    """Coordinates of January 1 of the years that are multiples of ``years``."""
    start, stop = base + Fraction(lo), base + Fraction(hi)
    y = _civil_from_days(math.floor(start / _DAY))[0]
    y -= y % years
    out: list[float] = []
    while len(out) <= TICKS_MAX:
        instant = Fraction(_days_from_civil(y, 1, 1) * _DAY)
        if instant > stop:
            return out
        if instant >= start:
            out.append(float(instant - base))
        y += years
    return []


type _Step = tuple[Literal["s", "month", "year"], Fraction]


def _step_seconds(step: _Step) -> float:
    kind, n = step
    if kind == "month":
        return float(n) * _MONTH_S
    if kind == "year":
        return float(n) * _YEAR_S
    return float(n)


def _time_ladder(raw: float, *, duration: bool) -> list[_Step]:
    """Candidate spacings around ``raw`` seconds, finest first: decimal fractions of a second
    (never below 1 ns: finer ticks would repeat their texts), the clock steps, then weeks,
    months and years (times) or decimal days (durations)."""
    steps: list[_Step] = []
    if raw < 1.0:
        _, _, e = _nice(raw)
        first = max(min(e, -1) - 1, _FINEST_EXP)
        steps.extend(
            ("s", Fraction(m) * Fraction(10) ** ee) for ee in range(first, 0) for m in (1, 2, 5)
        )
    steps.extend(("s", Fraction(s)) for s in _SECOND_STEPS + _HOUR_STEPS)
    if duration:
        _, _, e = _nice(raw / _DAY)
        steps.extend(
            ("s", Fraction(m * 10**ee * _DAY))
            for ee in range(max(e, 0) + 2)
            for m in (1, 2, 5)
            if m * 10**ee > 2
        )
        return steps
    steps.extend(("s", Fraction(s)) for s in _WEEK_STEPS)
    steps.extend(("month", Fraction(n)) for n in _MONTH_STEPS)
    _, _, e = _nice(raw / _YEAR_S)
    steps.extend(("year", Fraction(m * 10**ee)) for ee in range(max(e, 0) + 2) for m in (1, 2, 5))
    return steps


def _divides(fine: _Step, coarse: _Step) -> bool:
    """Every tick of ``coarse`` is also one of ``fine`` (minor ticks never split a major)."""
    fk, fn = fine
    ck, cn = coarse
    if fk == ck:
        return (cn / fn).denominator == 1
    if fk == "month" and ck == "year":
        return (cn * 12 / fn).denominator == 1
    return fk == "s" and ck in ("month", "year") and _DAY % fn == 0 and fn <= _DAY


def _ticks_of(step: _Step, lo: float, hi: float, base: Fraction) -> list[float]:
    kind, n = step
    if kind == "month":
        return _month_ticks(lo, hi, base, int(n))
    if kind == "year":
        return _year_ticks(lo, hi, base, int(n))
    return _fixed_ticks(lo, hi, base, n)


def time_levels(
    lo: float,
    hi: float,
    size: float,
    base: Fraction,
    *,
    duration: bool = False,
    density: float = 1.0,
) -> Levels:
    """Ticks of a time (``duration=False``) or duration axis whose coordinates ``[lo, hi]`` are
    seconds since an origin ``base`` seconds after 1970-01-01 UTC (or of duration). Majors fall
    on round instants (whole multiples of a clock step from the epoch, firsts of months,
    January 1 of years); minors on a finer step that divides the major one, at least
    :data:`MINOR_MIN_PX` apart. The spacing reported for a calendar level is its mean length
    in seconds (pyqtgraph uses it only to choose text precision)."""
    lo, hi = (lo, hi) if lo <= hi else (hi, lo)
    if not (math.isfinite(lo) and math.isfinite(hi)) or not hi > lo or not size > 0.0:
        return []
    half = _half_span(lo, hi)
    raw = half / _intervals(size, density) * 2.0
    if not raw > 0.0:
        return []
    ladder = _time_ladder(raw, duration=duration)
    fitting = [s for s in ladder if _step_seconds(s) <= raw]
    major = fitting[-1] if fitting else ladder[0]
    majors = _ticks_of(major, lo, hi, base)
    if not majors:
        return []
    levels: Levels = [(_step_seconds(major), majors)]
    px_per_s = (size / 2.0) / half
    for fine in reversed([s for s in ladder if _step_seconds(s) < _step_seconds(major)]):
        if _step_seconds(fine) * px_per_s < MINOR_MIN_PX:
            break
        if _divides(fine, major):
            seen = set(majors)
            minors = [v for v in _ticks_of(fine, lo, hi, base) if v not in seen]
            if minors:
                levels.append((_step_seconds(fine), minors))
            break
    return levels


# =============================================================================================
# the axis items
# =============================================================================================
class PlotAxis(pg.AxisItem):
    """A pyqtgraph axis that shows one :class:`AxisSpec` (see the module docstring).

    ``KINDS`` are the spec kinds a class accepts; :func:`axis_item` picks the class for a
    spec. Additions to contract 4.4.3 (the view needs them): :meth:`set_log`,
    :meth:`apply_theme` and :meth:`set_title_color`; :attr:`spec` and :attr:`log`."""

    KINDS: ClassVar[frozenset[str]] = frozenset()
    DEFAULT_SPEC: ClassVar[AxisSpec] = AxisSpec("number", "")

    def __init__(
        self,
        orientation: Orientation = "bottom",
        axis: AxisSpec | None = None,
        *,
        theme: PlotTheme | None = None,
        parent=None,
    ) -> None:
        if orientation not in _ORIENTATIONS:
            raise ValueError(f"unknown axis orientation {orientation!r}")
        super().__init__(orientation, parent=parent)
        self.enableAutoSIPrefix(False)  # [PL15]: no "(x1e+09)", no SI prefix (no units in M4)
        self.autoSIPrefixScale = 1.0
        spec = axis if axis is not None else self.DEFAULT_SPEC
        self._check(spec)
        self._spec = spec
        self._log = False
        self._title_color: QColor | None = None
        self._label_color: QColor | None = None
        self._title_key: tuple[str, str | None] | None = None
        self._texts: dict[float, tuple[float, float]] = {}
        self._levels_key: tuple[object, ...] | None = None
        self._levels: Levels = []
        if theme is not None:
            self.apply_theme(theme)  # also shows the title
        else:
            self._update_title()

    # -- public API ------------------------------------------------------------------------
    @property
    def spec(self) -> AxisSpec:
        """The spec whose ticks and title the axis shows."""
        return self._spec

    @property
    def log(self) -> bool:
        """True when the axis ticks log10 coordinates (:meth:`set_log`)."""
        return self._log

    def set_spec(self, axis: AxisSpec) -> None:
        """Show ``axis``: its kind's ticks and its title. ``ValueError`` when this class does
        not draw that kind (:func:`axis_item` builds the right one)."""
        self._check(axis)
        if axis == self._spec:
            return
        self._spec = axis
        self._invalidate()
        self._update_title()

    def set_log(self, on: bool) -> None:
        """Tick the axis as log10 coordinates (texts ``10 ** v``), or linearly again."""
        on = bool(on)
        if on != self._log:
            self._log = on
            self._invalidate()

    def apply_theme(self, theme: PlotTheme) -> None:
        """The theme's colours: axis line and tick marks ``theme.axis``, tick texts
        ``theme.tick_text``, the title ``theme.label_text`` (or :meth:`set_title_color`'s)."""
        # pyqtgraph's setPen/setTextPen also recolour the title (labelStyle); _update_title
        # then applies the title's own colour
        self.setPen(pg.mkPen(QColor(theme.axis), width=1))
        self.setTextPen(pg.mkPen(QColor(theme.tick_text), width=1))
        self._label_color = QColor(theme.label_text)
        self._title_key = None
        self._update_title()

    def set_title_color(self, color: QColor | None) -> None:
        """The title's colour: a right-axis series' colour (5.2), or None for the theme's."""
        self._title_color = None if color is None else QColor(color)
        self._update_title()

    def text_of(self, value: float, spacing: float) -> str:
        """The text of a tick at ``value`` (a coordinate of this axis) at ``spacing``."""
        return self.tickStrings([value], 1.0, spacing)[0]

    def settle_text_space(self) -> bool:
        """Size a left or right axis for its tick texts now; True when its width changed.
        pyqtgraph sizes it while it paints the axis, so a wider text re-lays the plot out one
        frame later and a cached scatter renders twice (P4: 70-110 ms a render of 200,000
        points on CI's Windows runner). This runs the paint's own measuring pass
        (``generateDrawSpecs`` on a ``QPicture`` painter with the tick font, as
        ``AxisItem.paint``); the caller lays the plot out again before the next frame (the
        view's ``set_ranges``). The paint draws the ticks as before."""
        if self.orientation not in ("left", "right") or not self.isVisible():
            return False
        before = self.minimumWidth()
        picture = QPicture()
        painter = QPainter(picture)
        try:
            if self.style["tickFont"]:
                painter.setFont(self.style["tickFont"])
            self.generateDrawSpecs(painter)
        finally:
            painter.end()
        return bool(self.minimumWidth() != before)

    # -- pyqtgraph overrides -----------------------------------------------------------------
    def tickValues(self, min_val, max_val, size):  # noqa: N802
        try:
            lo, hi = float(min_val), float(max_val)
            size = float(size)
            key = (lo, hi, size, self._log, self._spec, self._tickDensity)
            if key != self._levels_key:
                self._levels = self._compute_levels(lo, hi, size)
                self._levels_key = key
            return [(spacing, list(values)) for spacing, values in self._levels]
        except Exception:
            log_override_error(self, "tickValues")
            return []

    def tickStrings(self, values, _scale, spacing):  # noqa: N802
        try:
            ticks = [float(v) for v in values]
            if self._log:
                return [self._log_text(v) for v in ticks]
            step = float(spacing) if spacing is not None else math.nan
            return tick_texts(ticks, self._spec, step)
        except Exception:
            log_override_error(self, "tickStrings")
            return ["" for _ in values]

    # -- internals ---------------------------------------------------------------------------
    def _check(self, axis: AxisSpec) -> None:
        if axis.kind not in self.KINDS:
            raise ValueError(
                f"{type(self).__name__} draws {sorted(self.KINDS)} axes, not {axis.kind!r}"
            )

    def _invalidate(self) -> None:
        self._levels_key = None
        self.picture = None
        self.update()

    def _update_title(self) -> None:
        """Show the spec's title in its colour; a no-op when neither changed (``setLabel``
        re-lays the label's HTML)."""
        title = self._spec.title
        color = self._title_color or self._label_color
        key = (title, None if color is None else color.name(QColor.NameFormat.HexArgb))
        if key == self._title_key:
            return
        self._title_key = key
        if not title:
            self.setLabel(None)
            return
        style = {"color": color.name()} if color is not None else {}
        self.setLabel(html.escape(title), **style)

    def _compute_levels(self, lo: float, hi: float, size: float) -> Levels:
        density = float(self._tickDensity)
        if self._log:
            levels, self._texts = log_levels(lo, hi, size, density=density)
            return levels
        self._texts = {}
        return self._linear(lo, hi, size, density)

    def _linear(self, lo: float, hi: float, size: float, density: float) -> Levels:
        return linear_levels(
            lo, hi, size, density=density, integer=self._spec.kind in _INTEGER_KINDS
        )

    def _log_text(self, value: float) -> str:
        known = self._texts.get(value)
        if known is None:
            decade = math.floor(value + 1e-9)
            data = 10.0**value if value < 308.0 else math.inf
            known = (data, _decimal(1, decade))
        data, spacing = known
        return tick_texts([data], self._spec, spacing)[0]


class RowAxis(PlotAxis):
    """The row index: exact integer ticks ``f"{v:,}"`` (non-integer and negative positions get
    none), no SI prefix, titled "Row" [PL15]."""

    KINDS: ClassVar[frozenset[str]] = frozenset({"row"})
    DEFAULT_SPEC: ClassVar[AxisSpec] = ROW_AXIS


class ValueAxis(PlotAxis):
    """Numbers, integers, booleans and enums (5.1). Integer kinds tick whole values only; a
    bool axis ticks 0 and 1 ("False", "True"); an enum axis writes its labels when it has at
    most ``ENUM_TICKS_MAX`` (every series on the axis sharing them, ``shared_axis``)."""

    KINDS: ClassVar[frozenset[str]] = frozenset({"number", "integer", "bool", "enum"})
    DEFAULT_SPEC: ClassVar[AxisSpec] = AxisSpec("number", "")

    def _linear(self, lo: float, hi: float, size: float, density: float) -> Levels:
        if self._spec.kind == "bool":
            values = [v for v in (0.0, 1.0) if min(lo, hi) <= v <= max(lo, hi)]
            return [(1.0, values)] if values else []
        return super()._linear(lo, hi, size, density)


class TimeAxis(PlotAxis):
    """Times (UTC) and durations: ticks at round instants from the axis origin (module
    docstring), texts through ``plot_axes.tick_texts`` in the column's own unit [PL16][UX13].
    An origin no calendar can place falls back to round numbers of seconds."""

    KINDS: ClassVar[frozenset[str]] = frozenset({"time", "duration"})
    DEFAULT_SPEC: ClassVar[AxisSpec] = AxisSpec("time", "")

    def _linear(self, lo: float, hi: float, size: float, density: float) -> Levels:
        base = origin_seconds(self._spec)
        if base is None:
            return linear_levels(lo, hi, size, density=density)
        return time_levels(
            lo, hi, size, base, duration=self._spec.kind == "duration", density=density
        )


_CLASSES: Final[tuple[type[PlotAxis], ...]] = (RowAxis, TimeAxis, ValueAxis)


def axis_item(
    axis: AxisSpec, orientation: Orientation, *, theme: PlotTheme | None = None
) -> PlotAxis:
    """A new axis for ``axis`` on side ``orientation``: :class:`RowAxis` for the row index,
    :class:`TimeAxis` for times and durations, :class:`ValueAxis` otherwise."""
    kind: AxisKind = axis.kind
    for cls in _CLASSES:
        if kind in cls.KINDS:
            return cls(orientation, axis, theme=theme)
    raise ValueError(f"no axis draws kind {kind!r}")

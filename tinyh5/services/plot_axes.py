"""What a column becomes on a plot axis (Qt-free, I/O-free, pure; thread: any).

Contract 4.2.2 and 5.1. A grid column (:class:`~tinyh5.services.colspec.ColumnSpec`) is plotted
through four steps, each a function here:

* :func:`plottable` / :func:`x_capable`: whether the column can be a series (Y) or the X axis,
  and the kind word of 4.6 when it cannot ("text", "opaque bytes", ...).
* :func:`numeric_block`: read values (the column's ``read_dtype``) to aggregation values, the
  numbers the Decimator and the statistics work on (:func:`agg_dtype_for` names their dtype):
  bool as uint8, enum as its base integer, bitfield as the unsigned integer of its size,
  complex through the selected part, datetime64 / timedelta64 as int64 counts of their unit
  (NaT = ``decimate.NAT``), HDF5 TIME through ``timefmt`` to int64 microseconds (PyTables
  Time64) or seconds; CF and pandas time numbers unchanged (M4 commutes with the increasing
  map to instants).
* :func:`to_coords`: aggregation values to float64 plot coordinates. Time and duration axes
  are seconds since the axis' ``origin`` (in the column's own units, never nanoseconds:
  ``M8[s]`` 9999-12-31 times 10**9 wraps int64), with the difference taken in int64 while both
  magnitudes stay below 2**62, else in float64 [PL11][UX13].
* :func:`tick_texts`, :func:`value_text`, :func:`time_texts`, :func:`row_text`: texts. Ticks
  are exact integers for rows and integer kinds (``10,000,000,000``, no SI prefix [PL15]),
  UTC times at the precision the spacing needs, computed with Python integers so years from
  -2000 to 12000 and a 1 µs span get labels [PL16] (a tick no datetime can show is left
  blank). Readouts and CSV time texts are the grid's own cell texts (``cells.format_cell`` /
  ``format_column``), with two designed additions of 5.1: an enum label is followed by its
  value (``RED (0)``) and a complex value shows the plotted part first
  (``|z| 1.4142135623730951 (1.0+1.0j)``).

Several series on one side share an axis (:func:`shared_axis`): series of one time kind keep
time ticks, placed by :func:`offset_s` from the first series' origin; a mix of kinds is a
number axis on which a time series is drawn as seconds since its own origin.

Additions to contract 4.2.2 (reported to the lead): :class:`AxisSpec` carries the series'
``column`` and complex ``part`` (so :func:`value_text` renders exactly as the grid does);
:func:`axis_for` takes an optional ``name`` (the series label, used as the title of a plain
dataset's axis); :data:`ROW_AXIS`, :func:`agg_dtype_for` and :func:`part_suffix`.
"""

from __future__ import annotations

import functools
import math
import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Final, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.decimate import NAT, Selector, agg_dtype, to_real
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.services import timefmt
from tinyh5.services.cells import NumberFormat, format_cell, format_column
from tinyh5.services.colspec import ColumnKind, ColumnSpec
from tinyh5.services.describe import display_text
from tinyh5.services.timefmt import TimeAxis

__all__ = [
    "ENUM_TICKS_MAX",
    "ROW_AXIS",
    "AxisKind",
    "AxisSpec",
    "agg_dtype_for",
    "axis_for",
    "numeric_block",
    "offset_s",
    "part_suffix",
    "plottable",
    "row_text",
    "shared_axis",
    "tick_texts",
    "time_texts",
    "to_coords",
    "value_text",
    "x_capable",
]

type AxisKind = Literal["row", "number", "integer", "bool", "enum", "time", "duration"]

#: Enum labels are written as ticks up to this many labels; more labels give integer ticks.
ENUM_TICKS_MAX: Final = 32

_AXIS_KINDS: Final = frozenset(get_args(AxisKind.__value__))
_TIME_KINDS: Final[frozenset[str]] = frozenset(
    {"datetime64", "pandas_datetime", "cf_time", "time64", "unix_time"}
)
_DURATION_KINDS: Final[frozenset[str]] = frozenset({"timedelta64", "pandas_timedelta"})
_NUMBER_KINDS: Final[frozenset[str]] = frozenset(
    {"float", "int", "bool", "enum", "bitfield", "complex"}
)
_PLOTTABLE_KINDS: Final = _NUMBER_KINDS | _TIME_KINDS | _DURATION_KINDS
#: Why a column of each other kind cannot be plotted (the {kind} of contract 4.6).
_REASONS: Final[Mapping[str, str]] = {
    "text": "text",
    "vlunicode": "text",
    "opaque": "opaque bytes",
    "array": "fixed-size arrays",
    "vlen": "variable-length sequences",
    "object_ref": "object references",
    "region_ref": "region references",
    "pickled": "pandas Python objects (pickles)",
    "unsupported": "values of a type TinyH5 cannot read as numbers",
}
_UNREADABLE: Final = _REASONS["unsupported"]

_UTC_SUFFIX: Final = " (UTC)"
_DEFAULT_TITLE: Final = "Value"
_TITLE_MAX: Final = 120
#: Contract 5.3: what a complex part adds to series names and axis titles.
_PART_SUFFIX: Final[Mapping[Selector, str]] = {
    Selector.VALUE: " · |z|",
    Selector.ABS: " · |z|",
    Selector.PHASE: " · arg z (radians)",
    Selector.REAL: " · Re z",
    Selector.IMAG: " · Im z",
}
#: Contract 5.1: the part's symbol at the start of a complex readout.
_PART_SYMBOL: Final[Mapping[Selector, str]] = {
    Selector.VALUE: "|z|",
    Selector.ABS: "|z|",
    Selector.PHASE: "arg z",
    Selector.REAL: "Re z",
    Selector.IMAG: "Im z",
}

#: Magnitudes below which an int64 difference cannot overflow (rule 28).
_LIMIT: Final = 2**62
#: Seconds per NumPy time unit, exact.
_UNIT_SECONDS: Final[Mapping[str, Fraction]] = {
    "W": Fraction(7 * 86_400),
    "D": Fraction(86_400),
    "h": Fraction(3_600),
    "m": Fraction(60),
    "s": Fraction(1),
    "ms": Fraction(1, 10**3),
    "us": Fraction(1, 10**6),
    "ns": Fraction(1, 10**9),
    "ps": Fraction(1, 10**12),
    "fs": Fraction(1, 10**15),
    "as": Fraction(1, 10**18),
}
#: Calendar units: instants are mapped to days (exact), durations use NumPy's mean lengths.
_CALENDAR_UNITS: Final = frozenset({"Y", "M"})
_MEAN_SECONDS: Final[Mapping[str, Fraction]] = {"Y": Fraction(31_556_952), "M": Fraction(2_629_746)}
#: Largest |count| of a calendar unit whose day number stays below 2**62 (no silent wrap).
_CALENDAR_SAFE: Final[Mapping[str, int]] = {"Y": _LIMIT // 366, "M": _LIMIT // 31}
_UNIT_RE: Final = re.compile(r"^(\d*)([A-Za-z]+)$")
#: Tick instants are computed in units of 10**-k s; their whole seconds stay below this.
_TICK_SECONDS_MAX: Final = 2**62
_DEFAULT_FORMAT: Final = NumberFormat()


@dataclass(frozen=True, slots=True)
class AxisSpec:
    """What one axis (or one series on an axis) shows.

    ``origin`` is plot coordinate 0 of a time or duration axis, in the column's aggregation
    units (normally its first finite value); it is never converted to nanoseconds. ``unit_s``
    is the exact number of seconds per aggregation unit as ``(numerator, denominator)``
    (for the calendar units ``Y`` and ``M`` of an instant, values are first mapped to days
    and ``unit_s`` is a day). ``dt_unit`` is the datetime64/timedelta64 unit of the aggregation
    values ("" for CF numbers, whose instants come from ``cf``). ``labels`` are an enum's,
    ``exact_ints`` marks int64/uint64 data whose readout must use the stored values.

    ``column`` and ``part`` (additions to contract 4.2.2) are the series' own column spec and
    complex part, from which :func:`value_text` renders readouts exactly as the grid renders
    cells; a shared axis (:func:`shared_axis`) of several series has none."""

    kind: AxisKind
    title: str
    origin: int | float = 0
    unit_s: tuple[int, int] = (1, 1)
    dt_unit: str = ""
    cf: TimeAxis | None = None
    labels: Mapping[int, str] | None = None
    exact_ints: bool = False
    column: ColumnSpec | None = None
    part: Selector = Selector.VALUE

    def __post_init__(self) -> None:
        if self.kind not in _AXIS_KINDS:
            raise ValueError(f"unknown axis kind {self.kind!r}")
        num, den = self.unit_s
        num, den = operator.index(num), operator.index(den)
        if num <= 0 or den <= 0:
            raise ValueError(f"unit_s must be two positive integers, not {self.unit_s!r}")
        object.__setattr__(self, "unit_s", (num, den))
        object.__setattr__(self, "origin", _plain_origin(self.origin))
        object.__setattr__(self, "part", Selector(self.part))


def _plain_origin(origin: object) -> int | float:
    """``origin`` as a Python int (integers, integral NumPy values) or a finite float."""
    if isinstance(origin, (bool, np.bool_)):
        return int(origin)
    if isinstance(origin, (int, np.integer)):
        return int(origin)
    if isinstance(origin, (float, np.floating)):
        value = float(origin)
        if not math.isfinite(value):
            raise ValueError(f"an axis origin must be finite, not {value!r}")
        return value
    raise TypeError(f"an axis origin must be a number, not {type(origin).__name__}")


#: The X axis of the row index (contract 5.1: exact integer ticks, readout "Row 9,999,999,999").
ROW_AXIS: Final = AxisSpec(kind="row", title="Row")


# ------------------------------------------------------------------------------- kinds
def plottable(spec: ColumnSpec) -> str | None:
    """``None`` when the column can be plotted (float, int, bool, enum, bitfield, complex and
    the time kinds), else the kind word of contract 4.6: "text", "opaque bytes", "fixed-size
    arrays", "variable-length sequences", "object references", "region references", "pandas
    Python objects (pickles)" or "values of a type TinyH5 cannot read as numbers"."""
    kind: str = spec.kind
    if kind in _PLOTTABLE_KINDS:
        rd = spec.dtype.read_dtype
        if rd is None or spec.dtype.unsupported_reason is not None:
            return _UNREADABLE
        if kind in ("time64", "unix_time"):
            return None if rd.kind == "V" and rd.itemsize in (1, 2, 4, 8) else _UNREADABLE
        if kind in ("datetime64", "timedelta64"):
            return None if rd.kind in "mM" and _dt_unit_of(rd) else _UNREADABLE
        if kind == "complex":
            return None if rd.kind == "c" else _UNREADABLE
        if kind == "bool":
            return None if rd.kind in "biu" else _UNREADABLE
        return None if rd.kind in "iuf" and rd.fields is None else _UNREADABLE
    return _REASONS.get(kind, _UNREADABLE)


def x_capable(spec: ColumnSpec) -> bool:
    """True when the column can be the X axis: plottable and not complex (bool, enum and
    bitfield columns can be X)."""
    return spec.kind != "complex" and plottable(spec) is None


def part_suffix(part: Selector) -> str:
    """What a complex part adds to a series name or axis title (contract 5.3):
    " · |z|", " · arg z (radians)", " · Re z", " · Im z"."""
    return _PART_SUFFIX[Selector(part)]


def _refuse(spec: ColumnSpec) -> ValueError:
    reason = plottable(spec)
    name = display_text(spec.name) if spec.name else "the dataset"
    return ValueError(f"'{name}' holds {reason}, which cannot be plotted.")


def _plain_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    """``dtype`` without h5py's metadata (enum labels, vlen markers), in native byte order."""
    plain = np.dtype(dtype.str)
    return plain if plain.isnative else plain.newbyteorder("=")


def _dt_unit_of(dtype: np.dtype[Any]) -> str:
    """The unit of a datetime64/timedelta64 dtype as text ("ns", "10s"; "" when generic)."""
    unit, count = np.datetime_data(dtype)
    if unit == "generic":
        return ""
    return str(unit) if count == 1 else f"{count}{unit}"


def _split_unit(dt_unit: str) -> tuple[int, str]:
    match = _UNIT_RE.match(dt_unit)
    if match is None:
        raise ValueError(f"unknown time unit {dt_unit!r}")
    count = int(match[1]) if match[1] else 1
    return count, match[2]


def _unit_seconds(dt_unit: str, *, instant: bool) -> Fraction:
    """Seconds per ``dt_unit``. Instants in a calendar unit (Y, M) are mapped to days first, so
    their unit is a day; durations use NumPy's mean year and month."""
    count, base = _split_unit(dt_unit)
    if base in _CALENDAR_UNITS:
        if instant:
            return Fraction(86_400)
        return _MEAN_SECONDS[base] * count
    seconds = _UNIT_SECONDS.get(base)
    if seconds is None:
        raise ValueError(f"unknown time unit {dt_unit!r}")
    return seconds * count


def _time_unit(spec: ColumnSpec) -> str:
    """The datetime64/timedelta64 unit of a time column's aggregation values."""
    kind: str = spec.kind
    rd = spec.dtype.read_dtype
    if kind in ("datetime64", "timedelta64") and rd is not None and rd.kind in "mM":
        return _dt_unit_of(rd)
    if kind == "time64":
        return "us"
    if kind == "unix_time":
        return "s"
    return spec.time_unit or "ns"  # pandas columns: the stored unit


def agg_dtype_for(spec: ColumnSpec, part: Selector = Selector.VALUE) -> np.dtype[Any]:
    """The dtype :func:`numeric_block` gives the column's values (``SeriesInfo.dtype``): uint8
    for bool, the native base integer for enums, the unsigned integer of a bitfield's size,
    float32/float64 for a complex part, int64 for datetime64, timedelta64 and HDF5 TIME,
    float64 for floats wider than float64 (long double on Linux), else
    ``decimate.agg_dtype`` of the read dtype. ``ValueError`` when the column is not
    plottable."""
    if plottable(spec) is not None:
        raise _refuse(spec)
    kind: str = spec.kind
    rd = spec.dtype.read_dtype
    if rd is None:  # plottable() refuses it; for the type checker
        raise _refuse(spec)
    if kind == "bool":
        return np.dtype(np.uint8)
    if kind == "bitfield":
        return np.dtype(f"u{rd.itemsize}")
    if kind in ("time64", "unix_time", "datetime64", "timedelta64"):
        return np.dtype(np.int64)
    if kind == "complex":
        return agg_dtype(rd, Selector(part))
    plain = _plain_dtype(rd)
    if plain.kind == "f" and plain.itemsize > 8:
        return np.dtype(np.float64)
    return agg_dtype(plain)


# ------------------------------------------------------------------------------- values
def numeric_block(values: NDArray[Any], spec: ColumnSpec, part: Selector) -> NDArray[Any]:
    """Read values of ``spec``'s column (any shape, its ``read_dtype``) as aggregation values
    of :func:`agg_dtype_for` (contract 5.1): bool -> uint8 0/1, enum -> base int, bitfield ->
    unsigned, complex -> ``decimate.to_real(part)``, datetime64 / timedelta64 -> int64 counts
    of their unit (NaT = ``NAT``), HDF5 TIME (time64, unix_time) through ``timefmt`` to
    datetime64 then int64 (microseconds, seconds); CF and pandas numbers unchanged. A view of
    ``values`` where no conversion is needed. ``ValueError`` for a column that cannot be
    plotted."""
    if plottable(spec) is not None:
        raise _refuse(spec)
    a = np.asarray(values)
    kind: str = spec.kind
    if kind == "bool":
        if a.dtype.kind == "b":
            return a.view(np.uint8)
        nonzero: NDArray[np.bool_] = np.asarray(a != 0)
        return nonzero.view(np.uint8)
    if kind in ("time64", "unix_time"):
        unit = "us" if kind == "time64" else "s"
        if a.dtype.kind == "M":  # already decoded
            dt = a if _dt_unit_of(a.dtype) == unit and a.dtype.isnative else a.astype(f"M8[{unit}]")
        elif kind == "time64":
            dt = timefmt.pytables_time64(a, spec.dtype.byte_order)[0]
        else:
            dt = timefmt.unix_time(a, spec.dtype.byte_order)
        return np.asarray(dt).view(np.int64).reshape(a.shape)
    if kind == "bitfield" and a.dtype.kind in "iu":
        unsigned = a.view(np.dtype(f"{a.dtype.str[0]}u{a.dtype.itemsize}"))
        return (
            unsigned
            if unsigned.dtype.isnative
            else unsigned.astype(unsigned.dtype.newbyteorder("="))
        )
    if kind == "complex":
        return to_real(a, Selector(part))
    if a.dtype.metadata:
        a = a.view(np.dtype(a.dtype.str))
    if a.dtype.kind == "f" and a.dtype.itemsize > 8:
        return a.astype(np.float64)
    return to_real(a)


def _nat_mask(a: NDArray[Any]) -> NDArray[np.bool_] | None:
    """Where an int64 block holds ``NAT`` (non-finite in every int64 column, D-6)."""
    if a.dtype == np.int64:
        bad = np.asarray(a == NAT)
        return bad if bad.any() else None
    return None


def _scale(d: NDArray[np.float64], num: int, den: int) -> NDArray[np.float64]:
    """``d * num / den`` in float64 (a division by an exact power of ten rounds once)."""
    if num == 1 and den == 1:
        return d
    if den == 1:
        return d * float(num)
    if num == 1:
        return d / float(den)
    return d * float(num) / float(den)


def _calendar_days(a: NDArray[Any], dt_unit: str) -> NDArray[np.int64]:
    """int64 counts of a calendar unit (Y, M) as day numbers since 1970 (NaT kept; counts whose
    day number would leave int64 become NaT instead of wrapping)."""
    count, base = _split_unit(dt_unit)
    ints = np.asarray(a, dtype=np.int64)
    safe = _CALENDAR_SAFE[base] // count
    out_of_range = (ints != NAT) & ((ints > safe) | (ints < -safe))
    clean = np.where(out_of_range, NAT, ints).astype(np.int64)
    days: NDArray[np.int64] = clean.view(f"M8[{dt_unit}]").astype("M8[D]").view(np.int64)
    return days


def _calendar_origin_days(origin: int | float, dt_unit: str) -> int:
    count, base = _split_unit(dt_unit)
    value = int(origin)
    safe = _CALENDAR_SAFE[base] // count
    if not -safe <= value <= safe:
        raise ValueError(f"the origin {value} {dt_unit} is too far from 1970")
    return int(
        np.array([value], dtype=np.int64).view(f"M8[{dt_unit}]").astype("M8[D]").view(np.int64)[0]
    )


def _scale_ints(d: NDArray[np.int64], num: int, den: int) -> NDArray[np.float64]:
    """``d * num / den`` of exact int64 differences: a sub-unit ``den`` splits ``d`` into whole
    units and a remainder (``q + r / den``), so the result is rounded once even where ``d``
    itself has no float64 (an int64 nanosecond count above 2**53)."""
    if num == 1 and den > 1:
        whole, rest = np.divmod(d, np.int64(den))
        out: NDArray[np.float64] = whole.astype(np.float64)
        out += rest.astype(np.float64) / float(den)
        return out
    return _scale(d.astype(np.float64), num, den)


def _difference(a: NDArray[Any], origin: int | float, num: int, den: int) -> NDArray[np.float64]:
    """``(a - origin) * num / den`` in float64: the difference in int64 when every value and
    the origin are below 2**62 in magnitude (exact, then rounded once), else in float64;
    ``NAT`` -> NaN."""
    if a.size == 0:
        return np.empty(a.shape, dtype=np.float64)
    if a.dtype.kind in "iu" and isinstance(origin, int) and -_LIMIT < origin < _LIMIT:
        if a.dtype.kind == "u":
            if int(a.max()) < _LIMIT:
                diff = a.astype(np.int64) - np.int64(origin)
                return _scale_ints(diff, num, den)
        else:
            a64 = a.astype(np.int64, copy=False)
            bad = _nat_mask(a64)
            vals = a64 if bad is None else np.where(bad, np.int64(origin), a64)
            if int(vals.min()) > -_LIMIT and int(vals.max()) < _LIMIT:
                out = _scale_ints(vals - np.int64(origin), num, den)
                if bad is not None:
                    out[bad] = np.nan
                return out
    with np.errstate(over="ignore", invalid="ignore"):
        f = a.astype(np.float64)
        bad = _nat_mask(a) if a.dtype == np.int64 else None
        d = f - float(origin)
        out = _scale(d, num, den)
    if bad is not None:
        out[bad] = np.nan
    return out


def _is_calendar(axis: AxisSpec) -> bool:
    """A time axis in calendar units (Y, M), whose instants are mapped to days."""
    return (
        axis.kind == "time"
        and axis.cf is None
        and bool(axis.dt_unit)
        and _split_unit(axis.dt_unit)[1] in _CALENDAR_UNITS
    )


def _time_coords(a: NDArray[Any], axis: AxisSpec) -> NDArray[np.float64]:
    num, den = axis.unit_s
    origin = axis.origin
    if a.dtype.kind in "mM":
        unit = _dt_unit_of(a.dtype)
        native = a if a.dtype.isnative else a.astype(a.dtype.newbyteorder("="))
        ints = native.view(np.int64)
        if axis.dt_unit and unit and unit != axis.dt_unit and axis.cf is None:
            # Another unit than the axis': seconds in float64, relative to the axis origin.
            per = _unit_seconds(unit, instant=a.dtype.kind == "M")
            if _split_unit(unit)[1] in _CALENDAR_UNITS and a.dtype.kind == "M":
                ints = _calendar_days(ints, unit)
            with np.errstate(over="ignore", invalid="ignore"):
                seconds = ints.astype(np.float64) * float(per)
                out = seconds - float(_origin_seconds(axis))
            bad = _nat_mask(ints)
            if bad is not None:
                out[bad] = np.nan
            return out
        a = ints
    if _is_calendar(axis):
        days = _calendar_days(a, axis.dt_unit)
        return _difference(days, _calendar_origin_days(origin, axis.dt_unit), 86_400, 1)
    return _difference(a, origin, num, den)


def _plain_coords(a: NDArray[Any]) -> NDArray[np.float64]:
    if a.dtype.kind in "mM":
        a = (
            a.view(np.int64)
            if a.dtype.isnative
            else a.astype(a.dtype.newbyteorder("=")).view(np.int64)
        )
    if a.dtype.kind not in "biuf":
        raise ValueError(f"no plot coordinates for values of dtype {a.dtype}")
    with np.errstate(over="ignore", invalid="ignore"):
        out = a.astype(np.float64)
    bad = _nat_mask(a)
    if bad is not None:
        out[bad] = np.nan
    return out


def to_coords(values: NDArray[Any], axis: AxisSpec, *, log: bool = False) -> NDArray[np.float64]:
    """Aggregation values as float64 plot coordinates on ``axis`` (a fresh array).

    Time and duration axes: ``(v - origin) * unit_s`` seconds, the difference in int64 only
    when ``max|v|`` and ``|origin|`` are below 2**62 for the block, else in float64; ``NAT``
    gives NaN; datetime64/timedelta64 arrays are taken as their counts. Other axes: the values
    as float64 (int64 ``NAT`` as NaN). ``log``: ``log10`` of the coordinates, NaN for values
    <= 0 [PL17]. No warning for any input (NaN, ±Inf, ±1e308, 2**64 - 1)."""
    a = np.asarray(values)
    coords = _time_coords(a, axis) if axis.kind in ("time", "duration") else _plain_coords(a)
    if not log:
        return coords
    out = np.full(coords.shape, np.nan)
    np.log10(coords, out=out, where=coords > 0)
    return out


# ------------------------------------------------------------------------------- axes
def axis_for(
    spec: ColumnSpec,
    part: Selector,
    *,
    origin: int | float | None = None,
    name: str | None = None,
) -> AxisSpec:
    """The axis of one series of ``spec``'s column, complex values through ``part``.

    ``origin`` (time and duration columns: plot coordinate 0 in the column's aggregation
    units, normally its first finite value; 0 by default). ``name``: the axis title's base,
    by default the column's dotted name ("Value" for a plain dataset); a series label
    (``ColumnRef.label``) may be passed as it is. Titles follow 5.3: time axes add " (UTC)",
    complex parts " · |z|", " · arg z (radians)", " · Re z", " · Im z" (once: a name that
    already ends with the part's suffix keeps it). ``ValueError`` when the column cannot be
    plotted."""
    if plottable(spec) is not None:
        raise _refuse(spec)
    selector = Selector(part)
    base = name if name is not None else (display_text(spec.name) if spec.name else _DEFAULT_TITLE)
    kind: ColumnKind = spec.kind
    rd = spec.dtype.read_dtype
    if rd is None:  # plottable() refuses it; for the type checker
        raise _refuse(spec)
    wide = rd.itemsize == 8
    if kind == "complex":
        # A series label (``ColumnRef.label``) already ends with the part's suffix.
        suffix = _PART_SUFFIX[selector]
        title = base if base.endswith(suffix) else base + suffix
        return AxisSpec("number", title, column=spec, part=selector)
    if kind == "float":
        return AxisSpec("number", base, column=spec)
    if kind in ("int", "bitfield"):
        return AxisSpec("integer", base, exact_ints=wide, column=spec)
    if kind == "bool":
        return AxisSpec("bool", base, column=spec)
    if kind == "enum":
        return AxisSpec("enum", base, labels=spec.labels, exact_ints=wide, column=spec)
    if kind == "cf_time":
        cf = spec.time_axis
        if cf is None:  # defensive: colspec always gives a CF column its axis
            number: AxisKind = "number" if rd.kind == "f" else "integer"
            return AxisSpec(number, base, column=spec)
        unit = Fraction(cf.step_ns, 10**9)
        start: int | float = 0 if origin is None else _plain_origin(origin)
        return AxisSpec(
            "time",
            base + _UTC_SUFFIX,
            origin=start,
            unit_s=(unit.numerator, unit.denominator),
            cf=cf,
            column=spec,
        )
    instant = kind in _TIME_KINDS
    dt_unit = _time_unit(spec)
    seconds = _unit_seconds(dt_unit, instant=instant)
    return AxisSpec(
        "time" if instant else "duration",
        base + _UTC_SUFFIX if instant else base,
        origin=_time_origin(origin, dt_unit, instant=instant),
        unit_s=(seconds.numerator, seconds.denominator),
        dt_unit=dt_unit,
        column=spec,
    )


def _time_origin(origin: object, dt_unit: str, *, instant: bool) -> int:
    """An origin as an int count of ``dt_unit`` (datetime64/timedelta64 scalars converted;
    NaT and None give 0)."""
    if origin is None:
        return 0
    if isinstance(origin, (np.datetime64, np.timedelta64)):
        if np.isnat(origin):
            return 0
        target = f"{'M' if instant else 'm'}8[{dt_unit}]"
        return int(np.array([origin]).astype(target).view(np.int64)[0])
    value = _plain_origin(origin)
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"the origin of a {dt_unit} axis is a whole count, not {value!r}")
        value = int(value)
    return 0 if value == NAT else value


def _join_titles(axes: Sequence[AxisSpec], *, utc: bool) -> str:
    seen: list[str] = []
    for axis in axes:
        title = axis.title
        if title.endswith(_UTC_SUFFIX):
            title = title[: -len(_UTC_SUFFIX)]
        if title not in seen:
            seen.append(title)
    joined = ", ".join(seen)
    if len(joined) > _TITLE_MAX:
        joined = joined[: _TITLE_MAX - 1] + "…"
    return joined + _UTC_SUFFIX if utc else joined


def shared_axis(axes: Sequence[AxisSpec]) -> AxisSpec:
    """The axis of the visible series on one side.

    One series: its own axis. Several of one kind: that kind (time and duration series: the
    first one's origin, unit and calendar; enum labels only when every series has the same
    labels, else integer ticks); a mix of kinds: a number axis, where a time series is drawn
    as seconds since its own origin. No series: an untitled number axis. The title joins the
    distinct series titles."""
    if not axes:
        return AxisSpec("number", "")
    first = axes[0]
    if len(axes) == 1:
        return first
    kinds = {axis.kind for axis in axes}
    if len(kinds) > 1:
        return AxisSpec("number", _join_titles(axes, utc=False))
    kind = first.kind
    title = _join_titles(axes, utc=kind == "time")
    exact = any(axis.exact_ints for axis in axes)
    if kind in ("time", "duration"):
        return replace(first, title=title, labels=None, exact_ints=False, column=None)
    if kind == "enum":
        labels = first.labels
        if labels is not None and all(axis.labels == labels for axis in axes[1:]):
            return AxisSpec("enum", title, labels=labels, exact_ints=exact)
        return AxisSpec("integer", title, exact_ints=exact)
    if kind == "integer":
        return AxisSpec("integer", title, exact_ints=exact)
    return AxisSpec(kind, title)


def _origin_seconds(axis: AxisSpec) -> Fraction:
    """The axis origin in seconds: since 1970-01-01 UTC for time axes, of duration for
    duration axes, exact."""
    origin = Fraction(axis.origin)
    if axis.cf is not None:
        return Fraction(axis.cf.epoch_us, 10**6) + origin * Fraction(axis.cf.step_ns, 10**9)
    if _is_calendar(axis):
        return Fraction(_calendar_origin_days(axis.origin, axis.dt_unit) * 86_400)
    return origin * Fraction(*axis.unit_s)


def offset_s(series: AxisSpec, axis: AxisSpec) -> float:
    """Where a series' coordinate 0 sits on ``axis``: ``(series origin - axis origin)`` in
    seconds, computed exactly with Python ints and Fractions and rounded to float once. Only
    series of the axis' own time or duration kind are offset; 0.0 otherwise (a time series on
    a mixed number axis is drawn as seconds since its own origin)."""
    if series.kind != axis.kind or series.kind not in ("time", "duration"):
        return 0.0
    try:
        return float(_origin_seconds(series) - _origin_seconds(axis))
    except OverflowError:
        return math.inf if _origin_seconds(series) > _origin_seconds(axis) else -math.inf


# ------------------------------------------------------------------------------- ticks
def _whole(value: float, spacing: float) -> int | None:
    """``value`` as the integer it stands for (a tick at an integer position), else None."""
    if not math.isfinite(value):
        return None
    nearest = round(value)
    tolerance = max(abs(spacing) if math.isfinite(spacing) else 0.0, 1.0) * 1e-6
    return nearest if abs(value - nearest) <= tolerance else None


def _integer_ticks(values: Sequence[float], spacing: float, *, rows: bool) -> list[str]:
    texts: list[str] = []
    for value in values:
        whole = _whole(value, spacing)
        texts.append("" if whole is None or (rows and whole < 0) else f"{whole:,}")
    return texts


def _decimals(spacing: float) -> int:
    """Decimals that write every multiple of ``spacing`` (0.25 -> 2, 5 -> 0; at most 17)."""
    first = min(max(0, -math.floor(math.log10(spacing))), 17)
    for places in range(first, first + 4):
        scaled = spacing * 10**places
        if abs(scaled - round(scaled)) <= 1e-9 * scaled:
            return min(places, 17)
    return min(first + 3, 17)


def _number_ticks(values: Sequence[float], spacing: float) -> list[str]:
    finite = [abs(v) for v in values if math.isfinite(v)]
    magnitude = max(finite, default=0.0)
    step = abs(spacing) if math.isfinite(spacing) else 0.0
    texts: list[str] = []
    for value in values:
        if not math.isfinite(value):
            texts.append("")
            continue
        if step == 0.0 or step < magnitude * 1e-15:
            text = f"{value:.6g}"
        elif magnitude >= 1e16 or 0.0 < magnitude < 1e-4:
            digits = math.ceil(math.log10(max(magnitude, step) / step)) + 1
            text = f"{value:.{min(max(digits, 1), 17) - 1}e}"
        else:
            text = f"{value:.{_decimals(step)}f}"
        if text.startswith("-") and not any(ch in "123456789" for ch in text.split("e")[0]):
            text = text[1:]  # never "-0"
        texts.append(text)
    return texts


def _units_per_second(spacing: float) -> int:
    """The tick resolution of a spacing in seconds: 1 (s), 10**3, 10**6 or 10**9."""
    step = abs(spacing) if math.isfinite(spacing) else 0.0
    if step >= 1.0:
        return 1
    if step >= 1e-3:
        return 10**3
    if step >= 1e-6:
        return 10**6
    return 10**9


def _instants(values: Sequence[float], base: Fraction, per_second: int) -> list[int | None]:
    """Each tick as an integer count of 1/per_second seconds from ``base`` (None when it cannot
    be written)."""
    out: list[int | None] = []
    for value in values:
        if not math.isfinite(value) or abs(value) >= _TICK_SECONDS_MAX:
            out.append(None)
            continue
        count = round((base + Fraction(value)) * per_second)
        out.append(count if abs(count // per_second) < _TICK_SECONDS_MAX else None)
    return out


def _fraction_digits(
    parts: Sequence[tuple[int, int] | None], per_second: int, *, group: int
) -> int:
    """Fraction digits every tick needs, rounded up to a multiple of ``group`` (3 for times:
    milli, micro, nano, as the grid writes them; 1 for durations)."""
    width = len(str(per_second)) - 1
    need = 0
    for part in parts:
        if part is not None and part[1]:
            need = max(need, len(f"{part[1]:0{width}d}".rstrip("0")))
    return min(-(-need // group) * group, width)


def _time_ticks(values: Sequence[float], axis: AxisSpec, spacing: float) -> list[str]:
    per_second = _units_per_second(spacing)
    try:
        base = _origin_seconds(axis)
    except (ValueError, OverflowError):
        return [""] * len(values)
    parts: list[tuple[int, int] | None] = [
        None if count is None else divmod(count, per_second)
        for count in _instants(values, base, per_second)
    ]
    digits = _fraction_digits(parts, per_second, group=3)
    valid = [p for p in parts if p is not None]
    date_only = digits == 0 and all(seconds % 86_400 == 0 for seconds, _ in valid)
    seconds_arr = np.array([p[0] for p in valid], dtype=np.int64).view("M8[s]")
    dates: list[str] = np.datetime_as_string(seconds_arr, unit="D" if date_only else "s").tolist()
    width = len(str(per_second)) - 1
    texts: list[str] = []
    it = iter(dates)
    for part in parts:
        if part is None:
            texts.append("")
            continue
        text = next(it).replace("T", " ", 1)
        if digits:
            text += "." + f"{part[1]:0{width}d}"[:digits]
        texts.append(text)
    return texts


def _duration_text(count: int, per_second: int, digits: int) -> str:
    sign = "-" if count < 0 else ""
    seconds, frac = divmod(abs(count), per_second)
    width = len(str(per_second)) - 1
    tail = "." + f"{frac:0{width}d}"[:digits] if digits else ""
    days, rest = divmod(seconds, 86_400)
    hours, rest = divmod(rest, 3_600)
    minutes, secs = divmod(rest, 60)
    if days == 0 and hours == 0 and minutes == 0:
        return f"{sign}{secs}{tail} s"
    clock = f"{hours:02d}:{minutes:02d}:{secs:02d}{tail}"
    return f"{sign}{days:,} d {clock}" if days else f"{sign}{clock}"


def _duration_ticks(values: Sequence[float], axis: AxisSpec, spacing: float) -> list[str]:
    per_second = _units_per_second(spacing)
    base = _origin_seconds(axis)
    counts = _instants(values, base, per_second)
    parts = [None if c is None else divmod(abs(c), per_second) for c in counts]
    digits = _fraction_digits(parts, per_second, group=1)
    return ["" if c is None else _duration_text(c, per_second, digits) for c in counts]


def tick_texts(values: Sequence[float], axis: AxisSpec, spacing: float) -> list[str]:
    """Texts of ticks at ``values`` (linear plot coordinates; under a log axis the caller
    passes ``10 ** v``) spaced ``spacing`` apart, one per value.

    Rows: exact integers with thousands separators ("10,000,000,000"; non-integer and negative
    positions blank). Integer and enum kinds: integers (enum labels when there are at most
    :data:`ENUM_TICKS_MAX`). Bool: "False" and "True" at 0 and 1. Numbers: fixed decimals
    from the spacing, scientific beyond 1e16 or below 1e-4. Time: UTC instants at the
    precision the ticks need ("2020-01-01", "… 06:00:00", "….000000100"), from the axis
    origin with Python integers, so every representable year works. Durations: "4.5 s",
    "02:03:04", "1 d 02:03:04.500". A tick that cannot be written is blank; never raises."""
    ticks = [float(v) for v in values]
    kind = axis.kind
    if kind == "row":
        return _integer_ticks(ticks, spacing, rows=True)
    if kind == "integer":
        return _integer_ticks(ticks, spacing, rows=False)
    if kind == "bool":
        names = {0: "False", 1: "True"}
        return [names.get(w, "") if (w := _whole(v, spacing)) is not None else "" for v in ticks]
    if kind == "enum":
        labels = axis.labels
        texts = _integer_ticks(ticks, spacing, rows=False)
        if labels is None or len(labels) > ENUM_TICKS_MAX:
            return texts
        out: list[str] = []
        for value, text in zip(ticks, texts, strict=True):
            whole = _whole(value, spacing)
            label = None if whole is None else labels.get(whole)
            out.append(text if label is None else display_text(label))
        return out
    if kind == "time":
        return _time_ticks(ticks, axis, spacing)
    if kind == "duration":
        return _duration_ticks(ticks, axis, spacing)
    return _number_ticks(ticks, spacing)


# ------------------------------------------------------------------------------- readouts
def row_text(row: int) -> str:
    """A row number as the readout writes it: ``f"{row:,}"``."""
    return f"{operator.index(row):,}"


@functools.lru_cache(maxsize=64)
def _plain_spec(kind: ColumnKind, dtype: np.dtype[Any]) -> ColumnSpec:
    """A column spec of a plain dataset of ``dtype`` (no HDF5 call: built from the dtype)."""
    hdf5_class: Any = {"float": "float", "bool": "enum"}.get(kind, "integer")
    dti = DtypeInfo(
        hdf5_class=hdf5_class,
        size=int(dtype.itemsize),
        short=str(dtype),
        long=str(dtype),
        numpy=dtype,
        read_dtype=dtype,
        is_bool=kind == "bool",
    )
    return ColumnSpec(
        index=0,
        name="",
        member=None,
        member_path=(),
        kind=kind,
        dtype=dti,
        type_text=str(dtype),
        tooltip="",
    )


def _scalar(value: object) -> object:
    """``value`` as a scalar: 0-d and 1-element arrays unwrapped."""
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"a readout shows one value, not {value.size}")
        return value.reshape(-1)[0]
    return value


def _datetime_text(dt: NDArray[Any]) -> str:
    """The grid's text of one datetime64 value at its own precision."""
    return timefmt.datetime_texts(dt, timefmt.dt_precision(dt))[0]


def _counts(a: NDArray[Any]) -> NDArray[np.int64]:
    """Time counts as int64: floats rounded, non-finite floats as ``NAT`` (no cast warning)."""
    if a.dtype.kind == "f":
        ok = np.abs(a) < 2.0**63  # NaN and ±Inf are not
        rounded = np.round(np.where(ok, a, 0.0))
        return np.where(ok, rounded, float(NAT)).astype(np.int64)
    return np.asarray(a).astype(np.int64)


def _as_unit_array(value: object, dtype: np.dtype[Any]) -> NDArray[Any]:
    """A count (or a datetime64/timedelta64 value) as a 1-element array of ``dtype``; a
    non-finite float is NaT."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return np.array([value]).astype(dtype)
    return _counts(np.array([value])).view(dtype)


def _number_text(value: object, fmt: NumberFormat) -> str:
    """A number without a column: the grid's text for a plain dataset of its dtype."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, np.generic) and value.dtype.kind in "iuf":
        kind: ColumnKind = "float" if value.dtype.kind == "f" else "int"
        return format_cell(value, _plain_spec(kind, _plain_dtype(value.dtype)), fmt)[0]
    if isinstance(value, int):
        if -(2**63) <= value < 2**63:
            return format_cell(np.int64(value), _plain_spec("int", np.dtype(np.int64)), fmt)[0]
        return f"{value:,}" if fmt.int_mode == "grouped" else str(value)
    number = float(value)  # type: ignore[arg-type]
    return format_cell(np.float64(number), _plain_spec("float", np.dtype(np.float64)), fmt)[0]


def _enum_text(value: object, labels: Mapping[int, str] | None, fmt: NumberFormat) -> str:
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not number.is_integer():
            return _number_text(value, fmt)
        value = int(number)
    whole = int(value)  # type: ignore[call-overload]
    label = None if labels is None else labels.get(whole)
    return str(whole) if label is None else f"{display_text(label)} ({whole})"


def _generic_time_text(value: object, axis: AxisSpec, fmt: NumberFormat) -> str:
    if axis.cf is not None:
        arr = np.array([value])
        if arr.dtype.kind not in "iuf":
            return str(value)
        dt, ok = timefmt.cf_to_datetime(arr, axis.cf)
        return _datetime_text(dt) if bool(ok[0]) else _number_text(_scalar(arr), fmt)
    if not axis.dt_unit:
        return _number_text(value, fmt)
    letter = "M" if axis.kind == "time" else "m"
    arr = _as_unit_array(value, np.dtype(f"{letter}8[{axis.dt_unit}]"))
    if axis.kind == "time":
        return _datetime_text(arr)
    return timefmt.timedelta_texts(arr)[0]


def _stored_float(value: object, rd: np.dtype[Any]) -> object:
    """An aggregation float (float32 of a float16 column) back in the column's read dtype
    when that is exact, so the text is the grid's."""
    if not isinstance(value, np.floating):
        return value
    target = _plain_dtype(rd)
    if value.dtype == target or target.kind != "f":
        return value
    with np.errstate(over="ignore", invalid="ignore"):
        cast = target.type(value)
    same = float(cast) == float(value) or (math.isnan(float(cast)) and math.isnan(float(value)))
    return cast if same else value


def _complex_text(value: object, axis: AxisSpec, spec: ColumnSpec, fmt: NumberFormat) -> str:
    symbol = _PART_SYMBOL[axis.part]
    rd = spec.dtype.read_dtype
    component = np.dtype(np.float64) if rd is None else np.dtype(f"f{rd.itemsize // 2}")
    if isinstance(value, (complex, np.complexfloating)):
        stored = np.array([value], dtype=rd if rd is not None else np.complex128)
        part_value = to_real(stored, axis.part)[0]
        part_text = format_cell(part_value, _plain_spec("float", _plain_dtype(component)), fmt)[0]
        return f"{symbol} {part_text} ({format_cell(stored[0], spec, fmt)[0]})"
    number = value if isinstance(value, np.floating) else component.type(float(value))  # type: ignore[arg-type]
    part_text = format_cell(number, _plain_spec("float", _plain_dtype(number.dtype)), fmt)[0]
    return f"{symbol} {part_text}"


def _column_text(value: object, axis: AxisSpec, spec: ColumnSpec, fmt: NumberFormat) -> str:
    kind: str = spec.kind
    rd = spec.dtype.read_dtype
    if kind == "complex":
        return _complex_text(value, axis, spec, fmt)
    if kind in ("time64", "unix_time"):
        if isinstance(value, np.void):
            return format_cell(value, spec, fmt)[0]
        unit = "us" if kind == "time64" else "s"
        return _datetime_text(_as_unit_array(value, np.dtype(f"M8[{unit}]")))
    if kind in ("datetime64", "timedelta64") and rd is not None:
        if not isinstance(value, (np.datetime64, np.timedelta64)):
            value = _as_unit_array(value, _plain_dtype(rd))[0]
        return format_cell(value, spec, fmt)[0]
    if kind == "bool":
        return "True" if value else "False"
    if kind in ("int", "bitfield", "enum", "pandas_datetime", "pandas_timedelta"):
        if isinstance(value, (float, np.floating)):
            number = float(value)
            if not number.is_integer():
                return _number_text(value, fmt)
            value = int(number)
        if kind == "enum":
            return _enum_text(value, spec.labels, fmt)
        return format_cell(value, spec, fmt)[0]
    if rd is not None and rd.kind == "f":
        value = _stored_float(value, rd)
    return format_cell(value, spec, fmt)[0]


def value_text(value: object, axis: AxisSpec, fmt: NumberFormat) -> str:
    """The readout text of one value of a series on ``axis`` (contract 4.6, 5.1).

    ``value`` is a stored value (``ValueResult``, ``PointsResult.xv``/``yv``: a NumPy scalar of
    the column's read dtype) or an aggregation value (``LinePoints.values``): both give the
    grid's cell text for that value in number format ``fmt`` (``cells.format_cell``), so
    times are UTC in the column's own unit, int64/uint64 stay exact and NaN reads "NaN".
    Additions of 5.1: an enum label is followed by its value ("RED (0)"); a complex value is
    written as its plotted part, then the stored value ("|z| 1.4142135623730951 (1.0+1.0j)";
    only the part for an aggregation value). The row axis writes "9,999,999,999". ``None``
    gives ""."""
    value = _scalar(value)
    if value is None:
        return ""
    if axis.kind == "row":
        number = float(value) if isinstance(value, (float, np.floating)) else None
        if number is not None:
            return f"{round(number):,}" if math.isfinite(number) else ""
        return row_text(int(value))  # type: ignore[call-overload]
    spec = axis.column
    if spec is not None and plottable(spec) is None:
        return _column_text(value, axis, spec, fmt)
    if axis.kind in ("time", "duration"):
        return _generic_time_text(value, axis, fmt)
    if axis.kind == "bool":
        return "True" if value else "False"
    if axis.kind == "enum":
        return _enum_text(value, axis.labels, fmt)
    return _number_text(value, fmt)


def time_texts(values: NDArray[Any], axis: AxisSpec) -> list[str]:
    """ISO UTC texts of stored (or aggregation) values of a time or duration series, through
    ``timefmt`` in the column's own unit: the grid's texts of the same block
    (``cells.format_column`` at the default number format), one per value. Callers on the
    I/O thread pass at most ``cells.FORMAT_SLICE`` values per call (rule 16). Duration texts
    are the grid's ("1,500 s"). ``ValueError`` for an axis of another kind."""
    if axis.kind not in ("time", "duration"):
        raise ValueError(f"time texts need a time or duration axis, not {axis.kind!r}")
    a = np.asarray(values).reshape(-1)
    if a.size == 0:
        return []
    spec = axis.column
    if spec is not None and plottable(spec) is None:
        kind: str = spec.kind
        rd = spec.dtype.read_dtype
        if kind != "cf_time" and a.dtype.kind == "f":  # counts given as floats
            a = _counts(a)
        if kind in ("time64", "unix_time") and a.dtype.kind != "V":
            unit = "us" if kind == "time64" else "s"
            dt = (
                a.astype(f"M8[{unit}]")
                if a.dtype.kind == "M"
                else a.astype(np.int64).view(f"M8[{unit}]")
            )
            return timefmt.datetime_texts(dt, timefmt.dt_precision(dt))
        if kind in ("datetime64", "timedelta64") and rd is not None and a.dtype.kind in "iu":
            a = a.astype(np.int64).view(_plain_dtype(rd))
        return format_column(a, spec, _DEFAULT_FORMAT)[0]
    if axis.cf is not None:
        dt, ok = timefmt.cf_to_datetime(a, axis.cf)
        shown = np.where(ok, dt, np.array("NaT", dtype=dt.dtype))
        texts = timefmt.datetime_texts(shown, timefmt.dt_precision(shown))
        for i in np.flatnonzero(~ok).tolist():
            texts[i] = _number_text(a[i], _DEFAULT_FORMAT)
        return texts
    if not axis.dt_unit:
        return [_number_text(v, _DEFAULT_FORMAT) for v in a]
    letter = "M" if axis.kind == "time" else "m"
    target = np.dtype(f"{letter}8[{axis.dt_unit}]")
    arr = a.astype(target) if a.dtype.kind in "mM" else _counts(a).view(target)
    if axis.kind == "time":
        return timefmt.datetime_texts(arr, timefmt.dt_precision(arr))
    return timefmt.timedelta_texts(arr)

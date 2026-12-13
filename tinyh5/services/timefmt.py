"""Time decoding for the data grid (Qt-free, I/O-free, pure; thread: any).

* :func:`parse_cf_units` reads a CF / udunits ``units = "<unit> since <reference>"`` attribute
  (CF 1.11 section 4.4) into a :class:`TimeAxis`, or gives the reason the column stays numeric:
  a calendar other than ``standard``/``gregorian``/``proleptic_gregorian``, a unit without a
  fixed length (months, years), a unit that is not time, a reference that cannot be read or is
  not a date, a reference before 1582-10-15 in the mixed Julian/Gregorian standard calendar.
* :func:`cf_to_datetime`, :func:`pytables_time64` and :func:`unix_time` turn stored numbers or
  raw HDF5 TIME bytes into ``datetime64`` arrays (UTC) with integer arithmetic only.
* :func:`dt_precision` picks the coarsest of :data:`DT_UNITS` that shows every value exactly,
  computed in the array's own unit (a conversion to nanoseconds overflows outside 1678-2262);
  :func:`datetime_texts` and :func:`timedelta_texts` write the texts.

Every function works on whole arrays with NumPy calls whose cost grows with the input: callers
on the I/O thread pass at most ``cells.FORMAT_SLICE`` elements per call (contract rule 0.16).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

__all__ = [
    "DT_UNITS",
    "PHANTOM_SCALE_PREFIX",
    "STANDARD_CALENDARS",
    "TimeAxis",
    "cf_to_datetime",
    "datetime_texts",
    "dt_precision",
    "finer",
    "parse_cf_units",
    "pytables_time64",
    "timedelta_texts",
    "unix_time",
]

STANDARD_CALENDARS: Final = frozenset({"standard", "gregorian", "proleptic_gregorian"})
#: Display precisions of datetime columns, coarsest first.
DT_UNITS: Final = ("D", "s", "ms", "us", "ns")
#: NAME netCDF-4 gives a dimension that has no coordinate variable (a "phantom" scale).
PHANTOM_SCALE_PREFIX: Final = "This is a netCDF dimension but not a netCDF variable."

#: Offsets of 2**62 base units (microseconds or nanoseconds) or more are not converted, so no
#: sum of an offset and a reference can overflow int64 or reach NaT.
_LIMIT: Final = 2**62
_US_PER_DAY: Final = 86_400 * 10**6
#: 1582-10-15, the first day of the Gregorian calendar, in microseconds since 1970-01-01.
_GREGORIAN_START_US: Final = -141_427 * _US_PER_DAY
#: int64 seconds whose microseconds still fit int64.
_MAX_SECONDS_AS_US: Final = (2**63 - 1) // 10**6

_NS_PER: Final[dict[str, int]] = {
    "ns": 1,
    "us": 10**3,
    "ms": 10**6,
    "s": 10**9,
    "m": 60 * 10**9,
    "h": 3_600 * 10**9,
    "D": 86_400 * 10**9,
    "W": 7 * 86_400 * 10**9,
}
_FINER_THAN_NS: Final = frozenset({"ps", "fs", "as"})

#: udunits spellings of time units (lower case) and their length in nanoseconds.
_UNIT_STEP_NS: Final[dict[str, int]] = {
    **dict.fromkeys(("nanoseconds", "nanosecond", "ns", "nsec", "nsecs"), 1),
    **dict.fromkeys(("microseconds", "microsecond", "us", "µs", "μs", "usec", "usecs"), 10**3),
    **dict.fromkeys(("milliseconds", "millisecond", "ms", "msec", "msecs"), 10**6),
    **dict.fromkeys(("seconds", "second", "s", "sec", "secs"), 10**9),
    **dict.fromkeys(("minutes", "minute", "min", "mins"), 60 * 10**9),
    **dict.fromkeys(("hours", "hour", "h", "hr", "hrs"), 3_600 * 10**9),
    **dict.fromkeys(("days", "day", "d"), 86_400 * 10**9),
    **dict.fromkeys(("weeks", "week"), 7 * 86_400 * 10**9),
}
#: Units whose length depends on the date (udunits gives them a mean length CF warns against).
_NO_FIXED_LENGTH: Final = frozenset(
    {
        "month",
        "months",
        "mon",
        "mons",
        "year",
        "years",
        "yr",
        "yrs",
        "a",
        "common_year",
        "common_years",
        "leap_year",
        "leap_years",
        "julian_year",
        "julian_years",
        "gregorian_year",
        "gregorian_years",
        "decade",
        "decades",
        "century",
        "centuries",
    }
)

_UNITS_RE: Final = re.compile(r"^\s*(?P<unit>\S+)\s+since\s+(?P<ref>.*?)\s*$", re.IGNORECASE)
_REF_RE: Final = re.compile(
    r"^(?P<y>[+-]?\d{1,6})-(?P<mo>\d{1,2})-(?P<d>\d{1,2})"
    r"(?:(?:\s+|T)(?P<H>\d{1,2})(?::(?P<M>\d{1,2})(?::(?P<S>\d{1,2})(?P<frac>\.\d*)?)?)?)?"
    r"\s*(?P<tz>Z|UTC|GMT|[+-]\d{1,2}(?::?\d{2})?)?$",
    re.IGNORECASE,
)
#: Text appended to a datetime of one precision to show it at a finer one.
_PAD: Final[dict[tuple[str, str], str]] = {
    ("D", "s"): " 00:00:00",
    ("D", "ms"): " 00:00:00.000",
    ("D", "us"): " 00:00:00.000000",
    ("D", "ns"): " 00:00:00.000000000",
    ("s", "ms"): ".000",
    ("s", "us"): ".000000",
    ("s", "ns"): ".000000000",
    ("ms", "us"): "000",
    ("ms", "ns"): "000000",
    ("us", "ns"): "000",
}


@dataclass(frozen=True, slots=True)
class TimeAxis:
    """A CF time axis: stored numbers count ``step_ns`` nanoseconds from ``epoch``."""

    units: str  #: as written in the file
    calendar: str  #: normalised (lower case; "standard" when absent)
    step_ns: int  #: nanoseconds per unit ("hours" -> 3_600_000_000_000)
    epoch: str  #: ISO text of the reference instant, UTC ("2000-01-01 00:00:00")
    epoch_us: int  #: microseconds since 1970-01-01, exact


# ------------------------------------------------------------------------- calendar arithmetic
def _days_from_civil(y: int, m: int, d: int) -> int:
    """Days since 1970-01-01 of a proleptic Gregorian date (any year; Python floor division)."""
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146_097 + doe - 719_468


def _civil_from_days(z: int) -> tuple[int, int, int]:
    z += 719_468
    era = z // 146_097
    doe = z - era * 146_097
    yoe = (doe - doe // 1_460 + doe // 36_524 - doe // 146_096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return yoe + era * 400 + (m <= 2), m, d


def _days_in_month(y: int, m: int) -> int:
    if m == 2:
        leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
        return 29 if leap else 28
    return 30 if m in (4, 6, 9, 11) else 31


def _iso(epoch_us: int) -> str:
    days, rest = divmod(epoch_us, _US_PER_DAY)
    y, m, d = _civil_from_days(days)
    seconds, us = divmod(rest, 10**6)
    hh, rem = divmod(seconds, 3_600)
    mm, ss = divmod(rem, 60)
    year = f"{y:04d}" if y >= 0 else f"-{-y:04d}"
    text = f"{year}-{m:02d}-{d:02d} {hh:02d}:{mm:02d}:{ss:02d}"
    if us:
        text += "." + f"{us:06d}".rstrip("0")
    return text


def _fraction_us(frac: str | None) -> int:
    """``".5"`` -> 500_000 (rounded to the microsecond)."""
    digits = (frac or "").lstrip(".")
    if not digits:
        return 0
    us = int(digits[:6].ljust(6, "0"))
    if len(digits) > 6 and digits[6] >= "5":
        us += 1
    return us


def _offset_minutes(tz: str | None) -> int | None:
    """Minutes east of UTC of ``+05:30`` / ``-6:00`` / ``Z``; ``None`` when not valid."""
    if tz is None or tz.upper() in ("Z", "UTC", "GMT"):
        return 0
    sign = -1 if tz[0] == "-" else 1
    digits = tz[1:].replace(":", "")
    if len(digits) <= 2:
        hours, minutes = int(digits), 0
    else:
        hours, minutes = int(digits[:-2]), int(digits[-2:])
    if hours > 14 or minutes > 59:
        return None
    return sign * (hours * 60 + minutes)


# ------------------------------------------------------------------------- CF units
def parse_cf_units(units: str | None, calendar: str | None = None) -> TimeAxis | str:
    """The :class:`TimeAxis` of a CF ``units`` attribute, or the reason (a sentence fragment
    such as ``"calendar 'noleap' is not supported"``) the column stays numeric."""
    if units is None:
        return "the dataset has no units attribute"
    cal = (calendar or "standard").strip().lower() or "standard"
    match = _UNITS_RE.match(units)
    if match is None:
        return f"units {units!r} are not '<unit> since <date>'"
    unit = match["unit"].lower()
    step_ns = _UNIT_STEP_NS.get(unit)
    if step_ns is None:
        if unit in _NO_FIXED_LENGTH:
            return f"the time unit {match['unit']!r} has no fixed length"
        return f"{match['unit']!r} is not a time unit"
    if cal not in STANDARD_CALENDARS:
        return f"calendar {cal!r} is not supported"
    ref = _REF_RE.match(match["ref"])
    if ref is None:
        return f"the reference date in {units!r} cannot be read"
    y, mo, d = int(ref["y"]), int(ref["mo"]), int(ref["d"])
    hh, mm, ss = int(ref["H"] or 0), int(ref["M"] or 0), int(ref["S"] or 0)
    offset = _offset_minutes(ref["tz"])
    valid = 1 <= mo <= 12 and 1 <= d <= _days_in_month(y, mo)
    if not valid or hh > 23 or mm > 59 or ss > 59 or offset is None:
        return f"the reference date in {units!r} is not a valid date"
    seconds = _days_from_civil(y, mo, d) * 86_400 + hh * 3_600 + mm * 60 + ss
    epoch_us = seconds * 10**6 + _fraction_us(ref["frac"]) - offset * 60 * 10**6
    if abs(epoch_us) >= _LIMIT:
        return f"the reference date in {units!r} is too far from 1970"
    if cal != "proleptic_gregorian" and epoch_us < _GREGORIAN_START_US:
        return (
            f"the reference date {_iso(epoch_us)} is before 1582-10-15, where the {cal} "
            "calendar changes from Julian to Gregorian"
        )
    return TimeAxis(
        units=units, calendar=cal, step_ns=step_ns, epoch=_iso(epoch_us), epoch_us=epoch_us
    )


def _resolution(axis: TimeAxis) -> str:
    """``"ns"`` for nanosecond data whose reference fits datetime64[ns], else ``"us"``."""
    if axis.step_ns < 1_000 and abs(axis.epoch_us) * 1_000 < _LIMIT:
        return "ns"
    return "us"


def cf_to_datetime(
    values: np.ndarray[Any, Any], axis: TimeAxis
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """``(datetime64 array, ok mask)`` of stored CF numbers; datetime64[ns] for nanosecond
    units (range 1678-2262), datetime64[us] otherwise. A value is not ok (NaT, the cell keeps
    its number) when it is not finite, its offset reaches 2**62 base units, or it falls before
    1582-10-15 in the standard calendar."""
    values = np.asarray(values)
    res = _resolution(axis)
    res_ns = 1 if res == "ns" else 1_000
    gcd = math.gcd(axis.step_ns, res_ns)
    num, den = axis.step_ns // gcd, res_ns // gcd
    kind = values.dtype.kind
    if kind in "iub":
        ints = values.astype(np.int64) if kind == "b" else values
        bound = _LIMIT * den // num  # |value| below this keeps the offset under 2**62
        info = np.iinfo(ints.dtype)
        ok = np.ones(ints.shape, dtype=bool)
        if bound <= int(info.max):
            ok &= ints < bound
        if int(info.min) < 0 and -bound >= int(info.min):
            ok &= ints > -bound
        off = np.where(ok, ints, 0).astype(np.int64)
        if den == 1:
            off = off * num
        else:  # nanoseconds at microsecond resolution (num == 1): round half up, no overflow
            quotient = off // den
            off = quotient + (2 * (off - quotient * den) >= den)
    else:
        floats = values.astype(np.float64) * (num / den)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(floats) & (np.abs(floats) < _LIMIT)
        off = np.round(np.where(ok, floats, 0.0)).astype(np.int64)
    epoch = axis.epoch_us * 1_000 if res == "ns" else axis.epoch_us
    total = off + np.int64(epoch)
    if axis.calendar != "proleptic_gregorian" and res == "us":
        ok &= total >= _GREGORIAN_START_US
    nat = np.iinfo(np.int64).min
    dt = np.where(ok, total, nat).astype(np.int64).view(f"M8[{res}]")
    return dt, ok


# ------------------------------------------------------------------------- HDF5 TIME
def _order(byte_order: str) -> str:
    if byte_order in ("big", ">"):
        return ">"
    if byte_order in ("little", "<"):
        return "<"
    return "="


def _raw_ints(raw: np.ndarray[Any, Any], byte_order: str) -> np.ndarray[Any, Any]:
    """Raw TIME bytes (``V<n>``) as signed int64 in the given byte order."""
    arr = np.ascontiguousarray(np.asarray(raw).reshape(-1))
    size = arr.dtype.itemsize
    if size not in (1, 2, 4, 8):
        raise ValueError(f"cannot read {size}-byte HDF5 TIME values as integers")
    return arr.view(np.dtype(f"{_order(byte_order)}i{size}")).astype(np.int64)


def pytables_time64(
    raw: np.ndarray[Any, Any], byte_order: str
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """``(datetime64[us], ok)`` of PyTables Time64 values (``(seconds << 32) | microseconds``,
    ``tableextension.pyx``). Decided per value: ``ok`` is False where the microsecond part is
    1,000,000 or more, and such a value is read as signed seconds since 1970 instead (the
    HDF5 TIME convention; NaT when that is beyond datetime64[us])."""
    v = _raw_ints(raw, byte_order)
    seconds = v >> 32
    micro = v & 0xFFFF_FFFF
    ok = micro < 1_000_000
    fallback = ~ok & (np.abs(v) <= _MAX_SECONDS_AS_US)
    us = np.where(ok, seconds * 1_000_000 + micro, np.where(fallback, v, 0) * 1_000_000)
    nat = np.iinfo(np.int64).min
    dt = np.where(ok | fallback, us, nat).astype(np.int64).view("M8[us]")
    return dt, ok


def unix_time(raw: np.ndarray[Any, Any], byte_order: str) -> np.ndarray[Any, Any]:
    """HDF5 TIME bytes as signed seconds since 1970-01-01 (datetime64[s])."""
    return _raw_ints(raw, byte_order).view("M8[s]")


# ------------------------------------------------------------------------- precision and texts
def _unit_of(dtype: np.dtype[Any]) -> tuple[str, int]:
    unit, count = np.datetime_data(dtype)
    return str(unit), int(count)


def dt_precision(values: np.ndarray[Any, Any]) -> str:
    """The coarsest of :data:`DT_UNITS` that shows every non-NaT value exactly; ``"s"`` when
    every value is NaT. Computed in the array's own unit, so no value overflows."""
    values = np.asarray(values)
    valid = values[~np.isnat(values)]
    if valid.size == 0:
        return "s"
    unit, count = _unit_of(values.dtype)
    if unit in _FINER_THAN_NS:
        return "ns"
    per = _NS_PER.get(unit)
    if per is None:  # months and years: whole days
        return "D"
    per *= count
    ints = valid.view(np.int64)
    for out, q in (("D", _NS_PER["D"]), ("s", 10**9), ("ms", 10**6), ("us", 10**3)):
        if q <= per:
            return out
        if q % per == 0 and not (ints % (q // per)).any():
            return out
    return "ns"


def finer(a: str | None, b: str) -> str:
    """The finer of two :data:`DT_UNITS` precisions (``b`` when ``a`` is None)."""
    if a is None or a not in DT_UNITS:
        return b
    if b not in DT_UNITS:
        return a
    return a if DT_UNITS.index(a) >= DT_UNITS.index(b) else b


def datetime_texts(values: np.ndarray[Any, Any], unit: str) -> list[str]:
    """``"YYYY-MM-DD HH:MM:SS[.fraction]"`` at ``unit`` (``"YYYY-MM-DD"`` for ``"D"``), UTC with
    no zone suffix; ``"NaT"``. A unit finer than the array's own is padded with zeros."""
    flat = np.asarray(values).reshape(-1)
    own, count = _unit_of(flat.dtype)
    pad = _PAD.get((own, unit)) if count == 1 else None
    shown: Any = own if pad else unit
    texts: list[str] = np.datetime_as_string(flat, unit=shown).tolist()
    if pad:
        return [t if t == "NaT" else t.replace("T", " ", 1) + pad for t in texts]
    if unit == "D":
        return texts
    return [t if t == "NaT" else t.replace("T", " ", 1) for t in texts]


def timedelta_texts(values: np.ndarray[Any, Any]) -> list[str]:
    """``"1,500 s"`` (comma groups, NumPy's unit); ``"NaT"``."""
    flat = np.asarray(values).reshape(-1)
    unit, count = _unit_of(flat.dtype)
    suffix = "" if unit == "generic" else f" {unit}"
    nat = np.isnat(flat)
    ints: list[int] = flat.view(np.int64).tolist()
    texts = [f"{v * count:,}{suffix}" for v in ints]
    if nat.any():
        for i in np.flatnonzero(nat).tolist():
            texts[i] = "NaT"
    return texts

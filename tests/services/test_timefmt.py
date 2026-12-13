"""``services.timefmt``: the CF units parser (accepted forms, refused calendars, units and
references), CF / PyTables Time64 / unix-seconds conversions with integer arithmetic, datetime
precision computed without overflow outside 1678-2262, and the timestamp texts of contract 5.1
on the fixtures (/netcdf/time, /dtypes/time_cf, time_cf_ms, big_table ts, PyTables when)."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services.timefmt import (
    DT_UNITS,
    PHANTOM_SCALE_PREFIX,
    STANDARD_CALENDARS,
    TimeAxis,
    cf_to_datetime,
    datetime_texts,
    dt_precision,
    finer,
    parse_cf_units,
    pytables_time64,
    timedelta_texts,
    unix_time,
)

US_PER_DAY = 86_400 * 10**6
Y2000_US = 946_684_800 * 10**6


def axis(units: str, calendar: str | None = None) -> TimeAxis:
    parsed = parse_cf_units(units, calendar)
    assert isinstance(parsed, TimeAxis), parsed
    return parsed


# ---------------------------------------------------------------------------- the parser
@pytest.mark.parametrize(
    ("units", "calendar", "step_ns", "epoch", "epoch_us", "normalised"),
    [
        ("seconds since 1970-01-01 00:00:00", None, 10**9, "1970-01-01 00:00:00", 0, "standard"),
        ("days since 1970-1-1", "standard", 86_400 * 10**9, "1970-01-01 00:00:00", 0, "standard"),
        (
            "hours since 2000-01-01T00:00:00Z",
            "gregorian",
            3_600 * 10**9,
            "2000-01-01 00:00:00",
            Y2000_US,
            "gregorian",
        ),
        (
            "minutes since 2000-01-01 00:00:00 +05:30",
            None,
            60 * 10**9,
            "1999-12-31 18:30:00",
            Y2000_US - 330 * 60 * 10**6,
            "standard",
        ),
        ("nanoseconds since 1970-01-01T00:00:00Z", None, 1, "1970-01-01 00:00:00", 0, "standard"),
        (
            "Seconds Since 1992-10-8 15:15:42.5 -6:00",
            None,
            10**9,
            "1992-10-08 21:15:42.5",
            718_578_942_500_000,
            "standard",
        ),
        (
            "days since 0001-01-01 00:00:00",
            "proleptic_gregorian",
            86_400 * 10**9,
            "0001-01-01 00:00:00",
            -62_135_596_800 * 10**6,
            "proleptic_gregorian",
        ),
        (
            "weeks since 2000-01-03",
            None,
            7 * 86_400 * 10**9,
            "2000-01-03 00:00:00",
            Y2000_US + 2 * US_PER_DAY,
            "standard",
        ),
        ("msec since 2000-01-01", " Standard ", 10**6, "2000-01-01 00:00:00", Y2000_US, "standard"),
        ("usec since 2000-01-01 UTC", None, 10**3, "2000-01-01 00:00:00", Y2000_US, "standard"),
        ("µs since 2000-01-01", None, 10**3, "2000-01-01 00:00:00", Y2000_US, "standard"),
        (
            "hours since 2000-01-01 00:00:00.0000005",
            None,
            3_600 * 10**9,
            "2000-01-01 00:00:00.000001",
            Y2000_US + 1,
            "standard",
        ),
        (
            "days since 1582-10-15",
            "standard",
            86_400 * 10**9,
            "1582-10-15 00:00:00",
            -141_427 * US_PER_DAY,
            "standard",
        ),
    ],
)
def test_accepted_cf_forms(  # noqa: PLR0917  (parametrized)
    units: str, calendar: str | None, step_ns: int, epoch: str, epoch_us: int, normalised: str
) -> None:
    parsed = axis(units, calendar)
    assert parsed.units == units
    assert parsed.step_ns == step_ns
    assert parsed.epoch == epoch
    assert parsed.epoch_us == epoch_us
    assert parsed.calendar == normalised
    assert normalised in STANDARD_CALENDARS


@pytest.mark.parametrize(
    ("units", "calendar", "reason"),
    [
        ("days since 1850-01-01", "noleap", "calendar 'noleap' is not supported"),
        ("days since 1850-01-01", "360_day", "calendar '360_day' is not supported"),
        ("days since 1850-01-01", "julian", "calendar 'julian' is not supported"),
        ("days since 1850-01-01", "all_leap", "calendar 'all_leap' is not supported"),
        ("months since 1850-01-01", "standard", "the time unit 'months' has no fixed length"),
        ("years since 0000-01-01", None, "the time unit 'years' has no fixed length"),
        ("common_year since 2000-01-01", None, "the time unit 'common_year' has no fixed length"),
        ("K", None, "units 'K' are not '<unit> since <date>'"),
        ("degK since 2000-01-01", None, "'degK' is not a time unit"),
        (
            "hours since yesterday",
            None,
            "the reference date in 'hours since yesterday' cannot be read",
        ),
        (
            "days since 2000-13-45",
            None,
            "the reference date in 'days since 2000-13-45' is not a valid date",
        ),
        (
            "hours since 2000-13-45 00:00:00",
            "standard",
            "the reference date in 'hours since 2000-13-45 00:00:00' is not a valid date",
        ),
        (
            "days since 2001-02-29",
            None,
            "the reference date in 'days since 2001-02-29' is not a valid date",
        ),
        (
            "hours since 2000-01-01 25:00:00",
            None,
            "the reference date in 'hours since 2000-01-01 25:00:00' is not a valid date",
        ),
        (
            "days since 0001-01-01 00:00:00",
            "standard",
            (
                "the reference date 0001-01-01 00:00:00 is before 1582-10-15, where the standard "
                "calendar changes from Julian to Gregorian"
            ),
        ),
        (
            "days since 1582-10-14",
            "gregorian",
            (
                "the reference date 1582-10-14 00:00:00 is before 1582-10-15, where the gregorian "
                "calendar changes from Julian to Gregorian"
            ),
        ),
        (
            "days since 999999-01-01",
            "proleptic_gregorian",
            "the reference date in 'days since 999999-01-01' is too far from 1970",
        ),
        (None, None, "the dataset has no units attribute"),
    ],
)
def test_refused_cf_forms(units: str | None, calendar: str | None, reason: str) -> None:
    assert parse_cf_units(units, calendar) == reason


# ---------------------------------------------------------------------------- conversions
def test_cf_floats_round_to_the_microsecond() -> None:
    hours = axis("hours since 2000-01-01", "standard")
    dt, ok = cf_to_datetime(np.array([0.25, 1 / 3, 1e-7, 1.0]), hours)
    assert dt.dtype == np.dtype("M8[us]")
    assert ok.all()
    assert datetime_texts(dt, "us") == [
        "2000-01-01 00:15:00.000000",
        "2000-01-01 00:20:00.000000",
        "2000-01-01 00:00:00.000360",
        "2000-01-01 01:00:00.000000",
    ]


def test_cf_values_that_stay_numbers() -> None:
    days = axis("days since 1500-01-01", "proleptic_gregorian")
    dt, ok = cf_to_datetime(np.array([0.0, 30000.0, np.nan, np.inf, -np.inf, 1e30]), days)
    assert ok.tolist() == [True, True, False, False, False, False]
    assert np.isnat(dt[2:]).all()
    assert datetime_texts(dt[:2], "D") == ["1500-01-01", "1582-02-20"]
    standard = axis("days since 1600-01-01", "standard")
    dt, ok = cf_to_datetime(np.array([0, -10000, 100], dtype=np.int32), standard)
    assert ok.tolist() == [True, False, True]  # -10000 days falls before 1582-10-15
    assert datetime_texts(dt, "D") == ["1600-01-01", "NaT", "1600-04-10"]


def test_cf_nanoseconds_and_integer_limits() -> None:
    ns = axis("nanoseconds since 1970-01-01T00:00:00Z")
    values = np.array([0, 2**62, -(2**63), 9_000_000_000_000_000_000, 1577836800001773303])
    dt, ok = cf_to_datetime(values.astype(np.int64), ns)
    assert dt.dtype == np.dtype("M8[ns]")
    assert ok.tolist() == [True, False, False, False, True]
    assert datetime_texts(dt[4:], "ns") == ["2020-01-01 00:00:00.001773303"]
    unsigned = np.array([0, 2**64 - 1, 5], dtype=np.uint64)
    _, ok = cf_to_datetime(unsigned, ns)
    assert ok.tolist() == [True, False, True]
    small = axis("hours since 2000-01-01")
    dt, ok = cf_to_datetime(np.array([0, 127, -128], dtype=np.int8), small)
    assert ok.all()
    assert datetime_texts(dt, "s") == [
        "2000-01-01 00:00:00",
        "2000-01-06 07:00:00",
        "1999-12-26 16:00:00",
    ]
    bools = cf_to_datetime(np.array([True, False]), small)[1]
    assert bools.all()


def test_cf_nanoseconds_far_from_1970_use_microseconds() -> None:
    far = axis("nanoseconds since 1500-01-01", "proleptic_gregorian")
    dt, ok = cf_to_datetime(np.array([1499, 1500, -1500, 2**63 - 1], dtype=np.int64), far)
    assert dt.dtype == np.dtype("M8[us]")  # 1500 does not fit datetime64[ns]
    assert ok.all()
    offsets = (dt.view(np.int64) - far.epoch_us).tolist()
    assert offsets[:3] == [1, 2, -1]  # rounded half up to the microsecond, exactly


def test_pytables_time64_and_the_unix_fallback() -> None:
    seconds, micro = 1_500_000_001, 250_000
    raw_values = [
        (seconds << 32) | micro,
        1_500_000_000 << 32,
        2_000_000_000,  # microsecond part >= 10**6: unix seconds instead
        (2**61) | 0xFFFF_FFFF,  # neither: as seconds beyond datetime64[us]
    ]
    little = np.array(raw_values, dtype="<i8").view("V8")
    dt, ok = pytables_time64(little, "little")
    assert ok.tolist() == [True, True, False, False]
    assert datetime_texts(dt[:3], "ms") == [
        "2017-07-14 02:40:01.250",
        "2017-07-14 02:40:00.000",
        "2033-05-18 03:33:20.000",
    ]
    assert np.isnat(dt[3])
    big = np.array(raw_values, dtype=">i8").view("V8")
    dt_big, ok_big = pytables_time64(big, "big")
    assert (dt_big.view(np.int64) == dt.view(np.int64)).all()
    assert (ok_big == ok).all()


def test_unix_time_of_every_size_and_order() -> None:
    for order, prefix in (("little", "<"), ("big", ">"), ("none", "=")):
        for size in (4, 8):
            raw = np.array([0, 1_000_000_000, -86_400], dtype=f"{prefix}i{size}").view(f"V{size}")
            texts = datetime_texts(unix_time(raw, order), "s")
            assert texts == ["1970-01-01 00:00:00", "2001-09-09 01:46:40", "1969-12-31 00:00:00"]
    with pytest.raises(ValueError, match="3-byte"):
        unix_time(np.zeros(2, dtype="V3"), "little")


# ---------------------------------------------------------------------------- precision, texts
@pytest.mark.parametrize(
    ("values", "unit", "expected"),
    [
        (["2020-01-01", "2020-01-02"], "D", "D"),
        (["2020-01-01T00:00:01", "2020-01-02"], "s", "s"),
        (["2020-01-01T00:00:01.5"], "ms", "ms"),
        (["2020-01-01T00:00:01.000001"], "ns", "us"),
        (["2020-01-01T00:00:01.000000001"], "ns", "ns"),
        (["2020-01-01T05"], "h", "s"),
        (["2020-01-01", "2020-01-02"], "h", "D"),
        (["2020-01"], "M", "D"),
        (["NaT", "NaT"], "ns", "s"),
        (["2020-01-01T00:00:00.000000000001"], "ps", "ns"),
    ],
)
def test_dt_precision(values: list[str], unit: str, expected: str) -> None:
    assert dt_precision(np.array(values, dtype=f"M8[{unit}]")) == expected


def test_dt_precision_never_overflows_outside_1678_2262() -> None:
    cases: list[tuple[Any, str]] = [
        (np.array(["1000-01-01", "3000-06-01"], dtype="M8[D]"), "D"),
        (np.array(["1000-01-01T00:00:01", "9999-12-31T23:59:59"], dtype="M8[s]"), "s"),
        (np.array(["0001-01-01T00:00:00.001", "5000-01-01"], dtype="M8[us]"), "ms"),
        (np.array(["-10000-01-01T00:00:00.000001", "200000-01-01"], dtype="M8[us]"), "us"),
        (np.array(["1600-01-01T00:00:00.5", "2400-01-01"], dtype="M8[ms]"), "ms"),
    ]
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        for values, expected in cases:
            assert dt_precision(values) == expected
            texts = datetime_texts(values, expected)
            assert "NaT" not in texts
    assert datetime_texts(np.array(["3000-06-01"], dtype="M8[D]"), "D") == ["3000-06-01"]
    assert datetime_texts(np.array(["1000-01-01T00:00:01"], dtype="M8[s]"), "s") == [
        "1000-01-01 00:00:01"
    ]


def test_dt_precision_of_10_millisecond_units() -> None:
    values = np.array([0, 100, 250], dtype=np.int64).view("M8[10ms]")
    assert dt_precision(values) == "ms"
    assert dt_precision(np.array([0, 100], dtype=np.int64).view("M8[10ms]")) == "s"


def test_finer() -> None:
    assert finer(None, "s") == "s"
    assert finer("ms", "s") == "ms"
    assert finer("s", "ns") == "ns"
    assert finer("bogus", "us") == "us"
    assert finer("D", "bogus") == "D"
    assert DT_UNITS == ("D", "s", "ms", "us", "ns")


def test_datetime_texts_pad_finer_units_and_keep_nat() -> None:
    days = np.array(["2020-01-01", "NaT"], dtype="M8[D]")
    assert datetime_texts(days, "D") == ["2020-01-01", "NaT"]
    assert datetime_texts(days, "s") == ["2020-01-01 00:00:00", "NaT"]
    assert datetime_texts(days, "ns") == ["2020-01-01 00:00:00.000000000", "NaT"]
    seconds = np.array(["2020-01-01T00:00:01", "NaT"], dtype="M8[s]")
    assert datetime_texts(seconds, "ms") == ["2020-01-01 00:00:01.000", "NaT"]
    nanos = np.array(["2000-02-29T12:00:00.5", "NaT"], dtype="M8[ns]")
    assert datetime_texts(nanos, "ns") == ["2000-02-29 12:00:00.500000000", "NaT"]
    assert datetime_texts(nanos, "ms") == ["2000-02-29 12:00:00.500", "NaT"]
    minutes = np.array("2020-01-01T10:00", dtype="M8[m]")
    assert datetime_texts(minutes, "s") == ["2020-01-01 10:00:00"]


def test_timedelta_texts() -> None:
    values = np.array([0, 1500, -86400, np.iinfo(np.int64).min], dtype=np.int64).view("m8[s]")
    assert timedelta_texts(values) == ["0 s", "1,500 s", "-86,400 s", "NaT"]
    assert timedelta_texts(np.array([3, 4], dtype="m8[10ms]")) == ["30 ms", "40 ms"]


def test_phantom_prefix() -> None:
    assert PHANTOM_SCALE_PREFIX == "This is a netCDF dimension but not a netCDF variable."


# ---------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


def _open(fixtures: FixtureStore, name: str, filename: str, budget: MemoryBudget) -> LocalH5File:
    return open_file(fixtures.path(name, filename), budget)


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = _open(fixtures, "zoo", "zoo.h5", budget)
    yield handle
    handle.close()


def _attr(handle: LocalH5File, path: str, name: str) -> str:
    for attr in list_attrs(handle, path, read_vlen=True):
        if attr.name == name:
            value = attr.value
            return value.decode() if isinstance(value, bytes) else str(value)
    raise KeyError(name)


def _cf_texts(handle: LocalH5File, slicer: Slicer, path: str, field: str | None) -> list[str]:
    prefix = "" if field is None else f"{field}_"
    units = _attr(handle, path, f"{prefix}units")
    calendar = None
    try:
        calendar = _attr(handle, path, f"{prefix}calendar")
    except KeyError:
        calendar = None
    with slicer.read(handle, ReadRequest(path, (slice(0, 4),))) as result:
        values = result.array if field is None else result.array[field]
        dt, ok = cf_to_datetime(values, axis(units, calendar))
    assert ok.all()
    return datetime_texts(dt, dt_precision(dt))


def test_fixture_cf_texts(
    zoo: LocalH5File, slicer: Slicer, fixtures: FixtureStore, budget: MemoryBudget
) -> None:
    assert _cf_texts(zoo, slicer, "/netcdf/time", None)[1] == "2000-01-01 01:00:00"
    assert _cf_texts(zoo, slicer, "/dtypes/time_cf", None) == [
        "1970-01-01 00:00:00",
        "2000-02-29 00:00:00",
        "2023-11-14 22:13:20",
        "1969-12-31 00:00:00",
    ]
    assert _cf_texts(zoo, slicer, "/dtypes/time_cf_ms", None)[1] == "2000-01-01 00:00:01.000500"
    with _open(fixtures, "big_table", "big_table.h5", budget) as big:
        assert _cf_texts(big, slicer, "/table", "ts")[1] == "2020-01-01 00:00:00.001773303"


def test_fixture_pytables_when(
    fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    with _open(fixtures, "pandas_store", "pandas_store.h5", budget) as store:
        info = slicer.info(store, "/native/table")
        assert info.dtype_info is not None
        when = next(f for f in info.dtype_info.fields if f.name == "when")
        assert when.type.hdf5_class == "time"
        with slicer.read(store, ReadRequest("/native/table", (slice(0, 4),))) as result:
            dt, ok = pytables_time64(result.array["when"], when.type.byte_order)
    assert ok.all()
    assert datetime_texts(dt, dt_precision(dt))[1] == "2017-07-14 02:40:01.250"


def test_fixture_cf_reasons(zoo: LocalH5File) -> None:
    noleap = parse_cf_units(
        _attr(zoo, "/dtypes/time_cf_days_noleap", "units"),
        _attr(zoo, "/dtypes/time_cf_days_noleap", "calendar"),
    )
    assert noleap == "calendar 'noleap' is not supported"
    bad = parse_cf_units(_attr(zoo, "/dtypes/time_cf_bad_units", "units"))
    assert bad == "the reference date in 'hours since 2000-13-45 00:00:00' is not a valid date"

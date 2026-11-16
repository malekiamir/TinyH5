"""``stats_types`` (Milestone 5a contract 4.2.4, 8.1.2): the statistics payloads pickle and
pass the payload rule, validate their fields, and ``stats_texts`` writes each column kind as
the contract says: min and max as the grid's cells, the mean as a value of the column's axis
(an instant of a time column, a duration of a duration column, a fraction of a bool column,
a float otherwise), the standard deviation as a number (with the column's unit for times),
"—" without a finite value."""

from __future__ import annotations

import dataclasses
import pickle
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.conftest import FixtureStore
from tests.fakes.plot_steps import column_specs_of
from tests.services.plain import assert_plain
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.filehandle import open_file
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import plot_axes as pa
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.plot_types import MAX_SERIES, ColumnRef
from tinyh5.services.stats_types import (
    NO_VALUE_TEXT,
    NOT_NUMERIC_TEXT,
    STATS_DEBOUNCE_MS,
    STATS_MAX_COLUMNS,
    STATS_VIEW,
    UNAVAILABLE_TEXT,
    ColumnStatsState,
    StatsRequest,
    StatsTexts,
    StatsUpdate,
    stats_texts,
)

PLAIN = NumberFormat()
FIXED = NumberFormat(float_mode="fixed", float_decimals=2, int_mode="grouped")
#: 2020-01-01T00:00:00Z in nanoseconds (big_table's ``t0_ns``).
T0 = 1_577_836_800_000_000_000


# ---------------------------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def specs(fixtures: FixtureStore) -> Iterator[dict[str, ColumnSpec]]:
    """Column specs of real fixture columns (every convention attribute read), by name."""
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    out: dict[str, ColumnSpec] = {}
    try:
        with open_file(fixtures.path("big_table", "big_table.h5"), budget) as handle:
            for spec in column_specs_of(handle, slicer, "/table"):
                out[f"table.{spec.name}"] = spec
        with open_file(fixtures.path("zoo", "zoo.h5"), budget) as handle:
            for path in (
                "/dtypes/time_cf",
                "/dtypes/time_cf_ms",
                "/dtypes/datetime64_opaque",
                "/dtypes/timedelta64_opaque",
                "/dtypes/time_unix_d64",
                "/dtypes/enum_u16",
                "/dtypes/complex64",
                "/dtypes/be_f2",
                "/dtypes/uint64",
                "/dtypes/int8",
            ):
                out[path] = column_specs_of(handle, slicer, path)[0]
        with open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget) as handle:
            out["pandas"] = column_specs_of(handle, slicer, "/fixed/block3_values")[0]
        yield out
    finally:
        slicer.close()


def stats_of(agg: NDArray[Any]) -> st.ColumnStats:
    """Exact statistics of aggregation values (``core.stats``, the scans' implementation)."""
    moments = st.Moments()
    moments.update(np.asarray(agg))
    return moments.result(rows=int(np.asarray(agg).shape[0]), exact=True)


def texts(
    spec: ColumnSpec, agg: NDArray[Any], fmt: NumberFormat = PLAIN, part: Selector = Selector.VALUE
) -> StatsTexts:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning from a cast (float16, uint64)
        return stats_texts(stats_of(agg), pa.axis_for(spec, part), fmt)


def number(value: float, fmt: NumberFormat = PLAIN) -> str:
    return pa.value_text(np.float64(value), pa.AxisSpec("number", "x"), fmt)


# ---------------------------------------------------------------------------------- records
def test_constants() -> None:
    assert STATS_VIEW == ("stats", 0)
    assert STATS_MAX_COLUMNS == MAX_SERIES == 8
    assert STATS_DEBOUNCE_MS == 300
    assert NOT_NUMERIC_TEXT == "Statistics need numbers, booleans, enums or times."
    assert UNAVAILABLE_TEXT == "Background work stopped."
    assert NO_VALUE_TEXT == "—"


def test_payloads_pickle_and_are_plain(specs: dict[str, ColumnSpec]) -> None:
    ref = ColumnRef("/table", ("value",))
    request = StatsRequest(STATS_VIEW, 3, 1, (ref,), ("value",), allow_temporary_budget=64 * MiB)
    axis = pa.axis_for(specs["table.ts"], Selector.VALUE)
    error = plain_error("BudgetExceededError", "Not enough memory.", detail="x")
    states = (
        ColumnStatsState(ref, "value", axis, stats_of(np.arange(5.0)), "exact", 5, 5, None, None),
        ColumnStatsState(ref, "value", None, None, "failed", 0, 5, None, error),
        ColumnStatsState(ref, "note", None, None, "not_numeric", 0, 5, NOT_NUMERIC_TEXT, None),
    )
    update = StatsUpdate(STATS_VIEW, 3, states, restarted=True)
    text = stats_texts(stats_of(np.arange(5.0)), axis, PLAIN)
    for payload in (request, update, text, *states):
        assert_plain(payload, max_items=None)
        again = pickle.loads(pickle.dumps(payload))  # noqa: S301  (the test's own bytes)
        assert type(again) is type(payload)
    again_update = pickle.loads(pickle.dumps(update))  # noqa: S301
    assert again_update.columns[0].stats == states[0].stats
    assert again_update.columns[1].error == error
    assert again_update.restarted
    assert pickle.loads(pickle.dumps(request)) == request  # noqa: S301


def test_request_validation() -> None:
    ref = ColumnRef("/t")
    req = StatsRequest(("stats", np.int64(0)), np.int64(2), np.int32(1), [ref], ["t"])  # type: ignore[arg-type]
    assert req.view == ("stats", 0)
    assert type(req.view[1]) is int
    assert type(req.gen) is int
    assert type(req.file_id) is int
    assert req.refs == (ref,)
    assert req.labels == ("t",)
    nine = tuple(ColumnRef("/t", index=(0, i), axis=0) for i in range(9))
    with pytest.raises(ValueError, match="1 to 8 columns"):
        StatsRequest(STATS_VIEW, 1, 1, (), ())
    with pytest.raises(ValueError, match="1 to 8 columns"):
        StatsRequest(STATS_VIEW, 1, 1, nine, tuple("abcdefghi"))
    assert len(StatsRequest(STATS_VIEW, 1, 1, nine[:8], tuple("abcdefgh")).refs) == 8
    with pytest.raises(ValueError, match="one label per column"):
        StatsRequest(STATS_VIEW, 1, 1, (ref,), ("a", "b"))
    with pytest.raises(TypeError):
        StatsRequest(STATS_VIEW, True, 1, (ref,), ("a",))
    with pytest.raises(TypeError):
        StatsRequest(STATS_VIEW, 1.0, 1, (ref,), ("a",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 0"):
        StatsRequest(STATS_VIEW, -1, 1, (ref,), ("a",))
    with pytest.raises(TypeError):
        StatsRequest(STATS_VIEW, 1, 1, ("/t",), ("a",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StatsRequest(STATS_VIEW, 1, 1, (ref,), (b"a",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StatsRequest(("stats",), 1, 1, (ref,), ("a",))  # type: ignore[arg-type]


def test_state_validation_and_percent() -> None:
    ref = ColumnRef("/t")
    rows = np.int64(37)
    state = ColumnStatsState(ref, "t", None, None, "scanning", rows, 100, None, None)  # type: ignore[arg-type]
    assert type(state.rows_done) is int
    assert state.percent == 37
    assert ColumnStatsState(ref, "t", None, None, "scanning", 1, 3, None, None).percent == 33
    assert ColumnStatsState(ref, "t", None, None, "exact", 0, 0, None, None).percent == 0
    big = 10**10
    assert (
        ColumnStatsState(ref, "t", None, None, "scanning", big - 1, big, None, None).percent == 99
    )
    with pytest.raises(ValueError, match="phase"):
        ColumnStatsState(ref, "t", None, None, "complete", 0, 1, None, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 0"):
        ColumnStatsState(ref, "t", None, None, "queued", -1, 1, None, None)
    with pytest.raises(TypeError):
        ColumnStatsState("/t", "t", None, None, "queued", 0, 1, None, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StatsUpdate(STATS_VIEW, 1, ("x",))  # type: ignore[arg-type]
    assert StatsUpdate(STATS_VIEW, 1, [state]).columns == (state,)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------- texts
def test_float_counts_and_specials(specs: dict[str, ColumnSpec]) -> None:
    out = texts(specs["table.value"], np.array([1.5, 2.5, np.nan, np.inf, -np.inf, np.nan]))
    assert out == StatsTexts(
        values="2",
        nan="2",
        nan_tooltip="2 NaN · 1 +Inf · 1 −Inf",
        min="1.5",
        max="2.5",
        mean="2.0",
        std="0.5",
    )
    fixed = texts(specs["table.value"], np.array([1.5, 2.5]), FIXED)
    assert (fixed.min, fixed.max, fixed.mean, fixed.std) == ("1.50", "2.50", "2.00", "0.50")
    many = stats_of(np.zeros(1_234_567))
    assert stats_texts(many, pa.axis_for(specs["table.value"], Selector.VALUE), PLAIN).values == (
        "1,234,567"
    )


def test_float16_mean_needs_no_cast_warning(specs: dict[str, ColumnSpec]) -> None:
    out = texts(specs["/dtypes/be_f2"], np.array([1.5, 2.25], dtype=np.float32))
    assert (out.min, out.max, out.mean, out.std) == ("1.5", "2.25", "1.875", "0.375")
    huge = stats_of(np.array([60000.0, 65504.0], dtype=np.float32))
    huge = dataclasses.replace(huge, mean=1e300)  # beyond float16: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = stats_texts(huge, pa.axis_for(specs["/dtypes/be_f2"], Selector.VALUE), PLAIN)
    assert text.mean == number(1e300)


def test_integer_columns(specs: dict[str, ColumnSpec]) -> None:
    out = texts(specs["table.id"], np.array([1, 2, 3, 4], dtype=np.int64))
    assert (out.values, out.min, out.max, out.mean, out.std) == (
        "4",
        "1",
        "4",
        "2.5",
        "1.118033988749895",
    )
    # int64 near 2**62 stays exact; the mean is a float, never a wrong exact integer
    big = np.array([2**62 + 1, 2**62 + 3], dtype=np.int64)
    out = texts(specs["table.id"], big, FIXED)
    assert (out.min, out.max) == (f"{2**62 + 1:,}", f"{2**62 + 3:,}")
    assert out.mean == number(float(2**62 + 2), FIXED)
    assert "e+18" in out.mean
    # an integer-valued mean of an int column is still written as a float
    assert texts(specs["/dtypes/int8"], np.array([1, 3], dtype=np.int8)).mean == "2.0"


def test_uint64_near_2_64(specs: dict[str, ColumnSpec]) -> None:
    values = np.array([2**64 - 1, 2**64 - 2, 2**63 + 5], dtype=np.uint64)
    out = texts(specs["/dtypes/uint64"], values)
    assert (out.min, out.max) == (str(2**63 + 5), str(2**64 - 1))
    grouped = texts(specs["/dtypes/uint64"], values, FIXED)
    assert (grouped.min, grouped.max) == (f"{2**63 + 5:,}", "18,446,744,073,709,551,615")
    assert out.mean.endswith("e+19")
    assert out.std == number(float(np.std(values.astype(np.float64))))


def test_bool_and_enum(specs: dict[str, ColumnSpec]) -> None:
    flag = texts(specs["table.flag"], np.array([1, 0, 0, 1], dtype=np.uint8))
    assert (flag.min, flag.max, flag.mean, flag.std) == ("False", "True", "0.5", "0.5")
    kind = texts(specs["table.kind"], np.array([0, 2, 2], dtype=np.int8))
    assert (kind.min, kind.max) == ("A (0)", "C (2)")
    assert kind.mean == "1.3333333333333333"  # a fraction, never a label
    wide = texts(specs["/dtypes/enum_u16"], np.array([0, 1000, 65535], dtype=np.uint16))
    assert (wide.min, wide.max) == ("IDLE (0)", "MAX (65535)")
    one = texts(specs["table.kind"], np.array([1, 1], dtype=np.int8))
    assert one.mean == "1.0"  # an integral mean of an enum is not shown as "B (1)"


def test_ns_times_instant_mean_duration_std(specs: dict[str, ColumnSpec]) -> None:
    """big_table ``ts`` (int64 ns, CF units "nanoseconds since 1970-01-01T00:00:00Z")."""
    spec = specs["table.ts"]
    axis = pa.axis_for(spec, Selector.VALUE)
    assert axis.kind == "time"
    out = texts(spec, np.array([T0, T0 + 2 * 10**9], dtype=np.int64))
    assert out.min == pa.value_text(T0, axis, PLAIN) == "2020-01-01"
    assert out.max == pa.value_text(T0 + 2 * 10**9, axis, PLAIN) == "2020-01-01 00:00:02"
    assert out.mean == pa.value_text(T0 + 10**9, axis, PLAIN) == "2020-01-01 00:00:01"
    assert out.std == f"{number(1e9)} nanoseconds"
    # datetime64[ns] and pandas datetime64[ns]: instants in ns, the std in the NumPy unit
    for name in ("/dtypes/datetime64_opaque", "pandas"):
        out = texts(specs[name], np.array([T0, T0 + 4 * 10**9], dtype=np.int64))
        a = pa.axis_for(specs[name], Selector.VALUE)
        assert out.mean == pa.value_text(T0 + 2 * 10**9, a, PLAIN) == "2020-01-01 00:00:02"
        assert out.std == f"{number(2e9)} ns"
    # HDF5 time (seconds): rounded to whole seconds
    out = texts(specs["/dtypes/time_unix_d64"], np.array([0, 4], dtype=np.int64))
    assert (out.mean, out.std) == ("1970-01-01 00:00:02", "2.0 s")


def test_cf_times(specs: dict[str, ColumnSpec]) -> None:
    out = texts(specs["/dtypes/time_cf"], np.array([0, 4], dtype=np.int64))  # int seconds
    assert (out.min, out.max, out.mean) == (
        "1970-01-01",
        "1970-01-01 00:00:04",
        "1970-01-01 00:00:02",
    )
    assert out.std == "2.0 seconds"
    out = texts(specs["/dtypes/time_cf_ms"], np.array([0.5, 3.0]))  # float ms: not rounded
    assert out.mean == "2000-01-01 00:00:00.001750"
    assert out.std == "1.25 milliseconds"


def test_durations(specs: dict[str, ColumnSpec]) -> None:
    out = texts(specs["/dtypes/timedelta64_opaque"], np.array([2, 4], dtype=np.int64))
    assert (out.min, out.max, out.mean, out.std) == ("2 s", "4 s", "3 s", "1.0 s")
    grouped = texts(specs["/dtypes/timedelta64_opaque"], np.array([0, 3000], dtype=np.int64))
    assert (grouped.max, grouped.mean) == ("3,000 s", "1,500 s")


def test_complex_magnitude(specs: dict[str, ColumnSpec]) -> None:
    out = texts(
        specs["/dtypes/complex64"], np.array([1.0, 2.0], dtype=np.float32), part=Selector.ABS
    )
    assert (out.min, out.max, out.mean, out.std) == ("|z| 1.0", "|z| 2.0", "|z| 1.5", "0.5")


def test_all_nan_and_no_values(specs: dict[str, ColumnSpec]) -> None:
    out = texts(specs["table.value"], np.full(3, np.nan))
    assert out == StatsTexts("0", "3", "3 NaN · 0 +Inf · 0 −Inf", *(["—"] * 4))
    ts = texts(specs["table.ts"], np.array([], dtype=np.int64))
    assert (ts.values, ts.min, ts.mean, ts.std) == ("0", "—", "—", "—")
    inf = texts(specs["table.value"], np.array([np.inf, -np.inf]))
    assert (inf.values, inf.nan_tooltip, inf.min) == (
        "0",
        "0 NaN · 1 +Inf · 1 −Inf",
        "—",
    )


def test_out_of_range_values_fall_back_to_numbers(specs: dict[str, ColumnSpec]) -> None:
    """A mean or extreme no column value can hold (a damaged cache header) is written as a
    number rather than raising."""
    axis = pa.axis_for(specs["/dtypes/datetime64_opaque"], Selector.VALUE)
    stats = st.ColumnStats(1, 1, 1, 0, 0, 0, 2**70, 2**70, 1e30, 0.0, True)
    out = stats_texts(stats, axis, PLAIN)
    assert out.mean == number(1e30)
    assert out.min == number(float(2**70))

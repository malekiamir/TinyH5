"""Payloads and texts of the column statistics (Qt-free; Milestone 5a contract 4.2.4).

The Column Statistics pane asks ``StatsPort.request`` for the statistics of 1 to
:data:`STATS_MAX_COLUMNS` columns of one dataset (:class:`StatsRequest`) and receives
:class:`StatsUpdate` records, each holding one :class:`ColumnStatsState` per requested column
in request order. The statistics themselves are M4's (``core.stats.ColumnStats`` from the plot
cache header, fill arithmetic or a ``plot_scan`` scan, contract 3.5); this module only carries
them and writes them as texts.

**Texts** (:func:`stats_texts`, contract 4.2.4 and 5.2): the counts grouped (``"262,144"``);
min and max through ``plot_axes.value_text`` on the column's axis, so they read exactly as the
grid's cells (times as UTC instants in the column's own unit, enum labels with their value,
int64/uint64 exact, a complex magnitude with its ``|z|`` symbol); the mean as a value of the
column's axis: an instant of a time column (rounded to the column's unit when it counts whole
units), a duration of a duration column, a fraction of a bool column, otherwise a floating-point
number (an integer or enum column's mean is not a stored value, so it is written as a float);
the standard deviation as a floating-point number, followed by the column's own unit for time
and duration columns (``"75673484063.68 ns"``, a CF column's unit word: ``"12.5 days"``). A
value that is ``None`` (no finite value) reads :data:`NO_VALUE_TEXT`.

Every record is a frozen dataclass with slots that pickles and passes
``check_plain(max_items=None)``; positions and counts are Python ints (rule 12).

Thread: any (immutable records and pure functions).
"""

from __future__ import annotations

import math
import operator
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, get_args

import numpy as np

from tinyh5.core.stats import ColumnStats
from tinyh5.services.cells import NumberFormat
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.plot_axes import AxisSpec, value_text
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.requests import ViewKey

__all__ = [
    "NOT_NUMERIC_TEXT",
    "NO_VALUE_TEXT",
    "STATS_DEBOUNCE_MS",
    "STATS_MAX_COLUMNS",
    "STATS_VIEW",
    "UNAVAILABLE_TEXT",
    "ColumnStatsState",
    "StatsPhase",
    "StatsRequest",
    "StatsTexts",
    "StatsUpdate",
    "stats_texts",
]

#: The statistics pane's one view (generations, contract 3.9).
STATS_VIEW: Final[ViewKey] = ("stats", 0)
#: At most this many columns per request (= ``plot_types.MAX_SERIES``, product decision 7 #10).
STATS_MAX_COLUMNS: Final = 8
#: The pane asks this long after its target last changed (7 #9).
STATS_DEBOUNCE_MS: Final = 300

type StatsPhase = Literal[
    "queued", "scanning", "exact", "stopped", "failed", "unavailable", "not_numeric"
]

#: ``ColumnStatsState.reason`` of a column without statistics (5.2's status text).
NOT_NUMERIC_TEXT: Final = "Statistics need numbers, booleans, enums or times."
#: ``ColumnStatsState.reason`` while the worker is unavailable (5.2's status text).
UNAVAILABLE_TEXT: Final = "Background work stopped."
#: A statistic that does not exist (no finite value).
NO_VALUE_TEXT: Final = "—"

_PHASES: Final = frozenset(get_args(StatsPhase.__value__))
_MINUS: Final = "−"
#: The axis of numbers without a column (means and standard deviations).
_NUMBER_AXIS: Final = AxisSpec("number", "Value")
_SINCE: Final = re.compile(r"\s+since\s+", re.IGNORECASE)


# ------------------------------------------------------------------------------- helpers
def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


def _int(obj: object, name: str, *, minimum: int = 0) -> int:
    """The field ``name`` as a Python int (NumPy integers converted), stored back; a bool or a
    float raises ``TypeError``, a value below ``minimum`` ``ValueError``."""
    raw = getattr(obj, name)
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError(f"{type(obj).__name__}.{name} must be an int, not a bool")
    value = operator.index(raw)
    if value < minimum:
        raise ValueError(f"{type(obj).__name__}.{name} must be at least {minimum}, not {value}")
    _set(obj, name, value)
    return value


def _tuple(obj: object, name: str) -> tuple[object, ...]:
    value = getattr(obj, name)
    if not isinstance(value, tuple):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError(f"{type(obj).__name__}.{name} must be a tuple")
        value = tuple(value)
        _set(obj, name, value)
    return value


def _view(obj: object, view: object) -> None:
    """``obj.view`` checked as a ``(str, int)`` pair and stored with a Python int."""
    if (
        not isinstance(view, tuple)
        or len(view) != 2
        or not isinstance(view[0], str)
        or isinstance(view[1], bool)
    ):
        raise TypeError(f"{type(obj).__name__}.view must be a (str, int) pair, not {view!r}")
    _set(obj, "view", (view[0], operator.index(view[1])))


# ------------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class StatsRequest:
    """``StatsPort.request``: the statistics of 1 to :data:`STATS_MAX_COLUMNS` columns of one
    dataset (complex columns through ``Selector.ABS``), labelled with the grid's header
    names."""

    view: ViewKey
    gen: int
    file_id: int
    refs: tuple[ColumnRef, ...]
    labels: tuple[str, ...]  #: the grid's header names, one per ref
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        _view(self, self.view)
        _int(self, "gen")
        _int(self, "file_id")
        _int(self, "allow_temporary_budget")
        refs = _tuple(self, "refs")
        if not 1 <= len(refs) <= STATS_MAX_COLUMNS:
            raise ValueError(f"statistics cover 1 to {STATS_MAX_COLUMNS} columns, not {len(refs)}")
        if not all(isinstance(ref, ColumnRef) for ref in refs):
            raise TypeError("StatsRequest.refs must hold ColumnRefs")
        labels = _tuple(self, "labels")
        if not all(isinstance(label, str) for label in labels):
            raise TypeError("StatsRequest.labels must hold str names")
        if len(labels) != len(refs):
            raise ValueError(
                f"StatsRequest needs one label per column ({len(refs)}), not {len(labels)}"
            )


@dataclass(frozen=True, slots=True, eq=False)
class ColumnStatsState:
    """Where one requested column stands (``StatsUpdate.columns``)."""

    ref: ColumnRef
    label: str
    axis: AxisSpec | None  #: ``SeriesInfo.axis`` (texts); ``None`` until the column is known
    stats: ColumnStats | None  #: exact in phase "exact", the last partial while scanning
    phase: StatsPhase
    rows_done: int
    rows_total: int
    reason: str | None  #: :data:`NOT_NUMERIC_TEXT` / :data:`UNAVAILABLE_TEXT` (5.2)
    error: ErrorInfo | None  #: phase "failed"

    def __post_init__(self) -> None:
        if not isinstance(self.ref, ColumnRef):
            raise TypeError("ColumnStatsState.ref must be a ColumnRef")
        if self.phase not in _PHASES:
            raise ValueError(
                f"ColumnStatsState.phase must be one of {sorted(_PHASES)}, not {self.phase!r}"
            )
        _int(self, "rows_done")
        _int(self, "rows_total")
        if self.error is not None and not isinstance(self.error, ErrorInfo):
            raise TypeError("ColumnStatsState.error must be an ErrorInfo")

    @property
    def percent(self) -> int:
        """The scanned share as a whole percent, ``(100 * rows_done) // rows_total`` (the
        plot's rule, "Approximate · 37% scanned"), 0 for an empty column. (An addition to
        4.2.4 for the pane's status texts.)"""
        if self.rows_total <= 0:
            return 0
        return min(100, (100 * self.rows_done) // self.rows_total)


@dataclass(frozen=True, slots=True, eq=False)
class StatsUpdate:
    """The one payload of ``StatsService.updated``: every requested column, in request
    order."""

    view: ViewKey
    gen: int
    columns: tuple[ColumnStatsState, ...]
    restarted: bool = False  #: a worker scan was resubmitted after ``WORKER_RESTARTED``

    def __post_init__(self) -> None:
        _view(self, self.view)
        _int(self, "gen")
        columns = _tuple(self, "columns")
        if not all(isinstance(c, ColumnStatsState) for c in columns):
            raise TypeError("StatsUpdate.columns must hold ColumnStatsStates")
        _set(self, "restarted", bool(self.restarted))


@dataclass(frozen=True, slots=True)
class StatsTexts:
    """The pane's cells of one column (5.2)."""

    values: str
    nan: str
    nan_tooltip: str
    min: str
    max: str
    mean: str
    std: str


# ------------------------------------------------------------------------------- texts
def _number(value: float, fmt: NumberFormat) -> str:
    """A floating-point number as the grid writes a float64 cell in ``fmt``."""
    return value_text(np.float64(value), _NUMBER_AXIS, fmt)


def _counts_whole_units(axis: AxisSpec) -> bool:
    """A time or duration axis whose aggregation values count whole units (int64 counts:
    datetime64, timedelta64, HDF5 and PyTables times, pandas times, integer CF numbers);
    ``False`` for CF times stored as floating-point numbers."""
    column = axis.column
    if column is not None and column.kind == "cf_time":
        rd = column.dtype.read_dtype
        return rd is not None and rd.kind in "iu"
    return axis.cf is None


def _extreme_text(value: float | int, axis: AxisSpec, fmt: NumberFormat) -> str:
    """Min or max: a value of the column, written as the grid writes it."""
    try:
        return value_text(value, axis, fmt)
    except (ValueError, TypeError, OverflowError):
        return _number(float(value), fmt)


def _mean_text(mean: float, axis: AxisSpec, fmt: NumberFormat) -> str:
    """The mean as a value of the column's axis (module docstring)."""
    if not math.isfinite(mean):
        return _number(mean, fmt)
    try:
        if axis.kind in ("time", "duration"):
            if _counts_whole_units(axis):
                return value_text(round(mean), axis, fmt)
            return value_text(np.float64(mean), axis, fmt)
        if axis.kind == "number":  # floats and complex parts ("|z| …")
            return value_text(np.float64(mean), axis, fmt)
    except (ValueError, TypeError, OverflowError):
        pass
    return _number(mean, fmt)


def _duration_unit(axis: AxisSpec) -> str:
    """The unit a time or duration column counts in: its NumPy unit (``"ns"``, ``"10s"``,
    ``"M"``), or a CF column's unit word as the file writes it (``"days"``)."""
    if axis.cf is not None:
        return _SINCE.split(axis.cf.units.strip(), maxsplit=1)[0].strip()
    return axis.dt_unit


def _std_text(std: float, axis: AxisSpec, fmt: NumberFormat) -> str:
    """The population standard deviation: a number, a duration for time axes."""
    text = _number(std, fmt)
    if axis.kind in ("time", "duration"):
        unit = _duration_unit(axis)
        if unit:
            return f"{text} {unit}"
    return text


def stats_texts(stats: ColumnStats, axis: AxisSpec, fmt: NumberFormat) -> StatsTexts:
    """The pane's texts of ``stats`` of a column on ``axis`` in number format ``fmt`` (module
    docstring): values ``"{n_finite:,}"``, NaN ``"{n_nan:,}"`` and its tooltip
    ``"{n_nan:,} NaN · {n_posinf:,} +Inf · {n_neginf:,} −Inf"``; min, max, mean and std, or
    :data:`NO_VALUE_TEXT` where there is no finite value."""
    tooltip = f"{stats.n_nan:,} NaN · {stats.n_posinf:,} +Inf · {stats.n_neginf:,} {_MINUS}Inf"
    lo = NO_VALUE_TEXT if stats.min is None else _extreme_text(stats.min, axis, fmt)
    hi = NO_VALUE_TEXT if stats.max is None else _extreme_text(stats.max, axis, fmt)
    mean = NO_VALUE_TEXT if stats.mean is None else _mean_text(stats.mean, axis, fmt)
    std = NO_VALUE_TEXT if stats.std is None else _std_text(stats.std, axis, fmt)
    return StatsTexts(
        values=f"{stats.n_finite:,}",
        nan=f"{stats.n_nan:,}",
        nan_tooltip=tooltip,
        min=lo,
        max=hi,
        mean=mean,
        std=std,
    )

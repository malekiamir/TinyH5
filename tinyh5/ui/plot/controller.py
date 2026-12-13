"""One plot's state, requests and lookups (contract 4.4.7, 3.3-3.11, 5.2, 4.6).

:class:`PlotController` sits between the plot's widgets (``PlotView``, the series panel, the
readout and status labels of ``PlotPanel``) and the plot service (a
:class:`~tinyh5.services.ports.PlotPort`). It never touches HDF5, a cache file or any other
file (rule 40) and imports no pyqtgraph (rule 26): it holds arrays and computes what the view
draws; the panel pushes them into the view.

**What it holds** (all charged to ``plot_buffers`` without borrowing, 3.10, rule 37):

* per plotted column (the Ys, then an X column) the :class:`~tinyh5.core.decimate.LevelBuffer`
  of every level from ``SeriesInfo.ui_from`` up, allocated at full size when the plot opens (a
  refused reservation retries one level coarser, down to the top level; flows A and B adopt
  ``PlotOpened.levels`` without a copy), the coarse preview's spans (a refused span stops the
  preview there) and the column's statistics so far;
* the current view's arrays (``LinePoints`` per series, the preview joins, scatter points) in
  **one** lease that is resized, never reserved twice (a refused line view is drawn from a
  coarser level, a refused scatter becomes a density plot), the scatter cache image's lease
  (:meth:`PlotController.reserve_scatter_cache`) and the histogram's or density grid's lease;
* the ``PlotOpened`` record, charged to ``decoded_strings`` (forced) while open.

**Flows** (3.3): :meth:`PlotController.open` bumps the view (``PlotPort.bump``) and sends a
``PlotRequest``; ``opened`` gives the flow, ``updated`` brings coarse spans, scan partials
(level deltas; a partial of another ``scan_id`` resets the column's buffers first, so a
resubmitted, retried or rebuilt scan never raises), results, histogram and density snapshots
and rebuilt column specs. Every flow ends with :attr:`PlotController.phase` ``"ready"`` (or
``"error"``, or ``"empty"`` when nothing can be plotted). Arrays recomputed while a scan runs
are announced through ``pointsChanged`` at most every :data:`UI_REPAINT_MIN_MS` (rule 38).

**Zoom and pan** (3.6): :meth:`PlotController.on_range` redraws at once from the levels in
memory (``decimate.serve`` with at most ``IMMEDIATE_RECORDS_PER_COLUMN`` records per bucket
column and ``IMMEDIATE_TOTAL_MAX`` in all), rows no level covers from the coarse spans (with
dotted joins across unsampled rows), and asks for the visible range at screen resolution
through a single-flight, latest-wins throttle (one ``ViewRequest`` in flight; a newer range
waits as the pending one). A ``ViewResult`` for the current range and pixel grid is applied;
a served answer that arrives after the range moved on (a round trip longer than the input's
pace) is drawn too when it covers the visible range on the same grid and is finer than what
is drawn (by rows per drawn record), while the current range is asked next. While the view
grows (zooming out) faster than the answers come, the next range is asked ahead: grown about
the zoom's anchor by the steps one round trip sees, so that its answer covers the view it
arrives in; once the view stops growing, the range itself is asked. A not-served or
non-exact answer with nothing pending gets the settled serve from memory
(``SERVE_MAX_RECORDS`` per series), and the finer of the two is kept. Log
axes map data here (log10, values <= 0 dropped) [PL17]. Two consecutive line frames slower
than :data:`LINE_FRAME_SLOW_MS` switch the pixel grid to one bucket per logical pixel until
the plot's size changes (3.6 #11).

**Charts** (5.2): Line from levels and views; Scatter from ``PointsResult`` while the drawn
points (rows x visible series) are at most ``plot/density_threshold``, else Density of the
current series; an X found unsorted switches an automatic Line to Scatter (or Density) with
the notice of 4.6. Histogram and Density show one series (the current one); a histogram is
re-binned on the UI thread (bins snapped to ``BIN_CHOICES`` and capped at the plot width) with
no request.

**Notices** (``noticeRaised``) carry ``(kind, text, actions)``: ``kind`` names the banner,
``text`` is its exact 4.6 text and ``actions`` its buttons as ``(action id, button text)``
pairs. The kinds and action ids are the ``NOTICE_*`` and ``ACTION_*`` constants; the error
behind a banner's Details and Copy is :meth:`PlotController.notice_error`.

Thread: UI only.
"""

from __future__ import annotations

import bisect
import contextlib
import dataclasses
import logging
import math
import operator
import posixpath
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core import decimate as dec
from tinyh5.core.budget import DECODED_STRINGS, PLOT_BUFFERS, BudgetLease, MemoryBudget
from tinyh5.core.decimate import (
    BucketRecords,
    LevelBuffer,
    LinePoints,
    PixelGrid,
    PyramidLevel,
    Selector,
)
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.stats import BIN_CHOICES, FixedHistogram, IntHistogram, snap_bins
from tinyh5.core.util import fmt_bytes
from tinyh5.services import plot_axes as pa
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_path, display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
from tinyh5.services.plot_types import (
    MAX_SERIES,
    ChartType,
    CoarseDone,
    CoarsePart,
    ColumnRef,
    CsvRequest,
    DensitySnapshot,
    DensitySpec,
    HistSnapshot,
    HistSpec,
    PlotFailed,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    PointsRequest,
    PointsResult,
    ScanPartial,
    ScanResult,
    SeriesInfo,
    Sortedness,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.ports import BrowsePort, PlotPort
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.ui.errors import guarded
from tinyh5.ui.plot.model import HIT_RADIUS_PX, SERIES_SLOTS, PlotBin, PlotPoint, SeriesStyle
from tinyh5.ui.plot.state import PlotViewState

__all__ = [
    "ACTION_BUILD_AGAIN",
    "ACTION_COPY",
    "ACTION_DETAILS",
    "ACTION_DISMISS",
    "ACTION_RESTART_WORKER",
    "ACTION_RETRY",
    "ACTION_RIGHT_AXIS",
    "ACTION_SHOW_SOURCES",
    "ACTION_STOP_RAISE",
    "AHEAD_MAX_FACTOR",
    "AHEAD_MAX_STEPS",
    "CONVENTIONS_WAIT_MS",
    "DENSITY_REREQUEST_MS",
    "LINE_FRAME_SLOW_MS",
    "NOTICE_CHART_FAILED",
    "NOTICE_DENSITY_AUTO",
    "NOTICE_DENSITY_ONE_SERIES",
    "NOTICE_HIST_ONE_SERIES",
    "NOTICE_RAISE_HELD",
    "NOTICE_READ_FAILURE",
    "NOTICE_RIGHT_AXIS",
    "NOTICE_STOPPED",
    "NOTICE_TOO_MANY_SERIES",
    "NOTICE_VDS",
    "NOTICE_WORKER_CRASHED",
    "NOTICE_WORKER_UNAVAILABLE",
    "NOTICE_X_NOT_SORTED",
    "RIGHT_AXIS_SUGGEST_RATIO",
    "UI_REPAINT_MIN_MS",
    "PlotController",
    "PlotNotice",
    "PlotPhase",
    "PlotSpec",
]

log = logging.getLogger(__name__)

type PlotPhase = Literal["idle", "opening", "coarse", "scanning", "ready", "empty", "error"]
#: ``noticeRaised``'s payload: ``(kind, text, ((action id, button text), ...))``.
type PlotNotice = tuple[str, str, tuple[tuple[str, str], ...]]

#: No progressive update repaints more often (rule 38) [TS15].
UI_REPAINT_MIN_MS: Final = 100
#: Two visible series whose finite ranges differ more than this get the right-axis banner.
RIGHT_AXIS_SUGGEST_RATIO: Final = 1_000.0
#: The first draw waits this long for pending conventions (4.4.7).
CONVENTIONS_WAIT_MS: Final = 500
#: Two consecutive line frames slower than this switch to logical-pixel buckets (3.6 #11).
LINE_FRAME_SLOW_MS: Final = 50.0
#: A range asked ahead while the view grows (3.6 #6) is grown by at most this many more steps.
AHEAD_MAX_STEPS: Final = 4
#: Only steps that grow the range by at most this factor each are a growing view's steps (a
#: wheel notch is about 1.35; a box zoom out or a reset is one step, not a storm).
AHEAD_MAX_FACTOR: Final = 2.0
#: A density plot asks for the visible ranges again this long after the last range change.
DENSITY_REREQUEST_MS: Final = 300

# Notice kinds (the banners of 4.6).
NOTICE_X_NOT_SORTED: Final = "x_not_sorted"
NOTICE_DENSITY_AUTO: Final = "density_auto"
NOTICE_HIST_ONE_SERIES: Final = "hist_one_series"
NOTICE_DENSITY_ONE_SERIES: Final = "density_one_series"
NOTICE_RIGHT_AXIS: Final = "right_axis"
NOTICE_TOO_MANY_SERIES: Final = "too_many_series"
NOTICE_STOPPED: Final = "stopped"
NOTICE_WORKER_CRASHED: Final = "worker_crashed"
NOTICE_WORKER_UNAVAILABLE: Final = "worker_unavailable"
NOTICE_READ_FAILURE: Final = "read_failure"
NOTICE_RAISE_HELD: Final = "raise_held"
NOTICE_VDS: Final = "vds"
NOTICE_CHART_FAILED: Final = "chart_failed"
# Action ids of the notices' buttons.
ACTION_BUILD_AGAIN: Final = "build_again"
ACTION_RESTART_WORKER: Final = "restart_worker"
ACTION_RETRY: Final = "retry"
ACTION_DETAILS: Final = "details"
ACTION_COPY: Final = "copy"
ACTION_RIGHT_AXIS: Final = "right_axis"
ACTION_DISMISS: Final = "dismiss"
ACTION_STOP_RAISE: Final = "stop_raise"
ACTION_SHOW_SOURCES: Final = "show_sources"

_NUMBER_AXIS: Final = AxisSpec("number", "")
_ERROR_ACTIONS: Final = (
    (ACTION_RETRY, "Retry"),
    (ACTION_DETAILS, "Details"),
    (ACTION_COPY, "Copy"),
)
_RESTART_ACTIONS: Final = ((ACTION_RESTART_WORKER, "Restart Background Worker"),)

# Texts of 4.6.
_IDLE_LINE: Final = "Point at a value to read it; click to select its row."
_IDLE_BAR: Final = "Point at a bar to read its count."
_IDLE_BIN: Final = "Point at a bin to read its count."
_LOG_SUFFIX: Final = " · values ≤ 0 are not drawn on a log axis"
_WORKER_TEXT: Final = "Background work stopped, so the plot stays approximate."
_READ_FAILURE_TEXT: Final = "Some values could not be read; the plot leaves gaps there."
_HIST_ONE_TEXT: Final = "A histogram shows one series at a time; choose it in the series list."
_DENSITY_ONE_TEXT: Final = (
    "A density plot shows one series at a time; choose it in the series list."
)

#: Kinds of an error that put the whole plot into its error state when nothing is drawn.
_DATASET_ERROR_KINDS: Final = frozenset(
    {
        "FilterUnavailableError",
        "UnsupportedDtypeError",
        "ChunkTooLargeError",
        "BudgetExceededError",
        "CorruptFileError",
        "FileChangedError",
        "FileGoneError",
        "ObjectNotFoundError",
        "PermissionDeniedError",
    }
)
#: Kinds a temporary memory raise can overcome (the presenter offers it, 4.5.4).
_RAISE_KINDS: Final = frozenset({"ChunkTooLargeError", "BudgetExceededError"})
#: Bytes a drawn line point costs beyond its arrays (pyqtgraph's path, 3.10) [PL30].
_PATH_BYTES_PER_POINT: Final = 44
#: Bytes a drawn scatter point costs (arrays and pixmap fragments, 3.10) [PL30].
_SCATTER_BYTES_PER_POINT: Final = 104
#: Bytes of a histogram: the fine counts and each display bin (3.10).
_HIST_BASE_BYTES: Final = 72_000 * 8
_HIST_BIN_BYTES: Final = 40
#: Bytes per density bin: uint32 counts, float32 log and the ARGB image (3.10) [PL22].
_DENSITY_BIN_BYTES: Final = 12
_DENSITY_MIN_BINS: Final = 64
_DENSITY_MAX_BINS: Final = 1024
#: A window of candidate points around the pointer is cut at this many points per series.
_NEAREST_WINDOW_MAX: Final = 4096
_PAD: Final = 0.02
_HALF_MAX: Final = 8.98846567431158e307  # DBL_MAX / 2
_PHASES_ACTIVE: Final = frozenset({"coarse", "scanning", "ready"})


# =============================================================================== records
@dataclass(frozen=True, slots=True)
class PlotSpec:
    """What a plot shows: the Y series, the X column (``None``: the row index), the chart
    (``chart_auto``: the rules of 5.2 may change it), the complex part of complex series, the
    rows X zooms to once opened (Plot Selected of a part of the rows) and the series a histogram
    or density plot shows."""

    ys: tuple[ColumnRef, ...]
    x: ColumnRef | None
    chart: ChartType
    chart_auto: bool  # auto: the rules of 5.2 may change it
    part: Selector
    rows: tuple[int, int] | None = None  # zoom X to these rows once opened
    current: int = 0  # the series a histogram or density shows

    def __post_init__(self) -> None:
        ys = tuple(self.ys)
        if not 1 <= len(ys) <= MAX_SERIES:
            raise ValueError(f"a plot shows 1 to {MAX_SERIES} series, not {len(ys)}")
        if not all(isinstance(y, ColumnRef) for y in ys):
            raise TypeError("PlotSpec.ys must hold ColumnRefs")
        object.__setattr__(self, "ys", ys)
        if self.chart not in ("line", "scatter", "density", "histogram"):
            raise ValueError(f"unknown chart {self.chart!r}")
        object.__setattr__(self, "chart_auto", bool(self.chart_auto))
        object.__setattr__(self, "part", Selector(self.part))
        if self.rows is not None:
            r0, r1 = (operator.index(r) for r in self.rows)
            if r0 < 0 or r1 < r0:
                raise ValueError(f"rows {self.rows!r} are not a row range")
            object.__setattr__(self, "rows", (r0, r1))
        current = operator.index(self.current)
        if not 0 <= current < len(ys):
            current = 0
        object.__setattr__(self, "current", current)


@dataclass(eq=False)
class _Span:
    """A coarse-preview span of one column: rows ``[r0, r1)`` and its bucket records."""

    r0: int
    r1: int
    rec: BucketRecords


@dataclass(eq=False)
class _Column:
    """One plotted column (a Y series, or the X column) and what memory holds of it."""

    ref: ColumnRef
    info: SeriesInfo | None = None
    axis: AxisSpec = ROW_AXIS
    n: int = 0
    dtype: np.dtype[Any] | None = None
    buffers: list[LevelBuffer] = field(default_factory=list)  # finest level first
    lease: BudgetLease | None = None
    scan_id: int | None = None
    stats: Any = None  # ColumnStats | None
    spans: list[_Span] = field(default_factory=list)  # sorted by r0
    cache_path: str | None = None

    @property
    def ok(self) -> bool:
        return self.info is not None and self.info.reason is None and self.dtype is not None

    def levels(self) -> list[PyramidLevel]:
        return [b.view() for b in self.buffers if b.filled]

    def coverage(self) -> int:
        """Rows ``[0, coverage)`` the filled levels cover (levels fill in row order)."""
        end = 0
        for b in self.buffers:
            if b.filled:
                end = max(end, min(b.filled * dec.level_bucket(b.level), self.n))
        return end

    def held_level(self) -> int:
        """The finest level allocated (a ``ViewRequest`` serves only finer file levels)."""
        if self.buffers:
            return self.buffers[0].level
        return dec.top_level(max(self.n, 1)) + 1

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        self.buffers = []
        self.spans = []


@dataclass(eq=False)
class _Drawn:
    """What the view shows of one line series."""

    points: LinePoints
    level: int  # 0: raw rows (exact M4); L: the finest level served; -1: coarse spans only
    exact: bool
    joins: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    xs: NDArray[np.float64] | None = None  # x with NaN filled forward (nearest-point search)
    rows: float | None = None  # a late view answer: rows per bucket of its (wider) range

    @property
    def step(self) -> float:
        """Rows per drawn record: a late answer's bucket, ``FACTOR ** level`` for a level (1
        for raw rows), ``inf`` for the coarse spans."""
        if self.rows is not None:
            return self.rows
        return math.inf if self.level < 0 else float(dec.FACTOR) ** self.level


@dataclass(eq=False)
class _Scatter:
    """The points of one scatter series in plot coordinates (log axes applied)."""

    result: PointsResult
    x: NDArray[np.float64]
    y: NDArray[np.float64]


@dataclass(eq=False)
class _InFlight:
    request: ViewRequest
    series: tuple[int, ...]
    sent_ns: int = 0  # ``time.perf_counter_ns()`` when it was sent: the round trip's start
    ahead: bool = False  # its range was asked ahead of a growing view (3.6 #6)


# =============================================================================== helpers
def _log10(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """log10 of the positive values, NaN elsewhere (no warning)."""
    out = np.full(a.shape, np.nan, dtype=np.float64)
    good = np.isfinite(a) & (a > 0)
    np.log10(a, out=out, where=good)
    return out


def _span(lo: float, hi: float) -> float:
    """``hi - lo`` without overflow (``x1/2 - x0/2`` beyond DBL_MAX/2) [TS11]."""
    if abs(lo) > _HALF_MAX or abs(hi) > _HALF_MAX:
        return (hi / 2.0 - lo / 2.0) * 2.0 if abs(hi / 2.0 - lo / 2.0) <= _HALF_MAX else math.inf
    return hi - lo


def _padded(lo: float, hi: float, frac: float = _PAD) -> tuple[float, float]:
    """``lo..hi`` widened by ``frac`` of the span on each side, finite (an empty span gets
    room around its value)."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return (0.0, 1.0)
    if hi < lo:
        lo, hi = hi, lo
    half_lo, half_hi = lo / 2.0, hi / 2.0
    half_span = half_hi - half_lo
    if half_span <= 0.0:
        d = abs(lo) * frac if lo != 0.0 else 1.0
        if not math.isfinite(lo + d) or not math.isfinite(lo - d):
            d = abs(lo) * 1e-6
        return (lo - d, lo + d)
    d2 = half_span * frac  # half of the padding
    a = (half_lo - d2) * 2.0
    b = (half_hi + d2) * 2.0
    if not math.isfinite(a):
        a = -1.7976931348623157e308
    if not math.isfinite(b):
        b = 1.7976931348623157e308
    return (a, b)


def _finite_minmax(values: NDArray[Any]) -> tuple[float, float] | None:
    a = np.asarray(values, dtype=np.float64)
    good = a[np.isfinite(a)]
    if good.shape[0] == 0:
        return None
    return float(good.min()), float(good.max())


def _agg_to_coord(values: NDArray[Any], axis: AxisSpec) -> NDArray[np.float64]:
    """Aggregation-unit values (histogram edges, which are floats) as plot coordinates of
    ``axis``: affine for time and duration axes, the values themselves otherwise."""
    a = np.asarray(values, dtype=np.float64)
    if axis.kind in ("time", "duration"):
        num, den = axis.unit_s
        return (a - float(axis.origin)) * (num / den)
    return a


def _coord_to_agg(coords: NDArray[np.float64], axis: AxisSpec) -> NDArray[np.float64]:
    a = np.asarray(coords, dtype=np.float64)
    if axis.kind in ("time", "duration"):
        num, den = axis.unit_s
        return a * (den / num) + float(axis.origin)
    return a


def _coords_to_values(coords: NDArray[np.float64], axis: AxisSpec, dtype: np.dtype[Any]) -> Any:
    """Plot coordinates of ``axis`` back to stored values of aggregation dtype ``dtype``
    (rounded for integer kinds; NaN → NAT for int64), for CSV and readouts of interpolated
    X values."""
    agg = _coord_to_agg(coords, axis)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        good = np.isfinite(agg) & (agg >= float(info.min)) & (agg <= float(info.max))
        out = np.zeros(agg.shape, dtype=dtype)
        out[good] = np.rint(agg[good]).astype(dtype)
        if dtype == np.int64:
            out[~good] = dec.NAT
        return out
    return agg.astype(dtype) if dtype.kind == "f" else agg


def _time_axis_or_none(axis: AxisSpec | None) -> AxisSpec | None:
    """A CSV column's axis: time and duration values are written as texts (5.4), other
    values as numbers (``None``)."""
    return axis if axis is not None and axis.kind in ("time", "duration") else None


def _concat_points(parts: Sequence[LinePoints], dtype: np.dtype[Any]) -> LinePoints:
    """Segments joined into one ``LinePoints`` with a NaN point between two segments, so
    pyqtgraph never draws a solid line across rows that were not read (3.4)."""
    pieces = [p for p in parts if p.x.shape[0]]
    if not pieces:
        empty_f = np.empty(0, dtype=np.float64)
        return LinePoints(
            empty_f,
            empty_f.copy(),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=dtype),
            np.empty(0, dtype=np.bool_),
        )
    if len(pieces) == 1:
        return pieces[0]
    xs: list[NDArray[Any]] = []
    ys: list[NDArray[Any]] = []
    rows: list[NDArray[Any]] = []
    vals: list[NDArray[Any]] = []
    exact: list[NDArray[Any]] = []
    for k, p in enumerate(pieces):
        if k:
            xs.append(p.x[:1])
            ys.append(np.array([np.nan]))
            rows.append(p.rows[:1])
            vals.append(p.values[:1])
            exact.append(np.zeros(1, dtype=np.bool_))
        xs.append(p.x)
        ys.append(p.y)
        rows.append(p.rows)
        vals.append(p.values)
        exact.append(p.x_exact)
    return LinePoints(
        np.concatenate(xs).astype(np.float64),
        np.concatenate(ys).astype(np.float64),
        np.concatenate(rows).astype(np.int64),
        np.concatenate(vals),
        np.concatenate(exact).astype(np.bool_),
    )


def _reverse(p: LinePoints) -> LinePoints:
    return LinePoints(
        p.x[::-1].copy(), p.y[::-1].copy(), p.rows[::-1].copy(), p.values[::-1].copy(),
        p.x_exact[::-1].copy(),
    )  # fmt: skip


def _bins_for(width_px: int, bins: int) -> int:
    """``bins`` snapped to ``BIN_CHOICES`` and capped at the plot's width in pixels [PL23]."""
    snapped = snap_bins(bins)
    if width_px > 0:
        fitting = [b for b in BIN_CHOICES if b <= width_px]
        cap = fitting[-1] if fitting else BIN_CHOICES[0]
        snapped = min(snapped, cap)
    return snapped


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _joins_of(
    parts: list[LinePoints], recs: list[BucketRecords]
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Dotted joins across rows that were not sampled (3.4): pairs from the last finite point
    of a segment to the first finite point of the next one, where rows lie between them."""
    xs: list[float] = []
    ys: list[float] = []
    for (a, ra), (b, rb) in zip(
        zip(parts, recs, strict=True), zip(parts[1:], recs[1:], strict=True), strict=False
    ):
        if int(ra.stop[-1]) >= int(rb.start[0]):
            continue
        fa = np.flatnonzero(np.isfinite(a.y) & np.isfinite(a.x))
        fb = np.flatnonzero(np.isfinite(b.y) & np.isfinite(b.x))
        if fa.shape[0] == 0 or fb.shape[0] == 0:
            continue
        ia, ib = int(fa[-1]), int(fb[0])
        xs.extend([float(a.x[ia]), float(b.x[ib])])
        ys.extend([float(a.y[ia]), float(b.y[ib])])
    if not xs:
        return None
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


class _XLocator:
    """X coordinates of rows of a plot against an X column, from the X column's records in
    memory (its finest filled level, then the coarse spans beyond it): a record's first and
    last rows get their stored X exactly, rows between them an interpolated X (``x_exact``
    False, 3.6 #9) [DC20]. Also locates pixel boundaries as row edges by ``searchsorted`` on
    the records' ``vmax`` (``vmin`` for a decreasing X), non-finite values filled forward
    first [CS3]."""

    def __init__(self, col: _Column, decreasing: bool) -> None:
        recs: list[BucketRecords] = []
        cov = 0
        levels = col.levels()
        if levels:
            finest = min(levels, key=lambda lv: lv.level)
            if finest.count:
                recs.append(finest.records(finest.j0, finest.j0 + finest.count))
                cov = finest.rows[1]
        for span in col.spans:
            if span.r1 <= cov:
                continue
            rec = span.rec
            j0 = int(np.searchsorted(rec.start, cov, side="left")) if span.r0 < cov else 0
            if j0 < rec.n:
                recs.append(rec.take(j0, rec.n))
        self.n = col.n
        self.decreasing = decreasing
        axis = col.axis
        if recs and all(r.vmin.dtype == recs[0].vmin.dtype for r in recs):
            rec = BucketRecords.concat(recs)
        elif recs:
            rec = recs[0]
        else:
            rec = BucketRecords.empty(col.dtype if col.dtype is not None else np.dtype("f8"))
        self.start = rec.start
        self.stop = rec.stop
        self.first = pa.to_coords(rec.first, axis) if rec.n else np.empty(0)
        self.last = pa.to_coords(rec.last, axis) if rec.n else np.empty(0)
        key = rec.vmin if decreasing else rec.vmax
        kc = pa.to_coords(key, axis) if rec.n else np.empty(0)
        self.key = dec.fill_forward(kc)

    @property
    def empty(self) -> bool:
        return self.start.shape[0] == 0

    def rows_of(self, lo: float, hi: float) -> tuple[int, int]:
        """Rows covering X coordinates ``lo..hi`` (the whole column when unknown)."""
        if self.empty or not bool(np.isfinite(self.key).any()):
            return 0, self.n
        e = self.edges(np.array([lo, hi], dtype=np.float64))
        a, b = int(e[0]), int(e[-1])
        if b <= a:
            b = min(self.n, a + 1)
        return max(0, a - 1), min(self.n, b + 1)

    def edges(self, boundaries: NDArray[np.float64]) -> NDArray[np.int64]:
        """Row edges (non-decreasing, at record starts) of the X intervals between
        ``boundaries`` (increasing coordinates)."""
        m = self.start.shape[0]
        if m == 0 or boundaries.shape[0] == 0:
            return np.empty(0, dtype=np.int64)
        stops = np.append(self.start, self.stop[-1])
        if self.decreasing:
            sorted_key = self.key[::-1]
            pos = np.searchsorted(sorted_key, boundaries, side="left")
            idx = (m - pos)[::-1]
        else:
            idx = np.searchsorted(self.key, boundaries, side="left")
        rows = stops[np.clip(idx, 0, m)]
        out: NDArray[np.int64] = np.unique(rows.astype(np.int64))
        return out

    def x_of_rows(self, rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        m = self.start.shape[0]
        x = np.full(rows.shape, np.nan, dtype=np.float64)
        exact = np.zeros(rows.shape, dtype=np.bool_)
        if m == 0 or rows.shape[0] == 0:
            return x, exact
        j = np.searchsorted(self.start, rows, side="right") - 1
        inside = (j >= 0) & (rows < self.stop[np.clip(j, 0, m - 1)])
        jj = np.clip(j, 0, m - 1)
        s = self.start[jj]
        t = self.stop[jj] - 1
        f = self.first[jj]
        last = self.last[jj]
        at_first = inside & (rows == s)
        at_last = inside & (rows == t) & ~at_first
        mid = inside & ~at_first & ~at_last
        x[at_first] = f[at_first]
        x[at_last] = last[at_last]
        exact[at_first | at_last] = True
        if bool(mid.any()):
            width = (t - s).astype(np.float64)
            frac = np.where(width > 0, (rows - s).astype(np.float64) / np.maximum(width, 1.0), 0.0)
            with np.errstate(invalid="ignore", over="ignore"):
                x[mid] = (f + (last - f) * frac)[mid]
        return x, exact


# =============================================================================== controller
class PlotController(QObject):
    """One plot's state (contract 4.4.7). Signals: ``phaseChanged(PlotPhase)``,
    ``pointsChanged(tuple[int, ...])`` (series whose arrays or styles changed; the panel pushes
    :meth:`drawn`, :meth:`joins`, :meth:`scatter`, :meth:`histogram` or :meth:`density` into
    the view), ``rangesChanged(((x0, x1), (y0, y1), right | None))`` (ranges the controller
    set), ``statusChanged(str)``, ``noticeRaised(PlotNotice)``, ``chartChanged(ChartType)``,
    ``selectionChanged(PlotPoint | PlotBin | None)`` and ``fatalError(ErrorInfo)``. UI thread."""

    phaseChanged = Signal(object)  # noqa: N815
    pointsChanged = Signal(object)  # noqa: N815
    rangesChanged = Signal(object)  # noqa: N815
    statusChanged = Signal(str)  # noqa: N815
    noticeRaised = Signal(object)  # noqa: N815
    chartChanged = Signal(object)  # noqa: N815
    selectionChanged = Signal(object)  # noqa: N815
    fatalError = Signal(object)  # noqa: N815

    def __init__(
        self,
        plots: PlotPort,
        browse: BrowsePort,
        budget: MemoryBudget,
        settings: Settings,
        *,
        view: ViewKey = ("plot", 0),
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._plots = plots
        self._browse = browse
        self._budget = budget
        self._settings = settings
        self._view = view
        # what is plotted
        self._file_id = -1
        self._path = ""
        self._spec: PlotSpec | None = None
        self._gen = 0
        self._phase: PlotPhase = "idle"
        self._opened: PlotOpened | None = None
        self._opened_lease: BudgetLease | None = None
        self._columns: list[_Column] = []
        self._styles: list[SeriesStyle] = []
        self._restore: PlotViewState | None = None
        self._error: ErrorInfo | None = None
        self._empty_reason: str | None = None
        self._allow = 0
        # chart
        self._chart: ChartType = "line"
        self._x_sorted: Sortedness | None = None
        self._first_break: int | None = None
        self._notified: set[str] = set()
        self._notice_errors: dict[str, ErrorInfo] = {}
        # view geometry
        self._x_range: tuple[float, float] = (0.0, 1.0)
        self._y_range: tuple[float, float] = (0.0, 1.0)
        self._y_right: tuple[float, float] | None = None
        self._log_x = False
        self._log_y = False
        self._grid: PixelGrid | None = None
        self._plot_size = (0, 0)
        self._stride = 1
        self._slow_frames = 0
        self._bins = snap_bins(settings.hist_bins())
        # what is drawn
        self._drawn: dict[int, _Drawn] = {}
        self._scatter: dict[int, _Scatter] = {}
        self._points_requested: set[int] = set()
        self._view_lease: BudgetLease | None = None
        self._cache_lease: BudgetLease | None = None
        self._chart_lease: BudgetLease | None = None
        self._hist: HistSnapshot | None = None
        #: ``_hist`` is the histogram scan's result, not a partial: a scan whose range is known
        #: bins every partial on its final range (``HistSnapshot.exact``) but has not read every
        #: row yet, so its counts are not the value count the status line reports.
        self._hist_final = False
        self._hist_obj: FixedHistogram | IntHistogram | None = None
        self._hist_display: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None
        self._density: DensitySnapshot | None = None
        #: A density scan was requested and its result has not arrived: the progressive grids
        #: hold only the rows read so far (``DensitySnapshot.exact`` is true on each of them).
        self._density_running = False
        self._stats_requested = False
        # progress
        self._coarse_rows = 0
        self._coarse_done = False
        self._scan_rows: dict[str, tuple[int, int]] = {}
        self._scans_done: set[str] = set()
        self._stopped = False
        self._hist_pass = (1, 1)
        # selection
        self._selected: PlotPoint | PlotBin | None = None
        # the single flight (3.6 #6)
        self._seq = 0
        self._view_in_flight: _InFlight | None = None
        self._view_pending = False
        self._last_sent: _InFlight | None = None
        # the last change's (factor, anchor, the range it made) when it grew the view
        self._growth: tuple[float, float, tuple[float, float]] | None = None
        self._grew = False  # the last change was a zoom-out step
        self._change_ns = 0  # when the range last changed
        self._change_gap_ns = 0  # the time between its last two changes
        self._rtt_ns = 0  # the last view answer's round trip
        # timers (rule 25: parented)
        self._last_emit = 0.0
        self._dirty: set[int] = set()
        self._repaint_timer = QTimer(self)
        self._repaint_timer.setSingleShot(True)
        self._repaint_timer.timeout.connect(self._flush_repaint)
        self._conventions_timer = QTimer(self)
        self._conventions_timer.setSingleShot(True)
        self._conventions_timer.timeout.connect(self._conventions_waited)
        self._hold_draw = False
        self._density_timer = QTimer(self)
        self._density_timer.setSingleShot(True)
        self._density_timer.timeout.connect(self._rerequest_density)
        self._pending_select: int | None = None
        self._drawn_for: tuple[object, ...] | None = None
        self._needs_range = False
        self._auto_range = False  # ranges follow the data until the user moves the view
        self._connect(plots)

    def _connect(self, plots: PlotPort) -> None:
        for name, slot in (
            ("opened", self._on_opened),
            ("updated", self._on_updated),
            ("viewReady", self._on_view_ready),
            ("pointsReady", self._on_points_ready),
            ("valueReady", self._on_value_ready),
            ("failed", self._on_failed),
        ):
            signal = getattr(plots, name, None)
            if signal is not None:
                signal.connect(slot)

    # ================================================================== properties
    @property
    def phase(self) -> PlotPhase:
        return self._phase

    @property
    def spec(self) -> PlotSpec | None:
        return self._spec

    @property
    def opened(self) -> PlotOpened | None:
        return self._opened

    @property
    def view_key(self) -> ViewKey:
        return self._view

    @property
    def file_id(self) -> int:
        return self._file_id

    @property
    def path(self) -> str:
        """The plotted dataset (the one the grid link targets)."""
        return self._path

    @property
    def chart(self) -> ChartType:
        """The chart actually drawn (``chartChanged``)."""
        return self._chart

    @property
    def styles(self) -> tuple[SeriesStyle, ...]:
        return tuple(self._styles)

    @property
    def log_x(self) -> bool:
        return self._log_x

    @property
    def log_y(self) -> bool:
        return self._log_y

    @property
    def bins(self) -> int:
        return self._bins

    @property
    def error(self) -> ErrorInfo | None:
        """The error of the ``"error"`` phase."""
        return self._error

    @property
    def empty_reason(self) -> str | None:
        """The 4.6 text of the ``"empty"`` phase (null, zero-size, scalar, one value, kinds)."""
        return self._empty_reason

    @property
    def x_sorted(self) -> Sortedness | None:
        return self._x_sorted

    @property
    def ranges(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float] | None]:
        return self._x_range, self._y_range, self._y_right

    @property
    def grid(self) -> PixelGrid | None:
        """The pixel grid requests use (stride and log flag applied)."""
        return self._eff_grid()

    @property
    def stride(self) -> int:
        return self._stride

    @property
    def approximate(self) -> bool:
        """The plot shows a preview or a stopped overview ("Approximate" chip)."""
        if self._phase == "coarse":
            return True
        if self._phase == "scanning":
            return True
        if self._density_pending():
            return True
        return self._stopped or (self._opened is not None and self._opened.flow == "coarse_only")

    def notice_error(self, kind: str) -> ErrorInfo | None:
        """The error behind a notice's Details and Copy (``None`` when it has none)."""
        return self._notice_errors.get(kind)

    def axes(self) -> tuple[AxisSpec, AxisSpec, AxisSpec | None]:
        """The X, left and right axes of the chart drawn (4.2.2 ``shared_axis``)."""
        if not self._columns:
            return ROW_AXIS, AxisSpec("number", ""), None
        if self._chart == "histogram":
            col = self._series_col(self._current())
            value_axis = col.axis if col is not None else AxisSpec("number", "")
            return value_axis, AxisSpec("integer", "Count"), None
        x_axis = self._x_axis()
        if self._chart == "density":
            col = self._series_col(self._current())
            return x_axis, (col.axis if col is not None else AxisSpec("number", "")), None
        left = [self._columns[i].axis for i in self._visible() if not self._styles[i].right]
        right = [self._columns[i].axis for i in self._visible() if self._styles[i].right]
        return (
            x_axis,
            pa.shared_axis(left),
            pa.shared_axis(right) if right else None,
        )

    def columns(self) -> int:
        """Bucket columns of the pixel grid (``SeriesCurve.set_points``' antialias rule)."""
        grid = self._eff_grid()
        return grid.columns if grid is not None else 0

    # ================================================================== open / close
    def open(
        self, file_id: int, path: str, spec: PlotSpec, state: PlotViewState | None = None
    ) -> None:
        """Plot ``spec`` of the dataset ``path`` of ``file_id`` (3.3); ``state`` restores the
        session's styles, ranges, log axes, bins and selection."""
        self.close()
        self._file_id = operator.index(file_id)
        self._path = normalize_path(path)
        self._spec = spec
        self._restore = state
        self._bins = snap_bins(self._settings.hist_bins())
        if state is not None:
            self._log_x = state.log_x
            self._log_y = state.log_y
            self._bins = state.bins
        self._styles = self._default_styles(spec, state)
        self._send_open()

    def close(self) -> None:
        """Cancel every request and worker job of the view and release every lease."""
        had = self._phase != "idle" or self._spec is not None
        if had:
            self._plots.cancel(self._view)
        if self._allow:
            self._plots.end_raise(self._view)  # a raise belongs to the dataset it was granted for
            self._allow = 0
        self._reset_plot()
        self._spec = None
        self._styles = []
        self._restore = None
        self._file_id = -1
        self._path = ""
        self._log_x = False
        self._log_y = False
        self._set_phase("idle")

    def refresh(self) -> None:
        """Open the same plot again (a file refresh): ranges and styles are kept."""
        self._reopen(keep_view=True)

    def _reset_plot(self) -> None:
        for t in (self._repaint_timer, self._conventions_timer, self._density_timer):
            t.stop()
        for col in self._columns:
            col.release()
        self._columns = []
        for lease in (self._opened_lease, self._view_lease, self._cache_lease, self._chart_lease):
            if lease is not None:
                lease.release()
        self._opened_lease = self._view_lease = self._cache_lease = self._chart_lease = None
        self._opened = None
        self._drawn.clear()
        self._scatter.clear()
        self._points_requested.clear()
        self._hist = None
        self._hist_final = False
        self._hist_obj = None
        self._hist_display = None
        self._density = None
        self._density_running = False
        self._stats_requested = False
        self._selected = None
        self._view_in_flight = None
        self._view_pending = False
        self._last_sent = None
        self._growth = None
        self._grew = False
        self._dirty.clear()
        self._hold_draw = False
        self._coarse_rows = 0
        self._coarse_done = False
        self._scan_rows.clear()
        self._scans_done.clear()
        self._stopped = False
        self._x_sorted = None
        self._first_break = None
        self._error = None
        self._empty_reason = None
        self._auto_range = False
        self._needs_range = False
        self._drawn_for = None
        self._notified.clear()
        self._notice_errors.clear()
        self._slow_frames = 0

    def _default_styles(self, spec: PlotSpec, state: PlotViewState | None) -> list[SeriesStyle]:
        kind: Literal["line", "scatter"] = "scatter" if spec.chart == "scatter" else "line"
        if state is not None and len(state.styles) == len(spec.ys):
            return [dataclasses.replace(s, kind=kind) for s in state.styles]
        return [
            SeriesStyle(ref.label(), i % SERIES_SLOTS, True, False, kind)
            for i, ref in enumerate(spec.ys)
        ]

    def _send_open(self) -> None:
        spec = self._spec
        if spec is None:
            return
        self._gen = self._plots.bump(self._view)
        ncols = len(spec.ys) + (spec.x is not None)
        cap = dec.ui_level_cap(ncols, self._budget.limit(PLOT_BUFFERS))
        grid = self._eff_grid() or PixelGrid(0.0, 0.0)
        width, height = self._plot_size
        chart: ChartType = spec.chart
        request = PlotRequest(
            self._view,
            self._gen,
            self._file_id,
            spec.ys,
            spec.x,
            chart,
            max(0, width),
            max(0, height),
            grid,
            self._settings.density_threshold(),
            cap,
            self._allow,
        )
        self._set_phase("opening")
        self._plots.open(request)

    def _reopen(self, *, keep_view: bool) -> None:
        """Open the current spec again (retry, rebuild, refresh, raise, spec changes)."""
        spec = self._spec
        if spec is None:
            return
        ranges = (self._x_range, self._y_range) if keep_view and self._opened is not None else None
        selected = self._selected
        styles = list(self._styles)
        self._plots.cancel(self._view)
        self._reset_plot()
        self._styles = styles
        if ranges is not None:
            self._restore = PlotViewState(
                spec,
                tuple(styles),
                ranges[0],
                ranges[1],
                self._log_x,
                self._log_y,
                self._bins,
                selected.row if isinstance(selected, PlotPoint) else None,
            )
        self._send_open()

    # ================================================================== service slots
    @guarded
    def _on_opened(self, opened: PlotOpened) -> None:
        if opened.view != self._view or self._phase != "opening" or opened.gen < self._gen:
            return
        if opened.file_id != self._file_id:
            return
        self._gen = opened.gen  # a service that bumps inside open moves the generation on
        try:
            self._opened_lease = self._budget.reserve(
                DECODED_STRINGS, max(0, opened.nbytes), force=True
            )
        except BudgetExceededError:  # force never refuses; kept for type checkers
            self._opened_lease = None
        spec = self._spec
        if spec is None:
            return
        self._opened = opened
        infos = [*opened.ys, *([opened.x] if opened.x is not None else [])]
        refs = [*spec.ys, *([spec.x] if spec.x is not None else [])]
        self._columns = []
        for i, (ref, info) in enumerate(zip(refs, infos, strict=False)):
            col = _Column(ref=ref, info=info, axis=info.axis, n=info.n)
            if info.reason is None:
                try:
                    col.dtype = np.dtype(info.dtype)
                except TypeError:
                    col.dtype = None
            if i < len(opened.stats):
                col.stats = opened.stats[i]
            col.cache_path = info.cache_path
            self._columns.append(col)
        # labels and kinds from the specs
        kind: Literal["line", "scatter"] = "scatter" if spec.chart == "scatter" else "line"
        for i, col in enumerate(self._columns[: len(spec.ys)]):
            label = self._label(col)
            style = self._styles[i] if i < len(self._styles) else None
            if style is None:
                style = SeriesStyle(label, i % SERIES_SLOTS, True, False, kind)
                self._styles.append(style)
            else:
                self._styles[i] = dataclasses.replace(style, label=label)
        ys_ok = [c for c in self._columns[: len(spec.ys)] if c.ok]
        x_col = self._x_col()
        if not ys_ok or (x_col is not None and not x_col.ok):
            cols = self._columns[: len(spec.ys)] if not ys_ok else [x_col]
            reasons = [c.info.reason for c in cols if c is not None and c.info is not None]
            self._empty_reason = next((r for r in reasons if r), "Nothing to plot")
            self._set_phase("empty")
            self.statusChanged.emit(self._empty_reason)
            return
        self._x_sorted = opened.monotonic
        self._first_break = opened.first_break_row
        for w in opened.warnings:
            self._notice(NOTICE_VDS, w, (("show_sources", "Show Sources"),))
        self._allocate_levels(opened)
        flow = opened.flow
        phases: dict[str, PlotPhase] = {
            "cached": "ready",
            "constant": "ready",
            "io_scan": "scanning",
            "worker_scan": "coarse",
            "coarse_only": "coarse",
        }
        self._set_phase(phases[flow])
        if opened.pending:
            self._hold_draw = True
            self._conventions_timer.start(CONVENTIONS_WAIT_MS)
        self._choose_chart(initial=True)
        self._initial_ranges()
        if flow == "coarse_only":
            self._notice(NOTICE_WORKER_UNAVAILABLE, _WORKER_TEXT, _RESTART_ACTIONS)
        if self._allow > 0:
            self._notice(
                NOTICE_RAISE_HELD,
                f"Plotting with a temporary {fmt_bytes(self._allow)} memory raise.",
                ((ACTION_STOP_RAISE, "Stop Raise"),),
            )
        self._suggest_right_axis()
        self._start_chart_work()
        self._redraw()
        self._request_view()
        self._emit_status()

    def _label(self, col: _Column) -> str:
        """5.3: the column's label; a series of another dataset is named by its path relative
        to the plotted dataset's group. A ref carrying an adapter's column name (5b: a pandas
        table's column, read from its source dataset) is named by it."""
        info = col.info
        columns = (info.column,) if info is not None else None
        if col.ref.name is not None:
            return col.ref.label(columns)
        path = normalize_path(col.ref.path)
        if self._path and path != self._path:
            group = posixpath.dirname(self._path) or "/"
            rel = posixpath.relpath(path, group)
            base = col.ref.label(columns)
            leaf = posixpath.basename(path)
            return rel + base[len(leaf) :] if base.startswith(leaf) else rel
        return col.ref.label(columns)

    def _allocate_levels(self, opened: PlotOpened) -> None:
        for i, col in enumerate(self._columns):
            if not col.ok or col.info is None or col.dtype is None or col.n < 1:
                continue
            top = dec.top_level(col.n)
            first = max(1, min(col.info.ui_from, top))
            for lui in range(first, top + 1):
                nbytes = sum(dec.level_nbytes(col.n, col.dtype, lv) for lv in range(lui, top + 1))
                try:
                    lease = self._budget.reserve(PLOT_BUFFERS, nbytes)
                except BudgetExceededError:
                    continue
                col.lease = lease
                col.buffers = [LevelBuffer(lv, col.n, col.dtype) for lv in range(lui, top + 1)]
                break
            levels = opened.levels[i] if i < len(opened.levels) else ()
            held = {b.level: b for b in col.buffers}
            for level in levels:
                buf = held.get(level.level)
                if buf is None:
                    continue
                try:
                    if level.j0 == 0:
                        buf.fill_all(level)
                    else:
                        buf.append(level)
                except ValueError:
                    log.warning("plot: a level of %s did not fit its buffer", col.ref.path)

    @guarded
    def _on_updated(self, update: PlotUpdate) -> None:
        if update.view != self._view or update.gen != self._gen or self._opened is None:
            return
        if self._phase in ("idle", "opening", "empty", "error"):
            return
        if update.conventions is not None:
            self._apply_conventions(update.conventions)
        if isinstance(update.coarse, CoarsePart):
            self._apply_coarse(update.coarse)
        elif isinstance(update.coarse, CoarseDone):
            self._coarse_done = True
            self._coarse_rows = max(self._coarse_rows, update.coarse.rows_read)
        if update.partial is not None:
            self._apply_partial(update.partial)
        if update.result is not None:
            self._apply_result(update.result)
            # the scan's exact statistics: the right-axis banner (4.4.7, once per plot) can be
            # judged now; at open only cached or constant columns had them
            self._suggest_right_axis()
        final = False
        if update.phase == "complete":
            final = self._phase in ("coarse", "scanning")
            if final:
                self._set_phase("ready")
        elif update.phase == "approximate":
            final = self._approximate_end()
        elif (
            update.phase == "scanning"
            and self._phase == "coarse"
            and update.partial is not None
            and update.partial.deltas
        ):
            self._set_phase("scanning")
        if final:
            # The last progress repaint goes out at once; then the view at screen resolution.
            self._end_progress()
            if self._chart == "line":
                self._auto_range = False
        else:
            self._schedule_redraw()
        self._emit_status()

    def _approximate_end(self) -> bool:
        """The scans stopped (the task's Cancel, or flow E's preview ended); True when the
        plot became ready now."""
        opened = self._opened
        if opened is None:
            return False
        if opened.flow == "coarse_only":
            was = self._phase != "ready"
            self._set_phase("ready")
            return was
        if self._phase in ("coarse", "scanning"):
            self._stopped = True
            p = self._percent()
            self._notice(
                NOTICE_STOPPED,
                f"The plot overview stopped at {p}%; zooming in reads values directly.",
                ((ACTION_BUILD_AGAIN, "Build Overview Again"),),
            )
            self._set_phase("ready")
            return True
        if self._chart in ("histogram", "density") and self._stats_requested:
            self._stopped = True
        return False

    def _apply_conventions(self, specs: tuple[ColumnSpec, ...]) -> None:
        for col, spec in zip(self._columns, specs, strict=False):
            if col.info is None or col.info.reason is not None:
                continue
            try:
                origin = self._origin_of(col)
                col.axis = pa.axis_for(spec, col.ref.part, origin=origin, name=self._label(col))
            except (ValueError, TypeError):
                continue
        if self._hold_draw:
            self._hold_draw = False
            self._conventions_timer.stop()
        self._drawn.clear()
        self._redraw()
        self._request_view()

    @guarded
    def _conventions_waited(self) -> None:
        if self._hold_draw:
            self._hold_draw = False
            self._redraw()
            self._request_view()

    def _origin_of(self, col: _Column) -> int | float:
        """The column's first finite aggregation value held (a time axis' origin)."""
        sources: list[NDArray[Any]] = []
        for b in reversed(col.buffers):
            if b.filled:
                sources.append(b.view().first)
                break
        sources.extend(span.rec.first for span in col.spans[:1])
        for a in sources:
            if a.dtype.kind == "f":
                good = a[np.isfinite(a)]
            elif a.dtype == np.int64:
                good = a[a != dec.NAT]
            else:
                good = a
            if good.shape[0]:
                return cast("int | float", good[0].item())
        return col.axis.origin

    def _apply_coarse(self, part: CoarsePart) -> None:
        if not self._columns:
            return
        for span in part.spans:
            for k, rec in zip(span.refs, span.records, strict=False):
                if not 0 <= k < len(self._columns):
                    continue
                col = self._columns[k]
                if not col.ok or rec.n == 0:
                    continue
                if col.dtype is not None and rec.vmin.dtype != col.dtype:
                    continue
                if col.coverage() >= span.r1:
                    continue  # the levels already cover it
                if not self._grow_column(col, rec.nbytes):
                    return  # refused: the preview stops here (3.10)
                pos = bisect.bisect_left([s.r0 for s in col.spans], span.r0)
                col.spans.insert(pos, _Span(span.r0, span.r1, rec))
        self._coarse_rows += part.rows_read
        self._dirty.update(range(len(self._styles)))

    def _grow_column(self, col: _Column, nbytes: int) -> bool:
        if col.lease is None:
            try:
                col.lease = self._budget.reserve(PLOT_BUFFERS, nbytes)
            except BudgetExceededError:
                return False
            return True
        return col.lease.grow(nbytes)

    def _scan_columns(self, path: str) -> list[int]:
        """Indices of the columns a line scan of ``path`` holds, in its refs' order."""
        norm = normalize_path(path)
        return [
            i for i, c in enumerate(self._columns) if c.ok and normalize_path(c.ref.path) == norm
        ]

    def _apply_deltas(
        self, path: str, scan_id: int, deltas: tuple[tuple[PyramidLevel, ...], ...]
    ) -> None:
        cols = self._scan_columns(path)
        for i, levels in zip(cols, deltas, strict=False):
            col = self._columns[i]
            if col.scan_id != scan_id:
                # Another scan feeds the column (a resubmission, a retry, a rebuild): its
                # deltas start at record 0 again (3.7).
                if col.scan_id is not None or any(b.filled for b in col.buffers):
                    for b in col.buffers:
                        b.reset()
                col.scan_id = scan_id
            held = {b.level: b for b in col.buffers}
            for delta in levels:
                buf = held.get(delta.level)
                if buf is None or delta.count == 0:
                    continue
                if delta.j0 != buf.filled:
                    if delta.j0 == 0:
                        buf.reset()
                    else:
                        log.warning(
                            "plot: a level-%d delta from record %d skipped (%d held)",
                            delta.level,
                            delta.j0,
                            buf.filled,
                        )
                        continue
                buf.append(delta)
            # spans the levels now cover are dropped (their bytes return)
            cov = col.coverage()
            if col.spans and cov:
                keep = [s for s in col.spans if s.r1 > cov]
                freed = sum(s.rec.nbytes for s in col.spans) - sum(s.rec.nbytes for s in keep)
                col.spans = keep
                if freed and col.lease is not None:
                    col.lease.shrink(max(0, col.lease.nbytes - freed))
            self._dirty.add(i)

    def _apply_partial(self, partial: ScanPartial) -> None:
        if partial.hist is not None:
            self._set_hist(partial.hist)
            self._hist_pass = (partial.pass_no, partial.passes)
            self._scan_rows["hist"] = (partial.rows_done, partial.rows_total)
            return
        if partial.density is not None:
            self._set_density(partial.density)
            self._scan_rows["density"] = (partial.rows_done, partial.rows_total)
            return
        if not partial.deltas:  # a histogram's or density's progress: no level data
            self._scan_rows[partial.path] = (partial.rows_done, partial.rows_total)
            return
        self._apply_deltas(partial.path, partial.scan_id, partial.deltas)
        cols = self._scan_columns(partial.path)
        for i, stats in zip(cols, partial.stats, strict=False):
            self._columns[i].stats = stats
        self._scan_rows[partial.path] = (partial.rows_done, partial.rows_total)
        if partial.monotonic is not None:
            self._set_sorted(partial.monotonic, partial.first_break_row)

    def _apply_result(self, result: ScanResult) -> None:
        if result.hist is not None:
            self._set_hist(result.hist)
            self._hist_final = True
            self._hist_pass = (2, 2)
            self._scan_rows["hist"] = (result.rows_done, result.rows_done)
            return
        if result.density is not None:
            self._set_density(result.density)
            self._scan_rows["density"] = (result.rows_done, result.rows_done)
            self._density_running = False
            return
        if not result.deltas:  # a histogram or density scan that ended without a snapshot
            return
        self._apply_deltas(result.path, result.scan_id, result.deltas)
        cols = self._scan_columns(result.path)
        for i, stats in zip(cols, result.stats, strict=False):
            self._columns[i].stats = stats
        if cols and result.cache_path is not None:
            self._columns[cols[0]].cache_path = result.cache_path
        self._scans_done.add(normalize_path(result.path))
        total = self._columns[cols[0]].n if cols else result.rows_done
        self._scan_rows[result.path] = (total, total)
        if result.monotonic is not None:
            self._set_sorted(result.monotonic, result.first_break_row)

    def _set_sorted(self, sortedness: Sortedness, first_break: int | None) -> None:
        if self._spec is None or self._spec.x is None:
            return
        changed = sortedness != self._x_sorted
        self._x_sorted = sortedness
        self._first_break = first_break
        if changed and sortedness == "no":
            self._drawn.clear()
            self._choose_chart(initial=False)
            self._start_chart_work()

    @guarded
    def _on_failed(self, failed: PlotFailed) -> None:
        if failed.view != self._view:
            return
        if failed.op == "open":
            if self._phase != "opening" or failed.gen < self._gen:
                return
            self._fail(failed.error)
            return
        if failed.gen != self._gen or self._opened is None or failed.op in ("export", "value"):
            return  # exports are the panel's; a value keeps the drawn values of the point
        err = failed.error
        if failed.op == "range":
            # The worker's exact refinement: the view keeps what it has; a crash is reported
            # by the scans, a cancel or an unavailable worker is no read failure.
            if not err.kind.startswith("Worker") and err.kind != "Cancelled":
                self._notice(NOTICE_READ_FAILURE, _READ_FAILURE_TEXT, _ERROR_ACTIONS, err)
            return
        if failed.op == "view":
            self._view_in_flight = None
            if err.kind != "Cancelled":
                self._notice(NOTICE_READ_FAILURE, _READ_FAILURE_TEXT, _ERROR_ACTIONS, err)
            if self._view_pending:
                self._view_pending = False
                self._request_view()
            elif self._chart == "line":
                self._settled_serve()
            return
        if failed.op in ("hist", "density"):
            if failed.op == "density":
                self._density_running = False
            if err.kind == "WorkerUnavailable":
                self._notice(
                    NOTICE_WORKER_UNAVAILABLE,
                    "Histograms and density plots are computed in the background.",
                    _RESTART_ACTIONS,
                    err,
                )
            elif err.kind == "WorkerCrashed":
                self._crash_notice(err)
            elif err.kind != "Cancelled":
                # The chart cannot be computed (a density without an X column, a read error):
                # its own message, with Details and Copy.
                text = err.user_message if not err.hint else f"{err.user_message} {err.hint}"
                self._notice(NOTICE_CHART_FAILED, text, _ERROR_ACTIONS, err)
            self._end_progress()
            self._emit_status()
            return
        if failed.op in ("scan", "coarse"):
            if err.kind in ("WorkerCrashed", "WorkerRestarted"):
                self._crash_notice(err)
                self._stopped = True
            elif err.kind == "WorkerUnavailable":
                self._notice(NOTICE_WORKER_UNAVAILABLE, _WORKER_TEXT, _RESTART_ACTIONS, err)
                self._stopped = True
            elif err.kind in _RAISE_KINDS or (
                err.kind in _DATASET_ERROR_KINDS and not self._has_data()
            ):
                # 4.6 "Error": the presenter offers the temporary raise (or names the cause)
                self._fail(err)
                return
            elif err.kind != "Cancelled":
                self._notice(NOTICE_READ_FAILURE, _READ_FAILURE_TEXT, _ERROR_ACTIONS, err)
                self._stopped = failed.op == "scan" or self._stopped
            if failed.op == "scan" or err.kind != "Cancelled":
                self._end_progress()
            self._emit_status()
            return
        if failed.op == "points":
            if err.kind == "BudgetExceededError":
                self._to_density(auto=True)
                return
            self._notice(NOTICE_READ_FAILURE, _READ_FAILURE_TEXT, _ERROR_ACTIONS, err)
            return
        # "value": the selected point keeps its drawn values; others concern the panel

    def _end_progress(self) -> None:
        """A scan ended early: what it delivered is drawn at once and the plot is ready."""
        if self._phase in ("coarse", "scanning"):
            self._set_phase("ready")
        self._repaint_timer.stop()
        self._dirty.update(range(len(self._styles)))
        self._flush_repaint()
        self._request_view()

    def _crash_notice(self, err: ErrorInfo) -> None:
        # a table target is named by its group (5b rule 64: no NUL in a text)
        name = display_text(posixpath.basename(display_path(self._path)) or "/")
        self._notice(
            NOTICE_WORKER_CRASHED,
            f"The background worker stopped while scanning '{name}'. The plot stays approximate.",
            _ERROR_ACTIONS,
            err,
        )

    def _fail(self, err: ErrorInfo) -> None:
        self._error = err
        self._set_phase("error")
        self.fatalError.emit(err)

    def _has_data(self) -> bool:
        """Something was read: levels, coarse spans or drawn points (an entry drawn from
        nothing yet holds no point)."""
        if any(c.coverage() or c.spans for c in self._columns):
            return True
        return any(d.points.x.shape[0] > 0 for d in self._drawn.values())

    @guarded
    def _on_view_ready(self, result: ViewResult) -> None:
        if result.view != self._view or result.gen != self._gen:
            return
        flight = self._view_in_flight
        last = self._last_sent
        if flight is not None and result.seq == flight.request.seq:
            self._view_in_flight = None
            self._rtt_ns = time.perf_counter_ns() - flight.sent_ns
        elif last is None or result.seq != last.request.seq:
            return  # an answer for an older request
        target = flight if flight is not None and flight.request.seq == result.seq else last
        if target is None:
            return
        for path in result.dropped_paths:
            for col in self._columns:
                if col.cache_path == path:
                    col.cache_path = None
        grid = result.grid == self._eff_grid()
        x0, x1 = self._x_range
        matches = (result.x0, result.x1) == (x0, x1) and grid
        # a late answer (the range moved on while it was read) that still covers the view
        late = not matches and grid and result.served and result.x0 <= x0 and result.x1 >= x1
        if (matches or late) and self._chart == "line":
            self._apply_view(result, target.series, late=late)
        if self._view_pending:
            self._view_pending = False
            self._request_view(ahead=True)
        elif target.ahead and not matches:
            self._request_view()  # the view stopped growing: ask for its own range
        elif matches and self._chart == "line" and not (result.served and result.exact):
            self._settled_serve()
        self._emit_status()

    @guarded
    def _on_points_ready(self, result: PointsResult) -> None:
        if result.view != self._view or result.gen != self._gen or self._spec is None:
            return
        try:
            series = self._spec.ys.index(result.y_ref)
        except ValueError:
            return
        x = result.x
        y = result.y + self._offset(series)
        if self._log_x:
            x = _log10(x)
        if self._log_y:
            y = _log10(y)
        self._scatter[series] = _Scatter(result, x, y)
        if not self._account_view():
            self._scatter.pop(series, None)
            self._to_density(auto=True)
            return
        self._emit_points((series,))
        self._emit_status()

    @guarded
    def _on_value_ready(self, result: ValueResult) -> None:
        if result.view != self._view or result.gen != self._gen or self._spec is None:
            return
        sel = self._selected
        if not isinstance(sel, PlotPoint) or sel.row != result.row:
            return
        if sel.series >= len(self._spec.ys) or self._spec.ys[sel.series] != result.y:
            return
        xv = result.x_value if result.x_value is not None else sel.row
        self._selected = dataclasses.replace(sel, xv=xv, yv=result.y_value)
        self.selectionChanged.emit(self._selected)

    # ================================================================== what to plot
    def set_spec(self, spec: PlotSpec) -> None:
        """Plot another series set, X, chart or part: bumps and opens again."""
        if self._spec is None:
            self._spec = spec
            self._styles = self._default_styles(spec, None)
            if self._file_id >= 0:
                self._send_open()
            return
        old = self._spec
        if spec.part != old.part:
            spec = self._with_part(spec, spec.part)
        styles: list[SeriesStyle] = []
        used: set[int] = set()
        kind: Literal["line", "scatter"] = "scatter" if spec.chart == "scatter" else "line"
        for ref in spec.ys:
            if ref in old.ys and old.ys.index(ref) < len(self._styles):
                st = self._styles[old.ys.index(ref)]
                styles.append(dataclasses.replace(st, kind=kind))
                used.add(st.slot)
            else:
                styles.append(SeriesStyle(ref.label(), 0, True, False, kind))
        free = [s for s in range(SERIES_SLOTS) if s not in used]
        for i, ref in enumerate(spec.ys):
            if ref not in old.ys:
                slot = free.pop(0) if free else i % SERIES_SLOTS
                styles[i] = dataclasses.replace(styles[i], slot=slot)
        xy = ("line", "scatter")
        same_coords = spec.chart == old.chart or (spec.chart in xy and old.chart in xy)
        same_view = spec.x == old.x and set(spec.ys) == set(old.ys) and same_coords
        self._spec = spec
        self._styles = styles
        self._reopen(keep_view=same_view)

    def set_chart(self, chart: ChartType) -> None:
        """The chart the user chose (``chart_auto`` off): bumps and opens again."""
        if self._spec is None or (chart == self._spec.chart and not self._spec.chart_auto):
            return
        if chart == "histogram" and self._log_x:
            self._log_x = False
        self.set_spec(dataclasses.replace(self._spec, chart=chart, chart_auto=False))

    def set_part(self, part: Selector) -> None:
        """The complex part of every complex series: bumps and opens again."""
        spec = self._spec
        if spec is None:
            return
        old = list(self._styles)
        self._spec = self._with_part(spec, Selector(part))
        self._styles = old
        self._reopen(keep_view=False)

    def _with_part(self, spec: PlotSpec, part: Selector) -> PlotSpec:
        """``spec`` with ``part`` on every complex series (known from the opened columns)."""
        complex_paths = {
            (normalize_path(c.ref.path), c.ref.member, c.ref.axis, c.ref.index)
            for c in self._columns
            if c.info is not None and c.info.column.kind == "complex"
        }

        def key(ref: ColumnRef) -> tuple[object, ...]:
            return (normalize_path(ref.path), ref.member, ref.axis, ref.index)

        ys = tuple(
            dataclasses.replace(ref, part=part) if key(ref) in complex_paths else ref
            for ref in spec.ys
        )
        return dataclasses.replace(spec, ys=ys, part=part)

    def set_bins(self, bins: int) -> None:
        """The histogram's display bins (display only: no request)."""
        bins = snap_bins(bins)
        if bins == self._bins:
            return
        self._bins = bins
        try:
            self._settings.set_hist_bins(bins)
        except (ValueError, TypeError):
            log.warning("plot: %d bins not saved", bins)
        self._hist_display = None
        if self._chart == "histogram":
            self._rebin()
            self._emit_points((self._current(),))
            self._emit_status()

    def set_log(self, *, x: bool | None = None, y: bool | None = None) -> None:
        """Log axes (the controller maps data, 3.6). A density plot asks again (its bins
        change); a histogram's Log Y is its count axis (``plot/hist_log_y``); a histogram has
        no Log X."""
        if self._chart == "histogram":
            if y is not None and bool(y) != self._settings.hist_log_y():
                self._settings.set_hist_log_y(bool(y))
                self._chart_ranges()
                self._emit_ranges()
                self._emit_points((self._current(),))
            return
        new_x = self._log_x if x is None else bool(x)
        new_y = self._log_y if y is None else bool(y)
        if (new_x, new_y) == (self._log_x, self._log_y):
            return
        self._log_x, self._log_y = new_x, new_y
        self._drawn.clear()
        self._view_in_flight = None
        self._view_pending = False
        self._growth = None
        self._grew = False
        if self._chart == "scatter":
            # Points requests drop non-positive pairs on a log axis: ask again.
            self._scatter.clear()
            self._points_requested.clear()
            self._start_chart_work()
        if self._phase in _PHASES_ACTIVE:
            if self._chart == "density":
                # log10 bins: a new grid over the whole range; its ranges follow it
                self._density = None
                self._needs_range = True
                self._request_density(visible=False)
            else:
                self.reset_ranges()
        self._emit_status()

    def set_current_series(self, series: int) -> None:
        """The series a histogram or density plot shows."""
        spec = self._spec
        if spec is None or not 0 <= series < len(spec.ys) or series == spec.current:
            return
        self._spec = dataclasses.replace(spec, current=series)
        if self._chart in ("histogram", "density") and self._phase in _PHASES_ACTIVE:
            self._hist = None
            self._hist_obj = None
            self._hist_display = None
            self._density = None
            self._needs_range = True
            self._start_chart_work()

    def set_visible(self, series: int, on: bool) -> None:
        if not 0 <= series < len(self._styles):
            return
        self._styles[series] = dataclasses.replace(self._styles[series], visible=bool(on))
        auto_density = self._chart == "density" and self._spec_chart() == "scatter"
        if self._chart == "scatter" or auto_density:
            self._choose_chart(initial=False)
            self._start_chart_work()
        if on and self._chart == "line":
            self._redraw()
            self._request_view()
        self._emit_points((series,))
        self._emit_status()

    def set_slot(self, series: int, slot: int) -> None:
        if not 0 <= series < len(self._styles) or not 0 <= slot < SERIES_SLOTS:
            return
        self._styles[series] = dataclasses.replace(self._styles[series], slot=slot)
        self._emit_points((series,))

    def set_right(self, series: int, on: bool) -> None:
        """Move a series to the right Y axis (only by user action, 7 #9)."""
        if not 0 <= series < len(self._styles):
            return
        self._styles[series] = dataclasses.replace(self._styles[series], right=bool(on))
        self._drawn.clear()
        self._y_right = None
        if any(s.right for s in self._styles):
            self._y_right = self._y_full(right=True)
        self._y_range = self._y_full(right=False)
        self._emit_ranges()
        self._redraw()
        self._request_view()

    def remove_series(self, series: int) -> None:
        """Remove a series (never the last one): bumps and opens again."""
        spec = self._spec
        if spec is None or len(spec.ys) <= 1 or not 0 <= series < len(spec.ys):
            return
        ys = spec.ys[:series] + spec.ys[series + 1 :]
        current = spec.current - 1 if spec.current > series else spec.current
        styles = self._styles[:series] + self._styles[series + 1 :]
        self._spec = dataclasses.replace(spec, ys=ys, current=min(max(current, 0), len(ys) - 1))
        self._styles = styles
        self._reopen(keep_view=True)

    def set_plot_size(self, width_px: int, height_px: int) -> None:
        size = (max(0, operator.index(width_px)), max(0, operator.index(height_px)))
        if size != self._plot_size:
            self._plot_size = size
            self._stride = 1
            self._slow_frames = 0
            if self._chart == "histogram":
                self._hist_display = None
                self._rebin()
            elif self._chart == "density" and self._phase in _PHASES_ACTIVE and size[0] > 0:
                # the density grid follows the plot's size (5.2); a plot opened before its view
                # was laid out could not ask for one yet
                if not self._stats_requested:
                    self._needs_range = True
                    self._request_density(visible=False)
                else:
                    self._density_timer.start(DENSITY_REREQUEST_MS)

    def set_grid(self, grid: PixelGrid) -> None:
        """The view's pixel grid after a resize or DPR change (``PlotView.pixel_grid``)."""
        old = self._grid
        self._grid = PixelGrid(grid.left_dev, grid.width_dev)
        if old is None or (old.left_dev, old.width_dev) != (grid.left_dev, grid.width_dev):
            if old is not None and old.width_dev != grid.width_dev:
                self._stride = 1
                self._slow_frames = 0
            if self._phase in _PHASES_ACTIVE and self._chart == "line":
                self._redraw()
                self._request_view()

    def note_frame(self, ms: float) -> None:
        """A line frame's paint time (the panel's paint trace): two consecutive frames above
        :data:`LINE_FRAME_SLOW_MS` switch to one bucket per logical pixel (3.6 #11)."""
        if self._chart != "line":
            return
        if ms <= LINE_FRAME_SLOW_MS:
            self._slow_frames = 0
            return
        self._slow_frames += 1
        if self._slow_frames >= 2 and self._stride == 1:
            dpr = self._dpr()
            stride = max(1, round(dpr))
            if stride > 1:
                self._stride = stride
                self._redraw()
                self._request_view()

    def _dpr(self) -> float:
        grid = self._grid
        width = self._plot_size[0]
        if grid is None or width <= 0 or grid.width_dev <= 0:
            return 1.0
        return grid.width_dev / width

    # ================================================================== charts
    def _spec_chart(self) -> ChartType:
        return self._spec.chart if self._spec is not None else "line"

    def _current(self) -> int:
        spec = self._spec
        return spec.current if spec is not None else 0

    def _visible(self) -> list[int]:
        return [
            i
            for i, s in enumerate(self._styles)
            if s.visible and i < len(self._columns) and self._columns[i].ok
        ]

    def _series_col(self, series: int) -> _Column | None:
        if 0 <= series < len(self._columns) and (self._spec is None or series < len(self._spec.ys)):
            return self._columns[series]
        return None

    def _x_col(self) -> _Column | None:
        spec = self._spec
        if spec is None or spec.x is None or len(self._columns) <= len(spec.ys):
            return None
        return self._columns[len(spec.ys)]

    def _x_axis(self) -> AxisSpec:
        xc = self._x_col()
        return xc.axis if xc is not None and xc.ok else ROW_AXIS

    def _n(self) -> int:
        return self._opened.n if self._opened is not None else 0

    def drawn_points(self) -> int:
        """Rows × visible series (the scatter limit counts drawn points, 7 #22)."""
        return self._n() * len(self._visible())

    def line_allowed(self) -> bool:
        """Lines need X sorted in one direction (5.2)."""
        return self._x_sorted != "no" or self._spec is None or self._spec.x is None

    def scatter_allowed(self) -> bool:
        return self.drawn_points() <= self._settings.density_threshold()

    def chart_options(self) -> dict[str, str | None]:
        """The tooltips of the disabled chart controls (4.6), ``None`` where enabled:
        ``line``, ``scatter``, ``log_x``."""
        x_name = self._x_label()
        threshold = self._settings.density_threshold()
        return {
            "line": None
            if self.line_allowed()
            else f"Lines need X sorted in one direction; '{x_name}' is not.",
            "scatter": None
            if self.scatter_allowed()
            else f"{self.drawn_points():,} points are more than the scatter limit of "
            f"{threshold:,}; the density plot shows them.",
            "log_x": "Histogram bins are evenly spaced, so this axis stays linear."
            if self._chart == "histogram"
            else None,
        }

    def _x_label(self) -> str:
        xc = self._x_col()
        if xc is None:
            return "Row"
        return self._label(xc)

    def _choose_chart(self, *, initial: bool) -> None:
        spec = self._spec
        if spec is None:
            return
        chart: ChartType = spec.chart
        before = self._chart
        threshold = self._settings.density_threshold()
        if chart == "line" and not self.line_allowed():
            chart = "scatter"
            scatter_ok = self.drawn_points() <= threshold
            x_name = self._x_label()
            row = self._first_break if self._first_break is not None else 0
            if scatter_ok:
                text = (
                    f"'{x_name}' is not sorted (its value at row {row:,} breaks the order), so "
                    "this plot shows points instead of lines."
                )
            else:
                text = (
                    f"'{x_name}' is not sorted (its value at row {row:,} breaks the order), so "
                    "this plot shows how many points fall in each area instead of lines."
                )
            self._notice(NOTICE_X_NOT_SORTED, text, ())
        if chart == "scatter" and self.drawn_points() > threshold:
            chart = "density"
            if before != "density" and spec.chart == "scatter":  # an X not sorted says so itself
                self._notice(
                    NOTICE_DENSITY_AUTO,
                    f"{self.drawn_points():,} points are too many to draw one by one, so the "
                    "plot shows how many fall in each area (log colour scale). The limit is "
                    f"{threshold:,} points.",
                    (),
                )
        if chart == "histogram" and len(spec.ys) >= 2:
            self._notice(NOTICE_HIST_ONE_SERIES, _HIST_ONE_TEXT, ())
        if chart == "density" and len(spec.ys) >= 2:
            self._notice(NOTICE_DENSITY_ONE_SERIES, _DENSITY_ONE_TEXT, ())
        if chart == "histogram":
            self._log_x = False
        kind: Literal["line", "scatter"] = "scatter" if chart == "scatter" else "line"
        self._styles = [dataclasses.replace(s, kind=kind) for s in self._styles]
        self._chart = chart
        if chart != before and chart in ("histogram", "density"):
            self._needs_range = True  # its ranges follow the first snapshot
        if chart != before or initial:
            self.chartChanged.emit(chart)

    def _to_density(self, *, auto: bool) -> None:
        if self._chart == "density":
            return
        self._scatter.clear()
        self._chart = "density"
        self._needs_range = True
        if auto:
            threshold = self._settings.density_threshold()
            self._notice(
                NOTICE_DENSITY_AUTO,
                f"{self.drawn_points():,} points are too many to draw one by one, so the plot "
                "shows how many fall in each area (log colour scale). The limit is "
                f"{threshold:,} points.",
                (),
            )
        self.chartChanged.emit("density")
        self._start_chart_work()

    def _start_chart_work(self) -> None:
        """Ask for what the chart needs beyond the levels: points, a histogram or a density."""
        spec = self._spec
        opened = self._opened
        if spec is None or opened is None or self._phase in ("idle", "opening", "empty", "error"):
            return
        if self._chart == "scatter":
            for i in self._visible():
                if i in self._scatter or i in self._points_requested:
                    continue
                self._points_requested.add(i)
                self._plots.request_points(
                    PointsRequest(
                        self._view, self._gen, self._file_id, spec.ys[i], spec.x, self._n(),
                        self._log_x, self._log_y, self._allow,
                    )
                )  # fmt: skip
        elif self._chart == "histogram":
            self._request_hist()
        elif self._chart == "density":
            self._request_density(visible=False)

    def _request_hist(self) -> None:
        spec = self._spec
        col = self._series_col(self._current())
        if spec is None or col is None or not col.ok or col.dtype is None:
            return
        integer = col.dtype.kind in "iub"
        lo = hi = None
        stats = col.stats
        if stats is not None and stats.min is not None and stats.max is not None:
            lo, hi = stats.min, stats.max
        nbytes = _HIST_BASE_BYTES + _HIST_BIN_BYTES * self._bins
        if not self._chart_reserve(nbytes):
            return
        self._stats_requested = True
        self._hist_final = False
        self._scan_rows.pop("hist", None)
        self._plots.request_hist(self._view, col.ref, HistSpec(lo, hi, integer))

    def _density_grid(self) -> tuple[int, int]:
        width, height = self._plot_size
        nx = _clamp(width // 2, _DENSITY_MIN_BINS, _DENSITY_MAX_BINS)
        ny = _clamp(height // 2, _DENSITY_MIN_BINS, _DENSITY_MAX_BINS)
        while nx * ny * _DENSITY_BIN_BYTES > 0:
            if self._chart_reserve(nx * ny * _DENSITY_BIN_BYTES):
                return nx, ny
            if nx <= _DENSITY_MIN_BINS and ny <= _DENSITY_MIN_BINS:
                return 0, 0
            nx = max(_DENSITY_MIN_BINS, nx // 2)
            ny = max(_DENSITY_MIN_BINS, ny // 2)
        return 0, 0

    def _request_density(self, *, visible: bool) -> None:
        spec = self._spec
        col = self._series_col(self._current())
        if spec is None or col is None or not col.ok:
            return
        nx, ny = self._density_grid()
        if nx == 0:
            return
        x_range = y_range = None
        if visible:
            # plot coordinates -> the scan's aggregation units (wave 2-0 D-3)
            x_axis, y_axis = self._density_axes()
            x_range = self._coords_range_to_agg(self._x_range, x_axis, self._log_x)
            y_range = self._coords_range_to_agg(self._y_range, y_axis, self._log_y)
        self._stats_requested = True
        dspec = DensitySpec(x_range, y_range, nx, ny, self._log_x, self._log_y)
        self._density_running = True
        # The row index as X is x=None (PlotPort.request_density).
        self._plots.request_density(self._view, spec.x, col.ref, dspec)

    def _density_axes(self) -> tuple[AxisSpec, AxisSpec]:
        """The X and Y axes of the density plot (the row index, or the X column; the current
        series)."""
        col = self._series_col(self._current())
        return self._x_axis(), (col.axis if col is not None else _NUMBER_AXIS)

    @staticmethod
    def _coords_range_to_agg(
        r: tuple[float, float], axis: AxisSpec, log: bool
    ) -> tuple[float, float]:
        """A range of plot coordinates in the scan's aggregation units: time and duration
        axes are affine (seconds since the origin vs counts of the unit); log10 coordinates
        and every other kind are the same numbers (wave 2-0 D-3)."""
        if log or axis.kind not in ("time", "duration"):
            return r
        a = _coord_to_agg(np.array(r, dtype=np.float64), axis)
        lo, hi = float(a[0]), float(a[1])
        return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) and lo < hi else r

    @staticmethod
    def _agg_range_to_coords(
        r: tuple[float, float], axis: AxisSpec, log: bool
    ) -> tuple[float, float]:
        """The inverse of :meth:`_coords_range_to_agg`."""
        if log or axis.kind not in ("time", "duration"):
            return r
        a = _agg_to_coord(np.array(r, dtype=np.float64), axis)
        lo, hi = float(a[0]), float(a[1])
        return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) else r

    @guarded
    def _rerequest_density(self) -> None:
        if self._chart == "density" and self._phase in _PHASES_ACTIVE:
            # Until the first grid sets the view's ranges (``_needs_range``) they are a guess
            # from the rows read so far, and a grid on them would drop the rows outside: a
            # resize then asks for the whole data again.
            self._request_density(visible=not self._needs_range)

    def _chart_reserve(self, nbytes: int) -> bool:
        if self._chart_lease is None:
            try:
                self._chart_lease = self._budget.reserve(PLOT_BUFFERS, nbytes)
            except BudgetExceededError:
                return False
            return True
        try:
            self._chart_lease.resize(nbytes, force=False)
        except BudgetExceededError:
            return False
        return True

    def _set_hist(self, snap: HistSnapshot) -> None:
        self._hist = snap
        self._hist_obj = None
        self._hist_display = None
        self._rebin()
        self._dirty.add(self._current())

    def _rebin(self) -> None:
        snap = self._hist
        if snap is None:
            self._hist_display = None
            return
        bins = _bins_for(self._plot_size[0], self._bins)
        try:
            if self._hist_obj is None:
                obj: FixedHistogram | IntHistogram
                if snap.integer:
                    ih = IntHistogram(int(snap.lo), int(snap.hi))
                    if ih.width != snap.width or ih.counts.shape != snap.counts.shape:
                        raise ValueError("the snapshot's integer bins differ")
                    obj = ih
                else:
                    obj = FixedHistogram(float(snap.lo), float(snap.hi))
                    if obj.counts.shape != snap.counts.shape:
                        raise ValueError("the snapshot's fine bins differ")
                obj.counts = snap.counts
                self._hist_obj = obj
            edges, counts = self._hist_obj.display(bins)
        except (ValueError, OverflowError):
            log.warning("plot: a histogram snapshot could not be re-binned")
            self._hist_display = None
            return
        self._chart_reserve(_HIST_BASE_BYTES + _HIST_BIN_BYTES * int(counts.shape[0]))
        self._hist_display = (edges, counts)

    def _set_density(self, snap: DensitySnapshot) -> None:
        self._density = snap
        self._dirty.add(self._current())

    # ================================================================== ranges (3.6)
    def _x_full(self, *, use_rows: bool = True) -> tuple[float, float]:
        """The full X range: every row (Log X: from row 1), the X column's finite (positive)
        min..max padded 2 %, or ``PlotSpec.rows`` once opened."""
        n = self._n()
        spec = self._spec
        xc = self._x_col()
        if xc is not None and xc.ok:
            if self._log_x:
                pos = self._col_positive(xc)
                if pos is None:
                    return (0.0, 1.0)
                return _padded(math.log10(pos[0]), math.log10(pos[1]))
            mm = self._col_minmax(xc)
            return _padded(*mm) if mm is not None else (0.0, 1.0)
        last = max(n - 1, 1)
        if use_rows and spec is not None and spec.rows is not None and not self._log_x:
            r0, r1 = spec.rows
            r1 = min(max(r1 - 1, r0 + 1), max(n - 1, r0 + 1))
            return (float(r0), float(r1))
        if self._log_x:
            return (0.0, math.log10(last) if last > 1 else 1.0)
        return (0.0, float(last))

    def _col_minmax(self, col: _Column) -> tuple[float, float] | None:
        """The column's finite min..max in its axis' coordinates (stats, else records)."""
        stats = col.stats
        values: list[NDArray[Any]] = []
        if stats is not None and stats.min is not None and stats.max is not None:
            dt = dec.agg_dtype(col.dtype) if col.dtype is not None else None
            if dt is not None and dt.kind in "iu":
                values.append(np.array([int(stats.min), int(stats.max)], dtype=dt))
            else:
                values.append(np.array([float(stats.min), float(stats.max)]))
        else:
            for b in reversed(col.buffers):
                if b.filled:
                    v = b.view()
                    values.extend([v.vmin, v.vmax])
                    break
            values.extend(a for span in col.spans for a in (span.rec.vmin, span.rec.vmax))
        lo = math.inf
        hi = -math.inf
        for a in values:
            try:
                c = pa.to_coords(np.asarray(a), col.axis)
            except (ValueError, TypeError, OverflowError):
                c = np.asarray(a, dtype=np.float64)
            mm = _finite_minmax(c)
            if mm is not None:
                lo, hi = min(lo, mm[0]), max(hi, mm[1])
        if lo > hi:
            return None
        return lo, hi

    def _col_positive(self, col: _Column) -> tuple[float, float] | None:
        """The smallest and largest positive coordinate of the column held in memory."""
        mm = self._col_minmax(col)
        if mm is None or mm[1] <= 0:
            return None
        if mm[0] > 0:
            return mm
        smallest = math.inf
        arrays: list[NDArray[Any]] = []
        for b in col.buffers:
            if b.filled:
                v = b.view()
                arrays.extend([v.vmin, v.vmax, v.first, v.last])
                break
        arrays.extend(a for span in col.spans for a in (span.rec.vmin, span.rec.vmax))
        for a in arrays:
            c = pa.to_coords(np.asarray(a), col.axis)
            pos = c[np.isfinite(c) & (c > 0)]
            if pos.shape[0]:
                smallest = min(smallest, float(pos.min()))
        if not math.isfinite(smallest):
            return None
        return smallest, mm[1]

    def _y_full(self, *, right: bool) -> tuple[float, float]:
        """Y of the visible series of one side: the finite min..max padded 2 %; under Log Y
        the smallest positive and the largest y drawn at full range, padded 2 % in log space,
        or 1..10 when none is positive (3.6)."""
        series = [i for i in self._visible() if self._styles[i].right == right]
        if self._chart == "density":
            series = [self._current()]
        lo = math.inf
        hi = -math.inf
        if self._log_y:
            for i in series:
                ys = self._full_range_y(i)
                pos = ys[np.isfinite(ys) & (ys > 0)]
                if pos.shape[0]:
                    lo = min(lo, float(pos.min()))
                    hi = max(hi, float(pos.max()))
            if lo > hi:
                return (0.0, 1.0)  # 1..10 in log10 coordinates
            return _padded(math.log10(lo), math.log10(hi))
        for i in series:
            mm = self._col_minmax(self._columns[i])
            if mm is None:
                continue
            off = self._offset(i)
            lo, hi = min(lo, mm[0] + off), max(hi, mm[1] + off)
        if lo > hi:
            return (0.0, 1.0)
        return _padded(lo, hi)

    def _full_range_y(self, series: int) -> NDArray[np.float64]:
        """Linear y of what is drawn for ``series`` at full range (levels and spans)."""
        col = self._columns[series]
        if col.n < 1 or col.dtype is None:
            return np.empty(0)
        grid = self._eff_grid()
        width = grid.width_dev if grid is not None and grid.columns else 1024.0
        edges = dec.pixel_edges(0.0, float(max(col.n - 1, 1)), PixelGrid(0.0, width), col.n)
        recs, _ = self._series_records(series, edges, dec.SERVE_MAX_RECORDS)
        ys: list[NDArray[np.float64]] = []
        for rec in recs:
            if rec.n:
                both = np.concatenate([rec.vmin, rec.vmax, rec.first, rec.last])
                ys.append(pa.to_coords(both, col.axis) + self._offset(series))
        return np.concatenate(ys) if ys else np.empty(0)

    def _initial_ranges(self) -> None:
        restore = self._restore
        self._restore = None
        if restore is not None and restore.selected_row is not None:
            self._pending_select = restore.selected_row
        if self._chart in ("histogram", "density"):
            self._needs_range = True
            self._chart_ranges()
        elif restore is not None and restore.x_range is not None and restore.y_range is not None:
            self._x_range = restore.x_range
            self._y_range = restore.y_range
            self._y_right = self._y_full(right=True) if self._any_right() else None
        else:
            self._x_range = self._x_full()
            self._y_range = self._y_full(right=False)
            self._y_right = self._y_full(right=True) if self._any_right() else None
            self._auto_range = True
        self._emit_ranges()

    def _follow_data(self) -> bool:
        """While the user has not moved the view, the line and scatter ranges follow the data
        that arrives (statistics, levels, spans); True when they changed."""
        if not self._auto_range or self._chart not in ("line", "scatter"):
            return False
        x = self._x_full()
        y = self._y_full(right=False)
        right = self._y_full(right=True) if self._any_right() else None
        if (x, y, right) == (self._x_range, self._y_range, self._y_right):
            return False
        self._x_range, self._y_range, self._y_right = x, y, right
        self._emit_ranges()
        return True

    def _any_right(self) -> bool:
        return any(self._styles[i].right for i in self._visible())

    def _chart_ranges(self) -> bool:
        """Ranges of a histogram (its bins and counts) or a density plot (its grid); True
        when they come from the data drawn (False: from the statistics, data to come)."""
        self._y_right = None
        if self._chart == "histogram":
            hist = self.histogram()
            if hist is not None and hist[0].shape[0] >= 2:
                edges, counts = hist
                self._x_range = _padded(float(edges[0]), float(edges[-1]), 0.0)
                top = max(float(counts.max()) if counts.shape[0] else 1.0, 1.0)
                if self._settings.hist_log_y():
                    self._y_range = (-0.3, math.log10(top) * 1.02 + 0.05)
                else:
                    self._y_range = (0.0, top * 1.02)
                self._needs_range = False
                return True
            col = self._series_col(self._current())
            mm = self._col_minmax(col) if col is not None else None
            self._x_range = _padded(*mm) if mm is not None else (0.0, 1.0)
            self._y_range = (0.0, 1.0)
            return False
        snap = self.density()
        if snap is not None:
            self._x_range = _padded(float(snap.x_range[0]), float(snap.x_range[1]), 0.0)
            self._y_range = _padded(float(snap.y_range[0]), float(snap.y_range[1]), 0.0)
            self._needs_range = False
            return True
        self._x_range = self._x_full(use_rows=False)
        self._y_range = self._y_full(right=False)
        return False

    def reset_ranges(self) -> None:
        """X the full rows (Log X: from row 1), Y the finite min..max of the visible series,
        padded 2 % (3.6). Idempotent (a double-click arrives twice [PL19])."""
        if self._phase not in _PHASES_ACTIVE:
            return
        self._auto_range = False
        self._needs_range = False
        if self._chart in ("histogram", "density"):
            self._chart_ranges()
        else:
            self._x_range = self._x_full(use_rows=False)
            self._y_range = self._y_full(right=False)
            self._y_right = self._y_full(right=True) if self._any_right() else None
        self._emit_ranges()
        self._after_range_change()

    def zoom(self, factor: float) -> None:
        """Zoom in (``factor`` > 1) or out about the centre, X and Y of every view."""
        if factor <= 0 or not math.isfinite(factor) or self._phase not in _PHASES_ACTIVE:
            return
        self._auto_range = False
        self._needs_range = False

        def scaled(r: tuple[float, float]) -> tuple[float, float]:
            lo, hi = r
            mid = lo / 2.0 + hi / 2.0
            half = _span(lo, hi) / 2.0 / factor
            a, b = mid - half, mid + half
            if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
                return r
            return (a, b)

        self._x_range = scaled(self._x_range)
        self._y_range = scaled(self._y_range)
        if self._y_right is not None:
            self._y_right = scaled(self._y_right)
        self._emit_ranges()
        self._after_range_change()

    def pan(self, fraction_x: float, fraction_y: float) -> None:
        """Move the view by fractions of its spans (arrows: 10 %)."""
        if self._phase not in _PHASES_ACTIVE:
            return
        self._auto_range = False
        self._needs_range = False

        def moved(r: tuple[float, float], f: float) -> tuple[float, float]:
            d = _span(*r) * f
            a, b = r[0] + d, r[1] + d
            return (a, b) if math.isfinite(a) and math.isfinite(b) else r

        self._x_range = moved(self._x_range, fraction_x)
        self._y_range = moved(self._y_range, fraction_y)
        if self._y_right is not None:
            self._y_right = moved(self._y_right, fraction_y)
        self._emit_ranges()
        self._after_range_change()

    def go_to_end(self, end: Literal["start", "end"]) -> None:
        """Move X to the first or last row (or X value), keeping the span."""
        if self._phase not in _PHASES_ACTIVE:
            return
        self._auto_range = False
        self._needs_range = False
        full = self._x_full(use_rows=False)
        span = _span(*self._x_range)
        if end == "end":
            self._x_range = (full[1] - span, full[1])
        else:
            self._x_range = (full[0], full[0] + span)
        self._emit_ranges()
        self._after_range_change()

    def on_range(self, x: tuple[float, float], y: tuple[float, float]) -> None:
        """The user's range (wheel, drag, box zoom): redraw at once from memory and ask for
        the visible range at screen resolution (3.6)."""
        x0, x1 = float(x[0]), float(x[1])
        y0, y1 = float(y[0]), float(y[1])
        if not all(math.isfinite(v) for v in (x0, x1, y0, y1)) or x1 <= x0 or y1 <= y0:
            return
        if (x0, x1) != self._x_range or (y0, y1) != self._y_range:
            self._auto_range = False
            self._needs_range = False
        if self._y_right is not None:
            ly0, ly1 = self._y_range
            ry0, ry1 = self._y_right
            ls = _span(ly0, ly1)
            scale = _span(ry0, ry1) / ls if ls > 0 else 1.0
            self._y_right = (ry0 + (y0 - ly0) * scale, ry0 + (y1 - ly0) * scale)
        self._note_change(self._x_range, (x0, x1))
        self._x_range = (x0, x1)
        self._y_range = (y0, y1)
        self._after_range_change()

    def _note_change(self, old: tuple[float, float], new: tuple[float, float]) -> None:
        """Keep what asking ahead needs (3.6 #6): when the X range changed and the time since
        its change before, and its growth (factor and anchor) when it grew about a point of
        the old range by at most :data:`AHEAD_MAX_FACTOR`, as a zoom-out step does, right
        after a step that grew it too (a storm, not one step)."""
        now = time.perf_counter_ns()
        self._change_gap_ns = now - self._change_ns if self._change_ns else 0
        self._change_ns = now
        grew, self._growth, self._grew = self._grew, None, False
        (o0, o1), (n0, n1) = old, new
        span, grown = o1 - o0, n1 - n0
        if not (span > 0 and span < grown <= span * AHEAD_MAX_FACTOR and n0 <= o0 and n1 >= o1):
            return
        factor = grown / span
        anchor = (n0 - factor * o0) / (1.0 - factor)  # n0 = anchor - (anchor - o0) * factor
        if not (math.isfinite(anchor) and o0 <= anchor <= o1):
            return
        self._grew = True
        if grew:
            self._growth = (factor, anchor, new)

    def _ahead(self, x0: float, x1: float) -> tuple[float, float] | None:
        """The range ``(x0, x1)`` grown about the last change's anchor by the steps one round
        trip sees, plus one, at most :data:`AHEAD_MAX_STEPS` (3.6 #6); ``None`` unless the view
        grows, its changes come faster than the answers and nothing else (a reset, the keys)
        has set the range since."""
        growth, gap, rtt = self._growth, self._change_gap_ns, self._rtt_ns
        if growth is None or growth[2] != (x0, x1) or gap <= 0 or rtt <= gap:
            return None
        factor, anchor, _made = growth
        scale = factor ** min(AHEAD_MAX_STEPS, math.ceil(rtt / gap) + 1)
        a, b = anchor - (anchor - x0) * scale, anchor + (x1 - anchor) * scale
        if not (math.isfinite(a) and math.isfinite(b) and a < b):
            return None
        return a, b

    def _after_range_change(self) -> None:
        if self._chart == "line":
            self._redraw()
            self._request_view()
        elif self._chart == "density":
            self._density_timer.start(DENSITY_REREQUEST_MS)
        self._emit_status()

    def _emit_ranges(self) -> None:
        self.rangesChanged.emit((self._x_range, self._y_range, self._y_right))

    # ================================================================== drawing (3.6)
    def _eff_grid(self) -> PixelGrid | None:
        g = self._grid
        if g is None:
            return None
        return PixelGrid(g.left_dev, g.width_dev, self._stride, self._log_x)

    def _offset(self, series: int) -> float:
        """Where the series' coordinate 0 sits on its side's shared axis (time series of
        different origins, 4.2.2)."""
        if not 0 <= series < len(self._styles):
            return 0.0
        right = self._styles[series].right
        side = [self._columns[i].axis for i in self._visible() if self._styles[i].right == right]
        if not side:
            return 0.0
        off = pa.offset_s(self._columns[series].axis, pa.shared_axis(side))
        return off if math.isfinite(off) else 0.0

    def _decreasing(self) -> bool:
        return self._x_sorted == "decreasing"

    def _locator(self) -> _XLocator | None:
        """The X column's locator (``None`` for the row index, or an X that is not sorted)."""
        xc = self._x_col()
        if xc is None or not xc.ok or not self.line_allowed():
            return None
        return _XLocator(xc, self._decreasing())

    def _row_edges(self, series: int, loc: _XLocator | None) -> NDArray[np.int64] | None:
        """Row edges of the current view on the pixel grid (row index or X column)."""
        grid = self._eff_grid()
        col = self._columns[series]
        if grid is None or grid.columns == 0 or col.n < 1:
            return None
        x0, x1 = self._x_range
        if self._x_col() is None:
            try:
                return dec.pixel_edges(x0, x1, grid, col.n)
            except ValueError:
                return None
        if loc is None or loc.empty:
            return None
        try:
            return loc.edges(grid.boundaries(x0, x1))
        except ValueError:
            return None

    def _series_records(
        self, series: int, edges: NDArray[np.int64], max_records: int
    ) -> tuple[list[BucketRecords], int]:
        """The records of ``series`` over ``edges`` from memory: the levels (a level per
        bucket, 3.6 #5), then the coarse spans beyond the levels' coverage, as separate
        segments in row order; with the finest level served (-1: spans only)."""
        col = self._columns[series]
        out: list[BucketRecords] = []
        level = -1
        if edges.shape[0] < 2:
            return out, level
        levels = col.levels()
        cov = col.coverage()
        if levels:
            served = dec.serve(levels, edges, max_records=max(1, max_records))
            if served.records.n:
                out.append(served.records)
                level = min(served.levels) if served.levels else -1
        lo, hi = int(edges[0]), int(edges[-1])
        start = max(cov, lo)
        for span in col.spans:
            if span.r1 <= start or span.r0 >= hi:
                continue
            rec = span.rec
            j0 = int(np.searchsorted(rec.start, start, side="left"))
            j1 = int(np.searchsorted(rec.start, hi, side="left"))
            if j1 <= j0:
                continue
            part = rec.take(j0, j1)
            inner = edges[(edges > int(part.start[0])) & (edges < int(part.stop[-1]))]
            cuts = np.searchsorted(part.start, inner, side="left").astype(np.int64)
            offsets = np.unique(np.concatenate([np.array([0, part.n], dtype=np.int64), cuts]))
            out.append(dec.merge_groups(part, offsets))
        return out, level

    def _x_mapper(
        self, loc: _XLocator | None
    ) -> Callable[[NDArray[np.int64]], tuple[NDArray[np.float64], NDArray[np.bool_]]] | None:
        log_x = self._log_x
        if self._x_col() is None:
            if not log_x:
                return None

            def rows_log(rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
                return _log10(rows.astype(np.float64)), np.ones(rows.shape[0], dtype=np.bool_)

            return rows_log
        if loc is None:
            return None

        def by_x(rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
            x, exact = loc.x_of_rows(rows)
            return (_log10(x) if log_x else x), exact

        return by_x

    def _y_mapper(self, series: int) -> Callable[[NDArray[Any]], NDArray[np.float64]]:
        axis = self._columns[series].axis
        off = self._offset(series)
        log_y = self._log_y

        def y_of(values: NDArray[Any]) -> NDArray[np.float64]:
            y = pa.to_coords(values, axis) + off
            return _log10(y) if log_y else y

        return y_of

    def _points_of(
        self, series: int, recs: list[BucketRecords], loc: _XLocator | None
    ) -> _Drawn | None:
        col = self._columns[series]
        if col.dtype is None:
            return None
        xm = self._x_mapper(loc)
        ym = self._y_mapper(series)
        parts: list[LinePoints] = []
        kept: list[BucketRecords] = []
        for rec in recs:
            if rec.n == 0:
                continue
            p = dec.line_points(rec, x_of_rows=xm, y_of_values=ym)
            bad_x = ~np.isfinite(p.x)
            if bool(bad_x.any()):  # rows whose X has no position break the line [CS3]
                p.y[bad_x] = np.nan
            parts.append(p)
            kept.append(rec)
        joins = _joins_of(parts, kept) if len(parts) > 1 else None
        pts = _concat_points(parts, dec.agg_dtype(col.dtype))
        if loc is not None and loc.decreasing:
            pts = _reverse(pts)
        return _Drawn(pts, -1, False, joins)

    def _serve_memory(self, max_records: int | None) -> dict[int, _Drawn]:
        """The visible series drawn from memory; ``None``: the immediate tier's cap (3.6 #4)."""
        out: dict[int, _Drawn] = {}
        visible = self._visible()
        if not visible:
            return out
        grid = self._eff_grid()
        cols = grid.columns if grid is not None else 0
        if max_records is None:
            max_records = min(
                dec.IMMEDIATE_RECORDS_PER_COLUMN * max(cols, 1),
                dec.IMMEDIATE_TOTAL_MAX // len(visible),
            )
        loc = self._locator()
        for i in visible:
            edges = self._row_edges(i, loc)
            if edges is None:
                continue
            recs, level = self._series_records(i, edges, max_records)
            drawn = self._points_of(i, recs, loc)
            if drawn is None:
                continue
            drawn.level = level
            out[i] = drawn
        return out

    @staticmethod
    def _finer(cur: _Drawn, new: _Drawn) -> bool:
        """``cur`` is at least as fine as ``new``: exact beats the rest, which compare by
        rows per drawn record (:attr:`_Drawn.step`: late answers and levels before spans);
        drawn spans always give way (a scan extends them)."""
        if cur.exact:
            return True
        if new.exact:
            return False
        return cur.level >= 0 and cur.step <= new.step

    def _redraw(self, *, progress: bool = False) -> None:
        """Recompute the current view from memory and announce it. ``progress``: arrays a
        scan's progress improves; a series drawn finer for this range is kept."""
        if self._chart != "line" or self._hold_draw:
            if self._chart in ("histogram", "density") and self._dirty:
                self._emit_points(tuple(sorted(self._dirty)))
                self._dirty.clear()
            return
        if self._phase not in _PHASES_ACTIVE:
            return
        previous = self._drawn
        stamp = self._stamp()
        keep = progress and stamp == self._drawn_for
        cap: int | None = None
        for attempt in range(6):
            drawn = self._serve_memory(cap)
            if keep:
                for i, cur in previous.items():
                    new = drawn.get(i)
                    if new is not None and self._finer(cur, new):
                        drawn[i] = cur
            self._drawn = drawn
            if self._account_view(force=attempt == 5):
                break
            cap = max(1, (cap if cap is not None else dec.IMMEDIATE_TOTAL_MAX) // 64)
        for d in self._drawn.values():
            if d.xs is None:
                d.xs = dec.fill_forward(d.points.x)
        self._drawn_for = stamp
        self._dirty.clear()
        self._emit_points(tuple(range(len(self._styles))))
        self._last_emit = time.monotonic()
        self._restore_selection()

    def _stamp(self) -> tuple[object, ...]:
        """What the drawn arrays depend on: the X range, the grid and the log axes (the Y
        range only scales the view)."""
        return (self._x_range, self._eff_grid(), self._log_x, self._log_y)

    def _schedule_redraw(self) -> None:
        """Rule 38: arrays recomputed from progress are announced at most every
        :data:`UI_REPAINT_MIN_MS`."""
        if not self._dirty:
            return
        elapsed = (time.monotonic() - self._last_emit) * 1000.0
        if elapsed >= UI_REPAINT_MIN_MS:
            self._flush_repaint()
        elif not self._repaint_timer.isActive():
            self._repaint_timer.start(max(1, int(UI_REPAINT_MIN_MS - elapsed) + 1))

    @guarded
    def _flush_repaint(self) -> None:
        if not self._dirty:
            return
        self._follow_data()
        if self._chart == "line":
            self._redraw(progress=True)
            return
        series = tuple(sorted(self._dirty))
        self._dirty.clear()
        if self._needs_range and self._chart_ranges():
            self._emit_ranges()
        self._emit_points(series)
        self._last_emit = time.monotonic()

    def _emit_points(self, series: tuple[int, ...]) -> None:
        if series:
            self.pointsChanged.emit(series)

    def _account_view(self, *, force: bool = False) -> bool:
        """Resize the one lease of the current view's arrays (3.10); False when refused."""
        nbytes = 0
        for d in self._drawn.values():
            nbytes += d.points.nbytes + _PATH_BYTES_PER_POINT * d.points.x.shape[0]
            if d.joins is not None:
                nbytes += d.joins[0].nbytes * 2
        for s in self._scatter.values():
            nbytes += _SCATTER_BYTES_PER_POINT * s.x.shape[0]
        if self._view_lease is None:
            try:
                self._view_lease = self._budget.reserve(PLOT_BUFFERS, nbytes, force=force)
            except BudgetExceededError:
                return False
            return True
        try:
            self._view_lease.resize(nbytes, force=force)
        except BudgetExceededError:
            return False
        return True

    def _request_view(self, *, ahead: bool = False) -> None:
        """The single flight (3.6 #6): one ``ViewRequest`` in flight; a newer range waits.
        ``ahead``: the range moved while the last one was read; while it grows faster than the
        answers come, a range grown ahead of it is asked (:meth:`_ahead`)."""
        spec = self._spec
        grid = self._eff_grid()
        if (
            spec is None
            or self._chart != "line"
            or self._hold_draw
            or self._phase not in _PHASES_ACTIVE
            or grid is None
            or grid.columns == 0
        ):
            return
        if self._view_in_flight is not None:
            self._view_pending = True
            return
        visible = self._visible()
        if not visible:
            return
        x0, x1 = self._x_range
        grown = self._ahead(x0, x1) if ahead else None
        if grown is not None:
            x0, x1 = grown
        a, b = x0, x1
        if self._log_x:
            a = 10.0**x0 if x0 < 308 else math.inf
            b = 10.0**x1 if x1 < 308 else math.inf
        n = self._n()
        if self._x_col() is None:
            i0 = _clamp(math.floor(a) if math.isfinite(a) else n, 0, n)
            i1 = _clamp(math.ceil(b) + 1 if math.isfinite(b) else n, 0, n)
        else:
            loc = self._locator()
            if loc is None:
                return
            i0, i1 = loc.rows_of(a, b)
        if i1 <= i0:
            return
        self._seq += 1
        request = ViewRequest(
            self._view,
            self._gen,
            self._seq,
            self._file_id,
            tuple(spec.ys[i] for i in visible),
            spec.x,
            x0,
            x1,
            i0,
            i1,
            grid,
            tuple(self._columns[i].held_level() for i in visible),
            tuple(self._columns[i].cache_path for i in visible),
            self._allow,
        )
        flight = _InFlight(request, tuple(visible), time.perf_counter_ns(), grown is not None)
        self._view_in_flight = flight
        self._last_sent = flight
        self._plots.request_view(request)

    def _apply_view(self, result: ViewResult, series: tuple[int, ...], *, late: bool) -> None:
        """Draw a served answer. ``late``: one for a wider range than the current one (3.6
        #6), drawn as not exact where it is finer than what is drawn."""
        if not result.served:
            return
        level = 0 if result.exact else result.level
        rows: float | None = None
        if late:
            bucket = (result.i1 - result.i0) / max(1, result.grid.columns)
            rows = max(bucket, 1.0 if result.exact else float(dec.FACTOR) ** result.level)
        drawn: dict[int, _Drawn] = {}
        for i, pts in zip(series, result.points, strict=False):
            if not 0 <= i < len(self._columns):
                continue
            new = _Drawn(self._view_points(i, pts), level, result.exact and not late, rows=rows)
            current = self._drawn.get(i)
            if current is not None and (
                self._finer(current, new) if late else current.exact and not new.exact
            ):
                continue  # an exact view stays; a late answer only where it is finer
            drawn[i] = new
        if not drawn:
            return
        previous = dict(self._drawn)
        self._drawn.update(drawn)
        if not self._account_view():
            self._drawn = previous  # refused: the coarser memory view stays (3.10)
            return
        for d in drawn.values():
            d.xs = dec.fill_forward(d.points.x)
        self._drawn_for = self._stamp()
        self._emit_points(tuple(sorted(drawn)))
        self._last_emit = time.monotonic()
        self._restore_selection()

    def _view_points(self, series: int, pts: LinePoints) -> LinePoints:
        """A service's ``LinePoints`` (linear coordinates of the series' own axis) in the
        plot's coordinates: the shared axis' offset, log axes, rows without an X position."""
        col = self._columns[series]
        y = pts.y.astype(np.float64, copy=True)
        if col.info is not None and col.axis != col.info.axis:
            with contextlib.suppress(ValueError, TypeError):  # conventions changed the axis
                y = pa.to_coords(pts.values, col.axis)
        y = y + self._offset(series)
        x = pts.x.astype(np.float64, copy=True)
        xc = self._x_col()
        if xc is not None and xc.info is not None and xc.axis != xc.info.axis:
            with contextlib.suppress(ValueError, TypeError):
                x = pa.to_coords(x, xc.axis)
        if self._log_x:
            x = _log10(x)
        if self._log_y:
            y = _log10(y)
        y[~np.isfinite(x)] = np.nan
        y[~np.isfinite(y)] = np.nan
        return LinePoints(x, y, pts.rows.copy(), pts.values.copy(), pts.x_exact.copy())

    def _settled_serve(self) -> None:
        """3.6 #7: once the view settles on a not-served or non-exact answer, serve once more
        from memory with ``SERVE_MAX_RECORDS`` per series and keep the finer of the two."""
        settled = self._serve_memory(dec.SERVE_MAX_RECORDS)
        previous = dict(self._drawn)
        changed: list[int] = []
        for i, d in settled.items():
            cur = self._drawn.get(i)
            if cur is not None and self._finer(cur, d):
                continue
            self._drawn[i] = d
            changed.append(i)
        if not changed:
            return
        if not self._account_view():
            self._drawn = previous
            return
        for i in changed:
            self._drawn[i].xs = dec.fill_forward(self._drawn[i].points.x)
        self._emit_points(tuple(changed))
        self._last_emit = time.monotonic()

    # ================================================================== accessors (panel, tests)
    def drawn(self, series: int) -> LinePoints | None:
        """What the view shows of a line series (``None`` when nothing)."""
        d = self._drawn.get(series)
        return d.points if d is not None else None

    def drawn_exact(self, series: int) -> bool:
        d = self._drawn.get(series)
        return d is not None and d.exact

    def drawn_level(self, series: int) -> int | None:
        """0 for raw rows, the finest level for levels, -1 for coarse spans only."""
        d = self._drawn.get(series)
        return d.level if d is not None else None

    def joins(self, series: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The dotted preview joins of a line series (``connect="pairs"``; empty: none)."""
        d = self._drawn.get(series)
        if d is None or d.joins is None:
            e = np.empty(0, dtype=np.float64)
            return e, e.copy()
        return d.joins

    def scatter(self, series: int) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """The points of a scatter series in plot coordinates."""
        s = self._scatter.get(series)
        return (s.x, s.y) if s is not None else None

    def points_result(self, series: int) -> PointsResult | None:
        """The ``PointsResult`` of a scatter series (its points' source rows and stored X and Y
        values, one per point of :meth:`scatter`): the view's hover readout and grid link need
        the rows, which are not the points' positions once non-finite pairs were dropped."""
        s = self._scatter.get(series)
        return s.result if s is not None else None

    def histogram(self) -> tuple[NDArray[np.float64], NDArray[np.int64]] | None:
        """The histogram's display bins: edges in plot coordinates and counts."""
        disp = self._hist_display
        col = self._series_col(self._current())
        if disp is None or col is None:
            return None
        return _agg_to_coord(disp[0], col.axis), disp[1]

    def density(self) -> DensitySnapshot | None:
        """The density plot's latest snapshot with its ranges in plot coordinates (a scan
        bins time and duration values in their aggregation units, wave 2-0 D-3)."""
        snap = self._density
        if snap is None:
            return None
        x_axis, y_axis = self._density_axes()
        xr = self._agg_range_to_coords(snap.x_range, x_axis, snap.log_x)
        yr = self._agg_range_to_coords(snap.y_range, y_axis, snap.log_y)
        if xr == tuple(snap.x_range) and yr == tuple(snap.y_range):
            return snap
        return dataclasses.replace(snap, x_range=xr, y_range=yr)

    def held_levels(self, column: int) -> tuple[int, ...]:
        """The levels allocated for a column (Ys, then X), finest first (3.5, 3.10)."""
        if not 0 <= column < len(self._columns):
            return ()
        return tuple(b.level for b in self._columns[column].buffers)

    def level(self, column: int, level: int) -> PyramidLevel | None:
        """The records of one level held for a column (a view of its buffer, no copy)."""
        if not 0 <= column < len(self._columns):
            return None
        for b in self._columns[column].buffers:
            if b.level == level:
                return b.view()
        return None

    @property
    def generation(self) -> int:
        """The view's generation (what requests of the plot, an Add Dataset dialog's
        siblings included, carry)."""
        return self._gen

    def reserve_scatter_cache(self, nbytes: int) -> bool:
        """``FastScatter.set_cache_reserve``'s callback: the cached image's bytes (0 releases);
        False when refused (the points are then drawn directly, 3.10)."""
        nbytes = max(0, int(nbytes))
        if nbytes == 0:
            if self._cache_lease is not None:
                self._cache_lease.release()
                self._cache_lease = None
            return True
        if self._cache_lease is None:
            try:
                self._cache_lease = self._budget.reserve(PLOT_BUFFERS, nbytes)
            except BudgetExceededError:
                return False
            return True
        try:
            self._cache_lease.resize(nbytes, force=False)
        except BudgetExceededError:
            return False
        return True

    # ================================================================== interaction
    def nearest(
        self, x: float, y: float, px_per_x: float, px_per_y: float
    ) -> PlotPoint | PlotBin | None:
        """The drawn point within ``HIT_RADIUS_PX`` of plot position ``(x, y)`` (``px_per_*``:
        logical pixels per plot unit); the bar or bin under it on a histogram or density."""
        if self._chart == "histogram":
            return self._bar_at(x)
        if self._chart == "density":
            return self._bin_at(x, y)
        if not (math.isfinite(x) and math.isfinite(y)) or px_per_x <= 0 or px_per_y <= 0:
            return None
        best: tuple[float, int, int] | None = None  # (distance², series, index)
        r = float(HIT_RADIUS_PX)
        for i in self._visible():
            yy, ppy = y, px_per_y
            if self._styles[i].right and self._y_right is not None:
                ly0, ly1 = self._y_range
                ry0, ry1 = self._y_right
                k = _span(ry0, ry1) / _span(ly0, ly1) if _span(ly0, ly1) > 0 else 1.0
                yy = ry0 + (y - ly0) * k
                ppy = px_per_y / k if k > 0 else px_per_y
            if self._chart == "scatter":
                sc = self._scatter.get(i)
                if sc is None or sc.x.shape[0] == 0:
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    d2 = ((sc.x - x) * px_per_x) ** 2 + ((sc.y - yy) * ppy) ** 2
                d2 = np.where(np.isfinite(d2), d2, np.inf)
                k = int(np.argmin(d2))
                cand = (float(d2[k]), i, k)
            else:
                d = self._drawn.get(i)
                if d is None or d.points.x.shape[0] == 0:
                    continue
                xs = d.xs if d.xs is not None else d.points.x
                a = int(np.searchsorted(xs, x - r / px_per_x, side="left"))
                b = int(np.searchsorted(xs, x + r / px_per_x, side="right"))
                if b <= a:
                    continue
                if b - a > _NEAREST_WINDOW_MAX:
                    c = int(np.searchsorted(xs, x))
                    a = max(a, c - _NEAREST_WINDOW_MAX // 2)
                    b = min(b, a + _NEAREST_WINDOW_MAX)
                px = d.points.x[a:b]
                py = d.points.y[a:b]
                with np.errstate(over="ignore", invalid="ignore"):
                    d2 = ((px - x) * px_per_x) ** 2 + ((py - yy) * ppy) ** 2
                d2 = np.where(np.isfinite(d2), d2, np.inf)
                k = int(np.argmin(d2))
                cand = (float(d2[k]), i, a + k)
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None or best[0] > r * r:
            return None
        return self._point(best[1], best[2])

    def _point(self, series: int, k: int) -> PlotPoint | None:
        if self._chart == "scatter":
            sc = self._scatter.get(series)
            if sc is None or not 0 <= k < sc.x.shape[0]:
                return None
            res = sc.result
            return PlotPoint(
                series, int(res.rows[k]), float(sc.x[k]), float(sc.y[k]), res.xv[k], res.yv[k], True
            )
        d = self._drawn.get(series)
        if d is None or not 0 <= k < d.points.x.shape[0]:
            return None
        p = d.points
        row = int(p.rows[k])
        # The drawn x of an X column is a coordinate: its stored value arrives with select().
        xv: object = row if self._x_col() is None else None
        return PlotPoint(
            series, row, float(p.x[k]), float(p.y[k]), xv, p.values[k], bool(p.x_exact[k])
        )

    def _bar_at(self, x: float) -> PlotBin | None:
        hist = self.histogram()
        if hist is None or not math.isfinite(x):
            return None
        edges, counts = hist
        if edges.shape[0] < 2 or x < edges[0] or x > edges[-1]:
            return None
        k = min(int(np.searchsorted(edges, x, side="right")) - 1, counts.shape[0] - 1)
        k = max(k, 0)
        return PlotBin(
            "bar", float(edges[k]), float(edges[k + 1]), 0.0, float(counts[k]), int(counts[k])
        )

    def _bin_at(self, x: float, y: float) -> PlotBin | None:
        snap = self.density()
        if snap is None or not (math.isfinite(x) and math.isfinite(y)):
            return None
        ny, nx = snap.counts.shape
        (x0, x1), (y0, y1) = snap.x_range, snap.y_range
        if not (x0 <= x <= x1 and y0 <= y <= y1) or x1 <= x0 or y1 <= y0:
            return None
        ix = min(int((x - x0) / (x1 - x0) * nx), nx - 1)
        iy = min(int((y - y0) / (y1 - y0) * ny), ny - 1)
        bx0 = x0 + (x1 - x0) * ix / nx
        bx1 = x0 + (x1 - x0) * (ix + 1) / nx
        by0 = y0 + (y1 - y0) * iy / ny
        by1 = y0 + (y1 - y0) * (iy + 1) / ny
        if snap.log_x:
            bx0, bx1 = 10.0**bx0, 10.0**bx1
        if snap.log_y:
            by0, by1 = 10.0**by0, 10.0**by1
        return PlotBin("bin", bx0, bx1, by0, by1, int(snap.counts[iy, ix]))

    def step_point(self, delta: int) -> PlotPoint | None:
        """Select the previous or next drawn point of the current series (Ctrl/⌘+Left/Right)."""
        series = self._current()
        if self._chart == "scatter":
            sc = self._scatter.get(series)
            n = sc.x.shape[0] if sc is not None else 0
            finite = np.arange(n)
        else:
            d = self._drawn.get(series)
            if d is None:
                return None
            finite = np.flatnonzero(np.isfinite(d.points.y) & np.isfinite(d.points.x))
        if finite.shape[0] == 0:
            return None
        sel = self._selected
        pos: int | None = None
        if isinstance(sel, PlotPoint) and sel.series == series:
            rows = self._rows_of(series)
            if rows is not None:
                hits = np.flatnonzero(rows[finite] == sel.row)
                if hits.shape[0]:
                    pos = int(hits[0])
        if pos is None:
            x0 = self._x_range[0]
            xs = self._xs_of(series)
            inside = np.flatnonzero(xs[finite] >= x0) if xs is not None else np.empty(0)
            pos = int(inside[0]) - (1 if delta > 0 else 0) if inside.shape[0] else 0
            pos = max(-1, pos)
        new = _clamp(pos + int(delta), 0, finite.shape[0] - 1)
        point = self._point(series, int(finite[new]))
        if point is not None:
            self.select(point)
        return point

    def _rows_of(self, series: int) -> NDArray[np.int64] | None:
        if self._chart == "scatter":
            sc = self._scatter.get(series)
            return sc.result.rows if sc is not None else None
        d = self._drawn.get(series)
        return d.points.rows if d is not None else None

    def _xs_of(self, series: int) -> NDArray[np.float64] | None:
        if self._chart == "scatter":
            sc = self._scatter.get(series)
            return sc.x if sc is not None else None
        d = self._drawn.get(series)
        return d.points.x if d is not None else None

    def select(self, point: PlotPoint | PlotBin | None) -> None:
        """Show ``point`` as selected at once (readout from the drawn arrays); a PlotPoint
        also asks for its row's stored values, which replace ``xv``/``yv`` when they arrive
        (``selectionChanged`` again, 4.4.7)."""
        self._selected = point
        self.selectionChanged.emit(point)
        spec = self._spec
        if isinstance(point, PlotPoint) and spec is not None and point.series < len(spec.ys):
            self._plots.request_value(
                ValueRequest(
                    self._view, self._gen, self._file_id, point.row, spec.ys[point.series], spec.x
                )
            )

    def _restore_selection(self) -> None:
        row = self._pending_select
        if row is None:
            return
        series = self._current()
        rows = self._rows_of(series)
        if rows is None:
            return
        hits = np.flatnonzero(rows == row)
        if hits.shape[0] == 0:
            return
        self._pending_select = None
        point = self._point(series, int(hits[0]))
        if point is not None:
            self.select(point)

    @property
    def selected(self) -> PlotPoint | PlotBin | None:
        return self._selected

    def grid_index(self, point: PlotPoint) -> tuple[tuple[int, ...], int | None]:
        """The plotted dataset's full index at the point's row and its logical column
        (``None`` keeps the grid's column, 4.4.7, R2-16)."""
        spec = self._spec
        if spec is None:
            return (point.row,), None
        series = point.series if 0 <= point.series < len(spec.ys) else 0
        ref = spec.ys[series]
        col = self._columns[series] if series < len(self._columns) else None
        if normalize_path(ref.path) != self._path:
            base = next((r for r in spec.ys if normalize_path(r.path) == self._path), None)
            if base is None:
                return (point.row,), None
            index = list(base.index)
            index[base.axis] = point.row
            return tuple(index), None
        index = list(ref.index)
        index[ref.axis] = point.row
        rank = len(index)
        if col is not None and col.info is not None and ref.member:
            return tuple(index), col.info.column.index  # a compound field
        if rank == 1:
            return tuple(index), 0
        if rank == 2:
            # A matrix column (axis 0) or a Plot Row (axis 1): the grid column is index[1].
            return tuple(index), index[1]
        return tuple(index), None  # N-D: the grid's columns depend on its slice

    def _fmt(self) -> NumberFormat:
        try:
            return self._settings.number_format()
        except (ValueError, TypeError):
            return NumberFormat()

    def _x_text(self, point: PlotPoint) -> str:
        xc = self._x_col()
        fmt = self._fmt()
        if xc is None:
            return pa.row_text(point.row)
        if point.xv is not None:
            return pa.value_text(point.xv, xc.axis, fmt)
        x = 10.0**point.x if self._log_x else point.x
        if xc.dtype is None or not math.isfinite(x):
            return "NaN"
        value = _coords_to_values(np.array([x]), xc.axis, dec.agg_dtype(xc.dtype))[0]
        return pa.value_text(value, xc.axis, fmt)

    def _bound_text(self, v: float, axis: AxisSpec) -> str:
        """A bar's or bin's bound (a plot coordinate) as the readout writes it: times and
        durations through ``timefmt`` (``value_text``), everything else as a number."""
        fmt = self._fmt()
        if axis.kind in ("time", "duration") and math.isfinite(v):
            agg = _coord_to_agg(np.array([v]), axis)
            plain = dataclasses.replace(axis, column=None)
            if axis.dt_unit:
                return pa.value_text(np.int64(np.rint(agg[0])), plain, fmt)
            return pa.value_text(np.float64(agg[0]), plain, fmt)
        return pa.value_text(np.float64(v), _NUMBER_AXIS, fmt)

    def _bin_texts(self, b: PlotBin) -> tuple[str, str, str, str]:
        """``x0, x1, y0, y1`` of a bar or bin as texts (a bar's x is the series' value)."""
        col = self._series_col(self._current())
        axis = col.axis if col is not None else _NUMBER_AXIS
        if b.kind == "bar":
            return (
                self._bound_text(b.x0, axis),
                self._bound_text(b.x1, axis),
                str(b.count),
                "",
            )
        x_axis = self._x_axis()
        if x_axis.kind == "row":
            x_axis = _NUMBER_AXIS
        return (
            self._bound_text(b.x0, x_axis),
            self._bound_text(b.x1, x_axis),
            self._bound_text(b.y0, axis),
            self._bound_text(b.y1, axis),
        )

    def readout(self, point: PlotPoint | PlotBin | None, *, selected: bool = False) -> str:
        """The readout texts of 4.6 (idle, hover, selected)."""
        prefix = "Selected: " if selected else ""
        if point is None:
            if self._chart == "histogram":
                return _IDLE_BAR
            if self._chart == "density":
                return _IDLE_BIN
            return _IDLE_LINE
        if isinstance(point, PlotBin):
            x0, x1, y0, y1 = self._bin_texts(point)
            if point.kind == "bar":
                return f"{prefix}{x0} to {x1}: {point.count:,} values"
            return f"{prefix}x {x0} to {x1} · y {y0} to {y1}: {point.count:,} rows"
        series = point.series
        name = self._styles[series].label if 0 <= series < len(self._styles) else ""
        approx = "≈ " if not point.x_exact else ""
        col = self._series_col(series)
        y_text = pa.value_text(point.yv, col.axis, self._fmt()) if col is not None else ""
        return f"{prefix}Row {point.row:,} · x {approx}{self._x_text(point)} · y {y_text} ({name})"

    def copy_text(self) -> str | None:
        """``row\\tx\\ty`` (stored values) of the selected point; ``lo\\thi\\tcount`` of a bar;
        ``x0\\tx1\\ty0\\ty1\\tcount`` of a density bin (7 #20)."""
        sel = self._selected
        if sel is None:
            return None
        if isinstance(sel, PlotBin):
            x0, x1, y0, y1 = self._bin_texts(sel)
            if sel.kind == "bar":
                return f"{x0}\t{x1}\t{sel.count}"
            return f"{x0}\t{x1}\t{y0}\t{y1}\t{sel.count}"
        col = self._series_col(sel.series)
        y_text = pa.value_text(sel.yv, col.axis, self._fmt()) if col is not None else ""
        x_text = str(sel.row) if self._x_col() is None else self._x_text(sel)
        return f"{sel.row}\t{x_text}\t{y_text}"

    # ================================================================== CSV (5.4)
    def csv_request(self, path: str) -> CsvRequest | None:
        """The plotted (decimated) data in 5.4's layouts; ``None`` when nothing is drawn."""
        spec = self._spec
        if spec is None:
            return None
        if self._chart == "histogram":
            disp = self._hist_display
            if disp is None:
                return None
            edges, counts = disp  # aggregation units: times are written as times (5.4)
            col = self._series_col(self._current())
            h_axis = _time_axis_or_none(col.axis if col is not None else None)
            return CsvRequest(
                self._view, path, "histogram", ("bin_start", "bin_end", "count"),
                (edges[:-1].copy(), edges[1:].copy(), counts.astype(np.int64)),
                (h_axis, h_axis, None), (), np.empty(0, dtype=np.int16),
            )  # fmt: skip
        if self._chart == "density":
            snap = self._density
            if snap is None:
                return None
            ny, nx = snap.counts.shape
            iy, ix = np.nonzero(snap.counts)
            (x0, x1), (y0, y1) = snap.x_range, snap.y_range
            xs = x0 + (x1 - x0) * np.arange(nx + 1, dtype=np.float64) / nx
            ys = y0 + (y1 - y0) * np.arange(ny + 1, dtype=np.float64) / ny
            if snap.log_x:
                xs = np.power(10.0, xs)
            if snap.log_y:
                ys = np.power(10.0, ys)
            dx_axis, dy_axis = (_time_axis_or_none(a) for a in self._density_axes())
            return CsvRequest(
                self._view, path, "density", ("x_start", "x_end", "y_start", "y_end", "count"),
                (xs[ix], xs[ix + 1], ys[iy], ys[iy + 1], snap.counts[iy, ix].astype(np.int64)),
                (dx_axis, dx_axis, dy_axis, dy_axis, None), (), np.empty(0, dtype=np.int16),
            )  # fmt: skip
        series = self._visible()
        names: list[str] = []
        idx: list[NDArray[np.int16]] = []
        rows: list[NDArray[np.int64]] = []
        xvals: list[NDArray[Any]] = []
        exacts: list[NDArray[np.bool_]] = []
        yvals: list[NDArray[Any]] = []
        xc = self._x_col()
        y_axes: list[AxisSpec] = []
        for i in series:
            col = self._columns[i]
            if col.info is None or col.dtype is None:
                continue
            if self._chart == "scatter":
                sc = self._scatter.get(i)
                if sc is None:
                    continue
                res = sc.result
                r = res.rows
                xv: NDArray[Any] = r if xc is None else res.xv
                yv = res.yv
                if col.info.column.kind == "complex":
                    yv = pa.numeric_block(yv, col.info.column, col.ref.part)
                ex = np.ones(r.shape[0], dtype=np.bool_)
            else:
                d = self._drawn.get(i)
                if d is None:
                    continue
                p = d.points
                r = p.rows
                yv = p.values.copy()
                if yv.dtype.kind == "f":
                    yv[~np.isfinite(p.y)] = np.nan
                if xc is None:
                    xv = r
                else:
                    xc_dtype = dec.agg_dtype(xc.dtype) if xc.dtype is not None else np.dtype("f8")
                    xlin = np.power(10.0, p.x) if self._log_x else p.x
                    xv = _coords_to_values(xlin, xc.axis, xc_dtype)
                ex = p.x_exact
            names.append(self._styles[i].label)
            idx.append(np.full(r.shape[0], len(names) - 1, dtype=np.int16))
            rows.append(r.astype(np.int64))
            xvals.append(np.asarray(xv))
            yvals.append(np.asarray(yv))
            exacts.append(np.asarray(ex, dtype=np.bool_))
            y_axes.append(col.axis)
        if not rows:
            return None
        part = spec.part
        complex_any = any(
            c.info is not None and c.info.column.kind == "complex"
            for c in self._columns[: len(spec.ys)]
        )
        y_name = (
            "y"
            if not complex_any
            else f"y_{(part if part is not Selector.VALUE else Selector.ABS).value}"
        )
        rows_a = np.concatenate(rows)
        x_a = (
            np.concatenate([np.asarray(v) for v in xvals])
            if len({v.dtype for v in xvals}) == 1
            else np.concatenate([v.astype(np.float64) for v in xvals])
        )
        y_a = (
            np.concatenate(yvals)
            if len({v.dtype for v in yvals}) == 1
            else np.concatenate([v.astype(np.float64) for v in yvals])
        )
        x_axis = None if xc is None or xc.axis.kind not in ("time", "duration") else xc.axis
        y_axis = None
        if len({(a.kind, a.origin, a.unit_s, a.dt_unit) for a in y_axes}) == 1 and y_axes[
            0
        ].kind in ("time", "duration"):
            y_axis = y_axes[0]
        series_a = np.concatenate(idx)
        if xc is not None and self._chart == "line":
            return CsvRequest(
                self._view, path, "points", ("series", "row", "x", "x_exact", y_name),
                (rows_a, x_a, np.concatenate(exacts), y_a), (None, x_axis, None, y_axis),
                tuple(names), series_a,
            )  # fmt: skip
        return CsvRequest(
            self._view, path, "points", ("series", "row", "x", y_name),
            (rows_a, x_a, y_a), (None, x_axis, y_axis), tuple(names), series_a,
        )  # fmt: skip

    # ================================================================== raise, retry
    def raise_budget(self, amount: int) -> None:
        """Plot with a temporary memory raise of ``amount`` bytes (an approved raise bumps)."""
        self._allow = max(0, operator.index(amount))
        self._reopen(keep_view=True)

    def stop_raise(self) -> None:
        """End the raise (Stop Raise): later requests carry none."""
        if self._allow == 0:
            return
        self._allow = 0
        self._plots.end_raise(self._view)
        self._notified.discard(NOTICE_RAISE_HELD)

    def retry(self) -> None:
        """Open the same plot again after an error or a crash."""
        self._reopen(keep_view=self._phase != "error")

    def rebuild(self) -> None:
        """[Build Overview Again]: a new scan from row 0 (1.3 #7); the view is kept."""
        self._reopen(keep_view=True)

    def snapshot(self) -> PlotViewState | None:
        """The state :class:`~tinyh5.ui.plot.state.PlotState` keeps for the dataset."""
        spec = self._spec
        if spec is None or len(self._styles) != len(spec.ys):
            return None
        sel = self._selected
        ranges_ok = self._opened is not None and self._phase in _PHASES_ACTIVE
        return PlotViewState(
            spec,
            tuple(self._styles),
            self._x_range if ranges_ok else None,
            self._y_range if ranges_ok else None,
            self._log_x,
            self._log_y,
            self._bins,
            sel.row if isinstance(sel, PlotPoint) else None,
        )

    # ================================================================== status (4.6)
    def _percent(self) -> int:
        done = total = 0
        for path, (d, t) in self._scan_rows.items():
            if path in ("hist", "density"):
                continue
            done += d
            total += t
        if total <= 0:
            return 0
        return min(100, (100 * done) // total)

    def status_text(self) -> str:
        """The status line of 4.6 for the current state."""
        opened = self._opened
        if self._phase == "empty":
            return self._empty_reason or ""
        if self._phase in ("idle", "opening", "error") or opened is None:
            return ""
        n = opened.n
        if self._chart == "histogram":
            hist = self._hist
            if hist is None or not hist.exact or not self._hist_final:
                d, t = self._scan_rows.get("hist", (0, max(n, 1)))
                p = min(100, (100 * d) // t) if t else 0
                return f"Approximate histogram · {p}% scanned"
            bins = self._hist_display[1].shape[0] if self._hist_display is not None else self._bins
            return f"{hist.n_finite:,} values in {bins:,} bins · {hist.n_nan:,} NaN skipped"
        if self._phase == "coarse":
            text = f"Preview from {self._coarse_rows:,} sampled rows · approximate"
        elif self._phase == "scanning":
            text = f"Approximate · {self._percent()}% scanned"
        elif self._stopped and opened.flow != "coarse_only":
            text = f"Approximate · stopped at {self._percent()}% scanned"
        elif opened.flow == "coarse_only":
            text = f"Preview from {self._coarse_rows:,} sampled rows · approximate"
        elif self._density_pending():
            d, t = self._scan_rows.get("density", (0, max(n, 1)))
            p = min(100, (100 * d) // t) if t > 0 else 0
            text = f"Approximate · {p}% scanned"
        else:
            text = self._rows_text(n)
        if self._chart == "density" and self._density is not None:
            if self._density.n_nonpositive and (self._density.log_x or self._density.log_y):
                text += f" · {self._density.n_nonpositive:,} rows with values ≤ 0 left out"
        elif self._log_x or self._log_y:
            text += _LOG_SUFFIX
        inf = 0
        for i in self._visible():
            stats = self._columns[i].stats
            if stats is not None:
                inf += stats.n_posinf + stats.n_neginf
        if inf:
            text += f" · {inf:,} infinite values not drawn"
        return text

    def _density_pending(self) -> bool:
        """A density plot whose scan is still running (4.6 "Scanning": approximate)."""
        return self._chart == "density" and self._density_running

    def _rows_text(self, n: int) -> str:
        if self._chart != "line" or self._x_col() is not None:
            return f"{n:,} rows"
        x0, x1 = self._x_range
        if self._log_x:
            x0 = 10.0**x0 if x0 < 308 else math.inf
            x1 = 10.0**x1 if x1 < 308 else math.inf
        a = _clamp(math.ceil(x0) if math.isfinite(x0) else 0, 0, max(n - 1, 0))
        b = _clamp(math.floor(x1) if math.isfinite(x1) else n - 1, 0, max(n - 1, 0))
        if a <= 0 and b >= n - 1:
            return f"{n:,} rows"
        drawn = [self._drawn[i] for i in self._visible() if i in self._drawn]
        if drawn and all(d.exact for d in drawn):
            return f"Rows {a:,}–{b:,} of {n:,} · every value drawn"
        levels = [d.level for d in drawn if d.level > 0]
        bucket = dec.level_bucket(min(levels)) if levels else dec.level_bucket(1)
        return f"Rows {a:,}–{b:,} of {n:,} · drawn from the overview ({bucket:,} rows per bucket)"

    def _emit_status(self) -> None:
        self.statusChanged.emit(self.status_text())

    # ================================================================== notices
    def _notice(
        self,
        kind: str,
        text: str,
        actions: tuple[tuple[str, str], ...],
        error: ErrorInfo | None = None,
    ) -> None:
        if error is not None:
            self._notice_errors[kind] = error
        key = f"{kind}\0{text}"
        if key in self._notified:
            return
        self._notified.add(key)
        notice: PlotNotice = (kind, text, actions)
        self.noticeRaised.emit(notice)

    def _suggest_right_axis(self) -> None:
        """4.4.7: once per plot, when two visible series' finite ranges differ by more than
        :data:`RIGHT_AXIS_SUGGEST_RATIO` (TinyH5 never moves a series by itself)."""
        if self._chart != "line":
            return
        scales: list[tuple[float, int]] = []
        for i in self._visible():
            if self._styles[i].right:
                continue
            mm = self._col_minmax(self._columns[i])
            if mm is None:
                continue
            lo, hi = mm
            scale = _span(lo, hi)
            if not scale > 0:
                scale = max(abs(lo), abs(hi))
            if scale > 0 and math.isfinite(scale):
                scales.append((scale, i))
        if len(scales) < 2:
            return
        big = max(scales)
        small = min(scales)
        ratio = big[0] / small[0]
        if ratio <= RIGHT_AXIS_SUGGEST_RATIO:
            return
        a = self._styles[big[1]].label
        b = self._styles[small[1]].label
        self._notice(
            NOTICE_RIGHT_AXIS,
            f"'{a}' and '{b}' differ in scale by about {ratio:,.0f}×.",
            (
                (f"{ACTION_RIGHT_AXIS}:{small[1]}", f"Show '{b}' on Right Axis"),
                (ACTION_DISMISS, "Dismiss"),
            ),
        )

    def _set_phase(self, phase: PlotPhase) -> None:
        if phase != self._phase:
            self._phase = phase
            self.phaseChanged.emit(phase)

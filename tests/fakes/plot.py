"""``FakePlot``: a :class:`~tinyh5.services.ports.PlotPort` with the result signals of
``PlotService`` (M4 contract 4.3), for UI tests without the I/O thread or the worker.

Every payload is a real ``plot_types`` record built from real core records on the UI thread:
column specs from ``colspec.column_specs`` (with the dataset's convention attributes), axes
from ``plot_axes.axis_for`` (a time series' origin is its first finite value), fill runs from
``Slicer.fill_runs``, levels from ``decimate.PyramidBuilder``, statistics from
``stats.Moments`` and ``MonotonicCheck``, views by ``decimate.M4Accumulator`` on the request's
``PixelGrid`` (or ``serve`` of cached levels), histograms by ``FixedHistogram`` /
``IntHistogram`` (``AdaptiveHistogram`` while a range is unknown) and densities by
``Density2D``. Values are read by a core :class:`~tinyh5.core.slicer.Slicer` with
``use_cache=False``: only written rows are read, unwritten runs are fed as their fill value by
arithmetic (``/series_1e9`` scans 16 chunks, ``/contig_200g`` none). It never imports
``plot_scan``, ``plot_jobs``, ``plot_cache`` or ``plot_service`` (rule 43); the constants it
shares with them are written out below.

Files: a ``file_id`` is served from :meth:`FakePlot.add_file` or, with a ``browse`` port,
``browse.file_path(file_id)`` (the fake follows its ``fileClosed``, ``fileRefreshed`` and
``fileStateChanged`` signals as PlotService does: every view of the file is bumped and its
work stopped). :meth:`FakePlot.add_array` serves an in-memory NumPy array (any shape, compound
dtypes; ``None`` for a null dataspace) at a path of a file id, with a core-like NodeInfo.

**What each request delivers** (one payload per delivery; views are ``("plot", v)``):

* ``open(request)``: ``opened`` (``PlotOpened``); then, when convention attributes are left to
  the worker (``PlotOpened.pending``), ``updated(conventions=...)`` with the rebuilt specs, one
  per plotted column (ys, then x); then the flow of 3.3:

  - ``"cached"`` (every plottable column is in the fake's cache: :meth:`mark_cached`, or an
    earlier worker scan with ``cache_dir`` set) and ``"constant"`` (every source unallocated or
    unwritten): nothing more: the UI levels, exact stats and X's sortedness come in
    ``PlotOpened``;
  - ``"io_scan"`` (the decode estimate is at most ``io_scan_max_bytes``): per source dataset,
    up to ``scan_parts`` partials (``phase="scanning"``) and its ``ScanResult``
    (``phase="complete"`` after the last dataset, else ``"scanning"``);
  - ``"worker_scan"``: ``coarse_parts`` ``CoarsePart``s and a ``CoarseDone``
    (``phase="coarse"``), then the scans as above, with the worker's pid in their partials;
    with ``cache_dir`` set one column per dataset (the first that missed the cache, as
    ``job_plot_open`` decides: a scan has one cache sink, wave 2-0 D-1) gets
    ``SeriesInfo.file_levels`` and has its levels committed to the fake's cache at
    ``SeriesInfo.cache_final`` (nothing is written to disk), and ``ScanResult.cache_path``
    names that entry; each reopen caches one more column of a dataset;
  - ``"coarse_only"`` (the worker unavailable): the coarse parts, then ``CoarseDone`` with
    ``phase="approximate"``.

  ``PlotOpened.levels`` and ``.stats`` always hold one entry per column (empty levels and
  ``None`` stats where the flow sends them later). A column that cannot be plotted has its
  4.6 message in ``SeriesInfo.reason`` (null dataspace, zero-size, scalar, one value, "Its
  values are …", "None of its … fields …"), no levels and no scan; when no Y can be plotted
  the flow is ``"constant"`` and nothing follows. A non-dataset or an unknown member fails
  ``open``, and so do unequal lengths, with 4.2.4's message.
* ``request_view``: ``viewReady``: raw M4 (``exact=True, level=0``) when the range decodes at
  most ``raw_view_max_bytes`` over every ref and spans at most ``RAW_M4_MAX_POINTS`` rows; else
  the cached levels finer than ``ViewRequest.ui_levels`` served with ``SERVE_MAX_RECORDS``
  (``exact=False``; row-index X only), or ``served=False`` (cache paths no longer in the cache
  in ``dropped_paths``); then, when that answer is not exact, the worker is available and the
  range decodes at most ``worker_raw_max_bytes``, the worker's exact M4 as a second
  ``viewReady`` (operation ``"range"``). ``LinePoints`` are in linear plot coordinates (rows,
  or ``to_coords`` of the X values; y by ``to_coords`` on the series' own axis): the controller
  applies log axes itself. Against an X column the exact views cover at most
  ``RAW_M4_MAX_POINTS`` rows; a decreasing X is served reversed (x non-decreasing), and the Y
  of rows whose X is not finite is not finite (an integer Y then comes as float64 values). A
  newer request of the view replaces a queued one and its pending refinement.
* ``request_points`` → ``pointsReady`` (linear coordinates; non-finite pairs and, on a log
  axis, non-positive ones dropped and counted); ``request_value`` → ``valueReady`` (the stored
  NumPy scalars; a newer one replaces a queued one); ``request_hist`` / ``request_density`` →
  ``updated`` with ``ScanPartial.hist`` / ``.density`` snapshots (pass 1 while the range is
  unknown: approximate adaptive snapshots for float histograms; then pass 2), then the
  ``ScanResult``. A new histogram or density request of a view stops the earlier one.
  ``request_density`` also takes ``x=None`` (the row index); density ranges and bins are in
  aggregation units, as ``plot_scan``'s (wave 2-0 D-3). ``export_csv`` →
  ``exportProgress`` per slice of ``max(1, FORMAT_SLICE // columns)`` rows, then
  ``exportDone`` (written to ``path + ".tinyh5-part"`` and renamed; for ``"points"`` each line
  starts with its series name, and a header one shorter than the line gets ``"series"``
  first); ``siblings`` → ``siblingsReady``; ``cache_info`` / ``clear_cache`` → ``cacheInfo``.

Generations (3.11): ``bump`` and the browse port's file events make every earlier result of
the view stale and stop its work; ``open`` adopts ``request.gen`` (it never lowers the view's
generation: an older one is dropped unanswered) and stops the view's earlier work; requests of
another generation are dropped unanswered, and a result whose generation moved on before its
delivery is never emitted. ``cancel(view)`` drops everything of the view but its CSV export;
``cancel_export`` ends the export with ``failed(op="export")`` carrying :data:`CANCELLED` and
removes the part file.

Delivery: after ``delay_ms`` through a ``QTimer`` single shot (``0`` still waits for the event
loop; ``None`` delivers synchronously, before the call returns: a call made from inside a
delivery runs after it, in order), per operation in ``op_delays``; with ``paused`` set results
wait for :meth:`FakePlot.deliver` (one payload per item) or :meth:`FakePlot.resume`. Results
are computed when they are delivered.

Operation names (log, ``op_delays``, :meth:`FakePlot.fail`): ``open``, ``conventions``,
``coarse``, ``scan``, ``view``, ``range``, ``points``, ``value``, ``hist``, ``density``,
``export``, ``siblings``, ``cache``. ``fail(op, error, after=k)`` fails a multi-part operation
after ``k`` of its payloads (``"scan"``: partials of one dataset scan, whose open goes on with
its other datasets' scans; ``"hist"`` / ``"density"``: their partials; ``"coarse"``: coarse
parts, after which the preview stops and the scans go on; ``"export"``: progress slices). An
error a read raises fails its operation the same way.
A ``WorkerCrashed`` failure of a worker scan is a crash (:meth:`crash_worker`): every worker
job of every view fails, the cleanup of the process's temporary files is recorded
(:attr:`cleanups`) and the worker gets a new pid. :meth:`restart_scan` makes the next worker
scan answer ``WORKER_RESTARTED`` after ``after`` partials: it is resubmitted once from row 0
with a new ``scan_id`` (its first update carries ``restarted=True``) and a cleanup is
recorded (the worker gets a new pid); a second restart of the same scan is a crash.
:meth:`stop_scan` is the task's Cancel: the view's scans (and a coarse preview still running)
stop and ``updated(phase="approximate")`` follows. With a ``tasks``
registry the worker scans ("Building plot overview of {name}"), histograms, densities and
exports register their tasks with progress. With the worker unavailable
(:meth:`set_worker_available`) the open flows become ``"coarse_only"``, histogram and density
requests fail with ``WorkerUnavailable`` and no view is refined.

Every PlotPort call is logged in :attr:`FakePlot.requests` (:meth:`FakePlot.calls`), and every
scan started in :attr:`FakePlot.scans`.

Usage::

    plots = FakePlot(budget, delay_ms=None)  # synchronous
    plots.add_file(1, fixtures.path("huge_sparse", "huge_sparse.h5"))
    plots.opened.connect(on_opened)
    gen = plots.bump(("plot", 0))
    plots.open(
        PlotRequest(
            ("plot", 0),
            gen,
            1,
            (ColumnRef("/series_1e9"),),
            None,
            "line",
            1200,
            800,
            PixelGrid(58.0, 1141.0),
            200_000,
            8 * MiB,
        )
    )
    plots.add_array(2, "/walk", np.cumsum(rng.standard_normal(10_000)))
    plots.fail("scan", WORKER_CRASHED, after=1)  # a crash after the first partial

Thread: UI only, like ``PlotService``.
"""

from __future__ import annotations

import collections
import contextlib
import csv
import dataclasses
import functools
import io
import itertools
import logging
import math
import os
import posixpath
import time
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.grid import CANCELLED, convention_attrs, synthetic_info
from tests.fakes.worker import (
    FAKE_PID_FIRST,
    WORKER_CRASHED,
    WORKER_RESTARTED,
    WORKER_UNAVAILABLE,
    read_conventions,
)
from tinyh5.core import decimate as dec
from tinyh5.core import stats as st
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import (
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    SelectionError,
    TinyH5Error,
)
from tinyh5.core.filehandle import FileKey, LocalH5File
from tinyh5.core.nodeinfo import ENTRY_DATASET, NodeInfo, child_entries, list_attrs, normalize_path
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer
from tinyh5.core.util import GiB, MiB, measure_graph_bytes
from tinyh5.services.cells import FORMAT_SLICE
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    ColumnSpec,
    column_specs,
    convention_names,
)
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.plot_axes import (
    AxisSpec,
    agg_dtype_for,
    axis_for,
    numeric_block,
    plottable,
    time_texts,
    to_coords,
)
from tinyh5.services.plot_types import (
    CacheInfo,
    CoarseDone,
    CoarsePart,
    CoarseSpan,
    ColumnRef,
    CsvRequest,
    DensitySnapshot,
    DensitySpec,
    ExportDone,
    ExportProgress,
    Flow,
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
    Siblings,
    SiblingsRequest,
    Sortedness,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.requests import ViewKey
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.timefmt import PHANTOM_SCALE_PREFIX

__all__ = [
    "CACHE_CAP_DEFAULT",
    "CACHE_MIN_FREE_BYTES",
    "COARSE_CHUNK_MAX_BYTES",
    "COARSE_CONTIG_SPAN_BYTES",
    "COARSE_SPAN_BUCKETS",
    "FAKE_ROWS_MAX",
    "IO_SCAN_MAX_BYTES",
    "RAW_VIEW_IO_MAX_BYTES",
    "SCAN_STEP_BYTES",
    "SIBLING_LINKS_MAX",
    "WORKER_RAW_MAX_BYTES",
    "FakePlot",
    "FakePlotOp",
    "FakePlotRequest",
    "FakePlotScan",
    "length_text",
    "spread_order",
]

#: Under ``tinyh5`` on purpose: the autouse fixture of tests/conftest.py fails a test when a
#: ``tinyh5.*`` logger records an ERROR, so a consumer slot that raises while the fake
#: delivers a result (or a bug in the fake) fails the test instead of being swallowed.
log = logging.getLogger("tinyh5.fakes.plot")

# The values of contract 4.2.3 (plot_scan), 4.2.4 (plot_jobs) and 4.2.5 (plot_cache), written
# out: those modules are written in the same wave (rule 43).
#: Decoded bytes of the sources up to which ``open`` takes flow C (the I/O thread's scan).
IO_SCAN_MAX_BYTES: Final = 48 * MiB
#: Decoded bytes of a view (all refs) up to which the I/O thread computes its raw M4.
RAW_VIEW_IO_MAX_BYTES: Final = 24 * MiB
#: Decoded bytes of a view (all refs) up to which the worker refines it exactly.
WORKER_RAW_MAX_BYTES: Final = 256 * MiB
#: Links of a group the sibling search lists [UX4].
SIBLING_LINKS_MAX: Final = 1_000
#: Decoded bytes of one scan window (whole chunks, at least one).
SCAN_STEP_BYTES: Final = 8 * MiB
#: Buckets of one coarse span (or fewer rows).
COARSE_SPAN_BUCKETS: Final = 1_024
#: Rows of a coarse window of unchunked data: this many bytes.
COARSE_CONTIG_SPAN_BYTES: Final = 1 * MiB
#: Coarse spans whose chunk decodes more are skipped (left to the worker scan, 3.4).
COARSE_CHUNK_MAX_BYTES: Final = 32 * MiB
#: The disk cache's default cap and free-space floor (7 #11).
CACHE_CAP_DEFAULT: Final = 1 * GiB
CACHE_MIN_FREE_BYTES: Final = 2 * GiB
#: Rows the fake materialises for one scatter, density or X-column view (a guard for tests:
#: the real services read such columns in bounded blocks).
FAKE_ROWS_MAX: Final = 1 << 26
#: Rows read to find a time series' origin (its first finite value) before giving up.
_ORIGIN_ROWS: Final = 1 << 16
#: Fill runs up to this many rows feed the approximate pass-1 histogram (longer ones are left
#: out of that approximation; the exact pass 2 counts them).
_ADAPTIVE_FILL_MAX: Final = 1 << 22
#: Rows per density read.
_DENSITY_WINDOW: Final = 1 << 20

#: Operations of the request log, ``op_delays`` and :meth:`FakePlot.fail`.
type FakePlotOp = Literal[
    "open",
    "conventions",
    "coarse",
    "scan",
    "view",
    "range",
    "points",
    "value",
    "hist",
    "density",
    "export",
    "siblings",
    "cache",
]
type _Phase = Literal["coarse", "scanning", "complete", "approximate"]
type _Selection = tuple[int | slice, ...]
type _Segment = tuple[int, int, bool]  #: rows [a, b); True: every source unwritten (fill)

# The 4.6 texts of SeriesInfo.reason.
_NULL_TEXT: Final = "This dataset has a null dataspace: a type and attributes, no values."
_SCALAR_TEXT: Final = "This dataset holds a single value. Plots need at least two values."
_ONE_VALUE_TEXT: Final = "The plotted series has one value. Plots need at least two values."


def _zero_size_text(shape: Sequence[int]) -> str:
    dims = " × ".join(f"{int(s):,}" for s in shape)
    return f"This dataset has no values (shape {dims})."


def _kind_text(kind: str) -> str:
    return f"Its values are {kind}. Plots need numbers, booleans, enums or times."


def _no_fields_text(n: int) -> str:
    return f"None of its {n} fields holds numbers, booleans, enums or times."


def length_text(path: str, m: int, n: int) -> str:
    """4.2.4's message for a series whose length differs from the plot's."""
    return (
        f"'{path}' has {m:,} values; this plot has {n:,} rows. Only datasets of the same "
        "length can be plotted together."
    )


def _vds_missing_text(count: int) -> str:
    """The M3 banner text of a virtual dataset with missing sources (``ui.grid.panel``)."""
    one = count == 1
    return (
        f"{count:,} source file{'' if one else 's'} of this virtual dataset "
        f"{'is' if one else 'are'} missing or cannot be read; "
        f"{'its' if one else 'their'} part shows the fill value."
    )


def spread_order(n: int) -> list[int]:
    """Span order of the coarse preview (3.4): 0, n - 1, then the bit-reversed fractions
    1/2, 1/4, 3/4, 1/8, … of the span count, each span once."""
    if n <= 0:
        return []
    out: list[int] = [0]
    seen = {0}
    if n > 1:
        out.append(n - 1)
        seen.add(n - 1)
    denom = 2
    while len(out) < n:
        bits = denom.bit_length() - 2  # denom == 2 ** (bits + 1)
        for j in range(denom // 2):
            r = int(format(j, f"0{bits}b")[::-1], 2) if bits else 0
            k = ((2 * r + 1) * n) // denom
            if k not in seen:
                seen.add(k)
                out.append(k)
        denom *= 2
        if denom > 2 * n:  # every index is reached by now; fill any gap in order
            out.extend(k for k in range(n) if k not in seen)
            break
    return out


def _refined(segments: list[_Segment], parts: int) -> list[_Segment]:
    """``segments`` with the longest ones halved until there are at least ``parts`` (as far as
    rows allow), so even a small column delivers ``scan_parts`` payloads per pass."""
    out = list(segments)
    while len(out) < parts:
        k = max(range(len(out)), key=lambda i: out[i][1] - out[i][0], default=-1)
        if k < 0:
            break
        a, b, fill = out[k]
        if b - a < 2:
            break
        mid = a + (b - a) // 2
        out[k : k + 1] = [(a, mid, fill), (mid, b, fill)]
    return out


def _finite_mask(a: NDArray[Any]) -> NDArray[np.bool_]:
    """Finite aggregation values (int64 NAT is not finite)."""
    if a.dtype.kind == "f":
        return np.isfinite(a)
    if a.dtype == np.int64:
        return np.asarray(a != dec.NAT)
    return np.ones(a.shape, dtype=np.bool_)


def _csv_texts(values: NDArray[Any], axis: AxisSpec | None) -> list[str]:
    """CSV fields of one column slice (5.4): times through ``time_texts``, floats ``%.17g``,
    integers exact, bools ``true``/``false``."""
    if axis is not None and axis.kind in ("time", "duration"):
        return time_texts(values, axis)
    kind = values.dtype.kind
    if kind == "b":
        return ["true" if v else "false" for v in values.tolist()]
    if kind in "iu":
        return [str(int(v)) for v in values.tolist()]
    if kind == "f":
        return [format(float(v), ".17g") for v in values.tolist()]
    return [str(v) for v in values.tolist()]


# ---------------------------------------------------------------------------------- records
@dataclass
class FakePlotRequest:
    op: str  #: the PlotPort method name
    args: dict[str, Any]


@dataclass(frozen=True)
class FakePlotScan:
    """A scan the fake started (:attr:`FakePlot.scans`), as PlotService builds its
    ``ScanSpec``."""

    kind: Literal["line", "hist", "density"]
    view: ViewKey
    gen: int
    scan_id: int
    path: str
    refs: tuple[ColumnRef, ...]
    roles: tuple[str, ...]
    worker: bool  #: False: flow C (the I/O thread)
    pid: int  #: the scanning process
    restarted: bool  #: a resubmission after ``WORKER_RESTARTED``
    file_levels: tuple[tuple[int, ...], ...]  #: per ref (a cache file is written)


@dataclass
class _Failure:
    op: str
    error: ErrorInfo
    times: int
    match: Callable[[Any], bool] | None
    after: int


@dataclass(eq=False)
class _Scheduled:
    op: str
    fn: Callable[[], None]
    file_id: int | None
    view: ViewKey | None
    key: Hashable | None
    dropped: bool = False


@dataclass(eq=False)
class _Array:
    info: NodeInfo
    values: NDArray[Any] | None
    attrs: dict[str, object]


@dataclass(eq=False)
class _File:
    file_id: int
    path: str | None  #: None: in-memory arrays only
    handle: LocalH5File | None = None
    arrays: dict[str, _Array] = field(default_factory=dict)
    root_attrs: dict[str, object] | None = None


@dataclass(eq=False)
class _Source:
    """One plotted column, resolved."""

    ref: ColumnRef
    info: NodeInfo
    array: _Array | None
    fixed: dict[str, object]  #: fixed-size convention attributes
    vlen: frozenset[str]  #: convention attributes left to the worker
    root: dict[str, object]
    specs: tuple[ColumnSpec, ...]
    spec: ColumnSpec
    reason: str | None
    n: int
    dtype: np.dtype[Any] | None  #: aggregation dtype (None: cannot be plotted)
    runs: FillRuns | None
    fill: object | None  #: the fill as an aggregation value (None: undefined)
    axis: AxisSpec | None
    label: str

    @property
    def ok(self) -> bool:
        return self.reason is None

    @property
    def row_bytes(self) -> int:
        if self.runs is not None:
            return self.runs.row_bytes
        rd = self.info.dtype_info.read_dtype if self.info.dtype_info is not None else None
        return max(1, rd.itemsize if rd is not None else 8)


@dataclass(eq=False)
class _CacheEntry:
    path: str
    levels: tuple[dec.PyramidLevel, ...]
    stats: st.ColumnStats
    monotonic: Sortedness
    first_break_row: int | None
    nbytes: int


@dataclass(eq=False)
class _CoarseSpanPlan:
    path: str
    refs: tuple[int, ...]  #: indices into the open's columns (ys, then x)
    r0: int
    r1: int
    constant: bool


@dataclass(eq=False)
class _Coarse:
    parts: list[list[_CoarseSpanPlan]]
    spans_total: int
    skipped: int
    part: int = 0
    spans_read: int = 0
    rows_read: int = 0
    done: bool = False


@dataclass(eq=False)
class _Scan:
    kind: Literal["line", "hist", "density"]
    op: Literal["scan", "hist", "density"]
    view: ViewKey
    gen: int
    file_id: int
    path: str
    refs: tuple[ColumnRef, ...]
    roles: tuple[str, ...]
    sources: tuple[_Source, ...]
    n: int
    worker: bool
    scan_id: int
    pid: int
    segments: list[_Segment]
    passes: int
    ui_from: tuple[int, ...] = ()
    file_levels: tuple[tuple[int, ...], ...] = ()
    cache_finals: tuple[str | None, ...] = ()  #: per ref: where its cache file is committed
    restarted: bool = False
    announce: bool = False  #: the next update carries ``restarted=True``
    pass_no: int = 1
    seg: int = 0
    part_in_pass: int = 0
    partials: int = 0
    builders: list[dec.PyramidBuilder | None] = field(default_factory=list)
    moments: list[st.Moments] = field(default_factory=list)
    monos: list[st.MonotonicCheck] = field(default_factory=list)  #: per ref (line scans)
    file_deltas: list[dict[int, list[dec.PyramidLevel]]] = field(default_factory=list)
    hist_spec: HistSpec | None = None
    integer: bool = False
    adaptive: st.AdaptiveHistogram | None = None
    hist: st.FixedHistogram | st.IntHistogram | None = None
    density_spec: DensitySpec | None = None
    xy_range: list[list[float]] = field(default_factory=list)  #: pass-1 coordinate ranges
    density: st.Density2D | None = None
    t0: float = field(default_factory=time.perf_counter)


@dataclass(eq=False)
class _Run:
    """The work an open (or a histogram / density request) leaves after ``opened``."""

    view: ViewKey
    gen: int
    file_id: int
    op: Literal["scan", "hist", "density"]
    label: str
    request: PlotRequest | None = None  #: the open's request (the coarse preview's columns)
    coarse: _Coarse | None = None
    approximate_after_coarse: bool = False
    scans: list[_Scan] = field(default_factory=list)
    index: int = 0
    task_id: int | None = None
    item: _Scheduled | None = None
    done: bool = False


@dataclass(eq=False)
class _Export:
    request: CsvRequest
    gen: int
    task_id: int | None
    rows_total: int
    part: str
    handle: io.TextIOWrapper | None = None
    rows_done: int = 0
    slices: int = 0
    item: _Scheduled | None = None


class _Injected(Exception):
    def __init__(self, error: ErrorInfo) -> None:
        super().__init__(error.user_message)
        self.error = error


class _Crash(Exception):
    """A worker scan's injected crash (handled by :meth:`FakePlot.crash_worker`)."""


# ---------------------------------------------------------------------------------- FakePlot
class FakePlot(QObject):
    """PlotPort fake with PlotService's signals (each a ``Signal(object)``): ``opened``
    (``PlotOpened``), ``updated`` (``PlotUpdate``), ``viewReady`` (``ViewResult``),
    ``pointsReady`` (``PointsResult``), ``valueReady`` (``ValueResult``), ``exportProgress``
    (``ExportProgress``), ``exportDone`` (``ExportDone``), ``siblingsReady`` (``Siblings``),
    ``cacheInfo`` (``CacheInfo``) and ``failed`` (``PlotFailed``). Thread: UI."""

    opened = Signal(object)
    updated = Signal(object)
    viewReady = Signal(object)  # noqa: N815
    pointsReady = Signal(object)  # noqa: N815
    valueReady = Signal(object)  # noqa: N815
    exportProgress = Signal(object)  # noqa: N815
    exportDone = Signal(object)  # noqa: N815
    siblingsReady = Signal(object)  # noqa: N815
    cacheInfo = Signal(object)  # noqa: N815
    failed = Signal(object)

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        browse: object | None = None,
        tasks: TaskRegistry | None = None,
        delay_ms: int | None = 0,
        cache_dir: str | None = None,
        cache_cap: int = CACHE_CAP_DEFAULT,
        scan_parts: int = 3,
        coarse_parts: int = 2,
        coarse_spans: int | None = None,
        io_scan_max_bytes: int = IO_SCAN_MAX_BYTES,
        raw_view_max_bytes: int = RAW_VIEW_IO_MAX_BYTES,
        worker_raw_max_bytes: int = WORKER_RAW_MAX_BYTES,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.browse = browse
        self.tasks = tasks
        #: Default delay of every result; ``None`` delivers synchronously.
        self.delay_ms = delay_ms
        #: Per-operation delays (``FakePlotOp`` names), overriding ``delay_ms``.
        self.op_delays: dict[str, int | None] = {}
        #: While True results wait for :meth:`deliver` / :meth:`resume`.
        self.paused = False
        #: The disk cache (``PlotOpened.cache_dir``): scans of flow D write their levels into
        #: the fake's cache when it is set and ``cache_cap`` > 0 (nothing is written to disk).
        self.cache_dir = cache_dir
        self.cache_cap = int(cache_cap)
        #: Payloads per dataset scan (partials and the result), per scan pass.
        self.scan_parts = int(scan_parts)
        #: ``CoarsePart`` payloads of a coarse preview (before its ``CoarseDone``).
        self.coarse_parts = int(coarse_parts)
        #: Read spans of a coarse preview before its "box" closes (None: every span).
        self.coarse_spans = coarse_spans
        self.io_scan_max_bytes = int(io_scan_max_bytes)
        self.raw_view_max_bytes = int(raw_view_max_bytes)
        self.worker_raw_max_bytes = int(worker_raw_max_bytes)
        #: The worker's process id (``ScanPartial.pid`` of worker scans): a new one after each
        #: crash or restart.
        self.worker_pid = FAKE_PID_FIRST
        #: Every PlotPort call, in order.
        self.requests: list[FakePlotRequest] = []
        #: Every scan started, in order.
        self.scans: list[FakePlotScan] = []
        #: Pids whose temporary cache files were cleaned up (``job_plot_cache(op="cleanup")``).
        self.cleanups: list[int] = []
        self._worker_available = True
        self._gens: dict[ViewKey, int] = {}
        self._files: dict[int, _File] = {}
        self._sources: dict[tuple[int, ColumnRef], _Source] = {}
        self._failures: list[_Failure] = []
        self._restarts: list[int] = []
        self._scheduled: list[_Scheduled] = []
        self._sync: collections.deque[_Scheduled] = collections.deque()
        self._draining = False
        self._view_file: dict[ViewKey, int] = {}
        self._view_flow: dict[ViewKey, Flow] = {}
        self._view_x_sorted: dict[ViewKey, Sortedness | None] = {}
        self._runs: list[_Run] = []
        self._exports: dict[ViewKey, _Export] = {}
        self._cache: dict[tuple[object, ...], _CacheEntry] = {}
        self._cache_by_path: dict[str, _CacheEntry] = {}
        self._cache_seq = 0
        self._scan_ids = 0
        self._slicer: Slicer | None = None
        self._closed = False
        if browse is not None:
            for name, slot in (
                ("fileClosed", self._on_file_closed),
                ("fileRefreshed", self._on_file_refreshed),
                ("fileStateChanged", self._on_file_state),
            ):
                signal = getattr(browse, name, None)
                if signal is not None:
                    signal.connect(slot)

    # ------------------------------------------------------------------ configuration
    @property
    def slicer(self) -> Slicer:
        """The fake's Slicer (its NodeInfo cache charges ``decoded_strings``)."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        return self._slicer

    def add_file(self, file_id: int, path: str | Path) -> None:
        """Serve ``file_id`` from the HDF5 file at ``path``."""
        rec = self._files.get(file_id)
        if rec is not None and rec.path is not None and rec.path != str(path):
            self.file_closed(file_id)  # another file under this id: the old one is closed
            rec = self._files.get(file_id)
        if rec is None:
            self._files[file_id] = _File(file_id, str(path))
        else:
            rec.path = str(path)

    def add_array(
        self,
        file_id: int,
        path: str,
        values: NDArray[Any] | None,
        *,
        dtype: str | np.dtype[Any] | None = None,
        chunks: tuple[int, ...] | None = None,
        attrs: Mapping[str, object] | None = None,
    ) -> NodeInfo:
        """Serve an in-memory dataset at ``path`` of ``file_id``: ``values`` (any shape and
        dtype, compound included; ``None`` with ``dtype`` for a null dataspace), chunked when
        ``chunks`` is given (its fill runs then name the chunk extent), with fixed-size
        convention attributes ``attrs``. Returns its NodeInfo."""
        rec = self._files.get(file_id)
        if rec is None:
            rec = self._files[file_id] = _File(file_id, None)
        if values is None:
            if dtype is None:
                raise ValueError("a null dataspace needs its dtype")
            info = synthetic_info(path, np.dtype(dtype), None)
            array = _Array(info, None, dict(attrs or {}))
        else:
            data = np.array(values)
            info = synthetic_info(path, data.dtype, data.shape, chunks=chunks)
            array = _Array(info, data, dict(attrs or {}))
        rec.arrays[info.path] = array
        self._forget_sources(file_id)
        return info

    def fail(
        self,
        op: FakePlotOp,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[Any], bool] | None = None,
        after: int = 0,
    ) -> None:
        """The next ``times`` operations ``op`` for which ``match`` returns True fail with
        ``error`` (default: a CorruptFileError record), after ``after`` of their payloads
        (multi-part operations). ``match`` gets the ``PlotRequest`` (open, coarse), the
        dataset path (scan), the ``ColumnRef`` (hist), the ``(x, y)`` pair (density), the
        ``ViewRequest`` (view, range), the ``PointsRequest``, ``ValueRequest``,
        ``CsvRequest`` or ``SiblingsRequest``, the ``pending`` pairs (conventions) or
        ``"size"`` / ``"clear"`` (cache)."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakePlot).",
                hint="Other objects in the file may still be readable.",
                detail="injected failure",
            )
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._failures.append(_Failure(op, error, times, match, after))

    def restart_scan(self, *, after: int = 0) -> None:
        """The next worker scan that has delivered ``after`` partials answers
        ``WORKER_RESTARTED`` (the client ended its process): resubmitted once from row 0 with a
        new ``scan_id``; a second restart of that scan is a crash (3.7)."""
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._restarts.append(after)

    def set_worker_available(self, available: bool) -> None:
        """Degraded mode (``False``): flow E, no refinement, histograms and densities fail
        with ``WorkerUnavailable``. Worker scans running now fail with it."""
        self._worker_available = bool(available)
        if not available:
            self._fail_worker_jobs(WORKER_UNAVAILABLE)

    def mark_cached(self, file_id: int, refs: Sequence[ColumnRef]) -> tuple[str, ...]:
        """Scan ``refs`` now (synchronously, nothing emitted) and keep their levels as a
        completed cache file each, as a finished worker scan with the cache on would; returns
        the cache paths. ``open`` then takes flow A for them."""
        rec = self._file(file_id)
        if rec is None:
            raise FileGoneError(f"file {file_id}")
        out: list[str] = []
        cap = self.cache_cap if self.cache_cap > 0 else CACHE_CAP_DEFAULT
        for ref in refs:
            src = self._source(rec, ref)
            if not src.ok or src.dtype is None:
                raise ValueError(f"{ref} cannot be plotted: {src.reason}")
            levels = self._file_levels(src.n, src.dtype, cap=cap) or (dec.top_level(src.n),)
            scan = self._new_scan(
                "line",
                ("plot", -1),
                0,
                file_id,
                (src,),
                roles=("y",),
                worker=True,
                ui_from=(levels[0],),
                file_levels=(levels,),
                record=False,
            )
            while not self._scan_advance(rec, scan):
                self._split_deltas(scan, 0)
            builder = scan.builders[0]
            assert builder is not None
            builder.finish()
            self._split_deltas(scan, 0)
            out.append(self._commit(rec, scan, 0).path)
        return tuple(out)

    def calls(self, op: str) -> list[FakePlotRequest]:
        """Logged calls of the PlotPort method ``op``."""
        return [r for r in self.requests if r.op == op]

    @property
    def pending(self) -> int:
        """Results scheduled but not delivered yet."""
        return sum(1 for s in self._scheduled if not s.dropped)

    def deliver(self, max_items: int | None = None) -> int:
        """Deliver scheduled results now, oldest first (also while ``paused``); returns how
        many ran. Continuations they schedule are delivered too (within ``max_items``)."""
        ran = 0
        while self._scheduled and (max_items is None or ran < max_items):
            item = self._scheduled.pop(0)
            if item.dropped:
                continue
            self._safe(item.fn)
            ran += 1
        return ran

    def resume(self) -> int:
        """``paused = False`` and deliver what waited."""
        self.paused = False
        return self.deliver()

    def generation(self, view: ViewKey) -> int:
        """The current generation of ``view``."""
        return self._gens.get(view, 0)

    def flow(self, view: ViewKey) -> Flow | None:
        """The flow of the view's last ``opened``."""
        return self._view_flow.get(view)

    def file_closed(self, file_id: int) -> None:
        """What PlotService does on ``fileClosed``: bump every view of the file, stop its work
        and drop its handle."""
        self._forget_file(file_id, closed=True)

    def file_changed(self, file_id: int) -> None:
        """What PlotService does on ``fileRefreshed`` and ``fileStateChanged`` (changed or
        gone): bump every view of the file and stop its work; the file is read again on next
        use."""
        self._forget_file(file_id, closed=False)

    def crash_worker(self) -> None:
        """The worker crashed: every worker scan, histogram, density and refinement of every
        view fails with ``WorkerCrashed`` (``failed`` with its op), the cleanup of the
        process's temporary files is recorded, and the next process gets a new pid."""
        pid = self.worker_pid
        self.worker_pid += 1
        if self._fail_worker_jobs(WORKER_CRASHED):
            self.cleanups.append(pid)

    def _fail_worker_jobs(self, error: ErrorInfo) -> bool:
        """Fail every worker job (scans, histograms, densities, refinements) with ``error``; a
        coarse preview (the I/O thread's) goes on. True when there was one."""
        runs = [r for r in self._runs if self._is_worker_run(r)]
        ranges = [s for s in (*self._scheduled, *self._sync) if s.op == "range" and not s.dropped]
        for item in ranges:
            self._drop(item)
        for run in runs:
            if run.op == "scan" and run.coarse is not None and not run.coarse.done:
                del run.scans[run.index :]
                if run.task_id is not None and self.tasks is not None:
                    self.tasks.finish(run.task_id)
                run.task_id = None
            else:
                self._end_run(run)
            self._emit_failed(run.view, run.gen, run.op, error)
        for item in ranges:
            if item.view is not None:
                self._emit_failed(item.view, self.generation(item.view), "range", error)
        return bool(runs or ranges)

    def stop_scan(self, view: ViewKey) -> None:
        """The task's Cancel: the view's scans stop and ``updated(phase="approximate")``
        follows (the plot stays as far as it got)."""
        runs = [r for r in self._runs if r.view == view]
        if not runs:
            return
        for run in runs:
            self._end_run(run)
        gen = self.generation(view)
        self._log("stop_scan", view=view)
        self._emit_update(PlotUpdate(view, gen, None, None, None, None, "approximate"))

    def close(self) -> None:
        """End of test: drop scheduled results, finish tasks, close handles."""
        if self._closed:
            return
        self._closed = True
        for item in list(self._scheduled):
            self._drop(item)
        self._scheduled.clear()
        self._sync.clear()
        for run in list(self._runs):
            self._end_run(run)
        for job in list(self._exports.values()):
            self._end_export(job, remove=True)
        for rec in list(self._files.values()):
            self._close_rec(rec)
        self._files.clear()
        self._sources.clear()
        if self._slicer is not None:
            self._slicer.close()
            self._slicer = None

    def shutdown(self) -> None:
        """``PlotService.shutdown``: same as :meth:`close`."""
        self.close()

    # ------------------------------------------------------------------ PlotPort
    def bump(self, view: ViewKey) -> int:
        gen = self._gens.get(view, 0) + 1
        self._gens[view] = gen
        self._log("bump", view=view, gen=gen)
        self._stop_view(view)
        return gen

    def open(self, request: PlotRequest) -> None:
        view = request.view
        self._log("open", request=request)
        current = self._gens.get(view, 0)
        if request.gen < current:
            return  # an older generation: dropped unanswered
        self._gens[view] = request.gen
        self._stop_view(view)
        self._view_file[view] = request.file_id
        self._later(
            "open",
            lambda: self._open_done(request),
            file_id=request.file_id,
            view=view,
            key=("plot-open", view),
        )

    def request_view(self, request: ViewRequest) -> None:
        self._log("request_view", request=request)
        view = request.view
        if self._stale(view, request.gen):
            return
        self._drop_key(("plot-range", view))
        self._later(
            "view",
            lambda: self._view_done(request),
            file_id=request.file_id,
            view=view,
            key=("plot-view", view),
        )

    def request_points(self, request: PointsRequest) -> None:
        self._log("request_points", request=request)
        if self._stale(request.view, request.gen):
            return
        self._later(
            "points",
            lambda: self._points_done(request),
            file_id=request.file_id,
            view=request.view,
            key=("plot-points", request.view, request.y),
        )

    def request_value(self, request: ValueRequest) -> None:
        self._log("request_value", request=request)
        if self._stale(request.view, request.gen):
            return
        self._later(
            "value",
            lambda: self._value_done(request),
            file_id=request.file_id,
            view=request.view,
            key=("plot-value", request.view),
        )

    def request_hist(self, view: ViewKey, ref: ColumnRef, spec: HistSpec) -> None:
        self._log("request_hist", view=view, ref=ref, spec=spec)
        self._start_stats_run(view, "hist", (ref,), spec)

    def request_density(
        self, view: ViewKey, x: ColumnRef | None, y: ColumnRef, spec: DensitySpec
    ) -> None:
        self._log("request_density", view=view, x=x, y=y, spec=spec)
        refs = (y,) if x is None else (x, y)
        self._start_stats_run(view, "density", refs, spec)

    def cancel(self, view: ViewKey) -> None:
        self._log("cancel", view=view)
        self._stop_view(view)

    def export_csv(self, request: CsvRequest, *, label: str) -> None:
        self._log("export_csv", request=request, label=label)
        view = request.view
        old = self._exports.get(view)
        if old is not None:
            self._end_export(old, remove=True)  # one export per view: the new one replaces it
        rows = len(request.columns[0]) if request.columns else 0
        task_id = None
        if self.tasks is not None:
            task_id = self.tasks.add(label, lambda: self.cancel_export(view), show_after_ms=300)
        job = _Export(request, self.generation(view), task_id, rows, request.path + ".tinyh5-part")
        self._exports[view] = job
        self._schedule_export(job)

    def cancel_export(self, view: ViewKey) -> None:
        self._log("cancel_export", view=view)
        job = self._exports.get(view)
        if job is None:
            return
        self._end_export(job, remove=True)
        self.failed.emit(PlotFailed(view, job.gen, "export", CANCELLED))

    def siblings(self, request: SiblingsRequest) -> None:
        self._log("siblings", request=request)
        if self._stale(request.view, request.gen):
            return
        self._later(
            "siblings",
            lambda: self._siblings_done(request),
            file_id=request.file_id,
            view=request.view,
            key=("plot-siblings", request.view),
        )

    def cache_info(self) -> None:
        self._log("cache_info")
        self._later("cache", lambda: self._cache_done("size"), file_id=None, view=None)

    def clear_cache(self) -> None:
        self._log("clear_cache")
        self._later("cache", lambda: self._cache_done("clear"), file_id=None, view=None)

    def set_cache_cap(self, cap: int) -> None:
        self._log("set_cache_cap", cap=cap)
        if cap < 0:
            raise ValueError(f"the cache cap must not be negative, not {cap}")
        self.cache_cap = int(cap)

    def end_raise(self, view: ViewKey) -> None:
        self._log("end_raise", view=view)
        rec = self._files.get(self._view_file.get(view, -1))
        if rec is None or rec.handle is None:
            return
        for (file_id, ref), _ in list(self._sources.items()):
            if file_id == rec.file_id:
                rec.handle.release_raised_cache(normalize_path(ref.path))

    def worker_available(self) -> bool:
        return self._worker_available

    def hold(self) -> contextlib.AbstractContextManager[None]:
        """Logged only: the fake has no I/O thread to hold back."""
        self._log("hold")
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ scheduling
    def _log(self, op: str, **args: Any) -> None:
        self.requests.append(FakePlotRequest(op, args))

    def _later(
        self,
        op: str,
        fn: Callable[[], None],
        *,
        file_id: int | None,
        view: ViewKey | None,
        key: Hashable | None = None,
    ) -> _Scheduled:
        """Schedule ``fn``; a scheduled result with the same ``key`` is dropped (coalescing)."""
        if key is not None:
            self._drop_key(key)
        item = _Scheduled(op, fn, file_id, view, key)
        self._start(item)
        return item

    def _start(self, item: _Scheduled) -> None:
        if self._closed:  # a call after close (a consumer's teardown) delivers nothing
            item.dropped = True
            return
        delay = self.op_delays.get(item.op, self.delay_ms)
        if self.paused:
            self._scheduled.append(item)
            return
        if delay is None:
            self._sync.append(item)
            if self._draining:
                return  # runs after the delivery in progress (no recursion)
            self._draining = True
            try:
                while self._sync:
                    next_item = self._sync.popleft()
                    if not next_item.dropped:
                        self._safe(next_item.fn)
            finally:
                self._draining = False
            return
        self._scheduled.append(item)
        # A context-free single shot holding the fake weakly (as FakeGrid): the fake owns no
        # timer, so a fake freed by a test never deletes a timer that is delivering.
        fake = weakref.ref(self)

        def fire() -> None:
            owner = fake()
            if owner is not None:
                owner._fire(item)

        QTimer.singleShot(max(0, delay), fire)

    def _fire(self, item: _Scheduled) -> None:
        if self.paused:
            return  # waits for deliver()
        try:
            self._scheduled.remove(item)
        except ValueError:
            return
        if not item.dropped:
            self._safe(item.fn)

    def _drop(self, item: _Scheduled) -> None:
        item.dropped = True
        with contextlib.suppress(ValueError):
            self._scheduled.remove(item)

    def _drop_key(self, key: Hashable) -> None:
        for other in [s for s in (*self._scheduled, *self._sync) if s.key == key]:
            self._drop(other)

    def _stop_view(self, view: ViewKey) -> None:
        """Drop every scheduled result of ``view`` but its export, and stop its runs."""
        for item in [s for s in (*self._scheduled, *self._sync) if s.view == view]:
            if item.op != "export":
                self._drop(item)
        for run in [r for r in self._runs if r.view == view]:
            self._end_run(run)

    def _safe(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            log.exception("FakePlot result failed")

    def _injected(self, op: str, subject: object, done: int = 0) -> ErrorInfo | None:
        for failure in self._failures:
            if failure.times <= 0 or failure.op != op or failure.after != done:
                continue
            if failure.match is not None and not failure.match(subject):
                continue
            failure.times -= 1
            return failure.error
        return None

    def _stale(self, view: ViewKey, gen: int) -> bool:
        return self._gens.get(view, 0) != gen

    def _emit_failed(self, view: ViewKey, gen: int, op: str, error: ErrorInfo) -> None:
        if self._stale(view, gen):
            return
        self.failed.emit(PlotFailed(view, gen, op, error))  # type: ignore[arg-type]

    def _emit_update(self, update: PlotUpdate) -> None:
        if not self._stale(update.view, update.gen):
            self.updated.emit(update)

    def _fail_from(
        self, view: ViewKey, gen: int, op: str, exc: BaseException, *, rec: _File | None, path: str
    ) -> None:
        """``failed`` for an exception of a computation: TinyH5 errors as their ErrorInfo,
        anything else logged (a bug in the fake or a misuse fails the test) and reported."""
        if isinstance(exc, _Injected):
            self._emit_failed(view, gen, op, exc.error)
            return
        file_path = rec.path if rec is not None else None
        if not isinstance(exc, TinyH5Error):
            log.error("FakePlot %s of %s failed", op, path, exc_info=exc)
        self._emit_failed(view, gen, op, error_info(exc, file_path=file_path, object_path=path))

    # ------------------------------------------------------------------ files
    def _file(self, file_id: int) -> _File | None:
        """The live file record of ``file_id`` (``None``: unknown or closed)."""
        rec = self._files.get(file_id)
        browse_path = None
        file_path = getattr(self.browse, "file_path", None)
        if file_path is not None:
            browse_path = file_path(file_id)
        if rec is not None:
            if rec.path is None and browse_path is not None:
                rec.path = str(browse_path)
            return rec
        if browse_path is None:
            return None
        rec = self._files[file_id] = _File(file_id, str(browse_path))
        return rec

    def _handle(self, rec: _File) -> LocalH5File:
        if rec.handle is None:
            if rec.path is None:
                raise ObjectNotFoundError("/", detail=f"file {rec.file_id} has no HDF5 file")
            handle = LocalH5File(rec.path, self.budget)
            handle.open()
            rec.handle = handle
        return rec.handle

    def _close_rec(self, rec: _File) -> None:
        if rec.handle is not None:
            if self._slicer is not None:
                self._slicer.invalidate(rec.handle)
            rec.handle.close()
            rec.handle = None
        rec.root_attrs = None

    def _forget_sources(self, file_id: int) -> None:
        for key in [k for k in self._sources if k[0] == file_id]:
            del self._sources[key]

    def _forget_file(self, file_id: int, *, closed: bool) -> None:
        for view, fid in list(self._view_file.items()):
            if fid == file_id:
                self._gens[view] = self._gens.get(view, 0) + 1
                self._stop_view(view)
        for item in [s for s in (*self._scheduled, *self._sync) if s.file_id == file_id]:
            if item.op != "export":
                self._drop(item)
        self._forget_sources(file_id)
        rec = self._files.get(file_id)
        if rec is None:
            return
        self._close_rec(rec)
        if closed and not rec.arrays:
            del self._files[file_id]

    def _on_file_closed(self, event: Any) -> None:
        self.file_closed(int(event.file_id))

    def _on_file_refreshed(self, event: Any) -> None:
        self.file_changed(int(event.file_id))

    def _on_file_state(self, event: Any) -> None:
        if getattr(event, "state", None) in ("changed", "gone"):
            self.file_changed(int(event.file_id))

    # ------------------------------------------------------------------ sources
    def _dataset(self, rec: _File, path: str) -> tuple[NodeInfo, _Array | None]:
        array = rec.arrays.get(normalize_path(path))
        if array is not None:
            return array.info, array
        return self.slicer.info(self._handle(rec), path), None

    def _root_attrs(self, rec: _File) -> dict[str, object]:
        if rec.path is None:
            return {}
        if rec.root_attrs is None:
            listing = list_attrs(self._handle(rec), "/", value_limit=4_096, read_vlen=False)
            rec.root_attrs = {
                a.name: a.value
                for a in listing
                if a.name in CONVENTION_NAMES
                and a.error is None
                and not a.truncated
                and a.value is not None
            }
        return rec.root_attrs

    def _conventions(
        self, rec: _File, info: NodeInfo, array: _Array | None
    ) -> tuple[dict[str, object], frozenset[str], dict[str, object]]:
        if array is not None:
            names = convention_names(info, array.attrs)
            return {k: v for k, v in array.attrs.items() if k in names}, frozenset(), {}
        fixed, vlen = convention_attrs(self._handle(rec), info.path, info)
        return fixed, vlen, self._root_attrs(rec)

    def _source(self, rec: _File, ref: ColumnRef) -> _Source:
        key = (rec.file_id, ref)
        cached = self._sources.get(key)
        if cached is not None:
            return cached
        info, array = self._dataset(rec, ref.path)
        if not info.is_dataset or info.dtype_info is None:
            raise ObjectNotFoundError(ref.path, detail="not a dataset")
        fixed, vlen, root = self._conventions(rec, info, array)
        specs = column_specs(info, fixed, root, pending=vlen)
        spec, reason = self._spec_of(specs, ref)
        if reason is None:
            reason = self._reason(info, ref, spec)
        src = _Source(
            ref,
            info,
            array,
            fixed,
            vlen,
            root,
            specs,
            spec,
            reason,
            0,
            None,
            None,
            None,
            None,
            ref.label(specs),
        )
        if reason is None:
            assert info.shape is not None
            src.n = int(info.shape[ref.axis])
            src.dtype = agg_dtype_for(spec, ref.part)
            src.runs = self._fill_runs(rec, src)
            src.fill = self._fill_value(src)
            src.axis = self._axis(rec, src)
        elif info.shape:
            src.n = int(info.shape[min(ref.axis, len(info.shape) - 1)])
        self._sources[key] = src
        return src

    @staticmethod
    def _spec_of(specs: tuple[ColumnSpec, ...], ref: ColumnRef) -> tuple[ColumnSpec, str | None]:
        for spec in specs:
            if spec.member_path == ref.member:
                return spec, None
        compound = bool(specs) and bool(specs[0].member_path)
        if compound and not ref.member:
            if all(plottable(s) is not None for s in specs):
                return specs[0], _no_fields_text(len(specs))
            raise ObjectNotFoundError(
                ref.path, detail="a compound dataset: name the member to plot"
            )
        wanted = ".".join(ref.member)
        raise ObjectNotFoundError(ref.path, detail=f"no compound member {wanted!r}")

    @staticmethod
    def _reason(info: NodeInfo, ref: ColumnRef, spec: ColumnSpec) -> str | None:
        if info.is_empty or info.shape is None:
            return _NULL_TEXT
        shape = info.shape
        if shape == ():
            return _SCALAR_TEXT
        if len(ref.index) != len(shape):
            raise SelectionError(
                f"'{ref.path}' has {len(shape)} dimensions; the plot gives {len(ref.index)}"
            )
        if math.prod(shape) == 0:
            return _zero_size_text(shape)
        for d, (i, extent) in enumerate(zip(ref.index, shape, strict=True)):
            if d != ref.axis and i >= extent:
                raise SelectionError(f"index {i:,} is beyond dimension {d} of '{ref.path}'")
        if shape[ref.axis] == 1:
            return _ONE_VALUE_TEXT
        kind = plottable(spec)
        return None if kind is None else _kind_text(kind)

    def _fill_runs(self, rec: _File, src: _Source) -> FillRuns | None:
        if src.array is None:
            return self.slicer.fill_runs(
                self._handle(rec), src.info.path, axis=src.ref.axis, index=src.ref.index
            )
        info = src.info
        values = src.array.values
        assert values is not None
        n = src.n
        written = np.array([[0, n]] if n else np.empty((0, 2)), dtype=np.int64).reshape(-1, 2)
        itemsize = max(1, values.dtype.itemsize)
        if info.chunks:
            return FillRuns(
                n,
                written,
                None,
                "chunked",
                int(info.chunks[src.ref.axis]),
                math.prod(info.chunks) * itemsize,
                itemsize,
                False,
            )
        return FillRuns(n, written, None, "contiguous", 0, 0, itemsize, False)

    @staticmethod
    def _fill_value(src: _Source) -> object | None:
        runs = src.runs
        if runs is None or runs.fill is None:
            return None
        leaf: Any = runs.fill
        try:
            for name in src.ref.member:
                leaf = leaf[name]
            value: object = numeric_block(np.asarray(leaf).reshape(1), src.spec, src.ref.part)[0]
        except (TypeError, ValueError, KeyError, IndexError):
            return None
        return value

    def _axis(self, rec: _File, src: _Source) -> AxisSpec:
        axis = axis_for(src.spec, src.ref.part, name=src.label)
        if axis.kind not in ("time", "duration"):
            return axis
        origin = self._first_finite(rec, src)
        if origin is None:
            return axis
        return axis_for(src.spec, src.ref.part, origin=origin, name=src.label)

    def _first_finite(self, rec: _File, src: _Source) -> int | float | None:
        """The first finite aggregation value (a time series' origin), from the first rows
        that hold data; the fill when none is found."""
        budget = _ORIGIN_ROWS
        for a, b in self._data_runs(src, 0, src.n):
            stop = min(b, a + budget)
            agg = self._agg(src, self._read(rec, src, a, stop))
            good = np.flatnonzero(_finite_mask(agg))
            if good.shape[0]:
                value: int | float = agg[int(good[0])].item()
                return value
            budget -= stop - a
            if budget <= 0:
                break
        fill = src.fill
        if fill is not None and bool(_finite_mask(np.asarray([fill]))[0]):
            item: int | float = np.asarray(fill).item()
            return item
        return None

    @staticmethod
    def _data_runs(src: _Source, r0: int, r1: int) -> list[tuple[int, int]]:
        """The runs of ``[r0, r1)`` that may hold data (all of it without fill runs)."""
        runs = src.runs
        if runs is None or src.fill is None:
            return [(r0, r1)] if r1 > r0 else []
        out: list[tuple[int, int]] = []
        for a, b in runs.written.tolist():
            lo, hi = max(a, r0), min(b, r1)
            if hi > lo:
                out.append((lo, hi))
        return out

    @staticmethod
    def _has_data(src: _Source, a: int, b: int) -> bool:
        runs = src.runs
        if runs is None or src.fill is None:
            return True
        return runs.written_rows(a, b) > 0

    @staticmethod
    def _window(src: _Source) -> int:
        """Rows of one scan window: whole chunks of at most SCAN_STEP_BYTES (at least one), or
        SCAN_STEP_BYTES of rows."""
        runs = src.runs
        row_bytes = src.row_bytes
        if runs is not None and runs.layout == "chunked" and runs.chunk_rows > 0:
            rows = runs.chunk_rows
            chunks = max(1, SCAN_STEP_BYTES // max(1, runs.chunk_bytes or rows * row_bytes))
            return rows * chunks
        return max(1, SCAN_STEP_BYTES // row_bytes)

    def _segments(self, sources: Sequence[_Source], r0: int, r1: int) -> list[_Segment]:
        """Rows ``[r0, r1)`` in scan order: fill runs (no source holds data there) whole,
        rows with data in windows aligned to the window size."""
        if r1 <= r0:
            return []
        cuts = {r0, r1}
        window = min(self._window(src) for src in sources)
        for src in sources:
            runs = src.runs
            if runs is None or src.fill is None:
                continue
            for a, b in runs.written.tolist():
                for c in (a, b):
                    if r0 < c < r1:
                        cuts.add(c)
        points = sorted(cuts)
        out: list[_Segment] = []
        for a, b in itertools.pairwise(points):
            if not any(self._has_data(src, a, b) for src in sources):
                out.append((a, b, True))
                continue
            s = a
            while s < b:
                e = min(b, (s // window + 1) * window)
                out.append((s, e, False))
                s = e
        return out

    def _decode(self, src: _Source, r0: int, r1: int) -> int:
        """Decoded bytes a read of rows ``[r0, r1)`` costs (chunks in range × chunk bytes,
        written chunks when listed; else rows × row bytes)."""
        lo, hi = max(0, r0), min(src.n, r1)
        if hi <= lo or not src.ok:
            return 0
        runs = src.runs
        if runs is None:
            return (hi - lo) * src.row_bytes
        if runs.layout == "chunked":
            return runs.written_chunks(lo, hi) * runs.chunk_bytes
        return runs.written_rows(lo, hi) * runs.row_bytes

    def _selection(self, src: _Source, r0: int, r1: int | None) -> _Selection:
        ref = src.ref
        items: list[int | slice] = []
        for d, i in enumerate(ref.index):
            if d == ref.axis:
                items.append(r0 if r1 is None else slice(r0, r1))
            else:
                items.append(i)
        return tuple(items)

    def _read(
        self, rec: _File, src: _Source, r0: int, r1: int, *, allowance: int = 0
    ) -> NDArray[Any]:
        """The stored values of rows ``[r0, r1)`` of the column (a fresh 1-D array)."""
        selection = self._selection(src, r0, r1)
        names = src.ref.member
        if src.array is not None:
            values = src.array.values
            assert values is not None
            data: Any = values[selection]
            for name in names:
                data = data[name]
            return np.array(data)
        request = ReadRequest(
            src.info.path,
            selection=selection,
            fields=(names[0],) if names else None,
            use_cache=False,
            block_axis=src.ref.axis,
            allow_temporary_budget=allowance,
        )
        with self.slicer.read(self._handle(rec), request) as result:
            data = result.array
            for name in names:
                data = data[name]
            return np.array(data)

    def _read_row(self, rec: _File, src: _Source, row: int) -> object:
        if not 0 <= row < src.n:
            raise SelectionError(f"row {row:,} is beyond the {src.n:,} rows of '{src.ref.path}'")
        value: object = self._read(rec, src, row, row + 1)[0]
        return value

    @staticmethod
    def _agg(src: _Source, raw: NDArray[Any]) -> NDArray[Any]:
        return np.ascontiguousarray(numeric_block(raw, src.spec, src.ref.part))

    def _coords(self, src: _Source, agg: NDArray[Any]) -> NDArray[np.float64]:
        assert src.axis is not None
        return to_coords(agg, src.axis)

    def _y_mapper(self, src: _Source) -> Callable[[NDArray[Any]], NDArray[np.float64]]:
        """``line_points``' ``y_of_values``: the series' plot coordinates."""

        def y_of(values: NDArray[Any]) -> NDArray[np.float64]:
            return self._coords(src, values)

        return y_of

    # ------------------------------------------------------------------ cache
    def _file_identity(self, rec: _File) -> tuple[object, ...]:
        if rec.path is None:
            return ("array", rec.file_id)
        key = FileKey.from_path(rec.path)
        return (os.path.abspath(rec.path), key.size, key.mtime_ns)

    def _cache_key(self, rec: _File, src: _Source) -> tuple[object, ...]:
        return (*self._file_identity(rec), src.info.path, src.ref.cache_column(), str(src.dtype))

    def _cache_json(self, rec: _File, src: _Source) -> dict[str, object]:
        ident = self._file_identity(rec)
        size, mtime = (ident[1], ident[2]) if rec.path is not None else (0, 0)
        return {
            "path": os.path.abspath(rec.path) if rec.path is not None else f"array:{rec.file_id}",
            "size": size,
            "mtime_ns": mtime,
            "dataset": src.info.path,
            "column": src.ref.cache_column(),
            "dtype": str(src.dtype),
            "shape": list(src.info.shape or ()),
        }

    def _cache_on(self) -> bool:
        return self.cache_dir is not None and self.cache_cap > 0

    def _file_levels(
        self, n: int, dtype: np.dtype[Any], *, cap: int | None = None
    ) -> tuple[int, ...]:
        """Levels a cache file of the column holds: from the finest level whose file (that
        level up to the top) fits a quarter of the cap (3.5)."""
        limit = (self.cache_cap if cap is None else cap) // 4
        top = dec.top_level(n)
        for level in range(1, top + 1):
            total = sum(dec.level_nbytes(n, dtype, lv) for lv in range(level, top + 1))
            if total <= limit:
                return tuple(range(level, top + 1))
        return ()

    def _new_cache_path(self) -> str:
        self._cache_seq += 1
        root = self.cache_dir if self.cache_dir is not None else "fakeplot-cache"
        return posixpath.join(root, f"{self._cache_seq:016x}-fake.pyr")

    def _commit(self, rec: _File, scan: _Scan, i: int) -> _CacheEntry:
        src = scan.sources[i]
        assert src.dtype is not None
        levels: list[dec.PyramidLevel] = []
        for level, deltas in sorted(scan.file_deltas[i].items()):
            buf = dec.LevelBuffer(level, src.n, src.dtype)
            for delta in deltas:
                buf.append(delta)
            levels.append(buf.view())
        mono = scan.monos[i]
        final = scan.cache_finals[i] if i < len(scan.cache_finals) else None
        entry = _CacheEntry(
            final if final is not None else self._new_cache_path(),
            tuple(levels),
            scan.moments[i].result(rows=src.n, exact=True),
            mono.sorted,
            mono.first_break_row,
            sum(lv.nbytes for lv in levels) + 4_096,
        )
        key = self._cache_key(rec, src)
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_by_path.pop(old.path, None)
        self._cache[key] = entry
        self._cache_by_path[entry.path] = entry
        return entry

    def _cache_done(self, op: Literal["size", "clear"]) -> None:
        injected = self._injected("cache", op)
        if injected is not None:
            self.failed.emit(
                PlotFailed(("plot", 0), self.generation(("plot", 0)), "cache", injected)
            )
            return
        nbytes = sum(e.nbytes for e in self._cache.values())
        files = len(self._cache)
        if op == "size":
            self.cacheInfo.emit(CacheInfo(nbytes, files, 0))
            return
        self._cache.clear()
        self._cache_by_path.clear()
        self.cacheInfo.emit(CacheInfo(0, 0, nbytes))

    # ------------------------------------------------------------------ open
    def _open_done(self, request: PlotRequest) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            return
        rec = self._file(request.file_id)
        try:
            injected = self._injected("open", request)
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            opened, sources = self._opened(rec, request)
        except Exception as exc:
            path = request.ys[0].path if request.ys else ""
            self._fail_from(view, gen, "open", exc, rec=rec, path=path)
            return
        assert rec is not None
        self._view_flow[view] = opened.flow
        self._view_x_sorted[view] = opened.monotonic
        self.opened.emit(opened)
        if self._stale(view, gen):
            return
        phases: dict[Flow, _Phase] = {
            "cached": "complete",
            "constant": "complete",
            "io_scan": "scanning",
            "worker_scan": "coarse",
            "coarse_only": "coarse",
        }
        phase = phases[opened.flow]
        if opened.pending:
            self._later(
                "conventions",
                lambda: self._conventions_done(rec, request, sources, opened.pending, phase),
                file_id=request.file_id,
                view=view,
            )
        self._start_open_run(request, opened, sources)

    def _opened(self, rec: _File, request: PlotRequest) -> tuple[PlotOpened, list[_Source]]:
        columns = [*request.ys, *([request.x] if request.x is not None else [])]
        for ref in columns:  # every open resolves its columns again (conventions, origins)
            self._sources.pop((rec.file_id, ref), None)
        sources = [self._source(rec, ref) for ref in columns]
        plottable_sources = [s for s in sources if s.ok]
        n = plottable_sources[0].n if plottable_sources else 0
        for src in plottable_sources:
            if src.n != n:
                raise TinyH5Error(length_text(src.ref.path, src.n, n))
        infos: list[SeriesInfo] = []
        flow = self._flow_of(rec, sources[: len(request.ys)], sources)
        levels: list[tuple[dec.PyramidLevel, ...]] = []
        stats: list[st.ColumnStats | None] = []
        monotonic: Sortedness | None = None
        first_break: int | None = None
        writers: set[str] = set()  # datasets whose scan already writes a cache file (D-1)
        for i, src in enumerate(sources):
            info, lv, sts = self._series_info(rec, request, src, flow)
            if info.cache_final is not None:
                if src.info.path in writers:
                    info = dataclasses.replace(
                        info, cache_key=None, cache_final=None, file_levels=()
                    )
                else:
                    writers.add(src.info.path)
            infos.append(info)
            levels.append(lv)
            stats.append(sts)
            if i == len(request.ys) and src.ok and flow in ("cached", "constant"):
                monotonic, first_break = self._known_sortedness(rec, src, flow)
        scales: list[ScaleSpec] = []
        pending: dict[str, set[str]] = {}
        warnings: list[str] = []
        seen: set[str] = set()
        for src in sources:
            path = src.info.path
            if path in seen:
                continue
            seen.add(path)
            if src.vlen:
                pending.setdefault(path, set()).update(src.vlen)
            if src.info.missing_source_count > 0:
                warnings.append(_vds_missing_text(src.info.missing_source_count))
            scales.extend(self._scales(rec, src.info, pending))
        pending_t = tuple((p, tuple(sorted(names))) for p, names in pending.items())
        ys = tuple(infos[: len(request.ys)])
        x = infos[len(request.ys)] if request.x is not None else None
        nbytes = measure_graph_bytes((ys, x, tuple(scales), pending_t, tuple(warnings)))
        opened = PlotOpened(
            request.view,
            request.gen,
            request.file_id,
            ys,
            x,
            n,
            flow,
            tuple(levels),
            tuple(stats),
            monotonic,
            first_break,
            tuple(scales),
            pending_t,
            tuple(warnings),
            self.cache_dir,
            self.cache_cap,
            CACHE_MIN_FREE_BYTES,
            nbytes,
        )
        return opened, sources

    def _flow_of(self, rec: _File, ys: Sequence[_Source], sources: Sequence[_Source]) -> Flow:
        """3.3: A when every plottable column is cached, B when every source is unwritten, C
        when the decode estimate fits the I/O thread, else D (E without the worker)."""
        live = [s for s in sources if s.ok]
        if not any(s.ok for s in ys):
            return "constant"
        if all(self._cache.get(self._cache_key(rec, s)) is not None for s in live):
            return "cached"
        if all(s.runs is not None and s.runs.constant and s.fill is not None for s in live):
            return "constant"
        total = sum(self._decode(s, 0, s.n) for s in live)
        if total <= self.io_scan_max_bytes:
            return "io_scan"
        return "worker_scan" if self._worker_available else "coarse_only"

    def _series_info(
        self, rec: _File, request: PlotRequest, src: _Source, flow: Flow
    ) -> tuple[SeriesInfo, tuple[dec.PyramidLevel, ...], st.ColumnStats | None]:
        if not src.ok or src.dtype is None:
            info = SeriesInfo(
                src.ref, src.spec, axis_or_row(src), src.n, "", None, 0, 1, None, None, None, (),
                src.reason,
            )  # fmt: skip
            return info, (), None
        ui_from = dec.ui_from_level(src.n, src.dtype, request.ui_level_cap)
        cache_path: str | None = None
        cache_key: Mapping[str, object] | None = None
        cache_final: str | None = None
        file_levels: tuple[int, ...] = ()
        levels: tuple[dec.PyramidLevel, ...] = ()
        stats: st.ColumnStats | None = None
        entry = self._cache.get(self._cache_key(rec, src))
        if flow == "cached" and entry is not None:
            cache_path = entry.path
            finest = min(lv.level for lv in entry.levels)
            ui_from = max(ui_from, finest)
            levels = tuple(lv for lv in entry.levels if lv.level >= ui_from)
            stats = entry.stats
        elif flow == "constant":
            levels, stats = self._constant_levels(src, ui_from)
        elif self._cache_on() and flow in ("worker_scan", "coarse_only") and entry is None:
            file_levels = self._file_levels(src.n, src.dtype)
            if file_levels:
                cache_key = self._cache_json(rec, src)
                cache_final = self._new_cache_path()
        info = SeriesInfo(
            src.ref,
            src.spec,
            src.axis if src.axis is not None else axis_or_row(src),
            src.n,
            str(src.dtype),
            src.runs,
            self._decode(src, 0, src.n),
            ui_from,
            cache_path,
            cache_key,
            cache_final,
            file_levels,
            None,
        )
        return info, levels, stats

    @staticmethod
    def _constant_levels(
        src: _Source, ui_from: int
    ) -> tuple[tuple[dec.PyramidLevel, ...], st.ColumnStats]:
        assert src.dtype is not None
        builder = dec.PyramidBuilder(src.n, src.dtype, emit_from=ui_from)
        builder.feed_constant(src.n, src.fill)
        builder.finish()
        moments = st.Moments()
        moments.update_constant(src.n, src.fill)
        return builder.take_deltas(), moments.result(rows=src.n, exact=True)

    def _known_sortedness(
        self, rec: _File, src: _Source, flow: Flow
    ) -> tuple[Sortedness | None, int | None]:
        if flow == "cached":
            entry = self._cache.get(self._cache_key(rec, src))
            if entry is None:
                return None, None
            return entry.monotonic, entry.first_break_row
        check = st.MonotonicCheck()
        check.update_constant(src.n, src.fill, 0)
        return check.sorted, check.first_break_row

    def _scales(self, rec: _File, info: NodeInfo, pending: dict[str, set[str]]) -> list[ScaleSpec]:
        out: list[ScaleSpec] = []
        shape = info.shape
        if shape is None or rec.path is None:
            return out
        for d, refs in enumerate(info.dim_scales):
            if d >= len(shape) or len(refs) != 1 or refs[0].path is None:
                continue
            ref = refs[0]
            assert ref.path is not None
            try:
                sinfo, _ = self._dataset(rec, ref.path)
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error:
                continue
            if not sinfo.is_dataset or sinfo.shape != (shape[d],):
                continue
            phantom = ref.name.startswith(PHANTOM_SCALE_PREFIX)
            column: ColumnSpec | None = None
            if not phantom:
                fixed, vlen = convention_attrs(self._handle(rec), sinfo.path, sinfo)
                if vlen:
                    pending.setdefault(sinfo.path, set()).update(vlen)
                column = column_specs(sinfo, fixed, {}, pending=vlen)[0]
            name = sinfo.name if phantom else ref.name
            out.append(ScaleSpec(d, sinfo.path, name, shape[d], phantom, column))
        return out

    def _conventions_done(
        self,
        rec: _File,
        request: PlotRequest,
        sources: list[_Source],
        pending: tuple[tuple[str, tuple[str, ...]], ...],
        phase: _Phase,
    ) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            return
        wanted = [(path, name) for path, names in pending for name in names]
        values: dict[str, dict[str, object]] = {}
        failed = not self._worker_available or self._injected("conventions", pending) is not None
        if not failed:
            try:
                answers = read_conventions(self._handle(rec), self.budget, wanted)
            except TinyH5Error:
                failed = True
            else:
                for path, name, text, error in answers:
                    values.setdefault(path, {})[name] = None if error is not None else text
        specs: list[ColumnSpec] = []
        for src in sources:
            attrs: dict[str, object] = dict(src.fixed)
            pending_names: frozenset[str] = frozenset()
            if not failed:
                attrs.update(
                    {k: v for k, v in values.get(src.info.path, {}).items() if v is not None}
                )
            rebuilt = column_specs(src.info, attrs, src.root, pending=pending_names)
            spec = next((s for s in rebuilt if s.member_path == src.spec.member_path), src.spec)
            specs.append(spec)
            src.fixed = attrs
            src.vlen = frozenset()
            src.specs = rebuilt
            if src.ok and plottable(spec) is None:
                src.spec = spec
                src.label = src.ref.label(rebuilt)
                src.axis = self._axis(rec, src)
        self._emit_update(PlotUpdate(view, gen, None, None, None, tuple(specs), phase))

    # ------------------------------------------------------------------ runs (scans)
    @staticmethod
    def _is_worker_run(run: _Run) -> bool:
        """The run still has work in the worker (a histogram, a density or a worker scan)."""
        if run.op != "scan":
            return True
        return any(s.worker for s in run.scans[run.index :])

    def _end_run(self, run: _Run) -> None:
        run.done = True
        if run.item is not None:
            self._drop(run.item)
            run.item = None
        if run in self._runs:
            self._runs.remove(run)
        if run.task_id is not None and self.tasks is not None:
            self.tasks.finish(run.task_id)
        run.task_id = None

    def _schedule_run(self, run: _Run) -> None:
        op = "coarse" if run.coarse is not None and not run.coarse.done else run.op
        run.item = self._later(op, lambda: self._run_step(run), file_id=run.file_id, view=run.view)

    def _start_open_run(
        self, request: PlotRequest, opened: PlotOpened, sources: list[_Source]
    ) -> None:
        flow = opened.flow
        if flow in ("cached", "constant"):
            return
        live = [(i, s) for i, s in enumerate(sources) if s.ok]
        if not live:
            return
        name = posixpath.basename(sources[0].info.path) or "/"
        run = _Run(request.view, request.gen, request.file_id, "scan", name, request=request)
        if flow in ("worker_scan", "coarse_only"):
            run.coarse = self._plan_coarse(live)
            run.approximate_after_coarse = flow == "coarse_only"
        if flow in ("io_scan", "worker_scan"):
            worker = flow == "worker_scan"
            by_path: dict[str, list[tuple[int, _Source]]] = {}
            for i, src in live:
                by_path.setdefault(src.info.path, []).append((i, src))
            x_index = len(request.ys) if request.x is not None else -1
            for path, group in by_path.items():
                del path
                group_sources = tuple(s for _, s in group)
                roles = tuple("x" if i == x_index else "y" for i, _ in group)
                infos = [opened.x if i == x_index else opened.ys[i] for i, _ in group]
                file_levels = tuple(info.file_levels if info is not None else () for info in infos)
                ui_from = tuple(info.ui_from if info is not None else 1 for info in infos)
                finals = tuple(info.cache_final if info is not None else None for info in infos)
                run.scans.append(
                    self._new_scan(
                        "line",
                        request.view,
                        request.gen,
                        request.file_id,
                        group_sources,
                        roles=roles,
                        worker=worker,
                        ui_from=ui_from,
                        file_levels=file_levels,
                        cache_finals=finals,
                    )
                )
            if worker and self.tasks is not None:
                view = request.view
                run.task_id = self.tasks.add(
                    f"Building plot overview of {name}",
                    lambda: self.stop_scan(view),
                    show_after_ms=300,
                )
        self._runs.append(run)
        self._schedule_run(run)

    def _new_scan(
        self,
        kind: Literal["line", "hist", "density"],
        view: ViewKey,
        gen: int,
        file_id: int,
        sources: tuple[_Source, ...],
        *,
        roles: tuple[str, ...],
        worker: bool,
        ui_from: tuple[int, ...] = (),
        file_levels: tuple[tuple[int, ...], ...] = (),
        cache_finals: tuple[str | None, ...] = (),
        restarted: bool = False,
        record: bool = True,
    ) -> _Scan:
        self._scan_ids += 1
        n = sources[-1].n
        op: Literal["scan", "hist", "density"] = "scan" if kind == "line" else kind
        scan = _Scan(
            kind,
            op,
            view,
            gen,
            file_id,
            sources[-1].info.path,
            tuple(s.ref for s in sources),
            roles,
            sources,
            n,
            worker,
            self._scan_ids,
            self.worker_pid if worker else os.getpid(),
            _refined(self._segments(sources, 0, n), self.scan_parts),
            1,
            ui_from=ui_from or tuple(1 for _ in sources),
            file_levels=file_levels or tuple(() for _ in sources),
            cache_finals=cache_finals or tuple(None for _ in sources),
            restarted=restarted,
            announce=restarted,
        )
        if kind == "line":
            for i, src in enumerate(sources):
                assert src.dtype is not None
                levels = scan.file_levels[i]
                emit_from = min(scan.ui_from[i], levels[0]) if levels else scan.ui_from[i]
                scan.builders.append(dec.PyramidBuilder(n, src.dtype, emit_from=emit_from))
                scan.file_deltas.append({})
                scan.monos.append(st.MonotonicCheck())
        scan.moments = [st.Moments() for _ in sources]
        if record:
            self.scans.append(
                FakePlotScan(
                    kind,
                    view,
                    gen,
                    scan.scan_id,
                    scan.path,
                    scan.refs,
                    roles,
                    worker,
                    scan.pid,
                    restarted,
                    scan.file_levels,
                )
            )
        return scan

    def _run_step(self, run: _Run) -> None:
        """One delivery of a run: a coarse part, ``CoarseDone``, a scan partial or a result."""
        run.item = None
        if run.done or self._stale(run.view, run.gen):
            self._end_run(run)
            return
        rec = self._file(run.file_id)
        try:
            if rec is None:
                raise FileGoneError(f"file {run.file_id}")
            more = self._run_payload(rec, run)
        except _Crash:
            self.crash_worker()
            return
        except Exception as exc:
            # The step's operation fails: a coarse preview's failure leaves the scans to go on,
            # a dataset scan's failure leaves the open's other datasets to go on.
            coarse = run.coarse if run.coarse is not None and not run.coarse.done else None
            scan = run.scans[run.index] if coarse is None and run.index < len(run.scans) else None
            op = "coarse" if coarse is not None else run.op
            path = scan.path if scan is not None else ""
            if not path and run.request is not None:
                path = run.request.ys[0].path
            self._fail_from(run.view, run.gen, op, exc, rec=rec, path=path)
            more = False
            if rec is not None and coarse is not None:
                coarse.done = True
                more = bool(run.scans)
            elif rec is not None and run.op == "scan":
                run.index += 1
                more = run.index < len(run.scans)
        if more and not run.done:
            self._schedule_run(run)
        else:
            self._end_run(run)

    def _run_payload(self, rec: _File, run: _Run) -> bool:
        coarse = run.coarse
        if coarse is not None and not coarse.done:
            return self._coarse_payload(rec, run, coarse)
        if run.index >= len(run.scans):
            return False
        scan = run.scans[run.index]
        injected = self._injected(scan.op, self._fail_subject(scan), scan.partials)
        if injected is not None:
            if injected.kind == WORKER_CRASHED.kind and scan.worker:
                raise _Crash
            # that scan fails; the open's scans of other datasets go on
            self._emit_failed(run.view, run.gen, scan.op, injected)
            run.index += 1
            return run.index < len(run.scans)
        if scan.worker and self._restarts and self._restarts[0] == scan.partials:
            self._restarts.pop(0)
            return self._restart(rec, run, scan)
        finished = self._scan_advance(rec, scan)
        last = run.index == len(run.scans) - 1
        restarted = scan.announce
        scan.announce = False
        if finished:
            result = self._scan_result(rec, scan)
            if result.monotonic is not None:
                self._view_x_sorted[run.view] = result.monotonic
            run.index += 1
            if run.op == "scan":
                phase: _Phase = "complete" if last else "scanning"
            else:
                phase = "complete"
            self._emit_update(
                PlotUpdate(run.view, run.gen, None, None, result, None, phase, restarted)
            )
            self._task_progress(run)
            return not last
        partial = self._scan_partial(scan)
        scan.partials += 1
        self._emit_update(
            PlotUpdate(run.view, run.gen, None, partial, None, None, "scanning", restarted)
        )
        self._task_progress(run)
        return True

    @staticmethod
    def _fail_subject(scan: _Scan) -> object:
        if scan.op == "hist":
            return scan.refs[0]
        if scan.op == "density":
            return (scan.refs[0], scan.refs[1]) if len(scan.refs) == 2 else (None, scan.refs[0])
        return scan.path

    def _restart(self, rec: _File, run: _Run, scan: _Scan) -> bool:
        """``WORKER_RESTARTED``: resubmit once from row 0 (a new scan_id), else crash."""
        if scan.restarted:
            raise _Crash
        old_pid = self.worker_pid
        self.worker_pid += 1
        self.cleanups.append(old_pid)
        fresh = self._new_scan(
            scan.kind,
            scan.view,
            scan.gen,
            scan.file_id,
            tuple(self._source(rec, ref) for ref in scan.refs),
            roles=scan.roles,
            worker=True,
            ui_from=scan.ui_from,
            file_levels=scan.file_levels,
            cache_finals=scan.cache_finals,
            restarted=True,
        )
        fresh.hist_spec, fresh.integer = scan.hist_spec, scan.integer
        fresh.density_spec = scan.density_spec
        if scan.kind == "density":
            fresh.segments = list(scan.segments)
        if scan.kind != "line":
            self._setup_stats_scan(fresh)
        run.scans[run.index] = fresh
        log.info("FakePlot: scan %d answered %s", scan.scan_id, WORKER_RESTARTED.kind)
        return True

    def _task_progress(self, run: _Run) -> None:
        if run.task_id is None or self.tasks is None:
            return
        total = sum(s.n * s.passes for s in run.scans) or 1
        done = 0
        for k, s in enumerate(run.scans):
            if k < run.index:
                done += s.n * s.passes
            elif k == run.index:
                seg_rows = sum(b - a for a, b, _ in s.segments[: s.seg])
                done += (s.pass_no - 1) * s.n + seg_rows
        self.tasks.set_progress(run.task_id, done / total)

    # ------------------------------------------------------------------ coarse preview
    def _plan_coarse(self, live: list[tuple[int, _Source]]) -> _Coarse:
        by_path: dict[str, list[tuple[int, _Source]]] = {}
        for i, src in live:
            by_path.setdefault(src.info.path, []).append((i, src))
        constant: list[_CoarseSpanPlan] = []
        reads: list[list[_CoarseSpanPlan]] = []
        skipped = 0
        total = 0
        for path, group in by_path.items():
            idx = tuple(i for i, _ in group)
            sources = [s for _, s in group]
            first = sources[0]
            n = first.n
            data = self._data_runs(first, 0, n)
            if all(s.fill is not None and s.runs is not None for s in sources):
                pos = 0
                for a, b in [*data, (n, n)]:
                    if a > pos:
                        constant.append(_CoarseSpanPlan(path, idx, pos, a, True))
                    pos = max(pos, b)
            else:
                data = [(0, n)] if n else []
            runs = first.runs
            spans: list[_CoarseSpanPlan] = []
            if runs is not None and runs.layout == "chunked":
                rows = runs.chunk_rows
                too_big = runs.chunk_bytes > COARSE_CHUNK_MAX_BYTES
            else:
                rows = max(1, COARSE_CONTIG_SPAN_BYTES // first.row_bytes)
                too_big = False
            for a, b in data:
                s = a
                while s < b:
                    e = min(b, (s // rows + 1) * rows)
                    if too_big:
                        skipped += 1
                    else:
                        spans.append(_CoarseSpanPlan(path, idx, s, e, False))
                    total += 1
                    s = e
            reads.append([spans[k] for k in spread_order(len(spans))])
        ordered: list[_CoarseSpanPlan] = []
        depth = max((len(r) for r in reads), default=0)
        for k in range(depth):
            ordered.extend(r[k] for r in reads if k < len(r))
        if self.coarse_spans is not None:
            ordered = ordered[: max(0, self.coarse_spans)]
        nparts = max(1, self.coarse_parts)
        parts: list[list[_CoarseSpanPlan]] = [[] for _ in range(nparts)]
        parts[0].extend(constant)
        for k, span in enumerate(ordered):
            parts[(k * nparts) // max(1, len(ordered))].append(span)
        return _Coarse([p for p in parts if p], total, skipped)

    def _coarse_payload(self, rec: _File, run: _Run, coarse: _Coarse) -> bool:
        injected = self._injected("coarse", run.request, coarse.part)
        if injected is not None:
            raise _Injected(injected)  # the preview stops; the scans go on (_run_step)
        if coarse.part < len(coarse.parts):
            plans = coarse.parts[coarse.part]
            coarse.part += 1
            spans: list[CoarseSpan] = []
            rows = 0
            for plan in plans:
                records: list[dec.BucketRecords] = []
                for i in plan.refs:
                    src = self._source_at(rec, run, i)
                    assert src.dtype is not None
                    edges = dec.even_edges(
                        plan.r0, plan.r1, min(plan.r1 - plan.r0, COARSE_SPAN_BUCKETS)
                    )
                    if plan.constant:
                        records.append(dec.const_records(edges, src.fill, src.dtype))
                    else:
                        agg = self._agg(src, self._read(rec, src, plan.r0, plan.r1))
                        records.append(dec.aggregate(agg, plan.r0, edges))
                spans.append(
                    CoarseSpan(
                        plan.path, plan.refs, plan.r0, plan.r1, tuple(records), plan.constant
                    )
                )
                if not plan.constant:
                    rows += plan.r1 - plan.r0
                    coarse.spans_read += 1
            coarse.rows_read += rows
            part = CoarsePart(run.view, run.gen, tuple(spans), rows)
            self._emit_update(PlotUpdate(run.view, run.gen, part, None, None, None, "coarse"))
            return True
        coarse.done = True
        complete = coarse.spans_read + coarse.skipped >= coarse.spans_total
        done = CoarseDone(
            run.view,
            run.gen,
            complete,
            coarse.spans_read,
            coarse.spans_total,
            coarse.rows_read,
            coarse.skipped,
        )
        phase: _Phase = "approximate" if run.approximate_after_coarse else "coarse"
        self._emit_update(PlotUpdate(run.view, run.gen, done, None, None, None, phase))
        return bool(run.scans)

    def _source_at(self, rec: _File, run: _Run, i: int) -> _Source:
        request = run.request
        assert request is not None
        columns = [*request.ys, *([request.x] if request.x is not None else [])]
        return self._source(rec, columns[i])

    # ------------------------------------------------------------------ scans
    def _scan_advance(self, rec: _File, scan: _Scan) -> bool:
        """Feed the next share of the scan's segments (one payload's worth: a pass is cut into
        ``scan_parts`` shares); True when every pass is done. A new pass starts with the share
        after the one that ended the previous pass."""
        total = len(scan.segments)
        if scan.seg >= total and scan.pass_no < scan.passes:
            scan.pass_no += 1
            scan.seg = 0
            scan.part_in_pass = 0
            self._next_pass(scan)
        parts = max(1, min(self.scan_parts, total))
        stop = min(total, -(-(scan.part_in_pass + 1) * total // parts))
        while scan.seg < stop:
            self._feed(rec, scan, scan.segments[scan.seg])
            scan.seg += 1
        scan.part_in_pass += 1
        return scan.seg >= total and scan.pass_no >= scan.passes

    def _feed(self, rec: _File, scan: _Scan, segment: _Segment) -> None:
        a, b, fill = segment
        if scan.kind == "density":
            self._feed_density(rec, scan, a, b)
            return
        # line scans have one pass; a histogram finds its range in pass 1 (or its only pass)
        moments_pass = scan.kind == "line" or scan.pass_no == 1
        for i, src in enumerate(scan.sources):
            if fill:
                value, count = src.fill, b - a
                if scan.kind == "line":
                    builder = scan.builders[i]
                    assert builder is not None
                    builder.feed_constant(count, value)
                    scan.monos[i].update_constant(count, value, a)
                if moments_pass:
                    scan.moments[i].update_constant(count, value)
                if scan.adaptive is not None and count <= _ADAPTIVE_FILL_MAX:
                    scan.adaptive.update(np.full(count, value))  # approximate: big runs skipped
                if isinstance(scan.hist, st.IntHistogram):
                    scan.hist.update_constant(count, int(np.asarray(value).item()))
                elif scan.hist is not None:
                    scan.hist.update_constant(count, float(np.asarray(value).item()))
                continue
            agg = self._agg(src, self._read(rec, src, a, b))
            if scan.kind == "line":
                builder = scan.builders[i]
                assert builder is not None
                builder.feed(agg)
                scan.monos[i].update(agg, a)
            if moments_pass:
                scan.moments[i].update(agg)
            if scan.adaptive is not None:
                scan.adaptive.update(agg)
            if scan.hist is not None:
                scan.hist.update(agg)

    def _split_deltas(self, scan: _Scan, i: int) -> tuple[dec.PyramidLevel, ...]:
        """The builder's new records: the UI's levels (>= ui_from) returned, the cache file's
        levels kept for the commit."""
        builder = scan.builders[i]
        assert builder is not None
        out: list[dec.PyramidLevel] = []
        file_levels = set(scan.file_levels[i])
        for delta in builder.take_deltas():
            if delta.level in file_levels:
                scan.file_deltas[i].setdefault(delta.level, []).append(delta)
            if delta.level >= scan.ui_from[i] and delta.count > 0:
                out.append(delta)
        return tuple(out)

    def _scan_partial(self, scan: _Scan) -> ScanPartial:
        # A histogram's or density's scan carries no deltas at all (``()``, as PlotService
        # sends it): it feeds no level buffer.
        deltas: tuple[tuple[dec.PyramidLevel, ...], ...] = (
            tuple(self._split_deltas(scan, i) for i in range(len(scan.refs)))
            if scan.kind == "line"
            else ()
        )
        rows_done = sum(b - a for a, b, _ in scan.segments[: scan.seg])
        stats = tuple(m.result(rows=scan.n, exact=False) for m in scan.moments)
        sortedness, first_break = self._x_sortedness(scan)
        return ScanPartial(
            scan.view,
            scan.gen,
            scan.path,
            scan.scan_id,
            rows_done,
            scan.n,
            scan.pass_no,
            scan.passes,
            deltas,
            stats,
            sortedness,
            first_break,
            self._hist_snapshot(scan),
            self._density_snapshot(scan, final=False),
            scan.pid,
        )

    @staticmethod
    def _x_sortedness(scan: _Scan) -> tuple[Sortedness | None, int | None]:
        """The X column's sortedness so far (``None`` when the scan holds no X)."""
        for role, check in zip(scan.roles, scan.monos, strict=False):
            if role == "x":
                return check.sorted, check.first_break_row
        return None, None

    def _scan_result(self, rec: _File, scan: _Scan) -> ScanResult:
        deltas: list[tuple[dec.PyramidLevel, ...]] = []
        cache_path: str | None = None
        for i in range(len(scan.refs)):
            if scan.kind != "line":
                continue  # no deltas at all (as PlotService sends a stats scan's result)
            builder = scan.builders[i]
            assert builder is not None
            builder.finish()
            deltas.append(self._split_deltas(scan, i))
        if scan.kind == "line" and scan.worker and self._cache_on():
            for i in range(len(scan.refs)):
                if scan.file_levels[i]:
                    entry = self._commit(rec, scan, i)
                    if cache_path is None:
                        cache_path = entry.path
        sortedness, first_break = self._x_sortedness(scan)
        return ScanResult(
            scan.view,
            scan.gen,
            scan.path,
            scan.scan_id,
            tuple(deltas),
            tuple(m.result(rows=scan.n, exact=True) for m in scan.moments),
            sortedness,
            first_break,
            self._hist_snapshot(scan),
            self._density_snapshot(scan, final=True),
            cache_path,
            scan.n,
            (time.perf_counter() - scan.t0) * 1e3,
        )

    # ------------------------------------------------------------------ histograms, densities
    def _start_stats_run(
        self,
        view: ViewKey,
        op: Literal["hist", "density"],
        refs: tuple[ColumnRef, ...],
        spec: object,
    ) -> None:
        gen = self.generation(view)
        for run in [r for r in self._runs if r.view == view and r.op in ("hist", "density")]:
            self._end_run(run)  # a new histogram or density replaces the earlier one
        file_id = self._view_file.get(view)
        if not self._worker_available:
            self._later(
                op,
                lambda: self._emit_failed(view, gen, op, WORKER_UNAVAILABLE),
                file_id=file_id,
                view=view,
            )
            return
        rec = self._file(file_id) if file_id is not None else None
        try:
            if rec is None:
                raise FileGoneError(f"file {file_id}")
            sources = tuple(self._source(rec, ref) for ref in refs)
            for src in sources:
                if not src.ok:
                    raise SelectionError(src.reason or "the column cannot be plotted")
            n = sources[-1].n
            for src in sources:
                if src.n != n:
                    raise TinyH5Error(length_text(src.ref.path, src.n, n))
            if op == "density" and n > FAKE_ROWS_MAX:
                raise SelectionError(
                    f"FakePlot computes densities of at most {FAKE_ROWS_MAX:,} rows"
                )
            roles = ("y",) if len(sources) == 1 else ("x", "y")
            scan = self._new_scan(op, view, gen, rec.file_id, sources, roles=roles, worker=True)
            if op == "hist":
                assert isinstance(spec, HistSpec)
                scan.hist_spec = spec
                dtype = sources[0].dtype
                scan.integer = bool(spec.integer) and dtype is not None and dtype.kind in "biu"
            else:
                assert isinstance(spec, DensitySpec)
                scan.density_spec = spec
                # densities read every row (fill rows too) in bounded windows
                step = _DENSITY_WINDOW
                windows = [(a, min(n, a + step), False) for a in range(0, n, step)]
                scan.segments = _refined(windows, self.scan_parts)
            self._setup_stats_scan(scan)
        except Exception as exc:
            path = refs[-1].path
            failure_rec = rec
            self._later(
                op,
                functools.partial(self._fail_from, view, gen, op, exc, rec=failure_rec, path=path),
                file_id=file_id,
                view=view,
            )
            return
        name = sources[-1].label
        label = f"Computing {'histogram' if op == 'hist' else 'density'} of {name}"
        run = _Run(view, gen, rec.file_id, op, name, scans=[scan])
        if self.tasks is not None:
            run.task_id = self.tasks.add(label, lambda: self.stop_scan(view), show_after_ms=300)
        self._runs.append(run)
        self._schedule_run(run)

    def _setup_stats_scan(self, scan: _Scan) -> None:
        """The passes of a histogram or density scan: pass 1 finds an unknown range."""
        if scan.kind == "hist":
            spec = scan.hist_spec
            assert spec is not None
            if spec.lo is None or spec.hi is None:
                scan.passes = 2
                if not scan.integer:
                    scan.adaptive = st.AdaptiveHistogram()
            else:
                scan.passes = 1
                scan.hist = self._make_hist(scan, spec.lo, spec.hi)
            return
        dspec = scan.density_spec
        assert dspec is not None
        scan.xy_range = [[math.inf, -math.inf], [math.inf, -math.inf]]
        if dspec.x_range is None or dspec.y_range is None:
            scan.passes = 2
        else:
            scan.passes = 1
            self._make_density(scan)

    def _make_hist(
        self, scan: _Scan, lo: float | int | None, hi: float | int | None
    ) -> st.FixedHistogram | st.IntHistogram:
        if scan.integer:
            if lo is None or hi is None:
                return st.IntHistogram(0, 0)
            return st.IntHistogram(int(lo), int(hi))
        if lo is None or hi is None:
            return st.FixedHistogram(0.0, 1.0)
        return st.FixedHistogram(float(lo), float(hi))

    def _make_density(self, scan: _Scan) -> None:
        dspec = scan.density_spec
        assert dspec is not None
        found = []
        for lo, hi in scan.xy_range:
            found.append((lo, hi) if lo <= hi else (0.0, 1.0))
        x_range = dspec.x_range if dspec.x_range is not None else found[0]
        y_range = dspec.y_range if dspec.y_range is not None else found[1]
        scan.density = st.Density2D(
            x_range, y_range, dspec.nx, dspec.ny, log_x=dspec.log_x, log_y=dspec.log_y
        )

    def _next_pass(self, scan: _Scan) -> None:
        if scan.kind == "hist":
            moments = scan.moments[0]
            scan.hist = self._make_hist(scan, moments.vmin, moments.vmax)
        elif scan.kind == "density":
            self._make_density(scan)

    def _feed_density(self, rec: _File, scan: _Scan, a: int, b: int) -> None:
        dspec = scan.density_spec
        assert dspec is not None
        # Density bins are in aggregation units, as plot_scan's (wave 2-0 D-3): an int64 NAT
        # is NaN; only time and duration columns differ from plot coordinates.
        coords: list[NDArray[np.float64]] = []
        if len(scan.sources) == 1:
            coords.append(np.arange(a, b, dtype=np.float64))
        for i, src in enumerate(scan.sources):
            agg = self._agg(src, self._read(rec, src, a, b))
            if scan.pass_no == 1:
                scan.moments[i].update(agg)
            values = agg.astype(np.float64)
            if agg.dtype == np.dtype(np.int64):
                values[agg == dec.NAT] = np.nan
            coords.append(values)
        if scan.density is not None:
            scan.density.update(coords[0], coords[1])
            return
        for k, (c, log) in enumerate(((coords[0], dspec.log_x), (coords[1], dspec.log_y))):
            good = c[np.isfinite(c)]
            if log:
                good = np.log10(good[good > 0])
            if good.shape[0]:
                scan.xy_range[k][0] = min(scan.xy_range[k][0], float(good.min()))
                scan.xy_range[k][1] = max(scan.xy_range[k][1], float(good.max()))

    @staticmethod
    def _hist_snapshot(scan: _Scan) -> HistSnapshot | None:
        if scan.kind != "hist":
            return None
        moments = scan.moments[0]
        n_inf = moments.n_posinf + moments.n_neginf
        hist = scan.hist
        if hist is None:
            if scan.adaptive is None or moments.vmin is None or moments.vmax is None:
                return None
            lo, hi = float(moments.vmin), float(moments.vmax)
            _, counts = scan.adaptive.rebin(lo, hi, st.FINE_BINS)
            return HistSnapshot(
                np.rint(counts).astype(np.int64), lo, hi, False, 0, moments.n, moments.n_nan,
                n_inf, 0, 0, False,
            )  # fmt: skip
        integer = isinstance(hist, st.IntHistogram)
        return HistSnapshot(
            hist.counts.copy(),
            hist.lo,
            hist.hi,
            integer,
            hist.width if isinstance(hist, st.IntHistogram) else 0,
            moments.n,
            moments.n_nan,
            n_inf,
            hist.below,
            hist.above,
            True,
        )

    def _density_snapshot(self, scan: _Scan, *, final: bool) -> DensitySnapshot | None:
        d = scan.density
        if scan.kind != "density" or d is None:
            return None
        return DensitySnapshot(
            d.snapshot(),
            d.x_range,
            d.y_range,
            d.log_x,
            d.log_y,
            d.n_in,
            d.n_dropped,
            d.n_nonpositive,
            final or scan.pass_no == scan.passes,
        )

    # ------------------------------------------------------------------ views
    def _view_sources(
        self, rec: _File, refs: Sequence[ColumnRef], x: ColumnRef | None
    ) -> tuple[list[_Source], _Source | None]:
        ys = [self._source(rec, ref) for ref in refs]
        xs = self._source(rec, x) if x is not None else None
        for src in [*ys, *([xs] if xs is not None else [])]:
            if not src.ok:
                raise SelectionError(src.reason or "the column cannot be plotted")
        return ys, xs

    def _view_done(self, request: ViewRequest) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            return
        rec = self._file(request.file_id)
        try:
            injected = self._injected("view", request)
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            result, decode = self._io_view(rec, request)
        except Exception as exc:
            self._fail_from(
                view, gen, "view", exc, rec=rec, path=request.refs[0].path if request.refs else ""
            )
            return
        self.viewReady.emit(result)
        if self._stale(view, gen) or result.exact:
            return
        rows = request.i1 - request.i0
        if (
            self._worker_available
            and decode <= self.worker_raw_max_bytes
            and (request.x is None or rows <= dec.RAW_M4_MAX_POINTS)
        ):
            self._later(
                "range",
                lambda: self._range_done(request),
                file_id=request.file_id,
                view=view,
                key=("plot-range", view),
            )

    def _io_view(self, rec: _File, request: ViewRequest) -> tuple[ViewResult, int]:
        ys, xs = self._view_sources(rec, request.refs, request.x)
        n = ys[0].n if ys else 0
        i0, i1 = max(0, request.i0), min(n, request.i1)
        decode = sum(self._decode(s, i0, i1) for s in [*ys, *([xs] if xs is not None else [])])
        base = (
            request.view,
            request.gen,
            request.seq,
            request.x0,
            request.x1,
            request.i0,
            request.i1,
            request.grid,
        )
        if decode <= self.raw_view_max_bytes and i1 - i0 <= dec.RAW_M4_MAX_POINTS:
            points = self._raw_points(rec, request, ys, xs)
            return ViewResult(*base, True, True, 0, points, decode), decode
        dropped: list[str] = []
        entries: list[_CacheEntry] = []
        for k in range(len(ys)):
            path = request.cache_paths[k] if k < len(request.cache_paths) else None
            if path is None:
                continue
            entry = self._cache_by_path.get(path)
            if entry is None:
                dropped.append(path)
            else:
                entries.append(entry)
        if xs is None and len(entries) == len(ys) and ys:
            served = self._served_points(request, ys, entries, n)
            if served is not None:
                points, level = served
                return ViewResult(*base, True, False, level, points, decode, tuple(dropped)), decode
        return ViewResult(*base, False, False, -1, (), decode, tuple(dropped)), decode

    def _served_points(
        self, request: ViewRequest, ys: list[_Source], entries: list[_CacheEntry], n: int
    ) -> tuple[tuple[dec.LinePoints, ...], int] | None:
        edges = dec.pixel_edges(request.x0, request.x1, request.grid, n)
        points: list[dec.LinePoints] = []
        finest: int | None = None
        for k, (src, entry) in enumerate(zip(ys, entries, strict=True)):
            held = request.ui_levels[k] if k < len(request.ui_levels) else dec.top_level(n) + 1
            levels = [lv for lv in entry.levels if lv.level < held]
            if not levels:
                return None
            served = dec.serve(levels, edges, max_records=dec.SERVE_MAX_RECORDS)
            if served.levels:
                finest = min(served.levels) if finest is None else min(finest, *served.levels)
            points.append(dec.line_points(served.records, y_of_values=self._y_mapper(src)))
        return tuple(points), finest if finest is not None else -1

    def _range_done(self, request: ViewRequest) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen) or not self._worker_available:
            return
        rec = self._file(request.file_id)
        try:
            injected = self._injected("range", request)
            if injected is not None:
                if injected.kind == WORKER_CRASHED.kind:
                    self.crash_worker()
                    self._emit_failed(view, gen, "range", WORKER_CRASHED)
                    return
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            ys, xs = self._view_sources(rec, request.refs, request.x)
            n = ys[0].n if ys else 0
            decode = sum(
                self._decode(s, request.i0, min(n, request.i1))
                for s in [*ys, *([xs] if xs is not None else [])]
            )
            points = self._raw_points(rec, request, ys, xs)
        except Exception as exc:
            self._fail_from(
                view, gen, "range", exc, rec=rec, path=request.refs[0].path if request.refs else ""
            )
            return
        self.viewReady.emit(
            ViewResult(
                view, gen, request.seq, request.x0, request.x1, request.i0, request.i1,
                request.grid, True, True, 0, points, decode,
            )
        )  # fmt: skip

    def _raw_points(
        self, rec: _File, request: ViewRequest, ys: list[_Source], xs: _Source | None
    ) -> tuple[dec.LinePoints, ...]:
        """The exact M4 of the view on its pixel grid, per Y."""
        n = ys[0].n if ys else 0
        allowance = request.allow_temporary_budget
        if xs is None:
            edges = dec.pixel_edges(request.x0, request.x1, request.grid, n)
            out: list[dec.LinePoints] = []
            for src in ys:
                assert src.dtype is not None
                acc = dec.M4Accumulator(edges, src.dtype)
                if edges.shape[0] >= 2:
                    for a, b, fill in self._segments([src], int(edges[0]), int(edges[-1])):
                        if fill:
                            acc.feed_constant(a, b - a, src.fill)
                        else:
                            acc.feed(
                                a, self._agg(src, self._read(rec, src, a, b, allowance=allowance))
                            )
                out.append(dec.line_points(acc.result(), y_of_values=self._y_mapper(src)))
            return tuple(out)
        i0, i1 = max(0, request.i0), min(n, request.i1)
        if i1 - i0 > FAKE_ROWS_MAX:
            raise SelectionError(f"FakePlot reads at most {FAKE_ROWS_MAX:,} rows of an X column")
        xc = self._coords(xs, self._agg(xs, self._read(rec, xs, i0, i1, allowance=allowance)))
        sortedness = self._view_x_sorted.get(request.view)
        decreasing: bool | None = None
        if sortedness == "decreasing":
            decreasing = True
        elif sortedness in ("increasing", "constant"):
            decreasing = False
        edges = dec.pixel_edges_by_x(
            xc, i0, request.x0, request.x1, request.grid, decreasing=decreasing
        )
        if decreasing is None:
            good = xc[np.isfinite(xc)]
            decreasing = good.shape[0] >= 2 and bool(good[-1] < good[0])
        bad_x = ~np.isfinite(xc)
        out = []
        for src in ys:
            agg = self._agg(src, self._read(rec, src, i0, i1, allowance=allowance))
            if bool(bad_x.any()):
                if agg.dtype.kind == "f":
                    agg = agg.copy()
                    agg[bad_x] = np.nan
                elif agg.dtype == np.int64:
                    agg = agg.copy()
                    agg[bad_x] = dec.NAT
                else:
                    agg = agg.astype(np.float64)
                    agg[bad_x] = np.nan
            rec_m4 = (
                dec.aggregate(agg, i0, edges)
                if edges.shape[0] >= 2
                else dec.BucketRecords.empty(agg.dtype)
            )

            def x_of_rows(rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
                return xc[rows - i0], np.ones(rows.shape[0], dtype=np.bool_)

            def y_of(values: NDArray[Any], s: _Source = src) -> NDArray[np.float64]:
                if values.dtype != s.dtype:  # an integer Y made float64 by a non-finite X
                    return values.astype(np.float64)
                return self._coords(s, values)

            pts = dec.line_points(rec_m4, x_of_rows=x_of_rows, y_of_values=y_of)
            if decreasing:
                pts = dec.LinePoints(
                    pts.x[::-1].copy(), pts.y[::-1].copy(), pts.rows[::-1].copy(),
                    pts.values[::-1].copy(), pts.x_exact[::-1].copy(),
                )  # fmt: skip
            out.append(pts)
        return tuple(out)

    # ------------------------------------------------------------------ points, values
    def _points_done(self, request: PointsRequest) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            return
        rec = self._file(request.file_id)
        try:
            injected = self._injected("points", request)
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            result = self._points(rec, request)
        except Exception as exc:
            self._fail_from(view, gen, "points", exc, rec=rec, path=request.y.path)
            return
        self.pointsReady.emit(result)

    def _points(self, rec: _File, request: PointsRequest) -> PointsResult:
        ys, xs = self._view_sources(rec, (request.y,), request.x)
        ysrc = ys[0]
        n = ysrc.n
        if n > FAKE_ROWS_MAX:
            raise SelectionError(f"FakePlot reads at most {FAKE_ROWS_MAX:,} scatter rows")
        allowance = request.allow_temporary_budget
        yv = self._read(rec, ysrc, 0, n, allowance=allowance)
        yc = self._coords(ysrc, self._agg(ysrc, yv))
        rows = np.arange(n, dtype=np.int64)
        if xs is None:
            xv: NDArray[Any] = rows.copy()
            xc = rows.astype(np.float64)
        else:
            xv = self._read(rec, xs, 0, n, allowance=allowance)
            xc = self._coords(xs, self._agg(xs, xv))
        finite = np.isfinite(xc) & np.isfinite(yc)
        nonpos = np.zeros(n, dtype=np.bool_)
        if request.log_x:
            nonpos |= finite & (xc <= 0)
        if request.log_y:
            nonpos |= finite & (yc <= 0)
        keep = finite & ~nonpos
        return PointsResult(
            request.view,
            request.gen,
            request.y,
            xc[keep],
            yc[keep],
            rows[keep],
            xv[keep],
            yv[keep],
            int(n - int(finite.sum())),
            int(nonpos.sum()),
        )

    def _value_done(self, request: ValueRequest) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            return
        rec = self._file(request.file_id)
        try:
            injected = self._injected("value", request)
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            ysrc = self._source(rec, request.y)
            y_value = self._read_row(rec, ysrc, request.row)
            x_value: object | None = None
            if request.x is not None:
                x_value = self._read_row(rec, self._source(rec, request.x), request.row)
        except Exception as exc:
            self._fail_from(view, gen, "value", exc, rec=rec, path=request.y.path)
            return
        self.valueReady.emit(ValueResult(view, gen, request.row, request.y, y_value, x_value))

    # ------------------------------------------------------------------ siblings
    def _siblings_done(self, request: SiblingsRequest) -> None:
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            return
        rec = self._file(request.file_id)
        try:
            injected = self._injected("siblings", request)
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            result = self._siblings(rec, request)
        except Exception as exc:
            self._fail_from(view, gen, "siblings", exc, rec=rec, path=request.group)
            return
        self.siblingsReady.emit(result)

    def _siblings(self, rec: _File, request: SiblingsRequest) -> Siblings:
        group = normalize_path(request.group)
        exclude = normalize_path(request.exclude) if request.exclude else ""
        candidates: list[tuple[str, NodeInfo]] = []
        scanned = 0
        truncated = False
        if rec.path is not None:
            handle = self._handle(rec)
            entries = child_entries(handle, group, 0, SIBLING_LINKS_MAX)
            scanned = len(entries.names)
            truncated = not entries.exhausted
            for name, kind in zip(entries.names, entries.kinds, strict=True):
                if kind != ENTRY_DATASET:
                    continue
                path = posixpath.join(group, name)
                try:
                    candidates.append((path, self.slicer.info(handle, path)))
                except (FileChangedError, FileGoneError):
                    raise
                except TinyH5Error:
                    continue
        for path, array in rec.arrays.items():
            if posixpath.dirname(path) == group:
                scanned += 1
                candidates.append((path, array.info))
        found: list[str] = []
        for path, info in candidates:
            if path == exclude or not info.is_dataset or info.dtype_info is None:
                continue
            if info.shape != (request.length,):
                continue
            specs = column_specs(info, {}, {})
            if len(specs) == 1 and not specs[0].member_path and plottable(specs[0]) is None:
                found.append(path)
        return Siblings(request.view, request.gen, tuple(found), scanned, truncated)

    # ------------------------------------------------------------------ CSV export
    def _schedule_export(self, job: _Export) -> None:
        view = job.request.view
        job.item = self._later("export", lambda: self._export_step(job), file_id=None, view=view)

    def _end_export(self, job: _Export, *, remove: bool) -> None:
        view = job.request.view
        if self._exports.get(view) is job:
            del self._exports[view]
        if job.item is not None:
            self._drop(job.item)
            job.item = None
        if job.handle is not None:
            job.handle.close()
            job.handle = None
        if remove:
            with contextlib.suppress(OSError):
                os.remove(job.part)
        if job.task_id is not None and self.tasks is not None:
            self.tasks.finish(job.task_id)
            job.task_id = None

    def _export_step(self, job: _Export) -> None:
        job.item = None
        request = job.request
        view = request.view
        if self._exports.get(view) is not job:
            return
        try:
            injected = self._injected("export", request, job.slices)
            if injected is not None:
                raise _Injected(injected)
            columns = request.columns
            ncols = max(1, len(columns))
            step = max(1, FORMAT_SLICE // ncols)
            if job.handle is None:
                job.handle = open(job.part, "w", encoding="utf-8", newline="")  # noqa: SIM115
                header = list(request.header)
                if request.kind == "points" and len(header) == len(columns):
                    header = ["series", *header]
                csv.writer(job.handle).writerow(header)
            writer = csv.writer(job.handle)
            r0 = job.rows_done
            r1 = min(job.rows_total, r0 + step)
            texts = [
                _csv_texts(c[r0:r1], axis) for c, axis in zip(columns, request.axes, strict=True)
            ]
            for k in range(r1 - r0):
                row = [t[k] for t in texts]
                if request.kind == "points":
                    row = [request.names[int(request.series[r0 + k])], *row]
                writer.writerow(row)
            job.rows_done = r1
            job.slices += 1
        except Exception as exc:
            self._end_export(job, remove=True)
            self._fail_from(view, job.gen, "export", exc, rec=None, path=request.path)
            return
        if job.task_id is not None and self.tasks is not None and job.rows_total:
            self.tasks.set_progress(job.task_id, job.rows_done / job.rows_total)
        if job.rows_done < job.rows_total:
            self.exportProgress.emit(ExportProgress(view, job.rows_done, job.rows_total))
            self._schedule_export(job)
            return
        try:
            assert job.handle is not None
            job.handle.close()
            job.handle = None
            os.replace(job.part, request.path)
            nbytes = os.path.getsize(request.path)
        except OSError as exc:
            self._end_export(job, remove=True)
            self._fail_from(view, job.gen, "export", exc, rec=None, path=request.path)
            return
        self.exportProgress.emit(ExportProgress(view, job.rows_done, job.rows_total))
        self._end_export(job, remove=False)
        self.exportDone.emit(ExportDone(view, request.path, nbytes))


def axis_or_row(src: _Source) -> AxisSpec:
    """The series' axis, or a plain number axis titled with its label when it has none (a
    column that cannot be plotted)."""
    if src.axis is not None:
        return src.axis
    return AxisSpec("number", src.label)

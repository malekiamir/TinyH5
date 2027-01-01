"""``PlotService``: the plot's facade for reads and scans (Milestone 4 contract 4.3; UI thread).

It implements ``PlotPort``: it routes each request to the interactive I/O thread
(``IoService`` + ``plot_jobs``) or to the background worker (``WorkerPort``), keeps the
bookkeeping that makes late results harmless, and emits one result signal per answer, each a
``Signal(object)`` carrying a ``plot_types`` record.

* **Views and generations** (3.11). A plot view ``("plot", v)`` has one generation: the
  ``IoService`` generation of ``("plot", v)``, under which the open, the coarse preview, the
  I/O scans, points and values run. View requests run under ``("plot-view", v)`` (bumped
  together with it), CSV exports under ``("plot-export", v)`` (a bump never touches an export),
  siblings and the cache under ``("plot-aux", v)``. :meth:`PlotService.bump` bumps both plot
  views and cancels the view's worker jobs; :meth:`open` adopts ``request.gen`` (a request of
  an older generation is dropped; a newer one bumps until it is current) and cancels what the
  view still runs. Worker replies are checked here before anything is applied: the view's
  generation unchanged and the file still open in the version the job was made for.
* **Open flows** (3.3). ``job_plot_open`` decides A (``"cached"``), B (``"constant"``), C
  (``"io_scan"``) or D (``"worker_scan"``); D becomes E (``"coarse_only"``) when the worker is
  unavailable. C runs ``job_plot_scan`` per dataset, one after the other, on the I/O thread
  (a partial per slice). D submits ``job_plot_coarse`` and one ``WOp.SCAN`` per dataset
  together (METADATA, ``on_progress``) with the task "Building plot overview of {name}"
  (shown after 300 ms, progress; its Cancel stops the scans and the preview and leaves the
  plot ``"approximate"``). Every ``ScanSpec`` gets a fresh ``scan_id``; the worker's pid is
  recorded at submit.
* **One cache file per dataset scan.** ``plot_scan`` writes the levels of one column of a
  scan (one ``LevelSink``: the column ``ScanSpec.cache_key`` names), so ``job_plot_open``
  gives ``file_levels`` to one missing column per dataset; the ``ScanSpec``'s refs keep the
  plot's order (ys, then x), which the controller maps the deltas by. The shared pass of
  [SC9] is kept, and each reopen of a multi-column plot caches one more column until every
  column hits (flow A).
* **Updates.** ``updated`` carries one ``PlotUpdate`` per coarse part, ``CoarseDone``, scan
  partial, scan result and rebuilt column specs, with the plot's phase: ``"coarse"`` until the
  first scan partial, ``"scanning"``, ``"complete"`` once every scan of the open ended,
  ``"approximate"`` after a stop or flow E's ``CoarseDone``.
* **Views** (3.6 #6-8). ``job_plot_view`` under the key ``("plot-view", view)`` (a newer
  request replaces a queued one); a non-exact or unserved answer to the newest request, with
  the worker available and the range decoding at most ``WORKER_RAW_MAX_BYTES`` over every
  ref, submits ``WOp.M4_RANGE`` (VISIBLE) after cancelling the view's previous one; both
  answers arrive as ``viewReady``.
* **Histograms and densities** (3.5): one ``WOp.SCAN`` (METADATA) per request with its task
  ("Computing histogram of {name}" / "Computing density of {name}"); a new one stops the
  view's earlier one; the known statistics of the series (cache, arithmetic, an earlier scan)
  go into ``known_stats``. Without the worker they fail with ``WorkerUnavailable``.
* **Failures** become ``failed(PlotFailed)``. ``WORKER_RESTARTED`` resubmits the scan once
  with a new ``scan_id`` (its first update carries ``restarted=True``) and removes the old
  process's temporary cache files (``job_plot_cache(op="cleanup", pid=…)``); a second restart
  of that scan is treated as a crash. ``WorkerCrashed`` keeps the plot as it is, emits
  ``failed(op="scan")`` (once per view and process) and removes the temporaries of the pid
  recorded at submit.
* **Files** closed, refreshed, changed or gone (``BrowseService`` signals): every view of the
  file is bumped and its work stopped.
* **The cache folder** (Milestone 5b contract 3.5.3, 4.3.3). :meth:`check_cache_dir` checks a
  folder on the I/O thread (``job_cache_dir_check``, coalesced to the latest path):
  ``cacheDirChecked``. :meth:`set_cache_root` moves the cache: ``job_plot_set_root`` (coalesced
  to the latest root; the I/O context swaps its ``PlotCache`` and closes the old root's
  readers), and once it answered ``job_plot_cache(op="clear_root")`` of every root left since
  (keyed per root, so none is coalesced away; a root chosen again before its clear ran is not
  cleared; ``None`` turns the disk cache off and clears nothing). Left roots are the
  service's *former roots*: a scan result committed into one is
  deleted (``op="drop"``, keyed per path, rule 72) and delivered without its ``cache_path``,
  also when the reply is stale or the scan was cancelled (a worker scan that writes a cache
  file is cancelled with ``keep_reply``, so its final reply always arrives; one that ended
  without a commit has the former root cleared again, ``op="clear_root"``, so a folder left
  empty goes too: :meth:`PlotService._settle_former`); a
  worker scan whose spec names one writes into the current root instead
  (``plot_jobs.retarget_spec``); views drop their cache files' paths as after Clear Cache
  (M4's fallback: the next view of a deleted file is served raw or by the worker). A lower cap
  (:meth:`set_cache_cap`) also evicts at once (``op="evict"``). ``cacheInfo`` answers
  ``"size"``, ``"clear"``, ``"evict"``, ``"clear_root"`` and ``"set_root"`` (``CacheInfo.op``);
  drops and cleanups are silent.

Results that need no I/O (a histogram without the worker) are delivered on the next
event-loop pass, never inside the call. Thread: UI (every method, signal and callback).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
import posixpath
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.stats import ColumnStats
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.grid_jobs import job_grid_end_raise
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_cache import CACHE_MIN_SCAN_S, CacheDirCheck
from tinyh5.services.plot_jobs import (
    COARSE_BOX_MS,
    IO_SCAN_MAX_BYTES,
    WORKER_RAW_MAX_BYTES,
    folder_key,
    job_cache_dir_check,
    job_plot_cache,
    job_plot_close,
    job_plot_coarse,
    job_plot_csv,
    job_plot_csv_discard,
    job_plot_open,
    job_plot_points,
    job_plot_scan,
    job_plot_set_cap,
    job_plot_set_root,
    job_plot_siblings,
    job_plot_specs,
    job_plot_value,
    job_plot_view,
    retarget_spec,
    scan_specs,
)
from tinyh5.services.plot_types import (
    DENSITY_SNAPSHOT_MS,
    HIST_SNAPSHOT_MS,
    SCAN_PARTIAL_MS,
    CacheInfo,
    CoarseDone,
    CoarsePart,
    CoarseRequest,
    ColumnRef,
    CsvRequest,
    DensitySpec,
    ExportDone,
    ExportProgress,
    HistSpec,
    PlotFailed,
    PlotOp,
    PlotOpened,
    PlotRequest,
    PlotUpdate,
    PointsRequest,
    PointsResult,
    RangeSpec,
    ScanPartial,
    ScanResult,
    ScanSpec,
    SeriesInfo,
    Siblings,
    SiblingsRequest,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.ports import BrowsePort, WorkerPort
from tinyh5.services.preferences import CACHE_WRITE_TEXT
from tinyh5.services.requests import Outcome, Priority, RequestHandle, ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileOpened
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

__all__ = [
    "CANCELLED",
    "LABEL_CHARS",
    "WORKER_UNAVAILABLE",
    "PlotService",
]

log = logging.getLogger(__name__)

#: Longest job label (the I/O trace ring keeps 4,096 labels, uncharged).
LABEL_CHARS: Final = 120
#: The error of an export stopped by ``cancel_export``.
CANCELLED: Final = plain_error("Cancelled", "The request was cancelled.")
#: What a histogram or density request gets while the worker is down (4.6's designed state).
WORKER_UNAVAILABLE: Final = plain_error(
    "WorkerUnavailable",
    "Background work stopped, so the plot stays approximate.",
    hint="Restart the background worker.",
)
_RESTARTED: Final = "WorkerRestarted"
_CRASHED: Final = "WorkerCrashed"
_UNAVAILABLE: Final = "WorkerUnavailable"
_CANCELLED_KIND: Final = "Cancelled"
#: An open may name a generation at most this far ahead of the view's (it is adopted).
_GEN_ADOPT_MAX: Final = 1_024
#: The view of the cache jobs (never bumped).
_AUX: Final[ViewKey] = ("plot-aux", 0)
#: ``job_plot_cache`` operations whose answer is emitted as ``cacheInfo``.
_ANSWERED_OPS: Final = frozenset({"size", "clear", "evict", "clear_root", "set_root"})

type _Kind = Literal["line", "hist", "density"]
type _Phase = Literal["coarse", "scanning", "complete", "approximate"]


def _label(prefix: str, path: str) -> str:
    """``prefix + path`` of at most :data:`LABEL_CHARS` characters (the path's end kept)."""
    room = LABEL_CHARS - len(prefix)
    if len(path) > room:
        path = "..." + path[-(room - 3) :]
    return prefix + path


def _io_view(kind: str, view: ViewKey) -> ViewKey:
    return (kind, view[1])


def _root_of(root: Path | str | None) -> Path | None:
    """A cache root as a ``Path`` (``None`` kept); ``ValueError`` for a relative one."""
    if root is None:
        return None
    path = Path(root)
    if not path.is_absolute() or "\x00" in str(path):
        raise ValueError(f"a plot cache root is an absolute folder path, not {str(root)!r}")
    return path


def _internal(detail: str) -> ErrorInfo:
    return ErrorInfo(
        kind="InternalError",
        user_message="TinyH5 hit an internal error.",
        hint=None,
        detail=detail,
        technical="",
        internal=True,
    )


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _Scan:
    """One scan of a view: a dataset of the open's overview (``"line"``, I/O thread or
    worker), or a histogram or density (worker)."""

    view: ViewKey
    gen: int
    file_id: int
    file_key: tuple[int, int, int, int]
    spec: ScanSpec
    kind: _Kind
    route: Literal["io", "worker"]
    name: str
    rid: int = 0
    handle: RequestHandle | None = None
    pid: int | None = None
    restarted: bool = False  # resubmitted once after WORKER_RESTARTED
    announce: bool = False  # the next update carries restarted=True
    rows_done: int = 0
    pass_no: int = 1
    passes: int = 1
    done: bool = False

    @property
    def op(self) -> PlotOp:
        return "scan" if self.kind == "line" else self.kind


@dataclass(eq=False)
class _Range:
    request: ViewRequest
    file_key: tuple[int, int, int, int]
    rid: int = 0
    done: bool = False
    restarted: bool = False


@dataclass(eq=False)
class _Export:
    request: CsvRequest
    gen: int
    task_id: int | None
    handle: RequestHandle | None = None


@dataclass(eq=False)
class _View:
    """What the service holds for one plot view."""

    view: ViewKey
    file_id: int = -1
    file_key: tuple[int, int, int, int] = (0, 0, 0, 0)
    gen: int = -1  # generation of the current open
    request: PlotRequest | None = None
    opened: PlotOpened | None = None
    allowance: int = 0
    open_handle: RequestHandle | None = None
    coarse_handle: RequestHandle | None = None
    coarse_running: bool = False
    specs_handle: RequestHandle | None = None
    value_handle: RequestHandle | None = None
    view_handle: RequestHandle | None = None
    siblings_handle: RequestHandle | None = None
    points: dict[ColumnRef, RequestHandle] = field(default_factory=dict)
    scans: list[_Scan] = field(default_factory=list)  # the open's overview
    io_queue: list[_Scan] = field(default_factory=list)  # flow C datasets not started yet
    stats_scan: _Scan | None = None
    overview_task: int | None = None
    stats_task: int | None = None
    conv_rid: int = 0
    conv_done: bool = True
    scanning: bool = False  # a scan partial or result arrived
    stopped: bool = False  # the overview was stopped (task Cancel) or the worker crashed
    coarse_only: bool = False
    latest_seq: int = -1
    range: _Range | None = None
    stats: dict[ColumnRef, ColumnStats] = field(default_factory=dict)
    stats_key: tuple[int, int, int, int] = (0, 0, 0, 0)
    reported_pids: set[int] = field(default_factory=set)
    cache_paths: set[str] = field(default_factory=set)
    #: a histogram or density asked for before the open answered: started once it did
    deferred: tuple[Literal["hist", "density"], tuple[ColumnRef, ...], Any] | None = None


# ---------------------------------------------------------------------------------- service
class PlotService(QObject):
    """UI-facing facade of plot reads and scans (implements ``PlotPort``). Thread: UI for
    every method, signal and callback."""

    opened = Signal(object)  # PlotOpened
    updated = Signal(object)  # PlotUpdate
    viewReady = Signal(object)  # noqa: N815  ViewResult
    pointsReady = Signal(object)  # noqa: N815  PointsResult
    valueReady = Signal(object)  # noqa: N815  ValueResult
    exportProgress = Signal(object)  # noqa: N815  ExportProgress
    exportDone = Signal(object)  # noqa: N815  ExportDone
    siblingsReady = Signal(object)  # noqa: N815  Siblings
    cacheInfo = Signal(object)  # noqa: N815  CacheInfo
    cacheDirChecked = Signal(object)  # noqa: N815  CacheDirCheck (Milestone 5b)
    failed = Signal(object)  # PlotFailed

    def __init__(  # noqa: PLR0917  (the signature is contract 4.3's)
        self,
        io: IoService,
        worker: WorkerPort,
        browse: BrowsePort,
        tasks: TaskRegistry,
        budget: MemoryBudget,
        settings: Settings,
        parent: QObject | None = None,
        *,
        coarse_box_ms: float = COARSE_BOX_MS,
        io_scan_max_bytes: int = IO_SCAN_MAX_BYTES,
        min_cache_s: float = CACHE_MIN_SCAN_S,
        partial_ms: float = SCAN_PARTIAL_MS,
        cache_root: Path | None = None,
    ) -> None:
        """``cache_root`` (an addition of Milestone 5b): the cache root the I/O context starts
        with (``None``: none), the folder :meth:`set_cache_root` leaves on its first move."""
        super().__init__(parent)
        self._io = io
        self._worker = worker
        self._browse = browse
        self._tasks = tasks
        self._budget = budget
        self._settings = settings
        self._root: Path | None = _root_of(cache_root)
        #: roots left by set_cache_root (key: folder_key), oldest first
        self._former: dict[str, Path] = {}
        #: left roots whose clear_root waits for the latest set_root to answer
        self._to_clear: dict[str, Path] = {}
        #: queued clear_root jobs by root key (cancelled when that root is chosen again)
        self._clears: dict[str, RequestHandle] = {}
        self._coarse_box_ms = float(coarse_box_ms)
        self._io_scan_max = int(io_scan_max_bytes)
        self._min_cache_s = float(min_cache_s)
        self._partial_ms = float(partial_ms)
        self._closed = False
        self._views: dict[ViewKey, _View] = {}
        self._exports: dict[ViewKey, _Export] = {}
        self._scan_ids = 0
        self._cleaned_pids: set[int] = set()
        self._cap: int | None = None
        self._cap_sent = False
        try:
            self._cap = int(settings.cache_cap_bytes())
        except Exception:
            log.exception("reading the plot cache cap failed")
        self._connections: list[tuple[Any, Callable[..., None]]] = []
        for name, slot in (
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_changed),
            ("fileStateChanged", self._on_file_state),
        ):
            self._connect(browse, name, slot)

    def _connect(self, source: object, name: str, slot: Callable[..., None]) -> None:
        signal = getattr(source, name, None)
        if signal is not None:
            signal.connect(slot)
            self._connections.append((signal, slot))

    # ================================================================== PlotPort: generations
    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale and cancel its worker jobs (scans
        included); returns the new generation. CSV exports are not touched."""
        gen = self._io.bump(view)
        self._io.bump(_io_view("plot-view", view))
        st = self._views.get(view)
        if st is not None:
            self._stop(st)
        return gen

    def generation(self, view: ViewKey) -> int:
        """The view's current generation (tests and the controller's checks)."""
        return self._io.generation(view)

    def cancel(self, view: ViewKey) -> None:
        """Stop every request and worker job of ``view`` (scans included, 7 #3) and close the
        readers of its cache files; nothing more is delivered for them. A CSV export is not
        touched."""
        st = self._views.get(view)
        if st is None or self._closed:
            return
        self._stop(st)
        self._close_readers(st)

    def worker_available(self) -> bool:
        """Whether the background worker can take scans (flow E and the histogram and density
        state of 4.6 otherwise)."""
        return bool(self._worker.available)

    def hold(self) -> contextlib.AbstractContextManager[None]:
        """The I/O thread starts no job, of any view, until the block ends
        (:meth:`IoService.hold`)."""
        return self._io.hold()

    # ================================================================== PlotPort: open
    def open(self, request: PlotRequest) -> None:
        """Open the plot of ``request`` (``job_plot_open``, VISIBLE, key ``("plot-open",
        view)``), then the flow its ``PlotOpened.flow`` names (module docstring)."""
        if self._closed:
            return
        view = request.view
        current = self._io.generation(view)
        if request.gen < current:
            return  # made for an older generation: dropped unanswered
        if request.gen - current > _GEN_ADOPT_MAX:
            log.warning("plot open of %s for generation %d dropped (now %d)", view, request.gen,
                        current)  # fmt: skip
            return
        while self._io.generation(view) < request.gen:
            self.bump(view)
        st = self._view(view)
        self._stop(st)
        opened_file = self._file(request.file_id)
        if opened_file is None:
            return
        if st.file_key != opened_file.file_key or st.file_id != request.file_id:
            st.stats.clear()
        st.file_id = request.file_id
        st.file_key = opened_file.file_key
        st.stats_key = opened_file.file_key
        st.gen = request.gen
        st.request = request
        st.opened = None
        st.allowance = int(request.allow_temporary_budget)
        st.latest_seq = -1
        self._send_cap()
        path = request.ys[0].path if request.ys else "/"
        st.open_handle = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(job_plot_open, request=request, io_scan_max_bytes=self._io_scan_max),
            functools.partial(self._on_opened, st, request),
            key=("plot-open", view),
            label=_label("plot open ", path),
        )

    # ================================================================== PlotPort: views
    def request_view(self, request: ViewRequest) -> None:
        """The visible range at screen resolution (3.6 #6): ``viewReady``, then for a settled
        non-exact answer the worker's exact one; ``failed(op="view")`` / ``"range"``. A newer
        request of the view replaces a queued one and cancels its refinement."""
        if self._closed:
            return
        view = request.view
        st = self._views.get(view)
        if st is None or request.gen != self._io.generation(view) or request.gen != st.gen:
            return
        if self._file(request.file_id) is None:
            return
        self._drop_range(st)
        st.latest_seq = request.seq
        path = request.refs[0].path if request.refs else "/"
        st.view_handle = self._io.submit(
            Priority.VISIBLE,
            _io_view("plot-view", view),
            functools.partial(job_plot_view, request=request),
            functools.partial(self._on_view, st, request),
            key=("plot-view", view),
            label=_label("plot view ", path),
        )

    def request_points(self, request: PointsRequest) -> None:
        """The raw points of one scatter series (``job_plot_points``, VISIBLE, key
        ``("plot-points", view, y)``): ``pointsReady`` or ``failed(op="points")``."""
        if self._closed:
            return
        view = request.view
        st = self._views.get(view)
        if st is None or request.gen != self._io.generation(view) or request.gen != st.gen:
            return
        if self._file(request.file_id) is None:
            return
        st.points[request.y] = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(job_plot_points, request=request),
            functools.partial(self._on_points, st, request),
            key=("plot-points", view, request.y),
            label=_label("plot points ", request.y.path),
        )

    def request_value(self, request: ValueRequest) -> None:
        """The stored values of one row (``job_plot_value``, VISIBLE, key ``("plot-value",
        view)``): ``valueReady`` or ``failed(op="value")``; a newer request replaces a queued
        one."""
        if self._closed:
            return
        view = request.view
        st = self._views.get(view)
        if st is None or request.gen != self._io.generation(view) or request.gen != st.gen:
            return
        if self._file(request.file_id) is None:
            return
        st.value_handle = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(job_plot_value, request=request),
            functools.partial(self._on_value, st, request),
            key=("plot-value", view),
            label=_label("plot value ", request.y.path),
        )

    # ================================================================== PlotPort: hist, density
    def request_hist(self, view: ViewKey, ref: ColumnRef, spec: HistSpec) -> None:
        """A histogram scan of one series in the worker (module docstring)."""
        self._start_stats(view, "hist", (ref,), spec)

    def request_density(
        self, view: ViewKey, x: ColumnRef | None, y: ColumnRef, spec: DensitySpec
    ) -> None:
        """A density scan of one series (``y`` against ``x``, or against the row index when
        ``x`` is ``None``: the scan then reads ``y`` alone) in the worker."""
        self._start_stats(view, "density", (y,) if x is None else (x, y), spec)

    # ================================================================== PlotPort: export
    def export_csv(self, request: CsvRequest, *, label: str) -> None:
        """Write the plotted data of ``request`` on the I/O thread as a task named ``label``
        (``job_plot_csv``, PREFETCH, ``("plot-export", view)``): ``exportProgress`` then
        ``exportDone``, or ``failed(op="export")``. One export per view: a new one replaces the
        old (whose part file is removed); a bump does not touch it."""
        if self._closed:
            return
        view = request.view
        old = self._exports.get(view)
        if old is not None:
            self._end_export(old, discard=True)
        job = _Export(request, self._io.generation(view), None)
        self._exports[view] = job
        job.task_id = self._tasks.add(
            label, functools.partial(self.cancel_export, view), show_after_ms=300
        )
        job.handle = self._io.submit(
            Priority.PREFETCH,
            _io_view("plot-export", view),
            functools.partial(job_plot_csv, request=request),
            functools.partial(self._on_export, job),
            key=("plot-export", view),
            label=_label("plot export ", request.path),
        )

    def cancel_export(self, view: ViewKey) -> None:
        """Stop the CSV export of ``view``: its part file is removed (on the I/O thread), its
        task finishes and ``failed(op="export")`` with a ``Cancelled`` error is emitted."""
        job = self._exports.get(view)
        if job is None:
            return
        self._end_export(job, discard=True)
        if not self._closed:
            self.failed.emit(PlotFailed(view, job.gen, "export", CANCELLED))

    # ================================================================== PlotPort: aux
    def siblings(self, request: SiblingsRequest) -> None:
        """Equal-length 1-D datasets among the first 1,000 links of ``request.group``
        (``job_plot_siblings``, VISIBLE, ``("plot-aux", view)``): ``siblingsReady`` or
        ``failed(op="siblings")``."""
        if self._closed:
            return
        view = request.view
        if request.gen != self._io.generation(view):
            return
        if self._file(request.file_id) is None:
            return
        st = self._view(view)
        if st.siblings_handle is not None:
            self._io.cancel(st.siblings_handle)
        st.siblings_handle = self._io.submit(
            Priority.VISIBLE,
            _io_view("plot-aux", view),
            functools.partial(job_plot_siblings, request=request),
            functools.partial(self._on_siblings, st, request),
            key=("plot-siblings", view),
            label=_label("plot siblings ", request.group),
        )

    def cache_info(self) -> None:
        """The disk cache's size: ``cacheInfo`` (``freed`` 0) or ``failed(op="cache")``."""
        self._cache_job("size")

    def clear_cache(self) -> None:
        """Delete the cache files (temporaries of live writers kept): ``cacheInfo`` with what
        was freed, or ``failed(op="cache")``."""
        self._cache_job("clear")

    def set_cache_cap(self, cap: int) -> None:
        """The disk cache's cap in bytes (0: no disk cache) for later lookups and scans."""
        cap = int(cap)
        if cap < 0:
            raise ValueError(f"the cache cap must not be negative, not {cap}")
        self._cap = cap
        self._cap_sent = False
        self._send_cap()
        self._cache_job("evict")  # a lower cap frees disk now (5b, 3.5.3)

    # ================================================================== cache folder (5b)
    def check_cache_dir(self, path: str, *, create_parents: bool = True) -> None:
        """Check the folder ``path`` for the plot cache on the I/O thread
        (``job_cache_dir_check``, VISIBLE, coalesced to the latest path): ``cacheDirChecked``
        with its :class:`~tinyh5.services.plot_cache.CacheDirCheck`, whose ``requested`` is
        ``path``. ``create_parents`` (an addition) is false for the start-time check of a stored
        folder (3.5.3); such checks coalesce only with each other, so a folder the user picks
        meanwhile never drops the start-time answer (gate 2, review finding 4)."""
        if self._closed:
            return
        given: object = path  # a caller may hand anything (a stored value, a widget's text)
        text = given if isinstance(given, str) else ""
        self._io.submit(
            Priority.VISIBLE,
            _AUX,
            functools.partial(job_cache_dir_check, path=path, create_parents=create_parents),
            functools.partial(self._on_dir_check, text, create_parents=bool(create_parents)),
            key=("plot-cache-dir-check", bool(create_parents)),
            label=_label("plot cache folder check ", text),
        )

    def set_cache_root(self, root: Path | None) -> None:
        """Move the disk cache to ``root`` (``<folder>/pyramids``) (module docstring):
        ``job_plot_set_root``, then ``job_plot_cache(op="clear_root")`` of the root left, which
        becomes a former root. ``None`` turns the disk cache off (no folder is opened, e.g.
        until the start-time check answers) and clears nothing; a move from ``None`` clears
        nothing either. A root spelled as the current one changes nothing; a former root
        chosen again is no longer former (its clear is cancelled when it has not run).
        ``ValueError`` for a relative path."""
        if self._closed:
            return
        new = _root_of(root)
        old = self._root
        if new is not None and old is not None and folder_key(new) == folder_key(old):
            return
        if new is None and old is None:
            return
        self._root = new
        if new is not None:
            key = folder_key(new)
            self._former.pop(key, None)
            self._to_clear.pop(key, None)
            handle = self._clears.pop(key, None)
            if handle is not None:
                self._io.cancel(handle)
        if old is not None and new is not None:  # a move (turning the cache off clears nothing)
            key = folder_key(old)
            self._former.pop(key, None)
            self._former[key] = old
            self._to_clear[key] = old
        for st in self._views.values():  # M4's Clear Cache fallback for the old root's files
            st.cache_paths.clear()
        self._io.submit(
            Priority.VISIBLE,
            _AUX,
            functools.partial(job_plot_set_root, root=None if new is None else str(new)),
            self._on_set_root,
            key=("plot-set-root",),
            label=_label("plot cache root ", "none" if new is None else str(new)),
        )

    def former_roots(self) -> tuple[Path, ...]:
        """The cache roots :meth:`set_cache_root` left in this session, oldest first (a root
        chosen again is not one)."""
        return tuple(self._former.values())

    def end_raise(self, view: ViewKey) -> None:
        """Drop the temporary memory raise held for ``view`` (Stop Raise): later scans of the
        view carry none, and the raised chunk caches of its datasets are dropped on the I/O
        thread (``job_grid_end_raise``, METADATA)."""
        st = self._views.get(view)
        if st is None or self._closed:
            return
        st.allowance = 0
        request = st.request
        if request is None:
            return
        refs = [*request.ys, *([request.x] if request.x is not None else [])]
        for path in dict.fromkeys(normalize_path(r.path) for r in refs):
            self._io.submit(
                Priority.METADATA,
                _io_view("plot-raise", view),
                functools.partial(job_grid_end_raise, file_id=st.file_id, path=path),
                functools.partial(self._on_side_job, "end raise"),
                label=_label("plot end raise ", path),
            )

    def shutdown(self) -> None:
        """Cancel everything, finish every task, release what is held and disconnect;
        nothing is emitted afterwards. Called first by ``AppServices.shutdown`` (3.11)."""
        if self._closed:
            return
        for st in list(self._views.values()):
            self._stop(st)
        for job in list(self._exports.values()):
            self._end_export(job, discard=True)
        self._closed = True
        for signal, slot in self._connections:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connections.clear()
        self._views.clear()

    # ================================================================== internals: state
    def _view(self, view: ViewKey) -> _View:
        st = self._views.get(view)
        if st is None:
            st = self._views[view] = _View(view)
        return st

    def _file(self, file_id: int) -> FileOpened | None:
        if self._closed:
            return None
        try:
            return self._browse.file_info(file_id)
        except Exception:
            log.exception("asking for file %s failed", file_id)
            return None

    def _current(self, st: _View, gen: int, file_key: tuple[int, int, int, int]) -> bool:
        """``st`` is still the view's state at generation ``gen`` and its file is open in the
        version ``file_key`` names."""
        if self._closed or self._views.get(st.view) is not st:
            return False
        if gen != st.gen or self._io.generation(st.view) != gen:
            return False
        opened = self._file(st.file_id)
        return opened is not None and opened.file_key == file_key

    def _stop(self, st: _View) -> None:
        """Cancel every I/O request and worker job of the view (not its export) and finish
        its tasks."""
        for handle in (
            st.open_handle,
            st.coarse_handle,
            st.specs_handle,
            st.value_handle,
            st.view_handle,
            st.siblings_handle,
            *st.points.values(),
        ):
            if handle is not None:
                self._io.cancel(handle)
        st.open_handle = st.coarse_handle = st.specs_handle = None
        st.value_handle = st.view_handle = st.siblings_handle = None
        st.coarse_running = False
        st.points.clear()
        for scan in [*st.scans, *st.io_queue]:
            self._cancel_scan(scan)
        st.scans.clear()
        st.io_queue.clear()
        if st.stats_scan is not None:
            self._cancel_scan(st.stats_scan)
            st.stats_scan = None
        self._drop_range(st)
        if st.conv_rid and not st.conv_done:
            self._worker_cancel(st.conv_rid)
        st.conv_rid = 0
        st.conv_done = True
        st.deferred = None
        self._finish_task(st, "overview")
        self._finish_task(st, "stats")
        st.scanning = False
        st.stopped = False
        st.coarse_only = False

    def _cancel_scan(self, scan: _Scan) -> None:
        if scan.done:
            return
        scan.done = True
        if scan.handle is not None:
            self._io.cancel(scan.handle)
            scan.handle = None
        if scan.rid:
            # a scan writing a cache file keeps its final reply (rule 72: _settle_former)
            self._worker_cancel(scan.rid, keep_reply=scan.spec.cache_dir is not None)
            scan.rid = 0

    def _worker_cancel(self, rid: int, *, keep_reply: bool = False) -> None:
        try:
            self._worker.cancel(rid, keep_reply=keep_reply)
        except Exception:
            log.exception("cancelling worker request %s failed", rid)

    def _drop_range(self, st: _View) -> None:
        rng = st.range
        st.range = None
        if rng is not None and not rng.done:
            rng.done = True
            if rng.rid:
                self._worker_cancel(rng.rid)

    def _finish_task(self, st: _View, which: Literal["overview", "stats"]) -> None:
        if which == "overview":
            task_id, st.overview_task = st.overview_task, None
        else:
            task_id, st.stats_task = st.stats_task, None
        if task_id is not None:
            self._tasks.finish(task_id)

    def _close_readers(self, st: _View) -> None:
        paths = tuple(sorted(st.cache_paths))
        st.cache_paths.clear()
        if not paths or self._closed:
            return
        self._io.submit(
            Priority.VISIBLE,
            _io_view("plot-aux", st.view),
            functools.partial(job_plot_close, paths=paths),
            functools.partial(self._on_side_job, "close cache readers"),
            label=f"plot close {len(paths)} cache readers",
        )

    def _send_cap(self) -> None:
        if self._cap_sent or self._cap is None or self._closed:
            return
        self._cap_sent = True
        self._io.submit(
            Priority.VISIBLE,
            ("plot-aux", 0),
            functools.partial(job_plot_set_cap, cap=self._cap),
            functools.partial(self._on_side_job, "set cache cap"),
            label=f"plot cache cap {self._cap:,}",
        )

    def _phase(self, st: _View) -> _Phase:
        if st.stopped:
            return "approximate"
        opened = st.opened
        flow = opened.flow if opened is not None else "constant"
        if flow in ("cached", "constant"):
            return "complete"
        if st.coarse_only and not st.coarse_running:
            return "approximate"
        if st.scans and all(s.done for s in st.scans) and not st.io_queue:
            return "complete"
        if st.scanning:
            return "scanning"
        return "coarse" if flow in ("worker_scan", "coarse_only") else "scanning"

    # ================================================================== internals: emission
    def _soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the next event-loop pass (never inside the caller's call)."""

        def run() -> None:
            if self._closed:
                return
            try:
                fn()
            except Exception:
                log.exception("deferred plot result failed")

        QTimer.singleShot(0, self, run)

    def _fail(self, st: _View, gen: int, op: PlotOp, error: ErrorInfo) -> None:
        """Emit ``failed`` (an internal error is logged at ERROR with its traceback first,
        rule 11) unless the view moved on."""
        if self._closed or self._views.get(st.view) is not st or gen != st.gen:
            return
        if error.internal:
            log.error(
                "plot %s of view %s failed with an internal error: %s\n%s",
                op,
                st.view,
                error.detail,
                error.technical,
            )
        self.failed.emit(PlotFailed(st.view, gen, op, error))

    def _update(self, st: _View, **fields: Any) -> None:
        update = PlotUpdate(
            st.view,
            st.gen,
            fields.get("coarse"),
            fields.get("partial"),
            fields.get("result"),
            fields.get("conventions"),
            fields.get("phase", self._phase(st)),
            bool(fields.get("restarted", False)),
        )
        self.updated.emit(update)

    def _on_side_job(self, what: str, out: Outcome) -> None:
        if out.ok or out.error is None:
            return
        if out.error.internal:
            log.error("plot %s failed: %s\n%s", what, out.error.detail, out.error.technical)
        else:
            log.debug("plot %s failed: %s", what, out.error.detail)

    # ================================================================== internals: open
    def _on_opened(self, st: _View, request: PlotRequest, out: Outcome) -> None:
        try:
            if st.open_handle is not None and st.open_handle.rid == out.rid:
                st.open_handle = None
            if not self._current(st, request.gen, st.file_key):
                return
            if not out.ok or not isinstance(out.value, PlotOpened):
                st.deferred = None
                error = out.error if out.error is not None else _internal("open returned nothing")
                self._fail(st, request.gen, "open", error)
                return
            opened = out.value
            if opened.flow == "worker_scan" and not self._worker.available:
                opened = dataclasses.replace(opened, flow="coarse_only")
            # the controller adopts the level arrays; the service keeps the rest only
            st.opened = dataclasses.replace(opened, levels=tuple(() for _ in opened.levels))
            st.coarse_only = opened.flow == "coarse_only"
            infos = self._infos(opened)
            for info, stats in zip(infos, opened.stats, strict=False):
                if stats is not None and info.reason is None:
                    st.stats[info.ref] = stats
            for info in infos:
                if info.cache_path is not None:
                    st.cache_paths.add(info.cache_path)
            self.opened.emit(opened)
            if not self._current(st, request.gen, st.file_key):
                return
            if opened.pending:
                self._conventions(st, opened)
            if opened.flow == "io_scan":
                self._start_io_scans(st, opened)
            elif opened.flow in ("worker_scan", "coarse_only"):
                self._start_coarse(st, opened)
                if opened.flow == "worker_scan":
                    self._start_worker_scans(st, opened)
            deferred, st.deferred = st.deferred, None
            if deferred is not None:
                self._start_stats(st.view, deferred[0], deferred[1], deferred[2])
        except Exception:
            log.exception("delivering a plot open failed")

    @staticmethod
    def _infos(opened: PlotOpened) -> list[SeriesInfo]:
        return [*opened.ys, *([opened.x] if opened.x is not None else [])]

    def _next_scan_id(self) -> int:
        self._scan_ids += 1
        return self._scan_ids

    def _dataset_specs(
        self, st: _View, opened: PlotOpened, *, route: Literal["io", "worker"]
    ) -> list[ScanSpec]:
        """One ``ScanSpec`` per source dataset of the open (``plot_jobs.scan_specs``): its
        plottable columns in the plot's order (ys, then x; the controller maps deltas by it),
        the cache fields of the one column a cache file is written for (``plot_scan`` finds it
        by ``cache_key``)."""
        return scan_specs(
            opened,
            view=st.view,
            gen=st.gen,
            next_id=self._next_scan_id,
            route=route,
            min_cache_s=self._min_cache_s,
            partial_ms=self._partial_ms,
            allowance=st.allowance,
        )

    def _name(self, opened: PlotOpened) -> str:
        for info in self._infos(opened):
            if info.reason is None:
                path = normalize_path(info.ref.path)
                return posixpath.basename(path) or "/"
        return "/"

    def _start_io_scans(self, st: _View, opened: PlotOpened) -> None:
        name = self._name(opened)
        for spec in self._dataset_specs(st, opened, route="io"):
            scan = _Scan(st.view, st.gen, st.file_id, st.file_key, spec, "line", "io", name)
            scan.passes = 1
            st.scans.append(scan)
            st.io_queue.append(scan)
        self._next_io_scan(st)

    def _next_io_scan(self, st: _View) -> None:
        if not st.io_queue or self._closed:
            return
        scan = st.io_queue.pop(0)
        scan.handle = self._io.submit(
            Priority.VISIBLE,
            st.view,
            functools.partial(job_plot_scan, spec=scan.spec, file_id=st.file_id),
            functools.partial(self._on_scan_io, st, scan),
            key=("plot-scan", st.view),
            label=_label("plot scan ", scan.spec.path),
        )

    def _start_coarse(self, st: _View, opened: PlotOpened) -> None:
        refs = tuple(info.ref for info in self._infos(opened))
        request = CoarseRequest(st.view, st.gen, st.file_id, refs, opened.n, self._coarse_box_ms)
        st.coarse_running = True
        st.coarse_handle = self._io.submit(
            Priority.VISIBLE,
            st.view,
            functools.partial(job_plot_coarse, request=request),
            functools.partial(self._on_coarse, st, st.gen),
            key=("plot-coarse", st.view),
            label=_label("plot coarse ", refs[0].path if refs else "/"),
        )

    def _start_worker_scans(self, st: _View, opened: PlotOpened) -> None:
        name = self._name(opened)
        specs = self._dataset_specs(st, opened, route="worker")
        if not specs:
            return
        view = st.view
        st.overview_task = self._tasks.add(
            f"Building plot overview of {name}",
            functools.partial(self._stop_overview, view, st.gen),
            show_after_ms=300,
        )
        for spec in specs:
            scan = _Scan(st.view, st.gen, st.file_id, st.file_key, spec, "line", "worker", name)
            st.scans.append(scan)
            self._submit_worker_scan(st, scan, Priority.METADATA)

    def _submit_worker_scan(self, st: _View, scan: _Scan, priority: Priority) -> None:
        opened_file = self._file(st.file_id)
        if opened_file is None or opened_file.file_key != scan.file_key:
            scan.done = True
            return
        spec = scan.spec
        if spec.cache_dir is not None and self._is_former(spec.cache_dir):
            scan.spec = retarget_spec(spec, self._root)  # the folder moved since the open
        scan.pid = self._worker.pid
        try:
            rid = self._worker.submit(
                WOp.SCAN,
                file_path=opened_file.path,
                file_key=opened_file.file_key,
                swmr=opened_file.is_swmr,
                spec=scan.spec,
                priority=priority,
                on_reply=functools.partial(self._on_scan_reply, st, scan),
                on_progress=functools.partial(self._on_scan_progress, st, scan),
            )
        except Exception:
            log.exception("submitting a plot scan to the worker failed")
            scan.done = True
            error = _internal("submitting a plot scan to the worker failed")
            self._soon(lambda: self._fail(st, scan.gen, scan.op, error))
            return
        if not scan.done:
            scan.rid = int(rid)

    def _stop_overview(self, view: ViewKey, gen: int) -> None:
        """The overview task's Cancel: the view's scans and preview stop, the plot stays as
        far as it got (``updated(phase="approximate")``); views are still refined."""
        try:
            st = self._views.get(view)
            if st is None or st.gen != gen or self._closed:
                return
            st.overview_task = None
            if st.coarse_handle is not None:
                self._io.cancel(st.coarse_handle)
                st.coarse_handle = None
            st.coarse_running = False
            for scan in [*st.scans, *st.io_queue]:
                self._cancel_scan(scan)
            st.io_queue.clear()
            st.stopped = True
            self._update(st, phase="approximate")
        except Exception:
            log.exception("stopping a plot overview failed")

    # ================================================================== internals: conventions
    def _conventions(self, st: _View, opened: PlotOpened) -> None:
        wanted = tuple(
            dict.fromkeys((path, name) for path, names in opened.pending for name in names)
        )
        opened_file = self._file(st.file_id)
        if not wanted or opened_file is None:
            return
        if not self._worker.available:
            self._rebuild_specs(st, st.gen, tuple((p, n, None) for p, n in wanted))
            return
        st.conv_done = False
        gen = st.gen
        try:
            rid = self._worker.submit(
                WOp.CONVENTIONS,
                file_path=opened_file.path,
                file_key=opened_file.file_key,
                swmr=opened_file.is_swmr,
                paths=tuple(dict.fromkeys(p for p, _ in wanted)),
                names=tuple(dict.fromkeys(n for _, n in wanted)),
                priority=Priority.VISIBLE,
                on_reply=functools.partial(self._on_conventions, st, gen, wanted),
            )
        except Exception:
            log.exception("submitting CONVENTIONS for a plot failed")
            st.conv_done = True
            self._rebuild_specs(st, gen, tuple((p, n, None) for p, n in wanted))
            return
        if not st.conv_done:
            st.conv_rid = int(rid)

    def _on_conventions(
        self, st: _View, gen: int, wanted: tuple[tuple[str, str], ...], reply: WReply
    ) -> None:
        try:
            if st.conv_done:
                return
            st.conv_done = True
            st.conv_rid = 0
            if not self._current(st, gen, st.file_key):
                return
            got: dict[tuple[str, str], str | None] = {}
            if reply.ok and isinstance(reply.value, tuple | list):
                for item in reply.value:
                    try:
                        path, name, text, error = item
                    except (TypeError, ValueError):
                        continue
                    got[(str(path), str(name))] = (
                        None if error is not None or text is None else str(text)
                    )
            values = tuple((p, n, got.get((p, n))) for p, n in wanted)
            self._rebuild_specs(st, gen, values)
        except Exception:
            log.exception("delivering plot conventions failed")

    def _rebuild_specs(
        self, st: _View, gen: int, values: tuple[tuple[str, str, str | None], ...]
    ) -> None:
        opened = st.opened
        if opened is None or self._closed:
            return
        refs = tuple(info.ref for info in self._infos(opened))
        st.specs_handle = self._io.submit(
            Priority.VISIBLE,
            st.view,
            functools.partial(job_plot_specs, file_id=st.file_id, refs=refs, values=values),
            functools.partial(self._on_specs, st, gen),
            label=_label("plot conventions ", refs[0].path if refs else "/"),
        )

    def _on_specs(self, st: _View, gen: int, out: Outcome) -> None:
        try:
            st.specs_handle = None
            if not self._current(st, gen, st.file_key):
                return
            if out.ok and isinstance(out.value, tuple):
                self._update(st, conventions=out.value)
                return
            error = out.error if out.error is not None else _internal("no column specs")
            log.warning("rebuilding the plot's column specs failed: %s", error.detail)
        except Exception:
            log.exception("delivering rebuilt plot column specs failed")

    # ================================================================== internals: coarse
    def _on_coarse(self, st: _View, gen: int, out: Outcome) -> None:
        try:
            if not self._current(st, gen, st.file_key) or not st.coarse_running:
                return
            if not out.partial:
                st.coarse_handle = None
                st.coarse_running = False
            if out.ok and isinstance(out.value, CoarsePart):
                self._update(st, coarse=out.value)
                return
            if out.ok and isinstance(out.value, CoarseDone):
                self._update(st, coarse=out.value)
                return
            if out.partial:
                return
            error = out.error if out.error is not None else _internal("preview returned nothing")
            self._fail(st, gen, "coarse", error)
        except Exception:
            log.exception("delivering a plot preview failed")

    # ================================================================== internals: scans
    def _scan_current(self, st: _View, scan: _Scan) -> bool:
        if scan.done or not self._current(st, scan.gen, scan.file_key):
            return False
        return scan in st.scans or scan is st.stats_scan

    def _on_scan_io(self, st: _View, scan: _Scan, out: Outcome) -> None:
        try:
            if not self._scan_current(st, scan):
                return
            if out.ok and out.partial:
                if isinstance(out.value, ScanPartial):
                    self._partial(st, scan, out.value)
                return
            scan.handle = None
            if out.ok and isinstance(out.value, ScanResult):
                self._result(st, scan, out.value)
            else:
                scan.done = True
                error = out.error if out.error is not None else _internal("scan returned nothing")
                self._fail(st, scan.gen, scan.op, error)
                self._overview_progress(st)
            self._next_io_scan(st)
        except Exception:
            log.exception("delivering a plot scan failed")

    def _on_scan_progress(self, st: _View, scan: _Scan, progress: WProgress) -> None:
        try:
            if not self._scan_current(st, scan):
                return
            if isinstance(progress.value, ScanPartial):
                self._partial(st, scan, progress.value)
        except Exception:
            log.exception("delivering a plot scan's progress failed")

    def _partial(self, st: _View, scan: _Scan, partial: ScanPartial) -> None:
        if partial.scan_id != scan.spec.scan_id:
            return
        scan.rows_done = partial.rows_done
        scan.pass_no = partial.pass_no
        scan.passes = max(1, partial.passes)
        restarted = scan.announce
        scan.announce = False
        if scan.kind == "line":
            st.scanning = True
            self._overview_progress(st)
            self._update(st, partial=partial, restarted=restarted)
        else:
            # A histogram's or density's scan feeds no level buffer: its per-ref empty deltas
            # are dropped, so the controller never takes it for a new line scan (3.7).
            self._stats_progress(st, scan)
            partial = dataclasses.replace(partial, deltas=())
            self._update(st, partial=partial, phase="scanning", restarted=restarted)

    def _result(self, st: _View, scan: _Scan, result: ScanResult) -> None:
        scan.done = True
        scan.rows_done = result.rows_done
        scan.pass_no = scan.passes
        restarted = scan.announce
        scan.announce = False
        if st.stats_key == scan.file_key:
            for ref, stats in zip(scan.spec.refs, result.stats, strict=False):
                if stats.exact:
                    st.stats[ref] = stats
        if result.cache_path is not None and self._is_former(os.path.dirname(result.cache_path)):
            # committed into a folder left meanwhile: dropped by _settle_former (rule 72)
            result = dataclasses.replace(result, cache_path=None)
        if result.cache_path is not None:
            st.cache_paths.add(result.cache_path)
        if scan.kind == "line":
            st.scanning = True
            complete = all(s.done for s in st.scans) and not st.io_queue
            if complete:
                self._finish_task(st, "overview")
                if st.coarse_handle is not None:  # the preview is no longer needed
                    self._io.cancel(st.coarse_handle)
                    st.coarse_handle = None
                st.coarse_running = False
            else:
                self._overview_progress(st)
            self._update(st, result=result, restarted=restarted)
        else:
            if st.stats_scan is scan:
                st.stats_scan = None
            self._finish_task(st, "stats")
            result = dataclasses.replace(result, deltas=())
            self._update(st, result=result, phase="complete", restarted=restarted)

    def _overview_progress(self, st: _View) -> None:
        if st.overview_task is None:
            return
        total = 0.0
        done = 0.0
        for scan in st.scans:
            n = max(1, scan.spec.n) * max(1, scan.passes)
            total += n
            if scan.done:
                done += n
            else:
                done += (scan.pass_no - 1) * max(1, scan.spec.n) + scan.rows_done
        if all(s.done for s in st.scans) and not st.io_queue:
            self._finish_task(st, "overview")
            return
        self._tasks.set_progress(st.overview_task, done / total if total else None)

    def _stats_progress(self, st: _View, scan: _Scan) -> None:
        if st.stats_task is None:
            return
        n = max(1, scan.spec.n)
        frac = ((scan.pass_no - 1) * n + scan.rows_done) / (n * max(1, scan.passes))
        self._tasks.set_progress(st.stats_task, frac)

    def _on_scan_reply(self, st: _View, scan: _Scan, reply: WReply) -> None:
        try:
            self._settle_former(scan.spec, reply)  # before the staleness check (rule 72)
            if not self._scan_current(st, scan):
                scan.rid = 0
                return
            scan.rid = 0
            if reply.ok and isinstance(reply.value, ScanResult):
                if reply.value.scan_id != scan.spec.scan_id:
                    return
                self._result(st, scan, reply.value)
                return
            error = reply.error if reply.error is not None else _internal("no scan result")
            if error.kind == _RESTARTED and not scan.restarted:
                self._resubmit(st, scan)
                return
            scan.done = True
            if error.kind == _RESTARTED:  # a second restart of the same scan: a crash
                error = dataclasses.replace(
                    error,
                    kind=_CRASHED,
                    user_message="The background worker stopped unexpectedly.",
                )
            if error.kind in (_CRASHED, _RESTARTED, _UNAVAILABLE):
                self._crashed(st, scan, error)
                return
            if error.kind == _CANCELLED_KIND:  # the worker closed the file: the view moves on
                if scan is st.stats_scan:
                    st.stats_scan = None
                    self._finish_task(st, "stats")
                self._overview_progress(st)
                return
            if scan is st.stats_scan:
                st.stats_scan = None
                self._finish_task(st, "stats")
            self._fail(st, scan.gen, scan.op, error)
            self._overview_progress(st)
        except Exception:
            log.exception("delivering a plot scan result failed")

    def _resubmit(self, st: _View, scan: _Scan) -> None:
        """``WORKER_RESTARTED``: the scan again from row 0 with a new ``scan_id`` (once), and
        the ended process's temporary files removed."""
        scan.done = True
        self._cleanup(scan.pid)
        self._scan_ids += 1
        spec = dataclasses.replace(scan.spec, scan_id=self._scan_ids)
        fresh = _Scan(
            scan.view,
            scan.gen,
            scan.file_id,
            scan.file_key,
            spec,
            scan.kind,
            scan.route,
            scan.name,
            restarted=True,
            announce=True,
        )
        if scan in st.scans:
            st.scans[st.scans.index(scan)] = fresh
        if st.stats_scan is scan:
            st.stats_scan = fresh
        log.info("plot scan %d answered %s; resubmitted as %d", scan.spec.scan_id, _RESTARTED,
                 spec.scan_id)  # fmt: skip
        priority = Priority.METADATA
        self._submit_worker_scan(st, fresh, priority)

    def _crashed(self, st: _View, scan: _Scan, error: ErrorInfo) -> None:
        """The worker crashed (or became unavailable) during a scan: the plot stays as it is,
        approximate; ``failed`` once per view and process; the process's temporary files
        removed."""
        pid = scan.pid
        self._cleanup(pid)
        if scan is st.stats_scan:
            st.stats_scan = None
            self._finish_task(st, "stats")
            self._fail(st, scan.gen, scan.op, error)
            return
        if all(s.done for s in st.scans):
            self._finish_task(st, "overview")
        else:
            self._overview_progress(st)
        key = -1 if pid is None else pid
        if key in st.reported_pids:
            return
        st.reported_pids.add(key)
        st.stopped = True
        self._fail(st, scan.gen, scan.op, error)

    def _cleanup(self, pid: int | None) -> None:
        """``job_plot_cache(op="cleanup", pid=…)`` once per ended process (3.7)."""
        if pid is None or pid in self._cleaned_pids or self._closed:
            return
        self._cleaned_pids.add(pid)
        self._io.submit(
            Priority.METADATA,
            ("plot-aux", 0),
            functools.partial(job_plot_cache, op="cleanup", pid=pid),
            functools.partial(self._on_side_job, f"cache cleanup of process {pid}"),
            label=f"plot cache cleanup of process {pid}",
        )

    # ================================================================== internals: stats scans
    def _start_stats(
        self,
        view: ViewKey,
        kind: Literal["hist", "density"],
        refs: tuple[ColumnRef, ...],
        spec: HistSpec | DensitySpec,
    ) -> None:
        if self._closed:
            return
        st = self._views.get(view)
        if st is None or st.gen < 0:
            return
        if st.opened is None:
            if st.open_handle is not None:  # the open has not answered yet: start it then
                st.deferred = (kind, refs, spec)
            return
        if st.stats_scan is not None:
            self._cancel_scan(st.stats_scan)
            st.stats_scan = None
        self._finish_task(st, "stats")
        gen = st.gen
        if not self._worker.available:
            self._soon(lambda: self._fail(st, gen, kind, WORKER_UNAVAILABLE))
            return
        opened = st.opened
        infos = {info.ref: info for info in self._infos(opened)}
        y = refs[-1]
        name = y.label([infos[y].column]) if y in infos else y.label()
        known = tuple(st.stats.get(ref) for ref in refs)
        self._scan_ids += 1
        scan_spec = ScanSpec(
            view=view,
            gen=gen,
            scan_id=self._scan_ids,
            path=normalize_path(y.path),
            refs=refs,
            roles=("y",) if len(refs) == 1 else ("x", "y"),
            n=opened.n,
            pyramid=False,
            emit_from=1,
            ui_from=1,
            file_levels=(),
            cache_dir=None,
            cache_cap=0,
            cache_min_free=0,
            cache_final=None,
            cache_key=None,
            min_cache_s=self._min_cache_s,
            hist=spec if isinstance(spec, HistSpec) else None,
            density=spec if isinstance(spec, DensitySpec) else None,
            known_stats=known if any(s is not None for s in known) else (),
            partial_ms=self._partial_ms,
            hist_ms=HIST_SNAPSHOT_MS,
            density_ms=DENSITY_SNAPSHOT_MS,
            allow_temporary_budget=st.allowance,
        )
        scan = _Scan(view, gen, st.file_id, st.file_key, scan_spec, kind, "worker", name)
        st.stats_scan = scan
        label = f"Computing {'histogram' if kind == 'hist' else 'density'} of {name}"
        st.stats_task = self._tasks.add(
            label, functools.partial(self._stop_stats, view, gen), show_after_ms=300
        )
        self._submit_worker_scan(st, scan, Priority.METADATA)

    def _stop_stats(self, view: ViewKey, gen: int) -> None:
        """A histogram's or density's task Cancel: the scan (or its resubmission) stops where
        it got."""
        try:
            st = self._views.get(view)
            if st is None or st.gen != gen or st.stats_scan is None:
                return
            st.stats_task = None
            self._cancel_scan(st.stats_scan)
            st.stats_scan = None
        except Exception:
            log.exception("stopping a plot statistics scan failed")

    # ================================================================== internals: views
    def _on_view(self, st: _View, request: ViewRequest, out: Outcome) -> None:
        try:
            if st.view_handle is not None and st.view_handle.rid == out.rid:
                st.view_handle = None
            if not self._current(st, request.gen, st.file_key):
                return
            if not out.ok or not isinstance(out.value, ViewResult):
                error = out.error if out.error is not None else _internal("view returned nothing")
                self._fail(st, request.gen, "view", error)
                return
            result = out.value
            for path in result.dropped_paths:
                st.cache_paths.discard(path)
            self.viewReady.emit(result)
            if result.exact or not self._current(st, request.gen, st.file_key):
                return
            if request.seq != st.latest_seq or st.view_handle is not None:
                return  # a newer range is pending: the view has not settled
            if not self._worker.available or result.decode_bytes > WORKER_RAW_MAX_BYTES:
                return
            self._refine(st, request)
        except Exception:
            log.exception("delivering a plot view failed")

    def _refine(self, st: _View, request: ViewRequest, *, restarted: bool = False) -> None:
        """The worker's exact M4 of a settled view (3.6 #8), after cancelling the previous."""
        self._drop_range(st)
        opened_file = self._file(st.file_id)
        if opened_file is None:
            return
        spec = RangeSpec(
            request.view,
            request.gen,
            request.seq,
            normalize_path(request.refs[0].path),
            request.refs,
            request.x,
            request.x0,
            request.x1,
            request.i0,
            request.i1,
            request.grid,
            request.allow_temporary_budget,
        )
        rng = _Range(request, opened_file.file_key, restarted=restarted)
        st.range = rng
        try:
            rid = self._worker.submit(
                WOp.M4_RANGE,
                file_path=opened_file.path,
                file_key=opened_file.file_key,
                swmr=opened_file.is_swmr,
                spec=spec,
                priority=Priority.VISIBLE,
                on_reply=functools.partial(self._on_range, st, rng),
            )
        except Exception:
            log.exception("submitting M4_RANGE to the worker failed")
            rng.done = True
            return
        if not rng.done:
            rng.rid = int(rid)

    def _on_range(self, st: _View, rng: _Range, reply: WReply) -> None:
        try:
            if rng.done or st.range is not rng:
                return
            rng.done = True
            rng.rid = 0
            st.range = None
            request = rng.request
            if not self._current(st, request.gen, rng.file_key):
                return
            if reply.ok and isinstance(reply.value, ViewResult):
                self.viewReady.emit(reply.value)
                return
            error = reply.error if reply.error is not None else _internal("no exact view")
            if error.kind == _RESTARTED:
                if not rng.restarted and request.seq == st.latest_seq:
                    self._refine(st, request, restarted=True)
                return
            if error.kind == _CANCELLED_KIND:
                return
            self._fail(st, request.gen, "range", error)
        except Exception:
            log.exception("delivering an exact plot view failed")

    def _on_points(self, st: _View, request: PointsRequest, out: Outcome) -> None:
        try:
            handle = st.points.get(request.y)
            if handle is not None and handle.rid == out.rid:
                del st.points[request.y]
            if not self._current(st, request.gen, st.file_key):
                return
            if out.ok and isinstance(out.value, PointsResult):
                self.pointsReady.emit(out.value)
                return
            error = out.error if out.error is not None else _internal("points returned nothing")
            self._fail(st, request.gen, "points", error)
        except Exception:
            log.exception("delivering plot points failed")

    def _on_value(self, st: _View, request: ValueRequest, out: Outcome) -> None:
        try:
            if st.value_handle is not None and st.value_handle.rid == out.rid:
                st.value_handle = None
            if not self._current(st, request.gen, st.file_key):
                return
            if out.ok and isinstance(out.value, ValueResult):
                self.valueReady.emit(out.value)
                return
            error = out.error if out.error is not None else _internal("value returned nothing")
            self._fail(st, request.gen, "value", error)
        except Exception:
            log.exception("delivering a plot value failed")

    def _on_siblings(self, st: _View, request: SiblingsRequest, out: Outcome) -> None:
        try:
            if st.siblings_handle is not None and st.siblings_handle.rid == out.rid:
                st.siblings_handle = None
            if self._closed or request.gen != self._io.generation(request.view):
                return
            if self._file(request.file_id) is None:
                return
            if out.ok and isinstance(out.value, Siblings):
                self.siblingsReady.emit(out.value)
                return
            error = out.error if out.error is not None else _internal("siblings returned nothing")
            if error.internal:
                log.error("plot siblings failed: %s\n%s", error.detail, error.technical)
            self.failed.emit(PlotFailed(request.view, request.gen, "siblings", error))
        except Exception:
            log.exception("delivering plot siblings failed")

    # ================================================================== internals: export
    def _end_export(self, job: _Export, *, discard: bool) -> None:
        view = job.request.view
        if self._exports.get(view) is job:
            del self._exports[view]
        if job.handle is not None:
            self._io.cancel(job.handle)
            job.handle = None
            if discard and not self._closed:
                self._io.submit(
                    Priority.PREFETCH,
                    _io_view("plot-export-discard", view),
                    functools.partial(job_plot_csv_discard, path=job.request.path),
                    functools.partial(self._on_side_job, "export discard"),
                    label=_label("plot export discard ", job.request.path),
                )
        if job.task_id is not None:
            task_id, job.task_id = job.task_id, None
            self._tasks.finish(task_id)

    def _on_export(self, job: _Export, out: Outcome) -> None:
        try:
            view = job.request.view
            if self._closed or self._exports.get(view) is not job:
                return
            if out.ok and out.partial and isinstance(out.value, ExportProgress):
                progress = out.value
                if job.task_id is not None and progress.rows_total:
                    self._tasks.set_progress(job.task_id, progress.rows_done / progress.rows_total)
                self.exportProgress.emit(progress)
                return
            if out.partial:
                return
            job.handle = None
            self._end_export(job, discard=False)
            if out.ok and isinstance(out.value, ExportDone):
                done = out.value
                total = int(job.request.columns[0].shape[0]) if job.request.columns else 0
                self.exportProgress.emit(ExportProgress(view, total, total))
                self.exportDone.emit(done)
                return
            error = out.error if out.error is not None else _internal("export returned nothing")
            if error.internal and isinstance(error.get("errno"), int):
                # the chosen file could not be written (no space, no permission, folder gone):
                # the panel shows "Could not export …"; not a bug of TinyH5
                log.warning("plot export failed: %s", error.detail)
            elif error.internal:
                log.error("plot export failed: %s\n%s", error.detail, error.technical)
            self.failed.emit(PlotFailed(view, job.gen, "export", error))
        except Exception:
            log.exception("delivering a plot export failed")

    # ================================================================== internals: cache
    def _cache_job(self, op: Literal["size", "clear", "evict"]) -> None:
        if self._closed:
            return
        self._send_cap()
        self._io.submit(
            Priority.VISIBLE,
            _AUX,
            functools.partial(job_plot_cache, op=op),
            functools.partial(self._on_cache, op),
            key=("plot-cache", op),
            label=f"plot cache {op}",
        )

    def _is_former(self, folder: str) -> bool:
        """``folder`` is a former root (and not the current one)."""
        if not self._former:
            return False
        key = folder_key(folder)
        return key in self._former and (self._root is None or key != folder_key(self._root))

    def _drop(self, path: str) -> None:
        """Delete a cache file committed into a former root (``op="drop"``, keyed per path)."""
        if self._closed:
            return
        self._io.submit(
            Priority.METADATA,
            _AUX,
            functools.partial(job_plot_cache, op="drop", path=path),
            functools.partial(self._on_side_job, "drop of a former cache folder's file"),
            key=("plot-cache", "drop", path),
            label=_label("plot cache drop ", path),
        )

    def _settle_former(self, spec: ScanSpec, reply: WReply) -> None:
        """Rule 72 for every ending of a worker scan whose cache folder became a former root,
        stale and cancelled scans included (their final reply is kept, :meth:`_cancel_scan`):
        a commit is dropped (``op="drop"``, which also removes the folder once empty); without
        one (cancelled or failed: the worker aborts its temporary before it replies) the
        folder is cleared again (``op="clear_root"``, keyed per root), so it goes once empty.
        The earlier ``clear_root`` of that folder kept the scan's live temporary."""
        folder = spec.cache_dir
        if folder is None or not self._is_former(folder):
            return
        value = reply.value if reply.ok else None
        path = value.cache_path if isinstance(value, ScanResult) else None
        if path is not None:
            self._drop(path)
        else:
            self._clear_former(folder)

    def _clear_former(self, folder: str) -> None:
        """``job_plot_cache(op="clear_root")`` of the former root ``folder`` again (VISIBLE,
        keyed per root as :meth:`_on_set_root` submits it; cancelled when the root is chosen
        again)."""
        if self._closed:
            return
        key = folder_key(folder)
        self._clears[key] = self._io.submit(
            Priority.VISIBLE,
            _AUX,
            functools.partial(job_plot_cache, op="clear_root", root=folder),
            functools.partial(self._on_cache, "clear_root", key=key),
            key=("plot-cache", "clear_root", key),
            label=_label("plot cache clear ", folder),
        )

    def _on_set_root(self, out: Outcome) -> None:
        """The latest ``job_plot_set_root`` answered: clear every root left since (each keyed
        per root), then report the new folder's size."""
        try:
            if self._closed:
                return
            if not out.ok:
                error = out.error if out.error is not None else _internal("no cache root")
                log.error("moving the plot cache failed: %s\n%s", error.detail, error.technical)
                return
            current = None if self._root is None else folder_key(self._root)
            for key, folder in list(self._to_clear.items()):
                del self._to_clear[key]
                if key == current:
                    continue
                self._clears[key] = self._io.submit(
                    Priority.VISIBLE,
                    _AUX,
                    functools.partial(job_plot_cache, op="clear_root", root=str(folder)),
                    functools.partial(self._on_cache, "clear_root", key=key),
                    key=("plot-cache", "clear_root", key),
                    label=_label("plot cache clear ", str(folder)),
                )
            if isinstance(out.value, CacheInfo):
                self.cacheInfo.emit(out.value)
        except Exception:
            log.exception("delivering a plot cache move failed")

    def _on_dir_check(self, path: str, out: Outcome, *, create_parents: bool = True) -> None:
        try:
            if self._closed:
                return
            if out.ok and isinstance(out.value, CacheDirCheck):
                self.cacheDirChecked.emit(out.value)
                return
            error = out.error if out.error is not None else _internal("no folder check")
            log.error("checking the cache folder %r failed: %s\n%s", path, error.detail,
                      error.technical)  # fmt: skip
            problem = CACHE_WRITE_TEXT.format(error=error.user_message.rstrip("."))
            self.cacheDirChecked.emit(
                CacheDirCheck(
                    path, False, problem, None, 0, requested=path, create_parents=create_parents
                )
            )
        except Exception:
            log.exception("delivering a cache folder check failed")

    def _on_cache(self, op: str, out: Outcome, *, key: str | None = None) -> None:
        try:
            if key is not None:
                self._clears.pop(key, None)
            if self._closed:
                return
            if out.ok and isinstance(out.value, CacheInfo):
                if op == "clear":
                    for st in self._views.values():
                        st.cache_paths.clear()
                if op in _ANSWERED_OPS:
                    self.cacheInfo.emit(out.value)
                return
            error = out.error if out.error is not None else _internal("cache returned nothing")
            view: ViewKey = ("plot", 0)
            if error.internal:
                log.error("plot cache %s failed: %s\n%s", op, error.detail, error.technical)
            self.failed.emit(PlotFailed(view, self._io.generation(view), "cache", error))
        except Exception:
            log.exception("delivering plot cache information failed")

    # ================================================================== internals: files
    def _forget_file(self, file_id: int) -> None:
        """Bump every view of the file (its work stops) and close its cache readers."""
        for st in list(self._views.values()):
            if st.file_id == file_id:
                self.bump(st.view)
                self._close_readers(st)
                st.stats.clear()

    def _on_file_closed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a closed file's plot work failed")

    def _on_file_changed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a refreshed file's plot work failed")

    def _on_file_state(self, event: Any) -> None:
        try:
            if getattr(event, "state", None) in ("changed", "gone"):
                self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a changed file's plot work failed")

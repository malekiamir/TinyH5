"""``StatsService``: column statistics on M4's scans (Milestone 5a contract 4.3, 3.5; UI thread).

It implements ``StatsPort`` with Milestone 4's machinery only (rule 56): ``job_plot_open``
decides each column's flow from the plot cache header (A, ``"cached"``), fill arithmetic (B,
``"constant"``), an I/O-thread scan (C, ``job_plot_scan``) or a worker scan (D, ``WOp.SCAN``,
which writes the same pyramid cache file a plot's scan would), with ``ScanSpec`` records built
by ``plot_jobs.scan_specs``. No statistic is computed here.

* **Requests** (3.5). :meth:`StatsService.request` adopts ``request.gen`` (an older one is
  dropped unanswered, a newer one bumps the view until it is current), stops the view's
  earlier work and opens the columns with ``PlotRequest(ys=refs, x=None, chart="line",
  width_px=1, height_px=1, grid=PixelGrid(0.0, 1.0), ui_level_cap=0, ...)`` on the I/O
  thread (VISIBLE, key ``("stats-open", view)``), reusing the description the I/O context
  holds for the file's version (``job_plot_open(fresh=False)``).
* **Per-column cache lookups.** A request of two or more columns first opens each column on
  its own (key ``("stats-open", view, i)``): columns answering ``"cached"`` or ``"constant"``
  are exact at once and left out of the scan; the others are opened together (one open
  reused when one is left), so only the first column of a multi-column scan gets a cache file
  (M4's rule) and a repeated request scans one column fewer each time (cut 1.3 #10).
* **Updates.** ``updated`` carries one :class:`~tinyh5.services.stats_types.StatsUpdate`
  holding every requested column in request order: after the lookups, after the open, per
  scan partial (``"scanning"``; I/O-thread partials at most one per ``0.8 × partial_ms``),
  per scan result (``"exact"``), on stop, failure and the rebuilt axes of columns whose
  convention attributes the worker read (``WOp.CONVENTIONS`` + ``job_plot_specs``, as the
  plot does). A column a worker scan waits for, or not yet opened, is ``"queued"``.
* **Worker scans** (flow D): one ``WOp.SCAN`` per dataset (METADATA) with the task
  "Computing statistics of {name}" (shown after 300 ms, progress rows done / rows total; its
  Cancel is :meth:`stop`). Flow D without the worker is ``"unavailable"`` (flow E).
* **Failures.** A failed open or scan makes its columns ``"failed"`` with the ``ErrorInfo``
  (a budget refusal carries its raise, context ``"stats"``); internal errors are logged at
  ERROR. ``WORKER_RESTARTED`` resubmits a scan once with a new ``scan_id`` (the next update
  has ``restarted=True``) and removes the ended process's temporary cache files
  (``job_plot_cache(op="cleanup", pid=…)``); a second restart of that scan is a crash.
  ``WorkerCrashed`` fails the scan's columns and removes the temporaries of the pid recorded
  at submit; ``WorkerUnavailable`` makes them ``"unavailable"``.
* **Columns without statistics** (``SeriesInfo.reason``: text, opaque, references, null,
  scalar and zero-size data) are ``"not_numeric"``. A numeric column of one value (which a
  plot refuses) is scanned on the I/O thread with a one-row ``ScanSpec``.
* **Files** closed, refreshed, changed or gone (``BrowseService`` signals) bump every view of
  the file; nothing more is delivered for it.
* **The cache folder** (Milestone 5b contract 4.3.3, 3.5.3). :meth:`set_cache_root` records the
  root the plot service moved the cache to (``PlotService.set_cache_root`` moves it on the I/O
  thread); the root left becomes a *former root*: a worker scan whose spec names one writes
  into the current root (``plot_jobs.retarget_spec``), a scan result committed into one is
  deleted (``job_plot_cache(op="drop")``, keyed per path, rule 72), also when the reply is
  stale or the scan was cancelled (a worker scan that writes a cache file is cancelled with
  ``keep_reply``; one that ended without a commit has the former root cleared again,
  ``op="clear_root"``: :meth:`StatsService._settle_former`), and the views forget their cache
  files' paths (M4's Clear Cache fallback).

Replies are checked before anything is applied: the view's generation unchanged and its file
still open in the version the request was made for. Stop results are delivered on the next
event-loop pass, never inside the call. Thread: UI (every method, signal and callback).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import posixpath
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import PixelGrid
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.stats import ColumnStats
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.grid_jobs import job_grid_end_raise
from tinyh5.services.io_service import IoService
from tinyh5.services.plot_axes import AxisSpec, axis_for, plottable
from tinyh5.services.plot_cache import CACHE_MIN_SCAN_S
from tinyh5.services.plot_jobs import (
    IO_SCAN_MAX_BYTES,
    ONE_VALUE_TEXT,
    folder_key,
    job_plot_cache,
    job_plot_close,
    job_plot_open,
    job_plot_scan,
    job_plot_set_cap,
    job_plot_specs,
    retarget_spec,
    scan_specs,
)
from tinyh5.services.plot_types import (
    DENSITY_SNAPSHOT_MS,
    HIST_SNAPSHOT_MS,
    SCAN_PARTIAL_MS,
    ColumnRef,
    PlotOpened,
    PlotRequest,
    ScanPartial,
    ScanResult,
    ScanSpec,
    SeriesInfo,
)
from tinyh5.services.ports import BrowsePort, WorkerPort
from tinyh5.services.requests import Outcome, Priority, RequestHandle, ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.stats_types import (
    NOT_NUMERIC_TEXT,
    UNAVAILABLE_TEXT,
    ColumnStatsState,
    StatsPhase,
    StatsRequest,
    StatsUpdate,
)
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileOpened
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

__all__ = ["LABEL_CHARS", "StatsService", "task_label"]

log = logging.getLogger(__name__)

#: Longest task or job label (contract 4.3).
LABEL_CHARS: Final = 120
#: An open may name a generation at most this far ahead of the view's (it is adopted).
_GEN_ADOPT_MAX: Final = 1_024
#: I/O-thread partials are emitted at most once per this share of ``partial_ms``.
_IO_PARTIAL_SHARE: Final = 0.8
_RESTARTED: Final = "WorkerRestarted"
_CRASHED: Final = "WorkerCrashed"
_UNAVAILABLE: Final = "WorkerUnavailable"
_CANCELLED_KIND: Final = "Cancelled"
#: A column whose cache file holds no statistics (``PyramidWriter`` always writes them).
_NO_CACHED_STATS: Final = plain_error(
    "CacheFileError",
    "The statistics of this column could not be read from the plot cache.",
    detail="the cache file's header holds no statistics",
)
#: Phases a column leaves only by its open or scan answering.
_WAITING: Final[frozenset[str]] = frozenset({"queued", "scanning"})

type _Route = Literal["io", "worker"]


def _label(prefix: str, path: str) -> str:
    """``prefix + path`` of at most :data:`LABEL_CHARS` characters (the path's end kept)."""
    room = LABEL_CHARS - len(prefix)
    if len(path) > room:
        path = "..." + path[-(room - 3) :]
    return prefix + path


def _root_of(root: Path | str | None) -> Path | None:
    """A cache root as a ``Path`` (``None`` kept); ``ValueError`` for a relative one."""
    if root is None:
        return None
    path = Path(root)
    if not path.is_absolute() or "\x00" in str(path):
        raise ValueError(f"a plot cache root is an absolute folder path, not {str(root)!r}")
    return path


def task_label(name: str) -> str:
    """The worker scan's task, "Computing statistics of {name}", at most
    :data:`LABEL_CHARS` characters (the name's end kept)."""
    return _label("Computing statistics of ", name)


def _internal(detail: str) -> ErrorInfo:
    return ErrorInfo(
        kind="InternalError",
        user_message="TinyH5 hit an internal error.",
        hint=None,
        detail=detail,
        technical="",
        internal=True,
    )


def _axis_of(spec: ColumnSpec, ref: ColumnRef) -> AxisSpec | None:
    """The axis of ``ref``'s column on ``spec`` (texts only: no time origin), ``None`` when the
    column has no numbers."""
    if plottable(spec) is not None:
        return None
    try:
        return axis_for(spec, ref.part, name=ref.label([spec]))
    except ValueError:
        return None


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _Col:
    """One requested column as the service tracks it."""

    ref: ColumnRef
    label: str
    axis: AxisSpec | None = None
    stats: ColumnStats | None = None
    phase: StatsPhase = "queued"
    rows_done: int = 0
    rows_total: int = 0
    reason: str | None = None
    error: ErrorInfo | None = None
    live: bool = False  #: numeric, its SeriesInfo known
    pending: bool = False  #: its spec waits for convention attributes the worker reads
    one_value: bool = False  #: a numeric column of one value: a one-row I/O scan

    def state(self) -> ColumnStatsState:
        return ColumnStatsState(
            ref=self.ref,
            label=self.label,
            axis=self.axis,
            stats=self.stats,
            phase=self.phase,
            rows_done=self.rows_done,
            rows_total=self.rows_total,
            reason=self.reason,
            error=self.error,
        )


@dataclass(eq=False)
class _Scan:
    """One dataset's scan: ``cols`` are the request's column indices, one per spec ref."""

    spec: ScanSpec
    route: _Route
    cols: tuple[int, ...]
    rid: int = 0
    handle: RequestHandle | None = None
    pid: int | None = None
    restarted: bool = False  #: resubmitted once after WORKER_RESTARTED
    rows_done: int = 0
    done: bool = False


@dataclass(eq=False)
class _View:
    """What the service holds for one statistics view."""

    view: ViewKey
    gen: int = -1
    file_id: int = -1
    file_key: tuple[int, int, int, int] = (0, 0, 0, 0)
    request: StatsRequest | None = None
    allowance: int = 0
    cols: list[_Col] = field(default_factory=list)
    lookups: dict[int, RequestHandle] = field(default_factory=dict)
    #: per-column opens whose column needs a scan (request index -> its PlotOpened)
    remaining: dict[int, PlotOpened] = field(default_factory=dict)
    open_handle: RequestHandle | None = None
    scans: list[_Scan] = field(default_factory=list)
    io_queue: list[_Scan] = field(default_factory=list)
    task: int | None = None
    #: convention attributes the open left to the worker, in order
    pending: dict[tuple[str, str], None] = field(default_factory=dict)
    conv_rid: int = 0
    conv_done: bool = True
    specs_handle: RequestHandle | None = None
    cache_paths: set[str] = field(default_factory=set)
    announce: bool = False  #: the next update carries restarted=True
    last_partial: float = 0.0  #: time.monotonic() of the last "scanning" update


# ---------------------------------------------------------------------------------- service
class StatsService(QObject):
    """Column statistics on M4's jobs and ``WOp.SCAN`` (implements ``StatsPort``). Thread:
    UI for every method, signal and callback."""

    updated = Signal(object)  # StatsUpdate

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
        io_scan_max_bytes: int = IO_SCAN_MAX_BYTES,
        min_cache_s: float = CACHE_MIN_SCAN_S,
        partial_ms: float = SCAN_PARTIAL_MS,
        cache_root: Path | None = None,
    ) -> None:
        """``cache_root`` (an addition of Milestone 5b): the cache root the I/O context starts
        with (``None``: none), the folder :meth:`set_cache_root` leaves first."""
        super().__init__(parent)
        self._root: Path | None = _root_of(cache_root)
        #: roots left by set_cache_root (key: plot_jobs.folder_key), oldest first
        self._former: dict[str, Path] = {}
        #: queued clear_root jobs of former roots by root key (_clear_former; cancelled when
        #: that root is chosen again)
        self._clears: dict[str, RequestHandle] = {}
        self._io = io
        self._worker = worker
        self._browse = browse
        self._tasks = tasks
        self._budget = budget
        self._settings = settings
        self._io_scan_max = int(io_scan_max_bytes)
        self._min_cache_s = float(min_cache_s)
        self._partial_ms = float(partial_ms)
        self._closed = False
        self._views: dict[ViewKey, _View] = {}
        self._scan_ids = 0
        self._cleaned_pids: set[int] = set()
        self._cap_sent = False
        self._connections: list[tuple[Any, Callable[..., None]]] = []
        for name, slot in (
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_changed),
            ("fileStateChanged", self._on_file_state),
        ):
            signal = getattr(browse, name, None)
            if signal is not None:
                signal.connect(slot)
                self._connections.append((signal, slot))

    # ================================================================== StatsPort
    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale and stop its work (scans included);
        returns the new generation."""
        gen = self._io.bump(view)
        st = self._views.get(view)
        if st is not None:
            self._stop(st)
        return gen

    def generation(self, view: ViewKey) -> int:
        """The view's current generation (tests and the controller's checks)."""
        return self._io.generation(view)

    def request(self, request: StatsRequest) -> None:
        """The statistics of ``request``'s columns: ``updated`` (module docstring)."""
        if self._closed:
            return
        view = request.view
        current = self._io.generation(view)
        if request.gen < current:
            return  # made for an older generation: dropped unanswered
        if request.gen - current > _GEN_ADOPT_MAX:
            log.warning("statistics request of %s for generation %d dropped (now %d)", view,
                        request.gen, current)  # fmt: skip
            return
        while self._io.generation(view) < request.gen:
            self.bump(view)
        st = self._view(view)
        self._stop(st)
        opened_file = self._file(request.file_id)
        if opened_file is None:
            return
        st.gen = request.gen
        st.file_id = request.file_id
        st.file_key = opened_file.file_key
        st.request = request
        st.allowance = int(request.allow_temporary_budget)
        st.cols = [
            _Col(ref, label) for ref, label in zip(request.refs, request.labels, strict=True)
        ]
        st.pending.clear()
        st.remaining.clear()
        st.announce = False
        st.last_partial = 0.0
        self._send_cap()
        if len(st.cols) == 1:
            self._submit_open(st, (0,))
            return
        for i, col in enumerate(st.cols):
            st.lookups[i] = self._io.submit(
                Priority.VISIBLE,
                view,
                functools.partial(
                    job_plot_open,
                    request=self._plot_request(st, (col.ref,)),
                    io_scan_max_bytes=self._io_scan_max,
                    fresh=False,
                ),
                functools.partial(self._on_lookup, st, st.gen, i),
                key=("stats-open", view, i),
                label=_label("stats lookup ", col.ref.path),
            )

    def stop(self, view: ViewKey) -> None:
        """The user's stop (the pane's Stop or the task's Cancel): the view's opens and scans
        stop, and its waiting columns become ``"stopped"`` keeping their last partial; the
        update follows on the next event-loop pass."""
        st = self._views.get(view)
        if st is None or self._closed or st.gen < 0:
            return
        self._halt(st)

    def cancel(self, view: ViewKey) -> None:
        """Stop every request and job of ``view`` and close the readers of its cache files;
        nothing more is delivered for it."""
        st = self._views.get(view)
        if st is None or self._closed:
            return
        self._stop(st)
        self._close_readers(st)

    def end_raise(self, view: ViewKey) -> None:
        """Drop the temporary memory raise held for ``view`` (Stop Raise): later requests of
        the view carry none, and the raised chunk caches of its dataset are dropped on the I/O
        thread (``job_grid_end_raise``, METADATA)."""
        st = self._views.get(view)
        if st is None or self._closed:
            return
        st.allowance = 0
        request = st.request
        if request is None:
            return
        for path in dict.fromkeys(normalize_path(r.path) for r in request.refs):
            self._io.submit(
                Priority.METADATA,
                ("stats-raise", view[1]),
                functools.partial(job_grid_end_raise, file_id=st.file_id, path=path),
                functools.partial(self._on_side_job, "end raise"),
                label=_label("stats end raise ", path),
            )

    def worker_available(self) -> bool:
        """Whether the background worker can take scans (flow E otherwise)."""
        return bool(self._worker.available)

    def set_cache_root(self, root: Path | None) -> None:
        """The cache root ``PlotService.set_cache_root`` moved the cache to (``None``: no disk
        cache; Milestone 5b contract 4.3.3): new worker scans write their cache file there,
        and the root left by a move becomes a former root whose later commits are deleted
        (module docstring; turning the cache off, or on from ``None``, leaves no former root).
        A root spelled as the current one changes nothing; a former root chosen again is no
        longer former. ``ValueError`` for a relative path."""
        if self._closed:
            return
        new = _root_of(root)
        old = self._root
        if (new is None and old is None) or (
            new is not None and old is not None and folder_key(new) == folder_key(old)
        ):
            return
        self._root = new
        if new is not None:
            self._former.pop(folder_key(new), None)
            handle = self._clears.pop(folder_key(new), None)
            if handle is not None:
                self._io.cancel(handle)
        if old is not None and new is not None:  # a move (turning the cache off is none)
            key = folder_key(old)
            self._former.pop(key, None)
            self._former[key] = old
        for st in self._views.values():  # M4's Clear Cache fallback for the old root's files
            st.cache_paths.clear()

    def former_roots(self) -> tuple[Path, ...]:
        """The cache roots :meth:`set_cache_root` left in this session, oldest first."""
        return tuple(self._former.values())

    def shutdown(self) -> None:
        """Cancel everything, finish every task and disconnect; nothing is emitted afterwards
        (``AppServices.shutdown``, contract 3.9)."""
        if self._closed:
            return
        for st in list(self._views.values()):
            self._stop(st)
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

    def _current(self, st: _View, gen: int) -> bool:
        """``st`` is still the view's state at generation ``gen`` and its file is open in the
        version the request was made for."""
        if self._closed or self._views.get(st.view) is not st:
            return False
        if gen != st.gen or self._io.generation(st.view) != gen:
            return False
        opened = self._file(st.file_id)
        return opened is not None and opened.file_key == st.file_key

    def _next_scan_id(self) -> int:
        self._scan_ids += 1
        return self._scan_ids

    def _plot_request(self, st: _View, refs: tuple[ColumnRef, ...]) -> PlotRequest:
        return PlotRequest(
            view=st.view,
            gen=st.gen,
            file_id=st.file_id,
            ys=refs,
            x=None,
            chart="line",
            width_px=1,
            height_px=1,
            grid=PixelGrid(0.0, 1.0),
            density_threshold=self._settings.density_threshold(),
            ui_level_cap=0,
            allow_temporary_budget=st.allowance,
        )

    def _name(self, st: _View) -> str:
        request = st.request
        if request is None or not request.refs:
            return "/"
        return posixpath.basename(normalize_path(request.refs[0].path)) or "/"

    def _stop(self, st: _View) -> None:
        """Cancel every I/O request and worker job of the view and finish its task (the
        columns stay as they are; nothing is emitted)."""
        for handle in (st.open_handle, st.specs_handle, *st.lookups.values()):
            if handle is not None:
                self._io.cancel(handle)
        st.open_handle = st.specs_handle = None
        st.lookups.clear()
        st.remaining.clear()
        for scan in st.scans:
            self._cancel_scan(scan)
        st.scans.clear()
        st.io_queue.clear()
        if st.conv_rid and not st.conv_done:
            self._worker_cancel(st.conv_rid)
        st.conv_rid = 0
        st.conv_done = True
        self._finish_task(st)

    def _halt(self, st: _View) -> None:
        """:meth:`stop`: the opens and scans end, the waiting columns are ``"stopped"`` with
        their last partial, and the update is emitted on the next pass."""
        for handle in (st.open_handle, *st.lookups.values()):
            if handle is not None:
                self._io.cancel(handle)
        st.open_handle = None
        st.lookups.clear()
        st.remaining.clear()
        for scan in st.scans:
            self._cancel_scan(scan)
        st.io_queue.clear()
        self._finish_task(st)
        for col in st.cols:
            if col.phase in _WAITING:
                col.phase = "stopped"
        gen = st.gen
        self._soon(lambda: self._emit_if(st, gen))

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

    def _finish_task(self, st: _View) -> None:
        task_id, st.task = st.task, None
        if task_id is not None:
            self._tasks.finish(task_id)

    def _close_readers(self, st: _View) -> None:
        paths = tuple(sorted(st.cache_paths))
        st.cache_paths.clear()
        if not paths or self._closed:
            return
        self._io.submit(
            Priority.VISIBLE,
            ("stats-aux", st.view[1]),
            functools.partial(job_plot_close, paths=paths),
            functools.partial(self._on_side_job, "close cache readers"),
            label=f"stats close {len(paths)} cache readers",
        )

    def _send_cap(self) -> None:
        """The disk cache's cap from the settings, once (as ``PlotService`` sends it), so a
        statistics scan before any plot honours it."""
        if self._cap_sent or self._closed:
            return
        self._cap_sent = True
        try:
            cap = int(self._settings.cache_cap_bytes())
        except Exception:
            log.exception("reading the plot cache cap failed")
            return
        self._io.submit(
            Priority.VISIBLE,
            ("stats-aux", 0),
            functools.partial(job_plot_set_cap, cap=cap),
            functools.partial(self._on_side_job, "set cache cap"),
            label=f"stats cache cap {cap:,}",
        )

    # ================================================================== internals: emission
    def _soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the next event-loop pass (never inside the caller's call)."""

        def run() -> None:
            if self._closed:
                return
            try:
                fn()
            except Exception:
                log.exception("deferred statistics update failed")

        QTimer.singleShot(0, self, run)

    def _emit(self, st: _View) -> None:
        if self._closed or self._views.get(st.view) is not st or st.gen < 0:
            return
        update = StatsUpdate(
            st.view, st.gen, tuple(col.state() for col in st.cols), restarted=st.announce
        )
        st.announce = False
        self.updated.emit(update)

    def _emit_if(self, st: _View, gen: int) -> None:
        if (
            not self._closed
            and self._views.get(st.view) is st
            and st.gen == gen == self._io.generation(st.view)
        ):
            self._emit(st)

    def _on_side_job(self, what: str, out: Outcome) -> None:
        if out.ok or out.error is None:
            return
        if out.error.internal:
            log.error("statistics %s failed: %s\n%s", what, out.error.detail, out.error.technical)
        else:
            log.debug("statistics %s failed: %s", what, out.error.detail)

    def _fail_col(self, col: _Col, error: ErrorInfo) -> None:
        col.phase = "failed"
        col.error = error
        col.reason = None

    def _log_internal(self, st: _View, what: str, error: ErrorInfo) -> None:
        """An internal error is a bug: logged at ERROR with its traceback (rule 11)."""
        if error.internal:
            log.error("statistics %s of view %s failed with an internal error: %s\n%s", what,
                      st.view, error.detail, error.technical)  # fmt: skip

    # ================================================================== internals: opens
    def _submit_open(self, st: _View, indices: tuple[int, ...]) -> None:
        refs = tuple(st.cols[i].ref for i in indices)
        st.open_handle = self._io.submit(
            Priority.VISIBLE,
            st.view,
            functools.partial(
                job_plot_open,
                request=self._plot_request(st, refs),
                io_scan_max_bytes=self._io_scan_max,
                fresh=False,
            ),
            functools.partial(self._on_open, st, st.gen, indices),
            key=("stats-open", st.view),
            label=_label("stats open ", refs[0].path if refs else "/"),
        )

    def _note_opened(self, st: _View, opened: PlotOpened) -> None:
        for path, names in opened.pending:
            for name in names:
                st.pending[(path, name)] = None
        for info in opened.ys:
            if info.cache_path is not None:
                st.cache_paths.add(info.cache_path)

    def _adopt(self, col: _Col, info: SeriesInfo) -> None:
        """Take what the open found of ``col``: its axis and length, or why it has no
        statistics."""
        col.rows_total = int(info.n)
        col.rows_done = 0
        if info.reason is None:
            col.axis = info.axis
            col.live = True
            col.pending = bool(info.column.pending)
            return
        col.live = False
        if info.reason == ONE_VALUE_TEXT and (axis := _axis_of(info.column, col.ref)) is not None:
            col.axis = axis
            col.one_value = True
            return
        col.axis = None
        col.phase = "not_numeric"
        col.reason = NOT_NUMERIC_TEXT

    def _exact(self, col: _Col, stats: ColumnStats | None) -> None:
        """A column of flow A or B: exact at once from the open."""
        if stats is None:  # a cache header without statistics (written by hand or damaged)
            self._fail_col(col, _NO_CACHED_STATS)
            return
        col.stats = stats
        col.phase = "exact"
        col.rows_done = col.rows_total

    def _on_lookup(self, st: _View, gen: int, i: int, out: Outcome) -> None:
        try:
            handle = st.lookups.get(i)
            if handle is not None and handle.rid == out.rid:
                del st.lookups[i]
            if not self._current(st, gen):
                return
            col = st.cols[i]
            if not out.ok or not isinstance(out.value, PlotOpened):
                error = out.error if out.error is not None else _internal("open returned nothing")
                self._log_internal(st, "lookup", error)
                self._fail_col(col, error)
            else:
                opened = out.value
                self._note_opened(st, opened)
                info = opened.ys[0]
                self._adopt(col, info)
                if col.live:
                    if opened.flow in ("cached", "constant"):
                        self._exact(col, opened.stats[0] if opened.stats else None)
                    else:
                        st.remaining[i] = dataclasses.replace(opened, levels=())
            if not st.lookups:
                self._after_lookups(st)
        except Exception:
            log.exception("delivering a statistics lookup failed")

    def _after_lookups(self, st: _View) -> None:
        """Every column was looked up: open the ones left together (one open reused when one
        is left)."""
        remaining = tuple(sorted(st.remaining))
        if len(remaining) >= 2:
            self._submit_open(st, remaining)
            self._emit(st)  # the cached and constant columns are exact at once
            return
        if remaining:
            opened = st.remaining.pop(remaining[0])
            self._start_flow(st, opened, remaining)
        st.remaining.clear()
        self._after_opens(st)

    def _on_open(self, st: _View, gen: int, indices: tuple[int, ...], out: Outcome) -> None:
        try:
            if st.open_handle is not None and st.open_handle.rid == out.rid:
                st.open_handle = None
            if not self._current(st, gen):
                return
            st.remaining.clear()
            if not out.ok or not isinstance(out.value, PlotOpened):
                error = out.error if out.error is not None else _internal("open returned nothing")
                self._log_internal(st, "open", error)
                for i in indices:
                    self._fail_col(st.cols[i], error)
            else:
                opened = out.value
                self._note_opened(st, opened)
                for k, i in enumerate(indices):
                    col = st.cols[i]
                    self._adopt(col, opened.ys[k])
                    if col.live and opened.flow in ("cached", "constant"):
                        stats = opened.stats[k] if k < len(opened.stats) else None
                        self._exact(col, stats)
                self._start_flow(st, opened, indices)
            self._after_opens(st)
        except Exception:
            log.exception("delivering a statistics open failed")

    def _start_flow(self, st: _View, opened: PlotOpened, indices: tuple[int, ...]) -> None:
        """Plan the scans of flows C and D (flow E without the worker) for the columns of
        ``opened`` (``indices``: the request's index of each of its ys)."""
        if opened.flow not in ("io_scan", "worker_scan", "coarse_only"):
            return
        route: _Route = "io" if opened.flow == "io_scan" else "worker"
        if route == "worker" and not self._worker.available:
            for i in indices:
                col = st.cols[i]
                if col.live and col.phase == "queued":
                    col.phase = "unavailable"
                    col.reason = UNAVAILABLE_TEXT
            return
        specs = scan_specs(
            opened,
            view=st.view,
            gen=st.gen,
            next_id=self._next_scan_id,
            route=route,
            min_cache_s=self._min_cache_s,
            partial_ms=self._partial_ms,
            allowance=st.allowance,
        )
        for spec in specs:
            cols = tuple(
                indices[k]
                for k, info in enumerate(opened.ys)
                if info.reason is None and normalize_path(info.ref.path) == spec.path
            )
            if len(cols) != len(spec.refs):  # scan_specs' order is the open's: a bug
                raise RuntimeError(f"scan of {spec.path} names {len(spec.refs)} columns, not "
                                   f"{len(cols)}")  # fmt: skip
            scan = _Scan(spec, route, cols)
            st.scans.append(scan)
            if route == "io":
                st.io_queue.append(scan)

    def _plan_one_value(self, st: _View) -> None:
        """A numeric column of one value (``ONE_VALUE_TEXT``): a one-row scan on the I/O
        thread, without pyramid levels or a cache file."""
        groups: dict[str, list[int]] = {}
        for i, col in enumerate(st.cols):
            if col.one_value and col.phase == "queued":
                groups.setdefault(normalize_path(col.ref.path), []).append(i)
        for path, idx in groups.items():
            spec = ScanSpec(
                view=st.view,
                gen=st.gen,
                scan_id=self._next_scan_id(),
                path=path,
                refs=tuple(st.cols[i].ref for i in idx),
                roles=tuple("y" for _ in idx),
                n=st.cols[idx[0]].rows_total,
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
                hist=None,
                density=None,
                known_stats=(),
                partial_ms=0.0,
                hist_ms=HIST_SNAPSHOT_MS,
                density_ms=DENSITY_SNAPSHOT_MS,
                allow_temporary_budget=st.allowance,
            )
            scan = _Scan(spec, "io", tuple(idx))
            st.scans.append(scan)
            st.io_queue.append(scan)

    def _after_opens(self, st: _View) -> None:
        """Every open answered: emit the columns as they stand, then start the scans (the
        worker's under one task) and the convention attributes."""
        self._plan_one_value(st)
        self._emit(st)
        worker_scans = [s for s in st.scans if s.route == "worker" and not s.done]
        if worker_scans:
            st.task = self._tasks.add(
                task_label(self._name(st)),
                functools.partial(self._on_task_cancel, st.view, st.gen),
                show_after_ms=300,
            )
            for scan in worker_scans:
                self._submit_worker_scan(st, scan)
        self._next_io_scan(st)
        self._conventions(st)

    # ================================================================== internals: scans
    def _scan_current(self, st: _View, scan: _Scan) -> bool:
        return not scan.done and self._current(st, scan.spec.gen) and scan in st.scans

    def _next_io_scan(self, st: _View) -> None:
        while st.io_queue and not self._closed:
            scan = st.io_queue.pop(0)
            if scan.done:
                continue
            scan.handle = self._io.submit(
                Priority.VISIBLE,
                st.view,
                functools.partial(job_plot_scan, spec=scan.spec, file_id=st.file_id),
                functools.partial(self._on_scan_io, st, scan),
                key=("stats-scan", st.view),
                label=_label("stats scan ", scan.spec.path),
            )
            return

    def _on_scan_io(self, st: _View, scan: _Scan, out: Outcome) -> None:
        try:
            if not self._scan_current(st, scan):
                return
            if out.ok and out.partial:
                if isinstance(out.value, ScanPartial):
                    self._partial(st, scan, out.value, throttle=True)
                return
            scan.handle = None
            if out.ok and isinstance(out.value, ScanResult):
                self._result(st, scan, out.value)
            else:
                scan.done = True
                error = out.error if out.error is not None else _internal("scan returned nothing")
                self._scan_failed(st, scan, error)
            self._next_io_scan(st)
        except Exception:
            log.exception("delivering a statistics scan failed")

    def _submit_worker_scan(self, st: _View, scan: _Scan) -> None:
        opened_file = self._file(st.file_id)
        if opened_file is None or opened_file.file_key != st.file_key:
            scan.done = True
            return
        if scan.spec.cache_dir is not None and self._is_former(scan.spec.cache_dir):
            scan.spec = retarget_spec(scan.spec, self._root)  # the folder moved since the open
        scan.pid = self._worker.pid
        try:
            rid = self._worker.submit(
                WOp.SCAN,
                file_path=opened_file.path,
                file_key=opened_file.file_key,
                swmr=opened_file.is_swmr,
                spec=scan.spec,
                priority=Priority.METADATA,
                on_reply=functools.partial(self._on_scan_reply, st, scan),
                on_progress=functools.partial(self._on_scan_progress, st, scan),
            )
        except Exception:
            log.exception("submitting a statistics scan to the worker failed")
            scan.done = True
            for i in scan.cols:
                if st.cols[i].phase in _WAITING:
                    self._fail_col(st.cols[i], _internal("submitting a scan to the worker failed"))
            self._progress(st)
            gen = st.gen
            self._soon(lambda: self._emit_if(st, gen))
            return
        if not scan.done:
            scan.rid = int(rid)

    def _on_scan_progress(self, st: _View, scan: _Scan, progress: WProgress) -> None:
        try:
            if self._scan_current(st, scan) and isinstance(progress.value, ScanPartial):
                self._partial(st, scan, progress.value, throttle=False)
        except Exception:
            log.exception("delivering a statistics scan's progress failed")

    def _partial(self, st: _View, scan: _Scan, partial: ScanPartial, *, throttle: bool) -> None:
        if partial.scan_id != scan.spec.scan_id:
            return
        scan.rows_done = int(partial.rows_done)
        for j, i in enumerate(scan.cols):
            col = st.cols[i]
            if col.phase not in _WAITING:
                continue
            col.phase = "scanning"
            if j < len(partial.stats):
                col.stats = partial.stats[j]
            col.rows_done = int(partial.rows_done)
            col.rows_total = int(partial.rows_total)
        self._progress(st)
        now = time.monotonic()
        since_ms = (now - st.last_partial) * 1e3
        if throttle and st.last_partial > 0.0 and since_ms < _IO_PARTIAL_SHARE * self._partial_ms:
            return
        st.last_partial = now
        self._emit(st)

    def _result(self, st: _View, scan: _Scan, result: ScanResult) -> None:
        scan.done = True
        scan.rows_done = scan.spec.n
        for j, i in enumerate(scan.cols):
            col = st.cols[i]
            if col.phase not in _WAITING:
                continue
            if j >= len(result.stats):
                self._fail_col(col, _internal(f"the scan of {scan.spec.path} gave no statistics"))
                continue
            col.stats = result.stats[j]
            col.phase = "exact"
            col.rows_total = int(scan.spec.n)
            col.rows_done = col.rows_total
        self._progress(st)
        self._emit(st)

    def _scan_failed(self, st: _View, scan: _Scan, error: ErrorInfo) -> None:
        self._log_internal(st, "scan", error)
        for i in scan.cols:
            col = st.cols[i]
            if col.phase in _WAITING:
                self._fail_col(col, error)
        self._progress(st)
        self._emit(st)

    def _progress(self, st: _View) -> None:
        """The task's progress over the worker scans; the task ends with the last of them."""
        if st.task is None:
            return
        scans = [s for s in st.scans if s.route == "worker"]
        if all(s.done for s in scans):
            self._finish_task(st)
            return
        total = sum(max(1, s.spec.n) for s in scans)
        done = sum(max(1, s.spec.n) if s.done else min(s.rows_done, s.spec.n) for s in scans)
        self._tasks.set_progress(st.task, done / total if total else None)

    def _on_scan_reply(self, st: _View, scan: _Scan, reply: WReply) -> None:
        try:
            self._settle_former(scan.spec, reply)  # before the staleness check (rule 72)
            if not self._scan_current(st, scan):
                scan.rid = 0
                return
            scan.rid = 0
            if reply.ok and isinstance(reply.value, ScanResult):
                if reply.value.scan_id == scan.spec.scan_id:
                    self._result(st, scan, reply.value)
                    return
                error = _internal(f"a scan answered for scan {reply.value.scan_id}")
            else:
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
            if error.kind in (_CRASHED, _UNAVAILABLE):
                self._cleanup(scan.pid)
            if error.kind == _UNAVAILABLE:
                for i in scan.cols:
                    col = st.cols[i]
                    if col.phase in _WAITING:
                        col.phase = "unavailable"
                        col.reason = UNAVAILABLE_TEXT
                self._progress(st)
                self._emit(st)
                return
            if error.kind == _CANCELLED_KIND:  # the worker closed the file under the scan
                for i in scan.cols:
                    if st.cols[i].phase in _WAITING:
                        st.cols[i].phase = "stopped"
                self._progress(st)
                self._emit(st)
                return
            self._scan_failed(st, scan, error)
        except Exception:
            log.exception("delivering a statistics scan result failed")

    def _resubmit(self, st: _View, scan: _Scan) -> None:
        """``WORKER_RESTARTED``: the scan again from row 0 with a new ``scan_id`` (once), and
        the ended process's temporary files removed."""
        scan.done = True
        self._cleanup(scan.pid)
        spec = dataclasses.replace(scan.spec, scan_id=self._next_scan_id())
        fresh = _Scan(spec, scan.route, scan.cols, restarted=True)
        st.scans[st.scans.index(scan)] = fresh
        log.info("statistics scan %d answered %s; resubmitted as %d", scan.spec.scan_id,
                 _RESTARTED, spec.scan_id)  # fmt: skip
        for i in scan.cols:
            col = st.cols[i]
            if col.phase in _WAITING:
                col.phase = "queued"
                col.rows_done = 0
        st.announce = True
        self._progress(st)
        self._emit(st)
        self._submit_worker_scan(st, fresh)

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
            ("stats-aux", 0),
            functools.partial(job_plot_cache, op="drop", path=path),
            functools.partial(self._on_side_job, "drop of a former cache folder's file"),
            key=("plot-cache", "drop", path),
            label=_label("stats cache drop ", path),
        )

    def _settle_former(self, spec: ScanSpec, reply: WReply) -> None:
        """Rule 72 for every ending of a worker scan whose cache folder became a former root,
        stale and cancelled scans included (their final reply is kept, :meth:`_cancel_scan`):
        a commit is dropped (``op="drop"``, which also removes the folder once empty); without
        one (cancelled or failed: the worker aborts its temporary before it replies) the
        folder is cleared again (``op="clear_root"``, keyed per root like the plot service's),
        so it goes once empty. The earlier ``clear_root`` kept the scan's live temporary."""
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
        """``job_plot_cache(op="clear_root")`` of the former root ``folder`` (VISIBLE, keyed
        per root under this service's own key, so it never replaces the plot service's clear
        and its ``cacheInfo`` answer; cancelled when the root is chosen again, and the job
        itself never clears the current folder)."""
        if self._closed:
            return
        key = folder_key(folder)
        self._clears[key] = self._io.submit(
            Priority.VISIBLE,
            ("stats-aux", 0),
            functools.partial(job_plot_cache, op="clear_root", root=folder),
            functools.partial(self._on_former_cleared, key),
            key=("stats-cache", "clear_root", key),
            label=_label("stats cache clear ", folder),
        )

    def _on_former_cleared(self, key: str, out: Outcome) -> None:
        self._clears.pop(key, None)
        self._on_side_job("clear of a former cache folder", out)

    def _cleanup(self, pid: int | None) -> None:
        """``job_plot_cache(op="cleanup", pid=…)`` once per ended process (M4 3.7)."""
        if pid is None or pid in self._cleaned_pids or self._closed:
            return
        self._cleaned_pids.add(pid)
        self._io.submit(
            Priority.METADATA,
            ("stats-aux", 0),
            functools.partial(job_plot_cache, op="cleanup", pid=pid),
            functools.partial(self._on_side_job, f"cache cleanup of process {pid}"),
            label=f"stats cache cleanup of process {pid}",
        )

    def _on_task_cancel(self, view: ViewKey, gen: int) -> None:
        """The task's Cancel: as :meth:`stop` (the registry removed the task)."""
        try:
            st = self._views.get(view)
            if st is None or st.gen != gen or self._closed:
                return
            st.task = None
            self._halt(st)
        except Exception:
            log.exception("stopping a statistics scan failed")

    # ================================================================== internals: conventions
    def _conventions(self, st: _View) -> None:
        """Columns whose spec waits for variable-length convention attributes: the worker
        reads them (``WOp.CONVENTIONS``), then ``job_plot_specs`` rebuilds the specs and the
        columns' axes (texts) follow. Without the worker the axes stay as they are."""
        wanted = tuple(st.pending)
        if not wanted or not any(col.live and col.pending for col in st.cols):
            return
        opened_file = self._file(st.file_id)
        if opened_file is None or not self._worker.available:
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
            log.exception("submitting CONVENTIONS for statistics failed")
            st.conv_done = True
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
            if not self._current(st, gen):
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
            live = tuple(i for i, col in enumerate(st.cols) if col.live)
            if not live:
                return
            refs = tuple(st.cols[i].ref for i in live)
            st.specs_handle = self._io.submit(
                Priority.VISIBLE,
                st.view,
                functools.partial(job_plot_specs, file_id=st.file_id, refs=refs, values=values),
                functools.partial(self._on_specs, st, gen, live),
                label=_label("stats conventions ", refs[0].path),
            )
        except Exception:
            log.exception("delivering statistics conventions failed")

    def _on_specs(self, st: _View, gen: int, indices: tuple[int, ...], out: Outcome) -> None:
        try:
            if st.specs_handle is not None and st.specs_handle.rid == out.rid:
                st.specs_handle = None
            if not self._current(st, gen):
                return
            if not out.ok or not isinstance(out.value, tuple):
                error = out.error if out.error is not None else _internal("no column specs")
                log.warning("rebuilding the statistics' column specs failed: %s", error.detail)
                return
            changed = False
            for i, spec in zip(indices, out.value, strict=False):
                if not isinstance(spec, ColumnSpec):
                    continue
                col = st.cols[i]
                col.pending = bool(spec.pending)
                axis = _axis_of(spec, col.ref)
                if axis is not None and axis != col.axis:
                    col.axis = axis
                    changed = True
            if changed:
                self._emit(st)
        except Exception:
            log.exception("delivering rebuilt statistics column specs failed")

    # ================================================================== internals: files
    def _forget_file(self, file_id: int) -> None:
        """Bump every view of the file (its work stops) and close its cache readers."""
        for st in list(self._views.values()):
            if st.file_id == file_id:
                self.bump(st.view)
                self._close_readers(st)

    def _on_file_closed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a closed file's statistics failed")

    def _on_file_changed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a refreshed file's statistics failed")

    def _on_file_state(self, event: Any) -> None:
        try:
            if getattr(event, "state", None) in ("changed", "gone"):
                self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a changed file's statistics failed")

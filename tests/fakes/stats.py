"""``FakeStats``: a ``StatsPort`` with ``StatsService``'s ``updated`` signal (Milestone 5a
contract 4.3, 3.5), for UI tests without the I/O thread or the worker.

It satisfies ``StatsPort`` structurally (``bump``, ``request``, ``stop``, ``cancel``,
``end_raise``, ``worker_available``; ``ports.py`` gains the Protocol in wave 2) and emits
:class:`~tinyh5.services.stats_types.StatsUpdate` records holding every requested column in
request order, as the real service does.

**Values are real.** Each column is resolved on a core ``Slicer`` (``NodeInfo``, the column
specs with every convention attribute read, the axis of ``plot_axes.axis_for``, the fill runs)
and its exact statistics come from a ``plot_scan`` scan without pyramid levels, run on the UI
thread when the first scan payload is delivered (fill runs by arithmetic: ``/series_1e9``
decodes its 16 written chunks, ``/contig_200g`` nothing).

**What a request delivers** (one ``updated`` per payload):

* the **open**: every column as the real service's lookups and open leave it: ``"exact"`` for a
  column the fake holds as cached (:meth:`FakeStats.mark_cached`, or the first column of an
  earlier worker scan, M4's one cache file per scan) and for a column of fill values only;
  ``"not_numeric"`` with ``NOT_NUMERIC_TEXT`` (text, opaque, references, null, scalar and
  zero-size data); ``"failed"`` for an unknown member or an injected ``"open"`` failure; the
  columns to scan ``"queued"``, or ``"unavailable"`` with ``UNAVAILABLE_TEXT`` when they need
  the worker (their decode estimate is above ``io_scan_max_bytes``) and it is unavailable;
* then, when columns are scanned, ``scan_parts`` partials (``"scanning"``, ``rows_done`` at
  ``k / (scan_parts + 1)`` of the rows; their statistics are the final values marked
  ``exact=False``), then the result (``"exact"``). A worker scan registers the task
  "Computing statistics of {name}" with ``tasks`` (progress, Cancel = :meth:`stop`).

:meth:`stop` makes the waiting columns ``"stopped"`` keeping their last partial (the update is
delivered like any result); :meth:`cancel` and :meth:`bump` drop everything of the view
silently. ``fail(op, error, after=k)`` fails ``"open"`` (every column) or ``"scan"`` (after
``k`` partials); :meth:`restart_scan` makes the next worker scan answer ``WORKER_RESTARTED``
after ``after`` partials (an update with ``restarted=True`` and the columns ``"queued"`` again,
then the scan from row 0; a second restart of that scan is a crash: ``"failed"`` with
``WorkerCrashed``); :meth:`crash_worker` fails the running worker scans with ``WorkerCrashed``
and records the cleanup of the process's temporaries (:attr:`cleanups`);
:meth:`set_worker_available` (``False``) makes them ``"unavailable"``.

Generations: ``bump`` and the browse port's file events make the view's earlier results stale;
``request`` adopts ``request.gen`` (an older one is dropped unanswered). Delivery: after
``delay_ms`` through a ``QTimer`` single shot (``0`` still waits for the event loop; ``None``
delivers synchronously, before the call returns), per operation in ``op_delays``
(``"open"``, ``"scan"``, ``"stop"``); with ``paused`` set results wait for :meth:`deliver` or
:meth:`resume`. Every call is logged in :attr:`requests` (:meth:`calls`), every scan started in
:attr:`scans`.

Thread: UI.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import logging
import math
import posixpath
import weakref
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.plot_steps import column_specs_of
from tests.fakes.worker import FAKE_PID_FIRST, WORKER_CRASHED
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileGoneError, ObjectNotFoundError, TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.slicer import Slicer
from tinyh5.core.stats import ColumnStats
from tinyh5.core.util import MiB
from tinyh5.services import plot_scan as ps
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.plot_axes import AxisSpec, axis_for, plottable
from tinyh5.services.plot_jobs import IO_SCAN_MAX_BYTES
from tinyh5.services.plot_types import ColumnRef, ScanSpec
from tinyh5.services.requests import ViewKey
from tinyh5.services.stats_types import (
    NOT_NUMERIC_TEXT,
    UNAVAILABLE_TEXT,
    ColumnStatsState,
    StatsPhase,
    StatsRequest,
    StatsUpdate,
)
from tinyh5.services.tasks import TaskRegistry

__all__ = ["FakeStats", "FakeStatsOp", "FakeStatsRequest", "FakeStatsScan"]

log = logging.getLogger("tinyh5.fakes.stats")

type FakeStatsOp = Literal["open", "scan", "stop"]

_WAITING: Final = frozenset({"queued", "scanning"})
_RESTARTED: Final = plain_error(
    "WorkerRestarted",
    "The background worker was restarted before this work finished.",
    hint="TinyH5 restarted it. Try again.",
)


# ---------------------------------------------------------------------------------- records
@dataclass
class FakeStatsRequest:
    op: str  #: the StatsPort method name
    args: dict[str, Any]


@dataclass(frozen=True)
class FakeStatsScan:
    """A scan the fake started (:attr:`FakeStats.scans`)."""

    view: ViewKey
    gen: int
    refs: tuple[ColumnRef, ...]
    worker: bool  #: False: the I/O thread's (flow C)
    pid: int  #: the scanning process (the UI's 0 for the I/O thread)
    restarted: bool  #: a resubmission after ``WORKER_RESTARTED``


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
    view: ViewKey | None
    key: Hashable | None
    dropped: bool = False


@dataclass(eq=False)
class _File:
    file_id: int
    path: str | None
    handle: LocalH5File | None = None


@dataclass(eq=False)
class _Col:
    ref: ColumnRef
    label: str
    axis: AxisSpec | None = None
    stats: ColumnStats | None = None
    phase: StatsPhase = "queued"
    rows_done: int = 0
    rows_total: int = 0
    reason: str | None = None
    error: ErrorInfo | None = None
    decode: int = 0
    exact_stats: ColumnStats | None = None  #: computed when the scan starts

    def state(self) -> ColumnStatsState:
        return ColumnStatsState(
            self.ref, self.label, self.axis, self.stats, self.phase, self.rows_done,
            self.rows_total, self.reason, self.error,
        )  # fmt: skip


@dataclass(eq=False)
class _Run:
    """One request of a view."""

    view: ViewKey
    gen: int
    request: StatsRequest
    cols: list[_Col] = field(default_factory=list)
    scanned: list[int] = field(default_factory=list)  #: request indices of the scan
    worker: bool = False
    partials: int = 0
    task_id: int | None = None
    pid: int = 0
    restarts: int = 0
    announce: bool = False
    ended: bool = False


# ---------------------------------------------------------------------------------- fake
class FakeStats(QObject):
    """StatsPort fake with ``StatsService.updated`` (``Signal(object)``: ``StatsUpdate``).
    Thread: UI."""

    updated = Signal(object)

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        browse: object | None = None,
        tasks: TaskRegistry | None = None,
        delay_ms: int | None = 0,
        scan_parts: int = 2,
        io_scan_max_bytes: int = IO_SCAN_MAX_BYTES,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.browse = browse
        self.tasks = tasks
        #: Default delay of every result; ``None`` delivers synchronously.
        self.delay_ms = delay_ms
        #: Per-operation delays (``FakeStatsOp`` names), overriding ``delay_ms``.
        self.op_delays: dict[str, int | None] = {}
        #: While True results wait for :meth:`deliver` / :meth:`resume`.
        self.paused = False
        #: Partials of a scan before its result.
        self.scan_parts = int(scan_parts)
        self.io_scan_max_bytes = int(io_scan_max_bytes)
        #: The worker's process id (a new one after each crash or restart).
        self.worker_pid = FAKE_PID_FIRST
        #: Every StatsPort call, in order.
        self.requests: list[FakeStatsRequest] = []
        #: Every scan started, in order.
        self.scans: list[FakeStatsScan] = []
        #: Pids whose temporary cache files were cleaned up (``job_plot_cache(op="cleanup")``).
        self.cleanups: list[int] = []
        self._worker_available = True
        self._gens: dict[ViewKey, int] = {}
        self._files: dict[int, _File] = {}
        self._cached: set[tuple[str, ColumnRef]] = set()
        self._failures: list[_Failure] = []
        self._restarts: list[int] = []
        self._runs: dict[ViewKey, _Run] = {}
        self._scheduled: list[_Scheduled] = []
        self._sync: collections.deque[_Scheduled] = collections.deque()
        self._draining = False
        self._slicer: Slicer | None = None
        self._closed = False
        if browse is not None:
            for name, slot in (
                ("fileClosed", self._on_file_closed),
                ("fileRefreshed", self._on_file_changed),
                ("fileStateChanged", self._on_file_state),
            ):
                signal = getattr(browse, name, None)
                if signal is not None:
                    signal.connect(slot)

    # ------------------------------------------------------------------ configuration
    @property
    def slicer(self) -> Slicer:
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        return self._slicer

    def add_file(self, file_id: int, path: str | Path) -> None:
        """Serve ``file_id`` from the HDF5 file at ``path``."""
        old = self._files.get(file_id)
        if old is not None:
            self._close_rec(old)
        self._files[file_id] = _File(file_id, str(path))

    def fail(
        self,
        op: FakeStatsOp,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[Any], bool] | None = None,
        after: int = 0,
    ) -> None:
        """The next ``times`` operations ``op`` for which ``match`` returns True fail with
        ``error`` (default: a CorruptFileError record): ``"open"`` (``match`` gets the
        ``StatsRequest``; every column fails) or ``"scan"`` (``match`` gets the scanned refs;
        after ``after`` partials)."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeStats).",
                hint="Other objects in the file may still be readable.",
                detail="injected failure",
            )
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._failures.append(_Failure(op, error, times, match, after))

    def restart_scan(self, *, after: int = 0) -> None:
        """The next worker scan that has delivered ``after`` partials answers
        ``WORKER_RESTARTED``: resubmitted once from row 0; a second restart is a crash."""
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._restarts.append(after)

    def set_worker_available(self, available: bool) -> None:
        """Degraded mode (``False``): worker scans make their columns ``"unavailable"``,
        running ones too."""
        self._worker_available = bool(available)
        if not available:
            for run in [r for r in self._runs.values() if r.worker and not r.ended]:
                self._end_run(run)
                self._set_waiting(run, "unavailable", reason=UNAVAILABLE_TEXT)
                self._emit(run)

    def crash_worker(self) -> None:
        """The worker crashed: every running worker scan fails with ``WorkerCrashed``, the
        cleanup of the process's temporary files is recorded and the next process gets a new
        pid."""
        pid = self.worker_pid
        self.worker_pid += 1
        runs = [r for r in self._runs.values() if r.worker and not r.ended]
        for run in runs:
            self._end_run(run)
            self._set_waiting(run, "failed", error=WORKER_CRASHED)
            self._emit(run)
        if runs:
            self.cleanups.append(pid)

    def mark_cached(self, file_id: int, refs: Sequence[ColumnRef]) -> None:
        """``refs`` are in the fake's cache: a request finds them exact at once (flow A)."""
        rec = self._file(file_id)
        if rec is None or rec.path is None:
            raise FileGoneError(f"file {file_id}")
        for ref in refs:
            self._cached.add((rec.path, ref))

    def is_cached(self, file_id: int, ref: ColumnRef) -> bool:
        rec = self._file(file_id)
        return rec is not None and rec.path is not None and (rec.path, ref) in self._cached

    def calls(self, op: str) -> list[FakeStatsRequest]:
        """Logged calls of the StatsPort method ``op``."""
        return [r for r in self.requests if r.op == op]

    @property
    def pending(self) -> int:
        """Results scheduled but not delivered yet."""
        return sum(1 for s in self._scheduled if not s.dropped)

    def deliver(self, max_items: int | None = None) -> int:
        """Deliver scheduled results now, oldest first (also while ``paused``); returns how
        many ran (continuations they schedule included, within ``max_items``)."""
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
        return self._gens.get(view, 0)

    def close(self) -> None:
        """End of test: drop scheduled results, finish tasks, close handles."""
        if self._closed:
            return
        self._closed = True
        for item in list(self._scheduled):
            self._drop(item)
        self._scheduled.clear()
        self._sync.clear()
        for run in list(self._runs.values()):
            self._end_run(run)
        self._runs.clear()
        for rec in list(self._files.values()):
            self._close_rec(rec)
        self._files.clear()
        if self._slicer is not None:
            self._slicer.close()
            self._slicer = None

    def shutdown(self) -> None:
        """``StatsService.shutdown``: same as :meth:`close`."""
        self.close()

    # ------------------------------------------------------------------ StatsPort
    def bump(self, view: ViewKey) -> int:
        gen = self._gens.get(view, 0) + 1
        self._gens[view] = gen
        self._log("bump", view=view, gen=gen)
        self._stop_view(view)
        return gen

    def request(self, request: StatsRequest) -> None:
        view = request.view
        self._log("request", request=request)
        if self._closed or request.gen < self._gens.get(view, 0):
            return  # an older generation: dropped unanswered
        self._gens[view] = request.gen
        self._stop_view(view)
        run = _Run(view, request.gen, request)
        run.cols = [
            _Col(ref, label) for ref, label in zip(request.refs, request.labels, strict=True)
        ]
        self._runs[view] = run
        self._later("open", lambda: self._open_done(run), view=view, key=("stats-open", view))

    def stop(self, view: ViewKey) -> None:
        self._log("stop", view=view)
        run = self._runs.get(view)
        if run is None or self._closed:
            return
        self._halt(run)

    def cancel(self, view: ViewKey) -> None:
        self._log("cancel", view=view)
        self._stop_view(view)

    def end_raise(self, view: ViewKey) -> None:
        self._log("end_raise", view=view)

    def worker_available(self) -> bool:
        return self._worker_available

    # ------------------------------------------------------------------ scheduling
    def _log(self, op: str, **args: Any) -> None:
        self.requests.append(FakeStatsRequest(op, args))

    def _later(
        self, op: str, fn: Callable[[], None], *, view: ViewKey | None, key: Hashable | None = None
    ) -> None:
        if key is not None:
            for other in [s for s in (*self._scheduled, *self._sync) if s.key == key]:
                self._drop(other)
        item = _Scheduled(op, fn, view, key)
        if self._closed:
            item.dropped = True
            return
        delay = self.op_delays.get(op, self.delay_ms)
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

    def _stop_view(self, view: ViewKey) -> None:
        for item in [s for s in (*self._scheduled, *self._sync) if s.view == view]:
            self._drop(item)
        run = self._runs.pop(view, None)
        if run is not None:
            self._end_run(run)

    def _safe(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            log.exception("FakeStats result failed")

    def _injected(self, op: str, subject: object, done: int = 0) -> ErrorInfo | None:
        for failure in self._failures:
            if failure.times <= 0 or failure.op != op or failure.after != done:
                continue
            if failure.match is not None and not failure.match(subject):
                continue
            failure.times -= 1
            return failure.error
        return None

    def _live(self, run: _Run) -> bool:
        return (
            not self._closed
            and not run.ended
            and self._runs.get(run.view) is run
            and self._gens.get(run.view, 0) == run.gen
        )

    def _emit(self, run: _Run) -> None:
        if self._closed or self._runs.get(run.view) is not run:
            return
        if self._gens.get(run.view, 0) != run.gen:
            return
        update = StatsUpdate(
            run.view, run.gen, tuple(c.state() for c in run.cols), restarted=run.announce
        )
        run.announce = False
        self.updated.emit(update)

    def _end_run(self, run: _Run) -> None:
        """The run ends: its scan payloads still scheduled are dropped, its task finished."""
        run.ended = True
        if self._runs.get(run.view) is run:
            for item in [s for s in (*self._scheduled, *self._sync) if s.view == run.view]:
                if item.op == "scan":
                    self._drop(item)
        if run.task_id is not None and self.tasks is not None:
            self.tasks.finish(run.task_id)
        run.task_id = None

    def _set_waiting(
        self,
        run: _Run,
        phase: StatsPhase,
        *,
        reason: str | None = None,
        error: ErrorInfo | None = None,
    ) -> None:
        for col in run.cols:
            if col.phase in _WAITING:
                col.phase = phase
                col.reason = reason
                col.error = error

    def _halt(self, run: _Run) -> None:
        """Stop: the waiting columns become ``"stopped"`` with their last partial."""
        for item in [s for s in (*self._scheduled, *self._sync) if s.view == run.view]:
            self._drop(item)
        self._end_run(run)
        self._set_waiting(run, "stopped")
        self._later("stop", lambda: self._emit(run), view=None)

    # ------------------------------------------------------------------ files
    def _file(self, file_id: int) -> _File | None:
        rec = self._files.get(file_id)
        file_path = getattr(self.browse, "file_path", None)
        browse_path = file_path(file_id) if file_path is not None else None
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

    def _forget_file(self, file_id: int) -> None:
        for view, run in list(self._runs.items()):
            if run.request.file_id == file_id:
                self.bump(view)
        rec = self._files.get(file_id)
        if rec is not None:
            self._close_rec(rec)

    def _on_file_closed(self, event: Any) -> None:
        self._forget_file(int(event.file_id))

    def _on_file_changed(self, event: Any) -> None:
        self._forget_file(int(event.file_id))

    def _on_file_state(self, event: Any) -> None:
        if getattr(event, "state", None) in ("changed", "gone"):
            self._forget_file(int(event.file_id))

    # ------------------------------------------------------------------ open
    def _resolve(self, rec: _File, col: _Col) -> None:
        """What the real service's open finds of ``col``."""
        handle = self._handle(rec)
        ref = col.ref
        info = self.slicer.info(handle, ref.path)
        specs = column_specs_of(handle, self.slicer, info.path)
        spec: ColumnSpec | None = next((s for s in specs if s.member_path == ref.member), None)
        shape = info.shape
        if spec is None:
            if ref.member or not specs:
                wanted = ".".join(ref.member)
                raise ObjectNotFoundError(ref.path, detail=f"no compound member {wanted!r}")
            spec = specs[0]
        if (
            info.is_empty
            or shape is None
            or shape == ()
            or math.prod(shape) == 0
            or plottable(spec) is not None
            or (spec.member_path != ref.member)
        ):
            col.phase = "not_numeric"
            col.reason = NOT_NUMERIC_TEXT
            col.rows_total = int(shape[ref.axis]) if shape else 0
            return
        n = int(shape[ref.axis])
        col.rows_total = n
        col.axis = axis_for(spec, ref.part, name=ref.label(specs))
        fill = self.slicer.fill_runs(handle, info.path, axis=ref.axis, index=ref.index)
        col.decode = ps.decode_estimate(info, fill, 0, n)
        if (rec.path, ref) in self._cached or (
            fill is not None and fill.constant and fill.fill is not None
        ):
            col.exact_stats = self._compute(rec, [ref], n)[0]
            col.stats = col.exact_stats
            col.phase = "exact"
            col.rows_done = n

    def _open_done(self, run: _Run) -> None:
        if not self._live(run):
            return
        rec = self._file(run.request.file_id)
        error = self._injected("open", run.request)
        if rec is None and error is None:
            error = error_info(FileGoneError(f"file {run.request.file_id}"))
        if error is not None or rec is None:
            assert error is not None
            for col in run.cols:
                col.phase, col.error = "failed", error
            self._end_run(run)
            self._emit(run)
            return
        for col in run.cols:
            try:
                self._resolve(rec, col)
            except TinyH5Error as exc:
                col.phase, col.error = "failed", error_info(exc, file_path=rec.path)
        run.scanned = [i for i, c in enumerate(run.cols) if c.phase == "queued"]
        if not run.scanned:
            self._end_run(run)
            self._emit(run)
            return
        run.worker = sum(run.cols[i].decode for i in run.scanned) > self.io_scan_max_bytes
        if run.worker and not self._worker_available:
            self._set_waiting(run, "unavailable", reason=UNAVAILABLE_TEXT)
            self._end_run(run)
            self._emit(run)
            return
        self._emit(run)
        self._start_scan(run, restarted=False)

    # ------------------------------------------------------------------ scans
    def _compute(self, rec: _File, refs: Sequence[ColumnRef], n: int) -> list[ColumnStats]:
        """Exact statistics of ``refs`` (one dataset) by a ``plot_scan`` scan."""
        handle = self._handle(rec)
        path = normalize_path(refs[0].path)
        specs = column_specs_of(handle, self.slicer, path)
        spec = ScanSpec(
            view=("stats-fake", 0), gen=0, scan_id=1, path=path, refs=tuple(refs),
            roles=tuple("y" for _ in refs), n=n, pyramid=False, emit_from=1, ui_from=1,
            file_levels=(), cache_dir=None, cache_cap=0, cache_min_free=0, cache_final=None,
            cache_key=None, min_cache_s=0.0, hist=None, density=None, known_stats=(),
            partial_ms=0.0, hist_ms=0.0, density_ms=0.0,
        )  # fmt: skip
        state = ps.plan_scan(self.slicer, handle, spec, columns=specs)
        try:
            while ps.scan_step(state, self.slicer, handle, check=lambda: None):
                pass
            return list(ps.scan_result(state).stats)
        finally:
            ps.close_scan(state)

    def _start_scan(self, run: _Run, *, restarted: bool) -> None:
        rec = self._file(run.request.file_id)
        if rec is None:
            return
        refs = tuple(run.cols[i].ref for i in run.scanned)
        run.pid = self.worker_pid if run.worker else 0
        self.scans.append(FakeStatsScan(run.view, run.gen, refs, run.worker, run.pid, restarted))
        if run.worker and self.tasks is not None and run.task_id is None:
            name = posixpath.basename(normalize_path(refs[0].path)) or "/"
            view, gen = run.view, run.gen
            run.task_id = self.tasks.add(
                f"Computing statistics of {name}",
                lambda: self._task_cancel(view, gen),
                show_after_ms=300,
            )
        run.partials = 0
        self._later("scan", lambda: self._scan_part(run), view=run.view)

    def _task_cancel(self, view: ViewKey, gen: int) -> None:
        run = self._runs.get(view)
        if run is not None and run.gen == gen:
            run.task_id = None
            self._halt(run)

    def _scan_part(self, run: _Run) -> None:
        if not self._live(run):
            return
        rec = self._file(run.request.file_id)
        if rec is None:
            return
        cols = [run.cols[i] for i in run.scanned]
        refs = tuple(c.ref for c in cols)
        if any(c.exact_stats is None for c in cols):
            try:
                stats = self._compute(rec, refs, cols[0].rows_total)
            except TinyH5Error as exc:
                self._end_run(run)
                self._set_waiting(run, "failed", error=error_info(exc, file_path=rec.path))
                self._emit(run)
                return
            for col, value in zip(cols, stats, strict=True):
                col.exact_stats = value
        error = self._injected("scan", refs, run.partials)
        if error is not None:
            self._end_run(run)
            self._set_waiting(run, "failed", error=error)
            self._emit(run)
            return
        if run.worker and run.partials in self._restarts:
            self._restarts.remove(run.partials)
            self.cleanups.append(self.worker_pid)
            self.worker_pid += 1
            run.restarts += 1
            if run.restarts > 1:
                self._end_run(run)
                crashed = dataclasses.replace(
                    _RESTARTED,
                    kind="WorkerCrashed",
                    user_message="The background worker stopped unexpectedly.",
                )
                self._set_waiting(run, "failed", error=crashed)
                self._emit(run)
                return
            for col in cols:
                col.phase, col.rows_done = "queued", 0
            run.announce = True
            self._emit(run)
            self._start_scan(run, restarted=True)
            return
        n = cols[0].rows_total
        if run.partials < self.scan_parts:
            run.partials += 1
            done = n * run.partials // (self.scan_parts + 1)
            for col in cols:
                if col.phase in _WAITING and col.exact_stats is not None:
                    col.phase = "scanning"
                    col.stats = dataclasses.replace(col.exact_stats, exact=False, scanned_rows=done)
                    col.rows_done = done
            if run.task_id is not None and self.tasks is not None:
                self.tasks.set_progress(run.task_id, done / n if n else None)
            self._emit(run)
            self._later("scan", lambda: self._scan_part(run), view=run.view)
            return
        for col in cols:
            if col.phase in _WAITING:
                col.phase = "exact"
                col.stats = col.exact_stats
                col.rows_done = n
        if run.worker and rec.path is not None and refs:
            self._cached.add((rec.path, refs[0]))  # one cache file per scan (M4)
        self._end_run(run)
        self._emit(run)

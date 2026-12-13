"""The data export for tests (Milestone 5a contract 4.3, 3.6, 8.1.2).

* :func:`export_handler`: ``WOp.EXPORT`` for ``FakeWorker(step_jobs=...)`` (:func:`handlers`),
  run as the child's ``worker_main`` runs it: ``export_jobs.plan_export`` on the fake process's
  Slicer and file handle (a matrix gets ``Slicer.plane_tiles`` of the grid's plane as its
  ``TileMap``), one ``export_step`` per step with ``check()`` before every read, a
  ``DataExportProgress`` yielded when its cadence is due, the finish as a step of its own, and
  ``abort_export`` in the generator's ``finally`` (no part file is left by a cancel, a failure
  or a closed file).
* :func:`export_spec`: the ``ExportSpec`` the export dialog builds from a dataset's grid in
  file order (every column, all rows unless given), from metadata only.
* :class:`FakeExport`: an ``ExportPort`` with ``ExportService``'s signals (``progress``,
  ``finished``, ``failed``), for UI tests without the worker.

**FakeExport.** ``start`` refuses a busy target and a running id (``ValueError``, the real
service's text), then delivers ``parts`` progress records (``rows_done`` at ``k / (parts + 1)``
of the rows) and the end: ``finished`` with a ``DataExportDone`` (``rows_total`` rows,
``done_bytes`` bytes), or, with ``write=True``, the export really run in this process on the
file ``browse.file_path(file_id)`` names (``export_jobs`` on a core Slicer; the target is
written and the real ``DataExportDone`` or error delivered). With ``tasks`` each export
registers its task (the caller's label, progress, Cancel). :meth:`FakeExport.cancel` ends the
task at once and delivers ``failed(cancelled=True)`` with the worker's ``Cancelled`` error, or
``finished`` when :meth:`FakeExport.finish_race` armed the race of 3.6 #5. Failures:
``fail("start", error)`` fails the next start (delivered like a result); ``fail("run", error,
after=k)`` after ``k`` progress records. :meth:`crash_worker` fails the running exports with
``WorkerCrashed`` and records their part files in :attr:`cleanups` (``job_export_cleanup``);
:meth:`restart_worker` restarts them once from their first row (a second restart is a crash; a
cancelled one ends cancelled); :meth:`set_worker_available` (``False``) fails later starts with
``WorkerUnavailable``. The browse port's ``fileClosed``, ``fileRefreshed`` and
``fileStateChanged`` (changed, gone) fail the file's running exports with the real service's
file errors. Delivery: after ``delay_ms`` through a ``QTimer`` single shot (``0`` still waits
for the event loop; ``None`` delivers synchronously, before the call returns); with ``paused``
results wait for :meth:`deliver` or :meth:`resume`. Every call is logged in :attr:`requests`
(:meth:`calls`).

Thread: UI.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import logging
import os
import posixpath
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.plot_steps import column_specs_of
from tests.fakes.worker import (
    STEP_CANCELLED,
    WORKER_CRASHED,
    WORKER_UNAVAILABLE,
    StepHandler,
    StepJob,
)
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import FileHandle, LocalH5File
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import export_jobs as ej
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.export_service import (
    busy_text,
    closed_error,
    refreshed_error,
    target_key,
)
from tinyh5.services.export_types import (
    DataExportDone,
    DataExportFailed,
    DataExportProgress,
    ExportFormat,
    ExportScope,
    ExportSpec,
    part_path,
)
from tinyh5.services.gridgeom import CellRange, SliceSpec
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_protocol import WOp, WRequest

__all__ = [
    "FakeExport",
    "FakeExportOp",
    "FakeExportRequest",
    "export_handler",
    "export_spec",
    "handlers",
    "plan_with_tiles",
]

log = logging.getLogger("tinyh5.fakes.export")

type FakeExportOp = Literal["start", "run"]

_RESTARTED: Final = plain_error(
    "WorkerRestarted",
    "The background worker was restarted before this work finished.",
    hint="TinyH5 restarted it. Try again.",
)


# ---------------------------------------------------------------------------------- worker side
def plan_with_tiles(slicer: Slicer, handle: FileHandle, spec: ExportSpec) -> ej.ExportState:
    """``plan_export`` with the grid plane's written tiles of a matrix as its ``TileMap``, as
    the worker plans (``WorkerLoop._plan_export``)."""
    ss = spec.slice_spec
    tiles: ej.TileMap | None = None
    if ss.row_dim >= 0 and ss.col_dim is not None and not (spec.all_dims and spec.fmt == "npy"):
        tiles = slicer.plane_tiles(handle, spec.path, dims=(ss.row_dim, ss.col_dim), index=ss.index)
    return ej.plan_export(slicer, handle, spec, tiles=tiles)


def export_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """``WOp.EXPORT`` as ``worker_main`` runs it (module docstring)."""
    spec = request.spec
    if not isinstance(spec, ExportSpec):
        raise TypeError(f"an EXPORT carries an ExportSpec, not {type(spec).__name__}")
    job.check()
    slicer = job.slicer
    state = plan_with_tiles(slicer, job.handle(), spec)
    try:
        yield None
        while ej.export_step(state, slicer, job.handle(), check=job.check):
            yield ej.export_progress(state, now=time.monotonic())
        yield None  # the finish is a step of its own
        return ej.finish_export(state)
    finally:
        ej.abort_export(state)


def handlers() -> Mapping[WOp, StepHandler]:
    """``FakeWorker(step_jobs=handlers())``: the export's handler."""
    return {WOp.EXPORT: export_handler}


def export_spec(
    file_path: str | Path,
    dataset: str,
    out: str | Path,
    *,
    fmt: ExportFormat = "csv",
    rows: tuple[int, int] | None = None,
    header: bool = True,
    row_label: str | None = "row",
    export_id: int = 1,
    runs: tuple[tuple[int, int], ...] | None = None,
    slice_spec: SliceSpec | None = None,
    open_paths: tuple[str, ...] = (),
    scope: ExportScope = "rows",
    ranges: tuple[CellRange, ...] = (),
    all_dims: bool = False,
    allowance: int = 0,
    pid: int | None = None,
    budget: MemoryBudget | None = None,
) -> ExportSpec:
    """The ``ExportSpec`` of ``dataset`` as the dialog builds it from the grid (module
    docstring): the dataset's default slice (``SliceSpec.default``) unless ``slice_spec`` is
    given, every column (``runs`` in file order by default), rows ``rows`` (default all), the
    part file of export ``export_id`` of process ``pid`` (default this one). Metadata only."""
    own = budget if budget is not None else MemoryBudget(64 * MiB)
    slicer = Slicer(own)
    try:
        with LocalH5File(str(file_path), own) as handle:
            info = slicer.info(handle, dataset)
            columns = column_specs_of(handle, slicer, dataset)
    finally:
        slicer.close()
    shape = info.shape if info.shape is not None else (0,)
    record = len(columns) > 1 or bool(columns and columns[0].member)
    ss = slice_spec if slice_spec is not None else SliceSpec.default(shape, compound=record)
    chosen: tuple[ColumnSpec, ...]
    if ss.col_dim is not None and not record:
        ncols = ss.shape[ss.col_dim]
        chosen = (columns[0],)
        texts: tuple[str, ...] = ()
    elif record:
        ncols = len(columns)
        chosen = columns
        texts = tuple(c.name for c in columns)
    else:
        ncols = 1
        chosen = (columns[0],)
        texts = (info.name,)
    if runs is None:
        runs = ((0, ncols),)
    if record and runs != ((0, ncols),):
        chosen = tuple(columns[a + k] for a, n in runs for k in range(n))
        texts = tuple(c.name for c in chosen)
    total = sum(n for _, n in runs)
    nrows = ss.shape[ss.row_dim] if ss.row_dim >= 0 else 1
    r0, r1 = rows if rows is not None else (0, nrows)
    out_path = str(out)
    return ExportSpec(
        export_id=export_id,
        path=info.path,
        out_path=out_path,
        part_path=part_path(out_path, export_id, os.getpid() if pid is None else pid),
        open_paths=open_paths,
        fmt=fmt,
        scope=scope,
        slice_spec=ss,
        row_spans=((r0, r1),),
        col_spans=((0, total),),
        col_runs=runs,
        ranges=ranges,
        columns=chosen,
        header_texts=texts,
        row_label=row_label,
        header=header,
        precisions=tuple(None for _ in chosen),
        all_dims=all_dims,
        allow_temporary_budget=allowance,
    )


# ---------------------------------------------------------------------------------- the fake port
@dataclass
class FakeExportRequest:
    op: str  #: the ExportPort method name
    args: dict[str, Any]


@dataclass
class _Failure:
    op: str
    error: ErrorInfo
    times: int
    match: Callable[[ExportSpec], bool] | None
    after: int


@dataclass(eq=False)
class _Scheduled:
    fn: Callable[[], None]
    export_id: int
    dropped: bool = False


@dataclass(eq=False)
class _Run:
    file_id: int
    spec: ExportSpec
    label: str
    target: str
    task: int | None = None
    parts: int = 0  #: progress records delivered (since the last restart)
    cancelled: bool = False
    restarts: int = 0
    ending: ErrorInfo | None = None  #: a file event ended it
    failure: _Failure | None = None  #: an injected "run" failure
    race: bool = False  #: a cancel still ends in ``finished`` (3.6 #5)
    ended: bool = False
    history: list[str] = field(default_factory=list)

    @property
    def export_id(self) -> int:
        return self.spec.export_id


class FakeExport(QObject):
    """ExportPort fake with ``ExportService``'s signals. Thread: UI."""

    progress = Signal(object)  # DataExportProgress
    finished = Signal(object)  # DataExportDone
    failed = Signal(object)  # DataExportFailed

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        browse: object | None = None,
        tasks: TaskRegistry | None = None,
        delay_ms: int | None = 0,
        parts: int = 2,
        write: bool = False,
        done_bytes: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.browse = browse
        self.tasks = tasks
        #: Delay of every delivery; ``None`` delivers synchronously.
        self.delay_ms = delay_ms
        #: While True deliveries wait for :meth:`deliver` / :meth:`resume`.
        self.paused = False
        #: Progress records of an export before its end.
        self.parts = int(parts)
        #: Run the exports for real (``export_jobs`` in this process) at their end.
        self.write = bool(write)
        #: ``DataExportDone.nbytes`` of an export not written (default: 8 bytes per cell).
        self.done_bytes = done_bytes
        #: Every ExportPort call, in order.
        self.requests: list[FakeExportRequest] = []
        #: The spec of every export started, in order.
        self.started: list[ExportSpec] = []
        #: Part files whose cleanup the real service would have submitted.
        self.cleanups: list[str] = []
        self._worker_available = True
        self._failures: list[_Failure] = []
        self._races = 0
        self._runs: dict[int, _Run] = {}
        self._scheduled: list[_Scheduled] = []
        self._sync: collections.deque[_Scheduled] = collections.deque()
        self._draining = False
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
    def fail(
        self,
        op: FakeExportOp,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[ExportSpec], bool] | None = None,
        after: int = 0,
    ) -> None:
        """The next ``times`` exports for which ``match`` (given the spec) returns True fail
        with ``error`` (default: a CorruptFileError record): ``"start"`` at once (delivered
        like a result), ``"run"`` after ``after`` progress records."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeExport).",
                hint="Other objects in the file may still be readable.",
            )
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._failures.append(_Failure(op, error, times, match, after))

    def finish_race(self, times: int = 1) -> None:
        """The next ``times`` cancels lose the race of 3.6 #5: the export finished first, so
        ``finished`` arrives instead of ``failed(cancelled=True)``."""
        self._races += int(times)

    def set_worker_available(self, available: bool) -> None:
        """Degraded mode (``False``): later starts fail with ``WorkerUnavailable``."""
        self._worker_available = bool(available)

    def crash_worker(self) -> None:
        """The worker crashed: every running export fails with ``WorkerCrashed`` (cancelled
        ones with ``cancelled=True``); their part files are recorded in :attr:`cleanups`."""
        for run in [r for r in self._runs.values() if not r.ended]:
            self.cleanups.append(run.spec.part_path)
            error = run.ending if run.ending is not None else WORKER_CRASHED
            self._end(run, error=error, cancelled=run.cancelled)

    def restart_worker(self) -> None:
        """The client restarted the worker: every running export is answered
        ``WORKER_RESTARTED`` (part files recorded in :attr:`cleanups`); one nobody cancelled
        starts again from its first row (once; a second restart is a crash)."""
        for run in [r for r in self._runs.values() if not r.ended]:
            self.cleanups.append(run.spec.part_path)
            if run.cancelled:
                self._end(run, error=_RESTARTED, cancelled=True)
            elif run.ending is not None:
                self._end(run, error=run.ending)
            elif run.restarts:
                error = dataclasses.replace(
                    _RESTARTED,
                    kind="WorkerCrashed",
                    user_message="The background worker stopped unexpectedly.",
                )
                self._end(run, error=error)
            else:
                run.restarts += 1
                run.parts = 0
                run.history.append("restarted")
                self._drop_scheduled(run.export_id)
                if run.task is not None and self.tasks is not None:
                    self.tasks.set_progress(run.task, 0.0)
                self._schedule(run.export_id, functools.partial(self._tick, run))

    def calls(self, op: str | None = None) -> list[FakeExportRequest]:
        """The logged calls, of ``op`` only when given."""
        return [r for r in self.requests if op is None or r.op == op]

    def deliver(self, max_items: int | None = None) -> int:
        """While :attr:`paused`: deliver held results (oldest first); returns how many."""
        done = 0
        while self._scheduled and (max_items is None or done < max_items):
            item = self._scheduled.pop(0)
            if item.dropped:
                continue
            self._run(item)
            done += 1
        return done

    def resume(self) -> None:
        """Stop pausing and deliver every held result."""
        self.paused = False
        self.deliver()

    def pending(self) -> int:
        """Deliveries waiting (paused or for their timer)."""
        return sum(1 for item in self._scheduled if not item.dropped)

    # ------------------------------------------------------------------ ExportPort
    def start(self, file_id: int, spec: ExportSpec, *, label: str) -> int:
        """As ``ExportService.start`` (module docstring)."""
        self.requests.append(
            FakeExportRequest("start", {"file_id": file_id, "spec": spec, "label": label})
        )
        export_id = spec.export_id
        if self._closed:
            return export_id
        if export_id in self._runs and not self._runs[export_id].ended:
            raise ValueError(f"export {export_id} is running already")
        target = target_key(spec.out_path)
        if self.is_target(spec.out_path):
            raise ValueError(busy_text(spec.out_path))
        self.started.append(spec)
        run = _Run(file_id, spec, label, target)
        self._runs[export_id] = run
        error = self._injected("start", spec)
        if error is None and not self._worker_available:
            error = WORKER_UNAVAILABLE
        if error is not None:
            failure = error
            self._schedule(export_id, lambda: self._end(run, error=failure))
            return export_id
        run.failure = self._take_failure("run", spec)
        if self.tasks is not None:
            run.task = self.tasks.add(
                label, lambda: self._on_task_cancel(export_id), show_after_ms=300
            )
            self.tasks.set_progress(run.task, 0.0)
        self._schedule(export_id, lambda: self._tick(run))
        return export_id

    def cancel(self, export_id: int) -> None:
        """As ``ExportService.cancel``: the task ends now; ``failed(cancelled=True)`` (or
        ``finished`` after :meth:`finish_race`) is delivered like a result."""
        self.requests.append(FakeExportRequest("cancel", {"export_id": export_id}))
        run = self._runs.get(export_id)
        if run is None or run.ended or run.cancelled or self._closed:
            return
        run.cancelled = True
        if self._races > 0:
            self._races -= 1
            run.race = True
        self._finish_task(run)
        self._drop_scheduled(export_id)
        self._schedule(export_id, lambda: self._tick(run))

    def is_target(self, out_path: str) -> bool:
        target = target_key(out_path)
        return any(r.target == target and not r.ended for r in self._runs.values())

    def running(self) -> tuple[int, ...]:
        return tuple(i for i, r in self._runs.items() if not r.ended)

    def worker_available(self) -> bool:
        return self._worker_available

    def shutdown(self) -> None:
        """Drop every export without a signal and end every task."""
        self.requests.append(FakeExportRequest("shutdown", {}))
        self._closed = True
        for run in self._runs.values():
            if not run.ended:
                run.ended = True
                self._finish_task(run)
        for item in self._scheduled:
            item.dropped = True
        self._scheduled.clear()

    # ------------------------------------------------------------------ internals
    def _take_failure(self, op: str, spec: ExportSpec) -> _Failure | None:
        for failure in self._failures:
            if failure.op != op or failure.times <= 0:
                continue
            if failure.match is not None and not failure.match(spec):
                continue
            failure.times -= 1
            return failure
        return None

    def _injected(self, op: str, spec: ExportSpec) -> ErrorInfo | None:
        failure = self._take_failure(op, spec)
        return None if failure is None else failure.error

    def _schedule(self, export_id: int, fn: Callable[[], None]) -> None:
        item = _Scheduled(fn, export_id)
        if self.paused:
            self._scheduled.append(item)
            return
        if self.delay_ms is None:
            self._sync.append(item)
            if not self._draining:
                self._draining = True
                try:
                    while self._sync:
                        self._run(self._sync.popleft())
                finally:
                    self._draining = False
            return
        self._scheduled.append(item)
        QTimer.singleShot(int(self.delay_ms), self, lambda: self._fire(item))

    def _fire(self, item: _Scheduled) -> None:
        if self.paused or item.dropped:
            return
        with contextlib.suppress(ValueError):
            self._scheduled.remove(item)
        self._run(item)

    def _run(self, item: _Scheduled) -> None:
        if item.dropped or self._closed:
            return
        item.dropped = True
        try:
            item.fn()
        except Exception:
            log.exception("FakeExport delivery failed")

    def _drop_scheduled(self, export_id: int) -> None:
        for item in self._scheduled:
            if item.export_id == export_id:
                item.dropped = True
        self._scheduled = [i for i in self._scheduled if not i.dropped]

    def _finish_task(self, run: _Run) -> None:
        task, run.task = run.task, None
        if task is not None and self.tasks is not None:
            self.tasks.finish(task)

    def _on_task_cancel(self, export_id: int) -> None:
        run = self._runs.get(export_id)
        if run is not None:
            run.task = None  # the registry removed it
        self.cancel(export_id)

    def _tick(self, run: _Run) -> None:
        """One delivery of ``run``: a progress record, or its end."""
        if run.ended or self._closed:
            return
        if run.cancelled:
            if run.race:
                self._end(run, done=self._done(run))
            else:
                self._end(run, error=STEP_CANCELLED, cancelled=True)
            return
        if run.ending is not None:
            self._end(run, error=run.ending)
            return
        failure = run.failure
        if failure is not None and run.parts >= failure.after:
            self._end(run, error=failure.error)
            return
        total = run.spec.rows_total
        if run.parts < self.parts:
            run.parts += 1
            rows = total * run.parts // (self.parts + 1)
            value = DataExportProgress(run.export_id, rows, total, 0)
            run.history.append(f"progress {rows}")
            if run.task is not None and self.tasks is not None:
                self.tasks.set_progress(run.task, value.fraction)
            self.progress.emit(value)
            self._schedule(run.export_id, lambda: self._tick(run))
            return
        if self.write:
            try:
                done = self._write(run)
            except Exception as exc:
                self._end(run, error=error_info(exc))
                return
            self._end(run, done=done)
            return
        self._end(run, done=self._done(run))

    def _done(self, run: _Run) -> DataExportDone:
        spec = run.spec
        nbytes = self.done_bytes
        if nbytes is None:
            nbytes = spec.rows_total * max(1, spec.ncols) * 8
        return DataExportDone(spec.export_id, spec.out_path, spec.rows_total, nbytes, 1.0)

    def _write(self, run: _Run) -> DataExportDone:
        """Run the export for real in this process (``write=True``)."""
        path_of = getattr(self.browse, "file_path", None)
        file_path = path_of(run.file_id) if path_of is not None else None
        if file_path is None:
            raise TinyH5Error(f"FakeExport has no file {run.file_id} to export from")
        slicer = Slicer(self.budget)
        try:
            with LocalH5File(str(file_path), self.budget) as handle:
                state = plan_with_tiles(slicer, handle, run.spec)
                try:
                    while ej.export_step(state, slicer, handle, check=lambda: None):
                        pass
                    return ej.finish_export(state)
                finally:
                    ej.abort_export(state)
        finally:
            slicer.close()

    def _end(
        self,
        run: _Run,
        *,
        done: DataExportDone | None = None,
        error: ErrorInfo | None = None,
        cancelled: bool = False,
    ) -> None:
        if run.ended:
            return
        run.ended = True
        self._finish_task(run)
        self._drop_scheduled(run.export_id)
        if done is not None:
            run.history.append("finished")
            self.finished.emit(done)
            return
        failure = error if error is not None else STEP_CANCELLED
        run.history.append(f"failed {failure.kind}")
        self.failed.emit(DataExportFailed(run.export_id, run.spec.out_path, failure, cancelled))

    def _file_path(self, file_id: int) -> str:
        path_of = getattr(self.browse, "file_path", None)
        path = path_of(file_id) if path_of is not None else None
        return str(path) if path is not None else f"file {file_id}"

    def _end_by_file(self, file_id: int, error: ErrorInfo) -> None:
        for run in list(self._runs.values()):
            if run.file_id != file_id or run.ended or run.cancelled or run.ending is not None:
                continue
            run.ending = error
            self._finish_task(run)
            self._drop_scheduled(run.export_id)
            self._schedule(run.export_id, functools.partial(self._tick, run))

    def _on_file_closed(self, event: Any) -> None:
        file_id = int(event.file_id)
        self._end_by_file(file_id, closed_error(self._file_path(file_id)))

    def _on_file_refreshed(self, event: Any) -> None:
        file_id = int(event.file_id)
        self._end_by_file(file_id, refreshed_error(self._file_path(file_id)))

    def _on_file_state(self, event: Any) -> None:
        state = getattr(event, "state", None)
        if state not in ("changed", "gone"):
            return
        given = getattr(event, "error", None)
        file_id = int(event.file_id)
        name = posixpath.basename(self._file_path(file_id))
        error = (
            given
            if isinstance(given, ErrorInfo)
            else plain_error(
                "FileChangedError" if state == "changed" else "FileGoneError",
                f"'{name}' changed on disk while it was exported.",
            )
        )
        self._end_by_file(file_id, error)

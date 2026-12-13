"""``ExportService``: data exports as worker step jobs (Milestone 5a contract 4.3, 3.6; UI thread).

It implements ``ExportPort``. :meth:`ExportService.start` submits ``WOp.EXPORT`` (METADATA,
``WRequest.spec`` the :class:`~tinyh5.services.export_types.ExportSpec`) with the file's path and
key and registers the task named by the caller ("Exporting '{name}' to CSV", :func:`task_label`;
shown after 300 ms, progress rows done / rows total, Cancel); the worker plans, writes the part
file in bounded steps, syncs it and renames it onto the target (``export_jobs``). Each started
export ends with exactly one signal: ``finished`` (``DataExportDone``) or ``failed``
(``DataExportFailed``).

* **Busy targets.** A second export to a target a running export writes (paths compared after
  ``normcase(abspath(...))``, no file-system call) is refused: ``start`` raises ``ValueError``
  with 5.3's text (:func:`busy_text`). An export counts as running until its final reply.
* **Cancel** (3.6 #5): :meth:`ExportService.cancel` ends the task at once and cancels the job
  with ``WorkerPort.cancel(rid, keep_reply=True)``, so its final reply still arrives: a
  ``DataExportDone`` (it finished first) is ``finished``; anything else is
  ``failed(cancelled=True)``.
* **Dead workers.** ``WORKER_RESTARTED`` (a restart, or the 3 s kill of an overdue cancel) and
  ``WorkerCrashed`` mean the process may have died with the part file open: the service submits
  ``export_jobs.job_export_cleanup(part_path)`` on the I/O thread (METADATA, view
  :data:`CLEANUP_VIEW`), which deletes it when present (``WorkerUnavailable`` too: harmless).
  An export answered ``WORKER_RESTARTED`` that nobody cancelled is submitted once more after
  that cleanup (the same id and part file, from its first row; the task's progress starts
  over); a second restart fails it as a crash. A crash fails it.
* **Files.** Closing, refreshing or changing (``"changed"``, ``"gone"``) the export's file
  (``BrowseService`` signals) ends the task and cancels the job (``keep_reply``); its final
  reply then becomes ``failed`` with the file's error (closed: "'{file}' was closed before the
  export finished.", refreshed: "... was refreshed ...", changed or gone: the browse service's
  error), or ``finished`` when the export completed first. A ``Cancelled`` reply nobody asked
  for (the worker closed the file under the export, ``CLOSE_FILE``) is the same failure.
  Navigating elsewhere does not touch an export.
* **Shutdown** (``AppServices.shutdown``, 3.9): every running job is cancelled without asking
  (the worker's generator deletes its part file; quitting needs no answer), every task ends,
  nothing is emitted afterwards.

Replies are checked before anything is applied (the export still running, the reply its
current request's). Thread: UI (every method, signal and callback).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.export_jobs import job_export_cleanup
from tinyh5.services.export_types import (
    DataExportDone,
    DataExportFailed,
    DataExportProgress,
    ExportFormat,
    ExportSpec,
)
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import BrowsePort, WorkerPort
from tinyh5.services.requests import Outcome, Priority, ViewKey
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileOpened
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

__all__ = [
    "CLEANUP_VIEW",
    "LABEL_CHARS",
    "TASK_SHOW_AFTER_MS",
    "ExportService",
    "busy_text",
    "closed_error",
    "refreshed_error",
    "target_key",
    "task_label",
]

log = logging.getLogger(__name__)

#: Longest task label (contract 4.3).
LABEL_CHARS: Final = 120
#: The export task is listed once it is this old (as the other worker tasks, 3.3, 3.5).
TASK_SHOW_AFTER_MS: Final = 300
#: The I/O view of ``job_export_cleanup`` (never bumped: a cleanup is never stale).
CLEANUP_VIEW: Final[ViewKey] = ("export-cleanup", 0)

_CANCELLED: Final = "Cancelled"
_RESTARTED: Final = "WorkerRestarted"
_CRASHED: Final = "WorkerCrashed"
_UNAVAILABLE: Final = "WorkerUnavailable"
#: Replies after which the process may have died with the part file open.
_DEAD_WORKER: Final = frozenset({_RESTARTED, _CRASHED, _UNAVAILABLE})
_ELLIPSIS: Final = "…"
#: The part of a table target after its group (``core.adapters.TABLE_SEP`` + the part).
_TARGET_PART_RE: Final = re.compile("\x00(?:table|index)")


# ---------------------------------------------------------------------------------- texts
def _base(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


def _shorten(text: str, limit: int) -> str:
    """``text`` cut in its middle with an ellipsis to at most ``limit`` characters."""
    if len(text) <= limit:
        return text
    if limit <= len(_ELLIPSIS):
        return text[:limit]
    head = (limit - len(_ELLIPSIS)) // 2
    tail = limit - len(_ELLIPSIS) - head
    return text[:head] + _ELLIPSIS + text[len(text) - tail :]


def task_label(name: str, fmt: ExportFormat) -> str:
    """The export's task, "Exporting '{name}' to CSV" / "… to NPY" (5.3), at most
    :data:`LABEL_CHARS` characters (a long name is cut in its middle). A table target given as
    ``name`` is named by its group's path (Milestone 5b, rule 64)."""
    prefix, suffix = "Exporting '", f"' to {fmt.upper()}"
    name = _plain_label(name)
    return prefix + _shorten(name, LABEL_CHARS - len(prefix) - len(suffix)) + suffix


def _plain_label(text: str) -> str:
    """``text`` with every table target in it named by its group (``"/g\\x00table"`` ->
    ``"/g"``) and any other control character escaped: a task label never shows a NUL
    (rule 64)."""
    if "\x00" in text:
        text = _TARGET_PART_RE.sub("", text)
    return display_text(text)


def busy_text(out_path: str) -> str:
    """5.3's refusal of a target a running export writes."""
    return f"'{_base(out_path)}' is being exported already; choose another name."


def closed_error(file_path: str) -> ErrorInfo:
    """The failure of an export whose HDF5 file was closed before it finished."""
    return plain_error(
        "FileClosedError",
        f"'{_base(file_path)}' was closed before the export finished.",
        hint="Open the file again and export again.",
    )


def refreshed_error(file_path: str) -> ErrorInfo:
    """The failure of an export whose HDF5 file was refreshed (read again) before it
    finished."""
    return plain_error(
        "FileRefreshedError",
        f"'{_base(file_path)}' was refreshed before the export finished.",
        hint="Export again.",
    )


def _changed_error(file_path: str, state: str) -> ErrorInfo:
    """The browse service's own error is used when it gives one; these are its texts."""
    name = _base(file_path)
    if state == "gone":
        return plain_error(
            "FileGoneError",
            f"'{name}' was deleted, moved or replaced while it was open.",
            hint="Reopen the file to continue.",
        )
    return plain_error(
        "FileChangedError",
        f"'{name}' cannot be read because the file changed on disk after it was opened.",
        hint="Use Refresh to read the file again.",
    )


def _crashed(error: ErrorInfo) -> ErrorInfo:
    """A second ``WORKER_RESTARTED`` of one export: reported as the worker's crash."""
    return dataclasses.replace(
        error, kind=_CRASHED, user_message="The background worker stopped unexpectedly."
    )


def _internal(detail: str) -> ErrorInfo:
    return ErrorInfo(
        kind="InternalError",
        user_message="TinyH5 hit an internal error.",
        hint=None,
        detail=detail,
        technical="",
        internal=True,
    )


def target_key(out_path: str) -> str:
    """The form in which targets are compared (no file-system call for an absolute path)."""
    return os.path.normcase(os.path.abspath(out_path))


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _Export:
    """One export from :meth:`ExportService.start` to its final signal."""

    spec: ExportSpec
    file_id: int
    label: str
    file_path: str
    file_key: tuple[int, int, int, int]
    swmr: bool
    target: str
    rid: int = 0  #: the worker request in flight (0: none, e.g. waiting for a cleanup)
    #: Submissions so far; replies and progress are taken from the current one only.
    submission: int = 0
    #: The submission whose reply was handled (a worker may answer inside ``submit``).
    replied: int = 0
    task: int | None = None
    restarted: bool = False  #: submitted again once after WORKER_RESTARTED
    cancelled: bool = False  #: the user's cancel
    ending: ErrorInfo | None = None  #: the file event that ends it
    rows_done: int = 0

    @property
    def export_id(self) -> int:
        return self.spec.export_id


# ---------------------------------------------------------------------------------- service
class ExportService(QObject):
    """Data exports in the worker (implements ``ExportPort``). Thread: UI for every method,
    signal and callback."""

    progress = Signal(object)  # DataExportProgress
    finished = Signal(object)  # DataExportDone
    failed = Signal(object)  # DataExportFailed

    def __init__(
        self,
        worker: WorkerPort,
        io: IoService,
        browse: BrowsePort,
        tasks: TaskRegistry,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = worker
        self._io = io
        self._browse = browse
        self._tasks = tasks
        self._closed = False
        #: export id -> record, in start order
        self._exports: dict[int, _Export] = {}
        #: part files whose cleanup was submitted (tests and the window's diagnostics)
        self.cleanups: list[str] = []
        self._connections: list[tuple[Any, Callable[..., None]]] = []
        for name, slot in (
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_refreshed),
            ("fileStateChanged", self._on_file_state),
        ):
            signal = getattr(browse, name, None)
            if signal is not None:
                signal.connect(slot)
                self._connections.append((signal, slot))

    # ================================================================== ExportPort
    def start(self, file_id: int, spec: ExportSpec, *, label: str) -> int:
        """Run the export of ``spec`` (module docstring); returns ``spec.export_id``. Raises
        ``ValueError`` when its target is being exported already (:func:`busy_text`) or its id
        is running. A file that is not open fails it (``failed`` on the next event-loop
        pass)."""
        export_id = spec.export_id
        if self._closed:
            return export_id
        if export_id in self._exports:
            raise ValueError(f"export {export_id} is running already")
        target = target_key(spec.out_path)
        if any(ex.target == target for ex in self._exports.values()):
            raise ValueError(busy_text(spec.out_path))
        opened = self._file(file_id)
        ex = _Export(
            spec=spec,
            file_id=int(file_id),
            label=_shorten(_plain_label(str(label)), LABEL_CHARS),
            file_path="" if opened is None else opened.path,
            file_key=(0, 0, 0, 0) if opened is None else opened.file_key,
            swmr=False if opened is None else bool(opened.is_swmr),
            target=target,
        )
        self._exports[export_id] = ex
        if opened is None:
            error = closed_error(f"file {file_id}")
            QTimer.singleShot(0, self, functools.partial(self._end_if, ex, error, False))
            return export_id
        ex.task = self._tasks.add(
            ex.label,
            functools.partial(self._on_task_cancel, export_id),
            show_after_ms=TASK_SHOW_AFTER_MS,
        )
        self._tasks.set_progress(ex.task, 0.0)
        self._submit(ex)
        return export_id

    def cancel(self, export_id: int) -> None:
        """The user's cancel (3.6 #5): the task ends now; the final reply decides between
        ``failed(cancelled=True)`` and ``finished``."""
        ex = self._exports.get(export_id)
        if ex is None or self._closed or ex.cancelled:
            return
        ex.cancelled = True
        self._finish_task(ex)
        if ex.rid:
            self._worker_cancel(ex.rid, keep_reply=True)
        # rid 0: a cleanup is running before a resubmission; it ends the export

    def is_target(self, out_path: str) -> bool:
        """Whether a running export writes ``out_path``."""
        target = target_key(out_path)
        return any(ex.target == target for ex in self._exports.values())

    def running(self) -> tuple[int, ...]:
        """The ids of the exports that have not ended, in start order."""
        return tuple(self._exports)

    def worker_available(self) -> bool:
        """Whether the background worker can take exports."""
        return bool(self._worker.available)

    def shutdown(self) -> None:
        """Cancel every running export without asking (the worker deletes their part files),
        end every task and disconnect; nothing is emitted afterwards (contract 3.9)."""
        if self._closed:
            return
        self._closed = True
        exports = list(self._exports.values())
        self._exports.clear()
        for ex in exports:
            self._finish_task(ex)
            if ex.rid:
                self._worker_cancel(ex.rid, keep_reply=False)
                ex.rid = 0
        for signal, slot in self._connections:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connections.clear()

    # ================================================================== internals: jobs
    def _file(self, file_id: int) -> FileOpened | None:
        try:
            return self._browse.file_info(file_id)
        except Exception:
            log.exception("asking for file %s failed", file_id)
            return None

    def _current(self, ex: _Export) -> bool:
        return not self._closed and self._exports.get(ex.export_id) is ex

    def _submit(self, ex: _Export) -> None:
        """Submit ``ex``'s ``WOp.EXPORT`` (METADATA). An in-process worker may answer inside
        ``submit``: the reply is matched by its submission, not by its rid."""
        ex.submission += 1
        n = ex.submission
        try:
            rid = self._worker.submit(
                WOp.EXPORT,
                file_path=ex.file_path,
                file_key=ex.file_key,
                swmr=ex.swmr,
                spec=ex.spec,
                priority=Priority.METADATA,
                on_reply=functools.partial(self._on_reply, ex, n),
                on_progress=functools.partial(self._on_progress, ex, n),
            )
        except Exception:
            log.exception("submitting export %d to the worker failed", ex.export_id)
            ex.rid = 0
            self._end(ex, error=_internal("submitting the export to the worker failed"))
            return
        if ex.replied != n and ex.submission == n and self._current(ex):
            ex.rid = rid

    def _worker_cancel(self, rid: int, *, keep_reply: bool) -> None:
        try:
            self._worker.cancel(rid, keep_reply=keep_reply)
        except Exception:
            log.exception("cancelling worker request %s failed", rid)

    def _waiting(self, ex: _Export, n: int) -> bool:
        """``ex`` is running and submission ``n`` is its current, unanswered one."""
        return self._current(ex) and n == ex.submission and ex.replied != n

    def _on_progress(self, ex: _Export, n: int, progress: WProgress) -> None:
        try:
            if not self._waiting(ex, n):
                return
            if ex.cancelled or ex.ending is not None:
                return
            value = progress.value
            if not isinstance(value, DataExportProgress):
                log.warning("export %d sent progress of %s", ex.export_id, type(value).__name__)
                return
            ex.rows_done = value.rows_done
            if ex.task is not None:
                self._tasks.set_progress(ex.task, value.fraction)
            self.progress.emit(value)
        except Exception:
            log.exception("delivering export progress failed")

    def _on_reply(self, ex: _Export, n: int, reply: WReply) -> None:
        try:
            if not self._waiting(ex, n):
                return
            ex.replied = n
            ex.rid = 0
            if reply.ok:
                if isinstance(reply.value, DataExportDone):
                    self._end(ex, done=reply.value)
                else:
                    kind = type(reply.value).__name__
                    error = _internal(f"the export answered {kind}, not DataExportDone")
                    self._end(ex, error=error, cancelled=ex.cancelled)
                return
            error = reply.error if reply.error is not None else _internal("no export result")
            self._failed_reply(ex, error)
        except Exception:
            log.exception("delivering an export result failed")

    def _failed_reply(self, ex: _Export, error: ErrorInfo) -> None:
        """The final reply of ``ex`` was an error (module docstring)."""
        kind = error.kind
        if kind in _DEAD_WORKER:
            if kind == _RESTARTED and not (ex.cancelled or ex.ending or ex.restarted):
                ex.restarted = True
                ex.rows_done = 0
                if ex.task is not None:
                    self._tasks.set_progress(ex.task, 0.0)
                log.info("export %d answered %s; submitted again", ex.export_id, _RESTARTED)
                self._cleanup(ex, then=functools.partial(self._resubmit, ex, error))
                return
            self._cleanup(ex)
            if kind == _RESTARTED and ex.restarted and not ex.cancelled:
                error = _crashed(error)
        if ex.cancelled:
            self._end(ex, error=error, cancelled=True)
        elif ex.ending is not None:
            self._end(ex, error=ex.ending)
        elif kind == _CANCELLED:  # the worker closed the file under the export
            self._end(ex, error=self._file_error(ex))
        else:
            self._end(ex, error=error)

    def _resubmit(self, ex: _Export, error: ErrorInfo) -> None:
        """After the cleanup of a restarted export: submit it again, unless it was cancelled
        or its file ended it meanwhile."""
        if not self._current(ex):
            return
        if ex.cancelled:
            self._end(ex, error=error, cancelled=True)
        elif ex.ending is not None:
            self._end(ex, error=ex.ending)
        else:
            self._submit(ex)

    def _cleanup(self, ex: _Export, *, then: Callable[[], None] | None = None) -> None:
        """``job_export_cleanup(part_path)`` on the I/O thread, then ``then()``."""
        part = ex.spec.part_path
        self.cleanups.append(part)
        try:
            self._io.submit(
                Priority.METADATA,
                CLEANUP_VIEW,
                functools.partial(job_export_cleanup, part_path=part),
                functools.partial(self._on_cleanup, part, then),
                label=_shorten(f"export cleanup {_base(part)}", LABEL_CHARS),
            )
        except Exception:
            log.exception("submitting the cleanup of %s failed", part)
            if then is not None:
                then()

    def _on_cleanup(self, part: str, then: Callable[[], None] | None, out: Outcome) -> None:
        try:
            if out.ok:
                if out.value:
                    log.info("deleted the part file %s of an export whose worker ended", part)
            elif out.error is not None and out.error.internal:
                log.error("the cleanup of %s failed: %s", part, out.error.detail)
            elif out.error is not None:
                log.warning("the cleanup of %s failed: %s", part, out.error.user_message)
            if then is not None:
                then()
        except Exception:
            log.exception("finishing an export cleanup failed")

    def _end_if(self, ex: _Export, error: ErrorInfo, cancelled: bool) -> None:
        try:
            if self._current(ex):
                self._end(ex, error=error, cancelled=cancelled)
        except Exception:
            log.exception("ending an export failed")

    def _end(
        self,
        ex: _Export,
        *,
        done: DataExportDone | None = None,
        error: ErrorInfo | None = None,
        cancelled: bool = False,
    ) -> None:
        """The final signal of ``ex``: ``finished(done)`` or ``failed``."""
        if self._exports.get(ex.export_id) is ex:
            del self._exports[ex.export_id]
        self._finish_task(ex)
        if self._closed:
            return
        if done is not None:
            self.finished.emit(done)
            return
        failure = error if error is not None else _internal("the export ended without a reason")
        self.failed.emit(DataExportFailed(ex.export_id, ex.spec.out_path, failure, cancelled))

    def _finish_task(self, ex: _Export) -> None:
        task, ex.task = ex.task, None
        if task is not None:
            self._tasks.finish(task)

    def _on_task_cancel(self, export_id: int) -> None:
        """The task's Cancel (the registry removed the task)."""
        try:
            ex = self._exports.get(export_id)
            if ex is None:
                return
            ex.task = None
            self.cancel(export_id)
        except Exception:
            log.exception("cancelling an export failed")

    # ================================================================== internals: files
    def _file_error(self, ex: _Export) -> ErrorInfo:
        """Why the worker stopped ``ex`` on its own: its file is closed, or was refreshed."""
        opened = self._file(ex.file_id)
        if opened is None:
            return closed_error(ex.file_path)
        return refreshed_error(ex.file_path)

    def _end_by_file(self, file_id: int, make_error: Callable[[_Export], ErrorInfo]) -> None:
        """Cancel the exports of ``file_id``; each fails with its file's error unless it
        finished first."""
        for ex in list(self._exports.values()):
            if ex.file_id != file_id or ex.cancelled or ex.ending is not None:
                continue
            ex.ending = make_error(ex)
            self._finish_task(ex)
            if ex.rid:
                self._worker_cancel(ex.rid, keep_reply=True)
            # rid 0: a cleanup is running before a resubmission; it ends the export

    def _on_file_closed(self, event: Any) -> None:
        try:
            self._end_by_file(int(event.file_id), lambda ex: closed_error(ex.file_path))
        except Exception:
            log.exception("ending a closed file's exports failed")

    def _on_file_refreshed(self, event: Any) -> None:
        try:
            self._end_by_file(int(event.file_id), lambda ex: refreshed_error(ex.file_path))
        except Exception:
            log.exception("ending a refreshed file's exports failed")

    def _on_file_state(self, event: Any) -> None:
        try:
            state = getattr(event, "state", None)
            if state not in ("changed", "gone"):
                return
            given = getattr(event, "error", None)

            def error_of(ex: _Export) -> ErrorInfo:
                if isinstance(given, ErrorInfo):
                    return given
                return _changed_error(ex.file_path, str(state))

            self._end_by_file(int(event.file_id), error_of)
        except Exception:
            log.exception("ending a changed file's exports failed")

"""``SearchService``: the whole-file search as a worker step job (Milestone 5b contract 4.3.1,
3.3 #1 and #7, 3.7; UI thread).

It implements ``SearchPort``. :meth:`SearchService.start` cancels the previous search (one at a
time, cut 1.3 #1), submits ``WOp.SEARCH`` (METADATA, ``WRequest.spec`` the
:class:`~tinyh5.services.search_types.SearchSpec` built from the parsed query) with the file's
path and key, and registers the task "Searching {file} for “{q}”" (:func:`task_label`; shown
after 300 ms, no progress fraction, Cancel stops the search). The worker walks the file in
bounded steps (``search_scan`` on ``core.linkwalk``, rule 67) and sends a ``SearchPart`` after
every step; the service forwards each part of the current search (``partReady``) and ends it
with exactly one ``finished`` (``SearchDone``) or ``failed`` (``SearchFailed``):

* **Stop** (:meth:`SearchService.cancel`, the task's Cancel): the worker job is cancelled (its
  callbacks dropped at once: nothing more is delivered), the task ends, and ``failed`` with
  :data:`SEARCH_STOPPED` (kind ``"Cancelled"``) follows on the next event-loop pass, so a caller
  never sees its own signal inside ``cancel``; it is dropped when a newer search started
  meanwhile.
* **A newer search** (:meth:`SearchService.start` again) cancels the previous one silently: the
  pane resets its list for the new search, and every record carries its ``search_id``.
* **Files** (``BrowseService`` signals ``fileClosed``, ``fileRefreshed``, ``fileStateChanged``
  ``"changed"`` / ``"gone"``): a search of that file is cancelled and fails at once with 5.1's
  text (:func:`closed_error`, :func:`changed_error`). A ``FileChangedError`` or ``FileGoneError``
  the worker answers (a file replaced between steps, 3.7) and a ``Cancelled`` nobody asked for
  (the worker closed the file under the search: ``CLOSE_FILE`` of a close or a refresh) end it
  the same way.
* **The worker**: ``WORKER_RESTARTED`` (a restart, or the kill of an overdue cancel) and
  ``WorkerCrashed`` fail the search with the client's error; it is never submitted again (a step
  job would start over, M4 3.7). A worker that is unavailable at :meth:`SearchService.start`
  fails the search with ``WorkerUnavailable`` on the next event-loop pass (M2's record), as does
  a file that is not open.
* **Shutdown** (``AppServices.shutdown`` stops this service first, 3.9): the current search is
  cancelled, its task ends, browse signals are disconnected; nothing is emitted afterwards.

Replies are checked before anything is applied (the search still the current one, the reply its
request's). Thread: UI (every method, signal and callback).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.ports import BrowsePort, WorkerPort
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.search_types import (
    SearchDone,
    SearchFailed,
    SearchPart,
    SearchQuery,
    SearchSpec,
)
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileOpened
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

__all__ = [
    "QUERY_CHARS",
    "SEARCH_STOPPED",
    "SEARCH_VIEW",
    "TASK_SHOW_AFTER_MS",
    "SearchService",
    "changed_error",
    "closed_error",
    "query_text",
    "task_label",
    "unavailable_error",
]

log = logging.getLogger(__name__)

#: The search service's view (contract 3.9: the pane's search id is its generation).
SEARCH_VIEW: Final[ViewKey] = ("search", 0)
#: The search task is listed once it is this old (3.3 #1).
TASK_SHOW_AFTER_MS: Final = 300
#: Characters of a query shown in a text ("{q}" of 5.1: ``display_text``, then "…").
QUERY_CHARS: Final = 60
#: ``failed``'s error after the user's stop (:meth:`SearchService.cancel`, the task's Cancel).
SEARCH_STOPPED: Final = plain_error("Cancelled", "The search was stopped.")

_CANCELLED: Final = "Cancelled"
_FILE_ERRORS: Final = frozenset({"FileChangedError", "FileGoneError"})
_ELLIPSIS: Final = "…"


# ---------------------------------------------------------------------------------- texts
def _base(path: str) -> str:
    return os.path.basename(path.rstrip("/\\")) or path


def query_text(text: str) -> str:
    """``{q}`` of 5.1: the query as typed, made safe (``display_text``), at most
    :data:`QUERY_CHARS` characters, then "…" when longer. The one copy of the rule: the task
    label here and every text of the search pane (``ui.search.model.display_query``) use it
    (gate 2, review finding 5)."""
    shown = display_text(text[: QUERY_CHARS + 1])
    if len(text) <= QUERY_CHARS and len(shown) <= QUERY_CHARS:
        return shown
    return shown[:QUERY_CHARS] + _ELLIPSIS


def task_label(file_name: str, query: str) -> str:
    """The search's task, "Searching {file} for “{q}”" (3.3 #1)."""
    return f"Searching {display_text(file_name)} for “{query_text(query)}”"


def closed_error(file_name: str) -> ErrorInfo:
    """5.1's failure of a search whose file was closed (the pane clears its results)."""
    return plain_error(
        "FileClosedError", f"The search stopped because {display_text(file_name)} was closed."
    )


def changed_error(file_name: str, kind: str = "FileChangedError", detail: str = "") -> ErrorInfo:
    """5.1's failure of a search whose file was refreshed (``"FileRefreshedError"``), changed
    (``"FileChangedError"``) or deleted, moved or replaced (``"FileGoneError"``); the pane keeps
    its results and offers Search Again."""
    return plain_error(
        kind,
        f"The search stopped because {display_text(file_name)} changed on disk. "
        "Search again to see its current contents.",
        detail=detail,
    )


def unavailable_error() -> ErrorInfo:
    """``WorkerUnavailable`` at start (the client's record, M2)."""
    return plain_error(
        "WorkerUnavailable",
        "Background work stopped: very large groups cannot be counted, searched or listed past "
        "their first links.",
        hint="Restart it, or reopen the file.",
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


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _Search:
    """One search from :meth:`SearchService.start` to its final signal."""

    search_id: int
    file_id: int
    file_name: str
    spec: SearchSpec
    rid: int = 0  #: the worker request in flight (0: none)
    replied: bool = False  #: the reply was handled (a worker may answer inside ``submit``)
    task: int | None = None


# ---------------------------------------------------------------------------------- service
class SearchService(QObject):
    """The whole-file search in the worker (implements ``SearchPort``). Thread: UI for every
    method, signal and callback."""

    partReady = Signal(object)  # noqa: N815  SearchPart (current search only)
    finished = Signal(object)  # SearchDone
    failed = Signal(object)  # SearchFailed

    def __init__(
        self,
        worker: WorkerPort,
        browse: BrowsePort,
        tasks: TaskRegistry,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = worker
        self._browse = browse
        self._tasks = tasks
        self._closed = False
        self._search: _Search | None = None
        #: The last search id handed out (ids start at 1 and only grow).
        self._last_id = 0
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

    # ================================================================== SearchPort
    def start(self, file_id: int, query: SearchQuery) -> int:
        """Search the whole file ``file_id`` for ``query`` (module docstring); returns the new
        search id. The previous search is cancelled silently. A worker that is unavailable or
        a file that is not open fails the search on the next event-loop pass."""
        self._last_id += 1
        search_id = self._last_id
        if self._closed:
            return search_id
        self._drop_current()
        spec = SearchSpec(
            search_id=search_id,
            text=query.text,
            attr_names=bool(query.attr_names),
            attr_values=bool(query.attr_values),
        )
        opened = self._file(file_id)
        if opened is None:
            self._fail_later(search_id, closed_error(self._name_of(file_id)))
            return search_id
        name = opened.display_name or _base(opened.path)
        search = _Search(search_id, int(file_id), name, spec)
        if not self._worker.available:
            self._fail_later(search_id, unavailable_error())
            return search_id
        self._search = search
        search.task = self._tasks.add(
            task_label(name, query.text),
            functools.partial(self._on_task_cancel, search_id),
            show_after_ms=TASK_SHOW_AFTER_MS,
        )
        self._submit(search, opened)
        return search_id

    def cancel(self) -> None:
        """Stop the current search: ``failed`` with :data:`SEARCH_STOPPED` follows on the next
        event-loop pass (unless a newer search started); nothing more is delivered for it."""
        search = self._search
        if search is None or self._closed:
            return
        self._drop_current()
        self._fail_later(search.search_id, SEARCH_STOPPED)

    def current(self) -> tuple[int, int] | None:
        """``(search id, file id)`` of the running search, ``None`` when none runs."""
        search = self._search
        return None if search is None else (search.search_id, search.file_id)

    def available(self) -> bool:
        """Whether the background worker can take a search."""
        return bool(self._worker.available)

    def shutdown(self) -> None:
        """Cancel the running search without a signal, end its task and disconnect; nothing is
        emitted afterwards (contract 3.9)."""
        if self._closed:
            return
        self._closed = True
        self._drop_current()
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

    def _name_of(self, file_id: int) -> str:
        """A name for a file that is not open (its path's base name when the browse service
        still knows it)."""
        try:
            path = self._browse.file_path(file_id)
        except Exception:
            log.exception("asking for the path of file %s failed", file_id)
            path = None
        return _base(path) if path else f"file {file_id}"

    def _submit(self, search: _Search, opened: FileOpened) -> None:
        """Submit ``search``'s ``WOp.SEARCH`` (METADATA). An in-process worker may answer inside
        ``submit``: the callbacks are bound to the record, not to the rid."""
        try:
            rid = self._worker.submit(
                WOp.SEARCH,
                file_path=opened.path,
                file_key=opened.file_key,
                swmr=bool(opened.is_swmr),
                spec=search.spec,
                priority=Priority.METADATA,
                on_reply=functools.partial(self._on_reply, search),
                on_progress=functools.partial(self._on_progress, search),
            )
        except Exception:
            log.exception("submitting search %d to the worker failed", search.search_id)
            if self._search is search:
                self._search = None
            self._finish_task(search)
            error = _internal("submitting the search to the worker failed")
            self._fail_later(search.search_id, error)
            return
        if self._search is search and not search.replied:
            search.rid = rid

    def _drop_current(self) -> None:
        """Cancel the current search's worker job (callbacks dropped) and end its task, without
        a signal."""
        search, self._search = self._search, None
        if search is None:
            return
        self._finish_task(search)
        rid, search.rid = search.rid, 0
        if rid:
            try:
                self._worker.cancel(rid)
            except Exception:
                log.exception("cancelling worker request %s failed", rid)

    def _fail_later(self, search_id: int, error: ErrorInfo) -> None:
        """``failed`` for ``search_id`` on the next event-loop pass, unless a newer search
        started or the service shut down meanwhile."""
        QTimer.singleShot(0, self, functools.partial(self._emit_failed_if_last, search_id, error))

    def _emit_failed_if_last(self, search_id: int, error: ErrorInfo) -> None:
        try:
            if self._closed or search_id != self._last_id:
                return
            self.failed.emit(SearchFailed(search_id, error))
        except Exception:
            log.exception("reporting the end of a search failed")

    def _on_progress(self, search: _Search, progress: WProgress) -> None:
        try:
            if self._search is not search or search.replied or self._closed:
                return
            value = progress.value
            if not isinstance(value, SearchPart) or value.search_id != search.search_id:
                log.warning("search %d sent progress of %s", search.search_id, type(value).__name__)
                return
            self.partReady.emit(value)
        except Exception:
            log.exception("delivering search results failed")

    def _on_reply(self, search: _Search, reply: WReply) -> None:
        try:
            if self._search is not search or search.replied or self._closed:
                return
            search.replied = True
            search.rid = 0
            if reply.ok:
                value = reply.value
                if isinstance(value, SearchDone) and value.search_id == search.search_id:
                    self._end(search, done=value)
                else:
                    kind = type(value).__name__
                    self._end(search, error=_internal(f"the search answered {kind}"))
                return
            error = reply.error if reply.error is not None else _internal("no search result")
            self._end(search, error=self._reply_error(search, error))
        except Exception:
            log.exception("delivering the end of a search failed")

    def _reply_error(self, search: _Search, error: ErrorInfo) -> ErrorInfo:
        """The failure a worker error means for the pane (module docstring)."""
        if error.kind == _CANCELLED:  # nobody asked: the worker closed the file under it
            return self._file_error(search)
        if error.kind in _FILE_ERRORS:
            return changed_error(search.file_name, error.kind, error.detail or error.user_message)
        return error

    def _end(
        self, search: _Search, *, done: SearchDone | None = None, error: ErrorInfo | None = None
    ) -> None:
        """The final signal of ``search``: ``finished(done)`` or ``failed``."""
        if self._search is search:
            self._search = None
        self._finish_task(search)
        if self._closed:
            return
        if done is not None:
            self.finished.emit(done)
            return
        failure = error if error is not None else _internal("the search ended without a reason")
        self.failed.emit(SearchFailed(search.search_id, failure))

    def _finish_task(self, search: _Search) -> None:
        task, search.task = search.task, None
        if task is not None:
            self._tasks.finish(task)

    def _on_task_cancel(self, search_id: int) -> None:
        """The task's Cancel (the registry removed the task)."""
        try:
            search = self._search
            if search is None or search.search_id != search_id:
                return
            search.task = None
            self.cancel()
        except Exception:
            log.exception("stopping a search failed")

    # ================================================================== internals: files
    def _file_error(self, search: _Search) -> ErrorInfo:
        """Why the worker stopped the search on its own: its file is closed, or was
        refreshed."""
        if self._file(search.file_id) is None:
            return closed_error(search.file_name)
        return changed_error(search.file_name, "FileRefreshedError")

    def _end_by_file(self, file_id: int, make_error: Callable[[_Search], ErrorInfo]) -> None:
        """Cancel the search of ``file_id`` and fail it with its file's error."""
        search = self._search
        if search is None or search.file_id != file_id or self._closed:
            return
        error = make_error(search)
        self._drop_current()
        self.failed.emit(SearchFailed(search.search_id, error))

    def _on_file_closed(self, event: Any) -> None:
        try:
            self._end_by_file(int(event.file_id), lambda s: closed_error(s.file_name))
        except Exception:
            log.exception("ending a closed file's search failed")

    def _on_file_refreshed(self, event: Any) -> None:
        try:
            self._end_by_file(
                int(event.file_id), lambda s: changed_error(s.file_name, "FileRefreshedError")
            )
        except Exception:
            log.exception("ending a refreshed file's search failed")

    def _on_file_state(self, event: Any) -> None:
        try:
            state = getattr(event, "state", None)
            if state not in ("changed", "gone"):
                return
            kind = "FileGoneError" if state == "gone" else "FileChangedError"
            given = getattr(event, "error", None)
            detail = given.user_message if isinstance(given, ErrorInfo) else ""
            self._end_by_file(
                int(event.file_id), lambda s: changed_error(s.file_name, kind, detail)
            )
        except Exception:
            log.exception("ending a changed file's search failed")

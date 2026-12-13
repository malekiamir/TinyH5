"""The whole-file search for tests (Milestone 5b contract 4.3.1, 4.3.2, 3.3, 3.7, 8.1.2).

* :func:`search_handler`: ``WOp.SEARCH`` for ``FakeWorker(step_jobs=...)`` (:func:`handlers`),
  run as the child's ``worker_main`` runs it: ``search_scan.plan_search`` on the fake process's
  file handle and budget (a step), then one ``search_step`` per step with ``check()`` and the
  yield rule's ``better_waiting`` / ``others_waiting`` asked of the fake's queue
  (``StepJob.better_waiting``, ``StepJob.others_waiting``), a ``SearchPart`` yielded after every
  step that leaves work, the ``SearchDone`` returned, ``close_search`` in the generator's
  ``finally`` (the walk's lease is released by a cancel, a failure or a closed file).
* :func:`run_search`: the same search run to its end in this process (no worker, nothing
  waiting): the parts and the reply, for comparisons with the worker.
* :class:`FakeSearch`: a ``SearchPort`` with ``SearchService``'s signals (``partReady``,
  ``finished``, ``failed``), for UI tests without the worker.

**FakeSearch.** Each :meth:`FakeSearch.start` takes the oldest script queued with
:meth:`FakeSearch.script` (parts of hits, the reply's hits, counters, a stop reason, or an error
instead of the reply); with none queued it searches the file ``browse.file_path(file_id)`` names
for real (:func:`search_handler`'s steps in this process, one part per step), and without a
browse port or a path it finishes at once with no hit. A newer ``start`` drops the previous
search silently, as the service does; :meth:`FakeSearch.cancel` drops the rest of the current
one and delivers ``failed`` with ``SEARCH_STOPPED``; :meth:`FakeSearch.set_available`
(``False``) fails later starts with ``WorkerUnavailable``; :meth:`FakeSearch.crash_worker` and
:meth:`FakeSearch.restart_worker` fail the running search with ``WorkerCrashed`` /
``WorkerRestarted``. The browse port's ``fileClosed``, ``fileRefreshed`` and
``fileStateChanged`` (changed, gone) fail the file's running search with the service's texts.
Delivery: one item (a part, then the end) per tick, after ``delay_ms`` through a ``QTimer``
single shot (``0`` still waits for the event loop; ``None`` delivers synchronously, before the
call returns); with ``paused`` items wait for :meth:`FakeSearch.deliver` or
:meth:`FakeSearch.resume`. Every call is logged in :attr:`FakeSearch.requests`.

Thread: UI.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import os
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.worker import WORKER_CRASHED, WORKER_RESTARTED, StepHandler, StepJob
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.util import MiB
from tinyh5.services import search_scan as ss
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.ports import BrowsePort
from tinyh5.services.search_service import (
    SEARCH_STOPPED,
    changed_error,
    closed_error,
    unavailable_error,
)
from tinyh5.services.search_types import (
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    SearchSpec,
    StopReason,
)
from tinyh5.services.worker_protocol import WOp, WRequest

__all__ = [
    "FakeSearch",
    "FakeSearchRequest",
    "SearchRun",
    "handlers",
    "run_search",
    "search_handler",
]

log = logging.getLogger("tinyh5.fakes.search")

_NOT_A_SPEC: Final = "a SEARCH request carries a search_types.SearchSpec"


# ---------------------------------------------------------------------------------- worker side
def search_handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
    """``WOp.SEARCH`` as ``worker_main`` runs it (module docstring)."""
    spec = request.spec
    if not isinstance(spec, SearchSpec):
        raise ValueError(_NOT_A_SPEC)
    job.check()
    state = ss.plan_search(job.handle(), spec, job.budget)
    try:
        yield None
        while ss.search_step(
            state,
            job.handle(),
            check=job.check,
            better_waiting=job.better_waiting,
            others_waiting=job.others_waiting,
        ):
            yield ss.search_partial(state)
        return ss.search_result(state)
    finally:
        ss.close_search(state)


def handlers() -> Mapping[WOp, StepHandler]:
    """The step handlers of the search for ``FakeWorker(step_jobs=...)``."""
    return {WOp.SEARCH: search_handler}


@dataclass(frozen=True)
class SearchRun:
    """A search run in process: its parts and its reply."""

    parts: tuple[SearchPart, ...]
    done: SearchDone

    def hits(self) -> list[SearchHit]:
        """Every hit, in the order they were found (parts first, then the reply's)."""
        return [h for part in self.parts for h in part.hits] + list(self.done.hits)


def _never() -> bool:
    return False


def _nothing() -> None:
    return None


def run_search(
    path: str | Path,
    spec: SearchSpec,
    *,
    budget: MemoryBudget | None = None,
    others_waiting: Callable[[], bool] = _never,
) -> SearchRun:
    """``spec`` searched to its end in this process (``others_waiting`` decides where steps end;
    by default nothing waits, so a step ends only for progress)."""
    budget = budget if budget is not None else MemoryBudget(256 * MiB)
    parts: list[SearchPart] = []
    with LocalH5File(str(path), budget) as handle:
        state = ss.plan_search(handle, spec, budget)
        try:
            while ss.search_step(
                state,
                handle,
                check=_nothing,
                better_waiting=_never,
                others_waiting=others_waiting,
            ):
                parts.append(ss.search_partial(state))
            done = ss.search_result(state)
        finally:
            ss.close_search(state)
    return SearchRun(tuple(parts), done)


# ---------------------------------------------------------------------------------- FakeSearch
@dataclass(frozen=True)
class FakeSearchRequest:
    """One logged call: ``op`` is ``"start"``, ``"cancel"`` or ``"shutdown"``."""

    op: str
    search_id: int = 0
    file_id: int = 0
    query: SearchQuery | None = None


@dataclass(frozen=True)
class _Script:
    parts: tuple[tuple[SearchHit, ...], ...]
    done_hits: tuple[SearchHit, ...]
    links_per_part: int
    groups_per_part: int
    errors: int
    error_samples: tuple[tuple[str, str], ...]
    stopped: StopReason | None
    error: ErrorInfo | None


@dataclass(eq=False)
class _Run:
    search_id: int
    file_id: int
    file_name: str
    items: collections.deque[Callable[[], None]] = field(default_factory=collections.deque)
    ended: bool = False
    stopping: bool = False  #: cancelled: only its ``failed`` is left to deliver
    #: the real search's state and handle (``browse`` mode), closed when the run ends
    state: ss.SearchState | None = None
    handle: LocalH5File | None = None


class FakeSearch(QObject):
    """An in-process ``SearchPort`` (module docstring). Thread: UI."""

    partReady = Signal(object)  # noqa: N815  SearchPart
    finished = Signal(object)  # SearchDone
    failed = Signal(object)  # SearchFailed

    def __init__(
        self,
        browse: BrowsePort | None = None,
        *,
        budget: MemoryBudget | None = None,
        delay_ms: int | None = 0,
        paused: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.browse = browse
        #: The budget of a real search's walk (the child's, in the service).
        self.budget = budget if budget is not None else MemoryBudget(256 * MiB)
        self.delay_ms = delay_ms
        self.paused = paused
        #: Every call, in order.
        self.requests: list[FakeSearchRequest] = []
        #: Every record emitted, in order.
        self.emitted: list[SearchPart | SearchDone | SearchFailed] = []
        self._scripts: collections.deque[_Script] = collections.deque()
        self._available = True
        self._closed = False
        self._last_id = 0
        self._run: _Run | None = None
        self._timer_pending = False
        self._connections: list[tuple[Any, Callable[..., None]]] = []
        if browse is not None:
            for name, slot in (
                ("fileClosed", self._on_file_closed),
                ("fileRefreshed", self._on_file_refreshed),
                ("fileStateChanged", self._on_file_state),
            ):
                signal = getattr(browse, name, None)
                if signal is not None:
                    signal.connect(slot)
                    self._connections.append((signal, slot))

    # ------------------------------------------------------------------ configuration
    def script(
        self,
        *parts: Sequence[SearchHit],
        done_hits: Sequence[SearchHit] = (),
        links_per_part: int = 100,
        groups_per_part: int = 1,
        errors: int = 0,
        error_samples: Sequence[tuple[str, str]] = (),
        stopped: StopReason | None = None,
        error: ErrorInfo | TinyH5Error | None = None,
    ) -> None:
        """Queue the next search's script: one ``SearchPart`` per entry of ``parts`` (its
        counters grow by ``links_per_part`` and ``groups_per_part`` each), then ``finished``
        with ``done_hits`` (``stopped``, ``errors``, ``error_samples``), or ``failed`` with
        ``error`` instead."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        self._scripts.append(
            _Script(
                tuple(tuple(p) for p in parts),
                tuple(done_hits),
                int(links_per_part),
                int(groups_per_part),
                int(errors),
                tuple(error_samples),
                stopped,
                error,
            )
        )

    def set_available(self, available: bool) -> None:
        """Whether later starts reach the worker (``False``: they fail ``WorkerUnavailable``)."""
        self._available = bool(available)

    def crash_worker(self) -> None:
        """The worker crashed: the running search fails with ``WorkerCrashed``."""
        self._fail_running(WORKER_CRASHED)

    def restart_worker(self) -> None:
        """The client ended the process: the running search fails with ``WorkerRestarted`` and
        is never searched again."""
        self._fail_running(WORKER_RESTARTED)

    def calls(self, op: str | None = None) -> list[FakeSearchRequest]:
        """Logged calls (of ``op``)."""
        return [r for r in self.requests if op is None or r.op == op]

    @property
    def pending(self) -> int:
        """Items of the running search not delivered yet."""
        run = self._run
        return 0 if run is None else len(run.items)

    def deliver(self, max_items: int | None = None) -> int:
        """Deliver waiting items now (paused mode); returns how many."""
        done = 0
        while (max_items is None or done < max_items) and self._tick():
            done += 1
        return done

    def resume(self) -> None:
        """Leave paused mode and deliver what waits, one item per tick."""
        self.paused = False
        self._schedule()

    # ------------------------------------------------------------------ SearchPort
    def start(self, file_id: int, query: SearchQuery) -> int:
        """As ``SearchService.start`` (module docstring); returns the new search id."""
        self._last_id += 1
        search_id = self._last_id
        self.requests.append(FakeSearchRequest("start", search_id, int(file_id), query))
        if self._closed:
            return search_id
        self._drop_run()
        run = _Run(search_id, int(file_id), self._name(int(file_id)))
        self._run = run
        spec = SearchSpec(search_id, query.text, query.attr_names, query.attr_values)
        if not self._available:
            run.items.append(functools.partial(self._end, run, error=unavailable_error()))
        elif self._scripts:
            self._fill_scripted(run, spec, self._scripts.popleft())
        else:
            self._fill_real(run, spec)
        self._schedule()
        return search_id

    def cancel(self) -> None:
        """As ``SearchService.cancel``: the rest of the running search is dropped and ``failed``
        with ``SEARCH_STOPPED`` follows (next tick)."""
        run = self._run
        self.requests.append(FakeSearchRequest("cancel", 0 if run is None else run.search_id))
        if run is None or run.ended or run.stopping or self._closed:
            return
        run.stopping = True
        self._close_real(run)
        run.items.clear()
        run.items.append(functools.partial(self._end, run, error=SEARCH_STOPPED))
        self._schedule()

    def current(self) -> tuple[int, int] | None:
        run = self._run
        if run is None or run.ended or run.stopping:
            return None
        return run.search_id, run.file_id

    def available(self) -> bool:
        return self._available

    def shutdown(self) -> None:
        """Drop everything; nothing is emitted afterwards."""
        self.requests.append(FakeSearchRequest("shutdown"))
        if self._closed:
            return
        self._closed = True
        self._drop_run()
        for signal, slot in self._connections:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connections.clear()

    # ------------------------------------------------------------------ internals
    def _fill_scripted(self, run: _Run, spec: SearchSpec, script: _Script) -> None:
        links = groups = 0
        for hits in script.parts:
            links += script.links_per_part
            groups += script.groups_per_part
            part = SearchPart(spec.search_id, hits, links, groups, links, script.errors, "/")
            run.items.append(functools.partial(self._part, run, part))
        if script.error is not None:
            run.items.append(functools.partial(self._end, run, error=script.error))
            return
        done = SearchDone(
            spec.search_id,
            script.done_hits,
            links + script.links_per_part,
            groups + script.groups_per_part,
            links + script.links_per_part,
            script.errors,
            script.error_samples,
            script.stopped,
            1.0,
        )
        run.items.append(functools.partial(self._end, run, done=done))

    def _fill_real(self, run: _Run, spec: SearchSpec) -> None:
        path = self._path(run.file_id)
        if path is None:
            done = SearchDone(spec.search_id, (), 0, 0, 0, 0, (), None, 0.0)
            run.items.append(functools.partial(self._end, run, done=done))
            return
        try:
            handle = LocalH5File(path, self.budget)
            handle.open()
        except TinyH5Error as exc:
            run.items.append(functools.partial(self._end, run, error=error_info(exc)))
            return
        run.handle = handle
        try:
            run.state = ss.plan_search(handle, spec, self.budget)
        except TinyH5Error as exc:
            self._close_real(run)
            run.items.append(functools.partial(self._end, run, error=error_info(exc)))
            return
        run.items.append(functools.partial(self._real_step, run))

    def _real_step(self, run: _Run) -> None:
        """One step of a real search: a part (and the next step queued), or the end."""
        state, handle = run.state, run.handle
        if state is None or handle is None:
            return
        try:
            more = ss.search_step(
                state, handle, check=_nothing, better_waiting=_never, others_waiting=_never
            )
        except TinyH5Error as exc:
            self._close_real(run)
            self._end(run, error=error_info(exc))
            return
        if more:
            run.items.appendleft(functools.partial(self._real_step, run))
            self._part(run, ss.search_partial(state))
            return
        done = ss.search_result(state)
        self._close_real(run)
        self._end(run, done=done)

    def _path(self, file_id: int) -> str | None:
        browse = self.browse
        if browse is None:
            return None
        path = browse.file_path(file_id)
        return os.fspath(path) if path else None

    @staticmethod
    def _close_real(run: _Run) -> None:
        state, run.state = run.state, None
        handle, run.handle = run.handle, None
        if state is not None:
            ss.close_search(state)
        if handle is not None:
            handle.close()

    def _drop_run(self) -> None:
        run, self._run = self._run, None
        if run is not None:
            run.ended = True
            run.items.clear()
            self._close_real(run)

    def _part(self, run: _Run, part: SearchPart) -> None:
        if self._closed or self._run is not run or run.ended:
            return
        self.emitted.append(part)
        self.partReady.emit(part)

    def _end(
        self, run: _Run, *, done: SearchDone | None = None, error: ErrorInfo | None = None
    ) -> None:
        if self._closed or self._run is not run or run.ended:
            return
        run.ended = True
        run.items.clear()
        self._close_real(run)
        if done is not None:
            self.emitted.append(done)
            self.finished.emit(done)
            return
        failure = SearchFailed(run.search_id, error if error is not None else SEARCH_STOPPED)
        self.emitted.append(failure)
        self.failed.emit(failure)

    def _fail_running(self, error: ErrorInfo) -> None:
        run = self._run
        if run is None or run.ended or self._closed:
            return
        self._close_real(run)
        run.items.clear()
        self._end(run, error=error)

    def _tick(self) -> bool:
        run = self._run
        if run is None or run.ended or not run.items or self._closed:
            return False
        item = run.items.popleft()
        try:
            item()
        except Exception:  # a consumer slot that raises fails the test through the log
            log.exception("FakeSearch delivery failed")
        return True

    def _schedule(self) -> None:
        if self.paused or self._closed:
            return
        if self.delay_ms is None:
            while self._tick():
                pass
            return
        if not self._timer_pending:
            self._timer_pending = True
            QTimer.singleShot(self.delay_ms, self, self._timed)

    def _timed(self) -> None:
        self._timer_pending = False
        if self.paused or self._closed:
            return
        if self._tick():
            self._schedule()

    # ------------------------------------------------------------------ files
    def _end_by_file(self, file_id: int, error: Callable[[_Run], ErrorInfo]) -> None:
        run = self._run
        if run is None or run.ended or run.file_id != file_id or self._closed:
            return
        self._close_real(run)
        run.items.clear()
        self._end(run, error=error(run))

    def _name(self, file_id: int) -> str:
        """The file's display name (as the service names it in its texts)."""
        browse = self.browse
        opened = None if browse is None else browse.file_info(file_id)
        if opened is not None and opened.display_name:
            return opened.display_name
        path = self._path(file_id)
        return os.path.basename(path) if path else f"file {file_id}"

    def _on_file_closed(self, event: Any) -> None:
        self._end_by_file(int(event.file_id), lambda run: closed_error(run.file_name))

    def _on_file_refreshed(self, event: Any) -> None:
        self._end_by_file(
            int(event.file_id), lambda run: changed_error(run.file_name, "FileRefreshedError")
        )

    def _on_file_state(self, event: Any) -> None:
        state = getattr(event, "state", None)
        if state not in ("changed", "gone"):
            return
        kind = "FileGoneError" if state == "gone" else "FileChangedError"
        self._end_by_file(int(event.file_id), lambda run: changed_error(run.file_name, kind))

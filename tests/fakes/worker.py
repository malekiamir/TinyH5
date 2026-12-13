"""``FakeWorker``: a :class:`~tinyh5.services.ports.WorkerPort` that runs every job in this
process with core calls, without a child process or threads.

Usage::

    worker = FakeWorker()  # mode="queued": replies on run_pending()
    rid = worker.submit(WOp.COUNT, file_path=p, file_key=key, group="/wide", on_reply=cb)
    worker.run_pending()  # lowest (priority, rid) first, as the child
    worker.state = "unavailable"  # degraded mode: stateChanged, requests fail
    worker.fail(WOp.PAGE, times=1)  # failure injection
    worker.fail(WOp.CONVENTIONS, FileChangedError(p))  # any core error, as its ErrorInfo
    worker.crash_on(WOp.LOCATE_ADDRS)  # that job crashes the worker (restarting, then ready)
    worker.kill()  # the client killed an overrunning cancelled job: restarting, then ready
    worker.hold(WOp.READ_CELL)  # its reply waits for release_held(): a stale-generation reply
    worker.pid  # the fake process id: a new one after each crash, kill or restart

Modes: ``"queued"`` (replies when the test calls :meth:`FakeWorker.run_pending`),
``"immediate"`` (the reply is delivered inside ``submit``, before it returns the rid) and
``"deferred"`` (each reply is delivered from a 0 ms ``QTimer`` on the event loop, which the
test drives with ``qtbot.waitUntil``/``waitSignal``).

Replies carry the values of contract 4.5 (``worker_protocol``): PAGE ``(names, kinds, addrs,
index_type, exhausted, nbytes)``, BADGES the ``BadgeRows`` fields, COUNT/STORAGE_SIZE ``int``,
LOCATE ``int | None``, READ_ATTR ``(text, clipped)``, ATTR_PREVIEWS the tuple of
``worker_main.vlen_attr_previews``, PING ``None``, and the M3 operations of contract 3.5 with
core calls: CONVENTIONS ``(path, name, text, error)`` for each of ``names`` on each of ``paths``
(:func:`read_conventions`), LOCATE_ADDRS the ``(address, path)`` pairs ``core.refs``'
``locate_addresses`` finds, in request order, and READ_CELL ``(text, clipped)`` of one cell read
by a child-style ``Slicer`` with ``use_cache=False`` (:func:`cell_text`). ``file_key``
``(0, 0, 0, 0)`` skips the identity check (convenience for tests); any other key is compared
with the file on disk as the real child does (only ``(inode, dev)`` when ``swmr``).

Milestone 4 (contract 4.2.6): ``submit`` takes the step jobs' ``spec`` (passed into the
``WRequest``, so tests read it from :attr:`FakeWorker.requests`) and ``on_progress`` (kept with
the request and dropped with it on reply, cancel or failure); :attr:`FakeWorker.pid` names the
fake process, as ``WorkerClient.pid`` names the real one.

**Step jobs** (``SCAN``, ``M4_RANGE``: ``worker_protocol.STEP_OPS``, contract 3.7) run through
the handlers given as ``FakeWorker(step_jobs={WOp.SCAN: handler, ...})``. The fake never
imports ``plot_scan``: the services tests pass handlers built on it
(``tests/fakes/plot_steps.py``), the fake's own tests toy ones. A handler is called once, when
the job starts, as ``handler(request, job)`` (a :data:`StepHandler`: the ``WRequest`` and its
:class:`StepJob`, which lends the fake process's file handle, Slicer, budget and ``check()``)
and returns a generator. Each ``next()`` is one step (rule 32): a yielded value other than
``None`` is the step's partial result, delivered as ``WProgress(rid, value, worker_used,
files_open)`` to the request's ``on_progress`` (at most once per step; ``yield None`` ends a
step without progress, so a handler may ``yield plot_scan.scan_partial(...)``); the generator's
return value is the reply's value (``WReply(ok=True)``) and an exception its error. Values cross
as pickled copies (``pickle_steps``), as over the real pipe. In ``"queued"`` mode scheduling
follows the child's ``WorkerLoop``: outstanding work runs lowest ``(priority, seq)`` first and a
step job is queued again with a fresh ``seq`` after each step, so equal priorities alternate
step by step and every better priority runs between two steps. One step is one delivery tick:
one entry of :meth:`FakeWorker.run_pending` (``"queued"``), one 0 ms ``QTimer`` of that job
(``"deferred"``: outstanding jobs interleave tick by tick in timer order), or the whole job
inside ``submit`` (``"immediate"``). A job stays outstanding while its step runs, so a cancel,
crash, restart or file close from inside a step (or from a progress callback) ends it like any
other; its handler's ``check()`` then raises ``Cancelled``. A cancel closes the generator at
once, or right after the step that is running (its ``finally`` runs), and nothing more is
delivered. Failure injection::

    worker.crash_on(WOp.SCAN, after_steps=2)  # crash mid-scan: before its third step
    worker.fail(WOp.SCAN, FileChangedError(p), after_steps=1)  # the second step fails
    worker.hold(WOp.SCAN)  # the reply is held after the last step (progress is not)
    worker.restart()  # or kill(): outstanding step jobs answer WORKER_RESTARTED, never re-run

When the client ends a process itself (:meth:`FakeWorker.restart`, :meth:`FakeWorker.kill`)
every outstanding step job (queued, between steps or with a held reply) fails at once with
:data:`WORKER_RESTARTED` and is never run again, while one-shot jobs stay outstanding and are
answered by the new process; a crash fails everything with ``WorkerCrashed``;
:meth:`FakeWorker.close_file` ends the live step jobs of that file with ``Cancelled`` first.
A step job without a handler answers "unsupported operation", as before.

Milestone 5a (contract 3.6 #5, 3.7): ``cancel(rid, keep_reply=True)`` keeps the request's
``on_reply`` for one final reply, as ``WorkerClient`` does, and drops its ``on_progress``. A job
that has not run, or a step job between steps, is answered ``Cancelled``
(:data:`STEP_CANCELLED`) at its next turn, which comes before every other job (``"queued"``:
the next :meth:`FakeWorker.run_pending`; ``"deferred"`` and ``"immediate"``: a 0 ms timer, never
inside ``cancel``); a step that is executing ends first (its handler's next ``check()`` raises
``Cancelled``; a step that finishes the job without one delivers the job's result, as the
child does); a held reply (:meth:`FakeWorker.hold`) stays deliverable, so a result that won the
race with the cancel still arrives. A restart or kill answers such a request ``WORKER_RESTARTED``
like a step job, a crash ``WorkerCrashed``. ``WOp.EXPORT``, ``WOp.IMAGE_OVERVIEW`` and
``WOp.IMAGE_REGION`` run through the generic step handlers (``tests/fakes/export.py`` has the
export's).

Milestone 5b (contract 3.7): ``WOp.SEARCH`` runs through the generic step handlers too
(``tests/fakes/search.py`` builds its handler on ``search_scan``). Its yield rule asks
:meth:`StepJob.better_waiting` and :meth:`StepJob.others_waiting`, the fake's counterparts of
``WorkerLoop.better_waiting`` / ``others_waiting``: the other outstanding requests that are not
cancelled (a ``keep_reply`` cancel included: it is answered next, not run), never the job
itself.
"""

from __future__ import annotations

import importlib
import logging
import os
import pickle
import posixpath
import sys
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.errors import FileChangedError, FileGoneError, ObjectNotFoundError, TinyH5Error
from tinyh5.core.filehandle import WORKER_MDC_MAX, FileHandle, FileKey, LocalH5File
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    NodeKind,
    child_entries,
    count_children,
    inspect_node,
    list_attrs,
    locate_child,
    read_attr,
    storage_size,
)
from tinyh5.core.refs import locate_addresses
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services.badges import pandas_badge
from tinyh5.services.describe import decode_bytes, display_text, format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.ports import WorkerState
from tinyh5.services.requests import Cancelled, Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import JOB_OPS, STEP_OPS, WOp, WProgress, WReply, WRequest

__all__ = [
    "ATTR_TEXT_MAX",
    "CONVENTION_TEXT_MAX",
    "CONVENTION_TOO_LONG",
    "FAKE_PID_FIRST",
    "LOCATE_ADDRS_MAX",
    "STEP_CANCELLED",
    "WORKER_CRASHED",
    "WORKER_RESTARTED",
    "WORKER_UNAVAILABLE",
    "FakeWorker",
    "StepHandler",
    "StepJob",
    "cell_text",
    "convention_text",
    "entries_nbytes",
    "fake_badge_rows",
    "leaf_path",
    "read_conventions",
]

#: Under ``tinyh5`` on purpose: the autouse fixture of tests/conftest.py fails a test when a
#: ``tinyh5.*`` logger records an ERROR, so a consumer slot that raises while the fake
#: delivers a result fails the test instead of being swallowed.
log = logging.getLogger("tinyh5.fakes.worker")

#: Characters of a full attribute value (contract 4.4, ``ATTR_TEXT_MAX``).
ATTR_TEXT_MAX = 1_000_000
#: Default page size of a worker page (contract 3.5).
WORKER_PAGE_SIZE = 10_000
#: Characters of a convention attribute's text a CONVENTIONS reply carries (M3 contract 3.5).
CONVENTION_TEXT_MAX = 4_096
#: The ``error`` of a CONVENTIONS value that is longer than :data:`CONVENTION_TEXT_MAX`.
CONVENTION_TOO_LONG = f"Attribute is longer than {CONVENTION_TEXT_MAX:,} characters"
#: Addresses one LOCATE_ADDRS request may carry (M3 contract 3.5).
LOCATE_ADDRS_MAX = 4_096
#: The process id a new FakeWorker reports (:attr:`FakeWorker.pid`); each crash, kill or restart
#: reports the next one. Above every real process id (macOS stays below 100,000 and Linux at or
#: below 4,194,304), so a cleanup keyed by a fake pid never matches a real process's files.
FAKE_PID_FIRST = 9_000_001

WORKER_CRASHED = plain_error(
    "WorkerCrashed",
    "The background worker stopped unexpectedly.",
    hint="TinyH5 restarted it. Try again.",
)
WORKER_UNAVAILABLE = plain_error(
    "WorkerUnavailable",
    "Background work stopped: very large groups cannot be counted, searched or listed past "
    "their first links.",
    hint="Restart it, or reopen the file.",
)
#: The reply of a step job whose process the client ended itself (``restart``, ``kill``): equal
#: to ``worker_client.WORKER_RESTARTED`` (contract 3.7), written out so the fake does not load
#: the client's process machinery.
WORKER_RESTARTED = plain_error(
    "WorkerRestarted",
    "The background worker was restarted before this work finished.",
    hint="TinyH5 restarted it. Try again.",
)
#: The reply of a job the worker stopped on its own: a step job whose file ``close_file``
#: closed, or a handler that raised ``Cancelled`` without being cancelled (equal to
#: ``worker_main.CANCELLED``).
STEP_CANCELLED = plain_error("Cancelled", "The background request was cancelled.")

#: A step job's handler: ``handler(request, job)`` returns the job's generator (module
#: docstring). It yields partial results (``None``: a step without one) and returns the reply's
#: value.
type StepHandler = Callable[[WRequest, StepJob], Generator[object, None, object]]


def entries_nbytes(names: list[str], kinds: bytes, addrs_itemsize: int) -> int:
    """The producer-computed page footprint of contract 3.6."""
    n = len(names)
    return sum(sys.getsizeof(s) for s in names) + 8 * n + len(kinds) + addrs_itemsize * n + 8 * n


def _join(group: str, name: str) -> str:
    return posixpath.join(group if group else "/", name)


def fake_badge_rows(
    handle: LocalH5File, group: str, rows: tuple[tuple[int, str, int], ...]
) -> tuple[list[int], list[str], list[int], bytes, list[int], dict[int, ErrorInfo], list[int]]:
    """Badge rows ``(rows, badges, sizes, kinds, counts, errors, size_pending)`` computed with
    core calls, as ``services.badges.compute_badges`` does (that module is used instead when
    it exists)."""
    out_rows: list[int] = []
    badges: list[str] = []
    sizes: list[int] = []
    kinds = bytearray()
    counts: list[int] = []
    errors: dict[int, ErrorInfo] = {}
    size_pending: list[int] = []
    for row, name, kind in rows:
        path = _join(group, name)
        out_rows.append(row)
        try:
            info = inspect_node(
                handle,
                path,
                resolve_links=kind != Kind.EXTERNAL,
                storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS,
            )
        except TinyH5Error as exc:
            errors[row] = error_info(exc, file_path=handle.path, object_path=path)
            badges.append("can't read")
            sizes.append(-1)
            kinds.append(kind)
            counts.append(-1)
            continue
        badge = info.badge
        if info.kind is NodeKind.GROUP and info.link is None:  # compute_badges' pandas rule (5.4)
            count_text = badge if info.child_count is not None else None
            badge = pandas_badge(info.pandas_type, count_text) or badge
        badges.append(badge)
        if info.is_dataset and info.kind is NodeKind.DATASET:
            sizes.append(-1 if info.storage_pending else info.storage_bytes)
            if info.storage_pending:
                size_pending.append(row)
        else:
            sizes.append(-1)
        refined = {
            NodeKind.GROUP: Kind.GROUP,
            NodeKind.DATASET: Kind.DATASET,
            NodeKind.DATATYPE: Kind.DATATYPE,
            NodeKind.SOFT_LINK: Kind.SOFT,
            NodeKind.EXTERNAL_LINK: Kind.EXTERNAL,
            NodeKind.BROKEN_LINK: Kind.BROKEN,
            NodeKind.UNKNOWN_LINK: Kind.USER_LINK,
        }[info.kind]
        kinds.append(int(refined))
        if info.kind is NodeKind.GROUP and info.index_type == "creation_order":
            counts.append(count_children(handle, path))
        else:
            counts.append(-1)
    return out_rows, badges, sizes, bytes(kinds), counts, errors, size_pending


# ---------------------------------------------------------------------------------- M3 jobs
def convention_text(value: object) -> str:
    """A convention attribute's value as the CONVENTIONS reply's text: strings decoded as UTF-8
    with escapes for undecodable bytes and control characters (trailing NULs dropped), a
    one-element array as its element, anything else as ``describe.format_value`` writes it."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return convention_text(value.reshape(-1)[0])
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return convention_text(value[0])
    if isinstance(value, (bytes, np.bytes_)):
        return decode_bytes(bytes(value).rstrip(b"\x00"))
    if isinstance(value, (str, np.str_)):
        return display_text(str(value).rstrip("\x00"))
    return format_value(value, None, max_chars=CONVENTION_TEXT_MAX + 1)


def read_conventions(
    handle: FileHandle, budget: MemoryBudget, wanted: Iterable[tuple[str, str]]
) -> tuple[tuple[str, str, str | None, str | None], ...]:
    """``(path, name, text, error)`` for each wanted attribute, read with core ``read_attr``
    under ``budget`` (M3 contract 3.5): ``text`` ``None`` when the attribute is absent (error
    ``None``), longer than :data:`CONVENTION_TEXT_MAX` characters (error
    :data:`CONVENTION_TOO_LONG`) or unreadable (the error's message). A gone or changed file
    raises (the whole request fails)."""
    names_of: dict[str, frozenset[str] | str] = {}
    out: list[tuple[str, str, str | None, str | None]] = []
    for path, name in wanted:
        if path not in names_of:
            try:
                infos = list_attrs(handle, path, value_limit=0, total_limit=0)
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error as exc:
                names_of[path] = error_info(exc).user_message
            else:
                names_of[path] = frozenset(a.name for a in infos)
        names = names_of[path]
        if isinstance(names, str):
            out.append((path, name, None, names))
            continue
        if name not in names:
            out.append((path, name, None, None))
            continue
        try:
            with read_attr(handle, path, name, budget) as attr:
                # An empty attribute (h5py.Empty, read as None) is reported like an absent one,
                # as the real handler does (worker_main._convention).
                text = None if attr.value is None else convention_text(attr.value)
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error as exc:
            out.append((path, name, None, error_info(exc).user_message))
            continue
        if text is None:
            out.append((path, name, None, None))
        elif len(text) > CONVENTION_TEXT_MAX:
            out.append((path, name, None, CONVENTION_TOO_LONG))
        else:
            out.append((path, name, text, None))
    return tuple(out)


def _is_struct(dti: DtypeInfo) -> bool:
    return dti.hdf5_class == "compound" and not dti.is_complex


def _leaves(
    dti: DtypeInfo, path: tuple[str, ...] = ()
) -> Iterable[tuple[tuple[str, ...], DtypeInfo]]:
    """``(member path, type)`` of every leaf of a compound, in ``flat_fields`` order."""
    for member in dti.fields:
        here = (*path, member.name)
        if _is_struct(member.type) and member.type.fields:
            yield from _leaves(member.type, here)
        else:
            yield here, member.type


def leaf_path(dti: DtypeInfo, member: str | None, dotted: str) -> tuple[str, ...]:
    """The member path of the leaf ``dotted`` (a ``ColumnSpec.name``, as READ_CELL's ``name``
    carries it) under the top-level ``member``; ``()`` for a plain dataset (``member`` empty).
    Raises ``ObjectNotFoundError`` when the type has no such leaf."""
    if not member:
        return ()
    wanted = dotted or member
    for path, _ in _leaves(dti):
        if path[0] == member and ".".join(path) == wanted:
            return path
    raise ObjectNotFoundError(member, detail=f"no compound member {wanted!r}")


def _member_type(dti: DtypeInfo, names: tuple[str, ...]) -> DtypeInfo:
    """The type of the member reached by ``names`` (``dti`` itself for ``()``)."""
    out = dti
    for name in names:
        for member in out.fields:
            if member.name == name:
                out = member.type
                break
        else:
            raise ObjectNotFoundError(name, detail=f"no compound member {name!r}")
    return out


def cell_text(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    index: tuple[int, ...],
    *,
    member: str | None,
    leaf: tuple[str, ...],
    use_cache: bool,
    allow_temporary_budget: int = 0,
) -> str:
    """The text of one cell's full value: the element at ``index`` (one int per dimension,
    ``()`` for a scalar) read by ``slicer`` (only ``member`` of a compound), its leaf ``leaf``
    (the member path from the top level, ``ColumnSpec.member_path``), written by
    ``describe.format_value`` with the leaf's type and ``max_chars=ATTR_TEXT_MAX`` (as
    READ_CELL and ``job_grid_cell`` do)."""
    info = slicer.info(handle, path)
    dti = info.dtype_info
    if dti is None or not info.is_dataset:
        raise ObjectNotFoundError(path, detail="not a dataset")
    names = tuple(leaf)
    if member and (not names or names[0] != member):
        names = (member, *names)
    leaf_dti = _member_type(dti, names)
    request = ReadRequest(
        path,
        selection=tuple(index) if index else None,
        fields=(member,) if member else None,
        use_cache=use_cache,
        allow_temporary_budget=allow_temporary_budget,
    )
    with slicer.read(handle, request) as result:
        value: Any = result.array
        for name in names:
            value = value[name]
        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value[()]
        return format_value(value, leaf_dti, max_chars=ATTR_TEXT_MAX)


@dataclass
class _Failure:
    op: WOp | None
    error: ErrorInfo
    times: int
    match: Callable[[WRequest], bool] | None
    #: Step jobs: fail before the step that follows this many finished steps (0: at the start).
    after_steps: int = 0


@dataclass
class _Trigger:
    """A crash or hold armed for the next ``times`` matching requests."""

    op: WOp | None
    times: int
    match: Callable[[WRequest], bool] | None
    #: Crashes of step jobs: before the step that follows this many finished steps.
    after_steps: int = 0


@dataclass(eq=False)
class _Pending:
    request: WRequest
    on_reply: Callable[[WReply], None]
    cancelled: bool = False
    #: The request's ``on_progress`` (step jobs' ``WProgress``), or None.
    on_progress: Callable[[WProgress], None] | None = None
    #: Queue order among equal priorities: a fresh value at arrival and at every re-queue of a
    #: step job (the child's ``(priority, seq)`` heap, contract 3.7).
    seq: int = 0
    #: A step job's generator once it started (None before its first step and after its end).
    gen: Generator[object, None, object] | None = None
    job: StepJob | None = None
    #: Steps finished so far, and their time.
    steps: int = 0
    elapsed_ms: float = 0.0
    #: A step of this job is executing (a cancel then closes the generator after the step).
    running: bool = False
    #: Cancelled with ``keep_reply``: answered ``Cancelled`` at its next turn (or its result
    #: when a step that is executing finishes the job, or a held reply).
    kept: bool = False


class StepJob:
    """What a step handler may use (contract 4.2.6): the request, the fake process's file
    handle (:meth:`handle`, with the child's identity check), its Slicer (the child's, created
    on first use and shared with READ_CELL), the worker's budget and :meth:`check`, which a
    handler calls before every read as the real handlers call ``WorkerLoop.check()``. It holds
    the worker weakly (the worker owns the job's generator). Thread: UI."""

    def __init__(self, worker: FakeWorker, pending: _Pending, pid: int) -> None:
        self._worker = weakref.ref(worker)
        self._pending = weakref.ref(pending)
        self.request = pending.request
        #: The fake process that runs the job (``ScanPartial.pid``).
        self.pid = pid
        #: Calls of :meth:`check` so far.
        self.checks = 0

    @property
    def rid(self) -> int:
        return self.request.rid

    @property
    def steps(self) -> int:
        """Steps finished before the one running now."""
        pending = self._pending()
        return pending.steps if pending is not None else 0

    @property
    def cancelled(self) -> bool:
        """The job was cancelled, or ended otherwise (a crash, restart or file close answered
        it), or the fake is gone: its handler should stop at its next :meth:`check`."""
        pending = self._pending()
        worker = self._worker()
        if pending is None or worker is None or pending.cancelled or pending.kept:
            return True
        return worker._pending.get(pending.request.rid) is not pending

    def _owner(self) -> FakeWorker:
        worker = self._worker()
        if worker is None:
            raise Cancelled("the fake worker is gone")
        return worker

    @property
    def budget(self) -> MemoryBudget:
        """The worker's own budget (the child's)."""
        return self._owner().budget

    @property
    def slicer(self) -> Slicer:
        """The child's Slicer: reads go through it with ``use_cache=False`` (3.1)."""
        return self._owner().slicer

    def handle(self) -> LocalH5File:
        """The request's file in the fake process: opened on first use (a handle kept between
        steps, its ``last_used`` refreshed) and checked against ``request.file_key`` as the
        child does (``FileChangedError``; ``(0, 0, 0, 0)`` skips the check)."""
        return self._owner()._handle(self.request)

    def check(self) -> None:
        """Raise ``Cancelled`` when the request was cancelled or ended (or the fake closed)."""
        self.checks += 1
        if self.cancelled:
            raise Cancelled("cancelled by the client")

    def _others(self) -> list[_Pending]:
        """The outstanding requests that would run after this step: not this job, not
        cancelled, not answered ``Cancelled`` next (a ``keep_reply`` cancel), as the child's
        live heap entries (Milestone 5b 3.7)."""
        worker = self._worker()
        mine = self._pending()
        if worker is None or mine is None:
            return []
        return [
            p for p in worker._pending.values() if p is not mine and not p.cancelled and not p.kept
        ]

    def better_waiting(self, priority: int | None = None) -> bool:
        """``WorkerLoop.better_waiting``: another outstanding request has a smaller priority
        number than ``priority`` (default: this request's). True once this job was cancelled
        or ended, so its step ends at once."""
        if self.cancelled:
            return True
        limit = self.request.priority if priority is None else int(priority)
        return any(p.request.priority < limit for p in self._others())

    def others_waiting(self) -> bool:
        """``WorkerLoop.others_waiting``: any other outstanding request (True once this job was
        cancelled or ended)."""
        return self.cancelled or bool(self._others())


@dataclass
class _Handle:
    handle: LocalH5File
    key: FileKey
    last_used: float = field(default_factory=time.monotonic)


class FakeWorker(QObject):
    """In-process WorkerPort. Thread: UI (like WorkerClient)."""

    stateChanged = Signal(object)  # noqa: N815  WorkerState, as WorkerClient.stateChanged

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        mode: Literal["queued", "immediate", "deferred"] = "queued",
        state: WorkerState = "ready",
        step_jobs: Mapping[WOp, StepHandler] | None = None,
        pickle_steps: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        #: The worker's own budget (the child runs ``MemoryBudget(total=share)``).
        self.budget = budget if budget is not None else MemoryBudget(256 * MiB)
        self.mode = mode
        self._state: WorkerState = state
        #: Handlers of the step operations (module docstring); more may be added later.
        self.step_jobs: dict[WOp, StepHandler] = {}
        for op, handler in (step_jobs or {}).items():
            self.set_step_job(op, handler)
        #: Step jobs' progress values and reply values cross as pickled copies (the pipe's).
        self.pickle_steps = pickle_steps
        #: Every ``WProgress`` delivered, in order.
        self.progress: list[WProgress] = []
        #: The rid of every step run, in order (round-robin and priority checks).
        self.steps_run: list[int] = []
        self._rids = 1
        self._seq = 0
        self._pending: dict[int, _Pending] = {}
        self._handles: dict[str, _Handle] = {}
        self._failures: list[_Failure] = []
        #: Every request submitted, in order (control operations included, as WRequests).
        self.requests: list[WRequest] = []
        self.cancelled: list[int] = []
        #: The rids of the cancels made with ``keep_reply`` (also in :attr:`cancelled`).
        self.kept_cancels: list[int] = []
        self.closed_files: list[str] = []
        self.restarts = 0
        self.replies: list[WReply] = []
        #: Optional hook run before each job (e.g. to change files under the worker).
        self.before_job: Callable[[WRequest], None] | None = None
        #: Crashes and kills injected so far (``crash``/``crash_on``, ``kill``).
        self.crashes = 0
        self.kills = 0
        self._crash_triggers: list[_Trigger] = []
        self._hold_triggers: list[_Trigger] = []
        #: Replies computed but held back (:meth:`hold`), in the order they were made.
        self._held: list[tuple[_Pending, WReply]] = []
        #: The child's Slicer for READ_CELL (created on first use, as the real child does).
        self._slicer: Slicer | None = None
        #: The current fake process's id (:attr:`pid`).
        self._pid = FAKE_PID_FIRST

    # ------------------------------------------------------------------ WorkerPort
    def submit(
        self,
        op: WOp,
        *,
        file_path: str,
        file_key: tuple[int, int, int, int],
        swmr: bool = False,
        group: str = "",
        start: int = 0,
        count: int = 0,
        name: str = "",
        rows: tuple[tuple[int, str, int], ...] = (),
        value: int = 0,
        paths: tuple[str, ...] = (),
        names: tuple[str, ...] = (),
        addrs: tuple[int, ...] = (),
        index: tuple[int, ...] = (),
        fields: tuple[str, ...] = (),
        spec: object = None,
        priority: Priority = Priority.VISIBLE,
        on_reply: Callable[[WReply], None],
        on_progress: Callable[[WProgress], None] | None = None,
    ) -> int:
        """Queue a job as ``WorkerClient.submit`` does: the keywords fill the ``WRequest``
        (``spec`` included, as given); ``on_progress`` stays with the request until its reply
        or cancel."""
        op = WOp(op)
        if op not in JOB_OPS:
            raise ValueError(f"{op} is not a job operation (use cancel/close_file)")
        rid = self._rids
        self._rids += 1
        request = WRequest(
            rid=rid,
            op=op,
            file_path=file_path,
            file_key=tuple(file_key),  # type: ignore[arg-type]
            swmr=swmr,
            group=group,
            start=start,
            count=count,
            name=name,
            rows=tuple(rows),
            value=value,
            priority=int(priority),
            paths=tuple(paths),
            names=tuple(names),
            addrs=tuple(addrs),
            index=tuple(index),
            fields=tuple(fields),
            spec=spec,
        )
        self.requests.append(request)
        pending = _Pending(request, on_reply, on_progress=on_progress, seq=self._next_seq())
        self._pending[rid] = pending
        if self.mode == "immediate":
            self._run_to_end(rid)
        elif self.mode == "deferred":
            self._schedule(rid)
        return rid

    def cancel(self, rid: int, *, keep_reply: bool = False) -> None:
        """Logical cancel: the callbacks are dropped at once (a held reply too), and a step
        job's generator is closed (at once, or after the step that is executing). With
        ``keep_reply`` only ``on_progress`` is dropped and the request gets one final reply
        (module docstring)."""
        self.cancelled.append(rid)
        self.requests.append(WRequest(rid=rid, op=WOp.CANCEL))
        if keep_reply:
            self._cancel_keeping_reply(rid)
            return
        pending = self._pending.pop(rid, None)
        if pending is not None:
            pending.cancelled = True
            pending.on_progress = None
            self._close_gen(pending)
        for held, _ in self._held:
            if held.request.rid == rid:
                held.cancelled = True
                held.on_progress = None

    def _cancel_keeping_reply(self, rid: int) -> None:
        """``cancel(rid, keep_reply=True)``: progress dropped; the job answered ``Cancelled``
        at its next turn (moved before every other job); a held reply stays deliverable."""
        self.kept_cancels.append(rid)
        pending = self._pending.get(rid)
        if pending is not None and not pending.cancelled:
            pending.kept = True
            pending.on_progress = None
            if not pending.running and self.mode != "queued":
                self._schedule(rid)
        for held, _ in self._held:
            if held.request.rid == rid and not held.cancelled:
                held.kept = True  # its reply stays deliverable (release_held)
                held.on_progress = None

    def close_file(self, file_path: str) -> None:
        """Close the fake process's handle of ``file_path``; its live step jobs are ended
        first, each answered :data:`STEP_CANCELLED` (contract 3.7)."""
        self.closed_files.append(file_path)
        self.requests.append(WRequest(rid=0, op=WOp.CLOSE_FILE, file_path=file_path))
        norm = os.path.normcase(os.path.abspath(file_path))
        for pending in sorted(self._pending.values(), key=lambda p: p.request.rid):
            request = pending.request
            if pending.gen is None or os.path.normcase(os.path.abspath(request.file_path)) != norm:
                continue
            del self._pending[request.rid]
            self._close_gen(pending)
            self._reply(pending, WReply(request.rid, False, error=STEP_CANCELLED))
        entry = self._handles.pop(norm, None)
        if entry is not None:
            if self._slicer is not None:
                self._slicer.invalidate(entry.handle)
            entry.handle.close()

    def restart(self) -> None:
        """A new process, as ``WorkerClient.restart`` spawns one (the next :attr:`pid`).
        Outstanding step jobs fail with :data:`WORKER_RESTARTED` (never re-run); one-shot
        jobs stay outstanding for the new process."""
        self.restarts += 1
        self._new_process()
        self._fail_steps(WORKER_RESTARTED)
        self.state = "ready"

    @property
    def state(self) -> WorkerState:
        return self._state

    @state.setter
    def state(self, value: WorkerState) -> None:
        """Set the state (degraded mode: ``"unavailable"``); emits ``stateChanged``. Requests
        still pending fail with WorkerUnavailable when the worker becomes unavailable."""
        if value == self._state:
            return
        self._state = value
        if value in ("unavailable", "stopped"):
            self._fail_outstanding(WORKER_UNAVAILABLE)
        self.stateChanged.emit(value)

    @property
    def available(self) -> bool:
        return self._state not in ("unavailable", "stopped")

    @property
    def pid(self) -> int | None:
        """The fake process's id, ``None`` while the worker is unavailable or stopped. It
        starts at :data:`FAKE_PID_FIRST` and moves to the next number when the process ends
        (:meth:`crash`, :meth:`crash_on`, :meth:`kill`, :meth:`restart`), so a request
        submitted while the worker restarts records the process that will run it."""
        return self._pid if self.available else None

    # ------------------------------------------------------------------ test controls
    @property
    def slicer(self) -> Slicer:
        """The fake process's Slicer (READ_CELL and step jobs), created on first use."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        return self._slicer

    def set_step_job(self, op: WOp, handler: StepHandler) -> None:
        """Run ``op`` (one of ``STEP_OPS``) through ``handler`` from now on."""
        op = WOp(op)
        if op not in STEP_OPS:
            raise ValueError(f"{op} is not a step operation ({sorted(STEP_OPS)})")
        self.step_jobs[op] = handler

    def fail(
        self,
        op: WOp | None = None,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[WRequest], bool] | None = None,
        after_steps: int = 0,
    ) -> None:
        """The next ``times`` requests of ``op`` (any op when ``None``) for which ``match``
        returns True fail with ``error`` (default: a CorruptFileError record). A step job
        fails before the step that follows ``after_steps`` finished steps (0: before its
        first), its generator closed first; ``after_steps`` matters only for step jobs."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeWorker).",
                hint="Other objects in the file may still be readable.",
            )
        if after_steps < 0:
            raise ValueError(f"after_steps must not be negative, not {after_steps}")
        self._failures.append(_Failure(op, error, times, match, after_steps))

    def crash(self, *, respawn: bool = False) -> None:
        """Every outstanding request (held replies included) fails with WorkerCrashed. With
        ``respawn`` the state goes ``"restarting"`` before the failures and ``"ready"`` after
        them, as ``WorkerClient`` reports a crash and the new process's readiness."""
        self.crashes += 1
        respawn = respawn and self.available
        if self.available:
            self._new_process()
        if respawn:
            self.state = "restarting"
        self._fail_outstanding(WORKER_CRASHED)
        if respawn:
            self.respawn()

    def crash_on(
        self,
        op: WOp | None = None,
        *,
        times: int = 1,
        match: Callable[[WRequest], bool] | None = None,
        after_steps: int = 0,
    ) -> None:
        """The next ``times`` requests of ``op`` (any when ``None``) that ``match`` crash the
        worker when they run: that request and every other outstanding one fail with
        WorkerCrashed, and the worker respawns (``"restarting"``, then ``"ready"``). A step
        job crashes before the step that follows ``after_steps`` finished steps (a crash
        mid-scan: its earlier progress was delivered)."""
        if after_steps < 0:
            raise ValueError(f"after_steps must not be negative, not {after_steps}")
        self._crash_triggers.append(_Trigger(op, times, match, after_steps))

    def kill(self, *, respawn: bool = True) -> None:
        """What ``WorkerClient`` does when a cancelled job runs on past
        ``WORKER_KILL_AFTER_S``: the process is killed (``"restarting"``) and a new one spawned
        (``"ready"``, unless ``respawn`` is False: then call :meth:`respawn`). Cancelled
        requests never answer; outstanding step jobs fail at once with
        :data:`WORKER_RESTARTED` (never sent again: they would start over at their first
        row); the other requests stay outstanding and are answered by the new process (the
        client sends them again); a kill is not a crash."""
        if not self.available:
            return
        self.kills += 1
        self._new_process()
        self.state = "restarting"
        self._fail_steps(WORKER_RESTARTED)
        if respawn:
            self.respawn()

    def respawn(self) -> None:
        """The new process is ready (``stateChanged("ready")`` after a crash or kill)."""
        if self._state not in ("unavailable", "stopped"):
            self.state = "ready"

    def hold(
        self,
        op: WOp | None = None,
        *,
        times: int = 1,
        match: Callable[[WRequest], bool] | None = None,
    ) -> None:
        """The replies of the next ``times`` requests of ``op`` (any when ``None``) that
        ``match`` are made when they run but held back until :meth:`release_held`: a reply
        that arrives after its consumer moved on (a stale generation, a closed file). A
        request cancelled meanwhile never gets its reply, as with ``WorkerClient``."""
        self._hold_triggers.append(_Trigger(op, times, match))

    def held(self) -> list[WRequest]:
        """Requests whose replies are held back, oldest first."""
        return [p.request for p, _ in self._held if not p.cancelled]

    def release_held(self) -> int:
        """Deliver the held replies (oldest first) of requests not cancelled meanwhile;
        returns how many were delivered."""
        held, self._held = self._held, []
        delivered = 0
        for pending, reply in held:
            if not pending.cancelled:
                self._reply(pending, reply)
                delivered += 1
        return delivered

    def pending(self) -> list[WRequest]:
        """Outstanding requests in the order the child would run them (lowest
        ``(priority, seq)`` first: arrival order, a step job re-queued after each step; a
        request cancelled with ``keep_reply`` first, as the child answers a CANCEL before its
        next job)."""
        return [
            p.request
            for p in sorted(
                self._pending.values(), key=lambda p: (not p.kept, p.request.priority, p.seq)
            )
        ]

    def steps_done(self, rid: int) -> int:
        """Steps the outstanding step job ``rid`` finished (0 when it did not start)."""
        pending = self._pending.get(rid)
        return pending.steps if pending is not None else 0

    def run_pending(self, max_jobs: int | None = None) -> int:
        """Run outstanding work, lowest ``(priority, seq)`` first: a one-shot job, or one step
        of a step job, per entry; returns how many ran."""
        ran = 0
        while self._pending and (max_jobs is None or ran < max_jobs):
            request = self.pending()[0]
            self._run(self._pending[request.rid])
            ran += 1
        return ran

    def close(self) -> None:
        """Close every handle and every step job's generator (end of test)."""
        outstanding = list(self._pending.values()) + [p for p, _ in self._held]
        self._pending.clear()
        self._held.clear()
        for pending in outstanding:
            pending.cancelled = True
            pending.on_progress = None
            self._close_gen(pending)
        if self._slicer is not None:
            self._slicer.close()
            self._slicer = None
        for entry in self._handles.values():
            entry.handle.close()
        self._handles.clear()

    # ------------------------------------------------------------------ internals
    def _new_process(self) -> None:
        """The fake process ended: the next one gets the next pid."""
        self._pid += 1

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _schedule(self, rid: int) -> None:
        """``"deferred"``: the next tick of ``rid`` from a 0 ms timer of this object."""
        QTimer.singleShot(0, self, lambda: self._run_if_pending(rid))

    def _run_to_end(self, rid: int) -> None:
        """``"immediate"``: run ``rid`` (every step of a step job) now."""
        while rid in self._pending:
            self._run(self._pending[rid])

    def _run_if_pending(self, rid: int) -> None:
        pending = self._pending.get(rid)
        if pending is None:
            return
        try:
            self._run(pending)
        except Exception:  # a Qt callback must not raise (contract 3.7)
            log.exception("FakeWorker reply callback failed")

    def _reply(self, pending: _Pending, reply: WReply) -> None:
        pending.on_progress = None  # nothing is delivered after the reply
        self.replies.append(reply)
        pending.on_reply(reply)

    @staticmethod
    def _close_gen(pending: _Pending) -> None:
        """Close a step job's generator (its ``finally`` runs) unless a step of it is
        executing: :meth:`_run_step` closes it when that step returns."""
        gen = pending.gen
        if gen is None or pending.running:
            return
        pending.gen = None
        try:
            gen.close()
        except Exception:  # a handler whose cleanup fails must not stop the others
            log.exception("closing a FakeWorker step job failed")

    def _fail_outstanding(self, error: ErrorInfo) -> None:
        """Fail every pending request and every held reply with ``error``."""
        held, self._held = self._held, []
        outstanding = [self._pending.pop(rid) for rid in list(self._pending)]
        outstanding += [p for p, _ in held if not p.cancelled]
        for pending in sorted(outstanding, key=lambda p: p.request.rid):
            self._close_gen(pending)
        for pending in sorted(outstanding, key=lambda p: p.request.rid):
            self._reply(pending, WReply(pending.request.rid, False, error=error))

    def _fail_steps(self, error: ErrorInfo) -> None:
        """Fail every outstanding step job (queued, between steps, or with a held reply) and
        every request cancelled with ``keep_reply`` with ``error`` (the client ended the
        process: contract 3.7); the other one-shot requests stay."""

        def doomed(p: _Pending) -> bool:
            return p.request.op in STEP_OPS or p.kept

        failed = [p for p in self._pending.values() if doomed(p)]
        for pending in failed:
            del self._pending[pending.request.rid]
        held = [p for p, _ in self._held if doomed(p) and not p.cancelled]
        self._held = [(p, r) for p, r in self._held if not doomed(p)]
        failed += held
        failed.sort(key=lambda p: p.request.rid)
        for pending in failed:
            self._close_gen(pending)
        for pending in failed:
            self._reply(pending, WReply(pending.request.rid, False, error=error))

    @staticmethod
    def _triggered(triggers: list[_Trigger], request: WRequest, steps: int = 0) -> bool:
        for trigger in triggers:
            if trigger.times <= 0 or trigger.after_steps != steps:
                continue
            if trigger.op is not None and trigger.op != request.op:
                continue
            if trigger.match is not None and not trigger.match(request):
                continue
            trigger.times -= 1
            return True
        return False

    def _injected(self, request: WRequest, steps: int = 0) -> ErrorInfo | None:
        for failure in self._failures:
            if failure.times <= 0 or failure.after_steps != steps:
                continue
            if failure.op is not None and failure.op != request.op:
                continue
            if failure.match is not None and not failure.match(request):
                continue
            failure.times -= 1
            return failure.error
        return None

    def _copy(self, value: object) -> object:
        """``value`` as it arrives over the pipe: a pickled copy (``pickle_steps``)."""
        if not self.pickle_steps:
            return value
        data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        return pickle.loads(data)  # noqa: S301  (the fake's own bytes)

    def _step(self, pending: _Pending, handler: StepHandler) -> None:
        """One tick of a step job: start it (the hooks, triggers and injected failures of a
        job start), or check the triggers due before its next step; run one step; deliver
        its progress, or its reply when it ended. The job stays outstanding while its step
        runs, so a cancel, crash, restart or file close from inside the step finds it (its
        generator is then closed when the step returns)."""
        request = pending.request
        if not self._may_step(pending):
            return
        t0 = time.perf_counter()
        if pending.gen is None:
            pending.job = StepJob(self, pending, self._pid)
            try:
                gen = handler(request, pending.job)
                if not isinstance(gen, Generator):
                    raise TypeError(
                        f"the {request.op} handler returned {type(gen).__name__}, not a generator"
                    )
            except Exception as exc:
                self._pending.pop(request.rid, None)
                self._reply(pending, self._error_reply(request, exc, pending, t0))
                return
            pending.gen = gen
        self._run_step(pending, pending.gen, t0)

    def _may_step(self, pending: _Pending) -> bool:
        """The checks before a step: a cancelled job is closed, an unavailable worker fails
        it, a job start runs ``before_job``, then the crash and failure armed for this step
        fire. False when the step must not run (the job is then no longer outstanding)."""
        request = pending.request
        rid = request.rid
        if pending.cancelled:
            self._pending.pop(rid, None)
            self._close_gen(pending)
            return False
        if pending.kept:
            self._pending.pop(rid, None)
            self._close_gen(pending)
            self._reply(pending, self._kept_reply(pending))
            return False
        if not self.available:
            self._pending.pop(rid, None)
            self._close_gen(pending)
            self._reply(pending, WReply(rid, False, error=WORKER_UNAVAILABLE))
            return False
        if pending.gen is None and self.before_job is not None:
            self.before_job(request)
            if self._pending.get(rid) is not pending:
                return False  # the hook cancelled, crashed or restarted it
        if self._triggered(self._crash_triggers, request, pending.steps):
            self.crash(respawn=True)  # it fails with the others, in rid order
            return False
        injected = self._injected(request, pending.steps)
        if injected is not None:
            self._pending.pop(rid, None)
            self._close_gen(pending)
            self._reply(pending, WReply(rid, False, error=injected))
            return False
        return True

    def _gone(self, pending: _Pending) -> bool:
        """The job was cancelled or answered (a crash, restart, kill or file close), also from
        inside the step that just ran."""
        return pending.cancelled or self._pending.get(pending.request.rid) is not pending

    def _run_step(self, pending: _Pending, gen: Generator[object, None, object], t0: float) -> None:
        request = pending.request
        rid = request.rid
        pending.running = True
        try:
            value = next(gen)
        except StopIteration as stop:
            self._step_done(pending, t0, ended=True)
            if not self._gone(pending):
                del self._pending[rid]
                self._finish(pending, self._copy(stop.value))
            return
        except Exception as exc:
            self._step_done(pending, t0, ended=True)
            if not self._gone(pending):
                del self._pending[rid]
                self._reply(pending, self._error_reply(request, exc, pending, 0.0))
            return
        self._step_done(pending, t0, ended=False)
        if self._gone(pending):  # cancelled or answered while the step ran
            self._close_gen(pending)
            return
        if pending.kept:  # cancelled with keep_reply while the step ran
            del self._pending[rid]
            self._close_gen(pending)
            self._reply(pending, self._kept_reply(pending))
            return
        # Queued again (a fresh seq) before its progress is delivered: a crash, restart,
        # cancel or file close from the progress callback finds the job outstanding, as the
        # client would.
        pending.seq = self._next_seq()
        if value is not None and pending.on_progress is not None:
            progress = WProgress(rid, self._copy(value), self.budget.used(), len(self._handles))
            self.progress.append(progress)
            pending.on_progress(progress)
            if self._gone(pending):
                self._close_gen(pending)
                return  # answered or dropped from the progress callback
        if self.mode == "deferred":
            self._schedule(rid)

    def _kept_reply(self, pending: _Pending) -> WReply:
        """The ``Cancelled`` reply of a request cancelled with ``keep_reply``."""
        return WReply(
            pending.request.rid,
            False,
            error=STEP_CANCELLED,
            worker_used=self.budget.used(),
            elapsed_ms=pending.elapsed_ms,
        )

    def _step_done(self, pending: _Pending, t0: float, *, ended: bool) -> None:
        pending.running = False
        if ended:
            pending.gen = None
        pending.steps += 1
        pending.elapsed_ms += (time.perf_counter() - t0) * 1e3
        self.steps_run.append(pending.request.rid)

    def _error_reply(
        self, request: WRequest, exc: Exception, pending: _Pending, t0: float
    ) -> WReply:
        """The error reply of a step job (``t0`` 0: its time is already counted)."""
        if t0:
            pending.elapsed_ms += (time.perf_counter() - t0) * 1e3
        if isinstance(exc, Cancelled):
            error = STEP_CANCELLED
        else:
            error = error_info(exc, file_path=request.file_path, object_path=request.group)
        return WReply(
            request.rid,
            False,
            error=error,
            worker_used=self.budget.used(),
            elapsed_ms=pending.elapsed_ms,
        )

    def _finish(self, pending: _Pending, value: object) -> None:
        reply = WReply(
            pending.request.rid,
            True,
            value,
            worker_used=self.budget.used(),
            elapsed_ms=pending.elapsed_ms,
        )
        if self._triggered(self._hold_triggers, pending.request):
            self._held.append((pending, reply))
            return
        self._reply(pending, reply)

    def _run(self, pending: _Pending) -> None:
        request = pending.request
        handler = self.step_jobs.get(request.op)
        if handler is not None:
            self._step(pending, handler)
            return
        self._pending.pop(request.rid, None)
        if pending.cancelled:
            return
        if pending.kept:
            self._reply(pending, self._kept_reply(pending))
            return
        t0 = time.perf_counter()
        if not self.available:
            self._reply(pending, WReply(request.rid, False, error=WORKER_UNAVAILABLE))
            return
        if self.before_job is not None:
            self.before_job(request)
        if self._triggered(self._crash_triggers, request):
            self._pending[request.rid] = pending  # it fails with the others, in rid order
            self.crash(respawn=True)
            return
        injected = self._injected(request)
        if injected is not None:
            self._reply(pending, WReply(request.rid, False, error=injected))
            return
        try:
            value = self._job(request)
        except Exception as exc:
            reply = WReply(
                request.rid,
                False,
                error=error_info(exc, file_path=request.file_path, object_path=request.group),
                worker_used=self.budget.used(),
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
            )
        else:
            reply = WReply(
                request.rid,
                True,
                value,
                worker_used=self.budget.used(),
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
            )
        if self._triggered(self._hold_triggers, request):
            self._held.append((pending, reply))
            return
        self._reply(pending, reply)

    def _handle(self, request: WRequest) -> LocalH5File:
        norm = os.path.normcase(os.path.abspath(request.file_path))
        entry = self._handles.get(norm)
        if entry is None:
            handle = LocalH5File(request.file_path, self.budget, metadata_cache_max=WORKER_MDC_MAX)
            handle.open()
            entry = _Handle(handle, handle.key)
            self._handles[norm] = entry
        entry.last_used = time.monotonic()
        if request.file_key != (0, 0, 0, 0):
            size, mtime_ns, inode, dev = request.file_key
            key = entry.key
            same = (key.inode, key.dev) == (inode, dev)
            if same and not request.swmr:
                same = (key.size, key.mtime_ns) == (size, mtime_ns)
            if not same:
                raise FileChangedError(request.file_path)
        return entry.handle

    def _job(self, request: WRequest) -> Any:
        op = request.op
        if op is WOp.PING:
            return None
        handle = self._handle(request)
        if op is WOp.COUNT:
            return count_children(handle, request.group)
        if op is WOp.PAGE:
            entries = child_entries(
                handle, request.group, request.start, request.count or WORKER_PAGE_SIZE
            )
            nbytes = entries_nbytes(entries.names, entries.kinds, entries.addrs.itemsize)
            return (
                entries.names,
                entries.kinds,
                entries.addrs,
                entries.index_type,
                entries.exhausted,
                nbytes,
            )
        if op is WOp.LOCATE:
            return locate_child(handle, request.group, request.name)
        if op is WOp.STORAGE_SIZE:
            return storage_size(handle, request.group)
        if op is WOp.BADGES:
            return self._badges(handle, request)
        if op is WOp.READ_ATTR:
            describe = importlib.import_module("tinyh5.services.describe")
            with read_attr(
                handle,
                request.group,
                request.name,
                self.budget,
                allow_temporary_budget=request.value,
            ) as attr:
                text = describe.format_value(attr.value, None, max_chars=ATTR_TEXT_MAX)
            return (text, len(text) > ATTR_TEXT_MAX)
        if op is WOp.ATTR_PREVIEWS:
            worker_main = importlib.import_module("tinyh5.services.worker_main")
            return worker_main.vlen_attr_previews(handle, request.group)
        if op is WOp.CONVENTIONS:
            wanted = [(path, name) for path in request.paths for name in request.names]
            return read_conventions(handle, self.budget, wanted)
        if op is WOp.LOCATE_ADDRS:
            return self._locate_addrs(handle, request)
        if op is WOp.READ_CELL:
            return self._read_cell(handle, request)
        raise ValueError(f"unsupported operation {op}")

    def _locate_addrs(self, handle: LocalH5File, request: WRequest) -> Any:
        if len(request.addrs) > LOCATE_ADDRS_MAX:
            raise ValueError(
                f"LOCATE_ADDRS carries {len(request.addrs):,} addresses; at most "
                f"{LOCATE_ADDRS_MAX:,} per request"
            )
        found = locate_addresses(
            handle, request.addrs, cancelled=lambda: request.rid in self.cancelled
        )
        return tuple((addr, found[addr]) for addr in dict.fromkeys(request.addrs) if addr in found)

    def _read_cell(self, handle: LocalH5File, request: WRequest) -> Any:
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        slicer = self._slicer
        member = request.fields[0] if request.fields else None
        leaf: tuple[str, ...] = ()
        if member:
            dti = slicer.info(handle, request.group).dtype_info
            if dti is None:
                raise ObjectNotFoundError(request.group, detail="not a dataset")
            leaf = leaf_path(dti, member, request.name)
        try:
            text = cell_text(
                slicer,
                handle,
                request.group,
                request.index,
                member=member,
                leaf=leaf,
                use_cache=False,
                allow_temporary_budget=request.value,
            )
        finally:
            if request.value > 0:  # a raise is approved for this read only (W1 notes)
                handle.release_raised_cache(request.group)
        return (text, len(text) > ATTR_TEXT_MAX)

    def _badges(self, handle: LocalH5File, request: WRequest) -> Any:
        try:
            badges_mod = importlib.import_module("tinyh5.services.badges")
        except ImportError:
            return fake_badge_rows(handle, request.group, request.rows)
        out = badges_mod.BadgeRows([], [], [], bytearray(), [], {}, [])
        badges_mod.compute_badges(
            handle, request.group, request.rows, out, check=lambda: None, deadline=None
        )
        return (
            out.rows,
            out.badges,
            out.sizes,
            bytes(out.kinds),
            out.counts,
            out.errors,
            out.size_pending,
        )

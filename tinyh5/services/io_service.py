"""The one interactive I/O thread (contract 3.3).

One plain ``threading.Thread`` (``tinyh5-io``, daemon) runs jobs from a heap ordered by
``(priority, seq)`` under a ``threading.Condition``; results reach the UI thread through ONE
``Signal(object)`` of a ``_Bridge`` QObject created on the UI thread and connected with a
queued connection [Q1][Q8][Q10][Q16]: results wait in an outbox, a run of them posts one
wakeup, and the UI thread delivers them in batches of at most ``DRAIN_BUDGET_NS`` so input,
timers and painting run between batches (a burst of 3,000 cached jobs otherwise held the UI
thread for half a second on CI's Linux runner); the last :data:`DELIVERY_TRACE_CAPACITY`
deliveries are kept for the event-loop watchdog (:meth:`IoService.delivery_trace`). Every h5py
object lives and dies on the I/O thread: jobs receive the thread's ``IoContext`` and return
plain values (checked when ``check_payloads=True``), and exceptions are converted to
:class:`ErrorInfo` there [G3][G4].

Requests are coalesced by key, dropped when their view's generation moved on (when popped, at
``token.check()`` inside jobs, before emitting and at delivery), and may be sliced with
:class:`Continue`. No QObject is ever freed on the I/O thread [C3]: the thread target is the
module-level :func:`_io_loop`, which holds only the plain :class:`_Shared` state and a weak
reference to the bridge, dereferences it only inside a lock that :meth:`IoService.close`
also takes, and never emits after close; after a failed join the bridge is parked in
``_ORPHANED_BRIDGES``.

The I/O thread paces itself (:class:`~tinyh5.core.gilpace.GilPacer`): after
:data:`GIL_SLICE_NS` of work since it was last idle or paused it sleeps :data:`GIL_PAUSE_S` at
its next safe point (before a queued job, at ``token.check()``, in a chunk walk; with nothing
queued it waits for work, which gives the GIL away by itself). Its jobs give
the GIL back for a fraction of a microsecond many times a millisecond (h5py's ``H5Idec_ref``),
which restarts the UI thread's wait for it each time, so CPython never forces a switch; the
pause hands the GIL over instead (:mod:`tinyh5.core.gilpace`). While results wait for the UI
thread it lasts until the UI thread's event loop has come round to them, for at most
:data:`GIL_TURN_NS`. :meth:`IoService.hold` keeps the
thread from starting jobs while the UI runs a batch that submits many (Close All).

``mode="manual"`` starts no thread: :meth:`IoService.run_pending` runs queued jobs on the
calling thread and delivers synchronously (deterministic unit tests).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import gc
import heapq
import itertools
import logging
import threading
import time
import types
import weakref
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from tinyh5.core.filehandle import FileHandle
from tinyh5.core.gilpace import GilPacer, install
from tinyh5.services.errorinfo import ErrorInfo, error_info, strip_exception
from tinyh5.services.requests import (
    Cancelled,
    CancelToken,
    Continue,
    Generations,
    Outcome,
    Priority,
    RequestHandle,
    TaskTrace,
    ViewKey,
)

if TYPE_CHECKING:
    from tinyh5.services.io_context import IoContext

__all__ = [
    "DELIVERY_TRACE_CAPACITY",
    "DRAIN_BUDGET_NS",
    "GIL_PAUSE_S",
    "GIL_SLICE_NS",
    "GIL_TURN_NS",
    "IO_GC_MIN_INTERVAL_S",
    "IO_IDLE_GC_S",
    "IoService",
    "IoStats",
    "check_plain",
]

log = logging.getLogger(__name__)

#: The heap must have been empty this long before the idle ``gc.collect()`` runs, so h5py ids
#: in cyclic garbage are finalized on the I/O thread rather than on the UI thread [G4].
IO_IDLE_GC_S: Final = 2.0
#: At most one idle collection per this many seconds.
IO_GC_MIN_INTERVAL_S: Final = 30.0
#: The UI thread delivers waiting results for at most this long per event (half a 60 Hz frame).
DRAIN_BUDGET_NS: Final = 8_000_000
#: The I/O thread pauses at its next safe point once it has worked this long since it was last
#: idle or paused (:class:`~tinyh5.core.gilpace.GilPacer`): the longest the UI thread waits for
#: the GIL behind a busy I/O thread, give or take one safe point's distance. The jobs' own
#: slice (``IMAGE_SLICE_MS``, the plot's and grid's continuations): one job that answers an
#: input runs without a pause, sustained work (bursts, continuations, chunk walks) is paced.
#: 5 ms paused each 10-30 ms view job of a zoom storm, which made each answer arrive after
#: the next wheel event, so none was drawn (P2 on CI run 5; docs/PERFORMANCE.md).
GIL_SLICE_NS: Final = 20_000_000
#: The pause: long enough for a UI thread woken when the GIL is released to be scheduled and
#: take it (it then keeps it through its pass: the I/O thread waits behind it).
GIL_PAUSE_S: Final = 0.00025
#: The pause goes on for at most this long while a wakeup posted for waiting results has not
#: started: one pass of the UI thread's event loop enters Python 10-20 times, more than one
#: :data:`GIL_PAUSE_S` covers on a slow machine (R5 on CI runs 26 and 44). A UI thread busy for
#: longer (a paint) costs the I/O thread at most this much per slice.
GIL_TURN_NS: Final = 4_000_000
#: Deliveries (wakeups of the outbox drain) kept for :meth:`IoService.delivery_trace`.
DELIVERY_TRACE_CAPACITY: Final = 256
#: The part name of a delivery in :meth:`IoService.delivery_trace` (stalls read "UI I/O
#: results … ms").
DELIVERY_PART: Final = "I/O results"
#: ``check_plain`` limits (contract 4.2).
PAYLOAD_MAX_DEPTH: Final = 6
PAYLOAD_MAX_ITEMS: Final = 10_000

#: Bridges whose I/O thread outlived ``close()``; never cleared, so the late thread can never
#: release the last reference to a QObject [C3].
_ORPHANED_BRIDGES: list[QObject] = []

type _Job = Callable[[IoContext, CancelToken], object]


# ---------------------------------------------------------------------------------- payloads
_FUNCTION_TYPES: Final = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.MethodWrapperType,
    types.WrapperDescriptorType,
    functools.partial,
)
_LEAF_TYPES: Final = frozenset({type(None), bool, int, float, complex, str, bytes, bytearray})


def _forbidden(value: object) -> str | None:
    """Why ``value`` may not cross to the UI thread, or ``None``."""
    module = type(value).__module__ or ""
    if module == "h5py" or module.startswith("h5py."):
        return f"h5py object {type(value).__qualname__}"
    if isinstance(value, FileHandle):
        return f"file handle {type(value).__qualname__}"
    if isinstance(value, BaseException):
        return f"exception {type(value).__qualname__}"
    if isinstance(value, QObject):
        return f"QObject {type(value).__qualname__}"
    if isinstance(value, _FUNCTION_TYPES):
        return f"function {getattr(value, '__qualname__', type(value).__qualname__)}"
    return None


def check_plain(
    value: object, *, max_depth: int = PAYLOAD_MAX_DEPTH, max_items: int | None = PAYLOAD_MAX_ITEMS
) -> None:
    """Raise ``TypeError`` if ``value`` contains an h5py object, a file handle, an exception,
    a QObject, a function or a method (contract 4.2, payload rule).

    Walks tuples, lists, sets, dicts (keys and values), dataclass fields, object-dtype NumPy
    arrays and the fields of structured arrays and records (``np.void``) whose dtype holds
    objects, nested compounds included, to ``max_depth`` levels, inspecting at most
    ``max_items`` objects (``None``: all of them; M3 contract 4.2.6 [V6]). Thread: any.
    """
    stack: list[tuple[object, int, str]] = [(value, 0, "value")]
    seen = 0
    while stack and (max_items is None or seen < max_items):
        obj, depth, where = stack.pop()
        seen += 1
        if type(obj) in _LEAF_TYPES:
            continue
        reason = _forbidden(obj)
        if reason is not None:
            raise TypeError(f"payload holds a {reason} at {where}")
        if depth >= max_depth:
            continue
        if isinstance(obj, dict):
            for k, v in obj.items():
                stack.append((k, depth + 1, f"{where}[key {k!r}]"))
                stack.append((v, depth + 1, f"{where}[{k!r}]"))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend((item, depth + 1, f"{where}[{i}]") for i, item in enumerate(obj))
        elif isinstance(obj, (np.ndarray, np.void)):
            dtype = obj.dtype
            if not dtype.hasobject:
                continue
            if dtype.names is not None:
                # A structured array (or record): M2's walk saw only np.void records here and
                # passed reference fields unchecked [V6]. Each field that holds objects is
                # walked as an array of its own at the same depth (a field is a view of the
                # same values, not a level of nesting), so nested compounds take this branch
                # again however deep their members are.
                fields = dtype.fields or {}
                stack.extend(
                    (obj[name], depth, f"{where}[{name!r}]")
                    for name in dtype.names
                    if fields[name][0].hasobject
                )
            elif isinstance(obj, np.ndarray):
                count = int(obj.size)
                limit = count if max_items is None else min(count, max_items - seen)
                # ``flat`` walks in C order without copying a strided view (a field of a
                # structured array) the way ``reshape(-1)`` would. Plain elements (None,
                # bytes, str: most cells) are counted here; only the others are queued with
                # their location (13 ms per 65,536 objects when every one was queued).
                for i, item in enumerate(itertools.islice(obj.flat, max(0, limit))):
                    if type(item) in _LEAF_TYPES:
                        seen += 1
                    else:
                        stack.append((item, depth + 1, f"{where}.flat[{i}]"))
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            stack.extend(
                (getattr(obj, f.name, None), depth + 1, f"{where}.{f.name}")
                for f in dataclasses.fields(obj)
            )


def _release(value: object) -> None:
    """Call ``value.release()`` when it has one (a dropped result must not keep a lease)."""
    release = getattr(value, "release", None)
    if callable(release):
        try:
            release()
        except Exception:
            log.exception("releasing a dropped result failed")


# ---------------------------------------------------------------------------------- state
@dataclass(slots=True)
class IoStats:
    """Counters, written by the I/O thread (``submitted``/``coalesced`` under the condition by
    the UI thread, ``delivered``/``dropped_on_delivery`` by the UI thread), read anywhere."""

    submitted: int = 0
    coalesced: int = 0
    dropped_stale: int = 0
    dropped_cancelled: int = 0
    ran: int = 0
    failed: int = 0
    delivered: int = 0
    dropped_on_delivery: int = 0


@dataclass(eq=False, slots=True)
class _Request:
    rid: int
    priority: Priority
    view: ViewKey
    generation: int
    job: _Job
    key: Hashable | None
    label: str
    token: CancelToken
    t_submit_ns: int
    seq: int = 0


@dataclass(eq=False, slots=True)
class _Dropped:
    """Sent instead of an Outcome when a request ended without a result its view did not
    cause (a job raised :class:`Cancelled` on its own), so the UI drops the callback."""

    rid: int


@dataclass(eq=False)
class _Shared:
    """Everything the I/O thread uses; never a reference to the IoService or a QObject."""

    context_factory: Callable[[], IoContext]
    gens: Generations
    check_payloads: bool
    trace: collections.deque[TaskTrace]
    #: the I/O thread's GIL pacer (installed on that thread; polled between jobs)
    pacer: GilPacer
    cond: threading.Condition = field(default_factory=threading.Condition)
    emit_lock: threading.Lock = field(default_factory=threading.Lock)
    trace_lock: threading.Lock = field(default_factory=threading.Lock)
    #: results on their way to the UI thread, oldest first (under ``emit_lock``)
    outbox: collections.deque[Any] = field(default_factory=collections.deque)
    #: a wakeup is posted to the bridge and has not started yet (under ``emit_lock``)
    wake_posted: bool = False
    #: ``(started_ns, ended_ns)`` of the last deliveries (UI thread only)
    deliveries: collections.deque[tuple[int, int]] = field(
        default_factory=lambda: collections.deque(maxlen=DELIVERY_TRACE_CAPACITY)
    )
    heap: list[tuple[int, int, _Request]] = field(default_factory=list)
    keys: dict[Hashable, _Request] = field(default_factory=dict)
    tokens: dict[int, CancelToken] = field(default_factory=dict)
    seq: Callable[[], int] = field(default_factory=lambda: itertools.count().__next__)
    stats: IoStats = field(default_factory=IoStats)
    stop: bool = False
    closed: bool = False
    #: :meth:`IoService.hold` blocks open: no job is popped while it is above 0 (under ``cond``)
    holds: int = 0
    busy: TaskTrace | None = None
    idle_since: float | None = None
    last_gc: float = float("-inf")
    gc_due: bool = False  #: a job ran since the last idle collection


def _finish_locked(shared: _Shared, req: _Request) -> None:
    """Forget ``req`` (final result or drop). Caller holds ``shared.cond``."""
    if req.key is not None and shared.keys.get(req.key) is req:
        del shared.keys[req.key]
    if shared.tokens.get(req.rid) is req.token:
        del shared.tokens[req.rid]


def _pop_locked(shared: _Shared) -> _Request | None:
    """The next request that should run, skipping cancelled and stale ones (lazy deletion).
    Caller holds ``shared.cond``."""
    while shared.heap:
        _, _, req = heapq.heappop(shared.heap)
        if req.token.explicitly_cancelled:
            shared.stats.dropped_cancelled += 1
            _finish_locked(shared, req)
            continue
        if req.token.cancelled:
            shared.stats.dropped_stale += 1
            _finish_locked(shared, req)
            continue
        return req
    return None


def _push_locked(shared: _Shared, req: _Request) -> None:
    req.seq = shared.seq()
    heapq.heappush(shared.heap, (int(req.priority), req.seq, req))
    shared.idle_since = None


def _record_trace(shared: _Shared, trace: TaskTrace) -> None:
    with shared.trace_lock:
        shared.trace.append(trace)


def _run_one(shared: _Shared, ctx: Any, ctx_error: ErrorInfo | None, req: _Request) -> list[Any]:
    """Run ``req`` on the calling thread; returns what to deliver (Outcomes or a _Dropped).
    Re-queues the continuation of a :class:`Continue`."""
    t_start = time.perf_counter_ns()
    shared.busy = TaskTrace(req.label, req.view, req.priority, t_start, 0)
    shared.gc_due = True  # failed jobs leave garbage too (exceptions holding h5py ids)
    partial = False
    try:
        if ctx_error is not None:
            out = Outcome(
                req.rid,
                req.view,
                req.generation,
                False,
                error=ctx_error,
                t_submit_ns=req.t_submit_ns,
                t_start_ns=t_start,
                t_end_ns=time.perf_counter_ns(),
            )
            shared.stats.failed += 1
            with shared.cond:
                _finish_locked(shared, req)
            return [out]
        try:
            value = req.job(ctx, req.token)
        except Cancelled:
            with shared.cond:
                shared.stats.dropped_cancelled += 1
                _finish_locked(shared, req)
            if req.token.cancelled:
                return []
            return [_Dropped(req.rid)]
        except Exception as exc:
            if req.token.cancelled:  # e.g. InterruptedError from a cancelled core walk
                strip_exception(exc)
                with shared.cond:
                    shared.stats.dropped_cancelled += 1
                    _finish_locked(shared, req)
                return []
            try:
                info = error_info(exc)
            except Exception:  # never lose the request: deliver a minimal record
                log.exception("converting a job error failed")
                info = ErrorInfo(
                    type(exc).__name__, "TinyH5 hit an internal error.", None, "", "", True
                )
            shared.stats.failed += 1
            with shared.cond:
                _finish_locked(shared, req)
            return [
                Outcome(
                    req.rid,
                    req.view,
                    req.generation,
                    False,
                    error=info,
                    t_submit_ns=req.t_submit_ns,
                    t_start_ns=t_start,
                    t_end_ns=time.perf_counter_ns(),
                )
            ]
        shared.stats.ran += 1
        t_end = time.perf_counter_ns()
        nxt: _Job | None = None
        if isinstance(value, Continue):
            partial = True
            nxt = value.next_job
            value = value.value
        if req.token.cancelled:  # stale or cancelled while it ran: drop it here already
            _release(value)
            with shared.cond:
                if req.token.explicitly_cancelled:
                    shared.stats.dropped_cancelled += 1
                else:
                    shared.stats.dropped_stale += 1
                _finish_locked(shared, req)
            return []
        if shared.check_payloads:
            try:
                check_plain(value)
            except TypeError as exc:
                _release(value)
                with shared.cond:
                    _finish_locked(shared, req)
                shared.stats.failed += 1
                return [
                    Outcome(
                        req.rid,
                        req.view,
                        req.generation,
                        False,
                        error=error_info(exc),
                        t_submit_ns=req.t_submit_ns,
                        t_start_ns=t_start,
                        t_end_ns=t_end,
                    )
                ]
        outcomes: list[Any] = []
        if nxt is not None:
            if value is not None:
                outcomes.append(
                    Outcome(
                        req.rid,
                        req.view,
                        req.generation,
                        True,
                        value,
                        partial=True,
                        t_submit_ns=req.t_submit_ns,
                        t_start_ns=t_start,
                        t_end_ns=t_end,
                    )
                )
            follow = _Request(
                req.rid,
                req.priority,
                req.view,
                req.generation,
                nxt,
                req.key,
                req.label,
                req.token,
                req.t_submit_ns,
            )
            with shared.cond:
                if shared.stop:
                    _finish_locked(shared, req)
                else:
                    if req.key is not None and shared.keys.get(req.key) is req:
                        shared.keys[req.key] = follow
                    _push_locked(shared, follow)
                    shared.cond.notify()
            return outcomes
        with shared.cond:
            _finish_locked(shared, req)
        return [
            Outcome(
                req.rid,
                req.view,
                req.generation,
                True,
                value,
                t_submit_ns=req.t_submit_ns,
                t_start_ns=t_start,
                t_end_ns=t_end,
            )
        ]
    finally:
        shared.busy = None
        _record_trace(
            shared,
            TaskTrace(req.label, req.view, req.priority, t_start, time.perf_counter_ns(), partial),
        )


def _next_blocking(shared: _Shared) -> _Request | None:
    """I/O thread: wait for the next request (none is popped while the service is held); runs
    the idle collection when due. After a wait the pacer starts a fresh slice. ``None`` once
    stopped."""
    waited = False
    while True:
        collect = False
        with shared.cond:
            while True:
                if shared.stop:
                    return None
                if shared.holds:
                    shared.cond.wait()
                    waited = True
                    continue
                req = _pop_locked(shared)
                if req is not None:
                    shared.idle_since = None
                    if waited:
                        shared.pacer.restart()
                    return req
                now = time.monotonic()
                if shared.idle_since is None:
                    shared.idle_since = now
                waited = True
                if not shared.gc_due:
                    shared.cond.wait()
                    continue
                due = max(shared.idle_since + IO_IDLE_GC_S, shared.last_gc + IO_GC_MIN_INTERVAL_S)
                if now >= due:
                    collect = True
                    break
                shared.cond.wait(due - now)
        if collect:
            shared.gc_due = False
            shared.last_gc = time.monotonic()
            try:
                gc.collect()
            except Exception:
                log.exception("idle garbage collection failed")


def _emit(shared: _Shared, bridge_ref: weakref.ref[_Bridge], item: Any) -> None:
    """I/O thread: hand ``item`` to the UI thread unless the service was closed: into the
    outbox, posting a wakeup unless one is waiting already. The bridge is dereferenced only
    under ``emit_lock``, which ``close()`` takes to set ``closed``, so after close returns
    this thread never holds a reference to it."""
    with shared.emit_lock:
        if not shared.closed:
            bridge = bridge_ref()
            if bridge is not None:
                try:
                    if not shared.wake_posted:
                        bridge.wake.emit()
                        shared.wake_posted = True
                    shared.outbox.append(item)
                    return
                except RuntimeError:  # the bridge was deleted (application exit) [Q11]
                    pass
                finally:
                    del bridge
    if isinstance(item, Outcome):
        _release(item.value)


def _had_a_turn(shared: _Shared) -> bool:
    """I/O thread, during a GIL pause: no wakeup is waiting for the UI thread (it started the last
    one, and that one left no results for another), or none will be started any more. Two plain
    reads, without the lock."""
    return not shared.wake_posted or shared.closed


def _io_loop(shared: _Shared, bridge_ref: weakref.ref[_Bridge]) -> None:
    """Thread target of ``tinyh5-io`` (module level: the thread never holds the service)."""
    ctx: Any = None
    ctx_error: ErrorInfo | None = None
    install(shared.pacer)  # token.check() and the chunk walk pause on this thread
    shared.pacer.wait_for(functools.partial(_had_a_turn, shared), GIL_TURN_NS)
    try:
        try:
            ctx = shared.context_factory()
        except Exception as exc:
            log.exception("creating the I/O context failed")
            ctx_error = error_info(exc)
        while True:
            # Before a queued job (the UI may queue a more urgent one meanwhile). With none
            # queued the thread waits for work, which hands the GIL over anyway; a pause there
            # only delays the next request of a single-flight view (P2 on CI run 6: 38 pauses
            # of up to 20 ms on macOS while the UI thread was busy).
            if shared.heap:
                shared.pacer.poll()
            req = _next_blocking(shared)
            if req is None:
                return
            items = _run_one(shared, ctx, ctx_error, req)
            del req
            while items:
                # pop first: once emitted, this thread keeps no reference to the payload
                _emit(shared, bridge_ref, items.pop(0))
    finally:
        if ctx is not None:
            close_all = getattr(ctx, "close_all", None)
            if callable(close_all):
                try:
                    close_all()
                except Exception:
                    log.exception("closing the I/O context failed")
        ctx = None
        install(None)
        shared.pacer.wait_for(None, 0)  # it holds ``shared``, which holds the pacer


# ---------------------------------------------------------------------------------- UI side
class _Bridge(QObject):
    """Lives on the UI thread; the I/O thread emits ``wake`` on it (queued) when results wait
    in the outbox (``Outcome | _Dropped``, never through Qt: Python objects keep ints
    >= 2**31 [Q6])."""

    wake = Signal()

    def __init__(self, service: IoService, shared: _Shared) -> None:
        super().__init__()
        self._service_ref = weakref.ref(service)
        self._shared = shared
        self.wake.connect(self._drain, Qt.ConnectionType.QueuedConnection)

    def _drain(self) -> None:
        """Deliver waiting results, oldest first, for at most ``DRAIN_BUDGET_NS``. A wakeup for
        the rest is queued before the first of them is delivered: other events run before it,
        and a nested event loop that a callback starts goes on delivering. Each delivery's
        span is kept in ``deliveries``."""
        shared = self._shared
        started = time.perf_counter_ns()
        try:
            deadline = started + DRAIN_BUDGET_NS
            with shared.emit_lock:
                shared.wake_posted = False  # this wakeup started: new results post another
            while True:
                with shared.emit_lock:
                    if not shared.outbox:
                        return
                    item = shared.outbox.popleft()
                    if shared.outbox and not shared.wake_posted:
                        self.wake.emit()
                        shared.wake_posted = True
                self._dispatch(item)
                del item
                if time.perf_counter_ns() >= deadline:
                    return  # the rest has a wakeup queued (above, or by the I/O thread)
        except Exception:  # a Qt slot must not raise (contract 3.7)
            log.exception("I/O delivery failed")
        finally:
            shared.deliveries.append((started, time.perf_counter_ns()))

    def _dispatch(self, item: object) -> None:
        try:
            service = self._service_ref()
            if service is None:
                if isinstance(item, Outcome):
                    _release(item.value)
                return
            service._deliver(item)
        except Exception:  # a UI bug must not stop later deliveries
            log.exception("I/O delivery failed")


def _shutdown_shared(shared: _Shared) -> None:
    """Finalizer of an IoService dropped without ``close()``: stop the thread, and release
    the results never delivered."""
    with shared.emit_lock:
        shared.closed = True
        waiting = list(shared.outbox)
        shared.outbox.clear()
    for item in waiting:
        if isinstance(item, Outcome):
            _release(item.value)
    del waiting
    with shared.cond:
        shared.stop = True
        for _, _, req in shared.heap:
            req.token.cancel()
        shared.heap.clear()
        shared.keys.clear()
        shared.tokens.clear()
        shared.cond.notify_all()


class IoService:
    """UI-thread facade of the I/O thread. ``submit``, ``cancel``, ``bump`` and ``close`` are
    called on the UI thread; ``on_done`` callbacks run on the UI thread, at most one final
    Outcome per request (plus partial ones for :class:`Continue`), never after close."""

    def __init__(
        self,
        context_factory: Callable[[], IoContext],
        *,
        mode: Literal["thread", "manual"] = "thread",
        check_payloads: bool = False,
        trace_capacity: int = 4096,
        pacer: GilPacer | None = None,
    ) -> None:
        """``pacer``: the I/O thread's GIL pacer (default :data:`GIL_SLICE_NS` and
        :data:`GIL_PAUSE_S`; tests give one with their own clock). Manual mode installs none:
        its jobs run on the caller's thread, which then has nobody to give the GIL to."""
        if mode not in ("thread", "manual"):
            raise ValueError(f"mode must be 'thread' or 'manual', got {mode!r}")
        self._mode = mode
        self._gens = Generations()
        self._shared = _Shared(
            context_factory=context_factory,
            gens=self._gens,
            check_payloads=check_payloads,
            trace=collections.deque(maxlen=max(1, int(trace_capacity))),
            pacer=pacer if pacer is not None else GilPacer(GIL_SLICE_NS, GIL_PAUSE_S),
        )
        self._callbacks: dict[int, tuple[ViewKey, Callable[[Outcome], None]]] = {}
        self._rids = itertools.count(1)
        self._closed = False
        self._joined = False
        # manual mode: the context, created on first run_pending (on the calling thread)
        self._manual_ctx: Any = None
        self._manual_ctx_error: ErrorInfo | None = None
        self._manual_ctx_made = False
        self._bridge: _Bridge | None = None
        self._thread: threading.Thread | None = None
        self._finalizer = weakref.finalize(self, _shutdown_shared, self._shared)
        self._finalizer.atexit = False
        if mode == "thread":
            self._bridge = _Bridge(self, self._shared)
            self._thread = threading.Thread(
                target=_io_loop,
                args=(self._shared, weakref.ref(self._bridge)),
                name="tinyh5-io",
                daemon=True,
            )
            self._thread.start()

    # ------------------------------------------------------------------ UI thread API
    def submit(
        self,
        priority: Priority,
        view: ViewKey,
        job: _Job,
        on_done: Callable[[Outcome], None],
        *,
        key: Hashable | None = None,
        label: str = "",
    ) -> RequestHandle:
        """Queue ``job``; ``on_done`` receives its Outcome(s) on the UI thread. A newer
        request with the same ``key`` cancels this one. Thread: UI."""
        rid = next(self._rids)
        generation = self._gens.current(view)
        handle = RequestHandle(rid, view, generation)
        if self._closed:
            return handle
        token = CancelToken(self._gens, view, generation)
        req = _Request(
            rid,
            Priority(priority),
            view,
            generation,
            job,
            key,
            label,
            token,
            time.perf_counter_ns(),
        )
        self._callbacks[rid] = (view, on_done)
        shared = self._shared
        with shared.cond:
            shared.stats.submitted += 1
            if key is not None:
                old = shared.keys.get(key)
                if old is not None:
                    old.token.cancel()  # lazy deletion (queued) or stop at check() (running)
                    self._callbacks.pop(old.rid, None)
                    shared.stats.coalesced += 1
                shared.keys[key] = req
            shared.tokens[rid] = token
            _push_locked(shared, req)
            shared.cond.notify()
        return handle

    def cancel(self, handle: RequestHandle) -> None:
        """Nothing more is delivered for ``handle``; the job is skipped, or stops at its next
        ``token.check()``. Thread: UI."""
        self._callbacks.pop(handle.rid, None)
        with self._shared.cond:
            token = self._shared.tokens.get(handle.rid)
        if token is not None:
            token.cancel()

    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale; returns the new generation.
        Thread: UI."""
        generation = self._gens.bump(view)
        stale = [rid for rid, (v, _) in self._callbacks.items() if v == view]
        for rid in stale:
            del self._callbacks[rid]
        return generation

    def generation(self, view: ViewKey) -> int:
        """Thread: any."""
        return self._gens.current(view)

    @property
    def generations(self) -> Generations:
        return self._gens

    @contextlib.contextmanager
    def hold(self) -> Iterator[None]:
        """The I/O thread starts no job until the block ends (a job running when it starts
        finishes; nested holds count). For a UI batch that submits many jobs and then goes on
        working (Close All: 200 closes, then 200 ``fileClosed`` and the rows' removal): the
        jobs would otherwise compete with it for the GIL, and its time doubled. Manual mode's
        :meth:`run_pending` ignores holds. Thread: UI."""
        shared = self._shared
        with shared.cond:
            shared.holds += 1
        try:
            yield
        finally:
            with shared.cond:
                shared.holds -= 1
                if not shared.holds:
                    shared.cond.notify()

    @property
    def held(self) -> bool:
        """Inside a :meth:`hold` block. Thread: any."""
        return self._shared.holds > 0

    @property
    def pacer(self) -> GilPacer:
        """The I/O thread's GIL pacer (its ``pauses`` and ``paused_ns`` count what it gave
        away). Thread: any (read only)."""
        return self._shared.pacer

    def pending_count(self) -> int:
        """Queued requests that will still run. Thread: any."""
        with self._shared.cond:
            return sum(1 for _, _, req in self._shared.heap if not req.token.cancelled)

    def busy(self) -> TaskTrace | None:
        """The running job (``t_end_ns`` 0), or ``None``. Thread: any."""
        return self._shared.busy

    def trace(self) -> list[TaskTrace]:
        """Snapshot of the last ``trace_capacity`` completed jobs, oldest first. Thread: any."""
        with self._shared.trace_lock:
            return list(self._shared.trace)

    def delivery_trace(self) -> list[tuple[str, int, float]]:
        """The UI thread's last :data:`DELIVERY_TRACE_CAPACITY` deliveries of waiting results
        (one per wakeup, at most about ``DRAIN_BUDGET_NS`` each), oldest first, as
        ``(DELIVERY_PART, started_ns, duration_ms)`` on the ``time.perf_counter_ns()`` clock:
        a ``UiTraceSource`` of the event-loop watchdog, whose stalls then read "UI I/O
        results 3× 21.0 ms". Synchronous deliveries (``mode="manual"``) are not listed.
        Thread: UI."""
        return [
            (DELIVERY_PART, started, (ended - started) / 1e6)
            for started, ended in self._shared.deliveries
        ]

    @property
    def stats(self) -> IoStats:
        return self._shared.stats

    @property
    def mode(self) -> Literal["thread", "manual"]:
        return self._mode

    @property
    def closed(self) -> bool:
        return self._closed

    def run_pending(self, max_jobs: int | None = None) -> int:
        """Manual mode: run queued jobs (continuations included) on the calling thread in heap
        order, delivering synchronously; returns how many jobs ran."""
        if self._mode != "manual":
            raise RuntimeError("run_pending() is only available in manual mode")
        ran = 0
        shared = self._shared
        while not self._closed and (max_jobs is None or ran < max_jobs):
            with shared.cond:
                req = _pop_locked(shared)
            if req is None:
                break
            if not self._manual_ctx_made:
                self._manual_ctx_made = True
                try:
                    self._manual_ctx = shared.context_factory()
                except Exception as exc:
                    log.exception("creating the I/O context failed")
                    self._manual_ctx_error = error_info(exc)
            items = _run_one(shared, self._manual_ctx, self._manual_ctx_error, req)
            ran += 1
            for item in items:
                self._deliver(item)
        return ran

    def close(self, timeout: float = 1.0) -> bool:
        """Stop the I/O thread: queued requests are dropped, nothing is delivered any more,
        and the thread closes every handle in its ``finally``. Returns True if the thread
        ended within ``timeout`` (always True in manual mode). After a failed join the caller
        must end the process with ``os._exit`` (contract 3.3). Thread: UI."""
        if self._closed:
            return self._joined
        self._closed = True
        _shutdown_shared(self._shared)
        self._finalizer.detach()
        self._callbacks.clear()
        if self._mode == "manual":
            ctx, self._manual_ctx = self._manual_ctx, None
            if ctx is not None:
                close_all = getattr(ctx, "close_all", None)
                if callable(close_all):
                    try:
                        close_all()
                    except Exception:
                        log.exception("closing the I/O context failed")
            self._joined = True
            return True
        if self._thread is None:  # pragma: no cover  (thread mode always has one)
            self._joined = True
            return True
        self._thread.join(max(0.0, timeout))
        self._joined = not self._thread.is_alive()
        if self._joined:
            self._bridge = None  # dropped here, on the UI thread
        elif self._bridge is not None:
            _ORPHANED_BRIDGES.append(self._bridge)
        return self._joined

    # ------------------------------------------------------------------ delivery (UI)
    def _deliver(self, item: object) -> None:
        if isinstance(item, _Dropped):
            self._callbacks.pop(item.rid, None)
            return
        if not isinstance(item, Outcome):
            log.error("unexpected I/O delivery %r", type(item).__name__)
            return
        out = item
        stats = self._shared.stats
        entry = self._callbacks.get(out.rid)
        if (
            self._closed
            or entry is None
            or self._gens.current(out.view) != out.generation
            or entry[0] != out.view
        ):
            stats.dropped_on_delivery += 1
            if not out.partial:
                self._callbacks.pop(out.rid, None)
            _release(out.value)
            return
        if not out.partial:
            del self._callbacks[out.rid]
        stats.delivered += 1
        try:
            entry[1](out)
        except Exception:  # a UI bug must not stop later deliveries [Q13]
            log.exception("I/O result callback failed (%s)", out.view)

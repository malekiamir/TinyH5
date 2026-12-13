"""``WorkerClient``: spawns and supervises the background worker process (contract 3.5).

The worker (``services.worker_main``) runs the HDF5 calls that hold the GIL for hundreds of
milliseconds; this class is its UI-thread facade and implements
:class:`~tinyh5.services.ports.WorkerPort`. Threads and ownership:

* **UI thread**: :meth:`WorkerClient.submit`, :meth:`~WorkerClient.cancel`,
  :meth:`~WorkerClient.restart`, :meth:`~WorkerClient.close`; the table of outstanding
  callbacks; the crash counter; the kill timer of cancelled jobs; the ``worker`` budget lease
  that mirrors the child's usage (``BudgetLease.resize``). Replies are delivered here, through
  one queued ``Signal(object)`` of a ``_Bridge`` QObject created on this thread.
* **writer thread** ``tinyh5-worker-writer``: spawns the process (the 22.6 ms first
  ``Process.start`` and the spawn itself never touch the UI thread [G14]), sends requests taken
  from a ``queue.SimpleQueue``, re-sends the unanswered requests of a process the client
  killed, and reaps old processes. It blocks in ``SimpleQueue.get`` / ``Connection.send`` /
  ``Process.join``, all GIL-releasing waits [G13].
* **reader thread** ``tinyh5-worker-reader`` (one per process): blocks in
  ``Connection.recv`` and emits each reply on the bridge; logs the child's forwarded log
  records (``WLog``) under ``tinyh5.worker``; ends on EOF.

Neither helper thread holds the client or a strong reference to the bridge: their targets are
module-level functions holding the plain ``_Shared`` state and a ``weakref`` to the bridge,
dereferenced only under ``emit_lock`` (which :meth:`~WorkerClient.close` also takes) and never
after close; a bridge whose helper thread outlives ``close()`` is parked in
``_ORPHANED_BRIDGES`` so it is never freed on a foreign thread [C3].

Restart policy: EOF on the reader when the client did not end the process is a crash: every
outstanding request fails with ``WorkerCrashed`` and the worker is respawned at once, at most
:data:`MAX_CRASH_RESTARTS` times per :data:`CRASH_WINDOW_S`; one more crash in that window
makes the state ``"unavailable"`` (every request then fails at once with
``WorkerUnavailable``) until :meth:`~WorkerClient.restart`. When the job the process runs (it
publishes the rid in a shared slot) is a cancelled one still running
:data:`WORKER_KILL_AFTER_S` after its cancel (one uninterruptible HDF5 call can run on), the
client kills the process and spawns a new one; its other unanswered requests are sent to the
new process. A cancelled request that only waits behind another job is never a reason to kill:
the child answers its CANCEL when it next reads the pipe. Such client-initiated terminations
never count as crashes. A reply the process sent before the client ended it is still
delivered (it was taken out of the requests to re-send when it arrived).

Step jobs (``worker_protocol.STEP_OPS``: a plot scan or an exact view, M4 contract 3.7) are the
exception to the re-send: a new process would start them over at their first row. When the
client ends a process itself (:meth:`~WorkerClient.restart`, or the kill of an overdue cancelled
job), each outstanding step job is taken out of the requests to re-send under the lock and
answered ``WorkerRestarted`` (:data:`WORKER_RESTARTED`) on the UI thread; its owner submits it
again if it still wants it. A real crash fails every request with ``WorkerCrashed`` as before.
A step job's ``WProgress`` messages reach the UI thread as ``_Progress(epoch, message)``: those of
a process that is no longer the current one are dropped; the others mirror the child's
``worker_used`` and go to the request's ``on_progress`` while it still has its reply callback.

A cancel normally drops the request's callbacks at once. ``cancel(rid, keep_reply=True)`` (an
export's cancel, Milestone 5a contract 3.6 #5) drops only ``on_progress``: a request not sent yet
is answered ``Cancelled`` on a later event-loop pass (it is never sent); one the process has got
keeps ``on_reply`` for its one final reply (``Cancelled``, or its result when it finished
first), and when the client ends that process (a restart, or the kill of an overdue cancel) it
is answered ``WORKER_RESTARTED`` like a step job and never re-sent; a crash answers it
``WorkerCrashed``. So its owner always learns how it ended (an export deletes its part file
after a restart or crash). A request whose reply the reader already took gets that reply.

Allocator policy (M3 contract 3.7): a spawned child inherits the environment when it starts,
and libmalloc reads ``MallocLargeCache`` only then, so the writer thread sets
``runtime.malloc_env()`` in ``os.environ`` right before each ``Process.start()`` and restores the
previous values right after (one lock for every client); only values that differ are written,
so a process that already has the policy (the re-executed app, a test session) never changes
its environment.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import itertools
import logging
import multiprocessing
import multiprocessing.connection
import os
import queue
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.core.budget import MIN_TOTAL, WORKER, BudgetSnapshot, MemoryBudget
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.ports import WorkerState
from tinyh5.services.requests import Priority
from tinyh5.services.runtime import malloc_env
from tinyh5.services.worker_main import CANCELLED, worker_main
from tinyh5.services.worker_protocol import (
    JOB_OPS,
    STEP_OPS,
    WLog,
    WOp,
    WProgress,
    WReply,
    WRequest,
)

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

__all__ = [
    "CRASH_WINDOW_S",
    "MAX_CRASH_RESTARTS",
    "WORKER_CRASHED",
    "WORKER_KILL_AFTER_S",
    "WORKER_RESTARTED",
    "WORKER_UNAVAILABLE",
    "WorkerClient",
]

log = logging.getLogger(__name__)
#: The worker process's own log records, forwarded over the pipe (``WLog``).
worker_log = logging.getLogger("tinyh5.worker")

#: A cancelled job still running this long after its cancel gets the process killed (a single
#: count or skip cannot be interrupted) [contract 3.5]. A cancelled job that has not started
#: (it waits behind another job) gets its deadline moved on by this much at each check.
WORKER_KILL_AFTER_S: Final = 3.0
#: Crash restarts allowed per window; one more crash makes the worker unavailable.
MAX_CRASH_RESTARTS: Final = 3
CRASH_WINDOW_S: Final = 60.0
#: Priority of the readiness PING sent first to every new process (runs before any job).
_PING_PRIORITY: Final = -1
#: How long the writer waits for an ended process and its reader thread when respawning.
_REAP_S: Final = 1.0
#: Shortest interval between two checks of a cancelled request that waits behind another job
#: (product decision: a tiny ``kill_after_s`` must not turn the kill timer into a busy loop).
_RECHECK_MIN_S: Final = 0.05

WORKER_CRASHED: Final = plain_error(
    "WorkerCrashed",
    "The background worker stopped unexpectedly.",
    hint="TinyH5 restarted it. Try again.",
)
WORKER_UNAVAILABLE: Final = plain_error(
    "WorkerUnavailable",
    "Background work stopped: very large groups cannot be counted, searched or listed past "
    "their first links.",
    hint="Restart it, or reopen the file.",
)
#: The reply of a step job (``worker_protocol.STEP_OPS``: a scan or an exact view) whose process
#: the client ended itself: a restart, or the kill of another job's overdue cancel. Such a job is
#: never sent to the next process (it would start over at its first row); its owner submits it
#: again if it still wants it (M4 contract 3.7).
WORKER_RESTARTED: Final = plain_error(
    "WorkerRestarted",
    "The background worker was restarted before this work finished.",
    hint="TinyH5 restarted it. Try again.",
)

#: Bridges whose helper threads outlived ``close()``; never cleared, so a late thread can
#: never release the last reference to a QObject [C3].
_ORPHANED_BRIDGES: list[QObject] = []

_STOP: Final = ("stop",)

#: Serialises the environment change around ``Process.start()``: each client's writer thread
#: spawns its own processes, and one thread's restore must not undo another's start.
_SPAWN_ENV_LOCK: Final = threading.Lock()


@contextlib.contextmanager
def _malloc_policy_environ() -> Iterator[None]:
    """Writer thread: ``os.environ`` holds ``runtime.malloc_env()`` while the body runs (the
    ``Process.start()`` of a spawned child, which inherits the environment then), and every
    variable it changed gets its previous value back (or is removed) right after, also when the
    start fails. Variables that already hold the policy's value are not written at all."""
    with _SPAWN_ENV_LOCK:
        saved: dict[str, str | None] = {}
        try:
            for name, value in malloc_env().items():
                previous = os.environ.get(name)
                if previous != value:
                    saved[name] = previous
                    os.environ[name] = value
            yield
        finally:
            for name, previous in saved.items():
                if previous is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = previous


# ---------------------------------------------------------------------------------- messages
@dataclass(frozen=True, slots=True, eq=False)
class _Reply:
    epoch: int
    reply: WReply


@dataclass(frozen=True, slots=True, eq=False)
class _Progress:
    epoch: int
    progress: WProgress


@dataclass(frozen=True, slots=True)
class _Eof:
    epoch: int


@dataclass(frozen=True, slots=True)
class _SpawnFailed:
    epoch: int
    message: str


@dataclass(eq=False)
class _Shared:
    """State shared by the UI thread and the helper threads; never a QObject. Fields marked
    "lock" are read and written under ``lock``."""

    budget: MemoryBudget
    lock: threading.Lock = field(default_factory=threading.Lock)
    emit_lock: threading.Lock = field(default_factory=threading.Lock)
    queue: queue.SimpleQueue[tuple[Any, ...]] = field(default_factory=queue.SimpleQueue)
    #: lock: rids whose callback is still waiting (the writer skips the others).
    live: set[int] = field(default_factory=set)
    #: lock: requests sent to the current process and not answered yet.
    sent: dict[int, WRequest] = field(default_factory=dict)
    #: lock: requests waiting for a process (none yet, or the last one died).
    backlog: dict[int, WRequest] = field(default_factory=dict)
    #: lock: incarnation of the current process (0 before the first spawn).
    epoch: int = 0
    #: lock: epochs the client ended itself or already treated as crashed.
    ended: set[int] = field(default_factory=set)
    process: BaseProcess | None = None  #: lock
    conn: Connection | None = None  #: lock
    cancel_slot: Any = None  #: lock; the current process's ``Value("q", lock=False)``
    #: lock; the current process's ``Value("q", lock=False)`` holding the rid of the job it
    #: runs (0 while idle); written by the child only
    running_slot: Any = None
    readers: list[threading.Thread] = field(default_factory=list)  #: lock
    budget_total: int = 0  #: lock; the ``worker`` limit the current process was given
    closed: bool = False  #: set under ``emit_lock`` and ``lock``

    def is_closed(self) -> bool:
        """``closed``, read afresh (a plain attribute read is narrowed by type checkers)."""
        return self.closed


def _emit(shared: _Shared, bridge_ref: weakref.ref[_Bridge], item: object) -> None:
    """Helper threads: hand ``item`` to the UI thread unless the client was closed. The bridge
    is dereferenced only under ``emit_lock``, so once ``close()`` has set ``closed`` no helper
    thread holds a reference to it."""
    with shared.emit_lock:
        if shared.closed:
            return
        bridge = bridge_ref()
        if bridge is None:
            return
        try:
            bridge.item.emit(item)
        except RuntimeError:  # the bridge was deleted (application exit) [Q11]
            pass
        finally:
            del bridge


def _reader_loop(
    conn: Connection,
    sentinel: int,
    bridge_ref: weakref.ref[_Bridge],
    shared: _Shared,
    epoch: int,
) -> None:
    """Thread target of ``tinyh5-worker-reader``: forward every reply of one process until its
    pipe ends or the process has ended (``sentinel``) leaving nothing unread. The process's end
    matters on Windows: a spawned child takes its end of the pipe over from a copy the parent
    made when it pickled the arguments, so a child killed before it unpickled them leaves that
    copy open here and the pipe never reports EOF (a worker killed while starting stayed
    "starting")."""
    try:
        while True:
            ready = multiprocessing.connection.wait([conn, sentinel])
            if conn not in ready and not conn.poll():
                return  # the process ended and left nothing unread
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            except Exception:  # an unreadable message: the stream is lost, as on a crash
                log.warning("unreadable message from the background worker", exc_info=True)
                return
            if isinstance(msg, WReply):
                with shared.lock:
                    if shared.epoch == epoch:
                        shared.sent.pop(msg.rid, None)
                        # answered: no longer outstanding (a restart must not fail it, M4 3.7)
                        if msg.rid > 0:
                            shared.live.discard(msg.rid)
                _emit(shared, bridge_ref, _Reply(epoch, msg))
            elif isinstance(msg, WProgress):
                with shared.lock:
                    wanted = msg.rid in shared.live
                if wanted:  # a cancelled request gets nothing more
                    _emit(shared, bridge_ref, _Progress(epoch, msg))
            elif isinstance(msg, WLog):
                _relog(msg)
            del msg
    finally:
        _emit(shared, bridge_ref, _Eof(epoch))


def _relog(record: WLog) -> None:
    """Reader thread: log a record the worker process forwarded (``tinyh5.worker``)."""
    try:
        level = int(record.level)
        if worker_log.isEnabledFor(level):
            worker_log.log(level, "%s: %s", record.name, record.message)
    except Exception:  # a malformed record must not end the reader
        log.warning("unusable log record from the background worker", exc_info=True)


def _send_job(shared: _Shared, request: WRequest) -> None:
    """Writer thread: send ``request`` to the current process, or keep it for the next one."""
    with shared.lock:
        if shared.closed or request.rid not in shared.live:
            return
        conn = shared.conn
        if conn is None:
            shared.backlog[request.rid] = request
            return
        shared.sent[request.rid] = request
        epoch = shared.epoch
    try:
        conn.send(request)
    except (OSError, EOFError, ValueError):  # the process is gone; the reader reports it
        with shared.lock:
            if shared.epoch == epoch:
                shared.sent.pop(request.rid, None)
                shared.conn = None
            shared.backlog[request.rid] = request


def _send_control(shared: _Shared, request: WRequest) -> None:
    """Writer thread: send a control message (no reply) to the current process, if any."""
    with shared.lock:
        conn = shared.conn
    if conn is None:
        return
    with contextlib.suppress(OSError, EOFError, ValueError):
        conn.send(request)


def _reap(process: BaseProcess | None) -> None:
    """Writer thread: wait for an ended process; kill it if it still runs."""
    if process is None:
        return
    process.join(_REAP_S)
    if process.is_alive():
        process.kill()
        process.join(_REAP_S)


def _retire(shared: _Shared, epoch: int) -> None:
    """Writer thread: the process of ``epoch`` is not replaced (worker unavailable)."""
    with shared.lock:
        if shared.epoch != epoch:
            return
        process, shared.process = shared.process, None
        shared.conn = None
        shared.cancel_slot = None
        shared.running_slot = None
        shared.sent.clear()
        shared.backlog.clear()
    _reap(process)


def _respawn(shared: _Shared, bridge_ref: weakref.ref[_Bridge], epoch: int) -> None:
    """Writer thread: replace the process of ``epoch`` (none yet for epoch 0) by a new one,
    send it the readiness PING, then every request still waiting (unanswered requests of a
    process the client ended, and requests submitted meanwhile) in rid order."""
    with shared.lock:
        if shared.closed or shared.epoch != epoch:
            return
        old, shared.process = shared.process, None
        shared.conn = None
        shared.cancel_slot = None
        shared.running_slot = None
        carry = dict(shared.sent)
        carry.update(shared.backlog)
        shared.sent.clear()
        shared.backlog.clear()
    _reap(old)
    with shared.lock:
        readers = list(shared.readers)
    for reader in readers:
        if reader.is_alive():
            reader.join(_REAP_S)
    with shared.lock:
        shared.readers = [r for r in shared.readers if r.is_alive()]
    ctx = multiprocessing.get_context("spawn")
    total = max(MIN_TOTAL, shared.budget.limit(WORKER))
    try:
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        slot = ctx.Value("q", 0, lock=False)
        running = ctx.Value("q", 0, lock=False)
        process = ctx.Process(
            target=worker_main,
            args=(child_conn, slot, total, running),
            name="tinyh5-worker",
            daemon=True,
        )
        try:
            with _malloc_policy_environ():
                process.start()
        finally:
            child_conn.close()  # the child's copy only: EOF reaches the reader when it dies
    except Exception as exc:
        log.warning("starting the background worker failed", exc_info=True)
        with shared.lock:
            shared.backlog.update(carry)
        _emit(shared, bridge_ref, _SpawnFailed(epoch, f"{type(exc).__name__}: {exc}"))
        return
    with shared.lock:
        closed = shared.is_closed()
        if not closed:
            new_epoch = shared.epoch + 1
            shared.epoch = new_epoch
            shared.process = process
            shared.conn = parent_conn
            shared.cancel_slot = slot
            shared.running_slot = running
            shared.budget_total = total
            shared.backlog.update(carry)
            reader = threading.Thread(
                target=_reader_loop,
                args=(parent_conn, process.sentinel, bridge_ref, shared, new_epoch),
                name="tinyh5-worker-reader",
                daemon=True,
            )
            shared.readers.append(reader)
    if closed:  # closed while spawning: nobody else knows this process
        process.kill()
        process.join(_REAP_S)
        return
    reader.start()
    try:
        parent_conn.send(WRequest(-new_epoch, WOp.PING, priority=_PING_PRIORITY))
    except (OSError, EOFError, ValueError):
        return  # it died at once; the reader reports EOF
    with shared.lock:
        waiting = [shared.backlog.pop(rid) for rid in sorted(shared.backlog)]
    for request in waiting:
        _send_job(shared, request)


def _writer_loop(shared: _Shared, bridge_ref: weakref.ref[_Bridge]) -> None:
    """Thread target of ``tinyh5-worker-writer`` (module level: never holds the client)."""
    while True:
        item = shared.queue.get()
        command = item[0]
        try:
            if command == "send":
                _send_job(shared, item[1])
            elif command == "control":
                _send_control(shared, item[1])
            elif command == "respawn":
                _respawn(shared, bridge_ref, item[1])
            elif command == "retire":
                _retire(shared, item[1])
            elif command == "stop":
                _send_control(shared, WRequest(0, WOp.SHUTDOWN))
                return
        except Exception:
            log.exception("background worker writer: %r failed", command)
        del item


def _on_budget_change(shared: _Shared, snapshot: BudgetSnapshot) -> None:
    """Budget listener (any thread): pass a new ``worker`` limit on to the process."""
    try:
        limit = snapshot.account(WORKER).limit
    except KeyError:
        return
    with shared.lock:
        if shared.closed or shared.process is None or limit == shared.budget_total:
            return
        shared.budget_total = limit
    shared.queue.put(("control", WRequest(0, WOp.SET_BUDGET, value=max(MIN_TOTAL, limit))))


def _shutdown_shared(shared: _Shared, unlisten: Callable[[], None]) -> None:
    """Finalizer of a client dropped without ``close()``: stop everything, without waiting."""
    with shared.emit_lock, shared.lock:
        shared.closed = True
        shared.live.clear()
        process = shared.process
    try:
        unlisten()
    except Exception:
        log.warning("removing the worker's budget listener failed", exc_info=True)
    shared.queue.put(_STOP)
    if process is not None:
        try:
            process.kill()
        except Exception:
            log.warning("killing the background worker failed", exc_info=True)


# ---------------------------------------------------------------------------------- UI side
class _Bridge(QObject):
    """Lives on the UI thread; helper threads emit ``item`` on it (queued)."""

    item = Signal(object)  # _Reply | _Progress | _Eof | _SpawnFailed

    def __init__(self, client: WorkerClient) -> None:
        super().__init__()
        self._client_ref = weakref.ref(client)
        self.item.connect(self._dispatch, Qt.ConnectionType.QueuedConnection)

    def _dispatch(self, item: object) -> None:
        try:
            client = self._client_ref()
            if client is not None:
                client._on_item(item)
        except Exception:  # a Qt slot must not raise (contract 3.7)
            log.exception("background worker delivery failed")


class WorkerClient(QObject):
    """UI-thread facade of the background worker process (implements ``WorkerPort``).

    Requests submitted before :meth:`start`, or while the process (re)starts, are queued and
    sent once it runs. ``on_reply`` callbacks run on the UI thread, at most once per request,
    never after :meth:`cancel` or :meth:`close`.

    ``kill_after_s`` (default :data:`WORKER_KILL_AFTER_S`) is how long a cancelled job may run
    on before the process is killed and respawned (only while it is the job the process runs).
    """

    stateChanged = Signal(object)  # noqa: N815  WorkerState

    def __init__(
        self,
        budget: MemoryBudget,
        parent: QObject | None = None,
        *,
        kill_after_s: float = WORKER_KILL_AFTER_S,
    ) -> None:
        super().__init__(parent)
        self._budget = budget
        self._kill_after_s = max(0.0, float(kill_after_s))
        self._shared = _Shared(budget)
        self._bridge: _Bridge | None = _Bridge(self)
        self._callbacks: dict[int, Callable[[WReply], None]] = {}
        #: rid -> ``on_progress`` of a request that has one; kept beside ``_callbacks`` and
        #: dropped with its entry there (reply, cancel, failure, crash, close).
        self._progress: dict[int, Callable[[WProgress], None]] = {}
        #: rids of outstanding step jobs (``STEP_OPS``): never re-sent to a process the client
        #: starts after ending the old one itself (M4 contract 3.7).
        self._steps: set[int] = set()
        #: rids cancelled with ``keep_reply`` while in flight: they keep ``on_reply`` for their
        #: final reply and, like step jobs, are never re-sent to a new process.
        self._kept: set[int] = set()
        self._rids = itertools.count(1)
        self._state: WorkerState = "starting"
        self._crashes: collections.deque[float] = collections.deque()
        #: rid -> (epoch, deadline) of cancelled jobs the process has not answered yet; moved on
        #: while the job waits behind another one.
        self._deadlines: dict[int, tuple[int, float]] = {}
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._check_deadlines)
        self._lease = budget.reserve(WORKER, 0, force=True)
        self._unlisten = budget.add_listener(functools.partial(_on_budget_change, self._shared))
        self._writer: threading.Thread | None = None
        self._closed = False
        self._info: dict[str, object] | None = None
        self._finalizer = weakref.finalize(self, _shutdown_shared, self._shared, self._unlisten)
        self._finalizer.atexit = False

    # ------------------------------------------------------------------ WorkerPort
    def start(self) -> None:
        """Start the writer thread, which spawns the process. Non-blocking; idempotent.
        Thread: UI."""
        bridge = self._bridge
        if self._closed or self._writer is not None or bridge is None:
            return
        self._writer = threading.Thread(
            target=_writer_loop,
            args=(self._shared, weakref.ref(bridge)),
            name="tinyh5-worker-writer",
            daemon=True,
        )
        self._writer.start()
        with self._shared.lock:
            epoch = self._shared.epoch
        self._shared.queue.put(("respawn", epoch))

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
        """Queue a job; ``on_reply`` gets its one reply on the UI thread. While the worker is
        unavailable the reply (``WorkerUnavailable``) comes on the next event-loop pass.
        The keywords become the ``WRequest`` fields of the same names, as plain ``str`` and
        ``int`` values (NumPy integers included); ``spec`` (a step job's ``ScanSpec`` or
        ``RangeSpec``, M4 contract 4.2.6) is passed through as it is. ``on_progress`` is kept
        beside ``on_reply`` for the request's ``WProgress`` messages and dropped with it (the
        reply, a cancel, a failure). Returns the request id. Thread: UI."""
        op = WOp(op)
        if op not in JOB_OPS:
            raise ValueError(f"{op} is not a job operation (use cancel/close_file)")
        rid = next(self._rids)
        if self._closed:
            return rid
        size, mtime_ns, inode, dev = (int(v) for v in file_key)
        request = WRequest(
            rid=rid,
            op=op,
            file_path=str(file_path),
            file_key=(size, mtime_ns, inode, dev),
            swmr=bool(swmr),
            group=str(group),
            start=int(start),
            count=int(count),
            name=str(name),
            rows=tuple((int(r), str(n), int(k)) for r, n, k in rows),
            value=int(value),
            priority=int(priority),
            paths=tuple(str(p) for p in paths),
            names=tuple(str(n) for n in names),
            addrs=tuple(int(a) for a in addrs),
            index=tuple(int(i) for i in index),
            fields=tuple(str(f) for f in fields),
            spec=spec,
        )
        self._callbacks[rid] = on_reply
        if on_progress is not None:
            self._progress[rid] = on_progress
        if op in STEP_OPS:
            self._steps.add(rid)
        if self._state == "unavailable":
            QTimer.singleShot(0, self, functools.partial(self._fail_one, rid, WORKER_UNAVAILABLE))
            return rid
        with self._shared.lock:
            self._shared.live.add(rid)
        self._shared.queue.put(("send", request))
        return rid

    def cancel(self, rid: int, *, keep_reply: bool = False) -> None:
        """Stop the job: the child sees the shared cancel slot and a CANCEL message at its next
        check. A cancelled job that is still running ``kill_after_s`` after the cancel gets the
        process killed and respawned; one that waits behind another job is answered when the
        child next reads the pipe. By default the callbacks are dropped at once (nothing more
        is delivered, progress included). With ``keep_reply`` only ``on_progress`` is dropped
        (module docstring): a request not sent yet is answered ``Cancelled`` on a later
        event-loop pass, one in flight keeps ``on_reply`` for its final reply. Thread: UI."""
        if keep_reply:
            self._cancel_keeping_reply(rid)
            return
        self._callbacks.pop(rid, None)
        self._progress.pop(rid, None)
        self._steps.discard(rid)
        self._kept.discard(rid)
        if self._closed:
            return
        shared = self._shared
        with shared.lock:
            shared.live.discard(rid)
            shared.backlog.pop(rid, None)
            in_flight = rid in shared.sent
            epoch = shared.epoch
            slot = shared.cancel_slot
            if in_flight and slot is not None:
                slot.value = rid
        if not in_flight:
            return  # never sent: the writer skips it
        shared.queue.put(("control", WRequest(rid, WOp.CANCEL)))
        self._deadlines[rid] = (epoch, time.monotonic() + self._kill_after_s)
        self._arm_kill_timer()

    def _cancel_keeping_reply(self, rid: int) -> None:
        """``cancel(rid, keep_reply=True)``: drop ``on_progress``; answer a request that was
        never sent ``Cancelled`` on the next event-loop pass (the writer skips it); send a CANCEL
        for one in flight and keep its ``on_reply``. Nothing is done for a request without a
        callback (answered, cancelled, unknown) or one whose reply or failure is already on its
        way (the reader took it, or the worker was unavailable at submit)."""
        if rid not in self._callbacks:
            return
        self._progress.pop(rid, None)
        if self._closed:
            return
        shared = self._shared
        with shared.lock:
            live = rid in shared.live
            in_flight = rid in shared.sent
            if live and not in_flight:
                shared.live.discard(rid)  # never sent: the writer skips it
                shared.backlog.pop(rid, None)
            epoch = shared.epoch
            slot = shared.cancel_slot
            if in_flight and slot is not None:
                slot.value = rid
        if not live:
            return  # its reply (or its failure) is already on its way: delivered as it comes
        if not in_flight:
            self._steps.discard(rid)
            QTimer.singleShot(0, self, functools.partial(self._fail_one, rid, CANCELLED))
            return
        if rid in self._kept:
            return  # cancelled before: its CANCEL is on its way
        self._kept.add(rid)
        shared.queue.put(("control", WRequest(rid, WOp.CANCEL)))
        self._deadlines[rid] = (epoch, time.monotonic() + self._kill_after_s)
        self._arm_kill_timer()

    def close_file(self, file_path: str) -> None:
        """Ask the process to close its handle of ``file_path``. Thread: UI."""
        if self._closed:
            return
        self._shared.queue.put(("control", WRequest(0, WOp.CLOSE_FILE, file_path=file_path)))

    def restart(self) -> None:
        """Reset the crash counter and spawn a new process (ending the current one, whose
        unanswered one-shot requests go to the new process; its outstanding step jobs are
        answered ``WORKER_RESTARTED`` at once and never re-sent, M4 contract 3.7). From any
        state but closed. Thread: UI."""
        if self._closed:
            return
        self._crashes.clear()
        if self._writer is None:
            self.start()
            return
        shared = self._shared
        with shared.lock:
            epoch = shared.epoch
            process = shared.process
            shared.ended.add(epoch)
            restarted = self._take_steps_locked()
        self._deadlines.clear()
        if process is not None:
            self._kill(process)
        self._mirror(0)
        self._set_state("restarting")
        shared.queue.put(("respawn", epoch))
        self._fail_restarted(restarted)

    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def available(self) -> bool:
        """``state`` is not ``"unavailable"`` or ``"stopped"``."""
        return self._state not in ("unavailable", "stopped")

    @property
    def pid(self) -> int | None:
        """Process id of the current worker process (``None`` when none runs: before the
        first spawn, while unavailable, and after :meth:`close`). ``PlotService`` records it
        when it submits a scan, for the cleanup of that process's temporary cache files
        (M4 contract 3.7)."""
        if self._closed:
            return None
        with self._shared.lock:
            process = self._shared.process
        return process.pid if process is not None else None

    @property
    def worker_info(self) -> dict[str, object] | None:
        """What the current process reported in its readiness PING (pid, loaded Qt modules,
        budget total), or ``None`` before it answered."""
        return self._info

    def close(self, timeout: float = 1.0) -> None:
        """End the process (SHUTDOWN, then ``terminate()``, then ``kill()``, waiting about
        ``timeout / 2`` after each) and stop the helper threads. Nothing is delivered after
        this call. Thread: UI."""
        if self._closed:
            return
        self._closed = True
        self._finalizer.detach()
        self._kill_timer.stop()
        try:
            self._unlisten()
        except Exception:
            log.warning("removing the worker's budget listener failed", exc_info=True)
        shared = self._shared
        with shared.emit_lock, shared.lock:
            shared.closed = True
            shared.live.clear()
            shared.backlog.clear()
        self._callbacks.clear()
        self._progress.clear()
        self._steps.clear()
        self._kept.clear()
        self._deadlines.clear()
        self._lease.release()
        phase = max(0.0, float(timeout)) / 2
        writer = self._writer
        if writer is not None:
            shared.queue.put(_STOP)  # sends SHUTDOWN, then the writer ends
            writer.join(min(0.2, phase / 2))
        with shared.lock:
            process = shared.process
            readers = list(shared.readers)
        if process is not None:
            process.join(phase)
            if process.is_alive():
                process.terminate()
                process.join(phase)
            if process.is_alive():
                process.kill()
                process.join(phase)
        for reader in readers:
            if reader.is_alive():
                reader.join(min(0.25, phase))
        alive = [t for t in (writer, *readers) if t is not None and t.is_alive()]
        if alive and self._bridge is not None:
            _ORPHANED_BRIDGES.append(self._bridge)
        self._bridge = None  # parked, or no helper thread can reach it any more
        self._set_state("stopped")

    # ------------------------------------------------------------------ UI-thread internals
    def _set_state(self, state: WorkerState) -> None:
        if state == self._state:
            return
        self._state = state
        self.stateChanged.emit(state)

    def _mirror(self, nbytes: int) -> None:
        """Keep the parent's ``worker`` lease equal to the child's usage."""
        if not self._lease.released:
            self._lease.resize(max(0, int(nbytes)), force=True)

    def _take_steps_locked(self) -> list[int]:
        """Under ``shared.lock``: take the outstanding step jobs and the requests cancelled
        with ``keep_reply`` out of the requests a new process would get (``live``, ``sent``,
        ``backlog``); their rids, in order. A request whose reply the reader already took is
        not outstanding (that reply is delivered)."""
        shared = self._shared
        taken = sorted(rid for rid in self._steps | self._kept if rid in shared.live)
        for rid in taken:
            shared.live.discard(rid)
            shared.sent.pop(rid, None)
            shared.backlog.pop(rid, None)
        return taken

    def _fail_restarted(self, rids: list[int]) -> None:
        """Answer each step job of ``rids`` ``WORKER_RESTARTED`` (UI thread, after the
        respawn was queued: a callback that submits the job again sends it to the new
        process)."""
        for rid in rids:
            if self._closed:  # a callback may close the client
                return
            self._fail_one(rid, WORKER_RESTARTED)

    def _fail_one(self, rid: int, error: ErrorInfo) -> None:
        callback = self._callbacks.pop(rid, None)
        self._progress.pop(rid, None)
        self._steps.discard(rid)
        self._kept.discard(rid)
        if callback is None or self._closed:
            return
        try:
            callback(WReply(rid, False, error=error))
        except Exception:
            log.exception("background worker reply callback failed")

    @staticmethod
    def _kill(process: BaseProcess) -> None:
        try:
            process.kill()  # a signal: does not wait; the writer reaps the process
        except Exception:
            log.warning("killing the background worker failed", exc_info=True)

    def _arm_kill_timer(self) -> None:
        if not self._deadlines:
            self._kill_timer.stop()
            return
        soonest = min(t for _, t in self._deadlines.values())
        ms = max(0, int((soonest - time.monotonic()) * 1000) + 1)
        if not self._kill_timer.isActive() or self._kill_timer.remainingTime() > ms:
            self._kill_timer.start(ms)

    def _check_deadlines(self) -> None:
        """Kill timer: end the process if the job it runs is a cancelled one that outlived its
        deadline. A cancelled request past its deadline that is not the running job waits
        behind another one (in the child's queue or still in the pipe): the child answers its
        CANCEL when that job ends, so killing would only restart the job nobody cancelled. Its
        deadline moves on instead, in case it starts before its CANCEL is read."""
        if self._closed:
            return
        shared = self._shared
        now = time.monotonic()
        with shared.lock:
            epoch = shared.epoch
            in_flight = set(shared.sent)
            ended = epoch in shared.ended
            process = shared.process
            slot = shared.running_slot
        running = int(slot.value) if slot is not None else 0
        overdue = False
        for rid, (ep, deadline) in list(self._deadlines.items()):
            if ep != epoch or rid not in in_flight:
                del self._deadlines[rid]
            elif deadline <= now:
                if rid == running:
                    overdue = True
                else:
                    self._deadlines[rid] = (ep, now + max(self._kill_after_s, _RECHECK_MIN_S))
        if overdue and not ended and process is not None:
            log.info(
                "a cancelled background request did not stop within %.1f s; restarting the worker",
                self._kill_after_s,
            )
            with shared.lock:
                shared.ended.add(epoch)
                restarted = self._take_steps_locked()
            self._deadlines.clear()
            self._kill(process)
            self._mirror(0)
            self._set_state("restarting")
            shared.queue.put(("respawn", epoch))
            self._arm_kill_timer()
            self._fail_restarted(restarted)  # last: a callback may submit, restart or close
            return
        self._arm_kill_timer()

    def _on_item(self, item: object) -> None:
        if self._closed:
            return
        if isinstance(item, _Reply):
            self._on_reply(item.epoch, item.reply)
        elif isinstance(item, _Progress):
            self._on_progress(item.epoch, item.progress)
        elif isinstance(item, _Eof):
            self._on_eof(item.epoch)
        elif isinstance(item, _SpawnFailed):
            self._on_spawn_failed(item.epoch, item.message)

    def _on_reply(self, epoch: int, reply: WReply) -> None:
        shared = self._shared
        with shared.lock:
            current = epoch == shared.epoch and epoch not in shared.ended
        rid = reply.rid
        if not current:
            # A process the client ended or replaced: its unanswered requests went to the new
            # one, but this reply arrived first (the reader took its request out of the ones
            # to re-send), so it is the only answer that will come. A copy the new process
            # answers too finds no callback. Its usage and readiness belong to a dead process.
            if rid > 0 and rid in self._callbacks:
                self._deliver(rid, reply)
            return
        self._mirror(reply.worker_used)
        self._deadlines.pop(rid, None)
        if rid < 0:  # the readiness PING of this process
            if -rid == epoch:
                self._info = reply.value if isinstance(reply.value, dict) else None
                if self._state in ("starting", "restarting"):
                    self._set_state("ready")
            return
        if rid == 0:  # usage update after the child closed files on its own
            return
        self._deliver(rid, reply)

    def _on_progress(self, epoch: int, progress: WProgress) -> None:
        """A step job's partial result: dropped unless it comes from the current process (a
        process the client ended or replaced may still have sent some); mirrors the child's
        usage and calls the request's ``on_progress`` while the request still has its reply
        callback (a cancelled or answered request gets nothing more)."""
        shared = self._shared
        with shared.lock:
            current = epoch == shared.epoch and epoch not in shared.ended
        if not current:
            return
        self._mirror(progress.worker_used)
        rid = progress.rid
        callback = self._progress.get(rid)
        if callback is None or rid not in self._callbacks:
            return
        try:
            callback(progress)
        except Exception:  # a consumer bug must not stop later deliveries
            log.exception("background worker progress callback failed")

    def _deliver(self, rid: int, reply: WReply) -> None:
        """Hand ``reply`` to its callback, at most once (a re-sent copy is not sent again);
        the request's ``on_progress`` goes with it."""
        callback = self._callbacks.pop(rid, None)
        self._progress.pop(rid, None)
        self._steps.discard(rid)
        self._kept.discard(rid)
        self._deadlines.pop(rid, None)
        with self._shared.lock:
            self._shared.live.discard(rid)
        if callback is None:
            return
        try:
            callback(reply)
        except Exception:  # a consumer bug must not stop later deliveries
            log.exception("background worker reply callback failed")

    def _on_eof(self, epoch: int) -> None:
        """The reader of ``epoch`` saw EOF: a crash, unless the process was replaced or the
        client ended it."""
        shared = self._shared
        with shared.lock:
            if shared.closed or epoch != shared.epoch or epoch in shared.ended:
                return
            shared.ended.add(epoch)
            process = shared.process
        code = process.exitcode if process is not None else None
        self._on_crash(epoch, "it exited" if code is None else f"exit code {code}")

    def _on_spawn_failed(self, epoch: int, message: str) -> None:
        """Replacing the process of ``epoch`` failed (``shared.epoch`` is still ``epoch``):
        counted as a crash, so repeated failures end in ``unavailable``."""
        with self._shared.lock:
            if self._shared.closed or epoch != self._shared.epoch:
                return
            self._shared.ended.add(epoch)
        self._on_crash(epoch, f"it could not be started: {message}")

    def _on_crash(self, epoch: int, why: str) -> None:
        """Fail every outstanding request with ``WorkerCrashed``, then respawn, or become
        ``unavailable`` after too many crashes."""
        shared = self._shared
        with shared.lock:
            shared.live.clear()
            shared.backlog.clear()
        failed = list(self._callbacks.items())
        self._callbacks.clear()
        self._progress.clear()
        self._steps.clear()
        self._kept.clear()
        self._deadlines.clear()
        self._mirror(0)
        now = time.monotonic()
        self._crashes.append(now)
        while self._crashes and now - self._crashes[0] > CRASH_WINDOW_S:
            self._crashes.popleft()
        if len(self._crashes) > MAX_CRASH_RESTARTS:
            log.warning(
                "the background worker stopped unexpectedly (%s) %d times within %.0f s; it "
                "stays stopped until restarted",
                why,
                len(self._crashes),
                CRASH_WINDOW_S,
            )
            self._set_state("unavailable")
            shared.queue.put(("retire", epoch))
        else:
            log.warning("the background worker stopped unexpectedly (%s); restarting it", why)
            self._set_state("restarting")
            shared.queue.put(("respawn", epoch))
        for rid, callback in failed:
            if self._closed:  # a callback may close the client
                return
            try:
                callback(WReply(rid, False, error=WORKER_CRASHED))
            except Exception:
                log.exception("background worker reply callback failed")

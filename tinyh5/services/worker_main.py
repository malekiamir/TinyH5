"""The background worker process (contract 3.5). Qt-free: it never imports Qt (rule R6).

Some HDF5 calls hold the GIL for hundreds of milliseconds whichever thread makes them: counting
the 2,000,004 links of an old-style group (345-457 ms), skipping to a deep offset (190 ms at 1M
links), walking names to locate one (0.35 µs per link), sizing a dataset with millions of
chunks (95-112 ms at 1.6M) and reading a large variable-length attribute (321 ms for 1M
strings) [G5][C1][C2]. In a spawned child the UI process's longest pause stayed at 2.83 ms
[Q4b], so these jobs run here.

:func:`worker_main` is the child's entry point (``multiprocessing`` spawn target). It builds a
:class:`WorkerLoop` over the duplex pipe, its own :class:`MemoryBudget` (the parent's
``worker`` share, updated by ``SET_BUDGET``), the shared cancel slot and the shared running
slot, and runs it until ``SHUTDOWN`` or until the parent goes away. The loop:

* before each job, reads every message waiting on the pipe: cancels, budget changes, file
  closes and new jobs; then runs the queued job with the lowest ``(priority, rid)``, so twenty
  queued counts never delay a locate the user is waiting for;
* answers every job request with exactly one :class:`WReply` (``ok=False`` with an
  ``ErrorInfo`` of kind ``"Cancelled"`` for a cancelled one, so the client knows it ended);
* writes the rid of the job it runs into the shared running slot (0 while idle), so the client
  kills the process only for a cancelled job that is actually running, never for one that
  waits behind a long job it did not cancel;
* stops a long walk (child pages every 1,000 links, locate every 10,000, badge batches every
  row) when the shared ``cancel_rid`` names the running job, or when a CANCEL or SHUTDOWN for
  it is waiting on the pipe (the pipe is polled at the same checks, so a cancel that came
  after another one overwrote the shared slot is still seen);
* keeps one :class:`LocalH5File` per file with a 4 MiB metadata cap plus 10 MiB of reserved
  slack (B-tree nodes cost about 3.4x their nominal size) [G7b], checks its identity against
  the UI process's ``file_key`` on every request, and closes it on ``CLOSE_FILE`` or after
  :data:`WORKER_IDLE_CLOSE_S` unused;
* measures the metadata cache of the file a job used again before replying (the job may have
  loaded a large local heap), so each reply's ``worker_used`` includes what the job left
  cached; and sends ``WReply(rid=0)`` (no job has rid 0) after closing files on its own, so the
  parent's mirror of :meth:`MemoryBudget.used` follows the memory that was returned.

:func:`worker_main` forwards the child's ``tinyh5`` log records at INFO and above to the parent
as :class:`WLog` messages; the parent logs them under ``tinyh5.worker``, so they reach
``tinyh5.log`` (the child has no log file of its own: rotating one file from two processes is
unsafe, and a second file would be one more place to look).

Every exception is converted to an :class:`ErrorInfo` here, where it was raised; the reply
holds only plain values.
"""

from __future__ import annotations

import contextlib
import faulthandler
import heapq
import itertools
import logging
import os
import pickle
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from tinyh5.core.budget import MIN_TOTAL, MemoryBudget
from tinyh5.core.errors import FileChangedError, FileGoneError
from tinyh5.core.filehandle import WORKER_MDC_MAX, WORKER_MDC_SLACK, FileKey, LocalH5File
from tinyh5.core.nodeinfo import (
    child_entries,
    count_children,
    list_attrs,
    locate_child,
    read_attr,
    storage_size,
)
from tinyh5.services.badges import BadgeRows, compute_badges
from tinyh5.services.describe import PREVIEW_CHARS, format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error, strip_exception
from tinyh5.services.io_context import ATTR_TEXT_MAX, page_nbytes
from tinyh5.services.page_cost import WORKER_PAGE_SIZE
from tinyh5.services.requests import Cancelled
from tinyh5.services.worker_protocol import JOB_OPS, WLog, WOp, WReply, WRequest

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.sharedctypes import Synchronized

    from tinyh5.core.dtypes import DtypeInfo

__all__ = [
    "CANCELLED",
    "MAX_PAGE_COUNT",
    "NO_KEY",
    "QT_MODULES",
    "WORKER_IDLE_CLOSE_S",
    "WorkerLoop",
    "keys_match",
    "vlen_attr_previews",
    "worker_main",
]

log = logging.getLogger(__name__)

#: A file unused this long is closed (its metadata cache returned) [contract 3.5].
WORKER_IDLE_CLOSE_S: Final = 30.0
#: Most links one PAGE reply carries, whatever ``count`` asks: bounds the reply's memory (the
#: tree's window holds at most 100,000 rows of a group).
MAX_PAGE_COUNT: Final = 100_000
#: ``file_key`` meaning "do not check the file's identity" (tests and tools).
NO_KEY: Final = (0, 0, 0, 0)
#: Top-level modules that must never be imported in the worker (reported by PING).
QT_MODULES: Final = frozenset(
    {"PySide6", "shiboken6", "PyQt5", "PyQt6", "PySide2", "shiboken2", "qtpy", "pyqtgraph"}
)
#: Reply error of a job that was cancelled (the client has already dropped its callback).
CANCELLED: Final = plain_error("Cancelled", "The background request was cancelled.")
#: CANCELs for requests not seen yet that are remembered (requests arrive before their
#: cancel, so this only guards against a reordering that should not happen).
_EARLY_CANCELS_KEPT: Final = 1024


class _Conn(Protocol):
    """The child's end of the pipe (``multiprocessing.connection.Connection``)."""

    def poll(self, timeout: float | None = 0.0) -> bool: ...
    def recv(self) -> Any: ...
    def send(self, obj: Any) -> None: ...


class _Slot(Protocol):
    """A shared ``multiprocessing.Value('q')`` slot: the rid of the job to stop (cancel slot)
    or of the job that runs (running slot)."""

    value: int


def keys_match(opened: FileKey, wanted: tuple[int, int, int, int], *, swmr: bool) -> bool:
    """Whether the file a handle opened is the file version the UI process opened.

    ``wanted`` is ``(size, mtime_ns, inode, dev)`` as the UI's ``FileOpened.file_key``; for a
    SWMR file only ``(inode, dev)`` are compared, as ``FileKey.same_file`` does, because size
    and mtime change while a writer appends. :data:`NO_KEY` matches anything."""
    if tuple(wanted) == NO_KEY:
        return True
    size, mtime_ns, inode, dev = wanted
    if (opened.inode, opened.dev) != (inode, dev):
        return False
    return swmr or (opened.size, opened.mtime_ns) == (size, mtime_ns)


def vlen_attr_previews(
    handle: LocalH5File, path: str
) -> tuple[tuple[str, str, bool, str | None], ...]:
    """The ``ATTR_PREVIEWS`` reply: ``(name, preview, truncated, error)`` of every attribute of
    the object at ``path`` whose type holds variable-length data, the values the I/O thread's
    listing leaves unread (``list_attrs(read_vlen=False)``, contract 3.3). Read with the
    listing's limits, so a value larger than ``DEFAULT_VALUE_LIMIT`` is read once, measured and
    dropped (``truncated``); the caller's process pays that read and the values die in it."""
    out: list[tuple[str, str, bool, str | None]] = []
    for a in list_attrs(handle, path):
        if a.dtype is None or not a.dtype.has_vlen or a.shape is None:
            continue
        if a.error is not None:
            out.append((a.name, "", False, a.error))
        elif a.truncated:
            out.append((a.name, "", True, None))
        else:
            text = format_value(a.value, a.dtype, max_chars=PREVIEW_CHARS)
            out.append((a.name, text, len(text) > PREVIEW_CHARS, None))
    return tuple(out)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


@dataclass(slots=True)
class _OpenFile:
    handle: LocalH5File
    last_used: float


class WorkerLoop:
    """The worker's state and main loop. Single-threaded: everything runs on the thread that
    calls :meth:`run` (the child's main thread), or on the test's thread in-process.

    ``conn`` is the child's end of the pipe, ``cancel_rid`` the shared slot the client writes
    the rid of a cancelled job into, ``running_rid`` (optional) the shared slot this loop writes
    the rid of the running job into (0 while idle), ``budget`` the child's own budget (handles
    reserve their metadata caches in it; attribute reads borrow from it). ``clock`` drives the
    idle close.
    """

    def __init__(
        self,
        conn: _Conn,
        cancel_rid: _Slot,
        budget: MemoryBudget,
        *,
        running_rid: _Slot | None = None,
        idle_close_s: float = WORKER_IDLE_CLOSE_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.budget = budget
        self._conn = conn
        self._cancel_rid = cancel_rid
        self._running_rid = running_rid
        self._idle_close_s = float(idle_close_s)
        self._clock = clock
        #: ``(priority, rid, arrival, request)``: the arrival number keeps entries comparable
        #: even if a rid ever came twice.
        self._heap: list[tuple[int, int, int, WRequest]] = []
        self._arrivals = itertools.count()
        self._queued: dict[int, WRequest] = {}
        self._files: dict[str, _OpenFile] = {}
        self._current = 0  # rid of the running job; 0 while idle
        self._current_cancelled = False
        self._deferred_closes: list[str] = []
        self._early_cancels: OrderedDict[int, None] = OrderedDict()
        #: True after SHUTDOWN or once the parent went away (EOF or a broken pipe).
        self.stopped = False
        #: True once the parent's end of the pipe is gone.
        self.parent_gone = False

    # ------------------------------------------------------------------ introspection
    def pending(self) -> list[WRequest]:
        """Queued jobs in the order they will run (lowest ``(priority, rid)`` first)."""
        ordered = sorted(self._heap, key=lambda entry: entry[:3])
        return [req for *_, req in ordered if self._queued.get(req.rid) is req]

    def open_files(self) -> list[str]:
        """Normalized paths of the files open now."""
        return list(self._files)

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        """Serve requests until SHUTDOWN or until the parent goes away."""
        while not self.stopped:
            self.drain(0.0 if self._queued else self._idle_timeout())
            if not self.stopped:
                self.close_idle()
                self.run_next()

    def drain(self, timeout: float | None = 0.0) -> None:
        """Apply every message waiting on the pipe, first waiting up to ``timeout`` seconds
        (``None``: until one arrives) when none is waiting."""
        conn = self._conn
        try:
            if not conn.poll(timeout):
                return
            while True:
                self._apply(conn.recv())
                if self.stopped or not conn.poll(0.0):
                    return
        except (EOFError, OSError):
            self.stopped = True
            self.parent_gone = True

    def run_next(self) -> bool:
        """Run the queued job with the lowest ``(priority, rid)``; False when none is queued."""
        while self._heap:
            req = heapq.heappop(self._heap)[3]
            if self._queued.get(req.rid) is not req:
                continue  # cancelled while queued (lazy deletion)
            del self._queued[req.rid]
            self._run(req)
            return True
        return False

    def close_idle(self, now: float | None = None) -> int:
        """Close files unused for :data:`WORKER_IDLE_CLOSE_S`; returns how many."""
        when = self._clock() if now is None else now
        stale = [p for p, f in self._files.items() if when - f.last_used >= self._idle_close_s]
        for path in stale:
            self._close_file(path)
        if stale:
            self._send_usage()
        return len(stale)

    def close_all(self) -> None:
        """Close every file (end of the process)."""
        for path in list(self._files):
            self._close_file(path)

    def interrupted(self) -> bool:
        """Whether the running job must stop: its rid is in the shared cancel slot, or a
        CANCEL for it (or SHUTDOWN) is waiting on the pipe. Called by long walks."""
        current = self._current
        if current and self._cancel_rid.value == current:
            self._current_cancelled = True
        if not (self._current_cancelled or self.stopped):
            self.drain(0.0)
        return self._current_cancelled or self.stopped

    def check(self) -> None:
        """Raise :class:`Cancelled` if the running job must stop (badge batches)."""
        if self.interrupted():
            raise Cancelled("cancelled by the client")

    # ------------------------------------------------------------------ messages
    def _apply(self, msg: object) -> None:
        if not isinstance(msg, WRequest):
            log.warning("ignored a message that is not a WRequest: %s", type(msg).__name__)
            return
        op = msg.op
        if op is WOp.CANCEL:
            self._cancel(msg.rid)
        elif op is WOp.SET_BUDGET:
            self.budget.set_total(max(MIN_TOTAL, int(msg.value)))
        elif op is WOp.CLOSE_FILE:
            if self._current:  # never close a handle a running job uses
                self._deferred_closes.append(msg.file_path)
            else:
                self._close_requested(msg.file_path)
        elif op is WOp.SHUTDOWN:
            self.stopped = True
        elif op in JOB_OPS:
            if msg.rid in self._early_cancels:
                del self._early_cancels[msg.rid]
                self._send(WReply(msg.rid, False, error=CANCELLED, worker_used=self._used()))
                return
            self._queued[msg.rid] = msg
            entry = (int(msg.priority), int(msg.rid), next(self._arrivals), msg)
            heapq.heappush(self._heap, entry)
        else:  # pragma: no cover  (WOp is closed; a new member must be handled here)
            log.warning("ignored unknown worker operation %r", op)

    def _cancel(self, rid: int) -> None:
        if rid and rid == self._current:
            self._current_cancelled = True
            return
        req = self._queued.pop(rid, None)
        if req is not None:
            self._send(WReply(rid, False, error=CANCELLED, worker_used=self._used()))
            return
        self._early_cancels[rid] = None
        while len(self._early_cancels) > _EARLY_CANCELS_KEPT:
            self._early_cancels.popitem(last=False)

    def _close_requested(self, file_path: str) -> None:
        if self._close_file(_norm(file_path)):
            self._send_usage()

    # ------------------------------------------------------------------ jobs
    def _run(self, req: WRequest) -> None:
        self._current = req.rid
        self._current_cancelled = False
        running = self._running_rid
        if running is not None:
            running.value = req.rid
        t0 = time.perf_counter()
        ok = False
        value: object = None
        error: ErrorInfo | None = CANCELLED
        try:
            result = self._job(req)
        except (Cancelled, InterruptedError) as exc:
            strip_exception(exc)
        except Exception as exc:
            if self._current_cancelled or self.stopped:
                strip_exception(exc)
            else:
                error = error_info(
                    exc, file_path=req.file_path or None, object_path=req.group or None
                )
                if isinstance(exc, (FileGoneError, FileChangedError)):
                    self._drop_if_stale(req.file_path)
        else:
            if not self._current_cancelled:
                ok, value, error = True, result, None
            del result
        finally:
            self._current = 0
            self._current_cancelled = False
            if running is not None:
                running.value = 0
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        for path in self._deferred_closes:  # the reply carries the usage after closing
            self._close_file(_norm(path))
        self._deferred_closes.clear()
        self._measure(req)
        reply = WReply(req.rid, ok, value, error, worker_used=self._used(), elapsed_ms=elapsed_ms)
        del value
        self._send(reply)

    def _job(self, req: WRequest) -> object:
        op = req.op
        if op is WOp.PING:
            return self._ping_info()
        handle = self._handle_for(req)
        if op is WOp.COUNT:
            return count_children(handle, req.group)
        if op is WOp.PAGE:
            return self._page(handle, req)
        if op is WOp.LOCATE:
            return locate_child(handle, req.group, req.name, cancelled=self.interrupted)
        if op is WOp.BADGES:
            return self._badges(handle, req)
        if op is WOp.STORAGE_SIZE:
            return storage_size(handle, req.group)
        if op is WOp.READ_ATTR:
            return self._read_attr(handle, req)
        if op is WOp.ATTR_PREVIEWS:
            return self._attr_previews(handle, req)
        raise ValueError(f"{op} is not a worker job")

    def _ping_info(self) -> dict[str, object]:
        """What PING reports: the process, whether any Qt module is loaded, the budget."""
        qt = sorted(name for name in sys.modules if name.partition(".")[0] in QT_MODULES)
        return {
            "pid": os.getpid(),
            "pyside6": "PySide6" in sys.modules,
            "qt_modules": qt,
            "budget_total": self.budget.total,
            "files": len(self._files),
            "threads": threading.active_count(),
        }

    def _page(self, handle: LocalH5File, req: WRequest) -> tuple[object, ...]:
        count = req.count if req.count > 0 else WORKER_PAGE_SIZE
        entries = child_entries(
            handle, req.group, req.start, min(count, MAX_PAGE_COUNT), cancelled=self.interrupted
        )
        nbytes = page_nbytes(entries.names, entries.kinds, entries.addrs.itemsize)
        return (
            entries.names,
            entries.kinds,
            entries.addrs,
            entries.index_type,
            entries.exhausted,
            nbytes,
        )

    def _badges(self, handle: LocalH5File, req: WRequest) -> tuple[object, ...]:
        out = BadgeRows()
        compute_badges(handle, req.group, req.rows, out, check=self.check, deadline=None)
        return (
            out.rows,
            out.badges,
            out.sizes,
            bytes(out.kinds),
            out.counts,
            out.errors,
            out.size_pending,
        )

    def _read_attr(self, handle: LocalH5File, req: WRequest) -> tuple[str, bool]:
        attr = read_attr(handle, req.group, req.name, self.budget, allow_temporary_budget=req.value)
        try:
            dtype = self._attr_dtype(handle, req.group, req.name)
            text = format_value(attr.value, dtype, max_chars=ATTR_TEXT_MAX)
        finally:
            attr.release()
        return text, len(text) > ATTR_TEXT_MAX

    @staticmethod
    def _attr_previews(
        handle: LocalH5File, req: WRequest
    ) -> tuple[tuple[str, str, bool, str | None], ...]:
        return vlen_attr_previews(handle, req.group)

    @staticmethod
    def _attr_dtype(handle: LocalH5File, path: str, name: str) -> DtypeInfo | None:
        """The attribute's type description (enum labels, float32 forms), from a metadata-only
        listing (no value is read: ``value_limit=0``); ``None`` if it cannot be found."""
        try:
            infos = list_attrs(handle, path, value_limit=0, total_limit=0)
        except Exception as exc:
            log.debug("attribute types of %r unavailable", path, exc_info=True)
            strip_exception(exc)
            return None
        for info in infos:
            if info.name == name:
                return info.dtype
        return None

    # ------------------------------------------------------------------ files
    def _handle_for(self, req: WRequest) -> LocalH5File:
        """The open handle of ``req.file_path``, opened on first use, checked against the UI
        process's ``file_key``. A handle opened on an older version of the file than the one
        the UI now shows (the UI refreshed it) is reopened; a file whose current version is
        not the one the UI opened raises :class:`FileChangedError`."""
        path = _norm(req.file_path)
        entry = self._files.get(path)
        if entry is not None and not keys_match(entry.handle.key, req.file_key, swmr=req.swmr):
            if entry.handle.modified():
                self._close_file(path)
                entry = None
            else:
                raise FileChangedError(
                    req.file_path, detail="the file on disk is not the version the UI opened"
                )
        if entry is None:
            handle = LocalH5File(
                req.file_path,
                self.budget,
                metadata_cache_max=WORKER_MDC_MAX,
                metadata_slack=WORKER_MDC_SLACK,
            )
            try:
                handle.open()
            except BaseException:
                handle.close()
                raise
            entry = _OpenFile(handle, self._clock())
            self._files[path] = entry
            if not keys_match(handle.key, req.file_key, swmr=req.swmr):
                raise FileChangedError(
                    req.file_path, detail="the file on disk is not the version the UI opened"
                )
        entry.last_used = self._clock()
        return entry.handle

    def _measure(self, req: WRequest) -> None:
        """Measure the metadata-cache reservation of the file ``req`` used again. Core measures
        it when a job starts (``LocalH5File.h5``), so what the job itself loaded (the 44 MiB
        local heap of a 2M-link old-style group on its first deep page) would otherwise reach
        ``worker_used`` only with the next job on that file, or never if none follows."""
        if not req.file_path:
            return
        entry = self._files.get(_norm(req.file_path))
        if entry is None or not entry.handle.is_open:
            return
        try:
            entry.handle.metadata_cache_status()
        except Exception as exc:  # a file that went away: the next job reports it
            log.debug("measuring the metadata cache of %r failed", req.file_path, exc_info=True)
            strip_exception(exc)

    def _drop_if_stale(self, file_path: str) -> None:
        """Close the handle of ``file_path`` if its file was deleted, replaced or changed."""
        path = _norm(file_path)
        entry = self._files.get(path)
        if entry is not None and (not entry.handle.alive() or entry.handle.modified()):
            self._close_file(path)

    def _close_file(self, path: str) -> bool:
        entry = self._files.pop(path, None)
        if entry is None:
            return False
        try:
            entry.handle.close()
        except Exception:
            log.warning("closing %r in the background worker failed", path, exc_info=True)
        return True

    def _idle_timeout(self) -> float | None:
        if not self._files:
            return None
        oldest = min(f.last_used for f in self._files.values())
        return max(0.0, oldest + self._idle_close_s - self._clock())

    # ------------------------------------------------------------------ replies
    def _used(self) -> int:
        return self.budget.used()

    def _send_usage(self) -> None:
        """``WReply(rid=0)``: no job, only the new ``worker_used`` for the parent's mirror."""
        self._send(WReply(0, True, None, worker_used=self._used()))

    def _send(self, reply: WReply) -> None:
        if self.parent_gone:
            return
        try:
            try:
                self._conn.send(reply)
            except (pickle.PicklingError, TypeError, AttributeError) as exc:
                # pickling happens before anything is written: send the failure instead
                info = error_info(exc)
                self._conn.send(WReply(reply.rid, False, error=info, worker_used=reply.worker_used))
        except (EOFError, OSError, ValueError):
            self.stopped = True
            self.parent_gone = True


class _SerialConn:
    """The child's end of the pipe with ``send`` serialized, so a log record sent by
    :class:`_PipeLogHandler` never interleaves with a reply on the pipe."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()  # re-entrant: a record logged while pickling a reply

    def poll(self, timeout: float | None = 0.0) -> bool:
        return self._conn.poll(timeout)

    def recv(self) -> Any:
        return self._conn.recv()

    def send(self, obj: Any) -> None:
        with self._lock:
            self._conn.send(obj)


class _PipeLogHandler(logging.Handler):
    """Sends each record to the parent as a :class:`WLog` (the message with its traceback);
    a record that cannot be sent (the parent is gone) is dropped."""

    def __init__(self, conn: _SerialConn) -> None:
        super().__init__(logging.INFO)
        self._conn = conn
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._conn.send(WLog(record.levelno, record.name, self.format(record)))


def _forward_logs(conn: _SerialConn) -> Callable[[], None]:
    """Forward the ``tinyh5`` log records of this process at INFO and above to the parent
    (the level the parent's log file keeps); returns the function that stops it."""
    logger = logging.getLogger("tinyh5")
    handler = _PipeLogHandler(conn)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def stop() -> None:
        logger.removeHandler(handler)

    return stop


def _quiet_signals() -> None:
    """Ctrl+C in the terminal reaches the whole process group: the parent decides, so the
    child ignores SIGINT instead of dying with a traceback in the middle of a job."""
    with contextlib.suppress(ValueError, OSError):  # not the main thread / not supported
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def worker_main(
    conn: Connection,
    cancel_rid: Synchronized[int],
    budget_total: int,
    running_rid: Synchronized[int] | None = None,
) -> None:
    """Entry point of the spawned worker process ``tinyh5-worker``.

    ``conn``: the child's end of the duplex pipe; ``cancel_rid``: shared slot
    (``multiprocessing.Value("q", lock=False)``) holding the rid of the job to stop;
    ``budget_total``: the parent's ``worker`` account limit, the total of the child's own
    :class:`MemoryBudget` (at least ``MIN_TOTAL``); ``running_rid``: shared slot of the same
    kind this process writes the rid of its running job into (0 while idle)."""
    _quiet_signals()
    if sys.stderr is not None:
        with contextlib.suppress(Exception):  # no usable stderr (pythonw): no crash dumps
            faulthandler.enable(file=sys.stderr)
    serial = _SerialConn(conn)
    stop_forwarding = _forward_logs(serial)
    loop = WorkerLoop(
        serial,
        cancel_rid,
        MemoryBudget(max(MIN_TOTAL, int(budget_total))),
        running_rid=running_rid,
    )
    try:
        loop.run()
    except Exception:
        log.exception("the background worker stopped on an internal error")
        raise
    finally:
        loop.close_all()
        stop_forwarding()
        with contextlib.suppress(OSError):
            conn.close()

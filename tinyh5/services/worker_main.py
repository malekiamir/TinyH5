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
unsafe, and a second file would be one more place to look). It then runs the start hook named
by ``TINYH5_CHILD_HOOK`` (``"module:function"``; tests set ``tests.guard:install`` so the
runtime read-path guard covers the child too); a hook that cannot be imported or fails is
logged as one WARNING and the worker goes on (a console-script or session child may not have
``tests`` on its path).

The data grid's jobs (M3 contract 3.5):

* ``CONVENTIONS``: the convention attributes (``units``, ``calendar``, ...) whose type holds
  variable-length data, which the I/O thread must not read (``H5Aread`` of such data holds the
  GIL for the whole read and cannot be sized first): :func:`read_conventions`;
* ``LOCATE_ADDRS``: the paths of reference targets, one ``H5Lvisit`` walk that stops when every
  address is found (1.18 µs per link; 2.36-2.79 s for 2,000,004 links), cancelled at its
  10,000-link checks;
* ``READ_CELL``: the full text of one cell whose value holds more than 64 KiB, read by a child
  :class:`~tinyh5.core.slicer.Slicer` created on first use (``use_cache=False``: nothing is kept
  between requests; closed when the last file closes) and formatted with
  ``describe.format_value`` (:func:`cell_text`). A raised chunk cache the read needed is
  released right after it: the raise was approved for this one read.

Every exception is converted to an :class:`ErrorInfo` here, where it was raised; the reply
holds only plain values.
"""

from __future__ import annotations

import contextlib
import faulthandler
import heapq
import importlib
import itertools
import logging
import os
import pickle
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np

from tinyh5.core.budget import MIN_TOTAL, MemoryBudget
from tinyh5.core.errors import (
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import WORKER_MDC_MAX, WORKER_MDC_SLACK, FileKey, LocalH5File
from tinyh5.core.nodeinfo import (
    child_entries,
    count_children,
    list_attrs,
    locate_child,
    read_attr,
    storage_size,
)
from tinyh5.core.refs import locate_addresses
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.services.badges import BadgeRows, compute_badges
from tinyh5.services.describe import PREVIEW_CHARS, decode_bytes, display_text, format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error, strip_exception
from tinyh5.services.io_context import ATTR_TEXT_MAX, page_nbytes
from tinyh5.services.page_cost import WORKER_PAGE_SIZE
from tinyh5.services.requests import Cancelled
from tinyh5.services.runtime import MALLOC_LARGE_CACHE_ENV
from tinyh5.services.worker_protocol import JOB_OPS, WLog, WOp, WReply, WRequest

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.sharedctypes import Synchronized

    from tinyh5.core.dtypes import DtypeInfo
    from tinyh5.core.filehandle import FileHandle

__all__ = [
    "CANCELLED",
    "CHILD_HOOK_ENV",
    "CONVENTION_TEXT_MAX",
    "CONVENTION_TOO_LONG",
    "LOCATE_ADDRS_MAX",
    "MAX_PAGE_COUNT",
    "NO_KEY",
    "QT_MODULES",
    "WORKER_IDLE_CLOSE_S",
    "WorkerLoop",
    "cell_text",
    "convention_text",
    "keys_match",
    "leaf_path",
    "read_conventions",
    "run_child_hook",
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
#: ``"module:function"`` the child imports and calls when it starts (M3 contract 4.2.11).
CHILD_HOOK_ENV: Final = "TINYH5_CHILD_HOOK"
#: Longest convention text a CONVENTIONS reply carries; a longer one is reported as too long
#: (``grid_jobs.CONVENTION_VALUE_LIMIT``, M3 contract 3.5).
CONVENTION_TEXT_MAX: Final = 4_096
#: The ``error`` of a CONVENTIONS value longer than :data:`CONVENTION_TEXT_MAX`.
CONVENTION_TOO_LONG: Final = f"Attribute is longer than {CONVENTION_TEXT_MAX:,} characters"
#: Most addresses one LOCATE_ADDRS request may carry (M3 contract 3.5): bounds its reply.
LOCATE_ADDRS_MAX: Final = 4_096
#: A UTF-8 character takes at most this many bytes, so a string of more bytes than this many
#: times the limit is too long whatever it holds (escapes only lengthen text).
_UTF8_MAX_BYTES: Final = 4


def run_child_hook(spec: str | None) -> bool:
    """Import and call the ``"module:function"`` named by ``spec`` (the child's
    :data:`CHILD_HOOK_ENV`); True if it ran. A missing or malformed name, an import that fails
    and a hook that raises are logged as one WARNING and the worker goes on: the hook only adds
    a check (the tests' read-path guard), and a console-script or session child may not have
    ``tests`` on its path."""
    if not spec:
        return False
    module_name, sep, function_name = spec.strip().partition(":")
    try:
        if not sep or not module_name or not function_name:
            raise ValueError("expected 'module:function'")
        hook = getattr(importlib.import_module(module_name), function_name)
        hook()
    except (Exception, SystemExit) as exc:  # a module that exits on import: the worker stays
        log.warning(
            "the background worker goes on without its start hook %r (%s: %s)",
            spec,
            type(exc).__name__,
            exc,
        )
        strip_exception(exc)
        return False
    return True


# ------------------------------------------------------------------------------ M3 jobs
def convention_text(value: object, *, max_chars: int = CONVENTION_TEXT_MAX) -> str | None:
    """A convention attribute's value as a CONVENTIONS reply's text, or ``None`` when that text
    is longer than ``max_chars`` characters: strings decoded as UTF-8 with escapes for
    undecodable bytes and control characters (trailing NULs dropped), a one-element array or
    sequence as its element, anything else as ``describe.format_value`` writes it. Only about
    ``max_chars`` characters are ever decoded or formatted, so a 60 MiB string costs a prefix."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return convention_text(value.reshape(-1)[0], max_chars=max_chars)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return convention_text(value[0], max_chars=max_chars)
    if isinstance(value, (bytes, np.bytes_)):
        raw = bytes(value).rstrip(b"\x00")
        if len(raw) > _UTF8_MAX_BYTES * max_chars:
            return None
        text = decode_bytes(raw)
    elif isinstance(value, (str, np.str_)):
        stripped = str(value).rstrip("\x00")
        if len(stripped) > max_chars:
            return None
        text = display_text(stripped)
    else:
        text = format_value(value, None, max_chars=max_chars + 1)
    return text if len(text) <= max_chars else None


def read_conventions(
    handle: FileHandle,
    budget: MemoryBudget,
    paths: Iterable[str],
    names: Iterable[str],
    *,
    check: Callable[[], None] | None = None,
) -> tuple[tuple[str, str, str | None, str | None], ...]:
    """The CONVENTIONS reply: ``(path, name, text, error)`` for each of ``names`` on each of
    ``paths`` (``"/"`` for the root), in that order, each read with core ``read_attr`` under
    ``budget``. ``text`` is :func:`convention_text`; it is ``None`` with ``error`` ``None`` when
    the attribute is absent or empty, with :data:`CONVENTION_TOO_LONG` when its text is longer
    than :data:`CONVENTION_TEXT_MAX` characters, and with the error's message when it (or its
    object) cannot be read. A file that is gone or changed raises: the whole request fails.
    ``check`` runs before each attribute (it raises to stop the job)."""
    wanted = tuple(names)
    out: list[tuple[str, str, str | None, str | None]] = []
    reachable: dict[str, str | None] = {}  # path -> None, or why its object cannot be read
    for path in paths:
        if path not in reachable:
            if check is not None:
                check()
            try:
                list_attrs(handle, path, max_attrs=0, value_limit=0, total_limit=0)
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error as exc:
                reachable[path] = error_info(exc).user_message
            else:
                reachable[path] = None
        problem = reachable[path]
        for name in wanted:
            if problem is not None:
                out.append((path, name, None, problem))
                continue
            if check is not None:
                check()
            out.append(_convention(handle, budget, path, name))
    return tuple(out)


def _convention(
    handle: FileHandle, budget: MemoryBudget, path: str, name: str
) -> tuple[str, str, str | None, str | None]:
    """One value of :func:`read_conventions` (the object at ``path`` is known to exist)."""
    try:
        with read_attr(handle, path, name, budget) as attr:
            value = attr.value
            text = None if value is None else convention_text(value)
            too_long = value is not None and text is None
            del value
    except (FileChangedError, FileGoneError):
        raise
    except ObjectNotFoundError as exc:  # the object exists: the attribute is absent
        strip_exception(exc)
        return (path, name, None, None)
    except TinyH5Error as exc:
        return (path, name, None, error_info(exc).user_message)
    if too_long:
        return (path, name, None, CONVENTION_TOO_LONG)
    return (path, name, text, None)


def _is_record(dtype: DtypeInfo) -> bool:
    """A compound shown as columns (a complex number stored as a compound is one value)."""
    return dtype.hdf5_class == "compound" and not dtype.is_complex


def _leaves(dtype: DtypeInfo, prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """The member path of every leaf of a compound, in ``flat_fields`` order."""
    for member in dtype.fields:
        here = (*prefix, member.name)
        if _is_record(member.type) and member.type.fields:
            yield from _leaves(member.type, here)
        else:
            yield here


def _member_type(dtype: DtypeInfo, names: tuple[str, ...]) -> DtypeInfo:
    """The type of the member ``names`` reaches (``dtype`` itself for ``()``)."""
    out = dtype
    for name in names:
        for member in out.fields:
            if member.name == name:
                out = member.type
                break
        else:
            raise ObjectNotFoundError(name, detail=f"no compound member {name!r}")
    return out


def leaf_path(dtype: DtypeInfo, member: str | None, dotted: str) -> tuple[str, ...]:
    """The member path of the grid column ``dotted`` (a ``ColumnSpec.name``, the dotted leaf)
    under the top-level ``member``: ``()`` for a plain dataset (``member`` empty), ``(member,)``
    for a top-level leaf, e.g. ``("pos", "err", "sx")`` for ``"pos.err.sx"``. Names holding
    dots are matched against the type, not split. A ``dotted`` naming the member itself gives
    the whole member. Raises :class:`ObjectNotFoundError` when the type has no such member."""
    if not member:
        return ()
    if not any(m.name == member for m in dtype.fields):
        raise ObjectNotFoundError(member, detail=f"no compound member {member!r}")
    wanted = dotted or member
    for path in _leaves(dtype):
        if path[0] == member and ".".join(path) == wanted:
            return path
    if wanted == member:
        return (member,)
    raise ObjectNotFoundError(wanted, detail=f"no compound member {wanted!r}")


def cell_text(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    index: tuple[int, ...],
    *,
    member: str | None = None,
    leaf: str = "",
    use_cache: bool = False,
    allow_temporary_budget: int = 0,
    max_chars: int = ATTR_TEXT_MAX,
) -> str:
    """The text of one cell's full value (READ_CELL): the element at ``index`` (one int per
    dimension; ``()`` for a scalar) of the dataset at ``path``, read by ``slicer`` (only the
    top-level ``member`` of a compound), its leaf ``leaf`` (the dotted ``ColumnSpec.name``)
    taken out, written by ``describe.format_value`` with the leaf's type: at most
    ``max_chars`` characters plus "…" when clipped. The read's lease is released before this
    returns. Raises like ``Slicer.read`` (``ObjectNotFoundError`` for a path that is not a
    dataset or a member the type does not have)."""
    info = slicer.info(handle, path)
    dtype = info.dtype_info
    if dtype is None or not info.is_dataset:
        raise ObjectNotFoundError(path, detail="not a dataset")
    names = leaf_path(dtype, member, leaf)
    leaf_type = _member_type(dtype, names)
    request = ReadRequest(
        path,
        selection=tuple(int(i) for i in index) if index else None,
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
        text = format_value(value, leaf_type, max_chars=max_chars)
        del value
    return text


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
    reserve their metadata caches in it; attribute and cell reads borrow from it). ``clock``
    drives the idle close. ``child_hook`` is the start hook that ran in this process (PING
    reports it).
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
        child_hook: str | None = None,
    ) -> None:
        self.budget = budget
        self.child_hook = child_hook
        self._conn = conn
        self._cancel_rid = cancel_rid
        self._running_rid = running_rid
        self._idle_close_s = float(idle_close_s)
        self._clock = clock
        #: READ_CELL's Slicer: created on first use, closed when the last file closes.
        self._slicer: Slicer | None = None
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

    @property
    def has_slicer(self) -> bool:
        """Whether READ_CELL's Slicer exists now (created on first use)."""
        return self._slicer is not None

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
        """Close every file and READ_CELL's Slicer (end of the process)."""
        for path in list(self._files):
            self._close_file(path)
        self._close_slicer()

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
        if op is WOp.CONVENTIONS:
            return read_conventions(handle, self.budget, req.paths, req.names, check=self.check)
        if op is WOp.LOCATE_ADDRS:
            return self._locate_addrs(handle, req)
        if op is WOp.READ_CELL:
            return self._read_cell(handle, req)
        raise ValueError(f"{op} is not a worker job")

    def _ping_info(self) -> dict[str, object]:
        """What PING reports: the process, whether any Qt module is loaded, the budget, the
        allocator policy it started with (``env_malloc``: its ``MallocLargeCache``, M3 contract
        3.7) and the start hook that ran (``child_hook``)."""
        qt = sorted(name for name in sys.modules if name.partition(".")[0] in QT_MODULES)
        return {
            "pid": os.getpid(),
            "pyside6": "PySide6" in sys.modules,
            "qt_modules": qt,
            "budget_total": self.budget.total,
            "files": len(self._files),
            "threads": threading.active_count(),
            "env_malloc": os.environ.get(MALLOC_LARGE_CACHE_ENV),
            "child_hook": self.child_hook,
        }

    def _locate_addrs(self, handle: LocalH5File, req: WRequest) -> tuple[tuple[int, str], ...]:
        """``(address, path)`` of each requested address a hard link leads to, in request
        order (each once); one walk, stopped at its 10,000-link checks when cancelled."""
        if len(req.addrs) > LOCATE_ADDRS_MAX:
            raise ValueError(
                f"LOCATE_ADDRS carries {len(req.addrs):,} addresses; at most "
                f"{LOCATE_ADDRS_MAX:,} per request"
            )
        wanted = tuple(dict.fromkeys(int(a) for a in req.addrs))
        found = locate_addresses(handle, wanted, cancelled=self.interrupted)
        return tuple((addr, found[addr]) for addr in wanted if addr in found)

    def _read_cell(self, handle: LocalH5File, req: WRequest) -> tuple[str, bool]:
        """``(text, clipped)`` of one cell's full value (``group`` the dataset, ``index`` the
        cell, ``fields`` its top-level member or empty, ``name`` its dotted leaf, ``value`` the
        approved temporary raise). A raised one-chunk cache is released after the read."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        member = req.fields[0] if req.fields else None
        try:
            text = cell_text(
                self._slicer,
                handle,
                req.group,
                req.index,
                member=member,
                leaf=req.name,
                use_cache=False,
                allow_temporary_budget=req.value,
            )
        finally:
            if req.value > 0:  # the raise was approved for this read only
                handle.release_raised_cache(req.group)
        return text, len(text) > ATTR_TEXT_MAX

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
        if self._slicer is not None:
            self._slicer.invalidate(entry.handle)  # its snapshots of this file go first
        try:
            entry.handle.close()
        except Exception:
            log.warning("closing %r in the background worker failed", path, exc_info=True)
        if not self._files:
            self._close_slicer()
        return True

    def _close_slicer(self) -> None:
        """Close READ_CELL's Slicer (its metadata snapshots go back to the budget)."""
        slicer, self._slicer = self._slicer, None
        if slicer is not None:
            try:
                slicer.close()
            except Exception:
                log.warning("closing the background worker's reader failed", exc_info=True)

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
    kind this process writes the rid of its running job into (0 while idle). The start hook of
    :data:`CHILD_HOOK_ENV` runs once the log records reach the parent."""
    _quiet_signals()
    if sys.stderr is not None:
        with contextlib.suppress(Exception):  # no usable stderr (pythonw): no crash dumps
            faulthandler.enable(file=sys.stderr)
    serial = _SerialConn(conn)
    stop_forwarding = _forward_logs(serial)
    hook = os.environ.get(CHILD_HOOK_ENV) or None
    loop = WorkerLoop(
        serial,
        cancel_rid,
        MemoryBudget(max(MIN_TOTAL, int(budget_total))),
        running_rid=running_rid,
        child_hook=hook if run_child_hook(hook) else None,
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

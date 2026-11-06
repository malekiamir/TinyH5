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
"""

from __future__ import annotations

import importlib
import logging
import os
import posixpath
import sys
import time
from collections.abc import Callable, Iterable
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
from tinyh5.services.describe import decode_bytes, display_text, format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.ports import WorkerState
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import JOB_OPS, WOp, WReply, WRequest

__all__ = [
    "ATTR_TEXT_MAX",
    "CONVENTION_TEXT_MAX",
    "CONVENTION_TOO_LONG",
    "LOCATE_ADDRS_MAX",
    "WORKER_CRASHED",
    "WORKER_UNAVAILABLE",
    "FakeWorker",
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
        badges.append(info.badge)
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


@dataclass
class _Trigger:
    """A crash or hold armed for the next ``times`` matching requests."""

    op: WOp | None
    times: int
    match: Callable[[WRequest], bool] | None


@dataclass
class _Pending:
    request: WRequest
    on_reply: Callable[[WReply], None]
    cancelled: bool = False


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
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        #: The worker's own budget (the child runs ``MemoryBudget(total=share)``).
        self.budget = budget if budget is not None else MemoryBudget(256 * MiB)
        self.mode = mode
        self._state: WorkerState = state
        self._rids = 1
        self._pending: dict[int, _Pending] = {}
        self._handles: dict[str, _Handle] = {}
        self._failures: list[_Failure] = []
        #: Every request submitted, in order (control operations included, as WRequests).
        self.requests: list[WRequest] = []
        self.cancelled: list[int] = []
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
        priority: Priority = Priority.VISIBLE,
        on_reply: Callable[[WReply], None],
    ) -> int:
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
        )
        self.requests.append(request)
        pending = _Pending(request, on_reply)
        self._pending[rid] = pending
        if self.mode == "immediate":
            self._run(pending)
        elif self.mode == "deferred":
            QTimer.singleShot(0, self, lambda: self._run_if_pending(rid))
        return rid

    def cancel(self, rid: int) -> None:
        """Logical cancel: the callback is dropped at once (a held reply too)."""
        self.cancelled.append(rid)
        self.requests.append(WRequest(rid=rid, op=WOp.CANCEL))
        pending = self._pending.pop(rid, None)
        if pending is not None:
            pending.cancelled = True
        for held, _ in self._held:
            if held.request.rid == rid:
                held.cancelled = True

    def close_file(self, file_path: str) -> None:
        self.closed_files.append(file_path)
        self.requests.append(WRequest(rid=0, op=WOp.CLOSE_FILE, file_path=file_path))
        entry = self._handles.pop(os.path.normcase(os.path.abspath(file_path)), None)
        if entry is not None:
            if self._slicer is not None:
                self._slicer.invalidate(entry.handle)
            entry.handle.close()

    def restart(self) -> None:
        self.restarts += 1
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

    # ------------------------------------------------------------------ test controls
    def fail(
        self,
        op: WOp | None = None,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[WRequest], bool] | None = None,
    ) -> None:
        """The next ``times`` requests of ``op`` (any op when ``None``) for which ``match``
        returns True fail with ``error`` (default: a CorruptFileError record)."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeWorker).",
                hint="Other objects in the file may still be readable.",
            )
        self._failures.append(_Failure(op, error, times, match))

    def crash(self, *, respawn: bool = False) -> None:
        """Every outstanding request (held replies included) fails with WorkerCrashed. With
        ``respawn`` the state goes ``"restarting"`` before the failures and ``"ready"`` after
        them, as ``WorkerClient`` reports a crash and the new process's readiness."""
        self.crashes += 1
        respawn = respawn and self.available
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
    ) -> None:
        """The next ``times`` requests of ``op`` (any when ``None``) that ``match`` crash the
        worker when they run: that request and every other outstanding one fail with
        WorkerCrashed, and the worker respawns (``"restarting"``, then ``"ready"``)."""
        self._crash_triggers.append(_Trigger(op, times, match))

    def kill(self, *, respawn: bool = True) -> None:
        """What ``WorkerClient`` does when a cancelled job runs on past
        ``WORKER_KILL_AFTER_S``: the process is killed (``"restarting"``) and a new one spawned
        (``"ready"``, unless ``respawn`` is False: then call :meth:`respawn`). Cancelled
        requests never answer; the others stay outstanding and are answered by the new
        process (the client sends them again); a kill is not a crash."""
        if not self.available:
            return
        self.kills += 1
        self.state = "restarting"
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
        """Outstanding requests in the order the child would run them."""
        return [
            p.request
            for p in sorted(
                self._pending.values(), key=lambda p: (p.request.priority, p.request.rid)
            )
        ]

    def run_pending(self, max_jobs: int | None = None) -> int:
        """Run outstanding requests, lowest ``(priority, rid)`` first; returns how many."""
        ran = 0
        while self._pending and (max_jobs is None or ran < max_jobs):
            request = self.pending()[0]
            self._run(self._pending[request.rid])
            ran += 1
        return ran

    def close(self) -> None:
        """Close every handle (end of test)."""
        self._pending.clear()
        self._held.clear()
        if self._slicer is not None:
            self._slicer.close()
            self._slicer = None
        for entry in self._handles.values():
            entry.handle.close()
        self._handles.clear()

    # ------------------------------------------------------------------ internals
    def _run_if_pending(self, rid: int) -> None:
        pending = self._pending.get(rid)
        if pending is None:
            return
        try:
            self._run(pending)
        except Exception:  # a Qt callback must not raise (contract 3.7)
            log.exception("FakeWorker reply callback failed")

    def _reply(self, pending: _Pending, reply: WReply) -> None:
        self.replies.append(reply)
        pending.on_reply(reply)

    def _fail_outstanding(self, error: ErrorInfo) -> None:
        """Fail every pending request and every held reply with ``error``."""
        held, self._held = self._held, []
        outstanding = [self._pending.pop(rid) for rid in list(self._pending)]
        outstanding += [p for p, _ in held if not p.cancelled]
        for pending in sorted(outstanding, key=lambda p: p.request.rid):
            self._reply(pending, WReply(pending.request.rid, False, error=error))

    @staticmethod
    def _triggered(triggers: list[_Trigger], request: WRequest) -> bool:
        for trigger in triggers:
            if trigger.times <= 0:
                continue
            if trigger.op is not None and trigger.op != request.op:
                continue
            if trigger.match is not None and not trigger.match(request):
                continue
            trigger.times -= 1
            return True
        return False

    def _injected(self, request: WRequest) -> ErrorInfo | None:
        for failure in self._failures:
            if failure.times <= 0:
                continue
            if failure.op is not None and failure.op != request.op:
                continue
            if failure.match is not None and not failure.match(request):
                continue
            failure.times -= 1
            return failure.error
        return None

    def _run(self, pending: _Pending) -> None:
        request = pending.request
        self._pending.pop(request.rid, None)
        if pending.cancelled:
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

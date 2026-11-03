"""``FakeWorker``: a :class:`~tinyh5.services.ports.WorkerPort` that runs every job in this
process with core calls, without a child process or threads.

Usage::

    worker = FakeWorker()  # mode="queued": replies on run_pending()
    rid = worker.submit(WOp.COUNT, file_path=p, file_key=key, group="/wide", on_reply=cb)
    worker.run_pending()  # lowest (priority, rid) first, as the child
    worker.state = "unavailable"  # degraded mode: stateChanged, requests fail
    worker.fail(WOp.PAGE, times=1)  # failure injection

Modes: ``"queued"`` (replies when the test calls :meth:`FakeWorker.run_pending`),
``"immediate"`` (the reply is delivered inside ``submit``, before it returns the rid) and
``"deferred"`` (each reply is delivered from a 0 ms ``QTimer`` on the event loop, which the
test drives with ``qtbot.waitUntil``/``waitSignal``).

Replies carry the values of contract 4.5 (``worker_protocol``): PAGE ``(names, kinds, addrs,
index_type, exhausted, nbytes)``, BADGES the ``BadgeRows`` fields, COUNT/STORAGE_SIZE ``int``,
LOCATE ``int | None``, READ_ATTR ``(text, clipped)``, ATTR_PREVIEWS the tuple of
``worker_main.vlen_attr_previews``, PING ``None``. ``file_key``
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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileChangedError, TinyH5Error
from tinyh5.core.filehandle import WORKER_MDC_MAX, FileKey, LocalH5File
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    NodeKind,
    child_entries,
    count_children,
    inspect_node,
    locate_child,
    read_attr,
    storage_size,
)
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.ports import WorkerState
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import JOB_OPS, WOp, WReply, WRequest

__all__ = [
    "ATTR_TEXT_MAX",
    "WORKER_CRASHED",
    "WORKER_UNAVAILABLE",
    "FakeWorker",
    "entries_nbytes",
    "fake_badge_rows",
]

#: Under ``tinyh5`` on purpose: the autouse fixture of tests/conftest.py fails a test when a
#: ``tinyh5.*`` logger records an ERROR, so a consumer slot that raises while the fake
#: delivers a result fails the test instead of being swallowed.
log = logging.getLogger("tinyh5.fakes.worker")

#: Characters of a full attribute value (contract 4.4, ``ATTR_TEXT_MAX``).
ATTR_TEXT_MAX = 1_000_000
#: Default page size of a worker page (contract 3.5).
WORKER_PAGE_SIZE = 10_000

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


@dataclass
class _Failure:
    op: WOp | None
    error: ErrorInfo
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
        """Logical cancel: the callback is dropped at once."""
        self.cancelled.append(rid)
        self.requests.append(WRequest(rid=rid, op=WOp.CANCEL))
        pending = self._pending.pop(rid, None)
        if pending is not None:
            pending.cancelled = True

    def close_file(self, file_path: str) -> None:
        self.closed_files.append(file_path)
        self.requests.append(WRequest(rid=0, op=WOp.CLOSE_FILE, file_path=file_path))
        entry = self._handles.pop(os.path.normcase(os.path.abspath(file_path)), None)
        if entry is not None:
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
            for rid in list(self._pending):
                pending = self._pending.pop(rid)
                self._reply(pending, WReply(rid, False, error=WORKER_UNAVAILABLE))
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

    def crash(self) -> None:
        """Every outstanding request fails with WorkerCrashed (the real client respawns)."""
        for rid in list(self._pending):
            pending = self._pending.pop(rid)
            self._reply(pending, WReply(rid, False, error=WORKER_CRASHED))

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
        raise ValueError(f"unsupported operation {op}")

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

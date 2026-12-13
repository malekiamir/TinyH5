"""``BrowseService``: what the UI asks about open files, and where each request runs.

UI thread only (every method, signal and callback). The service routes each request to the
interactive I/O thread (``IoService`` + ``io_context`` jobs) or to the background worker
(``WorkerPort``), keeps the bookkeeping that makes late results harmless, and emits one result
signal per answer (contract 4.4):

* **File ids** are allocated here (monotonic from 1). Opening a path that is opening or open
  returns its id and emits nothing new; a path whose open failed is opened again under the same
  id. A file that turns out to be one already open under another path (same inode and device)
  is closed again, its opening row removed (``fileClosed``) and the open file reported
  (``fileOpened`` of the existing id).
* **Live ids**: results whose file is no longer opening or open are dropped (values with
  ``release()`` are released); a late ``FileOpened`` of a closed or cancelled open is closed on
  the I/O thread. Closing or refreshing a file bumps its tree and badge views and the inspector
  and summary views when they show it, so older results of those views are dropped too.
* **Routing**: pages through ``PageRouter`` (first page and shallow offsets on the I/O thread,
  deep offsets in the worker); counts by contract 7.2 (short first page: known; creation order
  tracked and indexed: I/O thread; else worker); badges on the I/O thread unless the file's
  local heap does not fit the metadata cache (``PageData.slow_badges``: worker); storage sizes
  above the chunk limit, locates, and variable-length or large attribute values in the worker.
  The I/O thread's attribute listing does not read variable-length values (contract 3.3): when
  it has such rows, one worker ``ATTR_PREVIEWS`` request fills their previews in and
  ``attrPreviewsReady`` delivers the merged list with the listing's token (nothing more is
  emitted when the worker is unavailable or the request fails; the rows keep "Show more").
* **Degraded mode**: while the worker is unavailable, requests it would serve fail with the
  ``WorkerUnavailable`` record (badges of huge-heap files run on the I/O thread, one row per
  job).
* **Liveness**: :meth:`BrowseService.check_files` (on application activation and every 5 s
  while active) stats every open file on the stat-probe thread; only a difference from the key
  the file was opened with submits a confirming I/O job; a stat that does not answer reports
  the file ``unreachable`` once, and ``ok`` when it answers again. Errors of kind
  ``FileChangedError``/``FileGoneError`` from any request report the file's state too; requests
  on a file known to be gone fail at once.

Results that need no I/O (a count known from a short first page, a request the worker cannot
take, a file known to be gone) are delivered on the next event-loop pass, never inside the
call, so a caller never receives a result before the call returned its token.
"""

from __future__ import annotations

import array
import contextlib
import dataclasses
import functools
import itertools
import logging
import ntpath
import os
import time
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from shiboken6 import isValid

from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.util import measure_graph_bytes
from tinyh5.services import io_context as jobs
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.io_service import IoService
from tinyh5.services.page_cost import ATTR_IO_MAX_BYTES, PAGE_SIZE, WORKER_PAGE_SIZE, PageRouter
from tinyh5.services.ports import WorkerPort, WorkerState
from tinyh5.services.requests import Outcome, Priority, RequestHandle, ViewKey
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import (
    AttrList,
    AttrValue,
    BadgeBatch,
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    FileState,
    FileStateEvent,
    GroupCount,
    GroupHint,
    IndexKind,
    Located,
    PageData,
    PageFailed,
    RequestFailed,
    StorageSize,
)
from tinyh5.services.worker_protocol import WOp, WReply

__all__ = [
    "KNOWN_COUNTS_MAX",
    "LIVENESS_INTERVAL_MS",
    "LIVENESS_TIMEOUT_S",
    "WORKER_UNAVAILABLE_HINT",
    "WORKER_UNAVAILABLE_MESSAGE",
    "BrowseService",
    "disambiguate",
    "worker_unavailable",
]

log = logging.getLogger(__name__)

#: How often open files are stat'ed while the application is active (contract 7.6).
LIVENESS_INTERVAL_MS: Final = 5_000
#: Per-request stat timeout of the liveness check: a file whose stat does not answer in time
#: is reported ``unreachable``.
LIVENESS_TIMEOUT_S: Final = 2.0
#: Group link counts and index types remembered per service (oldest forgotten first).
KNOWN_COUNTS_MAX: Final = 4_096
WORKER_UNAVAILABLE_MESSAGE: Final = (
    "Background work stopped: very large groups cannot be counted, searched or listed past "
    "their first links."
)
WORKER_UNAVAILABLE_HINT: Final = "Restart it, or reopen the file."
#: Longest path (or display name) a job label carries: the I/O trace ring keeps the labels of
#: 4,096 jobs, uncharged and after their file closed, and the 1,024-level chain of the wide
#: fixture is 5,044 characters long (1,743 full-path labels held 5.7 MB).
_LABEL_PATH_CHARS: Final = 120

#: Views of contract 3.3.
_FILES_VIEW: Final[ViewKey] = ("files", 0)
_NONE_VIEW: Final[ViewKey] = ("", 0)
#: Views whose current request may belong to a file being closed or refreshed.
_OBJECT_VIEWS: Final = (("inspector", 0), ("summary", 0), ("attr-value", 0))

type _RecState = Literal["opening", "open", "failed"]
type _ShownState = FileState
type _CountSource = Literal["page", "io", "worker"]


def worker_unavailable() -> ErrorInfo:
    """The ``WorkerUnavailable`` record of contract 3.5."""
    return plain_error(
        "WorkerUnavailable", WORKER_UNAVAILABLE_MESSAGE, hint=WORKER_UNAVAILABLE_HINT
    )


def _basename(path: str) -> str:
    return ntpath.basename(path) if "\\" in path else os.path.basename(path)


def _dirname(path: str) -> str:
    return ntpath.dirname(path) if "\\" in path else os.path.dirname(path)


def _label_path(path: str) -> str:
    """``path`` for a job label: its last :data:`_LABEL_PATH_CHARS` characters at most (the
    end tells the objects apart), after "..." when cut."""
    if len(path) <= _LABEL_PATH_CHARS:
        return path
    return "..." + path[-(_LABEL_PATH_CHARS - 3) :]


def _name_key(path: str) -> str:
    """Files whose display names are worked out together: those sharing this key."""
    return os.path.normcase(_basename(path))


def disambiguate(paths: Sequence[str]) -> list[str]:
    """Display names for files sharing one basename (product decision, contract 4.4):
    ``"{basename} — {parent folder}"``, adding parent components (at most 3, then the full
    folder) until the names differ. A single path keeps its basename."""
    if len(paths) <= 1:
        return [_basename(p) for p in paths]
    folders = [_dirname(p) for p in paths]
    parts = [[c for c in f.replace("\\", "/").split("/") if c] for f in folders]
    for depth in (1, 2, 3):
        suffixes = ["/".join(p[-depth:]) for p in parts]
        if len({os.path.normcase(s) for s in suffixes}) == len(suffixes):
            return [f"{_basename(p)} — {s}" for p, s in zip(paths, suffixes, strict=True)]
    return [f"{_basename(p)} — {f}" for p, f in zip(paths, folders, strict=True)]


def _remember[K, V](table: dict[K, V], key: K, value: V, limit: int) -> None:
    table.pop(key, None)
    table[key] = value
    while len(table) > limit:
        del table[next(iter(table))]


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _FileRec:
    file_id: int
    path: str  #: absolute path as opened
    norm: str  #: normcase(abspath): identity of the request
    state: _RecState = "opening"
    opened: FileOpened | None = None  #: with the disambiguated display name
    display_name: str = ""
    open_handle: RequestHandle | None = None
    refresh_handle: RequestHandle | None = None
    huge_heap: bool = False  #: a page reported slow_badges (contract 7.1)
    shown: _ShownState = "ok"  #: the state last emitted by fileStateChanged
    io_state: FileState = "ok"  #: the state core last confirmed (or a job error reported)
    io_error: ErrorInfo | None = None
    probe_seen: KeyResult | None = None  #: last stat result that led to a confirm job
    worker_reqs: set[int] = field(default_factory=set)  #: ids of outstanding _WorkerReqs


@dataclass(eq=False)
class _WorkerReq:
    """One outstanding worker request (the reply may come before ``submit`` returns)."""

    op: str
    file_id: int
    gen_view: ViewKey  #: whose generation makes the reply stale
    gen: int
    token: int = 0
    rid: int = 0
    done: bool = False
    task_id: int | None = None
    key: tuple[object, ...] | None = None  #: per-node / per-group slot it occupies
    # op-specific values
    node_id: int = -1
    node_gen: int = -1  #: the tree node's generation (pages, badges, storage of rows)
    start: int = 0
    group: str = ""  #: group (page, badges, count, locate) or object path (storage, attr)
    name: str = ""
    row: int = -1
    view: ViewKey | None = None
    allowance: int = 0
    rows: tuple[tuple[int, str, int], ...] = ()  #: badges: the rows asked for
    attrs: AttrList | None = None  #: attr-previews: the listing whose rows get the previews
    #: the file's key when the request was made: a reply for an older version of the file
    #: (made while a refresh was under way) is dropped
    file_key: tuple[int, int, int, int] = (0, 0, 0, 0)
    req_id: int = field(default_factory=itertools.count(1).__next__)


@dataclass(eq=False)
class _IoSlot:
    """An outstanding I/O request occupying a per-node / per-group slot."""

    handles: list[RequestHandle]


# ---------------------------------------------------------------------------------- stat bridge
class _StatKicker(QObject):
    """Created on the UI thread and never freed; the stat-probe thread emits on it [C3]."""

    result = Signal(object)  # (weakref to the service, snapshot, results)


_KICKER: list[_StatKicker] = []


def _stat_kicker() -> _StatKicker:
    if _KICKER and isValid(_KICKER[-1]):
        return _KICKER[-1]
    kicker = _StatKicker()
    kicker.result.connect(_on_stat_kick, Qt.ConnectionType.QueuedConnection)
    _KICKER.append(kicker)
    return kicker


def _stat_done(
    kicker: _StatKicker,
    service_ref: weakref.ref[BrowseService],
    snapshot: tuple[tuple[int, str, tuple[int, int, int, int], bool], ...],
    results: dict[str, KeyResult],
) -> None:
    """Stat-probe thread: hand the results to the UI thread (never touches the service)."""
    with contextlib.suppress(RuntimeError):  # the kicker is gone: the application is exiting
        kicker.result.emit((service_ref, snapshot, dict(results)))


def _on_stat_kick(payload: object) -> None:
    """UI thread (queued)."""
    try:
        service_ref, snapshot, results = _fields(payload, 3)
        service = service_ref()
        if service is not None:
            service._on_stat_results(snapshot, results)
    except Exception:
        log.exception("liveness check delivery failed")


# ---------------------------------------------------------------------------------- service
class BrowseService(QObject):
    """UI-facing facade over the I/O thread and the worker (implements ``BrowsePort``).
    Thread: UI for every method, signal and callback."""

    fileOpening = Signal(object)  # noqa: N815  FileOpening
    fileOpened = Signal(object)  # noqa: N815  FileOpened
    fileOpenFailed = Signal(object)  # noqa: N815  FileOpenFailed
    fileClosed = Signal(object)  # noqa: N815  FileClosed
    fileRefreshed = Signal(object)  # noqa: N815  FileOpened (same file_id, new key)
    fileStateChanged = Signal(object)  # noqa: N815  FileStateEvent
    pageReady = Signal(object)  # noqa: N815  PageData
    pageFailed = Signal(object)  # noqa: N815  PageFailed
    badgesReady = Signal(object)  # noqa: N815  BadgeBatch
    countReady = Signal(object)  # noqa: N815  GroupCount
    inspected = Signal(object)  # Inspected
    attrsReady = Signal(object)  # noqa: N815  AttrList
    #: AttrList: the listing of an earlier ``attrsReady`` (same token, view, file and path) with
    #: the previews of its variable-length rows, computed by the worker (``ATTR_PREVIEWS``).
    attrPreviewsReady = Signal(object)  # noqa: N815  AttrList
    attrValueReady = Signal(object)  # noqa: N815  AttrValue
    located = Signal(object)  # Located
    requestFailed = Signal(object)  # noqa: N815  RequestFailed
    storageSizeReady = Signal(object)  # noqa: N815  StorageSize
    workerStateChanged = Signal(object)  # noqa: N815  WorkerState
    displayNameChanged = Signal(object)  # noqa: N815  (file_id, display_name)

    def __init__(  # noqa: PLR0917  (the signature is contract 4.4's)
        self,
        io: IoService,
        worker: WorkerPort,
        tasks: TaskRegistry,
        budget: MemoryBudget,
        stat: StatProbe,
        router: PageRouter | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._io = io
        self._worker = worker
        self._tasks = tasks
        self._budget = budget
        self._stat = stat
        self._router = router if router is not None else PageRouter()
        self._closed = False
        self._shutdown_result = True
        self._next_file_id = 1
        self._next_token = 1
        self._files: dict[int, _FileRec] = {}
        #: normcase(abspath) -> record, and basename key -> records in id order: so opening or
        #: closing one file looks at the files sharing its name only, never at all of them
        self._by_norm: dict[str, _FileRec] = {}
        self._by_name: dict[str, list[_FileRec]] = {}
        #: req_id -> outstanding worker request
        self._wreqs: dict[int, _WorkerReq] = {}
        #: slot key -> worker request occupying it (one page per node, one count per group,
        #: one badge batch per node, one locate)
        self._wslots: dict[tuple[object, ...], _WorkerReq] = {}
        #: slot key -> I/O requests occupying it
        self._ioslots: dict[tuple[object, ...], _IoSlot] = {}
        #: (file_id, normalized group) -> (links, source) counted or known from a page
        self._known_counts: dict[tuple[int, str], tuple[int, _CountSource]] = {}
        #: count slot -> callers waiting on it (a tree row and the summary can share one count;
        #: ``cancel_count`` from one of them must not stop it for the other)
        self._count_holders: dict[tuple[object, ...], int] = {}
        #: (file_id, normalized group) -> index type seen on a page
        self._index_types: dict[tuple[int, str], IndexKind] = {}
        #: view -> file id of the newest request made under it
        self._view_files: dict[ViewKey, int] = {}
        self._probe_pending = False
        self._probe_expires = 0.0
        self._confirm_pending: set[int] = set()
        self._worker_signal: Any = None
        state_signal = getattr(worker, "stateChanged", None)
        if state_signal is not None:
            state_signal.connect(self._on_worker_state)
            self._worker_signal = state_signal
        self._liveness = QTimer(self)
        self._liveness.setInterval(LIVENESS_INTERVAL_MS)
        self._liveness.timeout.connect(self._on_liveness_timer)
        app = QGuiApplication.instance()
        self._app: QGuiApplication | None = app if isinstance(app, QGuiApplication) else None
        if self._app is not None:
            self._app.applicationStateChanged.connect(self._on_app_state)
            if self._app.applicationState() == Qt.ApplicationState.ApplicationActive:
                self._liveness.start()

    # ================================================================== files
    def open_file(self, path: str) -> int:
        """Open ``path`` (emits ``fileOpening`` before returning its id). A path that is
        opening or open returns its id and emits nothing; one whose open failed is opened again
        under the same id."""
        abspath = os.path.abspath(path)
        norm = os.path.normcase(abspath)
        known = self._by_norm.get(norm)
        if known is not None:
            if known.state == "failed" and not self._closed:
                self._start_open(known)
            return known.file_id
        file_id = self._next_file_id
        self._next_file_id += 1
        rec = _FileRec(file_id, abspath, norm, display_name=_basename(abspath))
        self._add_rec(rec)
        if self._closed:
            rec.state = "failed"
            return file_id
        self._start_open(rec)
        return file_id

    def cancel_open(self, file_id: int) -> None:
        """Give up opening ``file_id``: the row goes (``fileClosed``), a late result is closed
        on the I/O thread."""
        rec = self._files.get(file_id)
        if rec is not None and rec.state == "opening":
            self._drop_files([rec])

    def close_file(self, file_id: int) -> None:
        """Close ``file_id`` (an opening file is cancelled): ``fileClosed`` at once, everything
        still outstanding for it is dropped or cancelled, the handles close in the background."""
        rec = self._files.get(file_id)
        if rec is not None:
            self._drop_files([rec])

    def close_files(self, file_ids: Iterable[int]) -> None:
        """Close several files at once ("Close All"): as :meth:`close_file` for each (one
        ``fileClosed`` per file, in the given order), with the bookkeeping of the files that
        stay (display names, remembered counts) updated once for all of them."""
        recs = [self._files[i] for i in dict.fromkeys(file_ids) if i in self._files]
        if recs:
            self._drop_files(recs)

    def refresh_file(self, file_id: int) -> None:
        """Read the file again (``fileRefreshed`` or ``fileOpenFailed``); a file whose open
        failed is opened again."""
        rec = self._files.get(file_id)
        if rec is None or self._closed:
            return
        if rec.state == "failed":
            self._start_open(rec)
            return
        if rec.state != "open":
            return
        self._forget_work([rec])
        self._worker.close_file(rec.path)
        rec.refresh_handle = self._io.submit(
            Priority.VISIBLE,
            _FILES_VIEW,
            functools.partial(jobs.job_refresh, file_id=file_id),
            functools.partial(self._on_refreshed, file_id),
            key=("refresh", file_id),
            label=f"refresh {_label_path(rec.display_name)}",
        )

    def file_path(self, file_id: int) -> str | None:
        rec = self._files.get(file_id)
        return rec.path if rec is not None else None

    def file_info(self, file_id: int) -> FileOpened | None:
        rec = self._files.get(file_id)
        return rec.opened if rec is not None and rec.state == "open" else None

    def open_file_ids(self) -> list[int]:
        """Ids of the files that are open now (not opening or failed)."""
        return [r.file_id for r in self._files.values() if r.state == "open"]

    # ================================================================== tree
    def request_page(
        self,
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        start: int,
        *,
        priority: Priority = Priority.VISIBLE,
    ) -> int:
        """List links of ``group`` from ``start`` for tree node ``node_id`` (``pageReady`` /
        ``pageFailed``). A newer request for the same node cancels the older one."""
        token = self._new_token()
        rec = self._open_rec(file_id)
        if rec is None:
            return token
        if start < 0:
            raise ValueError(f"a page cannot start at a negative offset, got {start}")
        slot = ("page", file_id, node_id)
        self._cancel_slot(slot)
        if rec.io_state == "gone":
            err = rec.io_error
            self._soon(lambda: self._emit_page_failed(file_id, node_id, gen, start, err))
            return token
        index_type = self._index_types.get((file_id, normalize_path(group)))
        place = self._router.place(file_id, group, start, index_type)
        if place == "io":
            handle = self._io.submit(
                priority,
                ("tree", file_id),
                functools.partial(
                    jobs.job_page,
                    file_id=file_id,
                    node_id=node_id,
                    gen=gen,
                    group=group,
                    start=start,
                    count=PAGE_SIZE,
                ),
                functools.partial(
                    self._on_io_page,
                    slot=slot,
                    file_id=file_id,
                    node_id=node_id,
                    gen=gen,
                    group=group,
                    start=start,
                ),
                key=slot,
                label=f"page {_label_path(group)} from {start:,}",
            )
            self._ioslots[slot] = _IoSlot([handle])
            return token
        if not self._worker.available:
            self._soon(
                lambda: self._emit_page_failed(file_id, node_id, gen, start, worker_unavailable())
            )
            return token
        req = _WorkerReq(
            "page",
            file_id,
            ("tree", file_id),
            self._io.generation(("tree", file_id)),
            token=token,
            key=slot,
            node_id=node_id,
            node_gen=gen,
            start=start,
            group=group,
        )
        self._submit_worker(
            req,
            rec,
            WOp.PAGE,
            group=group,
            start=start,
            count=WORKER_PAGE_SIZE,
            priority=priority,
            task=f"Listing links {start + 1:,}-{start + WORKER_PAGE_SIZE:,} of {group}",
        )
        return token

    def cancel_page(self, file_id: int, node_id: int) -> None:
        """Cancel the outstanding page of a tree node (unload, collapse, rebase)."""
        self._cancel_slot(("page", file_id, node_id))

    def request_badges(
        self,
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        rows: Sequence[tuple[int, str, int]],
    ) -> None:
        """Badges, sizes and refined kinds of painted rows ``(row, name, Kind)`` of ``group``
        (``badgesReady``, possibly in several partial batches). A newer request for the same
        node cancels the older one."""
        rec = self._open_rec(file_id)
        if rec is None or rec.io_state == "gone":
            return
        wanted = tuple((int(r), str(n), int(k)) for r, n, k in rows)
        if not wanted:
            return
        slot = ("badges", file_id, node_id)
        self._cancel_slot(slot)
        view = ("badges", file_id)
        if rec.huge_heap and self._worker.available:
            req = _WorkerReq(
                "badges",
                file_id,
                view,
                self._io.generation(view),
                key=slot,
                node_id=node_id,
                node_gen=gen,
                group=group,
            )
            req.rows = wanted
            self._submit_worker(
                req, rec, WOp.BADGES, group=group, rows=wanted, priority=Priority.PREFETCH
            )
            return
        # One job per row for huge-heap files while the worker is unavailable (degraded mode:
        # each row costs 28-30 ms there [Q4]); else one sliced job for the batch.
        batches = [(row,) for row in wanted] if rec.huge_heap else [wanted]
        handles = [
            self._io.submit(
                Priority.PREFETCH,
                view,
                functools.partial(
                    jobs.job_badges,
                    file_id=file_id,
                    node_id=node_id,
                    gen=gen,
                    group=group,
                    rows=batch,
                ),
                functools.partial(self._on_io_badges, slot=slot, file_id=file_id),
                key=(*slot, batch[0][0]) if rec.huge_heap else slot,
                label=f"badges {_label_path(group)} ({len(batch)} rows)",
            )
            for batch in batches
        ]
        self._ioslots[slot] = _IoSlot(handles)

    def request_count(self, file_id: int, group: str, hint: GroupHint | None) -> None:
        """Count the links of ``group`` (``countReady``; ``requestFailed(op="count")``), by the
        rules of contract 7.2. One count per group is outstanding at a time."""
        rec = self._open_rec(file_id)
        if rec is None:
            return
        norm = normalize_path(group)
        slot = ("count", file_id, norm)
        if slot in self._wslots or slot in self._ioslots:
            self._count_holders[slot] = self._count_holders.get(slot, 1) + 1
            return
        self._count_holders.pop(slot, None)
        known = self._known_counts.get((file_id, norm))
        if known is not None:
            ev = GroupCount(file_id, group, known[0], known[1])
            self._soon(lambda: self._emit_live(file_id, self.countReady, ev))
            return
        if rec.io_state == "gone":
            err = rec.io_error
            self._soon(
                lambda: self._emit_request_failed(
                    "count", file_id, group, err, view=("tree", file_id)
                )
            )
            return
        index_type = hint.index_type if hint is not None else self._index_types.get((file_id, norm))
        if index_type == "creation_order":
            handle = self._io.submit(
                Priority.METADATA,
                ("tree", file_id),
                functools.partial(jobs.job_count, file_id=file_id, group=group),
                functools.partial(self._on_io_count, slot=slot, file_id=file_id, group=group),
                key=slot,
                label=f"count {_label_path(group)}",
            )
            self._ioslots[slot] = _IoSlot([handle])
            self._count_holders[slot] = 1
            return
        if not self._worker.available:
            self._soon(
                lambda: self._emit_request_failed(
                    "count", file_id, group, worker_unavailable(), view=("tree", file_id)
                )
            )
            return
        req = _WorkerReq(
            "count",
            file_id,
            ("tree", file_id),
            self._io.generation(("tree", file_id)),
            key=slot,
            group=group,
        )
        self._submit_worker(
            req,
            rec,
            WOp.COUNT,
            group=group,
            priority=Priority.METADATA,
            task=f"Counting links in {group}",
        )
        if slot in self._wslots:
            self._count_holders[slot] = 1

    def cancel_count(self, file_id: int, group: str) -> None:
        """Cancel the outstanding count of ``group`` (its row left the painted range). A count
        requested more than once (tree row and summary) runs on until every requester has
        cancelled it."""
        slot = ("count", file_id, normalize_path(group))
        holders = self._count_holders.pop(slot, 1) - 1
        if holders > 0 and (slot in self._wslots or slot in self._ioslots):
            self._count_holders[slot] = holders
            return
        self._cancel_slot(slot)

    def request_storage_size(
        self,
        file_id: int,
        path: str,
        *,
        view: ViewKey | None = None,
        node_id: int = -1,
        row: int = -1,
        gen: int = -1,
    ) -> int:
        """Storage size of a dataset whose chunk index is too large to walk on the I/O thread
        (worker ``STORAGE_SIZE``; ``storageSizeReady`` / ``requestFailed(op="storage")``).
        With ``view`` (inspector, summary) it is VISIBLE, for tree rows PREFETCH."""
        token = self._new_token()
        rec = self._open_rec(file_id)
        if rec is None:
            return token
        gen_view = view if view is not None else ("badges", file_id)
        if view is not None:
            self._view_files[view] = file_id
        failure = self._unavailable_or_gone(rec)
        if failure is not None:
            self._soon(
                lambda: self._emit_request_failed(
                    "storage", file_id, path, failure, token=token, view=view or _NONE_VIEW
                )
            )
            return token
        req = _WorkerReq(
            "storage",
            file_id,
            gen_view,
            self._io.generation(gen_view),
            token=token,
            group=path,
            node_id=node_id,
            node_gen=gen,
            row=row,
            view=view,
        )
        self._submit_worker(
            req,
            rec,
            WOp.STORAGE_SIZE,
            group=path,
            priority=Priority.VISIBLE if view is not None else Priority.PREFETCH,
        )
        return token

    # ================================================================== objects
    def inspect(self, view: ViewKey, file_id: int, path: str) -> int:
        """Describe ``path`` for ``view`` (``inspected`` / ``requestFailed(op="inspect")``).
        The caller bumps ``view`` first so older results of the view are dropped."""
        return self._object_job(
            "inspect",
            view,
            file_id,
            path,
            make_job=lambda token: functools.partial(
                jobs.job_inspect, token_id=token, view=view, file_id=file_id, path=path
            ),
            signal=self.inspected,
            key=("inspect", view),
        )

    def list_attrs(self, view: ViewKey, file_id: int, path: str) -> int:
        """Attributes of ``path`` as display rows (``attrsReady`` /
        ``requestFailed(op="attrs")``). Rows of variable-length values come without a preview;
        when there are any, the previews follow from the worker (``attrPreviewsReady``, same
        token). A newer listing for ``view`` cancels the older one's previews."""
        self._cancel_slot(("attr-previews", view))
        return self._object_job(
            "attrs",
            view,
            file_id,
            path,
            make_job=lambda token: functools.partial(
                jobs.job_attrs, token_id=token, view=view, file_id=file_id, path=path
            ),
            signal=self.attrsReady,
            key=("attrs", view),
        )

    def read_attr(
        self,
        view: ViewKey,
        file_id: int,
        path: str,
        name: str,
        *,
        vlen: bool = False,
        storage_bytes: int = 0,
        allow_temporary_budget: int = 0,
    ) -> int:
        """The whole value of attribute ``name`` as text ("Show more"; ``attrValueReady`` /
        ``requestFailed(op="attr-value")``). Fixed-size values up to ``ATTR_IO_MAX_BYTES`` are
        read on the I/O thread, variable-length or larger ones in the worker [C2]; the text's
        reservation travels in the ``AttrValue`` (the popup releases it)."""
        allow_temporary_budget = max(0, int(allow_temporary_budget))
        if not vlen and storage_bytes <= ATTR_IO_MAX_BYTES:
            return self._object_job(
                "attr-value",
                view,
                file_id,
                path,
                make_job=lambda token: functools.partial(
                    jobs.job_attr_value,
                    token_id=token,
                    view=view,
                    file_id=file_id,
                    path=path,
                    name=name,
                    allow_temporary_budget=allow_temporary_budget,
                ),
                signal=self.attrValueReady,
                key=("attr-value", view),
            )
        token = self._new_token()
        rec = self._open_rec(file_id)
        if rec is None:
            return token
        self._view_files[view] = file_id
        slot = ("attr-value", view)
        self._cancel_slot(slot)
        failure = self._unavailable_or_gone(rec)
        if failure is not None:
            self._soon(
                lambda: self._emit_request_failed(
                    "attr-value", file_id, path, failure, token=token, view=view
                )
            )
            return token
        req = _WorkerReq(
            "attr-value",
            file_id,
            view,
            self._io.generation(view),
            token=token,
            key=slot,
            group=path,
            name=name,
            view=view,
            allowance=allow_temporary_budget,
        )
        self._submit_worker(
            req,
            rec,
            WOp.READ_ATTR,
            group=path,
            name=name,
            value=req.allowance,
            priority=Priority.VISIBLE,
        )
        return token

    def locate_child(self, file_id: int, group: str, name: str) -> int:
        """Position of link ``name`` in ``group`` (worker ``LOCATE``; ``located`` /
        ``requestFailed(op="locate")``). A newer locate cancels an unfinished one."""
        token = self._new_token()
        rec = self._open_rec(file_id)
        if rec is None:
            return token
        slot: tuple[object, ...] = ("locate",)
        self._cancel_slot(slot)
        failure = self._unavailable_or_gone(rec)
        if failure is not None:
            self._soon(
                lambda: self._emit_request_failed(
                    "locate", file_id, group, failure, token=token, view=("nav", 0)
                )
            )
            return token
        req = _WorkerReq(
            "locate",
            file_id,
            ("tree", file_id),
            self._io.generation(("tree", file_id)),
            token=token,
            key=slot,
            group=group,
            name=name,
        )
        self._submit_worker(
            req,
            rec,
            WOp.LOCATE,
            group=group,
            name=name,
            priority=Priority.VISIBLE,
            task=f"Finding {name} in {group}",
        )
        return token

    # ================================================================== liveness, worker, misc
    def check_files(self) -> None:
        """Stat every open file off the UI and I/O threads and compare with the key it was
        opened with (contract 4.4); differences are confirmed by one I/O job."""
        if self._closed:
            return
        if self._probe_pending and time.monotonic() < self._probe_expires:
            return  # one stat request at a time (a hung mount must not pile them up)
        snapshot = tuple(
            (rec.file_id, rec.path, rec.opened.file_key, rec.opened.is_swmr)
            for rec in self._files.values()
            if rec.state == "open" and rec.opened is not None and rec.io_state != "gone"
        )
        if not snapshot:
            return
        self._probe_pending = True
        # The probe answers every request by its deadline; should an answer get lost anyway,
        # a later check starts afresh instead of waiting forever.
        self._probe_expires = time.monotonic() + 2 * LIVENESS_TIMEOUT_S + 5.0
        done = functools.partial(_stat_done, _stat_kicker(), weakref.ref(self), snapshot)
        try:
            self._stat.keys(
                [path for _, path, _, _ in snapshot], done, timeout_s=LIVENESS_TIMEOUT_S
            )
        except Exception:
            self._probe_pending = False
            log.exception("starting the liveness check failed")

    def restart_worker(self) -> None:
        """Restart the background worker after it became unavailable."""
        self._worker.restart()

    def worker_available(self) -> bool:
        return bool(self._worker.available)

    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale (its results are dropped)."""
        return self._io.bump(view)

    def shutdown(self, timeout: float = 1.0) -> bool:
        """Stop: the liveness timer stops, every outstanding worker request is cancelled and its
        task finished, nothing is emitted any more, then the I/O service closes (its thread
        closes every handle). Returns whether the I/O thread ended within ``timeout``. The
        worker and the stat probe belong to the caller (``AppServices``)."""
        if self._closed:
            return self._shutdown_result
        self._closed = True
        self._liveness.stop()
        if self._app is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._app.applicationStateChanged.disconnect(self._on_app_state)
        if self._worker_signal is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._worker_signal.disconnect(self._on_worker_state)
            self._worker_signal = None
        for req in list(self._wreqs.values()):
            self._cancel_worker_req(req)
        self._wslots.clear()
        self._ioslots.clear()
        self._shutdown_result = self._io.close(timeout)
        return self._shutdown_result

    # ================================================================== internals: files
    def _start_open(self, rec: _FileRec) -> None:
        rec.state = "opening"
        rec.opened = None
        self.fileOpening.emit(FileOpening(rec.file_id, rec.path))
        rec.open_handle = self._io.submit(
            Priority.VISIBLE,
            _FILES_VIEW,
            functools.partial(jobs.job_open, file_id=rec.file_id, path=rec.path),
            functools.partial(self._on_opened, rec.file_id),
            key=("open", rec.norm),
            label=f"open {_label_path(_basename(rec.path))}",
        )

    def _on_opened(self, file_id: int, out: Outcome) -> None:
        rec = self._files.get(file_id)
        current = (
            rec is not None
            and rec.state == "opening"
            and rec.open_handle is not None
            and rec.open_handle.rid == out.rid
        )
        if not current or rec is None:
            if out.ok:
                self._submit_close(file_id)
            return
        rec.open_handle = None
        if not out.ok or not isinstance(out.value, FileOpened):
            rec.state = "failed"
            error = out.error if out.error is not None else _internal("open returned nothing")
            _log_internal("open", file_id, rec.path, error)
            self.fileOpenFailed.emit(FileOpenFailed(file_id, rec.path, error))
            return
        opened = out.value
        duplicate = self._duplicate_of(rec, opened)
        if duplicate is not None and duplicate.opened is not None:
            self._remove_rec(rec)
            self._submit_close(file_id)
            self.fileClosed.emit(FileClosed(file_id))
            self._update_display_names([_name_key(rec.path)])
            self.fileOpened.emit(duplicate.opened)
            return
        rec.state = "open"
        rec.io_state = rec.shown = "ok"
        rec.io_error = None
        rec.probe_seen = None
        rec.opened = opened
        self._note_page(opened.root_page, "/")
        self._update_display_names([_name_key(rec.path)], exclude=file_id)
        if rec.opened is not None:
            self.fileOpened.emit(rec.opened)

    def _on_refreshed(self, file_id: int, out: Outcome) -> None:
        rec = self._files.get(file_id)
        if rec is None or rec.refresh_handle is None or rec.refresh_handle.rid != out.rid:
            return
        rec.refresh_handle = None
        if not out.ok or not isinstance(out.value, FileOpened):
            rec.state = "failed"
            rec.opened = None
            error = out.error if out.error is not None else _internal("refresh returned nothing")
            _log_internal("refresh", file_id, rec.path, error)
            self.fileOpenFailed.emit(FileOpenFailed(file_id, rec.path, error))
            return
        rec.opened = dataclasses.replace(out.value, display_name=rec.display_name)
        rec.io_state = "ok"
        rec.io_error = None
        rec.probe_seen = None
        self._note_page(rec.opened.root_page, "/")
        self.fileRefreshed.emit(rec.opened)
        self._set_shown(rec, "ok", None)

    def _duplicate_of(self, rec: _FileRec, opened: FileOpened) -> _FileRec | None:
        """An open file that is the same file on disk (inode and device) as ``opened``."""
        _, _, inode, dev = opened.file_key
        if inode == 0:  # file systems without inode numbers: identity unknown
            return None
        for other in self._files.values():
            if other is rec or other.state != "open" or other.opened is None:
                continue
            if other.opened.file_key[2:] == (inode, dev):
                return other
        return None

    def _add_rec(self, rec: _FileRec) -> None:
        self._files[rec.file_id] = rec
        self._by_norm[rec.norm] = rec
        self._by_name.setdefault(_name_key(rec.path), []).append(rec)

    def _remove_rec(self, rec: _FileRec) -> None:
        del self._files[rec.file_id]
        if self._by_norm.get(rec.norm) is rec:
            del self._by_norm[rec.norm]
        key = _name_key(rec.path)
        members = [m for m in self._by_name.get(key, ()) if m is not rec]
        if members:
            self._by_name[key] = members
        else:
            self._by_name.pop(key, None)

    def _drop_files(self, recs: Sequence[_FileRec]) -> None:
        """Forget ``recs`` (close or cancel): ``fileClosed`` at once for each."""
        for rec in recs:
            self._remove_rec(rec)
            if rec.open_handle is not None:
                self._io.cancel(rec.open_handle)
            if rec.refresh_handle is not None:
                self._io.cancel(rec.refresh_handle)
        self._forget_work(recs)
        for rec in recs:
            if rec.state != "failed":
                self._submit_close(rec.file_id)
                if not self._closed:
                    self._worker.close_file(rec.path)
        if self._closed:
            return
        for rec in recs:
            self.fileClosed.emit(FileClosed(rec.file_id))
        self._update_display_names(dict.fromkeys(_name_key(rec.path) for rec in recs))

    def _forget_work(self, recs: Sequence[_FileRec]) -> None:
        """Drop everything outstanding for the files (close and refresh). The tables shared by
        all files are walked once for all of ``recs``."""
        ids: set[int] = set()
        for rec in recs:
            file_id = rec.file_id
            ids.add(file_id)
            self._io.bump(("tree", file_id))
            self._io.bump(("badges", file_id))
            for view in _OBJECT_VIEWS:
                if self._view_files.get(view) == file_id:
                    self._io.bump(view)
            for rid in list(rec.worker_reqs):
                req = self._wreqs.get(rid)
                if req is not None:
                    self._cancel_worker_req(req)
            rec.worker_reqs.clear()
            self._router.forget(file_id)
        for slot in [s for s in self._ioslots if len(s) > 1 and s[1] in ids]:
            for handle in self._ioslots.pop(slot).handles:
                self._io.cancel(handle)
        for key in [k for k in self._known_counts if k[0] in ids]:
            del self._known_counts[key]
        for slot in [s for s in self._count_holders if s[1] in ids]:
            del self._count_holders[slot]
        for key in [k for k in self._index_types if k[0] in ids]:
            del self._index_types[key]

    def _submit_close(self, file_id: int) -> None:
        if self._closed:
            return
        self._io.submit(
            Priority.VISIBLE,
            _FILES_VIEW,
            functools.partial(jobs.job_close, file_id=file_id),
            _ignore_outcome,
            label="close file",
        )

    def _update_display_names(self, keys: Iterable[str], *, exclude: int | None = None) -> None:
        """Disambiguate the files of each basename key in ``keys`` (the only names an open or a
        close can change); ``displayNameChanged`` for open files (other than ``exclude``) whose
        name changed."""
        for key in keys:
            members = list(self._by_name.get(key, ()))  # a signal handler may open a file
            if not members:
                continue
            names = disambiguate([m.path for m in members])
            for rec, name in zip(members, names, strict=True):
                changed = rec.display_name != name
                rec.display_name = name
                if rec.opened is not None and rec.opened.display_name != name:
                    rec.opened = dataclasses.replace(rec.opened, display_name=name)
                if changed and rec.state == "open" and rec.file_id != exclude and not self._closed:
                    self.displayNameChanged.emit((rec.file_id, name))

    def _open_rec(self, file_id: int) -> _FileRec | None:
        """The record of an open file (requests on other ids are ignored)."""
        if self._closed:
            return None
        rec = self._files.get(file_id)
        return rec if rec is not None and rec.state == "open" else None

    def _live(self, file_id: int) -> bool:
        rec = self._files.get(file_id)
        return rec is not None and rec.state == "open" and not self._closed

    def _note_page(self, data: PageData, group: str) -> None:
        norm = normalize_path(group)
        key = (data.file_id, norm)
        _remember(self._index_types, key, data.index_type, KNOWN_COUNTS_MAX)
        if data.exhausted and (data.names or data.start == 0):
            count = data.start + len(data.names)
            _remember(self._known_counts, key, (count, "page"), KNOWN_COUNTS_MAX)
        if data.slow_badges:
            rec = self._files.get(data.file_id)
            if rec is not None:
                rec.huge_heap = True

    # ================================================================== internals: states
    def _note_error(self, file_id: int, error: ErrorInfo | None) -> None:
        """A request failed: ``FileChangedError``/``FileGoneError`` report the file's state."""
        if error is None:
            return
        rec = self._files.get(file_id)
        if rec is None or rec.state != "open":
            return
        if error.kind == "FileGoneError":
            rec.io_state, rec.io_error = "gone", error
            self._set_shown(rec, "gone", error)
        elif error.kind == "FileChangedError" and rec.io_state != "gone":
            rec.io_state, rec.io_error = "changed", error
            self._set_shown(rec, "changed", error)

    def _set_shown(self, rec: _FileRec, state: FileState, error: ErrorInfo | None) -> None:
        if rec.shown == state or self._closed:
            return
        rec.shown = state
        self.fileStateChanged.emit(FileStateEvent(rec.file_id, state, error))

    def _on_stat_results(
        self,
        snapshot: tuple[tuple[int, str, tuple[int, int, int, int], bool], ...],
        results: dict[str, KeyResult],
    ) -> None:
        self._probe_pending = False
        if self._closed:
            return
        confirm: list[int] = []
        for file_id, path, key, swmr in snapshot:
            rec = self._files.get(file_id)
            if rec is None or rec.state != "open" or rec.opened is None:
                continue
            if rec.opened.file_key != key:  # refreshed meanwhile: a newer check follows
                continue
            result = results.get(path, "timeout")
            if result == "timeout":
                self._set_shown(rec, "unreachable", None)
                continue
            equal = isinstance(result, tuple) and (result[2:] == key[2:] if swmr else result == key)
            if equal or result == rec.probe_seen:
                if rec.shown == "unreachable":
                    self._set_shown(rec, rec.io_state, rec.io_error)
                continue
            rec.probe_seen = result
            confirm.append(file_id)
        if confirm:
            self._confirm(confirm)

    def _confirm(self, file_ids: list[int]) -> None:
        self._confirm_pending.update(file_ids)
        ids = tuple(sorted(self._confirm_pending))
        self._io.submit(
            Priority.METADATA,
            _FILES_VIEW,
            functools.partial(jobs.job_check_files, file_ids=ids),
            functools.partial(self._on_confirmed, ids),
            key=("check-files",),
            label="check files",
        )

    def _on_confirmed(self, file_ids: tuple[int, ...], out: Outcome) -> None:
        self._confirm_pending.difference_update(file_ids)
        if not out.ok:
            if out.error is not None and out.error.internal:
                _log_internal("check", 0, "", out.error)
            else:
                log.warning(
                    "confirming file states failed: %s", out.error.detail if out.error else "?"
                )
            return
        events = out.value if isinstance(out.value, list) else []
        for ev in events:
            if not isinstance(ev, FileStateEvent):
                continue
            rec = self._files.get(ev.file_id)
            if rec is None or rec.state != "open":
                continue
            if ev.state == "unreachable":
                continue
            if rec.io_state == "gone" and ev.state != "gone":
                continue
            rec.io_state, rec.io_error = ev.state, ev.error
            self._set_shown(rec, ev.state, ev.error)
        for file_id in file_ids:
            rec = self._files.get(file_id)
            if rec is not None and rec.state == "open" and rec.shown == "unreachable":
                self._set_shown(rec, rec.io_state, rec.io_error)

    def _on_liveness_timer(self) -> None:
        try:
            self.check_files()
        except Exception:
            log.exception("liveness check failed")

    def _on_app_state(self, state: Qt.ApplicationState) -> None:
        try:
            if self._closed:
                return
            if state == Qt.ApplicationState.ApplicationActive:
                self._liveness.start()
                self.check_files()
            else:
                self._liveness.stop()
        except Exception:
            log.exception("handling an application state change failed")

    def _on_worker_state(self, state: WorkerState) -> None:
        try:
            if not self._closed:
                self.workerStateChanged.emit(state)
        except Exception:
            log.exception("relaying the worker state failed")

    # ================================================================== internals: I/O results
    def _on_io_page(
        self,
        out: Outcome,
        *,
        slot: tuple[object, ...],
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        start: int,
    ) -> None:
        self._release_slot(slot, out)
        if not self._live(file_id):
            return
        if out.ok and isinstance(out.value, PageData):
            data = out.value
            self._router.record(file_id, group, start, data.elapsed_ms)
            self._note_page(data, group)
            self.pageReady.emit(data)
            return
        error = out.error if out.error is not None else _internal("page returned nothing")
        self._note_error(file_id, error)
        self._emit_page_failed(file_id, node_id, gen, start, error, group)

    def _on_io_badges(self, out: Outcome, *, slot: tuple[object, ...], file_id: int) -> None:
        if not out.partial:
            self._release_slot(slot, out)
        if not self._live(file_id):
            return
        if out.ok and isinstance(out.value, BadgeBatch):
            self.badgesReady.emit(out.value)
            return
        if not out.ok:
            self._note_error(file_id, out.error)
            _log_badge_failure(file_id, out.error)

    def _on_io_count(
        self, out: Outcome, *, slot: tuple[object, ...], file_id: int, group: str
    ) -> None:
        self._release_slot(slot, out)
        if not self._live(file_id):
            return
        if out.ok and isinstance(out.value, GroupCount):
            _remember(
                self._known_counts,
                (file_id, normalize_path(group)),
                (out.value.count, "io"),
                KNOWN_COUNTS_MAX,
            )
            self.countReady.emit(out.value)
            return
        error = out.error if out.error is not None else _internal("count returned nothing")
        self._note_error(file_id, error)
        self._emit_request_failed("count", file_id, group, error, view=("tree", file_id))

    def _object_job(
        self,
        op: str,
        view: ViewKey,
        file_id: int,
        path: str,
        *,
        make_job: Callable[[int], Any],
        signal: Any,
        key: tuple[object, ...],
    ) -> int:
        token = self._new_token()
        rec = self._open_rec(file_id)
        if rec is None:
            return token
        self._view_files[view] = file_id
        if op == "attr-value":
            self._cancel_slot(("attr-value", view))
        if rec.io_state == "gone":
            err = rec.io_error
            self._soon(
                lambda: self._emit_request_failed(op, file_id, path, err, token=token, view=view)
            )
            return token
        self._io.submit(
            Priority.VISIBLE,
            view,
            make_job(token),
            functools.partial(
                self._on_object_done,
                op=op,
                token=token,
                view=view,
                file_id=file_id,
                path=path,
                signal=signal,
            ),
            key=key,
            label=f"{op} {_label_path(path)}",
        )
        return token

    def _on_object_done(
        self,
        out: Outcome,
        *,
        op: str,
        token: int,
        view: ViewKey,
        file_id: int,
        path: str,
        signal: Any,
    ) -> None:
        if not self._live(file_id):
            _release(out.value)
            return
        if out.ok and out.value is not None:
            gen = self._io.generation(view)
            signal.emit(out.value)
            if (
                op == "attrs"
                and isinstance(out.value, AttrList)
                and self._io.generation(view) == gen  # no newer request for the view meanwhile
            ):
                self._request_attr_previews(out.value)
            return
        error = out.error if out.error is not None else _internal(f"{op} returned nothing")
        self._note_error(file_id, error)
        self._emit_request_failed(op, file_id, path, error, token=token, view=view)

    def _request_attr_previews(self, attrs: AttrList) -> None:
        """One worker ``ATTR_PREVIEWS`` request for a listing with unread variable-length
        values; nothing while the worker is unavailable (the rows keep "Show more")."""
        if not any(r.vlen and r.truncated and r.error is None for r in attrs.rows):
            return
        rec = self._open_rec(attrs.file_id)
        if rec is None or self._unavailable_or_gone(rec) is not None:
            return
        view = attrs.view
        slot = ("attr-previews", view)
        self._cancel_slot(slot)
        req = _WorkerReq(
            "attr-previews",
            attrs.file_id,
            view,
            self._io.generation(view),
            token=attrs.token,
            key=slot,
            group=attrs.path,
            view=view,
            attrs=attrs,
        )
        self._submit_worker(
            req, rec, WOp.ATTR_PREVIEWS, group=attrs.path, priority=Priority.VISIBLE
        )

    def _attr_previews_from_worker(self, req: _WorkerReq, value: object) -> None:
        base = req.attrs
        if base is None:  # pragma: no cover  (set by _request_attr_previews)
            return
        if not isinstance(value, tuple | list):
            raise ValueError(f"expected a tuple of previews, got {type(value).__name__}")
        previews: dict[str, tuple[str, bool, str | None]] = {}
        for item in value:
            name, preview, truncated, error = _fields(item, 4)
            previews[str(name)] = (
                str(preview),
                bool(truncated),
                None if error is None else str(error),
            )
        rows = tuple(
            dataclasses.replace(
                row,
                preview=previews[row.name][0],
                truncated=previews[row.name][1],
                error=previews[row.name][2],
            )
            if row.name in previews
            else row
            for row in base.rows
        )
        self.attrPreviewsReady.emit(
            AttrList(
                base.token,
                base.view,
                base.file_id,
                base.path,
                rows,
                base.total,
                measure_graph_bytes(rows),
            )
        )

    # ================================================================== internals: worker
    def _submit_worker(
        self,
        req: _WorkerReq,
        rec: _FileRec,
        op: WOp,
        *,
        priority: Priority,
        task: str | None = None,
        **kwargs: Any,
    ) -> None:
        opened = rec.opened
        if opened is None:  # pragma: no cover  (callers checked the file is open)
            return
        req.file_key = opened.file_key
        self._wreqs[req.req_id] = req
        rec.worker_reqs.add(req.req_id)
        if req.key is not None:
            self._wslots[req.key] = req
        try:
            rid = self._worker.submit(
                op,
                file_path=rec.path,
                file_key=opened.file_key,
                swmr=opened.is_swmr,
                priority=priority,
                on_reply=functools.partial(self._on_worker_reply, req),
                **kwargs,
            )
        except Exception as exc:
            log.exception("submitting %s to the worker failed", op)
            self._finish_worker_req(req)
            error = error_info(exc)
            self._soon(lambda: self._worker_failed(req, error))
            return
        if req.done:  # the reply came inside submit
            return
        req.rid = int(rid)
        if task is not None:
            req.task_id = self._tasks.add(task, functools.partial(self._cancel_worker_req, req))

    def _cancel_worker_req(self, req: _WorkerReq) -> None:
        if req.done:
            return
        self._finish_worker_req(req)
        if req.rid:
            try:
                self._worker.cancel(req.rid)
            except Exception:
                log.exception("cancelling worker request %s failed", req.rid)

    def _finish_worker_req(self, req: _WorkerReq) -> None:
        """Forget ``req`` (replied, cancelled or failed to submit)."""
        req.done = True
        self._wreqs.pop(req.req_id, None)
        rec = self._files.get(req.file_id)
        if rec is not None:
            rec.worker_reqs.discard(req.req_id)
        if req.key is not None and self._wslots.get(req.key) is req:
            del self._wslots[req.key]
        if req.task_id is not None:
            task_id, req.task_id = req.task_id, None
            self._tasks.finish(task_id)

    def _on_worker_reply(self, req: _WorkerReq, reply: WReply) -> None:
        try:
            if req.done:
                return
            self._finish_worker_req(req)
            rec = self._files.get(req.file_id)
            if not self._live(req.file_id) or rec is None or rec.opened is None:
                return
            if self._io.generation(req.gen_view) != req.gen:
                return
            if rec.opened.file_key != req.file_key:  # made before a refresh: stale
                return
            if not reply.ok:
                error = reply.error if reply.error is not None else _internal("no reply value")
                self._note_error(req.file_id, error)
                self._worker_failed(req, error)
                return
            try:
                self._worker_value(req, reply)
            except Exception as exc:  # a malformed reply: a bug, but the panel must not wait
                # a bug: logged at ERROR with its traceback where the failure is emitted
                self._worker_failed(req, error_info(exc))
        except Exception:
            log.exception("handling a worker reply (%s) failed", req.op)

    def _worker_value(self, req: _WorkerReq, reply: WReply) -> None:
        file_id = req.file_id
        value = reply.value
        rec = self._files[file_id]
        if req.op == "page":
            names, kinds, addrs, index_type, exhausted, nbytes = _fields(value, 6)
            addr_array = addrs if isinstance(addrs, array.array) else array.array("q", addrs)
            data = PageData(
                file_id=file_id,
                node_id=req.node_id,
                gen=req.node_gen,
                start=req.start,
                names=list(names),
                kinds=bytes(kinds),
                addrs=addr_array,
                exhausted=bool(exhausted),
                index_type=index_type,
                source="worker",
                elapsed_ms=float(reply.elapsed_ms),
                nbytes=int(nbytes),
                slow_badges=rec.huge_heap,
            )
            self._note_page(data, req.group)
            self.pageReady.emit(data)
        elif req.op == "badges":
            rows, badges, sizes, kinds, counts, errors, size_pending = _fields(value, 7)
            self.badgesReady.emit(
                BadgeBatch(
                    file_id=file_id,
                    node_id=req.node_id,
                    gen=req.node_gen,
                    rows=list(rows),
                    badges=list(badges),
                    sizes=list(sizes),
                    kinds=bytes(kinds),
                    counts=list(counts),
                    errors=dict(errors),
                    size_pending=list(size_pending),
                    final=True,
                )
            )
        elif req.op == "count":
            count = _int(value)
            _remember(
                self._known_counts,
                (file_id, normalize_path(req.group)),
                (count, "worker"),
                KNOWN_COUNTS_MAX,
            )
            self.countReady.emit(GroupCount(file_id, req.group, count, "worker"))
        elif req.op == "storage":
            self.storageSizeReady.emit(
                StorageSize(
                    file_id=file_id,
                    path=req.group,
                    nbytes=_int(value),
                    node_id=req.node_id,
                    row=req.row,
                    gen=req.node_gen,
                    token=req.token,
                    view=req.view if req.view is not None else _NONE_VIEW,
                )
            )
        elif req.op == "locate":
            position = None if value is None else _int(value)
            self.located.emit(Located(req.token, file_id, req.group, req.name, position))
        elif req.op == "attr-value":
            self._attr_value_from_worker(req, value)
        elif req.op == "attr-previews":
            self._attr_previews_from_worker(req, value)

    def _attr_value_from_worker(self, req: _WorkerReq, value: object) -> None:
        text, clipped = _fields(value, 2)
        text = str(text)
        nbytes = jobs.attr_text_nbytes(text)
        view = req.view if req.view is not None else _NONE_VIEW
        try:
            lease = self._budget.reserve(DECODED_STRINGS, nbytes, force=req.allowance > 0)
        except BudgetExceededError as exc:
            error = error_info(exc, file_path=self.file_path(req.file_id), object_path=req.group)
            self._emit_request_failed(
                "attr-value", req.file_id, req.group, error, token=req.token, view=view
            )
            return
        self.attrValueReady.emit(
            AttrValue(
                req.token,
                view,
                req.file_id,
                req.group,
                req.name,
                text,
                bool(clipped),
                nbytes,
                lease,
            )
        )

    def _worker_failed(self, req: _WorkerReq, error: ErrorInfo) -> None:
        file_id = req.file_id
        if req.op == "page":
            self._emit_page_failed(file_id, req.node_id, req.node_gen, req.start, error, req.group)
        elif req.op == "badges":
            _log_badge_failure(file_id, error)
            slot = ("badges", file_id, req.node_id)
            if (
                error.kind in ("WorkerUnavailable", "WorkerCrashed")
                and slot not in self._wslots
                and slot not in self._ioslots
            ):
                # Ask again: a restarted worker takes it, else the I/O thread one row per job
                # (degraded mode, contract 3.5), so the rows do not keep their skeletons.
                self.request_badges(file_id, req.node_id, req.node_gen, req.group, req.rows)
        elif req.op == "count":
            self._emit_request_failed("count", file_id, req.group, error, view=("tree", file_id))
        elif req.op == "storage":
            self._emit_request_failed(
                "storage", file_id, req.group, error, token=req.token, view=req.view or _NONE_VIEW
            )
        elif req.op == "locate":
            self._emit_request_failed(
                "locate", file_id, req.group, error, token=req.token, view=("nav", 0)
            )
        elif req.op == "attr-value":
            self._emit_request_failed(
                "attr-value",
                file_id,
                req.group,
                error,
                token=req.token,
                view=req.view or _NONE_VIEW,
            )
        elif req.op == "attr-previews":
            # A background extra: the listing is shown already and its rows keep "Show more",
            # so no requestFailed. A bug is still logged (contract rule 0.11).
            _log_internal("attr-previews", file_id, req.group, error)

    # ================================================================== internals: slots
    def _cancel_slot(self, slot: tuple[object, ...]) -> None:
        req = self._wslots.pop(slot, None)
        if req is not None:
            self._cancel_worker_req(req)
        io_slot = self._ioslots.pop(slot, None)
        if io_slot is not None:
            for handle in io_slot.handles:
                self._io.cancel(handle)

    def _release_slot(self, slot: tuple[object, ...], out: Outcome) -> None:
        io_slot = self._ioslots.get(slot)
        if io_slot is None:
            return
        io_slot.handles = [h for h in io_slot.handles if h.rid != out.rid]
        if not io_slot.handles:
            del self._ioslots[slot]

    def _unavailable_or_gone(self, rec: _FileRec) -> ErrorInfo | None:
        if rec.io_state == "gone":
            return rec.io_error
        if not self._worker.available:
            return worker_unavailable()
        return None

    # ================================================================== internals: emission
    def _new_token(self) -> int:
        token = self._next_token
        self._next_token += 1
        return token

    def _soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the next event-loop pass (never inside the caller's call)."""

        def run() -> None:
            if self._closed:
                return
            try:
                fn()
            except Exception:
                log.exception("deferred browse result failed")

        QTimer.singleShot(0, self, run)

    def _emit_live(self, file_id: int, signal: Any, value: object) -> None:
        if self._live(file_id):
            signal.emit(value)

    def _emit_page_failed(  # noqa: PLR0917
        self,
        file_id: int,
        node_id: int,
        gen: int,
        start: int,
        error: ErrorInfo | None,
        group: str = "",
    ) -> None:
        if self._live(file_id):
            err = error if error is not None else _internal("page failed")
            _log_internal(f"page from {start:,}", file_id, group, err)
            self.pageFailed.emit(PageFailed(file_id, node_id, gen, start, err))

    def _emit_request_failed(
        self,
        op: str,
        file_id: int,
        path: str,
        error: ErrorInfo | None,
        *,
        token: int = 0,
        view: ViewKey = _NONE_VIEW,
    ) -> None:
        if self._live(file_id):
            err = error if error is not None else _internal(f"{op} failed")
            _log_internal(op, file_id, path, err)
            self.requestFailed.emit(RequestFailed(token, view, op, file_id, path, err))


def _fields(value: object, n: int) -> tuple[Any, ...]:
    """``value`` as a tuple of ``n`` items (worker reply values); ``ValueError`` otherwise."""
    if not isinstance(value, tuple | list) or len(value) != n:
        raise ValueError(f"expected {n} fields, got {type(value).__name__}")
    return tuple(value)


def _int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected an int, got {type(value).__name__}")
    return int(value)


def _internal(detail: str) -> ErrorInfo:
    return ErrorInfo(
        kind="InternalError",
        user_message="TinyH5 hit an internal error.",
        hint=None,
        detail=detail,
        technical="",
        internal=True,
    )


def _release(value: object) -> None:
    release = getattr(value, "release", None)
    if callable(release):
        try:
            release()
        except Exception:
            log.exception("releasing a dropped result failed")


def _log_internal(op: str, file_id: int, path: str, error: ErrorInfo) -> None:
    """An internal error (a bug, not a file problem) reached the UI: log it at ERROR with its
    traceback, so ``tinyh5.log`` keeps it and the logged-errors test gate sees it (contract rule
    0.11). Other errors are the file's, shown where they happened and not logged here."""
    if error.internal:
        log.error(
            "%s of %r in file %s failed with an internal error: %s\n%s",
            op,
            path,
            file_id,
            error.detail,
            error.technical,
        )


def _log_badge_failure(file_id: int, error: ErrorInfo | None) -> None:
    """A whole badge batch failed: the file's state reports changed/gone files; anything else
    is logged (an internal error at ERROR level: a bug)."""
    if error is None or error.kind in ("FileChangedError", "FileGoneError"):
        return
    if error.internal:
        log.error("badges of file %s failed: %s\n%s", file_id, error.detail, error.technical)
    else:
        log.warning("badges of file %s failed: %s", file_id, error.detail)


def _ignore_outcome(out: Outcome) -> None:
    if not out.ok and out.error is not None:
        if out.error.internal:
            _log_internal("close", 0, out.error.file_path or "", out.error)
        else:
            log.warning("closing a file failed: %s", out.error.detail)

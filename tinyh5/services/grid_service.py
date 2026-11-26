"""``GridService``: the data grid's facade for reads (M3 contract 4.3; UI thread only).

The service routes each grid request to the interactive I/O thread (``IoService`` +
``grid_jobs``) or to the background worker (``WorkerPort``), keeps the bookkeeping that makes
late results harmless, and emits one result signal per answer, each a ``Signal(object)``
carrying a ``grid_types`` record:

* **Views and generations** (3.3). A grid view ``("grid", v)`` has three ``IoService`` views:
  ``("grid", v)`` for the open and its tiles (:meth:`GridService.bump` bumps only this one),
  ``("grid-cell", v)`` for popover reads and ``("grid-copy", v)`` for copies, so a slice change
  never drops a copy the user asked for. A popover read is stopped by :meth:`cancel_cell`, a
  copy by :meth:`cancel_copy`; both end with ``failed`` carrying a ``"Cancelled"`` error. Results
  of an older ``("grid", v)`` generation are dropped and released (``IoService`` does it for
  I/O results; worker replies and popover texts are checked here before anything is reserved).
* **Live files.** Results whose file is no longer open (``BrowsePort.file_info``) are released
  and dropped (M2's live-id rule); worker replies made for an older version of the file (its key
  changed by a refresh) too. ``fileClosed``, ``fileRefreshed`` and a ``fileStateChanged`` to
  changed or gone bump every view of the file, cancel its requests, popover reads and copies,
  and drop its address cache.
* **Tiles** (``request_tiles``): ``job_grid_tiles`` on ``("grid", v)``; a newer request with the
  same key stops the older one at its next tile (``IoService`` coalescing). With a
  ``task_label`` a task is registered (shown after 300 ms) whose button discards the result
  (it bumps the view: the running ``H5Dread`` cannot be stopped, 4.6); it finishes with the
  final outcome, a failure, a newer request of the key, or a bump.
* **Conventions** (``request_conventions``): one ``WOp.CONVENTIONS`` per call. A worker that is
  unavailable answers at once, a failed or cancelled reply too: ``conventionsReady`` with every
  value ``None`` and the error's kind (``"WorkerUnavailable"``, ``"WorkerCrashed"``,
  ``"FileChangedError"``…), so dependent columns render as numbers instead of staying
  placeholders (3.5).
* **Reference paths** (``locate``): an address → path LRU of :data:`ADDR_CACHE_ENTRIES` entries
  per file, charged to ``decoded_strings`` (``sys.getsizeof(path) + 64`` per entry, grown
  without borrowing; a refused growth evicts the oldest). Addresses LOCATE found no link to are
  entries of the same LRU (``is_missing``). One ``WOp.LOCATE_ADDRS`` (at most 4,096 addresses,
  PREFETCH) is in flight per file; the rest wait for it. A failed request puts its addresses
  back once, sent again when the worker is ready (after its respawn); addresses that fail again
  are reported in ``pathsReady`` as missing and cached as not found, so a 2.4 s walk of
  2,000,000 links is never repeated for them.
* **Popovers** (``read_cell``): values of at most ``CELL_TEXT_IO_MAX`` stored bytes on the I/O
  thread (``job_grid_cell``), larger ones (or of unknown size) in the worker (``WOp.READ_CELL``),
  whose ``(text, clipped)`` reply gets its ``attr_text_nbytes`` reserved here.
* **Copies** (``copy``): ``job_grid_copy`` at PREFETCH as a task ("Copying …", shown after
  300 ms) with progress; one copy per view (a new one replaces the old silently); a copy of
  more than ``COPY_MAX_CELLS`` copied cells is refused at once without any read. The copy's
  ``decoded_strings`` lease is created here, so a cancelled copy returns it at once.

* **Late row labels** (Milestone 5b, 3.6.5): a CONVENTIONS reply that carries the variable-length
  CF ``coordinates`` of a view's dataset submits ``job_grid_row_labels`` (VISIBLE, on the grid
  view, so a bump drops it) and emits ``rowLabelsReady`` with its ``RowLabels``. The view's
  owner asks again after a bump of its own (``request_row_labels``, gate 3 review finding 5);
  a bump keeps the view's dataset paths under the new generation, so conventions asked again
  after it still lead to row labels.

Results that need no I/O (a refused copy, a popover the worker cannot take) are delivered on
the next event-loop pass, never inside the call; ``cancel_cell``/``cancel_copy`` and the
conventions of an unavailable worker answer at once, as ``GridPort`` documents.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import sys
from collections.abc import Callable, Collection, Hashable
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.errors import BudgetExceededError
from tinyh5.services.describe import display_path
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.grid_jobs import (
    CELL_TEXT_IO_MAX,
    COPY_MAX_CELLS,
    CopyState,
    copy_refusal,
    job_grid_cell,
    job_grid_clear_caches,
    job_grid_copy,
    job_grid_end_raise,
    job_grid_open,
    job_grid_row_labels,
    job_grid_tiles,
    merged_spans,
)
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    Conventions,
    CopyProgress,
    CopyRequest,
    CopyText,
    GridFailed,
    GridOpened,
    GridTiles,
    LocatedAddrs,
    RowLabels,
    TileRequest,
)
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import BrowsePort, WorkerPort
from tinyh5.services.requests import Outcome, Priority, RequestHandle, ViewKey
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileOpened
from tinyh5.services.worker_protocol import WOp, WReply

__all__ = [
    "ADDR_CACHE_ENTRIES",
    "ADDR_ENTRY_OVERHEAD",
    "CANCELLED",
    "DISCARDED",
    "LABEL_CHARS",
    "LOCATE_BATCH",
    "GridService",
]

log = logging.getLogger(__name__)

#: Address → path entries kept per file (3.6).
ADDR_CACHE_ENTRIES: Final = 10_000
#: Bytes charged per address → path entry on top of the path string (3.6).
ADDR_ENTRY_OVERHEAD: Final = 64
#: Addresses one ``WOp.LOCATE_ADDRS`` request carries at most (3.5).
LOCATE_BATCH: Final = 4_096
#: Longest job label (the I/O trace ring keeps 4,096 labels, uncharged).
LABEL_CHARS: Final = 120
#: The error of a popover read or a copy stopped by ``cancel_cell`` / ``cancel_copy``.
CANCELLED: Final = plain_error("Cancelled", "The request was cancelled.")
#: What the tiles of a long read get when its task's "Discard Result" drops it (4.6).
DISCARDED: Final = plain_error(
    "Discarded",
    "The read was discarded before it finished.",
    hint="Retry reads these values again.",
)
_WORKER_UNAVAILABLE_KIND: Final = "WorkerUnavailable"
#: Failures after which a LOCATE batch waits for the worker's respawn before it is sent again.
_RESPAWN_KINDS: Final = frozenset({"WorkerCrashed", "WorkerUnavailable"})
#: The value of an address LOCATE found no link to, in the address LRU.
_MISSING: Final = ""


def _label(prefix: str, path: str) -> str:
    """``prefix + path`` of at most :data:`LABEL_CHARS` characters (the path's end kept; a
    table target named by its group, rule 64)."""
    path = display_path(path)
    room = LABEL_CHARS - len(prefix)
    if len(path) > room:
        path = "..." + path[-(room - 3) :]
    return prefix + path


def _io_view(kind: str, view: ViewKey) -> ViewKey:
    return (kind, view[1])


def _worker_unavailable() -> ErrorInfo:
    return plain_error(
        _WORKER_UNAVAILABLE_KIND,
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


def _release(value: object) -> None:
    release = getattr(value, "release", None)
    if callable(release):
        try:
            release()
        except Exception:
            log.exception("releasing a dropped grid result failed")


def _fields(value: object, n: int) -> tuple[Any, ...]:
    if not isinstance(value, tuple | list) or len(value) != n:
        raise ValueError(f"expected {n} fields, got {type(value).__name__}")
    return tuple(value)


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _TileReq:
    view: ViewKey
    file_id: int
    path: str
    handle: RequestHandle
    task_id: int | None = None


@dataclass(eq=False)
class _CellReq:
    request: CellRequest
    route: Literal["io", "worker"]
    handle: RequestHandle | None = None
    rid: int = 0
    done: bool = False
    file_key: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(eq=False)
class _CopyJob:
    request: CopyRequest
    state: CopyState
    task_id: int | None
    handle: RequestHandle | None = None


@dataclass(eq=False)
class _ConvReq:
    view: ViewKey
    gen: int
    file_id: int
    wanted: tuple[tuple[str, str], ...]
    file_key: tuple[int, int, int, int]
    rid: int = 0
    done: bool = False


@dataclass(eq=False)
class _Addrs:
    """The address → path LRU and LOCATE state of one open file (one file generation: it is
    dropped when the file is refreshed, changed or closed)."""

    file_id: int
    file_key: tuple[int, int, int, int]
    #: address → path, or :data:`_MISSING` for an address no link leads to; LRU order
    paths: collections.OrderedDict[int, str] = field(default_factory=collections.OrderedDict)
    cost: dict[int, int] = field(default_factory=dict)
    lease: BudgetLease | None = None
    queue: list[int] = field(default_factory=list)
    queued: set[int] = field(default_factory=set)
    inflight: tuple[int, ...] = ()
    rid: int = 0
    #: addresses sent again after a failure: a second failure gives them up
    retried: set[int] = field(default_factory=set)
    #: a failed batch waiting for the worker's respawn
    waiting: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------------- service
class GridService(QObject):
    """UI-facing facade of grid reads (implements ``GridPort``). Thread: UI for every method,
    signal and callback."""

    opened = Signal(object)  # GridOpened
    tilesReady = Signal(object)  # noqa: N815  GridTiles (partial and final)
    conventionsReady = Signal(object)  # noqa: N815  Conventions
    pathsReady = Signal(object)  # noqa: N815  LocatedAddrs
    cellReady = Signal(object)  # noqa: N815  CellValue
    copyProgress = Signal(object)  # noqa: N815  CopyProgress
    copyReady = Signal(object)  # noqa: N815  CopyText
    failed = Signal(object)  # GridFailed
    rowLabelsReady = Signal(object)  # noqa: N815  RowLabels (Milestone 5b, 3.6.5)

    def __init__(  # noqa: PLR0917  (the signature is contract 4.3's)
        self,
        io: IoService,
        worker: WorkerPort,
        browse: BrowsePort,
        tasks: TaskRegistry,
        budget: MemoryBudget,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._io = io
        self._worker = worker
        self._browse = browse
        self._tasks = tasks
        self._budget = budget
        self._closed = False
        #: view -> file id of the newest open or tile request made under it
        self._view_files: dict[ViewKey, int] = {}
        self._opens: dict[ViewKey, RequestHandle] = {}
        #: tile request key -> the request occupying it
        self._tiles: dict[Hashable, _TileReq] = {}
        self._cells: dict[ViewKey, _CellReq] = {}
        self._copies: dict[ViewKey, _CopyJob] = {}
        self._convs: dict[int, _ConvReq] = {}
        self._conv_ids = 0
        self._addrs: dict[int, _Addrs] = {}
        #: view -> (generation, dataset paths) of its newest open: the requested path and
        #: the opened NodeInfo's (a CONVENTIONS row of either is the dataset's own)
        self._view_paths: dict[ViewKey, tuple[int, frozenset[str]]] = {}
        #: view -> its outstanding ``job_grid_row_labels``
        self._row_labels: dict[ViewKey, RequestHandle] = {}
        self._connections: list[tuple[Any, Callable[..., None]]] = []
        for name, slot in (
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_refreshed),
            ("fileStateChanged", self._on_file_state),
        ):
            self._connect(browse, name, slot)
        self._connect(worker, "stateChanged", self._on_worker_state)

    def _connect(self, source: object, name: str, slot: Callable[..., None]) -> None:
        signal = getattr(source, name, None)
        if signal is not None:
            signal.connect(slot)
            self._connections.append((signal, slot))

    # ================================================================== GridPort: open, tiles
    def bump(self, view: ViewKey) -> int:
        """Make every earlier open and tile request of ``view`` stale (their tasks finish);
        returns the new generation. Popover reads and copies are not touched."""
        gen = self._io.bump(view)
        known = self._view_paths.get(view)
        if known is not None:  # the same dataset under the new generation (open() replaces it)
            self._view_paths[view] = (gen, known[1])
        self._opens.pop(view, None)
        self._row_labels.pop(view, None)  # IoService drops what the old generation returns
        for key, req in list(self._tiles.items()):
            if req.view == view:
                self._forget_tiles(key)
        for conv_id, conv in list(self._convs.items()):
            if conv.view == view:
                self._cancel_conventions(conv_id)
        return gen

    def open(self, view: ViewKey, file_id: int, path: str) -> int:
        """Bump ``view`` and open the dataset at ``path`` (``job_grid_open``): ``opened`` or
        ``failed(op="open")``. Returns the new generation."""
        gen = self.bump(view)
        if self._closed:
            return gen
        self._view_files[view] = file_id
        self._view_paths[view] = (gen, frozenset({path}))
        if not self._live(file_id):
            return gen
        self._opens[view] = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(job_grid_open, view=view, gen=gen, file_id=file_id, path=path),
            functools.partial(self._on_opened, view, gen, file_id, path),
            key=("grid-open", view),
            label=_label("grid open ", path),
        )
        return gen

    def request_tiles(
        self,
        request: TileRequest,
        *,
        priority: Priority,
        key: Hashable,
        task_label: str | None = None,
    ) -> None:
        """Read ``request.keys`` (``job_grid_tiles``): ``tilesReady`` (partial and final) or
        ``failed(op="tiles")``. A request made for an older generation of its view is
        dropped."""
        if self._closed:
            return
        view = request.view
        if request.gen != self._io.generation(view):
            return
        self._view_files[view] = request.file_id
        if not self._live(request.file_id):
            return
        self._forget_tiles(key)  # IoService cancels the older request of the key
        handle = self._io.submit(
            Priority(priority),
            view,
            functools.partial(job_grid_tiles, request=request),
            functools.partial(self._on_tiles, key),
            key=key,
            label=_label("grid tiles ", request.path),
        )
        req = _TileReq(view, request.file_id, request.path, handle)
        self._tiles[key] = req
        if task_label is not None:
            # "Discard Result" bumps the view: the running read cannot be stopped (4.6).
            req.task_id = self._tasks.add(
                task_label, functools.partial(self._discard, view), show_after_ms=300
            )

    def cancel_tiles(self, view: ViewKey) -> None:
        """Stop every tile request of ``view``; nothing more is delivered for them."""
        for key, req in list(self._tiles.items()):
            if req.view == view:
                self._io.cancel(req.handle)
                self._forget_tiles(key)

    # ================================================================== GridPort: worker
    def request_conventions(
        self,
        view: ViewKey,
        gen: int,
        file_id: int,
        pending: tuple[tuple[str, tuple[str, ...]], ...],
    ) -> None:
        """Read the variable-length convention attributes ``pending`` names in the worker
        (one ``WOp.CONVENTIONS``): ``conventionsReady``, also when the worker cannot answer
        (every value ``None`` with the error's kind; at once when it is unavailable). A request
        made for an older generation of ``view`` is dropped (its reply would be)."""
        if self._closed or gen != self._io.generation(view):
            return
        wanted = tuple(dict.fromkeys((path, name) for path, names in pending for name in names))
        opened = self._file(file_id)
        if not wanted or opened is None:
            return
        if not self._worker.available:
            self._emit_conventions(view, gen, file_id, wanted, _WORKER_UNAVAILABLE_KIND)
            return
        self._conv_ids += 1
        conv_id = self._conv_ids
        conv = _ConvReq(view, gen, file_id, wanted, opened.file_key)
        self._convs[conv_id] = conv
        paths = tuple(dict.fromkeys(path for path, _ in wanted))
        names = tuple(dict.fromkeys(name for _, name in wanted))
        try:
            rid = self._worker.submit(
                WOp.CONVENTIONS,
                file_path=opened.path,
                file_key=opened.file_key,
                swmr=opened.is_swmr,
                paths=paths,
                names=names,
                priority=Priority.VISIBLE,
                on_reply=functools.partial(self._on_conventions, conv_id),
            )
        except Exception as exc:
            log.exception("submitting CONVENTIONS to the worker failed")
            self._convs.pop(conv_id, None)
            conv.done = True
            self._emit_conventions(view, gen, file_id, wanted, type(exc).__name__)
            return
        if not conv.done:
            conv.rid = int(rid)

    def locate(self, file_id: int, addrs: Collection[int]) -> None:
        """Find paths of object addresses in the worker (``WOp.LOCATE_ADDRS``, PREFETCH, one
        request in flight per file): ``pathsReady`` after each reply. Known, queued, in-flight
        and not-found addresses are skipped; nothing is located while the worker is
        unavailable."""
        if self._closed or not self._worker.available:
            return
        rec = self._addr_rec(file_id)
        if rec is None:
            return
        busy = set(rec.inflight)
        for raw in addrs:
            addr = int(raw)
            if addr < 0 or addr in rec.paths or addr in rec.queued or addr in busy:
                continue
            rec.queue.append(addr)
            rec.queued.add(addr)
        self._send_locate(rec)

    def path_of(self, file_id: int, addr: int) -> str | None:
        """The path found for ``addr`` (no I/O; marks it recently used); ``None`` when
        unknown or not found."""
        rec = self._addrs.get(file_id)
        if rec is None:
            return None
        path = rec.paths.get(addr)
        if path is None or path == _MISSING:
            return None
        rec.paths.move_to_end(addr)
        return path

    def is_missing(self, file_id: int, addr: int) -> bool:
        """LOCATE found no link to ``addr`` (3.5)."""
        rec = self._addrs.get(file_id)
        return rec is not None and rec.paths.get(addr) == _MISSING

    def paths_snapshot(self, file_id: int) -> tuple[tuple[int, str], ...]:
        """The known ``(address, path)`` pairs of the file (not-found ones left out), for a
        ``CopyRequest``."""
        rec = self._addrs.get(file_id)
        if rec is None:
            return ()
        return tuple((a, p) for a, p in rec.paths.items() if p != _MISSING)

    def worker_available(self) -> bool:
        """Whether the background worker can take requests (degraded mode otherwise)."""
        return bool(self._worker.available)

    # ================================================================== GridPort: cells
    def read_cell(self, request: CellRequest) -> None:
        """A cell's full value for its popover: on the I/O thread when its stored bytes are
        known and at most ``CELL_TEXT_IO_MAX``, else in the worker; ``cellReady`` or
        ``failed(op="cell")``. A newer read of the view replaces this one silently."""
        if self._closed:
            return
        view = request.view
        self._drop_cell(view)
        if request.gen != self._io.generation(view):
            return
        opened = self._file(request.file_id)
        if opened is None:
            return
        if 0 <= request.stored_bytes <= CELL_TEXT_IO_MAX:
            cell = _CellReq(request, "io", file_key=opened.file_key)
            self._cells[view] = cell
            cell.handle = self._io.submit(
                Priority.VISIBLE,
                _io_view("grid-cell", view),
                functools.partial(job_grid_cell, request=request),
                functools.partial(self._on_cell_io, cell),
                key=("grid-cell", view),
                label=_label("grid cell ", request.path),
            )
            return
        cell = _CellReq(request, "worker", file_key=opened.file_key)
        self._cells[view] = cell
        if not self._worker.available:
            error = _worker_unavailable()
            self._soon(lambda: self._fail_cell(cell, error))
            return
        member = request.member or ""
        try:
            rid = self._worker.submit(
                WOp.READ_CELL,
                file_path=opened.path,
                file_key=opened.file_key,
                swmr=opened.is_swmr,
                group=request.path,
                index=tuple(request.index),
                fields=(member,) if member else (),
                name=".".join(request.leaf) if member else "",
                value=max(0, int(request.allow_temporary_budget)),
                priority=Priority.VISIBLE,
                on_reply=functools.partial(self._on_cell_reply, cell),
            )
        except Exception as exc:
            log.exception("submitting READ_CELL to the worker failed")
            info = error_info(exc)
            self._soon(lambda: self._fail_cell(cell, info))
            return
        if not cell.done:
            cell.rid = int(rid)

    def cancel_cell(self, view: ViewKey) -> None:
        """Stop the popover read of ``view``: ``failed(op="cell")`` with a ``Cancelled``
        error at once (nothing when no read is outstanding)."""
        cell = self._drop_cell(view)
        if cell is None or self._closed:
            return
        request = cell.request
        self.failed.emit(
            GridFailed(view, request.gen, request.file_id, request.path, "cell", CANCELLED)
        )

    # ================================================================== GridPort: copy
    def copy(self, request: CopyRequest, *, label: str) -> None:
        """Build the TSV of ``request`` on the I/O thread as a task named ``label`` (shown
        after 300 ms, with progress): ``copyProgress`` then ``copyReady``, or
        ``failed(op="copy")``. One copy per view (a new one replaces the old one silently);
        more than ``COPY_MAX_CELLS`` copied cells are refused at once."""
        if self._closed:
            return
        view = request.view
        old = self._copies.get(view)
        if old is not None:
            self._end_copy(old)
        opened = self._file(request.file_id)
        if opened is None:
            return
        spans = merged_spans((r.r0, r.r1) for r in request.ranges)
        col_spans = merged_spans((r.c0, r.c1) for r in request.ranges)
        visual = sum(b - a for a, b in col_spans)
        ncols = len(request.columns)
        cells = sum(b - a for a, b in spans) * ncols
        error: ErrorInfo | None = None
        if visual != ncols:
            error = _internal(
                f"the copy request's ranges span {visual:,} visual columns but it carries "
                f"{ncols:,} column specs"
            )
        elif cells > COPY_MAX_CELLS:
            error = copy_refusal(cells)
        if error is not None:
            failure = GridFailed(view, request.gen, request.file_id, request.path, "copy", error)
            if failure.error.internal:
                log.error("copy of %r refused: %s", request.path, failure.error.detail)
            self._soon(lambda: self._emit_live(request.file_id, self.failed, failure))
            return
        lease = self._budget.reserve(DECODED_STRINGS, 0)
        job = _CopyJob(request, CopyState(0, [], 0, lease), None)
        self._copies[view] = job
        job.task_id = self._tasks.add(
            label, functools.partial(self.cancel_copy, view), show_after_ms=300
        )
        job.handle = self._io.submit(
            Priority.PREFETCH,
            _io_view("grid-copy", view),
            functools.partial(job_grid_copy, request=request, state=job.state),
            functools.partial(self._on_copy, job),
            key=("grid-copy", view),
            label=_label(f"grid copy {cells:,} cells of ", request.path),
        )

    def cancel_copy(self, view: ViewKey) -> None:
        """Stop the copy of ``view``: its lease is released at once, its task finishes and
        ``failed(op="copy")`` with a ``Cancelled`` error is emitted (nothing when no copy is
        running)."""
        job = self._copies.get(view)
        if job is None:
            return
        self._end_copy(job)
        if self._closed:
            return
        request = job.request
        self.failed.emit(
            GridFailed(view, request.gen, request.file_id, request.path, "copy", CANCELLED)
        )

    # ================================================================== GridPort: caches
    def end_raise(self, view: ViewKey, file_id: int, path: str) -> None:
        """Drop the raised one-chunk chunk cache held for the dataset (``job_grid_end_raise``,
        METADATA). Submitted on a view of its own: the bump that usually follows must not drop
        it."""
        if self._closed:
            return
        self._io.submit(
            Priority.METADATA,
            _io_view("grid-raise", view),
            functools.partial(job_grid_end_raise, file_id=file_id, path=path),
            functools.partial(self._on_side_job, "end raise"),
            label=_label("grid end raise ", path),
        )

    def clear_caches(self, file_id: int) -> None:
        """Drop the file's cached blocks and chunk caches (``job_grid_clear_caches``, VISIBLE;
        tests and ``measure_m3`` only)."""
        if self._closed:
            return
        self._io.submit(
            Priority.VISIBLE,
            ("grid-caches", 0),
            functools.partial(job_grid_clear_caches, file_id=file_id),
            functools.partial(self._on_side_job, "clear caches"),
            label=f"grid clear caches of file {file_id}",
        )

    def shutdown(self) -> None:
        """Cancel everything, finish every task, release what is held and disconnect; nothing
        is emitted afterwards. Called before ``BrowseService.shutdown()`` (which closes the I/O
        thread)."""
        if self._closed:
            return
        self._closed = True
        for signal, slot in self._connections:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connections.clear()
        for handle in self._opens.values():
            self._io.cancel(handle)
        self._opens.clear()
        for handle in self._row_labels.values():
            self._io.cancel(handle)
        self._row_labels.clear()
        self._view_paths.clear()
        for key, req in list(self._tiles.items()):
            self._io.cancel(req.handle)
            self._forget_tiles(key)
        for view in list(self._cells):
            self._drop_cell(view)
        for job in list(self._copies.values()):
            self._end_copy(job)
        for conv_id in list(self._convs):
            self._cancel_conventions(conv_id)
        for file_id in list(self._addrs):
            self._drop_addrs(file_id)
        self._view_files.clear()

    # ================================================================== internals: files
    def _file(self, file_id: int) -> FileOpened | None:
        """The open file ``file_id`` (``None``: closed, failed or unknown)."""
        if self._closed:
            return None
        try:
            return self._browse.file_info(file_id)
        except Exception:
            log.exception("asking for file %s failed", file_id)
            return None

    def _live(self, file_id: int) -> bool:
        return self._file(file_id) is not None

    def _current_key(self, file_id: int, file_key: tuple[int, int, int, int]) -> bool:
        """The file is open and still the version a worker request was made for."""
        opened = self._file(file_id)
        return opened is not None and opened.file_key == file_key

    def _forget_file(self, file_id: int) -> None:
        """Bump every view of the file and drop everything outstanding for it."""
        for view, fid in list(self._view_files.items()):
            if fid == file_id:
                self.bump(view)
                self._view_paths.pop(view, None)
        for view, cell in list(self._cells.items()):
            if cell.request.file_id == file_id:
                self._drop_cell(view)
        for job in list(self._copies.values()):
            if job.request.file_id == file_id:
                self._end_copy(job)
        for conv_id, conv in list(self._convs.items()):
            if conv.file_id == file_id:
                self._cancel_conventions(conv_id)
        self._drop_addrs(file_id)

    def _on_file_closed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
            for view, fid in list(self._view_files.items()):
                if fid == int(event.file_id):
                    del self._view_files[view]
        except Exception:
            log.exception("forgetting a closed file's grid work failed")

    def _on_file_refreshed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a refreshed file's grid work failed")

    def _on_file_state(self, event: Any) -> None:
        try:
            if getattr(event, "state", None) in ("changed", "gone"):
                self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a changed file's grid work failed")

    def _on_worker_state(self, state: object) -> None:
        """A LOCATE batch that failed waits for the worker's respawn: send it again now."""
        try:
            if self._closed or state != "ready":
                return
            for rec in list(self._addrs.values()):
                if rec.waiting:
                    again = [a for a in rec.waiting if a not in rec.paths and a not in rec.queued]
                    rec.waiting.clear()
                    rec.queue[:0] = again
                    rec.queued.update(again)
                self._send_locate(rec)
        except Exception:
            log.exception("resending reference lookups after the worker restarted failed")

    # ================================================================== internals: emission
    def _soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the next event-loop pass (never inside the caller's call)."""

        def run() -> None:
            if self._closed:
                return
            try:
                fn()
            except Exception:
                log.exception("deferred grid result failed")

        QTimer.singleShot(0, self, run)

    def _emit_live(self, file_id: int, signal: Any, value: object) -> None:
        if self._live(file_id):
            signal.emit(value)
        else:
            _release(value)

    def _emit_failed(self, failure: GridFailed) -> None:
        """Emit ``failed``; an internal error (a bug, not a file problem) is logged at ERROR
        with its traceback first (rule 0.11)."""
        error = failure.error
        if error.internal:
            log.error(
                "grid %s of %r in file %s failed with an internal error: %s\n%s",
                failure.op,
                failure.path,
                failure.file_id,
                error.detail,
                error.technical,
            )
        self.failed.emit(failure)

    def _on_side_job(self, what: str, out: Outcome) -> None:
        if out.ok or out.error is None:
            return
        if out.error.internal:
            log.error("grid %s failed: %s\n%s", what, out.error.detail, out.error.technical)
        else:
            log.debug("grid %s failed: %s", what, out.error.detail)

    # ================================================================== internals: open, tiles
    def _on_opened(self, view: ViewKey, gen: int, file_id: int, path: str, out: Outcome) -> None:
        try:
            self._opens.pop(view, None)
            if self._closed or not self._live(file_id):
                _release(out.value)
                return
            if out.ok and isinstance(out.value, GridOpened):
                known = self._view_paths.get(view)
                paths = known[1] if known is not None and known[0] == gen else frozenset({path})
                self._view_paths[view] = (gen, paths | {out.value.info.path})
                self.opened.emit(out.value)
                return
            _release(out.value)
            error = out.error if out.error is not None else _internal("open returned nothing")
            self._emit_failed(GridFailed(view, gen, file_id, path, "open", error))
        except Exception:
            log.exception("delivering a grid open failed")

    def _discard(self, view: ViewKey) -> None:
        """A long read's "Discard Result" (its task's cancel): drop what it delivers (a bump:
        the running ``H5Dread`` cannot be stopped), then report its tiles as ``failed(op=
        "tiles")`` with :data:`DISCARDED` at the generation they were requested under. The
        view's owner made that generation and does not see this bump otherwise: without the
        report its later requests carried a stale generation and were all dropped."""
        try:
            gen = self._io.generation(view)
            reqs = [req for req in self._tiles.values() if req.view == view]
            self.bump(view)
            if reqs:
                req = reqs[0]
                failure = GridFailed(view, gen, req.file_id, req.path, "tiles", DISCARDED)
                self._soon(lambda: self._emit_failed(failure))
        except Exception:
            log.exception("discarding a grid read failed")

    def _forget_tiles(self, key: Hashable) -> None:
        req = self._tiles.pop(key, None)
        if req is not None and req.task_id is not None:
            self._tasks.finish(req.task_id)

    def _on_tiles(self, key: Hashable, out: Outcome) -> None:
        try:
            req = self._tiles.get(key)
            current = req is not None and req.handle.rid == out.rid
            if not current or req is None:
                _release(out.value)
                return
            if not out.partial:
                self._forget_tiles(key)  # before the signal: a slot may request again
            if self._closed or not self._live(req.file_id):
                _release(out.value)
                return
            if out.ok and isinstance(out.value, GridTiles):
                self.tilesReady.emit(out.value)
                return
            _release(out.value)
            error = out.error if out.error is not None else _internal("tiles returned nothing")
            gen = req.handle.generation
            self._emit_failed(GridFailed(req.view, gen, req.file_id, req.path, "tiles", error))
        except Exception:
            log.exception("delivering grid tiles failed")

    # ================================================================== internals: conventions
    def _emit_conventions(
        self,
        view: ViewKey,
        gen: int,
        file_id: int,
        wanted: tuple[tuple[str, str], ...],
        error: str,
    ) -> None:
        values = tuple((path, name, None, error) for path, name in wanted)
        self.conventionsReady.emit(Conventions(view, gen, file_id, values))

    def _cancel_conventions(self, conv_id: int) -> None:
        conv = self._convs.pop(conv_id, None)
        if conv is None or conv.done:
            return
        conv.done = True
        if conv.rid:
            try:
                self._worker.cancel(conv.rid)
            except Exception:
                log.exception("cancelling a CONVENTIONS request failed")

    def _on_conventions(self, conv_id: int, reply: WReply) -> None:
        try:
            conv = self._convs.pop(conv_id, None)
            if conv is None or conv.done or self._closed:
                return
            conv.done = True
            if self._io.generation(conv.view) != conv.gen:
                return
            if not self._current_key(conv.file_id, conv.file_key):
                return
            if not reply.ok:
                kind = reply.error.kind if reply.error is not None else "InternalError"
                self._emit_conventions(conv.view, conv.gen, conv.file_id, conv.wanted, kind)
                return
            try:
                values = self._convention_values(conv, reply.value)
            except Exception as exc:  # a malformed reply: a bug, but columns must not wait
                log.exception("a CONVENTIONS reply could not be read")
                kind = type(exc).__name__
                self._emit_conventions(conv.view, conv.gen, conv.file_id, conv.wanted, kind)
                return
            self.conventionsReady.emit(Conventions(conv.view, conv.gen, conv.file_id, values))
            self._request_row_labels(conv, values)
        except Exception:
            log.exception("delivering grid conventions failed")

    def request_row_labels(
        self, view: ViewKey, gen: int, file_id: int, path: str, coordinates: str
    ) -> None:
        """Resolve the CF ``coordinates`` text of the view's dataset ``path`` again
        (``job_grid_row_labels``): ``rowLabelsReady``. For the view's owner after a bump of its
        own made an outstanding answer stale (gate 3, review finding 5). A request for an older
        generation, another dataset of the view, a closed file or an empty text is dropped."""
        if self._closed or gen != self._io.generation(view) or not coordinates:
            return
        known = self._view_paths.get(view)
        if known is None or known[0] != gen or path not in known[1] or not self._live(file_id):
            return
        self._submit_row_labels(view, gen, file_id, path, coordinates)

    # ================================================================== internals: row labels
    def _request_row_labels(
        self, conv: _ConvReq, values: tuple[tuple[str, str, str | None, str | None], ...]
    ) -> None:
        """Submit ``job_grid_row_labels`` when the reply carries the CF ``coordinates`` of the
        view's own dataset (3.6.5); a newer request of the view replaces it."""
        if self._closed:
            return
        known = self._view_paths.get(conv.view)
        if known is None or known[0] != conv.gen:
            return
        found = next(
            (
                (p, t)
                for p, n, t, e in values
                if n == "coordinates" and p in known[1] and t and e is None
            ),
            None,
        )
        if found is None:
            return
        path, text = found
        self._submit_row_labels(conv.view, conv.gen, conv.file_id, path, text)

    def _submit_row_labels(
        self, view: ViewKey, gen: int, file_id: int, path: str, text: str
    ) -> None:
        self._row_labels[view] = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(
                job_grid_row_labels,
                view=view,
                gen=gen,
                file_id=file_id,
                path=path,
                coordinates=text,
            ),
            functools.partial(self._on_row_labels, view, gen, file_id),
            key=("grid-row-labels", view),
            label=_label("grid row labels ", path),
        )

    def _on_row_labels(self, view: ViewKey, gen: int, file_id: int, out: Outcome) -> None:
        try:
            self._row_labels.pop(view, None)
            if self._closed or not self._live(file_id):
                return
            if self._io.generation(view) != gen:
                return
            if out.ok and isinstance(out.value, RowLabels):
                self.rowLabelsReady.emit(out.value)
                return
            error = out.error
            if error is not None and error.internal:
                log.error("grid row labels failed: %s\n%s", error.detail, error.technical)
            elif error is not None:
                log.debug("grid row labels failed: %s", error.detail)
        except Exception:
            log.exception("delivering grid row labels failed")

    @staticmethod
    def _convention_values(
        conv: _ConvReq, value: object
    ) -> tuple[tuple[str, str, str | None, str | None], ...]:
        """The reply's ``(path, name, text, error)`` rows for exactly the wanted pairs, in
        their order (the request asked for every name on every path)."""
        if not isinstance(value, tuple | list):
            raise ValueError(f"expected a tuple of conventions, got {type(value).__name__}")
        got: dict[tuple[str, str], tuple[str | None, str | None]] = {}
        for item in value:
            path, name, text, error = _fields(item, 4)
            got[(str(path), str(name))] = (
                None if text is None else str(text),
                None if error is None else str(error),
            )
        return tuple((p, n, *got.get((p, n), (None, None))) for p, n in conv.wanted)

    # ================================================================== internals: locate
    def _addr_rec(self, file_id: int) -> _Addrs | None:
        """The address record of an open file (created on first use; a record made for an
        older version of the file is dropped)."""
        opened = self._file(file_id)
        if opened is None:
            return None
        rec = self._addrs.get(file_id)
        if rec is not None and rec.file_key != opened.file_key:
            self._drop_addrs(file_id)
            rec = None
        if rec is None:
            rec = self._addrs[file_id] = _Addrs(file_id, opened.file_key)
        return rec

    def _drop_addrs(self, file_id: int) -> None:
        rec = self._addrs.pop(file_id, None)
        if rec is None:
            return
        if rec.rid:
            try:
                self._worker.cancel(rec.rid)
            except Exception:
                log.exception("cancelling a LOCATE_ADDRS request failed")
        rec.rid = 0
        rec.inflight = ()
        rec.paths.clear()
        rec.cost.clear()
        rec.queue.clear()
        rec.queued.clear()
        rec.waiting.clear()
        if rec.lease is not None:
            rec.lease.release()
            rec.lease = None

    def _send_locate(self, rec: _Addrs) -> None:
        if rec.inflight or not rec.queue or self._closed:
            return
        if self._addrs.get(rec.file_id) is not rec or not self._worker.available:
            return
        opened = self._file(rec.file_id)
        if opened is None or opened.file_key != rec.file_key:
            return
        batch = tuple(rec.queue[:LOCATE_BATCH])
        del rec.queue[: len(batch)]
        rec.queued.difference_update(batch)
        rec.inflight = batch
        rec.rid = 0
        try:
            rid = self._worker.submit(
                WOp.LOCATE_ADDRS,
                file_path=opened.path,
                file_key=opened.file_key,
                swmr=opened.is_swmr,
                addrs=batch,
                priority=Priority.PREFETCH,
                on_reply=functools.partial(self._on_located, rec, batch),
            )
        except Exception as exc:
            log.exception("submitting LOCATE_ADDRS to the worker failed")
            self._locate_failed(rec, batch, type(exc).__name__)
            return
        if rec.inflight == batch:  # the reply did not come inside submit
            rec.rid = int(rid)

    def _on_located(self, rec: _Addrs, batch: tuple[int, ...], reply: WReply) -> None:
        try:
            if rec.inflight != batch:
                return
            rec.inflight = ()
            rec.rid = 0
            if self._closed or self._addrs.get(rec.file_id) is not rec:
                return
            if not self._current_key(rec.file_id, rec.file_key):
                self._drop_addrs(rec.file_id)
                return
            if not reply.ok:
                kind = reply.error.kind if reply.error is not None else "InternalError"
                self._locate_failed(rec, batch, kind)
                return
            try:
                found = self._located_paths(reply.value)
            except Exception:
                log.exception("a LOCATE_ADDRS reply could not be read")
                self._locate_failed(rec, batch, "InternalError")
                return
            paths = tuple((a, found[a]) for a in batch if a in found)
            missing = tuple(a for a in batch if a not in found)
            for addr, path in paths:
                self._remember(rec, addr, path)
            for addr in missing:
                self._remember(rec, addr, _MISSING)
            rec.retried.difference_update(batch)
            self.pathsReady.emit(LocatedAddrs(rec.file_id, paths, missing))
            self._send_locate(rec)
        except Exception:
            log.exception("delivering reference paths failed")

    @staticmethod
    def _located_paths(value: object) -> dict[int, str]:
        if not isinstance(value, tuple | list):
            raise ValueError(f"expected a tuple of paths, got {type(value).__name__}")
        out: dict[int, str] = {}
        for item in value:
            addr, path = _fields(item, 2)
            if isinstance(addr, bool) or not isinstance(addr, int):
                raise ValueError(f"expected an address, got {type(addr).__name__}")
            out.setdefault(int(addr), str(path))
        return out

    def _locate_failed(self, rec: _Addrs, batch: tuple[int, ...], kind: str) -> None:
        """A failed batch is sent once more (after the worker's respawn when the worker
        crashed or stopped), then its addresses are given up: not found (3.5)."""
        rec.inflight = ()
        rec.rid = 0
        again = [a for a in batch if a not in rec.retried]
        given_up = tuple(a for a in batch if a in rec.retried)
        rec.retried.update(again)
        if again:
            if kind in _RESPAWN_KINDS or self._worker.state != "ready":
                rec.waiting.extend(again)
            else:
                rec.queue[:0] = [a for a in again if a not in rec.queued]
                rec.queued.update(again)
        if given_up:
            rec.retried.difference_update(given_up)
            for addr in given_up:
                self._remember(rec, addr, _MISSING)
            self.pathsReady.emit(LocatedAddrs(rec.file_id, (), given_up))
        self._send_locate(rec)

    def _remember(self, rec: _Addrs, addr: int, path: str) -> None:
        """Keep ``addr -> path`` (or not found) in the file's LRU: at most
        :data:`ADDR_CACHE_ENTRIES` entries, charged to ``decoded_strings`` without borrowing;
        a refused growth evicts the oldest entries, and an entry that does not fit alone is
        not kept (3.6)."""
        if addr in rec.paths:
            rec.paths.move_to_end(addr)
            if rec.paths[addr] == path:
                return
            self._evict(rec, addr)
        if rec.lease is None:
            rec.lease = self._budget.reserve(DECODED_STRINGS, 0)
        cost = sys.getsizeof(path) + ADDR_ENTRY_OVERHEAD
        while len(rec.paths) >= ADDR_CACHE_ENTRIES:
            self._evict(rec, next(iter(rec.paths)))
        while not rec.lease.grow(cost):
            if not rec.paths:
                return
            self._evict(rec, next(iter(rec.paths)))
        rec.paths[addr] = path
        rec.cost[addr] = cost

    @staticmethod
    def _evict(rec: _Addrs, addr: int) -> None:
        rec.paths.pop(addr, None)
        freed = rec.cost.pop(addr, 0)
        if rec.lease is not None and freed:
            rec.lease.shrink(rec.lease.nbytes - freed)

    # ================================================================== internals: cells
    def _drop_cell(self, view: ViewKey) -> _CellReq | None:
        """Forget the popover read of ``view`` (its I/O request or worker job is cancelled)."""
        cell = self._cells.pop(view, None)
        if cell is None:
            return None
        cell.done = True
        if cell.handle is not None:
            self._io.cancel(cell.handle)
        if cell.rid:
            try:
                self._worker.cancel(cell.rid)
            except Exception:
                log.exception("cancelling a READ_CELL request failed")
        return cell

    def _cell_current(self, cell: _CellReq) -> bool:
        """``cell`` is still the view's read, its generation current and its file the same
        version: else its result is dropped before anything is reserved."""
        request = cell.request
        view = request.view
        if self._closed or self._cells.get(view) is not cell:
            return False
        return self._io.generation(view) == request.gen and self._current_key(
            request.file_id, cell.file_key
        )

    def _fail_cell(self, cell: _CellReq, error: ErrorInfo) -> None:
        if not self._cell_current(cell):
            return
        self._cells.pop(cell.request.view, None)
        cell.done = True
        request = cell.request
        self._emit_failed(
            GridFailed(request.view, request.gen, request.file_id, request.path, "cell", error)
        )

    def _on_cell_io(self, cell: _CellReq, out: Outcome) -> None:
        try:
            if not self._cell_current(cell):
                _release(out.value)
                return
            self._cells.pop(cell.request.view, None)
            cell.done = True
            request = cell.request
            if out.ok and isinstance(out.value, CellValue):
                self.cellReady.emit(out.value)
                return
            _release(out.value)
            error = out.error if out.error is not None else _internal("cell returned nothing")
            self._emit_failed(
                GridFailed(request.view, request.gen, request.file_id, request.path, "cell", error)
            )
        except Exception:
            log.exception("delivering a cell value failed")

    def _on_cell_reply(self, cell: _CellReq, reply: WReply) -> None:
        try:
            if cell.done or not self._cell_current(cell):
                cell.done = True
                return
            request = cell.request
            if not reply.ok:
                error = reply.error if reply.error is not None else _internal("no reply value")
                self._fail_cell(cell, error)
                return
            try:
                text_value, clipped = _fields(reply.value, 2)
            except ValueError as exc:
                self._fail_cell(cell, error_info(exc))
                return
            text = str(text_value)
            nbytes = attr_text_nbytes(text)
            try:
                lease = self._budget.reserve(
                    DECODED_STRINGS, nbytes, force=request.allow_temporary_budget > 0
                )
            except BudgetExceededError as exc:
                self._fail_cell(cell, error_info(exc, object_path=display_path(request.path)))
                return
            self._cells.pop(request.view, None)
            cell.done = True
            self.cellReady.emit(
                CellValue(
                    view=request.view,
                    gen=request.gen,
                    file_id=request.file_id,
                    path=request.path,
                    title=request.title,
                    text=text,
                    clipped=bool(clipped),
                    nbytes=nbytes,
                    lease=lease,
                )
            )
        except Exception:
            log.exception("delivering a cell value from the worker failed")

    # ================================================================== internals: copy
    def _end_copy(self, job: _CopyJob) -> None:
        """Forget ``job`` (if it is still its view's copy): its request is cancelled, its
        lease released (unless a delivered ``CopyText`` carries it) and its task finished."""
        view = job.request.view
        if self._copies.get(view) is job:
            del self._copies[view]
        if job.handle is not None:
            self._io.cancel(job.handle)
            job.handle = None
        lease = job.state.lease
        if lease is not None:
            lease.release()
        if job.task_id is not None:
            task_id, job.task_id = job.task_id, None
            self._tasks.finish(task_id)

    def _on_copy(self, job: _CopyJob, out: Outcome) -> None:
        try:
            view = job.request.view
            if self._closed or self._copies.get(view) is not job:
                _release(out.value)
                return
            request = job.request
            if not self._live(request.file_id):
                _release(out.value)
                self._end_copy(job)
                return
            if out.ok and out.partial and isinstance(out.value, CopyProgress):
                if job.task_id is not None:
                    self._tasks.set_progress(job.task_id, out.value.fraction)
                self.copyProgress.emit(out.value)
                return
            if out.ok and isinstance(out.value, CopyText):
                text = out.value
                job.handle = None
                job.state.lease = None  # the CopyText carries it now
                self._end_copy(job)
                self.copyReady.emit(text)
                return
            _release(out.value)
            if out.partial:
                return
            job.handle = None
            self._end_copy(job)
            error = out.error if out.error is not None else _internal("copy returned nothing")
            self._emit_failed(
                GridFailed(view, request.gen, request.file_id, request.path, "copy", error)
            )
        except Exception:
            log.exception("delivering a copy failed")

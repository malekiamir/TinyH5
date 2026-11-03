"""``FakeBrowse``: a :class:`~tinyh5.services.ports.BrowsePort` with the result signals of
``BrowseService`` (contract 4.4), for UI tests without the I/O thread or the worker.

It serves either a **synthetic tree spec** (:class:`SGroup`, :class:`SWide`, :class:`SDataset`,
... registered with :meth:`FakeBrowse.add_synthetic`) or a **real file** through core calls on
the UI thread (any path that was not registered). Results are emitted after ``delay_ms``
through ``QTimer`` (``0`` still waits for the event loop; ``None`` emits synchronously inside
the call); ``op_delays`` overrides it per operation. Every call is logged in
:attr:`FakeBrowse.requests`; :meth:`FakeBrowse.fail` injects failures per request.

Operation names (log, ``op_delays`` and ``fail``) are the method names: ``open_file``,
``refresh_file``, ``request_page``, ``request_badges``, ``request_count``,
``request_storage_size``, ``inspect``, ``list_attrs``, ``read_attr``, ``locate_child``; plus
``badge_row`` for a per-row badge error (``path`` is the row's object path) and
``attr_previews`` (``op_delays`` only) for the ``attrPreviewsReady`` that follows a real file's
listing with variable-length rows, as BrowseService's worker ``ATTR_PREVIEWS`` does.

Synthetic example::

    fake = FakeBrowse(budget)
    fake.add_synthetic(
        "/virtual/demo.h5",
        SGroup(
            {
                "data": SDataset("float32", (100, 3), attrs={"units": "m/s"}),
                "wide": SWide(20_004),
                "cycle": {"self": SHard("/cycle")},
                "link": SLink("/data"),
                "broken": SLink("/nowhere", kind="broken"),
            }
        ),
    )
    file_id = fake.open_file("/virtual/demo.h5")
"""

from __future__ import annotations

import array
import dataclasses
import logging
import ntpath
import os
import posixpath
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.worker import (
    ATTR_TEXT_MAX,
    WORKER_UNAVAILABLE,
    entries_nbytes,
    fake_badge_rows,
)
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype
from tinyh5.core.errors import (
    BudgetExceededError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    Layout,
    LinkTarget,
    NodeInfo,
    NodeKind,
    ObjectAddress,
    child_entries,
    count_children,
    inspect_node,
    list_attrs,
    locate_child,
    normalize_path,
    read_attr,
    storage_size,
)
from tinyh5.core.util import MiB, fmt_shape, measure_graph_bytes
from tinyh5.services.describe import format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.ports import WorkerState
from tinyh5.services.requests import Generations, Priority, ViewKey
from tinyh5.services.types import (
    AttrList,
    AttrRow,
    AttrValue,
    BadgeBatch,
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    FileStateEvent,
    GroupCount,
    GroupHint,
    IndexKind,
    Inspected,
    Kind,
    Located,
    PageData,
    PageFailed,
    RequestFailed,
    StorageSize,
)
from tinyh5.services.worker_main import vlen_attr_previews

__all__ = [
    "FakeBrowse",
    "FakeRequest",
    "SAttr",
    "SDataset",
    "SDatatype",
    "SGroup",
    "SHard",
    "SLink",
    "SWide",
]

#: Under ``tinyh5`` on purpose: the autouse fixture of tests/conftest.py fails a test when a
#: ``tinyh5.*`` logger records an ERROR, so a consumer slot that raises while the fake
#: delivers a result fails the test instead of being swallowed.
log = logging.getLogger("tinyh5.fakes.browse")

PAGE_SIZE = 1_000
PREVIEW_CHARS = 200
#: Synthetic files' object addresses start here (any positive numbers would do).
_ADDR_BASE = 4096
#: Soft links HDF5 follows before it gives up (H5L_NUM_LINKS).
_MAX_SOFT_HOPS = 16


# ---------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class SAttr:
    """A synthetic attribute with listing flags (plain values are listed as they are)."""

    value: object
    truncated: bool = False  #: listed without its value: "Show more" reads it
    vlen: bool = False
    error: str | None = None


@dataclass(frozen=True)
class SDataset:
    dtype: str = "float32"
    shape: tuple[int, ...] | None = (10,)  #: None: null dataspace
    storage: int | None = None  #: stored bytes (default: logical bytes)
    chunks: tuple[int, ...] | None = None
    storage_pending: bool = False  #: size needs the worker (more than 25,000 chunks)
    attrs: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SDatatype:
    dtype: str = "int32"
    attrs: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SLink:
    target: str
    kind: Literal["soft", "external", "broken", "user"] = "soft"
    filename: str | None = None  #: external links


@dataclass(frozen=True)
class SHard:
    """A second hard link to the group at ``target`` (same address: a cycle when ``target``
    is an ancestor)."""

    target: str


@dataclass(frozen=True)
class SGroup:
    children: Mapping[str, object] = field(default_factory=dict)  #: values: S* or dict
    attrs: Mapping[str, object] = field(default_factory=dict)
    index_type: IndexKind = "name"


@dataclass(frozen=True)
class SWide:
    """A group of ``count`` generated children ``f"{prefix}{i:0{width}d}"``, all ``child``."""

    count: int
    prefix: str = "c"
    width: int = 7
    child: SDataset | SGroup = field(default_factory=lambda: SDataset("int8", (1,)))
    index_type: IndexKind = "name"
    attrs: Mapping[str, object] = field(default_factory=dict)


type SNode = SGroup | SWide | SDataset | SDatatype | SLink | SHard


def _node(value: object) -> SNode:
    if isinstance(value, SGroup | SWide | SDataset | SDatatype | SLink | SHard):
        return value
    if isinstance(value, Mapping):
        return SGroup(dict(value))
    raise TypeError(f"not a synthetic node: {value!r}")


def _entry_kind(node: SNode) -> Kind:
    if isinstance(node, SGroup | SWide | SHard):
        return Kind.GROUP
    if isinstance(node, SDataset):
        return Kind.DATASET
    if isinstance(node, SDatatype):
        return Kind.DATATYPE
    if node.kind == "external":
        return Kind.EXTERNAL
    if node.kind == "user":
        return Kind.USER_LINK
    return Kind.SOFT


class _Synth:
    """A synthetic file: paths, pages, NodeInfos and attributes from a spec."""

    def __init__(self, root: SGroup, *, slow_badges: bool) -> None:
        self.root = root
        self.slow_badges = slow_badges
        self._addrs: dict[str, int] = {"/": _ADDR_BASE}

    # -- structure
    def _child(self, group: SNode, name: str) -> SNode | None:
        if isinstance(group, SGroup):
            value = group.children.get(name)
            return None if value is None else _node(value)
        if isinstance(group, SWide):
            digits = name[len(group.prefix) :]
            if (
                name.startswith(group.prefix)
                and digits.isdigit()
                and len(digits) == group.width
                and int(digits) < group.count
            ):
                return group.child
        return None

    def lookup(self, path: str, *, follow_last: bool = True, depth: int = 0) -> tuple[SNode, str]:
        """``(node, path of the object)``; hard links and (``follow_last``) soft links of the
        last component are followed. Raises ObjectNotFoundError (also for link loops)."""
        norm = normalize_path(path)
        if depth > 32:
            raise ObjectNotFoundError(norm)
        node: SNode = self.root
        real = "/"
        parts = [p for p in norm.split("/") if p]
        for i, part in enumerate(parts):
            child = self._child(node, part)
            if child is None:
                raise ObjectNotFoundError(norm)
            real = posixpath.join(real, part)
            last = i == len(parts) - 1
            while isinstance(child, SHard) or (
                isinstance(child, SLink) and child.kind == "soft" and (follow_last or not last)
            ):
                child, real = self.lookup(child.target, depth=depth + 1)
            node = child
        return node, real

    def addr(self, real: str) -> int:
        addr = self._addrs.get(real)
        if addr is None:
            addr = _ADDR_BASE + 64 * len(self._addrs)
            self._addrs[real] = addr
        return addr

    def names(self, group: SNode) -> int:
        if isinstance(group, SGroup):
            return len(group.children)
        if isinstance(group, SWide):
            return group.count
        return 0

    def page(self, path: str, start: int, count: int) -> tuple[list[str], bytes, list[int], bool]:
        group, real = self.lookup(path)
        if not isinstance(group, SGroup | SWide):
            raise TinyH5Error(f"'{path}' is not a group.")
        total = self.names(group)
        stop = min(total, start + count)
        names: list[str] = []
        kinds = bytearray()
        addrs: list[int] = []
        if isinstance(group, SWide):
            kind = _entry_kind(group.child)
            for i in range(start, stop):
                name = f"{group.prefix}{i:0{group.width}d}"
                names.append(name)
                kinds.append(int(kind))
                addrs.append(self.addr(posixpath.join(real, name)))
        else:
            items = list(group.children.items())[start:stop]
            for name, value in items:
                node = _node(value)
                names.append(name)
                kinds.append(int(_entry_kind(node)))
                if isinstance(node, SHard):
                    addrs.append(self.addr(self.lookup(node.target)[1]))
                elif isinstance(node, SLink):
                    addrs.append(-1)
                else:
                    addrs.append(self.addr(posixpath.join(real, name)))
        return names, bytes(kinds), addrs, start + count > total

    def index_type(self, path: str) -> IndexKind:
        group, _ = self.lookup(path)
        return group.index_type if isinstance(group, SGroup | SWide) else "name"

    # -- descriptions
    def info(self, path: str, *, resolve_links: bool = True, hops: int = 0) -> NodeInfo:
        """Core-like ``inspect_node``; a soft link is followed at most ``_MAX_SOFT_HOPS``
        times, as HDF5 does, then reported broken (a loop), like zoo's ``soft_loop_a``."""
        norm = normalize_path(path)
        name = posixpath.basename(norm) or "/"
        node, real = self.lookup(norm, follow_last=False)
        if isinstance(node, SLink):
            if node.kind == "broken":
                return NodeInfo(
                    norm,
                    name,
                    NodeKind.BROKEN_LINK,
                    link=LinkTarget("soft", node.target),
                    broken_reason=f"'{node.target}' does not exist",
                )
            if node.kind == "user":
                return NodeInfo(norm, name, NodeKind.UNKNOWN_LINK)
            if node.kind == "external":
                return NodeInfo(
                    norm,
                    name,
                    NodeKind.EXTERNAL_LINK,
                    link=LinkTarget("external", node.target, node.filename or "other.h5"),
                )
            link = LinkTarget("soft", node.target)
            if not resolve_links:
                return NodeInfo(norm, name, NodeKind.SOFT_LINK, link=link)
            if hops >= _MAX_SOFT_HOPS:
                return NodeInfo(
                    norm,
                    name,
                    NodeKind.BROKEN_LINK,
                    link=link,
                    broken_reason=(
                        f"The link is part of a loop: following '{node.target}' never reaches "
                        f"an object (HDF5 stops after {_MAX_SOFT_HOPS} links)."
                    ),
                )
            try:
                target = self.info(node.target, hops=hops + 1)
            except TinyH5Error:
                return NodeInfo(
                    norm,
                    name,
                    NodeKind.BROKEN_LINK,
                    link=link,
                    broken_reason=f"'{node.target}' does not exist",
                )
            if target.kind == NodeKind.BROKEN_LINK:  # a chain that never reaches an object
                return NodeInfo(
                    norm, name, NodeKind.BROKEN_LINK, link=link, broken_reason=target.broken_reason
                )
            return dataclasses.replace(
                target,
                path=norm,
                name=name,
                kind=NodeKind.SOFT_LINK,
                link=link,
                target_kind=target.kind,
            )
        address = ObjectAddress(1, self.addr(real))
        if isinstance(node, SGroup | SWide):
            count = self.names(node)
            return NodeInfo(
                norm,
                name,
                NodeKind.GROUP,
                address=address,
                num_attrs=len(node.attrs),
                child_count=count if node.index_type == "creation_order" else None,
                index_type=node.index_type,
            )
        if isinstance(node, SDatatype):
            return NodeInfo(
                norm,
                name,
                NodeKind.DATATYPE,
                address=address,
                num_attrs=len(node.attrs),
                dtype_info=describe_dtype(np.dtype(node.dtype)),
            )
        assert isinstance(node, SDataset)
        dinfo = describe_dtype(np.dtype(node.dtype))
        logical = 0
        if node.shape is not None:
            logical = int(np.prod(node.shape, dtype=object)) * dinfo.size
        grid = None
        if node.chunks is not None and node.shape is not None:
            grid = 1
            for n, c in zip(node.shape, node.chunks, strict=True):
                grid *= -(-n // c)
        return NodeInfo(
            norm,
            name,
            NodeKind.DATASET,
            address=address,
            num_attrs=len(node.attrs),
            shape=node.shape,
            maxshape=node.shape,
            is_empty=node.shape is None,
            dtype_info=dinfo,
            layout=Layout.CHUNKED if node.chunks else Layout.CONTIGUOUS,
            chunks=node.chunks,
            storage_bytes=0
            if node.storage_pending
            else (node.storage if node.storage is not None else logical),
            chunk_grid=grid,
            storage_pending=node.storage_pending,
        )

    def storage(self, path: str) -> int:
        node, _ = self.lookup(path)
        if not isinstance(node, SDataset):
            raise TinyH5Error(f"'{path}' is not a dataset.")
        if node.storage is not None:
            return node.storage
        info = self.info(path)
        return info.logical_bytes

    def attrs(self, path: str) -> Mapping[str, object]:
        node, _ = self.lookup(path)
        return node.attrs if not isinstance(node, SLink | SHard) else {}


# ---------------------------------------------------------------------------------- log
@dataclass
class FakeRequest:
    op: str  #: the BrowsePort method name
    token: int  #: the returned token (0 for methods that return none)
    args: dict[str, Any]


@dataclass
class _Failure:
    op: str
    path: str | None
    error: ErrorInfo
    times: int


@dataclass
class _Scheduled:
    fn: Callable[[], None]
    file_id: int
    key: tuple[object, ...] | None
    dropped: bool = False


@dataclass
class _File:
    file_id: int
    path: str
    norm: str
    synth: _Synth | None
    handle: LocalH5File | None = None
    opened: FileOpened | None = None
    opening: bool = True
    display_name: str = ""


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _basename(path: str) -> str:
    return ntpath.basename(path) if "\\" in path else os.path.basename(path)


def _attr_dtype(value: object) -> DtypeInfo | None:
    try:
        return describe_dtype(np.asarray(value).dtype)
    except Exception:
        return None


def _shape_text(shape: tuple[int, ...] | None) -> str:
    if shape is None:
        return "empty"
    if shape == ():
        return "scalar"
    return fmt_shape(shape)


class FakeBrowse(QObject):
    """BrowsePort fake with BrowseService's signals. Thread: UI."""

    fileOpening = Signal(object)  # noqa: N815
    fileOpened = Signal(object)  # noqa: N815
    fileOpenFailed = Signal(object)  # noqa: N815
    fileClosed = Signal(object)  # noqa: N815
    fileRefreshed = Signal(object)  # noqa: N815
    fileStateChanged = Signal(object)  # noqa: N815
    pageReady = Signal(object)  # noqa: N815
    pageFailed = Signal(object)  # noqa: N815
    badgesReady = Signal(object)  # noqa: N815
    countReady = Signal(object)  # noqa: N815
    inspected = Signal(object)
    attrsReady = Signal(object)  # noqa: N815
    attrPreviewsReady = Signal(object)  # noqa: N815
    attrValueReady = Signal(object)  # noqa: N815
    located = Signal(object)
    requestFailed = Signal(object)  # noqa: N815
    storageSizeReady = Signal(object)  # noqa: N815
    workerStateChanged = Signal(object)  # noqa: N815
    displayNameChanged = Signal(object)  # noqa: N815

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        delay_ms: int | None = 0,
        page_size: int = PAGE_SIZE,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        #: Default delay of every result; ``None`` emits synchronously inside the call.
        self.delay_ms = delay_ms
        #: Per-operation delays (method names), overriding ``delay_ms``.
        self.op_delays: dict[str, int | None] = {}
        self.page_size = page_size
        #: Every call, in order.
        self.requests: list[FakeRequest] = []
        self.worker_state: WorkerState = "ready"
        self._gens = Generations()
        self._token = 0
        self._next_id = 1
        self._files: dict[int, _File] = {}
        self._synthetic: dict[str, tuple[SGroup, bool]] = {}
        self._failures: list[_Failure] = []
        self._scheduled: list[_Scheduled] = []

    # ------------------------------------------------------------------ configuration
    def add_synthetic(
        self, path: str, root: SGroup | Mapping[str, object], *, slow_badges: bool = False
    ) -> None:
        """Serve ``root`` when ``path`` is opened (``slow_badges``: the file is huge_heap)."""
        spec = root if isinstance(root, SGroup) else SGroup(dict(root))
        self._synthetic[_norm_path(path)] = (spec, slow_badges)

    def fail(
        self,
        op: str,
        *,
        path: str | None = None,
        error: ErrorInfo | TinyH5Error | None = None,
        times: int = 1,
    ) -> None:
        """The next ``times`` calls of ``op`` (for ``path``: the file path for open/refresh,
        else the group or object path) fail with ``error`` (default: a CorruptFileError
        record, the "Part of this file is damaged" case)."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeBrowse).",
                hint="Other objects in the file may still be readable.",
                detail="injected failure",
            )
        self._failures.append(_Failure(op, path, error, times))

    def set_worker_state(self, state: WorkerState) -> None:
        """Drive the degraded mode: ``workerStateChanged`` is emitted at once."""
        self.worker_state = state
        self.workerStateChanged.emit(state)

    def set_file_state(
        self,
        file_id: int,
        state: Literal["ok", "changed", "gone", "unreachable"],
        error: ErrorInfo | None = None,
    ) -> None:
        """Emit ``fileStateChanged`` at once (liveness results are scripted by tests)."""
        self.fileStateChanged.emit(FileStateEvent(file_id, state, error))

    def calls(self, op: str) -> list[FakeRequest]:
        """Logged calls of ``op``."""
        return [r for r in self.requests if r.op == op]

    @property
    def pending(self) -> int:
        """Results scheduled but not emitted yet."""
        return sum(1 for s in self._scheduled if not s.dropped)

    def close(self) -> None:
        """End of test: drop scheduled results and close real handles."""
        for scheduled in self._scheduled:
            scheduled.dropped = True
        self._scheduled.clear()
        for rec in self._files.values():
            if rec.handle is not None:
                rec.handle.close()
                rec.handle = None
        self._files.clear()

    # ------------------------------------------------------------------ BrowsePort: files
    def open_file(self, path: str) -> int:
        norm = _norm_path(path)
        for rec in self._files.values():
            if rec.norm == norm:
                self._log("open_file", rec.file_id, path=path)
                if not rec.opening and rec.opened is None:  # its open failed: try again
                    self._reopen(rec)
                return rec.file_id
        file_id = self._next_id
        self._next_id += 1
        spec = self._synthetic.get(norm)
        synth = _Synth(spec[0], slow_badges=spec[1]) if spec is not None else None
        rec = _File(file_id, os.path.abspath(path), norm, synth)
        self._files[file_id] = rec
        self._log("open_file", file_id, path=path)
        self.fileOpening.emit(FileOpening(file_id, rec.path))
        self._later("open_file", file_id, None, lambda: self._finish_open(rec, refresh=False))
        return file_id

    def cancel_open(self, file_id: int) -> None:
        self._log("cancel_open", 0, file_id=file_id)
        rec = self._files.get(file_id)
        if rec is not None and rec.opening:
            self._drop_file(rec)

    def close_file(self, file_id: int) -> None:
        self._log("close_file", 0, file_id=file_id)
        rec = self._files.get(file_id)
        if rec is not None:
            self._drop_file(rec)

    def close_files(self, file_ids: Iterable[int]) -> None:
        """As ``BrowseService.close_files``: ``fileClosed`` for each file in order, then the
        display names of the files that stay."""
        ids = list(dict.fromkeys(file_ids))
        self._log("close_files", 0, file_ids=tuple(ids))
        recs = [self._files[i] for i in ids if i in self._files]
        for rec in recs:
            self._drop_file(rec, update_names=False)
        if recs:
            self._update_display_names()

    def refresh_file(self, file_id: int) -> None:
        self._log("refresh_file", 0, file_id=file_id)
        rec = self._files.get(file_id)
        if rec is None or rec.opening:
            return
        if rec.opened is None:  # a file whose open failed is opened again ("Try Again")
            self._reopen(rec)
            return
        self._later("refresh_file", file_id, None, lambda: self._finish_open(rec, refresh=True))

    def _reopen(self, rec: _File) -> None:
        rec.opening = True
        self.fileOpening.emit(FileOpening(rec.file_id, rec.path))
        self._later("open_file", rec.file_id, None, lambda: self._finish_open(rec, refresh=False))

    def file_path(self, file_id: int) -> str | None:
        rec = self._files.get(file_id)
        return rec.path if rec is not None else None

    def file_info(self, file_id: int) -> FileOpened | None:
        rec = self._files.get(file_id)
        return rec.opened if rec is not None else None

    def check_files(self) -> None:
        self._log("check_files", 0)

    # ------------------------------------------------------------------ BrowsePort: tree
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
        token = self._new_token()
        self._log(
            "request_page",
            token,
            file_id=file_id,
            node_id=node_id,
            gen=gen,
            group=group,
            start=start,
            priority=priority,
        )

        def run() -> None:
            rec = self._live(file_id)
            if rec is None:
                return
            failure = self._injected("request_page", group)
            if failure is not None:
                self.pageFailed.emit(PageFailed(file_id, node_id, gen, start, failure))
                return
            try:
                data = self._page(rec, node_id, gen, group, start)
            except Exception as exc:
                info = error_info(exc, file_path=rec.path, object_path=group)
                self.pageFailed.emit(PageFailed(file_id, node_id, gen, start, info))
                return
            self.pageReady.emit(data)

        self._later("request_page", file_id, ("page", file_id, node_id), run)
        return token

    def cancel_page(self, file_id: int, node_id: int) -> None:
        self._log("cancel_page", 0, file_id=file_id, node_id=node_id)
        self._drop_key(("page", file_id, node_id))

    def request_badges(
        self,
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        rows: Sequence[tuple[int, str, int]],
    ) -> None:
        rows = tuple((int(r), str(n), int(k)) for r, n, k in rows)
        self._log(
            "request_badges",
            0,
            file_id=file_id,
            node_id=node_id,
            gen=gen,
            group=group,
            rows=rows,
        )

        def run() -> None:
            rec = self._live(file_id)
            if rec is None:
                return
            failure = self._injected("request_badges", group)
            if failure is not None:
                errors = dict.fromkeys((r for r, _, _ in rows), failure)
                self.badgesReady.emit(
                    BadgeBatch(
                        file_id,
                        node_id,
                        gen,
                        [r for r, _, _ in rows],
                        ["can't read"] * len(rows),
                        [-1] * len(rows),
                        bytes(k for _, _, k in rows),
                        [-1] * len(rows),
                        errors,
                        [],
                        True,
                    )
                )
                return
            self.badgesReady.emit(self._badges(rec, node_id, gen, group, rows))

        self._later("request_badges", file_id, ("badges", file_id, node_id), run)

    def request_count(self, file_id: int, group: str, hint: GroupHint | None) -> None:
        self._log("request_count", 0, file_id=file_id, group=group, hint=hint)
        new_style = hint is not None and hint.new_style_known

        def run() -> None:
            rec = self._live(file_id)
            if rec is None:
                return
            if not new_style and not self.worker_available():
                self._request_failed(0, ("", 0), "count", file_id, group, WORKER_UNAVAILABLE)
                return
            failure = self._injected("request_count", group)
            if failure is not None:
                self._request_failed(0, ("", 0), "count", file_id, group, failure)
                return
            try:
                if rec.synth is not None:
                    node, _ = rec.synth.lookup(group)
                    count = rec.synth.names(node)
                else:
                    count = count_children(self._handle(rec), group)
            except Exception as exc:
                self._request_failed(0, ("", 0), "count", file_id, group, error_info(exc))
                return
            source: Literal["io", "worker"] = "io" if new_style else "worker"
            self.countReady.emit(GroupCount(file_id, group, count, source))

        self._later("request_count", file_id, ("count", file_id, group), run)

    def cancel_count(self, file_id: int, group: str) -> None:
        self._log("cancel_count", 0, file_id=file_id, group=group)
        self._drop_key(("count", file_id, group))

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
        token = self._new_token()
        self._log(
            "request_storage_size",
            token,
            file_id=file_id,
            path=path,
            view=view,
            node_id=node_id,
            row=row,
            gen=gen,
        )
        view_gen = self._gens.current(view) if view is not None else 0

        def run() -> None:
            rec = self._live(file_id)
            if rec is None or (view is not None and self._gens.current(view) != view_gen):
                return
            fail_view = view if view is not None else ("", 0)
            if not self.worker_available():
                self._request_failed(token, fail_view, "storage", file_id, path, WORKER_UNAVAILABLE)
                return
            failure = self._injected("request_storage_size", path)
            if failure is not None:
                self._request_failed(token, fail_view, "storage", file_id, path, failure)
                return
            try:
                if rec.synth is not None:
                    nbytes = rec.synth.storage(path)
                else:
                    nbytes = storage_size(self._handle(rec), path)
            except Exception as exc:
                self._request_failed(token, fail_view, "storage", file_id, path, error_info(exc))
                return
            self.storageSizeReady.emit(
                StorageSize(
                    file_id,
                    path,
                    nbytes,
                    node_id=node_id,
                    row=row,
                    gen=gen,
                    token=token,
                    view=view if view is not None else ("", 0),
                )
            )

        self._later("request_storage_size", file_id, None, run)
        return token

    # ------------------------------------------------------------------ BrowsePort: objects
    def inspect(self, view: ViewKey, file_id: int, path: str) -> int:
        token = self._new_token()
        self._log("inspect", token, view=view, file_id=file_id, path=path)
        gen = self._gens.current(view)

        def run() -> None:
            rec = self._live(file_id)
            if rec is None or self._gens.current(view) != gen:
                return
            failure = self._injected("inspect", path)
            if failure is not None:
                self._request_failed(token, view, "inspect", file_id, path, failure)
                return
            try:
                info = self._inspect(rec, path)
            except Exception as exc:
                self._request_failed(
                    token,
                    view,
                    "inspect",
                    file_id,
                    path,
                    error_info(exc, file_path=rec.path, object_path=path),
                )
                return
            self.inspected.emit(
                Inspected(token, view, file_id, path, info, measure_graph_bytes(info))
            )

        self._later("inspect", file_id, None, run)
        return token

    def list_attrs(self, view: ViewKey, file_id: int, path: str) -> int:
        token = self._new_token()
        self._log("list_attrs", token, view=view, file_id=file_id, path=path)
        gen = self._gens.current(view)

        def run() -> None:
            rec = self._live(file_id)
            if rec is None or self._gens.current(view) != gen:
                return
            failure = self._injected("list_attrs", path)
            if failure is not None:
                self._request_failed(token, view, "attrs", file_id, path, failure)
                return
            try:
                rows, total = self._attr_rows(rec, path)
            except Exception as exc:
                self._request_failed(
                    token,
                    view,
                    "attrs",
                    file_id,
                    path,
                    error_info(exc, file_path=rec.path, object_path=path),
                )
                return
            attrs = AttrList(token, view, file_id, path, rows, total, measure_graph_bytes(rows))
            self.attrsReady.emit(attrs)
            if rec.synth is None and self.worker_state not in ("unavailable", "stopped"):
                self._attr_previews_later(attrs, gen)

        self._later("list_attrs", file_id, None, run)
        return token

    def _attr_previews_later(self, attrs: AttrList, gen: int) -> None:
        """As BrowseService: the previews of a real file's unread variable-length rows,
        computed as the worker does (``vlen_attr_previews``) and emitted as
        ``attrPreviewsReady`` after the ``attr_previews`` delay (``op_delays``)."""
        if not any(r.vlen and r.truncated and r.error is None for r in attrs.rows):
            return

        def run() -> None:
            rec = self._live(attrs.file_id)
            if rec is None or self._gens.current(attrs.view) != gen:
                return
            if self.worker_state in ("unavailable", "stopped"):
                return
            try:
                previews = {
                    name: (preview, truncated, error)
                    for name, preview, truncated, error in vlen_attr_previews(
                        self._handle(rec), attrs.path
                    )
                }
            except Exception:
                log.debug("attribute previews of %r failed", attrs.path, exc_info=True)
                return
            rows = tuple(
                dataclasses.replace(
                    r,
                    preview=previews[r.name][0],
                    truncated=previews[r.name][1],
                    error=previews[r.name][2],
                )
                if r.name in previews
                else r
                for r in attrs.rows
            )
            self.attrPreviewsReady.emit(
                dataclasses.replace(attrs, rows=rows, nbytes=measure_graph_bytes(rows))
            )

        self._later("attr_previews", attrs.file_id, None, run)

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
        token = self._new_token()
        self._log(
            "read_attr",
            token,
            view=view,
            file_id=file_id,
            path=path,
            name=name,
            vlen=vlen,
            storage_bytes=storage_bytes,
            allow_temporary_budget=allow_temporary_budget,
        )
        gen = self._gens.current(view)

        def run() -> None:
            rec = self._live(file_id)
            if rec is None or self._gens.current(view) != gen:
                return
            failure = self._injected("read_attr", path)
            if failure is not None:
                self._request_failed(token, view, "attr-value", file_id, path, failure)
                return
            try:
                text = self._attr_text(rec, path, name, allow_temporary_budget)
                lease = self.budget.reserve(
                    DECODED_STRINGS, attr_text_nbytes(text), force=allow_temporary_budget > 0
                )
            except Exception as exc:
                self._request_failed(
                    token,
                    view,
                    "attr-value",
                    file_id,
                    path,
                    error_info(exc, file_path=rec.path, object_path=path),
                )
                return
            self.attrValueReady.emit(
                AttrValue(
                    token,
                    view,
                    file_id,
                    path,
                    name,
                    text,
                    len(text) > ATTR_TEXT_MAX,
                    lease.nbytes,
                    lease,
                )
            )

        self._later("read_attr", file_id, None, run)
        return token

    def locate_child(self, file_id: int, group: str, name: str) -> int:
        token = self._new_token()
        self._log("locate_child", token, file_id=file_id, group=group, name=name)

        def run() -> None:
            rec = self._live(file_id)
            if rec is None:
                return
            if not self.worker_available():
                self._request_failed(
                    token, ("nav", 0), "locate", file_id, group, WORKER_UNAVAILABLE
                )
                return
            failure = self._injected("locate_child", group)
            if failure is not None:
                self._request_failed(token, ("nav", 0), "locate", file_id, group, failure)
                return
            try:
                position = self._locate(rec, group, name)
            except Exception as exc:
                self._request_failed(token, ("nav", 0), "locate", file_id, group, error_info(exc))
                return
            self.located.emit(Located(token, file_id, group, name, position))

        self._later("locate_child", file_id, None, run)
        return token

    # ------------------------------------------------------------------ BrowsePort: misc
    def restart_worker(self) -> None:
        self._log("restart_worker", 0)
        self.set_worker_state("ready")

    def worker_available(self) -> bool:
        return self.worker_state not in ("unavailable", "stopped")

    def bump(self, view: ViewKey) -> int:
        self._log("bump", 0, view=view)
        return self._gens.bump(view)

    # ------------------------------------------------------------------ internals
    def _log(self, op: str, token: int, **args: Any) -> None:
        self.requests.append(FakeRequest(op, token, args))

    def _new_token(self) -> int:
        self._token += 1
        return self._token

    def _live(self, file_id: int) -> _File | None:
        return self._files.get(file_id)

    def _injected(self, op: str, path: str | None) -> ErrorInfo | None:
        for failure in self._failures:
            if failure.times <= 0 or failure.op != op:
                continue
            if (
                failure.path is not None
                and path is not None
                and normalize_path(failure.path) != normalize_path(path)
                and _norm_path(failure.path) != _norm_path(path)
            ):
                continue
            failure.times -= 1
            return failure.error
        return None

    def _later(
        self, op: str, file_id: int, key: tuple[object, ...] | None, fn: Callable[[], None]
    ) -> None:
        delay = self.op_delays.get(op, self.delay_ms)
        if delay is None:
            self._safe(fn)
            return
        scheduled = _Scheduled(fn, file_id, key)
        self._scheduled.append(scheduled)
        # A context-free single shot that holds the fake weakly: the fake owns no timer, so a
        # fake freed by a test (or by the cyclic GC) never deletes a timer that is delivering
        # its timeout. A child QTimer whose slot captured the fake crashed in ~QObject when the
        # fake went away inside that slot (wave-2 integration, W2-C's report).
        fake = weakref.ref(self)

        def fire() -> None:
            owner = fake()
            if owner is not None:
                owner._fire(scheduled)

        QTimer.singleShot(max(0, delay), fire)

    def _fire(self, scheduled: _Scheduled) -> None:
        try:
            self._scheduled.remove(scheduled)
        except ValueError:
            return
        if not scheduled.dropped:
            self._safe(scheduled.fn)

    def _safe(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            log.exception("FakeBrowse result failed")

    def _drop_key(self, key: tuple[object, ...]) -> None:
        for scheduled in self._scheduled:
            if scheduled.key == key:
                scheduled.dropped = True

    def _drop_file(self, rec: _File, *, update_names: bool = True) -> None:
        for scheduled in self._scheduled:
            if scheduled.file_id == rec.file_id:
                scheduled.dropped = True
        del self._files[rec.file_id]
        if rec.handle is not None:
            rec.handle.close()
            rec.handle = None
        self.fileClosed.emit(FileClosed(rec.file_id))
        if update_names:
            self._update_display_names()

    def _request_failed(  # noqa: PLR0917
        self, token: int, view: ViewKey, op: str, file_id: int, path: str, error: ErrorInfo
    ) -> None:
        self.requestFailed.emit(RequestFailed(token, view, op, file_id, path, error))

    def _handle(self, rec: _File) -> LocalH5File:
        if rec.handle is None:
            handle = LocalH5File(rec.path, self.budget)
            handle.open()
            rec.handle = handle
        return rec.handle

    # -- open / refresh
    def _finish_open(self, rec: _File, *, refresh: bool) -> None:
        if self._files.get(rec.file_id) is not rec:
            return  # closed or cancelled meanwhile
        failure = self._injected("refresh_file" if refresh else "open_file", rec.path)
        try:
            if failure is not None:
                raise _Injected(failure)
            if refresh and rec.handle is not None:
                rec.handle.close()
                rec.handle = None
            opened = self._opened(rec)
        except Exception as exc:
            info = exc.error if isinstance(exc, _Injected) else error_info(exc, file_path=rec.path)
            if refresh:
                self.fileOpenFailed.emit(FileOpenFailed(rec.file_id, rec.path, info))
                return
            rec.opening = False
            if rec.handle is not None:
                rec.handle.close()
                rec.handle = None
            self.fileOpenFailed.emit(FileOpenFailed(rec.file_id, rec.path, info))
            return
        rec.opening = False
        rec.opened = opened
        self._update_display_names(exclude=rec.file_id)
        opened = rec.opened  # with the disambiguated display name
        if refresh:
            self.fileRefreshed.emit(opened)
        else:
            self.fileOpened.emit(opened)

    def _opened(self, rec: _File) -> FileOpened:
        page_size = self.page_size
        if rec.synth is not None:
            synth = rec.synth
            root = synth.info("/")
            names, kinds, addrs, exhausted = synth.page("/", 0, page_size)
            page = self._page_data(
                rec, 0, 0, 0, names, kinds, addrs, exhausted, synth.index_type("/")
            )
            return FileOpened(
                rec.file_id,
                rec.path,
                _basename(rec.path),
                0,
                f"synthetic-{rec.file_id}",
                (0, 0, rec.file_id, 0),
                None,
                False,
                False,
                True,
                root,
                page,
            )
        handle = self._handle(rec)
        key = handle.key
        root = inspect_node(handle, "/")
        entries = child_entries(handle, "/", 0, page_size)
        page = self._page_data(
            rec,
            0,
            0,
            0,
            entries.names,
            entries.kinds,
            list(entries.addrs),
            entries.exhausted,
            entries.index_type,
        )
        return FileOpened(
            rec.file_id,
            rec.path,
            _basename(rec.path),
            key.size,
            key.digest(),
            (key.size, key.mtime_ns, key.inode, key.dev),
            handle.notice,
            handle.is_swmr,
            handle.swmr_capable,
            handle.locking,
            root,
            page,
        )

    def _update_display_names(self, *, exclude: int | None = None) -> None:
        """Recompute display names (basename, plus parent folders when basenames collide);
        emits ``displayNameChanged`` for shown files (other than ``exclude``) whose name
        changed."""
        groups: dict[str, list[_File]] = {}
        for rec in self._files.values():
            groups.setdefault(os.path.normcase(_basename(rec.path)), []).append(rec)
        for members in groups.values():
            names = _disambiguate([m.path for m in members])
            for rec, name in zip(members, names, strict=True):
                shown = rec.opened is not None and rec.file_id != exclude
                if rec.opened is not None and rec.opened.display_name != name:
                    rec.opened = dataclasses.replace(rec.opened, display_name=name)
                if rec.display_name != name:
                    rec.display_name = name
                    if shown:
                        self.displayNameChanged.emit((rec.file_id, name))

    # -- pages, badges, objects
    def _page_data(  # noqa: PLR0917
        self,
        rec: _File,
        node_id: int,
        gen: int,
        start: int,
        names: list[str],
        kinds: bytes,
        addrs: list[int],
        exhausted: bool,
        index_type: IndexKind,
    ) -> PageData:
        arr = array.array("q", addrs)
        return PageData(
            file_id=rec.file_id,
            node_id=node_id,
            gen=gen,
            start=start,
            names=names,
            kinds=kinds,
            addrs=arr,
            exhausted=exhausted,
            index_type=index_type,
            source="io",
            elapsed_ms=0.0,
            nbytes=entries_nbytes(names, kinds, arr.itemsize),
            slow_badges=rec.synth.slow_badges if rec.synth is not None else False,
        )

    def _page(self, rec: _File, node_id: int, gen: int, group: str, start: int) -> PageData:
        if rec.synth is not None:
            names, kinds, addrs, exhausted = rec.synth.page(group, start, self.page_size)
            return self._page_data(
                rec,
                node_id,
                gen,
                start,
                names,
                kinds,
                addrs,
                exhausted,
                rec.synth.index_type(group),
            )
        entries = child_entries(self._handle(rec), group, start, self.page_size)
        return self._page_data(
            rec,
            node_id,
            gen,
            start,
            entries.names,
            entries.kinds,
            list(entries.addrs),
            entries.exhausted,
            entries.index_type,
        )

    def _badges(
        self,
        rec: _File,
        node_id: int,
        gen: int,
        group: str,
        rows: tuple[tuple[int, str, int], ...],
    ) -> BadgeBatch:
        out_rows: list[int]
        badges: list[str]
        sizes: list[int]
        kinds: bytes
        counts: list[int]
        errors: dict[int, ErrorInfo]
        pending: list[int]
        if rec.synth is None:
            out_rows, badges, sizes, kinds, counts, errors, pending = fake_badge_rows(
                self._handle(rec), group, rows
            )
        else:
            out_rows, badges, sizes, counts, pending = [], [], [], [], []
            kinds_b = bytearray()
            errors = {}
            for row, name, kind in rows:
                path = posixpath.join(group, name)
                out_rows.append(row)
                try:
                    info = rec.synth.info(path, resolve_links=kind != Kind.EXTERNAL)
                except TinyH5Error as exc:
                    errors[row] = error_info(exc)
                    badges.append("can't read")
                    sizes.append(-1)
                    kinds_b.append(kind)
                    counts.append(-1)
                    continue
                badges.append(info.badge)
                if info.kind is NodeKind.DATASET:
                    sizes.append(-1 if info.storage_pending else info.storage_bytes)
                    if info.storage_pending:
                        pending.append(row)
                else:
                    sizes.append(-1)
                kinds_b.append(int(_KIND_OF[info.kind]))
                counts.append(info.child_count if info.child_count is not None else -1)
            kinds = bytes(kinds_b)
        # per-row injected failures
        for i, (row, name, _) in enumerate(rows):
            failure = self._injected_row(posixpath.join(group, name))
            if failure is not None:
                errors[row] = failure
                badges[i] = "can't read"
                sizes[i] = -1
                counts[i] = -1
        return BadgeBatch(
            rec.file_id,
            node_id,
            gen,
            out_rows,
            badges,
            sizes,
            kinds,
            counts,
            errors,
            pending,
            True,
        )

    def _injected_row(self, path: str) -> ErrorInfo | None:
        if not any(f.op == "badge_row" and f.times > 0 for f in self._failures):
            return None
        return self._injected("badge_row", path)

    def _inspect(self, rec: _File, path: str) -> NodeInfo:
        if rec.synth is not None:
            info = rec.synth.info(path, resolve_links=False)
            if info.kind is NodeKind.SOFT_LINK:
                info = rec.synth.info(path, resolve_links=True)
            return info
        handle = self._handle(rec)
        info = inspect_node(
            handle,
            path,
            resolve_links=False,
            storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS,
        )
        if info.kind in (NodeKind.SOFT_LINK, NodeKind.EXTERNAL_LINK):
            info = inspect_node(
                handle,
                path,
                resolve_links=True,
                storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS,
            )
        elif info.kind is NodeKind.GROUP and info.index_type == "creation_order":
            info = dataclasses.replace(info, child_count=count_children(handle, path))
        return info

    def _attr_rows(self, rec: _File, path: str) -> tuple[tuple[AttrRow, ...], int]:
        if rec.synth is not None:
            rows: list[AttrRow] = []
            for name, raw in rec.synth.attrs(path).items():
                attr = raw if isinstance(raw, SAttr) else SAttr(raw)
                dtype = _attr_dtype(attr.value)
                shape = np.asarray(attr.value).shape if attr.value is not None else None
                preview = (
                    ""
                    if attr.truncated or attr.error is not None
                    else format_value(attr.value, dtype, max_chars=PREVIEW_CHARS)
                )
                nbytes = int(np.asarray(attr.value).nbytes) if attr.value is not None else 0
                rows.append(
                    AttrRow(
                        name,
                        dtype.short if dtype is not None else "",
                        _shape_text(shape),
                        preview,
                        nbytes,
                        attr.truncated,
                        attr.error,
                        attr.vlen,
                    )
                )
            return tuple(rows), len(rows)
        handle = self._handle(rec)
        infos = list_attrs(handle, path, read_vlen=False)  # as the I/O job: vlen left unread
        total = inspect_node(handle, path).num_attrs
        out: list[AttrRow] = []
        for a in infos:
            preview = ""
            if a.error is None and not a.truncated and a.value is not None:
                preview = format_value(a.value, a.dtype, max_chars=PREVIEW_CHARS)
            out.append(
                AttrRow(
                    a.name,
                    a.dtype.short if a.dtype is not None else "",
                    _shape_text(a.shape),
                    preview,
                    a.storage_bytes,
                    a.truncated,
                    a.error,
                    bool(a.dtype is not None and a.dtype.has_vlen),
                )
            )
        return tuple(out), max(total, len(out))

    def _attr_text(self, rec: _File, path: str, name: str, allowance: int) -> str:
        if rec.synth is not None:
            attrs = rec.synth.attrs(path)
            if name not in attrs:
                raise ObjectNotFoundError(f"{path}@{name}")
            raw = attrs[name]
            value = raw.value if isinstance(raw, SAttr) else raw
            need = int(np.asarray(value).nbytes) if value is not None else 0
            available = self.budget.available(DECODED_STRINGS, borrow=True) + allowance
            if need > available:
                raise BudgetExceededError(need, available, account=DECODED_STRINGS)
            return format_value(value, _attr_dtype(value), max_chars=ATTR_TEXT_MAX)
        handle = self._handle(rec)
        dtype = next(
            (
                a.dtype
                for a in list_attrs(handle, path, value_limit=0, total_limit=0)
                if a.name == name
            ),
            None,
        )
        with read_attr(handle, path, name, self.budget, allow_temporary_budget=allowance) as attr:
            return format_value(attr.value, dtype, max_chars=ATTR_TEXT_MAX)

    def _locate(self, rec: _File, group: str, name: str) -> int | None:
        if rec.synth is None:
            return locate_child(self._handle(rec), group, name)
        node, _ = rec.synth.lookup(group)
        if isinstance(node, SWide):
            digits = name[len(node.prefix) :]
            if name.startswith(node.prefix) and digits.isdigit() and len(digits) == node.width:
                index = int(digits)
                return index if index < node.count else None
            return None
        if isinstance(node, SGroup):
            for i, child in enumerate(node.children):
                if child == name:
                    return i
        return None


class _Injected(Exception):
    def __init__(self, error: ErrorInfo) -> None:
        super().__init__(error.user_message)
        self.error = error


_KIND_OF: dict[NodeKind, Kind] = {
    NodeKind.GROUP: Kind.GROUP,
    NodeKind.DATASET: Kind.DATASET,
    NodeKind.DATATYPE: Kind.DATATYPE,
    NodeKind.SOFT_LINK: Kind.SOFT,
    NodeKind.EXTERNAL_LINK: Kind.EXTERNAL,
    NodeKind.BROKEN_LINK: Kind.BROKEN,
    NodeKind.UNKNOWN_LINK: Kind.USER_LINK,
}


def _disambiguate(paths: list[str]) -> list[str]:
    """Display names for files sharing one basename (contract 4.4): ``"{basename} —
    {parent folder}"``, adding parent components (at most 3, then the full folder) until the
    names differ. A single path keeps its basename."""
    if len(paths) <= 1:
        return [_basename(p) for p in paths]
    folders = [ntpath.dirname(p) if "\\" in p else os.path.dirname(p) for p in paths]
    parts = [[c for c in f.replace("\\", "/").split("/") if c] for f in folders]
    for depth in (1, 2, 3):
        suffixes = ["/".join(p[-depth:]) for p in parts]
        if len({os.path.normcase(s) for s in suffixes}) == len(suffixes):
            return [f"{_basename(p)} — {s}" for p, s in zip(paths, suffixes, strict=True)]
    return [f"{_basename(p)} — {f}" for p, f in zip(paths, folders, strict=True)]

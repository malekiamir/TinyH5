"""Payload records that cross threads and processes (Qt-free).

Everything here holds plain values only (strings, numbers, ``bytes``, ``array.array``,
core's frozen records such as :class:`~tinyh5.core.nodeinfo.NodeInfo`, :class:`ErrorInfo`),
never an h5py object, a file handle or an exception, so a value can be emitted to the UI
thread, pickled to or from the worker, kept in a cache and dropped anywhere (contract 3.3).
"""

from __future__ import annotations

import array
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, Protocol

from tinyh5.core.budget import BudgetLease
from tinyh5.core.nodeinfo import NodeInfo
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.requests import ViewKey

__all__ = [
    "AttrList",
    "AttrRow",
    "AttrValue",
    "BadgeBatch",
    "FileClosed",
    "FileOpenFailed",
    "FileOpened",
    "FileOpening",
    "FileState",
    "FileStateEvent",
    "GroupCount",
    "GroupHint",
    "GroupStats",
    "GroupStatsSource",
    "IndexKind",
    "Inspected",
    "Kind",
    "Located",
    "PageData",
    "PageFailed",
    "RequestFailed",
    "StorageSize",
    "TaskInfo",
]

type IndexKind = Literal["name", "creation_order"]
type FileState = Literal["ok", "changed", "gone", "unreachable"]


class Kind(IntEnum):
    """Row kind, stored as uint8 in the tree's columnar store. Values 0-5 and 7 equal core's
    ``ENTRY_*`` constants (``tinyh5.core.nodeinfo``), so a page's ``kinds`` bytes are used
    as they come."""

    UNKNOWN = 0
    GROUP = 1
    DATASET = 2
    DATATYPE = 3
    SOFT = 4
    EXTERNAL = 5
    BROKEN = 6
    USER_LINK = 7
    CYCLE = 8
    FILE = 9
    FILE_ERROR = 10
    FILE_OPENING = 11
    MORE_BEFORE = 12
    MORE_AFTER = 13


@dataclass(frozen=True, slots=True)
class GroupHint:
    index_type: IndexKind

    @property
    def new_style_known(self) -> bool:
        """Creation order is tracked and indexed: counting is cheap (0.13-0.19 ms) [G8]."""
        return self.index_type == "creation_order"


@dataclass(frozen=True, slots=True, eq=False)
class PageData:
    file_id: int
    node_id: int
    gen: int
    start: int
    names: list[str]
    kinds: bytes
    addrs: array.array[int]
    exhausted: bool
    index_type: IndexKind
    source: Literal["io", "worker"]
    elapsed_ms: float
    nbytes: int  #: producer-computed footprint of names/kinds/addrs/sizes (contract 3.6)
    slow_badges: bool = False  #: the file is huge_heap (7.1): badges go to the worker


@dataclass(frozen=True, slots=True)
class PageFailed:
    file_id: int
    node_id: int
    gen: int
    start: int
    error: ErrorInfo


@dataclass(frozen=True, slots=True, eq=False)
class BadgeBatch:
    file_id: int
    node_id: int
    gen: int
    rows: list[int]
    badges: list[str]
    sizes: list[int]  #: -1: unknown or not applicable
    kinds: bytes  #: refined kind per row (SOFT -> BROKEN etc.)
    counts: list[int]  #: child count for group rows when known cheaply, else -1
    errors: dict[int, ErrorInfo]  #: row -> error (badge "can't read")
    size_pending: list[int]  #: dataset rows whose size needs the worker [C1]
    final: bool  #: False for partial (continued) batches


@dataclass(frozen=True, slots=True)
class GroupCount:
    file_id: int
    path: str
    count: int
    source: Literal["page", "io", "worker"]


@dataclass(frozen=True, slots=True)
class StorageSize:
    """A dataset's storage size computed by the worker (``WOp.STORAGE_SIZE``)."""

    file_id: int
    path: str
    nbytes: int
    node_id: int = -1  #: tree rows
    row: int = -1
    gen: int = -1
    token: int = 0  #: inspector / summary requests
    view: ViewKey = ("", 0)


@dataclass(frozen=True, slots=True)
class FileOpening:
    file_id: int
    path: str


@dataclass(frozen=True, slots=True, eq=False)
class FileOpened:
    """A file opened (or refreshed). ``display_name`` is the basename when produced on the
    I/O thread; BrowseService replaces it with the disambiguated name before emitting."""

    file_id: int
    path: str
    display_name: str
    size_bytes: int
    key_digest: str
    file_key: tuple[int, int, int, int]  #: (size, mtime_ns, inode, dev)
    notice: str | None
    is_swmr: bool
    swmr_capable: bool
    locking: bool
    root: NodeInfo
    root_page: PageData


@dataclass(frozen=True, slots=True)
class FileOpenFailed:
    file_id: int
    path: str
    error: ErrorInfo


@dataclass(frozen=True, slots=True)
class FileClosed:
    file_id: int


@dataclass(frozen=True, slots=True)
class FileStateEvent:
    file_id: int
    state: FileState
    error: ErrorInfo | None


@dataclass(frozen=True, slots=True, eq=False)
class Inspected:
    token: int
    view: ViewKey
    file_id: int
    path: str
    info: NodeInfo
    nbytes: int
    #: e.g. the external target was not checked: its storage did not answer within 1 s
    note: str | None = None


@dataclass(frozen=True, slots=True)
class AttrRow:
    name: str
    dtype: str
    shape: str
    preview: str  #: at most 200 characters, one line
    storage_bytes: int
    truncated: bool
    error: str | None
    vlen: bool  #: DtypeInfo.has_vlen: "Show more" goes to the worker


@dataclass(frozen=True, slots=True)
class AttrList:
    token: int
    view: ViewKey
    file_id: int
    path: str
    rows: tuple[AttrRow, ...]
    total: int  #: NodeInfo.num_attrs
    nbytes: int  #: measured by the producer (contract 3.6)


@dataclass(frozen=True, slots=True, eq=False)
class AttrValue:
    """A full attribute value as text. ``lease`` holds ``nbytes`` bytes in ``decoded_strings``
    (``io_context.attr_text_nbytes``: the text and what the popup's editor holds for it) until
    :meth:`release` (the popup releases it when closed)."""

    token: int
    view: ViewKey
    file_id: int
    path: str
    name: str
    text: str
    clipped: bool
    nbytes: int
    lease: BudgetLease

    def release(self) -> None:
        """Return the reserved bytes to the budget. Idempotent."""
        self.lease.release()


@dataclass(frozen=True, slots=True)
class Located:
    token: int
    file_id: int
    group: str
    name: str
    position: int | None  #: None: no such child


@dataclass(frozen=True, slots=True)
class RequestFailed:
    token: int
    view: ViewKey
    op: str  #: "inspect", "attrs", "attr-value", "locate", "count", "storage"
    file_id: int
    path: str
    error: ErrorInfo


@dataclass(frozen=True, slots=True)
class TaskInfo:
    task_id: int
    label: str
    started_ns: int  #: time.monotonic_ns() when the task was added
    cancellable: bool
    #: Share done, 0..1, when the task reports it (``TaskRegistry.set_progress``), else None.
    progress: float | None = None


@dataclass(frozen=True, slots=True)
class GroupStats:
    """What the tree knows about a group without I/O (for the center summary)."""

    loaded: int
    base: int
    total: int | None
    exhausted: bool
    groups: int
    datasets: int
    links: int
    others: int
    #: the tree can expand the group's row (False for a hard-link cycle row, which shows an
    #: ancestor that is already expanded above it)
    expandable: bool = True
    #: the group's row is expanded now
    expanded: bool = False


class GroupStatsSource(Protocol):
    """Implemented by ``FlatTreeModel`` and by test stubs."""

    def group_stats(self, file_id: int, path: str) -> GroupStats | None: ...

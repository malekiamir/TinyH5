"""The object tree as a flattened lazy table (contract 4.6). UI thread only.

Flat rows are the *visible* rows in depth-first order: an invisible root holds one row per
open file, a file row's node is the file's ``/`` group, and every group that was expanded once
has an :class:`FNode` with its links in columnar form (names list, kinds bytearray, addresses and
sizes in ``array('q')``). A ``QTableView`` shows it; ``QTreeView`` relayouts every visible row
per insert (280 ms at 100k rows, 2.7 s at 1M [T2][T3]), the flat table keeps a 1,000-row insert
at 2.8 ms from 18k to 2.03M rows [T4].

Structure
    ``vis`` is the number of rows shown below a node when it is expanded: an optional
    MORE_BEFORE row (``base > 0``), its link rows, an optional MORE_AFTER row and the ``vis`` of
    every expanded child. A flat row maps to ``(node, local row)`` by bisecting prefix sums of
    the expanded children per level, with a successor cache that makes the sequential lookups of
    a paint O(1). Local row ``-1`` is the MORE_BEFORE row and ``len(names)`` the MORE_AFTER row.
    Expanding is one insert of ``vis`` rows, collapsing one removal, a page one insert at the
    node's tail. Every walk is iterative (recursion failed at depth 1,025 [T12]).

Fetch policy
    ``canFetchMore()`` is ``False`` [T10]. A node's first page is requested when it is expanded
    (VISIBLE); later pages when its last loaded row is inside the range the view reports through
    :meth:`FlatTreeModel.rows_painted` (PREFETCH), at most one page in flight per node. ``data()``
    has no side effect: Qt's type-ahead and accessibility read rows that are never painted [C6].
    Badges and sizes are requested only for painted rows, batched per node after a debounce
    (80 ms while scrolling, 0 ms otherwise, 300 ms for files whose local heap does not fit the
    metadata cache) [T13].

Memory
    Every page grows its node's lease in ``decoded_strings`` by the producer-measured
    ``PageData.nbytes`` plus :data:`ROW_OVERHEAD_BYTES` per row, never with ``borrow`` [C4]; a
    refused growth stops paging that node and shows the "Memory budget reached" row. Badge strings
    live in an LRU of :data:`BADGE_LRU` entries charged per entry [C5]; a row's badge error
    (an ``ErrorInfo`` with its traceback text) is part of its entry, charged and evicted with it.

Windows
    A node holds at most :data:`NODE_ROW_CAP` rows; "Show links N-M" rows move the window
    (:meth:`FlatTreeModel.rebase`).
"""

from __future__ import annotations

import array
import bisect
import contextlib
import functools
import logging
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    QTimer,
    Signal,
)

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.core.util import fmt_bytes, measure_graph_bytes
from tinyh5.services.badges import pandas_badge
from tinyh5.services.describe import display_text, kind_word
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.page_cost import PAGE_SIZE as _SERVICE_PAGE_SIZE
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.ports import BrowsePort, WorkerState
from tinyh5.services.requests import Priority
from tinyh5.services.types import (
    BadgeBatch,
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    FileStateEvent,
    GroupCount,
    GroupHint,
    GroupStats,
    Kind,
    PageData,
    PageFailed,
    RequestFailed,
    StorageSize,
)
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.tokens import Space

if TYPE_CHECKING:
    from tinyh5.ui.tree.filter import FilterResult

__all__ = [
    "BADGE_DEBOUNCE_IDLE_MS",
    "BADGE_DEBOUNCE_SCROLL_MS",
    "BADGE_DEBOUNCE_SLOW_MS",
    "BADGE_ENTRY_OVERHEAD",
    "BADGE_LRU",
    "BADGE_ROLE",
    "COUNT_PAINT_MS",
    "ERROR_ROLE",
    "FILE_ROLE",
    "INDENT_PX",
    "KIND_ROLE",
    "LEVEL_ROLE",
    "LOADING_DELAY_MS",
    "LOCAL_ROW_BYTES",
    "MATCH_ROLE",
    "MAX_COUNTS_OUTSTANDING",
    "MAX_INDENT_LEVELS",
    "NODE_ROW_CAP",
    "OPEN_SLOW_MS",
    "PAGE_SIZE",
    "PATH_ROLE",
    "REF_ROLE",
    "ROW_OVERHEAD_BYTES",
    "SIZE_NONE",
    "SIZE_PENDING",
    "SIZE_ROLE",
    "STATE_ROLE",
    "FNode",
    "FlatTreeModel",
    "PaintInfo",
    "RowRef",
    "RowState",
    "connect_browse",
]

log = logging.getLogger(__name__)

#: The clock of the model's delays and debounces (seconds). The delays are lower bounds (the
#: LOADING state after LOADING_DELAY_MS, the slow-open badge after OPEN_SLOW_MS), so it must be
#: finer than they are: Python 3.12's ``time.monotonic`` steps by 15.6 ms on Windows.
_now: Final = time.perf_counter

# ------------------------------------------------------------------------------- constants
#: Links per I/O-thread page (``services.page_cost.PAGE_SIZE``).
PAGE_SIZE: Final = _SERVICE_PAGE_SIZE
#: Rows per window of one group [T8]. Read at call time (tests patch it to 2,000).
NODE_ROW_CAP = 100_000
#: Lease bytes per row for the node's bookkeeping, on top of ``PageData.nbytes`` (3.6).
ROW_OVERHEAD_BYTES: Final = 16
#: Lease bytes per row of a node's name -> row dict, built on first ``local_row`` [C5].
LOCAL_ROW_BYTES: Final = 70
#: Lease bytes per badge LRU entry on top of ``sys.getsizeof(badge)``: the ``(node_id, row)`` key
#: tuple (56 B), its row int (28 B above 256) and the ordered dict's slot. Measured with
#: tracemalloc through ``on_badges`` (CPython 3.12, macOS arm64): 235 B per entry for a fresh
#: LRU of 20,000 and 278-284 B once it has churned, of which 73 B are the badge string ('·' and
#: '×' are Latin-1, so badges are 1-byte strings): 212 B of overhead (review mem-7; [C5]'s
#: 120 B undercounted a full LRU by 20-32 %).
BADGE_ENTRY_OVERHEAD: Final = 216
#: Badge strings kept (``(node_id, row) -> str``). Read at call time.
BADGE_LRU = 20_000
#: Badges of visible rows kept outside the budget when ``decoded_strings`` cannot hold even one
#: more entry (about 62 KB at most): visible rows still show their badge instead of a skeleton
#: that would be requested again on every paint.
BADGE_OVERFLOW: Final = 256
#: Badge request debounce while the vertical scroll position changed in the last
#: :data:`SCROLL_RECENT_MS`, when idle, and for ``slow_badges`` files [T13].
BADGE_DEBOUNCE_SCROLL_MS = 80
BADGE_DEBOUNCE_IDLE_MS = 0
BADGE_DEBOUNCE_SLOW_MS = 300
SCROLL_RECENT_MS: Final = 150
#: A badge request older than this whose rows are still painted without an answer is sent
#: again (a dropped batch must not leave skeletons forever).
BADGE_RESEND_S: Final = 10.0
#: A collapsed group row must stay painted this long before its count goes to the worker.
COUNT_PAINT_MS = 300
MAX_COUNTS_OUTSTANDING = 20
#: Indentation clamp [T12]: deeper rows draw their depth number instead.
MAX_INDENT_LEVELS: Final = 24
INDENT_PX: Final = Space.S2
#: A pending first page shows the LOADING state only after this delay (ms).
LOADING_DELAY_MS = 120
#: An opening file's badge reads "Still opening (slow storage)…" after this delay (ms).
OPEN_SLOW_MS = 2_000

#: ``sizes`` value of a row whose size is not applicable or could not be computed.
SIZE_NONE: Final = -1
#: ``sizes`` value (and SIZE_ROLE) of a row whose size is still coming: a skeleton is painted.
SIZE_PENDING: Final = -2

_UR: Final = int(Qt.ItemDataRole.UserRole)
KIND_ROLE: Final = _UR + 1
STATE_ROLE: Final = _UR + 2
LEVEL_ROLE: Final = _UR + 3
BADGE_ROLE: Final = _UR + 4
SIZE_ROLE: Final = _UR + 5
#: The row's HDF5 path. Through ``index.data()`` it crosses Qt as a QString, which cannot hold
#: the lone surrogates of undecodable name bytes; navigation uses REF_ROLE / ``ref_at()``,
#: whose RowRef keeps the exact path.
PATH_ROLE: Final = _UR + 6
FILE_ROLE: Final = _UR + 7
MATCH_ROLE: Final = _UR + 8
ERROR_ROLE: Final = _UR + 9
REF_ROLE: Final = _UR + 10

_DISPLAY: Final = int(Qt.ItemDataRole.DisplayRole)
_TOOLTIP: Final = int(Qt.ItemDataRole.ToolTipRole)
_ACCESS_TEXT: Final = int(Qt.ItemDataRole.AccessibleTextRole)
_ACCESS_DESC: Final = int(Qt.ItemDataRole.AccessibleDescriptionRole)

HEADERS: Final = ("Name", "Type", "Size")

_COUNT_NONE: Final = 0
_COUNT_REQUESTED: Final = 1
_COUNT_FAILED: Final = 2
_COUNT_UNAVAILABLE: Final = 3

_MORE: Final = frozenset({int(Kind.MORE_BEFORE), int(Kind.MORE_AFTER)})
_FILE_KINDS: Final = frozenset({int(Kind.FILE), int(Kind.FILE_OPENING), int(Kind.FILE_ERROR)})
_LINK_KINDS: Final = frozenset(
    {int(Kind.SOFT), int(Kind.EXTERNAL), int(Kind.BROKEN), int(Kind.USER_LINK)}
)
#: Row kinds a badge batch may refine (core's view of the object wins); GROUP rows are refined
#: only while no node exists for them.
_REFINABLE: Final = frozenset(
    {
        int(Kind.UNKNOWN),
        int(Kind.DATASET),
        int(Kind.DATATYPE),
        int(Kind.SOFT),
        int(Kind.EXTERNAL),
        int(Kind.BROKEN),
        int(Kind.USER_LINK),
    }
)
#: Kinds a page or a badge batch may carry (core ENTRY_* values and BROKEN).
_ENTRY_KINDS: Final = frozenset(range(8))
_WORKER_UNAVAILABLE: Final = "WorkerUnavailable"
#: Size-cell tooltip of a dataset whose size needs the worker while it is unavailable (3.5).
_SIZE_UNAVAILABLE_NOTE: Final = "Not computed (background worker stopped)"
_UNAVAILABLE_STATES: Final = frozenset({"unavailable", "stopped"})


class RowState(IntEnum):
    LEAF = 0
    COLLAPSED = 1
    EXPANDED = 2
    LOADING = 3
    EMPTY = 4
    ERROR = 5
    CYCLE = 6
    ACTION = 7


@dataclass(frozen=True, slots=True)
class RowRef:
    """A tree row by identity. ``node_id`` is the node holding the row (for a file row: the id
    of the file's ``/`` node) and ``row`` its local index there (-1 for file rows and
    MORE_BEFORE rows, ``len(names)`` for MORE_AFTER rows)."""

    file_id: int
    path: str
    kind: Kind
    node_id: int
    row: int


class PaintInfo(NamedTuple):
    """Everything the delegate paints for one flat row, in one call (UI thread)."""

    kind: int
    state: int
    level: int
    text: str
    badge: str | None  #: None: skeleton
    size: int  #: >= 0 bytes, SIZE_NONE, or SIZE_PENDING (skeleton)
    match: tuple[int, int] | None
    #: the badge carries the warning icon: the row's badge failed ("can't read"), or its file
    #: changed on disk or is not responding (7.5)
    warning: bool
    #: the badge carries the error icon: the row's file was deleted or moved (7.5)
    error_icon: bool = False


class FNode:
    """One file root or one group expanded at least once (UI thread)."""

    __slots__ = (
        "_cum",
        "_path",
        "_starts",
        "addr",
        "addrs",
        "base",
        "budget_stopped",
        "children",
        "count_failed",
        "count_state",
        "counts",
        "cycles",
        "dirty",
        "error",
        "exhausted",
        "exp_rows",
        "expanded",
        "file_id",
        "gen",
        "hint",
        "id",
        "index",
        "index_bytes",
        "inflight",
        "kinds",
        "lease",
        "level",
        "loading_visible",
        "names",
        "parent",
        "pending",
        "pending_since",
        "post",
        "pre",
        "row",
        "size_notes",
        "sizes",
        "total",
        "vis",
    )

    def __init__(  # noqa: PLR0917  (a hot constructor: positional on purpose)
        self, nid: int, parent: FNode | None, row: int, addr: int, level: int, file_id: int
    ) -> None:
        self.id = nid
        self.parent = parent
        self.row = row  #: local row in the parent (file index for file roots)
        self.addr = addr  #: object address (-1 unknown)
        self.level = level  #: 0 for file roots; rows of a node are at level + 1
        self.file_id = file_id
        self.names: list[str] = []
        self.kinds = bytearray()
        self.addrs: array.array[int] = array.array("q")
        self.sizes: array.array[int] = array.array("q")
        self.children: dict[int, FNode] = {}
        self.expanded = False
        self.exp_rows: list[int] = []
        self.vis = 0
        self._starts: list[int] = []
        self._cum: list[int] = [0]
        self.dirty = False
        self.base = 0  #: absolute link index of names[0]
        self.total: int | None = None  #: link count when known
        self.hint: GroupHint | None = None
        self.pending = False
        self.exhausted = False
        self.gen = 0
        self.inflight: tuple[int, int] | None = None
        self.error: ErrorInfo | None = None
        self.lease: BudgetLease | None = None
        self.pre = 0  #: 1 when a MORE_BEFORE row is shown
        self.post = 0  #: 1 when a MORE_AFTER row is shown
        self.budget_stopped = False
        self.loading_visible = False
        self.pending_since = 0.0
        self.counts: dict[int, int] = {}  #: child counts of collapsed group rows
        self.count_failed: dict[int, int] = {}  #: row -> _COUNT_FAILED / _COUNT_UNAVAILABLE
        self.count_state = _COUNT_NONE  #: this node's own count request
        self.cycles: dict[int, str] = {}  #: cycle rows -> path of the ancestor they repeat
        self.size_notes: dict[int, str] = {}  #: rows whose size could not be computed
        self.index: dict[str, int] | None = None  #: name -> local row (local_row)
        self.index_bytes = 0
        self._path: str | None = None

    def path(self) -> str:
        """The group's HDF5 path (``"/"`` for a file root); iterative, cached."""
        cached = self._path
        if cached is not None:
            return cached
        parts: list[str] = []
        node: FNode = self
        while node.level > 0 and node.parent is not None:
            parent = node.parent
            parts.append(parent.names[node.row])
            node = parent
        parts.reverse()
        self._path = "/" + "/".join(parts)
        return self._path

    def ensure(self) -> None:
        """Rebuild the prefix sums over expanded children if they changed."""
        if not self.dirty:
            return
        cum = [0]
        starts: list[int] = []
        children = self.children
        total = 0
        for r in self.exp_rows:
            starts.append(r + total)
            total += children[r].vis
            cum.append(total)
        self._cum = cum
        self._starts = starts
        self.dirty = False

    def __repr__(self) -> str:
        return (
            f"FNode(id={self.id}, file={self.file_id}, path={self.path()!r}, "
            f"rows={len(self.names)})"
        )


@dataclass(slots=True)
class _FileRec:
    file_id: int
    path: str
    display_name: str
    node: FNode
    kind: Kind = Kind.FILE_OPENING
    opened: FileOpened | None = None
    error: ErrorInfo | None = None
    opening_since: float = 0.0
    slow_open: bool = False
    state: str = "ok"
    state_error: ErrorInfo | None = None
    slow_badges: bool = False
    size: int = SIZE_PENDING


def _slot[F: Callable[..., Any]](method: F) -> F:
    """Signal slots catch and log their exceptions (contract 3.3): a broken delivery must not
    stop later ones, and the test suite turns the ERROR record into a failure (rule 0.11)."""

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any) -> Any:
        if getattr(self, "_closed", False):
            return None  # deliveries after close() are ignored
        try:
            return method(self, *args)
        except Exception:
            log.exception("%s.%s failed", type(self).__name__, method.__name__)
            return None

    return wrapper  # type: ignore[return-value]


def _join(group: str, name: str) -> str:
    return f"{group.rstrip('/')}/{name}"


def _items(count: int) -> str:
    return f"{count:,} item{'' if count == 1 else 's'}"


#: The words ``services.badges.pandas_badge`` puts before a pandas key's count text (Milestone
#: 5b contract 5.4: "pandas DataFrame · 14 items"); a count the model learns later keeps them.
_PANDAS_WORDS: Final = tuple(
    word
    for word in (pandas_badge(t) for t in ("frame", "series", "frame_table"))
    if word is not None
)


def _pandas_word(badge: str | None) -> str | None:
    """The pandas word a badge batch's text starts with (5.4), else ``None``."""
    if badge is None or not badge.startswith("pandas "):
        return None
    for word in _PANDAS_WORDS:
        if badge == word or badge.startswith(f"{word} · "):
            return word
    return None


def _short(info: ErrorInfo | None) -> str:
    return info.user_message if info is not None else ""


#: Badges of a file that is not HDF5, by the format core detected (``NotHDF5Error``, 7.5).
_FORMAT_BADGES: Final = {
    "HDF4": "HDF4 file",
    "MATLAB v5 MAT-file": "MATLAB v5 file",
    "empty file": "empty file",
    "folder": "folder",
}


def _open_failure_badge(error: ErrorInfo | None) -> str:
    """Badge of a file row whose open failed: the detected format of a file that is not HDF5
    ("HDF4 file", "NetCDF-3 file", ..., else "not an HDF5 file"), "can't open" otherwise."""
    if error is None or error.kind != "NotHDF5Error":
        return "can't open"
    detected = error.get("detected_format")
    label = detected if isinstance(detected, str) else ""
    if label.startswith("NetCDF-3"):  # classic, 64-bit offset, CDF-5: the message names it
        return "NetCDF-3 file"
    return _FORMAT_BADGES.get(label, "not an HDF5 file")


class FlatTreeModel(QAbstractTableModel):
    """The flattened lazy tree; implements ``GroupStatsSource``. UI thread only."""

    rowStateChanged = Signal(object)  # noqa: N815  RowRef
    partialChanged = Signal(object)  # noqa: N815  (loaded_rows, truncated_nodes)
    pageApplied = Signal(object)  # noqa: N815  (RowRef of the node, start, count)
    fileReady = Signal(object)  # noqa: N815  file_id
    fileFailed = Signal(object)  # noqa: N815  file_id

    def __init__(
        self,
        browse: BrowsePort,
        budget: MemoryBudget,
        parent: QObject | None = None,
        *,
        router: PageRouter | None = None,
    ) -> None:
        super().__init__(parent)
        self._browse = browse
        self._budget = budget
        #: Only for the degraded-mode texts: which offsets need the worker (3.5).
        self._router = router if router is not None else PageRouter()
        self._root = FNode(0, None, -1, -1, -1, 0)
        self._root.expanded = True
        self._next_id = 1
        self._nodes: dict[int, FNode] = {}
        self._files: dict[int, _FileRec] = {}
        self._order: list[int] = []  #: file ids in root row order
        self._cache: dict[int, tuple[FNode, int]] = {}
        # filter mode
        self._fsegs: list[tuple[FNode, array.array[int]]] | None = None
        self._fstarts: array.array[int] = array.array("q")
        self._ftotal = 0
        self._fnodes: set[int] = set()
        self._fmatch: dict[int, array.array[int]] = {}
        self._fquery = ""
        self._fbynode: dict[int, list[int]] = {}
        # badges
        self._badges: OrderedDict[tuple[int, int], str] = OrderedDict()
        self._overflow: OrderedDict[tuple[int, int], str] = OrderedDict()
        #: badge errors ("can't read") of the rows in ``_badges`` (with the bytes charged for
        #: them, part of the entry's cost) or ``_overflow`` (without their traceback text)
        self._badge_errors: dict[tuple[int, int], tuple[ErrorInfo, int]] = {}
        self._badge_lease = budget.reserve(DECODED_STRINGS, 0)
        self._wanted: dict[int, set[int]] = {}
        self._requested: dict[int, set[int]] = {}
        self._requested_at: dict[int, float] = {}
        # painting
        self._painted: tuple[int, int] | None = None
        self._scrolled_at = 0.0
        # counts and storage sizes: (file_id, path) -> (what, node_id, gen, row)
        self._counts_out: dict[tuple[int, str], tuple[str, int, int, int]] = {}
        self._count_seen: dict[tuple[int, int], float] = {}
        self._storage_out: dict[tuple[int, str], tuple[int, int, int]] = {}
        # state
        self._worker_ok = True
        self._loaded_rows = 0
        self._partial: set[int] = set()
        self._version = 0
        self._loading: set[int] = set()
        self._reexpand: dict[int, list[str]] = {}
        #: files closed inside ``removing_files()``: their rows go when the block ends
        self._closing: list[int] | None = None
        self._closed = False

        self._paint_timer = self._timer(self._on_painted)
        self._badge_timer = self._timer(self._flush_badges)
        self._count_timer = self._timer(self._on_count_timer)
        self._loading_timer = self._timer(self._on_loading_timer)
        self._open_timer = self._timer(self._on_open_timer)
        self._reexpand_timer = self._timer(self._process_reexpand)

    def _timer(self, slot: Callable[[], None]) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(slot)
        return timer

    # ============================================================== Qt model API
    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        try:
            if parent.isValid():
                return 0
            return self._ftotal if self._fsegs is not None else self._root.vis
        except Exception:
            log_override_error(self, "rowCount")
            return 0

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        try:
            return 0 if parent.isValid() else len(HEADERS)
        except Exception:
            log_override_error(self, "columnCount")
            return 0

    def canFetchMore(self, parent: QModelIndex | QPersistentModelIndex) -> bool:  # noqa: ARG002, N802
        return False  # pages follow painted rows (contract 11.1 #1) [T10]

    def fetchMore(self, parent: QModelIndex | QPersistentModelIndex) -> None:  # noqa: ARG002, N802
        return

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        try:
            if not index.isValid():
                return Qt.ItemFlag.NoItemFlags
            return (
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemNeverHasChildren
            )
        except Exception:
            log_override_error(self, "flags")
            return Qt.ItemFlag.NoItemFlags

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = _DISPLAY
    ) -> Any:
        try:
            if (
                orientation == Qt.Orientation.Horizontal
                and int(role) in (_DISPLAY, _ACCESS_TEXT)
                and 0 <= section < len(HEADERS)
            ):
                return HEADERS[section]
            return None
        except Exception:
            log_override_error(self, "headerData")
            return None

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = _DISPLAY) -> Any:
        """Pure: never requests anything (type-ahead and accessibility read unpainted rows)."""
        try:
            if not index.isValid():
                return None
            loc = self._loc(index.row())
            if loc is None:
                return None
            n, r = loc
            role = int(role)
            col = index.column()
            if role == _DISPLAY:
                if col == 0:
                    return self._text(n, r)
                if col == 1:
                    badge = self._badge(n, r)
                    return badge if badge is not None else ""
                size = self._size(n, r)
                return fmt_bytes(size) if size >= 0 else ""
            if role == KIND_ROLE:
                return Kind(self._kind(n, r))
            if role == STATE_ROLE:
                return RowState(self._state(n, r))
            if role == LEVEL_ROLE:
                return n.level + 1
            if role == BADGE_ROLE:
                return self._badge(n, r)
            if role == SIZE_ROLE:
                return self._size(n, r)
            if role == PATH_ROLE:
                return self._row_path(n, r)
            if role == FILE_ROLE:
                return self._file_of(n, r)
            if role == MATCH_ROLE:
                return self._match(n, r)
            if role == ERROR_ROLE:
                return self._error(n, r)
            if role == REF_ROLE:
                return self._ref(n, r)
            if role == _TOOLTIP:
                return self._tooltip(n, r, col)
            if role == _ACCESS_TEXT:
                return self._access_text(n, r)
            if role == _ACCESS_DESC:
                return self._access_desc(n, r)
            return None
        except Exception:
            log_override_error(self, "data")
            return None

    # ============================================================== row lookup
    def _invalidate(self) -> None:
        self._cache.clear()

    def _loc(self, f: int) -> tuple[FNode, int] | None:
        if self._fsegs is not None:
            if not 0 <= f < self._ftotal:
                return None
            i = bisect.bisect_right(self._fstarts, f) - 1
            node, rows = self._fsegs[i]
            return node, rows[f - self._fstarts[i]]
        if not 0 <= f < self._root.vis:
            return None
        cache = self._cache
        hit = cache.get(f)
        if hit is not None:
            return hit
        prev = cache.get(f - 1)
        found = self._successor(*prev) if prev is not None else None
        if found is None:
            found = self._locate_full(f)
        if len(cache) > 4096:
            cache.clear()
        cache[f] = found
        return found

    def _locate_full(self, f: int) -> tuple[FNode, int]:
        n = self._root
        while True:
            n.ensure()
            if f < n.pre:
                return n, -1
            g = f - n.pre
            i = bisect.bisect_right(n._starts, g) - 1
            if i < 0:
                r = g
            else:
                s = n._starts[i]
                c = n.exp_rows[i]
                if g == s:
                    return n, c
                ch = n.children[c]
                if g <= s + ch.vis:
                    n = ch
                    f = g - s - 1
                    continue
                r = g - n._cum[i + 1]
            return n, min(r, len(n.names))

    @staticmethod
    def _first_row(n: FNode) -> tuple[FNode, int]:
        if n.pre:
            return n, -1
        return n, 0  # a name row, or the MORE_AFTER row of an empty window

    def _successor(self, n: FNode, r: int) -> tuple[FNode, int] | None:
        count = len(n.names)
        if 0 <= r < count:
            ch = n.children.get(r)
            if ch is not None and ch.expanded and ch.vis:
                return self._first_row(ch)
            if r + 1 < count:
                return n, r + 1
            if n.post:
                return n, count
        elif r == -1:
            if count or n.post:
                return n, 0
        while n.parent is not None:
            r = n.row
            n = n.parent
            if r + 1 < len(n.names):
                return n, r + 1
            if n.post:
                return n, len(n.names)
        return None

    @staticmethod
    def _offset_in(p: FNode, r: int) -> int:
        """Display offset of local row ``r`` inside ``p``'s rows (-1: MORE_BEFORE)."""
        if r < 0:
            return 0
        p.ensure()
        i = bisect.bisect_left(p.exp_rows, r)
        return p.pre + r + p._cum[i]

    def _flat_of(self, n: FNode) -> int:
        """Flat row of node ``n``'s own row (normal mode; ``n`` must be shown)."""
        f = 0
        while n.parent is not None:
            f += 1 + self._offset_in(n.parent, n.row)
            n = n.parent
        return f - 1

    def _flat_base(self, n: FNode) -> int:
        """Flat row of ``n``'s first display row (normal mode; ``n`` must be shown)."""
        return 0 if n.parent is None else self._flat_of(n) + 1

    @staticmethod
    def _shown(n: FNode | None) -> bool:
        while n is not None:
            if not n.expanded:
                return False
            n = n.parent
        return True

    def _showing(self, n: FNode) -> bool:
        """Row changes inside ``n`` are structural changes of the flat table now."""
        return self._fsegs is None and self._shown(n)

    def _visible_flat(self, n: FNode, r: int) -> int | None:
        if self._fsegs is not None:
            return self._filter_flat(n, r)
        if not self._shown(n):
            return None
        return self._flat_base(n) + self._offset_in(n, r)

    def _own_flat(self, n: FNode) -> int | None:
        if n.parent is None:
            return None
        return self._visible_flat(n.parent, n.row)

    def _filter_flat(self, n: FNode, r: int) -> int | None:
        segs = self._fsegs
        if segs is None:
            return None
        for i in self._fbynode.get(n.id, ()):
            rows = segs[i][1]
            k = bisect.bisect_left(rows, r)
            if k < len(rows) and rows[k] == r:
                return self._fstarts[i] + k
        return None

    @staticmethod
    def _grow_vis(n: FNode, d: int) -> None:
        """``n`` shows ``d`` more rows: update ``vis`` up the expanded chain."""
        n.vis += d
        while n.expanded and n.parent is not None:
            p = n.parent
            p.dirty = True
            p.vis += d
            n = p

    # ============================================================== row facts
    def _kind(self, n: FNode, r: int) -> int:
        if r < 0:
            return int(Kind.MORE_BEFORE)
        if r >= len(n.names):
            return int(Kind.MORE_AFTER)
        return n.kinds[r]

    def _rec(self, n: FNode, r: int) -> _FileRec:
        return self._files[self._order[r]] if n.parent is None else self._files[n.file_id]

    def _file_of(self, n: FNode, r: int) -> int:
        return self._order[r] if n.parent is None else n.file_id

    def _node_state(self, ch: FNode) -> RowState:
        if ch.error is not None:
            return RowState.ERROR
        empty = (ch.exhausted and not ch.names and ch.base == 0) or ch.total == 0
        if self._fsegs is not None:
            if ch.id in self._fnodes:
                return RowState.EXPANDED
            return RowState.EMPTY if empty else RowState.COLLAPSED
        if ch.expanded:
            if ch.pending and not ch.names and ch.loading_visible:
                return RowState.LOADING
            if empty and not ch.pre and not ch.post:
                return RowState.EMPTY
            return RowState.EXPANDED
        return RowState.EMPTY if empty else RowState.COLLAPSED

    def _state(self, n: FNode, r: int) -> RowState:
        k = self._kind(n, r)
        if k in _MORE:
            return RowState.ACTION
        if n.parent is None:
            rec = self._rec(n, r)
            if rec.kind == Kind.FILE_OPENING:
                return RowState.LOADING
            if rec.kind == Kind.FILE_ERROR:
                return RowState.ERROR
            return self._node_state(rec.node)
        if k == Kind.GROUP:
            ch = n.children.get(r)
            if ch is None:
                return RowState.EMPTY if n.counts.get(r) == 0 else RowState.COLLAPSED
            return self._node_state(ch)
        if k == Kind.CYCLE:
            return RowState.CYCLE
        return RowState.LEAF

    def _text(self, n: FNode, r: int) -> str:
        k = self._kind(n, r)
        if k in _MORE:
            return self._more_text(n, r)
        if n.parent is None:
            return display_text(self._rec(n, r).display_name)
        return display_text(n.names[r])

    def _io_limit(self, n: FNode) -> int:
        return self._router.io_offset_limit(n.hint.index_type if n.hint is not None else None)

    def _blocked(self, n: FNode) -> bool:
        """The next page of ``n`` needs the worker, which is unavailable (3.5)."""
        if self._worker_ok or n.exhausted:
            return False
        start = n.base + len(n.names)
        return start > 0 and start > self._io_limit(n)

    def _more_text(self, n: FNode, r: int) -> str:
        cap = NODE_ROW_CAP
        if r < 0:
            return f"Show links {max(1, n.base - cap + 1):,}–{n.base:,}"
        loaded = len(n.names)
        if n.budget_stopped:
            if n.total is not None:
                return f"Memory budget reached: {loaded:,} of {n.total:,} links shown"
            return f"Memory budget reached: {loaded:,} links shown"
        if self._blocked(n):
            return f"Listing beyond link {self._io_limit(n):,} needs the background worker"
        first = n.base + loaded + 1
        if n.total is not None:
            return f"Show links {first:,}–{min(n.base + 2 * cap, n.total):,} of {n.total:,}"
        return f"Show links {first:,}–{n.base + 2 * cap:,} of {n.base + loaded:,}+"

    def _lru_get(self, nid: int, r: int) -> str | None:
        key = (nid, r)
        badge = self._badges.get(key)
        if badge is None:
            badge = self._overflow.get(key)
        return badge

    def _group_badge(self, ch: FNode | None, n: FNode | None, r: int) -> str | None:
        """Badge of a group (or file) row: its link count, a lower bound, or the batch text.
        A pandas key's count keeps the batch's "pandas DataFrame" word before it (5b 5.4)."""
        if ch is not None and ch.error is not None:
            return "can't list links"
        total = ch.total if ch is not None else None
        if total is None and n is not None:
            total = n.counts.get(r)
        if total is not None:
            return self._with_pandas_word(n, r, _items(total))
        if n is not None and self._badge_errors and (n.id, r) in self._badge_errors:
            return self._lru_get(n.id, r) or "can't read"
        state = ch.count_state if ch is not None else _COUNT_NONE
        if n is not None and state == _COUNT_NONE:
            state = n.count_failed.get(r, _COUNT_NONE)
        known = ch.base + len(ch.names) if ch is not None else 0
        if known > 0:
            text = f"{known:,}+ items"
            if state == _COUNT_UNAVAILABLE:
                text += " (count unavailable)"
            return self._with_pandas_word(n, r, text)
        if state == _COUNT_UNAVAILABLE:
            return "count unavailable"
        if n is None:
            return None
        return self._lru_get(n.id, r)

    def _with_pandas_word(self, n: FNode | None, r: int, text: str) -> str:
        """``text`` (a count text) after the pandas word of the row's batch badge, if any."""
        word = _pandas_word(self._lru_get(n.id, r)) if n is not None else None
        return f"{word} · {text}" if word is not None else text

    def _file_badge(self, rec: _FileRec) -> str | None:
        """Badge of a file row; the texts of a failed open and of the liveness states follow
        contract 7.5."""
        if rec.kind == Kind.FILE_OPENING:
            return "Still opening (slow storage)…" if rec.slow_open else None
        if rec.kind == Kind.FILE_ERROR:
            return _open_failure_badge(rec.error)
        if rec.state == "changed":
            return "changed on disk"
        if rec.state == "gone":
            return "deleted or moved"
        if rec.state == "unreachable":
            return "not responding"
        return self._group_badge(rec.node, None, -1) or ""

    def _badge(self, n: FNode, r: int) -> str | None:
        k = self._kind(n, r)
        if k in _MORE:
            return ""
        if n.parent is None:
            return self._file_badge(self._rec(n, r))
        if k == Kind.CYCLE:
            return f"cycle → {display_text(n.cycles.get(r, ''))}"
        if k == Kind.GROUP:
            return self._group_badge(n.children.get(r), n, r)
        return self._lru_get(n.id, r)

    def _size(self, n: FNode, r: int) -> int:
        k = self._kind(n, r)
        if k in _MORE:
            return SIZE_NONE
        if n.parent is None:
            rec = self._rec(n, r)
            if rec.kind == Kind.FILE_OPENING:
                return SIZE_PENDING
            return rec.size if rec.kind == Kind.FILE else SIZE_NONE
        return n.sizes[r]

    def _row_path(self, n: FNode, r: int) -> str:
        if n.parent is None:
            return "/"
        if r < 0 or r >= len(n.names):
            return n.path()
        return _join(n.path(), n.names[r])

    def _match(self, n: FNode, r: int) -> tuple[int, int] | None:
        if self._fsegs is None or not self._fquery or r < 0 or r >= len(n.names):
            return None
        rows = self._fmatch.get(n.id)
        if rows is None:
            return None
        k = bisect.bisect_left(rows, r)
        if k >= len(rows) or rows[k] != r:
            return None
        text = display_text(n.names[r])
        q = self._fquery
        folded = text.casefold()
        at = folded.find(q)
        if at < 0:
            return None
        if len(folded) == len(text):
            return at, len(q)
        lowered = text.lower()  # casefold changed lengths (ß -> ss): locate on lower()
        at = lowered.find(q)
        return (at, len(q)) if at >= 0 else None

    def _error(self, n: FNode, r: int) -> ErrorInfo | None:
        k = self._kind(n, r)
        if k in _MORE:
            return None
        if n.parent is None:
            rec = self._rec(n, r)
            if rec.kind == Kind.FILE_ERROR:
                return rec.error
            return rec.node.error or rec.state_error
        if k == Kind.GROUP:
            ch = n.children.get(r)
            if ch is not None and ch.error is not None:
                return ch.error
        held = self._badge_errors.get((n.id, r)) if self._badge_errors else None
        return held[0] if held is not None else None

    def _ref(self, n: FNode, r: int) -> RowRef:
        if n.parent is None:
            rec = self._rec(n, r)
            return RowRef(rec.file_id, "/", Kind(rec.kind), rec.node.id, -1)
        return RowRef(n.file_id, self._row_path(n, r), Kind(self._kind(n, r)), n.id, r)

    def _node_ref(self, node: FNode) -> RowRef:
        parent = node.parent
        if parent is None:
            raise ValueError("the invisible root has no row")
        if parent.parent is None:
            return self._ref(parent, node.row)
        return RowRef(node.file_id, node.path(), Kind(parent.kinds[node.row]), parent.id, node.row)

    def _state_word(self, state: RowState) -> str:
        return {
            RowState.COLLAPSED: "collapsed",
            RowState.EXPANDED: "expanded",
            RowState.LOADING: "loading",
            RowState.EMPTY: "empty",
            RowState.ERROR: "error",
            RowState.CYCLE: "cycle",
        }.get(state, "")

    def _access_text(self, n: FNode, r: int) -> str:
        return f"{self._text(n, r)}, {kind_word(self._kind(n, r))}"

    def _access_desc(self, n: FNode, r: int) -> str:
        badge = self._badge(n, r)
        parts = [badge if badge else "details loading" if badge is None else ""]
        parts.append(f"level {n.level + 1}")
        word = self._state_word(self._state(n, r))
        if word:
            parts.append(word)
        size = self._size(n, r)
        if size >= 0:
            parts.append(fmt_bytes(size))
        return ", ".join(p for p in parts if p)

    def _tooltip(self, n: FNode, r: int, col: int) -> str:
        k = self._kind(n, r)
        if k in _MORE:
            text = self._more_text(n, r)
            if k == Kind.MORE_AFTER and n.budget_stopped:
                return text + "\nActivate to try loading more links."
            if k == Kind.MORE_AFTER and self._blocked(n):
                return text + "\nActivate to restart the background worker."
            return text + f"\nin {display_text(n.path())}"
        lines: list[str] = []
        if n.parent is None:
            rec = self._rec(n, r)
            lines.append(display_text(rec.path, keep_lines=False))
            if rec.opened is not None and rec.opened.notice:
                lines.append(rec.opened.notice)
            reason = _short(rec.error if rec.kind == Kind.FILE_ERROR else rec.state_error)
        else:
            lines.append(display_text(self._row_path(n, r)))
            reason = ""
            if k == Kind.CYCLE:
                reason = f"Same group as {display_text(n.cycles.get(r, ''))} (hard-link cycle)"
            else:
                reason = _short(self._error(n, r))
            if col == 2 and r in n.size_notes:
                reason = n.size_notes[r]
        badge = self._badge(n, r)
        if badge:
            lines.append(badge)
        if reason:
            lines.append(reason)
        return "\n".join(lines)

    def paint_info(self, flat: int) -> PaintInfo | None:
        """The delegate's view of a row (one call instead of eight role lookups)."""
        loc = self._loc(flat)
        if loc is None:
            return None
        n, r = loc
        error_icon = False
        if n.parent is None:  # a file row: its liveness state (7.5)
            rec = self._rec(n, r)
            state = rec.state if rec.kind == Kind.FILE else "ok"
            warning = state in ("changed", "unreachable")
            error_icon = state == "gone"
        else:
            warning = (
                bool(self._badge_errors)
                and 0 <= r < len(n.names)
                and (n.id, r) in self._badge_errors
            )
            if warning and n.kinds[r] == Kind.GROUP:
                ch = n.children.get(r)
                warning = ch is None or ch.error is None
        return PaintInfo(
            self._kind(n, r),
            int(self._state(n, r)),
            n.level + 1,
            self._text(n, r),
            self._badge(n, r),
            self._size(n, r),
            self._match(n, r),
            warning,
            error_icon,
        )

    # ============================================================== emitting
    def _emit_range(self, a: int, b: int, c0: int = 0, c1: int = 2) -> None:
        count = self.rowCount()
        a = max(0, a)
        b = min(b, count - 1)
        if a > b:
            return
        self.dataChanged.emit(self.index(a, c0), self.index(b, c1))

    def _emit_flats(self, flats: list[int], c0: int = 0, c1: int = 2) -> None:
        if not flats:
            return
        flats.sort()
        start = prev = flats[0]
        for f in flats[1:]:
            if f <= prev + 1:
                prev = max(prev, f)
                continue
            self._emit_range(start, prev, c0, c1)
            start = prev = f
        self._emit_range(start, prev, c0, c1)

    def _cell_changed(self, n: FNode, r: int, c0: int = 0, c1: int = 2) -> None:
        f = self._visible_flat(n, r)
        if f is not None:
            self._emit_range(f, f, c0, c1)

    def _node_changed(self, node: FNode) -> None:
        if node.parent is not None:
            self._cell_changed(node.parent, node.row)

    def _all_changed(self) -> None:
        count = self.rowCount()
        if count:
            self._emit_range(0, count - 1)

    def _state_changed(self, node: FNode) -> None:
        """The group/file row of ``node`` changed state: repaint it and tell listeners."""
        if node.parent is None:
            return
        self._node_changed(node)
        self.rowStateChanged.emit(self._node_ref(node))

    # ============================================================== structure
    def _new_node(self, parent: FNode, row: int, addr: int, level: int, file_id: int) -> FNode:
        node = FNode(self._next_id, parent, row, addr, level, file_id)
        self._next_id += 1
        self._nodes[node.id] = node
        return node

    def _child(self, n: FNode, r: int, *, create: bool) -> FNode | None:
        """The node of group row ``r`` (or of file row ``r`` of the root)."""
        if n.parent is None:
            if 0 <= r < len(self._order):
                return self._files[self._order[r]].node
            return None
        ch = n.children.get(r)
        if ch is None and create and 0 <= r < len(n.names) and n.kinds[r] == Kind.GROUP:
            ch = self._new_node(n, r, n.addrs[r], n.level + 1, n.file_id)
            n.children[r] = ch
            count = n.counts.get(r)
            if count is not None:
                ch.total = count
                if count == 0:
                    ch.exhausted = True
        return ch

    def _expand(self, ch: FNode) -> None:
        if ch.expanded:
            return
        p = ch.parent
        if p is None:
            return
        showing = self._showing(p)
        a = self._flat_base(p) + self._offset_in(p, ch.row) + 1 if showing else 0
        d = ch.vis
        if showing and d:
            self.beginInsertRows(QModelIndex(), a, a + d - 1)
        ch.expanded = True
        bisect.insort(p.exp_rows, ch.row)
        p.dirty = True
        self._grow_vis(p, d)
        self._invalidate()
        if showing and d:
            self.endInsertRows()
        if not ch.names and not ch.exhausted and ch.error is None and not ch.budget_stopped:
            self._request_page(ch, Priority.VISIBLE)
        self._update_partial(ch)
        self._state_changed(ch)

    def _collapse(self, ch: FNode) -> None:
        if not ch.expanded:
            return
        p = ch.parent
        if p is None:
            return
        showing = self._showing(p)
        a = self._flat_base(p) + self._offset_in(p, ch.row) + 1 if showing else 0
        d = ch.vis
        if showing and d:
            self.beginRemoveRows(QModelIndex(), a, a + d - 1)
        ch.expanded = False
        p.exp_rows.remove(ch.row)
        p.dirty = True
        self._grow_vis(p, -d)
        self._invalidate()
        if showing and d:
            self.endRemoveRows()
        if ch.pending:
            self._cancel_page(ch)
        self._state_changed(ch)

    def _collapse_hidden(self, node: FNode) -> None:
        """Mark every expanded descendant of a collapsed (hidden) ``node`` collapsed."""
        stack = [node]
        while stack:
            cur = stack.pop()
            for r in cur.exp_rows:
                child = cur.children[r]
                child.expanded = False
                stack.append(child)
            cur.exp_rows = []
            cur.dirty = True
            cur.vis = cur.pre + len(cur.names) + cur.post
        self._invalidate()

    def _set_extra(self, n: FNode, which: str, value: int) -> None:
        """Show or hide the MORE_BEFORE (``"pre"``) or MORE_AFTER (``"post"``) row."""
        old = n.pre if which == "pre" else n.post
        if old == value:
            return
        showing = self._showing(n)
        if showing:
            base = self._flat_base(n)
            a = base if which == "pre" else base + n.vis - (1 if old else 0)
            if value:
                self.beginInsertRows(QModelIndex(), a, a)
            else:
                self.beginRemoveRows(QModelIndex(), a, a)
        if which == "pre":
            n.pre = value
        else:
            n.post = value
        self._grow_vis(n, value - old)
        self._invalidate()
        if showing:
            if value:
                self.endInsertRows()
            else:
                self.endRemoveRows()

    def _want_post(self, n: FNode) -> bool:
        if n.parent is None or n.exhausted:
            return False
        if n.budget_stopped:
            return True
        if len(n.names) >= NODE_ROW_CAP:
            return True
        return (
            self._blocked(n) and not n.pending and n.error is None and (bool(n.names) or n.base > 0)
        )

    def _sync_more(self, n: FNode) -> None:
        if n.parent is None:
            return
        self._set_extra(n, "pre", 1 if n.base > 0 else 0)
        self._set_extra(n, "post", 1 if self._want_post(n) else 0)

    def _more_changed(self, n: FNode) -> None:
        if n.post:
            self._cell_changed(n, len(n.names))
        if n.pre:
            self._cell_changed(n, -1)

    def _update_partial(self, n: FNode) -> None:
        if n.parent is None:
            return
        loaded = bool(n.names) or n.base > 0 or n.budget_stopped
        full = n.exhausted and n.base == 0 and not n.budget_stopped
        if loaded and not full and n.error is None:
            self._partial.add(n.id)
        else:
            self._partial.discard(n.id)

    def _emit_partial(self) -> None:
        self.partialChanged.emit((self._loaded_rows, len(self._partial)))

    # ============================================================== pages
    def _request_page(self, n: FNode, priority: Priority) -> bool:
        if n.parent is None or self._closed:
            return False
        if n.pending or n.exhausted or n.error is not None or n.budget_stopped:
            return False
        if len(n.names) >= NODE_ROW_CAP:
            return False
        if self._blocked(n):
            self._sync_more(n)
            return False
        start = n.base + len(n.names)
        n.pending = True
        n.inflight = (n.gen, start)
        n.pending_since = _now()
        n.loading_visible = False
        if not n.names:
            self._loading.add(n.id)
            if not self._loading_timer.isActive():
                self._loading_timer.start(LOADING_DELAY_MS)
        self._browse.request_page(n.file_id, n.id, n.gen, n.path(), start, priority=priority)
        return True

    def _cancel_page(self, n: FNode) -> None:
        if n.pending:
            self._browse.cancel_page(n.file_id, n.id)
        self._finish_pending(n)

    def _finish_pending(self, n: FNode) -> bool:
        """Clear the in-flight marks; returns whether the LOADING state was visible."""
        was_loading = n.loading_visible
        n.pending = False
        n.inflight = None
        n.loading_visible = False
        self._loading.discard(n.id)
        return was_loading

    def _ancestors(self, n: FNode) -> dict[int, FNode]:
        out: dict[int, FNode] = {}
        cur: FNode | None = n
        while cur is not None and cur.parent is not None:
            if cur.addr >= 0:
                out.setdefault(cur.addr, cur)
            cur = cur.parent
        return out

    def _grow(self, n: FNode, cost: int) -> bool:
        if n.lease is None or n.lease.released:
            n.lease = self._budget.reserve(DECODED_STRINGS, 0)
        return n.lease.grow(cost)

    def _drop_index(self, n: FNode) -> None:
        if n.index is not None and n.lease is not None and not n.lease.released:
            n.lease.shrink(max(0, n.lease.nbytes - n.index_bytes))
        n.index = None
        n.index_bytes = 0

    def _apply_rows(self, n: FNode, data: PageData) -> None:
        """Append a page to ``n`` (its in-flight marks are already cleared)."""
        names = data.names
        kinds = data.kinds
        addrs = data.addrs
        k = len(names)
        exhausted = data.exhausted
        nbytes = max(0, data.nbytes)
        room = max(0, NODE_ROW_CAP - len(n.names))
        if k > room:
            nbytes = nbytes * room // k if k else 0
            names = names[:room]
            kinds = kinds[:room]
            addrs = addrs[:room]
            exhausted = False
            k = room
        was_first = not n.names
        if k:
            cost = nbytes + ROW_OVERHEAD_BYTES * k
            index_cost = LOCAL_ROW_BYTES * k if n.index is not None else 0
            if not self._grow(n, cost + index_cost):
                if index_cost:
                    self._drop_index(n)
                if index_cost == 0 or not self._grow(n, cost):
                    n.budget_stopped = True
                    self._sync_more(n)
                    self._more_changed(n)
                    self._update_partial(n)
                    self._state_changed(n)
                    self.pageApplied.emit((self._node_ref(n), data.start, 0))
                    self._emit_partial()
                    return
            elif index_cost:
                n.index_bytes += index_cost
            kinds_b = bytearray(kinds)
            off = len(n.names)
            cycles: dict[int, str] = {}
            if Kind.GROUP in kinds_b:
                anc = self._ancestors(n)
                pos = kinds_b.find(Kind.GROUP)
                while pos >= 0:
                    hit = anc.get(addrs[pos]) if addrs[pos] >= 0 else None
                    if hit is not None:
                        kinds_b[pos] = Kind.CYCLE
                        cycles[off + pos] = hit.path()
                    pos = kinds_b.find(Kind.GROUP, pos + 1)
            showing = self._showing(n)
            if showing:
                a = self._flat_base(n) + n.vis - n.post
                self.beginInsertRows(QModelIndex(), a, a + k - 1)
            n.names.extend(names)
            n.kinds.extend(kinds_b)
            n.addrs.extend(addrs)
            n.sizes.extend(array.array("q", [SIZE_PENDING]) * k)
            for row, target in cycles.items():
                n.cycles[row] = target
                n.sizes[row] = SIZE_NONE
            if n.index is not None:
                index = n.index
                for i, name in enumerate(names, off):
                    index[name] = i
            self._grow_vis(n, k)
            self._invalidate()
            self._loaded_rows += k
            self._version += 1
            if showing:
                self.endInsertRows()
        if exhausted:
            n.exhausted = True
            n.total = n.base + len(n.names)
        elif n.total is not None and n.base + len(n.names) >= n.total:
            n.exhausted = True
        self._sync_more(n)
        if exhausted or was_first:
            self._more_changed(n)
        self._update_partial(n)
        if was_first or n.exhausted:
            self._state_changed(n)
        self.pageApplied.emit((self._node_ref(n), data.start, k))
        self._emit_partial()
        if data.start == 0 and not n.exhausted and n.total is None and n.count_state == _COUNT_NONE:
            self._request_node_count(n)
        if n.file_id in self._reexpand and not self._reexpand_timer.isActive():
            self._reexpand_timer.start(0)

    def _request_node_count(self, n: FNode) -> None:
        if not self._worker_ok and not (n.hint is not None and n.hint.new_style_known):
            n.count_state = _COUNT_UNAVAILABLE
            self._state_changed(n)
            return
        key = (n.file_id, n.path())
        n.count_state = _COUNT_REQUESTED
        self._counts_out[key] = ("node", n.id, n.gen, -1)
        self._browse.request_count(n.file_id, key[1], n.hint)

    def request_more(self, node: FNode, priority: Priority = Priority.VISIBLE) -> bool:
        """Ask for the next page of ``node`` now (navigation looking for a name); False if
        nothing was requested (in flight, complete, at the window cap, stopped or failed)."""
        if self._nodes.get(node.id) is not node:
            return False
        return self._request_page(node, priority)

    @_slot
    def on_page(self, data: PageData) -> None:
        n = self._nodes.get(data.node_id)
        if (
            n is None
            or n.file_id != data.file_id
            or n.gen != data.gen
            or n.inflight != (data.gen, data.start)
            or data.start != n.base + len(n.names)
        ):
            return  # stale: collapsed, unloaded, rebased or superseded
        self._finish_pending(n)
        rec = self._files.get(n.file_id)
        if rec is not None and data.slow_badges:
            rec.slow_badges = True
        n.hint = GroupHint(data.index_type)
        self._apply_rows(n, data)

    @_slot
    def on_page_failed(self, ev: PageFailed) -> None:
        n = self._nodes.get(ev.node_id)
        if n is None or n.file_id != ev.file_id or n.inflight != (ev.gen, ev.start):
            return
        self._finish_pending(n)
        n.error = ev.error
        self._partial.discard(n.id)
        self._sync_more(n)
        self._state_changed(n)
        self.pageApplied.emit((self._node_ref(n), ev.start, 0))
        self._emit_partial()

    # ============================================================== public structure API
    def expand_row(self, flat: int) -> None:
        """Expand the group or file row ``flat`` (disabled while filtering)."""
        if self._fsegs is not None:
            return
        loc = self._loc(flat)
        if loc is None:
            return
        n, r = loc
        if n.parent is None:
            if self._rec(n, r).kind != Kind.FILE:
                return
        elif self._kind(n, r) != Kind.GROUP:
            return
        ch = self._child(n, r, create=True)
        if ch is not None:
            self._expand(ch)

    def collapse_row(self, flat: int) -> None:
        if self._fsegs is not None:
            return
        loc = self._loc(flat)
        if loc is None:
            return
        n, r = loc
        if self._kind(n, r) not in (Kind.GROUP, Kind.FILE):
            return
        ch = self._child(n, r, create=False)
        if ch is not None:
            self._collapse(ch)

    def toggle_row(self, flat: int) -> None:
        if self._fsegs is not None:
            return
        loc = self._loc(flat)
        if loc is None:
            return
        n, r = loc
        ch = self._child(n, r, create=False)
        if ch is not None and ch.expanded:
            self._collapse(ch)
        else:
            self.expand_row(flat)

    def activate_row(self, flat: int) -> None:
        """MORE rows move the window (or retry, or restart the worker); ERROR rows retry;
        group and file rows toggle. Other rows are activated by the view (navigation)."""
        loc = self._loc(flat)
        if loc is None:
            return
        n, r = loc
        k = self._kind(n, r)
        if k == Kind.MORE_BEFORE:
            self.rebase(n, max(0, n.base - NODE_ROW_CAP))
            return
        if k == Kind.MORE_AFTER:
            if n.budget_stopped:
                n.budget_stopped = False
                self._sync_more(n)
                self._update_partial(n)
                self._request_page(n, Priority.VISIBLE)
                self._emit_partial()
            elif self._blocked(n):
                self._browse.restart_worker()
            else:
                self.rebase(n, n.base + len(n.names))
            return
        if k == Kind.FILE_ERROR:
            self.retry(flat)
            return
        if k in (Kind.GROUP, Kind.FILE):
            ch = self._child(n, r, create=False)
            if ch is not None and ch.error is not None:
                self.retry(flat)
            else:
                self.toggle_row(flat)

    def retry(self, flat: int) -> None:
        """Retry what failed on row ``flat``: a file's open, a group's page, a row's badge."""
        loc = self._loc(flat)
        if loc is None:
            return
        n, r = loc
        node: FNode | None
        if n.parent is None:
            rec = self._rec(n, r)
            if rec.kind == Kind.FILE_ERROR:
                self._browse.refresh_file(rec.file_id)
                return
            node = rec.node
        elif self._kind(n, r) == Kind.GROUP:
            node = n.children.get(r)
        else:
            node = None
        if node is not None and node.error is not None:
            node.error = None
            self._state_changed(node)
            if node.expanded:
                self._sync_more(node)
                self._request_page(node, Priority.VISIBLE)
            elif self._fsegs is None:
                self._expand(node)
            self._update_partial(node)
            self._emit_partial()
            return
        if n.parent is not None and (n.id, r) in self._badge_errors:
            self._lru_drop((n.id, r))
            req = self._requested.get(n.id)
            if req is not None:
                req.discard(r)
            self._cell_changed(n, r)

    def collapse_all(self, file_id: int | None = None) -> None:
        """Collapse every group below the file roots (file rows stay expanded)."""
        if self._fsegs is not None:
            return
        for fid in list(self._order):
            if file_id is not None and fid != file_id:
                continue
            root = self._files[fid].node
            for r in list(root.exp_rows):
                ch = root.children[r]
                self._collapse(ch)
                self._collapse_hidden(ch)

    def rebase(self, node: FNode, new_base: int) -> None:
        """Show the window of ``node`` that starts at link ``new_base`` (unloads its rows)."""
        if node.parent is None or self._nodes.get(node.id) is not node:
            return
        new_base = max(0, int(new_base))
        showing = self._showing(node)
        self._drop_subtree(node, include_self=False)
        if node.pending:
            self._cancel_page(node)
        fb = self._flat_base(node) if showing else 0
        d = node.vis
        if showing and d:
            self.beginRemoveRows(QModelIndex(), fb, fb + d - 1)
        self._clear_rows(node)
        self._grow_vis(node, -d)
        node.gen += 1
        node.base = new_base
        node.exhausted = False
        node.budget_stopped = False
        node.error = None
        self._invalidate()
        if showing and d:
            self.endRemoveRows()
        self._version += 1
        self._sync_more(node)
        self._update_partial(node)
        self._state_changed(node)
        self._request_page(node, Priority.VISIBLE)
        self._emit_partial()

    def _clear_rows(self, node: FNode) -> None:
        """Forget ``node``'s rows (structure signals are the caller's)."""
        self._loaded_rows -= len(node.names)
        node.names = []
        node.kinds = bytearray()
        node.addrs = array.array("q")
        node.sizes = array.array("q")
        node.children = {}
        node.exp_rows = []
        node.dirty = True
        node.counts = {}
        node.count_failed = {}
        node.cycles = {}
        node.size_notes = {}
        node.index = None
        node.index_bytes = 0
        node.pre = 0
        node.post = 0
        if node.lease is not None:
            node.lease.release()
            node.lease = None
        self._lru_purge({node.id})
        self._wanted.pop(node.id, None)
        self._requested.pop(node.id, None)
        self._requested_at.pop(node.id, None)

    def _drop_subtree(self, node: FNode, *, include_self: bool) -> None:
        """Release and forget every descendant node of ``node`` (and, with ``include_self``,
        ``node`` itself; otherwise its own rows are the caller's, see ``_clear_rows``)."""
        dropped: set[int] = set()
        stack = list(node.children.values())
        if include_self:
            stack.append(node)
        while stack:
            cur = stack.pop()
            if cur is not node:
                stack.extend(cur.children.values())
            if cur.pending:
                self._cancel_page(cur)
            if cur.lease is not None:
                cur.lease.release()
                cur.lease = None
            self._loaded_rows -= len(cur.names)
            dropped.add(cur.id)
            self._nodes.pop(cur.id, None)
            self._partial.discard(cur.id)
            self._loading.discard(cur.id)
        self._lru_purge(dropped)
        for nid in dropped:
            self._wanted.pop(nid, None)
            self._requested.pop(nid, None)
            self._requested_at.pop(nid, None)
        if self._count_seen:
            self._count_seen = {k: v for k, v in self._count_seen.items() if k[0] not in dropped}
        for key, out in list(self._counts_out.items()):
            if out[1] in dropped:
                del self._counts_out[key]
                self._browse.cancel_count(key[0], key[1])
        for key, value in list(self._storage_out.items()):
            if value[0] in dropped:
                del self._storage_out[key]

    # ============================================================== files
    def _add_file_row(self, file_id: int, path: str) -> _FileRec:
        root = self._root
        row = len(root.names)
        node = self._new_node(root, row, -1, 0, file_id)
        display = path.replace("\\", "/").rsplit("/", 1)[-1] or path
        rec = _FileRec(file_id, path, display, node, opening_since=_now())
        showing = self._fsegs is None
        if showing:
            self.beginInsertRows(QModelIndex(), root.vis, root.vis)
        root.names.append(display)
        root.kinds.append(Kind.FILE_OPENING)
        root.children[row] = node
        self._files[file_id] = rec
        self._order.append(file_id)
        self._grow_vis(root, 1)
        self._invalidate()
        if showing:
            self.endInsertRows()
        return rec

    def _file_row(self, rec: _FileRec) -> int:
        return self._order.index(rec.file_id)

    def _set_file_kind(self, rec: _FileRec, kind: Kind) -> None:
        rec.kind = kind
        row = self._file_row(rec)
        self._root.kinds[row] = kind
        self._root.names[row] = rec.display_name
        self._cell_changed(self._root, row)

    def _schedule_open_timer(self) -> None:
        now = _now()
        due = [
            rec.opening_since + OPEN_SLOW_MS / 1000.0 - now
            for rec in self._files.values()
            if rec.kind == Kind.FILE_OPENING and not rec.slow_open
        ]
        if not due:
            self._open_timer.stop()
            return
        self._open_timer.start(max(0, int(min(due) * 1000) + 1))

    def _on_open_timer(self) -> None:
        try:
            now = _now()
            for rec in self._files.values():
                if (
                    rec.kind == Kind.FILE_OPENING
                    and not rec.slow_open
                    and (now - rec.opening_since) * 1000.0 >= OPEN_SLOW_MS * 0.999
                ):
                    rec.slow_open = True
                    self._cell_changed(self._root, self._file_row(rec))
            self._schedule_open_timer()
        except Exception:
            log_override_error(self, "_on_open_timer")

    @_slot
    def add_opening(self, ev: FileOpening) -> None:
        rec = self._files.get(ev.file_id)
        if rec is None:
            rec = self._add_file_row(ev.file_id, ev.path)
        else:  # opened again after a failure ("Try Again")
            rec.error = None
            rec.opening_since = _now()
            rec.slow_open = False
            self._set_file_kind(rec, Kind.FILE_OPENING)
            self.rowStateChanged.emit(self._ref(self._root, self._file_row(rec)))
        self._schedule_open_timer()

    @_slot
    def on_file_opened(self, ev: FileOpened) -> None:
        rec = self._files.get(ev.file_id)
        if rec is None:
            rec = self._add_file_row(ev.file_id, ev.path)
        if rec.kind == Kind.FILE and rec.opened is not None:
            # The same file opened again (under another path): it is already shown.
            rec.display_name = ev.display_name or rec.display_name
            self._set_file_kind(rec, Kind.FILE)
            self.fileReady.emit(ev.file_id)
            return
        self._install_root(rec, ev)
        self._schedule_open_timer()
        self.fileReady.emit(ev.file_id)

    def _install_root(self, rec: _FileRec, ev: FileOpened) -> None:
        rec.opened = ev
        rec.error = None
        rec.path = ev.path
        rec.display_name = ev.display_name or rec.display_name
        rec.size = ev.size_bytes
        rec.state = "ok"
        rec.state_error = None
        rec.slow_open = False
        rec.slow_badges = rec.slow_badges or ev.root_page.slow_badges
        root = rec.node
        root.addr = ev.root.address.addr if ev.root.address is not None else -1
        root.hint = GroupHint(ev.root_page.index_type)
        self._set_file_kind(rec, Kind.FILE)
        self._apply_rows(root, ev.root_page)
        self._expand(root)

    @_slot
    def on_file_failed(self, ev: FileOpenFailed) -> None:
        rec = self._files.get(ev.file_id)
        if rec is None:
            rec = self._add_file_row(ev.file_id, ev.path)
        if rec.kind == Kind.FILE:
            self._reset_file_tree(rec)
        rec.error = ev.error
        rec.opened = None
        rec.slow_open = False
        rec.size = SIZE_NONE
        self._set_file_kind(rec, Kind.FILE_ERROR)
        self._schedule_open_timer()
        self.rowStateChanged.emit(self._ref(self._root, self._file_row(rec)))
        self.fileFailed.emit(ev.file_id)

    def _reset_file_tree(self, rec: _FileRec) -> None:
        root = rec.node
        if root.expanded:
            self._collapse(root)
        self._drop_subtree(root, include_self=False)
        if root.pending:
            self._cancel_page(root)
        self._clear_rows(root)
        root.vis = 0
        root.gen += 1
        root.base = 0
        root.total = None
        root.hint = None
        root.exhausted = False
        root.error = None
        root.budget_stopped = False
        root.count_state = _COUNT_NONE
        self._partial.discard(root.id)
        for key in [k for k in self._counts_out if k[0] == rec.file_id]:
            del self._counts_out[key]
        self._invalidate()
        self._version += 1

    @_slot
    def on_file_closed(self, ev: FileClosed) -> None:
        if ev.file_id not in self._files:
            return
        if self._closing is not None:  # inside removing_files(): the rows go at its end
            self._closing.append(ev.file_id)
            return
        self._remove_files([ev.file_id])

    @contextlib.contextmanager
    def removing_files(self) -> Iterator[None]:
        """Within the block, the rows of files closed (``fileClosed``) stay until it ends;
        then they go per run of adjacent file rows, one ``rowsRemoved`` each ("Close All": the
        view and its listeners do their work once, not once per file)."""
        if self._closing is not None:  # nested: the outer block removes them
            yield
            return
        self._closing = []
        try:
            yield
        finally:
            closing, self._closing = self._closing, None
            if not self._closed:
                self._remove_files(closing)

    def _remove_files(self, file_ids: Sequence[int]) -> None:
        recs = [self._files[f] for f in dict.fromkeys(file_ids) if f in self._files]
        if not recs:
            return
        root = self._root
        position = {fid: i for i, fid in enumerate(self._order)}
        rows = sorted(position[rec.file_id] for rec in recs)
        runs: list[list[int]] = []
        for i in rows:
            if runs and runs[-1][1] == i - 1:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        gone = {rec.file_id for rec in recs}
        showing = self._fsegs is None
        if not showing:
            self.beginResetModel()
        for first, last in reversed(runs):  # from the bottom: offsets above stay valid
            if showing:
                a = self._offset_in(root, first)
                d = 0
                for i in range(first, last + 1):
                    node = self._files[self._order[i]].node
                    d += 1 + (node.vis if node.expanded else 0)
                self.beginRemoveRows(QModelIndex(), a, a + d - 1)
            for i in range(last, first - 1, -1):
                file_id = self._order[i]
                self._drop_file_row(self._files[file_id], i)
                if not showing:
                    self._drop_filter_file(file_id, i)
            self._invalidate()
            self._version += 1
            if showing:
                self.endRemoveRows()
        for key in [k for k in self._counts_out if k[0] in gone]:
            del self._counts_out[key]
        for key in [k for k in self._storage_out if k[0] in gone]:
            del self._storage_out[key]
        if not showing:
            self.endResetModel()
        self._schedule_open_timer()
        self._emit_partial()

    def _drop_file_row(self, rec: _FileRec, i: int) -> None:
        """Forget file row ``i`` (``rec``'s) and its subtree; the caller brackets the change
        with the model's remove or reset signals."""
        root = self._root
        node = rec.node
        d = 1 + (node.vis if node.expanded else 0)
        self._drop_subtree(node, include_self=True)
        del root.names[i]
        del root.kinds[i]
        children: dict[int, FNode] = {}
        for r, child in root.children.items():
            if r == i:
                continue
            nr = r if r < i else r - 1
            child.row = nr
            children[nr] = child
        root.children = children
        root.exp_rows = sorted(r for r, c in children.items() if c.expanded)
        root.dirty = True
        root.vis -= d
        del self._order[i]
        del self._files[rec.file_id]
        self._reexpand.pop(rec.file_id, None)

    @_slot
    def on_file_refreshed(self, ev: FileOpened) -> list[str]:
        """Reload the file's tree; returns the group paths that were expanded (the model
        expands them again as their parents' pages arrive)."""
        rec = self._files.get(ev.file_id)
        if rec is None:
            return []
        paths = [p for p in self.expanded_paths(ev.file_id) if p != "/"]
        if rec.kind == Kind.FILE:
            self._reset_file_tree(rec)
        self._install_root(rec, ev)
        if paths:
            self._reexpand[ev.file_id] = paths
            self._reexpand_timer.start(0)
        self._emit_partial()
        self.fileReady.emit(ev.file_id)
        return paths

    def _process_reexpand(self) -> None:
        """Expand again, parents first, the groups that were expanded before a refresh, as
        their parents' first pages arrive."""
        try:
            for fid, paths in list(self._reexpand.items()):
                rec = self._files.get(fid)
                if rec is None or rec.kind != Kind.FILE:
                    self._reexpand.pop(fid, None)
                    continue
                keep: list[str] = []
                kept: set[str] = set()
                for p in paths:
                    parent_path, _, name = p.rpartition("/")
                    parent_path = parent_path or "/"
                    parent = self._existing_node(fid, parent_path)
                    if parent is None or (parent.pending and not parent.names):
                        if parent is not None or parent_path in kept:
                            keep.append(p)
                            kept.add(p)
                        continue
                    r = self.local_row(parent, name)
                    child = self._child(parent, r, create=True) if r is not None else None
                    if child is not None:
                        self._expand(child)
                if keep:
                    self._reexpand[fid] = keep
                else:
                    self._reexpand.pop(fid, None)
        except Exception:
            log_override_error(self, "_process_reexpand")

    @_slot
    def on_file_state(self, ev: FileStateEvent) -> None:
        rec = self._files.get(ev.file_id)
        if rec is None:
            return
        rec.state = ev.state
        rec.state_error = ev.error
        self._cell_changed(self._root, self._file_row(rec))

    @_slot
    def on_display_name(self, ev: tuple[int, str]) -> None:
        file_id, name = ev
        rec = self._files.get(file_id)
        if rec is None:
            return
        rec.display_name = name
        self._root.names[self._file_row(rec)] = name
        self._cell_changed(self._root, self._file_row(rec))

    # ============================================================== badges, counts, sizes
    def _lru_cost(self, key: tuple[int, int], badge: str) -> int:
        """Bytes charged for the LRU entry ``key``: its badge, the entry overhead and the
        row's badge error when it has one (measured when it arrived)."""
        cost = sys.getsizeof(badge) + BADGE_ENTRY_OVERHEAD
        held = self._badge_errors.get(key) if self._badge_errors else None
        return cost + held[1] if held is not None else cost

    def _lru_evict_one(self) -> bool:
        if not self._badges:
            return False
        key, old = self._badges.popitem(last=False)
        lease = self._badge_lease
        lease.shrink(max(0, lease.nbytes - self._lru_cost(key, old)))
        self._badge_errors.pop(key, None)
        return True

    def _lru_drop(self, key: tuple[int, int]) -> None:
        """Forget the badge (and badge error) of one row."""
        old = self._badges.pop(key, None)
        if old is not None:
            lease = self._badge_lease
            lease.shrink(max(0, lease.nbytes - self._lru_cost(key, old)))
        self._overflow.pop(key, None)
        self._badge_errors.pop(key, None)

    def _lru_put(self, nid: int, r: int, badge: str, error: ErrorInfo | None = None) -> None:
        key = (nid, r)
        self._lru_drop(key)
        while len(self._badges) >= max(1, BADGE_LRU):
            self._lru_evict_one()
        err_cost = measure_graph_bytes(error) if error is not None else 0
        cost = sys.getsizeof(badge) + BADGE_ENTRY_OVERHEAD + err_cost
        lease = self._badge_lease
        while not lease.grow(cost):
            if not self._lru_evict_one():
                self._overflow[key] = badge
                if error is not None:  # outside the budget: the short texts only
                    self._badge_errors[key] = (replace(error, technical=""), 0)
                while len(self._overflow) > BADGE_OVERFLOW:
                    old_key, _old = self._overflow.popitem(last=False)
                    self._badge_errors.pop(old_key, None)
                return
        self._badges[key] = badge
        if error is not None:
            self._badge_errors[key] = (error, err_cost)

    def _lru_purge(self, nids: set[int]) -> None:
        if not nids:
            return
        lease = self._badge_lease
        freed = 0
        for key in [k for k in self._badges if k[0] in nids]:
            freed += self._lru_cost(key, self._badges.pop(key))
            self._badge_errors.pop(key, None)
        if freed:
            lease.shrink(max(0, lease.nbytes - freed))
        for key in [k for k in self._overflow if k[0] in nids]:
            del self._overflow[key]
            self._badge_errors.pop(key, None)

    def _has_badge(self, nid: int, r: int) -> bool:
        key = (nid, r)
        return key in self._badges or key in self._overflow

    @_slot
    def on_badges(self, batch: BadgeBatch) -> None:
        n = self._nodes.get(batch.node_id)
        if n is None or n.file_id != batch.file_id or n.gen != batch.gen:
            return
        req = self._requested.get(n.id)
        pending = set(batch.size_pending)
        anc: dict[int, FNode] | None = None
        changed: list[int] = []
        count = len(n.names)
        for i, row in enumerate(batch.rows):
            if not 0 <= row < count:
                continue
            if req is not None:
                req.discard(row)
            old = n.kinds[row]
            new = batch.kinds[i] if i < len(batch.kinds) else old
            refinable = old in _REFINABLE or (old == Kind.GROUP and row not in n.children)
            if new != old and new in _ENTRY_KINDS and refinable:
                if new == Kind.GROUP:
                    if anc is None:
                        anc = self._ancestors(n)
                    hit = anc.get(n.addrs[row]) if n.addrs[row] >= 0 else None
                    if hit is not None:
                        new = Kind.CYCLE
                        n.cycles[row] = hit.path()
                n.kinds[row] = new
            badge = batch.badges[i] if i < len(batch.badges) else ""
            self._lru_put(n.id, row, badge, batch.errors.get(row))
            if row in pending:
                n.sizes[row] = SIZE_PENDING
            else:
                size = batch.sizes[i] if i < len(batch.sizes) else -1
                n.sizes[row] = size if size >= 0 else SIZE_NONE
            cnt = batch.counts[i] if i < len(batch.counts) else -1
            if cnt >= 0 and n.kinds[row] == Kind.GROUP:
                n.counts[row] = cnt
                n.count_failed.pop(row, None)
                ch = n.children.get(row)
                if ch is not None and ch.total is None:
                    ch.total = cnt
                    if ch.base + len(ch.names) >= cnt:
                        ch.exhausted = True
                    self._sync_more(ch)
                    self._more_changed(ch)
                    self._update_partial(ch)
            changed.append(row)
        if not changed:
            return
        if self._fsegs is not None:
            self._all_changed()
        elif self._shown(n):
            base = self._flat_base(n)
            self._emit_flats([base + self._offset_in(n, r) for r in changed])
        rng = self._painted
        for row in batch.size_pending:
            if not 0 <= row < count or n.kinds[row] != Kind.DATASET:
                continue
            f = self._visible_flat(n, row)
            if f is not None and (rng is None or rng[0] <= f <= rng[1]):
                self._request_storage(n, row)

    def _request_storage(self, n: FNode, row: int) -> None:
        path = _join(n.path(), n.names[row])
        key = (n.file_id, path)
        if key in self._storage_out:
            return
        self._storage_out[key] = (n.id, n.gen, row)
        self._browse.request_storage_size(n.file_id, path, node_id=n.id, row=row, gen=n.gen)

    @_slot
    def on_storage_size(self, ev: StorageSize) -> None:
        if ev.node_id < 0:
            return  # an inspector or summary request
        self._storage_out.pop((ev.file_id, ev.path), None)
        n = self._nodes.get(ev.node_id)
        if n is None or n.file_id != ev.file_id or n.gen != ev.gen:
            return
        if not 0 <= ev.row < len(n.names):
            return
        n.sizes[ev.row] = max(0, ev.nbytes)
        n.size_notes.pop(ev.row, None)
        self._cell_changed(n, ev.row, 2, 2)

    def _counted_row(self, n: FNode, r: int) -> bool:
        """True when row ``r`` (a group) has a count or one is on its way / impossible."""
        if r in n.counts or r in n.count_failed:
            return True
        ch = n.children.get(r)
        return ch is not None and (ch.total is not None or ch.count_state != _COUNT_NONE)

    @_slot
    def on_count(self, ev: GroupCount) -> None:
        key = (ev.file_id, ev.path)
        out = self._counts_out.pop(key, None)
        node: FNode | None = None
        if out is not None:
            what, nid, gen, row = out
            target = self._nodes.get(nid)
            if target is not None and target.gen == gen:
                if what == "node":
                    node = target
                elif 0 <= row < len(target.names):
                    target.counts[row] = ev.count
                    target.count_failed.pop(row, None)
                    child = target.children.get(row)
                    if child is not None and child.total is None:
                        node = child
                    else:
                        self._cell_changed(target, row)
        else:
            node = self._existing_node(ev.file_id, ev.path)
        if node is None:
            return
        node.total = ev.count
        node.count_state = _COUNT_NONE
        if node.base + len(node.names) >= ev.count and not node.pending:
            node.exhausted = True
        self._sync_more(node)
        self._more_changed(node)
        self._update_partial(node)
        self._node_changed(node)
        self._emit_partial()

    @_slot
    def on_count_failed(self, ev: RequestFailed) -> None:
        """A count failed: the badge keeps its lower bound; "(count unavailable)" while the
        worker is unavailable (3.5)."""
        key = (ev.file_id, ev.path)
        out = self._counts_out.pop(key, None)
        state = _COUNT_UNAVAILABLE if ev.error.kind == _WORKER_UNAVAILABLE else _COUNT_FAILED
        if out is None:
            node = self._existing_node(ev.file_id, ev.path)
            if node is not None and node.total is None:
                node.count_state = state
                self._node_changed(node)
            return
        what, nid, gen, row = out
        target = self._nodes.get(nid)
        if target is None or target.gen != gen:
            return
        if what == "node":
            target.count_state = state
            self._node_changed(target)
        elif 0 <= row < len(target.names):
            target.count_failed[row] = state
            self._cell_changed(target, row)

    @_slot
    def on_request_failed(self, ev: RequestFailed) -> None:
        """``requestFailed`` of the browse service: counts and tree storage sizes."""
        if ev.op == "count":
            self.on_count_failed(ev)
            return
        if ev.op != "storage":
            return
        out = self._storage_out.pop((ev.file_id, ev.path), None)
        if out is None:
            return
        nid, gen, row = out
        n = self._nodes.get(nid)
        if n is None or n.gen != gen or not 0 <= row < len(n.names):
            return
        n.sizes[row] = SIZE_NONE
        if ev.error.kind == _WORKER_UNAVAILABLE:
            n.size_notes[row] = _SIZE_UNAVAILABLE_NOTE
        else:
            n.size_notes[row] = f"Size not computed: {ev.error.user_message}"
        self._cell_changed(n, row)

    @_slot
    def on_worker_state(self, state: WorkerState) -> None:
        ok = state not in _UNAVAILABLE_STATES
        if ok == self._worker_ok:
            return
        self._worker_ok = ok
        nodes = list(self._nodes.values())
        if ok:
            for n in nodes:
                if n.count_state == _COUNT_UNAVAILABLE:
                    n.count_state = _COUNT_NONE
                if n.count_failed:
                    n.count_failed = {
                        r: s for r, s in n.count_failed.items() if s != _COUNT_UNAVAILABLE
                    }
                for r in [r for r, note in n.size_notes.items() if note == _SIZE_UNAVAILABLE_NOTE]:
                    del n.size_notes[r]  # asked again when painted
                    n.sizes[r] = SIZE_PENDING
        for n in nodes:
            if n.expanded or n.names:
                self._sync_more(n)
        if ok:
            for n in nodes:
                if (
                    n.names
                    and n.base == 0
                    and n.total is None
                    and not n.exhausted
                    and n.count_state == _COUNT_NONE
                ):
                    self._request_node_count(n)
        self._all_changed()
        self._emit_partial()

    @property
    def worker_available(self) -> bool:
        return self._worker_ok

    # ============================================================== painting
    def rows_painted(self, first: int, last: int) -> None:
        """Called by ``FlatTreeView.paintEvent`` with the rows in the viewport. Records the
        range; the requests it causes run from a 0 ms timer (coalesced)."""
        try:
            count = self.rowCount()
            if count == 0 or self._closed:
                self._painted = None
                return
            first = max(0, first)
            last = min(last, count - 1)
            if last < first:
                return
            if self._painted is not None and self._painted[0] != first:
                self._scrolled_at = _now()
            self._painted = (first, last)
            if not self._paint_timer.isActive():
                self._paint_timer.start(0)
        except Exception:
            log_override_error(self, "rows_painted")

    def _on_painted(self) -> None:
        try:
            self._process_painted()
        except Exception:
            log_override_error(self, "_on_painted")

    def _process_painted(self) -> None:
        rng = self._painted
        if rng is None or self._closed:
            return
        count = self.rowCount()
        first, last = max(0, rng[0]), min(rng[1], count - 1)
        if last < first:
            return
        now = _now()
        filtering = self._fsegs is not None
        tails: dict[int, FNode] = {}
        painted_groups: set[tuple[int, int]] = set()
        wanted_any = False
        slow = False
        for f in range(first, last + 1):
            loc = self._loc(f)
            if loc is None:
                continue
            n, r = loc
            if n.parent is None or not 0 <= r < len(n.names):
                continue
            k = n.kinds[r]
            if not filtering and r == len(n.names) - 1 and not n.exhausted:
                tails[n.id] = n
            if k == Kind.CYCLE:
                continue
            key = (n.id, r)
            if key in self._badges:
                self._badges.move_to_end(key)
            elif key not in self._overflow:
                req = self._requested.get(n.id)
                stale = now - self._requested_at.get(n.id, now) > BADGE_RESEND_S
                if req is None or r not in req or stale:
                    self._wanted.setdefault(n.id, set()).add(r)
                    wanted_any = True
                    rec = self._files.get(n.file_id)
                    slow = slow or (rec is not None and rec.slow_badges)
                continue
            if k == Kind.DATASET and n.sizes[r] == SIZE_PENDING:
                self._request_storage(n, r)
            elif (
                k == Kind.GROUP
                and not filtering
                and self._worker_ok
                and not self._counted_row(n, r)
            ):
                painted_groups.add(key)
                self._count_seen.setdefault(key, now)
        for n in tails.values():
            self._request_page(n, Priority.PREFETCH)
        # Counts of rows that left the painted range are cancelled (4.6).
        for ckey, out in list(self._counts_out.items()):
            if out[0] == "row" and (out[1], out[3]) not in painted_groups:
                del self._counts_out[ckey]
                self._browse.cancel_count(ckey[0], ckey[1])
        self._count_seen = {k: v for k, v in self._count_seen.items() if k in painted_groups}
        if self._count_seen and not self._count_timer.isActive():
            self._count_timer.start(COUNT_PAINT_MS)
        if wanted_any:
            if slow:
                interval = BADGE_DEBOUNCE_SLOW_MS
            elif (now - self._scrolled_at) * 1000.0 < SCROLL_RECENT_MS:
                interval = BADGE_DEBOUNCE_SCROLL_MS
            else:
                interval = BADGE_DEBOUNCE_IDLE_MS
            if interval > 0 or not self._badge_timer.isActive():
                self._badge_timer.start(interval)

    def _flush_badges(self) -> None:
        try:
            self._send_badges()
        except Exception:
            log_override_error(self, "_flush_badges")

    def _send_badges(self) -> None:
        wanted, self._wanted = self._wanted, {}
        if self._closed:
            return
        rng = self._painted
        filtering = self._fsegs is not None
        now = _now()
        for nid, rows in wanted.items():
            n = self._nodes.get(nid)
            if n is None:
                continue
            count = len(n.names)
            outstanding = self._requested.get(nid, set())
            candidates = sorted(
                r
                for r in rows | outstanding
                if 0 <= r < count and not self._has_badge(nid, r) and n.kinds[r] != Kind.CYCLE
            )
            if not filtering and rng is not None:
                if not self._shown(n):
                    continue
                height = rng[1] - rng[0] + 1
                lo, hi = rng[0] - height, rng[1] + height
                base = self._flat_base(n)
                candidates = [r for r in candidates if lo <= base + self._offset_in(n, r) <= hi]
            if not candidates:
                continue
            self._requested[nid] = set(candidates)
            self._requested_at[nid] = now
            self._browse.request_badges(
                n.file_id,
                n.id,
                n.gen,
                n.path(),
                [(r, n.names[r], n.kinds[r]) for r in candidates],
            )

    def _on_count_timer(self) -> None:
        try:
            self._send_counts()
        except Exception:
            log_override_error(self, "_on_count_timer")

    def _send_counts(self) -> None:
        if self._closed or not self._worker_ok:
            return
        now = _now()
        rows_out = sum(1 for out in self._counts_out.values() if out[0] == "row")
        waiting: list[float] = []
        for key, seen in list(self._count_seen.items()):
            age_ms = (now - seen) * 1000.0
            if age_ms < COUNT_PAINT_MS * 0.999:
                waiting.append(COUNT_PAINT_MS - age_ms)
                continue
            if rows_out >= MAX_COUNTS_OUTSTANDING:
                break
            nid, r = key
            n = self._nodes.get(nid)
            if n is None or not 0 <= r < len(n.names) or n.kinds[r] != Kind.GROUP:
                self._count_seen.pop(key, None)
                continue
            if self._counted_row(n, r):
                self._count_seen.pop(key, None)
                continue
            path = _join(n.path(), n.names[r])
            ckey = (n.file_id, path)
            if ckey in self._counts_out:
                continue
            self._count_seen.pop(key, None)
            self._counts_out[ckey] = ("row", n.id, n.gen, r)
            rows_out += 1
            self._browse.request_count(n.file_id, path, None)
        if waiting:
            self._count_timer.start(max(1, int(min(waiting)) + 1))

    def _on_loading_timer(self) -> None:
        try:
            now = _now()
            remaining: list[float] = []
            for nid in list(self._loading):
                n = self._nodes.get(nid)
                if n is None or not n.pending or n.names:
                    self._loading.discard(nid)
                    continue
                age_ms = (now - n.pending_since) * 1000.0
                if age_ms >= LOADING_DELAY_MS * 0.999:
                    self._loading.discard(nid)
                    n.loading_visible = True
                    self._state_changed(n)
                else:
                    remaining.append(LOADING_DELAY_MS - age_ms)
            if remaining:
                self._loading_timer.start(max(1, int(min(remaining)) + 1))
        except Exception:
            log_override_error(self, "_on_loading_timer")

    # ============================================================== lookup API
    def ref_at(self, flat: int) -> RowRef | None:
        loc = self._loc(flat)
        return self._ref(*loc) if loc is not None else None

    def node_at(self, flat: int) -> tuple[FNode, int] | None:
        """``(node, local row)`` of a flat row (local -1 / len(names): MORE rows; the
        invisible root's rows are file rows)."""
        return self._loc(flat)

    def node_by_id(self, node_id: int) -> FNode | None:
        return self._nodes.get(node_id)

    def file_path(self, file_id: int) -> str | None:
        rec = self._files.get(file_id)
        return rec.path if rec is not None else None

    def file_kind(self, file_id: int) -> Kind | None:
        rec = self._files.get(file_id)
        return rec.kind if rec is not None else None

    def _existing_node(self, file_id: int, path: str) -> FNode | None:
        """The node of ``path`` if it exists, without building name indexes."""
        rec = self._files.get(file_id)
        if rec is None:
            return None
        n = rec.node
        norm = normalize_path(path)
        if norm == "/":
            return n
        for name in norm[1:].split("/"):
            r = self._find_row(n, name)
            if r is None:
                return None
            child = n.children.get(r)
            if child is None:
                return None
            n = child
        return n

    @staticmethod
    def _find_row(n: FNode, name: str) -> int | None:
        if n.index is not None:
            return n.index.get(name)
        try:
            return n.names.index(name)
        except ValueError:
            return None

    def node_for(self, file_id: int, path: str) -> FNode | None:
        """The node of group ``path`` (``"/"``: the file root) if it was expanded once."""
        rec = self._files.get(file_id)
        if rec is None:
            return None
        n = rec.node
        norm = normalize_path(path)
        if norm == "/":
            return n
        for name in norm[1:].split("/"):
            r = self.local_row(n, name)
            if r is None:
                return None
            child = n.children.get(r)
            if child is None:
                return None
            n = child
        return n

    def local_row(self, node: FNode, name: str) -> int | None:
        """Local row of link ``name`` in ``node`` (loaded rows only). Builds the node's name
        index on first use, charging :data:`LOCAL_ROW_BYTES` per row; when the budget refuses,
        a linear search answers instead."""
        if node.parent is None:
            return None
        if node.index is None:
            cost = LOCAL_ROW_BYTES * len(node.names)
            if node.names and self._grow(node, cost):
                node.index = {nm: i for i, nm in enumerate(node.names)}
                node.index_bytes = cost
            else:
                return self._find_row(node, name)
        return node.index.get(name)

    def flat_row_of(self, file_id: int, path: str) -> int | None:
        """Flat row of ``path`` in file ``file_id`` if it is visible now (filter aware)."""
        rec = self._files.get(file_id)
        if rec is None:
            return None
        norm = normalize_path(path)
        if norm == "/":
            return self._visible_flat(self._root, self._file_row(rec))
        n = rec.node
        parts = norm[1:].split("/")
        for i, name in enumerate(parts):
            r = self.local_row(n, name)
            if r is None:
                return None
            if i == len(parts) - 1:
                return self._visible_flat(n, r)
            child = n.children.get(r)
            if child is None:
                return None
            n = child
        return None

    def parent_flat(self, flat: int) -> int | None:
        """Flat row of the group (or file) row that holds row ``flat``."""
        loc = self._loc(flat)
        if loc is None:
            return None
        n, _r = loc
        if n.parent is None:
            return None
        return self._own_flat(n)

    def flat_of_sibling(self, flat: int, local: int) -> int | None:
        """Flat row of local row ``local`` of the node holding row ``flat`` (None if that
        row is not visible, e.g. filtered out)."""
        loc = self._loc(flat)
        if loc is None:
            return None
        n, _r = loc
        if not 0 <= local < len(n.names):
            return None
        return self._visible_flat(n, local)

    def sibling_names(self, flat: int) -> tuple[list[str], int, int] | None:
        """``(names, local row, flat row of local row 0)`` of the node holding ``flat``, for
        type-ahead (file rows: the display names of the open files)."""
        loc = self._loc(flat)
        if loc is None:
            return None
        n, r = loc
        names = n.names
        if not names:
            return None
        first = self._visible_flat(n, 0)
        return names, r, first if first is not None else -1

    def group_stats(self, file_id: int, path: str) -> GroupStats | None:
        """What the tree knows about group ``path`` without I/O (``GroupStatsSource``):
        whether its row can be expanded (not a hard-link cycle or link row) and is expanded
        (or loading) now, and its loaded rows."""
        node = self._existing_node(file_id, path)
        if node is None:
            norm = normalize_path(path)
            if norm == "/":
                return None
            parent_path, _, name = norm.rpartition("/")
            parent = self._existing_node(file_id, parent_path or "/")
            if parent is None:
                return None
            r = self._find_row(parent, name)
            if r is None:
                return None
            count = parent.counts.get(r)
            if parent.kinds[r] != Kind.GROUP:  # a cycle or link row: the tree never expands it
                return GroupStats(0, 0, count, count == 0, 0, 0, 0, 0, expandable=False)
            if count is None:
                return None
            return GroupStats(0, 0, count, count == 0, 0, 0, 0, 0)
        expanded = self._node_state(node) in (RowState.EXPANDED, RowState.LOADING)
        kinds = node.kinds
        groups = kinds.count(Kind.GROUP) + kinds.count(Kind.CYCLE)
        datasets = kinds.count(Kind.DATASET)
        links = sum(kinds.count(k) for k in _LINK_KINDS)
        others = len(kinds) - groups - datasets - links
        return GroupStats(
            len(node.names),
            node.base,
            node.total,
            node.exhausted,
            groups,
            datasets,
            links,
            others,
            expanded=expanded,
        )

    def files(self) -> list[tuple[int, str]]:
        """``(file_id, display name)`` of every file row, in row order."""
        return [(fid, self._files[fid].display_name) for fid in self._order]

    def expanded_paths(self, file_id: int) -> list[str]:
        """Paths of the file's expanded groups, parents first (``"/"`` when the file row is
        expanded)."""
        rec = self._files.get(file_id)
        if rec is None:
            return []
        out: list[str] = []
        stack = [rec.node]
        while stack:
            n = stack.pop()
            if not n.expanded:
                continue
            out.append(n.path())
            stack.extend(n.children[r] for r in reversed(n.exp_rows))
        return out

    @property
    def store_version(self) -> int:
        """Bumped whenever loaded names change (the filter's narrowing checks it)."""
        return self._version

    @property
    def loaded_rows(self) -> int:
        return self._loaded_rows

    def partial_text(self) -> str:
        """The tree footer's partial-state line (empty when everything loaded is complete)."""
        if not self._partial:
            return ""
        if len(self._partial) == 1:
            n = self._nodes.get(next(iter(self._partial)))
            if n is None:
                return ""
            where = display_text(n.path())
            if len(self._order) > 1:
                rec = self._files.get(n.file_id)
                if rec is not None:
                    where += f" of {display_text(rec.display_name)}"
            loaded = len(n.names)
            if n.total is not None:
                return f"{loaded:,} of {n.total:,} links loaded in {where}"
            return f"{loaded:,} links loaded in {where} (more not loaded yet)"
        return (
            f"{self._loaded_rows:,} links loaded; "
            f"{len(self._partial):,} groups are not fully loaded"
        )

    def incomplete_nodes(self) -> int:
        """Loaded groups whose links are not all loaded (the filter's partial note)."""
        return sum(1 for n in self._nodes.values() if (n.names or n.base) and not n.exhausted)

    # ============================================================== filter
    @property
    def filtering(self) -> bool:
        return self._fsegs is not None

    def loaded_names(self) -> Iterator[tuple[FNode, list[str]]]:
        """Every node with loaded links and its names list (not copied)."""
        for n in list(self._nodes.values()):
            if n.names:
                yield n, n.names

    def apply_filter(self, result: FilterResult | None) -> None:
        """Show ``result`` (matches and their ancestors) or, with None, the tree again. One
        model reset; the view restores the selection."""
        self.beginResetModel()
        try:
            self._invalidate()
            if result is None:
                self._fsegs = None
                self._fstarts = array.array("q")
                self._ftotal = 0
                self._fnodes = set()
                self._fmatch = {}
                self._fquery = ""
                self._fbynode = {}
            else:
                segs: list[tuple[FNode, array.array[int]]] = []
                starts: array.array[int] = array.array("q")
                bynode: dict[int, list[int]] = {}
                total = 0
                for nid, rows in result.segments:
                    node = self._root if nid == self._root.id else self._nodes.get(nid)
                    if node is None or not len(rows):
                        continue
                    bynode.setdefault(node.id, []).append(len(segs))
                    starts.append(total)
                    segs.append((node, rows))
                    total += len(rows)
                self._fsegs = segs
                self._fstarts = starts
                self._ftotal = total
                self._fnodes = {node.id for node, _ in segs}
                self._fmatch = result.matches
                self._fquery = result.query.casefold()
                self._fbynode = bynode
            self._painted = None
        finally:
            self.endResetModel()

    @property
    def root_node_id(self) -> int:
        return self._root.id

    def _drop_filter_file(self, file_id: int, row: int) -> None:
        """Remove a closed file's rows from the filtered view (inside a model reset); ``row``
        is the file row that was removed (later file rows moved up by one)."""
        if self._fsegs is None:
            return
        segs: list[tuple[FNode, array.array[int]]] = []
        starts: array.array[int] = array.array("q")
        bynode: dict[int, list[int]] = {}
        total = 0
        root = self._root
        for node, seg_rows in self._fsegs:
            rows = seg_rows
            if node is root:
                rows = array.array("i", [r if r < row else r - 1 for r in seg_rows if r != row])
            elif node.file_id == file_id or node.id not in self._nodes:
                continue
            if not len(rows):
                continue
            bynode.setdefault(node.id, []).append(len(segs))
            starts.append(total)
            segs.append((node, rows))
            total += len(rows)
        self._fsegs = segs
        self._fstarts = starts
        self._ftotal = total
        self._fnodes = {node.id for node, _ in segs}
        self._fbynode = bynode
        self._fmatch = {k: v for k, v in self._fmatch.items() if k in self._nodes}

    # ============================================================== lifetime
    def close(self) -> None:
        """Stop timers and release every lease (window shutdown)."""
        self._closed = True
        for timer in (
            self._paint_timer,
            self._badge_timer,
            self._count_timer,
            self._loading_timer,
            self._open_timer,
            self._reexpand_timer,
        ):
            timer.stop()
        for n in self._nodes.values():
            if n.lease is not None:
                n.lease.release()
                n.lease = None
        self._badges.clear()
        self._overflow.clear()
        self._badge_errors.clear()
        self._badge_lease.release()


def connect_browse(model: FlatTreeModel, browse: Any) -> None:
    """Connect a ``BrowseService`` (or ``FakeBrowse``) to the model: the ONLY place its
    result signals reach the tree. Call it before connecting anything else to the service:
    Qt calls slots in connection order, and controllers wait on the model's own
    ``pageApplied`` / ``fileReady`` / ``fileFailed`` so the rows exist when they look."""
    pairs: Sequence[tuple[str, Callable[..., Any]]] = (
        ("fileOpening", model.add_opening),
        ("fileOpened", model.on_file_opened),
        ("fileOpenFailed", model.on_file_failed),
        ("fileClosed", model.on_file_closed),
        ("fileRefreshed", model.on_file_refreshed),
        ("fileStateChanged", model.on_file_state),
        ("pageReady", model.on_page),
        ("pageFailed", model.on_page_failed),
        ("badgesReady", model.on_badges),
        ("countReady", model.on_count),
        ("requestFailed", model.on_request_failed),
        ("storageSizeReady", model.on_storage_size),
        ("displayNameChanged", model.on_display_name),
        ("workerStateChanged", model.on_worker_state),
    )
    for signal_name, slot in pairs:
        getattr(browse, signal_name).connect(slot)

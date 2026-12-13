"""Instant filter over the tree's *loaded* names (contract 4.6, filter rules). UI thread only.

A case-insensitive (``casefold``) substring match over every loaded group's names; the result
shows the matches plus their ancestors, as a list of ``(node_id, local rows)`` segments in
display order that the model maps flat rows through. ``QSortFilterProxyModel`` took 9-13 s per
keystroke at 1M rows; a plain Python scan of 2M names takes 63-77 ms, so the scan runs in slices
of :data:`FILTER_SLICE_ROWS` names (about 2 ms each) from a 0 ms timer, and a query that extends
the previous one re-tests only the previous matches (0.2-6.4 ms) [T14].

``TreeFilter`` is the pure scan (a generator, one slice per ``next()``); ``FilterController``
owns the debounce, the slicing timer, abandoning a scan on a newer keystroke and re-running
after pages arrive while filtering.
"""

from __future__ import annotations

import array
import bisect
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QLineEdit

from tinyh5.ui.theme import log_override_error

if TYPE_CHECKING:
    from tinyh5.ui.tree.model import FlatTreeModel, FNode

__all__ = [
    "FILTER_DEBOUNCE_MS",
    "FILTER_SLICE_ROWS",
    "FilterController",
    "FilterResult",
    "TreeFilter",
]

log = logging.getLogger(__name__)

#: Quiet time after a keystroke before the scan starts (ms). Read at call time.
FILTER_DEBOUNCE_MS = 150
#: Names tested per slice (one ``next()`` of the scan); also the type-ahead scan limit.
FILTER_SLICE_ROWS: Final = 50_000

_EMPTY: Final[array.array[int]] = array.array("i")


@dataclass(frozen=True, slots=True, eq=False)
class FilterResult:
    query: str
    matches: dict[int, array.array[int]]  #: node_id -> matching local rows ('i'), ascending
    segments: list[tuple[int, array.array[int]]]  #: (node_id, local rows) in display order
    starts: array.array[int]  #: flat start of each segment ('q')
    total: int  #: rows shown (matches and their ancestors)
    matched: int
    scanned_rows: int  #: loaded names the result covers
    incomplete_nodes: int  #: loaded nodes that are not exhausted
    tested_rows: int = 0  #: names actually tested (fewer when narrowing)
    version: int = 0  #: the model's ``store_version`` when the scan started


class TreeFilter:
    """Pure Python matching over the model's columnar store, sliced."""

    def __init__(self, model: FlatTreeModel) -> None:
        self._model = model
        #: The finished scan's result (None until the generator is exhausted, or for "").
        self.result: FilterResult | None = None

    def start(self, query: str, previous: FilterResult | None) -> Iterator[None]:
        """A generator: each ``next()`` tests at most :data:`FILTER_SLICE_ROWS` names; when it
        is exhausted, :attr:`result` holds the result. ``previous`` is used for narrowing when
        ``query`` extends its query and nothing was loaded since."""
        self.result = None
        return self._run(query, previous)

    def _run(self, query: str, previous: FilterResult | None) -> Iterator[None]:
        model = self._model
        q = query.casefold()
        if not q:
            return
        version = model.store_version
        narrow = (
            previous is not None
            and previous.version == version
            and bool(previous.query)
            and q.startswith(previous.query.casefold())
        )
        matches: dict[int, array.array[int]] = {}
        budget = FILTER_SLICE_ROWS
        tested = 0
        if narrow and previous is not None:
            for nid, prev in previous.matches.items():
                node = model.node_by_id(nid)
                if node is None:
                    continue
                names = node.names
                hits: array.array[int] = array.array("i")
                i = 0
                while i < len(prev):
                    take = min(len(prev) - i, budget)
                    hits.extend(r for r in prev[i : i + take] if q in names[r].casefold())
                    i += take
                    tested += take
                    budget -= take
                    if budget <= 0:
                        yield
                        budget = FILTER_SLICE_ROWS
                if len(hits):
                    matches[nid] = hits
        else:
            for node, names in model.loaded_names():
                hits = array.array("i")
                a = 0
                n = len(names)
                while a < n:
                    b = min(n, a + budget)
                    hits.extend(i for i, s in enumerate(names[a:b], a) if q in s.casefold())
                    tested += b - a
                    budget -= b - a
                    a = b
                    if budget <= 0:
                        yield
                        budget = FILTER_SLICE_ROWS
                if len(hits):
                    matches[node.id] = hits
        segments, starts, total = _layout(model, matches)
        self.result = FilterResult(
            query=query,
            matches=matches,
            segments=segments,
            starts=starts,
            total=total,
            matched=sum(len(v) for v in matches.values()),
            scanned_rows=model.loaded_rows,
            incomplete_nodes=model.incomplete_nodes(),
            tested_rows=tested,
            version=version,
        )


def _layout(
    model: FlatTreeModel, matches: dict[int, array.array[int]]
) -> tuple[list[tuple[int, array.array[int]]], array.array[int], int]:
    """Segments (matches plus ancestors, display order), their flat starts and the total."""
    root_id = model.root_node_id
    desc: dict[int, set[int]] = {}  # node id -> rows whose child subtree has matches
    nodes: dict[int, FNode] = {}
    for nid in matches:
        n = model.node_by_id(nid)
        if n is None:
            continue
        nodes[nid] = n
        while n.parent is not None:
            p = n.parent
            marked = desc.setdefault(p.id, set())
            nodes[p.id] = p
            if n.row in marked:
                break
            marked.add(n.row)
            n = p
    segments: list[tuple[int, array.array[int]]] = []
    starts: array.array[int] = array.array("q")
    total = 0
    if root_id not in desc:
        return segments, starts, total
    sorted_desc = {nid: sorted(rows) for nid, rows in desc.items()}
    root = nodes[root_id]
    # Explicit stack (1,024-deep trees): (node, index into its descent rows, position in its
    # matches). A node's run is split at each descent row, whose child is listed next.
    stack: list[tuple[FNode, int, int]] = [(root, 0, 0)]
    while stack:
        node, di, pos = stack.pop()
        rows = matches.get(node.id, _EMPTY)
        ds = sorted_desc.get(node.id, ())
        if di < len(ds):
            a = ds[di]
            k = bisect.bisect_left(rows, a, pos)
            run = rows[pos:k]
            hit = k < len(rows) and rows[k] == a
            run.append(a)
            starts.append(total)
            segments.append((node.id, run))
            total += len(run)
            stack.append((node, di + 1, k + 1 if hit else k))
            child = node.children.get(a)
            if child is not None:
                stack.append((child, 0, 0))
        else:
            run = rows if pos == 0 else rows[pos:]
            if len(run):
                starts.append(total)
                segments.append((node.id, run))
                total += len(run)
    return segments, starts, total


class FilterController(QObject):
    """Debounced, time-sliced filtering driven by a line edit (UI thread).

    ``resultReady(FilterResult | None)`` follows every applied result (``None``: the filter was
    cleared). Escape in the line edit clears it.
    """

    resultReady = Signal(object)  # noqa: N815

    def __init__(self, model: FlatTreeModel, line_edit: QLineEdit) -> None:
        super().__init__(line_edit)
        self._model = model
        self._edit = line_edit
        self._filter = TreeFilter(model)
        self._gen: Iterator[None] | None = None
        self._query = ""
        self._last: FilterResult | None = None
        #: Wall time of each slice of the last scan (ms), for tests and the debug overlay.
        self.slice_ms: list[float] = []
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._begin)
        self._step = QTimer(self)
        self._step.setSingleShot(True)
        self._step.timeout.connect(self._on_step)
        line_edit.textChanged.connect(self.set_query)
        line_edit.installEventFilter(self)
        model.pageApplied.connect(self._store_changed)
        model.fileReady.connect(self._store_changed)

    @property
    def query(self) -> str:
        return self._query

    @property
    def result(self) -> FilterResult | None:
        """The applied result (None when not filtering)."""
        return self._last

    @property
    def running(self) -> bool:
        """A scan is pending (debounce) or in progress."""
        return self._gen is not None or self._debounce.isActive()

    def set_query(self, text: str) -> None:
        """Filter by ``text`` after the debounce; ``""`` restores the tree at once."""
        try:
            self._query = text
            self._abandon()
            if not text:
                if self._last is not None or self._model.filtering:
                    self._apply(None)
                return
            self._debounce.start(FILTER_DEBOUNCE_MS)
        except Exception:
            log_override_error(self, "set_query")

    def clear(self) -> None:
        """Empty the field (and so the filter)."""
        if self._edit.text():
            self._edit.clear()
        else:
            self.set_query("")

    def _abandon(self) -> None:
        self._debounce.stop()
        self._step.stop()
        self._gen = None

    def _begin(self) -> None:
        try:
            if not self._query:
                return
            previous = self._last if self._model.filtering else None
            self.slice_ms = []
            self._gen = self._filter.start(self._query, previous)
            self._step.start(0)
        except Exception:
            log_override_error(self, "_begin")

    def _on_step(self) -> None:
        try:
            gen = self._gen
            if gen is None:
                return
            t0 = time.perf_counter()
            try:
                next(gen)
            except StopIteration:
                self.slice_ms.append((time.perf_counter() - t0) * 1000.0)
                self._gen = None
                result = self._filter.result
                if result is not None and result.version != self._model.store_version:
                    self._last = None  # names changed during the scan: scan them all again
                    self._begin()
                    return
                self._apply(result)
                return
            self.slice_ms.append((time.perf_counter() - t0) * 1000.0)
            self._step.start(0)
        except Exception:
            self._gen = None
            log_override_error(self, "_on_step")

    def _apply(self, result: FilterResult | None) -> None:
        self._last = result
        self._model.apply_filter(result)
        self.resultReady.emit(result)

    def _store_changed(self, *_args: object) -> None:
        """Pages that arrive while filtering go into the store; filter again after the
        debounce [T14]."""
        try:
            if self._query and (self._model.filtering or self._gen is not None):
                self._abandon()
                self._debounce.start(FILTER_DEBOUNCE_MS)
        except Exception:
            log_override_error(self, "_store_changed")

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if (
                obj is self._edit
                and event.type() == QEvent.Type.KeyPress
                and isinstance(event, QKeyEvent)
                and event.key() == Qt.Key.Key_Escape
                and self._edit.text()
            ):
                self.clear()
                return True
            return False
        except Exception:
            log_override_error(self, "eventFilter")
            return False

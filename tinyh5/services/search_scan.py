"""The child side of the whole-file search: matching, batching and caps on ``core.linkwalk``
(Qt-free; Milestone 5b contract 4.2.2, 3.3 #2-#6).

The worker's ``SEARCH`` step job calls :func:`plan_search` (a walk of the file's root), then
:func:`search_step` once per step with the handle taken afresh, :func:`search_partial` after
each step that leaves work, :func:`search_result` at the end and :func:`close_search` in its
``finally`` (3.7).

**Matching** (3.3 #4, :class:`~tinyh5.services.search_types.SearchQuery`). Names are compared
``casefold``ed as a substring or a glob. In path scope the current frame's folded path is built
once per frame: a substring query tests it once (contained: every link of the frame matches) and
per link only its last ``len(q) - 1`` characters, ``"/"`` and the name, so the cost per link does
not grow with the depth; a glob tests the joined path per link (its cost grows with the path's
length, 11.2). Every link that matches is a hit (two hard links to one dataset are two hits); a
group not walked again carries ``detail`` ``"cycle"`` (an ancestor) or ``"repeat"``. With
``attr_names`` / ``attr_values`` the attribute names and fixed-length string values the walk
reports are matched too (``"attr_name"``, ``"attr_value"`` hits whose ``detail`` is the
attribute name or ``"name=value"``, clipped to 80 characters).

**Steps and the yield rule** (rule 67, 3.3 #3). :func:`yield_due` is a pure function of the
step's state: ``walked`` is the time the step walked *excluding* the restart skips ``s`` it paid
(measured by the walk). A step ends at a check when (a) a better-priority job waits and
``walked ≥ min(s, SEARCH_STEP_MS)`` (a stream of tree pages cannot starve the search: each waits
at most ``s`` + 50 ms), (b) an equal-priority job waits and ``walked ≥ max(SEARCH_STEP_MS, 2s)``,
or (c) ``walked ≥ max(SEARCH_PROGRESS_MS, 2s)`` (a part is due). So restart skips cost at most a
third of a step that ends for progress or an equal job, at any group size (the B1 regime of
revision 1, where steps of a few ms restarting in a 2,000,000-link old-style group would have
spent about 400 s in skips [C5B]). Hits between parts accumulate in the step's batch, bounded by
the result caps.

**Caps** (3.3 #6). The search stops with ``"results"`` when a hit beyond ``spec.max_results``
(10,000) is found, ``"bytes"`` when one would take the kept hits past ``spec.max_bytes`` (8 MiB of
:func:`~tinyh5.services.search_types.hit_bytes`), ``"visited"`` or ``"memory"`` when the walk
stops so, and ``"memory"`` when the lease cannot grow for a hit. A cap is seen at the walk's next
check (at most :data:`~tinyh5.core.linkwalk.WALK_CHECK_UNITS` more units are walked, and their
hits are dropped).

**Memory** (3.8). One lease in the child's ``read_scratch`` (borrowing) holds the walk's measured
bytes (frames, names, pending lists, the current path, recorded addresses, error samples), the
unsent batch (``hit_bytes`` per hit) and the folded path prefix of path scope; the batch's bytes
are returned when a part is taken. :func:`close_search` releases it (idempotent).

Thread: the worker (or a test), one thread per state.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from tinyh5.core import linkwalk
from tinyh5.core.budget import READ_SCRATCH, BudgetLease, MemoryBudget
from tinyh5.services.search_types import (
    SEARCH_PROGRESS_MS,
    SEARCH_SAMPLE_PATH_CHARS,
    SEARCH_STEP_MS,
    SearchDone,
    SearchHit,
    SearchPart,
    SearchQuery,
    SearchSpec,
    StopReason,
    clip_detail,
    hit_bytes,
)

if TYPE_CHECKING:
    from tinyh5.core.filehandle import FileHandle

__all__ = [
    "SearchState",
    "close_search",
    "plan_search",
    "search_partial",
    "search_result",
    "search_step",
    "yield_due",
]


def yield_due(
    walked_ms: float,
    skip_ms: float,
    *,
    better_waiting: Callable[[], bool],
    others_waiting: Callable[[], bool],
) -> bool:
    """Whether a search step ends at this check (3.3 #3's rules (a), (b), (c)); pure: it only
    asks the two callables, and only when their rule's walking time is reached."""
    if walked_ms >= max(float(SEARCH_PROGRESS_MS), 2.0 * skip_ms):  # (c) a part is due
        return True
    if walked_ms >= min(skip_ms, SEARCH_STEP_MS) and better_waiting():  # (a)
        return True
    return walked_ms >= max(SEARCH_STEP_MS, 2.0 * skip_ms) and others_waiting()  # (b)


@dataclass(slots=True, eq=False)
class SearchState:
    """The walk, the query, the unsent batch, the counts and the lease (child only)."""

    spec: SearchSpec
    query: SearchQuery
    walk: linkwalk.WalkState
    lease: BudgetLease
    started: float
    batch: list[SearchHit] = field(default_factory=list)
    batch_bytes: int = 0
    hits: int = 0  #: hits kept (sent and unsent)
    kept_bytes: int = 0  #: their hit_bytes
    stopped: StopReason | None = None
    done: bool = False
    capped: bool = False  #: a cap was reached: the walk stops at its next check
    closed: bool = False
    _matcher: _Matcher | None = field(default=None, repr=False)


def _stop(state: SearchState, reason: StopReason) -> None:
    if state.stopped is None:
        state.stopped = reason
    state.capped = True


def _add(state: SearchState, hit: SearchHit) -> None:
    """Keep a hit within the caps, its bytes in the lease."""
    if state.capped:
        return
    spec = state.spec
    if state.hits >= spec.max_results:
        _stop(state, "results")
        return
    nbytes = hit_bytes(hit)
    if state.kept_bytes + nbytes > spec.max_bytes:
        _stop(state, "bytes")
        return
    if not state.lease.grow(nbytes, borrow=True):
        _stop(state, "memory")
        return
    state.batch.append(hit)
    state.batch_bytes += nbytes
    state.hits += 1
    state.kept_bytes += nbytes


class _Matcher:
    """The walk's ``on_link`` / ``on_attr`` for one search, with the per-frame path prefix of
    path scope."""

    __slots__ = (
        "contains",
        "folded",
        "path_scope",
        "pattern",
        "prefix",
        "prefix_bytes",
        "source",
        "state",
        "substring",
        "tail",
    )

    def __init__(self, state: SearchState) -> None:
        query = state.query
        self.state = state
        self.folded = query.folded
        self.substring = query.mode == "substring"
        self.path_scope = query.scope == "path"
        self.pattern = None if self.substring else query.pattern()
        self.source: str | None = None  #: the walk's cached frame path the prefix was built from
        self.prefix = ""  #: folded path of the current frame ("" for the root "/")
        self.tail = ""  #: its last len(q) - 1 characters
        self.contains = False  #: substring query contained in the prefix
        self.prefix_bytes = 0

    def on_link(self, event: linkwalk.LinkEvent) -> None:
        state = self.state
        if state.capped:
            return
        match: Literal["name", "path"]
        if self.path_scope:
            if not self._path_matches(event.name):
                return
            match = "path"
        else:
            folded = event.name.casefold()
            if self.pattern is None:
                if self.folded not in folded:
                    return
            elif self.pattern.match(folded) is None:
                return
            match = "name"
        cycle = event.cycle
        detail = "" if cycle is None else ("cycle" if cycle == "ancestor" else "repeat")
        _add(state, SearchHit(linkwalk.event_path(state.walk, event), event.kind, match, detail))

    def on_attr(self, event: linkwalk.AttrEvent) -> None:
        state = self.state
        if state.capped:
            return
        query = state.query
        link = event.link
        path: str | None = None
        if query.attr_names and query.matches_text(event.name):
            path = linkwalk.event_path(state.walk, link)
            _add(state, SearchHit(path, link.kind, "attr_name", clip_detail(event.name)))
        text = event.text
        if query.attr_values and text is not None and query.matches_text(text):
            if path is None:
                path = linkwalk.event_path(state.walk, link)
            detail = clip_detail(f"{event.name}={text}")
            _add(state, SearchHit(path, link.kind, "attr_value", detail))

    def _path_matches(self, name: str) -> bool:
        source = linkwalk.frame_path(self.state.walk)
        if source is not self.source:
            self._set_prefix(source)
        if self.pattern is None:
            return self.contains or self.folded in self.tail + "/" + name.casefold()
        return self.pattern.match(self.prefix + "/" + name.casefold()) is not None

    def _set_prefix(self, source: str) -> None:
        """Fold the current frame's path once per frame (its bytes in the lease)."""
        state = self.state
        prefix = "" if source == "/" else source.casefold()
        keep = len(self.folded) - 1
        tail = prefix[max(0, len(prefix) - keep) :] if keep > 0 else ""
        nbytes = sys.getsizeof(prefix) + sys.getsizeof(tail) if prefix else 0
        delta = nbytes - self.prefix_bytes
        if delta > 0 and not state.lease.grow(delta, borrow=True):
            _stop(state, "memory")
            nbytes = self.prefix_bytes
        elif delta < 0:
            state.lease.shrink(state.lease.nbytes + delta)
        self.prefix_bytes = nbytes
        self.source = source
        self.prefix = prefix
        self.tail = tail
        self.contains = self.pattern is None and self.folded in prefix

    def release(self) -> None:
        self.source = None
        self.prefix = ""
        self.tail = ""
        self.prefix_bytes = 0


def plan_search(handle: FileHandle, spec: SearchSpec, budget: MemoryBudget) -> SearchState:
    """A search of the whole file (a walk at ``/``), its lease in ``read_scratch``. Raises
    ``ValueError`` for an invalid query, :class:`~tinyh5.core.errors.TinyH5Error` when the file
    cannot be walked."""
    query = SearchQuery.parse(spec.text, attr_names=spec.attr_names, attr_values=spec.attr_values)
    attrs: linkwalk.AttrMode = (
        "values" if spec.attr_values else ("names" if spec.attr_names else "none")
    )
    lease = budget.reserve(READ_SCRATCH, 0, borrow=True)
    try:
        walk = linkwalk.start_walk(
            handle, "/", attrs=attrs, reserve=lambda n: lease.grow(n, borrow=True)
        )
    except BaseException:
        lease.release()
        raise
    state = SearchState(spec=spec, query=query, walk=walk, lease=lease, started=time.perf_counter())
    state._matcher = _Matcher(state)
    return state


def search_step(
    state: SearchState,
    handle: FileHandle,
    *,
    check: Callable[[], None],
    better_waiting: Callable[[], bool],
    others_waiting: Callable[[], bool],
    clock: Callable[[], float] = time.perf_counter,
) -> bool:
    """One step of the walk (until :func:`yield_due` or a cap ends it); ``True`` while the
    search is not done. Raises what the walk raises (``Cancelled`` from ``check``,
    :class:`~tinyh5.core.errors.FileChangedError`, a gone file's error)."""
    if state.done or state.closed:
        return False
    matcher = state._matcher
    if matcher is None:
        raise RuntimeError("search_step needs a state from plan_search")

    def should_yield(walked_ms: float, skip_ms: float) -> bool:
        if state.capped:
            return True
        return yield_due(
            walked_ms,
            skip_ms,
            better_waiting=better_waiting,
            others_waiting=others_waiting,
        )

    walk = state.walk
    more = linkwalk.walk_step(
        handle,
        walk,
        on_link=matcher.on_link,
        on_attr=matcher.on_attr,
        check=check,
        should_yield=should_yield,
        clock=clock,
    )
    if state.capped or not more:
        state.done = True
        if state.stopped is None:
            state.stopped = walk.stopped
    return not state.done


def _clip_path(path: str) -> str:
    limit = SEARCH_SAMPLE_PATH_CHARS
    return path if len(path) <= limit else "…" + path[-limit:]


def _take_batch(state: SearchState) -> tuple[SearchHit, ...]:
    hits = tuple(state.batch)
    state.batch.clear()
    drained, state.batch_bytes = state.batch_bytes, 0
    if drained and not state.lease.released:
        state.lease.shrink(max(0, state.lease.nbytes - drained))
    return hits


def search_partial(state: SearchState) -> SearchPart:
    """The step's batch (taken: its bytes are returned to the lease) and the counters."""
    walk = state.walk
    return SearchPart(
        search_id=state.spec.search_id,
        hits=_take_batch(state),
        links=walk.links,
        groups=walk.groups,
        objects=walk.objects,
        errors=walk.errors,
        current=_clip_path(linkwalk.frame_path(walk, keep=False)),
    )


def search_result(state: SearchState) -> SearchDone:
    """The reply: the hits not yet sent, the counters, the error samples, the stop reason."""
    walk = state.walk
    return SearchDone(
        search_id=state.spec.search_id,
        hits=_take_batch(state),
        links=walk.links,
        groups=walk.groups,
        objects=walk.objects,
        errors=walk.errors,
        error_samples=tuple(walk.error_samples),
        stopped=state.stopped,
        elapsed_ms=(time.perf_counter() - state.started) * 1000.0,
    )


def close_search(state: SearchState) -> None:
    """Release the lease and drop the batch; idempotent."""
    state.closed = True
    state.done = True
    state.batch.clear()
    state.batch_bytes = 0
    if state._matcher is not None:
        state._matcher.release()
    state.lease.release()

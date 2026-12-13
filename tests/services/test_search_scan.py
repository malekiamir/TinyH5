"""``services.search_scan`` (Milestone 5b contract 4.2.2, 3.3 #2-#6, rule 67, 8.1.2): the child
side of the whole-file search, in process.

* Hits equal the walk oracle (``tests/core/walk_oracle.py``) filtered by the query, on zoo.h5 and
  wide_group.h5: names, globs, path scope (the per-frame substring shortcut), attribute names and
  fixed-length values; the result, byte, visited and memory caps.
* The yield rule: :func:`~tinyh5.services.search_scan.yield_due` as a matrix, then on a real walk
  under a simulated clock whose resumed iterations cost an injected restart skip (0, 5, 300 ms),
  then as a model of whole walks of 10^4 to 10^7 links (the B1 property, with negative controls
  that reproduce revision 1's quadratic regimes), then as wall time on a 20,000-link group.
* The lease: grown by the walk and the batch, shrunk when a part is taken, released by
  ``close_search`` (idempotent).
"""

from __future__ import annotations

import fnmatch
import functools
import itertools
import math
import random
import re
import statistics
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import h5py
import pytest
from h5py import h5g

from tests.conftest import FixtureStore, property_trials
from tests.core import walk_oracle as wo
from tests.timing import limit
from tinyh5.core import linkwalk as lw
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.util import KiB, MiB
from tinyh5.services import search_scan as ss
from tinyh5.services.io_service import check_plain
from tinyh5.services.search_types import (
    SEARCH_MAX_RESULTS,
    SEARCH_PROGRESS_MS,
    SEARCH_RESULT_MAX_BYTES,
    SEARCH_STEP_MS,
    SearchDone,
    SearchHit,
    SearchPart,
    SearchSpec,
    hit_bytes,
)

type HitKey = tuple[str, int, str, str]


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


def _open(path: Path | str, budget: MemoryBudget) -> LocalH5File:
    handle = LocalH5File(path, budget)
    handle.open()
    return handle


@pytest.fixture
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with _open(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        yield handle


@pytest.fixture
def wide(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with _open(fixtures.path("wide_group", "wide_group.h5"), budget) as handle:
        yield handle


def _never() -> bool:
    return False


def _always() -> bool:
    return True


def _nothing() -> None:
    return None


@dataclass
class _Run:
    state: ss.SearchState
    parts: list[SearchPart]
    done: SearchDone
    steps: int

    def hits(self) -> list[SearchHit]:
        return [h for part in self.parts for h in part.hits] + list(self.done.hits)

    def keys(self) -> list[HitKey]:
        return sorted((h.path, h.kind, h.match, h.detail) for h in self.hits())


def _search(
    handle: LocalH5File,
    text: str,
    budget: MemoryBudget,
    *,
    attr_names: bool = False,
    attr_values: bool = False,
    max_results: int = SEARCH_MAX_RESULTS,
    max_bytes: int = SEARCH_RESULT_MAX_BYTES,
    better: Callable[[], bool] = _never,
    others: Callable[[], bool] = _never,
    check: Callable[[], None] = _nothing,
) -> _Run:
    spec = SearchSpec(1, text, attr_names, attr_values, max_results, max_bytes)
    state = ss.plan_search(handle, spec, budget)
    parts: list[SearchPart] = []
    steps = 0
    try:
        while True:
            steps += 1
            more = ss.search_step(
                state, handle, check=check, better_waiting=better, others_waiting=others
            )
            if not more:
                break
            parts.append(ss.search_partial(state))
            assert steps < 100_000
        done = ss.search_result(state)
    finally:
        ss.close_search(state)
    return _Run(state, parts, done, steps)


# ---------------------------------------------------------------------------------------------
# hits against the oracle
# ---------------------------------------------------------------------------------------------
@functools.cache
def _oracle(path: str, attrs: str) -> wo.OracleWalk:
    return wo.oracle_walk(path, attrs=attrs)


def _clip(text: str) -> str:
    return text if len(text) <= 80 else text[:79] + "…"


def _expected(path: str, text: str, *, attr_names: bool, attr_values: bool) -> list[HitKey]:
    """The oracle's links (and attributes) that ``text`` matches, by its own matcher."""
    attrs = "values" if attr_values else ("names" if attr_names else "none")
    oracle = _oracle(path, attrs)
    folded = text.strip().casefold()
    path_scope = "/" in folded
    if any(c in folded for c in "*?["):
        rx = re.compile(fnmatch.translate(f"*{folded}*" if path_scope else folded))

        def match(subject: str) -> bool:
            return rx.match(subject.casefold()) is not None

    else:

        def match(subject: str) -> bool:
            return folded in subject.casefold()

    cycle = {"ancestor": "cycle", "repeat": "repeat", None: ""}
    out: list[HitKey] = [
        (link.path, link.kind, "path" if path_scope else "name", cycle[link.cycle])
        for link in oracle.links
        if match(link.path if path_scope else link.name)
    ]
    kinds = {link.path: link.kind for link in oracle.links} | {"/": wo.GROUP}
    for obj, name, value in oracle.attrs:
        if attr_names and match(name):
            out.append((obj, kinds[obj], "attr_name", _clip(name)))
        if attr_values and value is not None and match(value):
            out.append((obj, kinds[obj], "attr_value", _clip(f"{name}={value}")))
    return sorted(out)


ZOO_QUERIES: Final = (
    ("a", False, False),
    ("TEMP", False, False),
    ("link", False, False),
    ("é", False, False),
    ("c*", False, False),
    ("*_?", False, False),
    ("[st]*e", False, False),
    ("*", False, False),
    ("/links/", False, False),
    ("cycle/", False, False),
    ("ps/dense_5000/n00", False, False),
    ("groups/*/n001*", False, False),
    ("/links/*soft*", False, False),
    ("units", True, False),
    ("a", True, False),
    ("k", True, True),
    ("e*", False, True),
    ("/", True, True),
)
WIDE_QUERIES: Final = (
    ("c0001", False, False),
    ("l10", False, False),
    ("c00?0*", False, False),
    ("/deep/l0/l1/l2/l3/", False, False),
    ("/deep/l0/l1/l2/l3/l", False, False),
    ("deep/*/l5/*", False, False),
    ("/_pool/", False, False),
    ("pool", True, True),
)


def _check_against_oracle(
    handle: LocalH5File, budget: MemoryBudget, text: str, names: bool, values: bool
) -> None:
    expected = _expected(handle.path, text, attr_names=names, attr_values=values)
    assert len(expected) < SEARCH_MAX_RESULTS, text  # a query of this table is never capped
    run = _search(handle, text, budget, attr_names=names, attr_values=values, better=_always)
    assert run.keys() == expected, text
    assert run.done.stopped is None
    oracle = _oracle(handle.path, "none")
    assert run.done.links == len(oracle.links)
    assert run.done.groups == oracle.groups
    assert run.done.errors == oracle.errors
    assert run.done.objects == sum(link.kind in {wo.DATASET, wo.DATATYPE} for link in oracle.links)
    assert run.steps > 1  # a better job waited at every check: many short steps
    for part in run.parts:
        check_plain(part, max_items=None)
    check_plain(run.done, max_items=None)


@pytest.mark.parametrize(("text", "names", "values"), ZOO_QUERIES)
def test_zoo_hits_equal_the_oracle(
    zoo: LocalH5File, budget: MemoryBudget, text: str, names: bool, values: bool
) -> None:
    _check_against_oracle(zoo, budget, text, names, values)


@pytest.mark.parametrize(("text", "names", "values"), WIDE_QUERIES)
def test_wide_group_hits_equal_the_oracle(
    wide: LocalH5File, budget: MemoryBudget, text: str, names: bool, values: bool
) -> None:
    _check_against_oracle(wide, budget, text, names, values)


def test_cycles_and_repeats_are_hits_with_their_detail(
    zoo: LocalH5File, tmp_path: Path, budget: MemoryBudget
) -> None:
    run = _search(zoo, "o", budget)
    by_path = {h.path: h for h in run.hits()}
    assert by_path["/cycle/root"].detail == "cycle"
    assert by_path["/cycle/root"].match == "name"
    path = tmp_path / "dag.h5"
    with h5py.File(path, "w") as f:
        shared = f.create_group("a/shared")
        f["b_shared"] = shared
    with _open(path, budget) as handle:
        details = {h.path: h.detail for h in _search(handle, "shared", budget).hits()}
    # the root's own links come first: /b_shared is walked, /a/shared is the repeat
    assert details == {"/b_shared": "", "/a/shared": "repeat"}


def test_path_scope_folds_each_frame_path_once(
    wide: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [0]
    real = ss._Matcher._set_prefix

    def counting(self: ss._Matcher, source: str) -> None:
        calls[0] += 1
        real(self, source)

    monkeypatch.setattr(ss._Matcher, "_set_prefix", counting)
    run = _search(wide, "wide/c0012", budget)
    assert len(run.hits()) == 1_000  # /wide/c0012000 .. /wide/c0012999
    # once per frame entered or returned to, and once per step: never per link
    assert calls[0] <= 2 * run.done.groups + run.steps
    assert calls[0] < run.done.links // 10


# ---------------------------------------------------------------------------------------------
# caps
# ---------------------------------------------------------------------------------------------
def test_c00_on_wide_group_stops_at_10000_results(wide: LocalH5File, budget: MemoryBudget) -> None:
    run = _search(wide, "c00", budget)
    hits = run.hits()
    assert len(hits) == SEARCH_MAX_RESULTS == 10_000
    assert run.done.stopped == "results"
    assert all("c00" in h.path.rsplit("/", 1)[1] for h in hits)
    assert len({h.path for h in hits}) == len(hits)
    # the walk stopped within one check interval of the 10,001st match, the 10,001st link of
    # /wide met after the 1,091 links of /, /_pool and the /deep chain
    assert run.done.links < 21_096
    assert run.done.links <= 1_091 + 10_001 + lw.WALK_CHECK_UNITS


def test_a_64_kib_byte_cap_stops_with_bytes(wide: LocalH5File, budget: MemoryBudget) -> None:
    cap = 64 * KiB
    run = _search(wide, "c00", budget, max_bytes=cap)
    hits = run.hits()
    assert run.done.stopped == "bytes"
    kept = sum(hit_bytes(h) for h in hits)
    assert kept <= cap
    assert kept + max(hit_bytes(h) for h in hits) > cap
    assert 0 < len(hits) < 1_000


def test_the_visited_cap_stops_with_visited(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "multi.h5"
    with h5py.File(path, "w") as f:
        a = f.create_group("a")
        b = f.create_group("b")
        for i in range(20):
            b[f"again{i:02d}"] = a.create_group(f"g{i:02d}")
    monkeypatch.setattr(lw, "VISITED_MAX", 10)
    with _open(path, budget) as handle:
        run = _search(handle, "g", budget)
    assert run.done.stopped == "visited"
    assert [h.path for h in run.hits()][-1] == "/a/g09"


def test_a_refused_lease_stops_with_memory(wide: LocalH5File) -> None:
    small = MemoryBudget(1 * MiB)  # the search's own budget: 1 MiB to borrow
    run = _search(wide, "c00", small)
    assert run.done.stopped == "memory"
    assert 0 < len(run.hits()) < 10_000
    assert small.used(READ_SCRATCH) == 0
    assert small.peak(READ_SCRATCH) <= 1 * MiB


# ---------------------------------------------------------------------------------------------
# the lease, parts and the plan
# ---------------------------------------------------------------------------------------------
def test_the_lease_grows_shrinks_with_parts_and_is_released(
    wide: LocalH5File, budget: MemoryBudget
) -> None:
    before = budget.used(READ_SCRATCH)
    spec = SearchSpec(5, "c000", attr_names=False, attr_values=False)
    state = ss.plan_search(wide, spec, budget)
    assert budget.used(READ_SCRATCH) - before == state.lease.nbytes
    grown = 0
    sent = 0
    while ss.search_step(
        state, wide, check=_nothing, better_waiting=_always, others_waiting=_never
    ):
        held = state.lease.nbytes
        assert held >= lw.walk_bytes(state.walk) + sum(hit_bytes(h) for h in state.batch)
        grown = max(grown, held)
        part = ss.search_partial(state)
        sent += len(part.hits)
        assert part.search_id == 5
        assert state.lease.nbytes == held - sum(hit_bytes(h) for h in part.hits)
        assert state.batch == []
        assert len(part.current) <= lw.SAMPLE_PATH_CHARS + 1
    done = ss.search_result(state)
    assert sent + len(done.hits) == 10_000  # c0000000 .. c0009999
    assert grown > 0
    assert state.done
    ss.close_search(state)
    assert state.lease.released
    assert budget.used(READ_SCRATCH) == before
    ss.close_search(state)  # idempotent
    assert budget.used(READ_SCRATCH) == before
    assert (
        ss.search_step(state, wide, check=_nothing, better_waiting=_never, others_waiting=_never)
        is False
    )


def test_parts_carry_counters_and_the_current_group(
    wide: LocalH5File, budget: MemoryBudget
) -> None:
    run = _search(wide, "l1023", budget, better=_always)
    assert run.parts
    links = [p.links for p in run.parts]
    assert links == sorted(links)
    assert any(p.current.startswith("…") for p in run.parts)  # deep in the 1,024-level chain
    assert all(len(p.current) <= lw.SAMPLE_PATH_CHARS + 1 for p in run.parts)
    assert {p.current for p in run.parts} & {"/wide", "/"}
    assert [h.path.rsplit("/", 1)[1] for h in run.hits()] == ["l1023"]
    assert run.done.elapsed_ms > 0.0
    assert run.done.error_samples == ()


def test_plan_search_refuses_bad_queries_without_a_lease(
    zoo: LocalH5File, budget: MemoryBudget
) -> None:
    before = budget.used(READ_SCRATCH)
    for text in ("", "   ", "x" * 257):
        with pytest.raises(ValueError, match="search"):
            ss.plan_search(zoo, SearchSpec(1, text, False, False), budget)
    assert budget.used(READ_SCRATCH) == before
    zoo.close()
    with pytest.raises(TinyH5Error):
        ss.plan_search(zoo, SearchSpec(1, "x", False, False), budget)
    assert budget.used(READ_SCRATCH) == before


class _Cancelled(Exception):
    pass


def test_a_cancel_raised_by_check_propagates_as_itself(g20k: Path, budget: MemoryBudget) -> None:
    calls = [0]
    boom = _Cancelled()

    def check() -> None:
        calls[0] += 1
        if calls[0] >= 20:  # the step's own check, then the 19th check of its walk
            raise boom

    with _open(g20k, budget) as handle:
        before = budget.used(READ_SCRATCH)
        state = ss.plan_search(handle, SearchSpec(1, "h", False, False), budget)

        def run() -> None:
            while ss.search_step(
                state,
                handle,
                check=check,
                better_waiting=_never,
                others_waiting=_never,
                clock=lambda: 0.0,  # one step, whatever the machine's speed
            ):
                pass

        with pytest.raises(_Cancelled) as info:
            run()
        assert info.value is boom  # as itself, never h5py's SystemError
        # 19 × 256 units: the 2 root links, /g entered, then links of /g, the last one's check
        assert state.walk.links == 19 * lw.WALK_CHECK_UNITS - 1
        assert len(state.batch) == state.walk.links - 2
        ss.close_search(state)
        assert budget.used(READ_SCRATCH) == before


# ---------------------------------------------------------------------------------------------
# yield_due: the rule on its own
# ---------------------------------------------------------------------------------------------
def _thresholds(skip: float) -> tuple[float, float, float]:
    """(a) better, (b) others, (c) progress: the walked ms each rule needs."""
    return (
        min(skip, SEARCH_STEP_MS),
        max(SEARCH_STEP_MS, 2.0 * skip),
        max(float(SEARCH_PROGRESS_MS), 2.0 * skip),
    )


def _matrix() -> Iterator[tuple[float, float, bool, bool, bool]]:
    for skip in (0.0, 5.0, 300.0):
        a, b, c = _thresholds(skip)
        points = sorted({0.0, a, b, c, *(max(0.0, x - 0.01) for x in (a, b, c)), c + 1.0})
        for walked, better, others in itertools.product(points, (False, True), (False, True)):
            expected = walked >= c or (better and walked >= a) or (others and walked >= b)
            yield walked, skip, better, others, expected


@pytest.mark.parametrize(("walked", "skip", "better", "others", "expected"), list(_matrix()))
def test_yield_due_matrix(
    walked: float, skip: float, better: bool, others: bool, expected: bool
) -> None:
    asked: list[str] = []

    def better_waiting() -> bool:
        asked.append("better")
        return better

    def others_waiting() -> bool:
        asked.append("others")
        return others

    got = ss.yield_due(walked, skip, better_waiting=better_waiting, others_waiting=others_waiting)
    assert got is expected
    a, b, c = _thresholds(skip)
    # pure and lazy: a callable is asked only once its rule's walking time is reached
    if "better" in asked:
        assert walked >= a
    if "others" in asked:
        assert walked >= b
    if walked >= c:
        assert asked == []


@pytest.mark.parametrize(
    ("walked", "skip", "better", "others", "expected"),
    [
        (0.0, 0.0, True, False, True),  # (a) at once without a skip
        (49.9, 0.0, False, True, False),
        (50.0, 0.0, False, True, True),  # (b) 50 ms
        (99.9, 0.0, False, False, False),
        (100.0, 0.0, False, False, True),  # (c) 100 ms
        (4.9, 5.0, True, False, False),
        (5.0, 5.0, True, False, True),  # (a) after the 5 ms skip's worth of walking
        (49.9, 300.0, True, True, False),
        (50.0, 300.0, True, False, True),  # (a) at most 50 ms whatever the skip
        (599.9, 300.0, False, True, False),
        (600.0, 300.0, False, True, True),  # (b) twice the skip
        (599.9, 300.0, False, False, False),
        (600.0, 300.0, False, False, True),  # (c) twice the skip
    ],
)
def test_yield_due_named_points(
    walked: float, skip: float, better: bool, others: bool, expected: bool
) -> None:
    assert (
        ss.yield_due(walked, skip, better_waiting=lambda: better, others_waiting=lambda: others)
        is expected
    )


# ---------------------------------------------------------------------------------------------
# the rule on a real walk: a simulated clock and injected restart skips
# ---------------------------------------------------------------------------------------------
class _SimClock:
    """Simulated time: each ``check()`` (every 256 units) advances it by ``per_check_ms``, and an
    iteration resumed past index 0 by ``skip_ms`` (the restart skip, paid inside the call)."""

    def __init__(self, per_check_ms: float, skip_ms: float) -> None:
        self.now_ms = 0.0
        self.per_check_ms = per_check_ms
        self.skip_ms = skip_ms
        self.checks = 0

    def __call__(self) -> float:
        return self.now_ms / 1000.0

    def check(self) -> None:
        self.now_ms += self.per_check_ms
        self.checks += 1


class _Links:
    def __init__(self, real: Any, clock: _SimClock) -> None:
        self._real = real
        self._clock = clock

    def iterate(self, func: Callable[..., Any], **kwargs: Any) -> Any:
        if int(kwargs.get("idx", 0)) > 0:
            self._clock.now_ms += self._clock.skip_ms
        return self._real.iterate(func, **kwargs)


class _Group:
    """A ``GroupID`` whose iterations past index 0 cost the clock's restart skip."""

    def __init__(self, gid: Any, clock: _SimClock) -> None:
        self._gid = gid
        self._clock = clock

    @property
    def links(self) -> _Links:
        return _Links(self._gid.links, self._clock)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gid, name)


def _unwrap(loc: Any) -> Any:
    return loc._gid if isinstance(loc, _Group) else loc


def _skipping_h5g(monkeypatch: pytest.MonkeyPatch, clock: _SimClock) -> None:
    def open_(loc: Any, name: bytes) -> Any:
        return _Group(h5g.open(_unwrap(loc), name), clock)

    def get_objinfo(loc: Any, name: bytes, follow_link: bool = True) -> Any:
        return h5g.get_objinfo(_unwrap(loc), name, follow_link=follow_link)

    monkeypatch.setattr(lw, "h5g", types.SimpleNamespace(open=open_, get_objinfo=get_objinfo))


G_LINKS: Final = 20_000


@pytest.fixture(scope="module")
def g20k(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """An old-style file: ``/g`` holds 20,000 hard links to ``/target``."""
    path = tmp_path_factory.mktemp("g20k") / "g20k.h5"
    with h5py.File(path, "w", libver="earliest") as f:
        target = f.create_dataset("target", shape=(0,), dtype="i1")
        g = f.create_group("g")
        for i in range(G_LINKS):
            g[f"h{i:05d}"] = target
    yield path
    path.unlink()


@dataclass(frozen=True)
class _Case:
    skip_ms: float
    per_check_ms: float
    better_from: int | None  # the step's check from which a better job waits
    others: bool

    def expected_checks(self) -> int:
        """The check of step 2 at which the step ends (3.3 #3)."""
        a, b, c = _thresholds(self.skip_ms)
        need = math.ceil(c / self.per_check_ms)
        if self.others:
            need = min(need, math.ceil(b / self.per_check_ms))
        if self.better_from is not None:
            need = min(need, max(self.better_from, math.ceil(a / self.per_check_ms), 1))
        return max(need, 1)


CASES: Final = tuple(
    _Case(skip, per_check, better_from, others)
    for skip, per_check in ((0.0, 3.0), (5.0, 3.0), (300.0, 11.0))
    for better_from, others in ((1, False), (4, False), (None, True), (None, False), (4, True))
)


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_the_rule_on_a_real_walk(
    g20k: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    clock = _SimClock(case.per_check_ms, case.skip_ms)
    _skipping_h5g(monkeypatch, clock)
    with _open(g20k, budget) as handle:
        state = ss.plan_search(handle, SearchSpec(1, "h1", False, False), budget)
        try:
            # step 1 walks / and the first links of /g, then a better job ends it at the first check
            assert ss.search_step(
                state,
                handle,
                check=clock.check,
                better_waiting=_always,
                others_waiting=_never,
                clock=clock,
            )
            assert state.walk.links == lw.WALK_CHECK_UNITS - 1  # 2 root links, /g entered, 253
            assert state.walk.last_skip_ms == 0.0
            # step 2 resumes /g at index 253, paying the injected skip
            first = clock.checks

            def better() -> bool:  # counted from the step's first check after its own
                ticks = clock.checks - first - 1
                return case.better_from is not None and ticks >= case.better_from

            links = state.walk.links
            start = clock.now_ms
            assert ss.search_step(
                state,
                handle,
                check=clock.check,
                better_waiting=better,
                others_waiting=_always if case.others else _never,
                clock=clock,
            )
            walked = state.walk.links - links
            checks = clock.checks - first - 1  # the step's own check before it walks
            assert math.isclose(state.walk.last_skip_ms, case.skip_ms, abs_tol=1e-6)
            assert checks == case.expected_checks()
            assert walked == lw.WALK_CHECK_UNITS * checks  # links only: one unit each
            step_ms = clock.now_ms - start - case.per_check_ms  # minus the step's first check
            assert math.isclose(step_ms, case.skip_ms + checks * case.per_check_ms)
        finally:
            ss.close_search(state)


def test_a_part_waits_for_twice_the_skip_whatever_the_hits(
    g20k: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hits do not end a step (B1): a query matching every name still walks max(100, 2s)."""
    clock = _SimClock(11.0, 300.0)
    _skipping_h5g(monkeypatch, clock)
    with _open(g20k, budget) as handle:
        spec = SearchSpec(1, "h", False, False, max_results=50_000)
        state = ss.plan_search(handle, spec, budget)
        try:
            ss.search_step(
                state,
                handle,
                check=clock.check,
                better_waiting=_always,
                others_waiting=_never,
                clock=clock,
            )
            ss.search_partial(state)
            links = state.walk.links
            ss.search_step(
                state,
                handle,
                check=clock.check,
                better_waiting=_never,
                others_waiting=_never,
                clock=clock,
            )
            part = ss.search_partial(state)
        finally:
            ss.close_search(state)
    assert len(part.hits) == state.walk.links - links == 55 * lw.WALK_CHECK_UNITS  # 605 ms


# ---------------------------------------------------------------------------------------------
# B1: a model of whole walks under the yield rule
# ---------------------------------------------------------------------------------------------
#: [SR1]: an old-style link with ``H5Gget_objinfo`` in one ``H5Literate`` call.
LINK_US: Final = 2.19
#: [SR1]: a restart skips old-style links at 0.2 µs each (78 ms at 400,000).
SKIP_US: Final = 0.2
#: Entering an empty subgroup, the cheapest measured (8.0-12.6 µs, ``linkwalk`` notes): the
#: cheaper the walk, the larger the share of the skips.
ENTER_US: Final = 8.0
HIT_EVERY: Final = 1_000
NAME_BYTES: Final = 8


class _Rule:
    """A yield rule as the walk sees it: ``(walked, skip, *, better_waiting, others_waiting)``."""

    def __call__(
        self,
        walked_ms: float,
        skip_ms: float,
        *,
        better_waiting: Callable[[], bool],
        others_waiting: Callable[[], bool],
    ) -> bool:
        return ss.yield_due(
            walked_ms, skip_ms, better_waiting=better_waiting, others_waiting=others_waiting
        )


class _Revision1(_Rule):
    """Revision 1's rule (negative control): a part every 100 ms from the step's start, skips
    included, so a step that paid a skip of 100 ms ends at its first check [C5B]."""

    def __call__(
        self,
        walked_ms: float,
        skip_ms: float,
        *,
        better_waiting: Callable[[], bool],
        others_waiting: Callable[[], bool],
    ) -> bool:
        del better_waiting, others_waiting  # revision 1 asked neither before a part
        return walked_ms + skip_ms >= SEARCH_PROGRESS_MS


@dataclass
class _Model:
    links: int  #: links of one old-style group
    every: int = 0  #: every ``every``-th link is an empty subgroup (0: none)
    p_other: float = 0.0  #: an equal-priority job waits at a check with this probability
    better_hz: float = 0.0  #: better-priority jobs arrive at this rate (simulated time)
    pending_cap: int | None = None  #: a fixed cap (negative control) instead of the adaptive one
    rule: _Rule = field(default_factory=_Rule)


@dataclass
class _Totals:
    skip_ms: float = 0.0
    walked_ms: float = 0.0
    hits: int = 0
    #: (skip, walked, why) per step; why: "progress", "others", "better" or "end"
    steps: list[tuple[float, float, str]] = field(default_factory=list)
    #: (wait, bound) of each better job: from its arrival to the end of the step serving it
    waits: list[tuple[float, float]] = field(default_factory=list)

    @property
    def walk_ms(self) -> float:
        """The walk's time: what it walked plus the restart skips it paid."""
        return self.walked_ms + self.skip_ms


def _arrival(rng: random.Random, hz: float, after: float) -> float:
    return after + rng.expovariate(hz) * 1000.0 if hz > 0 else math.inf


def _chance(rng: random.Random, probability: float) -> bool:
    return rng.random() < probability


def _simulate(model: _Model, rng: random.Random) -> _Totals:
    """One group walked under ``model.rule`` with the walk's pending and check rules: a check
    every 256 units (a link, or a subgroup entered), a resumed iteration paying 0.2 µs per
    skipped link, the iteration stopping when the pending list is full (4,096 while the frame's
    last skip is ≤ 10 ms, then the 16 MiB stack cap) and resuming once it is drained."""
    unit = lw.WALK_CHECK_UNITS
    stack_cap = (lw.STACK_MAX_BYTES - 1 * KiB) // lw.pending_entry_bytes(NAME_BYTES)
    interval = unit * max(LINK_US, ENTER_US) / 1000.0
    totals = _Totals()
    nxt = 0  # the link index the iteration resumes at
    ended = False  # an iteration ran past the group's last link
    pending = 0
    descending = False
    frame_skip = 0.0
    now = 0.0
    arrived: list[float] = []
    next_arrival = _arrival(rng, model.better_hz, 0.0)
    while not (ended and pending == 0):
        step_skip = 0.0
        step_walked = 0.0
        resume = True  # every step reopens the group: iterating again pays the skip
        why = "end"
        while True:
            room = unit
            at_last = False  # the last link met exactly at this check
            while room and not (ended and pending == 0):
                if pending and (descending or ended):
                    n = min(pending, room)
                    pending -= n
                    room -= n
                    cost = n * ENTER_US / 1000.0
                    step_walked += cost
                    now += cost
                    if not pending:
                        descending = False
                        resume = True
                    continue
                if resume:
                    resume = False
                    if nxt:
                        s = nxt * SKIP_US / 1000.0
                        step_skip += s
                        now += s
                        frame_skip = s
                if nxt >= model.links:
                    ended = True
                    continue
                if model.pending_cap is not None:
                    cap = model.pending_cap
                else:
                    cap = lw.PENDING_GROUPS if frame_skip <= lw.SKIP_GROW_MS else stack_cap
                n = min(room, model.links - nxt)
                full = False
                if model.every:
                    before = nxt // model.every
                    reach = (before + max(1, cap - pending)) * model.every - nxt
                    if reach <= n:
                        n = reach
                        full = True
                    pending += (nxt + n) // model.every - before
                totals.hits += (nxt + n) // HIT_EVERY - nxt // HIT_EVERY
                nxt += n
                room -= n
                cost = n * LINK_US / 1000.0
                step_walked += cost
                now += cost
                if full:
                    descending = True  # stopped after the link that filled the list
                elif nxt >= model.links:
                    if room:
                        ended = True  # the call ran past the end
                    else:
                        at_last = True  # decided at this check
            if ended and pending == 0:
                break
            while next_arrival <= now:
                arrived.append(next_arrival)
                next_arrival = _arrival(rng, model.better_hz, next_arrival)
            waiting = bool(arrived)
            if model.rule(
                step_walked,
                step_skip,
                better_waiting=functools.partial(bool, waiting),
                others_waiting=functools.partial(_chance, rng, model.p_other),
            ):
                a, _b, c = _thresholds(step_skip)
                if step_walked >= c:
                    why = "progress"
                elif waiting and step_walked >= a:
                    why = "better"
                else:
                    why = "others"
                break
            if at_last:
                ended = True  # no yield: the call went on past the end
                if pending == 0:
                    break
        totals.skip_ms += step_skip
        totals.walked_ms += step_walked
        totals.steps.append((step_skip, step_walked, why))
        bound = step_skip + SEARCH_STEP_MS + interval
        totals.waits += [(now - t, bound) for t in arrived]
        arrived.clear()
    assert nxt == model.links
    return totals


def _check_steps(model: _Model, totals: _Totals) -> None:
    """Rule 67 per step: a step that ended for progress or an equal job walked at least twice
    its skip, and no more than its rule's time plus one check interval when nothing else
    applies; one that ended for a better job walked at least min(skip, 50 ms)."""
    interval = lw.WALK_CHECK_UNITS * max(LINK_US, ENTER_US) / 1000.0
    for skip, walked, why in totals.steps:
        a, b, c = _thresholds(skip)
        if why in {"progress", "others"}:
            assert walked >= 2.0 * skip
            assert walked >= (b if why == "others" else c)
        if why == "progress" and model.p_other == 0.0 and model.better_hz == 0.0:
            assert walked < c + interval
        if why == "others" and model.p_other == 1.0:
            assert walked < b + interval
        if why == "better":
            assert walked >= a


@pytest.mark.parametrize(
    ("links", "every", "p_other"),
    [
        (10_000_000, 0, 0.0),
        (10_000_000, 0, 1.0),
        (10_000_000, 0, 0.5),
        (10_000_000, 1, 0.0),
        (10_000_000, 1, 1.0),
        (2_000_000, 1, 0.3),
        (2_000_000, 1_000, 0.0),
        (400_000, 0, 0.5),
        (10_000, 0, 0.0),
    ],
)
def test_b1_skips_stay_under_half_the_walk(links: int, every: int, p_other: float) -> None:
    """Σ skips ≤ 50 % of the walk's time (skips included: the critic's B1 "summed skip time ≤
    50 % of the walk time", 8.4's "Σ resume skips ≤ 50 % of the walk time"). Rule 67 keeps each
    step that ends for progress or an equal job at most a third skip; the last resume adds at
    most 0.2 / 2.19 of the walk. Measured by this model at 10^7 old-style links: 35 % (0.545 of
    the walked time alone, the skips excluded)."""
    model = _Model(links, every=every, p_other=p_other)
    totals = _simulate(model, random.Random(links + every))
    _check_steps(model, totals)
    assert totals.skip_ms <= 0.5 * totals.walk_ms, (totals.skip_ms, totals.walk_ms)
    assert totals.hits == links // HIT_EVERY


def test_b1_property() -> None:
    rng = random.Random(0xB1)
    worst = 0.0
    for trial in range(property_trials()):
        links = int(10 ** rng.uniform(4, 7))
        every = 0 if rng.random() < 0.4 else int(10 ** rng.uniform(0, 4))
        p_other = rng.choice([0.0, 1.0, rng.random()])
        model = _Model(links, every=every, p_other=p_other)
        totals = _simulate(model, random.Random(trial))
        _check_steps(model, totals)
        ratio = totals.skip_ms / totals.walk_ms
        worst = max(worst, ratio)
        assert ratio <= 0.5, (trial, links, every, p_other, ratio)
        assert totals.hits == links // HIT_EVERY
    assert worst > 0.0


def test_b1_negative_controls_reproduce_revision_1() -> None:
    """The model sees B1: revision 1's rule (a step ends 100 ms after it started, skips
    included) and a pending list fixed at 4,096 both make the skips dominate [C5B]."""
    rev1 = _simulate(_Model(2_000_000, rule=_Revision1()), random.Random(1))
    assert rev1.skip_ms > 0.9 * rev1.walk_ms
    assert rev1.skip_ms > 100_000.0  # minutes of skips, against 4.4 s of walking
    fixed = _simulate(_Model(2_000_000, every=1, pending_cap=4_096), random.Random(2))
    assert fixed.skip_ms > 0.5 * fixed.walk_ms
    assert 90_000.0 < fixed.skip_ms < 110_000.0  # the critic's 98 s for 488 restarts
    # the adaptive cap: 3.0 s of skips in 25 restarts (the contract's "about 3 s in all")
    adaptive = _simulate(_Model(2_000_000, every=1), random.Random(3))
    assert adaptive.skip_ms < 4_000.0
    assert adaptive.skip_ms < 0.2 * adaptive.walk_ms
    assert sum(1 for s, _, _ in adaptive.steps if s > 0) < 40


@pytest.mark.parametrize(("links", "every"), [(10_000_000, 0), (2_000_000, 1), (200_000, 7)])
def test_better_jobs_wait_at_most_the_skip_plus_50_ms(links: int, every: int) -> None:
    """A stream of better-priority jobs (tree pages, 20 per second) never starves the search
    (each step walks min(skip, 50 ms)) and each waits at most its step's skip + 50 ms + one
    check interval; the skips may then dominate, the documented price of rule (a) (11.2)."""
    model = _Model(links, every=every, better_hz=20.0, p_other=0.5)
    totals = _simulate(model, random.Random(links))
    _check_steps(model, totals)
    assert totals.waits
    assert all(wait <= bound for wait, bound in totals.waits)
    assert any(why == "better" for _, _, why in totals.steps)
    assert totals.hits == links // HIT_EVERY


# ---------------------------------------------------------------------------------------------
# the step time as wall time
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dense20k(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A dense (new-style) group of 20,000 links to distinct empty groups (3.3 MB): every
    object header is read once, so the walk takes several 50 ms steps (links to one object
    would hit HDF5's header cache and fit in one)."""
    path = tmp_path_factory.mktemp("dense20k") / "dense20k.h5"
    with h5py.File(path, "w", libver="latest") as f:
        g = f.create_group("g")
        for i in range(G_LINKS):
            g.create_group(f"h{i:05d}")
    yield path
    path.unlink()


def _stamp(stamps: list[float]) -> None:
    stamps.append(time.perf_counter())


def test_the_step_time_when_others_wait(dense20k: Path, budget: MemoryBudget) -> None:
    """Median over the steps: at most SEARCH_STEP_MS + one check interval + the measured skip
    (strict; ``limit``'s relaxed value outside TINYH5_STRICT_TIMING). The check interval is the
    step's own last one, in which it crossed 50 ms: this file's intervals are bimodal (about
    1.4 ms of 256 links, 2.9 ms of 256 subgroups entered), so a median over all intervals would
    not bound the step that ended in the slower phase."""
    steps: list[tuple[float, float, float]] = []  # (step, skip, last check interval) in ms
    with _open(dense20k, budget) as handle:
        state = ss.plan_search(handle, SearchSpec(1, "no such name", False, False), budget)
        try:
            while True:
                stamps: list[float] = []
                t0 = time.perf_counter()
                more = ss.search_step(
                    state,
                    handle,
                    check=functools.partial(_stamp, stamps),
                    better_waiting=_never,
                    others_waiting=_always,
                )
                step_ms = (time.perf_counter() - t0) * 1000.0
                if not more:
                    break
                # stamps[0] is the step's own check; then one per 256 units, the last yielding
                assert len(stamps) >= 3
                last_ms = (stamps[-1] - stamps[-2]) * 1000.0
                steps.append((step_ms, state.walk.last_skip_ms, last_ms))
        finally:
            ss.close_search(state)
    assert len(steps) >= 4
    excess = [t - (SEARCH_STEP_MS + last + skip) for t, skip, last in steps]
    assert statistics.median(excess) <= limit(0.0, SEARCH_STEP_MS), steps
    assert all(t >= SEARCH_STEP_MS for t, _, _ in steps)  # (b) never ends before 50 ms walked

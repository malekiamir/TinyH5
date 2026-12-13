"""``core.linkwalk`` (Milestone 5b contract 4.1.1, 3.3 #2-#6, 8.1.2): the resumable link walk of a
whole file against independent oracles (``tests/core/walk_oracle.py``) on every ci fixture and
random trees, its cycle, depth, pending, stack, visited and memory rules, attribute events, the
relative opens and the cancel/yield checks."""

from __future__ import annotations

import functools
import gc
import itertools
import math
import random
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5a, h5f, h5g

from tests.conftest import ZOO_LONGDOUBLE, FixtureStore, property_trials
from tests.core import walk_oracle as wo
from tinyh5.core import linkwalk as lw
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileChangedError, ObjectNotFoundError, TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import (
    ENTRY_DATASET,
    ENTRY_EXTERNAL,
    ENTRY_GROUP,
    ENTRY_SOFT,
    ENTRY_UNKNOWN,
)

FIXTURE_NAMES = (
    "bad",
    "big_table",
    "huge_contig",
    "huge_sparse",
    "pandas_store",
    "wide_group",
    "zoo",
)

type Event = tuple[Any, ...]


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * 1024 * 1024)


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


def _never(_walked: float, _skip: float) -> bool:
    return False


def _nothing() -> None:
    return None


class _Recorder:
    """Records a walk's events (with paths, built inside the callbacks) and the stack bytes."""

    def __init__(self) -> None:
        self.state: lw.WalkState | None = None
        self.events: list[Event] = []
        self.links: list[lw.LinkEvent] = []
        self.paths: list[str] = []
        self.attrs: list[tuple[str, str, str | None]] = []
        self.max_stack = 0
        self.max_pending = 0

    def on_link(self, event: lw.LinkEvent) -> None:
        assert self.state is not None
        path = lw.event_path(self.state, event)
        self.links.append(event)
        self.paths.append(path)
        self.events.append(("link", path, event.kind, event.cycle, event.depth, event.nlink))
        self.max_stack = max(self.max_stack, self.state.stack_bytes)
        frames = self.state._frames
        if frames:
            self.max_pending = max(self.max_pending, len(frames[-1].pending))

    def on_attr(self, event: lw.AttrEvent) -> None:
        assert self.state is not None
        path = lw.event_path(self.state, event.link)
        self.attrs.append((path, event.name, event.text))
        self.events.append(("attr", path, event.name, event.text))


def _walk(
    handle: LocalH5File,
    *,
    root: str = "/",
    attrs: lw.AttrMode = "none",
    should_yield: Callable[[float, float], bool] = _never,
    check: Callable[[], None] = _nothing,
    clock: Callable[[], float] | None = None,
    reserve: Callable[[int], bool] | None = None,
    recorder: _Recorder | None = None,
) -> tuple[lw.WalkState, _Recorder, int]:
    rec = recorder or _Recorder()
    state = lw.start_walk(handle, root, attrs=attrs, reserve=reserve)
    rec.state = state
    steps = 0
    kwargs: dict[str, Any] = {} if clock is None else {"clock": clock}
    while True:
        steps += 1
        more = lw.walk_step(
            handle,
            state,
            on_link=rec.on_link,
            on_attr=rec.on_attr,
            check=check,
            should_yield=should_yield,
            **kwargs,
        )
        if not more:
            break
        assert steps < 1_000_000
    return state, rec, steps


def _random_yield(rng: random.Random, probability: float, _walked: float, _skip: float) -> bool:
    return rng.random() < probability


def _fake_clock(step: float = 1e-6) -> Callable[[], float]:
    """A deterministic clock: each call is ``step`` seconds after the previous one."""
    counter = itertools.count()
    return lambda: next(counter) * step


def _fixture_files(fixtures: FixtureStore, name: str) -> list[Path]:
    entry = fixtures.entry(name)
    return [fixtures.root / f for f in entry["files"]]


def _h5py_opens(path: Path) -> bool:
    try:
        with h5py.File(path, "r"):
            return True
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------
# every ci fixture against the oracles
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_every_ci_fixture_matches_the_oracles(
    fixtures: FixtureStore, budget: MemoryBudget, name: str
) -> None:
    walked = 0
    for path in _fixture_files(fixtures, name):
        try:
            handle = _open(path, budget)
        except TinyH5Error:
            assert not _h5py_opens(path), f"{path.name} opens with h5py but not as a FileHandle"
            continue
        with handle:
            walked += 1
            oracle = wo.oracle_walk(path)
            state, rec, _ = _walk(handle, should_yield=lambda w, _s: w >= 20.0)
            assert (
                sorted(
                    zip(
                        rec.paths,
                        (e.kind for e in rec.links),
                        (e.cycle for e in rec.links),
                        strict=True,
                    )
                )
                == oracle.pairs()
            ), path.name
            assert state.links == len(oracle.links)
            assert state.groups == oracle.groups
            assert state.errors == oracle.errors, state.error_samples
            assert len(set(rec.paths)) == len(rec.paths), "a link was met twice"
            assert state.done
            assert state.stopped is None
            assert state.stack_bytes == 0
            if state.errors == 0:
                triples, count, groups = wo.visit_triples(path)
                with h5py.File(path, "r") as f:
                    mine = {
                        (wo.parent_address(f, p), e.name, e.kind)
                        for p, e in zip(rec.paths, rec.links, strict=True)
                    }
                assert mine == triples, path.name
                assert state.links == count
                assert state.groups == len(groups)
            # attribute mode: every attribute of every object, values of short fixed strings
            oracle_attrs = wo.oracle_walk(path, attrs="values")
            state_a, rec_a, _ = _walk(handle, attrs="values")
            assert sorted(rec_a.attrs) == sorted(oracle_attrs.attrs), path.name
            assert sorted(rec_a.paths) == sorted(rec.paths)
            assert state_a.errors == oracle_attrs.errors
    assert walked >= 1


def test_zoo_counts_cycles_and_links_never_followed(zoo: LocalH5File) -> None:
    files_before = h5f.get_obj_count(h5f.OBJ_ALL, h5f.OBJ_FILE)
    seen_files: list[int] = []
    rec = _Recorder()
    original = rec.on_link

    def on_link(event: lw.LinkEvent) -> None:
        seen_files.append(h5f.get_obj_count(h5f.OBJ_ALL, h5f.OBJ_FILE))
        original(event)

    rec.on_link = on_link  # type: ignore[method-assign]
    state, rec, _ = _walk(zoo, recorder=rec)
    assert max(seen_files) == files_before == h5f.get_obj_count(h5f.OBJ_ALL, h5f.OBJ_FILE)
    by_path = dict(zip(rec.paths, rec.links, strict=True))
    assert state.links == 5_156 + ZOO_LONGDOUBLE  # x86_64 Linux: /dtypes/longdouble too
    assert state.errors == 0  # the external link to a missing file is named, never opened
    assert by_path["/links/external_missing"].kind == ENTRY_EXTERNAL
    assert by_path["/links/external_self"].kind == ENTRY_EXTERNAL
    assert by_path["/links/soft_loop_a"].kind == ENTRY_SOFT
    assert by_path["/links/soft_broken"].kind == ENTRY_SOFT
    assert by_path["/links/hard"].kind == ENTRY_DATASET
    assert by_path["/cycle/root"].cycle == "ancestor"
    assert by_path["/cycle/self"].cycle == "ancestor"
    assert by_path["/cycle"].cycle is None
    assert sum(p.startswith("/cycle/") for p in rec.paths) == 2  # /cycle walked once
    assert by_path["/links/hard"].address >= 0
    assert by_path["/links/hard"].nlink == 2
    assert by_path["/links/soft"].address == -1
    assert by_path["/links/soft"].nlink == 0
    assert all(e.depth == p.count("/") - 1 for p, e in zip(rec.paths, rec.links, strict=True))


def test_a_dag_gives_repeat_and_is_walked_once(tmp_path: Path, budget: MemoryBudget) -> None:
    path = tmp_path / "dag.h5"
    with h5py.File(path, "w") as f:
        shared = f.create_group("a/x")
        shared.create_dataset("leaf", shape=(1,), dtype="i1")
        f.create_group("b")
        f["b/y"] = shared
        f["b/z"] = f["a"]  # a group met again deeper: repeat, not an ancestor
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle)
    by_path = dict(zip(rec.paths, rec.links, strict=True))
    assert by_path["/a/x"].cycle is None
    assert by_path["/b/y"].cycle == "repeat"
    assert by_path["/b/z"].cycle == "repeat"
    assert [p for p in rec.paths if p.endswith("/leaf")] == ["/a/x/leaf"]
    assert state.groups == 4  # /, /a, /a/x, /b


def test_an_ancestor_is_a_cycle_whatever_its_nlink(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "loop.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g")
        g["back"] = f
        g["self"] = g
        g.create_group("h")["up"] = g
    real = lw._objinfo

    def damaged(loc: Any, raw: bytes) -> tuple[int, int, int]:
        otype, address, _nlink = real(loc, raw)
        return otype, address, 1  # a damaged header: nlink 1 although the group is linked twice

    monkeypatch.setattr(lw, "_objinfo", damaged)
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle)
    by_path = dict(zip(rec.paths, rec.links, strict=True))
    assert by_path["/g/back"].cycle == "ancestor"
    assert by_path["/g/self"].cycle == "ancestor"
    assert by_path["/g/h/up"].cycle == "ancestor"
    assert state.done
    assert state.links == 5


# ---------------------------------------------------------------------------------------------
# relative opens, depth, long names
# ---------------------------------------------------------------------------------------------
class _OpenSpy:
    def __init__(self, fid_of: Callable[[], Any]) -> None:
        self.calls: list[tuple[bool, bytes]] = []  # (full path, name)
        self.fid_of = fid_of

    def open(self, loc: Any, name: bytes) -> Any:
        self.calls.append((name.startswith(b"/"), bytes(name)))
        return h5g.open(loc, name)


def _spy_h5g(monkeypatch: pytest.MonkeyPatch, spy: _OpenSpy) -> None:
    proxy = types.SimpleNamespace(open=spy.open, get_objinfo=h5g.get_objinfo)
    monkeypatch.setattr(lw, "h5g", proxy)


def test_the_deep_chain_is_opened_relative_to_parents(
    wide: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = _OpenSpy(lambda: wide.h5().id)
    _spy_h5g(monkeypatch, spy)
    state, _rec, steps = _walk(wide, root="/deep")
    assert steps == 1
    assert state.groups == 1_025
    full = [name for is_full, name in spy.calls if is_full]
    relative = [name for is_full, name in spy.calls if not is_full]
    assert full == [b"/deep"]  # the step's start only
    assert len(relative) == state.groups - 1
    assert all(b"/" not in name for name in relative)

    # with a yield at every check of a 64-unit cadence: full paths only at a step's start and on
    # a return to a parent not opened in that step (each an ancestor of the previous one)
    spy.calls.clear()
    monkeypatch.setattr(lw, "WALK_CHECK_UNITS", 64)
    state2 = lw.start_walk(wide, "/")
    rec2 = _Recorder()
    rec2.state = state2
    steps2 = 0
    while True:
        steps2 += 1
        before = len(spy.calls)
        more = lw.walk_step(
            wide, state2, on_link=rec2.on_link, check=_nothing, should_yield=lambda _w, _s: True
        )
        step_calls = spy.calls[before:]
        full_paths = [name for is_full, name in step_calls if is_full]
        if step_calls:
            assert step_calls[0][0], "a step's first open is by full path"
        for prev, cur in itertools.pairwise(full_paths):
            assert prev.startswith(cur + b"/") or cur == b"/", (prev, cur)
        if not more:
            break
    assert steps2 > 300
    assert sum(is_full for is_full, _ in spy.calls) < steps2 + 1_100
    assert state2.links == 21_096
    assert sorted(rec2.paths) == sorted(_walk(wide)[1].paths)


def _chain(path: Path, levels: int, name: Callable[[int], str]) -> None:
    with h5py.File(path, "w", libver="latest") as f:
        g: h5py.Group = f
        for i in range(levels):
            g = g.create_group(name(i))


def test_a_chain_deeper_than_max_depth_stops_entering(tmp_path: Path, budget: MemoryBudget) -> None:
    path = tmp_path / "chain4100.h5"
    _chain(path, 4_100, lambda i: f"l{i}")
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle, should_yield=lambda w, _s: w >= 30.0)
    assert lw.MAX_DEPTH == 4_096
    assert state.links == 4_096  # l0 .. l4095, the last one met at depth 4,095
    assert state.groups == 4_096  # the root and l0 .. l4094
    assert state.errors == 1
    ((sample_path, message),) = state.error_samples
    assert message == "more than 4,096 levels deep; not searched"
    full = "/" + "/".join(f"l{i}" for i in range(4_096))
    assert sample_path == "…" + full[-1_024:]
    assert len(sample_path) == 1_025
    oracle = wo.oracle_walk(path, max_depth=4_096)
    assert oracle.pairs() == sorted(
        zip(rec.paths, (e.kind for e in rec.links), (e.cycle for e in rec.links), strict=True)
    )
    assert oracle.errors == 1
    path.unlink()


def test_a_chain_of_long_names_stays_within_the_stack_cap(
    tmp_path: Path, budget: MemoryBudget
) -> None:
    path = tmp_path / "longnames.h5"
    _chain(path, 300, lambda i: f"{i:04d}" + "n" * 996)
    granted = [0]

    def reserve(nbytes: int) -> bool:
        granted[0] += nbytes
        return True

    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle, reserve=reserve, should_yield=lambda w, _s: w >= 10.0)
    assert state.links == 300
    assert state.stopped is None
    assert state.errors == 0
    assert rec.max_stack <= lw.STACK_MAX_BYTES
    assert rec.max_stack > 300 * 1_000  # frames of 1,000-character names and their path
    assert len(rec.paths[-1]) == 300 * 1_001
    assert granted[0] >= rec.max_stack
    path.unlink()


def test_undecodable_and_long_names_reopen_by_path(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Names that are not UTF-8 survive as surrogates and are encoded back (surrogateescape)
    when a step reopens its frames by full path; so do 10,000-character and CJK names."""
    path = tmp_path / "names.h5"
    raw_bad = b"bad\xff\xfename"
    long_name = "L" * 10_000
    with h5py.File(path, "w") as f:
        bad = h5g.create(f.id, raw_bad)
        h5g.create(bad, b"inner").close()
        bad.close()
        f.create_group(long_name).create_group("日本語").create_dataset("d", shape=(0,), dtype="i1")
    monkeypatch.setattr(lw, "WALK_CHECK_UNITS", 1)  # a step per unit: every frame reopened
    with _open(path, budget) as handle:
        state, rec, steps = _walk(handle, should_yield=lambda _w, _s: True)
    bad_name = raw_bad.decode("utf-8", "surrogateescape")
    assert sorted(rec.paths) == sorted(
        [
            f"/{bad_name}",
            f"/{bad_name}/inner",
            f"/{long_name}",
            f"/{long_name}/日本語",
            f"/{long_name}/日本語/d",
        ]
    )
    assert state.errors == 0
    assert state.groups == 5
    assert steps >= 5
    assert state.stack_bytes == 0
    path.unlink()


# ---------------------------------------------------------------------------------------------
# dense and old-style groups, native order
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("libver", "track"), [("earliest", False), ("latest", False), ("latest", True)]
)
def test_dense_and_old_style_groups(
    tmp_path: Path, budget: MemoryBudget, libver: str, track: bool
) -> None:
    path = tmp_path / f"styles_{libver}_{track}.h5"
    names = [f"m{(i * 7919) % 300:03d}" for i in range(300)]
    with h5py.File(path, "w", libver=libver) as f:
        g = f.create_group("g", track_order=track)
        for i, name in enumerate(names):
            if i % 3 == 0:
                g.create_group(name).create_dataset("d", shape=(0,), dtype="i1")
            else:
                g.create_dataset(name, shape=(0,), dtype="i1")
    with _open(path, budget) as handle:
        _state, rec, steps = _walk(handle, should_yield=lambda _w, _s: True)
    oracle = wo.oracle_walk(path)
    got = sorted(
        zip(rec.paths, (e.kind for e in rec.links), (e.cycle for e in rec.links), strict=True)
    )
    assert got == oracle.pairs()
    assert steps > 1
    in_g = [p.removeprefix("/g/") for p in rec.paths if p.count("/") == 2]
    if track:  # native order of a creation-order index: creation order
        assert in_g == names
    elif libver == "earliest":  # an old-style group's native order: name order
        assert in_g == sorted(names)
    else:  # a dense group's name index is ordered by hash
        assert sorted(in_g) == sorted(names)
    # a group's own links come before any of its subgroups' links
    first_nested = next(i for i, p in enumerate(rec.paths) if p.count("/") == 3)
    assert first_nested == 1 + len(names)


# ---------------------------------------------------------------------------------------------
# property: yields and pending caps never change what is met
# ---------------------------------------------------------------------------------------------
def _patched_walk(
    monkeypatch: pytest.MonkeyPatch,
    handle: LocalH5File,
    *,
    pending: int,
    units: int,
    attrs: lw.AttrMode,
    should_yield: Callable[[float, float], bool],
) -> tuple[lw.WalkState, _Recorder]:
    with monkeypatch.context() as m:
        m.setattr(lw, "PENDING_GROUPS", pending)
        m.setattr(lw, "WALK_CHECK_UNITS", units)
        state, rec, _ = _walk(handle, attrs=attrs, should_yield=should_yield, clock=_fake_clock())
    return state, rec


def test_property_yields_and_pending_caps_keep_the_events(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(0x5EA4C4)
    total = 0
    for trial in range(property_trials()):
        path = tmp_path / f"tree{trial}.h5"
        max_links = max(1, int(3_000 ** rng.random()))
        with_attrs = rng.random() < 0.5
        total += wo.random_tree(path, rng, max_links=max_links, attrs=with_attrs)
        attrs: lw.AttrMode = rng.choice(["names", "values"]) if with_attrs else "none"
        pending = rng.randint(1, 9)
        units = rng.randint(1, 9)
        p_yield = rng.random()
        with _open(path, budget) as handle:
            # the default constants against the recursion oracle
            state0, rec0, _ = _walk(handle, attrs=attrs, clock=_fake_clock())
            oracle = wo.oracle_walk(path, attrs=attrs)
            assert rec0.events, trial
            assert len(rec0.links) == len(oracle.links), trial
            got = sorted(
                zip(
                    rec0.paths,
                    (e.kind for e in rec0.links),
                    (e.cycle for e in rec0.links),
                    strict=True,
                )
            )
            assert got == oracle.pairs(), trial
            assert sorted(rec0.attrs) == sorted(oracle.attrs), trial
            assert state0.groups == oracle.groups
            assert state0.errors == oracle.errors
            # a random pending cap, uninterrupted, then with random yields: the same sequence
            state1, rec1 = _patched_walk(
                monkeypatch, handle, pending=pending, units=units, attrs=attrs, should_yield=_never
            )
            state2, rec2 = _patched_walk(
                monkeypatch,
                handle,
                pending=pending,
                units=units,
                attrs=attrs,
                should_yield=functools.partial(_random_yield, rng, p_yield),
            )
            assert rec2.events == rec1.events, (trial, pending, units, p_yield)
            assert (state2.links, state2.groups, state2.errors) == (
                state1.links,
                state1.groups,
                state1.errors,
            )
            # every link of every reachable group exactly once, whatever the order
            triples, count, groups = wo.visit_triples(path)
            with h5py.File(path, "r") as f:
                mine = [
                    (wo.parent_address(f, p), e.name, e.kind)
                    for p, e in zip(rec1.paths, rec1.links, strict=True)
                ]
                # an object is searched once, under the path the walk met it at first
                attrs1 = sorted((wo.object_address(f, p), n, t) for p, n, t in rec1.attrs)
                attrs0 = sorted((wo.object_address(f, p), n, t) for p, n, t in rec0.attrs)
            assert len(mine) == count == len(set(mine)), trial
            assert set(mine) == triples, trial
            assert state1.groups == len(groups)
            assert attrs1 == attrs0, trial
        path.unlink()
    assert total <= 3_000 * property_trials()


def test_property_a_20000_link_group(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "g20000.h5"
    with h5py.File(path, "w", libver="earliest") as f:
        g = f.create_group("g")
        target = f.create_dataset("target", shape=(0,), dtype="i1")
        for i in range(20_000):
            if i % 40 == 0:
                g.create_group(f"s{i:05d}").create_dataset("d", shape=(0,), dtype="i1")
            else:
                g[f"h{i:05d}"] = target
    rng = random.Random(20_000)
    with _open(path, budget) as handle:
        for pending, units in ((9, 7), (rng.randint(1, 9), rng.randint(1, 9))):
            _, rec1 = _patched_walk(
                monkeypatch, handle, pending=pending, units=units, attrs="none", should_yield=_never
            )
            state2, rec2 = _patched_walk(
                monkeypatch,
                handle,
                pending=pending,
                units=units,
                attrs="none",
                should_yield=lambda _w, _s: rng.random() < 0.05,
            )
            assert rec2.events == rec1.events
            assert state2.links == 20_000 + 2 + 500
        oracle = wo.oracle_walk(path)
        _state, rec, _ = _walk(handle)
        assert (
            sorted(
                zip(
                    rec.paths,
                    (e.kind for e in rec.links),
                    (e.cycle for e in rec.links),
                    strict=True,
                )
            )
            == oracle.pairs()
        )
    path.unlink()


# ---------------------------------------------------------------------------------------------
# pending, stack, visited and memory caps
# ---------------------------------------------------------------------------------------------
def test_the_stack_cap_shrinks_pending_lists_and_never_fails(
    zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plain, _ = _walk(zoo)
    # /groups/dense_5000 fills a list (on_link sees it before its link's own entry is added)
    assert plain.max_pending == lw.PENDING_GROUPS - 1
    monkeypatch.setattr(lw, "STACK_MAX_BYTES", 2 * 1024)
    state, rec, _ = _walk(zoo, should_yield=lambda w, _s: w > 5.0)
    assert state.done
    assert state.stopped is None
    assert state.errors == 0
    assert sorted(rec.events) == sorted(plain.events)
    assert rec.max_pending < 64


def test_the_pending_cap_grows_only_after_a_slow_resume(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "subgroups.h5"
    with h5py.File(path, "w", libver="latest") as f:
        g = f.create_group("g")
        for i in range(9_000):
            g.create_group(f"s{i:05d}")
    timeline: list[str] = []

    def open_(loc: Any, name: bytes) -> Any:
        timeline.append("O")
        return h5g.open(loc, name)

    monkeypatch.setattr(lw, "h5g", types.SimpleNamespace(open=open_, get_objinfo=h5g.get_objinfo))

    def batches(clock: Callable[[], float]) -> list[tuple[str, int]]:
        timeline.clear()
        rec = _Recorder()
        original = rec.on_link

        def on_link(event: lw.LinkEvent) -> None:
            timeline.append("L")
            original(event)

        rec.on_link = on_link  # type: ignore[method-assign]
        _walk(handle, root="/g", clock=clock, recorder=rec)
        return [(kind, len(list(run))) for kind, run in itertools.groupby(timeline)]

    with _open(path, budget) as handle:
        fast = batches(_fake_clock(1e-6))
        slow = batches(_fake_clock(0.015))
    # the step's full-path open of /g, then batches of links and the descents into them
    assert fast == [
        ("O", 1),
        ("L", 4_096),
        ("O", 4_096),
        ("L", 4_096),
        ("O", 4_096),
        ("L", 808),
        ("O", 808),
    ]
    # a resume measured at 15 ms (over SKIP_GROW_MS): the rest in one batch
    assert slow == [("O", 1), ("L", 4_096), ("O", 4_096), ("L", 4_904), ("O", 4_904)]
    path.unlink()


def test_the_visited_cap_stops_the_walk(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "multi.h5"
    with h5py.File(path, "w") as f:
        a = f.create_group("a")
        b = f.create_group("b")
        for i in range(20):
            grp = a.create_group(f"g{i:02d}")
            b[f"again{i:02d}"] = grp
    monkeypatch.setattr(lw, "VISITED_MAX", 10)
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle)
    assert state.done
    assert state.stopped == "visited"
    assert len(state._visited) == 10
    assert rec.paths[-1] == "/a/g09"  # the 11th multiply-linked group is not met
    assert (
        lw.walk_step(handle, state, on_link=rec.on_link, check=_nothing, should_yield=_never)
        is False
    )


def test_reserve_refusals_shrink_pending_then_stop(zoo: LocalH5File) -> None:
    grants = [0]

    def stingy(nbytes: int) -> bool:
        grants[0] += 1
        return grants[0] <= 2

    state, rec, _ = _walk(zoo, reserve=stingy)
    assert state._low_memory
    assert state.done
    assert state.stopped == "memory"
    assert 0 < state.links < 5_156
    assert rec.max_pending <= lw.PENDING_GROUPS


def test_walk_bytes_stay_within_the_reservation(wide: LocalH5File) -> None:
    granted = [0]
    worst = [0]
    asks: list[int] = []

    def reserve(nbytes: int) -> bool:
        asks.append(nbytes)
        granted[0] += nbytes
        return True

    rec = _Recorder()
    original = rec.on_link

    def on_link(event: lw.LinkEvent) -> None:
        original(event)
        assert rec.state is not None
        worst[0] = max(worst[0], lw.walk_bytes(rec.state))
        assert lw.walk_bytes(rec.state) <= granted[0]

    rec.on_link = on_link  # type: ignore[method-assign]
    state, _, _ = _walk(wide, reserve=reserve, recorder=rec, attrs="names")
    assert worst[0] > 0
    assert state.done
    assert asks
    assert min(asks) >= lw.RESERVE_STEP


# ---------------------------------------------------------------------------------------------
# damaged files, errors
# ---------------------------------------------------------------------------------------------
def test_damaged_objects_are_counted_with_samples(
    fixtures: FixtureStore, budget: MemoryBudget
) -> None:
    path = fixtures.path("bad", "bad_corrupt_header.h5")
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle)
    assert state.errors == 1
    ((sample_path, message),) = state.error_samples
    assert sample_path == "/headers/victim"
    assert "bad object header" in message
    victim = rec.links[rec.paths.index("/headers/victim")]
    assert victim.kind == ENTRY_UNKNOWN
    assert victim.address == -1


def test_a_changed_file_ends_the_walk(zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch) -> None:
    real = lw._objinfo

    def broken(loc: Any, raw: bytes) -> tuple[int, int, int]:
        if raw == b".":  # the group's own check at a step's start
            return real(loc, raw)
        raise RuntimeError("Can't get info for object (bad object header version number)")

    unchanged = lw.start_walk(zoo)
    changed = lw.start_walk(zoo)
    monkeypatch.setattr(lw, "_objinfo", broken)
    # unchanged on disk: every unreadable link is counted and the walk goes on
    more = lw.walk_step(
        zoo, unchanged, on_link=lambda _e: None, check=_nothing, should_yield=_never
    )
    assert more is False
    assert unchanged.errors == 13  # zoo's 13 root links, none of them entered
    assert len(unchanged.error_samples) == 13
    # changed on disk: the walk ends with FileChangedError
    monkeypatch.setattr(zoo, "modified", lambda: True)
    with pytest.raises(FileChangedError):
        lw.walk_step(zoo, changed, on_link=lambda _e: None, check=_nothing, should_yield=_never)


def test_a_closed_file_raises(zoo: LocalH5File) -> None:
    state = lw.start_walk(zoo)
    zoo.close()
    with pytest.raises(TinyH5Error):
        lw.walk_step(zoo, state, on_link=lambda _e: None, check=_nothing, should_yield=_never)


def test_the_root_must_be_a_group(zoo: LocalH5File) -> None:
    with pytest.raises(ObjectNotFoundError):
        lw.start_walk(zoo, "/missing")
    with pytest.raises(TinyH5Error):
        lw.start_walk(zoo, "/links/hard")
    with pytest.raises(ValueError, match="attrs"):
        lw.start_walk(zoo, attrs="everything")  # type: ignore[arg-type]
    state = lw.start_walk(zoo, "/cycle")
    assert lw.frame_path(state) == "/cycle"


def test_event_path_needs_the_current_frame(zoo: LocalH5File) -> None:
    state = lw.start_walk(zoo)
    kept: list[lw.LinkEvent] = []
    lw.walk_step(zoo, state, on_link=kept.append, check=_nothing, should_yield=lambda _w, _s: True)
    assert kept
    stale = lw.LinkEvent("x", ENTRY_GROUP, len(state._frames) + 3, -1, 0, None)
    with pytest.raises(ValueError, match="current frame"):
        lw.event_path(state, stale)


# ---------------------------------------------------------------------------------------------
# attributes
# ---------------------------------------------------------------------------------------------
def _scalar_string(obj: Any, name: str, value: bytes, size: int, pad: int) -> None:
    tid = h5py.h5t.C_S1.copy()
    tid.set_size(size)
    tid.set_strpad(pad)
    space = h5py.h5s.create(h5py.h5s.SCALAR)
    aid = h5a.create(obj.id, name.encode(), tid, space)
    aid.write(np.array(value, dtype=f"S{size}"), mtype=tid)
    aid.close()


class _ReadSpy:
    """``linkwalk.h5a`` with an ``open`` whose ids record their reads by attribute name."""

    def __init__(self) -> None:
        self.reads: list[bytes] = []

    def namespace(self) -> types.SimpleNamespace:
        spy = self

        class _Aid:
            def __init__(self, aid: Any, name: bytes) -> None:
                self._aid = aid
                self._name = name

            def __getattr__(self, attr: str) -> Any:
                return getattr(self._aid, attr)

            def read(self, *args: Any, **kwargs: Any) -> Any:
                spy.reads.append(self._name)
                return self._aid.read(*args, **kwargs)

        def open_(obj: Any, name: bytes | None = None, **kwargs: Any) -> Any:
            aid = h5a.open(obj, name, **kwargs) if name is not None else h5a.open(obj, **kwargs)
            return _Aid(aid, bytes(aid.name))

        return types.SimpleNamespace(
            open=open_, iterate=h5a.iterate, get_num_attrs=h5a.get_num_attrs
        )


_HUGE_VLEN_SCRIPT = """
import sys
import h5py
with h5py.File(sys.argv[1], "a") as f:
    f.create_dataset("big", shape=(0,), dtype="i1").attrs["huge"] = "v" * (64 * 1024 * 1024)
"""


def _add_huge_vlen_attribute(path: Path) -> None:
    """``/big@huge``: a 64 MiB variable-length string, written by a child process so that the
    string and HDF5's conversion buffers (about 215 MB the allocator keeps) never count in this
    process's peak (13 L-5)."""
    subprocess.run(  # this interpreter, a fixed script
        [sys.executable, "-c", _HUGE_VLEN_SCRIPT, str(path)], check=True, timeout=300
    )


def test_attribute_events_read_only_short_fixed_strings(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "attrs.h5"
    with h5py.File(path, "w") as f:
        f.attrs["title"] = np.bytes_(b"root title")
        d = f.create_dataset("d", shape=(0,), dtype="i1")
        _scalar_string(d, "nullterm", b"ab\x00cd", 6, h5py.h5t.STR_NULLTERM)
        _scalar_string(d, "nullpad", b"xy", 6, h5py.h5t.STR_NULLPAD)
        _scalar_string(d, "spacepad", b"pad", 6, h5py.h5t.STR_SPACEPAD)
        d.attrs.create("utf8", np.bytes_("grüße".encode()), dtype=h5py.string_dtype("utf-8", 12))
        d.attrs.create("exact", np.bytes_(b"z" * 4_096))
        d.attrs.create("toolong", np.bytes_(b"z" * 4_097))
        d.attrs.create("one", np.array([b"single"], dtype="S6"))
        d.attrs.create("two", np.array([b"a", b"b"], dtype="S1"))
        d.attrs["number"] = 7
        d.attrs["vlen"] = "a variable-length string"
        d.attrs.create("null", h5py.Empty("S4"))
    _add_huge_vlen_attribute(path)
    spy = _ReadSpy()
    monkeypatch.setattr(lw, "h5a", spy.namespace())
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle, attrs="values")
        _, names, _ = _walk(handle, attrs="names")
    texts = {(p, n): t for p, n, t in rec.attrs}
    assert texts == {
        ("/", "title"): "root title",
        ("/d", "nullterm"): "ab",
        ("/d", "nullpad"): "xy",
        ("/d", "spacepad"): "pad",
        ("/d", "utf8"): "grüße",
        ("/d", "exact"): "z" * 4_096,
        ("/d", "toolong"): None,
        ("/d", "one"): "single",
        ("/d", "two"): None,
        ("/d", "number"): None,
        ("/d", "vlen"): None,
        ("/d", "null"): None,
        ("/big", "huge"): None,
    }
    assert b"huge" not in spy.reads
    assert b"vlen" not in spy.reads
    assert b"toolong" not in spy.reads
    assert sorted(spy.reads) == sorted(
        [b"title", b"nullterm", b"nullpad", b"spacepad", b"utf8", b"exact", b"one"]
    )
    assert all(t is None for _, _, t in names.attrs)
    assert sorted((p, n) for p, n, _ in names.attrs) == sorted(texts)
    assert state.objects == 2
    path.unlink()
    gc.collect()


def test_objects_with_several_links_are_searched_once(zoo: LocalH5File) -> None:
    _state, rec, _ = _walk(zoo, attrs="names")
    per_object: dict[str, int] = {}
    for p, _name, _ in rec.attrs:
        per_object[p] = per_object.get(p, 0) + 1
    # /types/compound_t has two links (nlink 2): its attributes appear under one path only
    oracle = wo.oracle_walk(zoo.path, attrs="names")
    assert sorted(rec.attrs) == sorted(oracle.attrs)
    assert len([p for p in per_object if p.startswith("/attrs/many_300")]) == 1
    assert per_object["/attrs/many_300"] == 300


def test_the_attribute_cap_and_the_prefix_fallback(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "attrcap.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("d", shape=(0,), dtype="i1")
        for i in range(1_005):
            d.attrs[f"a{i:04d}"] = np.bytes_(b"v")
    with _open(path, budget) as handle:
        _, rec, _ = _walk(handle, attrs="values", should_yield=lambda _w, _s: True)
        assert [n for _, n, _ in rec.attrs] == [f"a{i:04d}" for i in range(lw.ATTRS_PER_OBJECT)]

        def refuse(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("Error iterating over attributes (new prefix does not match)")

        monkeypatch.setattr(
            lw,
            "h5a",
            types.SimpleNamespace(open=h5a.open, iterate=refuse, get_num_attrs=h5a.get_num_attrs),
        )
        _, by_index, _ = _walk(handle, attrs="values", should_yield=lambda _w, _s: True)
    assert by_index.attrs == rec.attrs
    path.unlink()


def test_a_damaged_attribute_in_the_prefix_fallback_is_counted(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review finding (gate 1): in the by-index attribute pass (``H5Aiterate`` refused) an
    object whose attributes cannot be counted, or one that cannot be opened, is a damaged
    object, counted with a sample, and the walk goes on; it never ends the search."""
    path = tmp_path / "attrdamage.h5"
    with h5py.File(path, "w") as f:
        for name in ("d", "e", "ok"):
            dset = f.create_dataset(name, shape=(0,), dtype="i1")
            for i in range(3):
                dset.attrs[f"a{i}"] = np.bytes_(b"v")

    def name_of(obj: Any) -> bytes:
        return bytes(h5py.h5i.get_name(obj))

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("Error iterating over attributes (new prefix does not match)")

    def open_attr(loc: Any, name: Any = None, **kwargs: Any) -> Any:
        if name is None and kwargs.get("index") == 1 and name_of(loc) == b"/d":
            raise RuntimeError("Unable to open attribute (bad object header version number)")
        return h5a.open(loc, **kwargs) if name is None else h5a.open(loc, name, **kwargs)

    def count(obj: Any) -> int:
        if name_of(obj) == b"/e":
            raise RuntimeError("Unable to get attribute count (bad object header)")
        return int(h5a.get_num_attrs(obj))

    monkeypatch.setattr(
        lw, "h5a", types.SimpleNamespace(open=open_attr, iterate=refuse, get_num_attrs=count)
    )
    with _open(path, budget) as handle:
        state, rec, _ = _walk(handle, attrs="values")
    assert [p for p, _ in state.error_samples] == ["/d", "/e"]
    assert state.errors == 2
    assert "bad object header" in state.error_samples[0][1]
    assert [(p, n) for p, n, _ in rec.attrs] == [
        ("/d", "a0"),  # read before the damaged one; the pass ends there
        ("/ok", "a0"),
        ("/ok", "a1"),
        ("/ok", "a2"),
    ]
    assert sorted(rec.paths) == ["/d", "/e", "/ok"]
    path.unlink()


# ---------------------------------------------------------------------------------------------
# check() and should_yield cadence
# ---------------------------------------------------------------------------------------------
class _Boom(Exception):
    pass


def _raising_walk(handle: LocalH5File, *, attrs: lw.AttrMode, at: int) -> tuple[int, BaseException]:
    rec = _Recorder()
    boom = _Boom("cancelled")
    count = [0]

    def on_link(_event: lw.LinkEvent) -> None:
        count[0] += 1

    def on_attr(_event: lw.AttrEvent) -> None:
        count[0] += 1

    def check() -> None:
        if count[0] >= at:
            raise boom

    state = lw.start_walk(handle, attrs=attrs)
    rec.state = state

    def run() -> None:
        while lw.walk_step(
            handle, state, on_link=on_link, on_attr=on_attr, check=check, should_yield=_never
        ):
            pass

    with pytest.raises(_Boom) as info:
        run()
    assert info.value is boom  # re-raised as itself, never SystemError
    return count[0], info.value


def test_check_raising_stops_within_a_check_interval(wide: LocalH5File) -> None:
    for at in (1, 300, 5_000, 20_000):
        events, _ = _raising_walk(wide, attrs="none", at=at)
        assert at <= events <= at + lw.WALK_CHECK_UNITS


def test_check_raising_inside_an_attribute_loop(tmp_path: Path, budget: MemoryBudget) -> None:
    path = tmp_path / "attrs1000.h5"
    with h5py.File(path, "w") as f:
        for k in range(3):
            d = f.create_dataset(f"d{k}", shape=(0,), dtype="i1")
            for i in range(1_000):
                d.attrs[f"attr{i:04d}"] = i
    with _open(path, budget) as handle:
        for at in (10, 700, 1_500, 2_700):  # a check follows each (3,003 units in all)
            events, _ = _raising_walk(handle, attrs="names", at=at)
            assert at <= events <= at + lw.WALK_CHECK_UNITS
    path.unlink()


def test_should_yield_gets_the_walk_time_without_the_skips(wide: LocalH5File) -> None:
    clock = _fake_clock(1e-5)
    seen: list[tuple[float, float]] = []

    def should_yield(walked: float, skip: float) -> bool:
        seen.append((walked, skip))
        return True

    state = lw.start_walk(wide, "/wide")
    steps = 0
    skips = []
    while lw.walk_step(
        wide, state, on_link=lambda _e: None, check=_nothing, should_yield=should_yield, clock=clock
    ):
        steps += 1
        skips.append(state.last_skip_ms)
    assert steps == 20_004 // lw.WALK_CHECK_UNITS
    assert skips[0] == 0.0  # the first step started at index 0
    assert all(s > 0.0 for s in skips[1:])  # every later step resumed the group
    assert all(w >= 0.0 for w, _ in seen)
    # each step: its walked time excludes its one skip (one clock tick here)
    assert all(math.isclose(s, 0.01) for _, s in seen[1:])

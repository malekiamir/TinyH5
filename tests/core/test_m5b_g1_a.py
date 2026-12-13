"""Gate 1 (a) cross test (Milestone 5b contract 9, gate duties after wave 1): ``core.linkwalk``
against an ``H5Lvisit`` oracle on every ci fixture, bad ones included.

The oracle is HDF5's own recursive link visit (``H5Lvisit`` through h5py's low-level
``GroupID.links.visit``), not ``tests/core/walk_oracle.py``'s emulation of the walk's rule. Its
traversal order differs from the walk's (it enters a subgroup as soon as it meets its link; the
walk lists a group's own links first), so the comparison is order-independent: every link is the
triple ``(address of the group holding it, link name as bytes, kind)``, where the holder's address
is resolved from the link's path with ``H5Gget_objinfo`` and the kind comes from ``H5Lvisit``'s
link type (soft, external, user-defined) or, for a hard link, ``H5Gget_objinfo`` of the target
without following links (group, dataset, named datatype; unknown when its header cannot be
read). ``H5Lvisit`` enters each group once (it records groups with more than one link), as the
walk does, so both list each link of each reachable group exactly once whichever path reached
the group first.

The walk runs in many resumed steps (a seeded random ``should_yield``) and must give the same
triple set, the same link count and the same number of groups walked. Files whose ``H5Lvisit``
fails part-way (a damaged object header) are compared on the links the oracle saw before failing
(a subset of the walk's), and the walk must count the damage in ``errors``.

The 400,000-link old-style and dense files of SR1 are compared with the same oracle by the gate's
scratch script (``check-1-finish/gate_a.py``, not part of the suite: building them takes about
12 s each and 62 MB, 8.4); :func:`lvisit_triples` and :func:`walk_triples` are shared with it.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import pytest
from h5py import h5, h5g, h5l

from tests.conftest import FixtureStore
from tinyh5.core import linkwalk as lw
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File

FIXTURE_NAMES = (
    "bad",
    "big_table",
    "huge_contig",
    "huge_sparse",
    "pandas_store",
    "wide_group",
    "zoo",
)
#: ``nodeinfo.ENTRY_*`` values, written out (the oracle shares no code with the walk).
UNKNOWN, GROUP, DATASET, DATATYPE, SOFT, EXTERNAL, USER = 0, 1, 2, 3, 4, 5, 7
_OBJ_KIND = {int(h5g.GROUP): GROUP, int(h5g.DATASET): DATASET, int(h5g.TYPE): DATATYPE}

type Triple = tuple[int, bytes, int]


def _address(fid: h5py.h5f.FileID, path: bytes) -> int:
    objno = h5g.get_objinfo(fid, path or b"/", follow_link=False).objno
    return int(objno[0]) | (int(objno[1]) << 32)


@dataclass
class LvisitResult:
    triples: set[Triple] = field(default_factory=set)
    links: int = 0
    #: addresses of the groups the visit entered (the root's included)
    groups: set[int] = field(default_factory=set)
    #: the exception that stopped the visit part-way, if any
    failure: BaseException | None = None


def lvisit_triples(path: Path | str) -> LvisitResult:
    """Every link ``H5Lvisit`` reports for the file at ``path`` as order-independent triples."""
    out = LvisitResult()
    with h5py.File(path, "r") as f:
        fid = f.id
        parents: dict[bytes, int] = {b"": _address(fid, b"/")}
        out.groups.add(parents[b""])

        def parent_of(name: bytes) -> int:
            holder = name.rpartition(b"/")[0]
            found = parents.get(holder)
            if found is None:
                found = parents[holder] = _address(fid, b"/" + holder)
            return found

        def visit(name: bytes, linfo: Any) -> None:
            ltype = linfo.type
            kind = USER
            if ltype == h5l.TYPE_HARD:
                try:
                    stat = h5g.get_objinfo(fid, b"/" + name, follow_link=False)
                    kind = _OBJ_KIND.get(int(stat.type), UNKNOWN)
                    if kind == GROUP:
                        objno = stat.objno
                        out.groups.add(int(objno[0]) | (int(objno[1]) << 32))
                except Exception:
                    kind = UNKNOWN
            elif ltype == h5l.TYPE_SOFT:
                kind = SOFT
            elif ltype == h5l.TYPE_EXTERNAL:
                kind = EXTERNAL
            out.triples.add((parent_of(name), name.rpartition(b"/")[2], kind))
            out.links += 1

        try:
            fid.links.visit(visit, info=True, idx_type=h5.INDEX_NAME, order=h5.ITER_NATIVE)
        except Exception as exc:
            out.failure = exc
    return out


@dataclass
class WalkResult:
    state: lw.WalkState
    events: list[tuple[str, lw.LinkEvent]]
    steps: int


def walk(
    handle: LocalH5File,
    should_yield: Callable[[float, float], bool],
    clock: Callable[[], float] | None = None,
) -> WalkResult:
    """The whole-file walk of ``handle`` in steps; each event with its path."""
    state = lw.start_walk(handle, "/")
    events: list[tuple[str, lw.LinkEvent]] = []

    def on_link(event: lw.LinkEvent) -> None:
        events.append((lw.event_path(state, event), event))

    steps = 0
    kwargs: dict[str, Any] = {} if clock is None else {"clock": clock}
    while True:
        steps += 1
        more = lw.walk_step(
            handle,
            state,
            on_link=on_link,
            on_attr=None,
            check=lambda: None,
            should_yield=should_yield,
            **kwargs,
        )
        if not more:
            return WalkResult(state, events, steps)


def walk_triples(path: Path | str, events: list[tuple[str, lw.LinkEvent]]) -> set[Triple]:
    """The walk's events as the oracle's triples (holders resolved with h5py, independently of
    the walk's own frames)."""
    found: set[Triple] = set()
    with h5py.File(path, "r") as f:
        fid = f.id
        parents: dict[bytes, int] = {}
        for text, event in events:
            raw = text.encode("utf-8", "surrogateescape")
            holder = raw.rpartition(b"/")[0]
            address = parents.get(holder)
            if address is None:
                address = parents[holder] = _address(fid, holder or b"/")
            found.add((address, event.name.encode("utf-8", "surrogateescape"), int(event.kind)))
    return found


def _fixture_files(fixtures: FixtureStore, name: str) -> list[Path]:
    return [fixtures.root / f for f in fixtures.entry(name)["files"]]


def _h5py_opens(path: Path) -> bool:
    try:
        with h5py.File(path, "r"):
            return True
    except Exception:
        return False


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_the_walk_equals_h5lvisit_on_every_ci_fixture(fixtures: FixtureStore, name: str) -> None:
    budget = MemoryBudget(512 * 1024 * 1024)
    rng = random.Random(f"gate1a-{name}")
    compared = 0
    for path in _fixture_files(fixtures, name):
        try:
            handle = LocalH5File(path, budget)
            handle.open()
        except TinyH5Error:
            assert not _h5py_opens(path), f"{path.name} opens with h5py but not as a FileHandle"
            continue
        with handle:
            result = walk(handle, lambda _w, _s: rng.random() < 0.3)
        oracle = lvisit_triples(path)
        state = result.state
        assert state.done, path.name
        assert state.stopped is None, path.name
        mine = walk_triples(path, result.events)
        assert len(mine) == len(result.events), f"{path.name}: a link was met twice"
        if oracle.failure is None:
            assert mine == oracle.triples, path.name
            assert state.links == oracle.links, path.name
            assert state.groups == len(oracle.groups), path.name
        else:  # H5Lvisit stopped at a damaged object; the walk counted it and went on
            assert oracle.triples <= mine, path.name
            assert state.errors >= 1, (path.name, oracle.failure)
        compared += 1
    assert compared >= 1


def test_the_oracle_sees_what_the_walk_never_follows(tmp_path: Path) -> None:
    """The oracle's own control: a soft link, an external link to a missing file, a DAG and a
    cycle give the expected triples (each group entered once, nothing followed)."""
    path = tmp_path / "control.h5"
    with h5py.File(path, "w", libver="earliest") as f:
        a = f.create_group("a")
        b = a.create_group("b")
        f["dag"] = b  # one group under two parents
        b["up"] = a  # a cycle
        f["soft"] = h5py.SoftLink("/a")
        f["ext"] = h5py.ExternalLink("missing.h5", "/x")
        b.create_dataset("d", data=1)
    oracle = lvisit_triples(path)
    assert oracle.failure is None
    with h5py.File(path, "r") as f:
        root, a_addr, b_addr = (_address(f.id, p) for p in (b"/", b"/a", b"/a/b"))
    assert oracle.triples == {
        (root, b"a", GROUP),
        (root, b"dag", GROUP),
        (root, b"soft", SOFT),
        (root, b"ext", EXTERNAL),
        (a_addr, b"b", GROUP),
        (b_addr, b"up", GROUP),
        (b_addr, b"d", DATASET),
    }
    assert oracle.links == 7
    assert oracle.groups == {root, a_addr, b_addr}
    budget = MemoryBudget(64 * 1024 * 1024)
    handle = LocalH5File(path, budget)
    handle.open()
    with handle:
        result = walk(handle, lambda _w, _s: False)
    assert walk_triples(path, result.events) == oracle.triples
    assert result.state.links == 7
    assert result.state.groups == 3

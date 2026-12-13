"""``services.badges.compute_badges`` (contract 4.4 and 8.1): one badge, size, refined kind and
count per painted row, external links never resolved, per-row errors as ``ErrorInfo``,
deadline slicing and cancellation."""

from __future__ import annotations

import dataclasses
import gc
import itertools
import pickle
import types
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core import nodeinfo as ni
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileChangedError, FileGoneError
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    NodeInfo,
    NodeKind,
    child_entries,
    count_children,
    inspect_node,
)
from tinyh5.core.util import MiB
from tinyh5.services import badges as badges_mod
from tinyh5.services.badges import (
    UNREADABLE_BADGE,
    BadgeRows,
    child_path,
    compute_badges,
    refined_kind,
)
from tinyh5.services.requests import Cancelled
from tinyh5.services.types import Kind


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with open_file(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        yield handle


def rows_of(handle: LocalH5File, group: str, count: int = 1_000) -> list[tuple[int, str, int]]:
    page = child_entries(handle, group, 0, count)
    return [(i, n, k) for i, (n, k) in enumerate(zip(page.names, page.kinds, strict=True))]


def run(handle: LocalH5File, group: str, rows: list[tuple[int, str, int]]) -> BadgeRows:
    out = BadgeRows()
    done = compute_badges(handle, group, rows, out, check=no_check)
    assert done == len(rows) == len(out)
    return out


def by_name(out: BadgeRows, rows: list[tuple[int, str, int]]) -> dict[str, tuple[str, int, int]]:
    names = {r: n for r, n, _ in rows}
    return {
        names[r]: (b, s, k)
        for r, b, s, k in zip(out.rows, out.badges, out.sizes, out.kinds, strict=True)
    }


def no_check() -> None:
    """A ``check`` that never cancels."""


# ---------------------------------------------------------------------------------- kinds
def test_every_kind_of_zoo_row(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/links")
    out = run(zoo, "/links", rows)
    assert_plain(out.errors)
    got = by_name(out, rows)
    # External links: never resolved, the stored target is the badge.
    assert got["external"] == ("→ zoo_external.h5:/data", -1, Kind.EXTERNAL)
    assert got["external_missing"] == ("→ missing_file.h5:/x", -1, Kind.EXTERNAL)
    assert got["external_self"] == ("→ zoo.h5:/links", -1, Kind.EXTERNAL)
    # Soft links resolve: broken ones (missing target, loops) become BROKEN.
    assert got["soft"] == ("→ /dtypes/int32", -1, Kind.SOFT)
    assert got["soft_to_group"][2] == Kind.SOFT
    assert got["soft_broken"] == ("broken → /nonexistent", -1, Kind.BROKEN)
    assert got["soft_loop_a"][0].startswith("broken → ")
    assert got["soft_loop_a"][2] == Kind.BROKEN
    assert got["soft_loop_b"][2] == Kind.BROKEN
    # A hard link to a dataset is a dataset with its storage size.
    hard = inspect_node(zoo, "/links/hard")
    assert got["hard"] == (hard.badge, hard.storage_bytes, Kind.DATASET)
    assert out.errors == {}
    assert out.size_pending == []
    assert all(c == -1 for c in out.counts)


def test_datasets_groups_and_named_types(zoo: LocalH5File) -> None:
    for group in ("/dtypes", "/shapes", "/layouts", "/types", "/groups", "/filters", "/vds"):
        rows = rows_of(zoo, group)
        out = run(zoo, group, rows)
        for (row, name, kind), badge, size, refined in zip(
            rows, out.badges, out.sizes, out.kinds, strict=True
        ):
            assert out.rows[row] == row
            info = inspect_node(
                zoo, child_path(group, name), storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS
            )
            assert refined == kind  # hard links keep their kind
            if info.kind is NodeKind.GROUP and info.index_type == "creation_order":
                info = dataclasses.replace(info, child_count=count_children(zoo, info.path))
            assert badge == info.badge, name
            assert size == (info.storage_bytes if info.kind is NodeKind.DATASET else -1), name
        assert out.errors == {}


def test_new_style_groups_get_their_count(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/groups")
    out = run(zoo, "/groups", rows)
    got = dict(zip([n for _, n, _ in rows], out.counts, strict=True))
    assert got["dense_5000"] == 5_000  # creation order tracked and indexed: counted
    assert got["compact_3"] == -1  # name index: left to the worker (contract 7.2)
    assert got["empty"] == -1
    badges = dict(zip([n for _, n, _ in rows], out.badges, strict=True))
    dense = inspect_node(zoo, "/groups/dense_5000")
    assert badges["dense_5000"] == dataclasses.replace(dense, child_count=5_000).badge
    assert badges["dense_5000"].endswith(" items")
    assert badges["compact_3"] == "group"


def test_cycle_rows_stay_cycles(zoo: LocalH5File) -> None:
    rows = [(0, "self", int(Kind.CYCLE)), (1, "root", int(Kind.CYCLE))]
    out = run(zoo, "/cycle", rows)
    assert list(out.kinds) == [Kind.CYCLE, Kind.CYCLE]
    assert out.counts == [-1, -1]


def test_root_children(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/")
    out = run(zoo, "/", rows)
    assert set(out.kinds) == {Kind.GROUP}
    assert out.errors == {}


def test_refined_kind_rules() -> None:
    link = NodeInfo("/l", "l", NodeKind.UNKNOWN_LINK)
    assert refined_kind(Kind.USER_LINK, link) == Kind.USER_LINK
    broken = NodeInfo("/b", "b", NodeKind.BROKEN_LINK)
    assert refined_kind(Kind.SOFT, broken) == Kind.BROKEN
    group = NodeInfo("/g", "g", NodeKind.GROUP)
    assert refined_kind(Kind.CYCLE, group) == Kind.CYCLE
    assert refined_kind(Kind.UNKNOWN, group) == Kind.GROUP
    assert refined_kind(Kind.MORE_AFTER, group) == Kind.MORE_AFTER
    assert refined_kind(200, group) == 200


def test_child_path() -> None:
    assert child_path("/", "a") == "/a"
    assert child_path("/g", "a") == "/g/a"
    assert child_path("/g/", "a b") == "/g/a b"


# ---------------------------------------------------------------------------------- external
def test_external_rows_are_never_resolved(
    zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, bool]] = []
    real = ni.inspect_node

    def spy(handle: LocalH5File, path: str, **kwargs: object) -> NodeInfo:
        calls.append((path, bool(kwargs.get("resolve_links", True))))
        return real(handle, path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(badges_mod, "inspect_node", spy)
    rows = rows_of(zoo, "/links")
    run(zoo, "/links", rows)
    resolved = dict(calls)
    for _, name, kind in rows:
        assert resolved[f"/links/{name}"] is (kind != Kind.EXTERNAL)


# ---------------------------------------------------------------------------------- errors
def test_unreadable_row_gets_error_info(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    path = fixtures.path("bad", "bad_corrupt_header.h5")
    victim = fixtures.info("bad")["files"]["bad_corrupt_header.h5"]["corrupted_header"]["path"]
    group, _, name = victim.rpartition("/")
    with open_file(path, budget) as handle:
        rows = rows_of(handle, group or "/")
        out = run(handle, group or "/", rows)
    got = by_name(out, rows)
    victim_row = next(r for r, n, _ in rows if n == name)
    assert got[name] == (UNREADABLE_BADGE, -1, Kind.UNKNOWN)
    error = out.errors[victim_row]
    assert not error.internal
    assert error.object_path == victim
    assert error.file_path == handle.path
    assert_plain(error)
    others = [n for _, n, _ in rows if n != name]
    assert others
    assert all(got[n][0] != UNREADABLE_BADGE for n in others)


def test_missing_row_is_an_error_not_a_failure(zoo: LocalH5File) -> None:
    rows = [(0, "int32", int(Kind.DATASET)), (1, "no such name", int(Kind.DATASET))]
    out = run(zoo, "/dtypes", rows)
    assert out.badges[1] == UNREADABLE_BADGE
    assert out.kinds[1] == Kind.DATASET
    assert out.errors[1].kind == "ObjectNotFoundError"
    assert out.badges[0].startswith("int32")
    assert set(out.errors) == {1}


@pytest.mark.parametrize("error", [FileChangedError, FileGoneError])
def test_changed_or_gone_file_ends_the_batch(
    zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    real = ni.inspect_node
    calls = itertools.count()

    def failing(handle: LocalH5File, path: str, **kwargs: object) -> NodeInfo:
        if next(calls) == 1:
            raise error(handle.path)
        return real(handle, path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(badges_mod, "inspect_node", failing)
    rows = rows_of(zoo, "/dtypes")[:5]
    out = BadgeRows()
    with pytest.raises(error):
        compute_badges(zoo, "/dtypes", rows, out, check=no_check)
    assert out.rows == [0]  # the first row stays done


# ---------------------------------------------------------------------------------- slicing
class FakeClock:
    """``time.perf_counter`` stand-in advanced by the patched ``inspect_node``."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_deadline_stops_before_the_next_row(
    zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    real = ni.inspect_node

    def slow(handle: LocalH5File, path: str, **kwargs: object) -> NodeInfo:
        clock.now += 0.008  # 8 ms per row
        return real(handle, path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(badges_mod, "time", types.SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(badges_mod, "inspect_node", slow)
    rows = rows_of(zoo, "/dtypes")
    out = BadgeRows()
    done = compute_badges(zoo, "/dtypes", rows, out, check=no_check, deadline=clock.now + 0.020)
    # 8, 16, 24 ms: the third row ends past the 20 ms deadline, so nothing after it starts.
    assert done == 3 == len(out)
    assert out.rows == [0, 1, 2]
    rest = rows[done:]
    more = compute_badges(zoo, "/dtypes", rest, out, check=no_check, deadline=clock.now + 0.020)
    assert more == 3
    assert out.rows == [0, 1, 2, 3, 4, 5]


def test_at_least_one_row_per_call(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/dtypes")
    out = BadgeRows()
    done = compute_badges(zoo, "/dtypes", rows, out, check=no_check, deadline=0.0)
    assert done == 1
    assert len(out) == 1


def test_no_deadline_does_every_row(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/dtypes")
    out = BadgeRows()
    assert compute_badges(zoo, "/dtypes", rows, out, check=no_check, deadline=None) == len(rows)


def test_check_cancels_between_rows(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/dtypes")
    calls = itertools.count()

    def check() -> None:
        if next(calls) == 4:
            raise Cancelled

    out = BadgeRows()
    with pytest.raises(Cancelled):
        compute_badges(zoo, "/dtypes", rows, out, check=check)
    assert out.rows == [0, 1, 2, 3]


def test_empty_rows(zoo: LocalH5File) -> None:
    out = BadgeRows()
    assert compute_badges(zoo, "/dtypes", [], out, check=no_check) == 0
    assert len(out) == 0


# ---------------------------------------------------------------------------------- sizes
@pytest.fixture
def chunky(tmp_path: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    """Datasets just under and over the chunk-grid limit (nothing written: the grid alone
    decides), a small compressed one and a zero-size one."""
    path = tmp_path / "chunky.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("over", shape=(STORAGE_SIZE_IO_MAX_CHUNKS + 1,), chunks=(1,), dtype="u1")
        f.create_dataset("at", shape=(STORAGE_SIZE_IO_MAX_CHUNKS,), chunks=(1,), dtype="u1")
        f.create_dataset("gz", data=np.arange(1000.0), chunks=(100,), compression="gzip")
        f.create_dataset("zero", shape=(0,), dtype="f4")
        f.create_dataset("scalar", data=3)
        f["link_over"] = h5py.SoftLink("/over")
    with open_file(path, budget) as handle:
        yield handle


def test_large_chunk_grids_are_left_to_the_worker(chunky: LocalH5File) -> None:
    rows = rows_of(chunky, "/")
    out = run(chunky, "/", rows)
    got = by_name(out, rows)
    over = next(r for r, n, _ in rows if n == "over")
    assert out.size_pending == [over]
    assert got["over"][1] == -1
    assert got["at"][1] == inspect_node(chunky, "/at").storage_bytes
    assert got["gz"][1] == inspect_node(chunky, "/gz").storage_bytes > 0
    assert got["zero"][1] == 0
    assert got["scalar"][1] == 8
    assert got["link_over"] == ("→ /over", -1, Kind.SOFT)  # a link row has no size


def test_badge_rows_are_plain_and_picklable(zoo: LocalH5File) -> None:
    rows = rows_of(zoo, "/links")
    out = run(zoo, "/links", rows)
    fields = (out.rows, out.badges, out.sizes, bytes(out.kinds), out.counts, out.errors)
    assert_plain(fields)
    assert pickle.loads(pickle.dumps(fields))[1] == out.badges  # noqa: S301  (own data)
    gc.collect()

"""Table targets in the Slicer (Milestone 5b contract 4.1.4, 3.6.2 #4, 8.1.2).

* ``info``, ``read``, ``vlen_estimate`` and ``fill_runs`` dispatch a target to
  ``core.tables``; ``peek_info`` and ``adopt_info`` make no HDF5 call for one; ``plan``,
  ``iter_blocks`` and ``plane_tiles`` refuse it with ``ValueError``;
* no path holding ``"\\x00"`` reaches h5py: spies on ``Group.__getitem__``, ``h5o.open``,
  ``h5g.open``, ``h5d.open``, ``h5a.open`` / ``h5a.exists`` (their names and ``obj_name``) and
  ``h5g.get_objinfo`` record every name while every Slicer entry point gets targets and
  malformed NUL paths;
* the plan cache: per generation (a refresh, a close and ``invalidate`` drop it), reserved in
  ``decoded_strings`` without ``force`` in an LRU of 64 (200 hand-written keys with the account
  limited to 1 MiB stay within the limit and at most 64 plans; a re-planned key gives an equal
  plan), a plan that does not fit is used once and planned again, only ``TableRefusedError`` is
  cached (a ``BudgetExceededError`` is planned again), and a shrunk limit trims the cache.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5a, h5d, h5g, h5o

from tests.conftest import FixtureStore
from tests.core.table_oracle import write_fixed_frame
from tinyh5.core import tables as tables_module
from tinyh5.core.adapters import TableKind, TablePlan, table_target
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.errors import (
    BudgetExceededError,
    ObjectNotFoundError,
    TableRefusedError,
    TinyH5Error,
)
from tinyh5.core.filehandle import FileHandle, LocalH5File, open_file
from tinyh5.core.slicer import TABLE_PLAN_ENTRIES, ReadRequest, Slicer
from tinyh5.core.util import MiB


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def store(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    try:
        yield handle
    finally:
        handle.close()


def _count_plans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = tables_module.inspect_table

    def inspect(handle: FileHandle, slicer: Any, group: str, kind: TableKind) -> TablePlan:
        calls.append(group)
        return real(handle, slicer, group, kind)

    monkeypatch.setattr(tables_module, "inspect_table", inspect)
    return calls


# --------------------------------------------------------------------------- dispatch
def test_the_four_methods_dispatch_a_target(store: LocalH5File, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    target = table_target("/table")
    info = slicer.info(store, target)
    assert info.path == target
    assert info.table_kind == "pandas_frame_table"
    assert slicer.peek_info(store, target) is info
    assert slicer.peek_info(store, table_target("/table", "index")) is not None
    assert slicer.adopt_info(store, target, info) is info
    with slicer.read(store, ReadRequest(target, selection=slice(0, 4), fields=("id",))) as res:
        assert res.array["id"].tolist() == [0, 1, 2, 3]
    assert slicer.vlen_estimate(store, target) is None
    runs = slicer.fill_runs(store, target, axis=0, index=(0,))
    assert runs is not None
    assert runs.n == 10_000
    assert slicer.table_plan(store, "/table").rows == 10_000


def test_peek_and_adopt_make_no_plan(store: LocalH5File, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    target = table_target("/fixed")
    assert slicer.peek_info(store, target) is None
    assert slicer.vlen_estimate(store, target) is None
    planned = slicer.info(store, target)
    other = slicer.info(store, "/fixed/axis1")
    assert slicer.adopt_info(store, target, other) is planned
    assert len(slicer._plans) == 1
    never_opened = LocalH5File(store.path, budget)
    assert slicer.peek_info(never_opened, target) is None


@pytest.mark.parametrize("call", ["plan", "iter_blocks", "plane_tiles"])
def test_dataset_only_methods_refuse_a_target(
    store: LocalH5File, budget: MemoryBudget, call: str
) -> None:
    slicer = Slicer(budget)
    target = table_target("/table")
    calls: dict[str, Callable[[], object]] = {
        "plan": lambda: slicer.plan(store, ReadRequest(target)),
        "iter_blocks": lambda: slicer.iter_blocks(store, ReadRequest(target)),
        "plane_tiles": lambda: slicer.plane_tiles(store, target, dims=(0, 1), index=(0, 0)),
    }
    with pytest.raises(ValueError, match="'/table' is a table, not a dataset"):
        calls[call]()
    assert len(slicer._plans) == 0


def _record(monkeypatch: pytest.MonkeyPatch) -> list[bytes | str]:
    names: list[bytes | str] = []

    def spy(owner: Any, attr: str, *, positions: tuple[int, ...], keys: tuple[str, ...]) -> None:
        real: Callable[..., Any] = getattr(owner, attr)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            names.extend(
                args[i] for i in positions if len(args) > i and isinstance(args[i], (bytes, str))
            )
            names.extend(kwargs[k] for k in keys if isinstance(kwargs.get(k), (bytes, str)))
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, attr, wrapper)

    spy(h5py.Group, "__getitem__", positions=(1,), keys=())
    spy(h5o, "open", positions=(1,), keys=("name",))
    spy(h5g, "open", positions=(1,), keys=("name",))
    spy(h5d, "open", positions=(1,), keys=("name",))
    spy(h5g, "get_objinfo", positions=(1,), keys=("name",))
    spy(h5a, "open", positions=(1,), keys=("name", "obj_name"))
    spy(h5a, "exists", positions=(1,), keys=("name", "obj_name"))
    return names


def test_no_nul_path_reaches_h5py(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = _record(monkeypatch)
    slicer = Slicer(budget)
    targets = [table_target(g) for g in ("/fixed", "/table", "/variants/blocks_table")]
    targets += [table_target("/table", "index"), table_target("/series", "index")]
    malformed = ["/fixed\x00other", "/fi\x00xed", "/table\x00table\x00index", "\x00"]
    for path in targets + malformed:
        for call in (
            lambda p: slicer.info(store, p),
            lambda p: slicer.read(store, ReadRequest(p, selection=slice(0, 2))).release(),
            lambda p: slicer.vlen_estimate(store, p),
            lambda p: slicer.fill_runs(store, p, axis=0, index=(0,)),
            lambda p: slicer.peek_info(store, p),
            lambda p: slicer.plan(store, ReadRequest(p)),
            lambda p: slicer.iter_blocks(store, ReadRequest(p)),
            lambda p: slicer.plane_tiles(store, p, dims=(0, 1), index=(0, 0)),
            lambda p: slicer.snippet(ReadRequest(p), handle=store),
        ):
            with contextlib.suppress(TinyH5Error, ValueError):
                call(path)
    assert names, "the spies saw no call"
    nul = [
        n
        for n in names
        if (n if isinstance(n, bytes) else n.encode("utf-8", "replace")).find(b"\x00") >= 0
    ]
    assert nul == []
    with pytest.raises(ObjectNotFoundError):  # nodeinfo._encode refuses it: the oracle
        slicer.info(store, "/fixed\x00other")


# --------------------------------------------------------------------------- the cache
def test_plans_are_kept_per_generation(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_plans(monkeypatch)
    slicer = Slicer(budget)
    first = slicer.table_plan(store, "/table")
    assert slicer.table_plan(store, "/table") is first
    assert calls == ["/table"]
    assert slicer.plan_nbytes > 0
    store.refresh()
    assert len(slicer._plans) == 0
    assert slicer.plan_nbytes == 0
    again = slicer.table_plan(store, "/table")
    assert again == first
    assert calls == ["/table", "/table"]
    slicer.invalidate(store)
    assert len(slicer._plans) == 0
    slicer.table_plan(store, "/table")
    slicer.close()
    assert slicer.plan_nbytes == 0


def test_only_refusals_are_cached(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_plans(monkeypatch)
    slicer = Slicer(budget)
    for _ in range(2):
        with pytest.raises(TableRefusedError, match="not a pandas key"):
            slicer.table_plan(store, "/native")
    assert calls == []  # refused by its pandas_type, before any plan; kept
    real = tables_module.inspect_table
    failures = [BudgetExceededError(1, 0, account=DECODED_STRINGS)]

    def flaky(handle: FileHandle, s: Any, group: str, kind: TableKind) -> TablePlan:
        if failures:
            calls.append(group)
            raise failures.pop()
        return real(handle, s, group, kind)  # counts the call itself

    monkeypatch.setattr(tables_module, "inspect_table", flaky)
    with pytest.raises(BudgetExceededError):
        slicer.table_plan(store, "/fixed")
    assert slicer.table_plan(store, "/fixed").rows == 10_000
    assert calls == ["/fixed", "/fixed"]


def test_refused_keys_are_cached(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "refused.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("k")
        write_fixed_frame(g, [(["a"], np.zeros((3, 1)))])
        del g["axis0"]
    calls = _count_plans(monkeypatch)
    handle = open_file(path, budget)
    try:
        slicer = Slicer(budget)
        for _ in range(3):
            with pytest.raises(TableRefusedError, match="axis0 is missing"):
                slicer.info(handle, table_target("/k"))
        assert calls == ["/k"]
        handle.refresh()
        with pytest.raises(TableRefusedError):
            slicer.table_plan(handle, "/k")
        assert calls == ["/k", "/k"]
    finally:
        handle.close()


def _many_keys(path: Path, count: int) -> None:
    with h5py.File(path, "w") as f:
        for i in range(count):
            rows = 5 + i % 7
            write_fixed_frame(
                f.create_group(f"key{i:03d}"),
                [([f"col{i}", "b"], np.arange(rows * 2, dtype=np.float64).reshape(rows, 2))],
            )


def test_the_lru_keeps_within_a_one_megabyte_account(tmp_path: Path) -> None:
    path = tmp_path / "many.h5"
    _many_keys(path, 200)
    budget = MemoryBudget(20 * MiB)  # decoded_strings: 5 % = 1 MiB
    limit = budget.limit(DECODED_STRINGS)
    assert limit == 1 * MiB
    handle = open_file(path, budget)
    try:
        slicer = Slicer(budget)
        first = slicer.table_plan(handle, "/key000")
        peak_plans = 0
        for i in range(200):
            plan = slicer.table_plan(handle, f"/key{i:03d}")
            assert plan.columns[0].name == f"col{i}"
            assert budget.used(DECODED_STRINGS) <= limit
            peak_plans = max(peak_plans, len(slicer._plans))
        assert peak_plans == TABLE_PLAN_ENTRIES
        assert slicer.plan_nbytes > 0
        assert slicer.table_plan(handle, "/key000") == first  # evicted, planned again: equal
        assert budget.used(DECODED_STRINGS) <= limit
    finally:
        handle.close()


def test_a_plan_that_does_not_fit_is_used_once(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_plans(monkeypatch)
    slicer = Slicer(budget)
    hog = budget.reserve(DECODED_STRINGS, budget.available(DECODED_STRINGS))
    try:
        assert slicer.table_plan(store, "/table").rows == 10_000
        with slicer.read(store, ReadRequest(table_target("/table"), selection=0)) as res:
            assert int(res.array["id"]) == 0
        assert len(slicer._plans) == 0
        assert calls.count("/table") >= 2
        assert budget.used(DECODED_STRINGS) == hog.nbytes
    finally:
        hog.release()


def test_a_shrunk_limit_trims_the_cache(store: LocalH5File) -> None:
    budget = MemoryBudget(512 * MiB)
    handle = open_file(store.path, budget)
    try:
        slicer = Slicer(budget)
        for group in ("/fixed", "/table", "/multi", "/series"):
            slicer.table_plan(handle, group)
        assert len(slicer._plans) == 4
        budget.set_total(1 * MiB)  # decoded_strings: 52 KB, below what is held
        slicer.peek_info(handle, table_target("/fixed"))
        # as _InfoCache: the cache trims what it holds itself to the account's limit
        assert slicer.plan_nbytes <= budget.limit(DECODED_STRINGS)
    finally:
        handle.close()


def test_closed_files_and_missing_keys(tmp_path: Path, budget: MemoryBudget) -> None:
    """A closed handle's plans are dropped and every entry point raises ``TinyH5Error`` (the
    cache-only ones answer ``None``); a key that no longer exists is ``ObjectNotFoundError``
    naming the group (never cached: the key is planned once it exists again)."""
    path = tmp_path / "k.h5"
    with h5py.File(path, "w") as f:
        write_fixed_frame(f.create_group("k"), [(["a"], np.arange(4.0).reshape(4, 1))])
    target = table_target("/k")
    slicer = Slicer(budget)
    handle = open_file(path, budget)
    with slicer.read(handle, ReadRequest(target)) as result:
        assert result.array["a"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert len(slicer._plans) == 1
    handle.close()
    assert len(slicer._plans) == 0
    assert slicer.plan_nbytes == 0
    calls: list[Callable[[], object]] = [
        lambda: slicer.info(handle, target),
        lambda: slicer.read(handle, ReadRequest(target)),
        lambda: slicer.fill_runs(handle, target, axis=0, index=(0,)),
        lambda: slicer.table_plan(handle, "/k"),
    ]
    for call in calls:
        with pytest.raises(TinyH5Error, match="closed"):
            call()
    assert slicer.vlen_estimate(handle, target) is None
    assert slicer.peek_info(handle, target) is None
    with h5py.File(path, "w") as f:
        f.create_group("other")
    handle = open_file(path, budget)
    try:
        with pytest.raises(ObjectNotFoundError) as info:
            slicer.info(handle, target)
        assert info.value.path == "/k"
        assert len(slicer._plans) == 0
    finally:
        handle.close()
    with h5py.File(path, "a") as f:
        write_fixed_frame(f.create_group("k"), [(["b"], np.ones((2, 1)))])
    handle = open_file(path, budget)
    try:
        assert [c.name for c in slicer.table_plan(handle, "/k").columns] == ["b"]
    finally:
        handle.close()
    assert (len(slicer._plans), slicer.plan_nbytes) == (0, 0)  # closed: dropped again

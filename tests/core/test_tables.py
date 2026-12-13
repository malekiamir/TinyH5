"""``core.tables`` (Milestone 5b contract 4.1.3, 3.6.2-3.6.3, 8.1.2).

* ``inspect_table`` + ``read_table`` against an independent h5py oracle
  (:mod:`tests.core.table_oracle`) for every pandas key of ``pandas_store.h5``: whole tables,
  the index part, and a seeded property over random row ranges (steps, single rows, negative
  rows) and random column subsets in random order;
* refused (pickled) columns are never read (spied ``Slicer.read`` paths); the output is
  reserved in ``read_scratch`` before the first source read; a source's
  ``BudgetExceededError`` propagates as it is and leaves nothing reserved; labels over the cap
  are refused;
* the synthetic ``NodeInfo`` fields of both parts; ``table_vlen_estimate``;
  ``table_fill_runs``; the selection forms a target accepts and refuses;
* the plan time of every pandas key (median of 7, strict local limit 20 ms).
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Iterable, Iterator
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore, property_trials
from tests.core.table_oracle import OracleTable, oracle_table
from tests.timing import limit
from tinyh5.core import adapters
from tinyh5.core import tables as tables_module
from tinyh5.core.adapters import TablePlan, table_target
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype
from tinyh5.core.errors import (
    BudgetExceededError,
    FieldNotFoundError,
    SelectionError,
    TableRefusedError,
)
from tinyh5.core.filehandle import FileHandle, LocalH5File, open_file
from tinyh5.core.nodeinfo import Layout, NodeInfo, NodeKind, SourceRef
from tinyh5.core.slicer import ReadRequest, ReadResult, Slicer
from tinyh5.core.tables import (
    REFUSED_TYPE,
    inspect_table,
    table_fill_runs,
    table_vlen_estimate,
)
from tinyh5.core.util import NDARRAY_OVERHEAD, MiB

GROUPS = (
    "/fixed",
    "/multi",
    "/series",
    "/table",
    "/variants/blocks_table",
    "/variants/cat_table",
    "/variants/cat_table/meta/cat/meta",
    "/variants/empty_fixed",
    "/variants/multicol_fixed",
    "/variants/multirow_fixed",
    "/variants/series_table",
    "/variants/strindex_fixed",
    "/variants/tz_fixed",
)
TABLE_FORMATS = ("pandas_frame_table", "pandas_series_table")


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


@pytest.fixture(scope="module")
def oracles(fixtures: FixtureStore) -> dict[str, OracleTable]:
    path = fixtures.path("pandas_store", "pandas_store.h5")
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        return {group: oracle_table(f, group) for group in GROUPS}


def _read(slicer: Slicer, handle: FileHandle, path: str, **kw: Any) -> np.ndarray[Any, Any]:
    with slicer.read(handle, ReadRequest(path, **kw)) as result:
        return result.array.copy()


def _check(out: np.ndarray[Any, Any], oracle: OracleTable, rows: Any, names: Iterable[str]) -> None:
    names = list(names)
    assert out.dtype.names == tuple(names)
    for name in names:
        expected = oracle.columns[name]
        if expected is None:  # a pickled column: a zero-byte field, never read
            assert out.dtype.fields is not None
            assert out.dtype.fields[name][0].itemsize == 0
            continue
        np.testing.assert_array_equal(out[name], expected[rows])


# --------------------------------------------------------------------------- the oracle
@pytest.mark.parametrize("group", GROUPS)
def test_whole_tables_equal_the_oracle(
    store: LocalH5File, budget: MemoryBudget, oracles: dict[str, OracleTable], group: str
) -> None:
    slicer = Slicer(budget)
    plan = slicer.table_plan(store, group)
    oracle = oracles[group]
    assert plan.rows == oracle.rows
    assert [c.name for c in plan.columns] == oracle.order
    out = _read(slicer, store, table_target(group))
    assert out.shape == (oracle.rows,)
    _check(out, oracle, slice(None), oracle.order)
    if oracle.index is None:
        assert plan.index is None or plan.index.refused is not None
    elif plan.kind in TABLE_FORMATS:
        index = _read(slicer, store, table_target(group, "index"))
        np.testing.assert_array_equal(index, oracle.index)
    else:
        assert plan.index is not None
        index = _read(slicer, store, plan.index.source)
        np.testing.assert_array_equal(index[: plan.rows], oracle.index[: plan.rows])
    assert budget.used(READ_SCRATCH) == 0


def test_random_rows_and_columns_equal_the_oracle(
    store: LocalH5File, budget: MemoryBudget, oracles: dict[str, OracleTable]
) -> None:
    rng = random.Random(51_0_2)
    slicer = Slicer(budget)
    for _ in range(property_trials()):
        group = rng.choice(GROUPS)
        oracle = oracles[group]
        plan = slicer.table_plan(store, group)
        names = [c.name for c in plan.columns]
        chosen = rng.sample(names, rng.randint(1, len(names)))
        n = plan.rows
        form = rng.randrange(4)
        selection: Any
        rows: Any
        if form == 0 or n == 0:
            start, stop = sorted(rng.randint(-2, n + 2) for _ in range(2))
            selection = slice(start, stop, rng.choice((None, 1, 2, 7)))
            rows = selection
        elif form == 1:
            row = rng.randrange(-n, n)
            selection, rows = row, row
        elif form == 2:
            row = rng.randrange(n)
            selection, rows = (row,), row
        else:
            start = rng.randrange(n)
            selection = (slice(start, None, rng.randint(1, 50)),)
            rows = selection[0]
        out = _read(slicer, store, table_target(group), selection=selection, fields=chosen)
        _check(out, oracle, rows, chosen)
        if plan.kind in TABLE_FORMATS and oracle.index is not None:
            index = _read(slicer, store, table_target(group, "index"), selection=selection)
            np.testing.assert_array_equal(index, oracle.index[rows])
    assert budget.used(READ_SCRATCH) == 0


# --------------------------------------------------------------------------- reading rules
def _spy_reads(slicer: Slicer, monkeypatch: pytest.MonkeyPatch) -> list[ReadRequest]:
    seen: list[ReadRequest] = []
    real = slicer.read

    def read(handle: FileHandle, request: ReadRequest) -> ReadResult:
        seen.append(request)
        return real(handle, request)

    monkeypatch.setattr(slicer, "read", read)
    return seen


def test_refused_columns_are_never_read(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    slicer = Slicer(budget)
    plan = slicer.table_plan(store, "/fixed")
    seen = _spy_reads(slicer, monkeypatch)
    out = _read(slicer, store, table_target("/fixed"))
    paths = [r.path for r in seen]
    assert "/fixed/block4_values" not in paths
    assert "/fixed/block5_values" not in paths
    refused = [c.name for c in plan.columns if c.refused is not None]
    assert refused == ["label", "obj"]
    assert all(out.dtype.fields is not None and out.dtype.fields[n][0].itemsize == 0
               for n in refused)  # fmt: skip
    # one read per source, each block read as rows x the needed columns
    slicer.table_plan(store, "/variants/tz_fixed")
    slicer.table_plan(store, "/variants/blocks_table")
    seen.clear()
    _read(slicer, store, table_target("/variants/tz_fixed"), fields=["b2", "a"])
    seen[:] = [r for r in seen if "\x00" not in r.path]
    assert [(r.path.rsplit("/", 1)[1], r.selection) for r in seen] == [
        ("block1_values", (slice(0, 1000, 1), slice(1, 2))),
        ("block0_values", (slice(0, 1000, 1), slice(0, 1))),
    ]
    seen.clear()
    _read(slicer, store, table_target("/variants/blocks_table"), fields=["b2", "b", "s"])
    seen[:] = [r for r in seen if "\x00" not in r.path]
    assert [(r.path, r.fields) for r in seen] == [
        ("/variants/blocks_table/table", ("values_block_1", "values_block_5"))
    ]


def test_members_that_cannot_be_read_are_left_out(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An element type NumPy cannot hold is left out of the output (as from any compound)
    and its source member is never read, rather than failing the whole read."""
    slicer = Slicer(budget)
    slicer.table_plan(store, "/variants/blocks_table")
    unreadable = DtypeInfo(
        hdf5_class="unknown", size=8, short="odd", long="odd", numpy=None, read_dtype=None
    )

    def describe(dtype: np.dtype[Any]) -> DtypeInfo:
        return unreadable if dtype == np.dtype("<f8") else describe_dtype(dtype)

    monkeypatch.setattr(tables_module, "describe_dtype", describe)
    seen = _spy_reads(slicer, monkeypatch)
    out = _read(slicer, store, table_target("/variants/blocks_table"), fields=["b", "a", "b2"])
    assert out.dtype.names == ("a",)
    assert [(r.path, r.fields) for r in seen if "\x00" not in r.path] == [
        ("/variants/blocks_table/table", ("values_block_0",))
    ]
    assert budget.used(READ_SCRATCH) == 0


def test_output_is_reserved_before_the_first_source_read(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    slicer = Slicer(budget)
    info = slicer.info(store, table_target("/table"))
    out_bytes = info.itemsize * 10_000
    held: list[int] = []
    real = slicer.read

    def read(handle: FileHandle, request: ReadRequest) -> ReadResult:
        if "\x00" not in request.path:
            held.append(budget.used(READ_SCRATCH))
        return real(handle, request)

    monkeypatch.setattr(slicer, "read", read)
    budget.reset_peaks()
    with slicer.read(store, ReadRequest(table_target("/table"))) as result:
        assert result.array.nbytes == out_bytes
        assert result.lease.nbytes == out_bytes
    assert held
    assert held[0] >= out_bytes
    assert budget.peak(READ_SCRATCH) >= out_bytes
    assert budget.used(READ_SCRATCH) == 0


def test_a_source_budget_error_propagates(store: LocalH5File) -> None:
    budget = MemoryBudget(64 * MiB)
    handle = open_file(store.path, budget)
    try:
        slicer = Slicer(budget)
        info = slicer.info(handle, table_target("/fixed"))
        out = info.itemsize * info.size + NDARRAY_OVERHEAD
        hog = budget.reserve(
            READ_SCRATCH, budget.available(READ_SCRATCH, borrow=True) - out - 512, borrow=True
        )
        try:
            with pytest.raises(BudgetExceededError):
                slicer.read(handle, ReadRequest(table_target("/fixed")))
            assert budget.used(READ_SCRATCH) == hog.nbytes
        finally:
            hog.release()
        assert budget.used(READ_SCRATCH) == 0
    finally:
        handle.close()


def test_label_objects_are_reserved_before_labels_are_read(
    store: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python objects the labels become (130 bytes for a one-byte name) are reserved in
    ``read_scratch`` before any label is read; when they do not fit, ``BudgetExceededError``
    (never a cached refusal: the next plan succeeds once there is room)."""
    with h5py.File(store.path, "r") as f:
        group = f["/fixed"]
        names = ["axis0", *(f"block{k}_items" for k in range(6))]
        objects = sum(group[n].shape[0] * (128 + 2 * group[n].dtype.itemsize) for n in names)
    budget = MemoryBudget(64 * MiB)
    handle = open_file(store.path, budget)
    try:
        slicer = Slicer(budget)
        free = budget.available(READ_SCRATCH, borrow=True)
        hog = budget.reserve(READ_SCRATCH, free - objects // 2, borrow=True)
        seen = _spy_reads(slicer, monkeypatch)
        try:
            with pytest.raises(BudgetExceededError):
                slicer.table_plan(handle, "/fixed")
            assert seen == []  # no label was read
        finally:
            hog.release()
        assert slicer.table_plan(handle, "/fixed").rows == 10_000
        assert [r.path for r in seen] == [f"/fixed/{n}" for n in names]
        assert budget.used(READ_SCRATCH) == 0
    finally:
        handle.close()


def test_labels_over_the_cap_are_refused(
    store: LocalH5File, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapters, "TABLE_LABELS_MAX_BYTES", 8)
    with pytest.raises(TableRefusedError) as info:
        inspect_table(store, Slicer(budget), "/fixed", "pandas_frame")
    assert info.value.reason == "its column labels take more than 4 MB."
    assert info.value.path == "/fixed"


@pytest.mark.parametrize(
    "selection",
    [(1, 2), (None,), slice(0, 5, 0), slice(5, 0, -1), Ellipsis, True, 10_000, -10_001, "1", 1.5],
)
def test_selections_a_target_refuses(
    store: LocalH5File, budget: MemoryBudget, selection: Any
) -> None:
    slicer = Slicer(budget)
    with pytest.raises(ValueError, match=r"\w"):  # SelectionError is a ValueError
        slicer.read(store, ReadRequest(table_target("/table"), selection=selection))
    assert budget.used(READ_SCRATCH) == 0


def test_fields_and_parts_a_target_refuses(store: LocalH5File, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    with pytest.raises(FieldNotFoundError):
        slicer.read(store, ReadRequest(table_target("/table"), fields=("nope",)))
    with pytest.raises(SelectionError):
        slicer.read(store, ReadRequest(table_target("/table", "index"), fields=("id",)))
    with pytest.raises(SelectionError, match="no separate index"):
        slicer.read(store, ReadRequest(table_target("/fixed", "index")))
    with pytest.raises(SelectionError, match="no separate index"):
        slicer.info(store, table_target("/variants/multirow_fixed", "index"))
    one = _read(slicer, store, table_target("/table"), selection=-1, fields=("id",))
    assert one.shape == ()
    assert int(one["id"]) == 9_999


# --------------------------------------------------------------------------- node infos
def test_synthetic_node_info_of_a_table_format_key(
    store: LocalH5File, budget: MemoryBudget
) -> None:
    slicer = Slicer(budget)
    info = slicer.info(store, table_target("/table"))
    source = slicer.info(store, "/table/table")
    assert info.path == table_target("/table")
    assert (info.name, info.kind, info.shape, info.maxshape) == (
        "table", NodeKind.DATASET, (10_000,), (10_000,),
    )  # fmt: skip
    assert info.is_dataset
    assert info.dtype_info is not None
    assert [f.name for f in info.dtype_info.fields] == ["id", "value", "flag", "when", "label"]
    assert info.dtype_info.read_dtype is not None
    assert info.dtype_info.read_dtype.names == ("id", "value", "flag", "when", "label")
    assert (info.layout, info.chunks) == (Layout.CHUNKED, source.chunks)
    assert info.storage_bytes == source.storage_bytes
    assert info.filters == ()
    assert info.fill is None
    assert info.num_attrs == 0
    assert info.dim_scales[0][0].path == table_target("/table", "index")
    assert info.dim_scales[0][0].name == "index"
    assert info.sources == tuple(
        SourceRef("/table/table", (name,)) for name in ("id", "value", "flag", "when", "label")
    )
    assert info.index_source == SourceRef("/table/table", ("index",))
    assert info.table_kind == "pandas_frame_table"
    assert info.table_notes == ()
    index = slicer.info(store, table_target("/table", "index"))
    assert (index.path, index.name, index.shape) == (
        table_target("/table", "index"), "index", (10_000,),
    )  # fmt: skip
    assert index.dtype_info is not None
    assert index.dtype_info.numpy == np.dtype("<i8")
    assert index.sources == (SourceRef("/table/table", ("index",)),)
    blocks = slicer.info(store, table_target("/variants/blocks_table"))
    assert blocks.sources[2] == SourceRef("/variants/blocks_table/table", ("values_block_1",), 0,
                                          (0,), 1)  # fmt: skip
    assert blocks.dtype_info is not None
    assert blocks.dtype_info.fields[2].type.numpy == np.dtype("<f8")


def test_synthetic_node_info_of_a_fixed_key(store: LocalH5File, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    info = slicer.info(store, table_target("/fixed"))
    sources = [f"/fixed/block{k}_values" for k in range(6)]
    assert info.layout is Layout.CONTIGUOUS  # the pickled blocks are chunked VLARRAYs: ignored
    assert info.chunks is None
    assert info.storage_bytes == sum(slicer.info(store, p).storage_bytes for p in sources)
    assert info.dim_scales[0][0].path == "/fixed/axis1"
    assert info.index_source == SourceRef("/fixed/axis1")
    assert info.dtype_info is not None
    assert info.dtype_info.fields[4].type is REFUSED_TYPE
    assert info.sources[1] == SourceRef("/fixed/block1_values", (), 0, (0, 0))
    tz = slicer.info(store, table_target("/variants/tz_fixed"))
    assert tz.sources[2] == SourceRef("/variants/tz_fixed/block1_values", (), 0, (0, 1))
    assert tz.table_notes == (
        "Times are shown in UTC: pandas stored the time zone as a Python object.",
    )
    multirow = slicer.info(store, table_target("/variants/multirow_fixed"))
    assert multirow.dim_scales == ()
    assert multirow.index_source is None
    assert multirow.table_notes == (
        "Rows are numbered: the index has several levels (pandas MultiIndex).",
    )


class _Estimates:
    """A ``SlicerLike`` whose estimates are given per (path, fields)."""

    def __init__(self, values: dict[tuple[str, tuple[str, ...] | None], float | None]) -> None:
        self.values = values
        self.asked: list[tuple[str, tuple[str, ...] | None]] = []
        self.budget = MemoryBudget(64 * MiB)

    def info(self, handle: FileHandle, path: str) -> NodeInfo:
        del handle, path
        raise AssertionError("not called")

    def read(self, handle: FileHandle, request: ReadRequest) -> ReadResult:
        del handle, request
        raise AssertionError("not called")

    def vlen_estimate(
        self, handle: FileHandle, path: str, fields: Iterable[str] | None = None
    ) -> float | None:
        del handle
        key = (path, None if fields is None else tuple(fields))
        self.asked.append(key)
        return self.values.get(key)


def test_table_vlen_estimate(store: LocalH5File, budget: MemoryBudget) -> None:
    plan: TablePlan = Slicer(budget).table_plan(store, "/variants/blocks_table")
    table = "/variants/blocks_table/table"
    fake = _Estimates({(table, ("values_block_1", "values_block_5")): 40.0})
    assert table_vlen_estimate(fake, store, plan, ["b2", "b", "s", "unknown"]) == 40.0
    assert fake.asked == [(table, ("values_block_1", "values_block_5"))]
    assert table_vlen_estimate(fake, store, plan, ["a"]) is None
    fixed = Slicer(budget).table_plan(store, "/fixed")
    fake = _Estimates({("/fixed/block1_values", None): 12.0, ("/fixed/block3_values", None): 30.0})
    assert table_vlen_estimate(fake, store, fixed, None) == 30.0
    assert ("/fixed/block4_values", None) not in fake.asked  # refused: never asked
    slicer = Slicer(budget)
    target = table_target("/table")
    assert slicer.vlen_estimate(store, target) is None  # no plan cached yet: no HDF5 call
    slicer.info(store, target)
    assert slicer.vlen_estimate(store, target, ["label"]) is None  # fixed-size: never measured


def test_table_fill_runs(store: LocalH5File, budget: MemoryBudget) -> None:
    slicer = Slicer(budget)
    plan = slicer.table_plan(store, "/table")
    runs = table_fill_runs(plan, "table")
    assert (runs.n, runs.layout, runs.listed, runs.fill) == (10_000, "contiguous", False, None)
    assert runs.written.tolist() == [[0, 10_000]]
    via = slicer.fill_runs(store, table_target("/table"), axis=0, index=(0,))
    assert via is not None
    assert via.row_bytes == slicer.info(store, table_target("/table")).itemsize
    assert via.written_rows(0, 10_000) == 10_000
    index = slicer.fill_runs(store, table_target("/table", "index"), axis=0, index=(0,))
    assert index is not None
    assert index.row_bytes == 8
    empty = slicer.fill_runs(store, table_target("/variants/empty_fixed"), axis=0, index=(0,))
    assert empty is not None
    assert (empty.n, empty.written.shape) == (0, (0, 2))
    with pytest.raises(SelectionError):
        slicer.fill_runs(store, table_target("/table"), axis=1, index=(0,))


# --------------------------------------------------------------------------- plan time
def test_plan_time_of_every_key(fixtures: FixtureStore) -> None:
    path = fixtures.path("pandas_store", "pandas_store.h5")
    medians: dict[str, float] = {}
    for group in GROUPS:
        samples: list[float] = []
        for _ in range(7):
            budget = MemoryBudget(256 * MiB)
            handle = open_file(path, budget)
            try:
                slicer = Slicer(budget)
                kind = slicer.info(handle, group).pandas_type
                start = time.perf_counter()
                inspect_table(handle, slicer, group, adapters.table_kind(kind) or "pandas_frame")
                samples.append((time.perf_counter() - start) * 1e3)
            finally:
                handle.close()
        medians[group] = statistics.median(samples)
    worst = max(medians.values())
    assert worst <= limit(20.0, 100.0), medians

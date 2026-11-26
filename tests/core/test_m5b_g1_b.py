"""Gate 1 (b) cross test (Milestone 5b contract 9, gate duties after wave 1).

Every pandas target (``"<group>\\x00table"`` and, for the table formats, ``"<group>\\x00index"``)
read through the **real Slicer** equals an h5py oracle, in this process and in **spawned
processes that plan by themselves** (a bare spawned child with its own ``MemoryBudget`` and
``Slicer``, and the real ``worker_main`` child answering ``READ_CELL``).

The oracle is this file's own (not ``tests/core/table_oracle.py``): it assembles each key from its
source datasets with h5py, parsing the layout itself (``axis0`` / ``blockK_items`` by value,
MultiIndex levels by their codes, ``transposed``, 1-D blocks, ``values_block_K`` elements named by
their ``_kind`` lists, ``non_index_axes`` order), and it is itself checked against the value
formulas the fixture generator recorded in the manifest, so a layout mistake shared by the
planner and an oracle cannot hide.

Adversarial parts beyond W1-B's own tests:

* each column also equals an independent read of its ``NodeInfo.sources`` ``SourceRef`` (what
  plots and statistics will read, rule 65), and the row labels equal a read of the
  ``dim_scales`` path / ``index_source``;
* a seeded property mixes every selection form a target accepts (slices with steps and
  out-of-range bounds, ints, negative ints, NumPy ints, 1-tuples, ``None``), random column
  subsets in random order, both parts, raw reads of the same source datasets (warming and
  sharing the block cache) and scribbles on returned arrays, all on one Slicer;
* reads with no room for plans in ``decoded_strings`` (planned again on every call);
* a modified copy of ``pandas_store.h5`` opened next to the original on one Slicer: changed
  values, block items swapped (names map by value), MultiIndex codes swapped, a shared block
  stored transposed (``transposed = 0``), a 1-D one-item block, a table-format key whose column
  order (``non_index_axes``) and ``values_block_1`` names are permuted, a series without a name,
  a big-endian block and a big-endian table compound, a gzip block chunked one column per chunk,
  a table-format key with no rows, MultiIndex columns with an empty level (code -1);
* two spawned children with different ``PYTHONHASHSEED`` values plan every key themselves
  (their plans and synthetic NodeInfos equal this process's) and read the same requests;
* the real worker child answers ``READ_CELL`` on table targets with the cells' texts.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import random
import re
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  (the blosc2 filter of /table, for the h5py oracle)
import numpy as np
import pytest

from tests import guard
from tests.conftest import CHILD_HOOK, CHILD_HOOK_ENV, FixtureStore, property_trials
from tinyh5.core import tables as tables_module
from tinyh5.core.adapters import TablePlan, table_target
from tinyh5.core.budget import DECODED_STRINGS, READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import SelectionError
from tinyh5.core.filehandle import FileKey, LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, SourceRef
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import worker_main as wm
from tinyh5.services.describe import format_value
from tinyh5.services.io_context import ATTR_TEXT_MAX
from tinyh5.services.worker_protocol import WOp, WReply, WRequest

GROUPS: tuple[str, ...] = (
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
#: Keys added to the modified copy (``modified`` fixture), besides the changed originals.
COPY_GROUPS: tuple[str, ...] = (
    *GROUPS,
    "/variants/tz_T",
    "/variants/tz_1d",
    "/variants/blocks_perm",
    "/variants/noname_series",
    "/variants/tz_be",
    "/variants/tz_gz",
    "/variants/blocks_be",
    "/variants/series_empty",
    "/variants/multicol_gap",
)
TABLE_KINDS = frozenset({"frame_table", "series_table"})
SPAWN_TIMEOUT_S = 120.0

_V_LINE = re.compile(rb"V([^\n]*)\n")
_INT_LINE = re.compile(rb"I(\d+)\n")


# =============================================================================== the oracle
@dataclass
class Oracle:
    """One pandas key as h5py sees it: columns by name (``None``: pickled, never read), the
    frame's column order, its rows and its row labels (``None``: row numbers)."""

    kind: str
    rows: int
    order: list[str]
    columns: dict[str, np.ndarray[Any, Any] | None]
    index: np.ndarray[Any, Any] | None
    index_dataset: str | None  # the dataset holding the labels (fixed formats)


def _text(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", "surrogateescape")
    return str(value)


def _v_names(raw: Any) -> list[str]:
    """The ``V`` strings of the plain protocol-0 lists pandas writes for names (``*_kind``,
    ``non_index_axes``, ``index_cols``); never unpickled (rule 63, L-9)."""
    if raw is None:
        return []
    data = raw if isinstance(raw, bytes) else bytes(raw)
    return [m.decode("raw_unicode_escape") for m in _V_LINE.findall(data)]


def _is_object(dset: h5py.Dataset) -> bool:
    return _text(dset.attrs.get("PSEUDOATOM", b"")) == "object"


def _placeholder(dset: h5py.Dataset) -> bool:
    raw = dset.attrs.get("shape")
    return raw is not None and 0 in [int(x) for x in _INT_LINE.findall(bytes(raw))]


def _labels(group: h5py.Group, prefix: str) -> list[str]:
    if _text(group.attrs.get(f"{prefix}_variety", b"")) == "multi":
        n = int(group.attrs[f"{prefix}_nlevels"])
        levels = [[_text(v) for v in group[f"{prefix}_level{k}"][()]] for k in range(n)]
        codes = [group[f"{prefix}_label{k}"][()] for k in range(n)]
        return [
            " / ".join("" if int(c[i]) == -1 else levels[k][int(c[i])] for k, c in enumerate(codes))
            for i in range(len(codes[0]))
        ]
    return [_text(v) for v in group[prefix][()]]


def _oracle_fixed_frame(group: h5py.Group) -> Oracle:
    order = _labels(group, "axis0")
    columns: dict[str, np.ndarray[Any, Any] | None] = {}
    rows: int | None = None
    for k in range(int(group.attrs["nblocks"])):
        items = _labels(group, f"block{k}_items")
        dset = group[f"block{k}_values"]
        if _is_object(dset):
            columns.update(dict.fromkeys(items))
            continue
        if _placeholder(dset):
            data = np.zeros((0, len(items)), dtype=dset.dtype)
        else:
            data = dset[()]
            if data.ndim == 1:
                data = data[:, None]
            elif int(dset.attrs.get("transposed", 1)) == 0:
                data = data.T
        rows = data.shape[0]
        for j, name in enumerate(items):
            columns[name] = data[:, j]
    index = None
    if _text(group.attrs.get("axis1_variety", b"")) != "multi":  # MultiIndex: row numbers
        axis1 = group["axis1"]
        if not _is_object(axis1):
            index = np.zeros(0, axis1.dtype) if _placeholder(axis1) else axis1[()]
    if rows is None:
        rows = 0 if index is None else len(index)
    return Oracle("frame", rows, order, columns, index, f"{group.name}/axis1")


def _oracle_fixed_series(group: h5py.Group) -> Oracle:
    name = _text(group.attrs.get("name", b"N."))
    if name == "N.":
        name = group.name.rsplit("/", 1)[1]
    values = group["values"][()]
    index = group["index"][()]
    return Oracle("series", len(values), [name], {name: values}, index, f"{group.name}/index")


def _oracle_table_format(group: h5py.Group, kind: str) -> Oracle:
    table = group["table"]
    data = table[()]
    names = data.dtype.names or ()
    index_names = _v_names(group.attrs.get("index_cols"))
    index_field = index_names[0] if index_names and index_names[0] in names else None
    columns: dict[str, np.ndarray[Any, Any] | None] = {}
    for field in names:
        if field == index_field:
            continue
        values = data[field]
        labels = _v_names(table.attrs.get(f"{field}_kind"))
        if values.ndim == 1:
            columns[labels[0] if len(labels) == 1 else field] = values
        else:
            for i in range(values.shape[1]):
                columns[labels[i]] = values[:, i]
    order = _v_names(group.attrs.get("non_index_axes"))
    if sorted(order) != sorted(columns):
        order = list(columns)
    index = data[index_field] if index_field is not None else None
    return Oracle(kind, len(data), order, columns, index, None)


def build_oracle(f: h5py.File, key: str) -> Oracle:
    group = f[key]
    kind = _text(group.attrs["pandas_type"])
    if kind == "frame":
        return _oracle_fixed_frame(group)
    if kind == "series":
        return _oracle_fixed_series(group)
    assert kind in TABLE_KINDS, (key, kind)
    return _oracle_table_format(group, kind)


def build_oracles(path: Path, keys: tuple[str, ...]) -> dict[str, Oracle]:
    with h5py.File(path, "r") as f, guard.allow_direct_reads():
        return {key: build_oracle(f, key) for key in keys}


# ===================================================================== the manifest formulas
def formulas(info: Mapping[str, Any], key: str, rows: int) -> tuple[dict[str, Any], Any]:
    """The values the fixture generator wrote (manifest ``formulas``, ``variant_formulas``,
    ``constants``) as ``(columns by name, index or None)``; columns without a formula (the
    random ``value``) are compared with each other instead."""
    c = info["constants"]
    r = np.arange(rows, dtype=np.int64)
    minute = int(c["minute_us"])
    value = np.random.default_rng(int(info["seed"])).standard_normal(rows)
    tz = {
        "a": r,
        "b": r * 0.5,
        "b2": r * -0.25,
        "c": (r / 8).astype(np.float32),
        "t_utc": int(c["time_t0_us"]) + r * minute,
        "t_naive": int(c["time_t0_us"]) + r * minute,
        "d": r * 1_000_000,
    }
    labels = [f"k{i:04d}".encode() for i in range(rows)]
    if rows > 1:
        labels[1] = str(c["strindex_unicode"]).encode("utf-8")
    table: dict[str, tuple[dict[str, Any], Any]] = {
        "/fixed": (
            {"id": r, "value": value, "flag": (r % 3 == 0).astype(np.uint8),
             "when": int(c["t0_ns"]) + r * 10**9, "label": None, "obj": None},
            r,
        ),
        "/multi": ({f"{u} / {lo}": r * 10.0 + j for j, (u, lo) in
                    enumerate((("a", "x"), ("a", "y"), ("b", "x"), ("b", "y")))}, r),
        "/series": ({"half": r * 0.5}, r),
        "/table": (
            {"id": r, "value": value, "flag": (r % 3 == 0).astype(np.uint8),
             "when": int(c["t0_ns"]) + r * 10**9,
             "label": np.array([f"row {i}".encode() for i in range(rows)], dtype="S8")},
            r,
        ),
        "/variants/tz_fixed": (tz, int(c["index_t0_us"]) + r * minute),
        "/variants/blocks_table": (
            {**{k: v for k, v in tz.items() if k != "t_utc"},
             "s": np.array([f"s{i}".encode() for i in range(rows)], dtype="S4")},
            int(c["naive_t0_us"]) + r * minute,
        ),
        "/variants/cat_table": ({"a": r, "cat": (r % 3).astype(np.int8)}, r),
        "/variants/cat_table/meta/cat/meta": (
            {"values": np.array([s.encode() for s in c["categories"]], dtype="S4")[:rows]}, r,
        ),
        "/variants/empty_fixed": ({"i": np.zeros(0), "f": np.zeros(0)}, np.zeros(0)),
        "/variants/multicol_fixed": (
            {"a / x": r * 1.0, "a / y": r * 10, "b / x": r * 2.0, "b / y": r * 20}, r,
        ),
        "/variants/multirow_fixed": ({"v": r * 2.0, "w": r * 3}, None),
        "/variants/series_table": ({"x": r * 0.25}, r),
        "/variants/strindex_fixed": ({"v": r * 1.5}, np.array(labels, dtype="S7")),
    }  # fmt: skip
    return table[key]


# ================================================================================= fixtures
@pytest.fixture(scope="module")
def store_path(fixtures: FixtureStore) -> Path:
    return fixtures.path("pandas_store", "pandas_store.h5")


@pytest.fixture(scope="module")
def manifest(fixtures: FixtureStore) -> dict[str, Any]:
    return fixtures.info("pandas_store")


@pytest.fixture(scope="module")
def oracles(store_path: Path) -> dict[str, Oracle]:
    return build_oracles(store_path, GROUPS)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def store(store_path: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(store_path, budget)
    try:
        yield handle
    finally:
        handle.close()


def _with_attrs(group: h5py.Group, name: str, data: np.ndarray[Any, Any], **extra: Any) -> None:
    """Replace the dataset ``name`` of ``group`` by ``data`` keeping its attributes."""
    attrs = dict(group[name].attrs.items())
    del group[name]
    dset = group.create_dataset(name, data=data)
    for key, value in {**attrs, **extra}.items():
        dset.attrs[key] = value


@pytest.fixture(scope="module")
def modified(store_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of pandas_store.h5 (5.5 MB) whose keys disagree with the original: changed
    values, swapped names and codes, new storage forms (module docstring)."""
    path = tmp_path_factory.mktemp("g1b") / "pandas_store_modified.h5"
    shutil.copyfile(store_path, path)
    with h5py.File(path, "r+") as f, guard.allow_direct_reads():
        # new keys first, copied from the untouched originals
        f.copy("/variants/tz_fixed", "/variants/tz_T")
        tz_t = f["/variants/tz_T"]
        _with_attrs(tz_t, "block1_values", np.ascontiguousarray(tz_t["block1_values"][()].T),
                    transposed=np.uint8(0))  # fmt: skip
        f.copy("/variants/tz_fixed", "/variants/tz_1d")
        tz_1d = f["/variants/tz_1d"]
        _with_attrs(tz_1d, "block0_values", np.ascontiguousarray(tz_1d["block0_values"][:, 0]))
        f.copy("/variants/blocks_table", "/variants/blocks_perm")
        perm = f["/variants/blocks_perm"]
        order = ["s", "d", "t_naive", "c", "b2", "b", "a"]
        body = "".join(f"V{name}\np{k + 2}\na" for k, name in enumerate(order))
        perm.attrs["non_index_axes"] = np.bytes_(f"(lp0\n(I1\n(lp1\n{body}tp99\na.".encode())
        perm["table"].attrs["values_block_1_kind"] = np.bytes_(b"(lp0\nVb2\np1\naVb\np2\na.")
        f.copy("/series", "/variants/noname_series")
        f["/variants/noname_series"].attrs["name"] = np.bytes_(b"N.")
        # a shared block stored big-endian, and one gzip-chunked with one column per chunk
        f.copy("/variants/tz_fixed", "/variants/tz_be")
        tz_be = f["/variants/tz_be"]
        _with_attrs(tz_be, "block1_values", tz_be["block1_values"][()].astype(">f8"))
        f.copy("/variants/tz_fixed", "/variants/tz_gz")
        tz_gz = f["/variants/tz_gz"]
        attrs = dict(tz_gz["block1_values"].attrs.items())
        values = tz_gz["block1_values"][()]
        del tz_gz["block1_values"]
        gz = tz_gz.create_dataset("block1_values", data=values, chunks=(64, 1),
                                  compression="gzip", shuffle=True)  # fmt: skip
        for name, value in attrs.items():
            gz.attrs[name] = value
        # a table-format key whose compound is big-endian (values blocks and index)
        f.copy("/variants/blocks_table", "/variants/blocks_be")
        be = f["/variants/blocks_be"]
        native = be["table"][()]
        swapped = np.dtype([(name, native.dtype.fields[name][0].newbyteorder(">"))
                            for name in native.dtype.names])  # fmt: skip
        _with_attrs(be, "table", native.astype(swapped))
        # a table-format key with no rows
        f.copy("/variants/series_table", "/variants/series_empty")
        empty = f["/variants/series_empty"]
        _with_attrs(empty, "table", empty["table"][()][:0], NROWS=np.int64(0))
        # MultiIndex columns with an empty level (code -1) in axis0 and in a block
        f.copy("/variants/multicol_fixed", "/variants/multicol_gap")
        gap = f["/variants/multicol_gap"]
        gap["axis0_label1"][0] = -1
        gap["block0_items_label1"][0] = -1
        # the originals changed in place
        table = f["/variants/series_table/table"]
        rows = table[()]
        rows["x"] = np.arange(len(rows)) * 7.0
        table[...] = rows
        items = f["/variants/tz_fixed/block1_items"]  # NULLTERM S2: written without conversion
        items.id.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([b"b2", b"b"], dtype="S2"),
                       mtype=items.id.get_type())  # fmt: skip
        f["/variants/multicol_fixed/block0_items_label0"][...] = np.array([1, 0], np.int8)
    return path


@pytest.fixture(scope="module")
def modified_oracles(modified: Path) -> dict[str, Oracle]:
    return build_oracles(modified, COPY_GROUPS)


# ================================================================================== helpers
def _read(slicer: Slicer, handle: LocalH5File, path: str, **kw: Any) -> np.ndarray[Any, Any]:
    budget = slicer.budget
    with slicer.read(handle, ReadRequest(path, **kw)) as result:
        out = result.array.copy()
        assert budget.used(READ_SCRATCH) > 0 or out.nbytes == 0
    assert budget.used(READ_SCRATCH) == 0, "a table read left read_scratch reserved"
    return out


def _check_table(out: np.ndarray[Any, Any], oracle: Oracle, rows: Any,
                 names: list[str]) -> None:  # fmt: skip
    assert out.dtype.names == tuple(names)
    for name in names:
        expected = oracle.columns[name]
        field = out.dtype.fields
        assert field is not None
        if expected is None:  # pickled: a zero-byte field, never read
            assert field[name][0].itemsize == 0, name
            continue
        native = expected.dtype.newbyteorder("=")  # ReadRequest.native (the default)
        assert field[name][0] == native, (name, field[name][0], expected.dtype)
        np.testing.assert_array_equal(out[name], expected[rows], err_msg=name)


def _source_values(slicer: Slicer, handle: LocalH5File, src: SourceRef) -> np.ndarray[Any, Any]:
    """The column ``src`` names, read straight from its source dataset (no table target) the
    way a 2-D or member column ref is read: the row axis whole, every other dimension fixed at
    ``src.index``, then the member path and the array element."""
    info = slicer.info(handle, src.path)
    assert info.shape is not None
    if src.member:
        out = _read(slicer, handle, src.path, fields=(src.member[0],))
        values = out
        for name in src.member:
            values = values[name]
        if src.sub is not None:
            values = values[..., src.sub]
        return np.asarray(values)
    if len(info.shape) == 1:
        assert src.sub is None
        return _read(slicer, handle, src.path)
    selection: list[Any] = [int(i) for i in src.index]
    assert len(selection) == len(info.shape), (src, info.shape)
    selection[src.axis] = slice(None)
    return _read(slicer, handle, src.path, selection=tuple(selection))


def _plan_and_info(slicer: Slicer, handle: LocalH5File, key: str) -> tuple[TablePlan, NodeInfo]:
    return slicer.table_plan(handle, key), slicer.info(handle, table_target(key))


# ========================================================================= oracle sanity
def test_the_manifest_names_the_thirteen_keys(manifest: dict[str, Any]) -> None:
    assert sorted(manifest["pandas_groups"]) == sorted(GROUPS)


@pytest.mark.parametrize("key", GROUPS)
def test_the_oracle_matches_the_generator_formulas(
    key: str, oracles: dict[str, Oracle], manifest: dict[str, Any]
) -> None:
    """The oracle's reading of the layout reproduces the values the generator wrote, so it
    cannot share a layout mistake with the planner."""
    oracle = oracles[key]
    columns, index = formulas(manifest, key, oracle.rows)
    assert sorted(oracle.columns) == sorted(columns)
    for name, expected in columns.items():
        got = oracle.columns[name]
        if expected is None:
            assert got is None, name
            continue
        assert got is not None, name
        np.testing.assert_array_equal(got, expected, err_msg=f"{key} {name}")
    if index is None:
        assert oracle.index is None
    else:
        assert oracle.index is not None
        np.testing.assert_array_equal(oracle.index, index)
    expected_order = manifest["keys"].get(key, {}).get("columns") or manifest["variants"].get(
        key, {}
    ).get("columns")
    if expected_order is not None:
        if expected_order and isinstance(expected_order[0], list):
            expected_order = [" / ".join(p) for p in expected_order]
        assert oracle.order == expected_order


# ================================================================== in process, whole reads
@pytest.mark.parametrize("key", GROUPS)
def test_every_whole_target_equals_the_oracle(
    key: str, store: LocalH5File, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    """Both spellings of "every row" (``None`` and a 1-tuple slice) give the oracle's columns
    in the frame's order, with the stored types; the synthetic NodeInfo agrees."""
    oracle = oracles[key]
    slicer = Slicer(budget)
    try:
        plan, info = _plan_and_info(slicer, store, key)
        assert plan.rows == oracle.rows
        assert [c.name for c in plan.columns] == oracle.order
        assert info.shape == (oracle.rows,)
        assert info.dtype_info is not None
        assert [m.name for m in info.dtype_info.fields] == oracle.order
        assert len(info.sources) == len(oracle.order)
        everything = slice(None)
        for selection in (None, (everything,), everything):
            out = _read(slicer, store, table_target(key), selection=selection)
            assert out.shape == (oracle.rows,)
            _check_table(out, oracle, everything, oracle.order)
    finally:
        slicer.close()


@pytest.mark.parametrize("key", GROUPS)
def test_the_row_labels_equal_the_oracle(
    key: str, store: LocalH5File, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    """Table formats: the ``index`` part equals the oracle and is the dimension scale; fixed
    formats: the dimension scale is the labels dataset itself (read as a plain dataset), the
    ``index`` part is refused; MultiIndex rows have no labels. ``index_source`` reads the same
    values."""
    oracle = oracles[key]
    slicer = Slicer(budget)
    try:
        plan, info = _plan_and_info(slicer, store, key)
        if oracle.index is None:
            assert info.dim_scales == ()
            assert info.index_source is None
            return
        assert len(info.dim_scales) == 1
        (scale,) = info.dim_scales[0]
        assert info.index_source is not None
        if oracle.kind in TABLE_KINDS:
            assert scale.path == table_target(key, "index")
            index_info = slicer.info(store, scale.path)
            assert index_info.shape == (oracle.rows,)
            labels = _read(slicer, store, scale.path)
        else:
            assert scale.path == oracle.index_dataset
            with pytest.raises(SelectionError):
                slicer.info(store, table_target(key, "index"))
            with pytest.raises(SelectionError):
                _read(slicer, store, table_target(key, "index"))
            assert oracle.index_dataset is not None
            labels = _read(slicer, store, oracle.index_dataset) if oracle.rows else oracle.index
        np.testing.assert_array_equal(labels, oracle.index)
        if oracle.rows:
            via_ref = _source_values(slicer, store, info.index_source)
            np.testing.assert_array_equal(via_ref, oracle.index)
        assert plan.index is not None
    finally:
        slicer.close()


@pytest.mark.parametrize("key", GROUPS)
def test_each_column_equals_a_read_of_its_source_ref(
    key: str, store: LocalH5File, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    """``NodeInfo.sources`` (what ``services.tables.column_ref`` turns into plot and
    statistics refs, rule 65) name the same values the target read gives, column by column."""
    oracle = oracles[key]
    slicer = Slicer(budget)
    try:
        _, info = _plan_and_info(slicer, store, key)
        out = _read(slicer, store, table_target(key))
        for name, src in zip(oracle.order, info.sources, strict=True):
            assert slicer.info(store, src.path).is_dataset, src  # a real dataset, never a target
            if oracle.columns[name] is None or oracle.rows == 0:  # pickled, or a placeholder
                continue
            via_ref = _source_values(slicer, store, src)
            np.testing.assert_array_equal(via_ref, out[name], err_msg=f"{key} {name} {src}")
    finally:
        slicer.close()


# ==================================================================== in process, property
def _scribble(array: np.ndarray[Any, Any], byte: int) -> None:
    """Overwrite every byte of a result the caller owns (object arrays: every element)."""
    if array.dtype.hasobject:
        array[...] = None
    elif array.dtype.itemsize and array.size:
        array.reshape(-1).view(np.uint8)[...] = byte


def _random_selection(rng: random.Random, n: int) -> tuple[Any, Any]:
    """``(selection as passed, what it selects as a NumPy index)``."""
    form = rng.randrange(7)
    if form == 0 or (n == 0 and form >= 4):
        return None, slice(None)
    if form in (1, 2, 3):
        start = rng.choice([None, rng.randrange(-n - 3, n + 3)])
        stop = rng.choice([None, rng.randrange(-n - 3, n + 3)])
        step = rng.choice([None, 1, 1, 2, 3, 7, n + 5])
        sel = slice(start, stop, step)
        return ((sel,) if form == 2 else sel), sel
    row = rng.randrange(-n, n)
    if form == 4:
        return row, row
    if form == 5:
        return (row,), row
    return np.int64(row), row


def test_random_reads_on_one_shared_slicer_equal_the_oracle(
    store: LocalH5File, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    """Seeded property (``TINYH5_PROPERTY_TRIALS`` per key): random selections, random
    column subsets in random order, the index part, raw reads of the source datasets in
    between (the block cache shared with the target reads) and scribbles on every returned
    array, all on one Slicer; every read equals the oracle and leaves nothing reserved."""
    rng = random.Random(0xB1)
    slicer = Slicer(budget)
    trials = property_trials()
    checked = 0
    try:
        sources = {key: slicer.info(store, table_target(key)).sources for key in GROUPS}
        for _ in range(trials * len(GROUPS)):
            key = rng.choice(GROUPS)
            oracle = oracles[key]
            selection, rows = _random_selection(rng, oracle.rows)
            if rng.random() < 0.2 and oracle.kind in TABLE_KINDS:
                with slicer.read(store, ReadRequest(table_target(key, "index"),
                                                    selection=selection)) as result:  # fmt: skip
                    assert oracle.index is not None
                    np.testing.assert_array_equal(result.array, oracle.index[rows])
                    _scribble(result.array, 0x00)
                checked += 1
                continue
            names = list(oracle.order)
            fields: tuple[str, ...] | None = None
            if names and rng.random() < 0.6:
                names = rng.sample(names, rng.randint(1, len(names)))
                fields = tuple(names)
            with slicer.read(store, ReadRequest(table_target(key), selection=selection,
                                                fields=fields)) as result:  # fmt: skip
                _check_table(result.array, oracle, rows, names)
                _scribble(result.array, 0xA5)  # the caller owns it: must not reach any cache
            assert budget.used(READ_SCRATCH) == 0
            checked += 1
            if rng.random() < 0.3 and oracle.rows:  # a raw read of a source, then scribble
                src = rng.choice([s for s in sources[key] if s.path])
                raw_sel = rng.choice([None, slice(rng.randrange(oracle.rows), None)])
                with slicer.read(store, ReadRequest(src.path, selection=raw_sel)) as raw:
                    _scribble(raw.array, 0x5A)
                assert budget.used(READ_SCRATCH) == 0
        assert checked == trials * len(GROUPS)
    finally:
        slicer.close()


def test_reads_without_room_for_plans_equal_the_oracle(
    store: LocalH5File, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    """With ``decoded_strings`` full, no plan can be kept (3.6.2 #4: used for the call that
    built it, planned again by the next): every key still reads the oracle, twice."""
    slicer = Slicer(budget)
    hog = budget.reserve(DECODED_STRINGS, budget.available(DECODED_STRINGS))
    try:
        for _ in range(2):
            for key in GROUPS:
                oracle = oracles[key]
                out = _read(slicer, store, table_target(key))
                _check_table(out, oracle, slice(None), oracle.order)
                if oracle.kind in TABLE_KINDS:
                    np.testing.assert_array_equal(
                        _read(slicer, store, table_target(key, "index")), oracle.index
                    )
        assert slicer.plan_nbytes == 0
        assert budget.used(DECODED_STRINGS) == hog.nbytes
    finally:
        hog.release()
        slicer.close()


def test_a_refreshed_handle_reads_the_oracle_again(
    store: LocalH5File, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    slicer = Slicer(budget)
    try:
        first = {key: _read(slicer, store, table_target(key)) for key in GROUPS}
        store.refresh()
        assert slicer.plan_nbytes == 0
        for key in GROUPS:
            again = _read(slicer, store, table_target(key))
            assert again.dtype == first[key].dtype
            _check_table(again, oracles[key], slice(None), oracles[key].order)
    finally:
        slicer.close()


# ============================================================== two files on one Slicer
def test_a_modified_copy_and_the_original_share_one_slicer(  # noqa: PLR0917  (fixtures)
    store: LocalH5File,
    budget: MemoryBudget,
    oracles: dict[str, Oracle],
    modified: Path,
    modified_oracles: dict[str, Oracle],
    manifest: dict[str, Any],
) -> None:
    """The original and a modified copy (same key names, different values, names, codes and
    storage forms) read interleaved on one Slicer: each target equals its own file's oracle,
    so plans and blocks are never shared across files; the copy's changes are the ones
    written (checked by value, not only against the oracle)."""
    copy = open_file(modified, budget)
    slicer = Slicer(budget)
    try:
        for key in COPY_GROUPS:
            pairs = [(copy, modified_oracles[key])]
            if key in oracles:
                pairs.insert(0, (store, oracles[key]))
            for handle, oracle in pairs:
                plan, info = _plan_and_info(slicer, handle, key)
                assert [c.name for c in plan.columns] == oracle.order, key
                out = _read(slicer, handle, table_target(key))
                _check_table(out, oracle, slice(None), oracle.order)
                for name, src in zip(oracle.order, info.sources, strict=True):
                    if oracle.columns[name] is not None and oracle.rows:
                        np.testing.assert_array_equal(
                            _source_values(slicer, handle, src), out[name],
                            err_msg=f"{key} {name} {src}",
                        )  # fmt: skip
                if oracle.kind in TABLE_KINDS:
                    np.testing.assert_array_equal(
                        _read(slicer, handle, table_target(key, "index")), oracle.index
                    )
        r = np.arange(1000)
        t_naive = manifest["constants"]["time_t0_us"] + r * 60_000_000
        want = {
            ("/variants/tz_fixed", "b"): r * -0.25,
            ("/variants/tz_fixed", "b2"): r * 0.5,
            ("/variants/multicol_fixed", "a / x"): r * 2.0,
            ("/variants/multicol_fixed", "b / x"): r * 1.0,
            ("/variants/series_table", "x"): r * 7.0,
            ("/variants/tz_T", "b"): r * 0.5,
            ("/variants/tz_T", "b2"): r * -0.25,
            ("/variants/tz_1d", "a"): r,
            ("/variants/blocks_perm", "b"): r * -0.25,
            ("/variants/blocks_perm", "b2"): r * 0.5,
            ("/variants/tz_be", "b"): r * 0.5,
            ("/variants/tz_be", "b2"): r * -0.25,
            ("/variants/tz_gz", "b"): r * 0.5,
            ("/variants/tz_gz", "b2"): r * -0.25,
            ("/variants/blocks_be", "b2"): r * -0.25,
            ("/variants/blocks_be", "t_naive"): t_naive,
            ("/variants/multicol_gap", "a / "): r * 1.0,
            ("/variants/multicol_gap", "b / x"): r * 2.0,
        }
        for (key, name), expected in want.items():
            out = _read(slicer, copy, table_target(key), fields=(name,))
            np.testing.assert_array_equal(out[name], expected, err_msg=f"{key} {name}")
        perm = slicer.table_plan(copy, "/variants/blocks_perm")
        assert [c.name for c in perm.columns] == ["s", "d", "t_naive", "c", "b2", "b", "a"]
        noname = slicer.table_plan(copy, "/variants/noname_series")
        assert [c.name for c in noname.columns] == ["noname_series"]
        assert slicer.table_plan(copy, "/variants/series_empty").rows == 0
        assert _read(slicer, copy, table_target("/variants/series_empty")).shape == (0,)
        assert _read(slicer, copy, table_target("/variants/series_empty", "index")).shape == (0,)
        r_be = _read(slicer, copy, table_target("/variants/blocks_be", "index"))
        np.testing.assert_array_equal(r_be, manifest["constants"]["naive_t0_us"] + r * 60_000_000)
        # the original is untouched by the copy's plans
        assert [c.name for c in slicer.table_plan(store, "/variants/blocks_table").columns] == (
            oracles["/variants/blocks_table"].order
        )
    finally:
        slicer.close()
        copy.close()


# ================================================================ a spawned planning child
@dataclass(frozen=True)
class _Job:
    file: int  #: 0 the fixture, 1 the modified copy
    path: str
    selection: Any
    fields: tuple[str, ...] | None


def child_reads(conn: Any, files: list[str], keys: list[list[str]], jobs: list[_Job]) -> None:
    """A spawned child: its own budget, Slicer and handles; it plans every key itself (the
    plan calls are counted) and sends back its plans, table NodeInfos and every read."""
    answer: dict[str, Any] = {"pid": os.getpid(), "hashseed": os.environ.get("PYTHONHASHSEED")}
    try:
        guard.install()  # the read-path guard in this process too (8: both processes)
        planned: list[str] = []
        real = tables_module.inspect_table

        def counting(handle: Any, slicer: Any, group: str, kind: Any) -> Any:
            planned.append(group)
            return real(handle, slicer, group, kind)

        tables_module.inspect_table = counting
        budget = MemoryBudget(512 * MiB)
        slicer = Slicer(budget)
        handles = [open_file(Path(p), budget) for p in files]
        try:
            plans: list[dict[str, Any]] = []
            for handle, names in zip(handles, keys, strict=True):
                plans.append(
                    {key: (slicer.table_plan(handle, key), slicer.info(handle, table_target(key)))
                     for key in names}
                )  # fmt: skip
            reads: list[Any] = []
            for job in jobs:
                request = ReadRequest(job.path, selection=job.selection, fields=job.fields)
                try:
                    with slicer.read(handles[job.file], request) as result:
                        reads.append(("ok", result.array.copy()))
                except Exception as exc:  # reported to the parent as data
                    reads.append(("error", type(exc).__name__, str(exc)))
            answer.update(
                plans=plans,
                reads=reads,
                planned=planned,
                scratch=budget.used(READ_SCRATCH),
                guarded=guard.is_installed(),
            )
        finally:
            slicer.close()
            for handle in handles:
                handle.close()
    except BaseException as exc:  # the parent fails the test with it
        answer["crash"] = f"{type(exc).__name__}: {exc}"
    conn.send(answer)
    conn.close()


def _jobs(oracles: dict[int, dict[str, Oracle]], seed: int) -> list[_Job]:
    rng = random.Random(seed)
    jobs: list[_Job] = []
    for file, by_key in oracles.items():
        for key, oracle in by_key.items():
            jobs.append(_Job(file, table_target(key), None, None))
            if oracle.kind in TABLE_KINDS:
                jobs.append(_Job(file, table_target(key, "index"), None, None))
            for _ in range(4):
                selection, _rows = _random_selection(rng, oracle.rows)
                names = rng.sample(oracle.order, rng.randint(1, len(oracle.order)))
                jobs.append(_Job(file, table_target(key), selection, tuple(names)))
    return jobs


def _expected(oracle: Oracle, job: _Job) -> tuple[Any, list[str] | None]:
    """``(rows as a NumPy index, names)``; names ``None`` for the index part."""
    rows: Any = slice(None)
    sel = job.selection
    if isinstance(sel, tuple):
        sel = sel[0]
    if sel is not None:
        rows = int(sel) if not isinstance(sel, slice) else sel
    if job.path.endswith("\x00index"):
        return rows, None
    return rows, list(job.fields) if job.fields is not None else list(oracle.order)


def _spawn_child(files: list[str], keys: list[list[str]], jobs: list[_Job]) -> dict[str, Any]:
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=child_reads, args=(child, files, keys, jobs),
                          name="tinyh5-g1b-child")  # fmt: skip
    process.start()
    child.close()
    try:
        assert parent.poll(SPAWN_TIMEOUT_S), "the spawned child did not answer"
        answer: dict[str, Any] = parent.recv()
    finally:
        process.join(30.0)
        if process.is_alive():
            process.kill()
            process.join(5.0)
        parent.close()
    assert process.exitcode == 0
    return answer


@pytest.mark.parametrize("hashseed", ["0", "4242"])
def test_a_spawned_child_plans_by_itself_and_reads_the_oracle(  # noqa: PLR0917  (fixtures)
    hashseed: str,
    store_path: Path,
    budget: MemoryBudget,
    oracles: dict[str, Oracle],
    modified: Path,
    modified_oracles: dict[str, Oracle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spawned child (another ``PYTHONHASHSEED``, so set and dict-of-hash orders differ)
    plans every key of both files itself: its plans and table NodeInfos equal this
    process's, and every read of the same requests equals the oracle (refused selections
    refused the same way)."""
    monkeypatch.setenv("PYTHONHASHSEED", hashseed)
    by_file = {0: oracles, 1: modified_oracles}
    jobs = _jobs(by_file, seed=int(hashseed) + 1)
    files = [str(store_path), str(modified)]
    keys = [list(GROUPS), list(COPY_GROUPS)]
    answer = _spawn_child(files, keys, jobs)
    assert "crash" not in answer, answer.get("crash")
    assert answer["pid"] != os.getpid()
    assert answer["hashseed"] == hashseed
    assert answer["guarded"] is True
    assert answer["scratch"] == 0
    assert sorted(answer["planned"]) == sorted([*GROUPS, *COPY_GROUPS])  # its own plans

    slicer = Slicer(budget)
    handles = [open_file(Path(p), budget) for p in files]
    try:
        for handle, names, theirs in zip(handles, keys, answer["plans"], strict=True):
            for key in names:
                plan, info = _plan_and_info(slicer, handle, key)
                their_plan, their_info = theirs[key]
                assert their_plan == plan, key
                assert their_info == info, key
    finally:
        slicer.close()
        for handle in handles:
            handle.close()

    assert len(answer["reads"]) == len(jobs)
    for job, read in zip(jobs, answer["reads"], strict=True):
        oracle = by_file[job.file][job.path.split("\x00")[0]]
        rows, wanted = _expected(oracle, job)
        if read[0] == "error":  # only an int row of an empty key may be refused
            assert oracle.rows == 0, (job, read)
            assert not isinstance(rows, slice), (job, read)
            assert read[1] == "SelectionError", read
            continue
        out = read[1]
        if wanted is None:
            assert oracle.index is not None
            np.testing.assert_array_equal(out, oracle.index[rows], err_msg=repr(job))
        else:
            _check_table(out, oracle, rows, wanted)


# ============================================================ the real worker's READ_CELL
def _file_key(path: Path) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


def test_the_real_worker_reads_cells_of_every_target(
    store_path: Path, budget: MemoryBudget, oracles: dict[str, Oracle]
) -> None:
    """The real ``worker_main`` child (the read-path guard installed by its start hook) plans
    each key itself and answers ``READ_CELL`` on the table targets: the first, a middle and
    the last row of every readable column (and of the table formats' ``index`` part) give
    the text of the oracle's value, and the text this process's own Slicer gives; a row of
    the empty frame is refused with ``SelectionError``."""
    assert os.environ.get(CHILD_HOOK_ENV) == CHILD_HOOK
    slicer = Slicer(budget)
    handle = open_file(store_path, budget)
    requests: list[WRequest] = []
    expected: dict[int, tuple[str, str]] = {}
    key_of = _file_key(store_path)
    try:
        for key in GROUPS:
            oracle = oracles[key]
            info = slicer.info(handle, table_target(key))
            assert info.dtype_info is not None
            types = {m.name: m.type for m in info.dtype_info.fields}
            if oracle.rows == 0:
                first = oracle.order[0]
                requests.append(WRequest(len(requests) + 1, WOp.READ_CELL, str(store_path),
                                         key_of, group=table_target(key), index=(0,),
                                         fields=(first,), name=first))  # fmt: skip
                continue
            for row in sorted({0, oracle.rows // 2, oracle.rows - 1}):
                cells: list[tuple[str, tuple[str, ...], str, Any, Any]] = [
                    (table_target(key), (name,), name, oracle.columns[name], types[name])
                    for name in oracle.order
                    if oracle.columns[name] is not None
                ]
                if oracle.kind in TABLE_KINDS:
                    index_info = slicer.info(handle, table_target(key, "index"))
                    cells.append((table_target(key, "index"), (), "", oracle.index,
                                  index_info.dtype_info))  # fmt: skip
                for path, fields, leaf, values, dtype in cells:
                    rid = len(requests) + 1
                    requests.append(WRequest(rid, WOp.READ_CELL, str(store_path), key_of,
                                             group=path, index=(row,), fields=fields,
                                             name=leaf))  # fmt: skip
                    want = format_value(values[row], dtype, max_chars=ATTR_TEXT_MAX)
                    member = fields[0] if fields else None
                    mine = wm.cell_text(slicer, handle, path, (row,), member=member, leaf=leaf)
                    assert mine == want, (key, leaf, row, mine, want)
                    expected[rid] = (want, f"{key} {leaf or 'index'} row {row}")
    finally:
        slicer.close()
        handle.close()
    # 3 rows of every readable column and index part of the 12 keys with rows (not vacuous)
    assert len(expected) == 132
    assert len(requests) == 133

    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    slot = ctx.Value("q", 0, lock=False)
    running = ctx.Value("q", 0, lock=False)
    process = ctx.Process(target=wm.worker_main, args=(child, slot, 128 * MiB, running),
                          name="tinyh5-worker-g1b")  # fmt: skip
    process.start()
    child.close()
    replies: dict[int, WReply] = {}
    try:
        for req in requests:
            parent.send(req)
        while len(replies) < len(requests):
            assert parent.poll(SPAWN_TIMEOUT_S), f"the worker answered {len(replies)} only"
            message = parent.recv()
            if isinstance(message, WReply) and message.rid:
                replies[message.rid] = message
    finally:
        with contextlib.suppress(OSError):
            parent.send(WRequest(0, WOp.SHUTDOWN))
        process.join(10.0)
        if process.is_alive():
            process.kill()
            process.join(5.0)
        parent.close()
    assert process.exitcode == 0
    for req in requests:
        reply = replies[req.rid]
        if req.rid not in expected:  # the empty frame's row 0
            assert not reply.ok
            assert reply.error is not None
            assert reply.error.kind == "SelectionError", reply.error
            continue
        assert reply.ok, (expected[req.rid][1], reply.error)
        value: Any = reply.value
        text, clipped = value
        assert clipped is False
        assert text == expected[req.rid][0], expected[req.rid][1]

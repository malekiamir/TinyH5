"""nodeinfo against the generated fixtures (through the ``fixtures`` store): every zoo object
matches its info record, wide groups page fast, damaged files fail per object, huge datasets
keep exact sizes, and pandas/PyTables and netCDF files are described without raising.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tinyh5.core import nodeinfo as ni
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import CorruptFileError, TinyH5Error
from tinyh5.core.filehandle import LocalH5File, rdcc_params
from tinyh5.core.nodeinfo import (
    Layout,
    NodeInfo,
    NodeKind,
    child_links,
    child_names,
    count_allocated_chunks,
    count_children,
    inspect_node,
    list_attrs,
    read_attr,
)
from tinyh5.core.util import TiB, fmt_count, iprod

#: First page of a 20,004-link old-style group (measured: 2.3 ms on an M-series Mac).
FIRST_PAGE_LIMIT_S = 0.050
_KINDS = {
    "group": NodeKind.GROUP,
    "dataset": NodeKind.DATASET,
    "datatype": NodeKind.DATATYPE,
    "soft_link": NodeKind.SOFT_LINK,
    "external_link": NodeKind.EXTERNAL_LINK,
}
_COMPOUND_RE = re.compile(r"compound\((\d+)\)")


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * 1024 * 1024)


def _open(path: Path, budget: MemoryBudget) -> LocalH5File:
    handle = LocalH5File(path, budget)
    handle.open()
    return handle


@pytest.fixture
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with _open(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        yield handle


# ------------------------------------------------------------------------------ zoo
def _dtype_problem(info: NodeInfo, label: str | None) -> str | None:
    if label is None:
        return None
    match = _COMPOUND_RE.fullmatch(label)
    if match:
        assert info.dtype_info is not None
        count = len(info.dtype_info.fields)
        return None if count == int(match.group(1)) else f"{count} fields, want {label}"
    if label.startswith("enum"):
        assert info.dtype_info is not None
        return None if info.dtype_info.is_enum else f"not an enum: {info.dtype_info.short}"
    try:
        expected = np.dtype(label)
    except (TypeError, ValueError):
        return None  # an HDF5 class label ("vlen str utf-8", "time64", "<f4(3, 4)", ...)
    return None if info.dtype == expected else f"dtype {info.dtype}, want {expected}"


def _zoo_problems(info: NodeInfo, entry: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    kind = _KINDS[entry["kind"]]
    if "target" in entry:
        want_kind = kind if entry["resolves"] else NodeKind.BROKEN_LINK
        if info.kind is not want_kind:
            problems.append(f"kind {info.kind}, want {want_kind}")
        if info.link is None or info.link.text != entry["target"]:
            problems.append(f"link {info.link}, want {entry['target']}")
        if entry["resolves"] != (info.target_kind is not None):
            problems.append(f"target_kind {info.target_kind} for resolves={entry['resolves']}")
        if not entry["resolves"] and not info.broken_reason:
            problems.append("no broken_reason")
        return problems
    if info.kind is not kind:
        problems.append(f"kind {info.kind}, want {kind}")
    if kind is NodeKind.DATASET:
        shape = tuple(entry["shape"]) if entry["shape"] is not None else None
        if info.shape != shape or info.is_empty != (shape is None):
            problems.append(f"shape {info.shape}, want {shape}")
        if info.layout is not Layout(entry["layout"]):
            problems.append(f"layout {info.layout}, want {entry['layout']}")
        if [f.id for f in info.filters] != entry["filters"]:
            problems.append(f"filters {[f.id for f in info.filters]}, want {entry['filters']}")
        if (dtype_problem := _dtype_problem(info, entry["dtype"])) is not None:
            problems.append(dtype_problem)
    if kind is NodeKind.DATATYPE and (dtype_problem := _dtype_problem(info, entry["dtype"])):
        problems.append(dtype_problem)
    if kind is NodeKind.GROUP and info.index_type is None:
        problems.append("group without index_type")
    return problems


def test_zoo_objects_match_their_records(fixtures: FixtureStore, zoo: LocalH5File) -> None:
    objects: dict[str, dict[str, Any]] = fixtures.info("zoo")["objects"]
    assert len(objects) >= 130
    guard.reset_read_counts()
    problems: dict[str, list[str]] = {}
    for path, entry in objects.items():
        info = inspect_node(zoo, path)
        if found := _zoo_problems(info, entry):
            problems[path] = found
        unresolved = inspect_node(zoo, path, resolve_links=False)
        if "target" in entry and unresolved.kind is not _KINDS[entry["kind"]]:
            problems.setdefault(path, []).append(f"unresolved kind {unresolved.kind}")
        if info.kind is not NodeKind.BROKEN_LINK:
            list_attrs(zoo, path)  # never raises for a reachable object
    assert problems == {}
    assert guard.read_counts() == {}


def test_zoo_links_and_cycles(fixtures: FixtureStore, zoo: LocalH5File) -> None:
    root = inspect_node(zoo, "/")
    cycle = inspect_node(zoo, "/cycle")
    assert inspect_node(zoo, "/cycle/self").address == cycle.address
    assert inspect_node(zoo, "/cycle/root").address == root.address
    links = {link.name: link for link in child_links(zoo, "/cycle", 0, 10)}
    assert root.address is not None
    assert cycle.address is not None
    assert links["self"].address == cycle.address.addr
    assert links["root"].address == root.address.addr
    assert inspect_node(zoo, "/links/hard").address == inspect_node(zoo, "/dtypes/int32").address
    assert inspect_node(zoo, "/links/soft_to_soft").address == (
        inspect_node(zoo, "/dtypes/int32").address
    )

    external = fixtures.info("zoo")["external"]
    ext = inspect_node(zoo, "/links/external")
    assert ext.kind is NodeKind.EXTERNAL_LINK
    assert ext.link is not None
    assert (ext.link.filename, ext.link.path) == (external["file"], external["path"])
    assert ext.target_kind is NodeKind.DATASET
    assert ext.shape == tuple(external["shape"])
    assert ext.address is not None
    assert ext.address.fileno != root.address.fileno
    missing = inspect_node(zoo, "/links/external_missing")
    assert missing.kind is NodeKind.BROKEN_LINK
    assert missing.broken_reason is not None
    assert "missing_file.h5" in missing.broken_reason
    assert missing.badge == "broken → missing_file.h5:/x"
    self_link = inspect_node(zoo, "/links/external_self", count_children=True)
    assert self_link.target_kind is NodeKind.GROUP
    assert self_link.address == inspect_node(zoo, "/links").address
    assert self_link.child_count == count_children(zoo, "/links")
    loop = inspect_node(zoo, "/links/soft_loop_a")
    assert loop.broken_reason is not None
    assert "too many links" in loop.broken_reason


def test_zoo_virtual_and_external_storage(fixtures: FixtureStore, zoo: LocalH5File) -> None:
    vds = fixtures.info("zoo")["vds"]
    good = inspect_node(zoo, "/vds/good")
    missing = inspect_node(zoo, "/vds/missing")
    assert (good.missing_sources, missing.missing_sources) == (0, 1)
    assert [s.filename for s in good.virtual_sources] == vds["good"]["sources"]
    assert [s.filename for s in missing.virtual_sources] == vds["missing"]["sources"]
    assert {s.filename for s in missing.virtual_sources if s.exists is False} == set(
        vds["missing"]["missing_sources"]
    )
    assert all(s.dataset == vds["source_dataset"] for s in good.virtual_sources)
    assert good.fill is not None
    assert good.fill.value == vds["fillvalue"]

    raw = fixtures.info("zoo")["external_raw"]
    info = inspect_node(zoo, "/layouts/external_raw")
    assert [(f.name, f.offset, f.size, f.exists) for f in info.external_files] == [
        (raw["file"], offset, size, True) for offset, size in raw["segments"]
    ]


def test_zoo_netcdf_scales(fixtures: FixtureStore, zoo: LocalH5File) -> None:
    netcdf = fixtures.info("zoo")["netcdf"]
    for path, dims in netcdf["dims"].items():
        info = inspect_node(zoo, path)
        assert len(info.dim_scales) == len(dims)
        for scales, want in zip(info.dim_scales, dims, strict=True):
            assert [s.path for s in scales] == ([] if want is None else [want])
    for path in netcdf["scales"]:
        assert inspect_node(zoo, path).is_scale
    temperature = inspect_node(zoo, "/netcdf/temperature")
    assert [scales[0].name for scales in temperature.dim_scales] == ["time", "lat", "lon"]
    bounds = inspect_node(zoo, "/netcdf/time_bnds")
    assert bounds.dim_scales[1][0].name == netcdf["scales"]["/netcdf/nv"]
    assert temperature.fill is not None
    assert temperature.fill.value == netcdf["fill_value"]
    assert not temperature.is_scale


def test_zoo_groups(fixtures: FixtureStore, zoo: LocalH5File) -> None:
    groups = fixtures.info("zoo")["groups"]
    dense = groups["dense_5000"]
    info = inspect_node(zoo, "/groups/dense_5000", count_children=True)
    assert info.index_type == "creation_order"
    assert info.child_count == dense["children"] == count_children(zoo, "/groups/dense_5000")
    first = dense["first_created"]
    assert child_names(zoo, "/groups/dense_5000", 0, len(first)) == first
    every = child_names(zoo, "/groups/dense_5000", 0, 10_000)
    assert len(every) == dense["children"]
    assert child_names(zoo, "/groups/dense_5000", dense["children"] - 3, 10) == every[-3:]
    assert child_names(zoo, "/groups/compact_3", 0, 10) == groups["compact_3"]["children"]
    assert set(child_names(zoo, "/groups/unicode", 0, 100)) == set(groups["unicode"])
    for name in groups["unicode"]:
        assert inspect_node(zoo, f"/groups/unicode/{name}").name == name
    assert inspect_node(zoo, "/groups/empty", count_children=True).badge == "0 items"


def _hex_float(value: Any) -> float:
    return float.fromhex(value) if isinstance(value, str) else float(value)


def test_zoo_attributes(fixtures: FixtureStore, zoo: LocalH5File, budget: MemoryBudget) -> None:
    info = fixtures.info("zoo")
    records = info["attrs"]
    many = list_attrs(zoo, "/attrs/many_300")
    assert [a.name for a in many] == sorted(records["/attrs/many_300"])
    assert [a.value for a in many] == list(range(300))
    assert inspect_node(zoo, "/attrs/many_300").num_attrs == 300
    assert [a.name for a in list_attrs(zoo, "/attrs/ordered")] == info["attributes"]["ordered"]

    for path in ("/attrs/on_dataset", "/attrs/on_group"):
        attrs = {a.name: a for a in list_attrs(zoo, path)}
        want = records[path]
        assert set(attrs) == set(want)
        for name in ("int8", "int32", "int64", "uint64", "enum"):
            assert attrs[name].value == want[name]["value"], name
        for name in ("float16", "float32", "float64"):
            assert attrs[name].value == _hex_float(want[name]["value"]), name
        assert attrs["bool"].value == want["bool"]["value"]
        real, imag = (_hex_float(v) for v in want["complex128"]["value"])
        assert attrs["complex128"].value == complex(real, imag)
        assert list(attrs["array_1d"].value) == want["array_1d"]["value"]
        assert list(attrs["str_array"].value) == want["str_array"]["value"]
        assert attrs["vlen_utf8"].value == want["vlen_utf8"]["value"]
        assert attrs["fixed_ascii"].value == bytes.fromhex(want["fixed_ascii"]["value"])
        assert attrs["vlen_ascii"].value == bytes.fromhex(want["vlen_ascii"]["value"]).decode()
        assert attrs[info["attributes"]["unicode_name"]].value == 42
        assert attrs[info["attributes"]["long_name"]].value == 400
        assert (attrs["empty"].shape, attrs["empty"].value) == (None, None)
        assert attrs["zero_length"].shape == (0,)
        big = attrs["big_f8"]
        assert (big.truncated, big.value) == (True, None)
        assert big.storage_bytes == info["attributes"]["big_f8_bytes"]
        assert all(a.error is None for a in attrs.values())
    with read_attr(zoo, "/attrs/on_dataset", "big_f8", budget) as read:
        np.testing.assert_array_equal(read.value, np.arange(100_000, dtype="<f8"))
        assert read.nbytes >= info["attributes"]["big_f8_bytes"]


def test_zoo_attributes_without_variable_length_reads(
    fixtures: FixtureStore, zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``list_attrs(read_vlen=False)`` (the UI process's listing) reads no value holding
    variable-length data on any zoo object and lists everything else exactly as the default
    listing does."""
    objects: dict[str, dict[str, Any]] = fixtures.info("zoo")["objects"]
    vlen_reads: list[str] = []
    real = ni._read_attr_value

    def spying(aid: Any, dtype_info: Any, shape: tuple[int, ...]) -> Any:
        if dtype_info.has_vlen and iprod(shape) > 0:
            vlen_reads.append(ni._decode(aid.name))
        return real(aid, dtype_info, shape)

    skipped: set[tuple[str, str]] = set()
    for path in objects:
        if inspect_node(zoo, path).kind is NodeKind.BROKEN_LINK:
            continue
        everything = list_attrs(zoo, path)
        monkeypatch.setattr(ni, "_read_attr_value", spying)
        fixed = list_attrs(zoo, path, read_vlen=False)
        monkeypatch.setattr(ni, "_read_attr_value", real)
        assert [a.name for a in fixed] == [a.name for a in everything], path
        for a, b in zip(fixed, everything, strict=True):
            assert (a.dtype, a.shape, a.storage_bytes, a.error) == (
                b.dtype,
                b.shape,
                b.storage_bytes,
                b.error,
            ), (path, a.name)
            if a.dtype is not None and a.dtype.has_vlen and a.shape is not None and iprod(a.shape):
                assert (a.value, a.truncated) == (None, True), (path, a.name)
                skipped.add((path, a.name))
            else:
                assert a.truncated == b.truncated, (path, a.name)
                assert type(a.value) is type(b.value), (path, a.name)
                assert repr(a.value) == repr(b.value), (path, a.name)
    assert vlen_reads == []
    for path in ("/attrs/on_dataset", "/attrs/on_group"):  # strings, sequences of references
        assert {(path, name) for name in ("vlen_utf8", "vlen_ascii", "str_array")} <= skipped
    assert ("/netcdf/temperature", "DIMENSION_LIST") in skipped


def test_zoo_committed_types(zoo: LocalH5File) -> None:
    compound_t = inspect_node(zoo, "/types/compound_t")
    assert compound_t.kind is NodeKind.DATATYPE
    assert compound_t.badge == "compound (4 fields)"
    assert inspect_node(zoo, "/types/uses_compound_t").dtype_info == compound_t.dtype_info
    attrs = {a.name: a for a in list_attrs(zoo, "/types/uses_compound_t")}
    assert attrs["state"].dtype is not None
    assert attrs["state"].dtype.is_enum


def test_zoo_pool_gets_tuned_cache(zoo: LocalH5File) -> None:
    path = "/images/large"
    info = inspect_node(zoo, path)
    list_attrs(zoo, path)
    assert info.chunk_bytes is not None
    expected = rdcc_params(info.chunk_bytes, zoo.pool.cap)
    nslots, nbytes, w0 = zoo.dataset_for_read(path).id.get_access_plist().get_chunk_cache()
    assert (int(nslots), int(nbytes), float(w0)) == (expected.nslots, expected.nbytes, expected.w0)


# ------------------------------------------------------------------------------ wide_group
def test_wide_group_pages(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("wide_group")
    group = info["group"]
    total = info["children"]
    with _open(fixtures.path("wide_group", "wide_group.h5"), budget) as handle:
        started = time.perf_counter()
        first = child_names(handle, group, 0, 1000)
        elapsed = time.perf_counter() - started
        assert first == [info["name_format"].format(i=i) for i in range(1000)]
        assert elapsed < FIRST_PAGE_LIMIT_S, f"first page took {elapsed * 1e3:.1f} ms"
        last = child_names(handle, group, total - 1000, 1000)
        assert len(last) == 1000
        assert set(info["extra_names"]) <= set(last)
        assert last[-1] == info["last_name"]
        assert last[0] == info["name_format"].format(i=total - 1000)
        assert child_names(handle, group, total, 1000) == []
        assert child_names(handle, group, total - 1, 1000) == [info["last_name"]]
        assert count_children(handle, group) == total
        assert inspect_node(handle, group, count_children=True).badge == f"{fmt_count(total)} items"
        assert inspect_node(handle, group).index_type == "name"


def test_wide_group_extras_targets_and_depth(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("wide_group")
    pool = info["pool"]
    with _open(fixtures.path("wide_group", "wide_group.h5"), budget) as handle:
        for k, name in enumerate(info["extra_names"]):
            extra = inspect_node(handle, f"{info['group']}/{name}")
            assert extra.name == name
            assert extra.address == inspect_node(handle, f"{pool}/d{k:02d}").address
        links = child_links(handle, info["group"], 0, 65)
        d00 = inspect_node(handle, f"{pool}/d00").address
        assert d00 is not None
        assert links[0].address == links[64].address == d00.addr
        leaf = inspect_node(handle, info["leaf"])
        assert leaf.kind is NodeKind.DATASET
        assert leaf.is_scalar
        assert leaf.path == info["leaf"]
        assert leaf.path.count("/") == info["depth"] + 2
        attrs = {a.name: a.value for a in list_attrs(handle, info["leaf"])}
        assert attrs == info["leaf_attrs"]


# ------------------------------------------------------------------------------ bad files
def test_bad_filter(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("bad")
    record = info["files"]["bad_filter.h5"]["filter"]
    shapes = info["filter_objects"]
    with _open(fixtures.path("bad", "bad_filter.h5"), budget) as handle:
        gz = inspect_node(handle, "/gz")
        assert gz.shape == tuple(shapes["/gz"]["shape"])
        assert gz.chunks == tuple(shapes["/gz"]["chunks"])
        assert gz.storage_bytes > 0
        (bad,) = gz.filters
        assert (bad.id, bad.name, bad.available) == (record["id"], record["name"], False)
        assert bad.hint is not None
        assert "32767" in bad.hint
        assert gz.unavailable_filters == (bad,)
        assert count_allocated_chunks(handle, "/gz") == 4
        plain = inspect_node(handle, "/plain")
        assert (plain.shape, plain.filters) == (tuple(shapes["/plain"]["shape"]), ())


def _open_bad_files(info: dict[str, Any]) -> list[str]:
    return [name for name, record in info["files"].items() if record["opens"]]


def test_bad_files_behave_as_recorded(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("bad")
    objects: dict[str, dict[str, Any]] = info["objects"]
    names = _open_bad_files(info)
    assert {"bad_truncated.h5", "bad_corrupt.h5", "bad_corrupt_header.h5"} <= set(names)
    for name in names:
        if name == "bad_filter.h5":
            continue
        record = info["files"][name]
        failing = {
            path
            for path, err in {**record.get("errors", {}), **record.get("info_errors", {})}.items()
            if err["op"] in {"open", "info"}
        }
        with _open(fixtures.path("bad", name), budget) as handle:
            for group, children in record["lists"].items():
                assert sorted(child_names(handle, group, 0, 100)) == sorted(children), name
            for path, obj in objects.items():
                if path in failing:
                    with pytest.raises(TinyH5Error) as excinfo:
                        inspect_node(handle, path)
                    assert isinstance(excinfo.value, CorruptFileError), (name, path)
                    continue
                node = inspect_node(handle, path)
                assert node.shape == tuple(obj["shape"]), (name, path)
                assert node.layout is Layout(obj["layout"]), (name, path)
                assert [f.id for f in node.filters] == obj["filters"], (name, path)
                assert node.chunks == (tuple(obj["chunks"]) if obj["chunks"] else None)
            # The damaged object's parent still lists it, with its address.
            for path in failing:
                parent, _, child = path.rpartition("/")
                links = {link.name: link for link in child_links(handle, parent or "/", 0, 100)}
                assert links[child].link_type == "hard"


def test_bad_corrupt_header(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    record = fixtures.info("bad")["files"]["bad_corrupt_header.h5"]
    victim = record["corrupted_header"]["path"]
    with _open(fixtures.path("bad", "bad_corrupt_header.h5"), budget) as handle:
        with pytest.raises(CorruptFileError):
            inspect_node(handle, victim)
        with pytest.raises(CorruptFileError):
            list_attrs(handle, victim)
        assert inspect_node(handle, "/headers/sibling").shape == (8,)
        assert child_names(handle, "/headers", 0, 10) == ["sibling", "victim"]


# ------------------------------------------------------------------------------ huge
def test_huge_sparse(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("huge_sparse")
    with _open(fixtures.path("huge_sparse", "huge_sparse.h5"), budget) as handle:
        sparse = info["sparse"]
        node = inspect_node(handle, sparse["path"])
        assert node.shape == tuple(sparse["shape"])
        assert node.logical_bytes == sparse["logical_bytes"]
        assert node.logical_bytes >= TiB
        assert type(node.logical_bytes) is int
        assert node.chunks == tuple(sparse["chunks"])
        assert node.chunk_bytes == sparse["chunk_bytes"]
        assert [f.id for f in node.filters] == sparse["filters"]
        assert node.fill is not None
        assert (node.fill.status, node.fill.value) == ("user", sparse["fillvalue"])
        assert node.fill.alloc_time == "incr"
        assert count_allocated_chunks(handle, sparse["path"]) == len(sparse["written_chunks"])
        assert node.compression_ratio == node.logical_bytes / node.storage_bytes
        assert node.badge == "float64 · " + "×".join(str(s) for s in sparse["shape"])
        for key in ("bigchunk_128m", "bigchunk_2g"):
            big = info[key]
            node = inspect_node(handle, big["path"])
            assert node.chunk_bytes == big["chunk_bytes"]
            assert node.logical_bytes == big["logical_bytes"]
            assert node.storage_bytes == big["stored_bytes"]
            assert count_allocated_chunks(handle, big["path"]) == len(big["written_chunks"])


def test_huge_contig(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("huge_contig")
    with _open(fixtures.path("huge_contig", "huge_contig.h5"), budget) as handle:
        for record in info.values():
            node = inspect_node(handle, record["path"])
            assert node.shape == tuple(record["shape"])
            assert node.storage_bytes == record["storage_bytes"] == 0
            assert node.logical_bytes == record["logical_bytes"]
            assert node.layout is Layout.CONTIGUOUS
            assert node.compression_ratio is None
            assert node.fill is not None
            assert node.fill.value == record["fillvalue"]
            assert node.fill.alloc_time == record["alloc_time"]
            assert count_allocated_chunks(handle, record["path"]) == 0


# ------------------------------------------------------------------------------ tables
def test_big_table(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("big_table")
    with _open(fixtures.path("big_table", "big_table.h5"), budget) as handle:
        node = inspect_node(handle, info["path"])
        assert node.dtype_info is not None
        assert [f.name for f in node.dtype_info.fields] == info["fields"]
        assert [f.id for f in node.filters] == info["filters"] == [2, 32015, 1]
        assert node.chunks == (info["chunk_rows"],)
        assert node.shape == (info["rows"],)
        assert node.badge == f"{fmt_count(info['rows'])} rows · {len(info['fields'])} fields"
        assert count_allocated_chunks(handle, info["path"]) == info["rows"] // info["chunk_rows"]
        ratio = node.compression_ratio
        assert ratio is not None
        assert ratio > 1
        attrs = {a.name: a.value for a in list_attrs(handle, info["path"])}
        assert attrs["ts_units"] == info["ts_units"]
        assert list(attrs["datetime_fields"]) == info["datetime_fields"]


def _type_matches(node: NodeInfo, hdf5_type: str) -> bool:
    assert node.dtype_info is not None
    short = node.dtype_info.short
    if hdf5_type.startswith("compound"):
        return node.dtype_info.hdf5_class == "compound"
    if hdf5_type.startswith("string"):
        return short.split(" (", 1)[0] == hdf5_type.split(" (", 1)[0]
    return short == hdf5_type


def test_pandas_store(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    info = fixtures.info("pandas_store")
    objects: dict[str, dict[str, Any]] = info["objects"]
    with _open(fixtures.path("pandas_store", "pandas_store.h5"), budget) as handle:
        guard.reset_read_counts()
        for path, obj in objects.items():
            node = inspect_node(handle, path)
            assert node.kind is _KINDS[obj["kind"]], path
            listed = list_attrs(handle, path)  # every attribute described, none unpickled
            assert all(a.error is None for a in listed), path
            if node.kind is not NodeKind.DATASET:
                continue
            assert node.shape == tuple(obj["shape"]), path
            assert node.maxshape == tuple(obj["maxshape"]), path
            assert node.chunks == (tuple(obj["chunks"]) if obj["chunks"] else None), path
            assert [f.id for f in node.filters] == obj["filters"], path
            assert _type_matches(node, obj["hdf5_type"]), (path, obj["hdf5_type"])
        assert guard.read_counts() == {}

        native = inspect_node(handle, info["hdf5_types"]["time64"]["path"])
        assert native.dtype_info is not None
        when = {f.name: f for f in native.dtype_info.fields}["when"]
        assert when.type.hdf5_class == "time"
        assert native.badge == f"{fmt_count(info['rows'])} rows · 8 fields"

        for block in info["hdf5_types"]["pickled_blocks"]:
            node = inspect_node(handle, block["path"])
            assert node.dtype_info is not None
            assert node.dtype_info.short == "vlen uint8[]"
            attrs = {a.name: a.value for a in list_attrs(handle, block["path"])}
            assert attrs["PSEUDOATOM"] == b"object"
        table_attrs = {a.name: a for a in list_attrs(handle, "/table")}
        for name in info["hdf5_types"]["pickled_attributes"]["/table"]:
            assert isinstance(table_attrs[name].value, bytes)  # raw pickle text, never loaded

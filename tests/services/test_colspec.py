"""``services.colspec``: the renderer kind of every column of every ci fixture (a golden table),
the pandas / PyTables / CF markers, the default widths of contract 5.2, pending and unreadable
conventions, "Show Times as Numbers", header texts and tooltips, fill values, and the cost of
the 2,340-field compound's specs. Milestone 5b (W1-D, contract 4.1.5): ``element_spec`` of an
array member's element and ``index_kind`` typing a pandas ``table``'s index."""

from __future__ import annotations

import itertools
import pickle
import statistics
import time
from collections.abc import Iterator, Mapping
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5t

from tests.conftest import X87_NUMPY, ZOO_LONGDOUBLE, FixtureStore
from tests.timing import ui_limit
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype, describe_type
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, list_attrs
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    CONVENTION_SUFFIXES,
    PENDING_WIDTH_CHARS,
    TIME_KINDS,
    UNREAD_CONVENTION_NOTE,
    ColumnSpec,
    Labels,
    column_specs,
    column_width,
    convention_names,
    element_spec,
    scale_spec,
)
from tinyh5.services.plot_axes import plottable

# ---------------------------------------------------------------------------- golden table
#: Kinds of the columns of every dataset (runs written ``kind*count``), then their default
#: widths in character cells (contract 5.2), for the default number format.
ZOO_GOLDEN: Mapping[str, tuple[str, str]] = {
    "/attrs/on_dataset": ("float", "24"),
    "/dtypes/array_3x4": ("array", "32"),
    "/dtypes/be_bitfield16": ("bitfield", "6"),
    "/dtypes/be_c16": ("complex", "50"),
    "/dtypes/be_f2": ("float", "10"),
    "/dtypes/be_f8": ("float", "24"),
    "/dtypes/be_i4": ("int", "11"),
    "/dtypes/be_vlen_i4": ("vlen", "32"),
    "/dtypes/bitfield16": ("bitfield", "6"),
    "/dtypes/bitfield8": ("bitfield", "4"),
    "/dtypes/bool": ("bool", "5"),
    "/dtypes/complex128": ("complex", "50"),
    "/dtypes/complex64": ("complex", "40"),
    "/dtypes/complex64_native": ("complex", "40"),
    "/dtypes/compound_nested": ("int,float*4,array,text", "11,24*2,19*2,32,24"),
    "/dtypes/compound_refs": ("object_ref,region_ref,enum,text", "32*2,5,24"),
    "/dtypes/compound_simple": ("int,float*2,bool,text", "11,24*2,5,8"),
    "/dtypes/compound_wide": ("float*2340", "19*2340"),
    "/dtypes/datetime64_opaque": ("datetime64", "29"),
    "/dtypes/enum_i1": ("enum", "5"),
    "/dtypes/enum_i64": ("enum", "4"),
    "/dtypes/enum_u16": ("enum", "21"),
    "/dtypes/fixed_ascii": ("text", "10"),
    "/dtypes/fixed_s4096": ("text", "32"),
    "/dtypes/fixed_utf8": ("text", "10"),
    "/dtypes/float16": ("float", "10"),
    "/dtypes/float32": ("float", "19"),
    "/dtypes/float64": ("float", "24"),
    "/dtypes/float80_raw": ("float", "24"),
    "/dtypes/int16": ("int", "6"),
    "/dtypes/int32": ("int", "11"),
    "/dtypes/int64": ("int", "20"),
    "/dtypes/int8": ("int", "4"),
    "/dtypes/long_text": ("text", "24"),
    "/dtypes/obj_refs": ("object_ref", "32"),
    "/dtypes/opaque16": ("opaque", "36"),
    "/dtypes/opaque_1k": ("opaque", "36"),
    "/dtypes/opaque_tagged": ("opaque", "36"),
    "/dtypes/region_refs": ("region_ref", "32"),
    "/dtypes/time_cf": ("cf_time", "26"),
    "/dtypes/time_cf_bad_units": ("float", "24"),
    "/dtypes/time_cf_days_noleap": ("int", "11"),
    "/dtypes/time_cf_ms": ("cf_time", "26"),
    "/dtypes/time_unix_d64": ("unix_time", "19"),
    "/dtypes/timedelta64_opaque": ("timedelta64", "20"),
    "/dtypes/uint16": ("int", "5"),
    "/dtypes/uint32": ("int", "10"),
    "/dtypes/uint64": ("int", "20"),
    "/dtypes/uint8": ("int", "3"),
    "/dtypes/vlen_ascii": ("text", "24"),
    "/dtypes/vlen_bytes_invalid_utf8": ("text", "24"),
    "/dtypes/vlen_f8_big": ("vlen", "32"),
    "/dtypes/vlen_int32": ("vlen", "32"),
    "/dtypes/vlen_utf8": ("text", "24"),
    "/filters/bitshuffle": ("float", "19"),
    "/filters/blosc": ("float", "19"),
    "/filters/blosc2": ("float", "19"),
    "/filters/bzip2": ("float", "19"),
    "/filters/fcidecomp": ("int", "5"),
    "/filters/htj2k": ("int", "5"),
    "/filters/lz4": ("float", "19"),
    "/filters/lzf": ("float", "19"),
    "/filters/sperr": ("float", "19"),
    "/filters/stacked_shuffle_zstd_gzip": ("float", "19"),
    "/filters/sz": ("float", "19"),
    "/filters/sz3": ("float", "19"),
    "/filters/zfp_accuracy": ("float", "19"),
    "/filters/zfp_rate": ("float", "19"),
    "/filters/zstd": ("float", "19"),
    "/images/gray": ("int", "3"),
    "/images/large": ("int", "3"),
    "/images/rgb": ("int", "3"),
    "/images/stack": ("int", "6"),
    "/layouts/chunked_all_builtin": ("int", "11"),
    "/layouts/chunked_nbit": ("int", "5"),
    "/layouts/compact": ("int", "11"),
    "/layouts/contiguous": ("float", "24"),
    "/layouts/external_raw": ("int", "11"),
    "/layouts/resizable": ("float", "24"),
    "/netcdf/height": ("float", "24"),
    "/netcdf/lat": ("float", "19"),
    "/netcdf/lon": ("float", "19"),
    "/netcdf/nv": ("float", "19"),
    "/netcdf/station_obs": ("float", "19"),
    "/netcdf/temperature": ("float", "19"),
    "/netcdf/time": ("cf_time", "26"),
    "/netcdf/time_bnds": ("float", "24"),
    "/netcdf_dsg/lat": ("float", "19"),
    "/netcdf_dsg/lon": ("float", "19"),
    "/netcdf_dsg/obs": ("float", "19"),
    "/netcdf_dsg/pressure": ("float", "19"),
    "/netcdf_dsg/temperature": ("float", "19"),
    "/netcdf_dsg/time": ("cf_time", "26"),
    "/shapes/compound_2d": ("int,float,text", "11,24,8"),
    "/shapes/five_d": ("int", "6"),
    "/shapes/null_f4": ("float", "19"),
    "/shapes/scalar_compound": ("int,float,text", "11,24,5"),
    "/shapes/scalar_f8": ("float", "24"),
    "/shapes/scalar_str": ("text", "24"),
    "/shapes/six_d": ("float", "19"),
    "/shapes/zero_1d": ("float", "24"),
    "/shapes/zero_2d": ("int", "11"),
    "/shapes/zero_3d": ("float", "19"),
    "/shapes/zero_cols": ("int", "11"),
    "/shapes/zero_compound": ("int,float,text", "11,24,8"),
    "/types/uses_compound_t": ("int,float*2,text", "11,24*2,12"),
    "/vds/good": ("float", "19"),
    "/vds/missing": ("float", "19"),
}
PANDAS_GOLDEN: Mapping[str, tuple[str, str]] = {
    "/fixed/axis0": ("text", "5"),
    "/fixed/axis1": ("int", "20"),
    "/fixed/block0_items": ("text", "2"),
    "/fixed/block0_values": ("int", "20"),
    "/fixed/block1_items": ("text", "5"),
    "/fixed/block1_values": ("float", "24"),
    "/fixed/block2_items": ("text", "4"),
    "/fixed/block2_values": ("bool", "5"),
    "/fixed/block3_items": ("text", "4"),
    "/fixed/block3_values": ("pandas_datetime", "29"),
    "/fixed/block4_items": ("text", "5"),
    "/fixed/block4_values": ("pickled", "32"),
    "/fixed/block5_items": ("text", "3"),
    "/fixed/block5_values": ("pickled", "32"),
    "/multi/axis0_label0": ("int", "4"),
    "/multi/axis0_label1": ("int", "4"),
    "/multi/axis0_level0": ("text", "1"),
    "/multi/axis0_level1": ("text", "1"),
    "/multi/axis1": ("int", "20"),
    "/multi/block0_items_label0": ("int", "4"),
    "/multi/block0_items_label1": ("int", "4"),
    "/multi/block0_items_level0": ("text", "1"),
    "/multi/block0_items_level1": ("text", "1"),
    "/multi/block0_values": ("float", "24"),
    "/native/carray": ("int", "6"),
    "/native/earray": ("float", "24"),
    "/native/table": (
        "int,float,text,bool,time64,enum,array,float*2",
        "20,19,16,5,26,5,32,24*2",
    ),
    "/native/vlarray": ("vlen", "32"),
    "/native/vlunicode": ("vlunicode", "24"),
    "/series/index": ("int", "20"),
    "/series/values": ("float", "24"),
    "/table/table": ("int*2,float,bool,pandas_datetime,text", "20*2,24,5,29,8"),
    # Milestone 5b's /variants (before the table adapters); index_kind types the index (W1-D)
    "/variants/blocks_table/table": ("pandas_datetime,array*6", "26,32*6"),
    "/variants/cat_table/meta/cat/meta/table": ("int,text", "20,4"),
    "/variants/cat_table/table": ("int*3", "20*2,4"),
    "/variants/empty_fixed/axis0": ("text", "1"),
    "/variants/empty_fixed/axis1": ("float", "24"),
    "/variants/empty_fixed/block0_items": ("text", "1"),
    "/variants/empty_fixed/block0_values": ("float", "24"),
    "/variants/empty_fixed/block1_items": ("text", "1"),
    "/variants/empty_fixed/block1_values": ("float", "24"),
    "/variants/multicol_fixed/axis0_label0": ("int", "4"),
    "/variants/multicol_fixed/axis0_label1": ("int", "4"),
    "/variants/multicol_fixed/axis0_level0": ("text", "1"),
    "/variants/multicol_fixed/axis0_level1": ("text", "1"),
    "/variants/multicol_fixed/axis1": ("int", "20"),
    "/variants/multicol_fixed/block0_items_label0": ("int", "4"),
    "/variants/multicol_fixed/block0_items_label1": ("int", "4"),
    "/variants/multicol_fixed/block0_items_level0": ("text", "1"),
    "/variants/multicol_fixed/block0_items_level1": ("text", "1"),
    "/variants/multicol_fixed/block0_values": ("float", "24"),
    "/variants/multicol_fixed/block1_items_label0": ("int", "4"),
    "/variants/multicol_fixed/block1_items_label1": ("int", "4"),
    "/variants/multicol_fixed/block1_items_level0": ("text", "1"),
    "/variants/multicol_fixed/block1_items_level1": ("text", "1"),
    "/variants/multicol_fixed/block1_values": ("int", "20"),
    "/variants/multirow_fixed/axis0": ("text", "1"),
    "/variants/multirow_fixed/axis1_label0": ("int", "4"),
    "/variants/multirow_fixed/axis1_label1": ("int", "6"),
    "/variants/multirow_fixed/axis1_level0": ("text", "1"),
    "/variants/multirow_fixed/axis1_level1": ("int", "20"),
    "/variants/multirow_fixed/block0_items": ("text", "1"),
    "/variants/multirow_fixed/block0_values": ("float", "24"),
    "/variants/multirow_fixed/block1_items": ("text", "1"),
    "/variants/multirow_fixed/block1_values": ("int", "20"),
    "/variants/series_table/table": ("int,float", "20,24"),
    "/variants/strindex_fixed/axis0": ("text", "1"),
    "/variants/strindex_fixed/axis1": ("text", "7"),
    "/variants/strindex_fixed/block0_items": ("text", "1"),
    "/variants/strindex_fixed/block0_values": ("float", "24"),
    "/variants/tz_fixed/axis0": ("text", "7"),
    "/variants/tz_fixed/axis1": ("pandas_datetime", "26"),
    "/variants/tz_fixed/block0_items": ("text", "1"),
    "/variants/tz_fixed/block0_values": ("int", "20"),
    "/variants/tz_fixed/block1_items": ("text", "2"),
    "/variants/tz_fixed/block1_values": ("float", "24"),
    "/variants/tz_fixed/block2_items": ("text", "1"),
    "/variants/tz_fixed/block2_values": ("float", "19"),
    "/variants/tz_fixed/block3_items": ("text", "5"),
    "/variants/tz_fixed/block3_values": ("pandas_datetime", "26"),
    "/variants/tz_fixed/block4_items": ("text", "7"),
    "/variants/tz_fixed/block4_values": ("pandas_datetime", "26"),
    "/variants/tz_fixed/block5_items": ("text", "1"),
    "/variants/tz_fixed/block5_values": ("pandas_timedelta", "20"),
}
BIG_TABLE_GOLDEN: Mapping[str, tuple[str, str]] = {
    "/table": ("int,float,bool,enum,text*2,cf_time", "20,24,5,3,8,24,29"),
}
#: PyTables index arrays of pandas_store (``/…/_i_table/…``): their kinds only.
INDEX_KINDS = frozenset({"int", "float", "text", "bool"})


def runs(items: list[str]) -> str:
    out = []
    for item, group in itertools.groupby(items):
        n = len(list(group))
        out.append(item if n == 1 else f"{item}*{n}")
    return ",".join(out)


def dataset_paths(path: str) -> list[str]:
    found: list[str] = []

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            found.append("/" + name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return found


@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


def conventions(
    handle: LocalH5File, info: NodeInfo, *, read_vlen: bool = True
) -> tuple[dict[str, object], frozenset[str]]:
    """The convention attributes of a dataset as the grid gets them: fixed-size values read,
    variable-length ones pending unless ``read_vlen``."""
    attrs = list_attrs(handle, info.path, read_vlen=read_vlen)
    wanted = convention_names(info, (a.name for a in attrs))
    values = {a.name: a.value for a in attrs if a.name in wanted and not a.truncated}
    pending = frozenset(a.name for a in attrs if a.name in wanted and a.truncated)
    return values, pending


def root_conventions(handle: LocalH5File) -> dict[str, object]:
    return {
        a.name: a.value
        for a in list_attrs(handle, "/", read_vlen=False)
        if a.name in CONVENTION_NAMES and not a.truncated
    }


def specs_of(handle: LocalH5File, slicer: Slicer, path: str) -> tuple[ColumnSpec, ...]:
    info = slicer.info(handle, path)
    attrs, _ = conventions(handle, info)
    return column_specs(info, attrs, root_conventions(handle))


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("zoo", "zoo.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def store(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("pandas_store", "pandas_store.h5"), budget)
    yield handle
    handle.close()


@pytest.fixture(scope="module")
def big(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("big_table", "big_table.h5"), budget)
    yield handle
    handle.close()


def check_golden(
    handle: LocalH5File, slicer: Slicer, golden: Mapping[str, tuple[str, str]], paths: list[str]
) -> None:
    seen = set()
    for path in paths:
        specs = specs_of(handle, slicer, path)
        assert all(spec.index == i for i, spec in enumerate(specs)), path
        got = (runs([s.kind for s in specs]), runs([str(s.width_chars) for s in specs]))
        if "/_i_" in path:
            assert {s.kind for s in specs} <= INDEX_KINDS, path
            continue
        assert path in golden, f"{path} is not in the golden table: {got}"
        assert got == golden[path], path
        seen.add(path)
    assert seen == set(golden)


def test_zoo_kinds_golden(zoo: LocalH5File, slicer: Slicer, fixtures: FixtureStore) -> None:
    prefixes = ("/dtypes", "/shapes", "/netcdf", "/images", "/vds", "/layouts", "/attrs")
    paths = [
        p
        for p in dataset_paths(str(fixtures.path("zoo", "zoo.h5")))
        if p.startswith((*prefixes, "/types", "/filters"))
    ]
    golden = dict(ZOO_GOLDEN)
    if ZOO_LONGDOUBLE:  # x86_64 Linux: float, at the auto width of floats wider than float32
        golden["/dtypes/longdouble"] = ("float", "24")
    check_golden(zoo, slicer, golden, paths)


def test_pandas_store_kinds_golden(
    store: LocalH5File, slicer: Slicer, fixtures: FixtureStore
) -> None:
    paths = dataset_paths(str(fixtures.path("pandas_store", "pandas_store.h5")))
    assert len(paths) == 174  # 102 before Milestone 5b's /variants
    check_golden(store, slicer, PANDAS_GOLDEN, paths)


def test_big_table_kinds_golden(big: LocalH5File, slicer: Slicer) -> None:
    check_golden(big, slicer, BIG_TABLE_GOLDEN, ["/table"])


@pytest.mark.parametrize(
    ("name", "filename"),
    [
        ("zoo", "zoo.h5"),
        ("huge_sparse", "huge_sparse.h5"),
        ("huge_contig", "huge_contig.h5"),
        ("wide_group", "wide_group.h5"),
        ("bad", "bad_base.h5"),
        ("bad", "bad_filter.h5"),
    ],
)
def test_every_ci_dataset_gets_specs(
    name: str, filename: str, fixtures: FixtureStore, slicer: Slicer, budget: MemoryBudget
) -> None:
    path = fixtures.path(name, filename)
    with open_file(path, budget) as handle:
        for dataset in dataset_paths(str(path)):
            specs = specs_of(handle, slicer, dataset)
            assert specs, dataset
            for spec in specs:
                assert spec.kind != "unsupported", dataset
                assert 1 <= spec.width_chars <= 50, dataset
                assert spec.type_text, dataset
                assert "\x00" not in spec.tooltip


# ---------------------------------------------------------------------------- markers
def test_pandas_markers(store: LocalH5File, slicer: Slicer) -> None:
    (block,) = specs_of(store, slicer, "/fixed/block3_values")
    assert block.kind == "pandas_datetime"
    assert block.time_unit == "ns"
    assert block.time_note == "pandas datetime64[ns]"
    assert block.type_text == "datetime (UTC)"
    assert "pandas datetime64[ns] (pandas value_type), shown in UTC" in block.tooltip
    table = specs_of(store, slicer, "/table/table")
    when = next(s for s in table if s.name == "when")
    assert when.kind == "pandas_datetime"
    assert when.time_note == "pandas datetime64[ns], time zone not stored outside the pickle"
    flag = next(s for s in table if s.name == "flag")
    assert (flag.kind, flag.dtype.short) == ("bool", "bitfield8")
    (pickled,) = specs_of(store, slicer, "/fixed/block4_values")
    assert pickled.kind == "pickled"
    assert "TinyH5 does not run pickles" in pickled.tooltip
    (unicode,) = specs_of(store, slicer, "/native/vlunicode")
    assert unicode.kind == "vlunicode"
    native = specs_of(store, slicer, "/native/table")
    assert [s.name for s in native] == [
        "id",
        "energy",
        "name",
        "flag",
        "when",
        "color",
        "vec",
        "pos.x",
        "pos.y",
    ]
    assert native[3].kind == "bool"  # PyTables BoolAtom: a bitfield8 in a TABLE
    assert native[4].kind == "time64"
    assert native[4].time_unit == "us"


def test_zoo_bitfield8_without_pytables_markers_stays_a_bitfield(
    zoo: LocalH5File, slicer: Slicer
) -> None:
    (spec,) = specs_of(zoo, slicer, "/dtypes/bitfield8")
    assert spec.kind == "bitfield"


def dataset_info(dtype: DtypeInfo, shape: tuple[int, ...] = (10,), path: str = "/d") -> NodeInfo:
    return NodeInfo(
        path=path,
        name=path.rsplit("/", 1)[-1],
        kind=NodeKind.DATASET,
        shape=shape,
        dtype_info=dtype,
    )


def one(dtype: DtypeInfo, attrs: Mapping[str, object], **kw: Any) -> ColumnSpec:
    (spec,) = column_specs(dataset_info(dtype), attrs, kw.pop("root", {}), **kw)
    return spec


INT64 = describe_dtype(np.dtype("<i8"))
FLOAT64 = describe_dtype(np.dtype("<f8"))


def test_synthetic_pandas_markers() -> None:
    berlin = one(INT64, {"value_type": b"datetime64[ns]", "tz": "Europe/Berlin"})
    assert berlin.kind == "pandas_datetime"
    assert berlin.time_note == "pandas datetime64[ns], tz Europe/Berlin"
    delta = one(INT64, {"value_type": np.bytes_(b"timedelta64[s]")})
    assert (delta.kind, delta.time_unit, delta.type_text) == (
        "pandas_timedelta",
        "s",
        "timedelta (s)",
    )
    assert delta.width_chars == 20
    index = one(INT64, {"kind": b"datetime64"})
    assert (index.kind, index.time_unit) == ("pandas_datetime", "ns")
    assert one(INT64, {"value_type": b"datetime64[bogus]"}).kind == "int"
    assert one(FLOAT64, {"value_type": b"datetime64[ns]"}).kind == "float"
    assert one(describe_dtype(np.dtype("<i4")), {"value_type": b"datetime64[ns]"}).kind == "int"
    utc = one(INT64, {"value_type": "datetime64[ms, UTC]"})
    assert (utc.kind, utc.time_unit, utc.width_chars) == ("pandas_datetime", "ms", 23)


def compound(*fields: tuple[str, str]) -> DtypeInfo:
    return describe_dtype(np.dtype(list(fields)))


def test_table_format_column_dtypes_and_cf_fields() -> None:
    dtype = compound(("when", "<i8"), ("flag", "u1"), ("ts", "<i8"), ("x", "<f8"))
    specs = column_specs(
        dataset_info(dtype),
        {"when_dtype": b"datetime64[us]", "ts_units": "seconds since 2000-01-01", "x_units": "K"},
        {},
    )
    assert [s.kind for s in specs] == ["pandas_datetime", "int", "cf_time", "float"]
    assert specs[0].time_unit == "us"
    assert specs[2].time_axis is not None
    assert specs[2].time_axis.epoch == "2000-01-01 00:00:00"


def test_bitfield8_as_bool() -> None:
    b8 = describe_type(h5t.STD_B8LE)
    assert one(b8, {}).kind == "bitfield"
    assert one(b8, {"CLASS": b"ARRAY"}).kind == "bool"
    assert one(b8, {}, root={"PYTABLES_FORMAT_VERSION": b"2.1"}).kind == "bool"
    assert one(b8, {"CLASS": b"GROUP"}).kind == "bitfield"
    member = describe_dtype(np.dtype([("flag", "u1")]))
    flag = member.fields[0]
    bitfield_member = DtypeInfo(
        hdf5_class="compound",
        size=1,
        short="compound (1 field)",
        long="compound (1 field)",
        numpy=member.numpy,
        read_dtype=member.read_dtype,
        fields=(type(flag)(flag.name, flag.dotted, flag.offset, b8),),
        flat_fields=(type(flag)(flag.name, flag.dotted, flag.offset, b8),),
    )
    (spec,) = column_specs(dataset_info(bitfield_member), {"flag_dtype": b"bool"}, {})
    assert spec.kind == "bool"
    (plain,) = column_specs(dataset_info(bitfield_member), {}, {})
    assert plain.kind == "bitfield"
    assert one(describe_type(h5t.STD_B16LE), {"CLASS": b"ARRAY"}).kind == "bitfield"


def test_time_types_and_pytables_markers() -> None:
    d64 = describe_type(h5t.UNIX_D64LE)
    assert one(d64, {}).kind == "unix_time"
    assert one(d64, {"CLASS": b"TABLE"}).kind == "time64"
    assert one(d64, {}, root={"PYTABLES_FORMAT_VERSION": b"2.1"}).kind == "time64"
    d32 = describe_type(h5t.UNIX_D32BE)
    assert one(d32, {"CLASS": b"TABLE"}).kind == "unix_time"
    tagged = h5t.create(h5t.OPAQUE, 8)
    tagged.set_tag(b"NUMPY:<M8[ms]")
    dt = one(describe_type(tagged), {})
    assert (dt.kind, dt.time_unit, dt.width_chars, dt.type_text) == (
        "datetime64",
        "ms",
        23,
        "datetime (UTC)",
    )


# ---------------------------------------------------------------------------- widths
def enum_type(*labels: str) -> DtypeInfo:
    tid = h5t.enum_create(h5t.STD_I8LE)
    for i, label in enumerate(labels):
        tid.enum_insert(label.encode(), i)
    return describe_type(tid)


@pytest.mark.parametrize(
    ("dtype", "plain", "grouped", "hexa"),
    [
        ("i1", 4, 4, 4),
        ("u1", 3, 3, 4),
        ("i2", 6, 7, 6),
        ("u2", 5, 6, 6),
        ("i4", 11, 14, 10),
        ("u4", 10, 13, 10),
        ("i8", 20, 26, 18),
        ("u8", 20, 26, 18),
    ],
)
def test_int_widths(dtype: str, plain: int, grouped: int, hexa: int) -> None:
    spec = one(describe_dtype(np.dtype(dtype)), {})
    assert spec.width_chars == plain
    assert column_width(spec, int_mode="grouped") == grouped
    assert column_width(spec, int_mode="hex") == hexa


@pytest.mark.parametrize(
    ("dtype", "auto", "sci6"),
    [("f2", 10, 13), ("f4", 19, 13), ("f8", 24, 14)],
)
def test_float_widths(dtype: str, auto: int, sci6: int) -> None:
    spec = one(describe_dtype(np.dtype(dtype)), {})
    assert spec.width_chars == auto
    assert column_width(spec, float_mode="fixed", float_decimals=6) == 16
    assert column_width(spec, float_mode="fixed", float_decimals=17) == 27
    assert column_width(spec, float_mode="scientific", float_decimals=6) == sci6
    complex_spec = one(describe_dtype(np.dtype("c16")), {})
    assert complex_spec.width_chars == 50
    assert column_width(complex_spec, float_mode="fixed", float_decimals=3) == 2 * 13 + 2


def test_other_widths() -> None:
    assert one(describe_type(h5t.STD_B16LE), {}).width_chars == 6
    assert one(describe_dtype(np.dtype("?")), {}).width_chars == 5
    assert one(enum_type("A", "B"), {}).width_chars == 3
    assert one(enum_type("RUNNING_AT_FULL_SPEED"), {}).width_chars == 21
    assert one(enum_type("X" * 40), {}).width_chars == 32
    assert one(describe_dtype(np.dtype("S5")), {}).width_chars == 5
    assert one(describe_dtype(np.dtype("S100")), {}).width_chars == 32
    assert one(describe_dtype(h5py.string_dtype()), {}).width_chars == 24
    assert one(describe_dtype(np.dtype("V24")), {}).width_chars == 36
    assert one(describe_dtype(np.dtype(("<f4", (2, 3)))), {}).width_chars == 32
    assert one(describe_dtype(h5py.vlen_dtype(np.dtype("<i4"))), {}).width_chars == 32
    assert one(describe_type(h5t.STD_REF_OBJ), {}).width_chars == 32
    assert one(describe_type(h5t.STD_REF_DSETREG), {}).width_chars == 32
    assert one(describe_type(h5t.UNIX_D64LE), {}).width_chars == 19
    assert one(describe_type(h5t.UNIX_D64LE), {"CLASS": b"TABLE"}).width_chars == 26
    for unit, width in (("D", 10), ("s", 19), ("ms", 23), ("us", 26), ("ns", 29)):
        tagged = h5t.create(h5t.OPAQUE, 8)
        tagged.set_tag(f"NUMPY:<M8[{unit}]".encode())
        assert one(describe_type(tagged), {}).width_chars == width, unit
    cf_int = one(INT64, {"units": "milliseconds since 2000-01-01"})
    cf_float = one(FLOAT64, {"units": "milliseconds since 2000-01-01"})
    cf_days = one(INT64, {"units": "days since 2000-01-01"})
    assert (cf_int.width_chars, cf_float.width_chars, cf_days.width_chars) == (29, 26, 26)


# ---------------------------------------------------------------------------- pending, unread
def test_pending_conventions_reserve_the_time_width(zoo: LocalH5File, slicer: Slicer) -> None:
    info = slicer.info(zoo, "/netcdf/time")
    attrs, pending = conventions(zoo, info, read_vlen=False)
    assert {"units", "calendar"} <= pending  # variable-length strings in the fixture
    (spec,) = column_specs(info, attrs, {}, pending=pending)
    assert (spec.kind, spec.pending, spec.width_chars) == ("float", True, PENDING_WIDTH_CHARS)
    assert "being read" in spec.tooltip
    full, _ = conventions(zoo, info)
    (ready,) = column_specs(info, full, {})
    assert (ready.kind, ready.pending, ready.width_chars) == ("cf_time", False, 26)
    (degraded,) = column_specs(info, {**attrs, "units": None, "calendar": None}, {})
    assert (degraded.kind, degraded.pending) == ("float", False)
    assert UNREAD_CONVENTION_NOTE in degraded.tooltip


def test_pending_marks_only_the_columns_that_depend_on_it(big: LocalH5File, slicer: Slicer) -> None:
    info = slicer.info(big, "/table")
    attrs, pending = conventions(big, info, read_vlen=False)
    assert pending == {"ts_units"}
    specs = column_specs(info, attrs, {}, pending=pending)
    assert [s.name for s in specs if s.pending] == ["ts"]
    ts = specs[-1]
    assert (ts.kind, ts.width_chars) == ("int", 29)
    assert specs[0].width_chars == 20
    # a pending attribute no column depends on changes nothing
    assert not any(s.pending for s in column_specs(info, attrs, {}, pending=frozenset({"x"})))


def test_pending_on_a_string_dataset_is_ignored() -> None:
    spec = one(describe_dtype(np.dtype("S8")), {}, pending=frozenset({"units", "calendar"}))
    assert not spec.pending
    assert spec.width_chars == 8


def test_times_as_numbers(zoo: LocalH5File, slicer: Slicer) -> None:
    info = slicer.info(zoo, "/netcdf/time")
    attrs, _ = conventions(zoo, info)
    (spec,) = column_specs(info, attrs, {}, numbers_for=frozenset({0}))
    assert (spec.kind, spec.width_chars, spec.type_text) == ("float", 24, "float64")
    assert "Show Times as Numbers" in spec.tooltip
    info = slicer.info(zoo, "/dtypes/datetime64_opaque")
    (raw,) = column_specs(info, {}, {}, numbers_for=frozenset({0}))
    assert (raw.kind, raw.width_chars) == ("int", 20)
    info = slicer.info(zoo, "/dtypes/time_unix_d64")
    (unix,) = column_specs(info, {}, {}, numbers_for=frozenset({0}))
    assert (unix.kind, unix.width_chars) == ("int", 20)
    big = slicer.info(zoo, "/dtypes/compound_refs")
    assert column_specs(big, {}, {}, numbers_for=frozenset({2}))[2].kind == "enum"
    assert {"datetime64", "cf_time", "time64"} <= TIME_KINDS


# ---------------------------------------------------------------------------- headers
def test_compound_names_paths_and_offsets(zoo: LocalH5File, slicer: Slicer) -> None:
    specs = specs_of(zoo, slicer, "/dtypes/compound_nested")
    assert [s.name for s in specs] == [
        "id",
        "pos.x",
        "pos.y",
        "pos.err.sx",
        "pos.err.sy",
        "vals",
        "note",
    ]
    assert specs[3].member_path == ("pos", "err", "sx")
    assert specs[3].member == "pos"
    info = slicer.info(zoo, "/dtypes/compound_nested")
    assert info.dtype_info is not None
    flat = info.dtype_info.flat_fields
    assert [s.name for s in specs] == [f.dotted for f in flat]
    for spec, leaf in zip(specs, flat, strict=True):
        assert f"byte offset {leaf.offset:,}" in spec.tooltip
        assert spec.tooltip.startswith(spec.name)
        assert spec.dtype is leaf.type
    (plain,) = specs_of(zoo, slicer, "/dtypes/float32")
    assert (plain.name, plain.member, plain.member_path) == ("", None, ())
    assert "byte offset" not in plain.tooltip


def test_header_texts_and_tooltips(zoo: LocalH5File, slicer: Slicer) -> None:
    (cf,) = specs_of(zoo, slicer, "/netcdf/time")
    assert cf.type_text == "datetime (UTC)"
    assert "Times: hours since 2000-01-01 00:00:00 (standard calendar), shown in UTC" in cf.tooltip
    (noleap,) = specs_of(zoo, slicer, "/dtypes/time_cf_days_noleap")
    assert "Shown as numbers: calendar 'noleap' is not supported." in noleap.tooltip
    (float80,) = specs_of(zoo, slicer, "/dtypes/float80_raw")
    if X87_NUMPY is None:
        assert "80-bit long double shown as float64" in float80.tooltip.split("\n")
    else:  # Linux x86_64: read as np.longdouble, as it is: no conversion line
        assert float80.tooltip == "long double (16 bytes): 80-bit x87 extended precision"
    (delta,) = specs_of(zoo, slicer, "/dtypes/timedelta64_opaque")
    assert delta.type_text == "timedelta (s)"
    (enum,) = specs_of(zoo, slicer, "/dtypes/enum_u16")
    assert enum.labels == {0: "IDLE", 1000: "RUNNING_AT_FULL_SPEED", 65535: "MAX"}
    wide = specs_of(zoo, slicer, "/dtypes/compound_wide")
    assert len(wide) == 2340
    assert all(len(s.tooltip.split("\n")) <= 25 for s in wide[:5])


def test_long_type_descriptions_are_cut_at_20_lines() -> None:
    nested = describe_dtype(np.dtype([("a", [(f"m{i}", "<i4") for i in range(30)])]))
    tall = DtypeInfo(
        hdf5_class="array",
        size=4,
        short="int32[1]",
        long="\n".join(f"line {i}" for i in range(30)),
        numpy=np.dtype(("<i4", (1,))),
        read_dtype=np.dtype(("<i4", (1,))),
    )
    spec = one(tall, {})
    lines = spec.tooltip.split("\n")
    assert lines[:20] == [f"line {i}" for i in range(20)]
    assert lines[20] == "… 10 more lines"
    assert len(column_specs(dataset_info(nested), {}, {})) == 30


def test_scale_spec(zoo: LocalH5File, slicer: Slicer) -> None:
    for path, kind in (("/netcdf/time", "cf_time"), ("/netcdf/lat", "float")):
        info = slicer.info(zoo, path)
        attrs, _ = conventions(zoo, info)
        assert scale_spec(info, attrs).kind == kind


def test_fill_values(zoo: LocalH5File, slicer: Slicer) -> None:
    (temperature,) = specs_of(zoo, slicer, "/netcdf/temperature")
    assert temperature.fill_values == (-999.0,)
    assert temperature.fill_names == ("_FillValue",)
    assert "Fill value (_FillValue): -999.0" in temperature.tooltip
    ints = one(
        describe_dtype(np.dtype("<i2")),
        {"_FillValue": np.float32(-999.5), "missing_value": np.array([-1, 7, 70000])},
    )
    assert ints.fill_values == (-1, 7)  # -999.5 and 70000 do not survive the cast
    assert ints.fill_names == ("missing_value", "missing_value")
    assert one(describe_dtype(np.dtype("S4")), {"_FillValue": b"x"}).fill_values == ()
    assert one(FLOAT64, {"_FillValue": "nan"}).fill_values == ()


# ---------------------------------------------------------------------------- misc
def test_convention_names(zoo: LocalH5File, slicer: Slicer) -> None:
    table = describe_dtype(np.dtype([("ts", "<i8"), ("flag", "u1")]))
    names = [
        "ts_units",
        "ts_calendar",
        "flag_dtype",
        "flag_kind",
        "other_units",
        "units",
        "long_name",
        "CLASS",
        "TITLE",
        "x_dtype",
    ]
    assert convention_names(dataset_info(table), names) == {
        "ts_units",
        "ts_calendar",
        "flag_dtype",
        "flag_kind",
        "units",
        "CLASS",
        "TITLE",
    }
    # flag_dtype is a CONVENTION_NAMES entry on its own (pandas' bool marker)
    assert convention_names(dataset_info(FLOAT64), names) == {
        "units",
        "CLASS",
        "TITLE",
        "flag_dtype",
    }
    assert CONVENTION_SUFFIXES == ("_units", "_calendar", "_dtype", "_kind")
    info = slicer.info(zoo, "/netcdf/temperature")
    attrs = [a.name for a in list_attrs(zoo, "/netcdf/temperature", read_vlen=False)]
    # Milestone 5b: CF ``coordinates`` is a convention (auxiliary row coordinates, 3.6.5)
    assert convention_names(info, attrs) == {"_FillValue", "units", "coordinates"}


def test_specs_are_hashable_and_picklable(zoo: LocalH5File, slicer: Slicer) -> None:
    for path in ("/dtypes/compound_refs", "/netcdf/time", "/netcdf/temperature"):
        for spec in specs_of(zoo, slicer, path):
            assert pickle.loads(pickle.dumps(spec)) == spec  # noqa: S301  (our own bytes)
            hash(spec)
    labels = Labels([(1, "A"), (2, "B")])
    assert labels.get_label(1) == "A"
    assert labels.get_label(3) is None
    assert labels == {1: "A", 2: "B"}
    assert labels != 5
    assert hash(labels) == hash(Labels([(2, "B"), (1, "A")]))
    assert "Labels(" in repr(labels)
    assert len(labels) == 2


def test_non_datasets_are_refused() -> None:
    group = NodeInfo(path="/g", name="g", kind=NodeKind.GROUP)
    with pytest.raises(ValueError, match="not a dataset"):
        column_specs(group, {}, {})


def test_unsupported_and_unknown_types() -> None:
    unreadable = DtypeInfo(
        hdf5_class="reference",
        size=64,
        short="reference (64 bytes)",
        long="reference (64 bytes)",
        numpy=None,
        read_dtype=None,
        unsupported_reason="h5py cannot read this reference.",
    )
    spec = one(unreadable, {})
    assert (spec.kind, spec.width_chars) == ("unsupported", 12)
    assert "h5py cannot read this reference." in spec.tooltip


def test_the_2340_field_specs_are_cheap(zoo: LocalH5File, slicer: Slicer) -> None:
    info = slicer.info(zoo, "/dtypes/compound_wide")
    column_specs(info, {}, {})  # warm-up
    times = []
    for _ in range(5):
        start = time.perf_counter()
        specs = column_specs(info, {}, {})
        times.append((time.perf_counter() - start) * 1e3)
    assert len(specs) == 2340
    assert statistics.median(times) <= ui_limit(10), times


# ---------------------------------------------------------------------------- 5b: array elements
BLOCKS_TABLE = "/variants/blocks_table/table"


def blocks_specs(
    store: LocalH5File, slicer: Slicer
) -> tuple[dict[str, ColumnSpec], dict[str, object]]:
    info = slicer.info(store, BLOCKS_TABLE)
    attrs, pending = conventions(store, info)
    assert pending == frozenset()
    specs = column_specs(info, attrs, root_conventions(store))
    return {s.name: s for s in specs}, attrs


def test_element_spec_matrix_on_blocks_table(store: LocalH5File, slicer: Slicer) -> None:
    """Every ``values_block_K`` element of ``/variants/blocks_table/table`` as a scalar column:
    float, int and float32 elements are numbers; ``values_block_3_dtype`` / ``_4_dtype`` make
    the int64 elements pandas times in ``us``; the bytes element is text (4.6 then says so)."""
    specs, attrs = blocks_specs(store, slicer)
    expected = {
        ("values_block_0", 0): ("int", None, "int64"),
        ("values_block_1", 0): ("float", None, "float64"),
        ("values_block_1", 1): ("float", None, "float64"),
        ("values_block_2", 0): ("float", None, "float32"),
        ("values_block_3", 0): ("pandas_datetime", "us", "datetime (UTC)"),
        ("values_block_4", 0): ("pandas_timedelta", "us", "timedelta (us)"),
        ("values_block_5", 0): ("text", None, "string[4] (ascii)"),
    }
    for (member, i), (kind, unit, type_text) in expected.items():
        array = specs[member]
        assert array.kind == "array"
        got = element_spec(array, i, attrs)
        assert got is not None, member
        assert (got.kind, got.time_unit) == (kind, unit), member
        assert got.type_text == type_text, member
        assert got.name == f"{member}[{i}]"
        assert (got.member, got.member_path, got.index) == (member, (member,), array.index)
        assert f"element {i} of {member}" in got.tooltip
        assert "byte offset" not in got.tooltip
        assert (plottable(got) is None) == (kind != "text"), member
    with pytest.raises(ValueError, match="outside the 2 elements"):
        element_spec(specs["values_block_1"], 2, attrs)
    with pytest.raises(ValueError, match="outside"):
        element_spec(specs["values_block_1"], -1, attrs)
    with pytest.raises(TypeError):
        element_spec(specs["values_block_1"], True, attrs)
    assert element_spec(specs["index"], 0, attrs) is None  # not an array member
    # without the attributes an int64 element is a number; shown as numbers on request
    plain = element_spec(specs["values_block_3"], 0, {})
    assert plain is not None
    assert plain.kind == "int"
    numbers = element_spec(specs["values_block_3"], 0, attrs, numbers=True)
    assert numbers is not None
    assert numbers.kind == "int"
    assert numbers.time_unit == "us"
    unread = element_spec(specs["values_block_3"], 0, {"values_block_3_dtype": None})
    assert unread is not None
    assert unread.kind == "int"
    assert UNREAD_CONVENTION_NOTE in unread.tooltip
    b2 = element_spec(specs["values_block_1"], 1, attrs)
    assert pickle.loads(pickle.dumps(b2)) == b2  # noqa: S301  (our own bytes)


def test_element_spec_of_synthetic_arrays() -> None:
    """A bool element (``<member>_dtype = bool`` on 8-bit integers), a float32 element of a
    big-endian array, and the arrays whose elements are not values: a nested array, a 2-D
    array, an array of compounds, a member that is no array."""
    dtype = describe_dtype(
        np.dtype(
            [
                ("flags", "u1", (3,)),
                ("be", ">f4", (2,)),
                ("grid", "<f8", (2, 3)),
                ("pairs", [("a", "<i4"), ("b", "<i4")], (2,)),
                ("x", "<f8"),
            ]
        )
    )
    specs = {s.member: s for s in column_specs(dataset_info(dtype), {}, {})}
    flags = element_spec(specs["flags"], 2, {"flags_dtype": b"bool"})
    assert flags is not None
    assert (flags.kind, flags.width_chars, flags.name) == ("bool", 5, "flags[2]")
    assert plottable(flags) is None
    as_int = element_spec(specs["flags"], 2, {})
    assert as_int is not None
    assert as_int.kind == "int"
    be = element_spec(specs["be"], 1, {})
    assert be is not None
    assert be.kind == "float"
    assert be.dtype.byte_order == "big"
    assert element_spec(specs["grid"], 0, {}) is None  # a 2-D array member
    assert element_spec(specs["x"], 0, {}) is None  # not an array
    pairs = [s for s in column_specs(dataset_info(dtype), {}, {}) if s.member == "pairs"]
    assert all(element_spec(s, 0, {}) is None for s in pairs if s.kind == "array")


def test_array_members_depend_on_their_dtype_attribute() -> None:
    """A top-level array member of numbers waits for (and notes) ``<member>_dtype``, which
    types its elements (``convention_names`` already lists it)."""
    dtype = describe_dtype(np.dtype([("index", "<i8"), ("values_block_0", "<i8", (2,))]))
    info = dataset_info(dtype)
    assert "values_block_0_dtype" in convention_names(info, ("values_block_0_dtype",))
    pending = column_specs(info, {}, {}, pending=frozenset({"values_block_0_dtype"}))
    assert [s.pending for s in pending] == [False, True]
    unread = column_specs(info, {"values_block_0_dtype": None}, {})
    assert UNREAD_CONVENTION_NOTE in unread[1].tooltip
    assert UNREAD_CONVENTION_NOTE not in unread[0].tooltip


def test_index_kind_types_the_index_of_a_pandas_table(store: LocalH5File, slicer: Slicer) -> None:
    """``index_kind = datetime64[us]`` (pandas ``table`` format) makes the ``index`` member a
    pandas time in ``us``, as ``<member>_dtype`` does; ``integer`` leaves it an int; only the
    member named ``index`` reads it."""
    specs, _attrs = blocks_specs(store, slicer)
    index = specs["index"]
    assert (index.kind, index.time_unit, index.width_chars) == ("pandas_datetime", "us", 26)
    assert "pandas index_kind" in index.tooltip
    assert index.time_note == "pandas datetime64[us], time zone not stored outside the pickle"
    table = slicer.info(store, "/table/table")
    attrs, _ = conventions(store, table)
    by_name = {s.name: s for s in column_specs(table, attrs, root_conventions(store))}
    assert by_name["index"].kind == "int"  # index_kind = integer
    dtype = compound(("index", "<i8"), ("other", "<i8"))
    synthetic = column_specs(
        dataset_info(dtype), {"index_kind": b"timedelta64[ns]", "other_kind": b"x"}, {}
    )
    assert [s.kind for s in synthetic] == ["pandas_timedelta", "int"]
    first = column_specs(
        dataset_info(dtype), {"index_kind": b"datetime64[ns]", "index_dtype": b"int64"}, {}
    )
    assert first[0].kind == "pandas_datetime"  # a non-time _dtype does not hide index_kind
    pending = column_specs(dataset_info(dtype), {}, {}, pending=frozenset({"index_kind"}))
    assert pending[0].pending
    numbers = column_specs(
        dataset_info(dtype), {"index_kind": b"datetime64[ns]"}, {}, numbers_for=frozenset({0})
    )
    assert numbers[0].kind == "int"

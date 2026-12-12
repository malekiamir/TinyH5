"""nodeinfo: NodeInfo snapshots, link classification, paging, attributes and chunk counts on
small HDF5 files built in tmp_path. nodeinfo reads no dataset values (the read guard counts
stay at zero); the only values read come through the Slicer, to check what a virtual dataset
with a missing source warns about. Attribute values are compared with the arrays that were
written.
"""

from __future__ import annotations

import gc
import os
import pickle
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5d, h5f, h5g, h5p, h5s, h5t

from tests import guard
from tinyh5.core import nodeinfo as ni
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.dtypes import describe_dtype
from tinyh5.core.errors import (
    BrokenLinkError,
    BudgetExceededError,
    CorruptFileError,
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    TinyH5Error,
    UnsupportedDtypeError,
)
from tinyh5.core.filehandle import LocalH5File, rdcc_params
from tinyh5.core.filters import FilterInfo
from tinyh5.core.nodeinfo import (
    AttrInfo,
    ChildLink,
    ExternalFile,
    FillInfo,
    Layout,
    LinkTarget,
    NodeInfo,
    NodeKind,
    ObjectAddress,
    ScaleRef,
    VirtualSource,
    child_links,
    child_names,
    count_allocated_chunks,
    count_children,
    inspect_node,
    list_attrs,
    normalize_path,
    read_attr,
)
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import KiB, MiB

WINDOWS = sys.platform == "win32"
OBJ_TYPES = h5f.OBJ_DATASET | h5f.OBJ_GROUP | h5f.OBJ_DATATYPE | h5f.OBJ_ATTR
X87_1_5 = (0xC000000000000000).to_bytes(8, "little") + (16383).to_bytes(2, "little") + bytes(6)
LONG_TEXT = "x" * 100_000
ATTR_ARRAY = np.arange(12, dtype="<i4").reshape(3, 4)
BIG_ATTR = np.arange(20_000, dtype="<f8")  # 160 KB: over the 64 KiB listing limit


# ------------------------------------------------------------------------------ file builder
def _x87_type() -> Any:
    tid = h5t.IEEE_F64LE.copy()
    tid.set_size(16)
    tid.set_precision(80)
    tid.set_fields(79, 64, 15, 0, 64)
    tid.set_ebias(16383)
    tid.set_norm(h5t.NORM_NONE)
    return tid


def _raw_attr(obj: Any, name: bytes, tid: Any, raw: bytes, shape: tuple[int, ...] = ()) -> None:
    space = h5s.create(h5s.SCALAR) if shape == () else h5s.create_simple(shape)
    aid = h5py.h5a.create(obj.id, name, tid, space)
    aid.write(np.frombuffer(raw, dtype=f"V{tid.get_size()}").reshape(shape).copy(), mtype=tid)
    aid.close()


def _build_attrs(f: h5py.File) -> None:
    g = f.create_group("attrs")
    a = g.attrs
    a["int"] = np.int32(-7)
    a["uint64"] = np.uint64(2**64 - 1)
    a["float"] = np.float64(0.25)
    a["be"] = np.array(3, dtype=">i4")
    a["bool"] = np.bool_(True)
    a["complex"] = np.complex64(1 + 2j)
    a["array"] = ATTR_ARRAY
    a["fixed"] = np.bytes_(b"fixed")
    a["vlen"] = "héllo"
    a["vlen_array"] = np.array(["a", "bé", ""], dtype=h5py.string_dtype())
    a["empty"] = h5py.Empty("f4")
    a["zero_length"] = np.zeros((0,), dtype="<i4")
    a["big"] = BIG_ATTR
    a["long_text"] = LONG_TEXT
    a["compound"] = np.array((1, 2.5), dtype=[("a", "<i4"), ("b", "<f8")])
    a.create("subarray", np.zeros((2, 3), "<f4"), dtype=np.dtype(("<f4", (3,))))
    a["vlen_int"] = np.array(
        [np.array([1, 2], "<i4"), np.array([], "<i4")], dtype=h5py.vlen_dtype("<i4")
    )
    a["ref"] = f["/"].ref
    _raw_attr(g, b"time", h5t.UNIX_D64LE.copy(), (5).to_bytes(8, "little"))
    opaque = h5t.create(h5t.OPAQUE, 4)
    opaque.set_tag(b"tinyh5:test")
    _raw_attr(g, b"opaque", opaque, b"abcdefgh", (2,))
    _raw_attr(g, b"x87", _x87_type(), X87_1_5)
    g.attrs[b"bad\xfename"] = np.int8(1)
    ordered = f.create_group("attrs_ordered", track_order=True)
    for i, name in enumerate(("zeta", "alpha", "mu")):
        ordered.attrs[name] = i
    many = f.create_group("attrs_many")
    for i in range(50):
        many.attrs[f"a{i:02d}"] = i
    dt = f.create_group("attrs_dt")
    dt["t"] = np.dtype("<i2")
    dt["t"].attrs["note"] = "on a named datatype"


def _build_datasets(f: h5py.File) -> None:
    d = f.create_group("data")
    d.create_dataset("f4_2d", data=np.zeros((4, 6), dtype="<f4"))
    d["f4_2d"].attrs["units"] = "m"
    ch = d.create_dataset(
        "chunked",
        shape=(100, 200),
        maxshape=(None, 200),
        dtype="<i2",
        chunks=(10, 20),
        shuffle=True,
        compression="gzip",
        compression_opts=4,
        fletcher32=True,
        fillvalue=7,
    )
    ch[0:10, 0:20] = 1  # one chunk written
    d.create_dataset("chunked_big", shape=(4096, 4096), dtype="<f8", chunks=(512, 512))
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_layout(h5d.COMPACT)
    h5d.create(d.id, b"compact", h5t.STD_I32LE, h5s.create_simple((2, 3)), dcpl=dcpl)
    d.create_dataset("be", data=np.arange(3, dtype=">i4"))
    d.create_dataset("scalar", data=np.float64(2.5))
    d.create_dataset("null", data=h5py.Empty("<f4"))
    d.create_dataset("zero", shape=(0,), dtype="<f8")
    d.create_dataset("zero_unlimited", shape=(0, 3), maxshape=(None, 3), dtype="<i4")
    d.create_dataset("vlen_str", shape=(3,), dtype=h5py.string_dtype(), fillvalue="hello")
    d.create_dataset("compound", shape=(5,), dtype=[("a", "<i4"), ("b", "<f8"), ("c", "S4")])
    h5d.create(d.id, b"time", h5t.UNIX_D64LE, h5s.create_simple((3,)))
    early = h5p.create(h5p.DATASET_CREATE)
    early.set_alloc_time(h5d.ALLOC_TIME_EARLY)
    early.set_fill_time(h5d.FILL_TIME_ALLOC)
    h5d.create(d.id, b"early", h5t.IEEE_F32LE, h5s.create_simple((8,)), dcpl=early)
    d.create_dataset("huge_rows", shape=(10**10, 7), dtype="<f8", chunks=(65536, 7))
    d[b"bad\xffname"] = np.int8(1)
    segments = [("raw.bin", 0, 20), ("gone.bin", 8, 20)]
    d.create_dataset("raw", shape=(10,), dtype="<i4", external=segments)


def _build_dims(f: h5py.File) -> None:
    g = f.create_group("dims")
    x = g.create_dataset("x", data=np.arange(4, dtype="<f4"))
    x.make_scale("x axis")
    y = g.create_dataset("y", data=np.arange(6, dtype="<f4"))
    y.make_scale()
    data = g.create_dataset("data", data=np.zeros((4, 6), dtype="<f4"))
    data.dims[0].attach_scale(x)
    data.dims[1].attach_scale(y)
    data.dims[0].label = "rows"
    half = g.create_dataset("half", data=np.zeros((4, 5), dtype="<f4"))
    half.dims[0].attach_scale(x)
    half.attrs["note"] = "dimension 1 has no scale"


def _build_vds(f: h5py.File, root: Path) -> None:
    for i in range(2):
        with h5py.File(root / f"src_{i}.h5", "w") as src:
            src["data"] = np.arange(3, dtype="<f4") + i
    with h5py.File(root / "series_0.h5", "w") as src:
        src["data"] = np.arange(3, dtype="<f4")
    f.create_dataset("local", data=np.arange(3, dtype="<f4"))
    layout = h5py.VirtualLayout(shape=(5, 3), dtype="<f4")
    layout[0] = h5py.VirtualSource("src_0.h5", "data", shape=(3,))
    layout[1] = h5py.VirtualSource("src_1.h5", "data", shape=(3,))
    layout[2] = h5py.VirtualSource(".", "/local", shape=(3,))
    layout[3] = h5py.VirtualSource(str(root / "src_0.h5"), "data", shape=(3,))
    layout[4] = h5py.VirtualSource("gone.h5", "data", shape=(3,))
    f.create_virtual_dataset("vds", layout, fillvalue=-1.0)
    vspace = h5s.create_simple((0,), (h5s.UNLIMITED,))
    vspace.select_hyperslab((0,), (h5s.UNLIMITED,), stride=(3,), block=(3,))
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_virtual(vspace, b"series_%b.h5", b"data", h5s.create_simple((3,)))
    space = h5s.create_simple((0,), (h5s.UNLIMITED,))
    h5d.create(f.id, b"vds_pattern", h5t.IEEE_F32LE, space, dcpl=dcpl)


def _build_links(f: h5py.File, root: Path) -> None:
    with h5py.File(root / "other.h5", "w") as other:
        other["x"] = np.arange(5, dtype="<i8")
        other.create_group("grp")
    (root / "junk.h5").write_bytes(b"not an HDF5 file " * 64)
    g = f.create_group("links")
    g["soft"] = h5py.SoftLink("/data/f4_2d")
    g["soft_group"] = h5py.SoftLink("/data")
    g["soft_relative"] = h5py.SoftLink("hard")
    g["broken"] = h5py.SoftLink("/nope")
    g["loop_a"] = h5py.SoftLink("/links/loop_b")
    g["loop_b"] = h5py.SoftLink("/links/loop_a")
    g["ext"] = h5py.ExternalLink("other.h5", "/x")
    g["ext_group"] = h5py.ExternalLink("other.h5", "/grp")
    g["ext_missing_file"] = h5py.ExternalLink("no_such_file.h5", "/x")
    g["ext_missing_obj"] = h5py.ExternalLink("other.h5", "/nope")
    g["ext_not_h5"] = h5py.ExternalLink("junk.h5", "/x")
    g["hard"] = f["/data/f4_2d"]
    types = f.create_group("types")
    types["t"] = np.dtype([("id", "<i4"), ("v", "<f8")])
    types.create_dataset("uses", shape=(2,), dtype=types["t"])


def _build_groups(f: h5py.File) -> None:
    ordered = f.create_group("ordered", track_order=True)
    for name in ("z", "a", "m"):
        ordered.create_group(name)
    gcpl = h5p.create(h5p.GROUP_CREATE)
    gcpl.set_link_creation_order(h5p.CRT_ORDER_TRACKED)
    tracked = h5g.create(f.id, b"tracked_only", gcpl=gcpl)
    for raw in (b"z", b"a"):
        h5g.create(tracked, raw)
    paged = f.create_group("paged")
    for i in range(25):
        paged.create_group(f"g{i:02d}")
    f.create_group("empty")


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("nodeinfo")
    (root / "raw.bin").write_bytes(bytes(64))
    path = root / "sample.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["title"] = "sample"
        _build_datasets(f)
        _build_attrs(f)
        _build_dims(f)
        _build_vds(f, root)
        _build_links(f, root)
        _build_groups(f)
    return path


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture
def handle(sample: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with LocalH5File(sample, budget) as h:
        yield h


def _open_objects() -> tuple[int, int]:
    """Open HDF5 objects and files in the whole process (unreferenced h5py ids collected)."""
    gc.collect()
    return (
        int(h5f.get_obj_count(h5f.OBJ_ALL, OBJ_TYPES)),
        int(h5f.get_obj_count(h5f.OBJ_ALL, h5f.OBJ_FILE)),
    )


# ------------------------------------------------------------------------------ paths
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "/"),
        ("/", "/"),
        ("//", "/"),
        ("a", "/a"),
        ("a/b", "/a/b"),
        ("/a/b/", "/a/b"),
        ("//a///b//", "/a/b"),
        ("/a/./b/.", "/a/b"),
        (".", "/"),
        ("/..", "/.."),
        ("a\\b", "/a\\b"),
        (" a /b ", "/ a /b "),
        ("日本/語", "/日本/語"),
    ],
)
def test_normalize_path(raw: str, expected: str) -> None:
    assert normalize_path(raw) == expected


def test_normalize_path_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        normalize_path(b"/a")  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ objects
def test_root(handle: LocalH5File) -> None:
    info = inspect_node(handle, "")
    assert (info.path, info.name, info.kind) == ("/", "/", NodeKind.GROUP)
    assert info.child_count is None
    assert info.badge == "group"
    assert info.index_type == "name"
    assert info.num_attrs == 1
    assert info.address is not None
    counted = inspect_node(handle, "/", count_children=True)
    assert counted.child_count == count_children(handle, "/")
    assert counted.badge == f"{counted.child_count} items"
    assert counted.is_group
    assert not counted.is_dataset


def test_contiguous_dataset(handle: LocalH5File) -> None:
    info = inspect_node(handle, "data/f4_2d/")
    assert info.path == "/data/f4_2d"
    assert info.name == "f4_2d"
    assert info.kind is NodeKind.DATASET
    assert info.object_kind is NodeKind.DATASET
    assert (info.shape, info.maxshape) == ((4, 6), (4, 6))
    assert info.layout is Layout.CONTIGUOUS
    assert info.chunks is None
    assert info.chunk_bytes is None
    assert info.filters == ()
    assert info.storage_bytes == 96
    assert (info.size, info.itemsize, info.logical_bytes, info.ndim) == (24, 4, 96, 2)
    assert info.dtype == np.dtype("<f4")
    assert info.dtype_info is not None
    assert info.dtype_info.short == "float32"
    assert info.compression_ratio is None
    assert info.badge == "float32 · 4×6"
    assert info.num_attrs == 1
    assert info.fill == FillInfo("default", 0.0, "ifset", "late")
    assert (info.dim_scales, info.dim_labels, info.is_scale) == ((), (), False)
    assert not info.is_virtual
    assert info.child_count is None
    assert info.index_type is None


def test_chunked_dataset(handle: LocalH5File) -> None:
    info = inspect_node(handle, "/data/chunked")
    assert info.layout is Layout.CHUNKED
    assert info.chunks == (10, 20)
    assert info.chunk_bytes == 400
    assert info.maxshape == (None, 200)
    assert [f.id for f in info.filters] == [2, 1, 3]
    assert all(f.available for f in info.filters)
    assert info.unavailable_filters == ()
    assert info.fill is not None
    assert info.fill.status == "user"
    assert info.fill.value == 7
    assert type(info.fill.value) is int
    assert info.fill.alloc_time == "incr"
    assert 0 < info.storage_bytes < 400
    ratio = info.compression_ratio
    assert ratio is not None
    assert ratio == pytest.approx(info.logical_bytes / info.storage_bytes)
    assert count_allocated_chunks(handle, "/data/chunked") == 1


def test_compact_scalar_null_zero(handle: LocalH5File) -> None:
    compact = inspect_node(handle, "/data/compact")
    assert compact.layout is Layout.COMPACT
    assert compact.shape == (2, 3)
    assert count_allocated_chunks(handle, "/data/compact") == 0

    scalar = inspect_node(handle, "/data/scalar")
    assert (scalar.shape, scalar.maxshape) == ((), ())
    assert scalar.is_scalar
    assert (scalar.size, scalar.ndim, scalar.logical_bytes) == (1, 0, 8)
    assert scalar.badge == "float64 · scalar"

    null = inspect_node(handle, "/data/null")
    assert null.is_empty
    assert (null.shape, null.maxshape) == (None, None)
    assert (null.size, null.ndim, null.logical_bytes) == (0, 0, 0)
    assert not null.is_scalar
    assert null.badge == "float32 · empty"

    zero = inspect_node(handle, "/data/zero")
    assert (zero.shape, zero.size, zero.is_empty) == ((0,), 0, False)
    assert zero.badge == "float64 · 0"
    unlimited = inspect_node(handle, "/data/zero_unlimited")
    assert unlimited.maxshape == (None, 3)
    assert unlimited.chunks is not None
    assert count_allocated_chunks(handle, "/data/zero_unlimited") == 0


def test_byte_order_strings_compound_time(handle: LocalH5File) -> None:
    be = inspect_node(handle, "/data/be")
    assert be.dtype_info is not None
    assert be.dtype_info.byte_order == "big"
    assert be.badge == "int32 (big-endian) · 3"
    assert be.fill is not None
    assert be.fill.value == 0

    vlen = inspect_node(handle, "/data/vlen_str")
    assert vlen.fill is not None
    assert (vlen.fill.status, vlen.fill.value) == ("user", b"hello")

    compound = inspect_node(handle, "/data/compound")
    assert compound.badge == "5 rows · 3 fields"

    time = inspect_node(handle, "/data/time")  # HDF5 TIME: described, never raises
    assert time.dtype_info is not None
    assert time.dtype_info.hdf5_class == "time"
    assert time.dtype is None
    assert time.fill is not None
    assert time.fill.status == "default"
    assert bytes(time.fill.value) == bytes(8)  # zeros in the raw V8 read dtype
    assert time.badge == "time (8 bytes) · 3"


def test_alloc_and_fill_times(handle: LocalH5File) -> None:
    info = inspect_node(handle, "/data/early")
    assert info.fill is not None
    assert (info.fill.alloc_time, info.fill.fill_time) == ("early", "alloc")
    assert info.storage_bytes == 32  # allocated at creation


def test_huge_shape_is_exact(handle: LocalH5File) -> None:
    info = inspect_node(handle, "/data/huge_rows")
    assert info.shape == (10**10, 7)
    assert info.size == 7 * 10**10
    assert info.logical_bytes == 8 * 7 * 10**10
    assert info.storage_bytes == 0
    assert info.compression_ratio is None
    assert info.badge == "float64 · 10000000000×7"
    assert count_allocated_chunks(handle, "/data/huge_rows") == 0


def test_external_raw_files(handle: LocalH5File) -> None:
    info = inspect_node(handle, "/data/raw")
    assert info.layout is Layout.CONTIGUOUS
    assert info.external_files == (
        ExternalFile("raw.bin", 0, 20, True),
        ExternalFile("gone.bin", 8, 20, False),
    )


def test_external_raw_while_pooled(handle: LocalH5File) -> None:
    """The pool opens external-storage datasets with the ${ORIGIN} efile prefix; metadata opens
    still work (h5() closes them, and an open held elsewhere is retried with that prefix)."""
    handle.dataset_for_read("/data/raw")
    assert inspect_node(handle, "/data/raw").external_files[0].exists
    dapl = h5p.create(h5p.DATASET_ACCESS)
    dapl.set_efile_prefix(b"${ORIGIN}")
    held = h5d.open(handle.h5().id, b"/data/raw", dapl)
    try:
        info = inspect_node(handle, "/data/raw")
    finally:
        held.close()
    assert info.shape == (10,)


def test_dimension_scales_and_labels(handle: LocalH5File) -> None:
    data = inspect_node(handle, "/dims/data")
    assert data.dim_scales == (
        (ScaleRef("x axis", "/dims/x"),),
        (ScaleRef("y", "/dims/y"),),  # no NAME: the last path component
    )
    assert data.dim_labels == ("rows", "")
    assert not data.is_scale
    assert inspect_node(handle, "/dims/x").is_scale
    assert inspect_node(handle, "/dims/y").is_scale
    half = inspect_node(handle, "/dims/half")
    assert half.dim_scales == ((ScaleRef("x axis", "/dims/x"),), ())
    assert half.dim_labels == ()


def _class_attr(obj: Any, value: bytes, *, pad: int = h5t.STR_NULLTERM, shape: Any = ()) -> None:
    """A fixed-length ASCII ``CLASS`` attribute, as the HDF5 Image and Dimension Scale specs
    (and PyTables) write it."""
    tid = h5t.C_S1.copy()
    tid.set_size(len(value) + 1)
    tid.set_strpad(pad)
    space = h5s.create(h5s.SCALAR) if shape == () else h5s.create_simple(shape)
    aid = h5py.h5a.create(obj.id, b"CLASS", tid, space)
    aid.write(np.full(shape, value, dtype=f"S{len(value) + 1}"), mtype=tid)
    aid.close()


def test_class_attributes_leak_nothing(tmp_path: Path, budget: MemoryBudget) -> None:
    """HDF5 2.0's H5DSis_scale left the CLASS attribute and its type open for every dataset
    whose CLASS is not DIMENSION_SCALE (HDF5 images, every PyTables and pandas node)."""
    path = tmp_path / "classes.h5"
    with h5py.File(path, "w") as f:
        for name in ("image", "table", "one_element", "vlen", "long", "empty", "number"):
            f.create_dataset(name, data=np.zeros((2, 3), "u1"))
        scale = f.create_dataset("scale", data=np.arange(2.0))
        scale.make_scale("rows")
        f["image"].dims[0].attach_scale(scale)  # before CLASS: H5DSattach_scale checks it
        _class_attr(f["image"], b"IMAGE")
        _class_attr(f["table"], b"TABLE", pad=h5t.STR_NULLPAD)
        _class_attr(f["one_element"], b"DIMENSION_SCALE", shape=(1,))
        f["vlen"].attrs["CLASS"] = "DIMENSION_SCALE"  # h5py writes str as a vlen string
        _class_attr(f["long"], b"DIMENSION_SCALE" + b"x" * 100)
        f["empty"].attrs["CLASS"] = h5py.Empty("S16")
        f["number"].attrs["CLASS"] = np.int32(7)
    expected = {
        "image": False,
        "table": False,
        "one_element": True,
        "vlen": False,
        "long": False,
        "empty": False,
        "number": False,
        "scale": True,
    }
    unopened = _open_objects()
    with LocalH5File(path, budget) as h:
        assert {name: inspect_node(h, f"/{name}").is_scale for name in expected} == expected
        image = inspect_node(h, "/image")
        assert image.dim_scales == ((ScaleRef("rows", "/scale"),), ())
        before = _open_objects()
        for _ in range(50):
            for name in expected:
                inspect_node(h, f"/{name}")
        assert _open_objects() == before
    assert _open_objects() == unopened  # leaked datatypes outlived the file


def test_virtual_sources(handle: LocalH5File, sample: Path) -> None:
    info = inspect_node(handle, "/vds")
    assert info.is_virtual
    assert info.layout is Layout.VIRTUAL
    assert info.storage_bytes == 0
    assert info.fill is not None
    assert info.fill.value == -1.0
    assert info.virtual_sources == (
        VirtualSource("src_0.h5", "data", True, False),
        VirtualSource("src_1.h5", "data", True, False),
        VirtualSource(".", "/local", True, False),
        VirtualSource(str(sample.parent / "src_0.h5"), "data", True, False),
        VirtualSource("gone.h5", "data", False, False),
    )
    assert info.missing_sources == 1
    assert (info.virtual_mappings, info.cwd_sources, info.unchecked_sources) == (5, 0, 0)
    assert not info.virtual_sources_truncated


def test_virtual_sources_resolve_next_to_the_file(
    handle: LocalH5File, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # relative source names must not resolve against the cwd
    assert inspect_node(handle, "/vds").missing_sources == 1
    pattern = inspect_node(handle, "/vds_pattern")
    assert pattern.virtual_sources == (VirtualSource("series_%b.h5", "data", None, True),)
    assert (pattern.missing_sources, pattern.unchecked_sources) == (0, 1)
    assert pattern.shape == (3,)  # series_0.h5 found next to the file
    assert pattern.maxshape == (None,)


def test_virtual_sources_cap(
    handle: LocalH5File, monkeypatch: pytest.MonkeyPatch, budget: MemoryBudget
) -> None:
    """Only the first mappings are listed, but every source file is checked: gone.h5 is the
    fifth mapping, and its part still warns when read. Files past the checking cap count as
    unchecked."""
    monkeypatch.setattr(ni, "MAX_VIRTUAL_SOURCES", 2)
    info = inspect_node(handle, "/vds")
    assert [s.filename for s in info.virtual_sources] == ["src_0.h5", "src_1.h5"]
    assert info.virtual_sources_truncated
    assert (info.virtual_mappings, info.missing_sources) == (5, 1)
    slicer = Slicer(budget)
    try:
        with slicer.read(handle, ReadRequest("/vds", (4,))) as gone:
            assert gone.array.tolist() == [-1.0] * 3
            assert any("missing" in warning for warning in gone.warnings)
    finally:
        slicer.cache.close()
    monkeypatch.setattr(ni, "MAX_CHECKED_SOURCE_FILES", 1)  # src_0.h5 only
    capped = inspect_node(handle, "/vds")
    assert [s.exists for s in capped.virtual_sources] == [True, None]
    assert (capped.missing_sources, capped.unchecked_sources) == (0, 3)


def test_every_mapping_is_checked(tmp_path: Path, budget: MemoryBudget) -> None:
    """1,100 mappings, 1,024 listed: the deleted source of mapping 1,050 is still counted."""
    for name in ("a.h5", "b.h5"):
        with h5py.File(tmp_path / name, "w") as src:
            src["d"] = np.arange(4, dtype="<f4")
    layout = h5py.VirtualLayout(shape=(1100, 4), dtype="<f4")
    for j in range(1100):
        name = "deleted.h5" if j == 1050 else ("a.h5", "b.h5")[j % 2]
        layout[j] = h5py.VirtualSource(name, "d", shape=(4,))
    with h5py.File(tmp_path / "vds.h5", "w") as f:
        f.create_virtual_dataset("vds", layout, fillvalue=-1.0)
    with LocalH5File(tmp_path / "vds.h5", budget) as h:
        info = inspect_node(h, "/vds")
    assert len(info.virtual_sources) == ni.MAX_VIRTUAL_SOURCES == 1024
    assert all(source.exists for source in info.virtual_sources)
    assert info.virtual_sources_truncated
    assert (info.virtual_mappings, info.missing_sources, info.cwd_sources) == (1100, 1, 0)


def test_sources_are_looked_for_where_hdf5_looks(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5 retries a missing absolute source by its last component next to the VDS file, and
    searches HDF5_VDS_PREFIX first; TinyH5 reports what HDF5 will read."""
    acquired = tmp_path / "acquired"
    acquired.mkdir()
    with h5py.File(acquired / "src.h5", "w") as src:
        src["d"] = np.arange(4, dtype="<f4")
    with h5py.File(tmp_path / "elsewhere.h5", "w") as src:
        src["d"] = np.arange(4, dtype="<f4")
    layout = h5py.VirtualLayout(shape=(2, 4), dtype="<f4")
    layout[0] = h5py.VirtualSource(str(acquired / "src.h5"), "d", shape=(4,))
    layout[1] = h5py.VirtualSource("prefixed.h5", "d", shape=(4,))
    with h5py.File(acquired / "vds.h5", "w") as f:
        f.create_virtual_dataset("vds", layout, fillvalue=-1.0)
    archive = tmp_path / "archive"
    os.rename(acquired, archive)  # the absolute source path no longer exists
    prefix_dir = tmp_path / "prefix"
    prefix_dir.mkdir()
    os.rename(tmp_path / "elsewhere.h5", prefix_dir / "prefixed.h5")
    monkeypatch.setenv("HDF5_VDS_PREFIX", os.pathsep.join(["/no/such/folder", str(prefix_dir)]))
    with LocalH5File(archive / "vds.h5", budget) as h:
        info = inspect_node(h, "/vds")
    assert [s.exists for s in info.virtual_sources] == [True, True]
    assert (info.missing_sources, info.cwd_sources) == (0, 0)
    monkeypatch.delenv("HDF5_VDS_PREFIX")
    with LocalH5File(archive / "vds.h5", budget) as h:
        assert inspect_node(h, "/vds").missing_sources == 1


def test_files_found_only_in_the_working_directory(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5's last resort for a missing source or external file is the same name in the
    working directory: an unrelated file. The source is reported as such, and the external
    link as broken, instead of "fill values" and a resolved dataset."""
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    for folder, value in ((run1, 1.0), (run2, 2.0)):
        folder.mkdir()
        with h5py.File(folder / "data_000001.h5", "w") as src:
            src["data"] = np.full(3, value)
            src.create_group("grp")
    master = run1 / "master.h5"
    with h5py.File(master, "w") as f:
        layout = h5py.VirtualLayout(shape=(3,), dtype="<f8")
        layout[:] = h5py.VirtualSource("data_000001.h5", "data", shape=(3,))
        f.create_virtual_dataset("vds", layout, fillvalue=-9.0)
        f["ext"] = h5py.ExternalLink("data_000001.h5", "/data")
        f["ext_group"] = h5py.ExternalLink("data_000001.h5", "/grp")
    monkeypatch.chdir(run2)
    with LocalH5File(master, budget) as h:  # next to the file: found there, not in run2
        vds = inspect_node(h, "/vds")
        assert vds.virtual_sources[0].exists
        assert (vds.missing_sources, vds.cwd_sources) == (0, 0)
        assert inspect_node(h, "/ext").target_kind is NodeKind.DATASET
    os.remove(run1 / "data_000001.h5")
    stray = os.path.realpath(run2 / "data_000001.h5")
    with LocalH5File(master, budget) as h:
        vds = inspect_node(h, "/vds")
        (source,) = vds.virtual_sources
        assert (source.exists, source.cwd_path) == (False, stray)
        assert (vds.missing_sources, vds.cwd_sources) == (0, 1)
        for path, target in (
            ("/ext", "data_000001.h5:/data"),
            ("/ext_group", "data_000001.h5:/grp"),
        ):
            ext = inspect_node(h, path)
            assert ext.kind is NodeKind.BROKEN_LINK
            assert ext.broken_reason is not None
            assert stray in ext.broken_reason
            assert ext.badge == f"broken → {target}"
        for call in (lambda: list_attrs(h, "/ext"), lambda: child_names(h, "/ext_group", 0, 5)):
            with pytest.raises(BrokenLinkError, match="cannot be opened"):
                call()
    monkeypatch.chdir(tmp_path)  # nothing of that name anywhere: missing, as before
    with LocalH5File(master, budget) as h:
        vds = inspect_node(h, "/vds")
        assert (vds.missing_sources, vds.cwd_sources) == (1, 0)
        assert vds.virtual_sources[0].cwd_path is None
        assert inspect_node(h, "/ext").kind is NodeKind.BROKEN_LINK


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("f_%b.h5", True),
        ("%b", True),
        ("f_%%b.h5", False),
        ("%%%b", True),
        ("%", False),
        ("a%", False),
        ("plain.h5", False),
    ],
)
def test_printf_pattern(name: str, expected: bool) -> None:
    assert ni._is_printf_pattern(name) is expected


@pytest.mark.skipif(WINDOWS, reason="Windows cannot delete the working directory")
def test_deleted_working_directory(
    handle: LocalH5File, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    info = inspect_node(handle, "/vds")
    assert (info.missing_sources, info.cwd_sources) == (1, 0)
    assert inspect_node(handle, "/links/ext_missing_file").kind is NodeKind.BROKEN_LINK
    assert inspect_node(handle, "/links/ext").target_kind is NodeKind.DATASET


def test_named_datatype(handle: LocalH5File) -> None:
    info = inspect_node(handle, "/types/t")
    assert info.kind is NodeKind.DATATYPE
    assert info.dtype_info is not None
    assert info.dtype_info.hdf5_class == "compound"
    assert info.badge == "compound (2 fields)"
    assert info.shape is None
    uses = inspect_node(handle, "/types/uses")
    assert uses.dtype_info == info.dtype_info


def test_invalid_utf8_names_round_trip(handle: LocalH5File) -> None:
    names = child_names(handle, "/data", 0, 1000)
    bad = next(n for n in names if n.startswith("bad"))
    assert bad == "bad\udcffname"
    info = inspect_node(handle, f"/data/{bad}")
    assert info.kind is NodeKind.DATASET
    assert info.name == bad


# ------------------------------------------------------------------------------ links
def test_soft_links(handle: LocalH5File) -> None:
    target = inspect_node(handle, "/data/f4_2d")
    soft = inspect_node(handle, "/links/soft")
    assert soft.kind is NodeKind.SOFT_LINK
    assert soft.link == LinkTarget("soft", "/data/f4_2d")
    assert soft.target_kind is NodeKind.DATASET
    assert soft.object_kind is NodeKind.DATASET
    assert soft.is_dataset
    assert soft.shape == (4, 6)
    assert soft.address == target.address
    assert soft.num_attrs == 1
    assert soft.badge == "→ /data/f4_2d"
    relative = inspect_node(handle, "/links/soft_relative")
    assert relative.link == LinkTarget("soft", "hard")
    assert relative.address == target.address
    group = inspect_node(handle, "/links/soft_group", count_children=True)
    assert group.target_kind is NodeKind.GROUP
    assert group.is_group
    assert group.child_count == count_children(handle, "/data")
    assert group.badge == "→ /data"


def test_hard_link_identity(handle: LocalH5File) -> None:
    hard = inspect_node(handle, "/links/hard")
    assert hard.kind is NodeKind.DATASET
    assert hard.link is None
    assert hard.target_kind is None
    assert hard.address == inspect_node(handle, "/data/f4_2d").address
    links = {link.name: link for link in child_links(handle, "/links", 0, 100)}
    assert hard.address is not None
    assert links["hard"] == ChildLink("hard", "hard", hard.address.addr)


def test_external_links(handle: LocalH5File) -> None:
    ext = inspect_node(handle, "/links/ext")
    assert ext.kind is NodeKind.EXTERNAL_LINK
    assert ext.link == LinkTarget("external", "/x", "other.h5")
    assert ext.target_kind is NodeKind.DATASET
    assert ext.shape == (5,)
    assert ext.badge == "→ other.h5:/x"
    root = inspect_node(handle, "/")
    assert ext.address is not None
    assert root.address is not None
    assert ext.address.fileno != root.address.fileno
    grp = inspect_node(handle, "/links/ext_group", count_children=True)
    assert (grp.target_kind, grp.child_count) == (NodeKind.GROUP, 0)


@pytest.mark.parametrize(
    ("path", "link", "reason"),
    [
        ("/links/broken", LinkTarget("soft", "/nope"), "does not exist"),
        ("/links/loop_a", LinkTarget("soft", "/links/loop_b"), "loop"),
        (
            "/links/ext_missing_file",
            LinkTarget("external", "/x", "no_such_file.h5"),
            "does not exist or cannot be opened",
        ),
        (
            "/links/ext_missing_obj",
            LinkTarget("external", "/nope", "other.h5"),
            "does not exist in 'other.h5'",
        ),
        ("/links/ext_not_h5", LinkTarget("external", "/x", "junk.h5"), "not an HDF5 file"),
    ],
)
def test_broken_links(handle: LocalH5File, path: str, link: LinkTarget, reason: str) -> None:
    before = _open_objects()
    info = inspect_node(handle, path)
    assert info.kind is NodeKind.BROKEN_LINK
    assert info.object_kind is NodeKind.BROKEN_LINK
    assert info.link == link
    assert info.target_kind is None
    assert info.broken_reason is not None
    assert reason in info.broken_reason
    assert info.badge == f"broken → {link.text}"
    assert info.address is None
    assert not info.is_dataset
    unresolved = inspect_node(handle, path, resolve_links=False)
    assert unresolved.kind is (
        NodeKind.SOFT_LINK if link.kind == "soft" else NodeKind.EXTERNAL_LINK
    )
    assert (unresolved.link, unresolved.broken_reason) == (link, None)
    assert unresolved.badge == f"→ {link.text}"
    assert _open_objects() == before


BROKEN_LINK_CALLS: dict[str, Any] = {
    "list_attrs": list_attrs,
    "read_attr": lambda h, p: read_attr(h, p, "x", MemoryBudget(64 * MiB)),
    "count_children": count_children,
    "child_names": lambda h, p: child_names(h, p, 0, 5),
    "child_links": lambda h, p: child_links(h, p, 0, 5),
    "count_allocated_chunks": count_allocated_chunks,
}


@pytest.mark.parametrize("call", sorted(BROKEN_LINK_CALLS))
@pytest.mark.parametrize(
    "path",
    [
        "/links/broken",
        "/links/loop_a",
        "/links/ext_missing_file",
        "/links/ext_missing_obj",
        "/links/ext_not_h5",
    ],
)
def test_broken_links_are_reported_as_broken_everywhere(
    handle: LocalH5File, path: str, call: str
) -> None:
    """Every entry point names a broken link as broken, with inspect_node's reason, instead of
    saying that nothing exists at a path whose link plainly exists."""
    info = inspect_node(handle, path)
    assert info.link is not None
    before = _open_objects()
    with pytest.raises(BrokenLinkError) as excinfo:
        BROKEN_LINK_CALLS[call](handle, path)
    error = excinfo.value
    assert not isinstance(error, ObjectNotFoundError)
    assert (error.link_path, error.target) == (path, info.link.text)
    assert info.broken_reason is not None
    plain = info.broken_reason.split(" (")[0]  # the sentence; HDF5's text names the path
    assert error.reason.startswith(plain + " (")
    assert str(error) == f"Link '{path}' points to '{info.link.text}', which cannot be opened."
    assert _open_objects() == before


@pytest.mark.parametrize("call", sorted(BROKEN_LINK_CALLS))
def test_missing_names_are_still_not_found(handle: LocalH5File, call: str) -> None:
    for path in ("/links/no_such_link", "/links/broken/x", "/nope/deeper"):
        with pytest.raises(ObjectNotFoundError, match="Nothing exists at"):
            BROKEN_LINK_CALLS[call](handle, path)


def test_resolve_links_false_never_opens_the_target(
    handle: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the link target was opened")

    monkeypatch.setattr(ni, "_object_fields", refuse)
    for path in ("/links/soft", "/links/ext", "/links/ext_missing_file", "/links/loop_a"):
        info = inspect_node(handle, path, resolve_links=False)
        assert info.kind in {NodeKind.SOFT_LINK, NodeKind.EXTERNAL_LINK}
        assert info.target_kind is None
        assert info.address is None


def test_user_defined_link_type(handle: LocalH5File) -> None:
    """HDF5 needs a registered link class to create one; the classification is exercised with
    a stand-in parent whose link table reports type 65."""

    class Links:
        def exists(self, _name: bytes) -> bool:
            return True

        def get_info(self, _name: bytes) -> Any:
            return type("LinkInfo", (), {"type": 65})()

    class Parent:
        links = Links()

    fid = handle.h5().id
    info = ni._inspect_child(
        handle,
        fid,
        Parent(),
        "/ud",
        name="ud",
        bname=b"ud",
        resolve_links=True,
        count_children=False,
    )
    assert info.kind is NodeKind.UNKNOWN_LINK
    assert info.link is None
    assert info.broken_reason is not None
    assert "65" in info.broken_reason
    assert info.badge == "unknown link"


@pytest.mark.parametrize(
    "path",
    [
        "/nope",
        "/data/nope",
        "/data/f4_2d/x",
        "/nope/deeper/x",
        "/links/broken/x",
        "/links/loop_a/x",
        "/links/ext_missing_file/x",
        "/links/ext_not_h5/x",
        "/data/f4\x00_2d",
        "/\ud800",
    ],
)
def test_missing_paths(handle: LocalH5File, path: str) -> None:
    with pytest.raises(ObjectNotFoundError) as excinfo:
        inspect_node(handle, path)
    assert isinstance(excinfo.value, KeyError)
    with pytest.raises(ObjectNotFoundError):
        list_attrs(handle, path)


def test_intermediate_links_are_followed(handle: LocalH5File) -> None:
    via_soft = inspect_node(handle, "/links/soft_group/f4_2d")
    assert via_soft.address == inspect_node(handle, "/data/f4_2d").address
    via_ext = inspect_node(handle, "/links/ext_group")
    assert via_ext.is_group


# ------------------------------------------------------------------------------ groups
def test_group_index_types(handle: LocalH5File) -> None:
    assert inspect_node(handle, "/ordered").index_type == "creation_order"
    assert inspect_node(handle, "/tracked_only").index_type == "name"
    assert inspect_node(handle, "/paged").index_type == "name"
    assert child_names(handle, "/ordered", 0, 10) == ["z", "a", "m"]


def test_child_names_paging(handle: LocalH5File) -> None:
    every = child_names(handle, "/paged", 0, 100)  # dense group: hash order
    assert sorted(every) == [f"g{i:02d}" for i in range(25)]
    assert child_names(handle, "/paged", 0, 10) == every[:10]
    assert child_names(handle, "/paged", 10, 10) == every[10:20]
    assert child_names(handle, "/paged", 20, 10) == every[20:]
    assert child_names(handle, "/paged", 24, 10) == every[24:]
    assert child_names(handle, "/paged", 25, 10) == []
    assert child_names(handle, "/paged", 10**6, 10) == []
    assert child_names(handle, "/paged", 2**70, 10) == []
    assert child_names(handle, "/paged", 0, 0) == []
    assert child_names(handle, "/empty", 0, 10) == []
    assert child_names(handle, "/empty", 3, 10) == []
    assert count_children(handle, "/paged") == 25
    assert count_children(handle, "/empty") == 0


@pytest.mark.parametrize("libver", ["earliest", "latest"])
def test_paging_past_the_end(tmp_path: Path, budget: MemoryBudget, libver: str) -> None:
    """Old-style symbol-table groups (libver earliest) and compact/dense groups refuse a start
    past the last link with different HDF5 messages; both give an empty page."""
    path = tmp_path / f"{libver}.h5"
    with h5py.File(path, "w", libver=libver) as f:
        for i in range(12):
            f.create_group(f"g{i:02d}")
        f.create_group("one").create_group("only")
    with LocalH5File(path, budget) as h:
        every = child_names(h, "/", 0, 100)
        assert sorted(every) == [*(f"g{i:02d}" for i in range(12)), "one"]
        assert child_names(h, "/", 12, 5) == every[12:]
        for start in (13, 14, 10**9, 2**64 - 2):
            assert child_names(h, "/", start, 5) == []
            assert child_links(h, "/", start, 5) == []
        assert child_names(h, "/one", 1, 5) == []
        assert child_names(h, "/one/only", 0, 5) == []
        assert child_names(h, "/one/only", 1, 5) == []


def test_child_links_types(handle: LocalH5File) -> None:
    links = {link.name: link for link in child_links(handle, "/links", 0, 100)}
    assert links["soft"] == ChildLink("soft", "soft", None)
    assert links["ext"] == ChildLink("ext", "external", None)
    assert links["hard"].link_type == "hard"
    assert links["hard"].address is not None
    assert child_links(handle, "/links", 100, 5) == []
    assert child_links(handle, "/links", 0, 0) == []
    assert [c.name for c in child_links(handle, "/links", 0, 3)] == child_names(
        handle, "/links", 0, 3
    )


def test_children_errors(handle: LocalH5File) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        child_names(handle, "/paged", -1, 10)
    with pytest.raises(ValueError, match="non-negative"):
        child_links(handle, "/paged", 0, -1)
    with pytest.raises(TinyH5Error, match="not a group") as excinfo:
        child_names(handle, "/data/f4_2d", 0, 10)
    assert not isinstance(excinfo.value, ObjectNotFoundError)
    with pytest.raises(TinyH5Error, match="not a group"):
        count_children(handle, "/types/t")
    with pytest.raises(ObjectNotFoundError):
        child_names(handle, "/nope", 0, 10)
    with pytest.raises(BrokenLinkError):
        count_children(handle, "/links/broken")
    assert child_names(handle, "/links/soft_group", 0, 2) == child_names(handle, "/data", 0, 2)


# ------------------------------------------------------------------------------ attributes
def _attrs(handle: LocalH5File, path: str = "/attrs", **kwargs: Any) -> dict[str, AttrInfo]:
    return {a.name: a for a in list_attrs(handle, path, **kwargs)}


def test_list_attrs_values(handle: LocalH5File) -> None:
    attrs = _attrs(handle)
    assert list(attrs) == sorted(attrs, key=lambda n: n.encode("utf-8", "surrogateescape"))
    assert attrs["int"].value == -7
    assert attrs["int"].shape == ()
    assert attrs["int"].storage_bytes == 4
    assert attrs["uint64"].value == 2**64 - 1
    assert attrs["float"].value == 0.25
    assert attrs["be"].value == 3
    assert attrs["be"].dtype is not None
    assert attrs["be"].dtype.byte_order == "big"
    assert attrs["bool"].value
    assert attrs["complex"].value == 1 + 2j
    np.testing.assert_array_equal(attrs["array"].value, ATTR_ARRAY)
    assert attrs["array"].shape == (3, 4)
    assert attrs["fixed"].value == b"fixed"
    assert attrs["vlen"].value == "héllo"
    np.testing.assert_array_equal(attrs["vlen_array"].value, np.array(["a", "bé", ""], object))
    assert attrs["compound"].value["a"] == 1
    assert attrs["compound"].value["b"] == 2.5
    assert attrs["subarray"].shape == (2,)  # two elements of an HDF5 array type
    assert attrs["subarray"].value.shape == (2, 3)
    vlen_int = attrs["vlen_int"].value
    assert [list(v) for v in vlen_int] == [[1, 2], []]
    assert isinstance(attrs["ref"].value, h5py.Reference)
    assert attrs["bad\udcfename"].value == 1
    assert all(a.error is None for n, a in attrs.items() if n != "time")


def test_list_attrs_empty_zero_and_limits(handle: LocalH5File) -> None:
    attrs = _attrs(handle)
    empty = attrs["empty"]
    assert (empty.shape, empty.value, empty.truncated) == (None, None, False)
    assert empty.storage_bytes == 0
    assert empty.dtype is not None
    assert empty.dtype.short == "float32"
    zero = attrs["zero_length"]
    assert (zero.shape, zero.storage_bytes, zero.truncated) == ((0,), 0, False)
    assert zero.value.shape == (0,)
    big = attrs["big"]
    assert (big.value, big.truncated, big.storage_bytes) == (None, True, BIG_ATTR.nbytes)
    long_text = attrs["long_text"]  # 16 bytes of storage, 100 KB of text: not kept
    assert long_text.storage_bytes == 16
    assert (long_text.value, long_text.truncated) == (None, True)
    roomy = _attrs(handle, value_limit=1 * MiB)
    np.testing.assert_array_equal(roomy["big"].value, BIG_ATTR)
    assert roomy["long_text"].value == LONG_TEXT
    nothing = _attrs(handle, value_limit=0)  # only zero-byte values are read
    assert nothing["zero_length"].value.shape == (0,)
    assert all(a.value is None for n, a in nothing.items() if n != "zero_length")
    assert all(a.truncated for n, a in nothing.items() if n not in {"empty", "zero_length"})


def test_list_attrs_unreadable_types(handle: LocalH5File) -> None:
    attrs = _attrs(handle)
    time = attrs["time"]
    assert time.dtype is not None
    assert time.dtype.hdf5_class == "time"
    assert time.value is None
    assert time.error is not None
    assert "time (8 bytes)" in time.error
    opaque = attrs["opaque"]  # read as raw bytes through the file type
    assert opaque.error is None
    assert [bytes(v) for v in opaque.value] == [b"abcd", b"efgh"]
    x87 = attrs["x87"]  # 80-bit long double, converted by HDF5 to float64
    assert x87.error is None
    assert x87.value == 1.5


def test_list_attrs_order_and_caps(handle: LocalH5File) -> None:
    assert [a.name for a in list_attrs(handle, "/attrs_ordered")] == ["zeta", "alpha", "mu"]
    many = list_attrs(handle, "/attrs_many")
    assert [a.name for a in many] == [f"a{i:02d}" for i in range(50)]
    assert [a.value for a in many] == list(range(50))
    assert len(list_attrs(handle, "/attrs_many", max_attrs=7)) == 7
    assert list_attrs(handle, "/attrs_many", max_attrs=0) == ()
    assert list_attrs(handle, "/data/scalar") == ()
    assert [a.name for a in list_attrs(handle, "/attrs_dt/t")] == ["note"]
    assert [a.name for a in list_attrs(handle, "/links/soft")] == ["units"]
    assert [a.name for a in list_attrs(handle, "/")] == ["title"]
    with pytest.raises(ValueError, match="non-negative"):
        list_attrs(handle, "/attrs", value_limit=-1)
    with pytest.raises(ValueError, match="non-negative"):
        list_attrs(handle, "/attrs", max_attrs=-1)


def _count_value_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the attributes whose values nodeinfo reads from now on."""
    read: list[str] = []
    real = ni._read_attr_value

    def counting(aid: Any, dtype_info: Any, shape: tuple[int, ...]) -> Any:
        read.append(ni._decode(aid.name))
        return real(aid, dtype_info, shape)

    monkeypatch.setattr(ni, "_read_attr_value", counting)
    return read


def test_list_attrs_holds_at_most_its_total(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each value is under the per-value limit, but together they are not: the listing keeps
    values up to its total and does not even read the rest."""
    path = tmp_path / "many_values.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g")
        for i in range(40):
            g.attrs[f"a{i:02d}"] = np.full(7_500, i, "<f8")  # 60,000 bytes each, 2.4 MB in all
    total = 1 * MiB  # DEFAULT_TOTAL_LIMIT
    fits = total // 60_000
    assert fits == 17
    read = _count_value_reads(monkeypatch)
    with LocalH5File(path, budget) as h:
        attrs = list_attrs(h, "/g")
        assert [a.name for a in attrs] == [f"a{i:02d}" for i in range(40)]
        kept = [a for a in attrs if a.value is not None]
        assert sum(a.value.nbytes for a in kept) <= total
        assert [a.name for a in kept] == [f"a{i:02d}" for i in range(fits)]
        assert all(a.truncated and a.storage_bytes == 60_000 for a in attrs[fits:])
        assert read == [a.name for a in kept]  # the rest were never read
        np.testing.assert_array_equal(kept[3].value, np.full(7_500, 3, "<f8"))
        read.clear()
        assert all(a.truncated for a in list_attrs(h, "/g", total_limit=0))
        assert read == []
        roomy = list_attrs(h, "/g", total_limit=4 * MiB)
        assert all(a.value is not None for a in roomy)
        with pytest.raises(ValueError, match="non-negative"):
            list_attrs(h, "/g", total_limit=-1)
    assert total == ni.DEFAULT_TOTAL_LIMIT


def test_list_attrs_skips_vlen_values_whose_fixed_part_is_too_large(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4,000 variable-length strings take 64,000 bytes of storage (16 per element), but at
    least 41 bytes each once read (a pointer and a bytes object): known too large before
    reading, so they are not read."""
    path = tmp_path / "many_strings.h5"
    strings = np.array(["x"] * 4_000, dtype=object)
    with h5py.File(path, "w") as f:
        f.attrs.create("many", strings, dtype=h5py.string_dtype())
        f.attrs.create("few", strings[:100], dtype=h5py.string_dtype())
    read = _count_value_reads(monkeypatch)
    with LocalH5File(path, budget) as h:
        attrs = _attrs(h, "/")
        assert attrs["many"].storage_bytes == 64_000
        assert (attrs["many"].value, attrs["many"].truncated) == (None, True)
        assert list(attrs["few"].value) == ["x"] * 100
        assert read == ["few"]
        with read_attr(h, "/", "many", budget) as everything:
            assert list(everything.value) == ["x"] * 4_000


def test_list_attrs_can_leave_variable_length_values_unread(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scalar 32 MiB string takes 16 bytes of storage, so the size checks let the listing
    read it whole (``H5Aread`` holding the GIL throughout) before measuring and dropping it.
    With ``read_vlen=False`` no value with variable-length data anywhere in its type is read:
    such rows come back truncated with their metadata, and the rest is listed as before."""
    path = tmp_path / "vlen_values.h5"
    text = h5py.string_dtype()
    sequences = np.empty(2, dtype=object)
    sequences[0], sequences[1] = np.array([1, 2], "<i4"), np.array([], "<i4")
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("big").attrs.create("doc", "d" * (32 * MiB), dtype=text)
        a = f.create_group("g").attrs
        a.create("short", "héllo", dtype=text)
        a.create("lines", np.array(["z" * 20_000] * 100, dtype=object), dtype=text)
        a.create("sequences", sequences, dtype=h5py.vlen_dtype("<i4"))
        a.create("record", np.array((1, "x"), dtype=[("n", "<i4"), ("s", text)]))
        a.create("none", np.empty(0, dtype=object), dtype=text)  # no elements: nothing to hold
        a["number"] = np.float64(0.5)
        a["fixed"] = np.bytes_(b"fixed")
    variable = {"short", "lines", "sequences", "record"}
    read = _count_value_reads(monkeypatch)
    with LocalH5File(path, budget) as h:
        (doc,) = list_attrs(h, "/big", read_vlen=False)
        assert read == []
        assert (doc.name, doc.shape, doc.storage_bytes) == ("doc", (), 16)
        assert (doc.value, doc.truncated, doc.error) == (None, True, None)
        assert doc.dtype is not None
        assert doc.dtype.has_vlen
        attrs = _attrs(h, "/g", read_vlen=False)
        assert sorted(read) == ["fixed", "none", "number"]
        meta = _attrs(h, "/g", value_limit=0)  # metadata only: the same types, shapes, sizes
        for name, info in attrs.items():
            assert info.dtype is not None
            assert info.dtype.has_vlen == (name in variable | {"none"}), name
            assert (info.shape, info.storage_bytes) == (meta[name].shape, meta[name].storage_bytes)
            assert info.error is None
        assert all(attrs[n].value is None and attrs[n].truncated for n in variable)
        assert attrs["none"].value.shape == (0,)
        assert not attrs["none"].truncated
        assert (attrs["number"].value, attrs["fixed"].value) == (0.5, b"fixed")
        read.clear()
        listed = _attrs(h, "/g")  # read_vlen=True (the default) reads what fits
        assert variable <= set(read)
        assert listed["short"].value == "héllo"
        assert [list(v) for v in listed["sequences"].value] == [[1, 2], []]
        assert listed["lines"].truncated  # 2 MB, measured after reading it
    assert budget.used() == 0


def test_read_attr_reserves_before_reading(
    handle: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fixed-size values reserve exactly what they take; variable-length data, which HDF5 cannot
    size before reading, holds ALL the free budget for the read, so nothing else can claim the
    memory the read may need."""
    budget = MemoryBudget(8 * MiB)
    free_during: dict[str, int] = {}
    real = ni._read_attr_value

    def watching(aid: Any, dtype_info: Any, shape: tuple[int, ...]) -> Any:
        free_during[ni._decode(aid.name)] = budget.available(DECODED_STRINGS, borrow=True)
        return real(aid, dtype_info, shape)

    monkeypatch.setattr(ni, "_read_attr_value", watching)
    free = budget.available(DECODED_STRINGS, borrow=True)
    with read_attr(handle, "/attrs", "big", budget) as big:
        assert free_during["big"] == free - BIG_ATTR.nbytes
        assert budget.used(DECODED_STRINGS) == big.nbytes
    with read_attr(handle, "/attrs", "long_text", budget) as text:
        assert free_during["long_text"] == 0
        assert text.value == LONG_TEXT
        assert budget.used(DECODED_STRINGS) == text.nbytes
    with read_attr(handle, "/attrs", "vlen_int", budget) as sequences:
        assert free_during["vlen_int"] == 0
        assert [list(v) for v in sequences.value] == [[1, 2], []]
    assert budget.used(DECODED_STRINGS) == 0


def test_read_attr_with_a_temporary_allowance(handle: LocalH5File) -> None:
    tiny = MemoryBudget(1 * MiB)
    blocker = tiny.reserve(DECODED_STRINGS, tiny.total - 64 * KiB, force=True)  # 64 KiB free
    with pytest.raises(BudgetExceededError):
        read_attr(handle, "/attrs", "long_text", tiny)
    with read_attr(handle, "/attrs", "long_text", tiny, allow_temporary_budget=1 * MiB) as text:
        assert text.value == LONG_TEXT
        assert tiny.used(DECODED_STRINGS) == blocker.nbytes + text.nbytes
    with read_attr(handle, "/attrs", "big", tiny, allow_temporary_budget=1 * MiB) as big:
        np.testing.assert_array_equal(big.value, BIG_ATTR)
    with pytest.raises(BudgetExceededError):  # 160 KB > 64 KiB free + 64 KiB approved
        read_attr(handle, "/attrs", "big", tiny, allow_temporary_budget=64 * KiB)
    with pytest.raises(ValueError, match="allow_temporary_budget"):
        read_attr(handle, "/attrs", "big", tiny, allow_temporary_budget=-1)
    assert tiny.used(DECODED_STRINGS) == blocker.nbytes


def test_attributes_get_the_slicers_type_repairs(tmp_path: Path, budget: MemoryBudget) -> None:
    """Big-endian vlen elements come back from h5py unswapped and HDF5 2.0 complex32 needs a
    native complex memory type: attribute values get the same repairs as dataset values."""
    path = tmp_path / "attr_types.h5"
    be_vlen = h5py.vlen_dtype(np.dtype(">i4"))
    sequences = np.empty(2, dtype=object)
    sequences[0] = np.array([1, 2, 3], ">i4")
    sequences[1] = np.array([256], ">i4")
    mixed = np.dtype([("n", "<i4"), ("v", be_vlen)])
    with h5py.File(path, "w") as f:
        f.attrs.create("be_vlen", sequences, dtype=be_vlen)
        f.attrs.create("mixed", np.array([(7, np.array([-2, 70000], ">i4"))], mixed), dtype=mixed)
        for name, tid in ((b"c32", h5t.COMPLEX_IEEE_F16LE), (b"c128_be", h5t.COMPLEX_IEEE_F64BE)):
            aid = h5py.h5a.create(f.id, name, tid, h5s.create_simple((2,)))
            aid.write(np.array([1 + 2j, 3 - 4j], np.complex128), mtype=h5t.NATIVE_DOUBLE_COMPLEX)
            aid.close()
    with LocalH5File(path, budget) as h:
        attrs = _attrs(h, "/")
        assert all(a.error is None for a in attrs.values())
        assert [v.tolist() for v in attrs["be_vlen"].value] == [[1, 2, 3], [256]]
        assert attrs["mixed"].value["n"].tolist() == [7]
        assert attrs["mixed"].value["v"][0].tolist() == [-2, 70000]
        c32 = attrs["c32"].value
        assert (c32.dtype, c32.tolist()) == (np.dtype(np.complex64), [1 + 2j, 3 - 4j])
        assert attrs["c128_be"].value.tolist() == [1 + 2j, 3 - 4j]
        with read_attr(h, "/", "be_vlen", budget) as read:
            assert [v.tolist() for v in read.value] == [[1, 2, 3], [256]]
        with read_attr(h, "/", "c32", budget) as read:
            assert read.value.tolist() == [1 + 2j, 3 - 4j]


def test_read_attr(handle: LocalH5File, budget: MemoryBudget) -> None:
    with read_attr(handle, "/attrs", "big", budget) as read:
        np.testing.assert_array_equal(read.value, BIG_ATTR)
        assert read.nbytes >= BIG_ATTR.nbytes
        assert read.lease.account == DECODED_STRINGS
        assert budget.used(DECODED_STRINGS) == read.nbytes
    assert read.lease.released
    assert budget.used(DECODED_STRINGS) == 0
    text = read_attr(handle, "/attrs", "long_text", budget)
    assert text.value == LONG_TEXT
    assert text.nbytes >= len(LONG_TEXT)  # grew past the 16 bytes of storage
    assert budget.used(DECODED_STRINGS) == text.nbytes
    text.release()
    text.release()
    assert budget.used(DECODED_STRINGS) == 0
    with read_attr(handle, "/attrs", "empty", budget) as empty:
        assert (empty.value, empty.nbytes) == (None, 0)
    with read_attr(handle, "/attrs", "x87", budget) as x87:
        assert x87.value == 1.5
    with read_attr(handle, "/attrs", "bad\udcfename", budget) as bad_name:
        assert bad_name.value == 1
    with read_attr(handle, "/attrs", "vlen_array", budget) as strings:
        assert list(strings.value) == ["a", "bé", ""]
    assert budget.used(DECODED_STRINGS) == 0


def test_read_attr_errors(handle: LocalH5File, budget: MemoryBudget) -> None:
    with pytest.raises(ObjectNotFoundError, match="has no attribute 'nope'"):
        read_attr(handle, "/attrs", "nope", budget)
    with pytest.raises(ObjectNotFoundError):
        read_attr(handle, "/attrs", "a\x00b", budget)
    with pytest.raises(ObjectNotFoundError):
        read_attr(handle, "/nope", "x", budget)
    with pytest.raises(UnsupportedDtypeError, match="time"):
        read_attr(handle, "/attrs", "time", budget)
    assert budget.used(DECODED_STRINGS) == 0


def test_read_attr_refuses_before_reading(handle: LocalH5File) -> None:
    tiny = MemoryBudget(1 * MiB)
    blocker = tiny.reserve(DECODED_STRINGS, tiny.total - 64 * KiB, force=True)  # 64 KiB free
    used = tiny.used()
    with pytest.raises(BudgetExceededError) as excinfo:
        read_attr(handle, "/attrs", "big", tiny)
    assert excinfo.value.needed == BIG_ATTR.nbytes
    assert tiny.used() == used
    with pytest.raises(BudgetExceededError):  # 16 bytes of storage, 100 KB once read
        read_attr(handle, "/attrs", "long_text", tiny)
    assert tiny.used() == used
    blocker.release()
    with read_attr(handle, "/attrs", "big", tiny) as read:
        assert read.nbytes <= tiny.used(DECODED_STRINGS)


# ------------------------------------------------------------------------------ resources
def test_everything_is_closed_and_no_values_are_read(handle: LocalH5File) -> None:
    paths = ["/"]
    for group in ("/data", "/attrs_dt", "/dims", "/links", "/types", "/ordered", "/paged"):
        paths += [f"{group}/{n}" for n in child_names(handle, group, 0, 1000)]
    paths += ["/vds", "/vds_pattern", "/attrs", "/attrs_many"]
    handle.h5()
    before = _open_objects()
    guard.reset_read_counts()
    for path in paths:
        info = inspect_node(handle, path, count_children=True)
        if info.kind is not NodeKind.BROKEN_LINK:
            list_attrs(handle, path)
        if info.is_group:
            child_links(handle, path, 0, 5)
            count_children(handle, path)
        if info.is_dataset:
            count_allocated_chunks(handle, path)
    assert _open_objects() == before
    assert guard.read_counts() == {}


def test_pool_gets_its_tuned_cache_after_inspection(handle: LocalH5File) -> None:
    path = "/data/chunked_big"
    info = inspect_node(handle, path)
    list_attrs(handle, path)
    count_allocated_chunks(handle, path)
    assert info.chunk_bytes == 2 * MiB
    expected = rdcc_params(info.chunk_bytes, handle.pool.cap)
    dset = handle.dataset_for_read(path)
    nslots, nbytes, w0 = dset.id.get_access_plist().get_chunk_cache()
    assert (int(nslots), int(nbytes), float(w0)) == (expected.nslots, expected.nbytes, expected.w0)
    assert handle.rdcc_for(path) == expected
    # Inspecting a pooled dataset shares its cache and leaves the pool untouched.
    again = inspect_node(handle, path)
    assert again.address == info.address
    assert handle.dataset_for_read(path) is dset
    assert handle.rdcc_for(path) == expected


def test_closed_handle(sample: Path, budget: MemoryBudget) -> None:
    h = LocalH5File(sample, budget)
    h.open()
    h.close()
    with pytest.raises(TinyH5Error, match="closed"):
        inspect_node(h, "/")
    with pytest.raises(TinyH5Error, match="closed"):
        child_names(h, "/", 0, 10)
    with pytest.raises(TinyH5Error, match="closed"):
        list_attrs(h, "/")


@pytest.mark.skipif(WINDOWS, reason="Windows cannot delete open files")
def test_deleted_file(tmp_path: Path, budget: MemoryBudget) -> None:
    path = tmp_path / "gone.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(3)
        f["broken"] = h5py.SoftLink("/nope")
    with LocalH5File(path, budget) as h:
        assert inspect_node(h, "/x").shape == (3,)
        os.remove(path)
        with pytest.raises(FileGoneError):
            inspect_node(h, "/nope")
        with pytest.raises(FileGoneError):  # not reported as a broken link
            inspect_node(h, "/broken")


def test_snapshot_pickles(handle: LocalH5File) -> None:
    paths = ("/data/chunked", "/links/broken", "/dims/data", "/vds", "/data/raw", "/")
    for path in (*paths, "/data/compound", "/types/uses", "/data/time", "/data/vlen_str"):
        info = inspect_node(handle, path)
        copy = pickle.loads(pickle.dumps(info))  # noqa: S301 (our own data)
        assert copy == info
        assert hash(copy) == hash(info)  # hashable even with a structured fill value
        assert copy.badge == info.badge


# ------------------------------------------------------------------------------ NodeInfo
def _dataset(shape: tuple[int, ...] | None, dtype: Any, **kwargs: Any) -> NodeInfo:
    return NodeInfo(
        "/d",
        "d",
        NodeKind.DATASET,
        shape=shape,
        dtype_info=describe_dtype(np.dtype(dtype)),
        **kwargs,
    )


def test_badges() -> None:
    assert _dataset((4096, 4096, 300), "<f4").badge == "float32 · 4096×4096×300"
    table = np.dtype([(f"f{i}", "<f8") for i in range(7)])
    assert _dataset((1_234_567_890,), table).badge == "1.2e9 rows · 7 fields"
    assert _dataset((1,), [("a", "<i4")]).badge == "1 row · 1 field"
    assert _dataset((3, 2), table).badge == "compound (7 fields) · 3×2"
    assert _dataset((), table).badge == "compound (7 fields) · scalar"
    assert _dataset((5,), "<c8").badge == "complex64 · 5"
    assert NodeInfo("/g", "g", NodeKind.GROUP, child_count=1).badge == "1 item"
    assert NodeInfo("/g", "g", NodeKind.GROUP, child_count=20).badge == "20 items"
    assert NodeInfo("/g", "g", NodeKind.GROUP, child_count=12_000_000).badge == "1.2e7 items"
    assert NodeInfo("/g", "g", NodeKind.GROUP).badge == "group"
    soft = LinkTarget("soft", "/target")
    ext = LinkTarget("external", "/target", "file.h5")
    assert NodeInfo("/l", "l", NodeKind.SOFT_LINK, link=soft).badge == "→ /target"
    assert NodeInfo("/l", "l", NodeKind.EXTERNAL_LINK, link=ext).badge == "→ file.h5:/target"
    assert NodeInfo("/l", "l", NodeKind.BROKEN_LINK, link=soft).badge == "broken → /target"
    assert NodeInfo("/l", "l", NodeKind.BROKEN_LINK, link=ext).badge == ("broken → file.h5:/target")
    assert NodeInfo("/l", "l", NodeKind.BROKEN_LINK).badge == "broken link"
    assert NodeInfo("/t", "t", NodeKind.DATATYPE).badge == "datatype"
    assert NodeInfo("/d", "d", NodeKind.DATASET, shape=(2,)).badge == "dataset · 2"


def test_sizes_and_ratios() -> None:
    gzip = FilterInfo(1, "deflate (gzip)", 1, True, (4,), "level 4", True, None)
    missing = FilterInfo(32767, "mystery", 0, False, (), "", False, "install it")
    big = _dataset(
        (10**10, 10**6), "<f8", chunks=(1024, 1024), filters=(gzip,), storage_bytes=10**9
    )
    assert big.size == 10**16
    assert big.logical_bytes == 8 * 10**16
    assert big.chunk_bytes == 8 * MiB
    assert big.compression_ratio == pytest.approx(8 * 10**7)
    assert _dataset((10,), "<f8", filters=(gzip,)).compression_ratio is None  # nothing stored
    assert _dataset((10,), "<f8", storage_bytes=40).compression_ratio is None  # unfiltered
    assert _dataset(None, "<f8").logical_bytes == 0
    both = _dataset((4,), "<i4", filters=(gzip, missing))
    assert both.unavailable_filters == (missing,)
    sources = (
        VirtualSource("a.h5", "/d", True, False),
        VirtualSource("b.h5", "/d", False, False),
        VirtualSource("c_%b.h5", "/d", None, True),
        VirtualSource("d.h5", "/d", False, False),
    )
    vds = _dataset(
        (4,),
        "<f4",
        layout=Layout.VIRTUAL,
        virtual_sources=sources,
        virtual_mappings=4,
        missing_source_count=2,
        cwd_source_count=1,
    )
    assert (vds.missing_sources, vds.cwd_sources) == (2, 1)
    assert vds.is_virtual
    group = NodeInfo("/g", "g", NodeKind.GROUP)
    assert (group.size, group.itemsize, group.logical_bytes, group.ndim) == (0, 0, 0, 0)
    assert group.dtype is None
    assert group.chunk_bytes is None
    resolved = NodeInfo(
        "/l", "l", NodeKind.SOFT_LINK, link=LinkTarget("soft", "/g"), target_kind=NodeKind.GROUP
    )
    assert resolved.object_kind is NodeKind.GROUP
    assert resolved.is_group
    assert ObjectAddress(1, 48) == ObjectAddress(1, 48)


def _vds_over(folder: Path, names: list[str], fill: float = -1.0) -> Path:
    """``vds.h5`` in ``folder``: ``/v`` maps 3 float64 elements from ``d`` in each of
    ``names`` (as stored), one after another."""
    path = folder / "vds.h5"
    with h5py.File(path, "w") as f:
        layout = h5py.VirtualLayout(shape=(3 * len(names),), dtype="<f8")
        for i, name in enumerate(names):
            layout[3 * i : 3 * i + 3] = h5py.VirtualSource(name, "d", shape=(3,))
        f.create_virtual_dataset("v", layout, fillvalue=fill)
    return path


def test_source_name_with_an_escaped_percent(tmp_path: Path, budget: MemoryBudget) -> None:
    """HDF5 reads ``%%`` in a source file name as ``%`` (measured: a source stored as
    ``a%%b.h5`` reads the file ``a%b.h5``), so that source is there, not missing."""
    with h5py.File(tmp_path / "a%b.h5", "w") as f:
        f["d"] = np.arange(3.0)
    with LocalH5File(_vds_over(tmp_path, ["a%%b.h5"]), budget) as h:
        info = inspect_node(h, "/v")
    (source,) = info.virtual_sources
    assert (source.filename, source.exists, source.problem) == ("a%%b.h5", True, None)
    assert (info.missing_sources, info.cwd_sources, info.unchecked_sources) == (0, 0, 0)


def test_source_that_is_not_hdf5(tmp_path: Path, budget: MemoryBudget) -> None:
    """A source file that is there but is not HDF5 is not usable, yet not counted as missing:
    HDF5 fails every read of its part instead of reading the fill value."""
    with h5py.File(tmp_path / "good.h5", "w") as f:
        f["d"] = np.arange(3.0)
    (tmp_path / "junk.h5").write_bytes(b"not an HDF5 file " * 64)
    with LocalH5File(_vds_over(tmp_path, ["good.h5", "junk.h5", "junk.h5"]), budget) as h:
        info = inspect_node(h, "/v")
    good, junk, _ = info.virtual_sources
    assert (good.exists, good.problem) == (True, None)
    assert (junk.exists, junk.problem, junk.cwd_path) == (False, "not an HDF5 file", None)
    assert (info.foreign_sources, info.missing_sources, info.cwd_sources) == (2, 0, 0)


@pytest.mark.skipif(WINDOWS, reason="chmod cannot make a file unreadable on Windows")
def test_source_that_cannot_be_read(tmp_path: Path, budget: MemoryBudget) -> None:
    """A source file this process may not read reads as the fill value (measured): it counts
    with the missing sources."""
    if os.geteuid() == 0:
        pytest.skip("root reads any file")
    locked = tmp_path / "locked.h5"
    with h5py.File(locked, "w") as f:
        f["d"] = np.arange(3.0)
    vds = _vds_over(tmp_path, ["locked.h5"])
    locked.chmod(0)
    try:
        with LocalH5File(vds, budget) as h:
            info = inspect_node(h, "/v")
    finally:
        locked.chmod(0o644)
    (source,) = info.virtual_sources
    assert (source.exists, source.problem) == (False, "not readable")
    assert (info.missing_sources, info.foreign_sources) == (1, 0)


_RESIZER = textwrap.dedent(
    """
    import sys

    import h5py
    import numpy as np

    with h5py.File(sys.argv[1], "a", locking=False) as f:
        grow = f["grow"]
        grow.resize((30_000,))
        grow[10:] = np.arange(10, 30_000, dtype="<f8")
        f.create_dataset("big", data=np.arange(200_000.0), chunks=(1000,))
    """
)


def test_object_another_program_changed_is_out_of_date_not_damaged(
    tmp_path: Path, budget: MemoryBudget
) -> None:
    """Another program resizes a dataset after the file was opened: HDF5 then follows the
    addresses it read at open ("addr overflow ... eoa", measured), which is a changed file to
    refresh, not a damaged one."""
    path = tmp_path / "changing.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("grow", data=np.arange(10.0), maxshape=(None,), chunks=(10,))
    with LocalH5File(path, budget) as h:
        proc = subprocess.run(
            [sys.executable, "-c", _RESIZER, str(path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 and WINDOWS:
            pytest.skip(f"Windows refused a second writer on an open file: {proc.stderr[-500:]}")
        assert proc.returncode == 0, proc.stderr
        assert h.modified()
        with pytest.raises(TinyH5Error) as info:
            inspect_node(h, "/grow")
        assert isinstance(info.value, FileChangedError), repr(info.value)
        assert not isinstance(info.value, CorruptFileError)
        assert info.value.hint == "Use Refresh to read the file again."
        h.refresh()
        assert inspect_node(h, "/grow").shape == (30_000,)

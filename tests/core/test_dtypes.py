"""tinyh5.core.dtypes: every row of the short-string table, long texts, compound flattening,
read dtypes checked against real HDF5 reads, to_native and describe_dtype.

All files are small ad-hoc files in tmp. Values are read only inside ``allow_direct_reads``
and compared with the arrays that were written.
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, get_args

import h5py
import numpy as np
import pytest
from h5py import h5d, h5s, h5t

from tests.guard import allow_direct_reads, read_counts, reset_read_counts
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import (
    ByteOrder,
    DtypeInfo,
    HDF5Class,
    describe_dtype,
    describe_type,
    repair_vlen,
    swapped_vlen_paths,
    to_native,
)
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB

# Every platform TinyH5 targets is little-endian; the expected strings below rely on it.
pytestmark = pytest.mark.skipif(sys.byteorder != "little", reason="needs a little-endian host")

FLAGS = (
    "is_object",
    "has_vlen",
    "has_refs",
    "is_bitfield",
    "is_enum",
    "is_bool",
    "is_complex",
    "is_string",
)
INT_NAMES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
FLOAT_NAMES = ("float16", "float32", "float64")
X87_VALUES = (1.0, -2.5, math.pi, 1e300, 0.0)
ENUM_BE = h5py.enum_dtype({"LOW": -3, "HIGH": 300}, basetype=">i2")
NESTED = np.dtype(
    [
        ("id", "<i4"),
        ("pos", [("x", "<f8"), ("y", "<f8")]),
        ("vals", "<f4", (3,)),
        ("note", h5py.string_dtype()),
    ]
)
NESTED_BE = np.dtype(
    [("a", ">i4"), ("b", [("x", ">f8"), ("e", ENUM_BE)]), ("arr", ">f4", (3,)), ("c", ">c8")]
)


# --------------------------------------------------------------------------------------------
# The type zoo: one small file holding every datatype the viewer must describe


def x87_type() -> Any:
    """An x87 80-bit extended-precision type padded to 16 bytes (Linux x86_64 long double)."""
    tid = h5t.NATIVE_DOUBLE.copy()
    tid.set_size(16)
    tid.set_precision(80)
    tid.set_fields(79, 64, 15, 0, 64)
    tid.set_ebias(16383)
    tid.set_norm(h5t.NORM_NONE)
    return tid


def h5py_dtype(tid: Any) -> np.dtype[Any] | None:
    """h5py's NumPy mapping of an HDF5 type; None if it has none."""
    try:
        dtype: np.dtype[Any] = np.dtype(tid.dtype)
    except Exception:  # h5py raises TypeError/ValueError for types NumPy cannot hold
        return None
    return dtype


#: h5py maps the x87 type to np.longdouble where that is the 80-bit format (Linux x86_64).
#: Elsewhere (this macOS arm64 machine, Windows, Linux aarch64) NumPy cannot hold it.
X87_NUMPY = h5py_dtype(x87_type())
X87_STR = None if X87_NUMPY is None else X87_NUMPY.str
#: Likewise IEEE binary128 maps to np.longdouble only where that is the quad format.
QUAD_NUMPY = h5py_dtype(h5t.IEEE_F128BE)


def x87_bytes(values: Sequence[float]) -> np.ndarray[Any, Any]:
    """Encode floats as little-endian x87 extended precision (explicit integer bit)."""
    raw = bytearray()
    for value in values:
        if value == 0.0:
            raw += bytes(16)
            continue
        mantissa, exponent = math.frexp(abs(value))  # value = mantissa * 2**exponent
        bits = int(mantissa * 2.0**64) | ((exponent - 1 + 16383) << 64)
        if value < 0:
            bits |= 1 << 79
        raw += bits.to_bytes(16, "little")
    return np.frombuffer(bytes(raw), dtype=np.uint8).copy()


def low_level(f: h5py.File, name: str, tid: Any, shape: tuple[int, ...]) -> Any:
    return h5d.create(f.id, name.encode(), tid, h5s.create_simple(shape))


@dataclass
class TypeZoo:
    path: Path
    #: What a read through ``read_dtype`` must return (written arrays, in read form).
    expected: dict[str, np.ndarray[Any, Any]] = field(default_factory=dict)

    def info(self, name: str) -> DtypeInfo:
        with h5py.File(self.path, "r") as f:
            return describe_type(f[name].id.get_type())


def _build_zoo(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    expected: dict[str, np.ndarray[Any, Any]] = {}
    with h5py.File(path, "w") as f:

        def put(name: str, data: np.ndarray[Any, Any], dtype: Any = None) -> None:
            f.create_dataset(name, data=data, dtype=dtype)
            expected[name] = data

        for name in INT_NAMES:
            limits = np.iinfo(name)
            put(name, np.array([limits.min, 0, limits.max], dtype=name))
        for name in FLOAT_NAMES:
            put(name, np.array([0.0, -1.5, 3.25], dtype=name))
        put("be_f8", np.array([1.5, -2.0, 1e300], ">f8"))
        put("be_i4", np.array([1, -2, 2**31 - 1], ">i4"))
        put("be_u2", np.array([1, 258, 65535], ">u2"))
        put("complex64", np.array([1 + 2j, -3.5 + 0.25j], np.complex64))
        put("complex128", np.array([1 + 2j, -3.5 + 0.25j], np.complex128))
        put("be_complex128", np.array([1 + 2j, -3.5 + 0.25j], ">c16"))
        put("bool", np.array([True, False, True]))
        rgb = h5py.enum_dtype({"RED": 0, "GREEN": 1, "BLUE": 2}, basetype="i1")
        put("enum_i1", np.array([0, 2, 1], dtype=rgb))
        put("enum_be", np.array([300, -3], dtype=ENUM_BE))
        many = h5py.enum_dtype({f"L{i:03d}": i for i in range(100)}, basetype="u1")
        put("enum_many", np.array([0, 99], dtype=many))
        put("fixed_ascii", np.array([b"abc", b"0123456789"], "S10"))
        # HDF5 does not convert between character sets: the array carries the UTF-8 type.
        put("fixed_utf8", np.array(["ü".encode(), b"xyz"], dtype=h5py.string_dtype("utf-8", 10)))
        f.create_dataset("vlen_utf8", data=["", "héllo", "🙂"], dtype=h5py.string_dtype())
        expected["vlen_utf8"] = np.array([b"", "héllo".encode(), "🙂".encode()], dtype=object)
        f.create_dataset("vlen_ascii", data=[b"a", b"", b"xyz"], dtype=h5py.string_dtype("ascii"))
        expected["vlen_ascii"] = np.array([b"a", b"", b"xyz"], dtype=object)
        ragged = [np.array([1, 2, 3], np.int32), np.array([], np.int32), np.array([7], np.int32)]
        vlen = f.create_dataset("vlen_int32", shape=(3,), dtype=h5py.vlen_dtype(np.int32))
        for i, row in enumerate(ragged):
            vlen[i] = row
        expected["vlen_int32"] = np.empty(3, dtype=object)
        for i, row in enumerate(ragged):
            expected["vlen_int32"][i] = row
        simple = np.zeros(3, [("id", "<i8"), ("value", "<f8"), ("flag", "?")])
        simple["id"] = [1, 2, 3]
        simple["value"] = [0.5, -1.0, 2.0]
        simple["flag"] = [True, False, True]
        put("compound_simple", simple)
        nested = np.zeros(2, NESTED)
        nested["id"] = [7, 8]
        nested["pos"]["x"] = [1.0, 2.0]
        nested["pos"]["y"] = [-1.0, -2.0]
        nested["vals"] = [[1, 2, 3], [4, 5, 6]]
        nested["note"] = ["first", "ünïcode"]
        f.create_dataset("compound_nested", data=nested)
        expected["compound_nested"] = nested
        nested_be = np.zeros(2, NESTED_BE)
        nested_be["a"] = [1, -2]
        nested_be["b"]["x"] = [0.5, 1.5]
        nested_be["b"]["e"] = [-3, 300]
        nested_be["arr"] = [[1, 2, 3], [4, 5, 6]]
        nested_be["c"] = [1 + 1j, 2 - 2j]
        put("compound_be", nested_be)
        grid = np.arange(24, dtype="<f4").reshape(2, 3, 4)
        f.create_dataset("array_3x4", shape=(2,), dtype=np.dtype(("<f4", (3, 4))))[...] = grid
        expected["array_3x4"] = grid
        put("opaque16", np.frombuffer(bytes(range(32)), dtype="V16").copy())
        stamps = np.array(["2020-01-01", "2021-06-01"], "M8[ns]")
        put("dt64", stamps.astype(h5py.opaque_dtype(stamps.dtype)))

        tagged = h5t.create(h5t.OPAQUE, 16)
        tagged.set_tag(b"tinyh5:uuid")
        raw16 = np.frombuffer(bytes(range(100, 132)), dtype="V16").copy()
        low_level(f, "opaque_tagged", tagged, (2,)).write(h5s.ALL, h5s.ALL, raw16, mtype=tagged)
        expected["opaque_tagged"] = raw16
        for name, ftype, values in (
            ("bitfield8", h5t.STD_B8LE, np.array([1, 2, 200], "u1")),
            ("bitfield16", h5t.STD_B16LE, np.array([1, 258, 65535], "<u2")),
            ("bitfield16_be", h5t.STD_B16BE, np.array([1, 258, 65535], ">u2")),
        ):
            # HDF5 has no integer -> bitfield conversion: write with the file type itself.
            low_level(f, name, ftype, (3,)).write(h5s.ALL, h5s.ALL, values, mtype=ftype)
            expected[name] = values
        targets = f.create_dataset("ref_target", data=np.arange(10, dtype=np.int32))
        refs = f.create_dataset("obj_refs", shape=(2,), dtype=h5py.ref_dtype)
        refs[0] = targets.ref
        refs[1] = f["int8"].ref
        regions = f.create_dataset("region_refs", shape=(1,), dtype=h5py.regionref_dtype)
        regions[0] = targets.regionref[2:5]

        time64 = np.array([1, 2, 1_700_000_000], "<i8")
        low_level(f, "time64", h5t.UNIX_D64LE, (3,)).write(
            h5s.ALL, h5s.ALL, time64, mtype=h5t.UNIX_D64LE
        )
        expected["time64"] = time64
        time32 = np.array([5, 6], ">i4")
        low_level(f, "time32_be", h5t.UNIX_D32BE, (2,)).write(
            h5s.ALL, h5s.ALL, time32, mtype=h5t.UNIX_D32BE
        )
        expected["time32_be"] = time32
        ld = x87_type()
        low_level(f, "x87", ld, (len(X87_VALUES),)).write(
            h5s.ALL, h5s.ALL, x87_bytes(X87_VALUES), mtype=ld
        )
        expected["x87"] = np.array(X87_VALUES)

        values = np.array([1 + 2j, 3 - 1j, -0.5 + 0.25j])
        for name, ftype, mtype, mem in (
            ("native_c8", h5t.NATIVE_FLOAT_COMPLEX, h5t.NATIVE_FLOAT_COMPLEX, np.complex64),
            ("native_c16", h5t.NATIVE_DOUBLE_COMPLEX, h5t.NATIVE_DOUBLE_COMPLEX, np.complex128),
            ("native_c16_be", h5t.COMPLEX_IEEE_F64BE, h5t.NATIVE_DOUBLE_COMPLEX, np.complex128),
            ("native_c4", h5t.COMPLEX_IEEE_F16LE, h5t.NATIVE_FLOAT_COMPLEX, np.complex64),
        ):
            data = values.astype(mem)
            low_level(f, name, ftype, (3,)).write(h5s.ALL, h5s.ALL, data, mtype=mtype)
            expected[name] = data

        # PyTables-style table with an HDF5 TIME column, and a compound with a long double.
        tcomp = h5t.create(h5t.COMPOUND, 16)
        tcomp.insert(b"ts", 0, h5t.UNIX_D64LE)
        tcomp.insert(b"v", 8, h5t.IEEE_F64LE)
        rows = np.zeros(2, [("ts", "<i8"), ("v", "<f8")])
        rows["ts"] = [10, 20]
        rows["v"] = [1.5, 2.5]
        low_level(f, "time_compound", tcomp, (2,)).write(h5s.ALL, h5s.ALL, rows, mtype=tcomp)
        expected["time_compound"] = rows
        lcomp = h5t.create(h5t.COMPOUND, 32)
        lcomp.insert(b"id", 0, h5t.STD_I32LE)
        lcomp.insert(b"ld", 16, x87_type())
        lrows = np.zeros(2, [("id", "<i4"), ("pad", "V12"), ("ld", "V16")])
        lrows["id"] = [1, 2]
        lrows["ld"] = x87_bytes((0.25, -8.0)).view("V16")
        low_level(f, "x87_compound", lcomp, (2,)).write(h5s.ALL, h5s.ALL, lrows, mtype=lcomp)
        expected["x87_compound"] = np.array([(1, 0.25), (2, -8.0)], [("id", "<i4"), ("ld", "<f8")])

        bf16 = h5t.IEEE_F32LE.copy()
        bf16.set_fields(15, 7, 8, 0, 7)
        bf16.set_offset(0)
        bf16.set_precision(16)
        bf16.set_size(2)
        bf16.set_ebias(127)
        floats = np.array([1.0, -2.0, 0.15625], np.float32)
        low_level(f, "bfloat16", bf16, (3,)).write(h5s.ALL, h5s.ALL, floats, mtype=h5t.NATIVE_FLOAT)
        expected["bfloat16"] = floats
        int24 = h5t.STD_I32LE.copy()
        int24.set_size(3)
        int24.set_precision(24)
        ints = np.array([1, -2, 2**23 - 1], np.int32)
        low_level(f, "int24", int24, (3,)).write(h5s.ALL, h5s.ALL, ints, mtype=h5t.NATIVE_INT32)
        expected["int24"] = ints
        uint128 = h5t.STD_U64LE.copy()
        uint128.set_size(16)
        uint128.set_precision(128)
        low_level(f, "uint128", uint128, (2,))
        h5t.py_create(NESTED).commit(f.id, b"committed_compound")
        f["int16"].attrs["units"] = np.array([1.5, 2.5], ">f4")
    return expected


@pytest.fixture(scope="module")
def zoo(tmp_path_factory: pytest.TempPathFactory) -> TypeZoo:
    path = tmp_path_factory.mktemp("dtypes") / "types.h5"
    return TypeZoo(path, _build_zoo(path))


# --------------------------------------------------------------------------------------------
# The short-string table (contract section 4.4), one row per dataset

LE = "little"
BE = "big"
NONE = "none"
ENUM = frozenset({"is_enum"})
STR = frozenset({"is_string"})
VLEN_STR = frozenset({"is_string", "is_object", "has_vlen"})
VLEN = frozenset({"is_object", "has_vlen"})
REF = frozenset({"is_object", "has_refs"})
BITS = frozenset({"is_bitfield"})
CPLX = frozenset({"is_complex"})


class Row(NamedTuple):
    """One row of the short-string table: what describe_type says about a zoo dataset."""

    name: str
    short: str
    hdf5_class: str
    numpy: str | None  #: h5py's dtype; None: h5py cannot map it (not checked for containers)
    read: str | None  #: read_dtype; None: not checked by the table
    order: str
    flags: frozenset[str] = frozenset()  #: the boolean flags that are True


TABLE: list[Row] = [
    Row("int8", "int8", "integer", "i1", "i1", NONE),
    Row("int16", "int16", "integer", "<i2", "<i2", LE),
    Row("int32", "int32", "integer", "<i4", "<i4", LE),
    Row("int64", "int64", "integer", "<i8", "<i8", LE),
    Row("uint8", "uint8", "integer", "u1", "u1", NONE),
    Row("uint16", "uint16", "integer", "<u2", "<u2", LE),
    Row("uint32", "uint32", "integer", "<u4", "<u4", LE),
    Row("uint64", "uint64", "integer", "<u8", "<u8", LE),
    Row("float16", "float16", "float", "<f2", "<f2", LE),
    Row("float32", "float32", "float", "<f4", "<f4", LE),
    Row("float64", "float64", "float", "<f8", "<f8", LE),
    Row("be_f8", "float64 (big-endian)", "float", ">f8", "<f8", BE),
    Row("be_i4", "int32 (big-endian)", "integer", ">i4", "<i4", BE),
    Row("be_u2", "uint16 (big-endian)", "integer", ">u2", "<u2", BE),
    Row("x87", "long double (16 bytes)", "float", X87_STR, X87_STR or "<f8", LE),
    Row("complex64", "complex64", "compound", "<c8", "<c8", LE, CPLX),
    Row("complex128", "complex128", "compound", "<c16", "<c16", LE, CPLX),
    Row("be_complex128", "complex128 (big-endian)", "compound", ">c16", "<c16", BE, CPLX),
    Row("native_c8", "complex64", "complex", "<c8", "<c8", LE, CPLX),
    Row("native_c16", "complex128", "complex", "<c16", "<c16", LE, CPLX),
    # Kept in file order: HDF5 cannot convert it into h5py's '<c16' compound memory type.
    Row("native_c16_be", "complex128 (big-endian)", "complex", ">c16", ">c16", BE, CPLX),
    Row("native_c4", "complex32", "complex", None, "<c8", LE, CPLX),
    Row("bool", "bool", "enum", "?", "?", NONE, frozenset({"is_bool"})),
    Row("enum_i1", "enum int8 (3 labels)", "enum", "i1", "i1", NONE, ENUM),
    Row("enum_be", "enum int16 (2 labels) (big-endian)", "enum", ">i2", "<i2", BE, ENUM),
    Row("enum_many", "enum uint8 (100 labels)", "enum", "u1", "u1", NONE, ENUM),
    Row("fixed_ascii", "string[10] (ascii)", "string", "S10", "S10", NONE, STR),
    Row("fixed_utf8", "string[10] (utf-8)", "string", "S10", "S10", NONE, STR),
    Row("vlen_utf8", "string (vlen, utf-8)", "string", "O", "O", NONE, VLEN_STR),
    Row("vlen_ascii", "string (vlen, ascii)", "string", "O", "O", NONE, VLEN_STR),
    Row("vlen_int32", "vlen int32[]", "vlen", "O", "O", LE, VLEN),
    Row("compound_simple", "compound (3 fields)", "compound", None, None, LE),
    Row(
        "compound_nested",
        "compound (4 fields)",
        "compound",
        None,
        None,
        LE,
        frozenset({"has_vlen"}),
    ),
    Row("array_3x4", "float32[3×4]", "array", None, None, LE),
    Row("opaque16", "opaque[16]", "opaque", "V16", "V16", NONE),
    Row("opaque_tagged", "opaque[16] 'tinyh5:uuid'", "opaque", "V16", "V16", NONE),
    Row("dt64", "opaque[8] 'NUMPY:<M8[ns]'", "opaque", "<M8[ns]", "<M8[ns]", NONE),
    Row("bitfield8", "bitfield8", "bitfield", "u1", "u1", NONE, BITS),
    Row("bitfield16", "bitfield16", "bitfield", "<u2", "<u2", LE, BITS),
    # Kept in file order: HDF5 cannot convert a big-endian bitfield to a native integer.
    Row("bitfield16_be", "bitfield16 (big-endian)", "bitfield", ">u2", ">u2", BE, BITS),
    Row("obj_refs", "object reference", "reference", "O", "O", NONE, REF),
    Row("region_refs", "region reference", "reference", "O", "O", NONE, REF),
    Row("time64", "time (8 bytes)", "time", None, "V8", LE),
    Row("time32_be", "time (4 bytes) (big-endian)", "time", None, "V4", BE),
    Row("bfloat16", "bfloat16", "float", "<f4", "<f4", LE),
    Row("int24", "int24", "integer", None, "<i4", LE),
    Row("uint128", "uint128", "integer", None, "<f8", LE),
]


@pytest.mark.parametrize("row", TABLE, ids=[row.name for row in TABLE])
def test_short_table(zoo: TypeZoo, row: Row) -> None:
    info = zoo.info(row.name)
    assert info.short == row.short
    assert info.hdf5_class == row.hdf5_class
    assert info.byte_order == row.order
    assert {flag for flag in FLAGS if getattr(info, flag)} == row.flags
    assert info.unsupported_reason is None
    assert info.read_dtype is not None
    if row.numpy is not None:
        assert info.numpy == np.dtype(row.numpy)
    if row.read is not None:
        assert info.read_dtype == np.dtype(row.read)
    if row.hdf5_class in ("compound", "array"):
        assert info.numpy is not None
        assert info.read_dtype == to_native(info.numpy)
    elif row.numpy is None:
        assert info.numpy is None


def test_table_covers_every_class_and_zoo_dataset(zoo: TypeZoo) -> None:
    """Every HDF5 class appears in the table except "unknown", and no zoo dataset is left out
    (the zoo's extra datasets are checked by the dedicated tests below)."""
    assert set(get_args(HDF5Class)) - {row.hdf5_class for row in TABLE} == {"unknown"}
    extra = {"ref_target", "compound_be", "time_compound", "x87_compound", "committed_compound"}
    with h5py.File(zoo.path, "r") as f:
        names = set(f)
    assert names - {row.name for row in TABLE} == extra


def test_sizes(zoo: TypeZoo) -> None:
    assert [zoo.info(n).size for n in INT_NAMES] == [1, 2, 4, 8, 1, 2, 4, 8]
    assert zoo.info("x87").size == 16
    assert zoo.info("fixed_utf8").size == 10
    assert zoo.info("array_3x4").size == 48
    assert zoo.info("compound_nested").size == NESTED.itemsize
    assert zoo.info("time32_be").size == 4


# --------------------------------------------------------------------------------------------
# read_dtype really works: values read through it equal the values written


def _norm(value: Any) -> Any:
    """Plain Python form for comparisons (bytes decoded, arrays and tuples as lists)."""
    if isinstance(value, np.ndarray):
        return _norm(value.tolist())
    if isinstance(value, list | tuple):
        return [_norm(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="backslashreplace")
    if isinstance(value, np.generic):
        return _norm(value.item())
    return value


HIGH_LEVEL = [
    *INT_NAMES,
    *FLOAT_NAMES,
    "be_f8",
    "be_i4",
    "be_u2",
    "complex64",
    "complex128",
    "be_complex128",
    "native_c8",
    "native_c16",
    "native_c16_be",
    "bool",
    "enum_i1",
    "enum_be",
    "enum_many",
    "fixed_ascii",
    "fixed_utf8",
    "vlen_utf8",
    "vlen_ascii",
    "vlen_int32",
    "compound_simple",
    "compound_nested",
    "compound_be",
    "array_3x4",
    "opaque16",
    "dt64",
    "bitfield8",
    "bitfield16",
    "bitfield16_be",
    "bfloat16",
]


@pytest.mark.parametrize("name", HIGH_LEVEL)
def test_read_dtype_reads_written_values(zoo: TypeZoo, name: str) -> None:
    """The Slicer's path: ``dset.astype(info.read_dtype)[sel]`` converts inside HDF5."""
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        dset = f[name]
        info = describe_type(dset.id.get_type())
        assert info.read_dtype is not None
        got = dset.astype(info.read_dtype)[...]
    assert got.dtype == info.read_dtype.base  # sub-array dtypes become trailing dimensions
    assert _norm(got) == _norm(zoo.expected[name])


def test_read_dtype_is_native_where_hdf5_converts(zoo: TypeZoo) -> None:
    for name in HIGH_LEVEL:
        info = zoo.info(name)
        assert info.read_dtype is not None
        if name in ("bitfield16_be", "native_c16_be"):
            assert not info.read_dtype.isnative
        else:
            assert info.read_dtype.isnative, name


def test_describe_reads_no_values(zoo: TypeZoo) -> None:
    reset_read_counts()
    with h5py.File(zoo.path, "r") as f:
        infos = [describe_type(f[name].id.get_type()) for name in f if name != "committed_compound"]
    assert len(infos) > 40
    assert sum(read_counts().values()) == 0


def test_x87_long_double_converts_to_float64(zoo: TypeZoo) -> None:
    info = zoo.info("x87")
    assert info.short == "long double (16 bytes)"
    assert info.size == 16
    assert info.long == "long double (16 bytes): 80-bit x87 extended precision"
    if X87_NUMPY is None:  # NumPy has no 80-bit float here (this machine: macOS arm64)
        assert info.numpy is None
        assert info.read_dtype == np.dtype(np.float64)
        assert info.conversion_note == "80-bit long double shown as float64"
    else:  # Linux x86_64: h5py maps it to np.longdouble, which is read as it is
        assert info.numpy == X87_NUMPY
        assert info.read_dtype == X87_NUMPY
        assert info.conversion_note is None
    assert info.read_dtype is not None
    # HDF5 converts the 80-bit format itself: a float64 memory type gives the exact values.
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        dsid = f["x87"].id
        out = np.zeros(len(X87_VALUES), np.float64)
        dsid.read(h5s.ALL, h5s.ALL, out, mtype=h5t.NATIVE_DOUBLE)
        via_read_dtype = np.zeros(len(X87_VALUES), info.read_dtype)
        dsid.read(h5s.ALL, h5s.ALL, via_read_dtype, mtype=h5t.py_create(info.read_dtype))
    assert out.tolist() == list(X87_VALUES)
    assert [float(v) for v in via_read_dtype] == list(X87_VALUES)


def test_ieee_quad_is_long_double_too(tmp_path: Path) -> None:
    path = tmp_path / "quad.h5"
    with h5py.File(path, "w") as f:
        low_level(f, "q", h5t.IEEE_F128BE, (2,)).write(
            h5s.ALL, h5s.ALL, np.array([1.5, -3.25]), mtype=h5t.NATIVE_DOUBLE
        )
    with h5py.File(path, "r") as f:
        info = describe_type(f["q"].id.get_type())
        assert info.read_dtype is not None
        with allow_direct_reads():
            out = np.zeros(2, info.read_dtype)
            f["q"].id.read(h5s.ALL, h5s.ALL, out, mtype=h5t.py_create(info.read_dtype))
    assert info.short == "long double (16 bytes) (big-endian)"
    assert info.byte_order == "big"
    assert info.long.endswith("IEEE 754 binary128 (quadruple precision)")
    if QUAD_NUMPY is None:  # this machine: NumPy has no quad float
        assert info.read_dtype == np.dtype(np.float64)
        assert info.conversion_note == "128-bit long double shown as float64"
    else:  # Linux aarch64 / ppc64le: np.longdouble is binary128
        assert info.read_dtype == to_native(QUAD_NUMPY)
        assert info.conversion_note is None
    assert [float(v) for v in out] == [1.5, -3.25]


def test_complex32_widens_through_native_complex(zoo: TypeZoo) -> None:
    info = zoo.info("native_c4")
    assert info.conversion_note == "complex32 shown as complex64"
    assert info.long == "complex32, HDF5 complex type of two float16 parts"
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        out = np.zeros(3, np.complex64)
        f["native_c4"].id.read(h5s.ALL, h5s.ALL, out, mtype=h5t.NATIVE_FLOAT_COMPLEX)
    assert out.tolist() == zoo.expected["native_c4"].tolist()


def test_complex_long_texts(zoo: TypeZoo) -> None:
    assert zoo.info("complex64").long == (
        "complex64, stored as compound {r: float32 @0, i: float32 @4}"
    )
    assert zoo.info("be_complex128").long == (
        "complex128 (big-endian), stored as compound {r: float64 @0, i: float64 @8}"
    )
    assert zoo.info("native_c16_be").long == (
        "complex128 (big-endian), HDF5 complex type of two float64 parts"
    )
    for name in ("complex64", "native_c8"):
        info = zoo.info(name)
        assert info.fields == ()
        assert info.flat_fields == ()


def test_time_type_is_raw_bytes(zoo: TypeZoo) -> None:
    info = zoo.info("time64")
    assert info.long == "time (8 bytes), H5T_UNIX_D64LE"
    assert info.conversion_note == "time values shown as raw bytes"
    assert zoo.info("time32_be").long == "time (4 bytes) (big-endian), H5T_UNIX_D32BE"
    # HDF5 has no conversion out of TIME: the file type itself is the memory type.
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        dsid = f["time64"].id
        assert info.read_dtype is not None
        raw = np.zeros(3, info.read_dtype)
        dsid.read(h5s.ALL, h5s.ALL, raw, mtype=dsid.get_type())
    assert raw.tobytes() == zoo.expected["time64"].tobytes()


def test_time_member_in_compound(zoo: TypeZoo) -> None:
    info = zoo.info("time_compound")
    assert info.numpy is None
    assert info.read_dtype == np.dtype([("ts", "V8"), ("v", "<f8")])
    assert info.conversion_note == "ts: time values shown as raw bytes"
    assert info.long == "compound (2 fields, 16 bytes)\n  ts: time (8 bytes) @0\n  v: float64 @8"
    # Read with the file's member type for the raw member and a native type for the other.
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        dsid = f["time_compound"].id
        mtype = h5t.create(h5t.COMPOUND, 16)
        mtype.insert(b"ts", 0, dsid.get_type().get_member_type(0))
        mtype.insert(b"v", 8, h5t.NATIVE_DOUBLE)
        assert info.read_dtype is not None
        out = np.zeros(2, info.read_dtype)
        dsid.read(h5s.ALL, h5s.ALL, out, mtype=mtype)
    assert out["v"].tolist() == [1.5, 2.5]
    assert out["ts"].tobytes() == zoo.expected["time_compound"]["ts"].tobytes()


def test_long_double_member_in_compound(zoo: TypeZoo) -> None:
    info = zoo.info("x87_compound")
    assert [(m.dotted, m.offset, m.type.short) for m in info.flat_fields] == [
        ("id", 0, "int32"),
        ("ld", 16, "long double (16 bytes)"),
    ]
    if X87_NUMPY is None:
        # h5py cannot map the member, so neither the compound: packed by name, HDF5 converts.
        assert info.numpy is None
        assert info.read_dtype == np.dtype([("id", "<i4"), ("ld", "<f8")])
        assert info.conversion_note == "ld: 80-bit long double shown as float64"
    else:
        assert info.numpy is not None
        assert info.read_dtype == to_native(info.numpy)
        assert info.conversion_note is None
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        assert info.read_dtype is not None
        out = np.zeros(2, info.read_dtype)
        f["x87_compound"].id.read(h5s.ALL, h5s.ALL, out, mtype=h5t.py_create(info.read_dtype))
    assert [(int(i), float(v)) for i, v in zip(out["id"], out["ld"], strict=True)] == (
        zoo.expected["x87_compound"].tolist()
    )


def test_odd_integer_sizes(zoo: TypeZoo) -> None:
    int24 = zoo.info("int24")
    assert int24.conversion_note == "int24 shown as int32"
    assert int24.long == "int24"
    uint128 = zoo.info("uint128")
    assert uint128.conversion_note == "uint128 shown as float64 (rounded beyond 2**53)"
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        assert int24.read_dtype is not None
        out = np.zeros(3, int24.read_dtype)
        f["int24"].id.read(h5s.ALL, h5s.ALL, out, mtype=h5t.py_create(int24.read_dtype))
    assert out.tolist() == zoo.expected["int24"].tolist()


def test_reduced_precision_integer_long_text() -> None:
    tid = h5t.STD_U16LE.copy()
    tid.set_precision(12)
    tid.set_offset(2)
    info = describe_type(tid)
    assert info.short == "uint16"
    assert info.long == "uint16, 12 significant bits at bit offset 2"
    assert info.read_dtype == np.dtype("<u2")


def test_bfloat16_and_float8(zoo: TypeZoo) -> None:
    info = zoo.info("bfloat16")
    assert info.conversion_note == "bfloat16 shown as float32"
    assert info.long == (
        "bfloat16: 16-bit float, sign bit 15, 8-bit exponent at bit 7 (bias 127), "
        "7-bit mantissa at bit 0"
    )
    e4m3 = h5t.IEEE_F16LE.copy()
    e4m3.set_fields(7, 3, 4, 0, 3)
    e4m3.set_offset(0)
    e4m3.set_precision(8)
    e4m3.set_size(1)
    e4m3.set_ebias(7)
    fp8 = describe_type(e4m3)
    assert fp8.short == "float8 e4m3"
    assert fp8.byte_order == "none"
    custom = h5t.IEEE_F64LE.copy()
    custom.set_ebias(1000)
    other = describe_type(custom)
    assert other.short == "float64 (custom)"
    assert "bias 1000" in other.long


# --------------------------------------------------------------------------------------------
# Compounds, enums, strings, arrays, references


def test_compound_simple(zoo: TypeZoo) -> None:
    info = zoo.info("compound_simple")
    assert [(m.name, m.dotted, m.offset, m.type.short) for m in info.fields] == [
        ("id", "id", 0, "int64"),
        ("value", "value", 8, "float64"),
        ("flag", "flag", 16, "bool"),
    ]
    assert info.flat_fields == info.fields
    assert info.long == (
        "compound (3 fields, 17 bytes)\n  id: int64 @0\n  value: float64 @8\n  flag: bool @16"
    )
    assert info.conversion_note is None


def test_compound_nested_flattening(zoo: TypeZoo) -> None:
    info = zoo.info("compound_nested")
    assert [(m.name, m.offset) for m in info.fields] == [
        ("id", 0),
        ("pos", 4),
        ("vals", 20),
        ("note", 32),
    ]
    flat = [(m.name, m.dotted, m.offset, m.type.short) for m in info.flat_fields]
    assert flat == [
        ("id", "id", 0, "int32"),
        ("x", "pos.x", 4, "float64"),
        ("y", "pos.y", 12, "float64"),
        ("vals", "vals", 20, "float32[3]"),
        ("note", "note", 32, "string (vlen, utf-8)"),
    ]
    pos = info.fields[1].type
    assert [(m.dotted, m.offset) for m in pos.fields] == [("x", 0), ("y", 8)]
    assert info.long == (
        "compound (4 fields, 40 bytes)\n"
        "  id: int32 @0\n"
        "  pos: compound (2 fields) @4\n"
        "    x: float64 @4\n"
        "    y: float64 @12\n"
        "  vals: float32[3] @20\n"
        "  note: string (vlen, utf-8) @32"
    )
    assert info.has_vlen
    assert not info.is_object


def test_compound_big_endian_members(zoo: TypeZoo) -> None:
    info = zoo.info("compound_be")
    assert info.byte_order == "big"
    assert [m.dotted for m in info.flat_fields] == ["a", "b.x", "b.e", "arr", "c"]
    assert info.long == (
        "compound (4 fields, 34 bytes)\n"
        "  a: int32 (big-endian) @0\n"
        "  b: compound (2 fields) @4\n"
        "    x: float64 (big-endian) @4\n"
        "    e: enum int16 (2 labels) (big-endian) @12\n"
        "  arr: float32[3] (big-endian) @14\n"
        "  c: complex64 (big-endian) @26"
    )
    assert info.read_dtype is not None
    assert info.read_dtype.isnative
    assert h5py.check_enum_dtype(info.read_dtype["b"]["e"]) == {"LOW": -3, "HIGH": 300}


def test_compound_with_big_endian_bitfield_member(tmp_path: Path) -> None:
    """Members keep their own read rules: the bitfield stays big-endian, the int is swapped."""
    ctype = h5t.create(h5t.COMPOUND, 6)
    ctype.insert(b"flags", 0, h5t.STD_B16BE)
    ctype.insert(b"n", 2, h5t.STD_I32BE)
    rows = np.zeros(2, [("flags", ">u2"), ("n", ">i4")])
    rows["flags"] = [1, 258]
    rows["n"] = [-5, 70000]
    path = tmp_path / "bits.h5"
    with h5py.File(path, "w") as f:
        low_level(f, "rows", ctype, (2,)).write(h5s.ALL, h5s.ALL, rows, mtype=ctype)
    with h5py.File(path, "r") as f:
        info = describe_type(f["rows"].id.get_type())
        assert info.read_dtype == np.dtype({"names": ["flags", "n"], "formats": [">u2", "<i4"]})
        with allow_direct_reads():
            got = f["rows"].astype(info.read_dtype)[...]
    assert got.tolist() == rows.tolist()


def test_wide_compound(tmp_path: Path) -> None:
    dtype = np.dtype([(f"c{i:04d}", "<f4") for i in range(3000)])
    started = time.perf_counter()
    info = describe_dtype(dtype)
    seconds = time.perf_counter() - started
    assert info.short == "compound (3000 fields)"
    assert len(info.flat_fields) == 3000
    assert info.flat_fields[-1].offset == 2999 * 4
    assert len(info.long.splitlines()) == 3001
    assert info.read_dtype is info.numpy
    assert seconds < 2.0  # measured 35-56 ms on an M-series Mac (best of 5, loaded)


def test_long_text_is_capped() -> None:
    inner = np.dtype([("a", "u1"), ("b", "u1")])
    dtype = np.dtype([(f"g{i:05d}", inner) for i in range(3400)])  # 3400 + 6800 = 10,200 lines
    info = describe_dtype(dtype)
    lines = info.long.splitlines()
    assert len(lines) == 1 + 10_000 + 1
    assert lines[-1] == "  … 200 more members"
    assert len(info.flat_fields) == 6800


def test_enums(zoo: TypeZoo) -> None:
    rgb = zoo.info("enum_i1")
    assert rgb.long == "enum int8 {RED=0, GREEN=1, BLUE=2}"
    assert dict(rgb.enum_labels or {}) == {0: "RED", 1: "GREEN", 2: "BLUE"}
    assert h5py.check_enum_dtype(rgb.read_dtype) == {"RED": 0, "GREEN": 1, "BLUE": 2}
    big = zoo.info("enum_be")
    assert big.long == "enum int16 (big-endian) {LOW=-3, HIGH=300}"
    assert dict(big.enum_labels or {}) == {-3: "LOW", 300: "HIGH"}
    assert big.read_dtype is not None
    assert big.read_dtype.isnative
    assert h5py.check_enum_dtype(big.read_dtype) == {"LOW": -3, "HIGH": 300}
    many = zoo.info("enum_many")
    labels = ", ".join(f"L{i:03d}={i}" for i in range(64))
    assert many.long == f"enum uint8 {{{labels}, …}}"
    assert len(many.enum_labels or {}) == 100
    boolean = zoo.info("bool")
    assert boolean.long == "bool (HDF5 enum int8 {FALSE=0, TRUE=1})"
    assert boolean.enum_labels is None
    assert not boolean.is_enum


def test_enum_labels_mapping(zoo: TypeZoo) -> None:
    labels = zoo.info("enum_i1").enum_labels
    assert labels is not None
    assert labels[2] == "BLUE"
    assert list(labels) == [0, 1, 2]
    assert len(labels) == 3
    assert labels == {0: "RED", 1: "GREEN", 2: "BLUE"}
    assert labels != {0: "RED"}
    not_a_mapping: object = [0, 1, 2]
    assert labels != not_a_mapping
    assert hash(labels) == hash(zoo.info("enum_i1").enum_labels)
    assert repr(labels) == "EnumLabels({0: 'RED', 1: 'GREEN', 2: 'BLUE'})"
    with pytest.raises(TypeError):
        labels[3] = "X"  # type: ignore[index]


def test_strings(zoo: TypeZoo) -> None:
    assert zoo.info("fixed_ascii").long == "string[10] (ascii), null-padded"
    assert zoo.info("vlen_utf8").long == "string (vlen, utf-8)"
    info = zoo.info("vlen_utf8")
    assert h5py.check_string_dtype(info.read_dtype).encoding == "utf-8"
    nullterm = h5t.C_S1.copy()
    nullterm.set_size(8)
    nullterm.set_strpad(h5t.STR_NULLTERM)
    assert describe_type(nullterm).long == "string[8] (ascii), null-terminated"


def test_arrays_and_vlen(zoo: TypeZoo) -> None:
    array = zoo.info("array_3x4")
    assert array.read_dtype == np.dtype(("<f4", (3, 4)))
    assert array.long == "float32[3×4]"
    vlen = zoo.info("vlen_int32")
    assert h5py.check_vlen_dtype(vlen.read_dtype) == np.dtype("int32")
    assert vlen.long == "vlen int32[]"
    compound_array = describe_dtype(np.dtype(([("a", "<i2"), ("b", ">f4")], (2,))))
    assert compound_array.short == "compound (2 fields)[2]"
    assert compound_array.long == (
        "compound (2 fields)[2], elements: compound (2 fields, 6 bytes)\n"
        "  a: int16 @0\n  b: float32 (big-endian) @2"
    )
    assert compound_array.read_dtype == np.dtype(([("a", "<i2"), ("b", "<f4")], (2,)))
    be_array = describe_dtype(np.dtype((">i8", (5,))))
    assert be_array.short == "int64[5] (big-endian)"
    assert be_array.read_dtype == np.dtype(("<i8", (5,)))
    be_vlen = describe_dtype(h5py.vlen_dtype(np.dtype(">i4")))
    assert be_vlen.short == "vlen int32[] (big-endian)"
    assert be_vlen.byte_order == "big"
    assert h5py.check_vlen_dtype(be_vlen.read_dtype) == np.dtype("<i4")
    ref_vlen = describe_dtype(h5py.vlen_dtype(h5py.ref_dtype))
    assert ref_vlen.short == "vlen object reference[]"
    assert ref_vlen.has_refs
    assert ref_vlen.has_vlen


def test_vlen_of_unmappable_base() -> None:
    long_double = describe_type(h5t.vlen_create(x87_type()))
    assert long_double.short == "vlen long double (16 bytes)[]"
    if X87_NUMPY is None:  # this machine: the elements are converted like the base type
        assert h5py.check_vlen_dtype(long_double.read_dtype) == np.dtype(np.float64)
        assert long_double.conversion_note == "80-bit long double shown as float64"
    else:  # Linux x86_64: the base maps to np.longdouble, and so do the elements
        assert h5py.check_vlen_dtype(long_double.read_dtype) == X87_NUMPY
        assert long_double.conversion_note is None
    times = describe_type(h5t.vlen_create(h5t.UNIX_D64LE))
    assert times.read_dtype is None
    assert times.unsupported_reason == "Variable-length sequences of time (8 bytes) cannot be read."
    time_array = describe_type(h5t.array_create(h5t.UNIX_D32LE, (2, 3)))
    assert time_array.short == "time (4 bytes)[2×3]"
    assert time_array.read_dtype == np.dtype(("V4", (2, 3)))
    assert time_array.conversion_note == "time values shown as raw bytes"


@pytest.mark.xfail(
    reason="h5py 3.16 returns elements of big-endian vlen sequences without byte-swapping them",
    strict=True,
    raises=AssertionError,  # only the pinned wrong values; any other failure is a real one
)
def test_big_endian_vlen_values(tmp_path: Path) -> None:
    path = tmp_path / "vlen_be.h5"
    with h5py.File(path, "w") as f:
        dset = f.create_dataset("v", shape=(1,), dtype=h5py.vlen_dtype(np.dtype(">i4")))
        dset[0] = np.array([1, 2, 3], ">i4")
    with h5py.File(path, "r") as f:
        info = describe_type(f["v"].id.get_type())
        with allow_direct_reads():
            got = f["v"].astype(info.read_dtype)[0]
    assert got.tolist() == [1, 2, 3]


def _unswapped(values: list[int]) -> np.ndarray[Any, Any]:
    """What h5py 3.16 hands back for a big-endian vlen element: big-endian bytes labelled
    native."""
    return np.array(values, ">i4").view("<i4")


def _read_dtype(info: DtypeInfo) -> np.dtype[Any]:
    assert info.read_dtype is not None
    return info.read_dtype


def test_swapped_vlen_paths() -> None:
    be = h5py.vlen_dtype(np.dtype(">i4"))
    be_info = describe_dtype(be)
    assert swapped_vlen_paths(be_info, be) == [()]
    assert swapped_vlen_paths(be_info, _read_dtype(be_info)) == [()]  # any memory type
    native = describe_dtype(h5py.vlen_dtype(np.dtype("<i4")))
    assert swapped_vlen_paths(native, _read_dtype(native)) == []
    strings = describe_dtype(h5py.string_dtype())
    assert swapped_vlen_paths(strings, _read_dtype(strings)) == []
    nested = np.dtype([("n", "<i4"), ("inner", [("v", be), ("w", "<f8")]), ("arr", be, (2,))])
    info = describe_dtype(nested)
    read_dtype = _read_dtype(info)
    assert swapped_vlen_paths(info, read_dtype) == [("inner", "v"), ("arr",)]
    subset = np.dtype([("arr", read_dtype["arr"])])  # what fields= requests
    assert swapped_vlen_paths(info, subset) == [("arr",)]


def test_repair_vlen() -> None:
    column = np.empty(3, dtype=object)
    column[0] = _unswapped([1, 2, 3])
    column[1] = _unswapped([])
    column[2] = np.array([7], "u1")  # single bytes have no order
    repair_vlen(column, [()], True)
    assert [v.tolist() for v in column] == [[1, 2, 3], [], [7]]
    scalar = np.empty((), dtype=object)
    scalar[()] = _unswapped([256])
    repair_vlen(scalar, [()], True)
    assert scalar[()].tolist() == [256]
    table = np.empty(2, dtype=[("n", "<i4"), ("v", object)])
    table["v"][0] = _unswapped([5])
    table["v"][1] = _unswapped([-6, 70000])
    repair_vlen(table, [("v",)], False)  # file order: relabelled big-endian, bytes untouched
    assert [(v.dtype.str, v.tolist()) for v in table["v"]] == [(">i4", [5]), (">i4", [-6, 70000])]


@pytest.mark.parametrize("native", [True, False])
def test_repair_vlen_keeps_elements_labelled_big_endian(native: bool) -> None:
    """h5py swaps sequences of big-endian compounds itself and labels them big-endian: their
    values are right, so they are converted (native output) or kept, never swapped again."""
    rec = np.dtype([("a", ">i4"), ("b", ">f8")])
    column = np.empty(2, dtype=object)
    column[0] = np.array([(1000, 0.25), (1001, 1.75)], dtype=rec)
    column[1] = _unswapped([1, 300])
    repair_vlen(column, [()], native)
    assert column[0].tolist() == [(1000, 0.25), (1001, 1.75)]
    assert column[0].dtype.isnative == native
    assert column[1].tolist() == [1, 300]


def test_references(zoo: TypeZoo) -> None:
    obj = zoo.info("obj_refs")
    assert h5py.check_ref_dtype(obj.read_dtype) is h5py.Reference
    region = zoo.info("region_refs")
    assert h5py.check_ref_dtype(region.read_dtype) is h5py.RegionReference
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        refs = f["obj_refs"].astype(obj.read_dtype)[...]
        assert f[refs[0]].name == "/ref_target"
        assert f[refs[1]].name == "/int8"


def test_opaque_tags(zoo: TypeZoo) -> None:
    tagged = zoo.info("opaque_tagged")
    assert tagged.long == "opaque[16] 'tinyh5:uuid'"
    tid = h5t.create(h5t.OPAQUE, 4)
    tid.set_tag(b"line\nbreak " + b"x" * 60)
    info = describe_type(tid)
    assert info.short == "opaque[4] 'line\\nbreak " + "x" * 27 + "…'"
    assert info.long == "opaque[4] 'line\\nbreak " + "x" * 60 + "'"
    # A tagged opaque has no conversion path to h5py's untagged V16: the file type is used.
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        dsid = f["opaque_tagged"].id
        out = np.zeros(2, "V16")
        dsid.read(h5s.ALL, h5s.ALL, out, mtype=dsid.get_type())
    assert out.tobytes() == zoo.expected["opaque_tagged"].tobytes()


def test_committed_datatype_and_attribute_types(zoo: TypeZoo) -> None:
    with h5py.File(zoo.path, "r") as f:
        committed = describe_type(f["committed_compound"].id)
        assert committed.short == "compound (4 fields)"
        dset_info = describe_type(f["int16"].id.get_type())
        aid = h5py.h5a.open(f["int16"].id, b"units")
        attr_info = describe_type(aid.get_type())
    assert dset_info.short == "int16"
    assert attr_info.short == "float32 (big-endian)"


def test_non_utf8_and_odd_member_names() -> None:
    ctype = h5t.create(h5t.COMPOUND, 8)
    ctype.insert(b"\xff\xfe", 0, h5t.STD_I32LE)
    ctype.insert(b"tab\there", 4, h5t.STD_I32LE)
    info = describe_type(ctype)
    # Bytes that are not UTF-8 survive as surrogates, so the names give back HDF5's bytes...
    assert [m.name for m in info.fields] == ["\udcff\udcfe", "tab\there"]
    encoded = [m.name.encode("utf-8", "surrogateescape") for m in info.fields]
    assert encoded == [b"\xff\xfe", b"tab\there"]
    assert info.read_dtype is not None
    assert info.read_dtype.names == ("\udcff\udcfe", "tab\there")
    # ...and display text shows them escaped, one line per member.
    assert info.long.splitlines()[1:] == ["  \\xff\\xfe: int32 @0", "  tab\\there: int32 @4"]
    assert info.short == "compound (2 fields)"
    enum = h5t.enum_create(h5t.STD_I8LE)
    enum.enum_insert(b"caf\xe9", 1)
    enum.enum_insert(b"zero", 0)
    labels = describe_type(enum)
    assert labels.enum_labels == {0: "zero", 1: "caf\udce9"}
    assert labels.long == "enum int8 {zero=0, caf\\xe9=1}"
    tagged = h5t.create(h5t.OPAQUE, 2)
    tagged.set_tag(b"\xb0tag")
    assert describe_type(tagged).short == "opaque[2] '\\xb0tag'"


def test_compound_with_a_latin1_member_name_reads_through_the_slicer(tmp_path: Path) -> None:
    """A legacy file's Latin-1 member name (b"Temp\\xb0C") must reach HDF5 as the same bytes
    when the Slicer builds its memory type member by member (h5py cannot map the type)."""
    path = tmp_path / "latin1.h5"
    names = [b"time", b"Temp\xb0C"]
    ctype = h5t.create(h5t.COMPOUND, 12)
    ctype.insert(names[0], 0, h5t.IEEE_F64LE)
    ctype.insert(names[1], 8, h5t.IEEE_F32LE)
    mtype = h5t.create(h5t.COMPOUND, 12)
    mtype.insert(names[0], 0, h5t.NATIVE_DOUBLE)
    mtype.insert(names[1], 8, h5t.NATIVE_FLOAT)
    written = np.zeros(4, dtype=np.dtype({"names": ["a", "b"], "formats": ["<f8", "<f4"]}))
    written["a"] = [1.0, 2.0, 3.0, 4.0]
    written["b"] = [20.5, 21.0, 22.0, 23.0]
    with h5py.File(path, "w") as f:
        dsid = h5d.create(f.id, b"log", ctype, h5s.create_simple((4,)))
        dsid.write(h5s.ALL, h5s.ALL, written, mtype=mtype)
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    with LocalH5File(path, budget) as handle:
        info = slicer.info(handle, "/log").dtype_info
        assert info is not None
        assert info.numpy is None  # h5py cannot decode the name: the low-level path reads it
        temp = info.fields[1]
        assert temp.name.encode("utf-8", "surrogateescape") == names[1]
        assert info.long.splitlines()[2] == "  Temp\\xb0C: float32 @8"
        with slicer.read(handle, ReadRequest("/log")) as everything:
            assert everything.array["time"].tolist() == [1.0, 2.0, 3.0, 4.0]
            assert everything.array[temp.name].tolist() == [20.5, 21.0, 22.0, 23.0]
        with slicer.read(handle, ReadRequest("/log", fields=(temp.name,))) as one:
            assert one.array.dtype.names == (temp.name,)
            assert one.array[temp.name].tolist() == [20.5, 21.0, 22.0, 23.0]
    slicer.cache.close()


def test_single_member_compound_and_label() -> None:
    assert describe_dtype(np.dtype([("only", "<i4")])).short == "compound (1 field)"
    one = h5py.enum_dtype({"ONLY": 5}, basetype="i1")
    assert describe_dtype(one).short == "enum int8 (1 label)"


# --------------------------------------------------------------------------------------------
# describe_dtype, robustness, hashing


DTYPE_SHORTS: list[tuple[Any, str]] = [
    (np.dtype("<i4"), "int32"),
    (np.dtype(">f8"), "float64 (big-endian)"),
    (np.dtype(np.complex64), "complex64"),
    (np.dtype(">c16"), "complex128 (big-endian)"),
    (np.dtype(bool), "bool"),
    (np.dtype("f2"), "float16"),
    (h5py.string_dtype(), "string (vlen, utf-8)"),
    (h5py.string_dtype("ascii", 10), "string[10] (ascii)"),
    (np.dtype("S5"), "string[5] (ascii)"),
    (h5py.vlen_dtype(np.int32), "vlen int32[]"),
    (np.dtype(("<f4", (3, 4))), "float32[3×4]"),
    (np.dtype("V16"), "opaque[16]"),
    (h5py.ref_dtype, "object reference"),
    (h5py.regionref_dtype, "region reference"),
    (h5py.enum_dtype({"A": 0, "B": 1, "C": 2}, basetype="u2"), "enum uint16 (3 labels)"),
    (np.dtype([("a", "<i4"), ("b", "<f8")]), "compound (2 fields)"),
    (h5py.opaque_dtype(np.dtype("m8[s]")), "opaque[8] 'NUMPY:<m8[s]'"),
]


@pytest.mark.parametrize(("dtype", "short"), DTYPE_SHORTS, ids=[s for _, s in DTYPE_SHORTS])
def test_describe_dtype(dtype: Any, short: str) -> None:
    info = describe_dtype(dtype)
    assert info.short == short
    assert info.unsupported_reason is None


@pytest.mark.parametrize("dtype", [np.dtype("U5"), np.dtype("O"), np.dtype("M8[ns]")])
def test_describe_dtype_without_hdf5_equivalent(dtype: np.dtype[Any]) -> None:
    info = describe_dtype(dtype)
    assert info.hdf5_class == "unknown"
    assert info.short == f"{dtype} (no HDF5 equivalent)"
    assert info.numpy == dtype
    assert info.read_dtype is None
    assert info.unsupported_reason is not None
    assert "has no HDF5 equivalent" in info.unsupported_reason
    assert info.is_object == (dtype.kind == "O")


def test_describe_type_never_raises() -> None:
    closed = h5t.STD_I32LE.copy()
    closed._close()
    info = describe_type(closed)
    assert info.hdf5_class == "unknown"
    assert info.read_dtype is None
    assert info.unsupported_reason is not None
    assert info.unsupported_reason.startswith("The datatype could not be described (")
    junk = describe_type(object())
    assert junk.short == "unknown type (0 bytes)"
    assert junk.unsupported_reason is not None


def test_dtype_info_is_hashable_and_picklable(zoo: TypeZoo) -> None:
    for name in ("enum_i1", "compound_nested", "vlen_utf8", "x87", "time_compound", "obj_refs"):
        info = zoo.info(name)
        clone = pickle.loads(pickle.dumps(info))  # noqa: S301 (our own object; worker -> UI)
        assert clone == info
        assert hash(clone) == hash(info)
    assert len({zoo.info("int8"), zoo.info("int8"), zoo.info("uint8")}) == 2


def test_repr_is_compact(zoo: TypeZoo) -> None:
    text = repr(zoo.info("compound_nested"))
    assert "flat_fields" not in text
    assert "short='compound (4 fields)'" in text


# --------------------------------------------------------------------------------------------
# to_native

NATIVE_ALREADY: list[Any] = [
    np.dtype("<i4"),
    np.dtype("f8"),
    np.dtype("u1"),
    np.dtype(">i1"),
    np.dtype("S10"),
    np.dtype("V16"),
    np.dtype(bool),
    np.dtype("c16"),
    np.dtype("M8[ns]"),
    h5py.string_dtype(),
    h5py.vlen_dtype(np.int32),
    h5py.ref_dtype,
    h5py.regionref_dtype,
    h5py.enum_dtype({"A": 0}, basetype="<i2"),
    h5py.opaque_dtype(np.dtype(">M8[ns]")),  # opaque: HDF5 cannot convert between tags
    np.dtype([("a", "<i4"), ("b", [("c", "<f8"), ("d", "S3")])]),
    np.dtype(("<f4", (3,))),
    np.dtype([]),
]


@pytest.mark.parametrize("dtype", NATIVE_ALREADY, ids=[str(d) for d in NATIVE_ALREADY])
def test_to_native_returns_same_object(dtype: np.dtype[Any]) -> None:
    assert to_native(dtype) is dtype


def _fully_native(dtype: np.dtype[Any]) -> bool:
    if dtype.names is not None and dtype.fields is not None:
        return all(_fully_native(dtype.fields[n][0]) for n in dtype.names)
    if dtype.subdtype is not None:
        return _fully_native(dtype.subdtype[0])
    base = h5py.check_vlen_dtype(dtype)
    if isinstance(base, np.dtype):
        return _fully_native(base)
    return bool(dtype.isnative)


def test_to_native_nested_big_endian() -> None:
    inner = np.dtype([("x", ">f8"), ("e", ENUM_BE)])
    dtype = np.dtype(
        {
            "names": ["a", "b", "arr", "v", "r", "s", "c"],
            "formats": [
                ">i4",
                inner,
                np.dtype((">f4", (3,))),
                h5py.vlen_dtype(np.dtype(">i4")),
                h5py.ref_dtype,
                h5py.string_dtype(),
                ">c8",
            ],
            "offsets": [0, 8, 24, 40, 56, 64, 72],
            "itemsize": 88,
        }
    )
    assert not _fully_native(dtype)
    native = to_native(dtype)
    assert native is not dtype
    assert _fully_native(native)
    assert native.names == dtype.names
    assert native.itemsize == 88
    assert native.fields is not None
    assert [native.fields[n][1] for n in native.names or ()] == [0, 8, 24, 40, 56, 64, 72]
    assert h5py.check_enum_dtype(native["b"]["e"]) == {"LOW": -3, "HIGH": 300}
    assert h5py.check_vlen_dtype(native["v"]) == np.dtype("<i4")
    assert h5py.check_ref_dtype(native["r"]) is h5py.Reference
    assert h5py.check_string_dtype(native["s"]).encoding == "utf-8"
    assert native["c"] == np.dtype("<c8")
    assert to_native(native) is native


def test_to_native_scalars_and_subarrays() -> None:
    assert to_native(np.dtype(">i4")) == np.dtype("<i4")
    assert to_native(np.dtype(">c16")) == np.dtype("<c16")
    assert to_native(np.dtype(">M8[s]")) == np.dtype("<M8[s]")
    swapped_enum = to_native(ENUM_BE)
    assert swapped_enum == np.dtype("<i2")
    assert h5py.check_enum_dtype(swapped_enum) == {"LOW": -3, "HIGH": 300}
    assert to_native(np.dtype((">u2", (2, 2)))) == np.dtype(("<u2", (2, 2)))
    vlen_be = to_native(h5py.vlen_dtype(np.dtype([("p", ">f4")])))
    assert h5py.check_vlen_dtype(vlen_be) == np.dtype([("p", "<f4")])


def test_to_native_keeps_titles_alignment_and_metadata() -> None:
    titled = np.dtype({"names": ["a", "b"], "formats": [">i4", ">f8"], "titles": ["A", None]})
    native = to_native(titled)
    assert native.fields is not None
    entry: tuple[Any, ...] = native.fields["a"]  # (dtype, offset, title)
    assert entry[2] == "A"
    assert native.fields["A"][0] == np.dtype("<i4")
    aligned = np.dtype([("a", ">i1"), ("b", ">i8")], align=True)
    native_aligned = to_native(aligned)
    assert native_aligned.isalignedstruct
    assert native_aligned.itemsize == aligned.itemsize == 16
    tagged = np.dtype([("x", ">i4")], metadata={"source": "test"})
    assert to_native(tagged).metadata == {"source": "test"}


def test_to_native_reads_big_endian_compound(zoo: TypeZoo) -> None:
    with h5py.File(zoo.path, "r") as f, allow_direct_reads():
        dset = f["compound_be"]
        got = dset.astype(to_native(dset.dtype))[...]
    assert _fully_native(got.dtype)
    assert _norm(got) == _norm(zoo.expected["compound_be"])


def test_describe_dtype_reads_nothing() -> None:
    """describe_dtype goes through py_create and touches no file at all."""
    reset_read_counts()
    for dtype, _ in DTYPE_SHORTS:
        describe_dtype(dtype)
    assert sum(read_counts().values()) == 0


# --------------------------------------------------------------------------------------------
# Edge cases: alias introspection, arrays of objects, empty types, extreme enum values


def test_type_aliases_are_introspectable() -> None:
    """The contract's twelve classes plus HDF5 2.0's native complex class."""
    contract = {
        "integer",
        "float",
        "time",
        "string",
        "bitfield",
        "opaque",
        "compound",
        "reference",
        "enum",
        "vlen",
        "array",
        "unknown",
    }
    assert set(get_args(HDF5Class)) == contract | {"complex"}
    assert set(get_args(ByteOrder)) == {"little", "big", "none"}


OBJECT_ARRAYS: list[tuple[Any, str, frozenset[str]]] = [
    (np.dtype((h5py.string_dtype(), (3,))), "string (vlen, utf-8)[3]", VLEN),
    (np.dtype((h5py.ref_dtype, (2,))), "object reference[2]", REF),
    (np.dtype((h5py.vlen_dtype(np.int32), (2,))), "vlen int32[][2]", VLEN),
    (np.dtype(("S4", (2,))), "string[4] (ascii)[2]", frozenset()),
]


@pytest.mark.parametrize(
    ("dtype", "short", "flags"), OBJECT_ARRAYS, ids=[s for _, s, _ in OBJECT_ARRAYS]
)
def test_arrays_of_objects_are_objects(dtype: Any, short: str, flags: frozenset[str]) -> None:
    """Arrays of vlen data or references read back as object arrays (trailing dimensions)."""
    info = describe_dtype(dtype)
    assert info.short == short
    assert info.hdf5_class == "array"
    assert {flag for flag in FLAGS if getattr(info, flag)} == flags
    assert info.read_dtype is not None
    assert info.read_dtype.hasobject == info.is_object


def test_array_of_vlen_strings_reads_objects(tmp_path: Path) -> None:
    path = tmp_path / "arr_vstr.h5"
    data = np.array([[b"a", b"bb", b""], [b"x", "ü".encode(), b"z"]], dtype=object)
    with h5py.File(path, "w") as f:
        f.create_dataset("a", shape=(2,), dtype=np.dtype((h5py.string_dtype(), (3,))))[...] = data
    with h5py.File(path, "r") as f:
        info = describe_type(f["a"].id.get_type())
        assert info.read_dtype is not None
        with allow_direct_reads():
            got = f["a"].astype(info.read_dtype)[...]
    assert info.is_object
    assert got.dtype == np.dtype(object)
    assert got.tolist() == data.tolist()


def test_array_elements_beyond_numpy_limits_keep_their_description() -> None:
    """NumPy caps one element at 2**31 - 1 bytes; HDF5 array types can be larger."""
    huge = describe_type(h5t.array_create(h5t.IEEE_F64BE, (2**28,)))  # 2 GiB per element
    assert huge.hdf5_class == "array"
    assert huge.short == "float64[268435456] (big-endian)"
    assert huge.size == 2**31
    assert huge.numpy is None
    assert huge.read_dtype is None
    assert huge.unsupported_reason == "Array elements of 2.0 GB are larger than NumPy supports."
    wide = describe_type(h5t.array_create(h5t.STD_U8LE, (2**20, 2**20)))
    assert wide.short == "uint8[1048576×1048576]"
    assert wide.size == 2**40
    assert wide.unsupported_reason == "Array elements of 1.0 TB are larger than NumPy supports."
    # A compound with such a member keeps its other members readable.
    rows = h5t.create(h5t.COMPOUND, 8 + 2**31)
    rows.insert(b"id", 0, h5t.STD_I64LE)
    rows.insert(b"blob", 8, h5t.array_create(h5t.IEEE_F64LE, (2**28,)))
    info = describe_type(rows)
    assert info.read_dtype == np.dtype([("id", "<i8")])
    assert info.conversion_note == "blob cannot be read"
    assert info.unsupported_reason is None


def test_empty_compound_and_enum() -> None:
    """Zero-member types (legal in HDF5) describe without errors."""
    empty = describe_type(h5t.create(h5t.COMPOUND, 8))
    assert empty.short == "compound (0 fields)"
    assert empty.long == "compound (0 fields, 8 bytes)"
    assert empty.fields == ()
    assert empty.flat_fields == ()
    assert empty.unsupported_reason is None
    assert empty.byte_order == "none"
    no_labels = describe_type(h5t.enum_create(h5t.STD_I8LE))
    assert no_labels.short == "enum int8 (0 labels)"
    assert no_labels.long == "enum int8 {}"
    assert no_labels.enum_labels is not None
    assert len(no_labels.enum_labels) == 0
    assert no_labels.read_dtype == np.dtype("i1")


def test_extreme_enum_values_stay_exact() -> None:
    extremes = h5py.enum_dtype({"NEG": -(2**63), "POS": 2**63 - 1}, basetype=">i8")
    info = describe_dtype(extremes)
    assert info.short == "enum int64 (2 labels) (big-endian)"
    assert info.long == (
        "enum int64 (big-endian) {NEG=-9223372036854775808, POS=9223372036854775807}"
    )
    assert dict(info.enum_labels or {}) == {-(2**63): "NEG", 2**63 - 1: "POS"}
    assert info.read_dtype is not None
    assert info.read_dtype.isnative
    assert h5py.check_enum_dtype(info.read_dtype) == {"NEG": -(2**63), "POS": 2**63 - 1}


# --------------------------------------------------------------------- synthetic compounds
def test_synthetic_compound_packs_members_in_order() -> None:
    """``synthetic_compound`` (Milestone 5b 4.1.5): the type of a table assembled from several
    datasets, packed by the members' read dtypes, with fields, flat fields and texts."""
    from tinyh5.core.dtypes import synthetic_compound

    i8 = describe_dtype(np.dtype(">i8"))
    f4 = describe_dtype(np.dtype("<f4"))
    s5 = describe_dtype(np.dtype("S5"))
    nested = describe_dtype(np.dtype([("x", "<f8"), ("y", "<f8")]))
    info = synthetic_compound(["a / x", "f", "s", "pos"], [i8, f4, s5, nested])
    assert info.hdf5_class == "compound"
    assert info.short == "compound (4 fields)"
    assert info.long.splitlines()[0] == "compound (4 fields, 33 bytes)"
    assert info.size == 8 + 4 + 5 + 16
    assert [(f.name, f.offset) for f in info.fields] == [
        ("a / x", 0), ("f", 8), ("s", 12), ("pos", 17),
    ]  # fmt: skip
    assert [f.dotted for f in info.flat_fields] == ["a / x", "f", "s", "pos.x", "pos.y"]
    assert info.read_dtype is not None
    assert info.read_dtype.names == ("a / x", "f", "s", "pos")
    assert info.read_dtype.fields is not None
    assert info.read_dtype.fields["a / x"][0] == np.dtype("<i8")  # the member's read dtype
    assert info.read_dtype.itemsize == 33
    assert info.numpy is not None
    assert info.numpy.fields is not None
    assert info.numpy.fields["a / x"][0] == np.dtype(">i8")
    assert not info.has_vlen
    data = np.zeros(2, info.read_dtype)
    data["pos"]["y"] = [1.0, 2.0]
    assert data["pos"]["y"].tolist() == [1.0, 2.0]


def test_synthetic_compound_edges() -> None:
    from tinyh5.core.dtypes import synthetic_compound

    i8 = describe_dtype(np.dtype("<i8"))
    vlen = describe_dtype(h5py.string_dtype())
    unreadable = describe_dtype(np.dtype("V0"))  # no HDF5 equivalent: read_dtype None
    info = synthetic_compound(["a", "v", "u"], [i8, vlen, unreadable])
    assert info.has_vlen
    assert info.read_dtype is not None
    assert info.read_dtype.names == ("a", "v")
    assert info.conversion_note == "u cannot be read"
    assert info.unsupported_reason is None
    nothing = synthetic_compound(["u"], [unreadable])
    assert nothing.read_dtype is None
    assert nothing.unsupported_reason == "None of the compound's members can be read."
    empty = synthetic_compound([], [])  # a frame without columns
    assert (empty.read_dtype, empty.size, empty.short) == (np.dtype([]), 0, "compound (0 fields)")
    assert empty.unsupported_reason is None
    with pytest.raises(ValueError, match="distinct"):
        synthetic_compound(["a", "a"], [i8, i8])
    with pytest.raises(ValueError, match="distinct"):
        synthetic_compound([""], [i8])
    with pytest.raises(ValueError, match="names for"):
        synthetic_compound(["a"], [i8, i8])
    wide = synthetic_compound([f"c{i}" for i in range(20_000)], [i8] * 20_000)
    assert wide.size == 160_000
    assert len(wide.long.splitlines()) <= 10_002
    assert pickle.loads(pickle.dumps(wide)) == wide  # noqa: S301 (own objects)

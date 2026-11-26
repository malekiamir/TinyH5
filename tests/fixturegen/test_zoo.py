"""zoo.h5 and its companion files, generated at the ci profile into a temporary directory.

Values are read only inside ``allow_direct_reads`` and compared with what the generator wrote
(its constants and ``info``); expected types are spelled out here, not derived from the
generator's own label functions.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from fixturegen import cli, zoo
from fixturegen.common import PROFILES, FixtureContext, Profile, read_manifest
from h5py import h5a, h5d, h5o, h5p, h5r, h5s, h5t

from tests.guard import allow_direct_reads
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.sniff import sniff_format
from tinyh5.core.util import MiB

# Every platform TinyH5 targets is little-endian; the expected type labels rely on it.
pytestmark = pytest.mark.skipif(sys.byteorder != "little", reason="needs a little-endian host")

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
FILES = [
    "zoo_external.h5",
    "zoo_external.raw",
    "vds_src_0.h5",
    "vds_src_1.h5",
    "vds_src_2.h5",
    "vds_src_3.h5",
    "zoo.h5",
    "userblock.h5",
    "mat73.mat",
]
DTYPE_NAMES = [
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "float80_raw",
    "complex64",
    "complex128",
    "bool",
    "be_f8",
    "be_i4",
    "fixed_ascii",
    "fixed_utf8",
    "vlen_utf8",
    "vlen_ascii",
    "vlen_bytes_invalid_utf8",
    "vlen_int32",
    "opaque16",
    "opaque_tagged",
    "datetime64_opaque",
    "timedelta64_opaque",
    "bitfield8",
    "bitfield16",
    "enum_i1",
    "compound_simple",
    "compound_nested",
    "compound_wide",
    "array_3x4",
    "obj_refs",
    "region_refs",
    "time_cf",
    "time_cf_ms",
]
#: The data grid's renderer cases (Milestone 3 contract 8.1.4).
RENDERER_NAMES = [
    "be_f2",
    "be_c16",
    "be_bitfield16",
    "be_vlen_i4",
    "enum_u16",
    "enum_i64",
    "long_text",
    "fixed_s4096",
    "opaque_1k",
    "vlen_f8_big",
    "compound_refs",
    "time_cf_days_noleap",
    "time_cf_bad_units",
]
#: Every object the contract lists that is not optional.
REQUIRED = [
    *(f"/dtypes/{n}" for n in DTYPE_NAMES),
    *(f"/dtypes/{n}" for n in RENDERER_NAMES),
    *(
        f"/shapes/{n}"
        for n in [
            "scalar_f8",
            "scalar_str",
            "scalar_compound",
            "null_f4",
            "zero_1d",
            "zero_2d",
            "zero_cols",
            "zero_3d",
            "zero_compound",
            "five_d",
            "six_d",
            "compound_2d",
        ]
    ),
    *(
        f"/layouts/{n}"
        for n in ["compact", "contiguous", "chunked_all_builtin", "resizable", "external_raw"]
    ),
    "/filters/stacked_shuffle_zstd_gzip",
    *(
        f"/links/{n}"
        for n in [
            "soft",
            "soft_broken",
            "soft_to_soft",
            "soft_loop_a",
            "soft_loop_b",
            "external",
            "external_missing",
            "external_self",
            "hard",
        ]
    ),
    "/cycle/self",
    "/cycle/root",
    "/types/compound_t",
    "/types/enum_t",
    "/types/uses_compound_t",
    "/groups/empty",
    "/groups/compact_3",
    "/groups/dense_5000",
    "/groups/unicode",
    "/attrs/on_group",
    "/attrs/on_dataset",
    "/attrs/many_300",
    "/attrs/ordered",
    "/images/gray",
    "/images/rgb",
    "/images/stack",
    "/images/large",
    "/vds/good",
    "/vds/missing",
    "/netcdf/lat",
    "/netcdf/lon",
    "/netcdf/time",
    "/netcdf/temperature",
    *(f"/netcdf_dsg/{n}" for n in ["obs", "time", "lat", "lon", "temperature", "pressure"]),
]
FILTER_NAMES = [
    "blosc",
    "blosc2",
    "zstd",
    "lz4",
    "bitshuffle",
    "bzip2",
    "zfp_rate",
    "zfp_accuracy",
    "sz",
    "sz3",
    "sperr",
    "fcidecomp",
    "htj2k",
    "lzf",
]
#: Contract items that may be skipped (with a reason) where they cannot be produced.
OPTIONAL = ["/dtypes/longdouble", "/layouts/chunked_nbit", *(f"/filters/{n}" for n in FILTER_NAMES)]
LABELS = {
    **{
        f"/dtypes/{n}": s
        for n, s in zip(
            zoo.INT_TYPES, ["|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8"], strict=True
        )
    },
    "/dtypes/float16": "<f2",
    "/dtypes/float32": "<f4",
    "/dtypes/float64": "<f8",
    "/dtypes/float80_raw": "float80 (16 bytes)",
    "/dtypes/complex64": "<c8",
    "/dtypes/complex128": "<c16",
    "/dtypes/bool": "|b1",
    "/dtypes/be_f8": ">f8",
    "/dtypes/be_i4": ">i4",
    "/dtypes/fixed_ascii": "|S10",
    "/dtypes/fixed_utf8": "|S10 utf-8",
    "/dtypes/vlen_utf8": "vlen str utf-8",
    "/dtypes/vlen_ascii": "vlen str ascii",
    "/dtypes/vlen_bytes_invalid_utf8": "vlen str ascii",
    "/dtypes/vlen_int32": "vlen <i4",
    "/dtypes/opaque16": "opaque16",
    "/dtypes/opaque_tagged": "opaque16 'tinyh5:uuid'",
    "/dtypes/datetime64_opaque": "<M8[ns]",
    "/dtypes/timedelta64_opaque": "<m8[s]",
    "/dtypes/bitfield8": "bitfield8",
    "/dtypes/bitfield16": "bitfield16",
    "/dtypes/enum_i1": "enum |i1",
    "/dtypes/compound_simple": "compound(5)",
    "/dtypes/compound_nested": "compound(4)",
    "/dtypes/compound_wide": "compound(2340)",
    "/dtypes/array_3x4": "<f4(3, 4)",
    "/dtypes/obj_refs": "object reference",
    "/dtypes/region_refs": "region reference",
    "/dtypes/time_cf": "<i8",
    "/dtypes/time_cf_ms": "<f8",
    "/dtypes/time_unix_d64": "time64",
    "/dtypes/complex64_native": "<c8 (H5T_COMPLEX)",
    "/dtypes/be_f2": ">f2",
    "/dtypes/be_c16": ">c16",
    "/dtypes/be_bitfield16": "bitfield16 BE",
    "/dtypes/be_vlen_i4": "vlen >i4",
    "/dtypes/enum_u16": "enum <u2",
    "/dtypes/enum_i64": "enum <i8",
    "/dtypes/long_text": "vlen str utf-8",
    "/dtypes/fixed_s4096": "|S4096",
    "/dtypes/opaque_1k": "opaque1024",
    "/dtypes/vlen_f8_big": "vlen <f8",
    "/dtypes/compound_refs": "compound(4)",
    "/dtypes/time_cf_days_noleap": "<i4",
    "/dtypes/time_cf_bad_units": "<f8",
    "/shapes/null_f4": "<f4",
    "/shapes/zero_cols": "<i4",
    "/shapes/zero_3d": "<f4",
    "/shapes/zero_compound": "compound(3)",
    "/shapes/compound_2d": "compound(3)",
    "/shapes/five_d": "<i2",
    "/layouts/chunked_nbit": "<u2",
    "/types/compound_t": "compound(4)",
    "/types/enum_t": "enum |u1",
    "/vds/good": "<f4",
}
#: HDF5 class and size of the file type, checked through the HDF5 API.
TYPE_CLASSES = {
    "/dtypes/int16": (h5t.INTEGER, 2),
    "/dtypes/float16": (h5t.FLOAT, 2),
    "/dtypes/float80_raw": (h5t.FLOAT, 16),
    "/dtypes/complex64": (h5t.COMPOUND, 8),
    "/dtypes/complex64_native": (h5t.COMPLEX, 8),
    "/dtypes/bool": (h5t.ENUM, 1),
    "/dtypes/enum_i1": (h5t.ENUM, 1),
    "/dtypes/fixed_utf8": (h5t.STRING, 10),
    "/dtypes/opaque16": (h5t.OPAQUE, 16),
    "/dtypes/opaque_tagged": (h5t.OPAQUE, 16),
    "/dtypes/datetime64_opaque": (h5t.OPAQUE, 8),
    "/dtypes/timedelta64_opaque": (h5t.OPAQUE, 8),
    "/dtypes/bitfield8": (h5t.BITFIELD, 1),
    "/dtypes/bitfield16": (h5t.BITFIELD, 2),
    "/dtypes/array_3x4": (h5t.ARRAY, 48),
    "/dtypes/time_unix_d64": (h5t.TIME, 8),
    "/dtypes/compound_wide": (h5t.COMPOUND, 2340 * 4),
    "/dtypes/be_f2": (h5t.FLOAT, 2),
    "/dtypes/be_c16": (h5t.COMPOUND, 16),
    "/dtypes/be_bitfield16": (h5t.BITFIELD, 2),
    "/dtypes/be_vlen_i4": (h5t.VLEN, 16),
    "/dtypes/enum_u16": (h5t.ENUM, 2),
    "/dtypes/enum_i64": (h5t.ENUM, 8),
    "/dtypes/fixed_s4096": (h5t.STRING, 4096),
    "/dtypes/opaque_1k": (h5t.OPAQUE, 1024),
    "/shapes/compound_2d": (h5t.COMPOUND, 20),
}
CHUNK_LAYOUTS = {h5d.COMPACT: "compact", h5d.CONTIGUOUS: "contiguous", h5d.CHUNKED: "chunked"}


@dataclass(frozen=True)
class Generated:
    out: Path
    files: list[str]
    skipped: dict[str, str]
    info: dict[str, Any]

    @property
    def zoo(self) -> Path:
        return self.out / "zoo.h5"


def _generate(out: Path, profile: Profile | None = None) -> Generated:
    ctx = FixtureContext(out, profile or PROFILES["ci"], verbose=False)
    with allow_direct_reads():  # the generator verifies its own output by reading it back
        result = zoo.generate(ctx)
    assert result.name == "zoo"
    info = json.loads(json.dumps(result.info))  # what tests later read from the manifest
    assert info == result.info
    return Generated(out, list(result.files), dict(result.skipped), info)


@pytest.fixture(scope="module")
def gen(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    return _generate(tmp_path_factory.mktemp("zoo"))


def _addr(obj: Any) -> int:
    return int(h5o.get_info(obj.id).addr)


def _layout(dset: h5py.Dataset) -> str:
    layout = int(dset.id.get_create_plist().get_layout())
    return "virtual" if layout == h5d.VIRTUAL else CHUNK_LAYOUTS[layout]


def _pipeline(dset: h5py.Dataset) -> list[int]:
    dcpl = dset.id.get_create_plist()
    return [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))]


def _read(dset: h5py.Dataset) -> Any:
    with allow_direct_reads():
        return dset[()]


def _read_with(dset: h5py.Dataset, mtype: Any, dtype: Any) -> np.ndarray[Any, Any]:
    """A low-level read with memory type ``mtype`` into an array of ``dtype``."""
    out = np.empty(tuple(int(s) for s in dset.shape), dtype=dtype)
    with allow_direct_reads():
        dset.id.read(h5s.ALL, h5s.ALL, out, mtype=mtype)
    return out


def _bits(values: Any) -> bytes:
    return np.ascontiguousarray(values).tobytes()


# --- files and the object inventory ------------------------------------------------------------


def test_files_and_no_leftovers(gen: Generated) -> None:
    assert gen.files == FILES
    assert sorted(p.name for p in gen.out.iterdir()) == sorted(FILES)
    assert gen.info["files"]["deleted_vds_source"] == "vds_src_missing.h5"
    assert not (gen.out / "vds_src_missing.h5").exists()
    assert gen.info["libver"] == ["v108", "latest"]
    with gen.zoo.open("rb") as fh:
        assert fh.read(9)[8] == 2  # libver ("v108", "latest"): superblock version 2


def test_contract_objects_exist_or_are_skipped_with_a_reason(gen: Generated) -> None:
    objects = gen.info["objects"]
    missing = [p for p in REQUIRED if p not in objects]
    assert missing == []
    for path in OPTIONAL:
        assert (path in objects) != (path in gen.skipped), path
    assert set(gen.skipped) <= set(OPTIONAL)
    assert all(reason for reason in gen.skipped.values())
    # Only where long double is no wider than float64 (macOS arm64, Windows).
    narrow = np.dtype(np.longdouble).itemsize == 8
    assert ("/dtypes/longdouble" in gen.skipped) == narrow
    if narrow:
        assert "8 bytes" in gen.skipped["/dtypes/longdouble"]
    for path, reason in gen.skipped.items():
        if path.startswith("/filters/"):  # a filter this platform's hdf5plugin lacks
            assert reason.startswith("filter "), reason


def test_every_recorded_object_matches_the_file(gen: Generated) -> None:
    objects = gen.info["objects"]
    assert len(objects) > 120
    kinds: set[str] = set()
    with h5py.File(gen.zoo, "r") as f:
        for path, entry in objects.items():
            assert set(entry) >= {"kind", "dtype", "shape", "layout", "filters", "note"}, path
            assert entry["note"], path
            kind = entry["kind"]
            kinds.add(kind)
            link = f.get(path, getlink=True) if path != "/" else None
            if kind == "soft_link":
                assert isinstance(link, h5py.SoftLink), path
                assert link.path == entry["target"]
                continue
            if kind == "external_link":
                assert isinstance(link, h5py.ExternalLink), path
                assert f"{link.filename}:{link.path}" == entry["target"]
                continue
            obj = f[path]
            if kind == "group":
                assert isinstance(obj, h5py.Group), path
            elif kind == "datatype":
                assert isinstance(obj, h5py.Datatype), path
                assert zoo.type_label(obj.id) == entry["dtype"]
            else:
                assert kind == "dataset", path
                assert isinstance(obj, h5py.Dataset), path
                shape = None if obj.shape is None else list(obj.shape)
                assert shape == entry["shape"], path
                assert zoo.type_label(obj.id.get_type()) == entry["dtype"], path
                assert _layout(obj) == entry["layout"], path
                assert _pipeline(obj) == entry["filters"], path
    assert kinds == {"group", "dataset", "datatype", "soft_link", "external_link"}


def test_recorded_dtype_labels(gen: Generated) -> None:
    objects = gen.info["objects"]
    for path, label in LABELS.items():
        if path in objects:
            assert objects[path]["dtype"] == label, path
    with h5py.File(gen.zoo, "r") as f:
        for path, (cls, size) in TYPE_CLASSES.items():
            tid = f[path].id.get_type()
            assert (int(tid.get_class()), int(tid.get_size())) == (cls, size), path
        assert int(f["/dtypes/be_f8"].id.get_type().get_order()) == h5t.ORDER_BE
        assert int(f["/dtypes/be_i4"].id.get_type().get_order()) == h5t.ORDER_BE
        assert int(f["/dtypes/float64"].id.get_type().get_order()) == h5t.ORDER_LE
        x87 = f["/dtypes/float80_raw"].id.get_type()
        assert int(x87.get_precision()) == 80
        assert tuple(int(v) for v in x87.get_fields()) == (79, 64, 15, 0, 64)
        assert int(x87.get_ebias()) == 16383
        assert int(x87.get_norm()) == h5t.NORM_NONE
        if np.finfo(np.longdouble).nmant >= 63:  # x87 long double (Linux / Intel macOS)
            assert f["/dtypes/float80_raw"].dtype == np.dtype(np.longdouble)
        else:  # numpy has no type for it: h5py refuses to map it
            with pytest.raises(ValueError, match="precision"):
                _ = f["/dtypes/float80_raw"].dtype
        utf8 = f["/dtypes/fixed_utf8"].id.get_type()
        assert int(utf8.get_cset()) == h5t.CSET_UTF8
        for name, cset in (("vlen_utf8", h5t.CSET_UTF8), ("vlen_ascii", h5t.CSET_ASCII)):
            tid = f[f"/dtypes/{name}"].id.get_type()
            assert tid.is_variable_str()
            assert int(tid.get_cset()) == cset
        assert f["/dtypes/vlen_int32"].id.get_type().get_super().dtype == np.dtype("<i4")
        assert bytes(f["/dtypes/opaque_tagged"].id.get_type().get_tag()) == b"tinyh5:uuid"
        assert bytes(f["/dtypes/opaque16"].id.get_type().get_tag()) == b""
        tag = bytes(f["/dtypes/datetime64_opaque"].id.get_type().get_tag())
        assert tag == b"NUMPY:<M8[ns]"
        array = f["/dtypes/array_3x4"].id.get_type()
        assert tuple(array.get_array_dims()) == (3, 4)
        assert array.get_super().dtype == np.dtype("<f4")


# --- /dtypes values -----------------------------------------------------------------------------


def test_integer_extremes_and_info_values(gen: Generated) -> None:
    values = gen.info["values"]
    with h5py.File(gen.zoo, "r") as f:
        for name in zoo.INT_TYPES:
            limits = np.iinfo(name)
            got = _read(f[f"/dtypes/{name}"])
            assert int(got.min()) == int(limits.min)
            assert int(got.max()) == int(limits.max)
            assert [int(v) for v in got] == values[f"/dtypes/{name}"], name
    assert values["/dtypes/uint64"][-1] == 2**64 - 1  # exact beyond float64 precision
    assert values["/dtypes/int64"][0] == -(2**63)


def test_float_specials_are_bit_exact(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        for name in zoo.FLOAT_TYPES:
            got = _read(f[f"/dtypes/{name}"])
            want = zoo.float_values(name)
            assert got.dtype == np.dtype(name).newbyteorder("<")
            assert _bits(got) == _bits(want), name  # signed zero and NaN included
            decoded = [float.fromhex(v) for v in gen.info["values"][f"/dtypes/{name}"]]
            assert np.array_equal(np.array(decoded, dtype=got.dtype), got, equal_nan=True)
            assert math.copysign(1.0, float(got[1])) == -1.0  # -0.0 survived
            assert math.isinf(float(got[7]))
            assert math.isnan(float(got[9]))
            assert float(got[6]) == float(np.finfo(np.dtype(name)).smallest_subnormal)


def test_big_endian_values(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        be_f8 = _read(f["/dtypes/be_f8"])
        be_i4 = _read(f["/dtypes/be_i4"])
    assert be_f8.dtype == np.dtype(">f8")
    assert be_i4.dtype == np.dtype(">i4")
    assert be_f8.tolist()[:3] == [1.5, -2.0, 1e300]
    assert math.copysign(1.0, float(be_f8[3])) == -1.0
    assert float(be_f8[4]) == math.pi
    assert be_i4.tolist() == [1, -2, 2**31 - 1, -(2**31), 258]


def test_enum_holds_the_raw_unlabelled_value_7(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        dset = f["/dtypes/enum_i1"]
        labels = h5py.check_enum_dtype(dset.dtype)
        raw = _read_with(dset, dset.id.get_type(), np.int8)
        high_level = _read(dset)
    assert labels == {"RED": 0, "GREEN": 1, "BLUE": 2}
    assert raw.tolist() == [0, 1, 2, 7, 2, 0] == gen.info["values"]["/dtypes/enum_i1"]
    assert 7 not in labels.values()
    assert high_level.tolist() == raw.tolist()


def test_bitfields_read_with_their_file_type(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        b8 = f["/dtypes/bitfield8"]
        b16 = f["/dtypes/bitfield16"]
        assert int(b8.id.get_type().get_class()) == h5t.BITFIELD
        got8 = _read_with(b8, b8.id.get_type(), "<u1")
        got16 = _read_with(b16, b16.id.get_type(), "<u2")
        assert b8.id.get_type().equal(h5t.STD_B8LE)
        assert b16.id.get_type().equal(h5t.STD_B16LE)
    assert got8.tolist() == [0b0000_0001, 0b1000_0000, 0xFF, 0x5A, 0]
    assert got16.tolist() == [0x0001, 0x8000, 0xFFFF, 0x1234, 0]
    assert gen.info["values"]["/dtypes/bitfield16"] == got16.tolist()


def test_strings(gen: Generated) -> None:
    values = gen.info["values"]
    with h5py.File(gen.zoo, "r") as f:
        fixed_ascii = _read(f["/dtypes/fixed_ascii"])
        fixed_utf8 = _read(f["/dtypes/fixed_utf8"])
        vlen_utf8 = _read(f["/dtypes/vlen_utf8"])
        vlen_ascii = _read(f["/dtypes/vlen_ascii"])
        invalid = _read(f["/dtypes/vlen_bytes_invalid_utf8"])
    assert fixed_ascii.tolist() == [b"abc", b"0123456789", b"", b"with space"]
    assert fixed_utf8[0].decode("utf-8") == "ünï"
    assert fixed_utf8[1].decode("utf-8") == "日本"
    assert fixed_utf8[4] == b"abcdefghi\xc3"  # a character cut by the fixed size
    with pytest.raises(UnicodeDecodeError):
        fixed_utf8[4].decode("utf-8")
    assert [v.decode("utf-8") for v in vlen_utf8] == list(zoo.VLEN_UTF8_VALUES)
    assert "" in values["/dtypes/vlen_utf8"]
    assert any("🚀" in v for v in values["/dtypes/vlen_utf8"])
    assert list(vlen_ascii) == list(zoo.VLEN_ASCII_VALUES)
    assert list(invalid) == list(zoo.INVALID_UTF8_VALUES)
    assert [bytes.fromhex(v) for v in values["/dtypes/vlen_bytes_invalid_utf8"]] == list(invalid)
    with pytest.raises(UnicodeDecodeError):
        invalid[0].decode("utf-8")


def test_ragged_vlen_int32(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        rows = _read(f["/dtypes/vlen_int32"])
    assert [len(r) for r in rows] == [3, 0, 1, 5, 2]
    assert [r.tolist() for r in rows] == gen.info["values"]["/dtypes/vlen_int32"]
    assert rows[4].tolist() == [-(2**31), 2**31 - 1]


def test_opaque_bytes(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        plain = _read(f["/dtypes/opaque16"])
        tagged_dset = f["/dtypes/opaque_tagged"]
        tagged = _read_with(tagged_dset, tagged_dset.id.get_type(), "V16")
    seeded = FixtureContext(gen.out, PROFILES["ci"]).rng("zoo.opaque16")
    expected_plain = seeded.integers(0, 256, size=(3, 16), dtype=np.uint8)
    assert [bytes(v) for v in plain] == [row.tobytes() for row in expected_plain]
    assert [bytes(v).hex() for v in plain] == gen.info["values"]["/dtypes/opaque16"]
    uuids = [uuid.uuid5(uuid.NAMESPACE_URL, f"https://tinyh5.invalid/zoo/{k}") for k in range(3)]
    assert [bytes(v) for v in tagged] == [u.bytes for u in uuids]
    assert [bytes(v).hex() for v in tagged] == gen.info["values"]["/dtypes/opaque_tagged"]


def test_float80_raw(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        dset = f["/dtypes/float80_raw"]
        as_double = _read_with(dset, h5t.NATIVE_DOUBLE, np.float64)
        raw = _read_with(dset, dset.id.get_type(), "V16")
    assert as_double.tolist() == [1.0, -2.5, math.pi, 1e300, 0.0, 1.0]
    assert [bytes(v).hex() for v in raw] == gen.info["float80_raw"]["raw_hex"]
    # The last element is 1 + 2**-63: other bytes than 1.0, the same float64.
    assert bytes(raw[5]) != bytes(raw[0])
    assert int.from_bytes(bytes(raw[5]), "little") == (1 << 63) | 1 | (16383 << 64)


def test_complex_bool_and_times(gen: Generated) -> None:
    values = gen.info["values"]
    with h5py.File(gen.zoo, "r") as f:
        c8 = _read(f["/dtypes/complex64"])
        c16 = _read(f["/dtypes/complex128"])
        native = f["/dtypes/complex64_native"]
        native_values = _read_with(native, h5t.NATIVE_FLOAT_COMPLEX, np.complex64)
        flags = _read(f["/dtypes/bool"])
        stamps = _read(f["/dtypes/datetime64_opaque"])
        spans = _read(f["/dtypes/timedelta64_opaque"])
        unix = f["/dtypes/time_unix_d64"]
        unix_values = _read_with(unix, unix.id.get_type(), "<i8")
        time_cf = f["/dtypes/time_cf"]
        units = time_cf.attrs["units"]
        ms_units = f["/dtypes/time_cf_ms"].attrs["units"]
        seconds = _read(time_cf)
    assert c8.dtype == np.dtype("<c8")
    assert c16.dtype == np.dtype("<c16")
    assert c16.tolist() == [1 + 2j, -3.5 + 0.25j, 0j, 1e30 - 1e-30j]
    assert c8.tolist() == np.array(zoo.COMPLEX_VALUES, dtype=np.complex64).tolist()
    assert native_values.tolist() == c8.tolist()
    assert values["/dtypes/complex128"][0] == [(1.0).hex(), (2.0).hex()]
    assert flags.dtype == np.dtype(bool)
    assert flags.tolist() == [True, False, True, True, False]
    assert stamps.dtype == np.dtype("M8[ns]")
    assert str(stamps[1]) == "2000-02-29T12:00:00.500000000"
    assert np.isnat(stamps[3])
    assert spans.dtype == np.dtype("m8[s]")
    assert spans[:3].astype(np.int64).tolist() == [0, 1500, -86_400]
    assert np.isnat(spans[3])
    assert values["/dtypes/datetime64_opaque"][0] == 0
    assert unix_values.tolist() == [0, 1_000_000_000, 1_700_000_000]
    assert units == "seconds since 1970-01-01 00:00:00"
    assert ms_units == "milliseconds since 2000-01-01 00:00:00"
    assert seconds.tolist() == [0, 951_782_400, 1_700_000_000, -86_400]


def test_compounds(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        simple = _read(f["/dtypes/compound_simple"])
        nested_dset = f["/dtypes/compound_nested"]
        nested = _read(nested_dset)
        nested_dtype = nested_dset.dtype
        wide = f["/dtypes/compound_wide"]
        wide_dtype = wide.dtype
        with allow_direct_reads():
            wide_rows = wide[[0, 57, 99]]
        array = _read(f["/dtypes/array_3x4"])
    assert simple.dtype.names == ("id", "x", "y", "ok", "label")
    assert simple["id"].tolist() == list(range(6))
    assert simple["ok"].tolist() == [True, False, True, False, True, False]
    assert simple["label"].tolist()[5] == b"row5"
    assert nested_dtype.names == ("id", "pos", "vals", "note")
    assert nested_dtype["pos"].names == ("x", "y", "err")
    assert nested_dtype["pos"]["err"].names == ("sx", "sy")
    assert nested_dtype["vals"].shape == (3,)
    note = h5py.check_string_dtype(nested_dtype["note"])
    assert note is not None
    assert (note.encoding, note.length) == ("utf-8", None)
    assert nested["pos"]["err"]["sy"].tolist() == [0.0, 0.25, 0.5, 0.75]
    assert nested["vals"][2].tolist() == [2.0, 2.5, 2.25]
    assert [n.decode("utf-8") for n in nested["note"]] == ["first", "ünïcödé", "", "emoji 🚀"]
    # 3000 fields do not fit HDF5's 64 KiB datatype message; 2340 is the measured maximum.
    assert gen.info["compound_wide"]["fields"] == len(wide_dtype.names or ()) == 2340
    assert gen.info["compound_wide"]["planned_fields"] == 3000
    assert wide_dtype.names is not None
    assert wide_dtype.names[0] == "f0000"
    assert wide_dtype.names[-1] == "f2339"
    assert all(wide_dtype[n] == np.dtype("<f4") for n in wide_dtype.names)
    for row, rec in zip((0, 57, 99), wide_rows, strict=True):
        assert [float(rec[k]) for k in (0, 1, 2339)] == [
            row * 10_000,
            row * 10_000 + 1,
            row * 10_000 + 2339,
        ]
    assert array.shape == (5, 3, 4)
    assert array[4, 2, 3] == 423
    assert array.dtype == np.dtype("<f4")


def test_object_references(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        refs = _read(f["/dtypes/obj_refs"])
        targets = gen.info["obj_refs"]
        assert targets == ["/dtypes/int32", "/groups/empty", "/types/compound_t", None]
        assert isinstance(f[refs[0]], h5py.Dataset)
        assert isinstance(f[refs[1]], h5py.Group)
        assert isinstance(f[refs[2]], h5py.Datatype)
        for ref, target in zip(refs[:3], targets[:3], strict=True):
            assert _addr(f[ref]) == _addr(f[target])
        assert not refs[3]  # null reference
        with pytest.raises(ValueError, match="Invalid HDF5 object reference"):
            f[refs[3]]


def test_region_references(gen: Generated) -> None:
    contiguous = np.arange(100)[:, None] * 1000.0 + np.arange(100)[None, :]
    five_d = np.arange(2520, dtype="<i2").reshape(3, 4, 5, 6, 7)
    want = [
        contiguous[2:5, 3],
        contiguous[10:12, 20:23],
        contiguous[[1, 4, 7], [0, 0, 0]],
        five_d[1, 2:4, 0, 1:3, 5],
    ]
    with h5py.File(gen.zoo, "r") as f:
        regions = _read(f["/dtypes/region_refs"])
        assert len(regions) == 5
        assert not regions[4]
        for i, expected in enumerate(want):
            target = f[regions[i]]
            with allow_direct_reads():
                got = np.ravel(target[regions[i]])
            assert got.tolist() == expected.ravel().tolist(), i
            select = int(h5r.get_region(regions[i], f.id).get_select_type())
            assert select == (h5s.SEL_POINTS if i == 2 else h5s.SEL_HYPERSLABS), i
        assert _addr(f[regions[3]]) == _addr(f["/shapes/five_d"])
    specs = gen.info["region_refs"]
    assert [s["values"] if s else None for s in specs][:2] == [
        [v.hex() for v in want[0].tolist()],
        [v.hex() for v in want[1].ravel().tolist()],
    ]
    assert specs[3]["values"] == want[3].ravel().tolist()


# --- the data grid's renderer cases (Milestone 3) ----------------------------------------------


def _slicer_read(path: Path, dataset: str) -> np.ndarray[Any, Any]:
    """``dataset`` of ``path`` read whole through core's Slicer (as the grid reads it)."""
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle, slicer.read(handle, ReadRequest(dataset)) as r:
            return np.array(r.array, copy=True)
    finally:
        slicer.close()


def test_renderer_cases_big_endian(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        f2 = f["/dtypes/be_f2"]
        c16 = f["/dtypes/be_c16"]
        bits = f["/dtypes/be_bitfield16"]
        vlen = f["/dtypes/be_vlen_i4"]
        assert int(f2.id.get_type().get_order()) == h5t.ORDER_BE
        c16_type = c16.id.get_type()
        assert [c16_type.get_member_name(i) for i in range(2)] == [b"r", b"i"]
        for i in range(2):
            member = c16_type.get_member_type(i)
            assert int(member.get_order()) == h5t.ORDER_BE
            assert int(member.get_size()) == 8
        assert bits.id.get_type().equal(h5t.STD_B16BE)
        assert int(vlen.id.get_type().get_super().get_order()) == h5t.ORDER_BE
        half = _read(f2)
        complex_values = _read(c16)
        raw_bits = _read_with(bits, bits.id.get_type(), ">u2")
        native_bits = _read_with(bits, h5t.STD_B16LE, "<u2")
        h5py_vlen = _read(vlen)
    values = gen.info["values"]
    assert half.dtype == np.dtype(">f2")
    assert _bits(half) == _bits(zoo.float_values("float16").astype(">f2"))
    assert float(half[5]) == 65504.0
    assert [float.fromhex(v) for v in values["/dtypes/be_f2"]][:7] == half[:7].tolist()
    assert complex_values.dtype == np.dtype(">c16")
    assert complex_values[:4].tolist() == [1 + 2j, -3.5 + 0.25j, 0j, 1e30 - 1e-30j]
    assert math.isnan(complex_values[4].real)
    assert complex_values[4].imag == 1.0
    assert complex_values[5] == complex(math.inf, -math.inf)
    assert values["/dtypes/be_c16"][4] == ["nan", (1.0).hex()]
    expected_bits = [0x0001, 0x8000, 0xFFFF, 0x1234, 0xBB78, 0]
    assert raw_bits.tolist() == native_bits.tolist() == expected_bits
    assert raw_bits.tobytes()[:4] == b"\x00\x01\x80\x00"  # big-endian in memory too
    assert values["/dtypes/be_bitfield16"] == expected_bits
    rows = [[1, 2, 3], [], [258], [-(2**31), 2**31 - 1, 0]]
    assert values["/dtypes/be_vlen_i4"] == rows
    unswapped = zoo._h5py_reads_vlen_unswapped()
    for element, row in zip(h5py_vlen, rows, strict=True):
        if unswapped:  # h5py 3.16: the stored big-endian bytes, labelled native
            assert np.frombuffer(element.tobytes(), dtype=">i4").tolist() == row
        else:
            assert [int(v) for v in element] == row
    # core's Slicer repairs h5py's mistake: the grid sees the real numbers.
    read = _slicer_read(gen.zoo, "/dtypes/be_vlen_i4")
    assert [[int(v) for v in element] for element in read] == rows


def test_renderer_cases_enums(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        u16 = f["/dtypes/enum_u16"]
        i64 = f["/dtypes/enum_i64"]
        u16_labels = h5py.check_enum_dtype(u16.dtype)
        i64_labels = h5py.check_enum_dtype(i64.dtype)
        u16_raw = _read_with(u16, u16.id.get_type(), "<u2")
        i64_raw = _read_with(i64, i64.id.get_type(), "<i8")
        assert u16.id.get_type().get_super().equal(h5t.STD_U16LE)
        assert i64.id.get_type().get_super().equal(h5t.STD_I64LE)
    assert u16_labels == {"IDLE": 0, "RUNNING_AT_FULL_SPEED": 1000, "MAX": 65535}
    assert i64_labels == {"MIN": -(2**63), "ZERO": 0, "MAX": 2**63 - 1}
    assert (
        u16_raw.tolist() == [0, 1000, 65535, 12345, 1000] == gen.info["values"]["/dtypes/enum_u16"]
    )
    assert 12345 not in u16_labels.values()
    assert (
        i64_raw.tolist() == [-(2**63), 0, 2**63 - 1, 42] == gen.info["values"]["/dtypes/enum_i64"]
    )
    assert 42 not in i64_labels.values()
    assert gen.info["enum_u16"] == u16_labels
    assert gen.info["enum_i64"] == i64_labels


def test_renderer_cases_long_values(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        text = _read(f["/dtypes/long_text"])
        fixed = f["/dtypes/fixed_s4096"]
        fixed_values = _read(fixed)
        opaque = f["/dtypes/opaque_1k"]
        opaque_tag = bytes(opaque.id.get_type().get_tag())
        opaque_values = _read(opaque)
        rows = _read(f["/dtypes/vlen_f8_big"])
        vlen_type = f["/dtypes/vlen_f8_big"].id.get_type()
        assert vlen_type.get_super().equal(h5t.IEEE_F64LE)
    big, line = (v.decode("utf-8") for v in text)
    assert len(big.encode("utf-8")) == 1 << 20
    assert len(big) > 1_000_000  # the popover clips it at 1,000,000 characters
    assert big.startswith("long text ✓ 日本語 · The quick brown fox")
    assert len(line) == 300
    assert "\t" in line
    assert "\n" in line
    assert gen.info["long_text"]["bytes"] == [1 << 20, 300]
    assert gen.info["long_text"]["chars"] == [len(big), 300]
    assert fixed.dtype == np.dtype("S4096")
    assert len(fixed_values[0]) == 4096  # fills every byte: no NUL padding at all
    assert fixed_values[0] == b"0123456789abcdef" * 256
    assert fixed_values[1:].tolist() == [b"short value", b""]
    assert opaque.dtype == np.dtype("V1024")
    assert opaque_tag == b""
    seeded = FixtureContext(gen.out, PROFILES["ci"]).rng("zoo.opaque_1k")
    expected = seeded.integers(0, 256, size=(3, 1024), dtype=np.uint8)
    assert [bytes(v) for v in opaque_values] == [row.tobytes() for row in expected]
    assert [len(r) for r in rows] == [1, 2**17, 0, 3]
    assert rows[0].tolist() == [0.5]
    np.testing.assert_array_equal(rows[1], np.arange(2**17, dtype="<f8") * 0.25)
    assert rows[3][:2].tolist() == [1.5, -2.25]
    assert math.isnan(rows[3][2])


def test_renderer_cases_compound_refs(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        dset = f["/dtypes/compound_refs"]
        dtype = dset.dtype
        rows = _read(dset)
        assert dtype.names == ("obj", "reg", "kind", "note")
        assert h5py.check_ref_dtype(dtype["obj"]) is h5py.Reference
        assert h5py.check_ref_dtype(dtype["reg"]) is h5py.RegionReference
        assert h5py.check_enum_dtype(dtype["kind"]) == {"RED": 0, "GREEN": 1, "BLUE": 2}
        note = h5py.check_string_dtype(dtype["note"])
        assert note is not None
        assert (note.encoding, note.length) == ("utf-8", None)
        targets = [f[row["obj"]] if row["obj"] else None for row in rows]
        assert isinstance(targets[0], h5py.Dataset)
        assert isinstance(targets[1], h5py.Group)
        assert isinstance(targets[2], h5py.Datatype)
        assert targets[3] is None
        wanted = ["/dtypes/int32", "/groups/empty", "/types/compound_t"]
        assert [_addr(t) for t in targets[:3]] == [_addr(f[p]) for p in wanted]
        selections = []
        for row in rows[:3]:
            region = row["reg"]
            with allow_direct_reads():
                values = np.ravel(f[region][region])
            kind = int(h5r.get_region(region, f.id).get_select_type())
            selections.append((_addr(f[region]), kind, values.tolist()))
        assert not rows[3]["reg"]
    contiguous = np.arange(100)[:, None] * 1000.0 + np.arange(100)[None, :]
    five_d = np.arange(2520, dtype="<i2").reshape(3, 4, 5, 6, 7)
    with h5py.File(gen.zoo, "r") as f:
        layouts, shapes = _addr(f["/layouts/contiguous"]), _addr(f["/shapes/five_d"])
    assert selections == [
        (layouts, h5s.SEL_HYPERSLABS, contiguous[2:5, 3:4].ravel().tolist()),
        (layouts, h5s.SEL_POINTS, contiguous[[1, 4, 7], [0, 0, 0]].tolist()),
        (shapes, h5s.SEL_HYPERSLABS, five_d[1, 2:4, 0, 1:3, 5].ravel().tolist()),
    ]
    assert rows["kind"].tolist() == [0, 2, 1, 0]
    assert [bytes(n).decode("utf-8") for n in rows["note"]] == ["first", "ünïcödé", "emoji 🚀", ""]
    specs = gen.info["compound_refs"]
    assert [s["obj"] for s in specs] == [*wanted, None]
    assert [s["reg"]["index"] if s["reg"] else None for s in specs] == [
        "[2:5, 3:4]",
        "[[1, 0], [4, 0], [7, 0]]",
        "[1, 2:4, 0, 1:3, 5]",
        None,
    ]
    assert [s["kind"] for s in specs] == ["RED", "BLUE", "GREEN", "RED"]


def test_renderer_cases_cf_time_axes(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        noleap = f["/dtypes/time_cf_days_noleap"]
        bad = f["/dtypes/time_cf_bad_units"]
        attrs = {
            name: (dset.attrs["units"], dset.attrs["calendar"])
            for name, dset in (("noleap", noleap), ("bad", bad))
        }
        units_type = h5a.open(noleap.id, b"units").get_type()
        assert units_type.is_variable_str()  # read by the worker, as zoo's other units
        noleap_values = _read(noleap)
        bad_values = _read(bad)
    assert attrs == {
        "noleap": ("days since 2000-01-01", "noleap"),
        "bad": ("hours since 2000-13-45 00:00:00", "standard"),
    }
    assert noleap_values.dtype == np.dtype("<i4")
    assert noleap_values.tolist() == [0, 31, 59, 365, 3650]
    assert bad_values.tolist() == [0.0, 1.5, 24.0]
    assert gen.info["attrs"]["/dtypes/time_cf_days_noleap"]["calendar"]["value"] == "noleap"


# --- shapes, layouts, filters ------------------------------------------------------------------


def test_shapes(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        assert float(_read(f["/shapes/scalar_f8"])) == math.e
        assert _read(f["/shapes/scalar_str"]).decode("utf-8") == "scalar string ✓"
        compound = _read(f["/shapes/scalar_compound"])
        assert (int(compound["id"]), float(compound["value"]), bytes(compound["tag"])) == (
            7,
            2.5,
            b"label",
        )
        null = f["/shapes/null_f4"]
        assert null.shape is None
        assert int(null.id.get_space().get_simple_extent_type()) == h5s.NULL
        assert isinstance(_read(null), h5py.Empty)
        assert f["/shapes/zero_1d"].shape == (0,)
        zero_2d = f["/shapes/zero_2d"]
        assert zero_2d.shape == (0, 5)
        assert zero_2d.maxshape == (None, 5)
        assert _read(zero_2d).shape == (0, 5)
        five_d = _read(f["/shapes/five_d"])
        six = f["/shapes/six_d"]
        assert six.chunks == (1, 2, 3, 2, 2, 3)
        six_d = _read(six)
    assert five_d.dtype == np.dtype("<i2")
    assert np.array_equal(five_d, np.arange(2520, dtype="<i2").reshape(3, 4, 5, 6, 7))
    assert six_d.shape == (2, 3, 4, 2, 3, 4)
    assert np.array_equal(six_d.ravel(), np.arange(576, dtype="<f4") * 0.5)


def test_zero_size_and_2d_compound_shapes(gen: Generated) -> None:
    fields = np.dtype([("a", "<i4"), ("b", "<f8"), ("c", "S8")])
    with h5py.File(gen.zoo, "r") as f:
        zero_cols = _read(f["/shapes/zero_cols"])
        zero_3d = _read(f["/shapes/zero_3d"])
        zero_compound = _read(f["/shapes/zero_compound"])
        compound_2d = _read(f["/shapes/compound_2d"])
        for path in ("/shapes/zero_cols", "/shapes/zero_3d", "/shapes/zero_compound"):
            assert int(f[path].id.get_storage_size()) == 0, path
    assert (zero_cols.shape, zero_cols.dtype) == ((5, 0), np.dtype("<i4"))
    assert (zero_3d.shape, zero_3d.dtype) == ((2, 0, 3), np.dtype("<f4"))
    assert (zero_compound.shape, zero_compound.dtype) == ((0,), fields)
    assert (compound_2d.shape, compound_2d.dtype) == ((1000, 4), fields)
    rows = np.arange(1000)[:, None]
    cols = np.arange(4)[None, :]
    assert np.array_equal(compound_2d["a"], rows * 10 + cols)
    assert np.array_equal(compound_2d["b"], rows + cols * 0.25)
    assert compound_2d["c"][999, 3] == b"r999c3"
    assert compound_2d["c"][0, 0] == b"r0c0"
    assert "/shapes/compound_2d" in gen.info["formulas"]


def test_layouts(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        compact = f["/layouts/compact"]
        assert int(compact.id.get_create_plist().get_layout()) == h5d.COMPACT
        assert _read(compact).tolist() == np.arange(20).reshape(4, 5).tolist()
        contiguous = f["/layouts/contiguous"]
        assert _layout(contiguous) == "contiguous"
        assert float(_read(contiguous)[42, 17]) == 42_017.0
        builtin = f["/layouts/chunked_all_builtin"]
        assert _pipeline(builtin) == [6, 2, 1, 3]  # scale-offset, shuffle, gzip 6, fletcher32
        assert builtin.chunks == (64, 128)
        values = _read(builtin)
        rows = np.arange(200, dtype=np.int32)[:, None]
        assert np.array_equal(values, rows * 300 + np.arange(300, dtype=np.int32) - 30_000)
        resizable = f["/layouts/resizable"]
        assert resizable.maxshape == (None,)
        assert np.array_equal(_read(resizable), np.arange(25) * 1.5)
        if "/layouts/chunked_nbit" in gen.info["objects"]:
            nbit = f["/layouts/chunked_nbit"]
            assert _pipeline(nbit) == [5]
            assert int(nbit.id.get_type().get_precision()) == 12
            got = _read(nbit)
            r = np.arange(100)[:, None]
            assert np.array_equal(got, (r * 37 + np.arange(100) * 11) % 4096)


def test_external_raw_resolves_with_the_origin_prefix(
    gen: Generated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # anywhere but the fixture directory
    expected = np.arange(120, dtype="<i4").reshape(12, 10)
    with h5py.File(gen.zoo, "r") as f:
        dcpl = f["/layouts/external_raw"].id.get_create_plist()
        segments = [dcpl.get_external(i) for i in range(int(dcpl.get_external_count()))]
        assert [(bytes(n), int(o), int(s)) for n, o, s in segments] == [
            (b"zoo_external.raw", 64, 240),
            (b"zoo_external.raw", 512, 240),
        ]
        with pytest.raises(OSError, match="external"), allow_direct_reads():
            f["/layouts/external_raw"][()]  # default: relative to the working directory
    with h5py.File(gen.zoo, "r") as f:
        dapl = h5p.create(h5p.DATASET_ACCESS)
        dapl.set_efile_prefix(b"${ORIGIN}")
        dsid = h5d.open(f.id, b"/layouts/external_raw", dapl)
        out = np.empty((12, 10), dtype="<i4")
        with allow_direct_reads():
            dsid.read(h5s.ALL, h5s.ALL, out)
        dsid.close()
    assert np.array_equal(out, expected)
    raw = (gen.out / "zoo_external.raw").read_bytes()
    assert len(raw) == 752
    assert raw.startswith(b"TinyH5 external raw storage")
    assert np.array_equal(np.frombuffer(raw[64:304], "<i4"), expected.ravel()[:60])
    assert np.array_equal(np.frombuffer(raw[512:752], "<i4"), expected.ravel()[60:])


def test_filters(gen: Generated) -> None:
    sections = gen.info["filters"]
    produced = {p for p in sections if p != "/filters/stacked_shuffle_zstd_gzip"}
    skipped = {p for p in gen.skipped if p.startswith("/filters/")}
    assert produced | skipped == {f"/filters/{n}" for n in FILTER_NAMES}
    assert not produced & skipped
    assert "/filters/stacked_shuffle_zstd_gzip" in sections
    r = np.arange(250, dtype=np.int64)[:, None]
    c = np.arange(400, dtype=np.int64)[None, :]
    floats = (r * 0.25 + c * 0.125 + ((r * 7 + c * 3) % 16) * 0.0625).astype("<f4")
    uints = ((r * 13 + c * 7) % 4096).astype("<u2")
    with h5py.File(gen.zoo, "r") as f:
        for path, section in sections.items():
            dset = f[path]
            assert _pipeline(dset) == section["filter_ids"], path
            assert dset.chunks == (64, 128), path
            for fid in section["filter_ids"]:
                assert h5py.h5z.filter_avail(fid), path
            assert int(dset.id.get_num_chunks()) == 16, path  # 4 x 4, partial edges
            masks = {int(dset.id.get_chunk_info(i).filter_mask) for i in range(16)}
            assert masks == {0}, path  # every chunk went through every filter
            want = uints if section["data"] == "uint16" else floats
            got = _read(dset)
            assert got.dtype == want.dtype, path
            error = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
            if section["lossy"]:
                assert error <= section["tolerance"], path
            else:
                assert error == 0.0, path
            assert error == section["max_abs_error"], path
            storage = int(dset.id.get_storage_size())
            assert storage == section["storage_bytes"] < want.nbytes, path
    assert sections["/filters/stacked_shuffle_zstd_gzip"]["filter_ids"] == [2, 32015, 1]
    ids = {
        "blosc": 32001,
        "blosc2": 32026,
        "zstd": 32015,
        "lz4": 32004,
        "bitshuffle": 32008,
        "bzip2": 307,
        "zfp_rate": 32013,
        "zfp_accuracy": 32013,
        "sz": 32017,
        "sz3": 32024,
        "sperr": 32028,
        "fcidecomp": 32018,
        "htj2k": 32033,
        "lzf": 32000,
    }
    for path in produced:
        assert sections[path]["filter_ids"] == [ids[path.rsplit("/", 1)[1]]], path


# --- links, types, groups, attributes ----------------------------------------------------------


def test_links(gen: Generated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # relative names must resolve against the file
    with h5py.File(gen.zoo, "r") as f:
        int32 = _addr(f["/dtypes/int32"])
        for name in ("soft", "soft_to_soft", "soft_relative", "hard"):
            assert _addr(f[f"/links/{name}"]) == int32, name
        assert f["/links"].id.links.get_info(b"hard").type == h5py.h5l.TYPE_HARD
        assert int(h5o.get_info(f["/dtypes/int32"].id).rc) == 2
        assert f.get("/links/soft_relative", getlink=True).path == "hard"
        assert _addr(f["/links/soft_to_group"]) == _addr(f["/groups/compact_3"])
        for name in ("soft_broken", "external_missing"):
            with pytest.raises(KeyError):
                f[f"/links/{name}"]
        for name in ("soft_loop_a", "soft_loop_b"):  # HDF5 gives up after 16 soft links
            with pytest.raises(RuntimeError, match="too many links"):
                f[f"/links/{name}"]
        external = f["/links/external"]
        assert Path(external.file.filename).name == "zoo_external.h5"
        assert np.array_equal(_read(external), np.arange(5)[:, None] * 10.0 + np.arange(4))
        target = f["/links/external_self"]
        assert isinstance(target, h5py.Group)
        assert _addr(target) == _addr(f["/links"])
        assert os.path.samefile(target.file.filename, gen.zoo)
        cycle = _addr(f["/cycle"])
        assert _addr(f["/cycle/self/self/self"]) == cycle
        assert _addr(f["/cycle/root"]) == _addr(f["/"])
        assert _addr(f["/cycle/root/cycle/root/links/hard"]) == int32
    objects = gen.info["objects"]
    resolves = {p: o["resolves"] for p, o in objects.items() if "resolves" in o}
    assert {p for p, ok in resolves.items() if not ok} == {
        "/links/soft_broken",
        "/links/soft_loop_a",
        "/links/soft_loop_b",
        "/links/external_missing",
    }
    # The exact errors h5py gave, for checking error translation against reality.
    assert objects["/links/soft_broken"]["error"].startswith("KeyError: ")
    assert objects["/links/external_missing"]["error"].startswith("KeyError: ")
    assert "too many links" in objects["/links/soft_loop_a"]["error"]
    assert all("error" not in objects[p] for p, ok in resolves.items() if ok)


def test_committed_types(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        compound = f["/types/compound_t"]
        enum = f["/types/enum_t"]
        uses = f["/types/uses_compound_t"]
        assert isinstance(compound, h5py.Datatype)
        assert compound.id.committed()
        assert compound.dtype.names == ("id", "x", "y", "name")
        assert h5py.check_enum_dtype(enum.dtype) == {"OFF": 0, "ON": 1, "UNKNOWN": 255}
        tid = uses.id.get_type()
        assert tid.committed()
        assert int(h5o.get_info(tid).addr) == _addr(compound)
        state = h5a.open(uses.id, b"state").get_type()
        assert state.committed()
        assert int(h5o.get_info(state).addr) == _addr(enum)
        assert int(uses.attrs["state"]) == 1
        rows = _read(uses)
    assert rows["name"].tolist() == [b"point 0", b"point 1", b"point 2", b"point 3"]


def _creation_order(group: h5py.Group, count: int) -> list[str]:
    names: list[str] = []

    def take(name: bytes) -> int | None:
        names.append(name.decode("utf-8"))
        return 1 if len(names) == count else None

    group.id.links.iterate(take, idx_type=h5py.h5.INDEX_CRT_ORDER, order=h5py.h5.ITER_INC)
    return names


def _links_in_header(group: h5py.Group) -> bool:
    return bool(int(h5o.get_info(group.id).hdr.mesg.present) & (1 << 0x06))


def test_groups(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        assert len(f["/groups/empty"]) == 0
        compact = f["/groups/compact_3"]
        assert sorted(compact) == ["alpha", "beta", "gamma"]
        assert _links_in_header(compact)
        dense = f["/groups/dense_5000"]
        assert int(dense.id.get_num_objs()) == 5000
        assert not _links_in_header(dense)  # dense storage: links live in a fractal heap
        order = int(dense.id.get_create_plist().get_link_creation_order())
        assert order == h5p.CRT_ORDER_TRACKED | h5p.CRT_ORDER_INDEXED
        created = _creation_order(dense, 5000)
        assert created[:3] == ["item_0000", "item_2357", "item_4714"]
        assert created == [f"item_{(i * 2357) % 5000:04d}" for i in range(5000)]
        assert sorted(created) == [f"item_{i:04d}" for i in range(5000)]
        assert created[:5] == gen.info["groups"]["dense_5000"]["first_created"]
        assert isinstance(dense["item_4999"], h5py.Group)
        unicode = sorted(f["/groups/unicode"])
    assert unicode == sorted(zoo.UNICODE_NAMES)
    assert "café (NFC)" in unicode
    assert "cafe\u0301 (NFD)" in unicode
    assert " leading space" in unicode
    assert "trailing space " in unicode


ATTRIBUTE_LABELS = {
    "int8": "|i1",
    "int32": "<i4",
    "int64": "<i8",
    "uint64": "<u8",
    "float16": "<f2",
    "float32": "<f4",
    "float64": "<f8",
    "bool": "|b1",
    "complex64": "<c8",
    "complex128": "<c16",
    "fixed_ascii": "|S10",
    "fixed_utf8": "|S10 utf-8",
    "vlen_utf8": "vlen str utf-8",
    "vlen_ascii": "vlen str ascii",
    "str_array": "vlen str utf-8",
    "array_1d": "<i4",
    "array_2d": "<f8",
    "empty": "<f4",
    "compound": "compound(3)",
    "enum": "enum |i1",
    "object_ref": "object reference",
    "region_ref": "region reference",
    "vlen_int": "vlen <i4",
    "zero_length": "<i4",
    "ünïcödé 名前 🚀": "<i4",
    zoo.LONG_ATTR_NAME: "<i4",
    "big_f8": "<f8",
}


def test_attributes_of_every_type(gen: Generated) -> None:
    assert len(zoo.LONG_ATTR_NAME) == 400
    for path in ("/attrs/on_group", "/attrs/on_dataset"):
        recorded = gen.info["attrs"][path]
        assert {n: a["dtype"] for n, a in recorded.items()} == ATTRIBUTE_LABELS
        assert recorded["empty"]["shape"] is None
        assert recorded["zero_length"]["shape"] == [0]
        assert recorded["array_2d"]["shape"] == [2, 3]
        assert recorded["object_ref"]["target"] == "/dtypes/int32"
    with h5py.File(gen.zoo, "r") as f:
        for path in ("/attrs/on_group", "/attrs/on_dataset"):
            attrs = f[path].attrs
            assert set(attrs) == set(ATTRIBUTE_LABELS)
            for name, label in ATTRIBUTE_LABELS.items():
                assert zoo.type_label(h5a.open(f[path].id, name.encode()).get_type()) == label
            assert int(attrs["uint64"]) == 2**64 - 1
            assert attrs["vlen_utf8"] == "héllo wörld 🚀"
            assert bytes(attrs["fixed_utf8"]).decode("utf-8") == "ünï"
            assert list(attrs["str_array"]) == ["first", "sécond", ""]
            assert isinstance(attrs["empty"], h5py.Empty)
            assert attrs["zero_length"].shape == (0,)
            assert attrs["compound"]["tag"] == b"tag"
            assert [r.tolist() for r in attrs["vlen_int"]] == [[1, 2, 3], []]
            assert _addr(f[attrs["object_ref"]]) == _addr(f["/dtypes/int32"])
            region = attrs["region_ref"]
            with allow_direct_reads():
                selected = f[region][region]
            assert np.ravel(selected).tolist() == [10_020.0, 10_021, 10_022, 11_020, 11_021, 11_022]
            big = attrs["big_f8"]
            assert big.nbytes == 800_000
            assert np.array_equal(big, np.arange(100_000, dtype="<f8"))
            assert int(attrs[zoo.LONG_ATTR_NAME]) == 400
        many = f["/attrs/many_300"]
        assert int(h5o.get_info(many.id).num_attrs) == 300
        assert sorted(many.attrs) == [f"attr_{k:03d}" for k in range(300)]
        ordered = f["/attrs/ordered"]
        assert list(ordered.attrs) == ["zeta", "alpha", "mu", "beta", "omega"]
        flags = int(ordered.id.get_create_plist().get_attr_creation_order())
        assert flags & h5p.CRT_ORDER_TRACKED


# --- images, VDS, netCDF ------------------------------------------------------------------------


def test_image_attributes_are_nullterm_ascii(gen: Generated) -> None:
    expected = {
        "gray": {"CLASS": "IMAGE", "IMAGE_SUBCLASS": "IMAGE_GRAYSCALE", "IMAGE_VERSION": "1.2"},
        "rgb": {
            "CLASS": "IMAGE",
            "IMAGE_SUBCLASS": "IMAGE_TRUECOLOR",
            "IMAGE_VERSION": "1.2",
            "INTERLACE_MODE": "INTERLACE_PIXEL",
        },
        "large": {"CLASS": "IMAGE", "IMAGE_SUBCLASS": "IMAGE_GRAYSCALE", "IMAGE_VERSION": "1.2"},
    }
    assert gen.info["images"]["attrs"] == expected
    with h5py.File(gen.zoo, "r") as f:
        for name, attrs in expected.items():
            for key, value in attrs.items():
                aid = h5a.open(f[f"/images/{name}"].id, key.encode())
                tid = aid.get_type()
                assert int(tid.get_class()) == h5t.STRING
                assert not tid.is_variable_str()
                assert int(tid.get_strpad()) == h5t.STR_NULLTERM, (name, key)
                assert int(tid.get_cset()) == h5t.CSET_ASCII
                assert int(tid.get_size()) == len(value) + 1
                assert int(aid.get_space().get_simple_extent_type()) == h5s.SCALAR
                raw = np.zeros((), dtype=f"S{len(value) + 1}")
                aid.read(raw, mtype=tid)
                assert raw.tobytes() == value.encode() + b"\0"
        assert "CLASS" not in f["/images/stack"].attrs
        assert f["/images/gray"].attrs["IMAGE_MINMAXRANGE"].tolist() == [0, 255]
        gray = _read(f["/images/gray"])
        rgb = _read(f["/images/rgb"])
        stack = _read(f["/images/stack"])
        large = f["/images/large"]
        side = PROFILES["ci"].image_side
        assert large.shape == (side, side)
        assert large.chunks == (512, 512)
        assert _pipeline(large) == [1]
        with allow_direct_reads():
            corners = [int(large[0, 0]), int(large[side - 1, side - 1]), int(large[0, side - 1])]
    assert gray.dtype == np.uint8
    assert gray.shape == (512, 512)
    assert int(gray[3, 5]) == 3 ^ 5
    assert int(gray[300, 100]) == (300 ^ 100) & 0xFF
    assert rgb.shape == (256, 256, 3)
    assert rgb[10, 20].tolist() == [20, 10, 255 - 15]
    assert stack.shape == (16, 256, 256)
    assert stack.dtype == np.dtype("<i2")
    assert int(stack[0, 0, 255]) == -8000 + 765
    assert corners == [0, 255, 127]


def test_vds_from_another_directory(
    gen: Generated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rows = np.arange(400, dtype=np.float64)[:, None]
    expected = (rows * 100 + np.arange(50)).astype("<f4")
    with h5py.File(gen.zoo, "r") as f:
        good = f["/vds/good"]
        missing = f["/vds/missing"]
        assert _layout(good) == _layout(missing) == "virtual"
        assert float(good.fillvalue) == float(missing.fillvalue) == -9999.0
        good_values = _read(good)
        missing_values = _read(missing)
        dcpl = missing.id.get_create_plist()
        sources = [dcpl.get_virtual_filename(i) for i in range(int(dcpl.get_virtual_count()))]
    assert np.array_equal(good_values, expected)
    assert np.array_equal(missing_values[:300], expected[:300])
    assert bool(np.all(missing_values[300:] == np.float32(-9999.0)))
    assert sources == ["vds_src_0.h5", "vds_src_1.h5", "vds_src_2.h5", "vds_src_missing.h5"]
    assert not any(os.sep in s or "/" in s for s in sources)  # relative names
    assert gen.info["vds"]["missing"]["fill_rows"] == [300, 400]
    for k in range(4):
        with h5py.File(gen.out / f"vds_src_{k}.h5", "r") as src:
            assert np.array_equal(_read(src["data"]), expected[100 * k : 100 * (k + 1)])


def test_netcdf_scales(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        assert f.attrs["Conventions"] == "CF-1.8"
        temperature = f["/netcdf/temperature"]
        assert [list(temperature.dims[i].keys()) for i in range(3)] == [["time"], ["lat"], ["lon"]]
        for dim, scale in enumerate(("/netcdf/time", "/netcdf/lat", "/netcdf/lon")):
            assert _addr(temperature.dims[dim][0]) == _addr(f[scale])
            assert h5py.h5ds.is_scale(f[scale].id)
        assert f["/netcdf/time"].attrs["units"] == "hours since 2000-01-01 00:00:00"
        assert f["/netcdf/lat"].attrs["units"] == "degrees_north"
        assert f["/netcdf/lon"].attrs["units"] == "degrees_east"
        fill = temperature.attrs["_FillValue"]
        assert fill.dtype == np.dtype("<f4")
        assert float(fill) == -999.0
        assert float(temperature.fillvalue) == -999.0
        assert temperature.attrs["coordinates"] == "height"
        assert float(_read(f["/netcdf/height"])) == 2.0
        assert _pipeline(temperature) == [2, 1]
        bounds = f["/netcdf/time_bnds"]
        assert list(bounds.dims[1].keys()) == [zoo.NC_DIM_WITHOUT_VARIABLE]
        assert zoo.NC_DIM_WITHOUT_VARIABLE.startswith("This is a netCDF dimension but not")
        assert zoo.NC_DIM_WITHOUT_VARIABLE.endswith("         2")
        station = f["/netcdf/station_obs"]
        assert len(station.dims[0]) == 1
        assert len(station.dims[1]) == 0
        values = _read(temperature)
    assert values.shape == (24, 10, 20)
    assert bool(np.all(values[0, 0:2, 0:3] == np.float32(-999.0)))
    assert float(values[5, 4, 8]) == 270 + 0.5 * 5 + 0.25 * 4 - 0.125 * 8


def test_netcdf_dsg_auxiliary_coordinates(gen: Generated) -> None:
    phantom = "This is a netCDF dimension but not a netCDF variable.        50"
    assert phantom == zoo.DSG_DIM_WITHOUT_VARIABLE
    variables = ("time", "lat", "lon", "temperature", "pressure")
    with h5py.File(gen.zoo, "r") as f:
        g = f["/netcdf_dsg"]
        assert sorted(g) == sorted(["obs", *variables])
        obs = g["obs"]
        assert h5py.h5ds.is_scale(obs.id)
        assert h5py.h5ds.get_scale_name(obs.id) == phantom.encode()
        assert obs.id.get_storage_size() == 0  # a netCDF dimension: never written
        for name in variables:
            dset = g[name]
            assert dset.shape == (50,), name
            assert [list(dset.dims[0].keys())] == [[phantom]], name
            assert _addr(dset.dims[0][0]) == _addr(obs)
            assert not h5py.h5ds.is_scale(dset.id), name  # auxiliary, not coordinate variables
        kinds = {}
        for name in variables:
            for attr in g[name].attrs:
                if attr in ("DIMENSION_LIST", "REFERENCE_LIST"):
                    continue
                tid = h5a.open(g[name].id, attr.encode()).get_type()
                assert tid.get_class() == h5t.STRING, (name, attr)
                kinds[(name, attr)] = "vlen" if tid.is_variable_str() else "fixed"
        assert {k for k, v in kinds.items() if v == "vlen"} == {("pressure", "coordinates")}
        assert g["time"].attrs["units"] == b"seconds since 2020-01-01"
        assert g["time"].attrs["standard_name"] == b"time"
        assert g["temperature"].attrs["coordinates"] == b"time lat lon"
        assert g["pressure"].attrs["coordinates"] == "lat lon"
        values = {name: _read(g[name]) for name in variables}
    row = np.arange(50)
    np.testing.assert_array_equal(values["time"], row * 600.0)
    assert values["time"].dtype == np.dtype("<f8")
    np.testing.assert_array_equal(values["lat"], (-10.0 + 0.5 * row).astype("<f4"))
    np.testing.assert_array_equal(values["lon"], (100.0 + 0.25 * row).astype("<f4"))
    np.testing.assert_array_equal(values["temperature"], (280.0 + 0.1 * row).astype("<f4"))
    np.testing.assert_array_equal(values["pressure"], (1000.0 - 0.5 * row).astype("<f4"))
    section = gen.info["netcdf_dsg"]
    assert section["rows"] == 50
    assert section["coordinates"] == {
        "/netcdf_dsg/temperature": {"text": "time lat lon", "storage": "fixed"},
        "/netcdf_dsg/pressure": {"text": "lat lon", "storage": "vlen"},
    }
    assert section["row_labels"] == {
        "/netcdf_dsg/temperature": "/netcdf_dsg/time",
        "/netcdf_dsg/pressure": "/netcdf_dsg/lat",
    }
    assert gen.info["attrs"]["/netcdf_dsg/temperature"]["coordinates"]["dtype"] == "|S12"
    assert gen.info["attrs"]["/netcdf_dsg/pressure"]["coordinates"]["dtype"] == "vlen str utf-8"


def test_netcdf_dsg_adds_little(gen: Generated, tmp_path: Path) -> None:
    copy = tmp_path / "dsg.h5"
    with h5py.File(gen.zoo, "r") as src, h5py.File(copy, "w") as dst:
        src.copy(src["/netcdf_dsg"], dst, "netcdf_dsg")
    assert copy.stat().st_size <= 64 * 1024, copy.stat().st_size


# --- companion files ---------------------------------------------------------------------------


def test_userblock_and_mat73(gen: Generated) -> None:
    with (gen.out / "userblock.h5").open("rb") as fh:
        head = fh.read(520)
    assert head.startswith(b"TinyH5 fixture userblock.h5")
    assert head[512:520] == b"\x89HDF\r\n\x1a\n"
    with (gen.out / "mat73.mat").open("rb") as fh:
        mat = fh.read(520)
    assert mat.startswith(b"MATLAB 7.3 MAT-file")
    assert mat[116:124] == bytes(8)
    assert mat[124:128] == b"\x00\x02IM"
    assert mat[512:520] == b"\x89HDF\r\n\x1a\n"
    for name in ("userblock.h5", "mat73.mat"):
        detected = sniff_format(gen.out / name)
        assert (detected.kind, detected.userblock) == ("hdf5", 512), name
    with h5py.File(gen.out / "userblock.h5", "r") as f:
        assert f.userblock_size == 512
        assert _read(f["data"]).tolist() == list(range(10))
    with h5py.File(gen.out / "mat73.mat", "r") as f:
        assert f.userblock_size == 512
        x = f["x"]
        assert x.shape == (4, 3)  # MATLAB 3x4, stored column-major
        assert x.attrs["MATLAB_class"] == b"double"
        tid = h5a.open(x.id, b"MATLAB_class").get_type()
        assert (int(tid.get_size()), int(tid.get_strpad())) == (6, h5t.STR_NULLTERM)
        assert _read(x).tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    with h5py.File(gen.out / "zoo_external.h5", "r") as f:
        assert f["data"].attrs["origin"] == "zoo_external.h5"


# --- determinism, runner, edge cases -----------------------------------------------------------


def _needs_object_read(tid: Any) -> bool:
    """Vlen and reference data hold pointers in memory: compare them as Python objects."""
    cls = int(tid.get_class())
    if cls in (h5t.VLEN, h5t.REFERENCE):
        return True
    if cls == h5t.STRING:
        return bool(tid.is_variable_str())
    if cls == h5t.COMPOUND:
        return any(_needs_object_read(tid.get_member_type(i)) for i in range(tid.get_nmembers()))
    if cls == h5t.ARRAY:
        return _needs_object_read(tid.get_super())
    return False


def _canonical(f: h5py.File, value: Any) -> Any:
    if isinstance(value, h5py.RegionReference):
        if not value:
            return None
        space = h5r.get_region(value, f.id)
        return (h5r.get_name(value, f.id), int(space.get_select_type()), space.get_select_bounds())
    if isinstance(value, h5py.Reference):
        return h5r.get_name(value, f.id) if value else None
    if isinstance(value, np.ndarray):
        return (
            [_canonical(f, v) for v in value.tolist()]
            if value.dtype.kind == "O"
            else value.tolist()
        )
    if isinstance(value, np.void):  # a compound element
        return _canonical(f, value.tolist())
    if isinstance(value, list | tuple):
        return [_canonical(f, v) for v in value]
    return value


def _digest(f: h5py.File, dset: h5py.Dataset) -> str:
    if dset.shape is None:
        return "null"
    tid = dset.id.get_type()
    digest = hashlib.sha256()
    if _needs_object_read(tid):
        digest.update(repr(_canonical(f, _read(dset))).encode("utf-8"))
    else:  # raw element bytes, exactly as stored (no conversion)
        digest.update(_read_with(dset, tid, f"V{int(tid.get_size())}").tobytes())
    return digest.hexdigest()


def _listing(path: Path) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """Every link (name, class, target) and a digest of every dataset's values."""
    links: list[tuple[str, str, str]] = []
    datasets: dict[str, str] = {}
    with h5py.File(path, "r") as f:

        def visit(name: str, link: Any) -> None:
            target = ""
            if isinstance(link, h5py.SoftLink):
                target = link.path
            elif isinstance(link, h5py.ExternalLink):
                target = f"{link.filename}:{link.path}"
            links.append((name, type(link).__name__, target))

        f.visititems_links(visit)
        for name, kind, _ in links:
            if kind == "HardLink" and isinstance(f[name], h5py.Dataset):
                datasets[name] = _digest(f, f[name])
    return links, datasets


def _header_ranges(path: Path, names: list[str]) -> list[tuple[int, int]]:
    ranges = []
    with h5py.File(path, "r") as f:
        for name in names:
            info = h5o.get_info(f[name].id)
            ranges.append((int(info.addr), int(info.addr) + int(info.hdr.space.total)))
    return ranges


def test_generation_is_deterministic(
    gen: Generated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    again = _generate(tmp_path / "again")
    assert again.info == gen.info
    assert again.skipped == gen.skipped
    for name in FILES:
        if not name.endswith((".h5", ".mat")):
            continue
        # Relative external raw storage reads against the working directory here.
        monkeypatch.chdir(gen.out)
        first = _listing(gen.out / name)
        monkeypatch.chdir(again.out)
        second = _listing(again.out / name)
        assert first == second, name
        if name == "zoo.h5":
            datasets = [p for p, o in gen.info["objects"].items() if o["kind"] == "dataset"]
            assert len(first[0]) > 5000  # dense_5000 alone has 5000 links
            assert sorted(first[1]) == sorted(p.lstrip("/") for p in datasets)
    for name in FILES:
        if name != "zoo.h5":
            assert (again.out / name).read_bytes() == (gen.out / name).read_bytes(), name
    # Committed datatypes always store their creation time (h5py's TypeID.commit takes no
    # datatype-creation property list): those headers are the only bytes allowed to differ.
    a = np.frombuffer(gen.zoo.read_bytes(), dtype=np.uint8)
    b = np.frombuffer(again.zoo.read_bytes(), dtype=np.uint8)
    assert a.shape == b.shape
    differing = np.flatnonzero(a != b)
    ranges = _header_ranges(gen.zoo, ["/types/compound_t", "/types/enum_t"])
    assert _header_ranges(again.zoo, ["/types/compound_t", "/types/enum_t"]) == ranges
    assert all(any(lo <= int(i) < hi for lo, hi in ranges) for i in differing)
    assert len(differing) <= 2 * 24  # four 4-byte times and a 4-byte checksum per header


def test_only_committed_datatypes_carry_timestamps(gen: Generated) -> None:
    with h5py.File(gen.zoo, "r") as f:
        for path, entry in gen.info["objects"].items():
            if entry["kind"] in ("group", "dataset"):
                assert not int(h5o.get_info(f[path].id).hdr.flags) & 0x20, path
        for path in ("/types/compound_t", "/types/enum_t"):
            assert int(h5o.get_info(f[path].id).hdr.flags) & 0x20, path


def test_stand_alone_runner_writes_a_manifest(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(SCRIPTS_DIR)}
    proc = subprocess.run(
        [sys.executable, "-m", "fixturegen.zoo", "--out", str(tmp_path), "--profile", "ci"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    entry = read_manifest(tmp_path)["fixtures"]["zoo"]
    assert entry["files"] == FILES
    assert entry["profile"] == "ci"
    assert entry["bytes"] == sum((tmp_path / n).stat().st_size for n in FILES)
    assert entry["bytes"] <= cli.estimate_bytes("zoo", PROFILES["ci"])
    assert "objects" in entry["info"]


def test_small_and_odd_image_sides(tmp_path: Path) -> None:
    for side in (1, 700):
        profile = dataclasses.replace(PROFILES["ci"], image_side=side)
        result = _generate(tmp_path / str(side), profile)
        assert result.info["images"]["side"] == side
        with h5py.File(result.zoo, "r") as f:
            large = f["/images/large"]
            assert large.shape == (side, side)
            assert large.chunks == (min(side, 512), min(side, 512))
            values = _read(large)
        rows = np.arange(side)[:, None]
        expected = (rows + np.arange(side)) * 255 // max(1, 2 * side - 2)
        assert np.array_equal(values, expected)


def test_rejects_an_empty_image_side(tmp_path: Path) -> None:
    profile = dataclasses.replace(PROFILES["ci"], image_side=0)
    with pytest.raises(ValueError, match="image_side"):
        zoo.generate(FixtureContext(tmp_path, profile, verbose=False))
    assert list(tmp_path.iterdir()) == []


def test_helpers() -> None:
    assert zoo.numpy_label(np.dtype("S3")) == "|S3"
    assert zoo.numpy_label(h5py.string_dtype("utf-8", 4)) == "|S4 utf-8"
    assert zoo.numpy_label(h5py.vlen_dtype(np.dtype("<f8"))) == "vlen <f8"
    assert zoo.numpy_label(np.dtype(("<i2", (2,)))) == "<i2(2)"
    assert zoo.numpy_label(np.dtype("V7")) == "opaque7"
    assert zoo.type_label(h5t.STD_B16BE) == "bitfield16 BE"
    assert zoo.type_label(h5t.UNIX_D32LE) == "time32"
    assert zoo.to_json(np.array([1.5, -0.0], "<f4")) == [(1.5).hex(), (-0.0).hex()]
    assert zoo.to_json(np.float16(np.inf)) == "inf"
    assert zoo.to_json(np.array([b"\xff"], dtype=object)) == ["ff"]
    assert zoo.to_json(np.array(["2020-01-01"], "M8[s]")) == [1_577_836_800]
    with pytest.raises(TypeError):
        zoo.to_json({1, 2})
    assert zoo.x87_bytes(-0.0) == (1 << 79).to_bytes(16, "little")
    assert zoo.x87_bytes(1.0) == ((1 << 63) | (16383 << 64)).to_bytes(16, "little")
    with pytest.raises(ValueError, match="finite"):
        zoo.x87_bytes(math.inf)
    assert zoo.same_values(np.array([math.nan]), np.array([math.nan]))
    assert not zoo.same_values(np.array([0.0]), np.array([-0.0]))
    assert zoo.same_values(np.array(["é"], dtype=object), np.array(["é".encode()], dtype=object))
    assert not zoo.same_values(np.zeros(2), np.zeros(3))
    assert zoo.dense_child_name(1) == "item_2357"
    assert len({zoo.dense_child_name(i) for i in range(5000)}) == 5000
    assert zoo.vds_source_rows("vds_src_missing.h5") == range(300, 400)
    assert zoo.vds_source_rows("vds_src_1.h5") == range(100, 200)
    assert len(zoo.mat73_header()) == len(zoo.userblock_bytes()) == 512
    with pytest.raises(ValueError, match="unknown"):
        zoo.filter_data("int8")
    with pytest.raises(ValueError, match="unknown"):
        zoo.image_values("nope")

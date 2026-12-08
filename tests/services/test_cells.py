"""``services.cells``: the golden table of contract 5.1 and 5.1.1 (cell text, style, tooltip and
copy text per renderer line), the block and scalar paths agreeing on every column of every ci
fixture (read through core ``Slicer.read``) with no raw control character or lone surrogate in
any text, auto floats round-tripping at their own width, ``F_NUM`` on number kinds only,
``fit_number`` on the extreme values of every float mode and width, big-endian input, the hybrid
decode, tooltips within 1,000 characters, copy texts with and without a paths snapshot and the
bounded work of the copy path (rule 0.16)."""

from __future__ import annotations

import math
import platform
import re
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from h5py import h5t

from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype, describe_type
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, list_attrs
from tinyh5.core.refs import RefCell, locate_addresses, resolve_refs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB
from tinyh5.services import cells
from tinyh5.services.cells import (
    CELL_CHARS,
    COPY_CELL_CHARS,
    ERROR,
    F_ESC,
    F_NUM,
    F_TRUNC,
    FORMAT_SLICE,
    LINK,
    MUTED,
    NO_PATH,
    NORMAL,
    SEPARATORS,
    SPECIAL,
    STYLE_MASK,
    TOOLTIP_CHARS,
    UNLOCATABLE,
    WARN,
    NumberFormat,
    RefLike,
    char_cells,
    copy_texts,
    decode_text,
    fit_number,
    format_cell,
    format_column,
    is_fill,
    time_precision,
    tooltip,
    tsv_field,
    width_chars,
)
from tinyh5.services.colspec import CONVENTION_NAMES, ColumnSpec, column_specs, convention_names
from tinyh5.services.describe import decode_bytes, display_text

AUTO = NumberFormat()
UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
FITTED = re.compile(r"-?\d(?:\.(?P<digits>\d+))?e[+-]\d{2,3}")


@dataclass(frozen=True, slots=True)
class Ref:
    """The fields of ``core.refs.RefCell`` (duck-typed; real references are W2-A's tests)."""

    kind: str
    addr: int = -1
    obj_type: str = ""
    region: str | None = None
    bbox: tuple[tuple[int, int], ...] | None = None
    error: str | None = None


def info_of(dtype: DtypeInfo, shape: tuple[int, ...] = (4,)) -> NodeInfo:
    return NodeInfo(path="/d", name="d", kind=NodeKind.DATASET, shape=shape, dtype_info=dtype)


def spec_of(
    dtype: DtypeInfo | np.dtype[Any] | str,
    attrs: Mapping[str, object] | None = None,
    root: Mapping[str, object] | None = None,
    **kw: Any,
) -> ColumnSpec:
    if not isinstance(dtype, DtypeInfo):
        dtype = describe_dtype(np.dtype(dtype))
    specs = column_specs(info_of(dtype), attrs or {}, root or {}, **kw)
    return specs[0]


def tagged(tag: str, size: int = 8) -> DtypeInfo:
    tid = h5t.create(h5t.OPAQUE, size)
    tid.set_tag(tag.encode())
    return describe_type(tid)


def enum_spec() -> ColumnSpec:
    tid = h5t.enum_create(h5t.STD_I8LE)
    for value, label in enumerate(("RED", "GREEN", "BLUE")):
        tid.enum_insert(label.encode(), value)
    return spec_of(describe_type(tid))


def one(
    value: object, spec: ColumnSpec, fmt: NumberFormat = AUTO, **kw: Any
) -> tuple[str, int, str, str]:
    """(text, style, tooltip without the position line, copy text) of one value, after
    checking that the scalar and block paths agree."""
    text, style = format_cell(value, spec, fmt, **kw)
    column = _as_column(value, spec)
    lengths = None if kw.get("length") is None else np.array([kw["length"]])
    ref = kw.get("ref")
    path = kw.get("path")
    paths: dict[int, str] | None = None
    if ref is not None:
        paths = {} if path is None else {ref.addr: path}
        if path == UNLOCATABLE:
            paths = None
    texts, styles = format_column(
        column,
        spec,
        fmt,
        lengths=lengths,
        refs=None if ref is None else [ref],
        paths=paths,
        precision=kw.get("precision"),
    )
    assert (texts[0], styles[0]) == (text, style)
    tip = tooltip(value, spec, fmt, where="", length=kw.get("length"), ref=ref, path=path)
    copied = copy_texts(
        column,
        spec,
        refs=None if ref is None else [ref],
        paths=None if path in (None, NO_PATH, UNLOCATABLE) or ref is None else {ref.addr: path},
        precision=kw.get("precision"),
    )
    return text, style, tip, copied[0]


def _as_column(value: object, spec: ColumnSpec) -> np.ndarray[Any, Any]:
    if spec.kind == "array":
        return np.asarray(value)[np.newaxis]
    if isinstance(value, np.generic) and not isinstance(value, np.object_):
        return np.array([value])
    out = np.empty(1, dtype=object)
    out[0] = value
    return out


# ---------------------------------------------------------------------------- golden: numbers
F8 = "<f8"


def test_golden_float64() -> None:
    spec = spec_of(F8)
    assert one(np.float64(-1.655686177552963), spec) == (
        "-1.655686177552963",
        F_NUM,
        "-1.655686177552963",
        "-1.655686177552963",
    )
    assert one(np.float64(1 / 3), spec)[0] == "0.3333333333333333"
    assert one(np.float64(1e-05), spec)[::3] == ("1e-05", "1e-05")
    assert one(np.float64(1e16), spec)[0] == "1e+16"
    assert one(np.float64(np.nan), spec) == ("NaN", SPECIAL | F_NUM, "NaN", "nan")
    assert one(np.float64(np.inf), spec) == ("Inf", SPECIAL | F_NUM, "Inf", "inf")
    assert one(np.float64(-np.inf), spec) == ("-Inf", SPECIAL | F_NUM, "-Inf", "-inf")
    fixed6 = NumberFormat(float_mode="fixed", float_decimals=6)
    fixed3 = NumberFormat(float_mode="fixed", float_decimals=3)
    sci6 = NumberFormat(float_mode="scientific", float_decimals=6)
    assert one(np.float64(-1.655686177552963), spec, fixed6)[::3] == (
        "-1.655686",
        "-1.655686177552963",
    )
    assert one(np.float64(1e16), spec, fixed3)[0] == "1.000e+16"  # fixed falls back above 1e16
    assert one(np.float64(-1.655686177552963), spec, sci6)[0] == "-1.655686e+00"
    assert one(np.float64(-2.2250738585072014e-308), spec, sci6)[3] == "-2.2250738585072014e-308"


def test_golden_float32_and_float16() -> None:
    f4 = spec_of("<f4")
    assert one(np.float32(1 / 3), f4) == (
        "0.33333334",
        F_NUM,
        "0.33333334 (exact 0.3333333432674408)",
        "0.33333334",
    )
    assert one(np.float32(12345678.0), f4)[0] == "12345678.0"  # positional below 1e16
    assert one(np.float32(9.99e15), f4)[0] == "9990000000000000.0"
    assert one(np.float32(1e-5), f4)[0] == "1e-05"
    f2 = spec_of("<f2")
    assert one(np.float16(65504.0), f2) == ("65500.0", F_NUM, "65500.0 (exact 65504.0)", "65500.0")
    assert one(np.float16(1 / 3), f2)[0] == "0.3333"
    assert one(np.float16(1000), f2)[0] == "1000.0"


def test_golden_long_double_note() -> None:
    long = DtypeInfo(
        hdf5_class="float",
        size=16,
        short="long double (16 bytes)",
        long="long double (16 bytes)",
        numpy=None,
        read_dtype=np.dtype(np.float64),
        conversion_note="80-bit long double shown as float64",
    )
    spec = spec_of(long)
    assert spec.width_chars == 24
    assert one(np.float64(math.pi), spec)[:3] == (
        "3.141592653589793",
        F_NUM,
        "3.141592653589793\n80-bit long double shown as float64",
    )


@pytest.mark.parametrize(
    ("dtype", "value", "plain", "grouped", "hexa", "tip"),
    [
        ("<i2", 7919, "7919", "7,919", "0x1eef", "7919\n0x1eef (int16)"),
        ("i1", -1, "-1", "-1", "0xff", "-1\n0xff (int8)"),
        (
            "<i8",
            -(2**63),
            "-9223372036854775808",
            "-9,223,372,036,854,775,808",
            "0x8000000000000000",
            "-9223372036854775808\n0x8000000000000000 (int64)",
        ),
        (
            "<u4",
            2473111274,
            "2473111274",
            "2,473,111,274",
            "0x9368aeea",
            "2473111274\n0x9368aeea (uint32)",
        ),
        (
            "<u8",
            2**64 - 1,
            "18446744073709551615",
            "18,446,744,073,709,551,615",
            "0xffffffffffffffff",
            "18446744073709551615\n0xffffffffffffffff (uint64)",
        ),
    ],
)
def test_golden_ints(  # noqa: PLR0917  (parametrized)
    dtype: str, value: int, plain: str, grouped: str, hexa: str, tip: str
) -> None:
    spec = spec_of(dtype)
    scalar = np.array([value], dtype=dtype)[0]
    assert one(scalar, spec) == (plain, F_NUM, tip, plain)
    assert one(scalar, spec, NumberFormat(int_mode="grouped"))[::3] == (grouped, plain)
    assert one(scalar, spec, NumberFormat(int_mode="hex"))[::3] == (hexa, plain)
    for name, sep in SEPARATORS.items():
        fmt = NumberFormat(int_mode="grouped", separator=sep)
        assert one(scalar, spec, fmt)[0] == grouped.replace(",", sep), name


def test_golden_bool_enum_bitfield() -> None:
    boolean = spec_of("?")
    assert one(np.True_, boolean) == ("True", NORMAL, "True (1)", "True")
    assert one(np.False_, boolean) == ("False", NORMAL, "False (0)", "False")
    enum = enum_spec()
    assert one(np.int8(0), enum) == ("RED", NORMAL, "RED = 0", "RED")
    assert one(np.int8(7), enum) == ("7", WARN, "7 (no label in this enum)", "7")
    b8 = spec_of(describe_type(h5t.STD_B8LE))
    assert one(np.uint8(0x5A), b8) == (
        "0x5a",
        F_NUM,
        "0b0101_1010\nbits set: 1, 3, 4, 6 (90)",
        "0x5a",
    )
    b16 = spec_of(describe_type(h5t.STD_B16LE))
    assert one(np.uint16(0x1234), b16)[2] == (
        "0b0001_0010_0011_0100\nbits set: 2, 4, 5, 9, 12 (4660)"
    )
    assert one(np.uint16(0xBB78), b16)[0] == "0xbb78"
    flag = spec_of(describe_type(h5t.STD_B8LE), {"CLASS": b"TABLE"})
    assert one(np.uint8(1), flag) == ("True", NORMAL, "True (1)", "True")


def test_golden_complex() -> None:
    c8 = spec_of("<c8")
    text, style, tip, copied = one(np.complex64(0.89092416 - 0.33746764j), c8)
    assert (text, style, copied) == ("0.89092416-0.33746764j", F_NUM, "0.89092416-0.33746764j")
    assert tip == "0.89092416-0.33746764j\nreal 0.8909241557121277\nimaginary -0.33746764063835144"
    c16 = spec_of("<c16")
    assert one(np.complex128(1 + 2j), c16)[::3] == ("1.0+2.0j", "1.0+2.0j")
    assert one(np.complex128(complex(np.nan, 1)), c16)[:2] == ("NaN+1.0j", SPECIAL | F_NUM)
    assert one(np.complex128(complex(np.nan, 1)), c16)[3] == "nan+1.0j"
    assert one(np.complex128(complex(np.inf, -np.inf)), c16)[::3] == ("Inf-Infj", "inf-infj")


# ---------------------------------------------------------------------------- golden: text
def test_golden_text() -> None:
    vlen = spec_of(h5py.string_dtype())
    assert one(b"BRAVO", vlen) == ("BRAVO", NORMAL, "BRAVO\n5 characters, 5 bytes", "BRAVO")
    note = "ßNÉ GσènRNU5日".encode()
    assert one(note, vlen)[:3] == (
        "ßNÉ GσènRNU5日",
        NORMAL,
        "ßNÉ GσènRNU5日\n13 characters, 19 bytes",
    )
    long = ("x" * 300).encode()
    text, style, _, copied = one(long, vlen)
    assert (text, style, copied) == ("x" * 199 + "…", F_TRUNC, "x" * 300)
    fixed = spec_of("S10")
    assert one(np.bytes_(b"abcdefghi\xc3"), fixed) == (
        "abcdefghi\\xc3",
        F_ESC,
        "abcdefghi\\xc3\n1 byte(s) not valid UTF-8 shown as \\xNN; 10 bytes",
        "abcdefghi\\xc3",
    )
    assert one(b"\xff\xfe\xfd", vlen)[:2] == ("\\xff\\xfe\\xfd", F_ESC)
    assert one(b"tab\there\r\n", vlen)[::3] == ("tab\\there\\r\\n", "tab\there\r\n")
    assert one(b"bell\x07", vlen)[3] == "bell\\x07"
    assert one(None, vlen)[:2] == ("", MUTED)
    unicode = spec_of(h5py.vlen_dtype(np.dtype("<u4")), {"PSEUDOATOM": b"vlunicode"})
    assert unicode.kind == "vlunicode"
    grusse = np.array([ord(c) for c in "Grüße"], dtype=np.uint32)
    assert one(grusse, unicode) == ("Grüße", NORMAL, "Grüße\n5 characters", "Grüße")
    assert one(np.array([0x65E5, 0x672C, 0x8A9E], dtype=np.uint32), unicode)[0] == "日本語"
    bad = np.array([0x41, 0xD800, 0x110000], dtype=np.uint32)
    assert one(bad, unicode)[0] == "A\\ud800\ufffd"


def test_golden_pickled_and_opaque() -> None:
    pickled = spec_of(h5py.vlen_dtype(np.dtype("u1")), {"PSEUDOATOM": b"object"})
    blob = np.zeros(109_067, dtype=np.uint8)
    assert one(blob, pickled) == (
        "pickled object (109,067 bytes)",
        MUTED,
        (
            "pandas stores Python objects here as a pickle; TinyH5 does not run pickles.\n"
            "109,067 bytes"
        ),
        "<pickled object, 109067 bytes>",
    )
    uuid = spec_of(tagged("tinyh5:uuid", 16))
    raw = np.frombuffer(bytes.fromhex("033cae77500c5ad7b068a963fceaf605"), dtype="V16")[0]
    assert one(raw, uuid) == (
        "033cae77 500c5ad7 b068a963 fceaf605",
        NORMAL,
        "033cae77 500c5ad7 b068a963 fceaf605\n16 bytes",
        "0x033cae77500c5ad7b068a963fceaf605",
    )
    big = spec_of("V20")
    data = np.frombuffer(bytes(range(20)), dtype="V20")[0]
    assert one(data, big)[:2] == ("00010203 04050607 08090a0b 0c0d0e0f…", F_TRUNC)


# ---------------------------------------------------------------------------- golden: arrays
def test_golden_arrays_and_sequences() -> None:
    vec = spec_of(np.dtype(("<f4", (3,))))
    assert one(np.array([1, 2, 3], dtype=np.float32), vec) == (
        "[1.0, 2.0, 3.0]",
        NORMAL,
        "[1.0, 2.0, 3.0]\nfloat32[3]",
        "[1.0, 2.0, 3.0]",
    )
    grid = spec_of(np.dtype(("<f4", (3, 8))))
    values = (np.arange(3)[:, None] * 10 + np.arange(8)[None, :]).astype(np.float32)
    text, style, _, copied = one(values, grid)
    assert text == (
        "[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, "
        "17.0], …]"
    )
    assert style == F_TRUNC
    assert copied.endswith("[20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0]]")
    seq = spec_of(h5py.vlen_dtype(np.dtype("<i4")))
    assert one(np.array([1, 2, 3], dtype=np.int32), seq) == (
        "[1, 2, 3]",
        NORMAL,
        "[1, 2, 3]\n3 elements",
        "[1, 2, 3]",
    )
    assert one(np.array([], dtype=np.int32), seq) == ("[]", MUTED, "[]\n0 elements", "[]")
    floats = spec_of(h5py.vlen_dtype(np.dtype("<f8")))
    clipped = np.arange(256) * 0.25  # the tile keeps 256 of 131,072 elements
    text, style, tip, _ = one(clipped, floats, length=131_072)
    assert text.startswith("[0.0, 0.25, 0.5,")
    assert text.endswith(", …]")
    assert style == F_TRUNC
    assert tip.endswith("\n131,072 elements")
    strings = spec_of(np.dtype(("S3", (2,))))
    assert one(np.array([b"ab", b"c\x00d"], dtype="S3"), strings)[::3] == (
        '["ab", "c\\x00d"]',
        '["ab", "c\\x00d"]',
    )


# ---------------------------------------------------------------------------- golden: times
def test_golden_datetime64_and_timedelta64() -> None:
    dt = spec_of(tagged("NUMPY:<M8[ns]"))
    value = np.datetime64(1577836800001773303, "ns")
    assert one(value, dt) == (
        "2020-01-01 00:00:00.001773303",
        NORMAL,
        "2020-01-01 00:00:00.001773303 UTC\n1577836800001773303 ns since 1970-01-01",
        "2020-01-01 00:00:00.001773303",
    )
    assert one(np.datetime64("NaT", "ns"), dt) == ("NaT", SPECIAL, "NaT (not a time)", "NaT")
    td = spec_of(tagged("NUMPY:<m8[s]"))
    assert one(np.timedelta64(1500, "s"), td) == ("1,500 s", F_NUM, "1500 s", "1500 s")
    assert one(np.timedelta64("NaT", "s"), td)[:2] == ("NaT", SPECIAL | F_NUM)
    fmt = NumberFormat(separator="_")
    assert one(np.timedelta64(-86400, "s"), td, fmt)[0] == "-86_400 s"


def test_golden_pandas_and_cf_times() -> None:
    pandas = spec_of("<i8", {"value_type": b"datetime64[ns]", "tz": b"Europe/Berlin"})
    text, style, tip, copied = one(np.int64(1577836801 * 10**9), pandas)
    assert (text, style, copied) == ("2020-01-01 00:00:01", NORMAL, "2020-01-01 00:00:01")
    assert tip == (
        "2020-01-01 00:00:01 UTC\n1577836801000000000 ns since 1970-01-01\n"
        "pandas datetime64[ns], tz Europe/Berlin"
    )
    hours = spec_of(F8, {"units": "hours since 2000-01-01 00:00:00", "calendar": "standard"})
    assert one(np.float64(1.0), hours) == (
        "2000-01-01 01:00:00",
        NORMAL,
        "2000-01-01 01:00:00 UTC\n1.0 hours since 2000-01-01 00:00:00 (standard)",
        "2000-01-01 01:00:00",
    )
    assert one(np.float64(np.nan), hours)[:2] == ("NaN", SPECIAL | F_NUM)
    assert one(np.float64(1e30), hours) == (
        "1e+30",
        WARN | F_NUM,
        "1e+30\nThis value cannot be shown as a date and time.",
        "1e+30",
    )
    ms = spec_of(F8, {"units": "milliseconds since 2000-01-01 00:00:00"})
    assert one(np.float64(1000.5), ms)[0] == "2000-01-01 00:00:01.000500"
    old = spec_of("<i4", {"units": "days since 1600-01-01", "calendar": "standard"})
    assert one(np.int32(-10000), old)[:2] == ("-10000", WARN | F_NUM)


def test_golden_hdf5_times() -> None:
    d64 = describe_type(h5t.UNIX_D64LE)
    time64 = spec_of(d64, {"CLASS": b"TABLE"})
    raw = np.array([(1_500_000_001 << 32) | 250_000], dtype="<i8").view("V8")[0]
    text, style, tip, copied = one(raw, time64)
    assert (text, style, copied) == ("2017-07-14 02:40:01.250", NORMAL, "2017-07-14 02:40:01.250")
    assert tip == (
        "2017-07-14 02:40:01.250 UTC\n1500000001 s and 250000 µs since 1970-01-01 "
        "(PyTables Time64: (seconds << 32) | microseconds)"
    )
    fallback = np.array([2_000_000_000], dtype="<i8").view("V8")[0]
    assert one(fallback, time64)[0] == "2033-05-18 03:33:20"
    unix = spec_of(d64)
    seconds = np.array([1_000_000_000], dtype="<i8").view("V8")[0]
    assert one(seconds, unix) == (
        "2001-09-09 01:46:40",
        NORMAL,
        "2001-09-09 01:46:40 UTC\n1000000000 seconds since 1970-01-01",
        "2001-09-09 01:46:40",
    )
    as_number = spec_of(d64, numbers_for=frozenset({0}))
    assert one(seconds, as_number) == (
        "1000000000",
        F_NUM,
        "1000000000\n0x000000003b9aca00 (int64)",
        "1000000000",
    )


# ---------------------------------------------------------------------------- golden: references
OBJ = Ref("object", 951, "dataset")


def test_golden_object_references() -> None:
    spec = spec_of(describe_type(h5t.STD_REF_OBJ))
    assert one(None, spec, ref=OBJ, path="/dtypes/int32") == (
        "→ /dtypes/int32",
        LINK,
        "→ /dtypes/int32 (dataset, address 951)",
        "/dtypes/int32",
    )
    assert one(None, spec, ref=OBJ) == (
        "→ dataset (locating…)",
        MUTED,
        "→ dataset at address 951\nLooking for a path to it…",
        "<dataset at address 951>",
    )
    assert one(None, spec, ref=OBJ, path=NO_PATH) == (
        "→ dataset at address 951 (no path)",
        MUTED,
        (
            "→ dataset at address 951\n"
            "No link in this file leads to this object, so TinyH5 cannot show it."
        ),
        "<dataset at address 951>",
    )
    assert one(None, spec, ref=OBJ, path=UNLOCATABLE) == (
        "→ dataset at address 951",
        MUTED,
        "→ dataset at address 951\nPaths cannot be looked up: the background worker stopped.",
        "<dataset at address 951>",
    )
    assert one(None, spec, ref=Ref("null")) == (
        "null",
        MUTED,
        "null reference: it points to nothing",
        "",
    )
    invalid = Ref("invalid", error="Unable to open object by token (bad object header version)")
    assert one(None, spec, ref=invalid) == (
        "invalid reference",
        ERROR,
        (
            "This reference points to an object that no longer exists or is damaged.\n"
            "Unable to open object by token (bad object header version)"
        ),
        "<invalid reference>",
    )


def test_golden_region_references() -> None:
    spec = spec_of(describe_type(h5t.STD_REF_DSETREG))
    box = Ref("region", 4000, "dataset", "[2:5, 3:4]", ((2, 5), (3, 4)))
    assert one(None, spec, ref=box, path="/layouts/contiguous") == (
        "→ /layouts/contiguous[2:5, 3:4]",
        LINK,
        "→ /layouts/contiguous[2:5, 3:4] (dataset, address 4000)\n3 elements",
        "/layouts/contiguous[2:5, 3:4]",
    )
    points = Ref("region", 4000, "dataset", "[1:8, 0:1] (3 points)", ((1, 8), (0, 1)))
    assert one(None, spec, ref=points, path="/layouts/contiguous")[::3] == (
        "→ /layouts/contiguous[1:8, 0:1] (3 points)",
        "/layouts/contiguous[1:8, 0:1] (3 points)",
    )
    blocks = Ref("region", 4000, "dataset", "[0:10, 0:10] (4 blocks, 40 elements)")
    assert one(None, spec, ref=blocks, path="/m")[0] == "→ /m[0:10, 0:10] (4 blocks, 40 elements)"
    assert one(None, spec, ref=box)[3] == "<dataset at address 4000>[2:5, 3:4]"


def test_golden_fill_values() -> None:
    spec = spec_of("<f4", {"_FillValue": np.float32(-999.0)})
    assert one(np.float32(-999.0), spec) == (
        "-999.0",
        MUTED | F_NUM,
        "-999.0\nfill value (_FillValue)",
        "-999.0",
    )
    assert is_fill(np.float32(-999.0), spec)
    assert not is_fill(np.float32(1.0), spec)
    missing = spec_of("<i2", {"missing_value": np.array([-1, 7])})
    assert one(np.int16(7), missing)[:3] == (
        "7",
        MUTED | F_NUM,
        "7\n0x0007 (int16)\nfill value (missing_value)",
    )
    cf = spec_of("<i4", {"units": "days since 2000-01-01", "_FillValue": np.int32(-1)})
    assert one(np.int32(-1), cf)[:3] == ("-1", MUTED | F_NUM, "-1\nfill value (_FillValue)")
    assert not is_fill("text", spec)


def test_pending_columns_say_so_in_tooltips() -> None:
    spec = spec_of(F8, {}, pending=frozenset({"units"}))
    assert spec.pending
    text, style = format_cell(np.float64(1.5), spec, AUTO)
    assert (text, style) == ("1.5", F_NUM)
    assert tooltip(np.float64(1.5), spec, AUTO, where="row 3 · c0").splitlines() == [
        "row 3 · c0",
        "1.5",
        "The attributes that tell how to show this column are being read.",
    ]


# ---------------------------------------------------------------------------- helpers
def test_fit_number_on_extreme_values() -> None:
    samples = {
        "float64": [
            -2.2250738585072014e-308,
            -1.7976931348623157e308,
            -1.2345678901234567e-123,
            -9007199254740993.0,
            -0.00012345678901234567,
            1e15 + 0.3,
            -123456789.12345678,
        ],
        "float32": [-1.1754944e-38, -3.4028235e38, -9.9999e15, 1e15, -0.00012345679, -16777217.0],
        "float16": [-65504.0, -6.1035e-05, -0.0001221, 0.33325],
    }
    auto_width = {"float64": 24, "float32": 19, "float16": 10}
    modes = [
        ("auto", 6),
        ("fixed", 6),
        ("scientific", 6),
        ("fixed", 17),
        ("scientific", 17),
        ("fixed", 0),
    ]
    for name, values in samples.items():
        arr = np.array(values, dtype=name)
        spec = spec_of(arr.dtype)
        for mode, decimals in modes:
            fmt = NumberFormat(float_mode=mode, float_decimals=decimals)  # type: ignore[arg-type]
            width = width_chars(spec, fmt)
            if mode == "auto":
                assert width == auto_width[name]
            texts, styles = format_column(arr, spec, fmt)
            for text, style in zip(texts, styles, strict=True):
                assert style & F_NUM
                if mode != "fixed":
                    assert len(text) <= width, (name, mode, text)  # default widths hold them
                for chars in range(1, width + 2):
                    fitted = fit_number(text, chars)
                    assert len(fitted) <= chars
                    assert not fitted.endswith("…")
                    if "#" in fitted:
                        assert fitted == "#" * chars
                        continue
                    if fitted != text:  # scientific with a whole exponent, rounded
                        match = FITTED.fullmatch(fitted)
                        assert match is not None, (text, fitted)
                        shown = len(match["digits"] or "")
                        if Decimal(text) == 0:  # fixed mode wrote a tiny value as 0.000000
                            assert Decimal(fitted) == 0, (text, fitted)
                            continue
                        error = abs(Decimal(fitted) - Decimal(text)) / abs(Decimal(text))
                        assert error <= Decimal(10) ** -shown, (text, fitted)
    assert fit_number("-2.2250738585072014e-308", 20) == "-2.225073858507e-308"
    assert fit_number("-9007199254740992.000000", 16) == "-9.007199255e+15"
    assert fit_number("-9223372036854775808", 10) == "#" * 10
    assert fit_number("0x8000000000000000", 8) == "#" * 8
    assert fit_number("1,500 s", 3) == "###"
    assert fit_number("NaN", 2) == "##"
    assert fit_number("1.0+2.0j", 4) == "####"
    assert fit_number("12", 0) == ""
    assert fit_number("9.99e+99", 5) == "#####"  # rounding to 1e+100 would need 6


def test_widths_follow_the_number_format() -> None:
    int64 = spec_of("<i8")
    assert width_chars(int64, NumberFormat(int_mode="grouped")) == 26
    texts, _ = format_column(
        np.array([np.iinfo(np.int64).min], dtype=np.int64), int64, NumberFormat(int_mode="grouped")
    )
    assert len(texts[0]) == 26
    assert width_chars(spec_of(F8), NumberFormat(float_decimals=40)) == 24  # decimals clamped


def test_big_endian_input_is_rendered_like_native() -> None:
    cases = [
        ("i4", [1, -2, 2147483647, -2147483648, 258]),
        ("u2", [1, 0x8000, 0xFFFF, 0x1234, 0xBB78, 0]),
        ("f2", [0.0, -0.0, 1.5, -2.25, 1 / 3, 65504, 2**-24, np.inf, -np.inf, np.nan]),
        (
            "c16",
            [1 + 2j, -3.5 + 0.25j, 0j, 1e30 - 1e-30j, complex(np.nan, 1), complex(np.inf, -np.inf)],
        ),
    ]
    formats = [AUTO, NumberFormat(int_mode="hex"), NumberFormat(float_mode="scientific")]
    for code, values in cases:
        native = np.array(values, dtype=f"<{code}")
        big = native.astype(f">{code}")
        spec = spec_of(native.dtype)
        for fmt in formats:
            assert format_column(big, spec, fmt) == format_column(native, spec, fmt), code
            for i in range(native.shape[0]):
                assert format_cell(big[i], spec, fmt) == format_cell(native[i], spec, fmt)
        assert copy_texts(big, spec) == copy_texts(native, spec)
    bitfield = spec_of(describe_type(h5t.STD_B16BE))
    raw = np.array([0x8000, 0x1234], dtype=">u2")
    assert format_column(raw, bitfield, AUTO)[0] == ["0x8000", "0x1234"]
    assert format_column(raw.astype("<u2"), bitfield, AUTO)[0] == ["0x8000", "0x1234"]
    hexa = format_column(
        np.array([0x8000, -1], dtype=">i4"), spec_of("<i4"), NumberFormat(int_mode="hex")
    )[0]
    assert hexa == ["0x00008000", "0xffffffff"]


#: rn_fast_escape.py's samples (13 strings, each with and without keep_lines: 26 cases).
ESCAPE_SAMPLES = [
    b"",
    b"plain",
    "héllo wörld".encode(),
    b"\xff\xfe\xfd",
    b"\xc3(",
    b"\xed\xa0\x80",
    b"tab\there\nnl\r\x00\x07\x1b[0m",
    "\u0085\u009f é".encode(),
    "emoji 🚀👍🏽".encode(),
    b"a\\xffb",
    bytes(range(256)),
    bytes(np.random.default_rng(9).integers(0, 256, 5000, dtype=np.uint8)),
    ("日本語" * 100).encode() + b"\xe6\x97",
]


def test_hybrid_decode_equals_display_text() -> None:
    for raw in ESCAPE_SAMPLES:
        for keep_lines in (False, True):
            expected = display_text(raw.decode("utf-8", "surrogateescape"), keep_lines=keep_lines)
            assert decode_bytes(raw, keep_lines=keep_lines) == expected
        expected = display_text(raw.decode("utf-8", "surrogateescape"))
        text, flags = decode_text(raw, limit=10**6)
        assert text == expected
        assert bool(flags & F_ESC) == (expected != raw.decode("utf-8", "replace"))
        short, short_flags = decode_text(raw)
        assert len(short) <= CELL_CHARS
        assert (
            short == expected
            if len(expected) <= CELL_CHARS
            else short[:-1] == expected[: CELL_CHARS - 1]
        )
        assert bool(short_flags & F_TRUNC) == (len(expected) > CELL_CHARS)


def test_decode_text_cuts_at_character_boundaries() -> None:
    text = ("日" * 300).encode()
    shown, flags = decode_text(text)
    assert shown == "日" * 199 + "…"
    assert flags == F_TRUNC  # the cut in the middle of a character is not an escape
    assert decode_text("x" * 205)[0] == "x" * 199 + "…"
    assert decode_text("a\x00b") == ("a\\x00b", F_ESC)
    assert decode_text(b"abc", limit=2) == ("a…", F_TRUNC)


def test_char_cells() -> None:
    assert char_cells("abc") == 3
    assert char_cells("日本語") == 6
    assert char_cells("ｆｕｌｌ") == 8
    assert char_cells("emoji 🚀") == 8
    assert char_cells("👍🏽") == 2  # skin-tone modifier joins the emoji
    assert char_cells("e\u0301") == 1  # combining accent
    assert char_cells("a\u200db") == 2  # zero-width joiner
    assert char_cells("") == 0


def test_tsv_field_quoting() -> None:
    assert tsv_field("plain") == "plain"
    assert tsv_field("a\tb") == '"a\tb"'
    assert tsv_field("line\nbreak") == '"line\nbreak"'
    assert tsv_field("cr\r") == '"cr\r"'
    assert tsv_field('say "hi"') == '"say ""hi"""'
    assert tsv_field("") == ""


def test_copy_texts_with_and_without_paths() -> None:
    spec = spec_of(describe_type(h5t.STD_REF_OBJ))
    refs = [
        Ref("object", 10, "dataset"),
        Ref("object", 11, "group"),
        Ref("null"),
        Ref("invalid", error="gone"),
    ]
    values = np.full(4, None, dtype=object)
    with_paths = copy_texts(values, spec, refs=refs, paths={10: "/target", 11: NO_PATH})
    assert with_paths == ["/target", "<group at address 11>", "", "<invalid reference>"]
    assert copy_texts(values, spec, refs=refs) == [
        "<dataset at address 10>",
        "<group at address 11>",
        "",
        "<invalid reference>",
    ]
    assert copy_texts(values, spec, refs=refs, paths={10: "/tab\there"})[0] == "/tab\there"


def test_copy_of_long_values() -> None:
    seq = spec_of(h5py.vlen_dtype(np.dtype("<f8")))
    huge = np.empty(1, dtype=object)
    huge[0] = np.arange(2**17) * 0.25
    (text,) = copy_texts(huge, seq)
    assert len(text) == COPY_CELL_CHARS + 1
    assert text.startswith("[0.0, 0.25, 0.5, 0.75")
    assert text.endswith("…")
    nested = spec_of(np.dtype(("<i2", (2, 2))))
    assert copy_texts(np.arange(8, dtype=np.int16).reshape(2, 2, 2), nested) == [
        "[[0, 1], [2, 3]]",
        "[[4, 5], [6, 7]]",
    ]
    text_spec = spec_of(h5py.string_dtype())
    big_text = np.empty(1, dtype=object)
    big_text[0] = ("é\x01" * 600_000).encode()
    (copied,) = copy_texts(big_text, text_spec)
    assert copied == "é\\x01" * 600_000


def test_copy_path_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 0.16: no NumPy formatting call over more than FORMAT_SLICE elements, and a pause
    between consecutive full slices."""
    takes: list[int] = []
    sleeps: list[float] = []
    original = cells._Pacer.take

    def take(self: Any, count: int) -> None:
        takes.append(count)
        original(self, count)

    monkeypatch.setattr(cells._Pacer, "take", take)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    values = np.random.default_rng(3).standard_normal(65_536)
    texts = copy_texts(values, spec_of(F8))
    assert texts == list(map(repr, values.tolist()))
    assert max(takes) <= FORMAT_SLICE
    assert len(sleeps) == len(takes) - 1 == 15
    assert set(sleeps) == {cells.FORMAT_PAUSE_S}
    takes.clear()
    sleeps.clear()
    arrays = np.zeros((5000, 3, 4), dtype=np.float32)
    copy_texts(arrays, spec_of(np.dtype(("<f4", (3, 4)))))
    assert max(takes) <= FORMAT_SLICE
    assert sleeps
    takes.clear()
    sequences = np.empty(2, dtype=object)
    sequences[0] = np.arange(2**17, dtype=np.int32)
    sequences[1] = np.arange(3, dtype=np.int32)
    copy_texts(sequences, spec_of(h5py.vlen_dtype(np.dtype("<i4"))))
    assert max(takes) <= FORMAT_SLICE
    times = spec_of("<i8", {"units": "seconds since 2000-01-01"})
    takes.clear()
    copy_texts(np.arange(10_000, dtype=np.int64), times)
    assert max(takes) <= FORMAT_SLICE


def test_time_precision_helper() -> None:
    ns = spec_of(tagged("NUMPY:<M8[ns]"))
    values = np.array(["2020-01-01", "2020-01-01T00:00:01.5"], dtype="M8[ns]")
    assert time_precision(values, ns) == "ms"
    cf = spec_of(F8, {"units": "hours since 2000-01-01"})
    assert time_precision(np.array([1.0, 2.0]), cf) == "s"
    assert time_precision(np.array([0.5]), cf) == "s"
    assert time_precision(np.array([1.0, 2.0]), spec_of(F8)) is None
    texts, _ = format_column(np.array([1.0, 2.0]), cf, AUTO, precision="ms")
    assert texts == ["2000-01-01 01:00:00.000", "2000-01-01 02:00:00.000"]
    pandas = spec_of("<i8", {"value_type": b"datetime64[ns]"})
    assert time_precision(np.array([0, 86_400 * 10**9]), pandas) == "D"
    d64 = describe_type(h5t.UNIX_D64LE)
    raw = np.array([(5 << 32) | 1000], dtype="<i8").view("V8")
    assert time_precision(raw, spec_of(d64, {"CLASS": b"TABLE"})) == "ms"
    assert time_precision(raw, spec_of(d64)) == "s"


def test_clipped_values_are_marked() -> None:
    text = spec_of(h5py.string_dtype())
    values = np.empty(2, dtype=object)
    values[0] = b"x" * 4096
    values[1] = b"short"
    texts, styles = format_column(values, text, AUTO, lengths=np.array([67_108_864, -1]))
    assert styles[0] & F_TRUNC
    assert texts[0].endswith("…")
    assert styles[1] == NORMAL
    tip = tooltip(values[0], text, AUTO, where="row 0 · c0", length=67_108_864)
    assert tip.endswith("\n67,108,864 bytes")
    assert len(tip) <= TOOLTIP_CHARS
    small = np.empty(1, dtype=object)
    small[0] = b"abc"
    assert format_column(small, text, AUTO, lengths=np.array([9_000]))[1][0] & F_TRUNC
    pickled = spec_of(h5py.vlen_dtype(np.dtype("u1")), {"PSEUDOATOM": b"object"})
    blob = np.empty(1, dtype=object)
    blob[0] = np.zeros(256, dtype=np.uint8)
    assert format_column(blob, pickled, AUTO, lengths=np.array([109_067]))[0] == [
        "pickled object (109,067 bytes)"
    ]
    unicode = spec_of(h5py.vlen_dtype(np.dtype("<u4")), {"PSEUDOATOM": b"vlunicode"})
    points = np.empty(1, dtype=object)
    points[0] = np.full(5, 0x41, dtype=np.uint32)
    assert format_column(points, unicode, AUTO, lengths=np.array([999]))[0] == ["AAAAA…"]


def test_python_scalars_and_scalar_datasets() -> None:
    f4 = spec_of("<f4")
    assert format_cell(1 / 3, f4, AUTO) == ("0.33333334", F_NUM)
    assert format_column(np.array(1 / 3, dtype=np.float32), f4, AUTO) == (
        ["0.33333334"],
        bytearray([F_NUM]),
    )
    assert format_cell(5, spec_of("<i4"), AUTO) == ("5", F_NUM)
    vec = spec_of(np.dtype(("<f4", (3,))))
    assert format_column(np.zeros(3, dtype=np.float32), vec, AUTO)[0] == ["[0.0, 0.0, 0.0]"]
    assert format_column(np.zeros(0), spec_of(F8), AUTO) == ([], bytearray())
    assert copy_texts(np.zeros(0), spec_of(F8)) == []
    assert format_column(np.arange(4.0).reshape(2, 2), spec_of(F8), AUTO)[0] == [
        "0.0",
        "1.0",
        "2.0",
        "3.0",
    ]


@pytest.mark.skipif(
    not (sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")),
    reason="Linux x86-64 reads 80-bit long doubles as float128; elsewhere they are float64",
)
def test_linux_long_double_keeps_full_precision(fixtures: FixtureStore) -> None:
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    with open_file(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        info = slicer.info(handle, "/dtypes/float80_raw")
        assert info.dtype_info is not None
        assert info.dtype_info.read_dtype == np.dtype(np.longdouble)
        assert np.dtype(np.longdouble).itemsize == 16
        (spec,) = column_specs(info, {}, {})
        with slicer.read(handle, ReadRequest("/dtypes/float80_raw")) as result:
            texts, _ = format_column(result.array, spec, AUTO)
    # Shortest texts that tell the values apart at 64 significant bits: float64's pi (stored
    # as is) takes 19 digits, not float64's 16, and 1 + 2**-63 (no float64) is not "1.0".
    assert texts[2] == "3.141592653589793116"
    assert texts[5] == "1.0000000000000000001"


def test_long_double_fixed_and_scientific_texts_follow_python() -> None:
    """Long doubles (float128 on Linux x86-64) are written by NumPy at their own precision in
    fixed and scientific modes; on float64 values the helper gives Python's texts."""
    rng = np.random.default_rng(5)
    values = np.concatenate(
        [rng.standard_normal(500) * 10.0 ** rng.integers(-20, 20, 500), [0.0, -0.0, 0.5, 2.5]]
    )
    for value in values:
        for d in (0, 1, 6, 17):
            fixed = f"{value:.{d}f}" if abs(value) < 1e16 else f"{value:.{d}e}"
            assert cells._long_text(np.float64(value), "fixed", d) == fixed
            assert cells._long_text(np.float64(value), "scientific", d) == f"{value:.{d}e}"


def test_datetimes_inside_arrays_use_their_unit() -> None:
    tid = h5t.create(h5t.OPAQUE, 8)
    tid.set_tag(b"NUMPY:<M8[s]")
    base = describe_type(tid)
    seq = spec_of(h5py.vlen_dtype(base.read_dtype))
    values = np.empty(2, dtype=object)
    values[0] = np.array(["2020-01-01", "2020-01-02T00:00:01"], dtype="M8[s]")
    values[1] = np.array(["2021-01-01"], dtype="M8[s]")
    texts, _ = format_column(values, seq, AUTO)
    assert texts == ["[2020-01-01 00:00:00, 2020-01-02 00:00:01]", "[2021-01-01 00:00:00]"]
    assert [format_cell(values[i], seq, AUTO)[0] for i in range(2)] == texts


def test_long_double_is_float64_elsewhere(fixtures: FixtureStore) -> None:
    if sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64"):
        pytest.skip("covered by test_linux_long_double_keeps_full_precision")
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    with open_file(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        info = slicer.info(handle, "/dtypes/float80_raw")
        (spec,) = column_specs(info, {}, {})
        with slicer.read(handle, ReadRequest("/dtypes/float80_raw")) as result:
            texts, _ = format_column(result.array, spec, AUTO)
            tip = tooltip(result.array[2], spec, AUTO, where="")
    assert texts[2] == "3.141592653589793"
    assert tip == "3.141592653589793\n80-bit long double shown as float64"


# ---------------------------------------------------------------------------- every ci column
FORMATS = [
    AUTO,
    NumberFormat(float_mode="fixed", float_decimals=3),
    NumberFormat(float_mode="fixed", float_decimals=17),
    NumberFormat(float_mode="scientific", float_decimals=0),
    NumberFormat(int_mode="grouped", separator="\u2009"),
    NumberFormat(int_mode="hex"),
]
NUMBER_KINDS = frozenset({"float", "int", "bitfield", "complex", "timedelta64", "pandas_timedelta"})
TIME_TEXT_KINDS = frozenset({"datetime64", "pandas_datetime", "cf_time", "time64", "unix_time"})
FORMAT_SENSITIVE = NUMBER_KINDS | {"array", "vlen", "cf_time", "time64", "unix_time"}
DATETIME_TEXT = re.compile(r"^-?\d{4,}-\d\d-\d\d")
#: Fixture datasets that cannot be read at the test budget, and why.
REFUSED = {
    "/bigchunk_2g": "chunk larger than the budget",
}


def dataset_paths(path: Path) -> list[str]:
    found: list[str] = []

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            found.append("/" + name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return found


def window(shape: tuple[int, ...]) -> tuple[Any, ...] | None:
    if len(shape) == 1:
        return (slice(0, min(shape[0], 200)),)
    lead = (0,) * (len(shape) - 2)
    return (*lead, slice(0, min(shape[-2], 24)), slice(0, min(shape[-1], 10)))


def leaf(values: np.ndarray[Any, Any], spec: ColumnSpec) -> np.ndarray[Any, Any]:
    out = values
    for name in spec.member_path:
        out = out[name]
    if spec.kind == "array":
        rd = spec.dtype.read_dtype
        assert rd is not None
        assert rd.subdtype is not None
        sub = rd.subdtype[1]
        return np.asarray(out).reshape((-1, *sub))
    return np.asarray(out).reshape(-1)


def fake_refs(values: np.ndarray[Any, Any], spec: ColumnSpec) -> list[Ref]:
    refs = []
    for i, value in enumerate(values.tolist()):
        if not value:
            refs.append(Ref("null"))
        elif spec.kind == "region_ref":
            refs.append(Ref("region", 1000 + i, "dataset", "[2:5, 3:4]", ((2, 5), (3, 4))))
        else:
            refs.append(Ref("object", 1000 + i, "group" if i % 2 else "dataset"))
    return refs


def fake_paths(n: int) -> dict[int, str]:
    paths: dict[int, str] = {}
    for i in range(n):
        if i % 3 == 0:
            paths[1000 + i] = f"/target/{i}"
        elif i % 3 == 1:
            paths[1000 + i] = NO_PATH
    return paths


def float_back(text: str, dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    """A float cell or copy text read back as ``dtype``: through Python's float, except for a
    float wider than float64 (long double on Linux x86-64), whose shortest texts carry more
    digits than a float64 holds; NumPy parses those at the type's own precision."""
    if dtype.kind == "f" and dtype.itemsize > 8:
        return np.array(dtype.type(text))
    return np.array(float(text)).astype(dtype)


def check_column(values: np.ndarray[Any, Any], spec: ColumnSpec, where: str) -> int:
    """Block vs scalar paths, safe texts, float round trips, F_NUM, tooltips, copy texts."""
    refs: list[Ref] | None = None
    path_sets: list[dict[int, str] | None] = [None]
    if spec.kind in ("object_ref", "region_ref"):
        refs = fake_refs(values, spec)
        values = np.full(values.shape, None, dtype=object)
        path_sets = [fake_paths(len(refs)), None]
    precision = time_precision(values, spec)
    formats = FORMATS if spec.kind in FORMAT_SENSITIVE else [AUTO]
    checked = 0
    for fmt in formats:
        for paths in path_sets:
            texts, styles = format_column(
                values, spec, fmt, refs=refs, paths=paths, precision=precision
            )
            assert len(texts) == len(styles) == values.shape[0], where
            for i, (text, style) in enumerate(zip(texts, styles, strict=True)):
                ref = None if refs is None else refs[i]
                path = None
                if ref is not None:
                    path = UNLOCATABLE if paths is None else paths.get(ref.addr)
                got = format_cell(values[i], spec, fmt, ref=ref, path=path, precision=precision)
                assert got == (text, style), (where, i, fmt, got, text, style)
                assert not UNSAFE.search(text), (where, text)
                kind = spec.kind
                if kind in NUMBER_KINDS:
                    assert style & F_NUM, (where, text)
                elif kind in TIME_TEXT_KINDS:
                    assert bool(style & F_NUM) == (
                        DATETIME_TEXT.match(text) is None and text != "NaT"
                    ), (where, text)
                else:
                    assert not style & F_NUM, (where, text)
                if kind == "float" and fmt.float_mode == "auto" and not style & SPECIAL:
                    back = float_back(text, values.dtype)
                    assert back == values[i] or (back == 0 and values[i] == 0), (where, text)
                checked += 1
    n = values.shape[0]
    for i in {0, n // 2, n - 1}:
        ref = None if refs is None else refs[i]
        tip = tooltip(
            values[i],
            spec,
            AUTO,
            where=f"row {i:,} · c{spec.index}",
            ref=ref,
            path=None if ref is None else f"/target/{i}",
        )
        assert len(tip) <= TOOLTIP_CHARS, where
        assert UNSAFE.search(tip.replace("\n", " ").replace("\t", " ")) is None, (where, tip)
    copied = copy_texts(
        values, spec, refs=refs, paths=fake_paths(n) if refs else None, precision=precision
    )
    assert len(copied) == n, where
    if spec.kind == "float":
        for text, value in zip(copied, values, strict=True):
            back = float_back(text, values.dtype)
            assert back == value or (np.isnan(back) and np.isnan(value)), (where, text)
    return checked


def conventions_of(handle: LocalH5File, info: NodeInfo) -> dict[str, object]:
    attrs = list_attrs(handle, info.path, read_vlen=True)
    wanted = convention_names(info, (a.name for a in attrs))
    return {a.name: a.value for a in attrs if a.name in wanted}


def check_fixture_file(path: Path, budget: MemoryBudget, slicer: Slicer) -> int:
    checked = 0
    refused: list[tuple[str, str]] = []
    with open_file(path, budget) as handle:
        root = {
            a.name: a.value
            for a in list_attrs(handle, "/", read_vlen=False)
            if a.name in CONVENTION_NAMES and not a.truncated
        }
        for dataset in dataset_paths(path):
            info = slicer.info(handle, dataset)
            if info.shape is None or 0 in info.shape:
                continue
            specs = column_specs(info, conventions_of(handle, info), root)
            if len(specs) > 60:
                specs = specs[:50] + specs[-10:]
            try:
                with slicer.read(
                    handle, ReadRequest(dataset, window(info.shape) if info.shape else None)
                ) as result:
                    data = result.array
                    for spec in specs:
                        checked += check_column(leaf(data, spec), spec, f"{path.name}{dataset}")
            except TinyH5Error as exc:
                refused.append((dataset, str(exc)))
    for dataset, reason in refused:
        assert dataset in REFUSED or path.name.startswith("bad_"), (dataset, reason)
    return checked


@pytest.fixture(scope="module")
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture(scope="module")
def slicer(budget: MemoryBudget) -> Slicer:
    return Slicer(budget)


@pytest.mark.parametrize(
    ("name", "filename", "at_least"),
    [
        ("zoo", "zoo.h5", 40_000),
        ("pandas_store", "pandas_store.h5", 10_000),
        ("big_table", "big_table.h5", 2_000),
        ("huge_sparse", "huge_sparse.h5", 1_000),
        ("huge_contig", "huge_contig.h5", 500),
        ("wide_group", "wide_group.h5", 500),
        ("bad", "bad_base.h5", 100),
        ("bad", "bad_filter.h5", 10),
    ],
)
def test_every_column_of_every_ci_fixture(  # noqa: PLR0917  (parametrized)
    name: str,
    filename: str,
    at_least: int,
    fixtures: FixtureStore,
    budget: MemoryBudget,
    slicer: Slicer,
) -> None:
    checked = check_fixture_file(fixtures.path(name, filename), budget, slicer)
    assert checked >= at_least


@pytest.fixture(scope="module")
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    handle = open_file(fixtures.path("zoo", "zoo.h5"), budget)
    yield handle
    handle.close()


def read_column(
    handle: LocalH5File, slicer: Slicer, path: str, member: str | None = None
) -> tuple[np.ndarray[Any, Any], ColumnSpec]:
    info = slicer.info(handle, path)
    specs = column_specs(info, conventions_of(handle, info), {})
    spec = specs[0] if member is None else next(s for s in specs if s.name == member)
    with slicer.read(handle, ReadRequest(path)) as result:
        return leaf(result.array, spec).copy(), spec


def test_new_zoo_datasets_golden(zoo: LocalH5File, slicer: Slicer, fixtures: FixtureStore) -> None:
    """Golden rows of the renderer cases wave 1-0 added to zoo (contract 8.1.4)."""
    expected: dict[str, list[tuple[str, int]]] = {
        "/dtypes/be_f2": [
            ("0.0", F_NUM),
            ("-0.0", F_NUM),
            ("1.5", F_NUM),
            ("-2.25", F_NUM),
            ("0.3333", F_NUM),
            ("65500.0", F_NUM),
            ("6e-08", F_NUM),
            ("Inf", SPECIAL | F_NUM),
            ("-Inf", SPECIAL | F_NUM),
            ("NaN", SPECIAL | F_NUM),
        ],
        "/dtypes/be_c16": [
            ("1.0+2.0j", F_NUM),
            ("-3.5+0.25j", F_NUM),
            ("0.0+0.0j", F_NUM),
            ("1e+30-1e-30j", F_NUM),
            ("NaN+1.0j", SPECIAL | F_NUM),
            ("Inf-Infj", SPECIAL | F_NUM),
        ],
        "/dtypes/be_bitfield16": [
            ("0x0001", F_NUM),
            ("0x8000", F_NUM),
            ("0xffff", F_NUM),
            ("0x1234", F_NUM),
            ("0xbb78", F_NUM),
            ("0x0000", F_NUM),
        ],
        "/dtypes/be_vlen_i4": [
            ("[1, 2, 3]", NORMAL),
            ("[]", MUTED),
            ("[258]", NORMAL),
            ("[-2147483648, 2147483647, 0]", NORMAL),
        ],
        "/dtypes/enum_u16": [
            ("IDLE", NORMAL),
            ("RUNNING_AT_FULL_SPEED", NORMAL),
            ("MAX", NORMAL),
            ("12345", WARN),
            ("RUNNING_AT_FULL_SPEED", NORMAL),
        ],
        "/dtypes/enum_i64": [("MIN", NORMAL), ("ZERO", NORMAL), ("MAX", NORMAL), ("42", WARN)],
        "/dtypes/fixed_s4096": [
            ("0123456789abcdef" * 12 + "0123456…", F_TRUNC),
            ("short value", NORMAL),
            ("", NORMAL),
        ],
        "/dtypes/time_cf_days_noleap": [
            ("0", F_NUM),
            ("31", F_NUM),
            ("59", F_NUM),
            ("365", F_NUM),
            ("3650", F_NUM),
        ],
        "/dtypes/time_cf_bad_units": [("0.0", F_NUM), ("1.5", F_NUM), ("24.0", F_NUM)],
    }
    for path, rows in expected.items():
        values, spec = read_column(zoo, slicer, path)
        texts, styles = format_column(values, spec, AUTO)
        assert list(zip(texts, styles, strict=True)) == rows, path
    values, spec = read_column(zoo, slicer, "/dtypes/opaque_1k")
    texts, styles = format_column(values, spec, AUTO)
    assert all(t.endswith("…") and len(t) == 36 for t in texts)
    assert set(styles) == {F_TRUNC}
    assert copy_texts(values, spec)[0] == "0x" + bytes(values[0]).hex()
    info = fixtures.info("zoo")["long_text"]
    values, spec = read_column(zoo, slicer, "/dtypes/long_text")
    texts, styles = format_column(values, spec, AUTO)
    assert texts[0].startswith(info["head"])
    assert texts[0].endswith("…")
    assert styles[0] == F_TRUNC
    assert texts[1].startswith("cell\\tnext cell\\tlast cell\\nline ")
    assert styles[1] == F_TRUNC | F_ESC
    copied = copy_texts(values, spec)
    assert len(copied[0]) == info["chars"][0]
    assert copied[1] == values[1].decode()
    tip = tooltip(values[0], spec, AUTO, where="row 0 · c0")
    assert len(tip) <= TOOLTIP_CHARS
    assert tip.endswith("\n1,048,567 characters, 1,048,576 bytes")
    expected_text = display_text(values[0].decode("utf-8", "surrogateescape"))
    assert decode_text(values[0], limit=2_000_000)[0] == expected_text
    values, spec = read_column(zoo, slicer, "/dtypes/vlen_f8_big")
    texts, styles = format_column(values, spec, AUTO)
    assert texts == [
        "[0.5]",
        (
            "[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, "
            "3.0, 3.25, 3.5, 3.75, …]"
        ),
        "[]",
        "[1.5, -2.25, NaN]",
    ]
    assert list(styles) == [NORMAL, F_TRUNC, MUTED, NORMAL]
    assert tooltip(values[1], spec, AUTO, where="").endswith("\n131,072 elements")
    refs_values, kind = read_column(zoo, slicer, "/dtypes/compound_refs", "kind")
    assert format_column(refs_values, kind, AUTO)[0] == ["RED", "BLUE", "GREEN", "RED"]
    notes, note = read_column(zoo, slicer, "/dtypes/compound_refs", "note")
    assert format_column(notes, note, AUTO)[0] == ["first", "ünïcödé", "emoji 🚀", ""]


def test_scalar_compound_and_2d_compound(zoo: LocalH5File, slicer: Slicer) -> None:
    info = slicer.info(zoo, "/shapes/scalar_compound")
    specs = column_specs(info, {}, {})
    with slicer.read(zoo, ReadRequest("/shapes/scalar_compound")) as result:
        row = result.array
        assert [format_cell(row[s.member_path[0]][()], s, AUTO)[0] for s in specs] == [
            "7",
            "2.5",
            "label",
        ]
        assert [format_column(row[s.member_path[0]], s, AUTO)[0] for s in specs] == [
            ["7"],
            ["2.5"],
            ["label"],
        ]
    values, spec = read_column(zoo, slicer, "/shapes/compound_2d", "c")
    assert format_column(values[:5], spec, AUTO)[0] == ["r0c0", "r0c1", "r0c2", "r0c3", "r1c0"]


def test_specs_and_styles_constants() -> None:
    assert STYLE_MASK == 0x0F
    assert {NORMAL, SPECIAL, MUTED, LINK, ERROR, WARN} == {0, 1, 2, 3, 4, 5}
    for flag in (F_TRUNC, F_ESC, F_NUM):
        assert flag & STYLE_MASK == 0
    assert SEPARATORS["thin_space"] == "\u2009"


def test_real_reference_cells_render(
    zoo: LocalH5File, slicer: Slicer, fixtures: FixtureStore
) -> None:
    """Wave-1 integration: ``core.refs.RefCell`` records (W1-A) satisfy ``cells.RefLike``
    (W1-C) and render through both paths with paths from ``locate_addresses``."""
    expected_obj = [f"→ {p}" for p in fixtures.info("zoo")["obj_refs"][:3]] + ["null"]
    contiguous = "/layouts/contiguous"
    expected_reg = [
        f"→ {contiguous}[2:5, 3:4]",
        f"→ {contiguous}[10:12, 20:23]",
        f"→ {contiguous}[1:8, 0:1] (3 points)",
        "→ /shapes/five_d[1:2, 2:4, 0:1, 1:3, 5:6]",
        "null",
    ]
    cases = [
        ("/dtypes/obj_refs", None, expected_obj),
        ("/dtypes/region_refs", None, expected_reg),
        ("/dtypes/compound_refs", "obj", expected_obj),
        ("/dtypes/compound_refs", "reg", [expected_reg[i] for i in (0, 2, 3, 4)]),
    ]
    for path, member, expected in cases:
        values, spec = read_column(zoo, slicer, path, member)
        resolved: tuple[RefCell, ...] = resolve_refs(zoo, values)
        refs: tuple[RefLike, ...] = resolved  # mypy: RefCell satisfies the protocol
        found = locate_addresses(zoo, {c.addr for c in resolved if c.addr >= 0})
        nones = np.full(values.shape, None, dtype=object)
        texts, styles = format_column(nones, spec, AUTO, refs=refs, paths=found)
        assert texts == expected, (path, member)
        for i, ref in enumerate(resolved):
            got = format_cell(None, spec, AUTO, ref=ref, path=found.get(ref.addr))
            assert got == (texts[i], styles[i]), (path, member, i)
            want = MUTED if ref.kind == "null" else LINK
            assert styles[i] & STYLE_MASK == want, (path, member, i)
        copied = copy_texts(nones, spec, refs=refs, paths=found)
        assert copied == [t.removeprefix("→ ") if t != "null" else "" for t in texts]
        # Without a paths snapshot the copy names the address (5.1.1).
        bare = copy_texts(nones, spec, refs=refs)
        for text, ref in zip(bare, resolved, strict=True):
            if ref.kind != "null":
                assert text.startswith(f"<{ref.obj_type} at address {ref.addr}>"), text


def test_copy_texts_without_pacing_never_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """M5a 4.2.7: ``pace=False`` (the worker's export) gives the same texts, keeps every
    NumPy call within FORMAT_SLICE elements and never sleeps; ``pace=True`` still pauses."""
    takes: list[int] = []
    sleeps: list[float] = []
    original = cells._Pacer.take

    def take(self: Any, count: int) -> None:
        takes.append(count)
        original(self, count)

    monkeypatch.setattr(cells._Pacer, "take", take)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    rng = np.random.default_rng(11)
    cases: list[tuple[np.ndarray[Any, Any], ColumnSpec]] = [
        (rng.standard_normal(65_536), spec_of(F8)),
        (rng.integers(-(2**62), 2**62, 40_000, dtype=np.int64), spec_of("<i8")),
        (np.zeros((5000, 3, 4), dtype=np.float32), spec_of(np.dtype(("<f4", (3, 4))))),
        (np.arange(10_000, dtype=np.int64), spec_of("<i8", {"units": "seconds since 2000-01-01"})),
        (rng.standard_normal(9000) + 1j * rng.standard_normal(9000), spec_of("<c16")),
    ]
    for values, spec in cases:
        sleeps.clear()
        paced = copy_texts(values, spec)
        assert sleeps  # the I/O thread's copy pauses between slices
        sleeps.clear()
        takes.clear()
        quick = copy_texts(values, spec, pace=False)
        assert quick == paced
        assert sleeps == []
        assert takes
        assert max(takes) <= FORMAT_SLICE

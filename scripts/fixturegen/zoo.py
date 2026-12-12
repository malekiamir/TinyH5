"""``zoo.h5``: one file holding every datatype, shape, layout, filter, link and attribute kind
the viewer must handle, plus the companion files it points at.

Companions, written before ``zoo.h5`` into the same directory:

* ``zoo_external.h5``: ``/data`` (5×4 float64, ``row * 10 + col``), the target of
  ``/links/external``.
* ``zoo_external.raw``: the raw little-endian int32 storage of ``/layouts/external_raw``: two
  240-byte segments at offsets 64 and 512 behind a text header.
* ``vds_src_0.h5`` ... ``vds_src_3.h5``: ``/data`` (100×50 float32) each, the sources of
  ``/vds/good`` and of rows 0-299 of ``/vds/missing``, referenced by relative name.
  ``vds_src_missing.h5`` holds rows 300-399 of ``/vds/missing``; it is deleted once both files
  are closed, so those rows read the fill value.
* ``userblock.h5``: HDF5 behind a 512-byte user block of text.
* ``mat73.mat``: MATLAB 7.3 layout: a 512-byte user block starting ``MATLAB 7.3 MAT-file`` and
  a 3×4 MATLAB matrix stored column-major as the 4×3 dataset ``/x`` with
  ``MATLAB_class = "double"``.

``zoo.h5`` is written with ``libver=("v108", "latest")``, so every group uses the new link
storage:

``/dtypes``   every integer and float width, x87 ``float80_raw``, complex, bool, big-endian,
              fixed and vlen strings (ASCII, UTF-8, invalid UTF-8), ragged vlen, opaque (plain,
              tagged, numpy datetime64 / timedelta64), bitfields, an enum holding an unlabelled
              value, compounds (simple, nested, 2340 fields), an array type, object and region
              references, CF time axes, an HDF5 TIME and an HDF5 2.0 native complex; and the
              data grid's renderer cases (Milestone 3): big-endian float16, complex128,
              bitfield16 and vlen int32, uint16 and int64 enums, a 1 MiB string, 4096-byte
              strings, 1024-byte opaque values, a 2**17-element vlen row, a compound of
              references, an enum and a vlen string, a CF axis in the noleap calendar and one
              with unparsable units.
``/shapes``   scalars, a null dataspace, zero-size 1-D, 2-D (no rows; no columns), 3-D and
              compound, 5-D, chunked 6-D and a 2-D compound.
``/layouts``  compact, contiguous, scale-offset + shuffle + gzip + fletcher32 in one pipeline,
              nbit, resized, external raw.
``/filters``  one 250×400 dataset per hdf5plugin filter, LZF, and a stacked pipeline.
``/links``    soft (absolute, relative, to a group, broken, chained, looping), external
              (resolving, missing file, the file itself) and a second hard link.
``/cycle``    hard links back to ``/cycle`` and to ``/``.
``/types``    committed compound and enum datatypes and objects using them.
``/groups``   empty, compact (3 links), dense with creation order (5000), Unicode names.
``/attrs``    a group and a dataset carrying every attribute type (incl. an 800 KB array),
              300 attributes, attributes in creation order.
``/images``   HDF5 Image spec grayscale and truecolor, an image stack, a large chunked image.
``/vds``      ``good`` and ``missing`` virtual datasets.
``/netcdf``   CF / netCDF-4 style variables with dimension scales.
``/netcdf_dsg`` CF discrete sampling geometry (Milestone 5b): a phantom dimension ``obs``
              (a netCDF dimension without a coordinate variable) of 50 rows, the auxiliary
              coordinates ``time`` (CF time units), ``lat`` and ``lon`` along it, and the data
              variables ``temperature`` (fixed-length ``coordinates = "time lat lon"``) and
              ``pressure`` (variable-length ``coordinates = "lat lon"``). Every attribute but
              ``pressure``'s ``coordinates`` is a fixed-length ASCII string.

``info["objects"]`` maps every created path to ``{"kind", "dtype", "shape", "layout",
"filters", "note"}`` (links also carry ``"target"`` and ``"resolves"``). ``dtype`` is numpy's
``dtype.str`` for plain numbers, booleans, complex numbers and datetimes, otherwise a short label
such as ``"|S10 utf-8"``, ``"vlen str ascii"``, ``"vlen <i4"``, ``"enum |i1"``,
``"compound(5)"``, ``"<f4(3, 4)"``, ``"opaque16 'tinyh5:uuid'"``, ``"bitfield8"``,
``"float80 (16 bytes)"``, ``"time64"``, ``"<c8 (H5T_COMPLEX)"`` or ``"object reference"``.
``info["values"]`` holds the exact values of the small datasets in JSON-safe form: floats as
``float.hex()`` strings, byte strings as ``bytes.hex()`` strings, complex numbers as
``[real, imag]`` pairs of such strings, datetimes and timedeltas as int64 counts and compounds as
``{field: column}``. ``info["formulas"]`` describes the generated datasets.

Facts measured with h5py 3.16 / HDF5 2.0 (macOS arm64) that shaped the file:

* An object-header message holds at most 64 KiB and a compound datatype is a single message:
  2340 ``<f4`` members named ``f0000`` ... fit, 2341 fail with "object header message is too
  large" (2379 with the shortest names, 1092 with ``libver="earliest"``; shared object-header
  messages do not lift the limit). ``compound_wide`` therefore has 2340 fields, not 3000.
* h5py refuses fletcher32 together with scale-offset, so that pipeline is built by hand in
  h5py's own order: scale-offset, shuffle, deflate, fletcher32 (the checksum covers the
  compressed bytes, so the lossy scale-offset step cannot break it).
* Relative VDS source names and relative external-link file names resolve against the directory
  of the file holding them, whatever the working directory. External raw storage resolves that
  way only with the ``${ORIGIN}`` efile prefix (otherwise against the working directory), and
  HDF5 writes it relative to the working directory, so ``/layouts/external_raw`` is never written
  through HDF5: its raw file is written directly.
* Objects created with ``track_times=False`` carry no timestamps and groups never do, but a
  committed datatype always does (``TypeID.commit`` takes no datatype-creation property list):
  two generations differ only inside the object headers of ``/types/compound_t`` and
  ``/types/enum_t``.
* h5py cannot map the x87 type to numpy (``.dtype`` raises ``ValueError``); HDF5 converts it when
  read with ``H5T_NATIVE_DOUBLE``. A tagged opaque type only reads with itself as the memory type
  (``dset[()]`` fails: "no appropriate function for conversion path") and the HDF5 TIME class has
  no numpy equivalent at all (``TypeError``); bitfields read either way.
* h5py 3.16 writes a vlen sequence of big-endian numbers correctly but reads its elements back
  in file byte order labelled native (``/dtypes/be_vlen_i4``: 1 reads as 16777216, whatever
  the memory type); core's Slicer repairs them (``core.dtypes.repair_vlen``) and the
  verification here compares the stored bytes.

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.zoo --out DIR``.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import h5py
import hdf5plugin
import numpy as np
from h5py import h5a, h5d, h5o, h5p, h5r, h5s, h5t, h5z

from fixturegen.common import (
    FixtureContext,
    FixtureResult,
    atomic_output,
    bitfield_type,
    create_with_dcpl,
    main_for,
    make_dcpl,
    set_ascii_attr,
)

NAME: Final = "zoo"
FILENAME: Final = "zoo.h5"
EXTERNAL_FILE: Final = "zoo_external.h5"
EXTERNAL_RAW: Final = "zoo_external.raw"
VDS_SOURCES: Final = ("vds_src_0.h5", "vds_src_1.h5", "vds_src_2.h5", "vds_src_3.h5")
VDS_MISSING_SOURCE: Final = "vds_src_missing.h5"
USERBLOCK_FILE: Final = "userblock.h5"
MAT73_FILE: Final = "mat73.mat"
#: Every file in the result, in the order it is written (the deleted VDS source is not one).
FILES: Final = (EXTERNAL_FILE, EXTERNAL_RAW, *VDS_SOURCES, FILENAME, USERBLOCK_FILE, MAT73_FILE)
LIBVER: Final = ("v108", "latest")
ZOO_TITLE: Final = "TinyH5 fixture zoo: every datatype, shape, layout, filter, link and attribute"

# --- /dtypes -----------------------------------------------------------------------------------

INT_TYPES: Final = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
FLOAT_TYPES: Final = ("float16", "float32", "float64")
COMPLEX_VALUES: Final = (1 + 2j, -3.5 + 0.25j, 0j, 1e30 - 1e-30j)
BOOL_VALUES: Final = (True, False, True, True, False)
BE_F8_VALUES: Final = (1.5, -2.0, 1e300, -0.0, math.pi)
BE_I4_VALUES: Final = (1, -2, 2**31 - 1, -(2**31), 258)
FIXED_ASCII_VALUES: Final = (b"abc", b"0123456789", b"", b"with space")
#: Encoded UTF-8; the last value ends in a lone lead byte (a character cut by the fixed size).
FIXED_UTF8_VALUES: Final = (
    "ünï".encode(),
    "日本".encode(),
    b"ascii",
    b"0123456789",
    b"abcdefghi\xc3",
)
VLEN_UTF8_VALUES: Final = (
    "",
    "plain ascii",
    "héllo wörld",
    "日本語テキスト",
    "emoji 🚀🌍👍🏽",
    "Ελληνικά",
    "مرحبا",
    "tab\tand\nnewline",
)
VLEN_ASCII_VALUES: Final = (b"alpha", b"", b"gamma ray", b"tab\tand\nnewline")
#: Stored in a vlen string dataset flagged ASCII: HDF5 keeps the bytes as they are.
INVALID_UTF8_VALUES: Final = (
    b"\xff\xfe\xfd",
    b"valid ascii",
    b"\xc3\x28",
    b"",
    b"\xed\xa0\x80",
    b"cut \xe2\x82",
)
VLEN_INT32_VALUES: Final = ((1, 2, 3), (), (4,), (5, 6, 7, 8, 9), (-(2**31), 2**31 - 1))
OPAQUE_TAG: Final = "tinyh5:uuid"
OPAQUE_ROWS: Final = 3
ENUM_LABELS: Final = {"RED": 0, "GREEN": 1, "BLUE": 2}
#: 7 has no label.
ENUM_VALUES: Final = (0, 1, 2, 7, 2, 0)
BITFIELD8_VALUES: Final = (0b0000_0001, 0b1000_0000, 0xFF, 0x5A, 0)
BITFIELD16_VALUES: Final = (0x0001, 0x8000, 0xFFFF, 0x1234, 0)
DATETIME_VALUES: Final = (
    "1970-01-01T00:00:00",
    "2000-02-29T12:00:00.5",
    "2024-12-31T23:59:59.999999999",
    "NaT",
)
TIMEDELTA_SECONDS: Final = (0, 1500, -86_400, None)  # None: NaT
TIME_CF_VALUES: Final = (0, 951_782_400, 1_700_000_000, -86_400)
TIME_CF_UNITS: Final = "seconds since 1970-01-01 00:00:00"
TIME_CF_MS_VALUES: Final = (0.0, 1000.5, 86_400_000.0, 757_382_400_000.0)
TIME_CF_MS_UNITS: Final = "milliseconds since 2000-01-01 00:00:00"
TIME_UNIX_VALUES: Final = (0, 1_000_000_000, 1_700_000_000)
#: /dtypes/float80_raw read as float64. The last element is stored as 1 + 2**-63, which only
#: extended precision holds: it reads back as 1.0.
FLOAT80_VALUES: Final = (1.0, -2.5, math.pi, 1e300, 0.0, 1.0)
COMPOUND_SIMPLE: Final = np.dtype(
    [("id", "<i4"), ("x", "<f8"), ("y", "<f8"), ("ok", "?"), ("label", "S8")]
)
COMPOUND_NESTED: Final = np.dtype(
    [
        ("id", "<i4"),
        ("pos", [("x", "<f8"), ("y", "<f8"), ("err", [("sx", "<f4"), ("sy", "<f4")])]),
        ("vals", "<f4", (3,)),
        ("note", h5py.string_dtype("utf-8")),
    ]
)
NESTED_NOTES: Final = ("first", "ünïcödé", "", "emoji 🚀")
#: The widest ``<f4`` compound HDF5 can store (see the module docstring; planned: 3000).
WIDE_FIELDS: Final = 2340
WIDE_ROWS: Final = 100
WIDE_FIELD_FORMAT: Final = "f{:04d}"
ARRAY_DTYPE: Final = np.dtype(("<f4", (3, 4)))
ARRAY_ROWS: Final = 5
#: Region references of /dtypes/region_refs; the last element is a null reference.
POINTS: Final = ((1, 0), (4, 0), (7, 0))

# --- /dtypes: the data grid's renderer cases (Milestone 3) -------------------------------------

BE_BITFIELD16_VALUES: Final = (0x0001, 0x8000, 0xFFFF, 0x1234, 0xBB78, 0)
BE_COMPLEX_VALUES: Final = (*COMPLEX_VALUES, complex(math.nan, 1.0), complex(math.inf, -math.inf))
BE_VLEN_I4_VALUES: Final = ((1, 2, 3), (), (258,), (-(2**31), 2**31 - 1, 0))
ENUM_U16_LABELS: Final = {"IDLE": 0, "RUNNING_AT_FULL_SPEED": 1000, "MAX": 65535}
#: 12345 has no label.
ENUM_U16_VALUES: Final = (0, 1000, 65535, 12345, 1000)
ENUM_I64_LABELS: Final = {"MIN": -(2**63), "ZERO": 0, "MAX": 2**63 - 1}
#: 42 has no label.
ENUM_I64_VALUES: Final = (-(2**63), 0, 2**63 - 1, 42)
#: /dtypes/long_text row 0 holds exactly this many UTF-8 bytes (and more than a million
#: characters: the popover clips at 1,000,000).
LONG_TEXT_BYTES: Final = 1 << 20
LONG_TEXT_HEAD: Final = "long text ✓ 日本語 · "
LONG_TEXT_FILL: Final = "The quick brown fox jumps over the lazy dog. 0123456789 "
#: /dtypes/long_text row 1: exactly this many characters, with tabs and newlines.
LONG_TEXT_LINE_CHARS: Final = 300
LONG_TEXT_LINE_PIECE: Final = "cell\tnext cell\tlast cell\nline "
FIXED_S4096_SIZE: Final = 4096
FIXED_S4096_FILL: Final = "0123456789abcdef"
FIXED_S4096_VALUES: Final = (
    (FIXED_S4096_FILL * (FIXED_S4096_SIZE // len(FIXED_S4096_FILL))).encode("ascii"),
    b"short value",
    b"",
)
OPAQUE_1K_SIZE: Final = 1024
OPAQUE_1K_ROWS: Final = 3
#: /dtypes/vlen_f8_big: one long row (row 1) of this many float64 values, the rest short.
VLEN_BIG_ELEMENTS: Final = 2**17
VLEN_BIG_SHORT: Final = ((0.5,), (), (1.5, -2.25, math.nan))
COMPOUND_REFS_KINDS: Final = ("RED", "BLUE", "GREEN", "RED")
COMPOUND_REFS_NOTES: Final = ("first", "ünïcödé", "emoji 🚀", "")
TIME_NOLEAP_VALUES: Final = (0, 31, 59, 365, 3650)
TIME_NOLEAP_UNITS: Final = "days since 2000-01-01"
TIME_BAD_VALUES: Final = (0.0, 1.5, 24.0)
TIME_BAD_UNITS: Final = "hours since 2000-13-45 00:00:00"

# --- /shapes, /layouts, /filters ---------------------------------------------------------------

SCALAR_STR: Final = "scalar string ✓"
SCALAR_COMPOUND: Final = np.dtype([("id", "<i4"), ("value", "<f8"), ("tag", "S5")])
SCALAR_COMPOUND_VALUE: Final = (7, 2.5, b"label")
FIVE_D_SHAPE: Final = (3, 4, 5, 6, 7)
SIX_D_SHAPE: Final = (2, 3, 4, 2, 3, 4)
SIX_D_CHUNKS: Final = (1, 2, 3, 2, 2, 3)
#: The 3-field compound of /shapes/zero_compound and /shapes/compound_2d.
SHAPE_COMPOUND: Final = np.dtype([("a", "<i4"), ("b", "<f8"), ("c", "S8")])
COMPOUND_2D_SHAPE: Final = (1000, 4)
CONTIGUOUS_SHAPE: Final = (100, 100)
ALL_BUILTIN_SHAPE: Final = (200, 300)
ALL_BUILTIN_CHUNKS: Final = (64, 128)
#: Filter pipeline of /layouts/chunked_all_builtin: scale-offset, shuffle, deflate, fletcher32.
ALL_BUILTIN_FILTERS: Final = (6, 2, 1, 3)
NBIT_SHAPE: Final = (100, 100)
NBIT_CHUNKS: Final = (32, 32)
NBIT_PRECISION: Final = 12
RESIZE_FROM: Final = 10
RESIZE_TO: Final = 25
EXTERNAL_SHAPE: Final = (12, 10)
#: (offset, size) of each segment of zoo_external.raw.
EXTERNAL_SEGMENTS: Final = ((64, 240), (512, 240))
EXTERNAL_RAW_HEADER: Final = b"TinyH5 external raw storage of zoo.h5:/layouts/external_raw\n"
EXTERNAL_RAW_SIZE: Final = 752
FILTER_SHAPE: Final = (250, 400)
FILTER_CHUNKS: Final = (64, 128)
STACKED_FILTERS: Final = (2, 32015, 1)
#: Values of the /filters datasets by data kind (see :func:`filter_data`).
FILTER_FORMULAS: Final = {
    "float32": "float32(row * 0.25 + col * 0.125 + ((row * 7 + col * 3) % 16) * 0.0625)",
    "uint16": "uint16((row * 13 + col * 7) % 4096)",
}


@dataclass(frozen=True)
class FilterSpec:
    """One dataset of ``/filters``."""

    name: str
    filter_id: int
    data: str  # "float32" or "uint16"
    tolerance: float | None  # largest absolute error allowed; None: lossless
    params: str
    options: Callable[[], Mapping[str, Any]]


FILTER_SPECS: Final = (
    FilterSpec(
        "blosc",
        32001,
        "float32",
        None,
        "lz4, clevel 5, byte shuffle",
        lambda: hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE),
    ),
    FilterSpec(
        "blosc2",
        32026,
        "float32",
        None,
        "zstd, clevel 5, bit shuffle",
        lambda: hdf5plugin.Blosc2(cname="zstd", clevel=5, filters=hdf5plugin.Blosc2.BITSHUFFLE),
    ),
    FilterSpec("zstd", 32015, "float32", None, "clevel 3", lambda: hdf5plugin.Zstd(clevel=3)),
    FilterSpec("lz4", 32004, "float32", None, "default block size", hdf5plugin.LZ4),
    FilterSpec(
        "bitshuffle", 32008, "float32", None, "lz4", lambda: hdf5plugin.Bitshuffle(cname="lz4")
    ),
    FilterSpec(
        "bzip2", 307, "float32", None, "block size 9", lambda: hdf5plugin.BZip2(blocksize=9)
    ),
    FilterSpec(
        "zfp_rate", 32013, "float32", 1e-2, "rate 16 bits/value", lambda: hdf5plugin.Zfp(rate=16.0)
    ),
    FilterSpec(
        "zfp_accuracy",
        32013,
        "float32",
        1e-3,
        "accuracy 1e-3",
        lambda: hdf5plugin.Zfp(accuracy=1e-3),
    ),
    FilterSpec("sz", 32017, "float32", 1e-3, "absolute 1e-3", lambda: hdf5plugin.SZ(absolute=1e-3)),
    FilterSpec(
        "sz3", 32024, "float32", 1e-3, "absolute 1e-3", lambda: hdf5plugin.SZ3(absolute=1e-3)
    ),
    FilterSpec(
        "sperr", 32028, "float32", 1e-3, "absolute 1e-3", lambda: hdf5plugin.Sperr(absolute=1e-3)
    ),
    FilterSpec("fcidecomp", 32018, "uint16", None, "JPEG-LS", hdf5plugin.FciDecomp),
    FilterSpec("htj2k", 32033, "uint16", None, "lossless", hdf5plugin.Htj2k),
    FilterSpec("lzf", 32000, "float32", None, "h5py built-in", lambda: {"compression": "lzf"}),
)

# --- /types, /groups, /attrs -------------------------------------------------------------------

COMMITTED_COMPOUND: Final = np.dtype([("id", "<i4"), ("x", "<f8"), ("y", "<f8"), ("name", "S12")])
COMMITTED_ENUM_LABELS: Final = {"OFF": 0, "ON": 1, "UNKNOWN": 255}
DENSE_CHILDREN: Final = 5000
#: Child ``i`` of /groups/dense_5000 in creation order is ``item_{(i * 2357) % 5000:04d}``.
DENSE_STEP: Final = 2357
UNICODE_NAMES: Final = (
    "ünïcödé",
    "日本語のグループ",
    "emoji 🚀🌍",
    "Ελληνικά",
    "עברית",
    "café (NFC)",
    "cafe\u0301 (NFD)",
    "name with  double  spaces",
    " leading space",
    "trailing space ",
)
UNICODE_ATTR_NAME: Final = "ünïcödé 名前 🚀"
LONG_ATTR_NAME: Final = ("long_attribute_name_" * 20)[:400]
BIG_ATTR_ELEMENTS: Final = 100_000
MANY_ATTRS: Final = 300
ORDERED_ATTR_NAMES: Final = ("zeta", "alpha", "mu", "beta", "omega")
ATTR_COMPOUND: Final = np.dtype([("id", "<i4"), ("value", "<f8"), ("tag", "S4")])
#: Objects the reference attributes of /attrs/on_group and /attrs/on_dataset point at.
ATTR_REF_TARGETS: Final = {"object_ref": "/dtypes/int32", "region_ref": "/layouts/contiguous"}

# --- /images, /vds, /netcdf, companions --------------------------------------------------------

IMAGE_TILE: Final = 512
IMAGE_VERSION: Final = "1.2"
VDS_SHAPE: Final = (400, 50)
VDS_ROWS_PER_SOURCE: Final = 100
VDS_FILL: Final = -9999.0
VDS_FORMULA: Final = "float32(row * 100 + col)"
NC_TIMES: Final = 24
NC_LATS: Final = 10
NC_LONS: Final = 20
NC_STATIONS: Final = 5
NC_FILL: Final = -999.0
#: Name netCDF-4 gives a dimension that has no coordinate variable (``"%s%10d"``).
NC_DIM_WITHOUT_VARIABLE: Final = f"This is a netCDF dimension but not a netCDF variable.{2:10d}"
#: /netcdf_dsg: observations along one phantom dimension (CF discrete sampling geometry).
DSG_ROWS: Final = 50
DSG_DIM_WITHOUT_VARIABLE: Final = (
    f"This is a netCDF dimension but not a netCDF variable.{DSG_ROWS:10d}"
)
DSG_TIME_UNITS: Final = "seconds since 2020-01-01"
DSG_TIME_STEP: Final = 600.0  # seconds between observations
#: The coordinates attributes: (text, stored as a fixed-length string).
DSG_COORDINATES: Final = {
    "/netcdf_dsg/temperature": ("time lat lon", True),
    "/netcdf_dsg/pressure": ("lat lon", False),
}
#: The coordinate that labels each data variable's rows (contract 3.6.5: the first listed 1-D
#: coordinate along the row dimension that is time-like, else the first listed).
DSG_ROW_LABELS: Final = {
    "/netcdf_dsg/temperature": "/netcdf_dsg/time",
    "/netcdf_dsg/pressure": "/netcdf_dsg/lat",
}
USERBLOCK_SIZE: Final = 512
USERBLOCK_TEXT: Final = (
    b"TinyH5 fixture userblock.h5: the HDF5 data starts at byte 512, after this user block.\n"
)
MAT73_TEXT: Final = (
    b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Sat Oct 31 12:00:00 2026 "
    b"HDF5 schema 1.00 ."
)
#: MATLAB's 3x4 matrix reshape(1:12, 3, 4), stored column-major as a 4x3 dataset.
MAT73_SHAPE: Final = (4, 3)

_TIMES_FLAG: Final = 0x20  # H5O_HDR_STORE_TIMES in an object header's flags
_LAYOUTS: Final = {
    h5d.COMPACT: "compact",
    h5d.CONTIGUOUS: "contiguous",
    h5d.CHUNKED: "chunked",
    h5d.VIRTUAL: "virtual",
}
_MSG_LINK: Final = 0x06  # HDF5 link message: present in compact (not dense) new-style groups


# --- labels and JSON-safe values ---------------------------------------------------------------


def numpy_label(dtype: Any) -> str:
    """The ``info`` dtype label of a dataset created from numpy dtype ``dtype``."""
    dt = np.dtype(dtype)
    string = h5py.check_string_dtype(dt)
    if string is not None:
        if string.length is None:
            return f"vlen str {string.encoding}"
        suffix = "" if string.encoding == "ascii" else f" {string.encoding}"
        return f"|S{string.length}{suffix}"
    ref = h5py.check_ref_dtype(dt)
    if ref is not None:
        return "region reference" if ref is h5py.RegionReference else "object reference"
    base = h5py.check_vlen_dtype(dt)
    if base is not None:
        return f"vlen {numpy_label(base)}"
    if dt.subdtype is not None:
        sub, shape = dt.subdtype
        return f"{numpy_label(sub)}({', '.join(str(int(n)) for n in shape)})"
    if dt.names is not None:
        return f"compound({len(dt.names)})"
    if dt.kind != "b" and h5py.check_enum_dtype(dt) is not None:
        return f"enum {dt.str}"
    if dt.kind == "V":
        return f"opaque{dt.itemsize}"
    return str(dt.str)


def type_label(tid: Any) -> str:
    """The same label, read back from an HDF5 datatype (an h5py ``TypeID``)."""
    cls = int(tid.get_class())
    size = int(tid.get_size())
    if cls == h5t.BITFIELD:
        order = " BE" if int(tid.get_order()) == h5t.ORDER_BE else ""
        return f"bitfield{8 * size}{order}"
    if cls == h5t.TIME:
        return f"time{8 * size}"
    if cls == h5t.OPAQUE:
        tag = bytes(tid.get_tag()).decode("utf-8", "replace")
        if not tag.startswith("NUMPY:"):
            return f"opaque{size}" + (f" {tag!r}" if tag else "")
    if cls == h5t.FLOAT and int(tid.get_precision()) not in (16, 32, 64):
        return f"float{int(tid.get_precision())} ({size} bytes)"
    if cls == h5t.COMPLEX:
        return f"{numpy_label(tid.dtype)} (H5T_COMPLEX)"
    return numpy_label(tid.dtype)


def to_json(value: Any) -> Any:
    """``value`` in the JSON-safe form of ``info["values"]`` (see the module docstring)."""
    if isinstance(value, np.ndarray):
        if value.dtype.names is not None:
            return {name: to_json(value[name]) for name in value.dtype.names}
        if value.dtype.kind in "mM":
            return to_json(value.astype(np.int64))
        return to_json(value.tolist())
    if isinstance(value, np.generic):
        return to_json(np.asarray(value))
    if isinstance(value, list | tuple):
        return [to_json(v) for v in value]
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, complex):
        return [value.real.hex(), value.imag.hex()]
    if isinstance(value, bytes | bytearray):
        return bytes(value).hex()
    raise TypeError(f"cannot record a {type(value).__name__} in info")


def int_values(name: str) -> list[int]:
    """``/dtypes/<name>`` of an integer type: both extremes and -1, 0, 1 (or 0, 1, 2)."""
    limits = np.iinfo(np.dtype(name))
    low, high = int(limits.min), int(limits.max)
    return [low, -1, 0, 1, high] if low < 0 else [0, 1, 2, high - 1, high]


def float_values(name: str) -> np.ndarray[Any, Any]:
    """``/dtypes/<name>`` of a float type: signed zeros, ordinary values, the largest finite
    value, the smallest subnormal, both infinities and NaN."""
    dt = np.dtype(name).newbyteorder("<")
    finfo = np.finfo(dt)
    values = [0.0, -0.0, 1.5, -2.25, 1 / 3, float(finfo.max), float(finfo.smallest_subnormal)]
    return np.array([*values, math.inf, -math.inf, math.nan], dtype=dt)


def x87_type() -> Any:
    """The x87 80-bit extended-precision type padded to 16 bytes (Linux x86_64 long double)."""
    tid = h5t.IEEE_F64LE.copy()
    tid.set_size(16)
    tid.set_precision(80)
    tid.set_fields(79, 64, 15, 0, 64)
    tid.set_ebias(16383)
    tid.set_norm(h5t.NORM_NONE)
    return tid


def x87_bytes(value: float) -> bytes:
    """``value`` (finite) as a little-endian x87 number padded to 16 bytes."""
    if not math.isfinite(value):
        raise ValueError(f"x87_bytes takes finite values, not {value}")
    if value == 0.0:
        return (0 if math.copysign(1.0, value) > 0 else 1 << 79).to_bytes(16, "little")
    mantissa, exponent = math.frexp(abs(value))  # value = mantissa * 2**exponent
    bits = int(mantissa * 2.0**64) | ((exponent - 1 + 16383) << 64)
    if value < 0:
        bits |= 1 << 79
    return bits.to_bytes(16, "little")


#: 1 + 2**-63 in x87 format: explicit integer bit plus the lowest mantissa bit.
X87_ONE_PLUS_ULP: Final = ((1 << 63) | 1 | (16383 << 64)).to_bytes(16, "little")


def float80_raw() -> list[bytes]:
    """The 16-byte elements of /dtypes/float80_raw."""
    return [x87_bytes(v) for v in FLOAT80_VALUES[:-1]] + [X87_ONE_PLUS_ULP]


def dense_child_name(i: int) -> str:
    """Name of the ``i``-th child created in /groups/dense_5000."""
    return f"item_{(i * DENSE_STEP) % DENSE_CHILDREN:04d}"


def filter_data(kind: str) -> np.ndarray[Any, Any]:
    """The values written to a /filters dataset of ``kind`` "float32" or "uint16"."""
    rows = np.arange(FILTER_SHAPE[0], dtype=np.int64)[:, None]
    cols = np.arange(FILTER_SHAPE[1], dtype=np.int64)[None, :]
    if kind == "uint16":
        return ((rows * 13 + cols * 7) % 4096).astype("<u2")
    if kind == "float32":
        steps = (rows * 7 + cols * 3) % 16
        values: np.ndarray[Any, Any] = (rows * 0.25 + cols * 0.125 + steps * 0.0625).astype("<f4")
        return values
    raise ValueError(f"unknown filter data kind {kind!r}")


def contiguous_values() -> np.ndarray[Any, Any]:
    """/layouts/contiguous: ``row * 1000 + col``."""
    rows = np.arange(CONTIGUOUS_SHAPE[0], dtype="<f8")[:, None]
    values: np.ndarray[Any, Any] = rows * 1000 + np.arange(CONTIGUOUS_SHAPE[1], dtype="<f8")
    return values.astype("<f8")


def all_builtin_values() -> np.ndarray[Any, Any]:
    """/layouts/chunked_all_builtin: ``row * 300 + col - 30000``."""
    rows = np.arange(ALL_BUILTIN_SHAPE[0], dtype=np.int32)[:, None]
    return rows * 300 + np.arange(ALL_BUILTIN_SHAPE[1], dtype=np.int32)[None, :] - 30_000


def nbit_values() -> np.ndarray[Any, Any]:
    """/layouts/chunked_nbit: ``(row * 37 + col * 11) % 4096`` (12 significant bits)."""
    rows = np.arange(NBIT_SHAPE[0], dtype=np.int64)[:, None]
    cols = np.arange(NBIT_SHAPE[1], dtype=np.int64)[None, :]
    return ((rows * 37 + cols * 11) % 4096).astype("<u2")


def wide_values() -> np.ndarray[Any, Any]:
    """/dtypes/compound_wide: field ``k`` of row ``r`` holds ``r * 10000 + k``."""
    grid = np.arange(WIDE_ROWS, dtype=np.float64)[:, None] * 10_000
    grid = (grid + np.arange(WIDE_FIELDS, dtype=np.float64)[None, :]).astype("<f4")
    dtype = np.dtype([(WIDE_FIELD_FORMAT.format(k), "<f4") for k in range(WIDE_FIELDS)])
    return np.ascontiguousarray(grid).view(dtype).reshape(WIDE_ROWS)


def array_values() -> np.ndarray[Any, Any]:
    """/dtypes/array_3x4: element ``i`` holds ``i * 100 + r * 10 + c`` at ``[r, c]``."""
    i = np.arange(ARRAY_ROWS)[:, None, None] * 100
    return (i + np.arange(3)[None, :, None] * 10 + np.arange(4)[None, None, :]).astype("<f4")


def long_text_values() -> tuple[str, str]:
    """/dtypes/long_text: a value of exactly :data:`LONG_TEXT_BYTES` UTF-8 bytes (a few
    multibyte characters, then ASCII text) and a line of :data:`LONG_TEXT_LINE_CHARS`
    characters holding tabs and newlines."""
    head = LONG_TEXT_HEAD.encode("utf-8")
    fill = LONG_TEXT_FILL * (LONG_TEXT_BYTES // len(LONG_TEXT_FILL) + 1)
    big = LONG_TEXT_HEAD + fill[: LONG_TEXT_BYTES - len(head)]
    pieces = LONG_TEXT_LINE_PIECE * (LONG_TEXT_LINE_CHARS // len(LONG_TEXT_LINE_PIECE) + 1)
    return big, pieces[:LONG_TEXT_LINE_CHARS]


def vlen_big_rows() -> list[np.ndarray[Any, Any]]:
    """/dtypes/vlen_f8_big: row 1 holds ``arange(2**17) * 0.25``, the other rows are short."""
    big = np.arange(VLEN_BIG_ELEMENTS, dtype="<f8") * 0.25
    short = [np.array(row, dtype="<f8") for row in VLEN_BIG_SHORT]
    return [short[0], big, *short[1:]]


def compound_2d_values() -> np.ndarray[Any, Any]:
    """/shapes/compound_2d: ``a = row * 10 + col``, ``b = row + col * 0.25``,
    ``c = f"r{row}c{col}"``."""
    rows, cols = COMPOUND_2D_SHAPE
    r = np.arange(rows, dtype=np.int64)[:, None]
    c = np.arange(cols, dtype=np.int64)[None, :]
    values = np.zeros(COMPOUND_2D_SHAPE, SHAPE_COMPOUND)
    values["a"] = r * 10 + c
    values["b"] = r + c * 0.25
    values["c"] = [[f"r{i}c{j}".encode("ascii") for j in range(cols)] for i in range(rows)]
    return values


def image_values(name: str, side: int = 0) -> np.ndarray[Any, Any]:
    """Pixels of /images/<name> (``side`` is the edge of the ``large`` image)."""
    if name == "gray":
        y = np.arange(512, dtype=np.int64)[:, None]
        x = np.arange(512, dtype=np.int64)[None, :]
        return ((x ^ y) & 0xFF).astype(np.uint8)
    if name == "rgb":
        y = np.arange(256, dtype=np.int64)[:, None]
        x = np.arange(256, dtype=np.int64)[None, :]
        blue = 255 - (x + y) // 2
        return np.stack(np.broadcast_arrays(x, y, blue), axis=-1).astype(np.uint8)
    if name == "stack":
        k = np.arange(16, dtype=np.int64)[:, None, None]
        y = np.arange(256, dtype=np.int64)[None, :, None]
        x = np.arange(256, dtype=np.int64)[None, None, :]
        return ((k - 8) * 1000 + (x - y) * 3).astype("<i2")
    if name == "large":
        return large_image_rows(side, 0, side)
    raise ValueError(f"unknown image {name!r}")


def large_image_rows(side: int, start: int, stop: int) -> np.ndarray[Any, Any]:
    """Rows ``start:stop`` of /images/large: ``(row + col) * 255 // (2 * side - 2)``.

    Computed in place in int32 (exact while ``side`` < 4 million): one band of 512 rows of a
    full-profile 8192-pixel image needs a single 16 MiB temporary."""
    band = np.add.outer(np.arange(start, stop, dtype=np.int32), np.arange(side, dtype=np.int32))
    band *= 255
    band //= max(1, 2 * side - 2)
    return band.astype(np.uint8)


def vds_values(rows: range) -> np.ndarray[Any, Any]:
    """Rows of /vds/good: ``row * 100 + col``."""
    r = np.arange(rows.start, rows.stop, dtype=np.float64)[:, None]
    return (r * 100 + np.arange(VDS_SHAPE[1], dtype=np.float64)[None, :]).astype("<f4")


def netcdf_temperature() -> np.ndarray[Any, Any]:
    """/netcdf/temperature: ``270 + 0.5 t + 0.25 lat_index - 0.125 lon_index``, with
    ``[0, 0:2, 0:3]`` missing (``_FillValue``)."""
    t = np.arange(NC_TIMES, dtype=np.float64)[:, None, None]
    y = np.arange(NC_LATS, dtype=np.float64)[None, :, None]
    x = np.arange(NC_LONS, dtype=np.float64)[None, None, :]
    values = (270 + 0.5 * t + 0.25 * y - 0.125 * x).astype("<f4")
    values[0, 0:2, 0:3] = NC_FILL
    return values


def _external_raw_bytes() -> bytes:
    values = np.arange(EXTERNAL_SHAPE[0] * EXTERNAL_SHAPE[1], dtype="<i4")
    raw = bytearray(b"\xee" * EXTERNAL_RAW_SIZE)  # bytes outside the segments are never read
    raw[: len(EXTERNAL_RAW_HEADER)] = EXTERNAL_RAW_HEADER
    raw[len(EXTERNAL_RAW_HEADER) : EXTERNAL_SEGMENTS[0][0]] = bytes(
        EXTERNAL_SEGMENTS[0][0] - len(EXTERNAL_RAW_HEADER)
    )
    start = 0
    for offset, size in EXTERNAL_SEGMENTS:
        count = size // 4
        raw[offset : offset + size] = values[start : start + count].tobytes()
        start += count
    return bytes(raw)


# --- building -----------------------------------------------------------------------------------


def _join(parent: Any, name: str) -> str:
    return f"{str(parent.name).rstrip('/')}/{name}"


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


@dataclass
class _Zoo:
    """What is recorded while ``zoo.h5`` is built: the intent the file is verified against and
    the ``info`` the tests read."""

    side: int
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: path -> the values written (verified by reading them back).
    expected: dict[str, Any] = field(default_factory=dict)
    #: path -> memory type for a low-level read ("file": the dataset's own type).
    read_mtype: dict[str, Any] = field(default_factory=dict)
    tolerances: dict[str, float] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)
    formulas: dict[str, str] = field(default_factory=dict)
    attrs: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    attr_values: dict[tuple[str, str], Any] = field(default_factory=dict)
    sections: dict[str, Any] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    def record(
        self,
        path: str,
        kind: str,
        *,
        note: str,
        dtype: str | None = None,
        shape: Sequence[int] | None = None,
        layout: str | None = None,
        filters: Sequence[int] = (),
        **extra: Any,
    ) -> None:
        _check(path not in self.objects, f"{path} recorded twice")
        self.objects[path] = {
            "kind": kind,
            "dtype": dtype,
            "shape": None if shape is None else [int(s) for s in shape],
            "layout": layout,
            "filters": [int(x) for x in filters],
            "note": note,
            **extra,
        }

    def group(self, parent: Any, name: str, *, note: str, track_order: bool = False) -> h5py.Group:
        group = parent.create_group(name, track_order=track_order)
        self.record(_join(parent, name), "group", note=note)
        return group

    def dataset(
        self,
        parent: Any,
        name: str,
        data: Any,
        *,
        note: str,
        dtype: Any = None,
        label: str | None = None,
        layout: str = "contiguous",
        filters: Sequence[int] = (),
        value: bool = False,
        **kwargs: Any,
    ) -> h5py.Dataset:
        """``parent[name]`` from ``data`` without timestamps; records its intent, keeps the
        values for verification and, with ``value``, puts them in ``info["values"]``."""
        path = _join(parent, name)
        array: np.ndarray[Any, Any] | None = None
        if isinstance(data, h5py.Empty):
            dt = np.dtype(data.dtype)
        else:
            array = np.asarray(data) if dtype is None else np.asarray(data, dtype=dtype)
            dt = array.dtype if dtype is None else np.dtype(dtype)
        dset = parent.create_dataset(name, data=data, dtype=dtype, track_times=False, **kwargs)
        self.record(
            path,
            "dataset",
            note=note,
            dtype=label or numpy_label(dt),
            shape=None if array is None else array.shape,
            layout=layout,
            filters=filters,
        )
        if array is not None:
            self.expected[path] = array
            if value:
                self.values[path] = to_json(array)
        return dset

    def low_level(
        self,
        parent: Any,
        name: str,
        tid: Any,
        data: np.ndarray[Any, Any],
        *,
        note: str,
        label: str,
        mtype: Any = None,
        expected: Any = None,
    ) -> h5py.Dataset:
        """A contiguous dataset of HDF5 type ``tid`` written from ``data`` with memory type
        ``mtype`` (default ``tid`` itself: the bytes go to the file unconverted)."""
        path = _join(parent, name)
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_obj_track_times(False)
        space = h5s.create_simple(tuple(int(s) for s in data.shape))
        dsid = h5d.create(parent.id, name.encode("utf-8"), tid, space, dcpl=dcpl)
        dsid.write(h5s.ALL, h5s.ALL, data, mtype=tid if mtype is None else mtype)
        self.record(path, "dataset", note=note, dtype=label, shape=data.shape, layout="contiguous")
        self.expected[path] = data if expected is None else expected
        self.read_mtype[path] = "file" if mtype is None else mtype
        return h5py.Dataset(dsid)

    def link(self, parent: Any, name: str, link: Any, *, note: str, resolves: bool) -> None:
        parent[name] = link
        if isinstance(link, h5py.SoftLink):
            self.record(
                _join(parent, name),
                "soft_link",
                note=note,
                target=str(link.path),
                resolves=resolves,
            )
        else:
            self.record(
                _join(parent, name),
                "external_link",
                note=note,
                target=f"{link.filename}:{link.path}",
                resolves=resolves,
            )

    def set_attrs(
        self,
        obj: Any,
        path: str,
        items: Sequence[tuple[str, Any, Any]],
        targets: Mapping[str, str] | None = None,
    ) -> None:
        """Create attributes ``(name, data, dtype)`` on ``obj`` and record each one;
        ``targets`` names the object each reference attribute points at."""
        recorded = self.attrs.setdefault(path, {})
        for name, data, dtype in items:
            obj.attrs.create(name, data=data, dtype=dtype)
            if isinstance(data, h5py.Empty):
                dt, shape = np.dtype(data.dtype), None
            else:
                dt = np.dtype(dtype) if dtype is not None else np.asarray(data).dtype
                shape = [int(s) for s in np.shape(data)]
            entry: dict[str, Any] = {"dtype": numpy_label(dt), "shape": shape}
            if isinstance(data, h5py.Reference):
                entry["target"] = (targets or {})[name]
            elif shape is not None and int(np.prod(shape)) <= 64:
                entry["value"] = to_json(data if dtype is None else np.asarray(data, dtype=dt))
            recorded[name] = entry
            self.attr_values[(path, name)] = data


def _plain_dataset_note(name: str) -> str:
    return f"{name}: both extremes and small values"


def _build_dtypes(f: h5py.File, zoo: _Zoo, ctx: FixtureContext) -> None:
    g = zoo.group(f, "dtypes", note="one dataset per datatype")
    for name in INT_TYPES:
        data = np.array(int_values(name), dtype=np.dtype(name).newbyteorder("<"))
        zoo.dataset(g, name, data, note=_plain_dataset_note(name), value=True)
    for name in FLOAT_TYPES:
        zoo.dataset(
            g,
            name,
            float_values(name),
            note=f"{name}: ±0, 1.5, -2.25, 1/3, max, smallest subnormal, ±inf, NaN",
            value=True,
        )
    longdouble = np.dtype(np.longdouble)
    if longdouble.itemsize > 8:
        precision = int(h5t.py_create(longdouble).get_precision())
        # np.zeros first: x87 values fill 10 of 16 bytes and the padding must not be garbage.
        data = np.zeros(3, dtype=longdouble)
        data[:] = [np.longdouble(1), np.longdouble(-2.5), np.longdouble(1) / 3]
        zoo.dataset(
            g,
            "longdouble",
            data,
            note=f"np.longdouble of this platform ({precision}-bit precision)",
            label=f"float{precision} ({longdouble.itemsize} bytes)",
        )
        zoo.values["/dtypes/longdouble"] = [float(v).hex() for v in data]
    else:
        zoo.skipped["/dtypes/longdouble"] = (
            f"np.longdouble is {longdouble.itemsize} bytes ({longdouble}) on this platform, "
            "no wider than float64; /dtypes/float80_raw covers 80-bit extended precision"
        )
    raw = np.frombuffer(b"".join(float80_raw()), dtype="V16").copy()
    zoo.low_level(
        g,
        "float80_raw",
        x87_type(),
        raw,
        note="x87 80-bit extended precision in 16 bytes (Linux x86_64 long double), raw bytes; "
        "reads through H5T_NATIVE_DOUBLE; the last value is 1 + 2**-63",
        label="float80 (16 bytes)",
        expected=np.array(FLOAT80_VALUES, dtype=np.float64),
    )
    zoo.read_mtype["/dtypes/float80_raw"] = h5t.NATIVE_DOUBLE
    zoo.values["/dtypes/float80_raw"] = [float(v).hex() for v in FLOAT80_VALUES]
    zoo.sections["float80_raw"] = {"raw_hex": [b.hex() for b in float80_raw()]}
    for name, dt in (("complex64", "<c8"), ("complex128", "<c16")):
        data = np.array(COMPLEX_VALUES, dtype=dt)
        zoo.dataset(g, name, data, note=f"{name}, stored as compound {{r, i}}", value=True)
    zoo.dataset(g, "bool", np.array(BOOL_VALUES), note="numpy bool (an HDF5 enum)", value=True)
    zoo.dataset(g, "be_f8", np.array(BE_F8_VALUES, ">f8"), note="big-endian float64", value=True)
    zoo.dataset(g, "be_i4", np.array(BE_I4_VALUES, ">i4"), note="big-endian int32", value=True)
    zoo.dataset(
        g,
        "fixed_ascii",
        np.array(FIXED_ASCII_VALUES, dtype="S10"),
        note="fixed-length ASCII strings (NULLPAD); one fills all 10 bytes",
        value=True,
    )
    zoo.dataset(
        g,
        "fixed_utf8",
        np.array(FIXED_UTF8_VALUES, dtype=h5py.string_dtype("utf-8", 10)),
        note="fixed-length UTF-8 strings; the last one ends in a cut character",
        value=True,
    )
    zoo.dataset(
        g,
        "vlen_utf8",
        np.array(VLEN_UTF8_VALUES, dtype=h5py.string_dtype("utf-8")),
        note="vlen UTF-8 strings: empty, accents, CJK, emoji, Greek, Arabic, control characters",
        value=True,
    )
    zoo.dataset(
        g,
        "vlen_ascii",
        np.array(VLEN_ASCII_VALUES, dtype=h5py.string_dtype("ascii")),
        note="vlen ASCII strings",
        value=True,
    )
    zoo.dataset(
        g,
        "vlen_bytes_invalid_utf8",
        np.array(INVALID_UTF8_VALUES, dtype=h5py.string_dtype("ascii")),
        note="vlen ASCII-flagged strings holding bytes that are not valid UTF-8",
        value=True,
    )
    vlen = g.create_dataset(
        "vlen_int32",
        shape=(len(VLEN_INT32_VALUES),),
        dtype=h5py.vlen_dtype(np.dtype("<i4")),
        track_times=False,
    )
    ragged = np.empty(len(VLEN_INT32_VALUES), dtype=object)
    for i, row in enumerate(VLEN_INT32_VALUES):
        ragged[i] = np.array(row, dtype="<i4")
        vlen[i] = ragged[i]
    zoo.record(
        "/dtypes/vlen_int32",
        "dataset",
        note="ragged vlen int32 rows, one empty",
        dtype="vlen <i4",
        shape=ragged.shape,
        layout="contiguous",
    )
    zoo.expected["/dtypes/vlen_int32"] = ragged
    zoo.values["/dtypes/vlen_int32"] = [list(row) for row in VLEN_INT32_VALUES]
    opaque = ctx.rng(f"{NAME}.opaque16").integers(0, 256, size=(OPAQUE_ROWS, 16), dtype=np.uint8)
    zoo.dataset(
        g,
        "opaque16",
        opaque.view("V16").reshape(OPAQUE_ROWS),
        note="numpy V16: an untagged opaque type, seeded random bytes",
        value=True,
    )
    tagged = h5t.create(h5t.OPAQUE, 16)
    tagged.set_tag(OPAQUE_TAG.encode("ascii"))
    uuids = b"".join(
        uuid.uuid5(uuid.NAMESPACE_URL, f"https://tinyh5.invalid/zoo/{k}").bytes
        for k in range(OPAQUE_ROWS)
    )
    data = np.frombuffer(uuids, dtype="V16").copy()
    zoo.low_level(
        g,
        "opaque_tagged",
        tagged,
        data,
        note=f"opaque with tag {OPAQUE_TAG!r}: three UUIDs",
        label=f"opaque16 {OPAQUE_TAG!r}",
    )
    zoo.values["/dtypes/opaque_tagged"] = to_json(data)
    stamps = np.array(DATETIME_VALUES, dtype="M8[ns]")
    zoo.dataset(
        g,
        "datetime64_opaque",
        stamps.astype(h5py.opaque_dtype(stamps.dtype)),
        note="numpy datetime64[ns] as h5py opaque (tag NUMPY:<M8[ns]), incl. NaT",
        value=True,
    )
    spans = np.array(
        [
            np.timedelta64("NaT", "s") if s is None else np.timedelta64(s, "s")
            for s in TIMEDELTA_SECONDS
        ],
        dtype="m8[s]",
    )
    zoo.dataset(
        g,
        "timedelta64_opaque",
        spans.astype(h5py.opaque_dtype(spans.dtype)),
        note="numpy timedelta64[s] as h5py opaque (tag NUMPY:<m8[s]), incl. NaT",
        value=True,
    )
    for name, nbytes, values in (
        ("bitfield8", 1, BITFIELD8_VALUES),
        ("bitfield16", 2, BITFIELD16_VALUES),
    ):
        data = np.array(values, dtype=f"<u{nbytes}")
        zoo.low_level(
            g,
            name,
            bitfield_type(nbytes),
            data,
            note=f"H5T_STD_B{8 * nbytes}LE, written and read with the file type as memory type",
            label=f"bitfield{8 * nbytes}",
        )
        zoo.values[f"/dtypes/{name}"] = list(values)
    enum = h5py.enum_dtype(ENUM_LABELS, basetype="i1")
    data = np.array(ENUM_VALUES, dtype=enum)
    zoo.low_level(
        g,
        "enum_i1",
        h5t.py_create(enum, logical=True),
        data,
        note="enum int8 RED/GREEN/BLUE; element 3 holds 7, which has no label",
        label=numpy_label(enum),
    )
    zoo.values["/dtypes/enum_i1"] = list(ENUM_VALUES)
    zoo.sections["enum_labels"] = dict(ENUM_LABELS)
    simple = np.zeros(6, COMPOUND_SIMPLE)
    k = np.arange(6)
    simple["id"] = k
    simple["x"] = k * 0.5
    simple["y"] = -k * 0.25
    simple["ok"] = k % 2 == 0
    simple["label"] = [f"row{i}".encode("ascii") for i in k]
    zoo.dataset(g, "compound_simple", simple, note="int, floats, bool and S8 fields", value=True)
    nested = np.zeros(len(NESTED_NOTES), COMPOUND_NESTED)
    k = np.arange(len(NESTED_NOTES))
    nested["id"] = 100 + k
    nested["pos"]["x"] = k + 0.5
    nested["pos"]["y"] = k - 0.5
    nested["pos"]["err"]["sx"] = k * 0.125
    nested["pos"]["err"]["sy"] = k * 0.25
    nested["vals"] = np.stack([k, k + 0.5, k + 0.25], axis=1)
    for i, note in enumerate(NESTED_NOTES):
        nested["note"][i] = note
    zoo.dataset(
        g,
        "compound_nested",
        nested,
        note="compound in compound in compound, a (3,) float32 member and a vlen string",
        value=True,
    )
    zoo.dataset(
        g,
        "compound_wide",
        wide_values(),
        note=f"{WIDE_FIELDS} <f4 fields (HDF5's limit; 3000 do not fit in a datatype message)",
    )
    zoo.formulas["/dtypes/compound_wide"] = (
        f"field {WIDE_FIELD_FORMAT!r}.format(k) of row r = float32(r * 10000 + k)"
    )
    grid = array_values()
    dset = g.create_dataset("array_3x4", shape=(ARRAY_ROWS,), dtype=ARRAY_DTYPE, track_times=False)
    dset[...] = grid
    zoo.record(
        "/dtypes/array_3x4",
        "dataset",
        note="HDF5 array type: each element a 3x4 float32 matrix",
        dtype=numpy_label(ARRAY_DTYPE),
        shape=(ARRAY_ROWS,),
        layout="contiguous",
    )
    zoo.expected["/dtypes/array_3x4"] = grid
    zoo.formulas["/dtypes/array_3x4"] = "element i, [r, c] = float32(i * 100 + r * 10 + c)"
    for name, axis, dt, units, note in (
        ("time_cf", TIME_CF_VALUES, "<i8", TIME_CF_UNITS, "CF time axis, int64 seconds"),
        (
            "time_cf_ms",
            TIME_CF_MS_VALUES,
            "<f8",
            TIME_CF_MS_UNITS,
            "CF time axis, float64 milliseconds",
        ),
    ):
        dset = zoo.dataset(g, name, np.array(axis, dtype=dt), note=note, value=True)
        zoo.set_attrs(
            dset,
            f"/dtypes/{name}",
            [
                ("units", units, h5py.string_dtype("utf-8")),
                ("calendar", "standard", h5py.string_dtype("utf-8")),
            ],
        )
    zoo.low_level(
        g,
        "time_unix_d64",
        h5t.UNIX_D64LE,
        np.array(TIME_UNIX_VALUES, dtype="<i8"),
        note="HDF5 TIME class (H5T_UNIX_D64LE, seconds), as PyTables writes it",
        label="time64",
    )
    zoo.values["/dtypes/time_unix_d64"] = list(TIME_UNIX_VALUES)
    native = np.array(COMPLEX_VALUES, dtype=np.complex64)
    zoo.low_level(
        g,
        "complex64_native",
        h5t.COMPLEX_IEEE_F32LE,
        native,
        note="HDF5 2.0 native complex class (H5T_COMPLEX), not a compound",
        label="<c8 (H5T_COMPLEX)",
        mtype=h5t.NATIVE_FLOAT_COMPLEX,
    )
    zoo.values["/dtypes/complex64_native"] = to_json(native)
    _build_renderer_cases(g, zoo, ctx)


def _build_renderer_cases(g: h5py.Group, zoo: _Zoo, ctx: FixtureContext) -> None:
    """/dtypes datasets the data grid's renderers need beyond Milestone 2's (contract 8.1.4);
    /dtypes/compound_refs follows in :func:`_build_references` (its targets come later)."""
    zoo.dataset(
        g,
        "be_f2",
        float_values("float16").astype(">f2"),
        note="big-endian float16: ±0, 1.5, -2.25, 1/3, max, smallest subnormal, ±inf, NaN",
        value=True,
    )
    zoo.dataset(
        g,
        "be_c16",
        np.array(BE_COMPLEX_VALUES, dtype=">c16"),
        note="big-endian complex128 (compound {r, i} of >f8), incl. nan+1j and inf-infj",
        value=True,
    )
    data = np.array(BE_BITFIELD16_VALUES, dtype=">u2")
    zoo.low_level(
        g,
        "be_bitfield16",
        bitfield_type(2, big_endian=True),
        data,
        note="H5T_STD_B16BE, written and read with the file type as memory type",
        label="bitfield16 BE",
    )
    zoo.values["/dtypes/be_bitfield16"] = list(BE_BITFIELD16_VALUES)
    be_vlen = g.create_dataset(
        "be_vlen_i4",
        shape=(len(BE_VLEN_I4_VALUES),),
        dtype=h5py.vlen_dtype(np.dtype(">i4")),
        track_times=False,
    )
    for i, row in enumerate(BE_VLEN_I4_VALUES):
        be_vlen[i] = np.array(row, dtype=">i4")
    zoo.record(
        "/dtypes/be_vlen_i4",
        "dataset",
        note="ragged vlen of big-endian int32, one row empty (h5py 3.16 reads its elements "
        "unswapped; see the module notes)",
        dtype="vlen >i4",
        shape=(len(BE_VLEN_I4_VALUES),),
        layout="contiguous",
    )
    zoo.values["/dtypes/be_vlen_i4"] = [list(row) for row in BE_VLEN_I4_VALUES]
    for name, labels, values, base in (
        ("enum_u16", ENUM_U16_LABELS, ENUM_U16_VALUES, "<u2"),
        ("enum_i64", ENUM_I64_LABELS, ENUM_I64_VALUES, "<i8"),
    ):
        enum = h5py.enum_dtype(labels, basetype=base)
        unlabelled = [v for v in values if v not in labels.values()]
        zoo.low_level(
            g,
            name,
            h5t.py_create(enum, logical=True),
            np.array(values, dtype=enum),
            note=f"enum {np.dtype(base)} {'/'.join(labels)}; {unlabelled[0]} has no label",
            label=numpy_label(enum),
        )
        zoo.values[f"/dtypes/{name}"] = list(values)
        zoo.sections[name] = dict(labels)
    big, line = long_text_values()
    zoo.dataset(
        g,
        "long_text",
        np.array([big, line], dtype=h5py.string_dtype("utf-8")),
        note=f"vlen UTF-8: one value of {LONG_TEXT_BYTES:,} bytes and one "
        f"{LONG_TEXT_LINE_CHARS}-character line with tabs and newlines",
    )
    zoo.sections["long_text"] = {
        "chars": [len(big), len(line)],
        "bytes": [len(big.encode("utf-8")), len(line.encode("utf-8"))],
        "head": LONG_TEXT_HEAD,
        "fill": LONG_TEXT_FILL,
        "line_piece": LONG_TEXT_LINE_PIECE,
    }
    zoo.dataset(
        g,
        "fixed_s4096",
        np.array(FIXED_S4096_VALUES, dtype=f"S{FIXED_S4096_SIZE}"),
        note="fixed-length 4096-byte ASCII strings: one fills every byte, one is short, one empty",
    )
    zoo.formulas["/dtypes/fixed_s4096"] = (
        f"[{FIXED_S4096_FILL!r} * 256, b'short value', b''] as S{FIXED_S4096_SIZE}"
    )
    raw = ctx.rng(f"{NAME}.opaque_1k").integers(
        0, 256, size=(OPAQUE_1K_ROWS, OPAQUE_1K_SIZE), dtype=np.uint8
    )
    zoo.dataset(
        g,
        "opaque_1k",
        raw.view(f"V{OPAQUE_1K_SIZE}").reshape(OPAQUE_1K_ROWS),
        note=f"numpy V{OPAQUE_1K_SIZE}: an untagged {OPAQUE_1K_SIZE}-byte opaque type, seeded "
        "random bytes",
    )
    zoo.formulas["/dtypes/opaque_1k"] = (
        f"FixtureContext.rng('{NAME}.opaque_1k').integers(0, 256, size=({OPAQUE_1K_ROWS}, "
        f"{OPAQUE_1K_SIZE}), dtype=uint8), one row per element"
    )
    rows = vlen_big_rows()
    vlen_big = g.create_dataset(
        "vlen_f8_big",
        shape=(len(rows),),
        dtype=h5py.vlen_dtype(np.dtype("<f8")),
        track_times=False,
    )
    ragged = np.empty(len(rows), dtype=object)
    for i, element in enumerate(rows):
        ragged[i] = element
        vlen_big[i] = element
    zoo.record(
        "/dtypes/vlen_f8_big",
        "dataset",
        note=f"vlen float64: row 1 holds {VLEN_BIG_ELEMENTS:,} values, the others 0-3",
        dtype="vlen <f8",
        shape=ragged.shape,
        layout="contiguous",
    )
    zoo.expected["/dtypes/vlen_f8_big"] = ragged
    zoo.formulas["/dtypes/vlen_f8_big"] = (
        f"[[0.5], arange({VLEN_BIG_ELEMENTS}) * 0.25, [], [1.5, -2.25, nan]] as vlen float64"
    )
    for name, axis, dt, units, calendar, note in (
        (
            "time_cf_days_noleap",
            TIME_NOLEAP_VALUES,
            "<i4",
            TIME_NOLEAP_UNITS,
            "noleap",
            "CF time axis in the noleap calendar (not converted: stays numeric)",
        ),
        (
            "time_cf_bad_units",
            TIME_BAD_VALUES,
            "<f8",
            TIME_BAD_UNITS,
            "standard",
            "CF-style units whose reference date does not exist (month 13, day 45)",
        ),
    ):
        dset = zoo.dataset(g, name, np.array(axis, dtype=dt), note=note, value=True)
        zoo.set_attrs(
            dset,
            f"/dtypes/{name}",
            [
                ("units", units, h5py.string_dtype("utf-8")),
                ("calendar", calendar, h5py.string_dtype("utf-8")),
            ],
        )


def _build_references(f: h5py.File, zoo: _Zoo) -> None:
    """/dtypes/obj_refs and /dtypes/region_refs (their targets must exist first)."""
    g = f["dtypes"]
    targets = ("/dtypes/int32", "/groups/empty", "/types/compound_t")
    refs = g.create_dataset(
        "obj_refs", shape=(len(targets) + 1,), dtype=h5py.ref_dtype, track_times=False
    )
    for i, target in enumerate(targets):
        refs[i] = f[target].ref
    zoo.record(
        "/dtypes/obj_refs",
        "dataset",
        note="object references to a dataset, a group and a committed datatype, then a null",
        dtype="object reference",
        shape=(len(targets) + 1,),
        layout="contiguous",
    )
    zoo.sections["obj_refs"] = [*targets, None]
    contiguous = f["layouts/contiguous"]
    five = f["shapes/five_d"]
    space = contiguous.id.get_space()
    space.select_elements(np.array(POINTS, dtype=np.uint64))
    regions: list[tuple[Any, str, str, str]] = [
        (contiguous.regionref[2:5, 3], "/layouts/contiguous", "hyperslab", "[2:5, 3]"),
        (contiguous.regionref[10:12, 20:23], "/layouts/contiguous", "hyperslab", "[10:12, 20:23]"),
        (
            h5r.create(f.id, b"/layouts/contiguous", h5r.DATASET_REGION, space),
            "/layouts/contiguous",
            "points",
            str([list(p) for p in POINTS]),
        ),
        (five.regionref[1, 2:4, 0, 1:3, 5], "/shapes/five_d", "hyperslab", "[1, 2:4, 0, 1:3, 5]"),
    ]
    rr = g.create_dataset(
        "region_refs", shape=(len(regions) + 1,), dtype=h5py.regionref_dtype, track_times=False
    )
    for i, (ref, *_rest) in enumerate(regions):
        rr[i] = ref
    zoo.record(
        "/dtypes/region_refs",
        "dataset",
        note="region references: two hyperslabs, a point selection, a 5-D hyperslab, a null",
        dtype="region reference",
        shape=(len(regions) + 1,),
        layout="contiguous",
    )
    full = {"/layouts/contiguous": contiguous_values(), "/shapes/five_d": _five_d()}
    selections = (
        full["/layouts/contiguous"][2:5, 3],
        full["/layouts/contiguous"][10:12, 20:23],
        full["/layouts/contiguous"][tuple(np.array(POINTS).T)],
        full["/shapes/five_d"][1, 2:4, 0, 1:3, 5],
    )
    zoo.sections["region_refs"] = [
        {"target": target, "selection": kind, "index": index, "values": to_json(values.ravel())}
        for (_, target, kind, index), values in zip(regions, selections, strict=True)
    ] + [None]
    _build_compound_refs(f, zoo)


def _build_compound_refs(f: h5py.File, zoo: _Zoo) -> None:
    """/dtypes/compound_refs: object reference, region reference, enum and vlen string
    members; every reference field is set (null ones explicitly: ``np.zeros`` would leave the
    integer 0 there, which h5py cannot write)."""
    contiguous = f["layouts/contiguous"]
    five = f["shapes/five_d"]
    points = contiguous.id.get_space()
    points.select_elements(np.array(POINTS, dtype=np.uint64))
    objects = ("/dtypes/int32", "/groups/empty", "/types/compound_t", None)
    regions: list[tuple[Any, str, str, str] | None] = [
        (contiguous.regionref[2:5, 3:4], "/layouts/contiguous", "hyperslab", "[2:5, 3:4]"),
        (
            h5r.create(f.id, b"/layouts/contiguous", h5r.DATASET_REGION, points),
            "/layouts/contiguous",
            "points",
            str([list(p) for p in POINTS]),
        ),
        (five.regionref[1, 2:4, 0, 1:3, 5], "/shapes/five_d", "hyperslab", "[1, 2:4, 0, 1:3, 5]"),
        None,
    ]
    kind = h5py.enum_dtype(ENUM_LABELS, basetype="i1")
    dt = np.dtype(
        [
            ("obj", h5py.ref_dtype),
            ("reg", h5py.regionref_dtype),
            ("kind", kind),
            ("note", h5py.string_dtype("utf-8")),
        ]
    )
    rows = np.empty(len(objects), dt)
    for i, (target, region, label, note) in enumerate(
        zip(objects, regions, COMPOUND_REFS_KINDS, COMPOUND_REFS_NOTES, strict=True)
    ):
        rows[i] = (
            h5py.Reference() if target is None else f[target].ref,
            h5py.RegionReference() if region is None else region[0],
            ENUM_LABELS[label],
            note,
        )
    f["dtypes"].create_dataset("compound_refs", data=rows, track_times=False)
    zoo.record(
        "/dtypes/compound_refs",
        "dataset",
        note="compound of an object reference, a region reference, an enum and a vlen UTF-8 "
        "string; the last row holds null references",
        dtype=numpy_label(dt),
        shape=rows.shape,
        layout="contiguous",
    )
    full = {"/layouts/contiguous": contiguous_values(), "/shapes/five_d": _five_d()}
    zoo.sections["compound_refs"] = [
        {
            "obj": target,
            "reg": None
            if region is None
            else {
                "target": region[1],
                "selection": region[2],
                "index": region[3],
                "values": to_json(_region_values(full[region[1]], region[3])),
            },
            "kind": label,
            "note": note,
        }
        for target, region, label, note in zip(
            objects, regions, COMPOUND_REFS_KINDS, COMPOUND_REFS_NOTES, strict=True
        )
    ]


def _five_d() -> np.ndarray[Any, Any]:
    return np.arange(math.prod(FIVE_D_SHAPE), dtype="<i2").reshape(FIVE_D_SHAPE)


def _build_shapes(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "shapes", note="dataspace shapes")
    zoo.dataset(g, "scalar_f8", np.array(math.e, "<f8"), note="scalar float64 (e)", value=True)
    zoo.dataset(
        g,
        "scalar_str",
        np.array(SCALAR_STR, dtype=h5py.string_dtype("utf-8")),
        note="scalar vlen UTF-8 string",
        value=True,
    )
    zoo.dataset(
        g,
        "scalar_compound",
        np.array(SCALAR_COMPOUND_VALUE, dtype=SCALAR_COMPOUND),
        note="scalar compound",
        value=True,
    )
    zoo.dataset(g, "null_f4", h5py.Empty("<f4"), note="null dataspace (h5py.Empty): no values")
    zoo.dataset(g, "zero_1d", np.zeros(0, "<f8"), note="shape (0,)")
    zoo.dataset(
        g,
        "zero_2d",
        np.zeros((0, 5), "<i4"),
        note="shape (0, 5), maxshape (None, 5)",
        layout="chunked",
        maxshape=(None, 5),
        chunks=(16, 5),
    )
    zoo.dataset(g, "five_d", _five_d(), note="5-D int16 arange")
    zoo.formulas["/shapes/five_d"] = f"np.arange(2520, dtype='<i2').reshape{FIVE_D_SHAPE}"
    six = (np.arange(math.prod(SIX_D_SHAPE), dtype="<f4") * 0.5).reshape(SIX_D_SHAPE)
    zoo.dataset(
        g,
        "six_d",
        six,
        note=f"6-D float32 arange * 0.5, chunks {SIX_D_CHUNKS} (partial edge chunks)",
        layout="chunked",
        chunks=SIX_D_CHUNKS,
    )
    zoo.formulas["/shapes/six_d"] = (
        f"np.arange({math.prod(SIX_D_SHAPE)}, dtype='<f4') * 0.5, reshaped to {SIX_D_SHAPE}"
    )
    zoo.dataset(g, "zero_cols", np.zeros((5, 0), "<i4"), note="shape (5, 0): rows, no columns")
    zoo.dataset(g, "zero_3d", np.zeros((2, 0, 3), "<f4"), note="shape (2, 0, 3)")
    zoo.dataset(
        g,
        "zero_compound",
        np.zeros(0, SHAPE_COMPOUND),
        note="shape (0,) of a 3-field compound (a int32, b float64, c S8)",
    )
    zoo.dataset(
        g,
        "compound_2d",
        compound_2d_values(),
        note=f"2-D compound {COMPOUND_2D_SHAPE} of a int32, b float64, c S8",
    )
    zoo.formulas["/shapes/compound_2d"] = (
        "a = int32(row * 10 + col), b = float64(row + col * 0.25), c = f'r{row}c{col}' (S8)"
    )


def _build_layouts(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "layouts", note="storage layouts")
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_layout(h5d.COMPACT)
    dcpl.set_obj_track_times(False)
    compact = np.arange(20, dtype="<i4").reshape(4, 5)
    dset = create_with_dcpl(g, "compact", compact.dtype, compact.shape, dcpl)
    dset[...] = compact
    zoo.record(
        "/layouts/compact",
        "dataset",
        note="compact layout: the values live in the object header",
        dtype="<i4",
        shape=compact.shape,
        layout="compact",
    )
    zoo.expected["/layouts/compact"] = compact
    zoo.values["/layouts/compact"] = to_json(compact)
    zoo.dataset(g, "contiguous", contiguous_values(), note="contiguous float64 row * 1000 + col")
    zoo.formulas["/layouts/contiguous"] = "float64(row * 1000 + col), shape (100, 100)"
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk(ALL_BUILTIN_CHUNKS)
    dcpl.set_scaleoffset(h5z.SO_INT, h5z.SO_INT_MINBITS_DEFAULT)
    dcpl.set_shuffle()
    dcpl.set_deflate(6)
    dcpl.set_fletcher32()
    dcpl.set_obj_track_times(False)
    values = all_builtin_values()
    dset = create_with_dcpl(g, "chunked_all_builtin", values.dtype, values.shape, dcpl)
    dset[...] = values
    zoo.record(
        "/layouts/chunked_all_builtin",
        "dataset",
        note="scale-offset (int, auto min-bits), shuffle, gzip 6, fletcher32; partial edge chunks",
        dtype="<i4",
        shape=values.shape,
        layout="chunked",
        filters=ALL_BUILTIN_FILTERS,
    )
    zoo.expected["/layouts/chunked_all_builtin"] = values
    zoo.formulas["/layouts/chunked_all_builtin"] = "int32(row * 300 + col - 30000), (200, 300)"
    _build_nbit(g, zoo)
    dset = g.create_dataset(
        "resizable",
        shape=(RESIZE_FROM,),
        maxshape=(None,),
        chunks=(8,),
        dtype="<f8",
        track_times=False,
    )
    dset[...] = np.arange(RESIZE_FROM) * 1.5
    dset.resize((RESIZE_TO,))
    dset[RESIZE_FROM:] = np.arange(RESIZE_FROM, RESIZE_TO) * 1.5
    zoo.record(
        "/layouts/resizable",
        "dataset",
        note=f"maxshape (None,), created with {RESIZE_FROM} rows and resized to {RESIZE_TO}",
        dtype="<f8",
        shape=(RESIZE_TO,),
        layout="chunked",
    )
    zoo.expected["/layouts/resizable"] = np.arange(RESIZE_TO) * 1.5
    zoo.formulas["/layouts/resizable"] = f"float64(arange({RESIZE_TO}) * 1.5)"
    # Never written through HDF5: it would write the raw file relative to the working directory.
    g.create_dataset(
        "external_raw",
        shape=EXTERNAL_SHAPE,
        dtype="<i4",
        external=[(EXTERNAL_RAW, offset, size) for offset, size in EXTERNAL_SEGMENTS],
        fill_time="never",
        track_times=False,
    )
    zoo.record(
        "/layouts/external_raw",
        "dataset",
        note=f"external raw storage: two segments of {EXTERNAL_RAW} (relative name); reads "
        "relative to the file only with the ${ORIGIN} efile prefix",
        dtype="<i4",
        shape=EXTERNAL_SHAPE,
        layout="contiguous",
    )
    zoo.formulas["/layouts/external_raw"] = "int32(arange(120)).reshape(12, 10)"
    zoo.sections["external_raw"] = {
        "file": EXTERNAL_RAW,
        "segments": [[offset, size] for offset, size in EXTERNAL_SEGMENTS],
        "file_size": EXTERNAL_RAW_SIZE,
    }


def _build_nbit(g: h5py.Group, zoo: _Zoo) -> None:
    path = "/layouts/chunked_nbit"
    try:
        tid = h5t.STD_U16LE.copy()
        tid.set_precision(NBIT_PRECISION)
        dcpl = make_dcpl(NBIT_CHUNKS, filters=[(h5z.FILTER_NBIT, ())])
        dcpl.set_obj_track_times(False)
        space = h5s.create_simple(NBIT_SHAPE)
        dsid = h5d.create(g.id, b"chunked_nbit", tid, space, dcpl=dcpl)
        dsid.write(h5s.ALL, h5s.ALL, nbit_values(), mtype=h5t.STD_U16LE)
    except Exception as exc:  # optional item: record why, never fail the zoo
        if "chunked_nbit" in g:
            del g["chunked_nbit"]
        zoo.skipped[path] = f"nbit filter: {type(exc).__name__}: {exc}"
        return
    zoo.record(
        path,
        "dataset",
        note=f"uint16 with {NBIT_PRECISION}-bit precision, nbit filter",
        dtype="<u2",
        shape=NBIT_SHAPE,
        layout="chunked",
        filters=(h5z.FILTER_NBIT,),
    )
    zoo.expected[path] = nbit_values()
    zoo.formulas[path] = "uint16((row * 37 + col * 11) % 4096), 12-bit precision, (100, 100)"


def _build_filters(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "filters", note="one dataset per compression filter")
    sections: dict[str, Any] = {}
    for spec in FILTER_SPECS:
        path = f"/filters/{spec.name}"
        data = filter_data(spec.data)
        try:
            g.create_dataset(
                spec.name, data=data, chunks=FILTER_CHUNKS, track_times=False, **spec.options()
            )
        except Exception as exc:  # optional item: record why, never fail the zoo
            if spec.name in g:
                del g[spec.name]
            zoo.skipped[path] = f"filter {spec.filter_id}: {type(exc).__name__}: {exc}"
            continue
        zoo.record(
            path,
            "dataset",
            note=f"filter {spec.filter_id} ({spec.params})",
            dtype=numpy_label(data.dtype),
            shape=data.shape,
            layout="chunked",
            filters=(spec.filter_id,),
        )
        zoo.expected[path] = data
        if spec.tolerance is not None:
            zoo.tolerances[path] = spec.tolerance
        sections[path] = {
            "filter_ids": [spec.filter_id],
            "params": spec.params,
            "data": spec.data,
            "lossy": spec.tolerance is not None,
            "tolerance": spec.tolerance,
        }
    zstd = hdf5plugin.Zstd(clevel=3)
    dcpl = make_dcpl(
        FILTER_CHUNKS,
        shuffle=True,
        filters=[(int(zstd.filter_id), tuple(int(v) for v in zstd.filter_options))],
        deflate=4,
    )
    dcpl.set_obj_track_times(False)
    data = filter_data("float32")
    dset = create_with_dcpl(g, "stacked_shuffle_zstd_gzip", data.dtype, data.shape, dcpl)
    dset[...] = data
    path = "/filters/stacked_shuffle_zstd_gzip"
    zoo.record(
        path,
        "dataset",
        note="shuffle, then Zstandard 3, then gzip 4 (all mandatory)",
        dtype="<f4",
        shape=data.shape,
        layout="chunked",
        filters=STACKED_FILTERS,
    )
    zoo.expected[path] = data
    sections[path] = {
        "filter_ids": list(STACKED_FILTERS),
        "params": "shuffle; zstd clevel 3; gzip 4",
        "data": "float32",
        "lossy": False,
        "tolerance": None,
    }
    for path, section in sections.items():
        zoo.formulas[path] = FILTER_FORMULAS[section["data"]]
    zoo.sections["filters"] = sections


def _build_types(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "types", note="committed (named) datatypes")
    g["compound_t"] = COMMITTED_COMPOUND
    zoo.record(
        "/types/compound_t",
        "datatype",
        note="committed compound type",
        dtype=numpy_label(COMMITTED_COMPOUND),
    )
    enum = h5py.enum_dtype(COMMITTED_ENUM_LABELS, basetype="u1")
    g["enum_t"] = enum
    zoo.record("/types/enum_t", "datatype", note="committed enum type", dtype=numpy_label(enum))
    rows = np.zeros(4, COMMITTED_COMPOUND)
    rows["id"] = np.arange(4)
    rows["x"] = np.arange(4) * 2.0
    rows["y"] = np.arange(4) * -1.0
    rows["name"] = [f"point {i}".encode("ascii") for i in range(4)]
    dset = g.create_dataset("uses_compound_t", data=rows, dtype=g["compound_t"], track_times=False)
    zoo.record(
        "/types/uses_compound_t",
        "dataset",
        note="dataset whose type is /types/compound_t; attribute 'state' uses /types/enum_t",
        dtype=numpy_label(COMMITTED_COMPOUND),
        shape=rows.shape,
        layout="contiguous",
    )
    zoo.expected["/types/uses_compound_t"] = rows
    zoo.values["/types/uses_compound_t"] = to_json(rows)
    dset.attrs.create("state", data=np.uint8(1), dtype=g["enum_t"])
    zoo.sections["types"] = {
        "compound_t": [
            [str(n), str(COMMITTED_COMPOUND[n].str)] for n in COMMITTED_COMPOUND.names or ()
        ],
        "enum_t": dict(COMMITTED_ENUM_LABELS),
        "uses_compound_t": {
            "type": "/types/compound_t",
            "attr_state": 1,
            "attr_type": "/types/enum_t",
        },
    }


def _build_groups(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "groups", note="group storage kinds and names")
    zoo.group(g, "empty", note="no children")
    compact = zoo.group(g, "compact_3", note="3 links in compact (header) storage")
    zoo.group(compact, "alpha", note="empty group")
    zoo.dataset(compact, "beta", np.array(2, "<i4"), note="scalar int32", value=True)
    zoo.link(
        compact,
        "gamma",
        h5py.SoftLink("/groups/compact_3/alpha"),
        note="soft link to its sibling alpha",
        resolves=True,
    )
    dense = zoo.group(
        g,
        "dense_5000",
        note=f"{DENSE_CHILDREN} empty groups, dense storage, creation order tracked and indexed",
        track_order=True,
    )
    gcpl = h5p.create(h5p.GROUP_CREATE)
    gcpl.set_obj_track_times(False)
    for i in range(DENSE_CHILDREN):
        h5py.h5g.create(dense.id, dense_child_name(i).encode("ascii"), gcpl=gcpl)
    unicode = zoo.group(g, "unicode", note="children with non-ASCII and awkward names")
    for k, name in enumerate(UNICODE_NAMES):
        zoo.dataset(unicode, name, np.array(k, "<i4"), note=f"scalar int32 {k}", value=True)
    zoo.sections["groups"] = {
        "dense_5000": {
            "children": DENSE_CHILDREN,
            "creation_order": f"item_{{(i * {DENSE_STEP}) % {DENSE_CHILDREN}:04d}}",
            "first_created": [dense_child_name(i) for i in range(5)],
            "storage": "dense",
        },
        "compact_3": {"children": ["alpha", "beta", "gamma"], "storage": "compact"},
        "unicode": list(UNICODE_NAMES),
    }


def _build_links(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "links", note="every link kind")
    soft = h5py.SoftLink
    zoo.link(g, "soft", soft("/dtypes/int32"), note="→ /dtypes/int32", resolves=True)
    zoo.link(
        g, "soft_broken", soft("/nonexistent"), note="→ a path that does not exist", resolves=False
    )
    zoo.link(
        g, "soft_to_soft", soft("/links/soft"), note="→ /links/soft → /dtypes/int32", resolves=True
    )
    zoo.link(g, "soft_relative", soft("hard"), note="relative: → /links/hard", resolves=True)
    zoo.link(g, "soft_to_group", soft("/groups/compact_3"), note="→ a group", resolves=True)
    zoo.link(
        g, "soft_loop_a", soft("/links/soft_loop_b"), note="→ soft_loop_b → itself", resolves=False
    )
    zoo.link(
        g, "soft_loop_b", soft("/links/soft_loop_a"), note="→ soft_loop_a → itself", resolves=False
    )
    zoo.link(
        g,
        "external",
        h5py.ExternalLink(EXTERNAL_FILE, "/data"),
        note=f"→ {EXTERNAL_FILE}:/data, relative to this file's directory",
        resolves=True,
    )
    zoo.link(
        g,
        "external_missing",
        h5py.ExternalLink("missing_file.h5", "/x"),
        note="→ a file that does not exist",
        resolves=False,
    )
    zoo.link(
        g,
        "external_self",
        h5py.ExternalLink(FILENAME, "/links"),
        note="→ this file's /links (an external-link cycle)",
        resolves=True,
    )
    g["hard"] = f["dtypes/int32"]
    zoo.record(
        "/links/hard",
        "dataset",
        note="second hard link to /dtypes/int32",
        dtype=zoo.objects["/dtypes/int32"]["dtype"],
        shape=zoo.objects["/dtypes/int32"]["shape"],
        layout="contiguous",
    )
    cycle = zoo.group(f, "cycle", note="hard-link cycles")
    cycle["self"] = cycle
    zoo.record("/cycle/self", "group", note="hard link to /cycle: /cycle/self/self/... never ends")
    cycle["root"] = f["/"]
    zoo.record("/cycle/root", "group", note="hard link to /")


def _attribute_items(f: h5py.File) -> list[tuple[str, Any, Any]]:
    """Every attribute type, as ``(name, data, dtype)``."""
    contiguous = f["layouts/contiguous"]
    ragged = np.empty(2, dtype=object)
    ragged[0] = np.array([1, 2, 3], dtype="<i4")
    ragged[1] = np.array([], dtype="<i4")
    return [
        ("int8", np.int8(-5), None),
        ("int32", np.int32(123_456), None),
        ("int64", np.int64(-(2**62)), None),
        ("uint64", np.uint64(2**64 - 1), None),
        ("float16", np.float16(1.5), None),
        ("float32", np.float32(3.25), None),
        ("float64", np.float64(-0.1), None),
        ("bool", np.bool_(True), None),
        ("complex64", np.complex64(1 + 2j), None),
        ("complex128", np.complex128(-1.5 + 0.5j), None),
        ("fixed_ascii", np.bytes_(b"ascii text"), np.dtype("S10")),
        ("fixed_utf8", "ünï".encode(), h5py.string_dtype("utf-8", 10)),
        ("vlen_utf8", "héllo wörld 🚀", h5py.string_dtype("utf-8")),
        ("vlen_ascii", b"plain bytes", h5py.string_dtype("ascii")),
        ("str_array", ["first", "sécond", ""], h5py.string_dtype("utf-8")),
        ("array_1d", np.arange(5, dtype="<i4"), None),
        ("array_2d", np.arange(6, dtype="<f8").reshape(2, 3) * 0.5, None),
        ("empty", h5py.Empty("<f4"), None),
        ("compound", np.array((7, 2.5, b"tag"), dtype=ATTR_COMPOUND), None),
        ("enum", np.int8(2), h5py.enum_dtype(ENUM_LABELS, basetype="i1")),
        ("object_ref", f["dtypes/int32"].ref, h5py.ref_dtype),
        ("region_ref", contiguous.regionref[10:12, 20:23], h5py.regionref_dtype),
        ("vlen_int", ragged, h5py.vlen_dtype(np.dtype("<i4"))),
        ("zero_length", np.zeros(0, "<i4"), None),
        (UNICODE_ATTR_NAME, np.int32(42), None),
        (LONG_ATTR_NAME, np.int32(400), None),
        ("big_f8", np.arange(BIG_ATTR_ELEMENTS, dtype="<f8"), None),
    ]


def _build_attrs(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "attrs", note="attribute kinds")
    on_group = zoo.group(g, "on_group", note="a group carrying every attribute type")
    zoo.set_attrs(on_group, "/attrs/on_group", _attribute_items(f), ATTR_REF_TARGETS)
    on_dataset = zoo.dataset(
        g,
        "on_dataset",
        np.array([1.0, 2.0, 3.0], "<f8"),
        note="a dataset carrying every attribute type",
        value=True,
    )
    zoo.set_attrs(on_dataset, "/attrs/on_dataset", _attribute_items(f), ATTR_REF_TARGETS)
    many = zoo.group(g, "many_300", note=f"{MANY_ATTRS} attributes (dense attribute storage)")
    zoo.set_attrs(
        many,
        "/attrs/many_300",
        [(f"attr_{k:03d}", np.int32(k), None) for k in range(MANY_ATTRS)],
    )
    ordered = zoo.group(
        g,
        "ordered",
        note="attribute creation order tracked; created out of name order",
        track_order=True,
    )
    zoo.set_attrs(
        ordered,
        "/attrs/ordered",
        [(name, np.int32(k), None) for k, name in enumerate(ORDERED_ATTR_NAMES)],
    )
    zoo.sections["attributes"] = {
        "big_f8": f"np.arange({BIG_ATTR_ELEMENTS}, dtype='<f8')",
        "big_f8_bytes": BIG_ATTR_ELEMENTS * 8,
        "region_ref": "/layouts/contiguous[10:12, 20:23]",
        "ordered": list(ORDERED_ATTR_NAMES),
        "unicode_name": UNICODE_ATTR_NAME,
        "long_name": LONG_ATTR_NAME,
    }


_IMAGE_ATTRS: Final = {
    "gray": (
        ("CLASS", "IMAGE"),
        ("IMAGE_SUBCLASS", "IMAGE_GRAYSCALE"),
        ("IMAGE_VERSION", IMAGE_VERSION),
    ),
    "rgb": (
        ("CLASS", "IMAGE"),
        ("IMAGE_SUBCLASS", "IMAGE_TRUECOLOR"),
        ("IMAGE_VERSION", IMAGE_VERSION),
        ("INTERLACE_MODE", "INTERLACE_PIXEL"),
    ),
    "large": (
        ("CLASS", "IMAGE"),
        ("IMAGE_SUBCLASS", "IMAGE_GRAYSCALE"),
        ("IMAGE_VERSION", IMAGE_VERSION),
    ),
}


def _build_images(f: h5py.File, zoo: _Zoo, side: int) -> None:
    g = zoo.group(f, "images", note="images (HDF5 Image and Palette specification)")
    zoo.dataset(g, "gray", image_values("gray"), note="512x512 uint8 XOR pattern, IMAGE_GRAYSCALE")
    zoo.dataset(
        g, "rgb", image_values("rgb"), note="256x256x3 uint8, IMAGE_TRUECOLOR, pixel interlace"
    )
    zoo.dataset(g, "stack", image_values("stack"), note="16x256x256 int16 stack without CLASS")
    chunk = min(IMAGE_TILE, side)
    large = g.create_dataset(
        "large",
        shape=(side, side),
        dtype=np.uint8,
        chunks=(chunk, chunk),
        compression="gzip",
        compression_opts=1,
        track_times=False,
    )
    for start in range(0, side, chunk):
        stop = min(start + chunk, side)
        large[start:stop] = large_image_rows(side, start, stop)
    zoo.record(
        "/images/large",
        "dataset",
        note=f"{side}x{side} uint8 gradient (profile.image_side), chunks {chunk}x{chunk}, gzip 1",
        dtype="|u1",
        shape=(side, side),
        layout="chunked",
        filters=(1,),
    )
    for name, attrs in _IMAGE_ATTRS.items():
        for key, value in attrs:
            set_ascii_attr(g[name], key, value)
    g["gray"].attrs["IMAGE_MINMAXRANGE"] = np.array([0, 255], dtype=np.uint8)
    zoo.formulas.update(
        {
            "/images/gray": "uint8((x ^ y) & 0xFF), shape (512, 512)",
            "/images/rgb": "[..., 0] = x, [..., 1] = y, [..., 2] = 255 - (x + y) // 2",
            "/images/stack": "int16((k - 8) * 1000 + (x - y) * 3), shape (16, 256, 256)",
            "/images/large": "uint8((row + col) * 255 // (2 * side - 2))",
        }
    )
    zoo.sections["images"] = {
        "attrs": {name: dict(attrs) for name, attrs in _IMAGE_ATTRS.items()},
        "side": side,
        "no_class": ["stack"],
    }


def _make_vds(group: h5py.Group, name: str, sources: Sequence[str]) -> None:
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(VDS_FILL, dtype="<f4"))
    dcpl.set_obj_track_times(False)
    block = (VDS_ROWS_PER_SOURCE, VDS_SHAPE[1])
    for k, filename in enumerate(sources):
        vspace = h5s.create_simple(VDS_SHAPE)
        vspace.select_hyperslab((k * VDS_ROWS_PER_SOURCE, 0), block)
        dcpl.set_virtual(vspace, filename.encode("utf-8"), b"/data", h5s.create_simple(block))
    tid = h5t.py_create(np.dtype("<f4"))
    h5d.create(group.id, name.encode("utf-8"), tid, h5s.create_simple(VDS_SHAPE), dcpl=dcpl)


def _build_vds(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "vds", note="virtual datasets")
    _make_vds(g, "good", VDS_SOURCES)
    zoo.record(
        "/vds/good",
        "dataset",
        note=f"400x50 float32 from {len(VDS_SOURCES)} relative-named sources, fill {VDS_FILL}",
        dtype="<f4",
        shape=VDS_SHAPE,
        layout="virtual",
    )
    missing_sources = (*VDS_SOURCES[:3], VDS_MISSING_SOURCE)
    _make_vds(g, "missing", missing_sources)
    zoo.record(
        "/vds/missing",
        "dataset",
        note=f"same layout; rows 300-399 come from {VDS_MISSING_SOURCE}, deleted after "
        f"creation, so they read the fill value {VDS_FILL}",
        dtype="<f4",
        shape=VDS_SHAPE,
        layout="virtual",
    )
    zoo.formulas["/vds/good"] = VDS_FORMULA
    zoo.formulas["/vds/missing"] = f"{VDS_FORMULA} for rows < 300, {VDS_FILL} from row 300"
    zoo.sections["vds"] = {
        "good": {"sources": list(VDS_SOURCES), "rows_per_source": VDS_ROWS_PER_SOURCE},
        "missing": {
            "sources": list(missing_sources),
            "missing_sources": [VDS_MISSING_SOURCE],
            "fill_rows": [3 * VDS_ROWS_PER_SOURCE, VDS_SHAPE[0]],
        },
        "source_dataset": "/data",
        "fillvalue": VDS_FILL,
    }


def _build_netcdf(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(f, "netcdf", note="CF / netCDF-4 conventions with dimension scales")
    utf8 = h5py.string_dtype("utf-8")

    def text_attrs(obj: Any, path: str, **attrs: str) -> None:
        zoo.set_attrs(obj, path, [(key, value, utf8) for key, value in attrs.items()])

    time_axis = zoo.dataset(
        g,
        "time",
        np.arange(NC_TIMES, dtype="<f8"),
        note="time coordinate (dimension scale)",
        value=True,
    )
    text_attrs(
        time_axis,
        "/netcdf/time",
        units="hours since 2000-01-01 00:00:00",
        calendar="standard",
        standard_name="time",
        axis="T",
        bounds="time_bnds",
    )
    lat = zoo.dataset(
        g,
        "lat",
        (-45.0 + 10.0 * np.arange(NC_LATS)).astype("<f4"),
        note="latitude coordinate (dimension scale)",
        value=True,
    )
    text_attrs(lat, "/netcdf/lat", units="degrees_north", standard_name="latitude", axis="Y")
    lon = zoo.dataset(
        g,
        "lon",
        (-180.0 + 18.0 * np.arange(NC_LONS)).astype("<f4"),
        note="longitude coordinate (dimension scale)",
        value=True,
    )
    text_attrs(lon, "/netcdf/lon", units="degrees_east", standard_name="longitude", axis="X")
    nv = g.create_dataset("nv", shape=(2,), dtype="<f4", track_times=False)
    zoo.record(
        "/netcdf/nv",
        "dataset",
        note="netCDF-4 dimension without a coordinate variable: a scale named "
        "'This is a netCDF dimension but not a netCDF variable.         2', never written",
        dtype="<f4",
        shape=(2,),
        layout="contiguous",
    )
    height = zoo.dataset(
        g, "height", np.array(2.0, "<f8"), note="scalar auxiliary coordinate", value=True
    )
    text_attrs(height, "/netcdf/height", units="m", standard_name="height", positive="up")
    temperature = zoo.dataset(
        g,
        "temperature",
        netcdf_temperature(),
        note="(time, lat, lon) float32 with _FillValue, chunked, shuffle + gzip 4",
        layout="chunked",
        filters=(2, 1),
        chunks=(6, NC_LATS, NC_LONS),
        shuffle=True,
        compression="gzip",
        compression_opts=4,
        fillvalue=np.float32(NC_FILL),
    )
    zoo.set_attrs(temperature, "/netcdf/temperature", [("_FillValue", np.float32(NC_FILL), None)])
    text_attrs(
        temperature,
        "/netcdf/temperature",
        units="K",
        standard_name="air_temperature",
        long_name="air temperature",
        coordinates="height",
    )
    t = np.arange(NC_TIMES, dtype="<f8")
    bounds = zoo.dataset(
        g, "time_bnds", np.stack([t, t + 1], axis=1), note="(time, nv) time bounds", value=True
    )
    obs = (np.arange(NC_TIMES)[:, None] * 10 + np.arange(NC_STATIONS)[None, :]).astype("<f4")
    station_obs = zoo.dataset(
        g,
        "station_obs",
        obs,
        note="(time, phony) float32: dimension 1 has no scale (netCDF-C names it phony_dim_0)",
        value=True,
    )
    text_attrs(station_obs, "/netcdf/station_obs", units="1", long_name="station observations")
    time_axis.make_scale("time")
    lat.make_scale("lat")
    lon.make_scale("lon")
    nv.make_scale(NC_DIM_WITHOUT_VARIABLE)
    for dim, scale in enumerate((time_axis, lat, lon)):
        temperature.dims[dim].attach_scale(scale)
    bounds.dims[0].attach_scale(time_axis)
    bounds.dims[1].attach_scale(nv)
    station_obs.dims[0].attach_scale(time_axis)
    zoo.formulas["/netcdf/temperature"] = (
        "float32(270 + 0.5 * t + 0.25 * lat_index - 0.125 * lon_index); [0, 0:2, 0:3] = -999"
    )
    zoo.sections["netcdf"] = {
        "conventions": "CF-1.8",
        "dims": {
            "/netcdf/temperature": ["/netcdf/time", "/netcdf/lat", "/netcdf/lon"],
            "/netcdf/time_bnds": ["/netcdf/time", "/netcdf/nv"],
            "/netcdf/station_obs": ["/netcdf/time", None],
        },
        "scales": {
            "/netcdf/time": "time",
            "/netcdf/lat": "lat",
            "/netcdf/lon": "lon",
            "/netcdf/nv": NC_DIM_WITHOUT_VARIABLE,
        },
        "fill_value": NC_FILL,
        "missing": "/netcdf/temperature[0, 0:2, 0:3]",
        "coordinates": "height",
    }


def dsg_values() -> dict[str, np.ndarray[Any, Any]]:
    """/netcdf_dsg's variables (all along ``obs``)."""
    row = np.arange(DSG_ROWS)
    return {
        "time": (row * DSG_TIME_STEP).astype("<f8"),
        "lat": (-10.0 + 0.5 * row).astype("<f4"),
        "lon": (100.0 + 0.25 * row).astype("<f4"),
        "temperature": (280.0 + 0.1 * row).astype("<f4"),
        "pressure": (1000.0 - 0.5 * row).astype("<f4"),
    }


def _build_netcdf_dsg(f: h5py.File, zoo: _Zoo) -> None:
    g = zoo.group(
        f, "netcdf_dsg", note="CF discrete sampling geometry: auxiliary coordinates along obs"
    )
    utf8 = h5py.string_dtype("utf-8")

    def fixed_attrs(obj: Any, path: str, **attrs: str) -> None:
        zoo.set_attrs(
            obj, path, [(k, np.bytes_(v.encode("ascii")), None) for k, v in attrs.items()]
        )

    obs = g.create_dataset("obs", shape=(DSG_ROWS,), dtype="<f4", track_times=False)
    zoo.record(
        "/netcdf_dsg/obs",
        "dataset",
        note="netCDF-4 dimension without a coordinate variable (phantom scale of 50 rows), "
        "never written",
        dtype="<f4",
        shape=(DSG_ROWS,),
        layout="contiguous",
    )
    values = dsg_values()
    notes = {
        "time": "auxiliary time coordinate along obs (CF units, fixed-length attributes)",
        "lat": "auxiliary latitude coordinate along obs",
        "lon": "auxiliary longitude coordinate along obs",
        "temperature": "data variable along obs, fixed-length coordinates 'time lat lon'",
        "pressure": "data variable along obs, variable-length coordinates 'lat lon'",
    }
    attrs = {
        "time": {"units": DSG_TIME_UNITS, "standard_name": "time", "long_name": "observation time"},
        "lat": {"units": "degrees_north", "standard_name": "latitude"},
        "lon": {"units": "degrees_east", "standard_name": "longitude"},
        "temperature": {"units": "K", "standard_name": "air_temperature"},
        "pressure": {"units": "hPa", "standard_name": "air_pressure"},
    }
    variables = {}
    for name, data in values.items():
        path = f"/netcdf_dsg/{name}"
        dset = zoo.dataset(g, name, data, note=notes[name], value=True)
        fixed_attrs(dset, path, **attrs[name])
        if path in DSG_COORDINATES:
            text, fixed = DSG_COORDINATES[path]
            if fixed:
                fixed_attrs(dset, path, coordinates=text)
            else:
                zoo.set_attrs(dset, path, [("coordinates", text, utf8)])
        variables[name] = dset
    obs.make_scale(DSG_DIM_WITHOUT_VARIABLE)
    for dset in variables.values():
        dset.dims[0].attach_scale(obs)
    zoo.formulas["/netcdf_dsg/time"] = f"row * {DSG_TIME_STEP} ({DSG_TIME_UNITS})"
    zoo.formulas["/netcdf_dsg/lat"] = "float32(-10 + 0.5 * row)"
    zoo.formulas["/netcdf_dsg/lon"] = "float32(100 + 0.25 * row)"
    zoo.formulas["/netcdf_dsg/temperature"] = "float32(280 + 0.1 * row)"
    zoo.formulas["/netcdf_dsg/pressure"] = "float32(1000 - 0.5 * row)"
    zoo.sections["netcdf_dsg"] = {
        "rows": DSG_ROWS,
        "dimension": "/netcdf_dsg/obs",
        "scale_name": DSG_DIM_WITHOUT_VARIABLE,
        "dims": {f"/netcdf_dsg/{name}": ["/netcdf_dsg/obs"] for name in values},
        "coordinates": {
            path: {"text": text, "storage": "fixed" if fixed else "vlen"}
            for path, (text, fixed) in DSG_COORDINATES.items()
        },
        "time_like": ["/netcdf_dsg/time"],
        "row_labels": dict(DSG_ROW_LABELS),
        "time_units": DSG_TIME_UNITS,
    }


def _build(f: h5py.File, zoo: _Zoo, ctx: FixtureContext) -> None:
    utf8 = h5py.string_dtype("utf-8")
    zoo.record("/", "group", note="root: Conventions = CF-1.8")
    zoo.set_attrs(f, "/", [("Conventions", "CF-1.8", utf8), ("title", ZOO_TITLE, utf8)])
    _build_dtypes(f, zoo, ctx)
    _build_shapes(f, zoo)
    _build_layouts(f, zoo)
    _build_filters(f, zoo)
    _build_types(f, zoo)
    _build_groups(f, zoo)
    _build_references(f, zoo)
    _build_links(f, zoo)
    _build_attrs(f, zoo)
    _build_images(f, zoo, zoo.side)
    _build_vds(f, zoo)
    _build_netcdf(f, zoo)
    _build_netcdf_dsg(f, zoo)


# --- companion files ----------------------------------------------------------------------------


def external_data() -> np.ndarray[Any, Any]:
    """zoo_external.h5:/data: ``row * 10 + col``, 5x4 float64."""
    return (np.arange(5)[:, None] * 10 + np.arange(4)[None, :]).astype("<f8")


def vds_source_rows(filename: str) -> range:
    """The rows of the 400-row virtual layout that VDS source ``filename`` holds."""
    k = 3 if filename == VDS_MISSING_SOURCE else VDS_SOURCES.index(filename)
    return range(k * VDS_ROWS_PER_SOURCE, (k + 1) * VDS_ROWS_PER_SOURCE)


def userblock_bytes() -> bytes:
    """The 512-byte user block of userblock.h5."""
    return USERBLOCK_TEXT.ljust(USERBLOCK_SIZE, b"\0")


def mat73_header() -> bytes:
    """The 512-byte user block of mat73.mat: 116 bytes of text padded with spaces, an 8-byte
    subsystem offset (0), version 0x0200 and the endian indicator ``IM``, then zeros."""
    return (MAT73_TEXT.ljust(116, b" ") + bytes(8) + b"\x00\x02IM").ljust(USERBLOCK_SIZE, b"\0")


def mat73_values() -> np.ndarray[Any, Any]:
    """mat73.mat:/x: MATLAB's ``reshape(1:12, 3, 4)`` stored column-major (shape 4x3)."""
    return np.arange(1, 13, dtype="<f8").reshape(MAT73_SHAPE)


def _write_external(out: Path) -> None:
    with (
        atomic_output(out / EXTERNAL_FILE) as partial,
        h5py.File(partial, "w", libver=LIBVER) as f,
    ):
        dset = f.create_dataset("data", data=external_data(), track_times=False)
        dset.attrs["origin"] = EXTERNAL_FILE
    with atomic_output(out / EXTERNAL_RAW) as partial:
        partial.write_bytes(_external_raw_bytes())


def _write_vds_sources(out: Path) -> None:
    for filename in (*VDS_SOURCES, VDS_MISSING_SOURCE):
        with (
            atomic_output(out / filename) as partial,
            h5py.File(partial, "w", libver=LIBVER) as f,
        ):
            values = vds_values(vds_source_rows(filename))
            f.create_dataset("data", data=values, track_times=False)


def _write_userblock(out: Path) -> None:
    with atomic_output(out / USERBLOCK_FILE) as partial:
        with h5py.File(partial, "w", libver=LIBVER, userblock_size=USERBLOCK_SIZE) as f:
            dset = f.create_dataset("data", data=np.arange(10, dtype="<i4"), track_times=False)
            dset.attrs["note"] = "HDF5 data behind a 512-byte user block"
        with open(partial, "r+b") as fh:
            fh.write(userblock_bytes())


def _write_mat73(out: Path) -> None:
    with atomic_output(out / MAT73_FILE) as partial:
        # MATLAB writes superblock version 0 (the default libver) behind its 512-byte header.
        with h5py.File(partial, "w", userblock_size=USERBLOCK_SIZE) as f:
            x = f.create_dataset("x", data=mat73_values(), track_times=False)
            tid = h5t.C_S1.copy()
            tid.set_size(6)  # MATLAB: exactly "double", STRPAD NULLTERM without room for the NUL
            tid.set_strpad(h5t.STR_NULLTERM)
            tid.set_cset(h5t.CSET_ASCII)
            aid = h5a.create(x.id, b"MATLAB_class", tid, h5s.create(h5s.SCALAR))
            aid.write(np.array(b"double", dtype="S6"), mtype=tid)
        with open(partial, "r+b") as fh:
            fh.write(mat73_header())


# --- verification ---------------------------------------------------------------------------------


@contextlib.contextmanager
def _elsewhere() -> Iterator[None]:
    """Run the block in an empty temporary working directory, so that a relative name that
    resolves did so against the file holding it."""
    with tempfile.TemporaryDirectory(prefix="tinyh5-zoo-cwd-") as tmp, contextlib.chdir(tmp):
        yield


def _addr(obj: Any) -> int:
    return int(h5o.get_info(obj.id).addr)


def _as_bytes(value: Any) -> bytes | None:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, bytes):
        return bytes(value)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _as_bytes(value[()])
    return None


def same_values(got: Any, expected: Any) -> bool:
    """Values read back equal the values written: numbers exactly (NaN equals NaN, -0.0 is not
    0.0), a str equals its UTF-8 bytes, object arrays element by element."""
    if isinstance(expected, str | bytes) or isinstance(got, str | bytes):
        return _as_bytes(got) == _as_bytes(expected)
    if not isinstance(expected, np.ndarray | np.generic | list | tuple) and not isinstance(
        got, np.ndarray | np.generic
    ):
        return bool(got == expected)
    g, e = np.asarray(got), np.asarray(expected)
    if g.shape != e.shape:
        return False
    if e.dtype.names is not None:
        return g.dtype.names == e.dtype.names and all(
            same_values(g[name], e[name]) for name in e.dtype.names
        )
    if g.dtype.kind in "OSU" or e.dtype.kind in "OSU":
        return all(same_values(a, b) for a, b in zip(g.reshape(-1), e.reshape(-1), strict=True))
    if g.dtype.kind == e.dtype.kind and g.dtype.itemsize == e.dtype.itemsize:
        return g.astype(e.dtype).tobytes() == e.tobytes()
    return bool(np.array_equal(g, e))


def read_low_level(dset: Any, mtype: Any, dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    """All values of ``dset`` read with memory type ``mtype`` ("file": its own type)."""
    out = np.empty(tuple(int(s) for s in dset.shape), dtype=dtype)
    dset.id.read(h5s.ALL, h5s.ALL, out, mtype=dset.id.get_type() if mtype == "file" else mtype)
    return out


def describe(f: h5py.File, path: str) -> dict[str, Any]:
    """``{"kind", "dtype", "shape", "layout", "filters"}`` of ``path`` as stored in ``f``
    (links are reported, not followed)."""
    entry: dict[str, Any] = {
        "kind": "",
        "dtype": None,
        "shape": None,
        "layout": None,
        "filters": [],
    }
    if path != "/":
        link = f.get(path, getlink=True)
        if isinstance(link, h5py.SoftLink):
            return {**entry, "kind": "soft_link"}
        if isinstance(link, h5py.ExternalLink):
            return {**entry, "kind": "external_link"}
    obj = f[path]
    if isinstance(obj, h5py.Group):
        return {**entry, "kind": "group"}
    if isinstance(obj, h5py.Datatype):
        return {**entry, "kind": "datatype", "dtype": type_label(obj.id)}
    dsid = obj.id
    dcpl = dsid.get_create_plist()
    space = dsid.get_space()
    null = int(space.get_simple_extent_type()) == h5s.NULL
    return {
        "kind": "dataset",
        "dtype": type_label(dsid.get_type()),
        "shape": None if null else [int(s) for s in space.shape],
        "layout": _LAYOUTS[int(dcpl.get_layout())],
        "filters": [int(dcpl.get_filter(i)[0]) for i in range(int(dcpl.get_nfilters()))],
    }


def _check_objects(f: h5py.File, zoo: _Zoo) -> None:
    for path, intent in zoo.objects.items():
        try:
            got = describe(f, path)
        except Exception as exc:
            raise AssertionError(f"{path} does not open: {type(exc).__name__}: {exc}") from exc
        for key in ("kind", "dtype", "shape", "layout", "filters"):
            _check(got[key] == intent[key], f"{path}: {key} is {got[key]!r}, not {intent[key]!r}")


def _check_values(f: h5py.File, zoo: _Zoo) -> dict[str, float]:
    """Compare every kept array with the file; returns the largest error of each filter."""
    errors: dict[str, float] = {}
    for path, expected in zoo.expected.items():
        dset = f[path]
        mtype = zoo.read_mtype.get(path)
        try:
            got = (
                dset[()]
                if mtype is None
                else read_low_level(dset, mtype, np.asarray(expected).dtype)
            )
        except Exception as exc:
            raise AssertionError(f"{path} does not read: {type(exc).__name__}: {exc}") from exc
        tolerance = zoo.tolerances.get(path)
        if tolerance is None:
            _check(same_values(got, expected), f"{path} reads back other values than written")
            error = 0.0
        else:
            diff = np.asarray(got, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
            error = float(np.max(np.abs(diff)))
            _check(error <= tolerance, f"{path}: error {error} exceeds {tolerance}")
        if path.startswith("/filters/"):
            errors[path] = error
            dsid = dset.id
            masks = {int(dsid.get_chunk_info(i).filter_mask) for i in range(dsid.get_num_chunks())}
            _check(masks == {0}, f"{path}: some chunks skipped a filter (masks {masks})")
    return errors


def _check_references(f: h5py.File, zoo: _Zoo) -> None:
    refs = f["/dtypes/obj_refs"][()]
    for ref, target in zip(refs, zoo.sections["obj_refs"], strict=True):
        if target is None:
            _check(not ref, "/dtypes/obj_refs: the last reference is not null")
        else:
            _check(_addr(f[ref]) == _addr(f[target]), f"/dtypes/obj_refs: no reference to {target}")
    regions = f["/dtypes/region_refs"][()]
    full = {"/layouts/contiguous": contiguous_values(), "/shapes/five_d": _five_d()}
    for ref, spec in zip(regions, zoo.sections["region_refs"], strict=True):
        if spec is None:
            _check(not ref, "/dtypes/region_refs: the last reference is not null")
            continue
        target = f[ref]
        _check(_addr(target) == _addr(f[spec["target"]]), f"region reference to {spec['target']}")
        points = int(h5r.get_region(ref, f.id).get_select_type()) == h5s.SEL_POINTS
        _check(points == (spec["selection"] == "points"), f"region {spec['index']} selection")
        got = np.ravel(target[ref])
        want = full[spec["target"]]
        expected = _region_values(want, spec["index"])
        _check(same_values(got, expected), f"region {spec['index']} selects {got}")
    _check_compound_refs(f, zoo)


def _check_compound_refs(f: h5py.File, zoo: _Zoo) -> None:
    dset = f["/dtypes/compound_refs"]
    _check(
        h5py.check_enum_dtype(dset.dtype["kind"]) == ENUM_LABELS,
        "/dtypes/compound_refs kind is not the RED/GREEN/BLUE enum",
    )
    rows = dset[()]
    full = {"/layouts/contiguous": contiguous_values(), "/shapes/five_d": _five_d()}
    for i, (row, spec) in enumerate(zip(rows, zoo.sections["compound_refs"], strict=True)):
        where = f"/dtypes/compound_refs[{i}]"
        obj, reg = row["obj"], row["reg"]
        if spec["obj"] is None:
            _check(not obj, f"{where}: the object reference is not null")
        else:
            _check(
                _addr(f[obj]) == _addr(f[spec["obj"]]), f"{where}: no reference to {spec['obj']}"
            )
        region = spec["reg"]
        if region is None:
            _check(not reg, f"{where}: the region reference is not null")
        else:
            target = f[reg]
            _check(_addr(target) == _addr(f[region["target"]]), f"{where}: region target")
            points = int(h5r.get_region(reg, f.id).get_select_type()) == h5s.SEL_POINTS
            _check(points == (region["selection"] == "points"), f"{where}: region selection")
            expected = _region_values(full[region["target"]], region["index"])
            _check(same_values(np.ravel(target[reg]), expected), f"{where}: region values")
        _check(int(row["kind"]) == ENUM_LABELS[spec["kind"]], f"{where}: kind {row['kind']}")
        _check(_as_bytes(row["note"]) == spec["note"].encode("utf-8"), f"{where}: note")


@functools.cache
def _h5py_reads_vlen_unswapped() -> bool:
    """Whether this h5py hands back the elements of a big-endian vlen sequence in file byte
    order labelled native (h5py 3.16 does; core's Slicer checks the same way)."""
    with h5py.File(f"zoo-vlen-check-{id(object())}", "w", driver="core", backing_store=False) as f:
        dset = f.create_dataset("v", shape=(1,), dtype=h5py.vlen_dtype(np.dtype(">i4")))
        dset[0] = np.array([1, 2], dtype=">i4")
        return [int(v) for v in dset[0]] != [1, 2]


def _check_renderer_cases(f: h5py.File) -> None:
    """What :func:`_check_values` cannot compare: the big-endian vlen elements (by their
    stored bytes where h5py hands them back unswapped) and the enum labels."""
    dset = f["/dtypes/be_vlen_i4"]
    _check(
        int(dset.id.get_type().get_super().get_order()) == h5t.ORDER_BE,
        "/dtypes/be_vlen_i4 elements are not big-endian",
    )
    unswapped = _h5py_reads_vlen_unswapped()
    for i, (element, row) in enumerate(zip(dset[()], BE_VLEN_I4_VALUES, strict=True)):
        want = np.array(row, dtype=">i4")
        if unswapped:
            ok = element.dtype.itemsize == 4 and element.tobytes() == want.tobytes()
        else:
            ok = [int(v) for v in element] == list(row)
        _check(ok, f"/dtypes/be_vlen_i4[{i}] holds {element!r}, not {list(row)}")
    for name, labels in (("enum_u16", ENUM_U16_LABELS), ("enum_i64", ENUM_I64_LABELS)):
        got = h5py.check_enum_dtype(f[f"/dtypes/{name}"].dtype)
        _check(got == labels, f"/dtypes/{name} labels {got}")
    big, line = long_text_values()
    text = f["/dtypes/long_text"][()]
    _check(
        [len(bytes(v)) for v in text] == [LONG_TEXT_BYTES, len(line.encode("utf-8"))],
        "/dtypes/long_text value sizes",
    )
    _check(len(big) > 1_000_000 and "\t" in line and "\n" in line, "/dtypes/long_text content")


def _region_values(full: np.ndarray[Any, Any], index: str) -> np.ndarray[Any, Any]:
    if index.startswith("[["):
        points = np.array(POINTS).T
        return np.ravel(full[tuple(points)])
    parts: list[int | slice] = []
    for item in index.strip("[]").split(","):
        if ":" in item:
            start, stop = item.split(":")
            parts.append(slice(int(start), int(stop)))
        else:
            parts.append(int(item))
    return np.ravel(full[tuple(parts)])


def _check_attrs(f: h5py.File, zoo: _Zoo) -> None:
    for path, attrs in zoo.attrs.items():
        obj = f[path]
        for name, intent in attrs.items():
            where = f"{path} attribute {name[:40]!r}"
            _check(name in obj.attrs, f"{where} is missing")
            aid = h5a.open(obj.id, name.encode("utf-8"))
            space = aid.get_space()
            null = int(space.get_simple_extent_type()) == h5s.NULL
            shape = None if null else [int(s) for s in space.shape]
            label = type_label(aid.get_type())
            _check(label == intent["dtype"], f"{where} has type {label}, not {intent['dtype']}")
            _check(shape == intent["shape"], f"{where} has shape {shape}, not {intent['shape']}")
            expected = zoo.attr_values[(path, name)]
            got = obj.attrs[name]
            if isinstance(expected, h5py.Empty):
                _check(isinstance(got, h5py.Empty) and got.dtype == expected.dtype, where)
            elif isinstance(expected, h5py.Reference):
                target = f[intent["target"]]
                _check(_addr(f[got]) == _addr(target), f"{where} points elsewhere")
                if isinstance(expected, h5py.RegionReference):
                    values = np.ravel(target[got])
                    _check(same_values(values, contiguous_values()[10:12, 20:23].ravel()), where)
            else:
                _check(same_values(got, expected), f"{where} reads back {got!r}")
    _check(list(f["/attrs/ordered"].attrs) == list(ORDERED_ATTR_NAMES), "attribute order")
    _check(int(h5o.get_info(f["/attrs/many_300"].id).num_attrs) == MANY_ATTRS, "300 attributes")
    for path in ("/attrs/on_group", "/attrs/on_dataset"):
        big = f[path].attrs["big_f8"]
        _check(big.nbytes == BIG_ATTR_ELEMENTS * 8, f"{path} big_f8 has {big.nbytes} bytes")


def _resolve_error(f: h5py.File, path: str) -> str | None:
    """``None`` if ``path`` resolves, else the exception h5py raises for it."""
    try:
        f[path]
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _check_links(f: h5py.File, zoo: _Zoo) -> None:
    """Every recorded soft and external link (``external_self`` only after the rename); the
    error of each link that must not resolve goes into its ``objects`` entry."""
    for path, intent in zoo.objects.items():
        if intent["kind"] not in ("soft_link", "external_link"):
            continue
        link = f.get(path, getlink=True)
        target = (
            str(link.path) if isinstance(link, h5py.SoftLink) else f"{link.filename}:{link.path}"
        )
        _check(target == intent["target"], f"{path} points at {target}")
        if path != "/links/external_self":
            error = _resolve_error(f, path)
            _check((error is None) == intent["resolves"], f"{path} resolves: {error is None}")
            if error is not None:
                intent["error"] = error
    int32 = _addr(f["/dtypes/int32"])
    for path in ("/links/soft", "/links/soft_to_soft", "/links/soft_relative", "/links/hard"):
        _check(_addr(f[path]) == int32, f"{path} does not reach /dtypes/int32")
    _check(int(h5o.get_info(f["/dtypes/int32"].id).rc) == 2, "/dtypes/int32 needs 2 hard links")
    _check(_addr(f["/links/soft_to_group"]) == _addr(f["/groups/compact_3"]), "soft_to_group")
    external = f["/links/external"]
    _check(same_values(external[()], external_data()), "/links/external values")
    cycle = _addr(f["/cycle"])
    _check(_addr(f["/cycle/self/self/self"]) == cycle, "/cycle/self/self/self is not /cycle")
    _check(_addr(f["/cycle/root"]) == _addr(f["/"]), "/cycle/root is not /")
    _check(_addr(f["/cycle/root/cycle/self/root/dtypes/int32"]) == int32, "path through the cycle")


def _links_in_header(group: h5py.Group) -> bool:
    return bool(int(h5o.get_info(group.id).hdr.mesg.present) & (1 << _MSG_LINK))


def _creation_order_names(group: h5py.Group, start: int, count: int) -> list[str]:
    names: list[str] = []

    def take(name: bytes) -> int | None:
        names.append(name.decode("utf-8"))
        return 1 if len(names) == count else None

    group.id.links.iterate(
        take, idx_type=h5py.h5.INDEX_CRT_ORDER, order=h5py.h5.ITER_INC, idx=start
    )
    return names


def _check_groups(f: h5py.File) -> None:
    _check(len(f["/groups/empty"]) == 0, "/groups/empty is not empty")
    compact = f["/groups/compact_3"]
    _check(sorted(compact) == ["alpha", "beta", "gamma"], "/groups/compact_3 children")
    _check(_links_in_header(compact), "/groups/compact_3 does not use compact link storage")
    dense = f["/groups/dense_5000"]
    _check(int(dense.id.get_num_objs()) == DENSE_CHILDREN, "/groups/dense_5000 child count")
    _check(not _links_in_header(dense), "/groups/dense_5000 does not use dense link storage")
    order = int(dense.id.get_create_plist().get_link_creation_order())
    _check(
        order == h5p.CRT_ORDER_TRACKED | h5p.CRT_ORDER_INDEXED,
        f"/groups/dense_5000 creation order flags {order}",
    )
    first = _creation_order_names(dense, 0, 5)
    _check(first == [dense_child_name(i) for i in range(5)], f"dense_5000 first names {first}")
    last = _creation_order_names(dense, DENSE_CHILDREN - 1, 1)
    _check(last == [dense_child_name(DENSE_CHILDREN - 1)], f"dense_5000 last name {last}")
    names = {dense_child_name(i) for i in range(DENSE_CHILDREN)}
    _check(len(names) == DENSE_CHILDREN, "dense_5000 names are not a permutation")
    _check(set(f["/groups/unicode"]) == set(UNICODE_NAMES), "/groups/unicode names")


def _check_types(f: h5py.File) -> None:
    compound = f["/types/compound_t"]
    enum = f["/types/enum_t"]
    _check(isinstance(compound, h5py.Datatype), "/types/compound_t is not a named datatype")
    _check(compound.dtype == COMMITTED_COMPOUND, "/types/compound_t members")
    _check(h5py.check_enum_dtype(enum.dtype) == COMMITTED_ENUM_LABELS, "/types/enum_t labels")
    uses = f["/types/uses_compound_t"]
    tid = uses.id.get_type()
    _check(bool(tid.committed()), "/types/uses_compound_t type is not committed")
    _check(int(h5o.get_info(tid).addr) == _addr(compound), "uses_compound_t uses another type")
    state = h5a.open(uses.id, b"state").get_type()
    _check(bool(state.committed()), "attribute state does not use a committed type")
    _check(int(h5o.get_info(state).addr) == _addr(enum), "attribute state uses another type")
    _check(int(uses.attrs["state"]) == 1, "attribute state value")


def _check_images(f: h5py.File, side: int) -> None:
    for name, attrs in _IMAGE_ATTRS.items():
        obj = f["images"][name]
        for key, value in attrs:
            where = f"/images/{name} attribute {key}"
            aid = h5a.open(obj.id, key.encode("ascii"))
            tid = aid.get_type()
            _check(
                int(tid.get_class()) == h5t.STRING
                and not tid.is_variable_str()
                and int(tid.get_strpad()) == h5t.STR_NULLTERM
                and int(tid.get_cset()) == h5t.CSET_ASCII
                and int(tid.get_size()) == len(value) + 1,
                f"{where} is not a NULLTERM ASCII string of {len(value) + 1} bytes",
            )
            raw = np.zeros((), dtype=f"S{len(value) + 1}")
            aid.read(raw, mtype=tid)
            _check(raw.tobytes() == value.encode("ascii") + b"\0", f"{where} = {raw.tobytes()!r}")
    _check("CLASS" not in f["/images/stack"].attrs, "/images/stack must not be an image")
    large = f["/images/large"]
    for row in sorted({0, side // 2, side - 1}):
        _check(
            same_values(large[row], large_image_rows(side, row, row + 1)[0]),
            f"/images/large row {row}",
        )


def _check_vds(f: h5py.File) -> None:
    _check(same_values(f["/vds/good"][()], vds_values(range(VDS_SHAPE[0]))), "/vds/good values")
    missing = f["/vds/missing"][()]
    split = 3 * VDS_ROWS_PER_SOURCE
    _check(same_values(missing[:split], vds_values(range(split))), "/vds/missing rows 0-299")
    _check(bool(np.all(missing[split:] == np.float32(VDS_FILL))), "/vds/missing fill rows")
    for path, sources in (
        ("/vds/good", VDS_SOURCES),
        ("/vds/missing", (*VDS_SOURCES[:3], VDS_MISSING_SOURCE)),
    ):
        dcpl = f[path].id.get_create_plist()
        count = int(dcpl.get_virtual_count())
        names = [_text(dcpl.get_virtual_filename(i)) for i in range(count)]
        datasets = [_text(dcpl.get_virtual_dsetname(i)) for i in range(count)]
        _check(names == list(sources), f"{path} sources {names}")
        _check(all(d == "/data" for d in datasets), f"{path} source datasets {datasets}")


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _check_external_raw(f: h5py.File) -> None:
    dapl = h5p.create(h5p.DATASET_ACCESS)
    dapl.set_efile_prefix(b"${ORIGIN}")
    dsid = h5d.open(f.id, b"/layouts/external_raw", dapl)
    try:
        dcpl = dsid.get_create_plist()
        segments = [dcpl.get_external(i) for i in range(int(dcpl.get_external_count()))]
        got = [(_text(name), int(offset), int(size)) for name, offset, size in segments]
        want = [(EXTERNAL_RAW, offset, size) for offset, size in EXTERNAL_SEGMENTS]
        _check(got == want, f"/layouts/external_raw segments {got}")
        out = np.empty(EXTERNAL_SHAPE, dtype="<i4")
        dsid.read(h5s.ALL, h5s.ALL, out)
        _check(
            same_values(out, np.arange(out.size, dtype="<i4").reshape(EXTERNAL_SHAPE)),
            "/layouts/external_raw values (through the ${ORIGIN} efile prefix)",
        )
    finally:
        dsid.close()


def _check_netcdf(f: h5py.File, zoo: _Zoo) -> None:
    section = zoo.sections["netcdf"]
    _check(_text(f.attrs["Conventions"]) == section["conventions"], "root Conventions")
    for scale, name in section["scales"].items():
        dsid = f[scale].id
        _check(bool(h5py.h5ds.is_scale(dsid)), f"{scale} is not a dimension scale")
        _check(_text(h5py.h5ds.get_scale_name(dsid)) == name, f"{scale} scale name")
    for path, scales in section["dims"].items():
        dset = f[path]
        for dim, scale in enumerate(scales):
            attached = [_addr(s) for s in dset.dims[dim].values()]
            want = [] if scale is None else [_addr(f[scale])]
            _check(attached == want, f"{path} dimension {dim} scales")
    temperature = f["/netcdf/temperature"]
    fill = temperature.attrs["_FillValue"]
    _check(np.asarray(fill).dtype == np.dtype("<f4") and float(fill) == NC_FILL, "_FillValue")
    _check(float(temperature.fillvalue) == NC_FILL, "temperature fill value")
    _check(_text(temperature.attrs["coordinates"]) == section["coordinates"], "coordinates")


def _check_netcdf_dsg(f: h5py.File, zoo: _Zoo) -> None:
    section = zoo.sections["netcdf_dsg"]
    obs = f[section["dimension"]]
    _check(bool(h5py.h5ds.is_scale(obs.id)), "/netcdf_dsg/obs is not a dimension scale")
    _check(_text(h5py.h5ds.get_scale_name(obs.id)) == section["scale_name"], "obs scale name")
    _check(int(obs.id.get_storage_size()) == 0, "/netcdf_dsg/obs was written")
    for path, scales in section["dims"].items():
        dset = f[path]
        _check(dset.shape == (DSG_ROWS,), f"{path} shape {dset.shape}")
        attached = [_addr(s) for s in dset.dims[0].values()]
        _check(attached == [_addr(f[s]) for s in scales], f"{path} dimension 0 scales")
        _check(not h5py.h5ds.is_scale(dset.id), f"{path} is a dimension scale")
        for name in dset.attrs:
            if name in ("DIMENSION_LIST", "REFERENCE_LIST"):
                continue
            tid = h5a.open(dset.id, name.encode("utf-8")).get_type()
            vlen = int(tid.get_class()) == h5t.STRING and bool(tid.is_variable_str())
            text, fixed = DSG_COORDINATES.get(path, ("", True))
            if name == "coordinates":
                _check(_text(dset.attrs[name]) == text, f"{path} coordinates")
                _check(vlen is not fixed, f"{path} coordinates storage")
            else:
                _check(int(tid.get_class()) == h5t.STRING and not vlen, f"{path}@{name} type")
    for path, label in section["row_labels"].items():
        names = _text(f[path].attrs["coordinates"]).split()
        _check(label.rsplit("/", 1)[1] in names, f"{path} row label {label}")


def _check_wide(f: h5py.File) -> None:
    tid = f["/dtypes/compound_wide"].id.get_type()
    count = int(tid.get_nmembers())
    _check(count == WIDE_FIELDS, f"/dtypes/compound_wide has {count} fields")
    names = [tid.get_member_name(i).decode("ascii") for i in (0, count - 1)]
    _check(
        names == [WIDE_FIELD_FORMAT.format(0), WIDE_FIELD_FORMAT.format(WIDE_FIELDS - 1)],
        f"/dtypes/compound_wide field names {names}",
    )


def _check_no_timestamps(f: h5py.File, zoo: _Zoo) -> None:
    paths = [p for p, o in zoo.objects.items() if o["kind"] in ("group", "dataset")]
    paths += [f"/groups/dense_5000/{dense_child_name(i)}" for i in (0, DENSE_CHILDREN - 1)]
    for path in paths:
        flags = int(h5o.get_info(f[path].id).hdr.flags)
        _check(not flags & _TIMES_FLAG, f"{path} stores timestamps")


def _verify_zoo(path: Path, out: Path, zoo: _Zoo) -> dict[str, dict[str, Any]]:
    """Reopen zoo.h5 (still ``.partial``) from another working directory and check it against
    everything recorded; returns the measured error and storage size of each filter dataset."""
    _check(not (out / VDS_MISSING_SOURCE).exists(), f"{VDS_MISSING_SOURCE} was not deleted")
    with _elsewhere():
        with h5py.File(path, "r") as f:  # first: no other handle may hold another efile prefix
            _check_external_raw(f)
        with h5py.File(path, "r") as f:
            _check_objects(f, zoo)
            errors = _check_values(f, zoo)
            _check_references(f, zoo)
            _check_attrs(f, zoo)
            _check_links(f, zoo)
            _check_groups(f)
            _check_types(f)
            _check_images(f, zoo.side)
            _check_vds(f)
            _check_netcdf(f, zoo)
            _check_netcdf_dsg(f, zoo)
            _check_wide(f)
            _check_renderer_cases(f)
            _check_no_timestamps(f, zoo)
            storage = {p: int(f[p].id.get_storage_size()) for p in zoo.sections["filters"]}
    return {
        p: {"max_abs_error": errors[p], "storage_bytes": storage[p]}
        for p in zoo.sections["filters"]
    }


def _verify_external_self(final: Path) -> None:
    """``/links/external_self`` names ``zoo.h5``, so it resolves only after the rename."""
    with _elsewhere(), h5py.File(final, "r") as f:
        target = f["/links/external_self"]
        _check(isinstance(target, h5py.Group), "/links/external_self does not reach a group")
        _check(_addr(target) == _addr(f["/links"]), "/links/external_self is not /links")
        _check(os.path.samefile(target.file.filename, final), "external_self opened another file")


def _verify_companions(out: Path) -> None:
    with h5py.File(out / EXTERNAL_FILE, "r") as f:
        _check(same_values(f["data"][()], external_data()), f"{EXTERNAL_FILE}:/data")
    _check((out / EXTERNAL_RAW).read_bytes() == _external_raw_bytes(), f"{EXTERNAL_RAW} bytes")
    for filename in VDS_SOURCES:
        with h5py.File(out / filename, "r") as f:
            rows = vds_source_rows(filename)
            _check(same_values(f["data"][()], vds_values(rows)), f"{filename}:/data")
    with open(out / USERBLOCK_FILE, "rb") as fh:
        _check(fh.read(USERBLOCK_SIZE) == userblock_bytes(), f"{USERBLOCK_FILE} user block")
    with h5py.File(out / USERBLOCK_FILE, "r") as f:
        _check(int(f.userblock_size) == USERBLOCK_SIZE, f"{USERBLOCK_FILE} user block size")
        _check(same_values(f["data"][()], np.arange(10, dtype="<i4")), f"{USERBLOCK_FILE}:/data")
    with open(out / MAT73_FILE, "rb") as fh:
        _check(fh.read(USERBLOCK_SIZE) == mat73_header(), f"{MAT73_FILE} header")
    with h5py.File(out / MAT73_FILE, "r") as f:
        _check(int(f.userblock_size) == USERBLOCK_SIZE, f"{MAT73_FILE} user block size")
        _check(same_values(f["x"][()], mat73_values()), f"{MAT73_FILE}:/x")
        tid = h5a.open(f["x"].id, b"MATLAB_class").get_type()
        _check(
            int(tid.get_size()) == 6 and int(tid.get_strpad()) == h5t.STR_NULLTERM,
            f"{MAT73_FILE} MATLAB_class type",
        )
        _check(bytes(f["x"].attrs["MATLAB_class"]) == b"double", f"{MAT73_FILE} MATLAB_class")


# --- entry point ----------------------------------------------------------------------------------


def generate(ctx: FixtureContext) -> FixtureResult:
    """zoo.h5 and companions: every datatype, shape, layout, filter, link and attribute kind."""
    side = int(ctx.profile.image_side)
    if side < 1:
        raise ValueError(f"zoo needs image_side >= 1, not {side}")
    out = Path(os.path.abspath(ctx.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _write_external(out)
    _write_vds_sources(out)
    zoo = _Zoo(side=side)
    final = out / FILENAME
    missing = out / VDS_MISSING_SOURCE
    try:
        with atomic_output(final) as partial:
            with h5py.File(partial, "w", libver=LIBVER) as f:
                _build(f, zoo, ctx)
            # Both files are closed: the source of /vds/missing rows 300-399 can go.
            missing.unlink()
            filters = _verify_zoo(partial, out, zoo)
    finally:
        missing.unlink(missing_ok=True)
    try:
        _verify_external_self(final)
    except Exception:
        final.unlink(missing_ok=True)
        raise
    _write_userblock(out)
    _write_mat73(out)
    _verify_companions(out)
    for path, measured in filters.items():
        zoo.sections["filters"][path].update(measured)
    elapsed = time.perf_counter() - started
    size = sum((out / name).stat().st_size for name in FILES)
    ctx.log(
        f"{FILENAME}: {len(zoo.objects)} objects, {len(zoo.skipped)} skipped; "
        f"{len(FILES)} files, {size:,} bytes in {elapsed:.1f} s"
    )
    info: dict[str, Any] = {
        "files": {
            "zoo": FILENAME,
            "external": EXTERNAL_FILE,
            "external_raw": EXTERNAL_RAW,
            "vds_sources": list(VDS_SOURCES),
            "deleted_vds_source": VDS_MISSING_SOURCE,
            "userblock": USERBLOCK_FILE,
            "mat73": MAT73_FILE,
        },
        "libver": list(LIBVER),
        "objects": zoo.objects,
        "values": zoo.values,
        "value_encoding": (
            "floats: float.hex(); byte strings: bytes.hex(); complex: [real, imag]; "
            "datetime64/timedelta64: int64 counts; compounds: {field: column}"
        ),
        "formulas": zoo.formulas,
        "attrs": zoo.attrs,
        "compound_wide": {
            "path": "/dtypes/compound_wide",
            "fields": WIDE_FIELDS,
            "rows": WIDE_ROWS,
            "field_format": WIDE_FIELD_FORMAT,
            "planned_fields": 3000,
            "limit": "a datatype message holds at most 64 KiB: 2341 <f4 members do not fit",
        },
        "external": {
            "file": EXTERNAL_FILE,
            "path": "/data",
            "shape": [5, 4],
            "formula": "float64(row * 10 + col)",
        },
        "userblock": {
            "file": USERBLOCK_FILE,
            "size": USERBLOCK_SIZE,
            "text": USERBLOCK_TEXT.decode("ascii"),
            "path": "/data",
            "formula": "int32(arange(10))",
        },
        "mat73": {
            "file": MAT73_FILE,
            "userblock": USERBLOCK_SIZE,
            "header": MAT73_TEXT.decode("ascii"),
            "path": "/x",
            "hdf5_shape": list(MAT73_SHAPE),
            "matlab_shape": [3, 4],
            "matlab_class": "double",
            "formula": "float64(arange(1, 13)).reshape(4, 3)",
        },
        "timestamps": "only the committed datatypes /types/compound_t and /types/enum_t",
    }
    clash = set(info) & set(zoo.sections)
    _check(not clash, f"info sections {sorted(clash)} would overwrite other entries")
    info.update(zoo.sections)
    return FixtureResult(NAME, files=list(FILES), skipped=dict(zoo.skipped), info=info)


if __name__ == "__main__":
    raise SystemExit(main_for(generate))

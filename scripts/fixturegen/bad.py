"""``bad_*``: truncated, corrupted and non-HDF5 files, each failing in one known way.

``bad_base.h5`` is written with ``libver="earliest"`` (superblock version 0, version-1 object
headers, no metadata checksums), so single bytes can be patched without fixing checksums. It
is kept as a fixture and is the source of four damaged copies:

``bad_truncated.h5``
    The first 60 % of the base file, with the superblock's end-of-address field (offset 40 in
    a version-0 superblock, 44 in version 1) patched to the new length, so HDF5 opens it. Every
    group still lists and every dataset outside ``/tail`` reads; ``/tail/partial`` (whose data
    straddles the cut) and ``/tail/late`` (whose data lies entirely beyond it) keep intact
    object headers, but their values cannot be read (HDF5 2.0 already refuses to open them:
    "invalid dataset size, likely file corruption").
``bad_truncated_noopen.h5``
    The same cut without the patch: opening fails ("truncated file").
``bad_corrupt.h5``
    4 KiB of seeded garbage in the middle of chunk 0 of ``/corrupt/gz`` (gzip) and of chunk 0
    of ``/corrupt/fl`` (Fletcher32), located with ``get_chunk_info``. Metadata and every other
    chunk still read.
``bad_corrupt_header.h5``
    64 bytes of seeded garbage over the object header of ``/headers/victim`` (located with
    ``h5o.get_info``): opening it fails while ``/headers`` still lists and ``/headers/sibling``
    reads.

Separate files: ``bad_filter.h5`` (``/gz``, gzip level 4, whose version-1 filter-pipeline entry
is patched to filter 32767 named ``mystery``, which no HDF5 build provides; ``/plain`` is not
filtered and reads), ``bad_not_hdf5.bin`` (64 KiB of seeded random bytes), ``bad_hdf4.hdf``,
``bad_matv5.mat`` and ``bad_netcdf3.nc`` (small well-formed files in those formats, built byte
by byte) and ``bad_empty.h5`` (0 bytes).

Layout of the base file: every object is created first, then the contiguous data of
``/tail/partial`` (1 MiB) and last that of ``/tail/late`` (512 KiB) is written, so both lie at
the end of the file in that order. A 60 % cut therefore lands inside ``/tail/partial`` as long
as everything before it stays under 2.25 MiB (it is 136 KB; the generator checks the layout):
all metadata survives and ``/tail/late``'s data lies entirely beyond the cut.

Every file is reopened after it is written. ``info["files"][name]`` records what opens, which
groups list (``lists``), which datasets read (``reads``) and, for each failure, the operation,
a category (truncated, corrupt, missing_filter, not_hdf5, empty), the exception type and the
exact message HDF5 gave (``open_error``, ``errors``), so ``translate_hdf5_error`` can be checked
against reality. All bytes are deterministic for a seed.

Run stand-alone with ``PYTHONPATH=scripts python -m fixturegen.bad --out DIR``.
"""

from __future__ import annotations

import functools
import re
import struct
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np

from fixturegen.common import FixtureContext, FixtureResult, atomic_output, main_for

NAME: Final = "bad"
BASE_FILE: Final = "bad_base.h5"
TRUNCATED_FILE: Final = "bad_truncated.h5"
NOOPEN_FILE: Final = "bad_truncated_noopen.h5"
CORRUPT_FILE: Final = "bad_corrupt.h5"
CORRUPT_HEADER_FILE: Final = "bad_corrupt_header.h5"
FILTER_FILE: Final = "bad_filter.h5"
NOT_HDF5_FILE: Final = "bad_not_hdf5.bin"
HDF4_FILE: Final = "bad_hdf4.hdf"
MATV5_FILE: Final = "bad_matv5.mat"
NETCDF3_FILE: Final = "bad_netcdf3.nc"
EMPTY_FILE: Final = "bad_empty.h5"
#: Every file the fixture produces, in generation order.
FILES: Final = (
    BASE_FILE,
    TRUNCATED_FILE,
    NOOPEN_FILE,
    CORRUPT_FILE,
    CORRUPT_HEADER_FILE,
    FILTER_FILE,
    NOT_HDF5_FILE,
    HDF4_FILE,
    MATV5_FILE,
    NETCDF3_FILE,
    EMPTY_FILE,
)

HDF5_SIGNATURE: Final = b"\x89HDF\r\n\x1a\n"
#: Truncated files keep ``size * CUT_NUM // CUT_DEN`` bytes of the base file (60 %).
CUT_NUM: Final = 3
CUT_DEN: Final = 5
#: Offset of the end-of-file address in superblocks of version 0 and 1 (8 bytes, little-endian).
EOA_FIELD_OFFSET: Final = {0: 40, 1: 44}
CHUNK_GARBAGE_BYTES: Final = 4096
#: The garbage must leave at least this many intact bytes on both sides inside the chunk.
CHUNK_GARBAGE_MARGIN: Final = 1024
HEADER_GARBAGE_BYTES: Final = 64
UNKNOWN_FILTER_ID: Final = 32767
UNKNOWN_FILTER_NAME: Final = "mystery"
NOT_HDF5_BYTES: Final = 64 * 1024

# --- bad_base.h5 ------------------------------------------------------------------------------

CORRUPT_ROWS: Final = 8192
#: 2048 float64 values: 16 KiB per chunk; sqrt(i) has noisy mantissas, so a gzip chunk stays
#: above 13 KB (measured 13,129-15,029 bytes) and 4 KiB of garbage fits well inside it.
CORRUPT_CHUNK_ROWS: Final = 2048
GZIP_LEVEL: Final = 4
PARTIAL_ROWS: Final = 131_072  # 1 MiB of float64
LATE_ROWS: Final = 65_536  # 512 KiB of float64
G1_TITLE: Final = "kept after the cut"
FILTER_ROWS: Final = 1000
FILTER_CHUNK_ROWS: Final = 250


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset of ``bad_base.h5`` or ``bad_filter.h5``; ``formula`` describes the values."""

    path: str
    dtype: str
    shape: tuple[int, ...]
    formula: str
    chunks: tuple[int, ...] | None = None
    gzip: int | None = None
    fletcher32: bool = False

    @property
    def filters(self) -> list[int]:
        return ([1] if self.gzip is not None else []) + ([3] if self.fletcher32 else [])

    def values(self) -> np.ndarray[Any, Any]:
        """The values written (``formula`` evaluated over the flat index ``i``)."""
        n = 1
        for s in self.shape:
            n *= s
        i = np.arange(n)
        match self.formula:
            case "i":
                flat: np.ndarray[Any, Any] = i
            case "i / 4":
                flat = i / 4
            case "i + 100":
                flat = i + 100
            case "-i":
                flat = -i
            case "sqrt(i)":
                flat = np.sqrt(i)
            case "7":
                flat = np.full(n, 7)
            case "words[i]":
                flat = np.array([b"alpha", b"beta", b"gamma"][:n])
            case _:
                raise ValueError(f"unknown formula {self.formula!r}")
        return flat.astype(self.dtype).reshape(self.shape)

    def describe(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "layout": "chunked" if self.chunks is not None else "contiguous",
            "chunks": list(self.chunks) if self.chunks is not None else None,
            "filters": self.filters,
            "formula": self.formula,
        }


#: Datasets of bad_base.h5 in creation order (the /tail data is written after all of them).
BASE_DATASETS: Final = (
    DatasetSpec("/g1/small_i4", "<i4", (16,), "i"),
    DatasetSpec("/g1/small_f8", "<f8", (4, 4), "i / 4"),
    DatasetSpec("/g1/text", "S8", (3,), "words[i]"),
    DatasetSpec("/g1/sub/scalar", "<i8", (), "7"),
    DatasetSpec(
        "/corrupt/gz",
        "<f8",
        (CORRUPT_ROWS,),
        "sqrt(i)",
        chunks=(CORRUPT_CHUNK_ROWS,),
        gzip=GZIP_LEVEL,
    ),
    DatasetSpec(
        "/corrupt/fl",
        "<f8",
        (CORRUPT_ROWS,),
        "sqrt(i)",
        chunks=(CORRUPT_CHUNK_ROWS,),
        fletcher32=True,
    ),
    DatasetSpec("/headers/victim", "<i4", (8,), "i"),
    DatasetSpec("/headers/sibling", "<i4", (8,), "i + 100"),
    DatasetSpec("/tail/partial", "<f8", (PARTIAL_ROWS,), "i"),
    DatasetSpec("/tail/late", "<f8", (LATE_ROWS,), "-i"),
)
BASE_SPECS: Final = {spec.path: spec for spec in BASE_DATASETS}
#: Groups of bad_base.h5 and their members (HDF5 lists symbol-table groups in name order).
BASE_LISTING: Final[Mapping[str, list[str]]] = {
    "/": ["corrupt", "g1", "headers", "tail"],
    "/g1": ["small_f8", "small_i4", "sub", "text"],
    "/g1/sub": ["scalar"],
    "/corrupt": ["fl", "gz"],
    "/headers": ["sibling", "victim"],
    "/tail": ["late", "partial"],
}
TAIL_PATHS: Final = ("/tail/partial", "/tail/late")
CORRUPTED_CHUNK_PATHS: Final = ("/corrupt/gz", "/corrupt/fl")
VICTIM_PATH: Final = "/headers/victim"

FILTER_DATASETS: Final = (
    DatasetSpec("/gz", "<i4", (FILTER_ROWS,), "i", chunks=(FILTER_CHUNK_ROWS,), gzip=GZIP_LEVEL),
    DatasetSpec("/plain", "<i4", (10,), "i"),
)
#: The gzip entry of a version-1 filter-pipeline message: id 1, name length 8, flags 0
#: (mandatory) or 1 (optional: h5py's gzip), one client value, "deflate\0", level 4.
_DEFLATE_ENTRY: Final = re.compile(
    rb"\x01\x00\x08\x00[\x00\x01]\x00\x01\x00deflate\x00" + struct.pack("<I", GZIP_LEVEL)
)

# --- non-HDF5 files -------------------------------------------------------------------------

HDF4_MAGIC: Final = b"\x0e\x03\x13\x01"
_DFTAG_NULL: Final = 1
_DFTAG_VERSION: Final = 30
_HDF4_DDS_PER_BLOCK: Final = 16
HDF4_LIBRARY_VERSION: Final = (4, 2, 16)
HDF4_VERSION_TEXT: Final = "HDF Version 4.2 Release 16 (TinyH5 fixture)"

MAT5_TEXT: Final = "MATLAB 5.0 MAT-file, Platform: TinyH5 fixture, Created by: make_fixtures.py"
MAT5_VARIABLE: Final = "x"
MAT5_VALUES: Final = (1.0, 2.0, 3.0)
_MI_INT8: Final = 1
_MI_INT32: Final = 5
_MI_UINT32: Final = 6
_MI_DOUBLE: Final = 9
_MI_MATRIX: Final = 14
_MX_DOUBLE_CLASS: Final = 6

NETCDF3_TITLE: Final = "TinyH5 bad_netcdf3.nc fixture"
NETCDF3_DIM: Final = ("x", 4)
NETCDF3_VARIABLE: Final = "temperature"
NETCDF3_UNITS: Final = "K"
NETCDF3_VALUES: Final = (270.5, 271.5, 272.5, 273.5)
_NC_DIMENSION: Final = 10
_NC_VARIABLE: Final = 11
_NC_ATTRIBUTE: Final = 12
_NC_CHAR: Final = 2
_NC_FLOAT: Final = 5


def hdf4_bytes() -> bytes:
    """A minimal HDF4 file: the magic number, one data-descriptor block of 16 descriptors (big-
    endian ``tag, ref, offset, length``) whose only used one is the library-version tag (30),
    and that tag's 92-byte payload (major, minor, release, 80-byte text)."""
    text = HDF4_VERSION_TEXT.encode("ascii").ljust(80, b"\0")
    payload = struct.pack(">III", *HDF4_LIBRARY_VERSION) + text
    block_header = struct.pack(">hi", _HDF4_DDS_PER_BLOCK, 0)  # number of DDs, next block
    payload_offset = len(HDF4_MAGIC) + len(block_header) + 12 * _HDF4_DDS_PER_BLOCK
    descriptors = struct.pack(">HHii", _DFTAG_VERSION, 1, payload_offset, len(payload))
    descriptors += struct.pack(">HHii", _DFTAG_NULL, 0, -1, -1) * (_HDF4_DDS_PER_BLOCK - 1)
    return HDF4_MAGIC + block_header + descriptors + payload


def matv5_bytes() -> bytes:
    """A MATLAB v5 MAT-file holding the 1x3 double ``x = [1 2 3]``.

    The 128-byte header is the descriptive text padded with spaces to 116 bytes, an 8-byte
    subsystem-data offset (0: none), the version 0x0100 and the endian indicator ``"IM"``
    (little-endian); one little-endian miMATRIX element follows.
    """
    header = (
        MAT5_TEXT.encode("ascii").ljust(116, b" ") + bytes(8) + struct.pack("<H", 0x0100) + b"IM"
    )
    values = struct.pack(f"<{len(MAT5_VALUES)}d", *MAT5_VALUES)
    name = MAT5_VARIABLE.encode("ascii")  # up to 4 bytes: a small data element
    body = (
        struct.pack("<II", _MI_UINT32, 8)
        + struct.pack("<II", _MX_DOUBLE_CLASS, 0)  # array flags: class double; nzmax
        + struct.pack("<II", _MI_INT32, 8)
        + struct.pack("<ii", 1, len(MAT5_VALUES))  # dimensions 1 x 3
        + struct.pack("<HH", _MI_INT8, len(name))
        + name.ljust(4, b"\0")
        + struct.pack("<II", _MI_DOUBLE, len(values))
        + values
    )
    return header + struct.pack("<II", _MI_MATRIX, len(body)) + body


def _nc_name(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack(">i", len(raw)) + raw + b"\0" * (-len(raw) % 4)


def _nc_text_attribute(name: str, text: str) -> bytes:
    raw = text.encode("utf-8")
    return _nc_name(name) + struct.pack(">ii", _NC_CHAR, len(raw)) + raw + b"\0" * (-len(raw) % 4)


def netcdf3_bytes() -> bytes:
    """A NetCDF-3 classic file (``CDF\\x01``, big-endian): dimension ``x = 4``, global
    attribute ``title``, float variable ``temperature(x)`` with ``units = "K"`` and its data
    (``ncdump`` prints it back)."""
    data = struct.pack(f">{len(NETCDF3_VALUES)}f", *NETCDF3_VALUES)

    def header(begin: int) -> bytes:
        dim_name, dim_length = NETCDF3_DIM
        return (
            b"CDF\x01"
            + struct.pack(">i", 0)  # numrecs
            + struct.pack(">ii", _NC_DIMENSION, 1)
            + _nc_name(dim_name)
            + struct.pack(">i", dim_length)
            + struct.pack(">ii", _NC_ATTRIBUTE, 1)
            + _nc_text_attribute("title", NETCDF3_TITLE)
            + struct.pack(">ii", _NC_VARIABLE, 1)
            + _nc_name(NETCDF3_VARIABLE)
            + struct.pack(">ii", 1, 0)  # rank 1, dimension id 0
            + struct.pack(">ii", _NC_ATTRIBUTE, 1)
            + _nc_text_attribute("units", NETCDF3_UNITS)
            + struct.pack(">iii", _NC_FLOAT, len(data), begin)  # type, vsize, begin
        )

    return header(len(header(0))) + data


def hdf5_signature_offsets(data: bytes) -> list[int]:
    """Offsets 0, 512, 1024, 2048, ... at which ``data`` holds the HDF5 signature (where the
    HDF5 library looks for it)."""
    found = []
    offset = 0
    while offset + len(HDF5_SIGNATURE) <= len(data):
        if data[offset : offset + len(HDF5_SIGNATURE)] == HDF5_SIGNATURE:
            found.append(offset)
        offset = 512 if offset == 0 else offset * 2
    return found


# --- helpers ----------------------------------------------------------------------------------


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def exception_text(exc: BaseException) -> str:
    """The exception's message (``str(KeyError)`` would add quotes)."""
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str):
        return exc.args[0]
    return str(exc)


def _failure(
    op: str, category: str, exc: BaseException, *, path: str | None, selection: str | None
) -> dict[str, Any]:
    return {
        "op": op,
        "path": path,
        "selection": selection,
        "category": category,
        "type": type(exc).__name__,
        "message": exception_text(exc),
    }


def _selection_text(sel: slice | None) -> str:
    return "all" if sel is None else f"[{sel.start}:{sel.stop}]"


def _open_failure(path: Path, category: str) -> dict[str, Any]:
    """Open ``path`` with h5py, which must fail; the failure record."""
    try:
        h5py.File(path, "r").close()
    except Exception as exc:
        return _failure("open_file", category, exc, path=None, selection=None)
    raise AssertionError(f"{path.name} opened as HDF5 but should not")


def _dataset_failure(
    f: h5py.File, path: str, category: str, sel: slice | None = None
) -> dict[str, Any]:
    """Open ``path`` and read ``sel`` (all if None); one of the two must fail."""
    try:
        dset = f[path]
    except Exception as exc:
        return _failure("open", category, exc, path=path, selection=None)
    try:
        dset[... if sel is None else sel]
    except Exception as exc:
        return _failure("read", category, exc, path=path, selection=_selection_text(sel))
    raise AssertionError(f"reading {path}{_selection_text(sel)} succeeded but should fail")


def _check_lists(f: h5py.File, listing: Mapping[str, list[str]]) -> dict[str, list[str]]:
    for group, names in listing.items():
        found = list(f[group])
        _check(found == names, f"{group} lists {found}, expected {names}")
    return {group: list(names) for group, names in listing.items()}


def _check_reads(
    f: h5py.File, specs: Mapping[str, DatasetSpec], reads: Mapping[str, slice | None]
) -> dict[str, str]:
    for path, sel in reads.items():
        spec = specs[path]
        dset = f[path]
        _check(dset.dtype == np.dtype(spec.dtype), f"{path} dtype {dset.dtype}")
        _check(tuple(int(s) for s in dset.shape) == spec.shape, f"{path} shape {dset.shape}")
        expected = spec.values() if sel is None else spec.values()[sel]
        got = dset[()] if sel is None else dset[sel]
        _check(np.array_equal(got, expected), f"{path}{_selection_text(sel)} values differ")
    return {path: _selection_text(sel) for path, sel in reads.items()}


def _file_entry(path: Path, fmt: str, **fields: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "format": fmt,
        "size": path.stat().st_size,
        "opens": True,
        "open_error": None,
        "lists": {},
        "reads": {},
        "errors": {},
    }
    entry.update(fields)
    return entry


def _write_derived(
    final: Path, data: bytes, verify: Callable[[Path], dict[str, Any]]
) -> dict[str, Any]:
    """Write ``data`` to ``final`` through a ``.partial`` file that ``verify`` checks first."""
    with atomic_output(final) as partial:
        partial.write_bytes(data)
        return verify(partial)


# --- bad_base.h5 ------------------------------------------------------------------------------


def _create(f: h5py.File, spec: DatasetSpec, *, write: bool) -> h5py.Dataset:
    kwargs: dict[str, Any] = {"track_times": False}
    if spec.chunks is not None:
        kwargs["chunks"] = spec.chunks
    if spec.gzip is not None:
        kwargs.update(compression="gzip", compression_opts=spec.gzip)
    if spec.fletcher32:
        kwargs["fletcher32"] = True
    if write:
        return f.create_dataset(spec.path, data=spec.values(), dtype=spec.dtype, **kwargs)
    return f.create_dataset(spec.path, shape=spec.shape, dtype=spec.dtype, **kwargs)


def _write_base(path: Path) -> None:
    with h5py.File(path, "w", libver="earliest") as f:
        for group in BASE_LISTING:
            if group != "/":
                f.require_group(group)
        for spec in BASE_DATASETS:
            # The tail datasets get no data yet: contiguous storage is allocated when first
            # written, so writing them last puts their data at the end of the file.
            _create(f, spec, write=spec.path not in TAIL_PATHS)
        f["/g1"].attrs.create("title", np.bytes_(G1_TITLE.encode("ascii")))
        for tail in TAIL_PATHS:
            f[tail][...] = BASE_SPECS[tail].values()


def _contiguous_extent(f: h5py.File, path: str) -> tuple[int, int]:
    dsid = f[path].id
    offset = dsid.get_offset()
    _check(offset is not None, f"{path} has no contiguous storage")
    return int(offset), int(dsid.get_storage_size())


def _verify_base(path: Path) -> dict[str, Any]:
    """Check the format versions and the tail layout; returns the layout facts."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        head = fh.read(48)
    sb_version = head[8]
    _check(head[:8] == HDF5_SIGNATURE, f"{path.name} does not start with the HDF5 signature")
    _check(sb_version == 0, f"{path.name} has superblock version {sb_version}, expected 0")
    eoa_offset = EOA_FIELD_OFFSET[sb_version]
    stored_eoa = int.from_bytes(head[eoa_offset : eoa_offset + 8], "little")
    _check(stored_eoa == size, f"superblock end-of-address {stored_eoa} != file size {size}")
    with h5py.File(path, "r") as f:
        versions: set[int] = {int(h5py.h5o.get_info(f.id).hdr.version)}

        def collect(_name: str, obj: Any) -> None:
            versions.add(int(h5py.h5o.get_info(obj.id).hdr.version))

        f.visititems(collect)
        _check(versions == {1}, f"object header versions {sorted(versions)}, expected only v1")
        lists = _check_lists(f, BASE_LISTING)
        reads = _check_reads(f, BASE_SPECS, dict.fromkeys(BASE_SPECS))
        _check(f["/g1"].attrs["title"] == G1_TITLE.encode("ascii"), "/g1 title attribute")
        partial_offset, partial_bytes = _contiguous_extent(f, "/tail/partial")
        late_offset, late_bytes = _contiguous_extent(f, "/tail/late")
    cut = size * CUT_NUM // CUT_DEN
    _check(
        partial_offset + partial_bytes == late_offset and late_offset + late_bytes == size,
        f"/tail data is not at the end of the file in order (partial at {partial_offset}, "
        f"late at {late_offset}, file size {size})",
    )
    _check(
        partial_offset < cut <= late_offset,
        f"the {CUT_NUM}/{CUT_DEN} cut at {cut} is not inside /tail/partial "
        f"[{partial_offset}, {late_offset})",
    )
    return {
        "size": size,
        "superblock_version": sb_version,
        "eoa_offset": eoa_offset,
        "cut": cut,
        "tail": {
            "/tail/partial": {"offset": partial_offset, "bytes": partial_bytes},
            "/tail/late": {"offset": late_offset, "bytes": late_bytes},
        },
        "lists": lists,
        "reads": reads,
    }


def _verify_truncated(path: Path, layout: Mapping[str, Any]) -> dict[str, Any]:
    with path.open("rb") as fh:
        head = fh.read(48)
    eoa_offset = int(layout["eoa_offset"])
    eoa = int.from_bytes(head[eoa_offset : eoa_offset + 8], "little")
    _check(eoa == layout["cut"] == path.stat().st_size, f"patched end-of-address {eoa}")
    intact = {p: None for p in BASE_SPECS if p not in TAIL_PATHS}
    with h5py.File(path, "r") as f:
        lists = _check_lists(f, BASE_LISTING)
        reads = _check_reads(f, BASE_SPECS, intact)
        errors = {p: _dataset_failure(f, p, "truncated") for p in TAIL_PATHS}
        tail = f["/tail"]
        for p in TAIL_PATHS:  # the object headers lie before the cut and stay readable
            name = p.rsplit("/", 1)[1].encode("ascii")
            _check(int(h5py.h5o.get_info(tail.id, name).type) == h5py.h5o.TYPE_DATASET, p)
    return _file_entry(
        path,
        "hdf5",
        lists=lists,
        reads=reads,
        errors=errors,
        headers_intact=list(TAIL_PATHS),
    )


def _verify_noopen(path: Path) -> dict[str, Any]:
    return _file_entry(path, "hdf5", opens=False, open_error=_open_failure(path, "truncated"))


def _chunk0_garbage_offset(path: Path, dset_path: str) -> dict[str, int]:
    with h5py.File(path, "r") as f:
        info = f[dset_path].id.get_chunk_info(0)
    _check(tuple(info.chunk_offset) == (0,), f"{dset_path}: chunk 0 has offset {info}")
    byte_offset, size = int(info.byte_offset), int(info.size)
    _check(
        size >= CHUNK_GARBAGE_BYTES + 2 * CHUNK_GARBAGE_MARGIN,
        f"{dset_path} chunk 0 stores {size} bytes: too small to hold the garbage inside it",
    )
    return {
        "chunk_index": 0,
        "byte_offset": byte_offset,
        "size": size,
        "garbage_offset": byte_offset + (size - CHUNK_GARBAGE_BYTES) // 2,
        "garbage_bytes": CHUNK_GARBAGE_BYTES,
    }


def _verify_corrupt(path: Path) -> dict[str, Any]:
    first = slice(0, CORRUPT_CHUNK_ROWS)
    rest = slice(CORRUPT_CHUNK_ROWS, CORRUPT_ROWS)
    reads = {p: rest if p in CORRUPTED_CHUNK_PATHS else None for p in BASE_SPECS}
    with h5py.File(path, "r") as f:
        lists = _check_lists(f, BASE_LISTING)
        checked = _check_reads(f, BASE_SPECS, reads)
        errors = {p: _dataset_failure(f, p, "corrupt", first) for p in CORRUPTED_CHUNK_PATHS}
        whole = {p: _dataset_failure(f, p, "corrupt") for p in CORRUPTED_CHUNK_PATHS}
    for p in CORRUPTED_CHUNK_PATHS:
        _check(whole[p]["message"] == errors[p]["message"], f"{p}: full read fails differently")
    return _file_entry(path, "hdf5", lists=lists, reads=checked, errors=errors)


def _victim_header(path: Path) -> dict[str, int]:
    group, name = VICTIM_PATH.rsplit("/", 1)
    with h5py.File(path, "r") as f:
        oinfo = h5py.h5o.get_info(f[group].id, name.encode("ascii"))
    hdr = oinfo.hdr
    total = int(hdr.space.total)
    _check(int(hdr.version) == 1 and int(hdr.nchunks) == 1, f"{VICTIM_PATH} header layout")
    _check(total >= HEADER_GARBAGE_BYTES, f"{VICTIM_PATH} header is only {total} bytes")
    return {
        "address": int(oinfo.addr),
        "header_bytes": total,
        "garbage_bytes": HEADER_GARBAGE_BYTES,
    }


def _verify_corrupt_header(path: Path) -> dict[str, Any]:
    group, name = VICTIM_PATH.rsplit("/", 1)
    with h5py.File(path, "r") as f:
        lists = _check_lists(f, BASE_LISTING)
        reads = _check_reads(f, BASE_SPECS, {p: None for p in BASE_SPECS if p != VICTIM_PATH})
        errors = {VICTIM_PATH: _dataset_failure(f, VICTIM_PATH, "corrupt")}
        _check(name in f[group], f"{VICTIM_PATH} link vanished")
        try:
            h5py.h5o.get_info(f[group].id, name.encode("ascii"))
        except Exception as exc:
            info_error = _failure("info", "corrupt", exc, path=VICTIM_PATH, selection=None)
        else:
            raise AssertionError(f"h5o.get_info({VICTIM_PATH}) succeeded on a broken header")
    return _file_entry(
        path, "hdf5", lists=lists, reads=reads, errors=errors, info_errors={VICTIM_PATH: info_error}
    )


# --- bad_filter.h5 ----------------------------------------------------------------------------


def _write_filter_source(path: Path) -> None:
    with h5py.File(path, "w", libver="earliest") as f:
        for spec in FILTER_DATASETS:
            _create(f, spec, write=True)


def locate_deflate_entry(data: bytes, start: int, stop: int) -> tuple[int, str]:
    """Offset of the only gzip entry of a version-1 filter-pipeline message inside
    ``data[start:stop]`` (the object header); the whole file is searched only if the header
    holds none. Returns ``(offset, where)``."""
    found = [start + m.start() for m in _DEFLATE_ENTRY.finditer(data[start:stop])]
    where = "object header"
    if not found:
        found = [m.start() for m in _DEFLATE_ENTRY.finditer(data)]
        where = "whole file"
    _check(len(found) == 1, f"expected one gzip pipeline entry ({where}), found {len(found)}")
    return found[0], where


def patch_filter(data: bytes, offset: int) -> bytes:
    """``data`` with the gzip entry at ``offset`` turned into filter 32767 'mystery' (same
    length: the name stays 8 bytes with its terminator)."""
    name = UNKNOWN_FILTER_NAME.encode("ascii") + b"\0"
    _check(len(name) == 8, "the replacement filter name must keep the 8-byte slot")
    patched = bytearray(data)
    patched[offset : offset + 2] = struct.pack("<H", UNKNOWN_FILTER_ID)
    patched[offset + 8 : offset + 16] = name
    return bytes(patched)


def _verify_filter(path: Path, flags: int) -> dict[str, Any]:
    specs = {spec.path: spec for spec in FILTER_DATASETS}
    _check(not h5py.h5z.filter_avail(UNKNOWN_FILTER_ID), "filter 32767 is available here")
    with h5py.File(path, "r") as f:
        dset = f["/gz"]
        dcpl = dset.id.get_create_plist()
        _check(int(dcpl.get_nfilters()) == 1, "/gz should have exactly one filter")
        code, got_flags, cd_values, name = dcpl.get_filter(0)
        _check(
            (int(code), int(got_flags), tuple(int(v) for v in cd_values), bytes(name))
            == (UNKNOWN_FILTER_ID, flags, (GZIP_LEVEL,), UNKNOWN_FILTER_NAME.encode("ascii")),
            f"/gz filter after the patch: {(code, got_flags, cd_values, name)}",
        )
        read_error = _dataset_failure(f, "/gz", "missing_filter")
        lists = _check_lists(f, {"/": ["gz", "plain"]})
        reads = _check_reads(f, specs, {"/plain": None})
        # The stored chunks are untouched zlib streams: only the pipeline message was patched.
        expected = specs["/gz"].values()
        for index in range(int(dset.id.get_num_chunks())):
            info = dset.id.get_chunk_info(index)
            mask, raw = dset.id.read_direct_chunk(tuple(int(c) for c in info.chunk_offset))
            start = int(info.chunk_offset[0])
            chunk = expected[start : start + FILTER_CHUNK_ROWS].tobytes()
            _check(int(mask) == 0 and zlib.decompress(raw) == chunk, f"/gz chunk {index} bytes")
    return _file_entry(
        path,
        "hdf5",
        lists=lists,
        reads=reads,
        errors={"/gz": read_error},
        read_error=read_error,
    )


# --- non-HDF5 files ---------------------------------------------------------------------------


def _verify_foreign(path: Path, fmt: str, prefix: bytes, **fields: Any) -> dict[str, Any]:
    data = path.read_bytes()
    _check(data.startswith(prefix), f"{path.name} does not start with {prefix!r}")
    _check(not hdf5_signature_offsets(data), f"{path.name} contains the HDF5 signature")
    if fmt != "hdf4":
        _check(not data.startswith(HDF4_MAGIC), f"{path.name} starts like HDF4")
    if fmt != "netcdf3":
        _check(not data.startswith(b"CDF"), f"{path.name} starts like NetCDF-3")
    if fmt != "mat5":
        _check(not data.startswith(b"MATLAB 5.0 MAT-file"), f"{path.name} starts like MAT v5")
    _check(not h5py.is_hdf5(path), f"h5py.is_hdf5 accepts {path.name}")
    category = "empty" if fmt == "empty" else "not_hdf5"
    return _file_entry(
        path,
        fmt,
        opens=False,
        open_error=_open_failure(path, category),
        magic=data[:8].hex(),
        **fields,
    )


def _make_base(ctx: FixtureContext) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write and check bad_base.h5; returns its info entry and the layout facts."""
    base = ctx.path(BASE_FILE)
    with atomic_output(base) as partial:
        _write_base(partial)
        layout = _verify_base(partial)
    entry = _file_entry(
        base,
        "hdf5",
        lists=layout["lists"],
        reads=layout["reads"],
        superblock_version=layout["superblock_version"],
        object_header_version=1,
        tail=layout["tail"],
    )
    ctx.log(f"{BASE_FILE}: {layout['size']:,} bytes; the cut keeps {layout['cut']:,}")
    return entry, layout


def _make_truncated(
    ctx: FixtureContext, raw: bytes, layout: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    size, cut, eoa_offset = int(layout["size"]), int(layout["cut"]), int(layout["eoa_offset"])
    damage = {"derived_from": BASE_FILE, "original_size": size, "cut_at": cut}
    patched = bytearray(raw[:cut])
    patched[eoa_offset : eoa_offset + 8] = cut.to_bytes(8, "little")
    truncated = _write_derived(
        ctx.path(TRUNCATED_FILE),
        bytes(patched),
        functools.partial(_verify_truncated, layout=layout),
    )
    noopen = _write_derived(ctx.path(NOOPEN_FILE), raw[:cut], _verify_noopen)
    return {
        TRUNCATED_FILE: truncated | damage | {"eoa_offset": eoa_offset, "eoa": cut},
        NOOPEN_FILE: noopen | damage | {"eoa_offset": eoa_offset, "eoa": size},
    }


def _make_corrupt(ctx: FixtureContext, raw: bytes) -> dict[str, Any]:
    base = ctx.path(BASE_FILE)
    rng = ctx.rng(CORRUPT_FILE)
    corrupted = bytearray(raw)
    chunks: dict[str, Any] = {}
    for path in CORRUPTED_CHUNK_PATHS:
        located = _chunk0_garbage_offset(base, path)
        start = located["garbage_offset"]
        corrupted[start : start + CHUNK_GARBAGE_BYTES] = rng.bytes(CHUNK_GARBAGE_BYTES)
        chunks[path] = located | {"filter": "gzip" if BASE_SPECS[path].gzip else "fletcher32"}
    entry = _write_derived(ctx.path(CORRUPT_FILE), bytes(corrupted), _verify_corrupt)
    return entry | {"derived_from": BASE_FILE, "corrupted_chunks": chunks}


def _make_corrupt_header(ctx: FixtureContext, raw: bytes) -> dict[str, Any]:
    header = _victim_header(ctx.path(BASE_FILE))
    garbage = bytearray(ctx.rng(CORRUPT_HEADER_FILE).bytes(HEADER_GARBAGE_BYTES))
    if garbage[0] == 1:  # keep the version byte invalid, so the failure does not hang on the seed
        garbage[0] = 0xFF
    damaged = bytearray(raw)
    address = header["address"]
    damaged[address : address + HEADER_GARBAGE_BYTES] = garbage
    entry = _write_derived(ctx.path(CORRUPT_HEADER_FILE), bytes(damaged), _verify_corrupt_header)
    return entry | {"derived_from": BASE_FILE, "corrupted_header": {"path": VICTIM_PATH, **header}}


def _make_filter(ctx: FixtureContext) -> dict[str, Any]:
    with atomic_output(ctx.path(FILTER_FILE)) as partial:
        _write_filter_source(partial)
        with h5py.File(partial, "r") as f:
            oinfo = h5py.h5o.get_info(f.id, b"gz")
            start, stop = int(oinfo.addr), int(oinfo.addr) + int(oinfo.hdr.space.total)
            flags = int(f["/gz"].id.get_create_plist().get_filter(0)[1])
        source = partial.read_bytes()
        offset, found_in = locate_deflate_entry(source, start, stop)
        partial.write_bytes(patch_filter(source, offset))
        entry = _verify_filter(partial, flags)
    return entry | {
        "filter": {
            "path": "/gz",
            "id": UNKNOWN_FILTER_ID,
            "name": UNKNOWN_FILTER_NAME,
            "original_id": 1,
            "original_name": "deflate",
            "flags": flags,
            "cd_values": [GZIP_LEVEL],
            "entry_offset": offset,
            "found_in": found_in,
            "header": [start, stop],
        },
    }


def _make_foreign(ctx: FixtureContext) -> dict[str, dict[str, Any]]:
    """The files that are not HDF5 at all."""
    netcdf3 = {
        "dimensions": dict([NETCDF3_DIM]),
        "global_attributes": {"title": NETCDF3_TITLE},
        "variables": {
            NETCDF3_VARIABLE: {
                "dims": [NETCDF3_DIM[0]],
                "type": "float",
                "units": NETCDF3_UNITS,
                "values": list(NETCDF3_VALUES),
            }
        },
    }
    foreign: tuple[tuple[str, bytes, str, bytes, dict[str, Any]], ...] = (
        (
            NOT_HDF5_FILE,
            ctx.rng(NOT_HDF5_FILE).bytes(NOT_HDF5_BYTES),
            "unknown",
            b"",
            {"contents": "64 KiB of seeded random bytes"},
        ),
        (
            HDF4_FILE,
            hdf4_bytes(),
            "hdf4",
            HDF4_MAGIC,
            {"version": list(HDF4_LIBRARY_VERSION), "version_text": HDF4_VERSION_TEXT},
        ),
        (
            MATV5_FILE,
            matv5_bytes(),
            "mat5",
            MAT5_TEXT.encode("ascii"),
            {"header_text": MAT5_TEXT, "variables": {MAT5_VARIABLE: list(MAT5_VALUES)}},
        ),
        (NETCDF3_FILE, netcdf3_bytes(), "netcdf3", b"CDF\x01", netcdf3),
        (EMPTY_FILE, b"", "empty", b"", {}),
    )
    entries: dict[str, dict[str, Any]] = {}
    for name, data, fmt, prefix, fields in foreign:
        verify = functools.partial(_verify_foreign, fmt=fmt, prefix=prefix, **fields)
        entries[name] = _write_derived(ctx.path(name), data, verify)
    return entries


def generate(ctx: FixtureContext) -> FixtureResult:
    """bad_*: truncated, corrupted and non-HDF5 files that each fail in one known way."""
    base_entry, layout = _make_base(ctx)
    raw = ctx.path(BASE_FILE).read_bytes()
    files: dict[str, Any] = {BASE_FILE: base_entry}
    files |= _make_truncated(ctx, raw, layout)
    files[CORRUPT_FILE] = _make_corrupt(ctx, raw)
    files[CORRUPT_HEADER_FILE] = _make_corrupt_header(ctx, raw)
    files[FILTER_FILE] = _make_filter(ctx)
    files |= _make_foreign(ctx)
    _check(list(files) == list(FILES), f"produced {list(files)}")
    for name in FILES:
        failures = [
            f"{key}: {failure['type']}"
            for key, failure in [
                ("open", files[name]["open_error"]),
                *files[name]["errors"].items(),
            ]
            if failure is not None
        ]
        ctx.log(f"{name}: {files[name]['size']:,} bytes; fails: {', '.join(failures) or '-'}")

    info: dict[str, Any] = {
        "base": BASE_FILE,
        "libver": "earliest",
        "cut_fraction": CUT_NUM / CUT_DEN,
        "objects": {spec.path: spec.describe() for spec in BASE_DATASETS},
        "attributes": {"/g1": {"title": G1_TITLE}},
        "filter_objects": {spec.path: spec.describe() for spec in FILTER_DATASETS},
        "files": files,
    }
    return FixtureResult(NAME, files=list(FILES), info=info)


if __name__ == "__main__":
    raise SystemExit(main_for(generate))

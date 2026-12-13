"""Tests for ``tinyh5.core.sniff``: format detection by signature (never by extension) and the
user-facing errors for files that are not HDF5.

HDF5 itself searches for its signature at offset 0 and then at 512, 1024, 2048, ... (a user
block must be a power of two of at least 512 bytes); several tests check that h5py agrees with
``sniff_format`` on the same bytes.
"""

from __future__ import annotations

import os
import struct
import sys
import threading
from dataclasses import FrozenInstanceError
from pathlib import Path

import h5py
import numpy as np
import pytest

from tinyh5.core.errors import NotHDF5Error, translate_hdf5_error
from tinyh5.core.sniff import (
    HDF4_SIGNATURE,
    HDF5_SIGNATURE,
    MAT5_PREFIX,
    Detected,
    sniff_format,
    unsupported_error,
)

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="POSIX semantics")
NOT_ROOT = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a non-root user",
)

SIGNATURE_HINT = (
    "TinyH5 looks for the HDF5 signature at the start of the file and at offsets 512, 1024, "
    "2048 and so on."
)
HDF4_HINT = "Convert it to HDF5 with the h4toh5 tool from The HDF Group."
NETCDF3_HINT = "Convert it to NetCDF-4 (which is HDF5) with: nccopy -k nc4 input.nc output.nc"
MAT5_HINT = "Save it from MATLAB with save(filename, '-v7.3'), which writes HDF5."
UNKNOWN = Detected("unknown", "unknown")
NETCDF3_LABELS = {
    1: "NetCDF-3 classic",
    2: "NetCDF-3 64-bit offset",
    5: "NetCDF-3 64-bit data (CDF-5)",
}


# ---------------------------------------------------------------------------------- builders


def _write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def _hdf5(path: Path, userblock: int = 0) -> Path:
    """A small real HDF5 file whose signature sits at ``userblock``."""
    kwargs = {"userblock_size": userblock} if userblock else {}
    with h5py.File(path, "w", **kwargs) as f:
        f["x"] = np.arange(3)
    return path


def _hdf5_bytes(tmp_path: Path) -> bytes:
    return _hdf5(tmp_path / "plain_source.h5").read_bytes()


def _matlab_header(text: str, version: bytes) -> bytes:
    """The 128-byte MAT-file header: 116 bytes of text, an 8-byte subsystem data offset, the
    version and the endian indicator ("IM" when written little-endian)."""
    return text.encode("ascii").ljust(116, b" ") + bytes(8) + version + b"IM"


MAT5_HEADER = _matlab_header(
    "MATLAB 5.0 MAT-file, Platform: GLNXA64, Created on: Sat Oct 31 12:00:00 2026", b"\x00\x01"
)
MAT73_HEADER = _matlab_header(
    "MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Sat Oct 31 12:00:00 2026 "
    "HDF5 schema 1.00 .",
    b"\x00\x02",
)


def _netcdf3_header(version: int) -> bytes:
    """A complete, valid NetCDF-3 file with no dimensions, attributes or variables: magic,
    numrecs, then three ABSENT lists (tag 0 and nelems 0). Big-endian (XDR) throughout; CDF-5
    uses 64-bit counts."""
    count = ">q" if version == 5 else ">i"
    absent = struct.pack(">i", 0) + struct.pack(count, 0)
    return b"CDF" + bytes([version]) + struct.pack(count, 0) + absent * 3


def _hdf4_bytes() -> bytes:
    """HDF4 magic number followed by an empty data-descriptor block (16 slots)."""
    return HDF4_SIGNATURE + struct.pack(">hi", 16, 0) + bytes(16 * 12)


# ---------------------------------------------------------------------------------- constants


def test_signature_constants() -> None:
    assert HDF5_SIGNATURE == b"\x89HDF\r\n\x1a\n"
    assert len(HDF5_SIGNATURE) == 8
    assert HDF4_SIGNATURE == b"\x0e\x03\x13\x01"
    assert MAT5_PREFIX == b"MATLAB 5.0 MAT-file"


def test_detected_is_a_frozen_value() -> None:
    detected = Detected("hdf5", "HDF5", 512)
    assert detected == Detected("hdf5", "HDF5", 512)
    assert Detected("hdf4", "HDF4").userblock is None
    with pytest.raises(FrozenInstanceError):
        detected.userblock = 0  # type: ignore[misc]


# ---------------------------------------------------------------------------------- HDF5


@pytest.mark.parametrize("userblock", [0, 512, 1024, 2048, 4096, 65536])
def test_hdf5_signature_at_each_userblock_size(tmp_path: Path, userblock: int) -> None:
    path = _hdf5(tmp_path / "data.h5", userblock)
    with h5py.File(path, "r") as f:
        assert f.userblock_size == userblock  # h5py agrees on where the file starts
    raw = path.read_bytes()
    assert raw[userblock : userblock + 8] == HDF5_SIGNATURE
    expected = Detected("hdf5", "HDF5", userblock)
    assert sniff_format(path) == expected
    assert sniff_format(str(path)) == expected


@pytest.mark.parametrize("offset", [1, 8, 100, 256, 511, 513, 768, 1000, 1536, 3000, 4097])
def test_signature_off_the_search_grid_is_unknown(tmp_path: Path, offset: int) -> None:
    path = _write(tmp_path / "shifted.h5", bytes(offset) + _hdf5_bytes(tmp_path))
    assert sniff_format(path) == UNKNOWN
    with pytest.raises(OSError, match="file signature not found"):  # HDF5 agrees
        h5py.File(path, "r")


def test_signature_far_into_a_sparse_file(tmp_path: Path) -> None:
    path = tmp_path / "sparse.bin"
    with path.open("wb") as fh:
        fh.seek(1 << 20)
        fh.write(HDF5_SIGNATURE)
        fh.write(bytes(100))
    assert sniff_format(path) == Detected("hdf5", "HDF5", 1 << 20)
    shifted = tmp_path / "sparse_shifted.bin"
    with shifted.open("wb") as fh:
        fh.seek((1 << 20) + 512)
        fh.write(HDF5_SIGNATURE)
    assert sniff_format(shifted) == UNKNOWN


def test_signature_must_fit_in_the_file(tmp_path: Path) -> None:
    block = bytes(512)
    assert sniff_format(_write(tmp_path / "a.bin", block + HDF5_SIGNATURE)) == Detected(
        "hdf5", "HDF5", 512
    )
    assert sniff_format(_write(tmp_path / "b.bin", block + HDF5_SIGNATURE[:7])) == UNKNOWN


def test_the_first_signature_wins(tmp_path: Path) -> None:
    content = HDF5_SIGNATURE + bytes(504) + HDF5_SIGNATURE + bytes(64)
    assert sniff_format(_write(tmp_path / "two.bin", content)) == Detected("hdf5", "HDF5", 0)


def _put_in_userblock(path: Path, prefix: bytes) -> None:
    with path.open("r+b") as fh:
        fh.write(prefix)


def test_mat73_lookalike_is_hdf5_behind_a_512_byte_userblock(tmp_path: Path) -> None:
    path = tmp_path / "run.mat"
    with h5py.File(path, "w", userblock_size=512) as f:
        f["x"] = np.arange(6, dtype="f8").reshape(2, 3)
        f["x"].attrs["MATLAB_class"] = np.bytes_(b"double")
    _put_in_userblock(path, MAT73_HEADER)
    assert path.read_bytes().startswith(b"MATLAB 7.3 MAT-file")
    assert sniff_format(path) == Detected("hdf5", "HDF5", 512)
    with h5py.File(path, "r") as f:  # the text in the user block does not disturb HDF5
        assert f.userblock_size == 512
        assert f["x"].shape == (2, 3)


@pytest.mark.parametrize(
    "prefix",
    [MAT5_HEADER, _hdf4_bytes(), _netcdf3_header(1), b"\x00" * 64, b"\xff" * 512],
    ids=["mat5-header", "hdf4-magic", "netcdf3-magic", "zeros", "full-block"],
)
def test_hdf5_signature_beats_other_magic_numbers_in_the_userblock(
    tmp_path: Path, prefix: bytes
) -> None:
    path = _hdf5(tmp_path / "data.h5", 512)
    _put_in_userblock(path, prefix)
    assert sniff_format(path) == Detected("hdf5", "HDF5", 512)


def test_mat73_header_without_hdf5_is_unknown(tmp_path: Path) -> None:
    # a cut-off v7.3 file: the text says MATLAB but the HDF5 part is missing
    path = _write(tmp_path / "cut.mat", MAT73_HEADER + bytes(384))
    assert sniff_format(path) == UNKNOWN


# ---------------------------------------------------------------------------------- other formats


def test_hdf4(tmp_path: Path) -> None:
    assert sniff_format(_write(tmp_path / "x.hdf", _hdf4_bytes())) == Detected("hdf4", "HDF4")
    assert sniff_format(_write(tmp_path / "magic_only", HDF4_SIGNATURE)) == Detected("hdf4", "HDF4")


@pytest.mark.parametrize("version", [1, 2, 5])
def test_netcdf3_variants(tmp_path: Path, version: int) -> None:
    header = _netcdf3_header(version)
    assert len(header) == (48 if version == 5 else 32)
    path = _write(tmp_path / "x.nc", header)
    assert sniff_format(path) == Detected("netcdf3", NETCDF3_LABELS[version])
    magic_only = _write(tmp_path / "magic_only", b"CDF" + bytes([version]))
    assert sniff_format(magic_only) == Detected("netcdf3", NETCDF3_LABELS[version])


@pytest.mark.parametrize("version", [0, 3, 4, 6, ord("1")])
def test_netcdf_magic_with_an_unknown_version_is_unknown(tmp_path: Path, version: int) -> None:
    path = _write(tmp_path / "x.nc", b"CDF" + bytes([version]) + bytes(28))
    assert sniff_format(path) == UNKNOWN


def test_mat5(tmp_path: Path) -> None:
    # header plus one miMATRIX data element tag (type 14, 0 bytes)
    path = _write(tmp_path / "x.mat", MAT5_HEADER + struct.pack("<ii", 14, 0))
    assert sniff_format(path) == Detected("mat5", "MATLAB v5 MAT-file")
    assert sniff_format(_write(tmp_path / "header_only.mat", MAT5_HEADER)) == Detected(
        "mat5", "MATLAB v5 MAT-file"
    )


def test_empty_file(tmp_path: Path) -> None:
    assert sniff_format(_write(tmp_path / "empty.h5", b"")) == Detected("empty", "empty file")


def test_directory(tmp_path: Path) -> None:
    folder = tmp_path / "data.h5"  # the extension does not matter
    folder.mkdir()
    assert sniff_format(folder) == Detected("directory", "folder")
    assert sniff_format(str(folder) + os.sep) == Detected("directory", "folder")


@POSIX_ONLY
def test_symlinks_are_followed(tmp_path: Path) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    (tmp_path / "to_folder").symlink_to(folder)
    assert sniff_format(tmp_path / "to_folder") == Detected("directory", "folder")
    target = _hdf5(tmp_path / "target.h5", 1024)
    (tmp_path / "to_file.h5").symlink_to(target)
    assert sniff_format(tmp_path / "to_file.h5") == Detected("hdf5", "HDF5", 1024)


def test_random_bytes_are_unknown(tmp_path: Path) -> None:
    path = _write(tmp_path / "noise.h5", np.random.default_rng(20261031).bytes(65536))
    assert sniff_format(path) == UNKNOWN
    with pytest.raises(OSError, match="file signature not found"):
        h5py.File(path, "r")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"\x89", UNKNOWN),
        (b"\x89HDF", UNKNOWN),
        (HDF5_SIGNATURE[:7], UNKNOWN),
        (b"CDF", UNKNOWN),
        (b"\x0e\x03\x13", UNKNOWN),
        (b"MATLAB", UNKNOWN),
        (HDF4_SIGNATURE, Detected("hdf4", "HDF4")),
        (b"CDF\x02", Detected("netcdf3", "NetCDF-3 64-bit offset")),
        (b"CDF\x01\x00\x00\x00", Detected("netcdf3", "NetCDF-3 classic")),
    ],
    ids=[
        "1-byte",
        "4-byte-hdf5",
        "7-byte-hdf5",
        "cdf",
        "3-byte-hdf4",
        "matlab",
        "hdf4",
        "cdf2",
        "cdf1",
    ],
)
def test_files_shorter_than_the_hdf5_signature(
    tmp_path: Path, content: bytes, expected: Detected
) -> None:
    assert len(content) < len(HDF5_SIGNATURE)
    assert sniff_format(_write(tmp_path / "short.bin", content)) == expected


def test_detection_ignores_the_extension(tmp_path: Path) -> None:
    assert sniff_format(_hdf5(tmp_path / "really_hdf5.nc")) == Detected("hdf5", "HDF5", 0)
    assert sniff_format(_hdf5(tmp_path / "really_hdf5.txt", 512)).kind == "hdf5"
    assert sniff_format(_write(tmp_path / "netcdf.h5", _netcdf3_header(1))).kind == "netcdf3"
    assert sniff_format(_write(tmp_path / "matlab.h5", MAT5_HEADER)).kind == "mat5"


# ---------------------------------------------------------------------------------- failures


def test_missing_path_raises_oserror(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as info:
        sniff_format(tmp_path / "missing.h5")
    assert isinstance(info.value, OSError)
    with pytest.raises(OSError):  # noqa: PT011 (any OSError: FileNotFoundError or ENOTDIR)
        sniff_format(_write(tmp_path / "file.h5", b"x") / "inner.h5")


def test_embedded_nul_raises_value_error() -> None:
    with pytest.raises(ValueError, match="null"):
        sniff_format("bad\0name.h5")


@NOT_ROOT
def test_unreadable_file_raises_permission_error(tmp_path: Path) -> None:
    path = _hdf5(tmp_path / "secret.h5")
    path.chmod(0)
    try:
        with pytest.raises(PermissionError):
            sniff_format(path)
    finally:
        path.chmod(0o600)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_fifo_is_reported_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.h5"
    os.mkfifo(fifo)
    result: list[Detected] = []
    reader = threading.Thread(target=lambda: result.append(sniff_format(fifo)), daemon=True)
    reader.start()
    reader.join(10)
    if reader.is_alive():  # opening a FIFO for reading blocks until a writer appears
        with fifo.open("wb"):
            pass
        reader.join(10)
        pytest.fail("sniff_format blocked on a FIFO")
    assert result == [Detected("unknown", "special file")]
    assert str(unsupported_error(fifo, result[0])) == "'pipe.h5' is not an HDF5 file."


# ------------------------------------------------------------------------ unsupported_error


@pytest.mark.parametrize(
    ("filename", "content", "message", "hint"),
    [
        (
            "old.hdf",
            _hdf4_bytes(),
            "'old.hdf' is an HDF4 file. TinyH5 opens HDF5 files only.",
            HDF4_HINT,
        ),
        (
            "classic.nc",
            _netcdf3_header(1),
            "'classic.nc' is a NetCDF-3 classic file. TinyH5 opens HDF5 files only.",
            NETCDF3_HINT,
        ),
        (
            "offset64.nc",
            _netcdf3_header(2),
            "'offset64.nc' is a NetCDF-3 64-bit offset file. TinyH5 opens HDF5 files only.",
            NETCDF3_HINT,
        ),
        (
            "cdf5.nc",
            _netcdf3_header(5),
            "'cdf5.nc' is a NetCDF-3 64-bit data (CDF-5) file. TinyH5 opens HDF5 files only.",
            NETCDF3_HINT,
        ),
        (
            "v5.mat",
            MAT5_HEADER,
            "'v5.mat' is a MATLAB v5 MAT-file. TinyH5 opens HDF5 files only.",
            MAT5_HINT,
        ),
        ("empty.h5", b"", "'empty.h5' is empty (0 bytes).", None),
        ("noise.h5", b"\x00\x01\x02" * 100, "'noise.h5' is not an HDF5 file.", SIGNATURE_HINT),
    ],
    ids=[
        "hdf4",
        "netcdf3-classic",
        "netcdf3-64bit-offset",
        "netcdf3-cdf5",
        "mat5",
        "empty",
        "unknown",
    ],
)
def test_unsupported_error_messages_and_hints(
    tmp_path: Path, filename: str, content: bytes, message: str, hint: str | None
) -> None:
    path = _write(tmp_path / filename, content)
    detected = sniff_format(path)
    err = unsupported_error(path, detected)
    assert type(err) is NotHDF5Error
    assert str(err) == err.user_message == message
    assert err.hint == hint
    assert (err.path, err.detected_format, err.detail) == (str(path), detected.label, "")


def test_unsupported_error_for_a_folder(tmp_path: Path) -> None:
    folder = tmp_path / "results"
    folder.mkdir()
    for spelling in (folder, str(folder), str(folder) + os.sep):
        err = unsupported_error(spelling, sniff_format(spelling))
        assert str(err) == "'results' is a folder, not a file."
        assert (err.detected_format, err.hint) == ("folder", None)
        assert err.path == os.fspath(spelling)


def test_unsupported_error_names_only_the_file() -> None:
    nested = os.path.join("some", "deep", "dir", "x.nc")
    err = unsupported_error(nested, Detected("netcdf3", "NetCDF-3 classic"))
    assert str(err) == "'x.nc' is a NetCDF-3 classic file. TinyH5 opens HDF5 files only."
    assert err.path == nested
    root = os.path.abspath(os.sep)
    assert str(unsupported_error(root, Detected("directory", "folder"))) == (
        f"'{root}' is a folder, not a file."
    )


def test_unknown_files_get_the_same_hint_from_sniff_and_from_hdf5(tmp_path: Path) -> None:
    """A file can be rejected by sniff_format or, if it changes in between, by HDF5 itself; the
    user sees the same explanation either way."""
    path = _write(tmp_path / "noise.bin", np.random.default_rng(5).bytes(4096))
    from_sniff = unsupported_error(path, sniff_format(path))
    try:
        h5py.File(path, "r")
    except OSError as exc:
        from_hdf5 = translate_hdf5_error(exc, path="/", file_path=str(path))
    else:
        pytest.fail("h5py opened random bytes")
    assert type(from_hdf5) is NotHDF5Error
    assert (from_sniff.hint, str(from_sniff)) == (from_hdf5.hint, str(from_hdf5))
    assert from_sniff.hint == SIGNATURE_HINT

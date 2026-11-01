"""File-format detection by signature, never by extension.

HDF5 files may start with a user block, so the signature is searched at offsets 0, 512, 1024,
2048, ... exactly as the HDF5 library does (MATLAB v7.3 files are HDF5 behind a 512-byte user
block). HDF4, MATLAB v5 and NetCDF-3 files are recognised so the user gets a specific message.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from typing import Final, Literal

from tinyh5.core.errors import NotHDF5Error

HDF5_SIGNATURE: Final = b"\x89HDF\r\n\x1a\n"
HDF4_SIGNATURE: Final = b"\x0e\x03\x13\x01"
MAT5_PREFIX: Final = b"MATLAB 5.0 MAT-file"

FormatKind = Literal["hdf5", "hdf4", "mat5", "netcdf3", "empty", "directory", "unknown"]

_NETCDF3_LABELS: Final = {
    1: "NetCDF-3 classic",
    2: "NetCDF-3 64-bit offset",
    5: "NetCDF-3 64-bit data (CDF-5)",
}


@dataclass(frozen=True, slots=True)
class Detected:
    kind: FormatKind
    label: str
    #: Offset of the HDF5 signature (the user-block size) for HDF5 files, else ``None``.
    userblock: int | None = None


def sniff_format(path: str | os.PathLike[str]) -> Detected:
    """Identify the format of ``path`` from its bytes. ``OSError`` from opening propagates."""
    p = os.fspath(path)
    mode = os.stat(p).st_mode
    if stat.S_ISDIR(mode):
        return Detected("directory", "folder")
    if not stat.S_ISREG(mode):
        # FIFOs, sockets and devices: open() on a FIFO blocks until a writer appears.
        return Detected("unknown", "special file")
    with open(p, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size == 0:
            return Detected("empty", "empty file")
        offset = 0
        while offset + len(HDF5_SIGNATURE) <= size:
            fh.seek(offset)
            if fh.read(len(HDF5_SIGNATURE)) == HDF5_SIGNATURE:
                return Detected("hdf5", "HDF5", offset)
            offset = 512 if offset == 0 else offset * 2
        fh.seek(0)
        head = fh.read(128)
    if head.startswith(HDF4_SIGNATURE):
        return Detected("hdf4", "HDF4")
    if head[:3] == b"CDF" and len(head) >= 4 and head[3] in _NETCDF3_LABELS:
        return Detected("netcdf3", _NETCDF3_LABELS[head[3]])
    if head.startswith(MAT5_PREFIX):
        return Detected("mat5", "MATLAB v5 MAT-file")
    return Detected("unknown", "unknown")


_HINTS: Final[dict[str, str]] = {
    "hdf4": "Convert it to HDF5 with the h4toh5 tool from The HDF Group.",
    "netcdf3": "Convert it to NetCDF-4 (which is HDF5) with: nccopy -k nc4 input.nc output.nc",
    "mat5": "Save it from MATLAB with save(filename, '-v7.3'), which writes HDF5.",
    "unknown": "TinyH5 looks for the HDF5 signature at the start of the file and at offsets "
    "512, 1024, 2048 and so on.",
}


def unsupported_error(path: str | os.PathLike[str], detected: Detected) -> NotHDF5Error:
    """The user-facing error for a file that is not HDF5."""
    p = os.fspath(path)
    name = os.path.basename(p.rstrip("/\\")) or p
    if detected.kind == "empty":
        message = f"'{name}' is empty (0 bytes)."
    elif detected.kind == "directory":
        message = f"'{name}' is a folder, not a file."
    elif detected.kind == "unknown":
        message = f"'{name}' is not an HDF5 file."
    else:
        noun = detected.label if detected.label.endswith("file") else f"{detected.label} file"
        article = "an" if detected.label.startswith("HDF") else "a"
        message = f"'{name}' is {article} {noun}. TinyH5 opens HDF5 files only."
    return NotHDF5Error(p, detected.label, user_message=message, hint=_HINTS.get(detected.kind))

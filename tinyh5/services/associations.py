"""The file types TinyH5 registers with the desktop (Milestone 6 contract, section 6; Qt-free).

One table drives every platform's registration: the macOS ``CFBundleDocumentTypes`` and imported
UTIs (``ship.meta.info_plist``), the Windows ProgIDs and ``OpenWithProgids`` of the Inno Setup
script, and the Linux ``.desktop`` ``MimeType`` with its shared-mime-info package.

Only the rows of rank ``"Default"`` (``.h5``, ``.hdf5``, ``.he5``: HDF5 by convention) may be
declared TinyH5's default; every other extension can also hold a file TinyH5 cannot open
(NetCDF-3, HDF4, MAT v5), so it is "Open With" only (rule 86).

The module imports only the standard library and nothing of ``tinyh5``: the stdlib-only ship
tools load it by file path as ``_tinyh5_associations`` (rule 80).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "APP_ID",
    "DATA_PROGID",
    "FILE_TYPES",
    "HDF5_PROGID",
    "LINUX_MIME_TYPES",
    "PROGID_NAMES",
    "FileType",
    "all_extensions",
    "default_extensions",
]

#: Application id: the macOS bundle identifier and the Linux desktop id and icon name.
APP_ID: Final = "org.tinyh5.TinyH5"
#: The Windows ProgID of the types TinyH5 may be the default for.
HDF5_PROGID: Final = "TinyH5.HDF5File"
#: The Windows ProgID of the "Open With" types.
DATA_PROGID: Final = "TinyH5.DataFile"
#: Each ProgID's display name (contract 5.4).
PROGID_NAMES: Final[dict[str, str]] = {
    HDF5_PROGID: "HDF5 file",
    DATA_PROGID: "Scientific data file (TinyH5)",
}


@dataclass(frozen=True, slots=True)
class FileType:
    """One registered file type (a row of the contract's table 6.1)."""

    key: str
    #: The type's name on every platform (macOS document type and UTI description).
    description: str
    #: Lower case, each with its leading dot.
    extensions: tuple[str, ...]
    #: The imported Uniform Type Identifier (macOS).
    uti: str
    #: The MIME name put into the UTI's tag specification, or None.
    mime: str | None
    rank: Literal["Default", "Alternate"]
    progid: str


FILE_TYPES: Final[tuple[FileType, ...]] = (
    FileType(
        key="hdf5",
        description="HDF5 file",
        extensions=(".h5", ".hdf5", ".he5"),
        uti="org.hdfgroup.hdf5",
        mime="application/x-hdf5",
        rank="Default",
        progid=HDF5_PROGID,
    ),
    FileType(
        key="hdf",
        description="HDF file (HDF5 or HDF4)",
        extensions=(".hdf",),
        uti="org.hdfgroup.hdf",
        mime="application/x-hdf",
        rank="Alternate",
        progid=DATA_PROGID,
    ),
    FileType(
        key="netcdf",
        description="NetCDF file",
        extensions=(".nc", ".nc4"),
        uti="edu.ucar.unidata.netcdf",
        mime="application/x-netcdf",
        rank="Alternate",
        progid=DATA_PROGID,
    ),
    FileType(
        key="mat",
        description="MATLAB data file",
        extensions=(".mat",),
        uti="com.mathworks.matlab.mat",
        mime=None,
        rank="Alternate",
        progid=DATA_PROGID,
    ),
    FileType(
        key="anndata",
        description="AnnData file",
        extensions=(".h5ad",),
        uti="org.scverse.anndata.h5ad",
        mime=None,
        rank="Alternate",
        progid=DATA_PROGID,
    ),
)

#: The MIME types the Linux desktop entry lists (``MimeType=``, contract 6.4).
LINUX_MIME_TYPES: Final = ("application/x-hdf", "application/x-hdf5", "application/x-netcdf")


def default_extensions() -> tuple[str, ...]:
    """The extensions TinyH5 may be declared the default for (rank ``"Default"`` rows)."""
    return tuple(ext for ft in FILE_TYPES if ft.rank == "Default" for ext in ft.extensions)


def all_extensions() -> tuple[str, ...]:
    """Every registered extension, in table order."""
    return tuple(ext for ft in FILE_TYPES for ext in ft.extensions)

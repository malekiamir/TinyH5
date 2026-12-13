"""Core layer: pure Python, no Qt, fully unit-testable.

Everything that touches HDF5 lives here. Dataset *values* are read by exactly one module,
``tinyh5.core.slicer``; every other module reads metadata only. See ``docs/ARCHITECTURE.md``.
"""

# Importing hdf5plugin registers Blosc, Blosc2, Zstd, LZ4, Bitshuffle, BZip2, Zfp, SZ, SZ3,
# Sperr, FCIDECOMP and HTJ2K with the HDF5 library that h5py uses.
import hdf5plugin  # noqa: F401

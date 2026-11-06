"""Small helpers shared by the core layer: byte and count formatting, exact integer math,
memory measurement of numpy arrays that hold Python objects and of Python object graphs, the
process's open-file limit, and the versions of the libraries TinyH5 runs on."""

from __future__ import annotations

import contextlib
import enum
import importlib
import importlib.metadata
import os
import platform
import sys
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any, Final

import h5py
import numpy as np

if sys.platform != "win32":
    import resource

KiB: Final = 1 << 10
MiB: Final = 1 << 20
GiB: Final = 1 << 30
TiB: Final = 1 << 40

_UNITS: Final = ("B", "KB", "MB", "GB", "TB", "PB", "EB")

#: Approximate size of a Python object referenced from an object array when its exact size is
#: unknown (an h5py Reference, a small int, ...).
OBJECT_OVERHEAD: Final = 56
#: Approximate size of an ndarray header (used for vlen sequence elements).
NDARRAY_OVERHEAD: Final = 112
#: Soft limit on open files that :func:`raise_open_file_limit` asks for: macOS's per-process
#: maximum (``OPEN_MAX``; ``kern.maxfilesperproc`` is 10240 on the development Mac). Apps
#: started from Finder get launchd's soft limit of 256 (``launchctl limit maxfiles``), and every
#: source file a virtual dataset reads takes one descriptor.
OPEN_FILES_WANTED: Final = 10240
#: Folders listing this process's open file descriptors (Linux, then macOS and the BSDs).
_FD_FOLDERS: Final = ("/proc/self/fd", "/dev/fd")


def fmt_bytes(n: int) -> str:
    """Format a byte count with binary multiples.

    ``0`` gives ``"0 B"``, ``1536`` gives ``"1.5 KB"``, ``512 MiB`` gives ``"512 MB"`` and
    ``2 GiB`` gives ``"2.0 GB"``: values of 100 or more in their unit are shown as integers,
    smaller ones with one decimal.
    """
    n = int(n)
    if n < 0:
        return "-" + fmt_bytes(-n)
    if n < 1024:
        return f"{n} B"
    # The unit comes from the bit length and the scaling is int / int (correctly rounded), never
    # float(n), which raises OverflowError beyond 2**1024 (the logical size of a 32-dimensional
    # dataspace can be far larger).
    top = len(_UNITS) - 1
    unit = min((n.bit_length() - 1) // 10, top)
    try:
        value = n / (1 << (10 * unit))
    except OverflowError:  # more than about 1e290 EB: whole exabytes, exact
        return f"{n >> (10 * top)} {_UNITS[top]}"
    if value >= 99.95:
        rounded = round(value)
        if rounded >= 1024 and unit < len(_UNITS) - 1:
            return f"{rounded / 1024:.1f} {_UNITS[unit + 1]}"
        return f"{rounded} {_UNITS[unit]}"
    return f"{value:.1f} {_UNITS[unit]}"


def fmt_count(n: int) -> str:
    """Compact count for badges: exact below 10,000, otherwise ``1.2e9`` style."""
    n = int(n)
    if abs(n) < 10_000:
        return str(n)
    # Decimal rounds the exact integer: float formatting overflows beyond 2**1024 and
    # double-rounds above 2**53 (99_499_999_999_999_999 would show as 1.0e17).
    mantissa, exponent = f"{Decimal(n):.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fmt_shape(shape: Sequence[int] | None) -> str:
    """``(4096, 4096, 300)`` gives ``"4096×4096×300"``; ``()`` gives ``"scalar"``; ``None``
    (a null dataspace) gives ``"empty"``."""
    if shape is None:
        return "empty"
    if len(shape) == 0:
        return "scalar"
    return "×".join(str(int(s)) for s in shape)


def iprod(values: Iterable[int]) -> int:
    """Exact product as a Python int (1 for an empty iterable). Never overflows."""
    result = 1
    for v in values:
        result *= int(v)
    return result


def ceil_div(a: int, b: int) -> int:
    """Ceiling of ``a / b`` for integers, with ``b > 0``."""
    if b <= 0:
        raise ValueError(f"ceil_div divisor must be positive, got {b}")
    return -(-a // b)


def clamp(value: int, lo: int, hi: int) -> int:
    """Clamp an integer into ``[lo, hi]``."""
    if lo > hi:
        raise ValueError(f"clamp bounds are inverted: {lo} > {hi}")
    return lo if value < lo else hi if value > hi else value


def is_prime(n: int) -> bool:
    """Deterministic trial-division primality test (inputs here stay below 2**31)."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def next_prime(n: int) -> int:
    """Smallest prime ``>= n``."""
    candidate = max(2, n)
    while not is_prime(candidate):
        candidate += 1
    return candidate


def _object_size(x: object) -> int:
    if x is None:
        return 0
    if isinstance(x, (bytes, str, bytearray)):
        return sys.getsizeof(x)
    if isinstance(x, np.ndarray):
        return int(x.nbytes) + NDARRAY_OVERHEAD
    return OBJECT_OVERHEAD


def _object_payload(arr: np.ndarray[Any, Any], sample_limit: int) -> int:
    dt = arr.dtype
    if dt.names:
        total = 0
        for name in dt.names:
            field_dtype = dt.fields[name][0] if dt.fields else dt
            if field_dtype.hasobject:
                total += _object_payload(arr[name], sample_limit)
        return total
    if not dt.hasobject:
        return 0
    # ``arr.flat`` walks the array in C order without copying it; ``reshape(-1)`` copies every
    # pointer of a non-contiguous view (a 2-D field of a structured block, a transpose): measured
    # 68.7 MiB transient for a 3000x3000 transposed object array.
    n = int(arr.size)
    if n == 0:
        return 0
    if n <= sample_limit:
        return sum(_object_size(x) for x in arr.flat)
    step = ceil_div(n, sample_limit)
    sample = arr.flat[::step]  # copies only the sampled pointers
    measured = sum(_object_size(x) for x in sample)
    return (measured * n) // int(sample.size)


def measure_object_bytes(arr: np.ndarray[Any, Any], *, sample_limit: int = 65_536) -> int:
    """Approximate memory held by ``arr``: its buffer plus every Python object it references.

    Numeric arrays return ``arr.nbytes``. For object dtypes (vlen strings, vlen sequences,
    references), and compound dtypes containing them, the referenced objects are measured
    exactly when there are at most ``sample_limit`` of them, otherwise a strided sample is
    extrapolated so the cost of measuring stays bounded. Shared objects are counted once per
    reference, which errs on the safe side.
    """
    return int(arr.nbytes) + _object_payload(arr, sample_limit)


_ATOMS: Final = (str, bytes, bytearray, int, float, complex)


def measure_graph_bytes(root: object, *, skip: Iterable[object] = ()) -> int:
    """Approximate memory held by ``root`` and everything it references, each object counted
    once: containers and mappings, strings and numbers, objects with ``__slots__`` or a
    ``__dict__``, NumPy dtypes (with their fields and metadata), arrays and scalars.

    Shared objects are not counted: classes, enum members, ``None``, NumPy's builtin dtypes and
    the objects in ``skip``, nor anything reached only through them. Measured against
    tracemalloc on NodeInfo snapshots (macOS arm64, CPython 3.12): 0.62-1.46x for snapshots of
    1-12 KB, 1.04-1.05x for compounds of 2,000 and 2,340 fields (1.5 and 1.8 MB, walked in 14
    and 17 ms).
    """
    seen = {id(obj) for obj in skip}
    # Every visited object stays alive until the walk ends, so no id in ``seen`` is reused:
    # attribute reads can return a new object each time (NumPy's ``dtype.metadata`` and
    # ``dtype.fields`` give a new mappingproxy per access), and a freed one's address taken by
    # a later object (another proxy, a ``__dict__`` that ``vars()`` creates) made the walk skip
    # that object and everything only it reaches.
    keep: list[object] = []
    stack: list[object] = [root]
    total = 0
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen or isinstance(obj, (type, enum.Enum)):
            continue
        seen.add(id(obj))
        keep.append(obj)
        if isinstance(obj, np.dtype):
            if obj.isbuiltin == 1:
                continue
            total += sys.getsizeof(obj)
            if obj.names is not None and obj.fields is not None:
                fields = obj.fields  # a view of the dtype's own dict: its tuples persist
                keep.append(fields)
                total += sys.getsizeof({}) + 72 * len(obj.names)  # that dict's table
                stack.append(obj.names)
                stack.extend(fields.values())
            if obj.subdtype is not None:
                stack.append(obj.subdtype[0])
            metadata = obj.metadata
            if metadata is not None:
                stack.append(metadata)
            continue
        if isinstance(obj, np.ndarray):
            total += measure_object_bytes(obj) + NDARRAY_OVERHEAD
            continue
        total += sys.getsizeof(obj)
        if isinstance(obj, np.generic):  # a NumPy scalar refers to its dtype
            stack.append(obj.dtype)
            continue
        if isinstance(obj, _ATOMS):
            continue
        if isinstance(obj, Mapping):
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif isinstance(obj, (tuple, list, set, frozenset)):
            stack.extend(obj)
        else:
            for cls in type(obj).__mro__:
                slots = cls.__dict__.get("__slots__", ())
                names = (slots,) if isinstance(slots, str) else slots
                stack.extend(
                    getattr(obj, name, None)
                    for name in names
                    if name not in ("__weakref__", "__dict__")
                )
            if hasattr(obj, "__dict__"):
                stack.append(vars(obj))
    return total


def open_file_limit() -> int | None:
    """The soft limit on open file descriptors; ``None`` when there is none to respect (Windows,
    where HDF5's C runtime allows 8192 open files, or an unlimited soft limit)."""
    if sys.platform == "win32":
        return None
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    return None if soft == resource.RLIM_INFINITY else int(soft)


def open_file_count() -> int | None:
    """File descriptors this process has open (the listing's own descriptor included), or
    ``None`` where they cannot be listed (Windows). Takes about 12 µs with few files open."""
    for folder in _FD_FOLDERS:
        try:
            return len(os.listdir(folder))
        except OSError:
            continue
    return None


def raise_open_file_limit(wanted: int = OPEN_FILES_WANTED) -> int | None:
    """Raise the soft limit on open files to ``wanted``, or to the hard limit if that is lower;
    never lower it. Returns the soft limit in force afterwards (``None`` as for
    :func:`open_file_limit`); a refused raise leaves the limit as it was."""
    if sys.platform == "win32":
        return None
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = wanted if hard == resource.RLIM_INFINITY else min(wanted, int(hard))
    if soft != resource.RLIM_INFINITY and int(soft) < target:
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    return open_file_limit()


#: What :func:`library_versions` reports for a library that cannot be imported.
NOT_INSTALLED: Final = "not installed"


def _optional_version(module_name: str) -> str:
    """Version of an optional library, or :data:`NOT_INSTALLED` if it cannot be imported."""
    try:
        module = importlib.import_module(module_name)
    except Exception:  # absent, or broken in a way only its import reveals
        return NOT_INSTALLED
    version = getattr(module, "version", None) or getattr(module, "__version__", None)
    if isinstance(version, str):
        return version
    try:
        return importlib.metadata.version(module_name)
    except importlib.metadata.PackageNotFoundError:
        return NOT_INSTALLED


def library_versions() -> dict[str, str]:
    """Versions for the About dialog and "Copy Details": ``python``, ``numpy``, ``h5py``,
    ``hdf5`` (the library h5py is built with), ``hdf5plugin`` (:data:`NOT_INSTALLED` if it
    cannot be imported) and ``platform``, in that order. Any thread."""
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "h5py": str(h5py.version.version),
        "hdf5": str(h5py.version.hdf5_version),
        "hdf5plugin": _optional_version("hdf5plugin"),
        "platform": platform.platform(),
    }

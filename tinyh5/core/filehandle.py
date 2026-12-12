"""HDF5 files on disk: identity, read-only opening with lock and SWMR fallbacks, liveness, and a
pool of open datasets, each with its own chunk cache charged to the memory budget.

Every handle open on one :class:`MemoryBudget` shares its ``hdf5_caches`` account. Each file
reserves what its metadata cache may hold now, and each pooled dataset its chunk cache (or, for
a virtual dataset, its source files). Chunk caches and source files are reserved only when they
fit: the least recently used pooled dataset in any file is closed first to make room, and a
chunk cache that still does not fit is made smaller, down to none. So opening more files never
uses up the budget that reads need.

Facts measured on HDF5 2.0.0 (h5py 3.16, macOS arm64) that shape this module
(``tests/core/test_filehandle.py`` reproduces the open behaviour with real writer processes):

* A program holding the file open for writing without SWMR keeps an exclusive lock: a plain
  read-only open fails with ``unable to lock file`` (``BlockingIOError``, errno EAGAIN), and so
  does ``swmr=True``. ``locking=False`` then opens superblock v0 and v2 files. A crashed writer
  leaves no lock, and v0/v2 files open normally (v2 keeps flag 0x01, which HDF5 ignores there).
* Superblock v3 files also carry consistency flags (byte ``userblock + 11``: 0x01 open for write,
  0x04 open for SWMR write). HDF5 checks them independently of locks: while only 0x01 is set (a
  live non-SWMR writer, or one that crashed) a non-SWMR open fails with ``file is already open
  for write`` and ``swmr=True`` with ``file is not already open for SWMR writing``, with or
  without locking. Such a file cannot be opened read-only until the flag is cleared (h5clear).
* An SWMR writer drops its lock after ``start_swmr_write`` and sets 0x05: a plain open fails with
  ``file is already open for write`` (no lock error is ever seen) while ``swmr=True`` succeeds,
  with or without locking. A crashed SWMR writer leaves 0x05 behind and ``swmr=True`` still
  opens the file. The flags are therefore read before opening, and such files open directly in
  SWMR mode.
* On Windows HDF5 locks with ``LockFileEx`` over the whole file, and Windows byte-range locks
  are mandatory: while a reader holds its shared lock every write of another process fails
  (the SWMR writer of ``tests/core/test_filehandle.py`` died at its first append on the CI's
  Windows runner, and a plain append to an open file raised ``PermissionError``). An SWMR read
  therefore never uses HDF5's locking on Windows (:func:`_attempt_plan`); it would stop the
  very writer it is meant to follow.
* In SWMR-read mode an object whose header is already in the metadata cache (opened before,
  even if closed since) keeps reporting its old extent after the writer appends; only objects
  opened for the first time see the new one. ``DatasetID.refresh()`` updates one dataset but
  reopens it with HDF5's default access properties (an 8 MiB / 8191-slot chunk cache, no
  prefixes). :meth:`LocalH5File.refresh` therefore reopens the file (0.07 ms for a small file),
  and :meth:`DatasetPool.refresh_all` reopens each refreshed dataset with its own dapl.
* HDF5 refuses to open a dataset that is already open with a different external-file prefix
  (``new external file prefix does not match ...``), in either order and for every layout. With
  the default prefix, relative external raw-file names resolve against the working directory (a
  same-named file there was read instead of the real one); ``${ORIGIN}`` resolves them next to
  the HDF5 file and leaves absolute names alone. So only datasets with external raw storage get
  the ``${ORIGIN}`` efile prefix, :meth:`LocalH5File.h5` closes them before handing the file to
  metadata code, and the pool refuses to read one that is open elsewhere without the prefix.
  The virtual-dataset prefix causes no such conflict.
* The sources of a virtual dataset inherit its dapl's chunk cache: after reading 7 sources of a
  VDS with 2 MiB gzip chunks, 20.0 MiB stayed resident with the file-level cache and 5.8 MiB
  (per-source file overhead) with a 0-byte cache (:data:`VIRTUAL_RDCC`). HDF5 opens every
  source file a read touches and keeps it open until the virtual dataset is closed: a strided
  read through all 100 sources of a VDS left RSS 59.6 MiB higher (610 KiB per source;
  :data:`~tinyh5.core.cost.SOURCE_FILE_OVERHEAD`) while the VDS stayed pooled, and each open
  source holds a file descriptor. The Slicer therefore never reads a virtual dataset through
  the pool: it opens one itself (with :data:`VIRTUAL_RDCC` and the ``${ORIGIN}`` prefix) and
  closes it after each read and between groups of source files. :meth:`DatasetPool.get` still
  pools a virtual dataset for callers that need it open (0-byte cache,
  :data:`~tinyh5.core.cost.SOURCE_FILE_OVERHEAD` reserved per source file it names); reading
  through it keeps every source it touched open until the pool closes it.
* HDF5 2.0's adaptive metadata cache starts at 2 MiB per file and grows up to its configured
  maximum (32 MiB); a large entry makes it grow at once (listing the first page of a group of
  200,000 links took it from 2 MiB to 7.2 MiB). Reserving the 32 MiB maximum for every open
  file let eight small files fill a 256 MB budget and refuse an 8-byte read, so each file
  reserves what its cache holds now (see :func:`_metadata_cache_bytes`), plus
  :data:`FILE_OVERHEAD`, measured again whenever the file is used.
* The cache costs more memory than it reports once it holds large entries: the first page of
  the 2,000,004-link old-style group (a 44 MiB local heap, ``get_mdc_size`` cur 44.0 MiB)
  raised RSS by 88 MB at every cap from 32 to 128 MiB, and freed metadata memory was not
  returned (RSS stayed up after eviction). The reservation therefore counts the bytes cached
  above the 2 MiB starting size twice (86.5-90.5 MB for that heap). A heap larger than the cap
  is reloaded for every object looked up through its group (28-30 ms per child at 32 MiB,
  0.07-0.3 ms at 48 MiB or more), so the services raise a file's cap with
  :meth:`LocalH5File.raise_metadata_cache` (up to :data:`MDC_CEILING`, HDF5's own limit) when
  an entry outgrows it.
* A chunk cache costs more than its chunks: HDF5 keeps an entry record per cached chunk and a
  table of slots (:func:`rdcc_footprint`). With 40,000 cached 8-byte chunks and 100,003 slots,
  RSS stayed 15.6 MiB above a 0-byte cache, where 4 MiB had been reserved.
* A chunk larger than the ``hdf5_caches`` account bypasses its dataset's cache, so a read that
  cuts it into several blocks decodes it once per block (a 128 MiB gzip chunk: about 100 ms
  each). While the user holds an approved temporary budget raise for such a dataset,
  :meth:`DatasetPool.get` with a ``cache_allowance`` that covers one chunk reopens it with a
  one-chunk cache, reserved beyond the budget (``force``): later blocks of the chunk then read
  from that cache (0.73 ms for the 128 MiB chunk's next columns). It stays until
  :meth:`LocalH5File.release_raised_cache`, a refresh or a close; an eviction closes it too.
"""

from __future__ import annotations

import errno as errno_mod
import functools
import hashlib
import itertools
import logging
import ntpath
import operator
import os
import sys
import threading
import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Final, Self, SupportsIndex

import h5py

from tinyh5.core.budget import HDF5_CACHES, BudgetLease, BudgetSnapshot, MemoryBudget
from tinyh5.core.cost import SOURCE_FILE_OVERHEAD
from tinyh5.core.errors import (
    BudgetExceededError,
    FileGoneError,
    FileOpenError,
    NotADatasetError,
    TinyH5Error,
    describe_exception,
    translate_hdf5_error,
)
from tinyh5.core.selection import BLOCK_TARGET_BYTES
from tinyh5.core.sniff import Detected, sniff_format, unsupported_error
from tinyh5.core.util import (
    KiB,
    MiB,
    ceil_div,
    clamp,
    fmt_bytes,
    iprod,
    next_prime,
    open_file_limit,
    raise_open_file_limit,
)

log = logging.getLogger(__name__)

#: File-level chunk cache (``rdcc_*`` of ``h5py.File``). It only applies to datasets opened
#: outside the pool, which metadata code never reads, so it stays empty in practice.
FILE_RDCC_NBYTES: Final = 4 * MiB
FILE_RDCC_NSLOTS: Final = 4099  # prime
FILE_RDCC_W0: Final = 0.75
#: Largest metadata cache HDF5 may keep for one open file: HDF5 2.0's default maximum
#: (``get_mdc_config().max_size``), which open() also enforces.
MDC_MAX_SIZE: Final = 32 * MiB
#: Largest metadata-cache maximum HDF5 2.0 accepts: ``set_mdc_config`` refuses 134,217,729
#: bytes ("max_size too big"). The local heap of an old-style group outgrows it at link
#: 5,767,168 (``docs/PERFORMANCE.md``).
MDC_CEILING: Final = 128 * MiB
#: Room left above an entry larger than the cap when :meth:`LocalH5File.raise_metadata_cache`
#: is asked to keep it (the services round ``cur_size + MDC_HEADROOM`` up to 4 MiB: 48 MiB for
#: the 44 MiB heap of the 2,000,004-link group).
MDC_HEADROOM: Final = 4 * MiB
#: Metadata cap of the background worker's handles. Counting the 2,000,004-link group in a
#: fresh process: 345 ms and +4.5 MB RSS at 1 MiB, 351 ms and +14.5 MB at 4 MiB, 365 ms and
#: +28 MB at 8 MiB, 375 ms and +108 MB at 32 MiB.
WORKER_MDC_MAX: Final = 4 * MiB
#: Extra bytes each worker handle reserves (``metadata_slack``): B-tree nodes cost about 3.4x
#: their nominal size in RSS, so a 4 MiB cache full of them holds about 14 MB.
WORKER_MDC_SLACK: Final = 10 * MiB
#: Smallest maximum HDF5 accepts: 512 bytes fails with "min_size too small", 1 KiB works.
_MDC_SMALLEST_MAX: Final = 1 * KiB
#: Size HDF5 2.0's adaptive metadata cache starts at (``get_mdc_config().initial_size``),
#: reserved before a file is opened and corrected from ``get_mdc_size()`` once it is.
MDC_INITIAL_SIZE: Final = 2 * MiB
#: Memory an open file holds besides its metadata-cache entries: the cache's hash table alone
#: is 64 Ki pointers (512 KiB). Measured: opening 40 small files added 17.5 MiB of RSS (448 KiB
#: per file).
FILE_OVERHEAD: Final = 512 * KiB
#: Datasets one file keeps open for reading; a pooled dataset's chunk cache is at most
#: ``limit(hdf5_caches) // MAX_OPEN_DATASETS`` (one larger chunk excepted). Measured
#: (``scripts/measure_m1.py``, "Chunk caches and the dataset pool"): 100×20 viewports without the
#: block cache over 15 small-chunk datasets in turn took 0.33-0.38 ms per read with a pool of 4
#: or 8 (each read reopens its dataset and decodes its chunks again) and 0.13 ms with 16, but
#: only where ``hdf5_caches`` holds all 15 caches (budget 1 GiB, or 256 MB with caches capped at
#: a sixteenth); at 256 MB with caches capped at an eighth a pool of 16 still took 0.37 ms. A
#: whole 8 MiB gzip chunk read in 10.1 ms (0.65 ms again) with every pool size.
MAX_OPEN_DATASETS: Final = 8

#: Pooled chunk caches: preemption weight, the cache used when a chunk exceeds the per-dataset
#: cap (HDF5 then bypasses its cache for that chunk), and the hash-table size range (primes).
#: Measured one at a time (``scripts/measure_m1.py``, budget 256 MB): ``RDCC_W0`` 0, 0.5 and 1,
#: ``RDCC_SLOTS_PER_CHUNK`` 1, 10 and 100 and ``RDCC_MIN_SLOTS`` 31 and 521 gave the same times
#: within 0.1 ms (0.35-0.41 ms per read of 15 datasets in turn, 6.5-6.8 ms per 100×512 viewport
#: of 1 KiB chunks whose cache held thousands): the Slicer reads chunk-aligned blocks, each in
#: one chunk, so neither the preemption order nor hash collisions came into play. The slot
#: table costs 8 bytes a slot (800 KiB at ``RDCC_MAX_SLOTS``), taken from the cap.
#: ``RDCC_BYPASS_NBYTES`` 0, 64 KiB and 1 MiB read a bypassed 8 MiB chunk alike (11.2-11.4 ms):
#: a cache smaller than the dataset's chunks holds none of them, so this one only costs its
#: reservation (0 would free it).
RDCC_W0: Final = 0.5
RDCC_BYPASS_NBYTES: Final = 1 * MiB
RDCC_MIN_SLOTS: Final = 521
RDCC_MAX_SLOTS: Final = 100_003
RDCC_SLOTS_PER_CHUNK: Final = 100
#: HDF5's bookkeeping per cached chunk beyond the chunk's own bytes, and per hash slot (one
#: pointer). Measured with 40,000 cached gzip chunks of 8 and 64 bytes and 100,003 slots: RSS
#: 15.6 and 18.0 MiB above a 0-byte cache, 381 and 388 B per chunk once the chunk bytes and
#: the slot table are taken off.
RDCC_ENTRY_OVERHEAD: Final = 400
RDCC_SLOT_BYTES: Final = 8

#: Superblock v2/v3 file-consistency flags (byte ``userblock + 11``).
SB_FLAG_WRITE: Final = 0x01
SB_FLAG_SWMR_WRITE: Final = 0x04
#: Windows MAX_PATH: longer paths need the ``\\?\`` prefix unless long paths are enabled.
WINDOWS_MAX_PATH: Final = 260

NOTICE_SWMR: Final = (
    "Opened in SWMR read mode because another program is writing this file. "
    "Use Refresh to see new data."
)
NOTICE_NO_LOCKING: Final = (
    "Opened without file locking because another program holds a lock on this file "
    "(common on network drives). Contents may change while you view them."
)
NOTICE_SWMR_NO_LOCKING: Final = (
    "Opened in SWMR read mode without file locking because another program is writing this "
    "file. Use Refresh to see new data."
)
H5CLEAR_HINT: Final = (
    "If no program is writing it, the program that wrote it stopped without closing it. "
    "'h5clear -s <file>' (HDF5 tools) removes the mark; it modifies the file, so run it on a "
    "copy if unsure."
)

_ORIGIN: Final = b"${ORIGIN}"
_LOCK_ERRNOS: Final = frozenset({errno_mod.EAGAIN, errno_mod.EWOULDBLOCK, errno_mod.ENOLCK})
_KIND_NAMES: Final = {
    int(h5py.h5o.TYPE_GROUP): "group",
    int(h5py.h5o.TYPE_NAMED_DATATYPE): "named datatype",
}


@dataclass(frozen=True, slots=True)
class MdcStatus:
    """A file's metadata cache now (:meth:`LocalH5File.metadata_cache_status`)."""

    max_size: int  #: HDF5's current adaptive maximum (``get_mdc_size()[0]``)
    min_clean: int
    cur_size: int  #: bytes cached now
    entries: int
    #: The maximum this handle applies: its ``metadata_cache_max``, or what
    #: :meth:`LocalH5File.raise_metadata_cache` raised it to.
    configured_max: int


# ---------------------------------------------------------------------------------- identity
@dataclass(frozen=True, slots=True)
class FileKey:
    """Identity of a file on disk: where it is, which inode, and which version of its content."""

    path: str  # real path (symlinks resolved)
    size: int
    mtime_ns: int
    inode: int
    dev: int

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> FileKey:
        """Key of the file at ``path`` now (``os.path.realpath`` + ``os.stat``).

        Raises ``OSError`` if the file cannot be stat'ed.
        """
        real = os.path.realpath(os.fspath(path))
        st = os.stat(real)
        return cls(real, int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev))

    def digest(self) -> str:
        """16 hex characters (blake2b) naming this file version, stable across processes."""
        h = hashlib.blake2b(digest_size=8)
        h.update(os.fsencode(self.path))
        for value in (self.size, self.mtime_ns, self.inode, self.dev):
            h.update(b"\0" + str(value).encode("ascii"))
        return h.hexdigest()

    def same_file(self, other: FileKey) -> bool:
        """Same path, inode and device: the same file, whatever its size and mtime now."""
        return self.path == other.path and self.inode == other.inode and self.dev == other.dev


def read_superblock_status(
    path: str | os.PathLike[str], userblock: int = 0
) -> tuple[int | None, int]:
    """``(version, flags)`` of the superblock that starts at ``userblock``.

    The version is the byte at ``userblock + 8``. Superblocks v2 and v3 keep the
    file-consistency flags in the byte at ``userblock + 11`` (:data:`SB_FLAG_WRITE`,
    :data:`SB_FLAG_SWMR_WRITE`); older versions report 0. ``(None, 0)`` if the file is too short.
    Raises ``OSError`` if the file cannot be read.
    """
    with open(path, "rb") as fh:
        fh.seek(userblock)
        head = fh.read(12)
    if len(head) < 9:
        return None, 0
    version = head[8]
    flags = head[11] if version >= 2 and len(head) >= 12 else 0
    return version, flags


def hdf5_path(path: str, platform: str = sys.platform) -> str:
    r"""The path string to hand to HDF5 for the absolute ``path``.

    On Windows (``platform == "win32"``) a path of :data:`WINDOWS_MAX_PATH` (260) UTF-16 code
    units or more (what Windows counts: a character outside the Basic Multilingual Plane, such
    as an emoji, is two) is normalised and gets the extended-length prefix: ``C:\...`` becomes
    ``\\?\C:\...`` and a UNC path ``\\server\share\...`` becomes ``\\?\UNC\server\share\...``.
    Shorter paths, already prefixed (``\\?\``, ``\\.\``) or relative paths, and every path on
    other platforms, are returned unchanged.
    """
    if platform != "win32":
        return path
    if path.replace("/", "\\").startswith(("\\\\?\\", "\\\\.\\")):
        return path
    normalized = ntpath.normpath(path)
    # "surrogatepass": a Windows file name may hold a lone surrogate, which strict UTF-16 refuses.
    if len(normalized.encode("utf-16-le", "surrogatepass")) // 2 < WINDOWS_MAX_PATH:
        return path
    drive, rest = ntpath.splitdrive(normalized)
    if drive.startswith("\\\\"):
        return "\\\\?\\UNC\\" + normalized[2:]
    if len(drive) == 2 and drive[1] == ":" and rest.startswith("\\"):
        return "\\\\?\\" + normalized
    return path


# ---------------------------------------------------------------------------- chunk caches
@dataclass(frozen=True, slots=True)
class RdccParams:
    """Chunk-cache settings of one dataset (``H5Pset_chunk_cache``)."""

    nslots: int
    nbytes: int
    w0: float
    #: The chunks are larger than the cache, so HDF5 reads them without caching.
    bypass: bool


def _slots(chunks: int) -> int:
    """Hash slots for a cache holding ``chunks`` chunks: the prime at or above ``100 ×`` that,
    clamped to [521, 100 003]."""
    return next_prime(clamp(RDCC_SLOTS_PER_CHUNK * max(1, chunks), RDCC_MIN_SLOTS, RDCC_MAX_SLOTS))


def rdcc_params(
    chunk_bytes: int, cap: int, *, target_bytes: int = BLOCK_TARGET_BYTES, max_bytes: int = 0
) -> RdccParams:
    """Chunk cache for a dataset whose chunks hold ``chunk_bytes`` bytes.

    A chunk of at most ``cap`` bytes gets a cache for two block reads' worth of chunks (``2 ×
    ceil(target_bytes / chunk_bytes)``), fewer if their :func:`rdcc_footprint` (HDF5's
    bookkeeping included) would exceed ``cap``, but at least one. A larger chunk of at most
    ``max_bytes`` gets a cache of exactly one chunk, so a read that cuts it into several blocks
    decodes it once instead of once per block. Any other chunk gets ``min(1 MiB, cap)`` and
    ``bypass=True``. ``nslots`` is the prime at or above ``100 ×`` the chunks that fit,
    clamped to [521, 100 003].
    """
    if chunk_bytes < 1:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    if cap < 0:
        raise ValueError(f"cap must be non-negative, got {cap}")
    if target_bytes < 1:
        raise ValueError(f"target_bytes must be positive, got {target_bytes}")
    if chunk_bytes <= cap:
        wanted = 2 * ceil_div(target_bytes, chunk_bytes)
        # _slots() never shrinks as chunks are dropped, so the slot table of `wanted` bounds it.
        room = cap - RDCC_SLOT_BYTES * _slots(wanted)
        fitting = clamp(room // (chunk_bytes + RDCC_ENTRY_OVERHEAD), 1, wanted)
        return RdccParams(_slots(fitting), fitting * chunk_bytes, RDCC_W0, bypass=False)
    if chunk_bytes <= max_bytes:
        return RdccParams(_slots(1), chunk_bytes, RDCC_W0, bypass=False)
    return RdccParams(_slots(1), min(RDCC_BYPASS_NBYTES, cap), RDCC_W0, bypass=True)


def rdcc_footprint(rdcc: RdccParams, chunk_bytes: int) -> int:
    """Bytes HDF5 may hold for a chunk cache with settings ``rdcc`` over chunks of
    ``chunk_bytes``: the cached chunks, an entry record for each (a slot holds one entry, so
    there are at most ``nslots``) and the slot table. A 0-byte cache holds nothing."""
    if rdcc.nbytes <= 0 or chunk_bytes < 1:
        return 0
    entries = min(rdcc.nslots, rdcc.nbytes // chunk_bytes)
    return rdcc.nbytes + entries * RDCC_ENTRY_OVERHEAD + rdcc.nslots * RDCC_SLOT_BYTES


def one_chunk_rdcc(chunk_bytes: int) -> RdccParams:
    """A cache of exactly one chunk of ``chunk_bytes`` (what :func:`rdcc_params` gives a chunk
    larger than the per-dataset cap, and what a temporary raise gives a larger one)."""
    if chunk_bytes < 1:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    return RdccParams(_slots(1), chunk_bytes, RDCC_W0, bypass=False)


#: No chunk cache: HDF5 reads every chunk without keeping it.
NO_RDCC: Final = RdccParams(RDCC_MIN_SLOTS, 0, RDCC_W0, bypass=True)
#: Settings for virtual datasets: their sources inherit the VDS's dapl, so a 0-byte cache keeps
#: any number of open sources from holding chunks the budget does not know about.
VIRTUAL_RDCC: Final = NO_RDCC


def _has_block_pattern(name: str) -> bool:
    """``name`` contains HDF5's printf-style ``%b`` (``%%`` is a literal percent sign)."""
    i = 0
    while i < len(name) - 1:
        if name[i] == "%":
            if name[i + 1] == "b":
                return True
            i += 2
        else:
            i += 1
    return False


def _pattern_files(vspace: Any, shape: tuple[int, ...]) -> int:
    """Files a printf-style mapping names at the current extent: one per block of its
    (unlimited) virtual selection."""
    try:
        start, stride, count, _block = vspace.get_regular_hyperslab()
    except Exception:  # printf mappings are regular hyperslabs; anything else counts once
        return 1
    files = 1
    for dim, n in enumerate(count):
        blocks = int(n)
        if blocks == h5py.h5s.UNLIMITED:
            extent = shape[dim] if dim < len(shape) else 0
            blocks = ceil_div(max(0, extent - int(start[dim])), max(1, int(stride[dim])))
        files *= blocks
    return files


def virtual_source_files(dsid: Any) -> int:
    """Most source files HDF5 opens to read the virtual dataset ``dsid``: its distinct source
    file names (``"."``, its own file, excluded), a printf-style ``%b`` name counting one file
    per block of the current extent. Metadata only; 55 ms for 100,000 mappings."""
    dcpl = dsid.get_create_plist()
    shape = tuple(int(n) for n in dsid.shape)
    names: set[str] = set()
    expanded = 0
    for i in range(int(dcpl.get_virtual_count())):
        raw = dcpl.get_virtual_filename(i)
        name = raw.decode("utf-8", "surrogateescape") if isinstance(raw, bytes) else str(raw)
        if name == ".":
            continue
        if _has_block_pattern(name):
            expanded += _pattern_files(dcpl.get_virtual_vspace(i), shape)
        else:
            names.add(name)
    return len(names) + expanded


# --------------------------------------------------------------------------- dataset pool
def _int_allowance(value: SupportsIndex) -> int:
    """``cache_allowance`` as a non-negative int (``ValueError`` otherwise)."""
    try:
        allowance = operator.index(value)
    except TypeError:
        raise ValueError(f"cache_allowance must be an int, got {value!r}") from None
    if allowance < 0:
        raise ValueError(f"cache_allowance must be >= 0, got {allowance}")
    return allowance


@dataclass(frozen=True, slots=True)
class _PoolEntry:
    path: str
    dataset: Any  # h5py.Dataset
    dapl: Any  # the access property list it was opened with (reused by refresh_all)
    rdcc: RdccParams | None
    lease: BudgetLease | None  # chunk cache (rdcc_footprint) or virtual source files
    external: bool  # opened with the ${ORIGIN} efile prefix
    layout: int
    chunk_bytes: int | None
    filtered: bool = False  # chunked with at least one filter
    raised: bool = False  # opened with a one-chunk cache beyond the budget (approved raise)


@dataclass(frozen=True, slots=True)
class _DatasetMeta:
    layout: int
    chunk_bytes: int | None
    external: bool
    filtered: bool = False


class _CacheShare:
    """The ``hdf5_caches`` account as seen by every handle open on one budget.

    Their dataset pools all use :attr:`lock`, so a pool can close another file's dataset
    without lock-order deadlocks, and :meth:`make_room` closes the least recently used pooled
    dataset holding a reservation, in any file, until a new reservation fits.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._pools: weakref.WeakSet[DatasetPool] = weakref.WeakSet()
        self._clock = itertools.count(1)

    def tick(self) -> int:
        """A number larger than every earlier one: when a pooled dataset was last used."""
        return next(self._clock)

    def add(self, pool: DatasetPool) -> None:
        with self.lock:
            self._pools.add(pool)

    def discard(self, pool: DatasetPool) -> None:
        with self.lock:
            self._pools.discard(pool)

    def make_room(self, budget: MemoryBudget, nbytes: int, *, borrow: bool = False) -> bool:
        """Close pooled datasets that hold a reservation, least recently used first in any
        file, until ``nbytes`` fit in ``hdf5_caches`` (in the free total with ``borrow``).
        Returns whether they fit."""
        with self.lock:
            while budget.available(HDF5_CACHES, borrow=borrow) < nbytes:
                victim: tuple[int, DatasetPool, str] | None = None
                for pool in list(self._pools):
                    candidate = pool._least_recent_holder()
                    if candidate is not None and (victim is None or candidate[0] < victim[0]):
                        victim = (candidate[0], pool, candidate[1])
                if victim is None:
                    return False
                victim[1]._evict(victim[2])
            return True


_SHARES: Final[weakref.WeakKeyDictionary[MemoryBudget, _CacheShare]] = weakref.WeakKeyDictionary()
_SHARES_LOCK: Final = threading.Lock()


def _share_for(budget: MemoryBudget) -> _CacheShare:
    """The one :class:`_CacheShare` of ``budget`` (it lives as long as the budget does)."""
    with _SHARES_LOCK:
        share = _SHARES.get(budget)
        if share is None:
            share = _SHARES[budget] = _CacheShare()
        return share


def _dataset_path(path: str) -> str:
    """``"a//b/./c/"`` gives ``"/a/b/c"``: one pool key per dataset (HDF5 skips "." and "")."""
    return "/" + "/".join(p for p in path.split("/") if p and p != ".")


def _close_id_quietly(oid: Any) -> None:
    try:
        if oid.valid:
            oid.close()
    except Exception:
        log.debug("closing HDF5 identifier %r failed", oid, exc_info=True)


def _is_prefix_conflict(exc: BaseException) -> bool:
    return "prefix does not match" in str(exc).lower()


def _external_busy_error(name: str, exc: BaseException) -> TinyH5Error:
    return TinyH5Error(
        f"'{name}' cannot be read right now because it is open elsewhere in TinyH5.",
        detail=(
            f"{describe_exception(exc)}\n"
            "Its values are stored in external raw files. TinyH5 opens it with the ${ORIGIN} "
            "external-file prefix so that relative file names resolve next to the HDF5 file; "
            "the other open resolves them against the working directory."
        ),
        hint="Try again. If this keeps happening, reopen the file.",
    )


def _probe_dataset(fid: Any, bname: bytes) -> _DatasetMeta:
    """Layout, chunk size and external storage, through an open that is closed again so the
    real open below creates the dataset's chunk cache from its own dapl."""
    try:
        probe = h5py.h5d.open(fid, bname)
    except Exception as exc:
        if not _is_prefix_conflict(exc):
            raise
        # Pooled under another path (a soft or hard link) with the ${ORIGIN} efile prefix.
        probe = h5py.h5d.open(fid, bname, _make_dapl(None, external=True))
    try:
        dcpl = probe.get_create_plist()
        layout = int(dcpl.get_layout())
        chunk_bytes: int | None = None
        filtered = False
        if layout == h5py.h5d.CHUNKED:
            chunks = tuple(int(c) for c in dcpl.get_chunk())
            chunk_bytes = iprod(chunks) * int(probe.get_type().get_size())
            filtered = int(dcpl.get_nfilters()) > 0
        external = layout == h5py.h5d.CONTIGUOUS and int(dcpl.get_external_count()) > 0
    finally:
        probe.close()
    return _DatasetMeta(layout, chunk_bytes, external, filtered)


def _make_dapl(rdcc: RdccParams | None, *, external: bool) -> Any:
    dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
    if rdcc is not None:
        dapl.set_chunk_cache(rdcc.nslots, rdcc.nbytes, rdcc.w0)
    dapl.set_virtual_prefix(_ORIGIN)
    if external:
        dapl.set_efile_prefix(_ORIGIN)
    return dapl


class DatasetPool:
    """At most ``max_open`` datasets kept open for reading, least recently used evicted first.

    Each chunked dataset is opened with a chunk cache from :func:`rdcc_params` (capped at
    ``budget.limit(hdf5_caches) // max_open``, or one chunk of up to the whole limit for larger
    chunks) whose :func:`rdcc_footprint` is reserved in ``hdf5_caches`` until the dataset is
    evicted or closed. The reservation must fit: the least recently used pooled dataset in any
    file on the same budget is closed first to make room, and if that is not enough the cache
    is made smaller, down to none. Contiguous and compact datasets have no chunk cache; a
    virtual dataset gets a 0-byte cache that its sources inherit, and reserves
    :data:`SOURCE_FILE_OVERHEAD` per source file it names (borrowing beyond the account if
    needed; :class:`BudgetExceededError` if even the free total is too small). The Slicer does
    not read virtual datasets through the pool (a pooled one keeps every source it read open,
    one file descriptor and about 570 KiB each, until it is evicted): it opens them itself and
    closes them between groups of sources. A virtual dataset fetched here is pooled all the same.

    A filtered chunked dataset whose chunks exceed the whole ``hdf5_caches`` limit bypasses its
    cache. :meth:`get` with a ``cache_allowance`` (bytes of an approved temporary budget raise)
    that covers :func:`rdcc_footprint` of one such chunk opens it with a one-chunk cache instead
    (:func:`one_chunk_rdcc`), reserved in ``hdf5_caches`` beyond the limit (``force=True``):
    every block of the chunk then reads from that cache instead of decoding the chunk again.
    Calls without an allowance use such a dataset as it is. It is not closed to make room for
    other reservations; :meth:`release_raised`, :meth:`refresh_all`, closing the pool, a budget
    change or an eviction beyond ``max_open`` close it, and its next raised read reopens it.

    A dataset returned by :meth:`get` stays valid until it is evicted (also to make room for
    another file's reservation), the pool is closed or refreshed, the budget's ``hdf5_caches``
    limit changes (applied at the next :meth:`get`), a raised read reopens it with its one-chunk
    cache, :meth:`release_raised` closes that, or, for datasets with external raw storage only,
    :meth:`close_external` runs.
    """

    def __init__(
        self,
        file: Any,
        budget: MemoryBudget,
        *,
        max_open: int = MAX_OPEN_DATASETS,
        file_path: str | None = None,
        alive: Callable[[], bool] | None = None,
        modified: Callable[[], bool] | None = None,
    ) -> None:
        if max_open < 1:
            raise ValueError(f"max_open must be at least 1, got {max_open}")
        self._file = file
        self._budget = budget
        self._max_open = max_open
        self._file_path = file_path if file_path is not None else str(file.filename)
        self._alive = alive
        self._modified = modified
        self._entries: OrderedDict[str, _PoolEntry] = OrderedDict()
        self._ticks: dict[str, int] = {}
        self._share = _share_for(budget)
        self._lock = self._share.lock
        self._limit = budget.limit(HDF5_CACHES)
        self._budget_changed = False
        self._closed = False
        self._share.add(self)

    # ------------------------------------------------------------------ queries
    @property
    def max_open(self) -> int:
        return self._max_open

    @property
    def open_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def cap(self) -> int:
        """Largest chunk cache one pooled dataset gets now (a single larger chunk excepted)."""
        return self._budget.limit(HDF5_CACHES) // self._max_open

    @property
    def closed(self) -> bool:
        return self._closed

    def paths(self) -> tuple[str, ...]:
        """Pooled dataset paths, least recently used first."""
        with self._lock:
            return tuple(self._entries)

    def reserved_bytes(self, path: str) -> int:
        """Bytes reserved in ``hdf5_caches`` for the pooled dataset at ``path`` (its chunk
        cache, or a virtual dataset's source files); 0 if it is not pooled."""
        with self._lock:
            entry = self._entries.get(_dataset_path(path))
            return entry.lease.nbytes if entry is not None and entry.lease is not None else 0

    def is_raised(self, path: str) -> bool:
        """Whether the dataset at ``path`` is pooled with a raised one-chunk cache."""
        with self._lock:
            entry = self._entries.get(_dataset_path(path))
            return entry is not None and entry.raised

    def __len__(self) -> int:
        return self.open_count

    def __contains__(self, path: object) -> bool:
        if not isinstance(path, str):
            return False
        with self._lock:
            return _dataset_path(path) in self._entries

    # ------------------------------------------------------------------ access
    def get(self, path: str, *, cache_allowance: int = 0) -> Any:
        """The pooled ``h5py.Dataset`` at ``path``, opening it (and evicting the least recently
        used one beyond ``max_open``) if needed.

        ``cache_allowance`` is the user-approved temporary budget raise of the read that asks
        (bytes, 0 for none): when it covers one chunk of a filtered dataset whose chunks bypass
        the cache, the dataset is opened, or closed and opened again, with a one-chunk cache
        (see the class docstring).

        Raises :class:`ObjectNotFoundError`, :class:`NotADatasetError`,
        :class:`BudgetExceededError` (a virtual dataset whose source files do not fit) or
        another :class:`TinyH5Error` (also while a dataset with external raw storage is open
        elsewhere without the ``${ORIGIN}`` prefix); never reads dataset values.
        """
        name = _dataset_path(path)
        allowance = _int_allowance(cache_allowance)
        with self._lock:
            self._check_open()
            self._apply_budget_change_locked()
            entry = self._entries.get(name)
            if (
                entry is not None
                and not entry.raised
                and self._raised_rdcc(entry.layout, entry.chunk_bytes, entry.filtered, allowance)
                is not None
            ):
                log.info("reopening %s with a one-chunk cache (temporary raise)", name)
                self._evict(name)
                entry = None
            if entry is None:
                entry = self._open_entry(name, allowance)
                self._entries[name] = entry
                while len(self._entries) > self._max_open:
                    self._evict(next(iter(self._entries)))
            else:
                self._entries.move_to_end(name)
            self._ticks[name] = self._share.tick()
            return entry.dataset

    def rdcc_for(self, path: str) -> RdccParams | None:
        """Chunk-cache settings in effect for the dataset at ``path`` (pooled first if needed);
        ``None`` for contiguous and compact datasets."""
        name = _dataset_path(path)
        with self._lock:
            self.get(name)
            return self._entries[name].rdcc

    def release_raised(self, path: str) -> bool:
        """If the dataset at ``path`` is pooled with a raised one-chunk cache, close it, return
        that reservation to the budget and reopen it with its normal cache (when that fails it
        stays closed: the next :meth:`get` reports why). Returns whether there was one."""
        name = _dataset_path(path)
        with self._lock:
            entry = self._entries.get(name)
            if entry is None or not entry.raised:
                return False
            self._evict(name)
            try:
                self._entries[name] = self._open_entry(name)
            except Exception:
                log.debug("reopening %s after its raise failed", name, exc_info=True)
                return True
            self._ticks[name] = self._share.tick()
            return True

    # ------------------------------------------------------------------ maintenance
    def close_all(self) -> None:
        """Close every pooled dataset and release its cache reservation."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._ticks.clear()
            for entry in entries:
                self._close_entry(entry)

    def close_external(self) -> int:
        """Close pooled datasets opened with the ``${ORIGIN}`` external-file prefix, so that
        metadata code can open them with the default dapl. Returns how many were closed."""
        with self._lock:
            names = [name for name, entry in self._entries.items() if entry.external]
            for name in names:
                self._evict(name)
            return len(names)

    def refresh_all(self) -> None:
        """Re-read the metadata of every pooled dataset (an SWMR reader then sees new extents).

        ``DatasetID.refresh()`` reloads the object's metadata but reopens the dataset with the
        default dapl, so each refreshed dataset is closed and opened again with its own dapl
        (chunk cache and prefixes). A dataset that can no longer be opened is dropped from the
        pool; the next :meth:`get` reports why. Datasets with a raised one-chunk cache are
        closed instead (a refresh ends a temporary raise's cache).
        """
        with self._lock:
            self._check_open()
            for name, entry in list(self._entries.items()):
                if entry.raised:
                    self._evict(name)
                    continue
                try:
                    self._entries[name] = self._reopen_refreshed(entry)
                except Exception:
                    log.warning("refreshing %s failed; dropped from the pool", name, exc_info=True)
                    del self._entries[name]
                    self._ticks.pop(name, None)
                    self._close_entry(entry)

    def note_budget(self, snapshot: BudgetSnapshot) -> None:
        """Budget listener hook: remember that the ``hdf5_caches`` limit changed.

        Listeners run on whichever thread changed the budget (the UI thread in the app), so this
        makes no HDF5 call; the next :meth:`get` (or :meth:`apply_budget_change`) closes the
        pooled datasets so they reopen with caches sized for the new limit.
        """
        limit = next((a.limit for a in snapshot.accounts if a.name == HDF5_CACHES), None)
        if limit is not None and limit != self._limit:
            self._budget_changed = True

    def apply_budget_change(self) -> bool:
        """Close every pooled dataset if the ``hdf5_caches`` limit changed since they were
        opened (see :meth:`note_budget`). Returns whether it did."""
        with self._lock:
            return self._apply_budget_change_locked()

    def close(self) -> None:
        """Close every pooled dataset; further :meth:`get` calls raise :class:`TinyH5Error`."""
        with self._lock:
            self._closed = True
            self.close_all()
            self._share.discard(self)

    # ------------------------------------------------------------------ internals
    def _check_open(self) -> None:
        if self._closed:
            name = os.path.basename(self._file_path) or self._file_path
            raise TinyH5Error(f"'{name}' is closed.")

    def _translate(self, exc: BaseException, name: str) -> TinyH5Error:
        return translate_hdf5_error(
            exc, path=name, file_path=self._file_path, alive=self._alive, modified=self._modified
        )

    def _apply_budget_change_locked(self) -> bool:
        if not self._budget_changed:
            return False
        self._budget_changed = False  # cleared before reading the limit: no lost update
        limit = self._budget.limit(HDF5_CACHES)
        if limit == self._limit:
            return False
        self._limit = limit
        self.close_all()
        return True

    def _least_recent_holder(self) -> tuple[int, str] | None:
        """``(last use, path)`` of the least recently used entry holding a reservation (entries
        are kept in order of use), raised one-chunk caches excepted: the user approved them
        beyond the budget, and closing one would decode its chunk again on the next read. Call
        with the share's lock held."""
        for name, entry in self._entries.items():
            if entry.lease is not None and entry.lease.nbytes > 0 and not entry.raised:
                return self._ticks.get(name, 0), name
        return None

    def _raised_rdcc(
        self, layout: int, chunk_bytes: int | None, filtered: bool, allowance: int
    ) -> RdccParams | None:
        """The one-chunk cache a read with ``allowance`` gets for a dataset of this layout:
        only a filtered chunked dataset whose chunks exceed the whole ``hdf5_caches`` limit
        (they bypass the normal cache), and only when the allowance covers the cache's
        :func:`rdcc_footprint`; ``None`` otherwise."""
        if (
            allowance <= 0
            or layout != h5py.h5d.CHUNKED
            or not chunk_bytes
            or not filtered
            or chunk_bytes <= self._budget.limit(HDF5_CACHES)
        ):
            return None
        params = one_chunk_rdcc(chunk_bytes)
        return params if allowance >= rdcc_footprint(params, chunk_bytes) else None

    def _evict(self, name: str) -> None:
        """Close the pooled dataset at ``name`` and release its reservation."""
        entry = self._entries.pop(name, None)
        self._ticks.pop(name, None)
        if entry is not None:
            self._close_entry(entry)

    def _open_entry(self, name: str, allowance: int = 0) -> _PoolEntry:
        bname = name.encode("utf-8", "surrogateescape")
        fid = self._file.id
        try:
            # H5Gget_objinfo, not h5o.get_info: the latter also sizes the chunk index (17 ms for
            # 400,000 chunks in a v1 B-tree; 0.04 ms here). Same type numbering as h5o.TYPE_*.
            otype = int(h5py.h5g.get_objinfo(fid, bname, follow_link=True).type)
        except Exception as exc:
            raise self._translate(exc, name) from exc
        if otype != h5py.h5o.TYPE_DATASET:
            raise NotADatasetError(name, _KIND_NAMES.get(otype, f"special object (type {otype})"))
        try:
            meta = _probe_dataset(fid, bname)
        except Exception as exc:
            raise self._translate(exc, name) from exc
        rdcc: RdccParams | None = None
        lease: BudgetLease | None = None
        raised = self._raised_rdcc(meta.layout, meta.chunk_bytes, meta.filtered, allowance)
        if raised is not None and meta.chunk_bytes:
            # The user approved the raise: reserved beyond the budget, nothing closed for it.
            rdcc = raised
            footprint = rdcc_footprint(raised, meta.chunk_bytes)
            lease = self._budget.reserve(HDF5_CACHES, footprint, force=True)
        elif meta.layout == h5py.h5d.CHUNKED and meta.chunk_bytes:
            rdcc, lease = self._reserve_cache(meta.chunk_bytes)
        elif meta.layout == h5py.h5d.VIRTUAL:
            rdcc = VIRTUAL_RDCC
        try:
            dapl = _make_dapl(rdcc, external=meta.external)
            try:
                dsid = h5py.h5d.open(fid, bname, dapl)
            except Exception as exc:
                if meta.external and _is_prefix_conflict(exc):
                    # Sharing the other open would resolve relative raw-file names against the
                    # working directory and could read another file's bytes: refuse instead.
                    raise _external_busy_error(name, exc) from exc
                raise self._translate(exc, name) from exc
            try:
                if meta.layout == h5py.h5d.CHUNKED and meta.chunk_bytes:
                    effective = self._effective_rdcc(dsid, rdcc, meta.chunk_bytes, name)
                    if effective is not None and effective != rdcc:
                        # HDF5 keeps the cache it already has, so reserve what it really is.
                        rdcc = effective
                        lease = self._replace_lease(
                            lease, rdcc_footprint(effective, meta.chunk_bytes)
                        )
                elif meta.layout == h5py.h5d.VIRTUAL:
                    lease = self._reserve_sources(dsid, name)
                dataset = h5py.Dataset(dsid)
            except Exception as exc:
                _close_id_quietly(dsid)
                raise self._translate(exc, name) from exc
        except BaseException:
            if lease is not None:
                lease.release()
            raise
        return _PoolEntry(
            name,
            dataset,
            dapl,
            rdcc,
            lease,
            meta.external,
            meta.layout,
            meta.chunk_bytes,
            filtered=meta.filtered,
            raised=raised is not None,
        )

    def _reserve_cache(self, chunk_bytes: int) -> tuple[RdccParams, BudgetLease | None]:
        """The chunk cache to open a dataset with, reserved: the one :func:`rdcc_params` gives
        for the current limits if it fits once least recently used pooled datasets (in any
        file) are closed, else the largest that fits in what is left, else none."""
        wanted = rdcc_params(chunk_bytes, self.cap, max_bytes=self._budget.limit(HDF5_CACHES))
        need = rdcc_footprint(wanted, chunk_bytes)
        if need == 0:
            return wanted, None
        if self._share.make_room(self._budget, need):
            lease = self._try_reserve(need)
            if lease is not None:
                return wanted, lease
        # Other files' metadata caches, or the rest of the budget, hold the room.
        room = self._budget.available(HDF5_CACHES)
        smaller = rdcc_params(chunk_bytes, min(self.cap, room), max_bytes=room)
        size = rdcc_footprint(smaller, chunk_bytes)
        if not smaller.bypass and 0 < size <= room:
            lease = self._try_reserve(size)
            if lease is not None:
                return smaller, lease
        return NO_RDCC, None

    def _try_reserve(self, nbytes: int) -> BudgetLease | None:
        try:
            return self._budget.reserve(HDF5_CACHES, nbytes)
        except BudgetExceededError:  # another thread took the room in between
            return None

    def _reserve_sources(self, dsid: Any, name: str) -> BudgetLease | None:
        """Reserve :data:`SOURCE_FILE_OVERHEAD` per source file of the virtual dataset ``dsid``
        (HDF5 keeps every source a read touches open while the dataset stays pooled),
        borrowing beyond ``hdf5_caches`` if needed."""
        files = virtual_source_files(dsid)
        need = files * SOURCE_FILE_OVERHEAD
        if need == 0:
            return None
        self._share.make_room(self._budget, need, borrow=True)
        try:
            return self._budget.reserve(HDF5_CACHES, need, borrow=True)
        except BudgetExceededError as exc:
            raise BudgetExceededError(
                need,
                exc.available,
                account=HDF5_CACHES,
                hint=(
                    f"'{name}' is a virtual dataset that reads from {files} source files, and "
                    f"HDF5 keeps each one it reads open (about {fmt_bytes(SOURCE_FILE_OVERHEAD)} "
                    "each). Close files you are not using, or raise the memory budget in "
                    "Settings."
                ),
            ) from exc

    def _replace_lease(self, lease: BudgetLease | None, nbytes: int) -> BudgetLease | None:
        """A reservation of exactly ``nbytes`` in place of ``lease``, for memory HDF5 holds
        whether or not it fits (``force=True``)."""
        if (lease.nbytes if lease is not None else 0) == nbytes:
            return lease
        if lease is not None:
            lease.release()
        return self._budget.reserve(HDF5_CACHES, nbytes, force=True) if nbytes else None

    @staticmethod
    def _effective_rdcc(
        dsid: Any, wanted: RdccParams | None, chunk_bytes: int | None, name: str
    ) -> RdccParams | None:
        """The cache HDF5 actually uses: one cache per dataset, created by its first open."""
        if wanted is None or chunk_bytes is None:
            return wanted
        nslots, nbytes, w0 = dsid.get_access_plist().get_chunk_cache()
        nslots, nbytes, w0 = int(nslots), int(nbytes), float(w0)
        if (nslots, nbytes, w0) == (wanted.nslots, wanted.nbytes, wanted.w0):
            return wanted
        if nbytes == wanted.nbytes == 0:  # HDF5 reports 0 slots for a 0-byte cache
            return wanted
        log.warning(
            "%s was already open elsewhere; HDF5 keeps its existing chunk cache (%d bytes)",
            name,
            nbytes,
        )
        return RdccParams(nslots, nbytes, w0, chunk_bytes > nbytes)

    @staticmethod
    def _close_entry(entry: _PoolEntry) -> None:
        _close_id_quietly(entry.dataset.id)
        if entry.lease is not None:
            entry.lease.release()

    def _reopen_refreshed(self, entry: _PoolEntry) -> _PoolEntry:
        dsid = entry.dataset.id
        dsid.refresh()  # evict and re-read this object's metadata
        dsid.close()  # refresh() reopened it with the default dapl
        bname = entry.path.encode("utf-8", "surrogateescape")
        new_id = h5py.h5d.open(self._file.id, bname, entry.dapl)
        done = False
        try:
            rdcc = self._effective_rdcc(new_id, entry.rdcc, entry.chunk_bytes, entry.path)
            if entry.layout == h5py.h5d.VIRTUAL:  # a printf-style mapping may name more files
                need = virtual_source_files(new_id) * SOURCE_FILE_OVERHEAD
            elif rdcc is not None and entry.chunk_bytes:
                need = rdcc_footprint(rdcc, entry.chunk_bytes)
            else:
                need = 0
            dataset = h5py.Dataset(new_id)
            done = True
        finally:
            if not done:
                _close_id_quietly(new_id)
        lease = self._replace_lease(entry.lease, need)
        return replace(entry, dataset=dataset, rdcc=rdcc, lease=lease)


# ---------------------------------------------------------------------------- file handles
class FileHandle(ABC):
    """An HDF5 file opened read-only for viewing. :class:`LocalH5File` is the local backend; a
    remote backend implements the same interface later.

    ``generation`` increases on every :meth:`refresh` and :meth:`close` and is part of every
    cache key, so nothing cached for an older state of the file is ever reused.
    """

    def __init__(self, path: str | os.PathLike[str], budget: MemoryBudget) -> None:
        self._path = os.path.abspath(os.fspath(path))
        self._budget = budget
        self._key: FileKey | None = None
        self._notice: str | None = None
        self._is_swmr = False
        self._swmr_capable = False
        self._userblock = 0
        self._generation = 0
        self._listeners_lock = threading.Lock()
        self._close_listeners: list[Callable[[FileKey], None]] = []
        self._refresh_listeners: list[Callable[[FileKey], None]] = []

    # ------------------------------------------------------------------ properties
    @property
    def path(self) -> str:
        """Absolute path as opened."""
        return self._path

    @property
    def key(self) -> FileKey:
        """Identity of the file as last opened (kept after :meth:`close`)."""
        if self._key is None:
            raise TinyH5Error(f"'{self.display_name}' has not been opened.")
        return self._key

    @property
    def display_name(self) -> str:
        return os.path.basename(self._path) or self._path

    @property
    def notice(self) -> str | None:
        """Why the file was opened in a degraded mode (SWMR read, no locking), else ``None``."""
        return self._notice

    @property
    def is_swmr(self) -> bool:
        """Opened in SWMR read mode."""
        return self._is_swmr

    @property
    def swmr_capable(self) -> bool:
        """The superblock is version 3 or later, so the file can be read in SWMR mode."""
        return self._swmr_capable

    @property
    def userblock(self) -> int:
        return self._userblock

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def budget(self) -> MemoryBudget:
        return self._budget

    @property
    @abstractmethod
    def is_open(self) -> bool: ...

    # ------------------------------------------------------------------ lifecycle
    @abstractmethod
    def open(self) -> None:
        """Open the file; a no-op if it is open."""

    @abstractmethod
    def close(self) -> None:
        """Close the file and release its memory reservations. Idempotent."""

    @abstractmethod
    def h5(self) -> Any:
        """The ``h5py.File``, for metadata access only."""

    @abstractmethod
    def dataset_for_read(self, path: str, *, cache_allowance: int = 0) -> Any:
        """The pooled ``h5py.Dataset`` at ``path``. Only the Slicer reads values through it.
        ``cache_allowance`` is the approved temporary budget raise of the read (bytes): see
        :meth:`DatasetPool.get` for the one-chunk cache it may give the dataset."""

    @abstractmethod
    def release_raised_cache(self, path: str) -> bool:
        """End the raised one-chunk cache of the dataset at ``path`` (it is reopened with its
        normal cache on next use and the reservation goes back to the budget). Returns ``True``
        if one was dropped."""

    @abstractmethod
    def rdcc_for(self, path: str) -> RdccParams | None:
        """Chunk-cache settings of the pooled dataset at ``path`` (``None``: no chunk cache)."""

    @abstractmethod
    def refresh(self) -> None:
        """Show the file's current state: bumps :attr:`generation`, calls refresh listeners."""

    @abstractmethod
    def alive(self) -> bool:
        """The path still names the file that was opened. Never raises."""

    def check_alive(self) -> None:
        """Raise :class:`FileGoneError` if the file was deleted, moved or replaced."""
        if not self.alive():
            raise FileGoneError(
                self._path, detail=f"{self._path} no longer names the file that was opened."
            )

    def modified(self) -> bool:
        """The file :attr:`path` names changed since it was opened or refreshed (size, mtime or
        identity); also ``True`` when it can no longer be stat'ed."""
        key = self.key
        now = self._stat_path()
        return now is None or now != (key.size, key.mtime_ns, key.inode, key.dev)

    def _stat_path(self) -> tuple[int, int, int, int] | None:
        """``(size, mtime_ns, inode, dev)`` of the file :attr:`path` names now (symlinks
        followed), or ``None`` if it cannot be stat'ed."""
        try:
            st = os.stat(hdf5_path(self._path))
        except (OSError, ValueError):
            return None
        return int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev)

    # ------------------------------------------------------------------ listeners
    def add_close_listener(self, cb: Callable[[FileKey], None]) -> Callable[[], None]:
        """Call ``cb(key)`` once per close; returns a function that unregisters it."""
        return self._add_listener(self._close_listeners, cb)

    def add_refresh_listener(self, cb: Callable[[FileKey], None]) -> Callable[[], None]:
        """Call ``cb(key)`` after every refresh, with the key the file had *before* it (the one
        existing cache entries were made with; the new key is :attr:`key`)."""
        return self._add_listener(self._refresh_listeners, cb)

    def _add_listener(
        self, listeners: list[Callable[[FileKey], None]], cb: Callable[[FileKey], None]
    ) -> Callable[[], None]:
        with self._listeners_lock:
            listeners.append(cb)

        def unsubscribe() -> None:
            with self._listeners_lock:
                if cb in listeners:
                    listeners.remove(cb)

        return unsubscribe

    def _listeners_snapshot(self, *, close: bool) -> list[Callable[[FileKey], None]]:
        with self._listeners_lock:
            return list(self._close_listeners if close else self._refresh_listeners)

    @staticmethod
    def _emit(listeners: list[Callable[[FileKey], None]], key: FileKey) -> None:
        for cb in listeners:
            try:
                cb(key)
            except Exception:
                log.exception("file listener %r failed", cb)

    # ------------------------------------------------------------------ context manager
    def __enter__(self) -> Self:
        if not self.is_open:
            self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class _Attempt:
    swmr: bool
    locking: bool

    @property
    def label(self) -> str:
        return f"swmr={self.swmr}, locking={'default' if self.locking else 'off'}"

    @property
    def notice(self) -> str | None:
        if self.swmr:
            return NOTICE_SWMR if self.locking else NOTICE_SWMR_NO_LOCKING
        return None if self.locking else NOTICE_NO_LOCKING


def _attempt_plan(version: int | None, flags: int, platform: str = sys.platform) -> list[_Attempt]:
    """Open attempts in order; each later one runs only after a lock or write-flag error.

    SWMR attempts use HDF5's locking first, then not; on Windows (``platform == "win32"``)
    they never lock, because a reader's mandatory lock there makes the writer's writes fail
    (module docstring)."""
    swmr_capable = version is not None and version >= 3
    swmr_locked = _Attempt(swmr=True, locking=platform != "win32")
    swmr_unlocked = _Attempt(swmr=True, locking=False)
    plan: list[_Attempt] = []
    if swmr_capable and flags & SB_FLAG_SWMR_WRITE:
        plan += [swmr_locked, swmr_unlocked]
    general = [_Attempt(swmr=False, locking=True)]
    if swmr_capable:
        general.append(swmr_locked)
    general.append(_Attempt(swmr=False, locking=False))
    if swmr_capable:
        general.append(swmr_unlocked)
    deduplicated: list[_Attempt] = []
    for attempt in plan + general:
        if attempt not in deduplicated:
            deduplicated.append(attempt)
    return deduplicated


def _is_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "unable to lock file" in msg:
        return True
    err_no = exc.errno if isinstance(exc, OSError) else None
    return err_no in _LOCK_ERRNOS and "lock" in msg


def _is_write_flag_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "already open for write" in msg or "not already open for swmr writing" in msg


def _h5py_open(name: str, attempt: _Attempt) -> Any:
    kwargs: dict[str, Any] = {
        "rdcc_nbytes": FILE_RDCC_NBYTES,
        "rdcc_nslots": FILE_RDCC_NSLOTS,
        "rdcc_w0": FILE_RDCC_W0,
    }
    if attempt.swmr:
        kwargs["swmr"] = True
    if not attempt.locking:
        kwargs["locking"] = False
    return h5py.File(name, "r", **kwargs)


def _writer_error(path: str, failures: list[tuple[_Attempt, Exception]]) -> FileOpenError:
    detail = "\n".join(f"{a.label}: {describe_exception(e)}" for a, e in failures)
    lock_errors = [e for _, e in failures if _is_lock_error(e)]
    if lock_errors:
        first = lock_errors[0]
        return FileOpenError(
            path,
            "Another program has this file open for writing, so it cannot be read now.",
            errno=first.errno if isinstance(first, OSError) else None,
            detail=detail,
            hint="Close the file in that program (or wait until it finishes), then open it again.",
        )
    return FileOpenError(
        path,
        "The file is marked as still open for writing by another program.",
        detail=detail,
        hint=H5CLEAR_HINT,
    )


def _os_open_error(path: str, exc: OSError | ValueError) -> FileOpenError:
    detail = describe_exception(exc)
    if isinstance(exc, ValueError):  # embedded NUL, unencodable name
        return FileOpenError(path, "The path is not valid.", detail=detail)
    if isinstance(exc, FileNotFoundError) or exc.errno == errno_mod.ENOENT:
        return FileOpenError(
            path, "The file does not exist.", errno=errno_mod.ENOENT, detail=detail
        )
    if isinstance(exc, PermissionError) or exc.errno in (errno_mod.EACCES, errno_mod.EPERM):
        return FileOpenError(
            path,
            "Permission denied.",
            errno=exc.errno if exc.errno is not None else errno_mod.EACCES,
            detail=detail,
            hint="Check that your account may read this file.",
        )
    reason = exc.strerror or describe_exception(exc)
    return FileOpenError(
        path, f"The file could not be read: {reason}.", errno=exc.errno, detail=detail
    )


@functools.cache
def raise_open_file_limit_once() -> None:
    """Once per process, before the first file is opened: raise the soft limit on open files
    (:func:`~tinyh5.core.util.raise_open_file_limit`) and log any change. macOS apps started
    from Finder get a soft limit of 256, and open files, external links and the source files of
    virtual datasets all take descriptors."""
    before = open_file_limit()
    after = raise_open_file_limit()
    if after != before:
        log.info("raised the open-file limit from %s to %s", before, after)


def _cap_metadata_cache(fid: Any, max_size: int) -> None:
    """Set the maximum of HDF5's adaptive metadata cache to ``max_size``, lowering or raising
    it, with its minimum and starting sizes lowered to fit under it. Nothing is called when the
    maximum is already ``max_size`` (HDF5 2.0's default is 32 MiB, :data:`MDC_MAX_SIZE`): every
    ``set_mdc_config`` restarts HDF5's resize epoch."""
    config = fid.get_mdc_config()
    if int(config.max_size) == max_size:
        return
    config.max_size = max_size
    config.min_size = min(int(config.min_size), max_size)
    config.initial_size = min(int(config.initial_size), max_size)
    fid.set_mdc_config(config)


def _metadata_cache_bytes(fid: Any) -> int:
    """Memory the open file's metadata cache holds now, plus :data:`FILE_OVERHEAD`: HDF5's
    current adaptive maximum (``get_mdc_size()``) or the bytes cached if more (entries in use
    may exceed it for a while), plus the bytes cached above :data:`MDC_INITIAL_SIZE` once more.
    Measured: the 44 MiB local heap of the 2,000,004-link group raised RSS by 88 MB, where the
    first two terms alone reserve 44.5 MB and all three 86.5-90.5 MB; files whose cache holds at
    most 2 MiB reserve what the first two terms give."""
    max_size, _min_clean, cur_size, _entries = (int(v) for v in fid.get_mdc_size())
    return FILE_OVERHEAD + max(max_size, cur_size) + max(0, cur_size - MDC_INITIAL_SIZE)


def _close_file_quietly(file: Any, path: str) -> None:
    try:
        file.close()
    except Exception:
        log.debug("closing %s failed", path, exc_info=True)


def _subscribe_weakly(handle: LocalH5File) -> Callable[[], None]:
    """Register ``handle`` for budget changes without keeping it alive; returns the unsubscribe
    function. A handle garbage-collected without being closed is unregistered at the next
    notification (listeners run outside the budget's lock)."""
    ref = weakref.ref(handle)
    unsubscribe: Callable[[], None] | None = None

    def listener(snapshot: BudgetSnapshot) -> None:
        target = ref()
        if target is not None:
            target._on_budget_change(snapshot)
        elif unsubscribe is not None:
            unsubscribe()

    unsubscribe = handle.budget.add_listener(listener)
    return unsubscribe


def _weak_alive(handle: LocalH5File) -> Callable[[], bool]:
    ref = weakref.ref(handle)

    def alive() -> bool:
        target = ref()
        return True if target is None else target.alive()

    return alive


def _weak_modified(handle: LocalH5File) -> Callable[[], bool]:
    ref = weakref.ref(handle)

    def modified() -> bool:
        target = ref()
        return False if target is None else target.modified()

    return modified


class LocalH5File(FileHandle):
    """A local (or network-mounted) HDF5 file opened read-only through h5py."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        budget: MemoryBudget,
        *,
        max_open_datasets: int = MAX_OPEN_DATASETS,
        metadata_cache_max: int = MDC_MAX_SIZE,
        metadata_slack: int = 0,
    ) -> None:
        """``metadata_cache_max`` caps HDF5's metadata cache for this file (applied after every
        open and refresh; :data:`WORKER_MDC_MAX` in the background worker), between 1 KiB and
        :data:`MDC_CEILING`. ``metadata_slack`` bytes are reserved on top of what the cache
        holds (:data:`WORKER_MDC_SLACK` in the worker)."""
        super().__init__(path, budget)
        if max_open_datasets < 1:
            raise ValueError(f"max_open_datasets must be at least 1, got {max_open_datasets}")
        if not _MDC_SMALLEST_MAX <= metadata_cache_max <= MDC_CEILING:
            raise ValueError(
                f"metadata_cache_max must be within [{_MDC_SMALLEST_MAX}, {MDC_CEILING}], "
                f"got {metadata_cache_max}"
            )
        if metadata_slack < 0:
            raise ValueError(f"metadata_slack must be non-negative, got {metadata_slack}")
        self._max_open = max_open_datasets
        self._mdc_configured = int(metadata_cache_max)
        #: The cap applied: ``_mdc_configured`` or a raise, kept across refresh().
        self._mdc_applied = self._mdc_configured
        self._metadata_slack = int(metadata_slack)
        self._locking = True
        self._lock = threading.RLock()
        self._share = _share_for(budget)
        self._file: Any = None
        self._pool: DatasetPool | None = None
        self._mdc_lease: BudgetLease | None = None
        self._unsubscribe: Callable[[], None] | None = None

    @property
    def is_open(self) -> bool:
        return self._file is not None

    @property
    def metadata_cache_bytes(self) -> int:
        """Bytes reserved in ``hdf5_caches`` for this file's metadata cache: what HDF5's
        adaptive cache holds (see :func:`_metadata_cache_bytes`) plus ``metadata_slack``, as
        last measured (every :meth:`h5`, :meth:`dataset_for_read`,
        :meth:`metadata_cache_status` and :meth:`raise_metadata_cache` call measures again);
        0 when closed."""
        lease = self._mdc_lease
        return lease.nbytes if lease is not None else 0

    @property
    def locking(self) -> bool:
        """Whether the open used HDF5's file locking: ``False`` when another program's lock
        made it retry with ``locking=False`` (see :attr:`notice`), and for every SWMR read on
        Windows (:func:`_attempt_plan`). ``True`` before the first open."""
        return self._locking

    def metadata_cache_status(self) -> MdcStatus:
        """HDF5's metadata-cache sizes for this file now; the reservation is measured again
        too (as by :meth:`h5`). Raises :class:`TinyH5Error` if the file is closed."""
        with self._lock:
            file = self._require_file()
            self._sync_metadata_locked()
            try:
                max_size, min_clean, cur_size, entries = (int(v) for v in file.id.get_mdc_size())
            except Exception as exc:
                raise translate_hdf5_error(exc, path=self._path) from exc
            return MdcStatus(max_size, min_clean, cur_size, entries, self._mdc_applied)

    def raise_metadata_cache(self, max_size: int) -> int:
        """Raise this file's metadata-cache maximum to ``max_size``, clamped to
        ``[metadata_cache_max, MDC_CEILING]``; never lowers it. Only the maximum changes (HDF5's
        minimum and starting sizes stay). The cap is applied again after every :meth:`refresh`
        (a :meth:`close` returns to ``metadata_cache_max``), and the reservation is measured
        again. Returns the maximum applied now. Raises :class:`TinyH5Error` if the file is
        closed or HDF5 refuses the change (the cap then stays as it was)."""
        with self._lock:
            file = self._require_file()
            target = clamp(int(max_size), self._mdc_configured, MDC_CEILING)
            if target > self._mdc_applied:
                try:
                    config = file.id.get_mdc_config()
                    config.max_size = target
                    file.id.set_mdc_config(config)
                except Exception as exc:
                    raise translate_hdf5_error(exc, path=self._path) from exc
                log.info(
                    "raised the metadata cache of %s from %s to %s",
                    self._path,
                    fmt_bytes(self._mdc_applied),
                    fmt_bytes(target),
                )
                self._mdc_applied = target
            self._sync_metadata_locked()
            return self._mdc_applied

    @property
    def pool(self) -> DatasetPool:
        """The pool of datasets opened for reading (replaced by :meth:`refresh`)."""
        with self._lock:
            return self._require_pool()

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> None:
        """Sniff, identify and open the file read-only (see the module docstring for the
        fallbacks). Raises :class:`NotHDF5Error`, :class:`FileOpenError`,
        :class:`CorruptFileError` or another :class:`TinyH5Error`; nothing stays reserved on
        failure."""
        with self._lock:
            if self._file is None:
                self._open_locked()

    def close(self) -> None:
        with self._lock:
            if self._file is None:
                return
            key = self.key
            self._teardown_locked()
            self._generation += 1
            self._mdc_applied = self._mdc_configured
        self._emit(self._listeners_snapshot(close=True), key)

    def refresh(self) -> None:
        """Close and reopen the file so every object's metadata is read again (new
        :class:`FileKey`; the file may have been replaced). Works the same in SWMR mode, where
        newly appended data becomes visible. If reopening fails the handle stays closed, close
        listeners run, and the error is raised."""
        error: Exception | None = None
        with self._lock:
            self._require_file()
            old_key = self.key
            self._teardown_locked()
            try:
                self._open_locked()
            except Exception as exc:
                error = exc
                self._mdc_applied = self._mdc_configured  # closed now, as after close()
            finally:
                self._generation += 1
        self._emit(self._listeners_snapshot(close=error is not None), old_key)
        if error is not None:
            raise error

    # ------------------------------------------------------------------ access
    def h5(self) -> Any:
        """The ``h5py.File``, for metadata access only. Pooled datasets with external raw
        storage are closed first: they use the ``${ORIGIN}`` external-file prefix, and HDF5
        refuses another open of a dataset with a different prefix while it is open. The
        metadata-cache reservation is measured again first (the last metadata call may have
        grown the cache), which may close least recently used pooled datasets to make room."""
        with self._lock:
            file = self._require_file()
            self._sync_metadata_locked()
            if self._pool is not None:
                self._pool.close_external()
            return file

    def dataset_for_read(self, path: str, *, cache_allowance: int = 0) -> Any:
        """The pooled ``h5py.Dataset`` at ``path`` (see :meth:`DatasetPool.get`, also for
        ``cache_allowance``). It stays valid until the pool evicts it (also to make room for
        another reservation on the same budget, in this file or another one: the next
        :meth:`h5` or :meth:`dataset_for_read` call), :meth:`refresh` or :meth:`close`, a change
        of the ``hdf5_caches`` limit, a raised read or :meth:`release_raised_cache` reopening
        it, or, for datasets with external raw storage only, the next :meth:`h5` call; fetch it
        right before each use, with no other pool call in between (:meth:`rdcc_for` included:
        any pool call may apply a pending budget change by closing every pooled dataset)."""
        with self._lock:
            pool = self._require_pool()
            self._sync_metadata_locked()  # may close pooled datasets to make room: before get
            if cache_allowance:
                return pool.get(path, cache_allowance=cache_allowance)
            return pool.get(path)

    def release_raised_cache(self, path: str) -> bool:
        """See :meth:`FileHandle.release_raised_cache` (:meth:`DatasetPool.release_raised`); a
        closed handle holds none (``False``)."""
        with self._lock:
            pool = self._pool
            if self._file is None or pool is None:
                return False
            return pool.release_raised(path)

    def rdcc_for(self, path: str) -> RdccParams | None:
        with self._lock:
            return self._require_pool().rdcc_for(path)

    def alive(self) -> bool:
        """:attr:`path` still names the file that was opened (same inode and device): ``False``
        once it was deleted, moved or replaced, or a symlink on the way now points elsewhere."""
        key = self._key
        if key is None:
            return False
        now = self._stat_path()
        return now is not None and now[2:] == (key.inode, key.dev)

    # ------------------------------------------------------------------ internals
    def _require_file(self) -> Any:
        if self._file is None:
            raise TinyH5Error(f"'{self.display_name}' is closed.")
        return self._file

    def _require_pool(self) -> DatasetPool:
        pool = self._pool
        if self._file is None or pool is None:
            raise TinyH5Error(f"'{self.display_name}' is closed.")
        return pool

    def _sniff(self, os_path: str) -> Detected:
        try:
            detected = sniff_format(os_path)
        except (OSError, ValueError) as exc:
            raise _os_open_error(self._path, exc) from exc
        if detected.kind != "hdf5":
            raise unsupported_error(self._path, detected)
        return detected

    def _open_hdf5(self, os_path: str, version: int | None, flags: int) -> tuple[Any, _Attempt]:
        failures: list[tuple[_Attempt, Exception]] = []
        for attempt in _attempt_plan(version, flags):
            try:
                return _h5py_open(os_path, attempt), attempt
            except Exception as exc:
                retryable = _is_lock_error(exc) or _is_write_flag_error(exc)
                if not failures and not retryable:
                    raise translate_hdf5_error(exc, path=self._path) from exc
                failures.append((attempt, exc))
                if not retryable:
                    break
        raise _writer_error(self._path, failures)

    def _open_locked(self) -> None:
        raise_open_file_limit_once()
        os_path = hdf5_path(self._path)
        detected = self._sniff(os_path)
        userblock = detected.userblock or 0
        try:
            key = FileKey.from_path(os_path)
            version, flags = read_superblock_status(os_path, userblock)
        except (OSError, ValueError) as exc:
            raise _os_open_error(self._path, exc) from exc
        lease = self._reserve_metadata(FILE_OVERHEAD + MDC_INITIAL_SIZE + self._metadata_slack)
        file: Any = None
        opened = False
        try:
            file, attempt = self._open_hdf5(os_path, version, flags)
            try:
                _cap_metadata_cache(file.id, self._mdc_applied)
            except Exception:
                log.warning("could not cap the metadata cache of %s", self._path, exc_info=True)
            pool = DatasetPool(
                file,
                self._budget,
                max_open=self._max_open,
                file_path=self._path,
                alive=_weak_alive(self),
                modified=_weak_modified(self),
            )
            opened = True
        finally:
            if not opened:  # whatever failed, nothing stays open or reserved
                if file is not None:
                    _close_file_quietly(file, self._path)
                lease.release()
        self._file = file
        self._pool = pool
        self._mdc_lease = lease
        self._key = key
        self._userblock = userblock
        self._swmr_capable = version is not None and version >= 3
        self._is_swmr = attempt.swmr
        self._locking = attempt.locking
        self._notice = attempt.notice
        self._unsubscribe = _subscribe_weakly(self)
        self._sync_metadata_locked()
        if self._notice is not None:
            log.info("opened %s with %s: %s", self._path, attempt.label, self._notice)

    def _reserve_metadata(self, nbytes: int) -> BudgetLease:
        """Reserve ``nbytes`` for this file's metadata cache. Reading metadata never fails on
        budget (``force=True``), but pooled chunk caches in any file, least recently used
        first, are closed to make room."""
        with self._share.lock:
            self._share.make_room(self._budget, nbytes)
            return self._budget.reserve(HDF5_CACHES, nbytes, force=True)

    def _sync_metadata_locked(self) -> None:
        """Make the metadata-cache reservation match what HDF5's cache may hold now."""
        file, lease = self._file, self._mdc_lease
        if file is None or lease is None:
            return
        try:
            nbytes = _metadata_cache_bytes(file.id) + self._metadata_slack
        except Exception:
            log.debug("could not measure the metadata cache of %s", self._path, exc_info=True)
            return
        if nbytes < lease.nbytes:
            lease.shrink(nbytes)
        elif nbytes > lease.nbytes:
            with self._share.lock:
                self._share.make_room(self._budget, nbytes - lease.nbytes)
                lease.grow(nbytes - lease.nbytes, force=True)

    def _teardown_locked(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()
        file, self._file = self._file, None
        if file is not None:
            _close_file_quietly(file, self._path)
        lease, self._mdc_lease = self._mdc_lease, None
        if lease is not None:
            lease.release()

    def _on_budget_change(self, snapshot: BudgetSnapshot) -> None:
        pool = self._pool
        if pool is not None:
            pool.note_budget(snapshot)

    def __repr__(self) -> str:
        state = "open" if self.is_open else "closed"
        mode = ", swmr" if self._is_swmr else ""
        return f"LocalH5File({self._path!r}, {state}{mode}, generation={self._generation})"


def open_file(path: str | os.PathLike[str], budget: MemoryBudget, **kwargs: Any) -> LocalH5File:
    """Create a :class:`LocalH5File` (``kwargs`` go to its constructor) and open it."""
    handle = LocalH5File(path, budget, **kwargs)
    handle.open()
    return handle

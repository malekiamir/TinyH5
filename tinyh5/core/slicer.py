"""The only code that reads dataset values.

Every value TinyH5 shows comes through :class:`Slicer`. A read is planned, priced and refused
before any data is touched, then done block by block so that memory stays bounded:

1. ``check_alive`` (a deleted or replaced file gives :class:`FileGoneError`) and a check that
   no other program changed the file since it was opened or refreshed
   (:class:`FileChangedError`; SWMR files excepted, which their writer changes all along), then
   the dataset's :class:`~tinyh5.core.nodeinfo.NodeInfo` (cached per file, path and
   generation, within the ``decoded_strings`` account). Groups, datatypes and links that reach
   nothing are refused; so are types that cannot be read, and (unless the request allows it)
   datasets whose filters are not available, before any data call.
2. The memory dtype: the type's ``read_dtype`` (native byte order wherever HDF5 can convert),
   or a packed structured subset in the requested field order. Byte orders HDF5 cannot convert
   (big-endian bitfields, HDF5 2.0 native complex, NumPy datetimes stored as opaque) are read
   in file order and byte-swapped in place afterwards. Types h5py cannot map (x87 long double,
   odd-sized integers, complex32, compounds holding them) and types with no conversion path at
   all (HDF5 TIME, tagged OPAQUE) are read through ``DatasetID.read`` with a memory type built
   member by member: the file's own type for raw members, h5py's type for the rest.
3. Blocks: on the chunk grid for chunked data (:func:`plan_chunk_blocks`), slabs otherwise
   (:func:`plan_slab_blocks`; clipped to the selected rows for virtual datasets, where every
   row read may open another source file; for contiguous data of two or more dimensions a
   block spans at most :data:`SLAB_SPAN_MAX_BYTES` of the file). Variable-length and object
   data is capped by bytes, not rows: a per-dataset estimator probes at most 64 elements once
   and then follows the blocks it reads with an exponential moving average. The probe runs
   only after the read was priced and checked with a default of :data:`DEFAULT_OBJECT_BYTES`
   per object (so a chunk too large for the budget is refused before any value is touched);
   the read is then priced again.
4. Cost: :func:`~tinyh5.core.cost.estimate` with the pooled dataset's chunk cache (for a
   virtual dataset: the chunks and filters of the source datasets the selection touches, read
   from their creation properties, and the source files held open); while the peak exceeds
   the free budget the block target is halved (down to ``MIN_BLOCK_BYTES``), then a virtual
   dataset holds fewer sources open at once; then :func:`~tinyh5.core.cost.check` refuses
   what still does not fit. The peak is reserved in ``read_scratch`` (borrowing from the rest
   of the budget) for the duration of the read.
5. Per block: a :class:`~tinyh5.core.blockcache.BlockCache` hit, or fill values for a chunk that
   was never written or for a contiguous dataset whose storage was never allocated (no data
   call and no cache entry; the chunks holding data are listed once per file generation), or
   one read through the pooled dataset (h5py's
   ``dset[...]`` / ``dset.astype(...)[...]``, which converts byte order and selects compound
   members inside one ``H5Dread``). Read blocks are cached; their selected part is copied into
   a fresh output array. The lease then shrinks to the output's measured size. The pooled
   dataset is fetched again for every block (and right before any other use: every pool call
   may close what the pool handed out before), and a refresh or close of the file during a
   read stops it, as does a change on disk (checked every :data:`CHANGE_CHECK_SECONDS`).
   Virtual datasets are never pooled: the Slicer opens one for each read, cuts blocks so that
   each touches at most :data:`MAX_OPEN_SOURCES` source files (fewer if file descriptors are
   short), and closes and reopens it whenever the next block would take the sources it opened
   past that, so HDF5 closes them.

Everything cached for a file (metadata, estimates, blocks) is dropped when its handle is closed
or refreshed, or when the file is found changed on disk: a new handle on the same unchanged
file starts again at generation 0 with the same key, and the files virtual sources, external
raw storage and external links read may have changed in between.

Plots plan their reads with :meth:`Slicer.fill_runs`: for one 1-D series of a dataset, a
:class:`FillRuns` record of the rows that may hold data (from the written-chunk listing of step
5, which reads share), the fill value every other row reads as, and the storage facts a scan
plans with (layout, chunk extent, decoded bytes per chunk and per row). It reads no values:
through :meth:`iter_blocks` the fill blocks of a 10^10-row column of unwritten chunks would take
about 145 s, and the 2.68 × 10^10 rows of an unallocated 200 GB contiguous dataset about 5.9 s.
Images plan theirs with :meth:`Slicer.plane_tiles` (Milestone 5a): for one 2-D plane, a
:class:`PlaneTiles` record of the tiles (the plane's parts of chunks) that hold data, from the
same listing, so overviews, detail regions and exports never read an unwritten tile (260 fill
tiles of ``/sparse`` took 2.0 s through :meth:`read`).

pandas tables (Milestone 5b) are read through *table targets*, ``"<group>\x00table"`` and
``"<group>\x00index"`` (``core.adapters.table_target``; HDF5 names cannot hold a NUL, so no
object of a file has such a path and no such path ever reaches HDF5). :meth:`Slicer.info`,
:meth:`Slicer.read`, :meth:`Slicer.vlen_estimate` and :meth:`Slicer.fill_runs` resolve one with
the key's plan (:meth:`Slicer.table_plan`, ``core.tables``), kept per file generation in an LRU
of :data:`TABLE_PLAN_ENTRIES` within ``decoded_strings`` (never forced; refusals kept too);
a target is read with one read of each source dataset it needs. :meth:`Slicer.plan`,
:meth:`Slicer.iter_blocks` and :meth:`Slicer.plane_tiles` refuse a target (``ValueError``).

A read that carries an approved temporary budget raise (``allow_temporary_budget``) fetches
its dataset from the pool with that ``cache_allowance``: a filtered dataset whose chunks bypass
the chunk cache then gets a one-chunk cache, reserved beyond the budget, so each chunk is
decoded once rather than once per block (see
:meth:`~tinyh5.core.filehandle.FileHandle.dataset_for_read`). It stays until the caller ends
the raise with :meth:`~tinyh5.core.filehandle.FileHandle.release_raised_cache`. The first such
read is priced as a bypassing read (two chunks of decode memory); later reads of the dataset
with an allowance are priced with the cache (one chunk) and count the cache's reservation as
part of the approved raise.

Facts measured with h5py 3.16 / HDF5 2.0 (macOS arm64) that this module relies on:

* h5py returns the elements of big-endian variable-length sequences of numbers labelled native
  but holding big-endian bytes, whether read plainly, through ``astype`` or inside a compound.
  The Slicer checks once per process (an in-memory file, 0.6 ms) whether this h5py does so, and
  swaps such elements in place when it does. Sequences of big-endian compounds come back right,
  labelled big-endian (swapping them again gave -402456576 for 1000).
* A tagged OPAQUE dataset cannot be read with h5py's (untagged) ``V<n>`` memory type ("no
  appropriate function for conversion path"); neither can HDF5 TIME. The file type as memory
  type gives the raw bytes. A raw read of variable-length data would hand out heap pointers,
  so raw reads are only used for TIME/OPAQUE/unknown members.
* complex32 (HDF5 2.0 native complex of two float16) widens only through
  ``h5t.NATIVE_FLOAT_COMPLEX``; an x87 member inside a compound converts to float64 when the
  compound memory type has a ``NATIVE_DOUBLE`` member at that name.
* ``H5Dget_chunk_info_by_coord`` walks the chunk index up to the chunk it looks for: 0.8 µs
  for the first of 20,000 chunks, 909 µs (fixed array) or 195 µs (v1 B-tree) for the last,
  7 ms for the last of 131,072. Asked once per chunk, reading all 20,000 took 12.1 s (fixed
  array) or 4.2 s (v1 B-tree); with the written chunks listed once instead, 0.5 s. One
  ``H5Dchunk_iter`` walk lists them (0.36 µs per chunk: 42 ms for 112,347), and
  ``H5Dget_num_chunks`` counts them (0.9 ms for 17,142, 8 ms for 112,347); an unfiltered chunk
  always takes exactly its size, so the stored size counts those for free. ``searchsorted`` in
  the sorted list then answers in 0.8 µs.
* With fill time "never", HDF5 writes nothing into the output for storage that was never
  written: a chunk never written or a contiguous dataset never allocated left whatever the
  buffer held (h5py's own reads allocate with ``np.zeros``).
* Reading an unallocated contiguous dataset kept a 2 MiB block of fill values in the block
  cache per read: 500 random jumps over a 200 GB one reached 946 MB of RSS. Such blocks are
  served from the fill value without a data call and without a cache entry.
* ``np.empty`` of an output that holds Python objects sets each object field to ``None``
  element by element, holding the GIL: 28.21 ms for 65,536 rows of a 7-field table with one
  string field, against 1.69 ms for ``np.zeros`` (whose zeroed pointers read as ``None``).
* A 2-D contiguous slab spans whole rows of the file between its first and last element: a
  40 × 15 window of a 2,048 × 32,768 float64 dataset read in 2 MiB blocks took 9.92 ms
  (262 ms cold) against 0.45 ms for the window alone.
* ``H5Dget_storage_size`` and ``H5Dget_num_chunks`` walk the whole chunk index holding the GIL
  (37.9 ms at 400,000 chunks); an ``H5Dchunk_iter`` walk calls back into Python per chunk, so
  other threads run (155 ms for the same index, a 1 ms ticker late by at most 5.16 ms).
* A missing virtual-dataset source reads as the VDS fill value. A missing external raw-data file
  fails every read of the dataset ("unable to open external raw data file"), even of a
  selection that lies entirely in a segment whose file exists.
* Copying another version over an open file keeps its inode, so the handle stays "alive",
  while HDF5 goes on reading at the addresses it knew: values of neither version, without any
  error. Checking a local file's size and time (``os.stat``) takes 1.8 µs; on network storage
  it may take far longer, hence the interval between checks during a read.
* HDF5 opens a virtual dataset's source file when a read first touches it and keeps it open
  until the virtual dataset is closed: a full read of 300 sources held 305 file descriptors and
  166.5 MiB (568 KiB per source); closing the dataset gave the descriptors back and the next
  read reused the memory, while closing a second open of it changed nothing (HDF5 shares one
  dataset object). A source HDF5 cannot open (no file
  descriptor left, permission denied, no such dataset in the file) reads as the fill value
  without an error: under a 128-descriptor limit, 2,816 of 4,800 rows of a 300-source VDS
  came back as fill. A source file that is not HDF5 fails the read.
* The sources inherit the virtual dataset's 0-byte chunk cache, so each source chunk a read
  touches is decoded whole: reading 4 elements through a VDS over 128 MiB gzip chunks grew
  RSS by 131 MiB. Reading a source's creation properties takes 0.075 ms; reopening a virtual
  dataset 0.6 µs per mapping (33 ms for 50,000), its mapping table 3.6 µs per mapping.
"""

from __future__ import annotations

import contextlib
import enum
import errno as errno_mod
import functools
import logging
import math
import operator
import os
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Final, Literal

import h5py
import numpy as np
from h5py import h5d, h5f, h5i, h5p, h5s, h5t
from numpy.typing import NDArray

from tinyh5.core.adapters import (
    TablePart,
    TablePlan,
    metadata_reason,
    split_target,
    table_kind,
)
from tinyh5.core.blockcache import ENTRY_OVERHEAD, BlockCache, BlockKey
from tinyh5.core.budget import (
    DECODED_STRINGS,
    HDF5_CACHES,
    READ_SCRATCH,
    BudgetLease,
    MemoryBudget,
)
from tinyh5.core.cost import (
    SOURCE_FILE_OVERHEAD,
    CostInputs,
    LayoutName,
    ReadCost,
    check,
    estimate,
    headroom,
)
from tinyh5.core.dtypes import DtypeInfo, repair_vlen, swapped_vlen_paths
from tinyh5.core.errors import (
    BrokenLinkError,
    BudgetExceededError,
    CorruptFileError,
    FieldNotFoundError,
    FileChangedError,
    FileOpenError,
    FilterUnavailableError,
    LinkedFileError,
    NotADatasetError,
    NotHDF5Error,
    SelectionError,
    TableRefusedError,
    TinyH5Error,
    UnsupportedDtypeError,
    describe_exception,
    translate_hdf5_error,
)
from tinyh5.core.filehandle import (
    VIRTUAL_RDCC,
    FileHandle,
    FileKey,
    RdccParams,
    hdf5_path,
    raise_open_file_limit_once,
    rdcc_footprint,
)
from tinyh5.core.filters import FilterInfo, filters_of
from tinyh5.core.gilpace import YIELD_EVERY, yield_point
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    FillInfo,
    Layout,
    NodeInfo,
    NodeKind,
    inspect_node,
    normalize_path,
)
from tinyh5.core.selection import (
    BLOCK_TARGET_BYTES,
    MIN_BLOCK_BYTES,
    Block,
    BlockPlan,
    NormSel,
    Selection,
    SelItem,
    intersect,
    normalize_selection,
    plan_chunk_blocks,
    plan_slab_blocks,
)
from tinyh5.core.sniff import sniff_format
from tinyh5.core.util import (
    NDARRAY_OVERHEAD,
    MiB,
    ceil_div,
    iprod,
    measure_graph_bytes,
    measure_object_bytes,
    open_file_count,
    open_file_limit,
)

__all__ = [
    "CHANGE_CHECK_SECONDS",
    "DEFAULT_OBJECT_BYTES",
    "FD_RESERVE",
    "MAX_INDEXED_CHUNKS",
    "MAX_OPEN_SOURCES",
    "SLAB_SPAN_MAX_BYTES",
    "TABLE_PLAN_ENTRIES",
    "VLEN_EMA_ALPHA",
    "VLEN_PROBE_ELEMENTS",
    "FillRuns",
    "PlaneTiles",
    "ReadPlan",
    "ReadRequest",
    "ReadResult",
    "Slicer",
    "StorageLayout",
]

log = logging.getLogger(__name__)

#: Elements the variable-length estimator reads once per dataset (and field set).
VLEN_PROBE_ELEMENTS: Final = 64
#: Weight of each newly read block in the estimator's moving average.
VLEN_EMA_ALPHA: Final = 0.25
#: Bytes assumed per Python object before anything was measured (``plan()`` never reads data).
#: Measured with ``measure_object_bytes``: a 10-character bytes object takes 43 bytes, a 10-int32
#: vlen element 152, an h5py Reference 56; big_table's notes average 76.
DEFAULT_OBJECT_BYTES: Final = 128
#: The second probe stage reads at most this fraction of the free budget. It binds only when
#: 63 elements hold more than that in Python objects: above 520 KiB per element with 256 MiB
#: free, where big_table's notes average 76 bytes. It guards against huge elements (vlen arrays
#: of millions of items) and does not tune ordinary reads.
_PROBE_BUDGET_DIVISOR: Final = 8
#: Source files of a virtual dataset one read lets HDF5 hold open at once. HDF5 opens a source
#: when a read first touches it and closes it only with the virtual dataset, at one file
#: descriptor and about 570 KiB each; a source it cannot open, for want of descriptors too,
#: reads as the fill value without any error. Reads therefore go in groups of blocks touching
#: at most this many source files, the virtual dataset closed in between. A full read of a
#: 300-source VDS (16 × 4 float32 per source) took 29.4, 17.8, 16.4, 15.9 and 17.4 ms in groups
#: of 4, 16, 32, 64 and 300 sources; 32 is on the plateau at 20 MiB of HDF5 memory.
MAX_OPEN_SOURCES: Final = 32
#: Descriptors left for everything else (other files, Qt, sockets) when the open-file limit
#: sets the group size: a quarter of the limit, at most this many.
FD_RESERVE: Final = 64
#: Most written chunks of one dataset the Slicer lists to serve unwritten chunks as fill values
#: without a data call; beyond this HDF5 reads them as the fill value itself. Listing takes
#: 0.36 µs per chunk (24 ms for this many) and keeps 8 bytes per chunk (512 KiB).
MAX_INDEXED_CHUNKS: Final = 1 << 16
#: Chunks asked for, spread over a large chunk grid, before its written chunks are listed: all
#: of them written, the dataset counts as full and is not listed (:func:`_looks_full`).
_FULL_SAMPLES: Final = 16
#: Bytes of the file one block of a contiguous dataset of two or more dimensions may span
#: (:func:`plan_slab_blocks`' ``max_span_bytes``): the 40 × 15 window over 2,048 × 32,768 float64
#: then reads 32-row blocks (7.75 MiB each) instead of all 2,048 rows, and a 256 × 64 slider tile
#: of a (4, 1024, 4096) float64 stack one 256-row block (0.53 ms).
SLAB_SPAN_MAX_BYTES: Final = 8 * MiB
#: Seconds between checks, during a read, that no other program changed the file: one
#: ``os.stat`` per block (1.8 µs locally) would add up on network storage.
CHANGE_CHECK_SECONDS: Final = 0.1
#: Tiles :meth:`PlaneTiles.tiles_in` lists at most for a plane whose tiles are not listed
#: (16 B each: 64 MiB): callers ask for the tiles of one band or region, never of a whole
#: unlisted plane of 10**9 tiles.
_TILES_IN_MAX: Final = 1 << 22
#: NodeInfo snapshots (with their lists of written chunks) and estimates kept, least recently
#: used dropped first; snapshots also within what ``decoded_strings`` lets them reserve.
_INFO_ENTRIES: Final = 512
_ESTIMATE_ENTRIES: Final = 1024
#: Virtual-dataset mapping tables and inspected source datasets kept.
_VMAP_ENTRIES: Final = 16
_SOURCE_ENTRIES: Final = 65_536
#: Plans of pandas tables kept (Milestone 5b, 3.6.2 #4), least recently used dropped first,
#: within what ``decoded_strings`` lets them reserve (never forced), with their synthetic
#: NodeInfos; refusals (``TableRefusedError``) are kept in the same cache.
TABLE_PLAN_ENTRIES: Final = 64
#: Bytes a kept refusal holds besides its reason text (key, entry, its slot in the cache).
_REFUSAL_BYTES: Final = 160

_ORIGIN: Final = b"${ORIGIN}"
_UNLIMITED: Final = int(h5s.UNLIMITED)
_MAX_LINEAR: Final = int(np.iinfo(np.int64).max)

_COMPLEX_CLASS: Final = int(getattr(h5t, "COMPLEX", 11))
_KIND_WORDS: Final = {
    NodeKind.GROUP: "group",
    NodeKind.DATATYPE: "named datatype",
    NodeKind.SOFT_LINK: "soft link",
    NodeKind.EXTERNAL_LINK: "external link",
    NodeKind.UNKNOWN_LINK: "user-defined link",
}

#: How a dataset stores its values, as :class:`FillRuns` reports it (virtual datasets have none).
type StorageLayout = Literal["chunked", "contiguous", "compact"]
_STORAGE_LAYOUTS: Final[frozenset[str]] = frozenset({"chunked", "contiguous", "compact"})

type _Method = Literal["plain", "astype", "lowlevel"]
type _Source = Literal["hit", "fill", "read"]
type _InfoKey = tuple[FileKey, str, int]
type _EstimateKey = tuple[FileKey, str, tuple[str, ...] | None]
type _SourceKey = tuple[FileKey, str, int, _SourceRef]
type _TypeKey = tuple[str, str, int]
type _PlanKey = tuple[FileKey, str, int]


# ------------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class ReadRequest:
    """What to read. ``selection`` follows NumPy basic indexing (ints and slices with a
    positive step; ``None`` reads everything). ``fields`` names top-level compound members; the
    output is then a structured array with exactly those members, in that order."""

    path: str
    selection: SelItem | Selection | None = None
    fields: tuple[str, ...] | None = None
    allow_temporary_budget: int = 0  #: extra bytes the user approved for this read
    allow_unavailable_filters: bool = False  #: try anyway (unwritten chunks still read)
    use_cache: bool = True
    native: bool = True  #: native byte order (False keeps the file's order where possible)
    block_axis: int = 0
    target_block_bytes: int = BLOCK_TARGET_BYTES
    max_total_work: int | None = None

    def __post_init__(self) -> None:
        path: object = self.path
        if not isinstance(path, str):
            raise TypeError(f"ReadRequest.path must be a str, not {type(path).__name__}")
        fields: object = self.fields
        if fields is not None:
            if isinstance(fields, str):
                fields = (fields,)
            elif isinstance(fields, Iterable):
                fields = tuple(fields)
            else:
                raise TypeError("ReadRequest.fields must be a sequence of field names or None")
            for name in fields:
                if not isinstance(name, str):
                    raise TypeError(f"field names must be str, got {name!r}")
            if not fields:
                raise SelectionError("fields must name at least one compound member")
            seen: set[str] = set()
            for name in fields:
                if name in seen:
                    raise SelectionError(f"field '{name}' is requested more than once")
                seen.add(name)
            object.__setattr__(self, "fields", fields)
        for name in ("allow_temporary_budget", "block_axis", "target_block_bytes"):
            try:
                value = operator.index(getattr(self, name))
            except TypeError:
                raise TypeError(f"ReadRequest.{name} must be an int") from None
            object.__setattr__(self, name, value)
        if self.allow_temporary_budget < 0:
            raise SelectionError("allow_temporary_budget must be >= 0")
        if self.target_block_bytes < 1:
            raise SelectionError("target_block_bytes must be >= 1")
        if self.max_total_work is not None:
            limit = operator.index(self.max_total_work)
            if limit < 0:
                raise SelectionError("max_total_work must be >= 0")
            object.__setattr__(self, "max_total_work", limit)


@dataclass(frozen=True, slots=True)
class ReadPlan:
    """Everything decided before data is touched (see :meth:`Slicer.plan`).

    ``norm`` is ``None`` for a null dataspace; ``blocks`` is ``None`` when nothing will be read
    (null dataspace or empty selection). ``mem_dtype`` is the dtype of the result. ``direct``
    means blocks are read straight into the output without a block buffer (uncached reads of
    plain numeric data). ``warnings`` are the notes :class:`ReadResult` will carry (type
    conversions, missing virtual-dataset sources, missing external raw-data files).
    """

    request: ReadRequest
    info: NodeInfo
    norm: NormSel | None
    blocks: BlockPlan | None
    mem_dtype: np.dtype[Any]
    cost: ReadCost
    direct: bool
    warnings: tuple[str, ...] = ()


@dataclass(slots=True, eq=False)
class ReadResult:
    """A finished read. ``array`` is a fresh, writable array owned by the caller; ``lease``
    holds its measured size in ``read_scratch`` until :meth:`release` (or the end of a
    ``with`` block). ``plan_blocks`` counts the blocks that contributed values, of which
    ``cache_hits`` came from the block cache and ``fill_blocks`` from the fill value of chunks
    that were never written (the rest were read)."""

    array: np.ndarray[Any, Any]
    lease: BudgetLease
    cost: ReadCost
    plan_blocks: int
    cache_hits: int
    fill_blocks: int = 0
    warnings: tuple[str, ...] = ()

    def release(self) -> None:
        """Return the reserved bytes to the budget. Idempotent."""
        self.lease.release()

    def __enter__(self) -> ReadResult:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


@dataclass(frozen=True, slots=True, eq=False)
class FillRuns:
    """Which rows of a 1-D series of a dataset may hold data, and the storage facts that plan its
    reads (:meth:`Slicer.fill_runs`). Rows outside ``written`` read as ``fill`` without any
    data call.

    Rows are the positions along the series' axis, ``0 .. n - 1`` (Python ints; ``written``
    holds them as int64). ``written`` is ``(k, 2)``: sorted, merged, non-empty runs
    ``[r0, r1)`` with gaps between them; ``(0, 2)`` when no row holds data. Chunked runs are cut
    at chunk boundaries along the axis (the last one may end at ``n``). Plain values only, so a
    record may be pickled or passed between threads; compared by identity. The constructor
    checks every field (``TypeError`` / ``ValueError``) and stores ``written`` as a C-contiguous
    int64 array. Thread: any.
    """

    n: int  #: rows along the axis
    #: shape (k, 2): sorted, merged runs [r0, r1); (0, 2) when none
    written: NDArray[np.int64]
    #: What unwritten rows read as: a NumPy scalar of the native read dtype (a record for
    #: compounds); ``None`` if undefined (also with fill time "never", for variable-length and
    #: reference types, and when it cannot be read).
    fill: object
    layout: StorageLayout
    chunk_rows: int  #: chunked: the chunk extent along the axis; else 0
    chunk_bytes: int  #: chunked: decoded bytes of one chunk (all fields); else 0
    row_bytes: int  #: decoded bytes of one row along the axis (all fields): one element
    #: chunked: ``written`` comes from the chunk listing; ``False``: every chunk is treated as
    #: written (no listing: all written, too many, or it failed). Always ``False`` otherwise.
    listed: bool

    def __post_init__(self) -> None:
        n = _count_field("n", self.n)
        if n > _MAX_LINEAR:
            raise ValueError(f"FillRuns.n must fit in int64, got {n}")
        written = _runs_array(self.written, n)
        layout: object = self.layout
        if not isinstance(layout, str) or layout not in _STORAGE_LAYOUTS:
            raise ValueError(f"FillRuns.layout must be one of {sorted(_STORAGE_LAYOUTS)}")
        chunk_rows = _count_field("chunk_rows", self.chunk_rows)
        chunk_bytes = _count_field("chunk_bytes", self.chunk_bytes)
        row_bytes = _count_field("row_bytes", self.row_bytes)
        listed: object = self.listed
        if not isinstance(listed, (bool, np.bool_)):
            raise TypeError("FillRuns.listed must be a bool")
        if row_bytes < 1:
            raise ValueError("FillRuns.row_bytes must be at least 1")
        if layout == "chunked":
            if chunk_rows < 1:
                raise ValueError("chunked FillRuns need chunk_rows >= 1")
            if not listed and not _all_rows(written, n):
                raise ValueError(
                    "an unlisted chunked series treats every chunk as written: written must be "
                    "[[0, n]]"
                )
        elif chunk_rows or chunk_bytes or listed:
            raise ValueError(
                f"{layout} FillRuns have no chunks: chunk_rows and chunk_bytes are 0 and listed "
                "is False"
            )
        for name, value in (
            ("n", n),
            ("written", written),
            ("chunk_rows", chunk_rows),
            ("chunk_bytes", chunk_bytes),
            ("row_bytes", row_bytes),
            ("listed", bool(listed)),
        ):
            object.__setattr__(self, name, value)

    @property
    def constant(self) -> bool:
        """No row holds data: every row reads as :attr:`fill`."""
        return len(self.written) == 0

    def written_rows(self, r0: int, r1: int) -> int:
        """Rows of ``[r0, r1)`` (clipped to ``[0, n)``) that lie in a written run."""
        runs = self._runs_in(r0, r1)
        if runs is None:
            return 0
        lo, hi, seg = runs
        total = int((seg[:, 1] - seg[:, 0]).sum())
        return total - max(0, lo - int(seg[0, 0])) - max(0, int(seg[-1, 1]) - hi)

    def written_chunks(self, r0: int, r1: int) -> int:
        """Chunks of the series that hold rows of ``[r0, r1)`` (clipped to ``[0, n)``) and are
        written (every chunk counts when not :attr:`listed`): what a read of those rows decodes.
        0 for contiguous and compact data."""
        if self.layout != "chunked":
            return 0
        runs = self._runs_in(r0, r1)
        if runs is None:
            return 0
        lo, hi, seg = runs
        rows = self.chunk_rows
        first = np.maximum(seg[:, 0] // rows, lo // rows)
        stop = np.minimum(-(-seg[:, 1] // rows), -(-hi // rows))
        return int(np.maximum(stop - first, 0).sum())

    def _runs_in(self, r0: int, r1: int) -> tuple[int, int, NDArray[np.int64]] | None:
        """``(lo, hi, runs)``: the range clipped to ``[0, n]`` and the runs that overlap it;
        ``None`` when none does."""
        lo = min(max(operator.index(r0), 0), self.n)
        hi = min(max(operator.index(r1), lo), self.n)
        if hi <= lo:
            return None
        written = self.written
        i0 = int(np.searchsorted(written[:, 1], lo, side="right"))
        i1 = int(np.searchsorted(written[:, 0], hi, side="left"))
        if i1 <= i0:
            return None
        return lo, hi, written[i0:i1]


def _count_field(name: str, value: object) -> int:
    """A non-negative int field of :class:`FillRuns` (bools refused)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"FillRuns.{name} must be an int, not {type(value).__name__}")
    count = int(value)
    if count < 0:
        raise ValueError(f"FillRuns.{name} must be >= 0, got {count}")
    return count


def _all_rows(written: NDArray[np.int64], n: int) -> bool:
    """``written`` is the one run ``[0, n)`` (no run at all when ``n`` is 0)."""
    if n == 0:
        return len(written) == 0
    return len(written) == 1 and int(written[0, 0]) == 0 and int(written[0, 1]) == n


def _runs_array(value: object, n: int) -> NDArray[np.int64]:
    """``value`` as a C-contiguous int64 ``(k, 2)`` array of sorted, merged, non-empty runs
    within ``[0, n]``; ``TypeError`` / ``ValueError`` otherwise."""
    raw = np.asarray(value)
    if raw.size == 0:
        if raw.ndim == 2 and raw.shape[1] != 2:
            raise ValueError("FillRuns.written must have shape (k, 2)")
        return np.zeros((0, 2), dtype=np.int64)
    if raw.dtype.kind not in "iu":
        raise TypeError(f"FillRuns.written must hold integers, not {raw.dtype}")
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError(f"FillRuns.written must have shape (k, 2), not {raw.shape}")
    if raw.dtype.kind == "u" and int(raw.max()) > _MAX_LINEAR:
        raise ValueError("FillRuns.written rows must fit in int64")
    runs: NDArray[np.int64] = np.ascontiguousarray(raw, dtype=np.int64)
    starts, stops = runs[:, 0], runs[:, 1]
    if (
        int(starts[0]) < 0
        or int(stops[-1]) > n
        or bool(np.any(starts >= stops))
        or bool(np.any(starts[1:] <= stops[:-1]))
    ):
        raise ValueError(
            "FillRuns.written must hold sorted, merged, non-empty runs [r0, r1) within [0, n]"
        )
    return runs


@dataclass(frozen=True, slots=True, eq=False)
class PlaneTiles:
    """Which tiles of a 2-D plane of a dataset hold data, from metadata only. Thread: any.

    A plane is the dataset's elements along its row and column dimensions at one index of every
    other dimension (:meth:`Slicer.plane_tiles`); a tile is the plane's part of one chunk.
    ``written`` lists the tiles holding data as ``(tile_row, tile_col)`` pairs (a chunk that
    spans several planes counts for each plane it covers); tiles outside it read as ``fill``
    without any data call (rule 51). Unchunked data has one tile, the whole plane
    (``tile_rows`` and ``tile_cols`` 0, ``written`` ``None``), unless its storage was never
    allocated. Plain values only (picklable, passes ``check_plain``); compared by identity. The
    constructor checks every field (``TypeError`` / ``ValueError``) and stores ``written`` as a
    read-only C-contiguous int64 array.
    """

    rows: int  #: extent of the plane's row dimension
    cols: int  #: extent of the plane's column dimension
    tile_rows: int  #: chunk extent on the row dimension; 0 unchunked
    tile_cols: int  #: chunk extent on the column dimension; 0 unchunked
    #: ``(k, 2)``: sorted unique ``(tile_row, tile_col)`` holding data in this plane; ``None``:
    #: every tile counts as written (not listed: all written, too many to list, or unchunked).
    written: NDArray[np.int64] | None
    #: As :attr:`FillRuns.fill`: what unwritten tiles read as (a NumPy scalar of the native read
    #: dtype), or ``None`` when undefined.
    fill: object
    layout: StorageLayout
    #: Decoded bytes of one tile: one chunk (all the chunks across the channel dimension of an
    #: RGB image, :meth:`Slicer.plane_tiles`); 0 unchunked.
    chunk_bytes: int
    #: Bytes of one element of the plane (all channels: one pixel of RGB is 3 elements).
    item_bytes: int
    #: Unchunked: storage allocated (``False``: every pixel is fill). Always ``True`` chunked.
    allocated: bool

    def __post_init__(self) -> None:
        rows = _tiles_field("rows", self.rows)
        cols = _tiles_field("cols", self.cols)
        if rows > _MAX_LINEAR or cols > _MAX_LINEAR:
            raise ValueError("PlaneTiles.rows and cols must fit in int64")
        tile_rows = _tiles_field("tile_rows", self.tile_rows)
        tile_cols = _tiles_field("tile_cols", self.tile_cols)
        chunk_bytes = _tiles_field("chunk_bytes", self.chunk_bytes)
        item_bytes = _tiles_field("item_bytes", self.item_bytes)
        layout: object = self.layout
        if not isinstance(layout, str) or layout not in _STORAGE_LAYOUTS:
            raise ValueError(f"PlaneTiles.layout must be one of {sorted(_STORAGE_LAYOUTS)}")
        allocated: object = self.allocated
        if not isinstance(allocated, (bool, np.bool_)):
            raise TypeError("PlaneTiles.allocated must be a bool")
        if item_bytes < 1:
            raise ValueError("PlaneTiles.item_bytes must be at least 1")
        written: NDArray[np.int64] | None = None
        if layout == "chunked":
            if tile_rows < 1 or tile_cols < 1:
                raise ValueError("chunked PlaneTiles need tile_rows and tile_cols >= 1")
            if not allocated:
                raise ValueError("chunked PlaneTiles are always allocated")
            if self.written is not None:
                written = _tiles_array(
                    self.written, ceil_div(rows, tile_rows), ceil_div(cols, tile_cols)
                )
        elif tile_rows or tile_cols or chunk_bytes or self.written is not None:
            raise ValueError(
                f"{layout} PlaneTiles have no tiles: tile_rows, tile_cols and chunk_bytes are 0 "
                "and written is None"
            )
        for name, value in (
            ("rows", rows),
            ("cols", cols),
            ("tile_rows", tile_rows),
            ("tile_cols", tile_cols),
            ("written", written),
            ("chunk_bytes", chunk_bytes),
            ("item_bytes", item_bytes),
            ("allocated", bool(allocated)),
        ):
            object.__setattr__(self, name, value)

    def constant(self) -> bool:
        """No written tile (or unallocated storage) and a defined fill: every pixel of the
        plane reads as :attr:`fill`."""
        if self.fill is None:
            return False
        if self.tile_rows == 0:
            return not self.allocated
        return self.written is not None and len(self.written) == 0

    def decode_bytes(self, r0: int, r1: int, c0: int, c1: int) -> int:
        """What reading the box ``[r0, r1) × [c0, c1)`` (clipped to the plane) decodes: the
        written tiles overlapping it × :attr:`chunk_bytes`, or the box's bytes
        ``(r1 - r0) × (c1 - c0) × item_bytes`` unchunked (a column window of a wide contiguous
        image; 0 when the storage was never allocated). No tile is enumerated when ``written``
        is ``None``."""
        box = self._box(r0, r1, c0, c1)
        if box is None:
            return 0
        lo_r, hi_r, lo_c, hi_c = box
        if self.tile_rows == 0:
            return (hi_r - lo_r) * (hi_c - lo_c) * self.item_bytes if self.allocated else 0
        tr0, tr1, tc0, tc1 = self._tile_range(lo_r, hi_r, lo_c, hi_c)
        if self.written is None:
            return (tr1 - tr0) * (tc1 - tc0) * self.chunk_bytes
        return len(self._listed_in(tr0, tr1, tc0, tc1)) * self.chunk_bytes

    def tiles_in(self, r0: int, r1: int, c0: int, c1: int) -> NDArray[np.int64]:
        """The written tiles overlapping the box ``[r0, r1) × [c0, c1)`` (clipped to the plane),
        ``(k, 2)`` int64 ``(tile_row, tile_col)`` sorted by row then column. Every tile in the box
        when ``written`` is ``None`` (``ValueError`` beyond 2**22 tiles: ask per band). Unchunked
        data: the one tile ``(0, 0)`` when allocated and the box is not empty."""
        box = self._box(r0, r1, c0, c1)
        if box is None:
            return np.zeros((0, 2), dtype=np.int64)
        lo_r, hi_r, lo_c, hi_c = box
        if self.tile_rows == 0:
            if not self.allocated:
                return np.zeros((0, 2), dtype=np.int64)
            return np.zeros((1, 2), dtype=np.int64)
        tr0, tr1, tc0, tc1 = self._tile_range(lo_r, hi_r, lo_c, hi_c)
        if self.written is not None:
            return np.array(self._listed_in(tr0, tr1, tc0, tc1), dtype=np.int64, copy=True)
        nr, nc = tr1 - tr0, tc1 - tc0
        if nr * nc > _TILES_IN_MAX:
            raise ValueError(
                f"{nr * nc:,} tiles lie in the box; list at most {_TILES_IN_MAX:,} at once"
            )
        out = np.empty((nr * nc, 2), dtype=np.int64)
        out[:, 0] = np.broadcast_to(np.arange(tr0, tr1, dtype=np.int64)[:, None], (nr, nc)).reshape(
            -1
        )
        out[:, 1] = np.broadcast_to(np.arange(tc0, tc1, dtype=np.int64), (nr, nc)).reshape(-1)
        return out

    def _box(self, r0: int, r1: int, c0: int, c1: int) -> tuple[int, int, int, int] | None:
        """The box clipped to the plane; ``None`` when empty."""
        lo_r = min(max(operator.index(r0), 0), self.rows)
        hi_r = min(max(operator.index(r1), lo_r), self.rows)
        lo_c = min(max(operator.index(c0), 0), self.cols)
        hi_c = min(max(operator.index(c1), lo_c), self.cols)
        if hi_r <= lo_r or hi_c <= lo_c:
            return None
        return lo_r, hi_r, lo_c, hi_c

    def _tile_range(self, r0: int, r1: int, c0: int, c1: int) -> tuple[int, int, int, int]:
        """Tile rows ``[tr0, tr1)`` and tile columns ``[tc0, tc1)`` a non-empty box touches."""
        return (
            r0 // self.tile_rows,
            ceil_div(r1, self.tile_rows),
            c0 // self.tile_cols,
            ceil_div(c1, self.tile_cols),
        )

    def _listed_in(self, tr0: int, tr1: int, tc0: int, tc1: int) -> NDArray[np.int64]:
        """The listed tiles in the tile ranges (a view or a fresh array): binary search on the
        sorted tile rows, then a mask over those rows' entries."""
        written = self.written if self.written is not None else _no_tiles()
        i0 = int(np.searchsorted(written[:, 0], tr0, side="left"))
        i1 = int(np.searchsorted(written[:, 0], tr1, side="left"))
        rows = written[i0:i1]
        cols = rows[:, 1]
        inside: NDArray[np.int64] = rows[(cols >= tc0) & (cols < tc1)]
        return inside


def _tiles_field(name: str, value: object) -> int:
    """A non-negative int field of :class:`PlaneTiles` (bools refused)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"PlaneTiles.{name} must be an int, not {type(value).__name__}")
    count = int(value)
    if count < 0:
        raise ValueError(f"PlaneTiles.{name} must be >= 0, got {count}")
    return count


def _tiles_array(value: object, tile_rows: int, tile_cols: int) -> NDArray[np.int64]:
    """``value`` as a read-only C-contiguous int64 ``(k, 2)`` array of sorted unique tiles of a
    ``tile_rows × tile_cols`` tile grid; ``TypeError`` / ``ValueError`` otherwise."""
    raw = np.asarray(value)
    if raw.size == 0:
        if raw.ndim == 2 and raw.shape[1] != 2:
            raise ValueError("PlaneTiles.written must have shape (k, 2)")
        return _no_tiles()
    if raw.dtype.kind not in "iu":
        raise TypeError(f"PlaneTiles.written must hold integers, not {raw.dtype}")
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError(f"PlaneTiles.written must have shape (k, 2), not {raw.shape}")
    if raw.dtype.kind == "u" and int(raw.max()) > _MAX_LINEAR:
        raise ValueError("PlaneTiles.written tiles must fit in int64")
    tiles: NDArray[np.int64] = np.array(raw, dtype=np.int64, order="C", copy=True)
    tr, tc = tiles[:, 0], tiles[:, 1]
    if bool(np.any(tr < 0) or np.any(tr >= tile_rows) or np.any(tc < 0) or np.any(tc >= tile_cols)):
        raise ValueError(
            f"PlaneTiles.written holds a tile outside the {tile_rows} × {tile_cols} tile grid"
        )
    ordered = (tr[1:] > tr[:-1]) | ((tr[1:] == tr[:-1]) & (tc[1:] > tc[:-1]))
    if not bool(np.all(ordered)):
        raise ValueError("PlaneTiles.written must be sorted by tile row, then column, unique")
    tiles.flags.writeable = False
    return tiles


def _no_tiles() -> NDArray[np.int64]:
    tiles: NDArray[np.int64] = np.zeros((0, 2), dtype=np.int64)
    tiles.flags.writeable = False
    return tiles


@dataclass(frozen=True, slots=True)
class _Recipe:
    """How values of one request are produced (decided from metadata only)."""

    path: str  # normalised
    info: NodeInfo
    fields: tuple[str, ...] | None
    h5_dtype: np.dtype[Any]  # what HDF5 delivers into block buffers
    out_dtype: np.dtype[Any]  # what the result holds (ReadPlan.mem_dtype)
    swap: bool  # byte-swap in place after the read (h5_dtype -> out_dtype)
    vlen_paths: tuple[tuple[str, ...], ...]  # big-endian vlen members to repair
    sequence_paths: tuple[tuple[str, ...], ...]  # vlen sequence members (element arrays)
    native: bool
    objects: int  # Python objects per element (0: plain numbers)
    warnings: tuple[str, ...]
    dtype_key: str  # BlockKey.dtype: repr(out_dtype) plus the metadata repr leaves out


@dataclass(frozen=True, slots=True)
class _Prepared:
    plan: ReadPlan
    recipe: _Recipe
    method: _Method
    caching: bool
    file_key: FileKey
    generation: int
    estimate_key: _EstimateKey | None
    checked_at: float  # time.monotonic() of the last check that the file did not change
    virtual: _VirtualPlan | None = None


class _Unknown(enum.Enum):
    """The written chunks of a dataset that were not listed yet."""

    TOKEN = 0


_NOT_LISTED: Final = _Unknown.TOKEN


@dataclass(frozen=True, slots=True, eq=False)
class _WrittenChunks:
    """The chunks of a dataset that hold data, as sorted linear indices on its chunk grid."""

    strides: tuple[int, ...]  # of the chunk grid, in chunks (C order)
    linear: np.ndarray[Any, Any]  # sorted int64

    def __contains__(self, chunk: object) -> bool:
        if not isinstance(chunk, tuple):
            return False
        index = sum(int(c) * s for c, s in zip(chunk, self.strides, strict=True))
        at = int(np.searchsorted(self.linear, index))
        return at < len(self.linear) and int(self.linear[at]) == index

    @property
    def nbytes(self) -> int:
        return int(self.linear.nbytes) + NDARRAY_OVERHEAD


type _Written = _WrittenChunks | None  # None: every block is read (HDF5 fills what is unwritten)


class _Context:
    """Per-read state: what to read and how, plus the memory type, the fill element and the
    written chunks, found while reading."""

    __slots__ = (
        "allowance",
        "caching",
        "dataset",
        "estimate_key",
        "file_key",
        "fill",
        "fill_ready",
        "generation",
        "handle",
        "method",
        "mtype",
        "recipe",
        "virtual",
        "written",
    )

    def __init__(
        self,
        handle: FileHandle,
        recipe: _Recipe,
        method: _Method,
        dataset: Any,
        *,
        file_key: FileKey,
        generation: int,
        caching: bool = False,
        estimate_key: _EstimateKey | None = None,
        virtual: _VirtualSession | None = None,
        allowance: int = 0,
    ) -> None:
        self.handle = handle
        self.recipe = recipe
        self.method = method
        self.dataset = dataset
        self.file_key = file_key
        self.generation = generation
        self.caching = caching
        self.estimate_key = estimate_key
        self.virtual = virtual  # set for virtual datasets: opens them block by block
        self.allowance = allowance  # approved raise: blocks read from the file may raise the cache
        self.mtype: Any = None
        self.fill: np.ndarray[Any, Any] | None = None
        self.fill_ready = False
        self.written: _Written | _Unknown = _NOT_LISTED

    @classmethod
    def of(cls, handle: FileHandle, prep: _Prepared) -> _Context:
        return cls(
            handle,
            prep.recipe,
            prep.method,
            None,  # fetched for every block
            file_key=prep.file_key,
            generation=prep.generation,
            caching=prep.caching,
            estimate_key=prep.estimate_key,
            allowance=prep.plan.request.allow_temporary_budget,
        )


# ---------------------------------------------------------------------------- dtype helpers
def _native_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
    """``dt`` with every multi-byte non-object leaf in native byte order (layout kept). Unlike
    ``dtypes.to_native`` it also swaps h5py's opaque-mapped datetimes: NumPy converts those."""
    if dt.names is not None and dt.fields is not None:
        formats = [_native_dtype(dt.fields[name][0]) for name in dt.names]
        if all(new == dt.fields[name][0] for new, name in zip(formats, dt.names, strict=True)):
            return dt
        spec: dict[str, Any] = {
            "names": list(dt.names),
            "formats": formats,
            "offsets": [int(dt.fields[name][1]) for name in dt.names],
            "itemsize": dt.itemsize,
        }
        native: np.dtype[Any] = np.dtype(spec)  # type: ignore[call-overload]
        return native
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        new_base = _native_dtype(base)
        return dt if new_base == base else np.dtype((new_base, shape))
    if dt.kind == "O" or dt.isnative:
        return dt
    return dt.newbyteorder("=")


def _swap_in_place(arr: np.ndarray[Any, Any], dt: np.dtype[Any]) -> None:
    """Byte-swap, in place, every non-native leaf of ``dt`` in ``arr`` (fields one by one, so
    native members are left alone)."""
    if dt.names is not None and dt.fields is not None:
        for name in dt.names:
            _swap_in_place(arr[name], dt.fields[name][0])
        return
    if dt.subdtype is not None:
        dt = dt.subdtype[0]  # arr already carries the sub-array axes with the base dtype
    if dt.kind != "O" and dt.itemsize > 1 and not dt.isnative:
        arr.byteswap(inplace=True)


def _view_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
    """The dtype an array of ``dt`` actually has (sub-array dtypes expand into axes)."""
    return dt.subdtype[0] if dt.subdtype is not None else dt


def _object_count(dt: np.dtype[Any]) -> int:
    """Python objects per element of ``dt``."""
    if dt.names is not None and dt.fields is not None:
        return sum(_object_count(dt.fields[name][0]) for name in dt.names)
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        return iprod(shape) * _object_count(base)
    return 1 if dt.kind == "O" else 0


@functools.cache
def _h5py_skips_vlen_byteswap() -> bool:
    """Whether this h5py returns big-endian vlen elements unswapped (h5py 3.16 does). Checked
    once on an in-memory file, so a fixed h5py is not "repaired" into wrong values."""
    try:
        with h5py.File(
            f"tinyh5-vlen-check-{id(object())}", "w", driver="core", backing_store=False
        ) as f:
            dataset = f.create_dataset("v", shape=(1,), dtype=h5py.vlen_dtype(np.dtype(">i4")))
            dataset[0] = np.array([1, 2], ">i4")
            out = np.zeros(1, dtype=object)
            native = h5py.vlen_dtype(np.dtype("=i4"))
            dataset.id.read(h5s.ALL, h5s.ALL, out, mtype=h5t.py_create(native))
            return [int(v) for v in out[0]] != [1, 2]
    except Exception:
        log.warning("could not check h5py's big-endian vlen handling", exc_info=True)
        return False


def _sequence_paths(dt: np.dtype[Any], prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Field paths (``()`` for the whole element) of variable-length sequences in ``dt``."""
    if dt.names is not None and dt.fields is not None:
        paths: list[tuple[str, ...]] = []
        for name in dt.names:
            paths += _sequence_paths(dt.fields[name][0], (*prefix, name))
        return paths
    metadata = _view_dtype(dt).metadata
    vlen: object = metadata.get("vlen") if metadata is not None else None
    return [prefix] if isinstance(vlen, np.dtype) else []


def _freeze_elements(arr: np.ndarray[Any, Any], paths: tuple[tuple[str, ...], ...]) -> None:
    """Make the element arrays of vlen sequences read-only: results share them with cached
    blocks (the result array itself is a fresh copy, its elements are not), so a caller writing
    into one must not change what the next read returns."""
    for path in paths:
        column = arr
        for name in path:
            column = column[name]
        for element in column.reshape(-1) if column.ndim else (column[()],):
            if isinstance(element, np.ndarray):
                element.setflags(write=False)


def _is_numpy_opaque(tid: Any) -> bool:
    try:
        return bytes(tid.get_tag()).startswith(b"NUMPY:")
    except Exception:
        return False


def _needs_member_types(tid: Any) -> bool:
    """The type holds members (TIME, OPAQUE other than h5py's datetimes, unknown classes) that
    only the file's own type can read, so h5py's whole-type memory type would fail."""
    cls = int(tid.get_class())
    if cls == h5t.TIME:
        return True
    if cls == h5t.OPAQUE:
        return not _is_numpy_opaque(tid)
    if cls == h5t.COMPOUND:
        return any(
            _needs_member_types(tid.get_member_type(i)) for i in range(int(tid.get_nmembers()))
        )
    if cls == h5t.ARRAY:
        return _needs_member_types(tid.get_super())
    known = (
        h5t.INTEGER,
        h5t.FLOAT,
        h5t.STRING,
        h5t.BITFIELD,
        h5t.REFERENCE,
        h5t.ENUM,
        h5t.VLEN,
        _COMPLEX_CLASS,
    )
    return cls not in known


def _memory_type(tid: Any, dt: np.dtype[Any]) -> Any:
    """HDF5 memory type for reading the file type ``tid`` into an array of ``dt``: compounds
    member by member (matched by name, at ``dt``'s offsets), raw members as the file type,
    native complex through HDF5's native complex types, everything else as h5py would."""
    cls = int(tid.get_class())
    if cls == h5t.COMPOUND and dt.names is not None and dt.fields is not None:
        mtype = h5t.create(h5t.COMPOUND, dt.itemsize)
        for name in dt.names:
            member_dt, offset = dt.fields[name][:2]
            bname = name.encode("utf-8", "surrogateescape")
            index = int(tid.get_member_index(bname))
            mtype.insert(bname, int(offset), _memory_type(tid.get_member_type(index), member_dt))
        return mtype
    if cls == h5t.ARRAY and dt.subdtype is not None:
        base, shape = dt.subdtype
        return h5t.array_create(_memory_type(tid.get_super(), base), shape)
    if dt.kind == "V" and dt.names is None and (cls != h5t.OPAQUE or not _is_numpy_opaque(tid)):
        return tid.copy()  # raw bytes: TIME, tagged OPAQUE, unknown classes
    if cls == _COMPLEX_CLASS and dt.kind == "c":
        if not dt.isnative:
            return tid.copy()
        return h5t.NATIVE_FLOAT_COMPLEX if dt.itemsize == 8 else h5t.NATIVE_DOUBLE_COMPLEX
    return h5t.py_create(dt)


def _dtype_key(dt: np.dtype[Any]) -> str:
    """``repr(dt)`` plus h5py's dtype metadata, which ``repr`` leaves out: blocks of
    big-endian vlen sequences read in native and in file order differ only in the ``vlen``
    base type, and must not share cache entries."""
    extra = _metadata_text(dt)
    return f"{dt!r} {extra}" if extra else repr(dt)


def _metadata_text(dt: np.dtype[Any]) -> str:
    parts: list[str] = []
    if dt.metadata:
        parts.append(repr(sorted((str(k), repr(v)) for k, v in dt.metadata.items())))
    if dt.names is not None and dt.fields is not None:
        for name in dt.names:
            inner = _metadata_text(dt.fields[name][0])
            if inner:
                parts.append(f"{name}: {inner}")
    elif dt.subdtype is not None:
        inner = _metadata_text(dt.subdtype[0])
        if inner:
            parts.append(inner)
    return "; ".join(parts)


def _new_array(shape: tuple[int, ...], dt: np.dtype[Any]) -> np.ndarray[Any, Any]:
    """An array to fill: ``np.zeros`` when ``dt`` holds Python objects (``np.empty`` sets each
    object field to ``None`` one element at a time, holding the GIL), else ``np.empty``."""
    if dt.hasobject:
        return np.zeros(shape, dtype=dt)
    return np.empty(shape, dtype=dt)


def _block_array(raw: Any, dt: np.dtype[Any], shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """h5py's return value as an array of ``shape`` (a scalar read returns a scalar)."""
    sub = dt.subdtype[1] if dt.subdtype is not None else ()
    if isinstance(raw, np.ndarray) and raw.shape == shape + tuple(sub):
        return raw
    flat: np.ndarray[Any, Any] = _new_array((1,), dt)
    flat[0] = raw  # stores an object (bytes, an element array) as one element
    return flat.reshape(shape + tuple(sub))


def _measure(arr: np.ndarray[Any, Any]) -> int:
    return measure_object_bytes(arr) if arr.dtype.hasobject else int(arr.nbytes)


def _ellipsis(index: tuple[SelItem, ...]) -> tuple[Any, ...]:
    """``index`` + ``...``: always an array view (never a scalar), sub-array axes included."""
    return (*index, Ellipsis)


def _region_shape(dest: tuple[SelItem, ...]) -> tuple[int, ...]:
    return tuple(item.stop - item.start for item in dest if isinstance(item, slice))


def _quote(text: str) -> str:
    """A Python string literal, double-quoted when possible (``"/imu"``)."""
    literal = repr(text)
    if literal.startswith("'") and '"' not in text:
        return '"' + literal[1:-1] + '"'
    return literal


def _format_index(item: object) -> str:
    if isinstance(item, slice):
        parts = ["" if v is None else f"{operator.index(v):_}" for v in (item.start, item.stop)]
        text = ":".join(parts)
        if item.step is not None and operator.index(item.step) != 1:
            text += f":{operator.index(item.step):_}"
        return text
    if isinstance(item, (bool, np.bool_)) or item is None or item is Ellipsis:
        raise SelectionError(f"unsupported index {item!r}; use an int or a slice")
    try:
        return f"{operator.index(item):_}"  # type: ignore[arg-type]
    except TypeError:
        raise SelectionError(f"unsupported index {item!r}; use an int or a slice") from None


def _is_full(item: object) -> bool:
    return (
        isinstance(item, slice)
        and item.start is None
        and item.stop is None
        and (item.step is None or operator.index(item.step) == 1)
    )


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# ------------------------------------------------------------------------ virtual datasets
@dataclass(frozen=True, slots=True)
class _SourceRef:
    """One source dataset of a virtual dataset."""

    key: str  # the file it resolves to ("." for the virtual dataset's own file)
    name: str  # the file name as stored (with any ``%b`` expanded)
    dataset: str


@dataclass(frozen=True, slots=True)
class _Pattern:
    """A printf-style mapping (``%b`` in the source file or dataset name): sub-source ``k``
    covers ``[start + k * stride, start + k * stride + block)`` along ``axis`` and ``[lo, hi)``
    on the other axes."""

    name: str
    dataset: str
    axis: int
    start: int
    stride: int
    block: int
    lo: tuple[int, ...]
    hi: tuple[int, ...]

    def sources_in(
        self, start: tuple[int, ...], stop: tuple[int, ...], base_dir: str
    ) -> Iterator[_SourceRef]:
        for d, (a, b) in enumerate(zip(start, stop, strict=True)):
            if d != self.axis and not (self.lo[d] < b and self.hi[d] > a):
                return
        a, b = start[self.axis], stop[self.axis]
        first = max(0, (a - self.start - self.block) // self.stride + 1)
        for k in range(first, (b - 1 - self.start) // self.stride + 1):
            name = _printf(self.name, k)
            yield _SourceRef(_source_key(name, base_dir), name, _printf(self.dataset, k))


@dataclass(frozen=True, slots=True, eq=False)
class _VirtualMap:
    """Where the values of a virtual dataset come from: each mapping as the bounding box of its
    selection in the virtual dataset (``lo`` inclusive, ``hi`` exclusive) and the source it
    reads; printf-style mappings as :class:`_Pattern`."""

    base_dir: str  # directory of the virtual dataset's file: relative names resolve there
    sources: tuple[_SourceRef, ...]
    lo: np.ndarray[Any, Any]  # (mappings, ndim) int64
    hi: np.ndarray[Any, Any]
    patterns: tuple[_Pattern, ...]

    def sources_in(self, start: tuple[int, ...], stop: tuple[int, ...]) -> set[_SourceRef]:
        """Sources of the mappings whose box meets ``[start, stop)``."""
        found: set[_SourceRef] = set()
        if self.sources:
            lo = np.asarray(start, dtype=np.int64)
            hi = np.asarray(stop, dtype=np.int64)
            hit = np.all((self.lo < hi) & (self.hi > lo), axis=1)
            found.update(self.sources[j] for j in np.flatnonzero(hit).tolist())
        for pattern in self.patterns:
            found.update(pattern.sources_in(start, stop, self.base_dir))
        return found

    def files_in(self, start: tuple[int, ...], stop: tuple[int, ...]) -> set[str]:
        """Source files other than its own that a read of ``[start, stop)`` makes HDF5 open."""
        return {source.key for source in self.sources_in(start, stop) if source.key != "."}


@dataclass(frozen=True, slots=True)
class _SourceInfo:
    """What decoding a source dataset takes: its chunk (0 unless chunked) and filters, and the
    filters it needs that are not available (its values cannot be decoded)."""

    chunk_bytes: int
    filtered: bool
    unavailable: tuple[FilterInfo, ...] = ()

    @property
    def decode_bytes(self) -> int:
        return self.chunk_bytes * (2 if self.filtered else 1)


#: A source dataset as inspected: its :class:`_SourceInfo`; ``None`` when there is nothing to
#: price or report (its file is missing or may not be read, which NodeInfo reports, or is not
#: HDF5, which fails the read itself); or why it could not be opened, so that HDF5 reads its part
#: as the fill value.
type _Inspected = _SourceInfo | str | None


@dataclass(frozen=True, slots=True)
class _VirtualPlan:
    """What a read of a virtual dataset touches, decided before any value is read."""

    vmap: _VirtualMap
    files: int  # source files (other than its own) the selection touches
    chunk_bytes: int  # the touched source chunk whose decode takes the most memory
    filtered: bool
    cap: int  # source files one group of blocks may hold open
    warnings: tuple[str, ...]


def _text(raw: bytes | str) -> str:
    return raw if isinstance(raw, str) else bytes(raw).decode("utf-8", "surrogateescape")


def _printf(name: str, block: int | None) -> str:
    """HDF5's source-name expansion: ``%b`` becomes ``block`` and ``%%`` a single ``%``
    (``block=None`` keeps ``%b``)."""
    parts: list[str] = []
    i = 0
    while i < len(name):
        pair = name[i : i + 2]
        if pair == "%%":
            parts.append("%")
            i += 2
        elif pair == "%b" and block is not None:
            parts.append(str(block))
            i += 2
        else:
            parts.append(name[i])
            i += 1
    return "".join(parts)


def _is_printf(name: str) -> bool:
    return _printf(name, 0) != _printf(name, 1)


def _source_key(name: str, base_dir: str) -> str:
    """The file a source name resolves to: relative names next to the virtual dataset's file
    (the ``${ORIGIN}`` prefix), absolute names as they are; ``"."`` is that file itself."""
    if name == ".":
        return "."
    return name if os.path.isabs(name) else os.path.join(base_dir, name)


def _source_candidates(source: _SourceRef, base_dir: str) -> list[str]:
    """Paths HDF5 tries for a source file: an absolute name that does not exist is looked for
    under its last component next to the virtual dataset's file."""
    if os.path.isabs(source.name):
        return [source.key, os.path.join(base_dir, os.path.basename(source.name))]
    return [source.key]


def _regular(vspace: Any) -> tuple[tuple[int, ...], ...]:
    """``(start, stride, count, block)`` of a regular hyperslab selection."""
    return tuple(tuple(int(v) for v in part) for part in vspace.get_regular_hyperslab())


def _box(vspace: Any, shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Bounding box ``(lo, hi)`` of a mapping's selection in the virtual dataset, ``hi``
    exclusive; ``None`` when it selects nothing. An unlimited selection ends at the current
    extent; one HDF5 cannot bound counts as the whole dataset."""
    try:
        if int(vspace.get_select_npoints()) == 0:
            return None
        lo, hi = vspace.get_select_bounds()
        return tuple(int(v) for v in lo), tuple(int(v) + 1 for v in hi)
    except Exception:
        log.debug("unbounded virtual mapping; using its hyperslab", exc_info=True)
    try:
        if vspace.is_regular_hyperslab():
            start, stride, count, block = _regular(vspace)
            stop = tuple(
                size if c == _UNLIMITED else s + (c - 1) * t + b
                for size, s, t, c, b in zip(shape, start, stride, count, block, strict=True)
            )
            return start, stop
    except Exception:
        log.debug("virtual mapping without bounds; assuming the whole dataset", exc_info=True)
    return (0,) * len(shape), shape


def _pattern(vspace: Any, name: str, dataset: str) -> _Pattern | None:
    """A printf-style mapping: HDF5 requires a regular hyperslab unlimited along one axis."""
    try:
        start, stride, count, block = _regular(vspace)
    except Exception:
        return None
    axes = [d for d, c in enumerate(count) if c == _UNLIMITED]
    if len(axes) != 1:
        return None
    axis = axes[0]
    stop = tuple(
        s + (b if d == axis else (c - 1) * t + b)
        for d, (s, t, c, b) in enumerate(zip(start, stride, count, block, strict=True))
    )
    return _Pattern(
        name, dataset, axis, start[axis], max(1, stride[axis]), block[axis], start, stop
    )


def _read_virtual_map(dsid: Any, shape: tuple[int, ...], base_dir: str) -> _VirtualMap:
    """The mapping table of an open virtual dataset (metadata only; 3.6 µs per mapping)."""
    dcpl = dsid.get_create_plist()
    sources: list[_SourceRef] = []
    lows: list[tuple[int, ...]] = []
    highs: list[tuple[int, ...]] = []
    patterns: list[_Pattern] = []
    for j in range(int(dcpl.get_virtual_count())):
        name = _text(dcpl.get_virtual_filename(j))
        dataset = _text(dcpl.get_virtual_dsetname(j))
        vspace = dcpl.get_virtual_vspace(j)
        if _is_printf(name) or _is_printf(dataset):
            pattern = _pattern(vspace, name, dataset)
            if pattern is not None:
                patterns.append(pattern)
                continue
        box = _box(vspace, shape)
        if box is None:
            continue
        stored = _printf(name, None)
        sources.append(_SourceRef(_source_key(stored, base_dir), stored, _printf(dataset, None)))
        lows.append(box[0])
        highs.append(box[1])
    ndim = len(shape)
    return _VirtualMap(
        base_dir,
        tuple(sources),
        np.array(lows, dtype=np.int64).reshape(len(sources), ndim),
        np.array(highs, dtype=np.int64).reshape(len(sources), ndim),
        tuple(patterns),
    )


def _virtual_dir(handle: FileHandle, dsid: Any) -> str:
    """Directory of the file holding the virtual dataset (another file when it was reached
    through an external link)."""
    main = os.path.dirname(handle.path)
    try:
        own = _text(h5f.get_name(dsid))
        if own == _text(h5f.get_name(handle.h5().id)):
            return main
    except Exception:
        log.debug("file name of a virtual dataset unknown", exc_info=True)
        return main
    return os.path.dirname(os.path.abspath(own))


def _virtual_dapl() -> Any:
    """Access properties for virtual datasets, as the pool's: a 0-byte chunk cache, which the
    sources inherit, and the ``${ORIGIN}`` prefix, so relative source names resolve next to the
    file."""
    dapl = h5p.create(h5p.DATASET_ACCESS)
    dapl.set_chunk_cache(VIRTUAL_RDCC.nslots, VIRTUAL_RDCC.nbytes, VIRTUAL_RDCC.w0)
    dapl.set_virtual_prefix(_ORIGIN)
    return dapl


def _close_id(oid: Any) -> None:
    try:
        if oid.valid:
            oid.close()
    except Exception:
        log.debug("closing HDF5 identifier %r failed", oid, exc_info=True)


def _out_of_descriptors(exc: BaseException) -> bool:
    code = getattr(exc, "errno", None)
    return code in (errno_mod.EMFILE, errno_mod.ENFILE) or "too many open files" in str(exc).lower()


def _too_many_files(detail: str = "") -> TinyH5Error:
    return TinyH5Error(
        "Too many files are open to read the source files of this virtual dataset.",
        detail=detail,
        hint="Close other files and try again.",
    )


def _unopenable(exc: BaseException) -> str | None:
    """Why a source could not be inspected. Measured with HDF5 2.0: a source HDF5 cannot open
    (permission denied, no such dataset in the file, no file descriptor left) reads as the fill
    value without an error, while a file that is not HDF5 fails the read ("file signature not
    found"). Running out of file descriptors is an error here, as it is temporary. A file this
    process may not read gives ``None``: NodeInfo counts it with the missing sources, and the
    read warns about those."""
    if _out_of_descriptors(exc):
        raise _too_many_files(describe_exception(exc)) from exc
    if isinstance(exc, PermissionError) or getattr(exc, "errno", None) == errno_mod.EACCES:
        return None
    if "signature" in str(exc).lower():
        return None
    return describe_exception(exc)


def _inspect_source(source: _SourceRef, own: Any, base_dir: str) -> _Inspected:
    """Chunk size and filters of one source dataset, from its creation properties (no value is
    read; 0.075 ms per source file). ``own`` is the file holding the virtual dataset, whose
    access properties HDF5 also uses to open the sources."""
    fid: Any = None
    if source.key == ".":
        loc = own
    else:
        candidates = _source_candidates(source, base_dir)
        path = next((c for c in candidates if os.path.exists(hdf5_path(c))), None)
        if path is None:
            return None
        try:
            fid = h5f.open(
                hdf5_path(path).encode("utf-8", "surrogateescape"),
                h5f.ACC_RDONLY,
                own.get_access_plist(),
            )
        except Exception as exc:
            return _unopenable(exc)
        loc = fid
    try:
        dsid = h5d.open(loc, source.dataset.encode("utf-8", "surrogateescape"), _virtual_dapl())
        try:
            dcpl = dsid.get_create_plist()
            chunk = 0
            if int(dcpl.get_layout()) == h5d.CHUNKED:
                chunk = iprod(int(c) for c in dcpl.get_chunk()) * int(dsid.get_type().get_size())
            filters = filters_of(dcpl)
            unavailable = tuple(f for f in filters if not f.available)
            return _SourceInfo(chunk, bool(filters), unavailable)
        finally:
            _close_id(dsid)
    except Exception as exc:
        return _unopenable(exc)
    finally:
        if fid is not None:
            _close_id(fid)


def _refuse_unavailable_filters(path: str, inspected: dict[_SourceRef, _Inspected]) -> None:
    """Raise :class:`FilterUnavailableError` for the first source dataset (by name) whose
    filters are not available."""
    for source in sorted(inspected, key=lambda s: (s.name, s.dataset)):
        found = inspected[source]
        if isinstance(found, _SourceInfo) and found.unavailable:
            first = found.unavailable[0]
            names = ", ".join(f"{f.id} ({f.name})" for f in found.unavailable)
            raise FilterUnavailableError(
                first.id,
                first.name,
                hint=first.hint,
                detail=(
                    f"'{path}' reads '{source.dataset}' in '{source.name}', whose filters are not "
                    f"available: {names}."
                ),
            )


#: Messages of HDF5 reads that fail because a source dataset is smaller than its mapping.
_SOURCE_SIZE_MARKERS: Final = ("different number of elements selected", "insufficient elements")


def _failing_sources(
    info: NodeInfo, reason: str, vmap: _VirtualMap | None, block: Block | None
) -> list[str]:
    """The source files a failed virtual read may blame: those the block touches, narrowed to
    the ones that are not HDF5 for that reason; without a block, the listed sources (those
    NodeInfo found not to be HDF5, for that reason)."""
    if vmap is not None and block is not None:
        files = sorted(vmap.files_in(block.start, block.stop))
        if reason == _NOT_HDF5_REASON:
            return [f for f in files if _is_foreign(f)] or files
        return files
    listed = info.virtual_sources
    if reason == _NOT_HDF5_REASON:
        foreign = sorted({s.filename for s in listed if s.problem == "not an HDF5 file"})
        if foreign:
            return foreign
    return sorted({s.filename for s in listed if s.filename != "."})


_NOT_HDF5_REASON: Final = "is not an HDF5 file"


def _is_foreign(path: str) -> bool:
    """Whether the source file at ``path`` (as resolved next to the virtual dataset) is there
    but is not HDF5."""
    try:
        return sniff_format(hdf5_path(path)).kind != "hdf5"
    except OSError:
        return False


def _free_descriptors() -> int | None:
    """File descriptors this process may still open, less :data:`FD_RESERVE` (a quarter of the
    limit at most) for everything else; ``None`` when there is no limit to respect."""
    raise_open_file_limit_once()  # done by the first open already; cached
    limit = open_file_limit()
    count = open_file_count()
    if limit is None or count is None:
        return None
    return limit - count - min(FD_RESERVE, limit // 4)


class _VirtualOpen:
    """A virtual dataset opened by the Slicer itself, never through the pool: HDF5 closes a
    virtual dataset's source files only when it closes the dataset, and a pooled one stays
    open across reads."""

    __slots__ = ("_handle", "_path", "_translate", "dataset")

    def __init__(
        self, handle: FileHandle, path: str, translate: Callable[[BaseException], TinyH5Error]
    ) -> None:
        self._handle = handle
        self._path = path
        self._translate = translate
        self.dataset: Any = None

    def current(self) -> Any:
        """The open ``h5py.Dataset``, opened if needed."""
        if self.dataset is None:
            try:
                dsid = h5d.open(
                    self._handle.h5().id,
                    self._path.encode("utf-8", "surrogateescape"),
                    _virtual_dapl(),
                )
                self.dataset = h5py.Dataset(dsid)
            except TinyH5Error:
                raise
            except Exception as exc:
                raise self._translate(exc) from exc
        return self.dataset

    def hdf5_type(self) -> Any:
        return self.current().id.get_type()

    def file_id(self) -> Any:
        """The file holding the dataset (another file when reached through an external link)."""
        return h5i.get_file_id(self.current().id)

    def close(self) -> None:
        """Close the dataset; HDF5 then closes every source file it opened."""
        dataset, self.dataset = self.dataset, None
        if dataset is not None:
            _close_id(dataset.id)


class _VirtualSession(_VirtualOpen):
    """A virtual dataset opened for one read. It tracks the source files the blocks read so
    far may have opened, and closes and reopens the dataset before a block would take them
    past ``cap`` or past the free file descriptors."""

    __slots__ = ("cap", "opened", "vmap")

    def __init__(
        self,
        handle: FileHandle,
        path: str,
        translate: Callable[[BaseException], TinyH5Error],
        virtual: _VirtualPlan,
    ) -> None:
        super().__init__(handle, path, translate)
        self.vmap = virtual.vmap
        self.cap = max(1, virtual.cap)
        self.opened: set[str] = set()

    def pieces(self, block: Block) -> Iterator[Block]:
        """``block``, or its halves (along the longest axis, recursively) until every piece
        touches at most ``cap`` source files; in increasing order."""
        stack = [block]
        while stack:
            piece = stack.pop()
            if len(self.vmap.files_in(piece.start, piece.stop)) <= self.cap:
                yield piece
                continue
            shape = piece.shape
            axis = max(range(len(shape)), key=shape.__getitem__, default=0)
            if not shape or shape[axis] < 2:
                raise _too_many_files(
                    f"one element of '{self._path}' maps to more than {self.cap} source files"
                )
            mid = piece.start[axis] + shape[axis] // 2
            low = Block(piece.start, _replaced(piece.stop, axis, mid), None)
            high = Block(_replaced(piece.start, axis, mid), piece.stop, None)
            stack += [high, low]

    def ready(self, block: Block) -> Any:
        """The open dataset, ready to read ``block`` without exceeding the limits."""
        files = self.vmap.files_in(block.start, block.stop)
        new = len(files - self.opened)
        if new and self.dataset is not None and len(self.opened) + new > self.cap:
            self.close()
            new = len(files)
        if new:
            free = _free_descriptors()
            if free is not None and free < new and self.opened:
                self.close()  # its sources give their descriptors back
                new = len(files)
                free = _free_descriptors()
            if free is not None and free < new:
                raise _too_many_files(
                    f"'{self._path}' needs {new} more source files; {max(0, free)} file "
                    "descriptors are free"
                )
        dataset = self.current()
        self.opened |= files
        return dataset

    def close(self) -> None:
        super().close()
        self.opened.clear()


def _replaced(values: tuple[int, ...], axis: int, value: int) -> tuple[int, ...]:
    return (*values[:axis], value, *values[axis + 1 :])


def _pooled_type(handle: FileHandle, path: str) -> Any:
    """The HDF5 type of the pooled dataset at ``path``, fetched for this one use."""
    return handle.dataset_for_read(path).id.get_type()


def _pooled_dataset(handle: FileHandle, path: str, allowance: int) -> Any:
    """The pooled dataset at ``path`` for one block of a read. A read with an approved raise
    passes it on as ``cache_allowance``, so a filtered dataset whose chunks bypass the cache is
    kept (or reopened) with a one-chunk cache."""
    if allowance > 0:
        return handle.dataset_for_read(path, cache_allowance=allowance)
    return handle.dataset_for_read(path)


def _unallocated_contiguous(info: NodeInfo, *, swmr: bool) -> bool:
    """A contiguous dataset whose storage was never allocated, so every element reads as the
    fill value: no stored bytes (and the size was computed), no external raw storage, and not
    an SWMR file, whose writer may allocate it at any time."""
    return (
        info.layout is Layout.CONTIGUOUS
        and info.storage_bytes == 0
        and not info.storage_pending
        and not info.external_files
        and not swmr
    )


def _external_error(exc: BaseException, handle: FileHandle, recipe: _Recipe) -> FileOpenError:
    """Which external raw-data file HDF5 could not open, and why: HDF5 only says "unable to open
    external raw data file". The first file that is missing, else the first this process may
    not read (looked for next to the HDF5 file), else all of them."""
    files = recipe.info.external_files
    detail = describe_exception(exc)
    for f in files:
        if not f.exists:
            return FileOpenError(
                f.name,
                f"The external raw data file '{f.name}' does not exist, so the values of "
                f"'{recipe.path}' stored in it cannot be read.",
                errno=errno_mod.ENOENT,
                detail=detail,
                hint="Put the file back next to the HDF5 file.",
            )
    base_dir = os.path.dirname(handle.path)
    for f in files:
        path = hdf5_path(f.name if os.path.isabs(f.name) else os.path.join(base_dir, f.name))
        if os.path.exists(path) and not os.access(path, os.R_OK):
            return FileOpenError(
                f.name,
                f"The external raw data file '{f.name}' cannot be read: permission denied. "
                f"It holds values of '{recipe.path}'.",
                errno=errno_mod.EACCES,
                detail=detail,
                hint="Ask for read access to the file, or copy it somewhere you can read.",
            )
    names = ", ".join(f"'{f.name}'" for f in files)
    return FileOpenError(
        files[0].name,
        f"The external raw data files of '{recipe.path}' could not be opened: {names}.",
        detail=detail,
        hint="Check that the files can be read and that no other program locks them.",
    )


# ------------------------------------------------------------------- what the Slicer keeps
class _TooManyChunks(Exception):
    """Stops ``H5Dchunk_iter`` (raised from its callback)."""


def _chunk_is_written(dsid: Any, offset: tuple[int, ...]) -> bool:
    """Whether the chunk at ``offset`` (in elements) holds data, by HDF5's own lookup of one chunk
    (2 µs, whatever the index), which h5py offers only on the way to reading a raw chunk: it
    compares the stored size with the size of ``out`` before it reads anything, so an empty
    ``out`` is refused with that size for a written chunk, while HDF5 fails for one that has no
    storage. (``get_chunk_info`` and ``get_num_chunks`` walk the whole index holding the GIL,
    21-41 ms at 400,000 chunks.) Any other outcome counts as not written. Only for a dataset
    that holds a chunk at all: without any, HDF5 leaves the size unset, and any chunk may seem
    written."""
    try:
        dsid.read_direct_chunk(offset, out=bytearray())
    except ValueError as exc:
        return "out buffer" in str(exc)
    except Exception:
        return False
    return False


def _looks_full(
    dsid: Any, grid: tuple[int, ...], chunks: tuple[int, ...], strides: tuple[int, ...]
) -> bool:
    """Whether :data:`_FULL_SAMPLES` chunks spread over the grid, the last one included, all hold
    data. One lies in each equal part of the grid (in C order), at a place that differs from
    part to part, so that neither an unwritten end nor a regular pattern looks full. A walk that
    ends at the first chunk then shows that there is one (:func:`_chunk_is_written`)."""
    total = iprod(grid)
    for i in range(_FULL_SAMPLES):
        start, stop = total * i // _FULL_SAMPLES, total * (i + 1) // _FULL_SAMPLES
        at = total - 1
        if i < _FULL_SAMPLES - 1:  # a fraction of the part, from the golden ratio
            at = start + ((stop - start) * (i * 0x9E3779B1 & 0xFFFFFFFF) >> 32)
        offset = []
        for stride, chunk in zip(strides, chunks, strict=True):
            index, at = divmod(at, stride)
            offset.append(index * chunk)
        if not _chunk_is_written(dsid, tuple(offset)):
            return False
    return dsid.chunk_iter(lambda _stored: True) is True


def _list_written(dsid: Any, info: NodeInfo) -> _Written:
    """The chunks of a chunked dataset that hold data; ``None`` when every block is to be read:
    all chunks hold data, more than :data:`MAX_INDEXED_CHUNKS` do, or they cannot be listed
    (HDF5 then reads unwritten chunks as the fill value itself). Up to
    :data:`~tinyh5.core.nodeinfo.STORAGE_SIZE_IO_MAX_CHUNKS` grid chunks they are counted first,
    from the stored size when unfiltered (each chunk takes exactly its size), else by
    ``H5Dget_num_chunks``, and listed only when there are few enough; larger grids (and
    snapshots whose stored size was not computed) skip the count, which walks the whole index
    holding the GIL, and are listed unless they look full (:func:`_looks_full`): a full
    dataset's listing is thrown away, and after a wrong guess HDF5 only fills in the unwritten
    chunks itself. The listing is one ``H5Dchunk_iter`` walk, stopped after
    :data:`MAX_INDEXED_CHUNKS` written chunks; every :data:`YIELD_EVERY` chunks it is a safe
    point of the thread's GIL pacer (:func:`tinyh5.core.gilpace.yield_point`): each callback
    takes and gives back the GIL, which keeps another thread's wait for it from running out, so
    without a pause the first tile job, the one that walks, could hold the UI thread off for all
    of its length (133-228 ms on CI's Linux runner for 400,000 written chunks, which are no
    longer listed)."""
    shape, chunks = info.shape, info.chunks
    if not shape or chunks is None:
        return None
    grid = tuple(ceil_div(s, c) for s, c in zip(shape, chunks, strict=True))
    total = iprod(grid)
    if total > _MAX_LINEAR:
        return None
    strides = tuple(iprod(grid[d + 1 :]) for d in range(len(grid)))
    offsets: list[tuple[int, ...]] = []
    append = offsets.append

    def visit(stored: Any) -> None:
        # h5py's StoreInfo (chunk_offset: a tuple of ints, filter_mask, byte_offset, size),
        # unpacked rather than read by name and kept rather than copied: the walk holds the
        # GIL between calls, and this cut it from 42 to 29 ms for 65,536 chunks (R10)
        chunk_offset, _mask, byte_offset, size = stored
        if byte_offset is None or not size:
            return
        written = len(offsets)
        if written >= MAX_INDEXED_CHUNKS:
            raise _TooManyChunks
        if not written & (YIELD_EVERY - 1):
            yield_point()
        append(chunk_offset)

    try:
        if total <= STORAGE_SIZE_IO_MAX_CHUNKS and not info.storage_pending:
            if info.filters:
                count = int(dsid.get_num_chunks())
            else:
                count = info.storage_bytes // max(1, info.chunk_bytes or 0)
            if count >= total or count > MAX_INDEXED_CHUNKS:
                return None
        elif total > _FULL_SAMPLES and _looks_full(dsid, grid, chunks, strides):
            return None
        dsid.chunk_iter(visit)
    except _TooManyChunks:
        return None
    except Exception:
        log.debug("listing the chunks of %s failed; reading them all", info.path, exc_info=True)
        return None
    if len(offsets) >= total:  # every chunk holds data
        return None
    coords = np.array(offsets, dtype=np.int64).reshape(len(offsets), len(grid))
    coords //= np.array(chunks, dtype=np.int64)
    linear = np.sort(coords @ np.array(strides, dtype=np.int64))
    return _WrittenChunks(strides, linear)


# ----------------------------------------------------------------------- fill runs (plots)
def _refuse_target(path: str) -> None:
    """``ValueError`` for a table target where only datasets are read (plans, streams,
    planes): no NUL path reaches HDF5, and a table is read with :meth:`Slicer.read`."""
    target = split_target(path)
    if target is not None:
        raise ValueError(f"'{target[0]}' is a table, not a dataset")


def _require_dataset(info: NodeInfo) -> None:
    """Refuse what is not a dataset, as reads do (:meth:`Slicer._recipe`)."""
    if info.kind is NodeKind.BROKEN_LINK:
        target = info.link.text if info.link is not None else "?"
        raise BrokenLinkError(info.path, target, info.broken_reason or "")
    kind = info.object_kind
    if kind is not NodeKind.DATASET:
        raise NotADatasetError(info.path, _KIND_WORDS.get(kind, kind.value.replace("_", " ")))


def _series_position(
    path: str, shape: tuple[int, ...], axis: object, index: object
) -> tuple[int, tuple[int, ...]]:
    """The axis (made non-negative) and the full index (one entry per dimension, the axis entry
    0, negative entries wrapped as NumPy does) of the 1-D series of a dataset of ``shape`` along
    ``axis`` at ``index``. ``index`` has one entry per dimension (the axis entry is ignored, as
    in a plot's column reference) or one per dimension other than ``axis``."""
    ndim = len(shape)
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise SelectionError(f"the axis must be an int, not {type(axis).__name__}")
    ax = int(axis)
    if not -ndim <= ax < ndim:
        raise SelectionError(f"axis {ax} does not exist: '{path}' has {_plural(ndim, 'dimension')}")
    ax %= ndim
    if not isinstance(index, (tuple, list)):
        raise SelectionError(f"the index must be a tuple of ints, not {type(index).__name__}")
    items = tuple(index)
    if len(items) == ndim - 1:
        items = (*items[:ax], 0, *items[ax:])
    elif len(items) != ndim:
        raise SelectionError(
            f"the index of a series of '{path}' needs one int per dimension ({ndim}), "
            f"got {len(items)}"
        )
    full: list[int] = []
    for d, (item, size) in enumerate(zip(items, shape, strict=True)):
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise SelectionError(
                f"index entries must be ints, got {type(item).__name__} on axis {d}"
            )
        if d == ax:
            full.append(0)
            continue
        i = int(item)
        if not -size <= i < size:
            raise SelectionError(f"index {i} is out of range for axis {d} with size {size}")
        full.append(i % size)
    return ax, tuple(full)


def _fill_scalar(info: NodeInfo) -> np.generic | None:
    """What unwritten storage of the dataset reads as, as a NumPy scalar of its native read
    dtype (a record for compounds; object members kept), when reads see the fill value: it is
    defined (by the writer or HDF5's default), written into reads (fill time not "never") and
    readable, and the type is no variable-length or reference type (which has no NumPy scalar);
    else ``None``."""
    fill = info.fill
    dti = info.dtype_info
    if (
        fill is None
        or dti is None
        or dti.read_dtype is None
        or fill.status not in ("user", "default")
        or fill.fill_time == "never"
        or fill.value is None
    ):
        return None
    source_dtype = dti.read_dtype
    dtype = _native_dtype(source_dtype)
    if dtype.subdtype is not None or (dtype.hasobject and dtype.names is None):
        return None
    try:
        source: np.ndarray[Any, Any] = np.zeros((), dtype=source_dtype)  # objects start None
        source[()] = fill.value
        element = source if dtype == source_dtype else source.astype(dtype)
        value: object = element[()]
    except Exception:
        log.debug("fill value of %s not usable", info.path, exc_info=True)
        return None
    return value if isinstance(value, np.generic) else None


def _no_runs() -> NDArray[np.int64]:
    runs: NDArray[np.int64] = np.zeros((0, 2), dtype=np.int64)
    runs.flags.writeable = False
    return runs


def _one_run(n: int) -> NDArray[np.int64]:
    """``[[0, n]]``, or no run when ``n`` is 0."""
    if n == 0:
        return _no_runs()
    runs: NDArray[np.int64] = np.array([[0, n]], dtype=np.int64)
    runs.flags.writeable = False
    return runs


def _series_runs(
    written: _WrittenChunks,
    chunks: tuple[int, ...],
    shape: tuple[int, ...],
    axis: int,
    index: tuple[int, ...],
) -> NDArray[np.int64]:
    """The rows of the series along ``axis`` at ``index`` whose chunks hold data, as merged
    runs cut at chunk boundaries (the last chunk ends at the axis length). The listing has at
    most :data:`MAX_INDEXED_CHUNKS` entries, so this is a few vectorised passes over them."""
    grid = tuple(ceil_div(s, c) for s, c in zip(shape, chunks, strict=True))
    linear = written.linear
    keep: NDArray[np.bool_] = linear < iprod(grid)  # no chunk beyond the extent wraps around
    for d, (stride, size, extent) in enumerate(zip(written.strides, grid, chunks, strict=True)):
        if d != axis:
            keep &= (linear // stride) % size == index[d] // extent
    along: NDArray[np.int64] = (linear[keep] // written.strides[axis]) % grid[axis]
    if len(along) == 0:
        return _no_runs()
    breaks = np.flatnonzero(np.diff(along) != 1) + 1
    first = along[np.concatenate(([0], breaks))]
    last = along[np.concatenate((breaks - 1, [len(along) - 1]))]
    rows_per_chunk, n = chunks[axis], shape[axis]
    runs: NDArray[np.int64] = np.empty((len(first), 2), dtype=np.int64)
    runs[:, 0] = first * rows_per_chunk
    stops = np.full(len(last), n, dtype=np.int64)
    inner = last + 1 < grid[axis]  # the last chunk ends at n: no product beyond it
    stops[inner] = (last[inner] + 1) * rows_per_chunk
    runs[:, 1] = stops
    runs.flags.writeable = False
    return runs


def _plane_position(
    path: str,
    shape: tuple[int, ...],
    dims: object,
    index: object,
    channel_dim: object,
) -> tuple[int, int, int | None, tuple[int, ...]]:
    """The row and column dimensions, the channel dimension (or ``None``) made non-negative,
    and the full index (one entry per dimension; those three entries 0, negative entries
    wrapped as NumPy does) of a plane of a dataset of ``shape``."""
    ndim = len(shape)

    def dimension(value: object, what: str) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise SelectionError(f"the {what} must be an int, not {type(value).__name__}")
        d = int(value)
        if not -ndim <= d < ndim:
            raise SelectionError(
                f"dimension {d} does not exist: '{path}' has {_plural(ndim, 'dimension')}"
            )
        return d % ndim

    if not isinstance(dims, (tuple, list)) or len(dims) != 2:
        raise SelectionError("the plane's dimensions must be a (row, column) pair of ints")
    rd = dimension(dims[0], "row dimension")
    cd = dimension(dims[1], "column dimension")
    if rd == cd:
        raise SelectionError(f"the plane's row and column dimensions are both {rd}")
    ch = None if channel_dim is None else dimension(channel_dim, "channel dimension")
    if ch in (rd, cd):
        raise SelectionError(f"the channel dimension {ch} is a dimension of the plane")
    if not isinstance(index, (tuple, list)):
        raise SelectionError(f"the index must be a tuple of ints, not {type(index).__name__}")
    items = tuple(index)
    if len(items) != ndim:
        raise SelectionError(
            f"the index of a plane of '{path}' needs one int per dimension ({ndim}), "
            f"got {len(items)}"
        )
    full: list[int] = []
    for d, (item, size) in enumerate(zip(items, shape, strict=True)):
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise SelectionError(
                f"index entries must be ints, got {type(item).__name__} on axis {d}"
            )
        if d in (rd, cd, ch):
            full.append(0)
            continue
        i = int(item)
        if not -size <= i < size:
            raise SelectionError(f"index {i} is out of range for axis {d} with size {size}")
        full.append(i % size)
    return rd, cd, ch, tuple(full)


def _plane_written(
    written: _WrittenChunks,
    chunks: tuple[int, ...],
    shape: tuple[int, ...],
    *,
    dims: tuple[int, int],
    channel_dim: int | None,
    index: tuple[int, ...],
) -> NDArray[np.int64]:
    """The tiles of the plane along ``dims`` at ``index`` whose chunks hold data, as sorted
    unique ``(tile_row, tile_col)`` pairs; with a channel dimension a tile counts when any chunk
    across it holds data. The listing has at most :data:`MAX_INDEXED_CHUNKS` entries, so this
    is a few vectorised passes over them."""
    rd, cd = dims
    grid = tuple(ceil_div(s, c) for s, c in zip(shape, chunks, strict=True))
    linear = written.linear
    keep: NDArray[np.bool_] = linear < iprod(grid)  # no chunk beyond the extent wraps around
    for d, (stride, size, extent) in enumerate(zip(written.strides, grid, chunks, strict=True)):
        if d not in (rd, cd, channel_dim):
            keep &= (linear // stride) % size == index[d] // extent
    chosen = linear[keep]
    tile_row = (chosen // written.strides[rd]) % grid[rd]
    tile_col = (chosen // written.strides[cd]) % grid[cd]
    pairs = np.unique(tile_row * grid[cd] + tile_col)
    tiles: NDArray[np.int64] = np.empty((len(pairs), 2), dtype=np.int64)
    tiles[:, 0] = pairs // grid[cd]
    tiles[:, 1] = pairs % grid[cd]
    tiles.flags.writeable = False
    return tiles


def _same_type(a: DtypeInfo, b: DtypeInfo) -> bool:
    """Whether two descriptions are of one type. ``==`` on NumPy dtypes ignores the metadata
    h5py keeps in them (vlen and enum base types, string encodings): that is compared too."""
    if a != b:
        return False
    for x, y in ((a.numpy, b.numpy), (a.read_dtype, b.read_dtype)):
        if x is None or y is None:
            if x is not y:
                return False
        elif _metadata_text(x) != _metadata_text(y):
            return False
    return True


class _InfoEntry:
    __slots__ = ("info", "nbytes", "type_key", "written")

    def __init__(self, info: NodeInfo, nbytes: int, type_key: _TypeKey | None) -> None:
        self.info = info
        self.nbytes = nbytes  # reserved for it: the snapshot (its type too unless shared) ...
        self.type_key = type_key  # ... and its written chunks once listed
        self.written: _Written | _Unknown = _NOT_LISTED


class _SharedType:
    __slots__ = ("dtype_info", "key", "nbytes", "refs")

    def __init__(self, key: _TypeKey, dtype_info: DtypeInfo, nbytes: int) -> None:
        self.key = key  # entries refer to this tuple, not to the text of their own inspection
        self.dtype_info = dtype_info
        self.nbytes = nbytes
        self.refs = 0


def _rebased_fill(fill: FillInfo | None, dti: DtypeInfo) -> FillInfo | None:
    """``fill`` with a NumPy scalar value remade in ``dti``'s read dtype. A structured fill
    value refers to the dtype it was read with, which is as large as the type's description:
    without this, snapshots sharing a 400-field type still held 110 KB each."""
    value = None if fill is None else fill.value
    target = dti.read_dtype
    if (
        fill is None
        or not isinstance(value, np.generic)
        or target is None
        or target.hasobject
        or value.dtype is target
        or value.dtype != target
        or _metadata_text(value.dtype) != _metadata_text(target)
    ):
        return fill
    return replace(fill, value=np.frombuffer(value.tobytes(), dtype=target)[0])


def _release_held(budget: MemoryBudget, held: list[int]) -> None:
    """GC backstop of :class:`_InfoCache`, as the block cache's: the bytes go to a lease that is
    dropped at once, whose own backstop queues them for the budget to reclaim under its lock."""
    nbytes, held[0] = held[0], 0
    if nbytes:
        BudgetLease(budget, DECODED_STRINGS, nbytes)  # adopts the reservation; dropped at once


class _InfoCache:
    """What the Slicer knows about each dataset in each file generation: its NodeInfo and, once
    a read needed them, its written chunks.

    At most ``entries`` are kept, and only as many bytes (measured with
    :func:`~tinyh5.core.util.measure_graph_bytes`) as the budget's ``decoded_strings`` account
    lets it reserve: least recently used entries are dropped to make room, and a snapshot that
    does not fit in an empty cache is not kept. When that account's limit shrinks, the next
    lookup trims the cache. A snapshot is mostly its type's description (1.5 MB for a compound
    of 2,000 fields), so identical types are kept and reserved once, shared between snapshots:
    11 more datasets of one 400-field type then held 48 KB instead of 3.5 MB. A cache dropped
    without :meth:`clear` returns its bytes when it is garbage-collected.
    """

    def __init__(self, budget: MemoryBudget, entries: int) -> None:
        self._budget = budget
        self._max_entries = entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[_InfoKey, _InfoEntry] = OrderedDict()
        self._types: dict[_TypeKey, _SharedType] = {}
        self._held = [0]
        finalizer = weakref.finalize(self, _release_held, budget, self._held)
        finalizer.atexit = False

    @property
    def nbytes(self) -> int:
        """Bytes reserved in ``decoded_strings``."""
        return self._held[0]

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: _InfoKey) -> NodeInfo | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            self._follow_limit_locked()
            return None if entry is None else entry.info

    def put(self, key: _InfoKey, info: NodeInfo, *, keep_existing: bool = False) -> NodeInfo:
        """Keep ``info`` under ``key`` if it fits. Returns it, with its type description replaced
        by an identical one already kept. With ``keep_existing`` a snapshot already kept under
        ``key`` stays and is returned instead (``info`` is then dropped)."""
        if keep_existing:
            kept = self._kept(key)
            if kept is not None:
                return kept
        dti = info.dtype_info
        fill = None if dti is None else _rebased_fill(info.fill, dti)
        if fill is not info.fill:
            info = replace(info, fill=fill)
        own = measure_graph_bytes(
            info, skip=() if dti is None else (dti, dti.numpy, dti.read_dtype)
        )
        type_bytes = 0 if dti is None else measure_graph_bytes(dti)
        type_key: _TypeKey | None = None if dti is None else (dti.long, dti.short, dti.size)
        with self._lock:
            if keep_existing and key in self._entries:  # adopted meanwhile by another thread
                self._entries.move_to_end(key)
                return self._entries[key].info
            self._drop_locked(key)  # another thread inspected it too
            shared = None if type_key is None else self._types.get(type_key)
            if shared is not None and (dti is None or not _same_type(shared.dtype_info, dti)):
                shared = None
                type_key = None  # the same text for another type: kept with the snapshot
            if shared is not None:
                type_key = shared.key
                fill = _rebased_fill(info.fill, shared.dtype_info)
                info = replace(info, dtype_info=shared.dtype_info, fill=fill)
                shared.refs += 1  # held while room is made
            while len(self._entries) >= self._max_entries:
                self._evict_locked(None)
            needed = own if shared is not None else own + type_bytes
            if not self._make_room_locked(needed, None):
                if shared is not None and type_key is not None:
                    self._unref_locked(type_key)
                return info
            if shared is None and type_key is not None and dti is not None:
                self._types[type_key] = new = _SharedType(type_key, dti, type_bytes)
                new.refs = 1
                needed = own
            self._entries[key] = _InfoEntry(info, needed, type_key)
            return info

    def _kept(self, key: _InfoKey) -> NodeInfo | None:
        """The snapshot kept under ``key`` (marked as just used), or ``None``; never trims."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry.info

    def written(self, key: _InfoKey) -> _Written | _Unknown:
        """The written chunks kept for ``key``, or ``_NOT_LISTED``."""
        with self._lock:
            entry = self._entries.get(key)
            return _NOT_LISTED if entry is None else entry.written

    def set_written(self, key: _InfoKey, written: _Written) -> None:
        """Keep the written chunks with the snapshot of ``key``, if it is kept and they fit."""
        nbytes = 0 if written is None else written.nbytes
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.written is not _NOT_LISTED:
                return
            self._entries.move_to_end(key)
            if not self._make_room_locked(nbytes, key):
                return
            entry.written = written
            entry.nbytes += nbytes

    def drop(self, matches: Callable[[FileKey], bool]) -> set[FileKey]:
        """Drop the entries of every file ``matches`` accepts; returns their file keys."""
        with self._lock:
            keys = [key for key in self._entries if matches(key[0])]
            for key in keys:
                self._drop_locked(key)
            return {key[0] for key in keys}

    def clear(self) -> None:
        with self._lock:
            for key in list(self._entries):
                self._drop_locked(key)

    def _make_room_locked(self, needed: int, keep: _InfoKey | None) -> bool:
        """Reserve ``needed`` bytes, dropping least recently used entries other than ``keep``
        until they fit; ``False`` when they do not."""
        if needed > self._budget.limit(DECODED_STRINGS):
            return False
        while not self._budget.try_reserve(DECODED_STRINGS, needed):
            if not self._evict_locked(keep):
                return False
        self._held[0] += needed
        return True

    def _evict_locked(self, keep: _InfoKey | None) -> bool:
        victim = next((key for key in self._entries if key != keep), None)
        if victim is None:
            return False
        self._drop_locked(victim)
        return True

    def _drop_locked(self, key: _InfoKey) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        self._release_locked(entry.nbytes)
        if entry.type_key is not None:
            self._unref_locked(entry.type_key)

    def _unref_locked(self, type_key: _TypeKey) -> None:
        shared = self._types[type_key]
        shared.refs -= 1
        if shared.refs <= 0:
            del self._types[type_key]
            self._release_locked(shared.nbytes)

    def _release_locked(self, nbytes: int) -> None:
        if nbytes:
            self._held[0] -= nbytes
            self._budget.release(DECODED_STRINGS, nbytes)

    def _follow_limit_locked(self) -> None:
        limit = self._budget.limit(DECODED_STRINGS)
        while self._held[0] > limit and self._entries:
            self._evict_locked(None)


class _Planned:
    """A table plan with the synthetic NodeInfos of its target's parts."""

    __slots__ = ("index", "plan", "table")

    def __init__(self, plan: TablePlan, table: NodeInfo, index: NodeInfo | None) -> None:
        self.plan = plan
        self.table = table
        self.index = index


class _PlanCache:
    """Table plans per (file key, group, generation), as :class:`_InfoCache` keeps NodeInfos:
    at most ``entries``, and only as many measured bytes as ``decoded_strings`` lets it reserve
    without ``force``; least recently used entries are dropped to make room, and a plan that
    does not fit in an empty cache is not kept (the caller uses it once, the next call plans
    again). A refusal is kept as its reason text. When that account's limit shrinks, the next
    lookup trims the cache; a cache dropped without :meth:`clear` returns its bytes when it is
    garbage-collected."""

    def __init__(self, budget: MemoryBudget, entries: int) -> None:
        self._budget = budget
        self._max_entries = entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[_PlanKey, tuple[_Planned | str, int]] = OrderedDict()
        self._held = [0]
        finalizer = weakref.finalize(self, _release_held, budget, self._held)
        finalizer.atexit = False

    @property
    def nbytes(self) -> int:
        return self._held[0]

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: _PlanKey) -> _Planned | str | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            limit = self._budget.limit(DECODED_STRINGS)
            while self._held[0] > limit and self._entries:
                self._evict_locked()
            entry = self._entries.get(key)
            return None if entry is None else entry[0]

    def put(self, key: _PlanKey, value: _Planned | str) -> None:
        if isinstance(value, str):
            needed = measure_graph_bytes(value) + _REFUSAL_BYTES
        else:
            needed = measure_graph_bytes(value)
        with self._lock:
            self._drop_locked(key)
            if needed > self._budget.limit(DECODED_STRINGS):
                return  # it would not fit even in an empty cache: used once, never kept
            while len(self._entries) >= self._max_entries:
                self._evict_locked()
            while not self._budget.try_reserve(DECODED_STRINGS, needed):
                if not self._evict_locked():
                    return
            self._held[0] += needed
            self._entries[key] = (value, needed)

    def drop(self, matches: Callable[[FileKey], bool]) -> set[FileKey]:
        with self._lock:
            keys = [key for key in self._entries if matches(key[0])]
            for key in keys:
                self._drop_locked(key)
            return {key[0] for key in keys}

    def clear(self) -> None:
        with self._lock:
            for key in list(self._entries):
                self._drop_locked(key)

    def _evict_locked(self) -> bool:
        victim = next(iter(self._entries), None)
        if victim is None:
            return False
        self._drop_locked(victim)
        return True

    def _drop_locked(self, key: _PlanKey) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None and entry[1]:
            self._held[0] -= entry[1]
            self._budget.release(DECODED_STRINGS, entry[1])


class _Watch:
    """The close and refresh listener of one handle for one Slicer. It holds the Slicer only
    weakly: handles used to keep every Slicer that ever read from them alive, with its block
    cache and that cache's reservation, for as long as they stayed open. Once the Slicer is
    gone, the next event unregisters the listener."""

    __slots__ = ("__weakref__", "_slicer", "_unsubscribe")

    def __init__(self, slicer: Slicer, handle: FileHandle) -> None:
        self._slicer = weakref.ref(slicer)
        self._unsubscribe: tuple[Callable[[], None], ...] = (
            handle.add_close_listener(self),
            handle.add_refresh_listener(self),
        )

    def __call__(self, file_key: FileKey) -> None:
        slicer = self._slicer()
        if slicer is None:
            self.cancel()
        else:
            slicer._forget(file_key)

    def cancel(self) -> None:
        """Unregister from the handle (idempotent)."""
        unsubscribe, self._unsubscribe = self._unsubscribe, ()
        for call in unsubscribe:
            call()


# ---------------------------------------------------------------------------------- slicer
class Slicer:
    """Reads dataset values within the memory budget (see the module docstring).

    ``cache`` is the block cache to use; by default the Slicer creates its own, accounted in the
    budget's ``block_cache`` account with :data:`~tinyh5.core.blockcache.ENTRY_OVERHEAD` per
    entry. NodeInfo snapshots are kept within the ``decoded_strings`` account. Thread-safe: the
    internal caches are locked, and h5py serialises HDF5 calls. :meth:`close` returns what it
    holds to the budget; so does dropping it (handles hold it only weakly).
    """

    def __init__(self, budget: MemoryBudget, cache: BlockCache | None = None) -> None:
        self._budget = budget
        self._owns_cache = cache is None
        self._cache = (
            cache if cache is not None else BlockCache(budget, entry_overhead=ENTRY_OVERHEAD)
        )
        self._lock = threading.Lock()
        self._closed = False
        self._infos = _InfoCache(budget, _INFO_ENTRIES)
        self._plans = _PlanCache(budget, TABLE_PLAN_ENTRIES)
        self._member_types: OrderedDict[_InfoKey, bool] = OrderedDict()
        self._estimates: OrderedDict[_EstimateKey, float] = OrderedDict()
        self._vmaps: OrderedDict[_InfoKey, _VirtualMap] = OrderedDict()
        self._sources: OrderedDict[_SourceKey, _Inspected] = OrderedDict()
        self._watched: weakref.WeakSet[FileHandle] = weakref.WeakSet()
        self._watches: weakref.WeakSet[_Watch] = weakref.WeakSet()

    @property
    def budget(self) -> MemoryBudget:
        return self._budget

    @property
    def cache(self) -> BlockCache:
        return self._cache

    # ------------------------------------------------------------------ metadata
    @property
    def info_nbytes(self) -> int:
        """Bytes the NodeInfo snapshots (and their written-chunk lists) hold in the
        ``decoded_strings`` account. Any thread."""
        return self._infos.nbytes

    def info(self, handle: FileHandle, path: str) -> NodeInfo:
        """:func:`inspect_node` of ``path``, cached per (file key, path, generation) within the
        ``decoded_strings`` account; identical type descriptions are shared between
        snapshots. The stored size of datasets with more than
        :data:`~tinyh5.core.nodeinfo.STORAGE_SIZE_IO_MAX_CHUNKS` chunks is not computed (its
        walk of the chunk index holds the GIL: 37.9 ms at 400,000 chunks): such snapshots are
        ``storage_pending``.

        A table target (``adapters.table_target``, Milestone 5b) gives the synthetic dataset
        NodeInfo of its part (``core.tables.table_node_info``) from the cached plan
        (:meth:`table_plan`)."""
        target = split_target(path)
        if target is not None:
            return self._table_info(handle, *target)
        norm = normalize_path(path)
        key: _InfoKey = (handle.key, norm, handle.generation)
        self._watch(handle)
        cached = self._infos.get(key)
        if cached is not None:
            return cached
        info = inspect_node(handle, norm, storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS)
        return self._infos.put(key, info)

    def peek_info(self, handle: FileHandle, path: str) -> NodeInfo | None:
        """The snapshot :meth:`info` keeps for ``path`` in the handle's current generation, or
        ``None``; makes no HDF5 call. Any thread."""
        target = split_target(path)
        if target is not None:
            return self._peek_table(handle, *target)
        try:
            key: _InfoKey = (handle.key, normalize_path(path), handle.generation)
        except TinyH5Error:  # a handle that was never opened has nothing cached
            return None
        return self._infos.get(key)

    def adopt_info(self, handle: FileHandle, path: str, info: NodeInfo) -> NodeInfo:
        """Keep ``info`` (inspected elsewhere, e.g. for the Inspector) as the snapshot of
        ``path`` in the handle's current generation, unless one is kept already: then that one
        stays. Returns the snapshot to use from now on (the kept one, or ``info`` with its fill
        value and type description possibly replaced by shared, equal ones), so that both users
        share one object. ``info`` must describe the dataset at ``path`` (``ValueError``
        otherwise). Any thread; no HDF5 call. A table target's snapshot is the plan's own (it is
        never replaced): the kept one, or ``info`` when its plan is not cached."""
        if split_target(path) is not None:
            return self.peek_info(handle, path) or info
        norm = normalize_path(path)
        given: object = info
        if not isinstance(given, NodeInfo):
            raise ValueError(f"a NodeInfo is needed, not {type(given).__name__}")
        if not info.is_dataset:
            kind = info.object_kind.value.replace("_", " ")
            raise ValueError(f"only dataset snapshots can be adopted, not a {kind} ('{norm}')")
        if info.path != norm:
            raise ValueError(f"the snapshot of '{info.path}' cannot be kept for '{norm}'")
        key: _InfoKey = (handle.key, norm, handle.generation)
        self._watch(handle)
        return self._infos.put(key, info, keep_existing=True)

    def vlen_estimate(
        self, handle: FileHandle, path: str, fields: Iterable[str] | None = None
    ) -> float | None:
        """Current estimate of Python-object bytes per element (``None``: not measured yet).
        For a table target: the largest estimate of the sources of the requested columns, from
        the cached plan only (``None`` while the plan or every estimate is unknown)."""
        target = split_target(path)
        if target is not None:
            return self._table_vlen_estimate(handle, target[0], target[1], fields)
        key: _EstimateKey = (
            handle.key,
            normalize_path(path),
            None if fields is None else tuple(fields),
        )
        with self._lock:
            return self._estimates.get(key)

    def _watch(self, handle: FileHandle) -> None:
        """Forget what was cached for a handle's file when it is closed or refreshed. A new
        handle on the same unchanged file starts again at generation 0 with the same key, and
        the files that virtual sources, external raw storage and external links read may have
        changed in between; after a refresh, entries of the old generation are unreachable. Raises
        :class:`TinyH5Error` once the Slicer is closed."""
        with self._lock:
            if self._closed:
                raise TinyH5Error("This Slicer was closed.")
            try:
                if handle in self._watched:
                    return
                self._watched.add(handle)
            except TypeError:  # a handle type without weak references: nothing to forget
                return
            self._watches.add(_Watch(self, handle))

    def _forget(self, file_key: FileKey) -> None:
        """Drop metadata, estimates, virtual-dataset maps and cached blocks recorded under
        ``file_key``."""
        self._infos.drop(lambda key: key == file_key)
        self._plans.drop(lambda key: key == file_key)
        with self._lock:
            for info_key in [k for k in self._member_types if k[0] == file_key]:
                del self._member_types[info_key]
            for estimate_key in [k for k in self._estimates if k[0] == file_key]:
                del self._estimates[estimate_key]
            for info_key in [k for k in self._vmaps if k[0] == file_key]:
                del self._vmaps[info_key]
            for source_key in [k for k in self._sources if k[0] == file_key]:
                del self._sources[source_key]
        self._cache.invalidate_file(file_key)

    def invalidate(self, handle: FileHandle) -> None:
        """Forget everything known about the file of ``handle`` (all generations): metadata,
        estimates and cached blocks."""
        try:
            current = handle.key
        except TinyH5Error:
            return
        files: set[FileKey] = {current}
        files |= self._infos.drop(current.same_file)
        files |= self._plans.drop(current.same_file)
        with self._lock:
            for info_key in [k for k in self._member_types if k[0].same_file(current)]:
                files.add(info_key[0])
                del self._member_types[info_key]
            for estimate_key in [k for k in self._estimates if k[0].same_file(current)]:
                files.add(estimate_key[0])
                del self._estimates[estimate_key]
            for info_key in [k for k in self._vmaps if k[0].same_file(current)]:
                files.add(info_key[0])
                del self._vmaps[info_key]
            for source_key in [k for k in self._sources if k[0].same_file(current)]:
                files.add(source_key[0])
                del self._sources[source_key]
        for file_key in files:
            self._cache.invalidate_file(file_key)

    def close(self) -> None:
        """Stop watching files and return what this Slicer holds to the budget: its metadata
        snapshots and, when it created its block cache, the cached blocks (a cache it was given
        is left as it is). Idempotent; reads through it then raise :class:`TinyH5Error`."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            watches = list(self._watches)
            self._watches.clear()
            self._watched.clear()
            self._member_types.clear()
            self._estimates.clear()
            self._vmaps.clear()
            self._sources.clear()
        for watch in watches:
            watch.cancel()
        self._infos.clear()
        self._plans.clear()
        if self._owns_cache:
            self._cache.clear()
            self._cache.close()

    # ------------------------------------------------------------------ public reads
    def plan(self, handle: FileHandle, request: ReadRequest) -> ReadPlan:
        """Every check :meth:`read` makes, raising the same errors, without reading values.
        For variable-length data never read before the cost uses
        :data:`DEFAULT_OBJECT_BYTES` per object instead of a measured estimate. A table target
        is refused with ``ValueError`` (its reads are planned per source dataset)."""
        _refuse_target(request.path)
        return self._prepare(handle, request, probe=False, streaming=False).plan

    def read(self, handle: FileHandle, request: ReadRequest) -> ReadResult:
        """Read the selection into a fresh array (see the module docstring). A table target is
        read by ``core.tables.read_table`` (one read per source dataset); its selection is a
        slice, an int, a 1-tuple of either or ``None``, and ``fields`` name its columns."""
        target = split_target(request.path)
        if target is not None:
            return self._read_table(handle, request, *target)
        prep = self._prepare(handle, request, probe=True, streaming=False)
        plan, recipe = prep.plan, prep.recipe
        lease = self._reserve(plan.cost.peak, request, plan.cost)
        try:
            out_shape = plan.norm.out_shape if plan.norm is not None else (0,)
            out: np.ndarray[Any, Any]
            if plan.direct:  # HDF5 may write nothing into parts of it (fill time "never")
                out = np.zeros(out_shape, dtype=recipe.out_dtype)
            else:  # every element is assigned below; zeros only when it holds objects
                out = _new_array(out_shape, recipe.out_dtype)
            used = hits = fills = 0
            with contextlib.closing(self._walk(handle, prep)) as walk:
                for block, dest, src, ctx in walk:
                    used += 1
                    if plan.direct:
                        source = self._direct_block(ctx, block, dest, src, out)
                    else:
                        values, source = self._block_values(ctx, block)
                        if source == "fill":
                            out[_ellipsis(dest)] = values
                        else:
                            out[_ellipsis(dest)] = values[_ellipsis(src)]
                        del values
                    hits += source == "hit"
                    fills += source == "fill"
            lease = self._settle(lease, _measure(out))
        except BaseException:
            lease.release()
            raise
        return ReadResult(out, lease, plan.cost, used, hits, fills, plan.warnings)

    def iter_blocks(
        self, handle: FileHandle, request: ReadRequest
    ) -> Generator[tuple[tuple[SelItem, ...], np.ndarray[Any, Any]]]:
        """Stream the selection as ``(dest, values)`` pairs, ``out[dest] = values`` filling the
        output :meth:`read` would return, without ever allocating that output.

        Planning and checks run (and raise) here; the budget holds one block (plus decode and
        conversion memory) from the first ``next()`` until the iterator ends or is closed.
        ``values`` is a read-only view valid until the next ``next()`` call. A table target is
        refused with ``ValueError``.
        """
        _refuse_target(request.path)
        prep = self._prepare(handle, request, probe=True, streaming=True)
        return self._stream(handle, prep)

    def snippet(self, request: ReadRequest, *, handle: FileHandle | None = None) -> str:
        """h5py code for the request, e.g. ``f["/imu"].fields(["ax", "ay"])[1_000_000:1_000_100]``.

        A full selection renders as ``[:]`` and an empty tuple as ``[()]``; with ``handle`` a
        scalar or null dataset renders as ``[()]`` too (``[:]`` fails on those in h5py).
        """
        path = normalize_path(request.path)
        text = f"f[{_quote(path)}]"
        if request.fields is not None:
            text += ".fields([" + ", ".join(_quote(name) for name in request.fields) + "])"
        selection = request.selection
        if handle is not None and selection is None:
            shape = self.info(handle, path).shape
            if shape is None or shape == ():
                return text + "[()]"
        if selection is None:
            return text + "[:]"
        items: tuple[object, ...] = selection if isinstance(selection, tuple) else (selection,)
        if not items:
            return text + "[()]"
        parts = [_format_index(item) for item in items]
        if all(_is_full(item) for item in items):
            return text + "[:]"
        return text + "[" + ", ".join(parts) + "]"

    # ------------------------------------------------------------------ storage of a series
    def fill_runs(
        self, handle: FileHandle, path: str, *, axis: int, index: tuple[int, ...]
    ) -> FillRuns | None:
        """Where the 1-D series of ``path`` along ``axis`` at ``index`` may hold data, and the
        storage facts that plan its reads (:class:`FillRuns`), from metadata only: the cached
        snapshot (:meth:`info`) and the written chunks, listed once per file generation and
        shared with reads (no second walk of the chunk index). It never reads values.

        ``index`` gives one int per dimension (the ``axis`` entry is ignored), or one per
        dimension other than ``axis``; negative entries count from the end. The record is:

        * unallocated contiguous storage with a fill value reads see: no written run;
        * allocated contiguous or compact data: the one run ``[0, n)``, no chunks;
        * chunked data whose written chunks are listed: the rows of the chunks along ``axis``
          (at ``index``'s chunk coordinates on the other dimensions) that hold data, ``listed``;
        * chunked data with no listing (every chunk written, more than
          :data:`MAX_INDEXED_CHUNKS` written, a grid beyond int64, or a failed listing): the one
          run ``[0, n)``, not ``listed``, with the chunk extent and size.

        ``None`` (read every row) for virtual datasets, external raw storage, SWMR files (a
        writer may allocate storage at any time), a dataset whose layout is unknown, and unwritten
        rows whose fill value reads do not see (fill time "never", an undefined or unreadable
        fill value, variable-length and reference types). A series with no rows (``n`` 0) has no
        written run.

        Raises as a read does: :class:`FileGoneError` / :class:`FileChangedError` when the file
        went away or changed, :class:`BrokenLinkError` / :class:`NotADatasetError` for anything
        but a dataset, :class:`UnsupportedDtypeError` when its datatype cannot be read at all;
        :class:`SelectionError` for a null or scalar dataspace (no axis), for an ``axis`` or
        ``index`` that does not fit, and for more than 2**63 - 1 rows. Thread: any (the I/O
        thread and the worker).

        A table target has every row written (``core.tables.table_fill_runs``; ``axis`` must be
        0), its row size the target's itemsize."""
        target = split_target(path)
        if target is not None:
            return self._table_fill_runs(handle, target[0], target[1], axis)
        norm = normalize_path(path)
        handle.check_alive()
        self._check_unchanged(handle, norm)
        # The listing is kept under the generation the snapshot belongs to, as reads key it: a
        # refresh on another thread meanwhile leaves it with the old, unreachable generation.
        key: _InfoKey = (handle.key, norm, handle.generation)
        info = self.info(handle, norm)
        _require_dataset(info)
        if info.dtype_info is None:
            raise UnsupportedDtypeError("unknown type", "the dataset's datatype could not be read")
        shape = info.shape
        if shape is None:
            raise SelectionError(
                f"'{info.path}' has an empty (null) dataspace: there are no values to select"
            )
        if not shape:
            raise SelectionError(f"'{info.path}' holds a single value: it has no axis")
        ax, full = _series_position(info.path, shape, axis, index)
        n = shape[ax]
        if n > _MAX_LINEAR:  # HDF5 sizes go to 2**64 - 2; rows are int64 everywhere (rule 12)
            raise SelectionError(
                f"'{info.path}' has {n:,} rows along axis {ax}, more than {_MAX_LINEAR:,}"
            )
        layout = info.layout
        if layout is None or layout is Layout.VIRTUAL or info.external_files or handle.is_swmr:
            return None
        fill = _fill_scalar(info)
        row_bytes = max(1, info.itemsize)
        if layout is Layout.CHUNKED:
            chunks = info.chunks
            if chunks is None or len(chunks) != len(shape):
                return None
            chunk_rows, chunk_bytes = chunks[ax], info.chunk_bytes or 0
            listing = None if n == 0 else self._listed_chunks(handle, info, key)
            if listing is None:
                return FillRuns(
                    n, _one_run(n), fill, "chunked", chunk_rows, chunk_bytes, row_bytes, False
                )
            runs = _series_runs(listing, chunks, shape, ax, full)
            if fill is None and not _all_rows(runs, n):
                return None  # unwritten rows read as nothing defined: HDF5 must answer
            return FillRuns(n, runs, fill, "chunked", chunk_rows, chunk_bytes, row_bytes, True)
        name: StorageLayout = "compact" if layout is Layout.COMPACT else "contiguous"
        if n and _unallocated_contiguous(info, swmr=False):
            if fill is None:
                return None
            return FillRuns(n, _no_runs(), fill, name, 0, 0, row_bytes, False)
        return FillRuns(n, _one_run(n), fill, name, 0, 0, row_bytes, False)

    def plane_tiles(
        self,
        handle: FileHandle,
        path: str,
        *,
        dims: tuple[int, int],
        index: tuple[int, ...],
        channel_dim: int | None = None,
    ) -> PlaneTiles | None:
        """Which tiles of the 2-D plane of ``path`` along ``dims`` (row dimension, column
        dimension) at ``index`` hold data (:class:`PlaneTiles`), from metadata only: the cached
        snapshot and the written chunks, listed once per file generation and shared with reads
        and :meth:`fill_runs`. It never reads values.

        ``index`` gives one int per dimension (the row and column entries are ignored); negative
        entries count from the end. ``channel_dim`` names the colour dimension of an RGB or RGBA
        image, read whole with every pixel: its index entry is ignored, a tile counts as written
        when any chunk across it holds data, :attr:`PlaneTiles.chunk_bytes` covers those chunks
        and :attr:`PlaneTiles.item_bytes` all channels. A chunk spanning several planes counts as
        written for each plane it covers. The record is:

        * chunked data whose written chunks are listed: the plane's written tiles;
        * chunked data with no listing (every chunk written, more than
          :data:`MAX_INDEXED_CHUNKS` written, a grid beyond int64, a failed listing):
          ``written`` ``None`` (every tile counts as written);
        * contiguous or compact data: no tiles, ``allocated`` ``False`` for a contiguous
          dataset whose storage was never allocated.

        ``None`` as :meth:`fill_runs` returns it: virtual datasets, external raw storage, SWMR
        files, an unknown layout, and unwritten tiles (or unallocated storage) whose fill value
        reads do not see. Raises as :meth:`fill_runs` does (:class:`FileGoneError`,
        :class:`FileChangedError`, :class:`BrokenLinkError`, :class:`NotADatasetError`,
        :class:`UnsupportedDtypeError`), and :class:`SelectionError` for a null or scalar
        dataspace or one dimension, for ``dims``, ``channel_dim`` or ``index`` that do not fit,
        and for plane sides beyond 2**63 - 1. Thread: any (the I/O thread and the worker). A
        table target is refused with ``ValueError``."""
        _refuse_target(path)
        norm = normalize_path(path)
        handle.check_alive()
        self._check_unchanged(handle, norm)
        key: _InfoKey = (handle.key, norm, handle.generation)
        info = self.info(handle, norm)
        _require_dataset(info)
        if info.dtype_info is None:
            raise UnsupportedDtypeError("unknown type", "the dataset's datatype could not be read")
        shape = info.shape
        if shape is None:
            raise SelectionError(
                f"'{info.path}' has an empty (null) dataspace: there are no values to select"
            )
        if len(shape) < 2:
            raise SelectionError(
                f"'{info.path}' has {_plural(len(shape), 'dimension')}: a plane needs two"
            )
        rd, cd, ch, full = _plane_position(info.path, shape, dims, index, channel_dim)
        rows, cols = shape[rd], shape[cd]
        if rows > _MAX_LINEAR or cols > _MAX_LINEAR:
            raise SelectionError(
                f"'{info.path}' has a plane of {rows:,} × {cols:,} elements, a side beyond "
                f"{_MAX_LINEAR:,}"
            )
        layout = info.layout
        if layout is None or layout is Layout.VIRTUAL or info.external_files or handle.is_swmr:
            return None
        fill = _fill_scalar(info)
        channels = shape[ch] if ch is not None else 1
        item_bytes = max(1, info.itemsize) * max(1, channels)
        empty = rows == 0 or cols == 0 or channels == 0
        if layout is Layout.CHUNKED:
            chunks = info.chunks
            if chunks is None or len(chunks) != len(shape):
                return None
            per_tile = ceil_div(channels, chunks[ch]) if ch is not None and channels else 1
            chunk_bytes = (info.chunk_bytes or 0) * per_tile
            tile_rows, tile_cols = chunks[rd], chunks[cd]

            def chunked(written: NDArray[np.int64] | None) -> PlaneTiles:
                return PlaneTiles(
                    rows, cols, tile_rows, tile_cols, written, fill, "chunked", chunk_bytes,
                    item_bytes, allocated=True,
                )  # fmt: skip

            if empty:
                return chunked(_no_tiles())
            listing = self._listed_chunks(handle, info, key)
            if listing is None:
                return chunked(None)
            written = _plane_written(
                listing, chunks, shape, dims=(rd, cd), channel_dim=ch, index=full
            )
            tiles = ceil_div(rows, tile_rows) * ceil_div(cols, tile_cols)
            if fill is None and len(written) < tiles:
                return None  # unwritten tiles read as nothing defined: HDF5 must answer
            return chunked(written)
        name: StorageLayout = "compact" if layout is Layout.COMPACT else "contiguous"
        allocated = empty or not _unallocated_contiguous(info, swmr=False)
        if not allocated and fill is None:
            return None
        return PlaneTiles(rows, cols, 0, 0, None, fill, name, 0, item_bytes, allocated)

    # ------------------------------------------------------------------ pandas tables
    @property
    def plan_nbytes(self) -> int:
        """Bytes the cached table plans hold in the ``decoded_strings`` account. Any thread."""
        return self._plans.nbytes

    def table_plan(self, handle: FileHandle, group: str) -> TablePlan:
        """The plan of the pandas key at ``group`` (``core.tables.inspect_table``), cached per
        (file key, group, generation) in an LRU of :data:`TABLE_PLAN_ENTRIES` within
        ``decoded_strings`` (never forced). Raises :class:`TableRefusedError` when the key is
        shown as raw HDF5 (cached until a refresh or eviction), and other :class:`TinyH5Error`
        (never cached): file problems, :class:`BudgetExceededError` for labels that do not fit
        now, :class:`ObjectNotFoundError` when nothing is at ``group``. Thread: any."""
        return self._planned(handle, group).plan

    def _planned(self, handle: FileHandle, group: str) -> _Planned:
        from tinyh5.core import tables  # noqa: PLC0415 (tables imports this module's records)

        norm = normalize_path(group)
        key: _PlanKey = (handle.key, norm, handle.generation)
        self._watch(handle)
        cached = self._plans.get(key)
        if isinstance(cached, _Planned):
            return cached
        if isinstance(cached, str):
            raise TableRefusedError(cached, path=norm)
        try:
            group_info = self.info(handle, norm)
            if not group_info.is_group:
                raise TableRefusedError(metadata_reason("it is not a group"), path=norm)
            kind = table_kind(group_info.pandas_type)
            if kind is None:
                raise TableRefusedError(metadata_reason("it is not a pandas key"), path=norm)
            plan = tables.inspect_table(handle, self, norm, kind)
        except TableRefusedError as exc:
            self._plans.put(key, exc.reason)
            raise
        paths = [*plan.sources, *([plan.index.source] if plan.index is not None else [])]
        infos = {path: self.info(handle, path) for path in dict.fromkeys(paths)}
        table = tables.table_node_info(plan, "table", infos)
        index = None
        if plan.index is not None and plan.kind in ("pandas_frame_table", "pandas_series_table"):
            index = tables.table_node_info(plan, "index", infos)
        planned = _Planned(plan, table, index)
        self._plans.put(key, planned)
        return planned

    def _part_info(self, planned: _Planned, part: TablePart) -> NodeInfo:
        if part == "table":
            return planned.table
        if planned.index is None:
            raise SelectionError(f"The table '{planned.plan.group}' has no separate index part.")
        return planned.index

    def _table_info(self, handle: FileHandle, group: str, part: TablePart) -> NodeInfo:
        return self._part_info(self._planned(handle, group), part)

    def _peek_table(self, handle: FileHandle, group: str, part: TablePart) -> NodeInfo | None:
        try:
            key: _PlanKey = (handle.key, group, handle.generation)
        except TinyH5Error:
            return None
        cached = self._plans.get(key)
        if not isinstance(cached, _Planned):
            return None
        return cached.table if part == "table" else cached.index

    def _table_vlen_estimate(
        self, handle: FileHandle, group: str, part: TablePart, fields: Iterable[str] | None
    ) -> float | None:
        from tinyh5.core import tables  # noqa: PLC0415 (tables imports this module's records)

        try:
            key: _PlanKey = (handle.key, group, handle.generation)
        except TinyH5Error:
            return None
        cached = self._plans.get(key)
        if not isinstance(cached, _Planned):
            return None
        plan = cached.plan
        if part == "index":
            if plan.index is None:
                return None
            return self.vlen_estimate(handle, plan.index.source, plan.index.member[:1] or None)
        estimate: float | None = tables.table_vlen_estimate(self, handle, plan, fields)
        return estimate

    def _read_table(
        self, handle: FileHandle, request: ReadRequest, group: str, part: TablePart
    ) -> ReadResult:
        from tinyh5.core import tables  # noqa: PLC0415 (tables imports this module's records)

        planned = self._planned(handle, group)
        self._part_info(planned, part)  # an index part the plan has not: SelectionError
        result: ReadResult = tables.read_table(self, handle, planned.plan, part, request)
        return result

    def _table_fill_runs(
        self, handle: FileHandle, group: str, part: TablePart, axis: int
    ) -> FillRuns:
        from tinyh5.core import tables  # noqa: PLC0415 (tables imports this module's records)

        if operator.index(axis) != 0:
            raise SelectionError(f"The table '{group}' has one axis, 0; axis {axis} was asked.")
        planned = self._planned(handle, group)
        info = self._part_info(planned, part)
        runs: FillRuns = tables.table_fill_runs(planned.plan, part)
        return replace(runs, row_bytes=max(1, info.itemsize))

    def _listed_chunks(self, handle: FileHandle, info: NodeInfo, key: _InfoKey) -> _Written:
        """The written chunks of a chunked dataset (:func:`_list_written`), listed once per
        file generation and kept with its snapshot (under ``key``), as :meth:`_written_chunks`
        keeps them for reads: whichever asks first lists them for both. A dataset that cannot
        even be opened is reported as not listed (and not kept): its reads will raise the
        reason."""
        known = self._infos.written(key)
        if known is not _NOT_LISTED:
            return known
        try:
            dsid = handle.dataset_for_read(info.path).id
        except TinyH5Error:
            raise
        except Exception:
            log.debug("opening %s to list its chunks failed", info.path, exc_info=True)
            return None
        written = _list_written(dsid, info)
        self._infos.set_written(key, written)
        return written

    # ------------------------------------------------------------------ preparation
    def _prepare(
        self, handle: FileHandle, request: ReadRequest, *, probe: bool, streaming: bool
    ) -> _Prepared:
        handle.check_alive()
        self._check_unchanged(handle, normalize_path(request.path))
        checked_at = time.monotonic()
        file_key = handle.key
        generation = handle.generation
        recipe = self._recipe(self.info(handle, request.path), request)
        info = recipe.info
        caching = request.use_cache
        if info.shape is None:  # null dataspace: no values at all
            if request.selection not in (None, ()):
                raise SelectionError(
                    f"'{recipe.path}' has an empty (null) dataspace: there are no values to select"
                )
            plan = ReadPlan(
                request, info, None, None, recipe.out_dtype, _zero_cost(), False, recipe.warnings
            )
            return _Prepared(plan, recipe, "plain", caching, file_key, generation, None, checked_at)
        norm = normalize_selection(request.selection, info.shape)
        method: _Method = "plain"
        rdcc: RdccParams | None = None
        estimate_key: _EstimateKey | None = None
        known: float | None = None
        virtual: _VirtualPlan | None = None
        if not norm.is_empty:
            if info.layout is Layout.VIRTUAL:  # never pooled: see _VirtualSession
                virtual, method = self._virtual_plan(
                    handle,
                    recipe,
                    norm,
                    file_key,
                    generation,
                    allow_unavailable_filters=request.allow_unavailable_filters,
                )
            else:
                # Metadata first (above): handle.h5(), which metadata code calls, closes pooled
                # datasets with external raw storage (see the filehandle module docstring). And
                # every pool call may close the datasets the pool handed out before (to apply a
                # budget change, or to make room), so the dataset is fetched right before each
                # use, with no other pool call in between.
                rdcc = handle.rdcc_for(recipe.path)
                type_of = functools.partial(_pooled_type, handle, recipe.path)
                method = self._method(handle, recipe, type_of, file_key, generation)
            if recipe.objects:
                estimate_key = (file_key, recipe.path, recipe.fields)
                with self._lock:
                    known = self._estimates.get(estimate_key)
        direct = (
            not caching
            and not streaming
            and method != "lowlevel"
            and not recipe.swap
            and not recipe.h5_dtype.hasobject
            and recipe.h5_dtype.subdtype is None
            and norm.ndim > 0
        )
        price = functools.partial(
            self._price,
            recipe,
            norm,
            request=request,
            method=method,
            rdcc=rdcc,
            direct=direct,
            streaming=streaming,
            virtual=virtual,
        )
        blocks, cost, cap = price(known=known)
        if probe and estimate_key is not None and known is None:
            # Only now that the read is known to fit (chunk size, decode memory) is it safe to
            # touch values for the estimate; the read is then priced again with it.
            known = self._probe_leased(
                handle,
                recipe,
                method=method,
                virtual=None if virtual is None else replace(virtual, cap=cap),
                norm=norm,
                request=request,
                cost=cost,
            )
            self._remember(estimate_key, known, replace_value=True)
            blocks, cost, cap = price(known=known)
        warnings = recipe.warnings
        if virtual is not None:
            virtual = replace(virtual, cap=cap)
            warnings += virtual.warnings
        plan = ReadPlan(
            request,
            info,
            norm,
            None if norm.is_empty else blocks,
            recipe.out_dtype,
            cost,
            direct,
            warnings,
        )
        return _Prepared(
            plan, recipe, method, caching, file_key, generation, estimate_key, checked_at, virtual
        )

    def _check_unchanged(self, handle: FileHandle, path: str) -> None:
        """Raise :class:`FileChangedError` if another program changed the file since it was
        opened or refreshed (its size, time or identity: :meth:`FileHandle.modified`), and drop
        what was cached for it. HDF5 would go on reading at the addresses it knew, and return
        values of neither version. An SWMR writer changes its file all along: Refresh shows
        what it appended."""
        if handle.is_swmr or not handle.modified():
            return
        handle.check_alive()  # gone or replaced: FileGoneError
        self._forget(handle.key)
        raise FileChangedError(
            handle.path,
            where=path,
            detail=f"{handle.path}: its size or modification time changed after it was opened.",
        )

    def _price(
        self,
        recipe: _Recipe,
        norm: NormSel,
        *,
        request: ReadRequest,
        method: _Method,
        rdcc: RdccParams | None,
        direct: bool,
        streaming: bool,
        known: float | None,
        virtual: _VirtualPlan | None,
    ) -> tuple[BlockPlan, ReadCost, int]:
        """Plan the blocks, estimate the cost, halve the block target while the peak does not
        fit (down to ``MIN_BLOCK_BYTES``), then let a virtual dataset hold fewer sources open
        at once while it still does not, then :func:`check` (which raises). Returns the blocks,
        the cost and how many source files one group of blocks may hold open.

        A filtered chunk larger than the dataset's chunk cache (``rdcc``) is decoded again for
        every block that reads part of it (measured: a 32 MiB gzip chunk read in 16 blocks took
        372 ms, 38 decodes' worth; with a cache that holds it, 27 ms). Such datasets are planned
        with whole chunks along the block axis when that peak fits, so each chunk is decoded
        once; otherwise the smaller blocks stay and the cost counts every decode."""
        info = recipe.info
        if not recipe.objects:
            vlen_bytes = 0
        elif known is None:
            vlen_bytes = DEFAULT_OBJECT_BYTES * recipe.objects
        else:
            vlen_bytes = max(0, math.ceil(known))
        layout: LayoutName = info.layout.value if info.layout is not None else "contiguous"
        chunk_bytes = (info.chunk_bytes or 0) if layout == "chunked" else 0
        rdcc_bytes = rdcc.nbytes if rdcc is not None else 0
        inputs = CostInputs(
            layout=layout,
            file_itemsize=info.itemsize,
            mem_itemsize=recipe.out_dtype.itemsize,
            chunk_bytes=chunk_bytes,
            filtered=bool(info.filters),
            rdcc_bytes=rdcc_bytes,
            vlen_bytes_per_element=vlen_bytes,
            needs_conversion=method != "plain" or recipe.swap or recipe.h5_dtype.hasobject,
            source_chunk_bytes=0 if virtual is None else virtual.chunk_bytes,
            source_filtered=virtual is not None and virtual.filtered,
            source_files=0 if virtual is None else min(virtual.files, virtual.cap),
        )

        def priced(blocks: BlockPlan, inputs: CostInputs) -> ReadCost:
            cost = estimate(blocks, norm.out_shape, inputs, direct=direct)
            return replace(cost, output_bytes=0) if streaming else cost

        bytes_per_element = recipe.out_dtype.itemsize + vlen_bytes
        allowance = request.allow_temporary_budget + self._raised_credit(request, rdcc, chunk_bytes)
        room = headroom(self._budget, allowance)
        target = request.target_block_bytes
        whole = self._whole_chunk_target(info, norm, bytes_per_element, request.block_axis)
        blocks = None
        if inputs.filtered and chunk_bytes > rdcc_bytes and whole > target:
            planned = self._plan_blocks(info, norm, bytes_per_element, request.block_axis, whole)
            cost = priced(planned, inputs)
            if cost.peak <= room:
                blocks = planned
        while blocks is None:
            planned = self._plan_blocks(info, norm, bytes_per_element, request.block_axis, target)
            cost = priced(planned, inputs)
            if cost.peak <= room or target <= MIN_BLOCK_BYTES:
                blocks = planned
            else:
                target = max(MIN_BLOCK_BYTES, target // 2)
        if cost.peak > room and inputs.source_files > 1:
            # Open source files take memory too: hold fewer at once (smaller groups).
            excess = ceil_div(cost.peak - room, SOURCE_FILE_OVERHEAD)
            inputs = replace(inputs, source_files=max(1, inputs.source_files - excess))
            cost = priced(blocks, inputs)
        check(
            cost,
            inputs,
            self._budget,
            allow_temporary_budget=allowance,
            max_total_work=request.max_total_work,
        )
        return blocks, cost, max(1, inputs.source_files)

    def _raised_credit(
        self, request: ReadRequest, rdcc: RdccParams | None, chunk_bytes: int
    ) -> int:
        """Bytes of the dataset's raised one-chunk cache when a read with an approved raise finds
        one held (a cache that holds a chunk larger than the whole ``hdf5_caches`` limit exists
        only by a raise): the cache was reserved beyond the budget for that raise and replaces
        the second chunk of decode memory the raise was sized for, so the read may use it on
        top of its allowance. 0 otherwise."""
        if (
            request.allow_temporary_budget <= 0
            or rdcc is None
            or rdcc.bypass
            or chunk_bytes <= 0
            or rdcc.nbytes < chunk_bytes
            or chunk_bytes <= self._budget.limit(HDF5_CACHES)
        ):
            return 0
        return rdcc_footprint(rdcc, chunk_bytes)

    def _virtual_plan(
        self,
        handle: FileHandle,
        recipe: _Recipe,
        norm: NormSel,
        file_key: FileKey,
        generation: int,
        *,
        allow_unavailable_filters: bool = False,
    ) -> tuple[_VirtualPlan, _Method]:
        """What a read of a virtual dataset touches: its mapping table, the source datasets the
        selection meets (their chunks and filters, read from their creation properties) and
        the read method. Cached per file, path and generation (sources per dataset); the
        dataset is opened, and closed again, only for what is not cached yet. Unless allowed,
        a source dataset whose filters are not available is refused here, before any value is
        read, as the dataset's own filters are (HDF5 itself only says it found no plugin)."""
        info = recipe.info
        key: _InfoKey = (file_key, recipe.path, generation)
        session = _VirtualOpen(
            handle, recipe.path, functools.partial(self._translate, handle=handle, recipe=recipe)
        )
        try:
            with self._lock:
                vmap = self._vmaps.get(key)
                if vmap is not None:
                    self._vmaps.move_to_end(key)
            if vmap is None:
                dsid = session.current().id
                try:
                    vmap = _read_virtual_map(dsid, info.shape or (), _virtual_dir(handle, dsid))
                except TinyH5Error:
                    raise
                except Exception as exc:
                    raise self._translate(exc, handle, recipe) from exc
                with self._lock:
                    self._vmaps[key] = vmap
                    while len(self._vmaps) > _VMAP_ENTRIES:
                        self._vmaps.popitem(last=False)
            method = self._method(handle, recipe, session.hdf5_type, file_key, generation)
            touched = vmap.sources_in(norm.starts, norm.bbox_stop)
            inspected = self._inspect_sources(key, touched, session.file_id, vmap.base_dir)
        finally:
            session.close()
        if not allow_unavailable_filters:
            _refuse_unavailable_filters(recipe.path, inspected)
        decodes = [found for found in inspected.values() if isinstance(found, _SourceInfo)]
        largest = max(decodes, key=lambda found: found.decode_bytes, default=_SourceInfo(0, False))
        files = len({source.key for source in touched if source.key != "."})
        cap = MAX_OPEN_SOURCES
        if files:
            free = _free_descriptors()
            if free is not None:
                if free < 1:
                    raise _too_many_files(f"'{recipe.path}' reads {files} source files")
                cap = min(cap, free)
        unreadable = sum(1 for found in inspected.values() if isinstance(found, str))
        warnings: tuple[str, ...] = ()
        if unreadable:
            warnings = (
                (
                    f"{_plural(unreadable, 'source dataset')} of this virtual dataset could not "
                    f"be opened; {'its' if unreadable == 1 else 'their'} part shows the fill "
                    "value."
                ),
            )
        plan = _VirtualPlan(vmap, files, largest.chunk_bytes, largest.filtered, cap, warnings)
        return plan, method

    def _inspect_sources(
        self,
        key: _InfoKey,
        sources: Iterable[_SourceRef],
        own: Callable[[], Any],
        base_dir: str,
    ) -> dict[_SourceRef, _Inspected]:
        """:func:`_inspect_source` for each source, cached per virtual dataset."""
        file_key, path, generation = key
        found: dict[_SourceRef, _Inspected] = {}
        todo: list[_SourceRef] = []
        with self._lock:
            for source in sources:
                source_key: _SourceKey = (file_key, path, generation, source)
                if source_key in self._sources:
                    found[source] = self._sources[source_key]
                else:
                    todo.append(source)
        if not todo:
            return found
        fid = own()
        for source in todo:
            inspected = _inspect_source(source, fid, base_dir)
            if isinstance(inspected, str):
                log.warning(
                    "%s: source %s:%s unreadable (%s)", path, source.name, source.dataset, inspected
                )
            found[source] = inspected
            with self._lock:
                self._sources[(file_key, path, generation, source)] = inspected
                while len(self._sources) > _SOURCE_ENTRIES:
                    self._sources.popitem(last=False)
        return found

    def _recipe(self, info: NodeInfo, request: ReadRequest) -> _Recipe:
        path = info.path
        if info.kind is NodeKind.BROKEN_LINK:
            target = info.link.text if info.link is not None else "?"
            raise BrokenLinkError(path, target, info.broken_reason or "")
        kind = info.object_kind
        if kind is not NodeKind.DATASET:
            raise NotADatasetError(path, _KIND_WORDS.get(kind, kind.value.replace("_", " ")))
        dti = info.dtype_info
        if dti is None:
            raise UnsupportedDtypeError("unknown type", "the dataset's datatype could not be read")
        read_dtype = dti.read_dtype
        if dti.unsupported_reason is not None or read_dtype is None:
            raise UnsupportedDtypeError(
                dti.short, dti.unsupported_reason or "HDF5 cannot convert it to any NumPy type"
            )
        if dti.numpy is None and read_dtype.hasobject and dti.hdf5_class != "compound":
            raise UnsupportedDtypeError(
                dti.short, "h5py cannot convert variable-length data of this element type"
            )
        missing = info.unavailable_filters
        if missing and not request.allow_unavailable_filters:
            first = missing[0]
            names = ", ".join(f"{f.id} ({f.name})" for f in missing)
            raise FilterUnavailableError(
                first.id,
                first.name,
                hint=first.hint,
                detail=f"'{path}' needs filters that are not available: {names}.",
            )
        base = read_dtype if request.native or dti.numpy is None else dti.numpy
        fields = request.fields
        notes: list[str] = []
        if fields is not None:
            if dti.hdf5_class != "compound" or dti.is_complex or not dti.fields:
                raise FieldNotFoundError(fields[0], ())
            members = {m.name: m for m in dti.fields}
            available = [m.name for m in dti.fields]
            parts: list[tuple[str, np.dtype[Any]]] = []
            for name in fields:
                member = members.get(name)
                if member is None:
                    raise FieldNotFoundError(name, available)
                if base.names is None or base.fields is None or name not in base.names:
                    raise UnsupportedDtypeError(
                        member.type.short,
                        member.type.unsupported_reason or f"field '{name}' cannot be read",
                    )
                parts.append((name, base.fields[name][0]))
                if member.type.conversion_note:
                    notes.append(f"{name}: {member.type.conversion_note}")
            h5_dtype: np.dtype[Any] = np.dtype(parts)
        else:
            h5_dtype = base
            if dti.conversion_note:
                notes.append(dti.conversion_note)
        out_dtype = _native_dtype(h5_dtype) if request.native else h5_dtype
        candidates = tuple(swapped_vlen_paths(dti, h5_dtype))
        vlen_paths = candidates if candidates and _h5py_skips_vlen_byteswap() else ()
        warnings = list(notes)
        if info.is_virtual and info.missing_sources:
            count = info.missing_sources
            warnings.append(
                f"{_plural(count, 'source file')} of this virtual dataset "
                f"{'is' if count == 1 else 'are'} missing or cannot be read; "
                f"{'its' if count == 1 else 'their'} part shows the fill value."
            )
        if info.is_virtual and info.cwd_sources:
            count = info.cwd_sources
            warnings.append(
                f"{_plural(count, 'source file')} of this virtual dataset "
                f"{'is' if count == 1 else 'are'} not next to it; HDF5 reads a file of the same "
                f"name from the working directory instead, so {'its' if count == 1 else 'their'} "
                "part shows values from another file."
            )
        if info.is_virtual and info.unchecked_sources:
            count = info.unchecked_sources
            warnings.append(
                f"{_plural(count, 'mapping')} of this virtual dataset name source files TinyH5 "
                "did not check (%b series, or more files than it checks); a missing one shows "
                "the fill value."
            )
        gone = [f.name for f in info.external_files if not f.exists]
        if gone:
            warnings.append("External raw data file missing: " + ", ".join(gone) + ".")
        return _Recipe(
            path=path,
            info=info,
            fields=fields,
            h5_dtype=h5_dtype,
            out_dtype=out_dtype,
            swap=out_dtype != h5_dtype,
            vlen_paths=vlen_paths,
            sequence_paths=tuple(_sequence_paths(out_dtype)),
            native=request.native,
            objects=_object_count(out_dtype),
            warnings=tuple(warnings),
            dtype_key=_dtype_key(out_dtype),
        )

    def _method(
        self,
        handle: FileHandle,
        recipe: _Recipe,
        type_of: Callable[[], Any],
        file_key: FileKey,
        generation: int,
    ) -> _Method:
        """How blocks are read; ``type_of`` gives the dataset's HDF5 type (checked once)."""
        dti = recipe.info.dtype_info
        if dti is None or dti.numpy is None:
            return "lowlevel"
        key: _InfoKey = (file_key, recipe.path, generation)
        with self._lock:
            raw = self._member_types.get(key)
        if raw is None:
            try:
                raw = _needs_member_types(type_of())
            except TinyH5Error:
                raise
            except Exception as exc:
                raise self._translate(exc, handle, recipe) from exc
            with self._lock:
                self._member_types[key] = raw
                while len(self._member_types) > _INFO_ENTRIES:
                    self._member_types.popitem(last=False)
        if raw:
            return "lowlevel"
        return "plain" if recipe.h5_dtype == dti.numpy else "astype"

    @staticmethod
    def _whole_chunk_target(
        info: NodeInfo, norm: NormSel, bytes_per_element: int, axis: int
    ) -> int:
        """The block target with which a chunked plan reads whole chunks along ``axis`` (one
        block per chunk: the chunk clipped to the selection's bounding box on the other axes);
        0 for other layouts and empty or scalar selections."""
        chunks = info.chunks
        if info.layout is not Layout.CHUNKED or chunks is None or norm.ndim == 0 or norm.is_empty:
            return 0
        ax = axis % norm.ndim
        size = bytes_per_element * chunks[ax]
        for d, (c, start, stop) in enumerate(zip(chunks, norm.starts, norm.bbox_stop, strict=True)):
            if d != ax:
                size *= min(c, stop - start)
        return size

    @staticmethod
    def _plan_blocks(
        info: NodeInfo, norm: NormSel, bytes_per_element: int, axis: int, target: int
    ) -> BlockPlan:
        if info.layout is Layout.CHUNKED and info.chunks is not None:
            return plan_chunk_blocks(
                norm, info.chunks, bytes_per_element, axis=axis, target_bytes=target
            )
        # A virtual dataset reads no row it does not need: each may open another source file.
        clip = info.layout is Layout.VIRTUAL
        span = SLAB_SPAN_MAX_BYTES if info.layout is Layout.CONTIGUOUS and norm.ndim >= 2 else None
        return plan_slab_blocks(
            norm,
            bytes_per_element,
            axis=axis,
            target_bytes=target,
            clip=clip,
            max_span_bytes=span,
        )

    # ------------------------------------------------------------------ vlen estimator
    def _probe_leased(
        self,
        handle: FileHandle,
        recipe: _Recipe,
        *,
        method: _Method,
        virtual: _VirtualPlan | None,
        norm: NormSel,
        request: ReadRequest,
        cost: ReadCost,
    ) -> float:
        """:meth:`_probe` while the read's decode, conversion and source-file memory is
        reserved."""
        transient = cost.decompress_bytes + cost.conversion_bytes + cost.source_bytes
        lease = self._reserve(transient, request, cost)
        session = None if virtual is None else self._session(handle, recipe, virtual)
        try:
            return self._probe(
                handle,
                recipe,
                method=method,
                session=session,
                norm=norm,
                request=request,
            )
        finally:
            if session is not None:
                session.close()
            lease.release()

    def _session(
        self, handle: FileHandle, recipe: _Recipe, virtual: _VirtualPlan
    ) -> _VirtualSession:
        return _VirtualSession(
            handle,
            recipe.path,
            functools.partial(self._translate, handle=handle, recipe=recipe),
            virtual,
        )

    def _probe(
        self,
        handle: FileHandle,
        recipe: _Recipe,
        *,
        method: _Method,
        session: _VirtualSession | None,
        norm: NormSel,
        request: ReadRequest,
    ) -> float:
        """Python-object bytes per element from at most :data:`VLEN_PROBE_ELEMENTS` elements
        at the start of the selection: one first, then up to 63 more along the block axis if an
        eighth of the free budget holds them (in pieces within a virtual dataset's open-source
        cap)."""
        ctx = _Context(
            handle,
            recipe,
            method,
            None,
            file_key=handle.key,
            generation=handle.generation,
            virtual=session,
        )

        allowance = request.allow_temporary_budget

        def read(block: Block) -> np.ndarray[Any, Any]:
            if session is None:
                ctx.dataset = _pooled_dataset(handle, recipe.path, allowance)  # see _prepare
            return self._read_block(ctx, block)

        start = norm.starts
        first = Block(start, tuple(s + 1 for s in start), None)
        sample = read(first)
        payload = _measure(sample) - int(sample.nbytes)
        elements = 1
        if norm.ndim:
            axis = request.block_axis % norm.ndim
            room = headroom(self._budget) // _PROBE_BUDGET_DIVISOR
            per_element = max(1, payload + recipe.out_dtype.itemsize)
            more = min(
                VLEN_PROBE_ELEMENTS - 1,
                norm.shape[axis] - start[axis] - 1,
                room // per_element,
            )
            if more > 0:
                lo = tuple(s + 1 if d == axis else s for d, s in enumerate(start))
                hi = tuple(s + more if d == axis else s + 1 for d, s in enumerate(lo))
                block = Block(lo, hi, None)
                for piece in (block,) if session is None else session.pieces(block):
                    rest = read(piece)
                    payload += _measure(rest) - int(rest.nbytes)
                elements += more
        return payload / elements

    def _remember(self, key: _EstimateKey, sample: float, *, replace_value: bool) -> None:
        with self._lock:
            old = self._estimates.get(key)
            if old is None or replace_value:
                value = sample
            else:
                value = (1.0 - VLEN_EMA_ALPHA) * old + VLEN_EMA_ALPHA * sample
            self._estimates[key] = value
            self._estimates.move_to_end(key)
            while len(self._estimates) > _ESTIMATE_ENTRIES:
                self._estimates.popitem(last=False)

    # ------------------------------------------------------------------ blocks
    def _block_values(self, ctx: _Context, block: Block) -> tuple[np.ndarray[Any, Any], _Source]:
        """The block's values (cached, fill, or read). A fill result is the 0-d fill element,
        to be broadcast by the caller."""
        recipe = ctx.recipe
        key: BlockKey | None = None
        if ctx.caching:
            key = BlockKey(
                ctx.file_key,
                recipe.path,
                block.start,
                block.stop,
                recipe.fields,
                recipe.dtype_key,
                ctx.generation,
            )
            cached = self._cache.get(key)
            if cached is not None:
                return cached, "hit"
        fill = self._fill_for(ctx, block)
        if fill is not None:
            return fill, "fill"
        values = self._read_block(ctx, block)
        nbytes = int(values.nbytes)
        if values.dtype.hasobject:
            nbytes = measure_object_bytes(values)
            if ctx.estimate_key is not None:
                sample = (nbytes - int(values.nbytes)) / iprod(block.shape)
                self._remember(ctx.estimate_key, sample, replace_value=False)
        if key is not None:
            self._cache.put(key, values, nbytes)
        return values, "read"

    def _direct_block(
        self,
        ctx: _Context,
        block: Block,
        dest: tuple[SelItem, ...],
        src: tuple[SelItem, ...],
        out: np.ndarray[Any, Any],
    ) -> _Source:
        """Read the block's selected points straight into ``out`` (no block buffer)."""
        fill = self._fill_for(ctx, block)
        if fill is not None:
            out[_ellipsis(dest)] = fill
            return "fill"
        if ctx.virtual is not None:
            ctx.dataset = ctx.virtual.ready(block)
        elif ctx.allowance > 0:  # see _read_block
            ctx.dataset = _pooled_dataset(ctx.handle, ctx.recipe.path, ctx.allowance)
        source: list[SelItem] = []
        for a, item in zip(block.start, src, strict=True):
            if isinstance(item, slice):
                source.append(slice(a + item.start, a + item.stop, item.step))
            else:
                source.append(a + item)
        try:
            ctx.dataset.read_direct(out, tuple(source), dest if dest else None)
        except Exception as exc:
            vmap = None if ctx.virtual is None else ctx.virtual.vmap
            raise self._translate(exc, ctx.handle, ctx.recipe, block=block, vmap=vmap) from exc
        return "read"

    def _fill_for(self, ctx: _Context, block: Block) -> np.ndarray[Any, Any] | None:
        """The fill element if ``block`` lies in a chunk that was never written, or in a
        contiguous dataset whose storage was never allocated, and the dataset defines what such
        storage reads as; ``None`` otherwise (the block must be read)."""
        if block.chunk is None:
            if ctx.recipe.info.layout is not Layout.CONTIGUOUS:
                return None
            return self._fill_element(ctx)  # None unless the dataset is unallocated
        fill = self._fill_element(ctx)
        if fill is None:
            return None
        written = ctx.written
        if written is _NOT_LISTED:
            written = ctx.written = self._written_chunks(ctx)
        return None if written is None or block.chunk in written else fill

    def _written_chunks(self, ctx: _Context) -> _Written:
        """The chunks that hold data (:func:`_list_written`), listed once per file generation.
        An SWMR writer may write any chunk at any time, so SWMR reads let HDF5 decide."""
        if ctx.handle.is_swmr:
            return None
        key: _InfoKey = (ctx.file_key, ctx.recipe.path, ctx.generation)
        known = self._infos.written(key)
        if known is not _NOT_LISTED:
            return known
        written = _list_written(ctx.dataset.id, ctx.recipe.info)
        self._infos.set_written(key, written)
        return written

    @staticmethod
    def _fill_element(ctx: _Context) -> np.ndarray[Any, Any] | None:
        """What storage that was never written reads as, in the output dtype (read-only, 0-d),
        decided once per read: for chunked datasets (their unwritten chunks) and unallocated
        contiguous ones, when the fill value is defined (by the writer or HDF5's default), is
        written into the output (fill time not "never"), can be read, and the output holds no
        objects or sub-arrays; else ``None``."""
        if ctx.fill_ready:
            return ctx.fill
        ctx.fill_ready = True
        recipe = ctx.recipe
        info = recipe.info
        fill = info.fill
        dti = info.dtype_info
        out_dtype = recipe.out_dtype
        layout_ok = info.layout is Layout.CHUNKED or _unallocated_contiguous(
            info, swmr=ctx.handle.is_swmr
        )
        if (
            not layout_ok
            or fill is None
            or dti is None
            or dti.read_dtype is None
            or fill.status not in ("user", "default")
            or fill.fill_time == "never"
            or fill.value is None
            or out_dtype.hasobject
            or out_dtype.subdtype is not None
        ):
            return None
        try:
            source: np.ndarray[Any, Any] = _new_array((), dti.read_dtype)
            source[()] = fill.value
            if out_dtype.names is not None:
                element: np.ndarray[Any, Any] = np.empty((), dtype=out_dtype)
                for name in out_dtype.names:
                    element[name] = source[name]
            else:
                element = source.astype(out_dtype)
        except Exception:
            log.debug("fill value of %s not usable", recipe.path, exc_info=True)
            return None
        element.setflags(write=False)
        ctx.fill = element
        return element

    def _read_block(self, ctx: _Context, block: Block) -> np.ndarray[Any, Any]:
        """One hyperslab read with the recipe's memory type, repaired and converted."""
        recipe = ctx.recipe
        if ctx.virtual is not None:
            ctx.dataset = ctx.virtual.ready(block)
        elif ctx.allowance > 0:
            # A read with an approved raise fetches the dataset again right before it touches
            # the file, with its allowance: the pool may give it a one-chunk cache, so the
            # chunk decodes once for all its blocks. Blocks served from the block cache or as
            # fill values never raise it.
            ctx.dataset = _pooled_dataset(ctx.handle, recipe.path, ctx.allowance)
        dataset = ctx.dataset
        selection = block.slices()
        try:
            if ctx.method == "plain":
                raw = dataset[selection]
            elif ctx.method == "astype":
                raw = dataset.astype(recipe.h5_dtype)[selection]
            else:
                raw = self._low_level_read(ctx, block)
        except TinyH5Error:
            raise
        except Exception as exc:
            vmap = None if ctx.virtual is None else ctx.virtual.vmap
            raise self._translate(exc, ctx.handle, recipe, block=block, vmap=vmap) from exc
        values = _block_array(raw, recipe.h5_dtype, block.shape)
        if recipe.vlen_paths:
            repair_vlen(values, recipe.vlen_paths, recipe.native)
        if recipe.swap:
            _swap_in_place(values, recipe.h5_dtype)
            values = values.view(_view_dtype(recipe.out_dtype))
        if recipe.sequence_paths:
            _freeze_elements(values, recipe.sequence_paths)
        return values

    @staticmethod
    def _low_level_read(ctx: _Context, block: Block) -> np.ndarray[Any, Any]:
        dsid = ctx.dataset.id
        recipe = ctx.recipe
        if ctx.mtype is None:
            ctx.mtype = _memory_type(dsid.get_type(), recipe.h5_dtype)
        # Zeros: HDF5 writes nothing for storage never written when the fill time is "never".
        buffer: np.ndarray[Any, Any] = np.zeros(block.shape, dtype=recipe.h5_dtype)
        if not block.shape:
            dsid.read(h5s.ALL, h5s.ALL, buffer, mtype=ctx.mtype)
            return buffer
        fspace = dsid.get_space()
        fspace.select_hyperslab(block.start, block.shape)
        mspace = h5s.create_simple(block.shape)
        dsid.read(mspace, fspace, buffer, mtype=ctx.mtype)
        return buffer

    def _walk(
        self, handle: FileHandle, prep: _Prepared
    ) -> Generator[tuple[Block, tuple[SelItem, ...], tuple[SelItem, ...], _Context]]:
        """The plan's blocks that hold selected points, with their ``(dest, src)`` and a
        context whose pooled dataset is fetched again for every block (the pool may have
        evicted or reopened it in between). A virtual dataset is read through its own
        :class:`_VirtualSession` instead, its blocks cut into pieces that each touch at most
        the session's cap of source files; the session is closed when the walk ends. Raises if
        the file was refreshed or closed, or changed on disk (checked every
        :data:`CHANGE_CHECK_SECONDS`)."""
        plan = prep.plan
        if plan.blocks is None or plan.norm is None:
            return
        ctx = _Context.of(handle, prep)
        norm = plan.norm
        path = prep.recipe.path
        checked = prep.checked_at
        session = None if prep.virtual is None else self._session(handle, prep.recipe, prep.virtual)
        ctx.virtual = session
        try:
            for block in plan.blocks:
                for piece in (block,) if session is None else session.pieces(block):
                    pair = intersect(norm, piece)
                    if pair is None:
                        continue
                    if handle.generation != prep.generation:
                        raise TinyH5Error(
                            f"'{handle.display_name}' was refreshed or closed while '{path}' was "
                            "being read.",
                            hint="Start the operation again.",
                        )
                    now = time.monotonic()
                    if now - checked >= CHANGE_CHECK_SECONDS:
                        self._check_unchanged(handle, path)
                        checked = now
                    if session is None:
                        ctx.dataset = handle.dataset_for_read(path)
                    yield piece, pair[0], pair[1], ctx
        finally:
            if session is not None:
                session.close()

    def _stream(
        self, handle: FileHandle, prep: _Prepared
    ) -> Generator[tuple[tuple[SelItem, ...], np.ndarray[Any, Any]]]:
        plan = prep.plan
        if plan.blocks is None or plan.norm is None:
            return
        lease = self._reserve(plan.cost.peak, plan.request, plan.cost)
        try:
            with contextlib.closing(self._walk(handle, prep)) as walk:
                for block, dest, src, ctx in walk:
                    values, source = self._block_values(ctx, block)
                    if source == "fill":
                        view = np.broadcast_to(values, _region_shape(dest) + values.shape)
                    else:
                        view = values[_ellipsis(src)]
                        view.setflags(write=False)
                    del values
                    yield dest, view
                    del view
        finally:
            lease.release()

    # ------------------------------------------------------------------ budget and errors
    def _reserve(self, nbytes: int, request: ReadRequest, cost: ReadCost) -> BudgetLease:
        """Reserve ``nbytes`` in ``read_scratch``, borrowing from the rest of the budget (and
        beyond it when the user approved a temporary raise)."""
        try:
            return self._budget.reserve(
                READ_SCRATCH,
                nbytes,
                borrow=True,
                force=request.allow_temporary_budget > 0,
            )
        except BudgetExceededError as exc:
            exc.detail = cost.describe()
            raise

    def _settle(self, lease: BudgetLease, measured: int) -> BudgetLease:
        """Keep exactly ``measured`` bytes reserved for the output."""
        if measured <= lease.nbytes:
            lease.shrink(measured)
            return lease
        # Variable-length values took more than estimated: they exist already, so account them.
        lease.release()
        return self._budget.reserve(READ_SCRATCH, measured, borrow=True, force=True)

    @staticmethod
    def _translate(
        exc: BaseException,
        handle: FileHandle,
        recipe: _Recipe,
        *,
        block: Block | None = None,
        vmap: _VirtualMap | None = None,
    ) -> TinyH5Error:
        """The :class:`TinyH5Error` for ``exc``, raised while reading ``recipe``'s dataset
        (``block`` of it, if known). A virtual dataset's source that is not HDF5, is damaged
        or holds fewer elements than its mapping selects gives :class:`LinkedFileError`
        naming the source files involved, never an error about the open file."""
        info = recipe.info
        error = translate_hdf5_error(
            exc,
            path=recipe.path,
            file_path=handle.path,
            alive=handle.alive,
            modified=None if handle.is_swmr else handle.modified,
        )
        if info.is_virtual:
            reason: str | None = None
            if isinstance(error, (LinkedFileError, NotHDF5Error)):
                reason = _NOT_HDF5_REASON
            elif isinstance(error, CorruptFileError):
                reason = "could not be read"
            elif type(error) is TinyH5Error and any(
                marker in str(exc).lower() for marker in _SOURCE_SIZE_MARKERS
            ):
                reason = "does not hold the data its mapping expects"
            if reason is not None:
                files = _failing_sources(info, reason, vmap, block)
                if files or not isinstance(error, CorruptFileError):
                    return LinkedFileError(
                        recipe.path, reason, files=files, detail=describe_exception(exc)
                    )
        if info.external_files and "external raw data file" in str(exc).lower():
            return _external_error(exc, handle, recipe)
        missing = info.unavailable_filters
        if isinstance(error, FilterUnavailableError) and error.filter_id < 0 and missing:
            first = missing[0]
            return FilterUnavailableError(
                first.id, first.name, hint=first.hint, detail=error.detail
            )
        return error


def _zero_cost() -> ReadCost:
    return ReadCost(
        output_bytes=0,
        block_bytes=0,
        decompress_bytes=0,
        conversion_bytes=0,
        rdcc_bytes=0,
        chunk_bytes=0,
        n_blocks=0,
        n_chunks=0,
        read_bytes=0,
        approximate=False,
    )

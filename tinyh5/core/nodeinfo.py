"""Cheap metadata of HDF5 objects, for the object tree and the Inspector.

:func:`inspect_node` describes one object as a frozen :class:`NodeInfo` snapshot: what it is
(group, dataset, named datatype, soft/external/broken link), its shape, type, layout, chunks,
filters, logical and storage sizes, fill value, dimension scales, virtual sources and external
raw files. :func:`child_names` / :func:`child_links` page through a group's links,
:func:`child_entries` pages names with each link's kind and address for the object tree,
:func:`locate_child` finds a name's position, :func:`count_children` counts links,
:func:`list_attrs` lists attributes with bounded values, :func:`read_attr` reads one attribute
against the memory budget, :func:`storage_size` sizes a dataset's stored data and
:func:`count_allocated_chunks` walks a chunk index.

Rules this module keeps:

* No dataset values are read (attribute values are metadata and are read, bounded).
* Every HDF5 identifier opened here is closed before the function returns, and a
  :class:`NodeInfo` holds only plain Python values. HDF5 keeps one chunk cache per dataset,
  created by the first open, so a dataset left open here would deny the ``DatasetPool`` its
  tuned cache. Datasets are opened with a 0-byte chunk cache (they share the pool's cache when
  it already has them open), and with the ``${ORIGIN}`` external-file prefix only when HDF5
  refuses the default because the pool holds the dataset with that prefix.
* The last path component is classified through its parent group's link table
  (``H5Lget_info`` / ``H5Lget_val``) before anything is resolved, so a broken soft link, a soft
  link loop or an external link to a missing file becomes a ``BROKEN_LINK`` record instead of
  an error, and ``resolve_links=False`` never touches the target (or its file). The other
  entry points raise :class:`~tinyh5.core.errors.BrokenLinkError` with the same reason for
  such a path; :class:`ObjectNotFoundError` means that no link of that name exists.
* Files named by virtual mappings and external links are looked for where HDF5 looks for
  them (:func:`_locate`). HDF5's last resort, the bare name in the process's working
  directory, finds an unrelated file: an external link resolved only that way is reported as
  broken, and such a virtual source as :attr:`VirtualSource.cwd_path`. Only the last path
  component is checked; a path that crosses such a link earlier is followed as HDF5 does.
* Groups are paged with ``ITER_NATIVE`` on the creation-order index when it is tracked and
  indexed, else on the name index: native order is name order for old-style groups, header
  message order for compact groups (not always creation order, even when it is tracked) and
  index order for dense groups; any other order makes HDF5 build a table of every link first.

Measured on HDF5 2.0.0 / h5py 3.16 (macOS arm64), warm unless noted:

* ``H5Oget_info`` by name: 3-4 µs; through a soft link 0.5 ms cold; through an external link
  0.6 ms (HDF5 opens the external file and closes it again when the object is closed, since
  the external-file cache size defaults to 0). Objects are identified with ``H5Gget_objinfo``
  instead (1.4 µs, 2.5 µs through a soft link, 48 µs through an external link): h5py's
  ``h5o.get_info`` also computes metadata sizes, which walks the whole B-tree of a
  symbol-table group (4.5 s for the 2,000,004 links of the full-profile wide_group.h5).
* :func:`inspect_node` on the ci ``zoo.h5``, warm (in brackets: the first call on a freshly
  opened handle, in a process that has opened the file before; medians of 7 handles): group
  0.02 ms (0.04), contiguous dataset 0.06 (0.08), chunked gzip dataset 0.07 (0.10), dataset
  with three dimension scales 0.15 (0.21), virtual dataset 0.12-0.16 (0.15-0.18), resolved
  external link 0.18 (0.20), broken links 0.03-0.09 (0.04-0.11); a compound of 2,340 members
  56 ms (65), nearly all in ``describe_type``.
* Paging ``wide_group.h5`` (ci: an old-style symbol-table group of 20,004 links), same
  conditions: first 1,000 names 0.31 ms warm (0.52), names 19,004-20,003 3.6 ms warm (3.8);
  ``get_num_objs`` 0.12 ms warm (3.3). HDF5 walks a symbol-table group's B-tree from its
  first link for every page, warm or not, so late pages never get cheap: the last page of the
  full profile's 2,000,004 links costs 346 ms warm (``docs/PERFORMANCE.md``).
* ``H5Dget_storage_size`` and ``H5Dget_num_chunks`` both walk the whole chunk index, holding
  Python's GIL throughout (fresh handle, v1 B-tree of 1-element chunks): 25,000 chunks
  3.8-8.4 ms, 50,000 12.1-13.4 ms, 100,000 20-24 ms, 400,000 32-56 ms, 1.6 million
  95-112 ms; an extensible-array index of 50,000 chunks 14.9-15.4 ms. ``storage_bytes`` pays
  this in :func:`inspect_node` unless ``storage_size_max_chunks`` skips datasets with more
  chunks (the caller then asks :func:`storage_size` where a long GIL hold does not matter);
  the chunk count is only computed by :func:`count_allocated_chunks`.
* The object tree needs every child's kind with its name. Read by name after the page, a kind
  cost about 14 ms per child in the 2,000,004-link group (its local heap reloaded each time at
  the 32 MiB metadata cap); ``H5Gget_objinfo`` inside the iteration callback costs 4 µs per
  child (first 1,000 entries: 26.6 ms cold, 4.3 ms warm), so :func:`child_entries` reads it
  there.
* Opening the attributes of a 300-attribute (dense storage) object by index costs 0.1 ms each
  (HDF5 sorts the whole set per open); iterating the names once and opening by name lists all
  300 with values in 5.4 ms (6.4 ms cold).
* HDF5 cannot size an attribute's variable-length data before reading it, and ``H5Aread``
  holds several times its size while converting it, whatever the memory type (a 24 MiB string
  raised the high-water RSS by 132 MiB, read whole or through a 64-byte fixed-length string),
  holding the GIL throughout: listing a scalar 60 MiB string (16 bytes of storage) took
  44-88 ms on a background thread, stalled a 1 ms ticker 41-77 ms and kept 330 MB of RSS
  after the value was dropped. Values whose size is known are never read past the limits;
  see :func:`list_attrs` (``read_vlen``) and :func:`read_attr` for variable-length ones.
* ``H5Iget_name`` searches the file for a path to the object, holding the GIL: 157.8 ms
  (max 161.7) for one dimension scale in a file where 100,000 links sort before it. Scale paths
  are therefore found from the scale's NAME and address instead (see :func:`_scales_of`):
  0.065 ms when the NAME is the scale's link in the dataset's group or an ancestor, 0.67-3.5 ms
  when the first :data:`SCALE_SCAN_LINKS` links of those groups are scanned (a Python callback
  per link, so other threads run), 1.1 ms to give up after 1,002 links.
* HDF5 2.0's ``H5DSis_scale`` leaves the ``CLASS`` attribute and its datatype open when
  ``CLASS`` is not ``DIMENSION_SCALE`` (one leaked pair per call, the datatype outliving the
  file), so the attribute is checked here instead.
* ``H5Aget_storage_size`` reports 0 as an error (h5py raises), so empty and zero-length
  attributes take their size from the dataspace.
* Reading an attribute of a tagged or untagged OPAQUE type needs the file type as the memory
  type (no conversion path exists to h5py's untagged opaque); HDF5 TIME has no conversion path
  to anything NumPy holds, so its values are reported as unreadable.
"""

from __future__ import annotations

import array
import functools
import logging
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from types import TracebackType
from typing import Any, Final, Literal

import h5py
import numpy as np
from h5py import h5, h5a, h5d, h5ds, h5f, h5g, h5l, h5o, h5p, h5s, h5t

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_type, repair_vlen, swapped_vlen_paths
from tinyh5.core.errors import (
    BrokenLinkError,
    BudgetExceededError,
    FileGoneError,
    NotADatasetError,
    ObjectNotFoundError,
    TinyH5Error,
    UnsupportedDtypeError,
    describe_exception,
    translate_hdf5_error,
)
from tinyh5.core.filehandle import VIRTUAL_RDCC, FileHandle, hdf5_path
from tinyh5.core.filters import FilterInfo, filters_of
from tinyh5.core.sniff import sniff_format
from tinyh5.core.util import (
    KiB,
    MiB,
    ceil_div,
    fmt_count,
    fmt_shape,
    iprod,
    measure_object_bytes,
)

__all__ = [
    "DEFAULT_MAX_ATTRS",
    "DEFAULT_TOTAL_LIMIT",
    "DEFAULT_VALUE_LIMIT",
    "ENTRY_DATASET",
    "ENTRY_DATATYPE",
    "ENTRY_EXTERNAL",
    "ENTRY_GROUP",
    "ENTRY_SOFT",
    "ENTRY_UNKNOWN",
    "ENTRY_USER",
    "MAX_CHECKED_SOURCE_FILES",
    "MAX_VIRTUAL_SOURCES",
    "SCALE_SCAN_LINKS",
    "STORAGE_SIZE_IO_MAX_CHUNKS",
    "AttrInfo",
    "AttrRead",
    "ChildEntries",
    "ChildLink",
    "ExternalFile",
    "FillInfo",
    "Layout",
    "LinkTarget",
    "NodeInfo",
    "NodeKind",
    "ObjectAddress",
    "ScaleRef",
    "SourceRef",
    "VirtualSource",
    "child_entries",
    "child_links",
    "child_names",
    "count_allocated_chunks",
    "count_children",
    "inspect_node",
    "list_attrs",
    "locate_child",
    "normalize_path",
    "read_attr",
    "storage_size",
]

log = logging.getLogger(__name__)

#: Attribute values larger than this (storage or memory bytes, whichever is larger; measured
#: bytes for variable-length data) are not kept by :func:`list_attrs`.
DEFAULT_VALUE_LIMIT: Final = 64 * KiB
#: Value bytes one :func:`list_attrs` listing holds at most, all attributes together: an
#: object with 10,000 attributes of 64 KiB would otherwise hold 625 MiB outside the budget.
DEFAULT_TOTAL_LIMIT: Final = 1 * MiB
#: Attributes listed per object by :func:`list_attrs`.
DEFAULT_MAX_ATTRS: Final = 10_000
#: Mappings of a virtual dataset listed in :attr:`NodeInfo.virtual_sources`, and distinct source
#: files checked for what HDF5 needs (readable, HDF5 signature). Real VDS files map one source
#: per file of a series (hundreds to a few thousand); the cap keeps the snapshot of a
#: pathological mapping list small. The counts (missing sources...) cover all mappings.
#: Measured (APFS SSD, medians of 5 fresh handles): describing 1,024 one-row mappings to as many
#: files takes 33 ms when the files are there and 11 ms when they are missing: walking the
#: creation property list costs 3.6 µs per mapping (``p6_many_maps``), looking for a file one or
#: two ``isfile`` calls (1.7-2.1 µs each), and checking a file found 23-24 µs (opening it and
#: reading its signature). In a folder of 21,105 files, 1,100 mappings to files there take 63 ms
#: (15 ms before files were checked).
MAX_VIRTUAL_SOURCES: Final = 1024
#: Distinct source files of one virtual dataset looked for on disk (across all of its
#: mappings, not only the listed ones); mappings to files beyond the cap count as unchecked.
#: Measured on an APFS SSD: ``isfile`` costs 1.7-6.2 µs (more in large folders), one for a file
#: found next to the VDS and two for a missing one; reading a mapping's file name 0.5 µs. A VDS
#: of 4,096 one-row mappings to as many files is inspected in 55 ms when they are there and
#: 40 ms when they are missing; one of 20,000 mappings in a folder of 21,105 files in 97 ms
#: (files missing) or 154 ms (files there; 104 ms before the first 1,024 were checked), 40 ms of
#: either HDF5 copying the creation property list.
MAX_CHECKED_SOURCE_FILES: Final = 4096
#: Default chunk limit for ``inspect_node(storage_size_max_chunks=...)`` on a thread that must
#: not hold the GIL for long: ``H5Dget_storage_size`` took 3.8-8.4 ms for a v1 B-tree of 25,000
#: chunks and 12.1-13.4 ms for 50,000 (an extensible array of 50,000: 14.9-15.4 ms).
STORAGE_SIZE_IO_MAX_CHUNKS: Final = 25_000
#: Links of each group (the dataset's own, then every ancestor up to the root) scanned for a
#: dimension scale whose NAME is not the name of its link: a netCDF dimension without a variable
#: under a 1,000-link subgroup was found in 3.5 ms (max 4.3), and giving up after 1,002 links
#: took 1.1 ms (max 3.0). A scale beyond them gets no path.
SCALE_SCAN_LINKS: Final = 1_000

#: Entry kinds reported by :func:`child_entries`, one byte per link (plain ints: the services
#: layer maps them onto its own enum, and core cannot import it).
ENTRY_UNKNOWN: Final = 0  #: hard link whose object type could not be read (damaged header)
ENTRY_GROUP: Final = 1
ENTRY_DATASET: Final = 2
ENTRY_DATATYPE: Final = 3
ENTRY_SOFT: Final = 4
ENTRY_EXTERNAL: Final = 5
ENTRY_USER: Final = 7  #: user-defined link type
#: :func:`child_entries` asks its ``cancelled`` callback once per this many links, and
#: :func:`locate_child` once per :data:`_LOCATE_CANCEL_EVERY`.
_ENTRIES_CANCEL_EVERY: Final = 1_000
_LOCATE_CANCEL_EVERY: Final = 10_000
#: Largest address an ``array("q")`` holds; HDF5's undefined address (all ones) is not one.
_MAX_ADDR: Final = (1 << 63) - 1

type FillStatus = Literal["undefined", "default", "user"]
type FillTime = Literal["ifset", "alloc", "never"]
type AllocTime = Literal["default", "early", "late", "incr"]
type LinkType = Literal["hard", "soft", "external", "user"]
type IndexType = Literal["name", "creation_order"]


class NodeKind(Enum):
    GROUP = "group"
    DATASET = "dataset"
    DATATYPE = "datatype"
    SOFT_LINK = "soft_link"
    EXTERNAL_LINK = "external_link"
    BROKEN_LINK = "broken_link"
    UNKNOWN_LINK = "unknown_link"


class Layout(Enum):
    COMPACT = "compact"
    CONTIGUOUS = "contiguous"
    CHUNKED = "chunked"
    VIRTUAL = "virtual"


_LAYOUTS: Final[Mapping[int, Layout]] = {
    int(h5d.COMPACT): Layout.COMPACT,
    int(h5d.CONTIGUOUS): Layout.CONTIGUOUS,
    int(h5d.CHUNKED): Layout.CHUNKED,
    int(h5d.VIRTUAL): Layout.VIRTUAL,
}
_OBJECT_KINDS: Final[Mapping[int, NodeKind]] = {
    int(h5o.TYPE_GROUP): NodeKind.GROUP,
    int(h5o.TYPE_DATASET): NodeKind.DATASET,
    int(h5o.TYPE_NAMED_DATATYPE): NodeKind.DATATYPE,
}
_KIND_WORDS: Final[Mapping[NodeKind, str]] = {
    NodeKind.GROUP: "group",
    NodeKind.DATASET: "dataset",
    NodeKind.DATATYPE: "named datatype",
}
_LINK_TYPES: Final[Mapping[int, LinkType]] = {
    int(h5l.TYPE_HARD): "hard",
    int(h5l.TYPE_SOFT): "soft",
    int(h5l.TYPE_EXTERNAL): "external",
}
_FILL_STATUS: Final[Mapping[int, FillStatus]] = {
    int(h5d.FILL_VALUE_UNDEFINED): "undefined",
    int(h5d.FILL_VALUE_DEFAULT): "default",
    int(h5d.FILL_VALUE_USER_DEFINED): "user",
}
_FILL_TIMES: Final[Mapping[int, FillTime]] = {
    int(h5d.FILL_TIME_ALLOC): "alloc",
    int(h5d.FILL_TIME_NEVER): "never",
    int(h5d.FILL_TIME_IFSET): "ifset",
}
_ALLOC_TIMES: Final[Mapping[int, AllocTime]] = {
    int(h5d.ALLOC_TIME_DEFAULT): "default",
    int(h5d.ALLOC_TIME_EARLY): "early",
    int(h5d.ALLOC_TIME_LATE): "late",
    int(h5d.ALLOC_TIME_INCR): "incr",
}
_UNLIMITED: Final = int(h5s.UNLIMITED)
_HSIZE_MAX: Final = (1 << 64) - 1
_CRT_TRACKED: Final = int(h5p.CRT_ORDER_TRACKED)
_CRT_TRACKED_INDEXED: Final = int(h5p.CRT_ORDER_TRACKED) | int(h5p.CRT_ORDER_INDEXED)
#: ``H5Gget_objinfo`` object types (``H5G_GROUP``, ``H5G_DATASET``, ``H5G_TYPE``) as entry kinds.
_ENTRY_OF_OBJECT: Final[Mapping[int, int]] = {
    int(h5g.GROUP): ENTRY_GROUP,
    int(h5g.DATASET): ENTRY_DATASET,
    int(h5g.TYPE): ENTRY_DATATYPE,
}
_LINK_HARD: Final = int(h5l.TYPE_HARD)
_LINK_SOFT: Final = int(h5l.TYPE_SOFT)
_LINK_EXTERNAL: Final = int(h5l.TYPE_EXTERNAL)
_ORIGIN: Final = b"${ORIGIN}"
_ORIGIN_TEXT: Final = "${ORIGIN}"
#: Folders HDF5 searches first for virtual-dataset sources and external-link files.
_VDS_PREFIX_ENV: Final = "HDF5_VDS_PREFIX"
_EXT_PREFIX_ENV: Final = "HDF5_EXT_PREFIX"
#: HDF5 messages meaning "this path leads nowhere" while resolving a path: a missing
#: component, a link loop, an external file that cannot be opened.
_UNRESOLVED_MARKERS: Final = (
    "not found",
    "doesn't exist",
    "does not exist",
    "too many links",
    "can't open file",
    "unable to open file",
)
#: The attribute and value that mark a dataset as a dimension scale.
_CLASS_ATTR: Final = b"CLASS"
#: pandas HDFStore marks each key's group (and nothing else) with this attribute (5b 3.6.1).
_PANDAS_TYPE_ATTR: Final = b"pandas_type"
_SCALE_CLASS: Final = "DIMENSION_SCALE"
#: Longest ``CLASS`` value read to decide whether a dataset is a scale.
_MAX_CLASS_BYTES: Final = 64
#: How HDF5 2.0 refuses an iteration start past the last link: "index out of bound" for
#: compact and dense groups, "invalid index specified" for old-style symbol-table groups.
_PAST_END_MARKERS: Final = ("out of bound", "invalid index")
#: Smallest Python object a variable-length element is read as (``b""``; ``""`` and empty
#: arrays are larger): the per-element floor of an attribute value's size before reading.
_MIN_OBJECT_BYTES: Final = sys.getsizeof(b"")
#: Classes whose values HDF5 converts to the float64/complex ``read_dtype`` when h5py has no
#: NumPy type for them (x87 and binary128 floats, 128-bit integers).
_CONVERTED_CLASSES: Final = frozenset({"integer", "float", "complex"})


# ---------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True)
class ObjectAddress:
    """Identity of an object: hard links to the same object have equal addresses. ``fileno``
    identifies the open file (it differs for an external file opened separately)."""

    fileno: int
    addr: int


@dataclass(frozen=True, slots=True)
class LinkTarget:
    """Where a soft or external link points (``path`` as stored, possibly relative)."""

    kind: Literal["soft", "external"]
    path: str
    filename: str | None = None  #: external links only, as stored in the link

    @property
    def text(self) -> str:
        """``"/target"`` or ``"file.h5:/target"``."""
        if self.kind == "external":
            return f"{self.filename}:{self.path}"
        return self.path


@dataclass(frozen=True, slots=True)
class FillInfo:
    """A dataset's fill value: what unwritten elements read as."""

    status: FillStatus  #: "user" set by the writer, "default" (zeros), "undefined"
    #: Python scalar, or a NumPy scalar (structured, opaque, datetime) in the read dtype;
    #: ``None`` when it cannot be read. Left out of the hash: NumPy void scalars have none.
    value: Any = field(hash=False)
    fill_time: FillTime
    alloc_time: AllocTime


@dataclass(frozen=True, slots=True)
class ScaleRef:
    """A dimension scale attached to one dimension. ``addr`` takes no part in comparisons."""

    name: str  #: the scale's NAME (its link name when it has none and a path was found)
    #: A path to the scale dataset: a hard link named after its NAME in the dataset's group or
    #: an ancestor, else the first of the first :data:`SCALE_SCAN_LINKS` links of those groups
    #: that leads to it; ``None`` when neither does (see :func:`_scales_of`).
    path: str | None
    addr: int = field(default=-1, compare=False)  #: object address; -1 if unknown


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Where one column of a table view (or its index) is stored (Milestone 5b): a real
    dataset, the compound member holding it, the dataset's row dimension and the position of
    the column in the other dimensions (a block column ``j`` at its column dimension), and the
    element of an array member (table-format ``values_block_K``). Plain values only."""

    path: str  #: a real dataset path
    member: tuple[str, ...] = ()
    axis: int = 0  #: the row dimension of the source
    index: tuple[int, ...] = (0,)  #: one per source dimension
    sub: int | None = None  #: element of an array member (table format blocks)


@dataclass(frozen=True, slots=True)
class VirtualSource:
    """One mapping of a virtual dataset."""

    filename: str  #: as stored; ``"."`` is the virtual dataset's own file
    dataset: str
    #: HDF5 finds the source file where it looks for it on purpose (the name if absolute,
    #: else its last component, in ``HDF5_VDS_PREFIX`` or next to the VDS file; see
    #: :func:`_locate`; a ``%%`` in the name is a single ``%``) and can use it: this process
    #: may read it and it is HDF5 (see :attr:`problem`). ``None`` when the file name is a
    #: ``%b`` pattern (a series of files) or was not looked for.
    exists: bool | None
    is_pattern: bool
    #: Set when the file is not found there but HDF5's last resort finds one of the same
    #: name in the working directory: HDF5 then reads this unrelated file for the mapping.
    cwd_path: str | None = None
    #: Why a source file that is there cannot be used: ``"not readable"`` (HDF5 reads its part
    #: as the fill value) or ``"not an HDF5 file"`` (reading its part fails).
    problem: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalFile:
    """One segment of external raw storage."""

    name: str  #: as stored (relative names resolve next to the HDF5 file)
    offset: int
    size: int  #: bytes; ``2**64 - 1`` (``H5F_UNLIMITED``) for "to the end of the file"
    exists: bool


@dataclass(frozen=True, slots=True, eq=False)
class AttrInfo:
    """One attribute as listed by :func:`list_attrs` (compared by identity: values may be
    arrays)."""

    name: str
    dtype: DtypeInfo | None
    shape: tuple[int, ...] | None  #: ``None`` for an empty (null dataspace) attribute
    storage_bytes: int
    value: Any = None  #: read only when small enough (see :func:`list_attrs`)
    #: The value was not kept by the listing (too large, the listing already holds its total,
    #: or variable-length data listed with ``read_vlen=False``); :func:`read_attr` reads it
    #: ("show more").
    truncated: bool = False
    error: str | None = None  #: why the attribute (or its value) could not be read


@dataclass(frozen=True, slots=True)
class ChildLink:
    """One link of a group, as paged by :func:`child_links`."""

    name: str
    link_type: LinkType
    address: int | None  #: object address for hard links


@dataclass(frozen=True, slots=True, eq=False)
class ChildEntries:
    """One page of a group's links as :func:`child_entries` reads them (compared by identity:
    pages are large). Holds only plain values, so it may cross threads and processes."""

    names: list[str]  #: in native order; undecodable bytes kept as surrogates
    kinds: bytes  #: one ``ENTRY_*`` per name
    addrs: array.array[int]  #: typecode ``"q"``: object address of hard links, else -1
    index_type: IndexType  #: the index iterated: ``"name"`` or ``"creation_order"``
    exhausted: bool  #: fewer than ``count`` links were returned: the group has no more


@dataclass(frozen=True, slots=True, eq=False)
class AttrRead:
    """An attribute value read by :func:`read_attr`. ``lease`` holds ``nbytes`` (measured) in
    the ``decoded_strings`` account until :meth:`release` (or the end of a ``with`` block)."""

    value: Any
    nbytes: int
    lease: BudgetLease

    def release(self) -> None:
        """Return the reserved bytes to the budget. Idempotent."""
        self.lease.release()

    def __enter__(self) -> AttrRead:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


@dataclass(frozen=True, slots=True)
class NodeInfo:
    """Frozen snapshot of an object's cheap metadata. Never holds h5py objects.

    For a resolved soft or external link, ``kind`` is the link kind, ``target_kind`` the kind
    of the object it reaches, and every object field describes that target.
    """

    path: str  #: normalised path (see :func:`normalize_path`)
    name: str  #: last path component; ``"/"`` for the root
    kind: NodeKind
    link: LinkTarget | None = None
    target_kind: NodeKind | None = None
    broken_reason: str | None = None
    address: ObjectAddress | None = None
    num_attrs: int = 0
    shape: tuple[int, ...] | None = None
    maxshape: tuple[int | None, ...] | None = None  #: ``None`` entries are unlimited
    is_empty: bool = False  #: null dataspace (no elements, no shape)
    dtype_info: DtypeInfo | None = None
    layout: Layout | None = None
    chunks: tuple[int, ...] | None = None
    filters: tuple[FilterInfo, ...] = ()
    storage_bytes: int = 0
    fill: FillInfo | None = None
    #: Per dimension, the attached scales; ``()`` when no dimension has one.
    dim_scales: tuple[tuple[ScaleRef, ...], ...] = ()
    #: Per dimension, its label (``""`` if unlabelled); ``()`` when no dimension has one.
    dim_labels: tuple[str, ...] = ()
    is_scale: bool = False
    #: The first :data:`MAX_VIRTUAL_SOURCES` mappings of a virtual dataset.
    virtual_sources: tuple[VirtualSource, ...] = ()
    virtual_sources_truncated: bool = False
    virtual_mappings: int = 0  #: all mappings, listed or not
    #: Mappings (listed or not) whose source file HDF5 cannot find, or finds but this process
    #: may not read: they read as fill values.
    missing_source_count: int = 0
    #: Mappings (listed or not) whose source HDF5 finds only in the working directory (see
    #: :attr:`VirtualSource.cwd_path`): they read values of an unrelated file.
    cwd_source_count: int = 0
    #: Mappings whose source file was not looked for: ``%b`` patterns (a series of files)
    #: and files beyond :data:`MAX_CHECKED_SOURCE_FILES`.
    unchecked_source_count: int = 0
    #: Mappings whose source file is there but is not HDF5: HDF5 fails every read of their
    #: part (measured: "file signature not found"), so they are not counted as missing.
    foreign_source_count: int = 0
    external_files: tuple[ExternalFile, ...] = ()
    child_count: int | None = None  #: only with ``count_children=True``
    index_type: IndexType | None = None  #: groups: the index children are paged by
    #: Chunked datasets: chunks in the chunk grid, ``prod(ceil(shape[i] / chunks[i]))`` (read
    #: from the creation properties, free); an upper bound of the chunks allocated.
    chunk_grid: int | None = None
    #: ``storage_bytes`` was not computed (``storage_size_max_chunks`` of
    #: :func:`inspect_node`) and reads 0; :func:`storage_size` gives it.
    storage_pending: bool = False
    #: The ``CLASS`` attribute (HDF5 Image and Dimension Scale specs; PyTables), decoded as
    #: UTF-8 with ``surrogateescape``, trailing NULs and spaces stripped, when it is a scalar
    #: fixed-length string of at most 64 bytes; ``None`` otherwise (absent, variable-length,
    #: longer, not a string, unreadable). ``"IMAGE"`` marks an image (Milestone 5a).
    class_name: str | None = None
    #: The ``pandas_type`` attribute of a pandas HDFStore key (``"frame"``, ``"series"``,
    #: ``"frame_table"``, ``"series_table"``...), read by the ``CLASS`` rules: a scalar
    #: fixed-length string of at most 64 bytes, else ``None`` (Milestone 5b).
    pandas_type: str | None = None
    #: ``adapters.TableKind`` of a pandas key whose table was planned (the I/O inspect of a
    #: group, and table targets), else ``None``.
    table_kind: str | None = None
    #: The plan's notes (5.4), or ``("Shown as raw HDF5: ...",)`` for a refused key.
    table_notes: tuple[str, ...] = ()
    #: Table targets: where each column is stored, in column order.
    sources: tuple[SourceRef, ...] = ()
    #: Table targets: where the row labels (the frame's index) are stored.
    index_source: SourceRef | None = None

    # ------------------------------------------------------------------ properties
    @property
    def object_kind(self) -> NodeKind:
        """The kind of object reached: ``target_kind`` for a resolved link, else ``kind``."""
        return self.target_kind if self.target_kind is not None else self.kind

    @property
    def is_dataset(self) -> bool:
        return self.object_kind is NodeKind.DATASET

    @property
    def is_group(self) -> bool:
        return self.object_kind is NodeKind.GROUP

    @property
    def is_scalar(self) -> bool:
        return self.shape == ()

    @property
    def ndim(self) -> int:
        return len(self.shape) if self.shape is not None else 0

    @property
    def size(self) -> int:
        """Number of elements (exact Python int); 0 for empty dataspaces and non-datasets."""
        return iprod(self.shape) if self.shape is not None else 0

    @property
    def itemsize(self) -> int:
        """Bytes per element in the file (0 without a datatype)."""
        return self.dtype_info.size if self.dtype_info is not None else 0

    @property
    def dtype(self) -> np.dtype[Any] | None:
        """h5py's NumPy dtype, or ``None`` if there is none (or no datatype)."""
        return self.dtype_info.numpy if self.dtype_info is not None else None

    @property
    def logical_bytes(self) -> int:
        """``size × itemsize``: the bytes the elements occupy uncompressed (exact)."""
        return self.size * self.itemsize

    @property
    def chunk_bytes(self) -> int | None:
        """Bytes of one full chunk, or ``None`` if the dataset is not chunked."""
        if self.chunks is None:
            return None
        return iprod(self.chunks) * self.itemsize

    @property
    def compression_ratio(self) -> float | None:
        """``logical_bytes / storage_bytes`` for filtered datasets with stored data; ``None``
        while :attr:`storage_pending`."""
        if not self.filters or self.storage_pending or self.storage_bytes <= 0:
            return None
        return self.logical_bytes / self.storage_bytes

    @property
    def unavailable_filters(self) -> tuple[FilterInfo, ...]:
        return tuple(f for f in self.filters if not f.available)

    @property
    def missing_sources(self) -> int:
        """Virtual-dataset mappings, listed or not, whose source file HDF5 cannot find or this
        process may not read (their part reads as the fill value)."""
        return self.missing_source_count

    @property
    def foreign_sources(self) -> int:
        """Virtual-dataset mappings, listed or not, whose source file is not HDF5: reading
        their part fails."""
        return self.foreign_source_count

    @property
    def unchecked_sources(self) -> int:
        """Virtual-dataset mappings whose source file was not looked for (``%b`` patterns, and
        files beyond :data:`MAX_CHECKED_SOURCE_FILES`): a missing one reads as fill values."""
        return self.unchecked_source_count

    @property
    def cwd_sources(self) -> int:
        """Virtual-dataset mappings, listed or not, read from a same-named file in the
        working directory because their source is not where HDF5 looks for it on purpose."""
        return self.cwd_source_count

    @property
    def is_virtual(self) -> bool:
        return self.layout is Layout.VIRTUAL

    @property
    def badge(self) -> str:
        """Compact tree-row text: ``"float32 · 4096×4096×300"``, ``"1.2e9 rows · 7 fields"``,
        ``"20 items"``, ``"→ /target"``, ``"broken → /target"``."""
        if self.kind is NodeKind.BROKEN_LINK:
            return f"broken → {self.link.text}" if self.link is not None else "broken link"
        if self.kind is NodeKind.UNKNOWN_LINK:
            return "unknown link"
        if self.link is not None:
            return f"→ {self.link.text}"
        if self.kind is NodeKind.GROUP:
            if self.child_count is None:
                return "group"
            return _plural(self.child_count, "item")
        info = self.dtype_info
        if self.kind is NodeKind.DATATYPE:
            return info.short if info is not None else "datatype"
        if (
            info is not None
            and info.hdf5_class == "compound"
            and info.fields
            and self.shape is not None
            and len(self.shape) == 1
        ):
            return f"{_plural(self.shape[0], 'row')} · {_plural(len(info.fields), 'field')}"
        short = info.short if info is not None else "dataset"
        return f"{short} · {fmt_shape(self.shape)}"


def _plural(n: int, word: str) -> str:
    return f"{fmt_count(n)} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------------------- paths
def normalize_path(path: str) -> str:
    """Absolute HDF5 path with single slashes and no trailing slash: ``"a/b"`` gives
    ``"/a/b"``, ``"//a//b/"`` gives ``"/a/b"`` and ``""`` gives ``"/"``. ``"."`` components are
    dropped (HDF5 skips them while traversing). Backslashes are ordinary name characters."""
    if not isinstance(path, str):
        raise TypeError(f"an HDF5 path must be a str, not {type(path).__name__}")
    return "/" + "/".join(p for p in path.split("/") if p and p != ".")


def _split(norm: str) -> tuple[str, str]:
    parent, _, name = norm.rpartition("/")
    return parent or "/", name


def _encode(name: str, path: str) -> bytes:
    """HDF5 bytes for a name or path; names that HDF5 cannot hold name nothing."""
    if "\x00" in name:
        raise ObjectNotFoundError(path, detail="HDF5 names cannot contain NUL characters.")
    try:
        return name.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError as exc:
        raise ObjectNotFoundError(path, detail=describe_exception(exc)) from exc


def _decode(raw: bytes | str) -> str:
    """Names are UTF-8 (or ASCII); undecodable bytes survive as surrogates (round-trip safe)."""
    if isinstance(raw, str):
        return raw
    return bytes(raw).decode("utf-8", "surrogateescape")


# ---------------------------------------------------------------------------- plumbing
def _message(exc: BaseException) -> str:
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str):
        return exc.args[0]
    return str(exc)


def _close(oid: Any) -> None:
    try:
        if oid is not None and oid.valid:
            oid.close()
    except Exception:
        log.debug("closing HDF5 identifier %r failed", oid, exc_info=True)


def _alive(handle: FileHandle) -> bool:
    try:
        return handle.alive()
    except Exception:  # liveness probing never masks the original problem
        return True


def _fatal(handle: FileHandle, *ids: Any) -> bool:
    """The file (or an identifier in use) is gone or closed: no per-object fallback applies."""
    try:
        if any(not oid.valid for oid in ids):
            return True
    except Exception:
        return True
    return not _alive(handle)


@contextmanager
def _guard(handle: FileHandle, path: str) -> Iterator[None]:
    """Turn anything h5py raises into the most specific :class:`TinyH5Error`."""
    try:
        yield
    except TinyH5Error:
        raise
    except Exception as exc:
        raise translate_hdf5_error(
            exc, path=path, file_path=handle.path, alive=handle.alive, modified=_modified(handle)
        ) from exc


def _resolution_error(handle: FileHandle, exc: BaseException, path: str) -> TinyH5Error:
    """Error for a path HDF5 could not resolve: missing components, link loops and
    unreachable external files mean nothing exists at ``path``."""
    msg = _message(exc).lower()
    if any(marker in msg for marker in _UNRESOLVED_MARKERS) and _alive(handle):
        return ObjectNotFoundError(path, detail=describe_exception(exc))
    return translate_hdf5_error(
        exc, path=path, file_path=handle.path, alive=handle.alive, modified=_modified(handle)
    )


def _modified(handle: FileHandle) -> Callable[[], bool] | None:
    """``handle.modified`` for error translation: HDF5 follows the addresses it read before
    another program changed the file (an object resized since gives "addr overflow ... eoa"),
    which is no damage. An SWMR writer changes its file all along, so not for SWMR files."""
    return None if handle.is_swmr else handle.modified


def _unreachable(handle: FileHandle, fid: Any, exc: BaseException, path: str) -> TinyH5Error:
    """Error for a path whose object HDF5 could not reach. When the last component is a soft
    or external link, that link exists but is broken: :class:`BrokenLinkError` with the reason
    :func:`inspect_node` gives, so every entry point agrees with the tree's "broken" row.
    Otherwise see :func:`_resolution_error`."""
    if path != "/" and not _fatal(handle, fid):
        link = _last_link(fid, path)
        if link is not None:
            return BrokenLinkError(path, link.text, _broken_reason(exc, link))
    return _resolution_error(handle, exc, path)


def _check_external(handle: FileHandle, fid: Any, path: str, fileno: int) -> None:
    """Refuse an object HDF5 reached in another file (``fileno`` differs from the handle's
    own) when ``path`` ends in an external link whose file HDF5 found only in the working
    directory (see :func:`_stray_reason`): :class:`BrokenLinkError`, as in
    :func:`inspect_node`."""
    if fileno == _object_info(fid, b"/")[1]:
        return
    parent_path, name = _split(path)
    parent = h5g.open(fid, _encode(parent_path, path))
    try:
        bname = _encode(name, path)
        if int(parent.links.get_info(bname).type) != h5l.TYPE_EXTERNAL:
            return
        link = _link_target(parent, bname, h5l.TYPE_EXTERNAL)
        holder = _file_path(handle, fid, parent)
    finally:
        _close(parent)
    if link is not None and (reason := _stray_reason(link, holder)) is not None:
        raise BrokenLinkError(path, link.text, reason)


def _stray_reason(link: LinkTarget, holder: str) -> str | None:
    """Why an external link stored in the file ``holder`` is not followed when HDF5 would
    read a same-named file of the working directory in place of its missing target (HDF5's
    last resort, see :func:`_locate`); ``None`` otherwise."""
    found, cwd_path = _locate(link.filename or "", _Holder(holder), _EXT_PREFIX_ENV)
    if found or cwd_path is None:
        return None
    return (
        f"The external file '{link.filename}' does not exist next to this file. HDF5 would "
        f"read '{cwd_path}' from the working directory instead, a file this link does not "
        "name, so TinyH5 does not follow it."
    )


def _last_link(fid: Any, path: str) -> LinkTarget | None:
    """The soft or external link that the last component of ``path`` is in its parent group;
    ``None`` for a hard or user-defined link, a missing name or a parent that cannot be
    opened."""
    parent_path, name = _split(path)
    try:
        parent = h5g.open(fid, _encode(parent_path, path))
    except Exception:
        return None
    try:
        bname = _encode(name, path)
        if not parent.links.exists(bname):
            return None
        return _link_target(parent, bname, int(parent.links.get_info(bname).type))
    except Exception:
        return None
    finally:
        _close(parent)


def _meta_dapl(*, origin_efile: bool = False) -> Any:
    """Access properties for metadata opens: a 0-byte chunk cache (nothing is read, and a
    concurrent pool open then bypasses the cache instead of inheriting an unbudgeted one) and
    the pool's ``${ORIGIN}`` virtual prefix (unlimited VDS mappings size the dataset from the
    sources found)."""
    dapl = h5p.create(h5p.DATASET_ACCESS)
    dapl.set_chunk_cache(VIRTUAL_RDCC.nslots, VIRTUAL_RDCC.nbytes, VIRTUAL_RDCC.w0)
    dapl.set_virtual_prefix(_ORIGIN)
    if origin_efile:
        dapl.set_efile_prefix(_ORIGIN)
    return dapl


def _open_dataset(loc: Any, bname: bytes) -> Any:
    try:
        return h5d.open(loc, bname, _meta_dapl())
    except Exception as exc:
        if "prefix does not match" not in str(exc).lower():
            raise
        # Pooled for reading with the ${ORIGIN} external-file prefix: HDF5 refuses any other.
        return h5d.open(loc, bname, _meta_dapl(origin_efile=True))


def _kind_of(otype: int, path: str) -> NodeKind:
    kind = _OBJECT_KINDS.get(otype)
    if kind is None:
        raise TinyH5Error(
            f"'{path}' is an HDF5 object of a kind TinyH5 does not know (type {otype})."
        )
    return kind


def _open_typed(loc: Any, bname: bytes, kind: NodeKind) -> Any:
    if kind is NodeKind.DATASET:
        return _open_dataset(loc, bname)
    if kind is NodeKind.GROUP:
        return h5g.open(loc, bname)
    return h5t.open(loc, bname)


def _object_info(loc: Any, bname: bytes) -> tuple[int, int, int]:
    """Type (``h5o.TYPE_*`` numbering), file number and address of the object ``loc/bname``
    reaches, links followed. ``H5Gget_objinfo``, not h5py's ``h5o.get_info``: the latter fills
    HDF5's v1 info struct, whose metadata sizes walk the whole B-tree of a symbol-table group
    (measured on the 2,000,004-link old-style group of the full-profile wide_group.h5: 4.5 s
    per call, against 0.5 ms here)."""
    stat = h5g.get_objinfo(loc, bname, follow_link=True)
    # objno holds the address split at the width of a C long (32 bits on Windows).
    address = int(stat.objno[0]) | (int(stat.objno[1]) << 32)
    return int(stat.type), int(stat.fileno[0]), address


def _open_path(handle: FileHandle, fid: Any, path: str) -> tuple[Any, NodeKind]:
    """Open whatever ``path`` reaches (following links)."""
    bpath = _encode(path, path)
    try:
        otype, fileno, _ = _object_info(fid, bpath)
    except Exception as exc:
        raise _unreachable(handle, fid, exc, path) from exc
    _check_external(handle, fid, path, fileno)
    kind = _kind_of(otype, path)
    return _open_typed(fid, bpath, kind), kind


def _open_group(handle: FileHandle, fid: Any, path: str, *, missing: str | None = None) -> Any:
    """Open the group at ``path``. If it is something else: with ``missing`` set (``path`` is
    the parent of ``missing``) nothing exists at ``missing``; otherwise a TinyH5Error."""
    bpath = _encode(path, missing or path)
    try:
        otype, fileno, _ = _object_info(fid, bpath)
    except Exception as exc:
        if missing is not None:
            raise _resolution_error(handle, exc, missing) from exc
        raise _unreachable(handle, fid, exc, path) from exc
    if missing is None:
        _check_external(handle, fid, path, fileno)
    if otype != h5o.TYPE_GROUP:
        word = _KIND_WORDS.get(_OBJECT_KINDS.get(otype, NodeKind.UNKNOWN_LINK), "special object")
        if missing is not None:
            raise ObjectNotFoundError(missing, detail=f"'{path}' is a {word}, not a group.")
        raise TinyH5Error(f"'{path}' is a {word}, not a group.")
    return h5g.open(fid, bpath)


def _file_path(handle: FileHandle, fid: Any, oid: Any) -> str:
    """Path of the file holding ``oid`` (the handle's own file, or an external file), as
    HDF5 opened it."""
    try:
        name = _decode(h5f.get_name(oid))
        if name == _decode(h5f.get_name(fid)):
            return handle.path
    except Exception:
        return handle.path
    return os.path.abspath(name)


def _exists(name: str, base_dir: str) -> bool:
    full = name if os.path.isabs(name) else os.path.join(base_dir, name)
    return os.path.exists(hdf5_path(full))


def _is_file(path: str) -> bool:
    return os.path.isfile(hdf5_path(path))


class _Holder:
    """The file that stores a virtual mapping or an external link, and the folders HDF5
    looks in relative to it (the last two computed once, when first needed)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.folder = os.path.dirname(path)

    @functools.cached_property
    def cwd(self) -> str | None:
        """The working directory; ``None`` when it no longer exists (nothing is found there)."""
        try:
            return os.getcwd()
        except OSError:
            return None

    @functools.cached_property
    def real_folder(self) -> str:
        """Its folder with symbolic links resolved (``realpath`` costs one ``lstat`` per
        path component)."""
        return os.path.dirname(os.path.realpath(self.path))


def _locate(name: str, holder: _Holder, env_var: str) -> tuple[bool, str | None]:
    """Where HDF5 finds the file that a virtual mapping or an external link stored in
    ``holder`` names, in ``H5F_prefix_open_file``'s order (measured on HDF5 2.0): the name
    itself if absolute, else (and then by its last component) each folder of ``env_var``
    (``HDF5_VDS_PREFIX`` also expands ``${ORIGIN}``, ``HDF5_EXT_PREFIX`` does not), the folder
    of ``holder`` (TinyH5's ``${ORIGIN}`` prefix and HDF5's own "extpath"), the WORKING
    DIRECTORY, and the folder of ``holder`` with symbolic links resolved.

    Returns ``(found, cwd_path)``: ``found`` when a deliberate place has the file; otherwise
    ``cwd_path`` names the file of the same name in the working directory that HDF5 falls
    back to (it reads that unrelated file), or is ``None`` when HDF5 finds nothing."""
    found, cwd_path = _find(name, holder, env_var)
    return found is not None, cwd_path


def _find(name: str, holder: _Holder, env_var: str) -> tuple[str | None, str | None]:
    """:func:`_locate`, with the path of the file found in a deliberate place (or ``None``)."""
    if os.path.isabs(name):
        if _is_file(name):
            return name, None
        name = os.path.basename(name)
    for entry in os.environ.get(env_var, "").split(os.pathsep):
        folder = entry
        if env_var == _VDS_PREFIX_ENV and entry.startswith(_ORIGIN_TEXT):
            folder = holder.folder + entry[len(_ORIGIN_TEXT) :]
        if folder and _is_file(candidate := os.path.join(folder, name)):
            return candidate, None
    if _is_file(candidate := os.path.join(holder.folder, name)):
        return candidate, None
    if holder.cwd is not None and _is_file(in_cwd := os.path.join(holder.cwd, name)):
        return None, in_cwd
    real = holder.real_folder
    if real != holder.folder and _is_file(candidate := os.path.join(real, name)):
        return candidate, None
    return None, None


_NOT_HDF5: Final = "not an HDF5 file"


def _source_problem(path: str) -> str | None:
    """Why HDF5 cannot use the file at ``path`` as a virtual source, or ``None`` if it can.
    Measured with HDF5 2.0: a source this process may not read reads as the fill value, one
    that is not HDF5 fails the read ("file signature not found"). Reading the signature opens
    the file, so a file that may not be read fails there (permission bits or ACLs alike): 31 µs
    per file in a small folder, 46 µs in one of 21,105 files (``os.access`` alone cost 29 µs
    there)."""
    try:
        kind = sniff_format(hdf5_path(path)).kind
    except OSError:
        return "not readable"
    return None if kind == "hdf5" else _NOT_HDF5


# ---------------------------------------------------------------------------- inspection
def inspect_node(
    handle: FileHandle,
    path: str,
    *,
    resolve_links: bool = True,
    count_children: bool = False,
    storage_size_max_chunks: int | None = None,
) -> NodeInfo:
    """Describe the object at ``path`` (metadata only; nothing stays open afterwards).

    Soft and external links record their target; with ``resolve_links`` the target is opened
    and described too (``target_kind`` and the object fields). A target that cannot be reached
    (missing object, link loop, missing or unreadable external file) gives a
    ``BROKEN_LINK`` record with ``broken_reason``. ``resolve_links=False`` never opens the
    target. ``count_children`` fills ``child_count`` for groups (slow for huge old-style
    groups: 350 ms for 2 million links). With ``storage_size_max_chunks`` set, a chunked
    dataset whose :attr:`~NodeInfo.chunk_grid` exceeds it is not sized (``H5Dget_storage_size``
    walks its chunk index holding the GIL: 95-112 ms for 1.6 million chunks): ``storage_bytes``
    is 0 and ``storage_pending`` True (:func:`storage_size` computes it); ``None`` always sizes
    it. Raises :class:`ObjectNotFoundError` if nothing exists at ``path``, or another
    :class:`TinyH5Error`.
    """
    if storage_size_max_chunks is not None and storage_size_max_chunks < 0:
        raise ValueError(
            f"storage_size_max_chunks must be None or non-negative, got {storage_size_max_chunks}"
        )
    norm = normalize_path(path)
    fid = handle.h5().id
    opts = _FieldOptions(count_children, storage_size_max_chunks)
    with _guard(handle, norm):
        if norm == "/":
            kind, fields = _object_fields(handle, fid, fid, b"/", path="/", opts=opts, location="/")
            return NodeInfo(norm, "/", kind, **fields)
        parent_path, name = _split(norm)
        bname = _encode(name, norm)
        parent = _open_group(handle, fid, parent_path, missing=norm)
        try:
            return _inspect_child(
                handle,
                fid,
                parent,
                norm,
                name=name,
                bname=bname,
                resolve_links=resolve_links,
                count_children=count_children,
                storage_size_max_chunks=storage_size_max_chunks,
            )
        finally:
            _close(parent)


@dataclass(frozen=True, slots=True)
class _FieldOptions:
    """What :func:`inspect_node` was asked to compute beyond the cheap fields."""

    count_children: bool
    storage_size_max_chunks: int | None


def _inspect_child(
    handle: FileHandle,
    fid: Any,
    parent: Any,
    norm: str,
    *,
    name: str,
    bname: bytes,
    resolve_links: bool,
    count_children: bool,
    storage_size_max_chunks: int | None = None,
) -> NodeInfo:
    opts = _FieldOptions(count_children, storage_size_max_chunks)
    if not parent.links.exists(bname):
        if not _alive(handle):  # deleted or replaced: say so rather than "not found"
            raise FileGoneError(handle.path, detail=f"{handle.path} no longer names the file.")
        raise ObjectNotFoundError(norm)
    ltype = int(parent.links.get_info(bname).type)
    if ltype == h5l.TYPE_HARD:
        kind, fields = _object_fields(
            handle, fid, parent, bname, path=norm, opts=opts, location=norm
        )
        return NodeInfo(norm, name, kind, **fields)
    link = _link_target(parent, bname, ltype)
    if link is None:
        return NodeInfo(
            norm,
            name,
            NodeKind.UNKNOWN_LINK,
            broken_reason=f"User-defined link (type {ltype}); TinyH5 cannot follow it.",
        )
    kind = NodeKind.SOFT_LINK if link.kind == "soft" else NodeKind.EXTERNAL_LINK
    if not resolve_links:
        return NodeInfo(norm, name, kind, link=link)
    if link.kind == "external":
        stray = _stray_reason(link, _file_path(handle, fid, parent))
        if stray is not None:
            return NodeInfo(norm, name, NodeKind.BROKEN_LINK, link=link, broken_reason=stray)
    try:
        target_kind, fields = _object_fields(
            handle, fid, parent, bname, path=norm, opts=opts, location=_link_location(norm, link)
        )
    except Exception as exc:
        if _fatal(handle, fid, parent):
            raise
        return NodeInfo(
            norm, name, NodeKind.BROKEN_LINK, link=link, broken_reason=_broken_reason(exc, link)
        )
    return NodeInfo(norm, name, kind, link=link, target_kind=target_kind, **fields)


def _link_location(norm: str, link: LinkTarget) -> str | None:
    """Where the object a link at ``norm`` reaches lives in this file, for finding its
    dimension scales: a soft link's target (relative ones resolved against the link's group);
    ``None`` for an external link, whose target lives in another file."""
    if link.kind != "soft":
        return None
    if link.path.startswith("/"):
        return normalize_path(link.path)
    return normalize_path(f"{_split(norm)[0]}/{link.path}")


def _link_target(parent: Any, bname: bytes, ltype: int) -> LinkTarget | None:
    if ltype == h5l.TYPE_SOFT:
        return LinkTarget("soft", _decode(parent.links.get_val(bname)))
    if ltype == h5l.TYPE_EXTERNAL:
        filename, obj_path = parent.links.get_val(bname)
        return LinkTarget("external", _decode(obj_path), _decode(filename))
    return None


def _broken_reason(exc: BaseException, link: LinkTarget) -> str:
    """Why a link target cannot be reached, for the Inspector (plain sentence + HDF5 text)."""
    if isinstance(exc, TinyH5Error):
        technical = exc.detail or exc.user_message
        msg = f"{exc.user_message} {exc.detail}".lower()
    else:
        technical = describe_exception(exc)
        msg = _message(exc).lower()
    target = f"'{link.path}'"
    if "too many links" in msg:
        reason = (
            f"The link is part of a loop: following {target} never reaches an object "
            "(HDF5 stops after 16 links)."
        )
    elif link.kind == "external" and "signature not found" in msg:
        reason = f"The external file '{link.filename}' is not an HDF5 file."
    elif link.kind == "external" and ("can't open file" in msg or "unable to open file" in msg):
        reason = f"The external file '{link.filename}' does not exist or cannot be opened."
    elif any(marker in msg for marker in ("not found", "doesn't exist", "does not exist")):
        where = f" in '{link.filename}'" if link.kind == "external" else ""
        reason = f"The target {target} does not exist{where}."
    else:
        reason = f"The target {link.text} cannot be opened."
    return f"{reason} ({technical})"


def _object_fields(
    handle: FileHandle,
    fid: Any,
    loc: Any,
    bname: bytes,
    *,
    path: str,
    opts: _FieldOptions,
    location: str | None,
) -> tuple[NodeKind, dict[str, Any]]:
    """Kind and NodeInfo fields of the object ``loc/bname`` reaches (links followed).
    ``location`` is the object's path in this file, where its dimension scales are looked for
    (``None``: in another file, so they get no path)."""
    otype, fileno, address = _object_info(loc, bname)
    kind = _kind_of(otype, path)
    obj = _open_typed(loc, bname, kind)
    try:
        num_attrs = int(h5a.get_num_attrs(obj))
        fields: dict[str, Any] = {
            "address": ObjectAddress(fileno, address),
            "num_attrs": num_attrs,
        }
        if kind is NodeKind.DATASET:
            fields.update(
                _dataset_fields(
                    handle, fid, obj, num_attrs, opts.storage_size_max_chunks, location=location
                )
            )
        elif kind is NodeKind.GROUP:
            fields["index_type"] = _index_type(_link_index(obj))
            if num_attrs:
                fields["pandas_type"] = _optional(
                    handle, fid, lambda: _fixed_text(obj, _PANDAS_TYPE_ATTR), None
                )
            if opts.count_children:
                fields["child_count"] = int(obj.get_num_objs())
        else:
            fields["dtype_info"] = describe_type(obj)
    finally:
        _close(obj)
    return kind, fields


def _index_type(index: int) -> IndexType:
    return "creation_order" if index == h5.INDEX_CRT_ORDER else "name"


def _link_index(gid: Any) -> int:
    gcpl = gid.get_create_plist()
    try:
        crt = int(gcpl.get_link_creation_order())
    finally:
        _close(gcpl)
    tracked_and_indexed = crt & _CRT_TRACKED_INDEXED == _CRT_TRACKED_INDEXED
    return int(h5.INDEX_CRT_ORDER) if tracked_and_indexed else int(h5.INDEX_NAME)


def _chunk_grid(shape: tuple[int, ...] | None, chunks: tuple[int, ...] | None) -> int | None:
    """Chunks in the grid of a chunked dataset (``None`` if it is not chunked)."""
    if chunks is None or shape is None or len(chunks) != len(shape):
        return None
    return iprod(ceil_div(s, c) for s, c in zip(shape, chunks, strict=True) if c > 0)


def _dataset_fields(
    handle: FileHandle,
    fid: Any,
    dsid: Any,
    num_attrs: int,
    max_chunks: int | None,
    *,
    location: str | None,
) -> dict[str, Any]:
    tid = dsid.get_type()
    try:
        dtype_info = describe_type(tid)
    finally:
        _close(tid)
    shape, maxshape = _extent(dsid)
    dcpl = dsid.get_create_plist()
    try:
        code = int(dcpl.get_layout())
        layout = _LAYOUTS.get(code)
        if layout is None:
            raise TinyH5Error(f"This dataset uses a storage layout TinyH5 does not know ({code}).")
        chunks = tuple(int(c) for c in dcpl.get_chunk()) if layout is Layout.CHUNKED else None
        grid = _chunk_grid(shape, chunks)
        pending = grid is not None and max_chunks is not None and grid > max_chunks
        fields: dict[str, Any] = {
            "shape": shape,
            "maxshape": maxshape,
            "is_empty": shape is None,
            "dtype_info": dtype_info,
            "layout": layout,
            "chunks": chunks,
            "filters": filters_of(dcpl),
            "storage_bytes": 0 if pending else int(dsid.get_storage_size()),
            "chunk_grid": grid,
            "storage_pending": pending,
            "fill": _optional(handle, fid, lambda: _fill_info(dcpl, dtype_info), None),
        }
        if num_attrs:
            ndim = len(shape) if shape is not None else 0
            class_name = _optional(handle, fid, lambda: _class_name(dsid), None)
            no_dims: _DimInfo = ((), ())
            scales, labels = _optional(
                handle, fid, lambda: _dimension_info(handle, fid, dsid, ndim, location), no_dims
            )
            pandas_type = _optional(handle, fid, lambda: _fixed_text(dsid, _PANDAS_TYPE_ATTR), None)
            fields.update(
                dim_scales=scales,
                dim_labels=labels,
                is_scale=class_name == _SCALE_CLASS,
                class_name=class_name,
                pandas_type=pandas_type,
            )
        if layout is Layout.VIRTUAL:
            fields.update(_virtual_sources(dcpl, _Holder(_file_path(handle, fid, dsid))))
        elif layout is Layout.CONTIGUOUS and int(dcpl.get_external_count()):
            base_dir = os.path.dirname(_file_path(handle, fid, dsid))
            fields["external_files"] = _external_files(dcpl, base_dir)
    finally:
        _close(dcpl)
    return fields


def _optional[T](handle: FileHandle, fid: Any, compute: Callable[[], T], default: T) -> T:
    """Secondary metadata (fill value, dimension scales): a failure leaves the default rather
    than hiding the whole dataset, unless the file itself is gone or closed."""
    try:
        return compute()
    except Exception:
        if _fatal(handle, fid):
            raise
        log.debug("optional metadata failed", exc_info=True)
        return default


def _extent(dsid: Any) -> tuple[tuple[int, ...] | None, tuple[int | None, ...] | None]:
    space = dsid.get_space()
    try:
        etype = int(space.get_simple_extent_type())
        if etype == h5s.NULL:
            return None, None
        if etype == h5s.SCALAR:
            return (), ()
        dims = tuple(int(d) for d in space.get_simple_extent_dims())
        maxdims = tuple(
            None if int(m) == _UNLIMITED else int(m) for m in space.get_simple_extent_dims(True)
        )
        return dims, maxdims
    finally:
        _close(space)


def _fill_info(dcpl: Any, dtype_info: DtypeInfo) -> FillInfo:
    status = _FILL_STATUS.get(int(dcpl.fill_value_defined()), "undefined")
    return FillInfo(
        status=status,
        value=None if status == "undefined" else _fill_value(dcpl, dtype_info),
        fill_time=_FILL_TIMES.get(int(dcpl.get_fill_time()), "ifset"),
        alloc_time=_ALLOC_TIMES.get(int(dcpl.get_alloc_time()), "default"),
    )


def _fill_value(dcpl: Any, dtype_info: DtypeInfo) -> Any:
    """The fill value converted to ``read_dtype`` (as h5py's ``Dataset.fillvalue`` does with
    its own dtype); ``None`` if HDF5 cannot convert it (TIME, references, subarrays)."""
    dtype = dtype_info.read_dtype
    if dtype is None or dtype.subdtype is not None:
        return None
    buf = np.zeros((1,), dtype=dtype)
    try:
        dcpl.get_fill_value(buf)
    except Exception:
        return None
    return _plain(buf[0])


def _plain(value: Any) -> Any:
    """Python scalars for numbers, bytes and strings; NumPy scalars for the rest
    (datetimes, structured and opaque values); tuples for sequences."""
    if isinstance(value, np.ndarray):
        return tuple(value.tolist())
    if isinstance(value, np.generic) and value.dtype.kind in "biufcSU":
        return value.item()
    return value


type _DimInfo = tuple[tuple[tuple[ScaleRef, ...], ...], tuple[str, ...]]


def _dimension_info(
    handle: FileHandle, fid: Any, dsid: Any, ndim: int, location: str | None
) -> _DimInfo:
    scales: tuple[tuple[ScaleRef, ...], ...] = ()
    labels: tuple[str, ...] = ()
    if ndim and h5a.exists(dsid, b"DIMENSION_LIST"):
        finder = _ScaleFinder(handle, fid, location)
        try:
            per_dim = tuple(_scales_of(dsid, dim, finder) for dim in range(ndim))
        finally:
            finder.close()
        if any(per_dim):
            scales = per_dim
    if ndim and h5a.exists(dsid, b"DIMENSION_LABELS"):
        raw = tuple(_decode(h5ds.get_label(dsid, dim) or b"") for dim in range(ndim))
        if any(raw):
            labels = raw
    return scales, labels


def _class_name(dsid: Any) -> str | None:
    """The dataset's ``CLASS`` attribute as text (``"DIMENSION_SCALE"``, ``"IMAGE"``,
    PyTables' ``"TABLE"``...) when it is a fixed-length string of one element and at most
    :data:`_MAX_CLASS_BYTES` bytes (the specs write a scalar, null-terminated string; space- and
    null-padded values are accepted too: trailing NULs and spaces are stripped); ``None``
    otherwise. Decoded as UTF-8 with ``surrogateescape``. Replaces ``H5DSis_scale``, which in
    HDF5 2.0 leaves the attribute and its datatype open whenever ``CLASS`` holds something other
    than ``DIMENSION_SCALE``: measured, every inspection of such a dataset leaked one attribute
    and one datatype identifier, the datatype outliving the file. Every identifier opened here
    is closed. A variable-length ``CLASS`` is not read (unbounded on the I/O thread)."""
    return _fixed_text(dsid, _CLASS_ATTR)


def _fixed_text(oid: Any, attr: bytes) -> str | None:
    """The attribute ``attr`` of ``oid`` as text by :func:`_class_name`'s rules (``CLASS``,
    pandas' ``pandas_type``): a fixed-length string of one element and at most
    :data:`_MAX_CLASS_BYTES` bytes, trailing NULs and spaces stripped; ``None`` otherwise."""
    if not h5a.exists(oid, attr):
        return None
    aid = h5a.open(oid, attr)
    try:
        tid = aid.get_type()
        try:
            size = int(tid.get_size())
            shape = aid.shape  # None for a null dataspace
            if (
                int(tid.get_class()) != h5t.STRING
                or tid.is_variable_str()
                or size > _MAX_CLASS_BYTES
                or shape is None
                or iprod(shape) != 1
            ):
                return None
            value: np.ndarray[Any, Any] = np.zeros(shape, dtype=f"S{size}")
            aid.read(value, mtype=tid)
        finally:
            _close(tid)
    finally:
        _close(aid)
    raw = bytes(value.reshape(-1)[0]).rstrip(b"\x00 ")
    return raw.decode("utf-8", errors="surrogateescape")


def _scales_of(dsid: Any, dim: int, finder: _ScaleFinder) -> tuple[ScaleRef, ...]:
    """The scales attached to dimension ``dim``: each one's NAME, object address and a path
    found by ``finder`` (never ``H5Iget_name``: see the module docstring). A scale without a
    NAME is named after the link found, as before; with no NAME and no path its name is
    empty."""
    if not int(h5ds.get_num_scales(dsid, dim)):
        return ()
    seen: list[tuple[bytes, int]] = []

    def visit(sid: Any) -> None:
        try:
            raw_name = h5ds.get_scale_name(sid)
            addr = _object_info(sid, b".")[2]
        finally:
            _close(sid)  # h5py incremented its reference; HDF5 closes its own after the visit
        seen.append((bytes(raw_name) if raw_name else b"", addr))

    h5ds.iterate(dsid, dim, visit, 0)
    refs: list[ScaleRef] = []
    for raw_name, addr in seen:
        path = finder.path(raw_name, addr)
        name = _decode(raw_name) if raw_name else ""
        if not name and path is not None:
            name = path.rsplit("/", 1)[-1]
        refs.append(ScaleRef(name, path, addr))
    return tuple(refs)


class _ScaleFinder:
    """Finds a path to a dimension scale of one dataset from the scale's NAME and address:

    1. the hard link named after the NAME (no ``/``, not ``.``) in the dataset's group, then
       in each ancestor up to ``/``, if its address is the scale's;
    2. else the first hard link with the scale's address among the first
       :data:`SCALE_SCAN_LINKS` links (native order) of each of those groups;
    3. else ``None``.

    ``location`` is the dataset's path in this file (``None``: no path is looked for). Groups
    are opened once per dataset and closed by :meth:`close`; a group's scan resumes where the
    previous scale's stopped, so the scales of one dataset never walk a link twice. A group
    that cannot be opened or walked is skipped, unless the file itself is gone or closed.
    """

    __slots__ = ("_fid", "_groups", "_handle", "_opened", "_scans")

    def __init__(self, handle: FileHandle, fid: Any, location: str | None) -> None:
        self._handle = handle
        self._fid = fid
        self._groups: tuple[str, ...] = () if location is None else _ancestors(location)
        self._opened: dict[str, Any] = {}  # group path -> GroupID, or None if not openable
        self._scans: dict[str, _GroupScan] = {}

    def path(self, raw_name: bytes, addr: int) -> str | None:
        if addr < 0:
            return None
        if raw_name and b"/" not in raw_name and raw_name != b".":
            for group in self._groups:
                gid = self._group(group)
                if gid is not None and self._linked(gid, raw_name) == addr:
                    return _child_path(group, raw_name)
        for group in self._groups:
            gid = self._group(group)
            hit = None if gid is None else self._scan(group, gid, addr)
            if hit is not None:
                return _child_path(group, hit)
        return None

    def close(self) -> None:
        opened, self._opened = self._opened, {}
        for gid in opened.values():
            _close(gid)

    def _group(self, group: str) -> Any:
        if group in self._opened:
            return self._opened[group]
        gid: Any = None
        try:
            gid = h5g.open(self._fid, _encode(group, group))
        except Exception:
            if _fatal(self._handle, self._fid):
                raise
            log.debug("scale lookup: cannot open %s", group, exc_info=True)
        self._opened[group] = gid
        return gid

    def _linked(self, gid: Any, raw_name: bytes) -> int:
        """Address of the object the hard link ``raw_name`` of ``gid`` leads to; -1 if there
        is no such hard link."""
        try:
            if not gid.links.exists(raw_name):
                return -1
            linfo = gid.links.get_info(raw_name)
        except Exception:
            if _fatal(self._handle, self._fid, gid):
                raise
            return -1
        return int(linfo.u) if int(linfo.type) == _LINK_HARD else -1

    def _scan(self, group: str, gid: Any, addr: int) -> bytes | None:
        """The first of the first :data:`SCALE_SCAN_LINKS` links of ``gid`` (native order)
        that is a hard link to ``addr``."""
        scan = self._scans.get(group)
        if scan is None:
            scan = self._scans[group] = _GroupScan()
        if addr in scan.first:
            return scan.first[addr]
        if scan.done:
            return None
        failure: list[BaseException] = []

        def visit(raw: bytes, linfo: Any) -> bool | None:
            # Nothing may escape into h5py (it would come back as a SystemError).
            try:
                scan.visited += 1
                if int(linfo.type) == _LINK_HARD:
                    found = int(linfo.u)
                    scan.first.setdefault(found, bytes(raw))
                    if found == addr:
                        return True
            except BaseException as exc:
                failure.append(exc)
                return True
            return True if scan.visited >= SCALE_SCAN_LINKS else None

        start = scan.visited
        try:
            _iterate_links(gid, visit, _link_index(gid), start, info=True)
            if failure:
                raise failure[0]
        except Exception:
            if _fatal(self._handle, self._fid, gid):
                raise
            log.debug("scale lookup: walking a group failed", exc_info=True)
            scan.done = True
            return None
        if addr not in scan.first:
            scan.done = True  # the end of the group, or SCALE_SCAN_LINKS links walked
        return scan.first.get(addr)


class _GroupScan:
    """How far :meth:`_ScaleFinder._scan` walked one group: links visited, and the first
    link name met for each hard-link address."""

    __slots__ = ("done", "first", "visited")

    def __init__(self) -> None:
        self.visited = 0
        self.first: dict[int, bytes] = {}
        self.done = False


def _ancestors(location: str) -> tuple[str, ...]:
    """The group holding ``location``, then each ancestor up to ``/`` (none for ``/``)."""
    groups: list[str] = []
    current = normalize_path(location)
    while current != "/":
        current = _split(current)[0]
        groups.append(current)
    return tuple(groups)


def _child_path(group: str, raw: bytes) -> str:
    name = _decode(raw)
    return f"/{name}" if group == "/" else f"{group}/{name}"


def _is_printf_pattern(name: str) -> bool:
    """True if ``name`` holds HDF5's ``%b`` block-number pattern (``%%`` is a literal ``%``)."""
    i = 0
    while i < len(name) - 1:
        if name[i] == "%":
            if name[i + 1] == "b":
                return True
            i += 2
        else:
            i += 1
    return False


def _virtual_sources(dcpl: Any, holder: _Holder) -> dict[str, Any]:
    """NodeInfo fields of a virtual dataset stored in ``holder``: the first
    :data:`MAX_VIRTUAL_SOURCES` mappings, and counts over ALL of them. Every distinct source
    file is looked for once, listed or not (a missing file must warn even when its mapping is
    not listed), up to :data:`MAX_CHECKED_SOURCE_FILES` files; mappings to files beyond that,
    and ``%b`` patterns, count as unchecked. A file found is also checked for what HDF5 needs
    to use it (:func:`_source_problem`: readable, with the HDF5 signature), for the first
    :data:`MAX_VIRTUAL_SOURCES` distinct files: the check opens each file, which costs 31-46 µs
    (a source that is not HDF5 fails the read with an error naming it anyway, while one that may
    not be read silently shows the fill value). HDF5 reads ``%%`` in a source file name as
    ``%``
    (measured: a source stored as ``a%%b.h5`` reads the file ``a%b.h5``)."""
    count = int(dcpl.get_virtual_count())
    located: dict[str, tuple[bool, str | None, str | None]] = {}
    sources: list[VirtualSource] = []
    missing = cwd = unchecked = foreign = 0
    for j in range(count):
        filename = _decode(dcpl.get_virtual_filename(j))
        listed = j < MAX_VIRTUAL_SOURCES
        dataset = _decode(dcpl.get_virtual_dsetname(j)) if listed else ""
        exists: bool | None = None
        cwd_path: str | None = None
        problem: str | None = None
        if filename == ".":
            exists = True  # the virtual dataset's own file
        elif filename in located:
            exists, cwd_path, problem = located[filename]
        elif not _is_printf_pattern(filename) and len(located) < MAX_CHECKED_SOURCE_FILES:
            found, cwd_path = _find(filename.replace("%%", "%"), holder, _VDS_PREFIX_ENV)
            checked = found is not None and len(located) < MAX_VIRTUAL_SOURCES
            problem = _source_problem(found) if checked and found is not None else None
            exists = found is not None and problem is None
            located[filename] = (exists, cwd_path, problem)
        if exists is None:  # a %b pattern (a series of files), or past the checking cap
            unchecked += 1
        elif cwd_path is not None:
            cwd += 1
        elif problem == _NOT_HDF5:
            foreign += 1
        elif not exists:
            missing += 1
        if listed:
            pattern = _is_printf_pattern(filename) or _is_printf_pattern(dataset)
            sources.append(VirtualSource(filename, dataset, exists, pattern, cwd_path, problem))
    return {
        "virtual_sources": tuple(sources),
        "virtual_sources_truncated": count > MAX_VIRTUAL_SOURCES,
        "virtual_mappings": count,
        "missing_source_count": missing,
        "cwd_source_count": cwd,
        "unchecked_source_count": unchecked,
        "foreign_source_count": foreign,
    }


def _external_files(dcpl: Any, base_dir: str) -> tuple[ExternalFile, ...]:
    files: list[ExternalFile] = []
    for j in range(int(dcpl.get_external_count())):
        raw_name, offset, size = dcpl.get_external(j)
        name = _decode(raw_name)
        files.append(ExternalFile(name, int(offset), int(size), _exists(name, base_dir)))
    return tuple(files)


# ---------------------------------------------------------------------------- children
def count_children(handle: FileHandle, path: str) -> int:
    """Number of links in the group at ``path`` (3 ms for 20,000 old-style links, 350 ms for
    2 million: run it apart from fetching the first page)."""
    norm = normalize_path(path)
    fid = handle.h5().id
    with _guard(handle, norm):
        gid = _open_group(handle, fid, norm)
        try:
            return int(gid.get_num_objs())
        finally:
            _close(gid)


def child_names(handle: FileHandle, path: str, start: int, count: int) -> list[str]:
    """Up to ``count`` link names of the group at ``path`` from position ``start`` in the
    group's native order (name order for old-style groups; for new-style groups the order of
    the storage HDF5 iterates: header message order for a compact group, which is not always
    creation order, and index order for a dense one). ``[]`` past the end or for
    ``count == 0``. Names that are not valid UTF-8 keep their bytes as surrogates
    (``surrogateescape``)."""
    names: list[str] = []

    def visit(raw: bytes) -> bool | None:
        names.append(_decode(raw))
        return True if len(names) >= count else None

    _page(handle, path, start, count, visit, info=False)
    return names


def child_links(handle: FileHandle, path: str, start: int, count: int) -> list[ChildLink]:
    """Like :func:`child_names`, with each link's type and, for hard links, the address of
    the object (equal for hard links to the same object: cycle detection)."""
    links: list[ChildLink] = []

    def visit(raw: bytes, linfo: Any) -> bool | None:
        ltype = _LINK_TYPES.get(int(linfo.type), "user")
        address = int(linfo.u) if ltype == "hard" else None
        links.append(ChildLink(_decode(raw), ltype, address))
        return True if len(links) >= count else None

    _page(handle, path, start, count, visit, info=True)
    return links


def child_entries(
    handle: FileHandle,
    path: str,
    start: int,
    count: int,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> ChildEntries:
    """Up to ``count`` links of the group at ``path`` from position ``start`` in native order
    (as :func:`child_names`), each with its kind (``ENTRY_*``) and, for hard links, the object
    address (equal addresses: the same object, e.g. a hard-link cycle back to an ancestor).

    One ``H5Literate`` call: a hard link's object type is read inside the iteration callback
    (``H5Gget_objinfo`` without following links, 4 µs per child), so the group's local heap is
    loaded once per page. Soft and external links are never resolved. A child whose object
    header cannot be read gets :data:`ENTRY_UNKNOWN` instead of failing the page. Past the end
    the result is empty and ``exhausted``. ``cancelled`` is called before iterating and once per
    1,000 links; when it returns True the iteration stops and :class:`InterruptedError` is
    raised (an exception ``cancelled`` raises is raised as it is). Other failures raise
    :class:`TinyH5Error` (:class:`ObjectNotFoundError` when ``path`` is not a group).
    """
    if start < 0 or count < 0:
        raise ValueError(f"start and count must be non-negative, got {start} and {count}")
    norm = normalize_path(path)
    names: list[str] = []
    kinds = bytearray()
    addrs: array.array[int] = array.array("q")
    failure: list[BaseException] = []
    stop = _CancelCheck(cancelled, _ENTRIES_CANCEL_EVERY)
    fid = handle.h5().id
    with _guard(handle, norm):
        gid = _open_group(handle, fid, norm)
        try:
            index = _link_index(gid)

            def visit(raw: bytes, linfo: Any) -> bool | None:
                # Nothing may escape into h5py: an exception raised in an iteration callback
                # comes back as a SystemError. Failures stop the walk and are raised after it.
                try:
                    n = len(names)
                    if n and stop.due(n):
                        return True
                    ltype = int(linfo.type)
                    addr = -1
                    if ltype == _LINK_HARD:
                        kind = _hard_entry_kind(handle, fid, gid, raw)
                        addr = int(linfo.u)
                        if not 0 <= addr <= _MAX_ADDR:
                            addr = -1
                    elif ltype == _LINK_SOFT:
                        kind = ENTRY_SOFT
                    elif ltype == _LINK_EXTERNAL:
                        kind = ENTRY_EXTERNAL
                    else:
                        kind = ENTRY_USER
                    names.append(_decode(raw))
                    kinds.append(kind)
                    addrs.append(addr)
                except BaseException as exc:
                    failure.append(exc)
                    return True
                return True if n + 1 >= count else None

            if count and start < _HSIZE_MAX and not stop.due(0):
                _iterate_links(gid, visit, index, start, info=True)
            if failure:
                raise failure[0]
        finally:
            _close(gid)
    stop.raise_if_stopped(f"listing the links of '{norm}' was cancelled")
    return ChildEntries(names, bytes(kinds), addrs, _index_type(index), len(names) < count)


class _CancelCheck:
    """Asks a walk's ``cancelled`` callback every ``every`` links and remembers the answer (or
    the exception it raised), so the walk stops inside h5py's callback and raises afterwards,
    outside the error translation."""

    __slots__ = ("callback", "error", "every", "interrupted")

    def __init__(self, callback: Callable[[], bool] | None, every: int) -> None:
        self.callback = callback
        self.every = every
        self.interrupted = False
        self.error: BaseException | None = None

    def due(self, n: int) -> bool:
        """Whether the walk must stop before link ``n``."""
        if self.callback is None or n % self.every:
            return False
        try:
            self.interrupted = bool(self.callback())
        except BaseException as exc:
            self.error = exc
            return True
        return self.interrupted

    def raise_if_stopped(self, message: str) -> None:
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        if self.interrupted:
            raise InterruptedError(message)


def _hard_entry_kind(handle: FileHandle, fid: Any, gid: Any, raw: bytes) -> int:
    """Entry kind of the object a hard link reaches; :data:`ENTRY_UNKNOWN` when its header
    cannot be read, unless the file itself is gone or closed (then the error is raised)."""
    try:
        stat = h5g.get_objinfo(gid, raw, follow_link=False)
    except Exception:
        if _fatal(handle, fid, gid):
            raise
        log.debug("object type of link %r unreadable", raw, exc_info=True)
        return ENTRY_UNKNOWN
    return _ENTRY_OF_OBJECT.get(int(stat.type), ENTRY_UNKNOWN)


def locate_child(
    handle: FileHandle,
    path: str,
    name: str,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> int | None:
    """Position of the link ``name`` in the group at ``path``, in the native order that
    :func:`child_entries` pages (0-based), or ``None`` if the group has no such link.

    Walks names only from the first link and stops at ``name`` (compared as bytes): about
    0.35 µs per link, 0.7-0.8 s for 2 million, holding the GIL; meant for the background
    worker. An absent name is answered by ``H5Lexists`` without walking. ``cancelled`` is
    called before walking and once per 10,000 links; when it returns True the walk stops and
    :class:`InterruptedError` is raised. Raises :class:`TinyH5Error` as :func:`child_entries`.
    """
    norm = normalize_path(path)
    target: bytes | None = None
    if name and "/" not in name and name != ".":
        try:
            target = _encode(name, norm)
        except ObjectNotFoundError:  # NUL or unencodable: no HDF5 link has that name
            target = None
    position = -1
    seen = 0
    failure: list[BaseException] = []
    stop = _CancelCheck(cancelled, _LOCATE_CANCEL_EVERY)
    fid = handle.h5().id
    with _guard(handle, norm):
        gid = _open_group(handle, fid, norm)
        try:
            if target is None or not gid.links.exists(target):
                return None

            def visit(raw: bytes) -> bool | None:
                nonlocal position, seen
                try:
                    if seen and stop.due(seen):
                        return True
                    if raw == target:
                        position = seen
                        return True
                    seen += 1
                except BaseException as exc:
                    failure.append(exc)
                    return True
                return None

            if not stop.due(0):
                _iterate_links(gid, visit, _link_index(gid), 0, info=False)
            if failure:
                raise failure[0]
        finally:
            _close(gid)
    stop.raise_if_stopped(f"looking for '{name}' in '{norm}' was cancelled")
    return position if position >= 0 else None


def _iterate_links(
    gid: Any, visit: Callable[..., bool | None], index: int, start: int, *, info: bool
) -> None:
    """``H5Literate`` in native order from ``start``; a start past the last link visits
    nothing."""
    try:
        gid.links.iterate(visit, idx_type=index, order=h5.ITER_NATIVE, idx=int(start), info=info)
    except Exception as exc:
        if any(marker in _message(exc).lower() for marker in _PAST_END_MARKERS):
            return
        raise


def _page(
    handle: FileHandle,
    path: str,
    start: int,
    count: int,
    visit: Callable[..., bool | None],
    *,
    info: bool,
) -> None:
    if start < 0 or count < 0:
        raise ValueError(f"start and count must be non-negative, got {start} and {count}")
    norm = normalize_path(path)
    fid = handle.h5().id
    with _guard(handle, norm):
        gid = _open_group(handle, fid, norm)
        try:
            if count == 0 or start >= _HSIZE_MAX:
                return
            _iterate_links(gid, visit, _link_index(gid), start, info=info)
        finally:
            _close(gid)


# ---------------------------------------------------------------------------- attributes
def list_attrs(
    handle: FileHandle,
    path: str,
    *,
    value_limit: int = DEFAULT_VALUE_LIMIT,
    max_attrs: int = DEFAULT_MAX_ATTRS,
    total_limit: int = DEFAULT_TOTAL_LIMIT,
    read_vlen: bool = True,
) -> tuple[AttrInfo, ...]:
    """The attributes of the object at ``path`` (links followed), in creation order when the
    object tracks it, else in name order; at most ``max_attrs``.

    Values are kept while they are small: at most ``value_limit`` bytes each and
    ``total_limit`` bytes for the whole listing (so a listing never holds more than
    ``total_limit`` bytes of values, plus the records). A value whose size is known before
    reading (storage, or its memory dtype times its shape) is not read when it does not fit;
    otherwise ``truncated`` is set and :func:`read_attr` reads it under the budget. HDF5 cannot
    size variable-length data before reading it, so such a value is read when its fixed part
    (pointers, empty objects) fits, measured, and dropped (``truncated``) if larger: reading a
    huge string costs HDF5 several times its size for the duration of the read (measured: the
    high-water RSS rose 132 MiB for a 24 MiB string), the one cost this function cannot bound.
    That read also holds the GIL throughout (module notes), so with ``read_vlen=False`` a
    value with variable-length data anywhere in its type is never read (unless it has no
    elements) and comes back ``truncated``: for threads that must not hold the GIL for long,
    which leave such values to another process.
    An attribute that cannot be read (HDF5 TIME, damaged data) gets ``error`` instead of
    raising; empty attributes have ``shape None`` and no value. Raises
    :class:`~tinyh5.core.errors.BrokenLinkError` if ``path`` is a broken link.
    """
    if value_limit < 0 or max_attrs < 0 or total_limit < 0:
        raise ValueError(
            "value_limit, max_attrs and total_limit must be non-negative, got "
            f"{value_limit}, {max_attrs} and {total_limit}"
        )
    norm = normalize_path(path)
    fid = handle.h5().id
    with _guard(handle, norm):
        obj, _ = _open_path(handle, fid, norm)
        try:
            infos: list[AttrInfo] = []
            room = total_limit
            for raw in _attr_names(obj, max_attrs):
                info, held = _attr_info(
                    handle, fid, obj, raw, min(value_limit, room), read_vlen=read_vlen
                )
                room -= held
                infos.append(info)
            return tuple(infos)
        finally:
            _close(obj)


def _attr_names(obj: Any, limit: int) -> list[bytes]:
    if limit == 0:
        return []
    names: list[bytes] = []

    def collect(raw: bytes) -> bool | None:
        names.append(bytes(raw))
        return True if len(names) >= limit else None

    def iterate(index_type: int) -> None:
        try:
            h5a.iterate(obj, collect, index_type=index_type, order=h5.ITER_INC)
        except Exception as exc:
            if "prefix does not match" not in _message(exc).lower():
                raise
            # H5Aiterate reopens the object with default access properties, which HDF5
            # refuses for a dataset open with the ${ORIGIN} external-file prefix (used when
            # another handle's pool holds the dataset); opening attributes by index works.
            names.clear()
            for idx in range(min(int(h5a.get_num_attrs(obj)), limit)):
                aid = h5a.open(obj, index=idx, index_type=index_type, order=h5.ITER_INC)
                try:
                    names.append(bytes(aid.name))
                finally:
                    _close(aid)

    crt = 0
    try:
        ocpl = obj.get_create_plist()
        try:
            crt = int(ocpl.get_attr_creation_order())
        finally:
            _close(ocpl)
    except Exception:
        log.debug("attribute creation order unavailable", exc_info=True)
    if crt & _CRT_TRACKED:
        try:
            iterate(h5.INDEX_CRT_ORDER)
            return names
        except Exception:  # tracked but not indexed in a form HDF5 can iterate
            names.clear()
    iterate(h5.INDEX_NAME)
    return names


def _attr_meta(aid: Any) -> tuple[DtypeInfo, tuple[int, ...] | None, int]:
    """Type, shape (``None`` for a null dataspace) and storage bytes of an attribute."""
    tid = aid.get_type()
    try:
        dtype_info = describe_type(tid)
    finally:
        _close(tid)
    space = aid.get_space()
    try:
        etype = int(space.get_simple_extent_type())
        if etype == h5s.NULL:
            shape: tuple[int, ...] | None = None
        elif etype == h5s.SCALAR:
            shape = ()
        else:
            shape = tuple(int(d) for d in space.get_simple_extent_dims())
    finally:
        _close(space)
    try:
        storage = int(aid.get_storage_size())
    except Exception:  # h5py raises when HDF5 reports 0 (empty and zero-length attributes)
        storage = iprod(shape) * dtype_info.size if shape is not None else 0
    return dtype_info, shape, storage


def _attr_info(
    handle: FileHandle, fid: Any, obj: Any, raw: bytes, limit: int, *, read_vlen: bool
) -> tuple[AttrInfo, int]:
    """The listing record of one attribute and the bytes its value holds; the value is kept
    only if it takes at most ``limit`` bytes, and not read if it is known to take more (or,
    without ``read_vlen``, if it holds variable-length data)."""
    name = _decode(raw)
    try:
        aid = h5a.open(obj, raw)
    except Exception as exc:
        if _fatal(handle, fid, obj):
            raise
        return AttrInfo(name, None, None, 0, error=describe_exception(exc)), 0
    try:
        try:
            dtype_info, shape, storage = _attr_meta(aid)
        except Exception as exc:
            if _fatal(handle, fid, obj):
                raise
            return AttrInfo(name, None, None, 0, error=describe_exception(exc)), 0
        if shape is None:
            return AttrInfo(name, dtype_info, None, storage), 0
        if max(storage, _attr_estimate(dtype_info, shape)) > limit or (
            not read_vlen and dtype_info.has_vlen and iprod(shape) > 0
        ):
            return AttrInfo(name, dtype_info, shape, storage, truncated=True), 0
        try:
            value = _read_attr_value(aid, dtype_info, shape)
        except UnsupportedDtypeError as err:
            return AttrInfo(name, dtype_info, shape, storage, error=str(err)), 0
        except Exception as exc:
            if _fatal(handle, fid, obj):
                raise
            return AttrInfo(name, dtype_info, shape, storage, error=describe_exception(exc)), 0
        nbytes = _value_nbytes(value)
        if nbytes > limit:  # variable-length data, measured only now
            return AttrInfo(name, dtype_info, shape, storage, truncated=True), 0
        return AttrInfo(name, dtype_info, shape, storage, value=value), nbytes
    finally:
        _close(aid)


def _object_count(dtype: np.dtype[Any]) -> int:
    """Python objects per element of ``dtype`` (vlen data, references)."""
    if dtype.names is not None and dtype.fields is not None:
        return sum(_object_count(dtype.fields[name][0]) for name in dtype.names)
    if dtype.subdtype is not None:
        base, subshape = dtype.subdtype
        return iprod(subshape) * _object_count(base)
    return 1 if dtype.kind == "O" else 0


def _attr_estimate(dtype_info: DtypeInfo, shape: tuple[int, ...]) -> int:
    """Memory an attribute value of this type and shape takes, known before reading: its
    buffer in the ``read_dtype`` plus :data:`_MIN_OBJECT_BYTES` per Python object. Exact up to
    object sizes for fixed-size types; for variable-length data only a floor, because HDF5
    cannot report the size of an attribute's variable-length data before reading it (there is
    no attribute counterpart of ``H5Dvlen_get_buf_size``)."""
    count = iprod(shape)
    dtype = dtype_info.read_dtype
    if dtype is None:
        return count * dtype_info.size
    return count * (dtype.itemsize + _object_count(dtype) * _MIN_OBJECT_BYTES)


def _attr_memory(aid: Any, dtype_info: DtypeInfo) -> tuple[np.dtype[Any], Any, bool]:
    """``(dtype, memory type, owned)`` to read an attribute with, as h5py's ``attrs[name]``
    does, plus the cases h5py cannot read: OPAQUE types are read as raw bytes with the file
    type as the memory type (``owned``: close it after the read), and floats/integers NumPy
    cannot hold through ``read_dtype``. Raises :class:`UnsupportedDtypeError` when HDF5 has no
    conversion for the type."""
    try:
        dtype: np.dtype[Any] = aid.dtype
    except Exception as exc:
        fallback = dtype_info.read_dtype
        if fallback is None or dtype_info.hdf5_class not in _CONVERTED_CLASSES:
            raise UnsupportedDtypeError(
                dtype_info.short,
                dtype_info.unsupported_reason or "HDF5 cannot convert it to a NumPy type.",
            ) from exc
        dtype = fallback
    if dtype_info.hdf5_class == "opaque" and dtype.kind == "V":
        return np.dtype(f"V{dtype_info.size}"), aid.get_type(), True
    if dtype_info.hdf5_class == "complex" and dtype.kind == "c":
        # HDF5 2.0 native complex, as the Slicer reads it: complex32 widens only through a
        # native complex memory type, and big-endian values are kept in file order.
        if not dtype.isnative:
            return dtype, aid.get_type(), True
        native = h5t.NATIVE_FLOAT_COMPLEX if dtype.itemsize == 8 else h5t.NATIVE_DOUBLE_COMPLEX
        return dtype, native, False
    return dtype, h5t.py_create(dtype), False


@functools.cache
def _h5py_skips_attr_vlen_byteswap() -> bool:
    """Whether this h5py returns the elements of big-endian vlen attributes unswapped (h5py
    3.16 does, as for datasets). Checked once per process on an in-memory file, so a fixed
    h5py is not "repaired" into wrong values."""
    try:
        with h5py.File(
            f"tinyh5-attr-vlen-check-{id(object())}", "w", driver="core", backing_store=False
        ) as f:
            values = np.empty(1, dtype=object)
            values[0] = np.array([1, 2], ">i4")
            f.attrs.create("v", values, dtype=h5py.vlen_dtype(np.dtype(">i4")))
            aid = h5a.open(f.id, b"v")
            try:
                out: np.ndarray[Any, Any] = np.empty(1, dtype=object)
                aid.read(out, mtype=h5t.py_create(h5py.vlen_dtype(np.dtype("=i4"))))
            finally:
                _close(aid)
            return [int(v) for v in out[0]] != [1, 2]
    except Exception:
        log.warning("could not check h5py's big-endian vlen attribute handling", exc_info=True)
        return False


def _read_attr_value(aid: Any, dtype_info: DtypeInfo, shape: tuple[int, ...]) -> Any:
    dtype, mtype, owned = _attr_memory(aid, dtype_info)
    try:
        mshape = shape
        if dtype.subdtype is not None:  # NumPy has no top-level array type: widen the shape
            base, subshape = dtype.subdtype
            mshape = shape + tuple(int(s) for s in subshape)
            dtype = base
        arr: np.ndarray[Any, Any] = np.zeros(mshape, dtype=dtype)
        aid.read(arr, mtype=mtype)
    finally:
        if owned:
            _close(mtype)
    if dtype_info.has_vlen:  # big-endian sequences, also as members of a mixed-order compound
        paths = swapped_vlen_paths(dtype_info, dtype)
        if paths and _h5py_skips_attr_vlen_byteswap():
            repair_vlen(arr, paths, True)
    string_info = h5t.check_string_dtype(dtype)
    if string_info is not None and string_info.length is None:  # vlen strings become str
        arr = np.array(
            [_decode(v) if isinstance(v, bytes) else v for v in arr.flat], dtype=dtype
        ).reshape(arr.shape)
    if arr.ndim == 0:
        return arr[()]
    return arr


def _value_nbytes(value: Any) -> int:
    """Memory held by an attribute value (buffer plus referenced Python objects)."""
    if value is None:
        return 0
    if isinstance(value, np.ndarray):
        return measure_object_bytes(value)
    if isinstance(value, np.void) and value.dtype.hasobject:
        return measure_object_bytes(np.array(value))
    return sys.getsizeof(value)


def read_attr(
    handle: FileHandle,
    path: str,
    name: str,
    budget: MemoryBudget,
    *,
    allow_temporary_budget: int = 0,
) -> AttrRead:
    """Read the whole value of attribute ``name`` of the object at ``path``.

    Memory is reserved in ``decoded_strings`` before reading (``borrow=True``: the account may
    use memory free elsewhere in the budget), plus ``allow_temporary_budget`` bytes the user
    approved beyond it, and :class:`BudgetExceededError` is raised before anything is read if
    the value cannot fit:

    * fixed-size types: ``max(storage, in-memory buffer)`` is reserved, what the value takes
      (give or take the few bytes of a Python scalar or reference object);
    * variable-length data: HDF5 cannot size it before reading (see :func:`list_attrs`), so
      only its fixed part is checked, and ALL the free budget (plus the allowance) is
      reserved for the read, so that nothing else claims that memory meanwhile. A value
      measured larger than that is dropped and refused.

    The lease is then shrunk to the measured size of the value. Empty attributes give ``value
    None``. Raises :class:`ObjectNotFoundError` for a missing attribute,
    :class:`~tinyh5.core.errors.BrokenLinkError` if ``path`` is a broken link and
    :class:`UnsupportedDtypeError` for types HDF5 cannot convert (HDF5 TIME).
    """
    if allow_temporary_budget < 0:
        raise ValueError(f"allow_temporary_budget must be >= 0, got {allow_temporary_budget}")
    norm = normalize_path(path)
    fid = handle.h5().id
    with _guard(handle, norm):
        obj, _ = _open_path(handle, fid, norm)
        try:
            raw = _encode(name, norm)
            if not h5a.exists(obj, raw):
                raise _attr_not_found(norm, name)
            aid = h5a.open(obj, raw)
            try:
                return _read_attr_leased(aid, budget, allow_temporary_budget)
            finally:
                _close(aid)
        finally:
            _close(obj)


def _attr_not_found(path: str, name: str) -> ObjectNotFoundError:
    err = ObjectNotFoundError(path, detail=f"attribute {name!r}")
    err.user_message = f"'{path}' has no attribute '{name}'."
    return err


def _read_attr_leased(aid: Any, budget: MemoryBudget, allowance: int) -> AttrRead:
    dtype_info, shape, storage = _attr_meta(aid)
    needed = 0 if shape is None else max(storage, _attr_estimate(dtype_info, shape))
    room = budget.available(DECODED_STRINGS, borrow=True) + allowance
    if needed > room:
        raise BudgetExceededError(needed, room, account=DECODED_STRINGS)
    unsized = shape is not None and dtype_info.has_vlen
    lease = budget.reserve(
        DECODED_STRINGS, room if unsized else needed, borrow=True, force=allowance > 0
    )
    try:
        value = None if shape is None else _read_attr_value(aid, dtype_info, shape)
        nbytes = _value_nbytes(value)
        if nbytes <= lease.nbytes:
            lease.shrink(nbytes)
        else:  # Python scalars outgrow their buffer; vlen data can outgrow the whole budget
            lease.release()
            room = budget.available(DECODED_STRINGS, borrow=True) + allowance
            if nbytes > room:
                value = None  # the traceback keeps this frame: do not keep the value with it
                raise BudgetExceededError(nbytes, room, account=DECODED_STRINGS)
            lease = budget.reserve(DECODED_STRINGS, nbytes, borrow=True, force=allowance > 0)
    except BaseException:
        lease.release()
        raise
    return AttrRead(value, nbytes, lease)


# ---------------------------------------------------------------------------- chunks
def storage_size(handle: FileHandle, path: str) -> int:
    """Bytes the dataset at ``path`` stores in the file (``H5Dget_storage_size``, the call
    :func:`inspect_node` skips when ``storage_pending``; links followed). Walks the chunk index
    of a chunked dataset holding the GIL: 95-112 ms for 1.6 million chunks. Raises like
    :func:`inspect_node`, and :class:`NotADatasetError` for other objects."""
    norm = normalize_path(path)
    fid = handle.h5().id
    with _guard(handle, norm):
        obj, kind = _open_path(handle, fid, norm)
        try:
            if kind is not NodeKind.DATASET:
                raise NotADatasetError(norm, _KIND_WORDS[kind])
            return int(obj.get_storage_size())
        finally:
            _close(obj)


def count_allocated_chunks(handle: FileHandle, path: str) -> int:
    """Chunks with storage allocated in the dataset at ``path`` (0 for other layouts). Walks
    the chunk index: 21 ms for 400,000 chunks."""
    norm = normalize_path(path)
    fid = handle.h5().id
    with _guard(handle, norm):
        obj, kind = _open_path(handle, fid, norm)
        try:
            if kind is not NodeKind.DATASET:
                raise NotADatasetError(norm, _KIND_WORDS[kind])
            dcpl = obj.get_create_plist()
            try:
                chunked = int(dcpl.get_layout()) == h5d.CHUNKED
            finally:
                _close(dcpl)
            return int(obj.get_num_chunks()) if chunked else 0
        finally:
            _close(obj)

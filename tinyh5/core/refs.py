"""Object and region references: what they point at, and where those objects are.

A :class:`~tinyh5.core.slicer.Slicer` read of a reference type returns h5py ``Reference`` and
``RegionReference`` objects, which must not cross threads or processes. :func:`resolve_refs`
(I/O thread) turns them into plain :class:`RefCell` records: the target's object address and
kind and, for a region, the selection's bounding box and counts. It never asks HDF5 for a name:
``H5Iget_name`` and ``H5Rget_name`` search the file for a path while holding the GIL (13.9 ms
median and 34-55 ms worst in the ci ``zoo.h5``, 149-157 ms behind 100,000 links). Paths come
from :func:`locate_addresses` instead, one ``H5Lvisit`` walk over the hard links from the root
with a Python callback per link (other threads run during it), meant for the background worker.

Measured on HDF5 2.0.0 / h5py 3.16 (macOS arm64):

* Dereferencing plus the target's address and type: 5.0-5.8 µs per reference (600 in
  2.98-3.47 ms); a null reference 0.1-0.3 µs; a region adds 18-25 µs for its selection. The
  address comes from ``H5Gget_objinfo``, the same number as ``H5Oget_info``, the link info of
  every hard link to the object and the object tree's addresses; ``H5Oget_info`` itself (as
  h5py calls it) also sizes the object's metadata, which walks the whole B-tree of an old-style
  group (4.5 s for the full-profile 2,000,004-link group).
* A reference to an object that no longer exists fails to dereference with "Unable to open
  object by token (bad object header version number)" once its freed header was overwritten
  (until then it still leads to the old header), and one holding an address past the end of
  the file with "Unable to open object by token (address of object past end of allocation)".
* Two reads of one reference compare unequal and hash differently, and expose no buffer, so
  references are resolved one by one, never deduplicated.
* ``H5Lvisit`` with link info: 1.18 µs per link (zoo.h5's 5,149 links 8.0-20.1 ms, 100,008
  links 92-159 ms, the 2,001,096 links of the full-profile wide_group.h5 2.36-2.38 s). It
  visits each group once, even when hard links make a cycle.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from h5py import h5, h5g, h5l, h5o, h5r, h5s

from tinyh5.core.errors import FileChangedError, FileGoneError, TinyH5Error, translate_hdf5_error
from tinyh5.core.nodeinfo import _CancelCheck, _close, _decode, _fatal, _guard, _object_info

if TYPE_CHECKING:
    from tinyh5.core.filehandle import FileHandle

__all__ = [
    "LOCATE_CANCEL_EVERY",
    "RefCell",
    "locate_addresses",
    "resolve_refs",
]

#: :func:`locate_addresses` asks its ``cancelled`` callback before walking and once per this
#: many links (about 12 ms of walking).
LOCATE_CANCEL_EVERY: Final = 10_000

#: Largest address HDF5 hands out; its undefined address (all ones) is not one.
_MAX_ADDR: Final = (1 << 63) - 1
_LINK_HARD: Final = int(h5l.TYPE_HARD)
_TARGET_TYPES: Final[dict[int, Literal["group", "dataset", "datatype", ""]]] = {
    int(h5o.TYPE_GROUP): "group",
    int(h5o.TYPE_DATASET): "dataset",
    int(h5o.TYPE_NAMED_DATATYPE): "datatype",
}


@dataclass(frozen=True, slots=True)
class RefCell:
    """One reference value, resolved: plain values only, safe to pass between threads and
    processes.

    ``kind`` is ``"null"`` for an empty reference, ``"object"`` / ``"region"`` for one that
    leads to an object, ``"invalid"`` when it cannot be followed (``error`` holds HDF5's
    message). ``addr`` is the target's object address and ``obj_type`` its kind. A region's
    ``region`` text is its bounding box in slice notation with the counts of a selection that
    is not one block (``"[2:5, 3:4]"``, ``"[1:8, 0:1] (3 points)"``,
    ``"[0:10, 0:10] (4 blocks, 40 elements)"``, ``"[()]"`` on a scalar target,
    ``"[] (0 elements)"`` for an empty selection) and ``bbox`` that box per axis as
    ``(start, stop)`` (``None`` when the selection is empty).
    """

    kind: Literal["null", "object", "region", "invalid"]
    addr: int = -1
    obj_type: Literal["group", "dataset", "datatype", ""] = ""
    region: str | None = None
    bbox: tuple[tuple[int, int], ...] | None = None
    error: str | None = None


_NULL: Final = RefCell("null")


# ------------------------------------------------------------------------------- resolution
def resolve_refs(handle: FileHandle, values: np.ndarray[Any, Any]) -> tuple[RefCell, ...]:
    """One :class:`RefCell` per element of ``values``, in C order (I/O thread).

    ``values`` is an object array of h5py ``Reference`` / ``RegionReference`` objects (as the
    Slicer reads them) or ``None``; any other element raises :class:`TypeError`. Each
    reference is dereferenced in ``handle``'s file and its target's address and type read with
    ``H5Gget_objinfo``; a region also gets its selection's bounds and counts. A reference that
    cannot be followed gives an ``"invalid"`` cell with HDF5's message, unless the file itself
    was deleted, replaced or changed on disk (:class:`FileGoneError`,
    :class:`FileChangedError`) or closed (:class:`TinyH5Error`): those are raised. Never reads
    dataset values and never asks for a name (see the module docstring).
    """
    array = np.asarray(values)
    if array.size == 0:
        return ()
    fid = handle.h5().id
    # Every HDF5 call of _resolve_one is inside its own try: an error there becomes an
    # "invalid" cell or the TinyH5Error of a gone, changed or closed file.
    return tuple(_resolve_one(handle, fid, value) for value in array.flat)


def _resolve_one(handle: FileHandle, fid: Any, value: object) -> RefCell:
    if value is None:
        return _NULL
    region = isinstance(value, h5r.RegionReference)
    if not region and not isinstance(value, h5r.Reference):
        raise TypeError(f"not an HDF5 reference: {type(value).__name__}")
    if not value:  # a null reference (all zero bytes)
        return _NULL
    oid: Any = None
    space: Any = None
    try:
        oid = h5r.dereference(value, fid)
        if oid is None:
            return RefCell("invalid", error="The reference leads to no object.")
        otype, _fileno, addr = _object_info(oid, b".")
        obj_type = _TARGET_TYPES.get(otype, "")
        if not region:
            return RefCell("object", addr, obj_type)
        space = h5r.get_region(value, oid)
        text, bbox = _describe_region(space)
        return RefCell("region", addr, obj_type, text, bbox)
    except TinyH5Error:
        raise
    except Exception as exc:
        return _invalid(handle, fid, exc)
    finally:
        _close(space)
        _close(oid)


def _invalid(handle: FileHandle, fid: Any, exc: Exception) -> RefCell:
    """The ``"invalid"`` cell for a reference HDF5 could not follow, or the error to raise when
    the file itself is gone, changed on disk or closed."""
    error = translate_hdf5_error(
        exc,
        path="/",
        file_path=handle.path,
        alive=handle.alive,
        modified=None if handle.is_swmr else handle.modified,
    )
    if isinstance(error, (FileGoneError, FileChangedError)) or _fatal(handle, fid):
        raise error from exc
    message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
    return RefCell("invalid", error=str(message) or type(exc).__name__)


def _describe_region(space: Any) -> tuple[str, tuple[tuple[int, int], ...] | None]:
    """``(region text, bounding box)`` of a region reference's selection (see
    :class:`RefCell`)."""
    if int(space.get_simple_extent_ndims()) == 0:
        return "[()]", ()
    kind = int(space.get_select_type())
    npoints = 0 if kind == int(h5s.SEL_NONE) else int(space.get_select_npoints())
    if npoints <= 0:
        return "[] (0 elements)", None
    low, high = space.get_select_bounds()
    bbox = tuple((int(a), int(b) + 1) for a, b in zip(low, high, strict=True))
    box = "[" + ", ".join(f"{start}:{stop}" for start, stop in bbox) + "]"
    if kind == int(h5s.SEL_POINTS):
        return f"{box} ({_count(npoints, 'point')})", bbox
    if kind == int(h5s.SEL_HYPERSLABS):
        blocks = int(space.get_select_hyper_nblocks())
        if blocks > 1:
            return f"{box} ({_count(blocks, 'block')}, {_count(npoints, 'element')})", bbox
    return box, bbox


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


# --------------------------------------------------------------------------------- locating
def locate_addresses(
    handle: FileHandle,
    addrs: Collection[int],
    *,
    cancelled: Callable[[], bool] | None = None,
) -> dict[int, str]:
    """A path for each object address in ``addrs`` that some hard link leads to (worker).

    One ``H5Lvisit`` from the root over every link (native order, each group once); the first
    path found for an address is kept, and the walk stops as soon as every address has one.
    The root group's own address maps to ``"/"``. Addresses no link leads to (and negative
    ones) are absent from the result. ``cancelled`` is called before walking and once per
    :data:`LOCATE_CANCEL_EVERY` links; when it returns True the walk stops and
    :class:`InterruptedError` is raised (an exception it raises is raised as it is). Other
    failures raise :class:`TinyH5Error`. Names are decoded as UTF-8 with surrogate escapes, as
    the object tree's are.
    """
    wanted = {address for address in map(operator.index, addrs) if 0 <= address <= _MAX_ADDR}
    found: dict[int, str] = {}
    if not wanted:
        return found
    stop = _CancelCheck(cancelled, LOCATE_CANCEL_EVERY)
    if not stop.due(0):
        fid = handle.h5().id
        with _guard(handle, "/"):
            root = _object_info(fid, b"/")[2]
            if root in wanted:
                found[root] = "/"
            if len(found) < len(wanted):
                walk = _Walk(wanted, found, stop)
                gid = h5g.open(fid, b"/")
                try:
                    gid.links.visit(walk, info=True, idx_type=h5.INDEX_NAME, order=h5.ITER_NATIVE)
                finally:
                    _close(gid)
                if walk.failure is not None:
                    raise walk.failure
    stop.raise_if_stopped(
        f"locating {len(wanted):,} objects in '{handle.display_name}' was cancelled"
    )
    return found


class _Walk:
    """``H5Lvisit`` callback of :func:`locate_addresses`. Nothing may escape into h5py (an
    exception raised in a visit callback comes back as a ``SystemError``): a failure stops the
    walk and is kept in :attr:`failure`."""

    __slots__ = ("failure", "found", "stop", "visited", "wanted")

    def __init__(self, wanted: set[int], found: dict[int, str], stop: _CancelCheck) -> None:
        self.wanted = wanted
        self.found = found
        self.stop = stop
        self.visited = 0
        self.failure: BaseException | None = None

    def __call__(self, raw: bytes, linfo: Any) -> bool | None:
        try:
            self.visited += 1
            if self.stop.due(self.visited):
                return True
            if int(linfo.type) != _LINK_HARD:
                return None
            address = int(linfo.u)
            if address in self.wanted and address not in self.found:
                self.found[address] = "/" + _decode(raw)
                if len(self.found) >= len(self.wanted):
                    return True
        except BaseException as exc:
            self.failure = exc
            return True
        return None

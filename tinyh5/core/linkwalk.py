"""The resumable link walk of a whole file, for the whole-file search (Milestone 5b contract
4.1.1, 3.3).

:func:`start_walk` makes a :class:`WalkState` at a root group; :func:`walk_step` walks until its
``should_yield`` callback asks it to stop at a check, or until the walk ends, and returns whether
links remain; the state holds no h5py object between steps, so the caller may interleave other
work (the worker's step job ``SEARCH``, rule 67). Every link met is handed to ``on_link`` as a
:class:`LinkEvent`, and in attribute mode every attribute of every object reached through a hard
link to ``on_attr`` as an :class:`AttrEvent`; :func:`event_path` builds an event's path.

Rules this module keeps:

* **No values are read** (R4): no dataset value at all, and of attributes only a scalar or
  one-element fixed-length string of at most :data:`ATTR_VALUE_MAX` bytes, sized from its type
  before reading. Variable-length values are never read: HDF5 cannot size them first and holds
  several times their size while converting (``nodeinfo`` module notes, rule 68).
* **Links are never followed.** Soft, external and user-defined links are named with their kind
  and never resolved, so the walk never opens another file. Hard links to groups are entered.
* **Cycles and repeats** (3.3 #3). A group whose address is on the walk's own stack is a link back
  to an ancestor (``cycle="ancestor"``), whatever its ``nlink``: a damaged header with
  ``nlink = 1`` cannot make the walk recurse. The address of a group (and, in attribute mode, of a
  dataset or named datatype) with ``nlink > 1`` is recorded when first met; a later link to it is
  a ``"repeat"`` and is not walked (or searched) again. At most :data:`VISITED_MAX` addresses are
  recorded; the walk stops with ``stopped="visited"`` before recording one more.
* **Name-only frames** (rule 68). A frame holds its group's link name, address, the link index to
  resume at, the index type, its pending subgroups and its last measured restart skip; no frame
  stores a path. A path is built from the frame names only for an event (:func:`event_path`), an
  error sample or a path-scope query, and the current frame's path is kept until the walk leaves
  that frame. At a step's start the walk opens the current frame's group by its full path (checked
  against the frame's address), within the step each subgroup relative to its parent's open id
  (measured: the 1,024 levels of wide_group's ``/deep`` 6.7 ms relative, 302 ms by full path
  [C5B]), and a parent it returns to that is not open in this step by its full path. Every id the
  step opens is closed when it returns. At most :data:`MAX_DEPTH` frames: a deeper group is
  counted in ``errors`` with the sample text :func:`too_deep_text` and not entered.
* **A group's own links come first** (7 #6). Within a frame the walk iterates the group in native
  order (``H5Literate``, the tree's index rule) from the frame's ``next`` index and collects its
  subgroups as pending. The iteration stops, and the walk descends into the pending subgroups in
  order, when the pending list is full: :data:`PENDING_GROUPS` subgroups while the frame's last
  measured restart skip is at most :data:`SKIP_GROW_MS`, afterwards only when the stack's measured
  bytes reach :data:`STACK_MAX_BYTES` (and always at one subgroup once the lease was refused).
  After the pending subgroups are walked the frame resumes at ``next``, paying a restart skip that
  is measured (from the ``H5Literate`` call to its first callback) [SR1]. Pending subgroups are
  kept compactly (their names in one ``bytearray``, addresses and link counts in arrays): about
  41 B per short name instead of 121 B as tuples, so a group of 10,000,000 subgroups restarts
  about 25 times instead of 72 (search_scan's B1 property).
* **Work units and checks.** One unit per link, per attribute and per subgroup entered; every
  :data:`WALK_CHECK_UNITS` units ``check()`` runs (cancellation) and ``should_yield(walked_ms,
  skip_ms)`` is asked (``walked_ms`` excludes the restart skips paid in this step). Nothing
  escapes into h5py: an iteration callback catches whatever it or the callbacks it runs raise,
  returns 1 to stop the iteration and the walk raises it afterwards (an exception raised in an
  h5py iteration callback would come back as ``SystemError`` [PL2]; ``nodeinfo._CancelCheck``'s
  pattern); ``next`` comes from the index ``links.iterate`` returns. A yield inside an object's
  attribute pass resumes that pass at its attribute index in the next step, so an interrupted
  walk meets exactly the events of an uninterrupted one, in the same order.
* **Damaged objects** (3.3 #3). A group that cannot be opened or iterated, a link whose object
  info cannot be read (its event has :data:`~tinyh5.core.nodeinfo.ENTRY_UNKNOWN`) or an object
  whose attributes cannot be listed is counted in ``errors``; the first :data:`ERROR_SAMPLES` are
  kept as ``(path, message)``, the path clipped to its last :data:`SAMPLE_PATH_CHARS` characters
  behind "…". The walk goes on, unless the file is gone or closed (the translated
  :class:`~tinyh5.core.errors.TinyH5Error` is raised) or changed on disk
  (:class:`~tinyh5.core.errors.FileChangedError`).
* **Memory** (3.8, rule 68). ``stack_bytes`` measures the frames (:data:`FRAME_BYTES` plus the
  name, plus :data:`ADDRESS_BYTES` for the stack address set), the pending lists
  (:func:`pending_entry_bytes` per subgroup plus :data:`PENDING_LIST_BYTES` per list), the current
  frame's path and an interrupted attribute pass; recorded addresses (:data:`ADDRESS_BYTES` each)
  and error samples are measured too (:func:`walk_bytes`). ``reserve(nbytes)`` is asked for growth
  in steps of at least :data:`RESERVE_STEP`; after a refusal every pending list holds one subgroup
  at a time, and a second refusal stops the walk with ``stopped="memory"``.

Measured on HDF5 2.0.0 / h5py 3.16 (macOS arm64) [SR1]: an old-style group iterates at 2.19 µs
per link with ``H5Gget_objinfo`` (type, address, ``nlink``), a dense group at 21.2 µs; a restart
at link index k costs about 0.2 µs per skipped link in an old-style group (78 ms at 400,000) and
3-12 ms at any index in a dense one; entering an empty subgroup (open relative to its parent,
index type, iterate, close) 8.0-12.6 µs.

Thread: one thread per state (the worker's step job, or a test).
"""

from __future__ import annotations

import sys
import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from h5py import h5, h5a, h5g, h5l, h5t

from tinyh5.core.errors import (
    FileChangedError,
    describe_exception,
    translate_hdf5_error,
)
from tinyh5.core.nodeinfo import (
    _PAST_END_MARKERS,
    ENTRY_DATASET,
    ENTRY_DATATYPE,
    ENTRY_EXTERNAL,
    ENTRY_GROUP,
    ENTRY_SOFT,
    ENTRY_UNKNOWN,
    ENTRY_USER,
    _close,
    _decode,
    _fatal,
    _guard,
    _link_index,
    _message,
    _modified,
    _open_dataset,
    _open_group,
    normalize_path,
)
from tinyh5.core.util import KiB, MiB, iprod

if TYPE_CHECKING:
    from tinyh5.core.filehandle import FileHandle

__all__ = [
    "ADDRESS_BYTES",
    "ATTRS_PER_OBJECT",
    "ATTR_VALUE_MAX",
    "ERROR_SAMPLES",
    "FRAME_BYTES",
    "MAX_DEPTH",
    "PENDING_ENTRY_BYTES",
    "PENDING_GROUPS",
    "PENDING_LIST_BYTES",
    "RESERVE_STEP",
    "SAMPLE_PATH_CHARS",
    "SKIP_GROW_MS",
    "STACK_MAX_BYTES",
    "VISITED_MAX",
    "WALK_CHECK_UNITS",
    "AttrEvent",
    "AttrMode",
    "LinkEvent",
    "LinkKind",
    "WalkState",
    "event_path",
    "frame_path",
    "pending_entry_bytes",
    "start_walk",
    "too_deep_text",
    "walk_bytes",
    "walk_step",
]

#: ``check()`` / ``should_yield()`` cadence: one unit per link, per attribute and per subgroup
#: entered. 256 links take at most 0.6 ms in an old-style group and 5.4 ms in a dense one, 256
#: attributes about 3.3 ms (computed from [SR1][SR2]), so a cancel is seen within a few ms.
WALK_CHECK_UNITS: Final = 256
#: Pending subgroups per frame while its last measured restart skip is at most SKIP_GROW_MS.
PENDING_GROUPS: Final = 4_096
#: Above it, only STACK_MAX_BYTES limits a frame's pending list (3.3 #3; [C5B]: 2,000,000
#: subgroups with 4,096 pending would pay about 98 s of restart skips).
SKIP_GROW_MS: Final = 10.0
#: Measured frames, names, pending lists and the current path (rule 68).
STACK_MAX_BYTES: Final = 16 * MiB
#: Frames; a group deeper than this is counted in errors and not entered.
MAX_DEPTH: Final = 4_096
#: Recorded multiply-linked groups and objects.
VISITED_MAX: Final = 100_000
ERROR_SAMPLES: Final = 100
#: Error-sample (and search ``current``) paths keep their last 1,024 characters.
SAMPLE_PATH_CHARS: Final = 1_024
#: Attributes of one object that are listed and matched (in name order).
ATTRS_PER_OBJECT: Final = 1_000
#: Bytes of a fixed-length string attribute value that is read and matched.
ATTR_VALUE_MAX: Final = 4_096

#: Measured bytes (3.8): a frame object with its slots, plus ``sys.getsizeof`` of its name.
FRAME_BYTES: Final = 200
#: One entry of the stack address set or of the recorded (visited) address set.
ADDRESS_BYTES: Final = 64
#: One pending subgroup besides its name bytes: three array items (24 B) and the containers'
#: growth slack (see :func:`pending_entry_bytes`).
PENDING_ENTRY_BYTES: Final = 32
#: One non-empty pending list: an empty ``bytearray`` (57 B) and three empty arrays (64 B each).
PENDING_LIST_BYTES: Final = 256
#: An interrupted attribute pass: its LinkEvent and tuple, plus the name and raw name.
_RESUME_BYTES: Final = 200
#: ``reserve`` is asked for at least this much at a time.
RESERVE_STEP: Final = 64 * KiB

type LinkKind = int  #: nodeinfo.ENTRY_* (GROUP, DATASET, DATATYPE, SOFT, EXTERNAL, USER, UNKNOWN)
type AttrMode = Literal["none", "names", "values"]
type _Cycle = Literal["ancestor", "repeat"]

_LINK_HARD: Final = int(h5l.TYPE_HARD)
_LINK_SOFT: Final = int(h5l.TYPE_SOFT)
_LINK_EXTERNAL: Final = int(h5l.TYPE_EXTERNAL)
#: ``H5Gget_objinfo`` object types as entry kinds.
_ENTRY_OF_OBJECT: Final[dict[int, int]] = {
    int(h5g.GROUP): ENTRY_GROUP,
    int(h5g.DATASET): ENTRY_DATASET,
    int(h5g.TYPE): ENTRY_DATATYPE,
}
_OBJECT_KINDS: Final = frozenset({ENTRY_DATASET, ENTRY_DATATYPE})
_STR_NULLTERM: Final = int(h5t.STR_NULLTERM)
_STR_SPACEPAD: Final = int(h5t.STR_SPACEPAD)
_STRING_CLASS: Final = int(h5t.STRING)
_ITER_NATIVE: Final = int(h5.ITER_NATIVE)
_PREFIX_MISMATCH: Final = "prefix does not match"
_MOVED_TEXT: Final = "the path no longer leads to the group that was being searched"


def too_deep_text() -> str:
    """The error-sample text of a group deeper than :data:`MAX_DEPTH`."""
    return f"more than {MAX_DEPTH:,} levels deep; not searched"


def pending_entry_bytes(name_bytes: int) -> int:
    """Measured bytes of one pending subgroup whose encoded name has ``name_bytes`` bytes: the
    name, an eighth of it for the ``bytearray``'s growth slack, and :data:`PENDING_ENTRY_BYTES`."""
    return name_bytes + name_bytes // 8 + PENDING_ENTRY_BYTES


@dataclass(frozen=True, slots=True)
class LinkEvent:
    """One link met by the walk (any link type); no path: :func:`event_path`.

    The walk's root itself has a pseudo event (``name=""``, ``depth=-1``, kind group) that only
    carries the root's attribute events in attribute mode; ``on_link`` never sees it."""

    name: str
    kind: LinkKind
    depth: int  #: the depth of the group holding the link (root 0)
    address: int  #: hard links: the object address, else -1
    nlink: int  #: hard links: H5Gget_objinfo's nlink, else 0
    cycle: _Cycle | None  #: a group not walked again: on the stack / already searched


@dataclass(frozen=True, slots=True)
class AttrEvent:
    """One attribute of an object reached by a hard link (or of the walk's root)."""

    link: LinkEvent
    name: str
    #: values mode: a scalar or one-element fixed-length string ≤ ATTR_VALUE_MAX bytes, decoded
    #: (UTF-8, ``surrogateescape``; padding and what follows a terminating NUL removed); else None
    text: str | None


class _Pending:
    """A frame's pending subgroups, in link order: names in one ``bytearray``, the end offset,
    address and ``nlink`` of each in arrays; popped from the front, freed when drained."""

    __slots__ = ("addrs", "ends", "head", "names", "nlinks")

    def __init__(self) -> None:
        self.names = bytearray()
        self.ends: array[int] = array("q")
        self.addrs: array[int] = array("Q")
        self.nlinks: array[int] = array("q")
        self.head = 0

    def __len__(self) -> int:
        return len(self.ends) - self.head

    def add(self, raw: bytes, address: int, nlink: int) -> None:
        self.names += raw
        self.ends.append(len(self.names))
        self.addrs.append(address)
        self.nlinks.append(max(0, nlink))

    def pop(self) -> tuple[bytes, int, int]:
        i = self.head
        start = self.ends[i - 1] if i else 0
        item = (bytes(self.names[start : self.ends[i]]), self.addrs[i], self.nlinks[i])
        self.head = i + 1
        return item

    def reset(self) -> None:
        self.names = bytearray()
        self.ends = array("q")
        self.addrs = array("Q")
        self.nlinks = array("q")
        self.head = 0


class _Frame:
    """One group on the walk's stack (private)."""

    __slots__ = (
        "address",
        "attr_resume",
        "descending",
        "ended",
        "index_type",
        "name",
        "nbytes",
        "next",
        "pending",
        "pending_bytes",
        "resume_bytes",
        "skip_ms",
    )

    def __init__(self, name: str, address: int, index_type: int) -> None:
        self.name = name
        self.address = address
        self.index_type = index_type
        self.next = 0  #: link index to resume the iteration at
        self.ended = False  #: the iteration reached the group's end (or failed)
        self.descending = False  #: the iteration stopped to walk the pending subgroups first
        self.pending = _Pending()
        self.pending_bytes = 0
        self.skip_ms = 0.0  #: restart skip measured at the frame's last resume
        #: an attribute pass a yield interrupted: (event, raw link name, kind, attribute index)
        self.attr_resume: tuple[LinkEvent, bytes, int, int] | None = None
        self.resume_bytes = 0
        self.nbytes = FRAME_BYTES + sys.getsizeof(name) + ADDRESS_BYTES


@dataclass(slots=True, eq=False)
class WalkState:
    """Mutable, one thread; holds no h5py object between steps. Counters: ``links`` every link
    met, ``groups`` the groups walked (the root included), ``objects`` the hard links met that
    reach a dataset or a named datatype, ``errors`` the damaged or too-deep objects."""

    root: str
    links: int = 0
    groups: int = 0
    objects: int = 0
    errors: int = 0
    error_samples: list[tuple[str, str]] = field(default_factory=list)
    stack_bytes: int = 0
    done: bool = False
    stopped: Literal["visited", "memory"] | None = None
    #: restart skips paid in the last step, in ms (0 when none); the sum when several
    last_skip_ms: float = 0.0
    _attrs: AttrMode = field(default="none", repr=False)
    _reserve: Callable[[int], bool] | None = field(default=None, repr=False)
    _frames: list[_Frame] = field(default_factory=list, repr=False)
    _stack: set[int] = field(default_factory=set, repr=False)
    _visited: set[int] = field(default_factory=set, repr=False)
    #: measured bytes of the visited set and the error samples
    _extra_bytes: int = field(default=0, repr=False)
    _reserved: int = field(default=0, repr=False)
    _low_memory: bool = field(default=False, repr=False)
    _path: str | None = field(default=None, repr=False)


# ------------------------------------------------------------------------------ accounting
def _need(state: WalkState) -> None:
    """Grow the reservation to the measured bytes; a refusal makes pending lists hold one
    subgroup at a time, a second one stops the walk (``"memory"``)."""
    measured = state.stack_bytes + state._extra_bytes
    if measured <= state._reserved:
        return
    reserve = state._reserve
    if reserve is None:
        state._reserved = measured
        return
    want = measured - state._reserved
    grant = max(want, RESERVE_STEP)
    if reserve(grant):
        state._reserved += grant
        return
    if grant > want and reserve(want):
        state._reserved += want
        return
    if not state._low_memory:
        state._low_memory = True
        return
    state.stopped = "memory"
    state.done = True


def _stack_add(state: WalkState, nbytes: int) -> None:
    state.stack_bytes += nbytes
    if nbytes > 0:
        _need(state)


def _extra_add(state: WalkState, nbytes: int) -> None:
    state._extra_bytes += nbytes
    if nbytes > 0:
        _need(state)


def _drop_path(state: WalkState) -> None:
    if state._path is not None:
        state.stack_bytes -= sys.getsizeof(state._path)
        state._path = None


def walk_bytes(state: WalkState) -> int:
    """Measured stack, recorded-address and error-sample bytes (what the lease must hold)."""
    return state.stack_bytes + state._extra_bytes


def frame_path(state: WalkState, *, keep: bool = True) -> str:
    """The path of the current frame's group (``""`` when the walk is done). With ``keep`` it is
    cached (and measured) until the walk leaves the frame, so the same ``str`` object comes back
    while the frame is current; without, a cached path is returned but a new one is not kept."""
    if state._path is not None:
        return state._path
    frames = state._frames
    if not frames:
        return ""
    if len(frames) == 1:
        path = state.root
    else:
        base = "" if state.root == "/" else state.root
        path = base + "/" + "/".join(f.name for f in frames[1:])
    if keep:
        state._path = path
        _stack_add(state, sys.getsizeof(path))
    return path


def event_path(state: WalkState, event: LinkEvent) -> str:
    """The path of ``event``'s link, built from the frame names (the current frame's path is
    cached until the walk leaves it). Only for hits, samples and path scope; valid only inside
    ``on_link`` / ``on_attr``, where the event's frame is the current one."""
    if event.depth >= 0 and event.depth != len(state._frames) - 1:
        raise ValueError("event_path is valid only for an event of the current frame")
    base = frame_path(state)
    if event.depth < 0:
        return base
    return ("" if base == "/" else base) + "/" + event.name


def _clip_path(path: str) -> str:
    limit = SAMPLE_PATH_CHARS
    return path if len(path) <= limit else "…" + path[-limit:]


def _clip_text(text: str) -> str:
    limit = SAMPLE_PATH_CHARS
    return text if len(text) <= limit else text[:limit] + "…"


def _error(state: WalkState, path: Callable[[], str], message: str) -> None:
    state.errors += 1
    if len(state.error_samples) < ERROR_SAMPLES:
        sample = (_clip_path(path()), _clip_text(message))
        state.error_samples.append(sample)
        _extra_add(state, sys.getsizeof(sample[0]) + sys.getsizeof(sample[1]) + 64)


# ------------------------------------------------------------------------------ h5py helpers
def _objinfo(loc: Any, raw: bytes) -> tuple[int, int, int]:
    """``(H5G type, address, nlink)`` of the object the hard link ``loc/raw`` reaches, not
    following links (``H5Gget_objinfo``: 1.4 µs; h5py's ``h5o.get_info`` sizes an old-style
    group's whole B-tree, nodeinfo module notes)."""
    stat = h5g.get_objinfo(loc, raw, follow_link=False)
    # objno holds the address split at the width of a C long (32 bits on Windows); h5py builds
    # the tuple on each access, so it is read once.
    objno = stat.objno
    return int(stat.type), int(objno[0]) | (int(objno[1]) << 32), int(stat.nlink)


def _fixed_text(aid: Any) -> str | None:
    """The value of a scalar or one-element fixed-length string attribute of at most
    :data:`ATTR_VALUE_MAX` bytes, decoded; ``None`` for anything else, which is not read (the
    size of a fixed-length string is known from its type)."""
    tid = aid.get_type()
    try:
        if int(tid.get_class()) != _STRING_CLASS or tid.is_variable_str():
            return None
        size = int(tid.get_size())
        shape = aid.shape  # None for a null dataspace
        if size < 1 or size > ATTR_VALUE_MAX or shape is None or iprod(shape) != 1:
            return None
        value: np.ndarray[Any, Any] = np.zeros(shape, dtype=f"S{size}")
        aid.read(value, mtype=tid)
        pad = int(tid.get_strpad())
    finally:
        _close(tid)
    raw = bytes(value.reshape(-1)[0])
    if pad == _STR_NULLTERM:
        raw = raw.split(b"\x00", 1)[0]
    elif pad == _STR_SPACEPAD:
        raw = raw.rstrip(b" ")
    return raw.decode("utf-8", "surrogateescape")


# ------------------------------------------------------------------------------ the walk
def start_walk(
    handle: FileHandle,
    root: str = "/",
    *,
    attrs: AttrMode = "none",
    reserve: Callable[[int], bool] | None = None,
) -> WalkState:
    """A walk of the group at ``root`` (links followed to reach it): one frame. ``attrs``
    ``"names"`` or ``"values"`` also lists the attributes of every object reached through a hard
    link (and of the root), ``"values"`` with their fixed-length string values. ``reserve(nbytes)``
    grows the caller's lease (``False``: refused). Raises
    :class:`~tinyh5.core.errors.TinyH5Error` when ``root`` is not a readable group."""
    if attrs not in {"none", "names", "values"}:
        raise ValueError(f"attrs must be 'none', 'names' or 'values', not {attrs!r}")
    norm = normalize_path(root)
    fid = handle.h5().id
    with _guard(handle, norm):
        gid = _open_group(handle, fid, norm)
        try:
            index = _link_index(gid)
            _, address, nlink = _objinfo(gid, b".")
        finally:
            _close(gid)
    state = WalkState(root=norm, _attrs=attrs, _reserve=reserve)
    frame = _Frame("", address, index)
    if attrs != "none":
        event = LinkEvent("", ENTRY_GROUP, -1, address, nlink, None)
        frame.attr_resume = (event, b"", ENTRY_GROUP, 0)
        frame.resume_bytes = _RESUME_BYTES
    state._frames.append(frame)
    state._stack.add(address)
    state.groups = 1
    _stack_add(state, frame.nbytes + frame.resume_bytes)
    return state


def walk_step(
    handle: FileHandle,
    state: WalkState,
    *,
    on_link: Callable[[LinkEvent], None],
    on_attr: Callable[[AttrEvent], None] | None = None,
    check: Callable[[], None],
    should_yield: Callable[[float, float], bool],
    clock: Callable[[], float] = time.perf_counter,
) -> bool:
    """Walk until ``should_yield(walked_ms, skip_ms)`` is true at a check, or the walk ends;
    ``True`` while links remain.

    ``walked_ms`` is the time this step walked, excluding the restart skips ``skip_ms`` it paid
    (``clock`` in seconds). Raises what ``check()`` (or a callback) raises, as itself, after the
    h5py iteration returned (never through h5py's callback); :class:`FileChangedError` when the
    file changed on disk, the translated error when it is gone or closed. A state that raised is
    not stepped again. Never follows soft or external links, never reads a variable-length
    value; a group or link it cannot read, or a group deeper than :data:`MAX_DEPTH`, is counted in
    ``errors`` (3.3 #3)."""
    if state.done:
        return False
    check()
    step = _Step(
        handle,
        state,
        on_link=on_link,
        on_attr=on_attr,
        check=check,
        should_yield=should_yield,
        clock=clock,
    )
    state.last_skip_ms = 0.0
    try:
        step.run()
    finally:
        step.close()
    return not state.done


class _Step:
    """One :func:`walk_step`: the ids it opened, its units, clock and skips (private)."""

    __slots__ = (
        "a_event",
        "a_index",
        "a_obj",
        "a_yield",
        "check",
        "clock",
        "failure",
        "fid",
        "first",
        "frame",
        "gid",
        "handle",
        "ids",
        "next_check",
        "on_attr",
        "on_link",
        "resumed",
        "should_yield",
        "skip_s",
        "state",
        "t0",
        "t_call",
        "units",
        "values",
        "yielded",
    )

    def __init__(
        self,
        handle: FileHandle,
        state: WalkState,
        *,
        on_link: Callable[[LinkEvent], None],
        on_attr: Callable[[AttrEvent], None] | None,
        check: Callable[[], None],
        should_yield: Callable[[float, float], bool],
        clock: Callable[[], float],
    ) -> None:
        self.handle = handle
        self.state = state
        self.on_link = on_link
        self.on_attr = on_attr if state._attrs != "none" else None
        self.values = state._attrs == "values"
        self.check = check
        self.should_yield = should_yield
        self.clock = clock
        self.fid = handle.h5().id
        self.ids: list[Any] = [None] * len(state._frames)
        self.units = 0
        self.next_check = WALK_CHECK_UNITS
        self.t0 = clock()
        self.t_call = self.t0
        self.skip_s = 0.0
        self.first = False
        self.resumed = False
        self.yielded = False
        self.failure: BaseException | None = None
        self.frame: _Frame | None = None
        self.gid: Any = None
        self.a_obj: Any = None
        self.a_event: LinkEvent | None = None
        self.a_index = 0
        self.a_yield = False

    # -------------------------------------------------------------- plumbing
    def close(self) -> None:
        for gid in reversed(self.ids):
            _close(gid)
        self.ids = []
        self.frame = None
        self.gid = None
        self.a_obj = None

    def tick(self) -> bool:
        """One work unit; at the check cadence run ``check()`` and ask ``should_yield``."""
        self.units += 1
        return self.units >= self.next_check and self.checkpoint()

    def checkpoint(self) -> bool:
        """The check of :meth:`tick` (``link`` counts its unit inline: the per-link path)."""
        self.next_check = self.units + max(1, WALK_CHECK_UNITS)
        self.check()
        skip_ms = self.skip_s * 1000.0
        walked_ms = (self.clock() - self.t0) * 1000.0 - skip_ms
        return bool(self.should_yield(walked_ms, skip_ms))

    def add_skip(self, seconds: float, frame: _Frame) -> None:
        seconds = max(0.0, seconds)
        self.skip_s += seconds
        frame.skip_ms = seconds * 1000.0
        self.state.last_skip_ms = self.skip_s * 1000.0

    def raise_failure(self) -> None:
        if self.failure is not None:
            failure, self.failure = self.failure, None
            raise failure

    def object_error(self, exc: BaseException, path: Callable[[], str]) -> None:
        """A per-object failure: raised when the file is gone, closed or changed on disk,
        otherwise counted (with a sample) and the walk goes on."""
        handle = self.handle
        if _fatal(handle, self.fid):
            raise translate_hdf5_error(
                exc,
                path=path(),
                file_path=handle.path,
                alive=handle.alive,
                modified=_modified(handle),
            ) from exc
        if self.changed():
            raise FileChangedError(
                handle.path, where=path(), detail=describe_exception(exc)
            ) from exc
        _error(self.state, path, describe_exception(exc))

    def changed(self) -> bool:
        """The file changed on disk since it was opened (never for SWMR files)."""
        modified = _modified(self.handle)
        if modified is None:
            return False
        try:
            return bool(modified())
        except Exception:
            return False

    def current(self) -> _Frame:
        frame = self.frame
        if frame is None:
            raise RuntimeError("no frame is being iterated")
        return frame

    def child_path(self, name: str) -> str:
        base = frame_path(self.state)
        return ("" if base == "/" else base) + "/" + name

    def descend_due(self, frame: _Frame) -> bool:
        """Whether the frame's iteration must stop to walk its pending subgroups first."""
        n = len(frame.pending)
        if not n:
            return False
        state = self.state
        if state._low_memory:
            return True
        if frame.skip_ms <= SKIP_GROW_MS and n >= PENDING_GROUPS:
            return True
        return state.stack_bytes >= STACK_MAX_BYTES

    # -------------------------------------------------------------- frames
    def group(self, i: int) -> Any:
        """The open id of frame ``i`` (the top), opened by its full path when this step has not
        opened it; ``None`` when it cannot be opened (counted, the frame dropped)."""
        gid = self.ids[i]
        if gid is not None:
            return gid
        state = self.state
        frame = state._frames[i]
        path = frame_path(state, keep=False)
        try:
            gid = h5g.open(self.fid, path.encode("utf-8", "surrogateescape"))
        except Exception as exc:
            self.object_error(exc, lambda: path)
            self.pop()
            return None
        try:
            same = _objinfo(gid, b".")[1] == frame.address
        except Exception as exc:
            _close(gid)
            self.object_error(exc, lambda: path)
            self.pop()
            return None
        if not same:  # a name that HDF5 resolves differently by path ("." components)
            _close(gid)
            if self.changed():
                raise FileChangedError(self.handle.path, where=path, detail=_MOVED_TEXT)
            _error(state, lambda: path, _MOVED_TEXT)
            self.pop()
            return None
        self.ids[i] = gid
        return gid

    def push(self, name: str, address: int, gid: Any) -> None:
        state = self.state
        try:
            index = _link_index(gid)
        except Exception as exc:
            _close(gid)
            self.object_error(exc, lambda: self.child_path(name))
            return
        _drop_path(state)
        frame = _Frame(name, address, index)
        state._frames.append(frame)
        self.ids.append(gid)
        state._stack.add(address)
        state.groups += 1
        _stack_add(state, frame.nbytes)

    def pop(self) -> None:
        state = self.state
        frame = state._frames.pop()
        _close(self.ids.pop())
        state._stack.discard(frame.address)
        _drop_path(state)
        _stack_add(state, -(frame.nbytes + frame.pending_bytes + frame.resume_bytes))

    def descend(self, i: int, frame: _Frame) -> None:
        """Enter the frame's first pending subgroup (one work unit)."""
        state = self.state
        raw, address, _nlink = frame.pending.pop()
        if not frame.pending:
            frame.pending.reset()
            _stack_add(state, -frame.pending_bytes)
            frame.pending_bytes = 0
            frame.descending = False
        due = self.tick()
        if len(state._frames) >= MAX_DEPTH:
            _error(state, lambda: self.child_path(_decode(raw)), too_deep_text())
        else:
            gid = self.group(i)
            if gid is not None:
                try:
                    child = h5g.open(gid, raw)
                except Exception as exc:
                    self.object_error(exc, lambda: self.child_path(_decode(raw)))
                else:
                    self.push(_decode(raw), address, child)
        if due:
            self.yielded = True

    def set_resume(self, frame: _Frame, item: tuple[LinkEvent, bytes, int, int]) -> None:
        frame.attr_resume = item
        nbytes = _RESUME_BYTES + sys.getsizeof(item[0].name) + sys.getsizeof(item[1])
        frame.resume_bytes = nbytes
        _stack_add(self.state, nbytes)

    def clear_resume(self, frame: _Frame) -> tuple[LinkEvent, bytes, int, int] | None:
        item = frame.attr_resume
        frame.attr_resume = None
        _stack_add(self.state, -frame.resume_bytes)
        frame.resume_bytes = 0
        return item

    # -------------------------------------------------------------- the loop
    def run(self) -> None:
        state = self.state
        frames = state._frames
        while not state.done:
            if not frames:
                state.done = True
                return
            i = len(frames) - 1
            frame = frames[i]
            if frame.attr_resume is not None:
                if self.resume_attrs(i, frame):
                    return
                continue
            if not frame.ended and not frame.descending:
                gid = self.group(i)
                if gid is None:
                    continue
                self.iterate(frame, gid)
                if self.yielded:
                    return
                continue
            if frame.pending:
                self.descend(i, frame)
                if self.yielded:
                    return
                continue
            self.pop()

    def iterate(self, frame: _Frame, gid: Any) -> None:
        """Iterate the frame's group from ``next`` until a stop (pending full, the stack cap, a
        yield, the visited or memory stop) or its end; the restart skip is measured."""
        start = frame.next
        self.frame = frame
        self.gid = gid
        self.first = True
        self.resumed = start > 0
        self.t_call = self.clock()
        ended = False
        index = start
        try:
            ret, index = gid.links.iterate(
                self.visit, idx_type=frame.index_type, order=_ITER_NATIVE, idx=start, info=True
            )
            ended = ret is None
        except Exception as exc:
            if self.failure is None:
                ended = True
                index = start
                if not any(m in _message(exc).lower() for m in _PAST_END_MARKERS):
                    self.object_error(exc, lambda: frame_path(self.state))
        if self.first and self.resumed:  # no callback: the whole call was the skip
            self.add_skip(self.clock() - self.t_call, frame)
        self.raise_failure()
        frame.next = int(index)
        frame.ended = frame.ended or ended

    def visit(self, raw: bytes, linfo: Any) -> int | None:
        """``H5Literate`` callback: nothing may escape into h5py (it would come back as a
        ``SystemError``); a failure stops the iteration and is raised after it."""
        try:
            if self.first:
                self.first = False
                if self.resumed:
                    self.add_skip(self.clock() - self.t_call, self.current())
            # h5py hands the name as ``bytes`` (no copy needed)
            return 1 if self.link(raw if type(raw) is bytes else bytes(raw), linfo.type) else None
        except BaseException as exc:
            self.failure = exc
            return 1

    def link(self, raw: bytes, ltype: int) -> bool:
        """One link: its event, its pending entry or attribute pass; True stops the iteration.

        The per-link path of the walk (measured on wide_group's ``/wide``: 3.1-3.2 µs per
        old-style link, 2.1 µs of them in HDF5 and 0.46 µs the LinkEvent): written without
        helper calls where one would cost a measurable share."""
        state = self.state
        frame = self.frame
        if frame is None:
            raise RuntimeError("no frame is being iterated")
        name = raw.decode("utf-8", "surrogateescape")  # as nodeinfo._decode
        cycle: _Cycle | None = None
        address = -1
        nlink = 0
        enter = False
        search_attrs = False
        if ltype == _LINK_HARD:
            try:
                otype, address, nlink = _objinfo(self.gid, raw)
            except Exception as exc:
                kind = ENTRY_UNKNOWN
                address, nlink = -1, 0
                self.object_error(exc, lambda: self.child_path(name))
            else:
                kind = _ENTRY_OF_OBJECT.get(otype, ENTRY_UNKNOWN)
                if kind == ENTRY_GROUP:
                    if address in state._stack:
                        cycle = "ancestor"
                    elif address in state._visited:
                        cycle = "repeat"
                    else:
                        enter = True
                        search_attrs = self.on_attr is not None
                        if nlink > 1 and not self.record(address):
                            return True
                elif kind != ENTRY_UNKNOWN and self.on_attr is not None:
                    if nlink <= 1:
                        search_attrs = True
                    elif address not in state._visited:
                        if not self.record(address):
                            return True
                        search_attrs = True
        elif ltype == _LINK_SOFT:
            kind = ENTRY_SOFT
        elif ltype == _LINK_EXTERNAL:
            kind = ENTRY_EXTERNAL
        else:
            kind = ENTRY_USER
        event = LinkEvent(name, kind, len(state._frames) - 1, address, nlink, cycle)
        state.links += 1
        if kind in _OBJECT_KINDS:
            state.objects += 1
        self.on_link(event)
        if enter:
            if not frame.pending:
                frame.pending_bytes += PENDING_LIST_BYTES
                _stack_add(state, PENDING_LIST_BYTES)
            frame.pending.add(raw, address, nlink)
            nbytes = pending_entry_bytes(len(raw))
            frame.pending_bytes += nbytes
            _stack_add(state, nbytes)
        self.units += 1  # tick(), inline
        due = self.units >= self.next_check and self.checkpoint()
        if search_attrs:
            if due:  # the attribute pass runs first thing in the next step
                self.set_resume(frame, (event, raw, kind, 0))
                self.yielded = True
                return True
            if self.attrs_of(event, raw, kind, 0):
                self.yielded = True
                return True
        if state.done:
            return True
        pending = frame.pending
        if pending.head < len(pending.ends) and self.descend_due(frame):  # a non-empty list
            frame.descending = True
        if due:
            self.yielded = True
            return True
        return frame.descending

    def record(self, address: int) -> bool:
        """Record a multiply-linked address; False (the walk stopped) when the set is full."""
        state = self.state
        if len(state._visited) >= VISITED_MAX:
            state.stopped = "visited"
            state.done = True
            return False
        state._visited.add(address)
        _extra_add(state, ADDRESS_BYTES)
        return not state.done

    # -------------------------------------------------------------- attributes
    def resume_attrs(self, i: int, frame: _Frame) -> bool:
        """Finish (or, at the root, start) an interrupted attribute pass; True when it yielded
        again."""
        if self.on_attr is None:
            self.clear_resume(frame)
            return False
        gid = self.group(i)
        if gid is None:
            return False
        item = self.clear_resume(frame)
        if item is None:
            return False
        event, raw, kind, start = item
        self.frame = frame
        self.gid = gid
        if self.attrs_of(event, raw, kind, start):
            self.yielded = True
            return True
        if not self.state.done and self.descend_due(frame):
            frame.descending = True
        return False

    def attrs_of(self, event: LinkEvent, raw: bytes, kind: int, start: int) -> bool:
        """The attribute pass of the object ``event`` reaches (``raw`` relative to the current
        group; empty for the walk's root), from attribute ``start``; True when a yield
        interrupted it (its resume point is kept in the frame)."""
        frame = self.current()
        state = self.state
        try:
            if not raw:
                obj = self.gid
            elif kind == ENTRY_GROUP:
                obj = h5g.open(self.gid, raw)
            elif kind == ENTRY_DATASET:
                obj = _open_dataset(self.gid, raw)
            else:
                obj = h5t.open(self.gid, raw)
        except Exception as exc:
            self.object_error(exc, lambda: event_path(state, event))
            return False
        try:
            self.a_obj = obj
            self.a_event = event
            self.a_index = start
            self.a_yield = False
            if start < ATTRS_PER_OBJECT:
                try:
                    h5a.iterate(
                        obj,
                        self.attr_visit,
                        index=start,
                        index_type=h5.INDEX_NAME,
                        order=h5.ITER_INC,
                    )
                except Exception as exc:
                    if self.failure is None:
                        message = _message(exc).lower()
                        if _PREFIX_MISMATCH in message:
                            self.attrs_by_index(obj, event)
                        elif not any(m in message for m in _PAST_END_MARKERS):
                            self.object_error(exc, lambda: event_path(state, event))
                self.raise_failure()
        finally:
            self.a_obj = None
            self.a_event = None
            if raw:
                _close(obj)
        if not self.a_yield:
            return False
        if self.a_index < ATTRS_PER_OBJECT:
            self.set_resume(frame, (event, raw, kind, self.a_index))
        return True

    def attrs_by_index(self, obj: Any, event: LinkEvent) -> None:
        """The attribute pass by index: ``H5Aiterate`` reopens the object with default access
        properties, which HDF5 refuses for a dataset open with the ``${ORIGIN}`` external-file
        prefix (nodeinfo's ``_attr_names``). An attribute that cannot be counted, opened or
        named ends the pass as a damaged object (counted in ``errors``, 3.3 #3), as a failing
        ``H5Aiterate`` does; what ``check()`` or ``on_attr`` raise passes through."""
        state = self.state
        try:
            count = min(int(h5a.get_num_attrs(obj)), ATTRS_PER_OBJECT)
        except Exception as exc:
            self.object_error(exc, lambda: event_path(state, event))
            return
        while self.a_index < count and not self.a_yield:
            try:
                aid = h5a.open(obj, index=self.a_index, index_type=h5.INDEX_NAME, order=h5.ITER_INC)
            except Exception as exc:
                self.object_error(exc, lambda: event_path(state, event))
                return
            try:
                try:
                    raw = bytes(aid.name)
                except Exception as exc:
                    self.object_error(exc, lambda: event_path(state, event))
                    return
                self.attr_one(raw, aid)
            finally:
                _close(aid)

    def attr_visit(self, raw: bytes) -> int | None:
        """``H5Aiterate`` callback (the return-1 pattern of :meth:`visit`)."""
        try:
            self.attr_one(bytes(raw), None)
            return 1 if self.a_yield or self.a_index >= ATTRS_PER_OBJECT else None
        except BaseException as exc:
            self.failure = exc
            return 1

    def attr_one(self, raw: bytes, aid: Any) -> None:
        """One attribute (one work unit): its event, its value in values mode."""
        event = self.a_event
        on_attr = self.on_attr
        if event is None or on_attr is None:
            raise RuntimeError("an attribute pass needs its event and on_attr")
        self.a_index += 1
        text = self.attr_text(raw, aid) if self.values else None
        on_attr(AttrEvent(event, _decode(raw), text))
        if self.tick():
            self.a_yield = True

    def attr_text(self, raw: bytes, aid: Any) -> str | None:
        """The attribute's fixed-length string value, or ``None`` (not such a value, or
        unreadable: a value that cannot be read is not matched)."""
        own = aid is None
        try:
            if own:
                aid = h5a.open(self.a_obj, raw)
            return _fixed_text(aid)
        except Exception as exc:
            if _fatal(self.handle, self.fid):
                raise translate_hdf5_error(
                    exc, path=self.state.root, file_path=self.handle.path, alive=self.handle.alive
                ) from exc
            return None
        finally:
            if own and aid is not None:
                _close(aid)

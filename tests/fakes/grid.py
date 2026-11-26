"""``FakeGrid``: a :class:`~tinyh5.services.ports.GridPort` with the result signals of
``GridService`` (M3 contract 4.3), for UI tests without the I/O thread or the worker.

Every payload is built the way ``grid_jobs`` builds it, with core and Qt-free services calls on
the UI thread: NodeInfos from a core :class:`~tinyh5.core.slicer.Slicer`, column specs from
``colspec.column_specs``, geometry from ``TileGeometry.for_dataset``; tiles are read by that
Slicer (through their read box, cut and copied when the box is larger), transposed when the row
dimension comes after the column dimension and post-processed as contract 3.4 says
(variable-length strings cut at :data:`TILE_TEXT_BYTES`, sequences at :data:`TILE_SEQ_ITEMS`
elements with their full lengths in ``lengths``, references resolved into ``RefCell`` records
and replaced by ``None``, the tile's bytes measured and its ``read_scratch`` lease resized to
them). Conventions, reference paths and popover texts are read with the same core calls as
``tests.fakes.worker.FakeWorker``.

Files: a ``file_id`` is resolved through :meth:`FakeGrid.add_file` or, when a ``browse`` port is
given, ``browse.file_path(file_id)`` (the fake also follows the port's ``fileClosed``,
``fileRefreshed`` and ``fileStateChanged`` signals, as GridService does). Synthetic datasets
(:meth:`FakeGrid.add_synthetic`) need no file: their NodeInfo is built from a dtype and a
shape, and their values come from a function of the selection (by default the C-order linear
index of each element, cast to the dtype with wraparound: ``row * ncols + col`` for a matrix),
so a 10^10 × 10^6 int32 or int8 matrix costs nothing to "store".

Delivery: after ``delay_ms`` through a ``QTimer`` single shot (``0`` still waits for the event
loop; ``None`` emits synchronously inside the call), per operation in ``op_delays``; with
``paused`` set results wait until :meth:`FakeGrid.deliver` (or :meth:`FakeGrid.resume`).
Results are computed when they are delivered, as on the I/O thread: a request whose view
generation moved on (``bump``), whose key a newer request took over, or whose file was closed
is dropped without reading. ``tiles_per_delivery`` splits a tile request into partial
deliveries (``GridTiles.final`` False until the last), as ``job_grid_tiles`` does after 20 ms.

Operation names (log, ``op_delays`` and :meth:`FakeGrid.fail`): ``open``, ``tiles`` (the
whole request fails: ``failed(op="tiles")``), ``tile`` (one tile: a ``TileFailure``; ``match``
gets its ``TileKey``), ``conventions`` (every value ``None`` with the error's kind), ``locate``
(the batch is sent once more, then its addresses are cached as not found), ``cell`` and
``copy``. Every GridPort call is logged in :attr:`FakeGrid.requests`; LOCATE batches as they are
"sent to the worker" in :attr:`FakeGrid.locate_batches`; every tile read in
:attr:`FakeGrid.tiles_read`.

Semantics shared with ``GridService`` (contract 3.3, 3.5, 4.3): ``open`` and ``bump`` change
the view's generation, and open, tile, convention and popover results of an older generation
are dropped; a copy is not (one copy per view; a new one replaces the old without a signal).
``cancel_cell`` / ``cancel_copy`` end what they stop with ``failed`` carrying
:data:`CANCELLED` (kind ``"Cancelled"``). ``read_cell`` logs its route (``"io"`` up to
:data:`CELL_TEXT_IO_MAX` stored bytes, else ``"worker"``) and reserves the popover text's
``attr_text_nbytes`` in ``decoded_strings`` (``CellValue.lease``); a copy grows a borrowed
``decoded_strings`` lease line by line (``CopyText.lease``). With the worker unavailable
(:meth:`FakeGrid.set_worker_available`) conventions are answered at once with every value
``None`` and the error ``"WorkerUnavailable"``, worker-routed popovers fail with it and nothing
is located. The address -> path cache is an LRU of :data:`ADDR_CACHE_ENTRIES` per file charged
to ``decoded_strings``; addresses LOCATE did not find are remembered per file until it is closed
or refreshed. With a ``tasks`` registry, a copy and a tile request with ``task_label`` register
a task (shown after 300 ms) as GridService does. Differences: everything runs on the UI thread,
a failed LOCATE batch is sent again at once (the service waits for the worker to respawn), and
the per-attribute errors of a successful CONVENTIONS reply are the worker's messages.

Usage::

    grid = FakeGrid(budget, delay_ms=None)  # synchronous
    grid.add_file(1, fixtures.path("zoo", "zoo.h5"))
    grid.opened.connect(on_opened)
    gen = grid.open(("grid", 0), 1, "/dtypes/int32")
    grid.add_synthetic(2, "/m", "int32", (10**10, 10**6), chunks=(1024, 1024))
    grid.fail("tile", match=lambda key: key.tr == 3)

Thread: UI only, like ``GridService``.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import math
import posixpath
import sys
import time
import weakref
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.worker import (
    ATTR_TEXT_MAX,
    LOCATE_ADDRS_MAX,
    WORKER_UNAVAILABLE,
    cell_text,
    read_conventions,
)
from tinyh5.core.budget import DECODED_STRINGS, READ_SCRATCH, BudgetLease, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo, describe_dtype
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import (
    Layout,
    NodeInfo,
    NodeKind,
    ObjectAddress,
    list_attrs,
    normalize_path,
)
from tinyh5.core.refs import RefCell, locate_addresses, resolve_refs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import KiB, MiB, measure_graph_bytes, measure_object_bytes
from tinyh5.services.cells import copy_texts, tsv_field
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    ColumnSpec,
    column_specs,
    convention_names,
)
from tinyh5.services.describe import format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    Conventions,
    CopyProgress,
    CopyRequest,
    CopyText,
    GridFailed,
    GridOpened,
    GridTile,
    GridTiles,
    LocatedAddrs,
    ScaleSpec,
    TileFailure,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    SEED_ROWS,
    TILE_ROWS_1D,
    SliceSpec,
    TileGeometry,
    TileKey,
)
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.requests import Generations, Priority, ViewKey
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.timefmt import PHANTOM_SCALE_PREFIX

__all__ = [
    "ADDR_CACHE_ENTRIES",
    "CANCELLED",
    "CELL_TEXT_IO_MAX",
    "CONVENTION_VALUE_LIMIT",
    "COPY_MAX_CELLS",
    "COPY_TEXT_MAX_CHARS",
    "DISCARDED",
    "TILE_SEQ_ITEMS",
    "TILE_TEXT_BYTES",
    "FakeGrid",
    "FakeGridOp",
    "FakeGridRequest",
    "convention_attrs",
    "linear_values",
    "synthetic_info",
]

#: Under ``tinyh5`` on purpose: the autouse fixture of tests/conftest.py fails a test when a
#: ``tinyh5.*`` logger records an ERROR, so a consumer slot that raises while the fake
#: delivers a result (or a bug in the fake) fails the test instead of being swallowed.
log = logging.getLogger("tinyh5.fakes.grid")

# The values of contract 4.2.7 (``grid_jobs``) and 4.3 (``grid_service``).
#: Popover texts of values up to this many stored bytes are read "on the I/O thread".
CELL_TEXT_IO_MAX: Final = 64 * KiB
#: Variable-length strings longer than this many bytes are cut in tiles.
TILE_TEXT_BYTES: Final = 4_096
#: Variable-length sequences longer than this many elements are cut in tiles.
TILE_SEQ_ITEMS: Final = 256
#: Fixed-size convention attributes are read up to this many bytes each.
CONVENTION_VALUE_LIMIT: Final = 4_096
#: Copy refuses more cells than this (the merged spans of the selection).
COPY_MAX_CELLS: Final = 100_000
#: Copy refuses more characters than this.
COPY_TEXT_MAX_CHARS: Final = 16_000_000
#: Address -> path entries kept per file.
ADDR_CACHE_ENTRIES: Final = 10_000
#: Bytes charged per address -> path entry on top of the path string (3.6).
_ADDR_ENTRY_OVERHEAD: Final = 64
#: The error of a popover read or copy stopped by ``cancel_cell`` / ``cancel_copy``.
CANCELLED: Final = plain_error("Cancelled", "The request was cancelled.")
#: The tiles of a long read whose task's "Discard Result" bumped the view (``GridService``'s).
DISCARDED: Final = plain_error(
    "Discarded",
    "The read was discarded before it finished.",
    hint="Retry reads these values again.",
)
_TOO_MANY_CHARS: Final = (
    "The selected cells hold more than 16,000,000 characters of text. Copy fewer cells."
)
_REF_KINDS: Final = frozenset({"object_ref", "region_ref"})
#: Synthetic datasets' object addresses start here (any positive numbers would do).
_SYNTHETIC_ADDR_BASE: Final = 1 << 40

#: Operations of the request log, ``op_delays`` and :meth:`FakeGrid.fail`.
type FakeGridOp = Literal["open", "tiles", "tile", "conventions", "locate", "cell", "copy"]
type _Selection = tuple[int | slice, ...]
type ValuesFn = Callable[[_Selection], np.ndarray[Any, Any]]


# ---------------------------------------------------------------------------------- helpers
def synthetic_info(
    path: str,
    dtype: str | np.dtype[Any],
    shape: tuple[int, ...] | None,
    *,
    chunks: tuple[int, ...] | None = None,
    addr: int = _SYNTHETIC_ADDR_BASE,
) -> NodeInfo:
    """A core-like NodeInfo of a dataset that exists nowhere (``shape`` None: null
    dataspace); chunked when ``chunks`` is given, else contiguous."""
    norm = normalize_path(path)
    dinfo = describe_dtype(np.dtype(dtype))
    grid = None
    if chunks is not None and shape is not None:
        grid = math.prod(-(-n // c) for n, c in zip(shape, chunks, strict=True))
    return NodeInfo(
        norm,
        posixpath.basename(norm) or "/",
        NodeKind.DATASET,
        address=ObjectAddress(1, addr),
        shape=None if shape is None else tuple(int(s) for s in shape),
        maxshape=None if shape is None else tuple(int(s) for s in shape),
        is_empty=shape is None,
        dtype_info=dinfo,
        layout=Layout.CHUNKED if chunks else Layout.CONTIGUOUS,
        chunks=None if chunks is None else tuple(int(c) for c in chunks),
        storage_bytes=0,
        chunk_grid=grid,
    )


def linear_values(
    shape: tuple[int, ...], dtype: np.dtype[Any], selection: _Selection
) -> np.ndarray[Any, Any]:
    """The default values of a synthetic dataset: each element's C-order linear index (modulo
    2**64), cast to ``dtype`` with wraparound (ints), times 0.25 (floats), its parity (bool), or
    ``index + 0.5j * index`` (complex). ``selection`` holds one int or ``slice(start, stop)``
    per dimension; the result has the shape plain NumPy indexing would give."""
    mults: list[int] = []
    m = 1
    for extent in reversed(shape):
        mults.append(m)
        m *= max(1, extent)
    mults.reverse()
    # The int dimensions' part in Python ints, then one outer sum per slice (array arithmetic
    # wraps modulo 2**64 silently; NumPy scalar arithmetic would warn).
    const = sum(
        item * mult
        for item, mult in zip(selection, mults, strict=True)
        if not isinstance(item, slice)
    )
    linear: np.ndarray[Any, Any] = np.full((), const % (1 << 64), dtype=np.uint64)
    for item, mult in zip(selection, mults, strict=True):
        if isinstance(item, slice):
            idx = np.arange(item.start, item.stop, dtype=np.uint64)
            linear = np.add.outer(linear, idx * np.uint64(mult % (1 << 64)))
    kind = dtype.kind
    if kind in "iu":
        return linear.astype(dtype)
    if kind == "b":
        return (linear % np.uint64(2)).astype(bool)
    if kind == "f":
        return (linear.astype(np.float64) * 0.25).astype(dtype)
    if kind == "c":
        real = linear.astype(np.float64)
        return (real + 0.5j * real).astype(dtype)
    raise TypeError(f"no default values for a synthetic {dtype} dataset: pass values=")


def convention_attrs(
    handle: LocalH5File, path: str, info: NodeInfo
) -> tuple[dict[str, object], frozenset[str]]:
    """``(fixed values, variable-length names)`` of the convention attributes of ``path``
    (``colspec.convention_names``), listed without reading variable-length data (contract
    4.2.7's ``convention_attrs``): fixed-size values of at most :data:`CONVENTION_VALUE_LIMIT`
    bytes are returned, variable-length ones are left to ``WOp.CONVENTIONS``. Attributes that
    cannot be read are left out."""
    listing = list_attrs(handle, path, value_limit=CONVENTION_VALUE_LIMIT, read_vlen=False)
    wanted = convention_names(info, (a.name for a in listing))
    fixed: dict[str, object] = {}
    vlen: set[str] = set()
    for attr in listing:
        if attr.name not in wanted or attr.error is not None:
            continue
        holds_vlen = attr.dtype is not None and (attr.dtype.has_vlen or attr.dtype.is_object)
        if holds_vlen and attr.truncated:
            vlen.add(attr.name)
        elif not attr.truncated and attr.value is not None:
            fixed[attr.name] = attr.value
    return fixed, frozenset(vlen)


def _is_record(dt: DtypeInfo | None) -> bool:
    return dt is not None and dt.hdf5_class == "compound" and not dt.is_complex


def _holds_objects(dt: DtypeInfo | None) -> bool:
    if dt is None:
        return False
    if dt.is_object or dt.has_vlen or dt.has_refs:
        return True
    return dt.read_dtype is not None and bool(dt.read_dtype.hasobject)


def _merge(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _columns_of(
    data: np.ndarray[Any, Any], kind: str, leaves: tuple[tuple[str, ...], ...]
) -> list[np.ndarray[Any, Any]]:
    """Views of a tile's local columns (writes go to ``data``)."""
    base = data[np.newaxis] if kind == "scalar" else data
    if leaves:
        out = []
        for names in leaves:
            view = base
            for name in names:
                view = view[name]
            out.append(view)
        return out
    if kind == "matrix":
        return [base[:, i] for i in range(base.shape[1])]
    return [base]


def _clip(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any] | None:
    """Cut long strings and sequences of an object column in place (3.4); the full lengths
    (-1 where nothing was cut), or ``None`` when nothing was."""
    lengths: np.ndarray[Any, Any] | None = None
    flat = values.reshape(-1) if values.ndim != 1 else values
    for i in range(flat.shape[0]):
        value = flat[i]
        full = -1
        if isinstance(value, (bytes, str)) and len(value) > TILE_TEXT_BYTES:
            full = len(value)
            flat[i] = value[:TILE_TEXT_BYTES]
        elif isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] > TILE_SEQ_ITEMS:
            full = int(value.shape[0])
            flat[i] = value[:TILE_SEQ_ITEMS].copy()
        if full >= 0:
            if lengths is None:
                lengths = np.full(flat.shape[0], -1, dtype=np.int64)
            lengths[i] = full
    return lengths


# ---------------------------------------------------------------------------------- records
@dataclass
class FakeGridRequest:
    op: str  #: the GridPort method name
    args: dict[str, Any]


@dataclass
class _Failure:
    op: str
    error: ErrorInfo
    times: int
    match: Callable[[Any], bool] | None


@dataclass(eq=False)
class _Scheduled:
    op: str
    fn: Callable[[], None]
    file_id: int | None
    view: ViewKey | None
    key: Hashable | None
    on_drop: Callable[[], None] | None = None
    dropped: bool = False


@dataclass
class _Synthetic:
    info: NodeInfo
    values: ValuesFn
    attrs: dict[str, object]


@dataclass(eq=False)
class _File:
    file_id: int
    path: str | None  #: None: synthetic datasets only
    handle: LocalH5File | None = None
    synthetic: dict[str, _Synthetic] = field(default_factory=dict)
    root_attrs: dict[str, object] | None = None
    specs: dict[str, tuple[ColumnSpec, ...]] = field(default_factory=dict)
    #: address -> path (LRU) and its lease in ``decoded_strings``
    paths: collections.OrderedDict[int, str] = field(default_factory=collections.OrderedDict)
    path_bytes: dict[int, int] = field(default_factory=dict)
    path_lease: BudgetLease | None = None
    missing: set[int] = field(default_factory=set)
    queue: list[int] = field(default_factory=list)
    inflight: tuple[int, ...] = ()
    retried: set[int] = field(default_factory=set)


@dataclass
class _Read:
    array: np.ndarray[Any, Any]
    lease: BudgetLease
    cache_hits: int = 0
    fill_blocks: int = 0
    plan_blocks: int = 1
    warnings: tuple[str, ...] = ()


@dataclass(eq=False)
class _Copy:
    request: CopyRequest
    rec: _File
    spans: list[tuple[int, int]]  #: merged row spans
    visual: list[int]  #: visual column of each copied column
    rows_total: int
    chunk_rows: int
    lease: BudgetLease
    task_id: int | None
    parts: list[str] = field(default_factory=list)
    chars: int = 0
    rows_done: int = 0
    span: int = 0  #: index into ``spans``
    row: int = -1  #: next row to copy (-1: the start of the current span)


class _Injected(Exception):
    def __init__(self, error: ErrorInfo) -> None:
        super().__init__(error.user_message)
        self.error = error


# ---------------------------------------------------------------------------------- FakeGrid
class FakeGrid(QObject):
    """GridPort fake with GridService's signals (each a ``Signal(object)``): ``opened``
    (``GridOpened``), ``tilesReady`` (``GridTiles``, partial and final), ``conventionsReady``
    (``Conventions``), ``pathsReady`` (``LocatedAddrs``), ``cellReady`` (``CellValue``),
    ``copyProgress`` (``CopyProgress``), ``copyReady`` (``CopyText``), ``rowLabelsReady``
    (``RowLabels``, Milestone 5b 3.6.5: the fake never emits it; a test emits it to drive a
    consumer) and ``failed`` (``GridFailed``). Thread: UI."""

    opened = Signal(object)
    tilesReady = Signal(object)  # noqa: N815
    conventionsReady = Signal(object)  # noqa: N815
    rowLabelsReady = Signal(object)  # noqa: N815
    pathsReady = Signal(object)  # noqa: N815
    cellReady = Signal(object)  # noqa: N815
    copyProgress = Signal(object)  # noqa: N815
    copyReady = Signal(object)  # noqa: N815
    failed = Signal(object)

    def __init__(
        self,
        budget: MemoryBudget | None = None,
        *,
        browse: object | None = None,
        tasks: TaskRegistry | None = None,
        delay_ms: int | None = 0,
        tiles_per_delivery: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.browse = browse
        self.tasks = tasks
        #: Default delay of every result; ``None`` emits synchronously inside the call.
        self.delay_ms = delay_ms
        #: Per-operation delays (``FakeGridOp`` names), overriding ``delay_ms``.
        self.op_delays: dict[str, int | None] = {}
        #: Tiles per ``tilesReady`` (``None``: one final delivery per request).
        self.tiles_per_delivery = tiles_per_delivery
        #: While True results wait for :meth:`deliver` / :meth:`resume`.
        self.paused = False
        #: Every GridPort call, in order.
        self.requests: list[FakeGridRequest] = []
        #: ``(file_id, addresses)`` of every LOCATE batch sent to the "worker".
        self.locate_batches: list[tuple[int, tuple[int, ...]]] = []
        #: Keys of every tile read, in order.
        self.tiles_read: list[TileKey] = []
        self._worker_available = True
        self._gens = Generations()
        self._files: dict[int, _File] = {}
        self._failures: list[_Failure] = []
        self._scheduled: list[_Scheduled] = []
        self._view_file: dict[ViewKey, int] = {}
        self._tile_tasks: dict[Hashable, tuple[ViewKey, int]] = {}
        #: The request that owns each tile key (a newer request with the key takes it over).
        self._tile_owner: dict[Hashable, object] = {}
        self._cells: dict[ViewKey, tuple[_Scheduled, CellRequest]] = {}
        self._copies: dict[ViewKey, tuple[_Scheduled | None, _Copy]] = {}
        self._slicer: Slicer | None = None
        self._closed = False
        if browse is not None:
            for name, slot in (
                ("fileClosed", self._on_file_closed),
                ("fileRefreshed", self._on_file_refreshed),
                ("fileStateChanged", self._on_file_state),
            ):
                signal = getattr(browse, name, None)
                if signal is not None:
                    signal.connect(slot)

    # ------------------------------------------------------------------ configuration
    @property
    def slicer(self) -> Slicer:
        """The fake's Slicer (its NodeInfo cache charges ``decoded_strings``, 3.6)."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        return self._slicer

    def add_file(self, file_id: int, path: str | Path) -> None:
        """Serve ``file_id`` from the HDF5 file at ``path``."""
        rec = self._files.get(file_id)
        if rec is not None and rec.path is not None and rec.path != str(path):
            self.file_closed(file_id)  # another file under this id: the old one is closed
            rec = self._files.get(file_id)
        if rec is None:
            self._files[file_id] = _File(file_id, str(path))
        else:
            rec.path = str(path)

    def add_synthetic(
        self,
        file_id: int,
        path: str,
        dtype: str | np.dtype[Any],
        shape: tuple[int, ...] | None,
        *,
        chunks: tuple[int, ...] | None = None,
        values: ValuesFn | None = None,
        attrs: Mapping[str, object] | None = None,
    ) -> NodeInfo:
        """Serve a dataset that exists nowhere at ``path`` of ``file_id``: its NodeInfo comes
        from ``dtype``, ``shape`` and ``chunks`` (:func:`synthetic_info`), its values from
        ``values(selection)`` (default :func:`linear_values`; ``selection`` holds one int or
        ``slice(start, stop)`` per dimension), its fixed-size convention attributes from
        ``attrs``. Returns the NodeInfo."""
        rec = self._files.get(file_id)
        if rec is None:
            rec = self._files[file_id] = _File(file_id, None)
        addr = _SYNTHETIC_ADDR_BASE + 64 * (len(rec.synthetic) + 1)
        info = synthetic_info(path, dtype, shape, chunks=chunks, addr=addr)
        np_dtype = np.dtype(dtype)
        fn: ValuesFn
        if values is not None:
            fn = values
        else:
            if np_dtype.kind not in "biufc":
                raise TypeError(f"no default values for a synthetic {np_dtype} dataset")
            full = info.shape or ()

            def fn(selection: _Selection) -> np.ndarray[Any, Any]:
                return linear_values(full, np_dtype, selection)

        rec.synthetic[info.path] = _Synthetic(info, fn, dict(attrs or {}))
        rec.specs.pop(info.path, None)
        return info

    def fail(
        self,
        op: FakeGridOp,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[Any], bool] | None = None,
    ) -> None:
        """The next ``times`` operations ``op`` for which ``match`` returns True fail with
        ``error`` (default: a CorruptFileError record). ``match`` gets the path (open), the
        ``TileRequest`` (tiles), the ``TileKey`` (tile), the ``pending`` pairs (conventions),
        the address batch (locate), the ``CellRequest`` (cell) or the ``CopyRequest`` (copy)."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeGrid).",
                hint="Other objects in the file may still be readable.",
                detail="injected failure",
            )
        self._failures.append(_Failure(op, error, times, match))

    def set_worker_available(self, available: bool) -> None:
        """Degraded mode (``False``): conventions answer at once with ``WorkerUnavailable``,
        popovers of large values fail with it, nothing is located."""
        self._worker_available = bool(available)

    def calls(self, op: str) -> list[FakeGridRequest]:
        """Logged calls of the GridPort method ``op``."""
        return [r for r in self.requests if r.op == op]

    @property
    def pending(self) -> int:
        """Results scheduled but not delivered yet."""
        return sum(1 for s in self._scheduled if not s.dropped)

    def deliver(self, max_items: int | None = None) -> int:
        """Deliver scheduled results now, oldest first (also while ``paused``); returns how
        many ran. Continuations they schedule are delivered too."""
        ran = 0
        while self._scheduled and (max_items is None or ran < max_items):
            item = self._scheduled.pop(0)
            if item.dropped:
                continue
            self._safe(item.fn)
            ran += 1
        return ran

    def resume(self) -> int:
        """``paused = False`` and deliver what waited."""
        self.paused = False
        return self.deliver()

    def generation(self, view: ViewKey) -> int:
        """The current generation of ``view``."""
        return self._gens.current(view)

    def file_closed(self, file_id: int) -> None:
        """What GridService does on ``fileClosed``: bump every view of the file, drop its
        results, its address cache and its handle."""
        self._forget_file(file_id, closed=True)

    def file_changed(self, file_id: int) -> None:
        """What GridService does on ``fileRefreshed`` and ``fileStateChanged`` (changed or
        gone): bump every view of the file and drop its results and caches; the file is read
        again on next use."""
        self._forget_file(file_id, closed=False)

    def close(self) -> None:
        """End of test: drop scheduled results, release what is held, close handles."""
        if self._closed:
            return
        self._closed = True
        for item in list(self._scheduled):
            self._drop(item)
        self._scheduled.clear()
        for _, job in list(self._copies.values()):
            self._end_copy(job, emit=None)
        self._cells.clear()
        for key in list(self._tile_tasks):
            self._finish_tile_task(key)
        self._tile_owner.clear()
        for rec in list(self._files.values()):
            self._close_rec(rec)
        self._files.clear()
        if self._slicer is not None:
            self._slicer.close()
            self._slicer = None

    def shutdown(self) -> None:
        """``GridService.shutdown``: same as :meth:`close`."""
        self.close()

    # ------------------------------------------------------------------ GridPort
    def bump(self, view: ViewKey) -> int:
        gen = self._gens.bump(view)
        self._log("bump", view=view, gen=gen)
        self._drop_view(view, ("open", "tiles"))
        return gen

    def open(self, view: ViewKey, file_id: int, path: str) -> int:
        gen = self._gens.bump(view)
        self._drop_view(view, ("open", "tiles"))
        self._view_file[view] = file_id
        self._log("open", view=view, file_id=file_id, path=path, gen=gen)
        self._later(
            "open",
            lambda: self._open_done(view, gen, file_id, path),
            file_id=file_id,
            view=view,
            key=("grid-open", view),
        )
        return gen

    def request_tiles(
        self,
        request: TileRequest,
        *,
        priority: Priority,
        key: Hashable,
        task_label: str | None = None,
    ) -> None:
        self._log("request_tiles", request=request, priority=priority, key=key, label=task_label)
        view = request.view
        self._view_file[view] = request.file_id
        keys = list(request.keys)
        token = object()
        item = self._later(  # drops the older request of ``key`` (and finishes its task)
            "tiles",
            lambda: self._tiles_step(request, key, token, keys, first=True),
            file_id=request.file_id,
            view=view,
            key=key,
            defer=True,
        )
        self._finish_tile_task(key)
        self._tile_owner[key] = token
        if task_label is not None and self.tasks is not None:
            # "Discard Result" bumps the view: the running read cannot be stopped (4.6). As
            # GridService does, its tiles are then reported failed with DISCARDED at the
            # generation they were requested under, so the view's owner takes a new one.
            def discard() -> None:
                self.bump(view)
                failure = GridFailed(
                    view, request.gen, request.file_id, request.path, "tiles", DISCARDED
                )
                self._later(
                    "tiles", lambda: self.failed.emit(failure), file_id=request.file_id, view=None
                )

            task_id = self.tasks.add(task_label, discard, show_after_ms=300)
            self._tile_tasks[key] = (view, task_id)
        self._start(item)

    def cancel_tiles(self, view: ViewKey) -> None:
        self._log("cancel_tiles", view=view)
        self._drop_view(view, ("tiles",))

    def request_conventions(
        self,
        view: ViewKey,
        gen: int,
        file_id: int,
        pending: tuple[tuple[str, tuple[str, ...]], ...],
    ) -> None:
        self._log("request_conventions", view=view, gen=gen, file_id=file_id, pending=pending)
        wanted = [(path, name) for path, names in pending for name in names]
        if not self._worker_available:
            self._emit_conventions(view, gen, file_id, wanted, WORKER_UNAVAILABLE.kind)
            return
        self._later(
            "conventions",
            lambda: self._conventions_done(view, gen, file_id, pending, wanted),
            file_id=file_id,
            view=view,
        )

    def request_row_labels(
        self, view: ViewKey, gen: int, file_id: int, path: str, coordinates: str
    ) -> None:
        """Logged only (as ``rowLabelsReady``, the fake never answers it: a test emits)."""
        self._log(
            "request_row_labels",
            view=view,
            gen=gen,
            file_id=file_id,
            path=path,
            coordinates=coordinates,
        )

    def locate(self, file_id: int, addrs: Collection[int]) -> None:
        wanted = [int(a) for a in dict.fromkeys(addrs)]
        self._log("locate", file_id=file_id, addrs=tuple(wanted))
        rec = self._file(file_id)
        if rec is None or not self._worker_available:
            return
        busy = set(rec.inflight) | set(rec.queue)
        rec.queue.extend(
            a for a in wanted if a not in rec.paths and a not in rec.missing and a not in busy
        )
        self._send_locate(rec)

    def path_of(self, file_id: int, addr: int) -> str | None:
        rec = self._files.get(file_id)
        if rec is None:
            return None
        path = rec.paths.get(addr)
        if path is not None:
            rec.paths.move_to_end(addr)
        return path

    def is_missing(self, file_id: int, addr: int) -> bool:
        rec = self._files.get(file_id)
        return rec is not None and addr in rec.missing

    def paths_snapshot(self, file_id: int) -> tuple[tuple[int, str], ...]:
        rec = self._files.get(file_id)
        return () if rec is None else tuple(rec.paths.items())

    def read_cell(self, request: CellRequest) -> None:
        route = "io" if 0 <= request.stored_bytes <= CELL_TEXT_IO_MAX else "worker"
        self._log("read_cell", request=request, route=route)
        view = request.view
        held = self._cells.pop(view, None)
        if held is not None:
            self._drop(held[0])
        item = self._later(
            "cell",
            lambda: self._cell_done(request, route),
            file_id=request.file_id,
            view=view,
            key=("grid-cell", view),
            defer=True,
        )
        self._cells[view] = (item, request)
        self._start(item)

    def cancel_cell(self, view: ViewKey) -> None:
        self._log("cancel_cell", view=view)
        held = self._cells.pop(view, None)
        if held is None:
            return
        item, request = held
        self._drop(item)
        self.failed.emit(
            GridFailed(view, request.gen, request.file_id, request.path, "cell", CANCELLED)
        )

    def copy(self, request: CopyRequest, *, label: str) -> None:
        self._log("copy", request=request, label=label)
        view = request.view
        old = self._copies.get(view)
        if old is not None:
            self._end_copy(old[1], emit=None)  # one copy per view: the new one replaces it
        rec = self._file(request.file_id)
        spans = _merge((r.r0, r.r1) for r in request.ranges)
        col_spans = _merge((r.c0, r.c1) for r in request.ranges)
        visual = [v for c0, c1 in col_spans for v in range(c0, c1)]
        rows_total = sum(b - a for a, b in spans)
        ncols = len(request.columns)
        task_id = None
        if self.tasks is not None:
            task_id = self.tasks.add(label, lambda: self.cancel_copy(view), show_after_ms=300)
        lease = self.budget.reserve(DECODED_STRINGS, 0)
        job = _Copy(
            request,
            rec if rec is not None else _File(request.file_id, None),
            spans,
            visual,
            rows_total,
            max(1, min(TILE_ROWS_1D, 65_536 // max(1, ncols))),
            lease,
            task_id,
        )
        self._copies[view] = (None, job)
        cells = rows_total * ncols
        error: ErrorInfo | None = None
        injected = self._injected("copy", request)
        if injected is not None:
            error = injected
        elif rec is None:
            error = error_info(FileGoneError(f"file {request.file_id}"))
        elif len(visual) != ncols:
            error = plain_error(
                "ValueError",
                "The copy request's columns do not match its ranges.",
                detail=f"{len(visual)} visual columns, {ncols} column specs",
            )
        elif cells > COPY_MAX_CELLS:
            error = ErrorInfo(
                kind="BudgetExceededError",
                user_message=(
                    f"This selection has {cells:,} cells. Copy is limited to "
                    f"{COPY_MAX_CELLS:,} cells."
                ),
                hint=None,
                detail="",
                technical="",
                internal=False,
                extra=(("needed", cells), ("available", COPY_MAX_CELLS)),
            )
        if error is not None:
            failure = GridFailed(view, request.gen, request.file_id, request.path, "copy", error)
            self._schedule_copy(job, lambda: self._end_copy(job, emit=failure))
            return
        self._schedule_copy(job, lambda: self._copy_step(job))

    def cancel_copy(self, view: ViewKey) -> None:
        self._log("cancel_copy", view=view)
        held = self._copies.get(view)
        if held is None:
            return
        job = held[1]
        request = job.request
        self._end_copy(
            job,
            emit=GridFailed(view, request.gen, request.file_id, request.path, "copy", CANCELLED),
        )

    def end_raise(self, view: ViewKey, file_id: int, path: str) -> None:
        self._log("end_raise", view=view, file_id=file_id, path=path)
        rec = self._files.get(file_id)
        if rec is not None and rec.handle is not None:
            rec.handle.release_raised_cache(path)

    def clear_caches(self, file_id: int) -> None:
        self._log("clear_caches", file_id=file_id)
        rec = self._files.get(file_id)
        if rec is not None and rec.handle is not None:
            self.slicer.invalidate(rec.handle)
            rec.handle.pool.close_all()
            rec.specs.clear()

    def worker_available(self) -> bool:
        return self._worker_available

    # ------------------------------------------------------------------ scheduling
    def _log(self, op: str, **args: Any) -> None:
        self.requests.append(FakeGridRequest(op, args))

    def _later(
        self,
        op: str,
        fn: Callable[[], None],
        *,
        file_id: int | None,
        view: ViewKey | None,
        key: Hashable | None = None,
        on_drop: Callable[[], None] | None = None,
        defer: bool = False,
    ) -> _Scheduled:
        """Schedule ``fn`` (``defer``: the caller starts it with :meth:`_start`); a scheduled
        result with the same ``key`` is dropped (coalescing)."""
        if key is not None:
            for other in list(self._scheduled):
                if other.key == key and not other.dropped:
                    self._drop(other)
        item = _Scheduled(op, fn, file_id, view, key, on_drop)
        if not defer:
            self._start(item)
        return item

    def _start(self, item: _Scheduled) -> None:
        if self._closed:  # a call after close (a consumer's teardown) delivers nothing
            item.dropped = True
            return
        delay = self.op_delays.get(item.op, self.delay_ms)
        if delay is None and not self.paused:
            self._safe(item.fn)
            return
        self._scheduled.append(item)
        if self.paused or delay is None:
            return
        # A context-free single shot holding the fake weakly (as FakeBrowse): the fake owns no
        # timer, so a fake freed by a test never deletes a timer that is delivering.
        fake = weakref.ref(self)

        def fire() -> None:
            owner = fake()
            if owner is not None:
                owner._fire(item)

        QTimer.singleShot(max(0, delay), fire)

    def _fire(self, item: _Scheduled) -> None:
        if self.paused:
            return  # waits for deliver()
        try:
            self._scheduled.remove(item)
        except ValueError:
            return
        if not item.dropped:
            self._safe(item.fn)

    def _drop(self, item: _Scheduled) -> None:
        if item.dropped:
            return
        item.dropped = True
        with contextlib.suppress(ValueError):
            self._scheduled.remove(item)
        if item.on_drop is not None:
            self._safe(item.on_drop)
        if item.op == "tiles" and item.key is not None:
            self._tile_owner.pop(item.key, None)
            self._finish_tile_task(item.key)

    def _drop_view(self, view: ViewKey, ops: tuple[str, ...]) -> None:
        for item in list(self._scheduled):
            if item.view == view and item.op in ops:
                self._drop(item)
        for key, (task_view, _) in list(self._tile_tasks.items()):
            if task_view == view and "tiles" in ops:
                self._finish_tile_task(key)

    def _safe(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            log.exception("FakeGrid result failed")

    def _injected(self, op: str, subject: object) -> ErrorInfo | None:
        for failure in self._failures:
            if failure.times <= 0 or failure.op != op:
                continue
            if failure.match is not None and not failure.match(subject):
                continue
            failure.times -= 1
            return failure.error
        return None

    def _stale(self, view: ViewKey, gen: int) -> bool:
        return self._gens.current(view) != gen

    def _finish_tile_task(self, key: Hashable) -> None:
        entry = self._tile_tasks.pop(key, None)
        if entry is not None and self.tasks is not None:
            self.tasks.finish(entry[1])

    # ------------------------------------------------------------------ files
    def _file(self, file_id: int) -> _File | None:
        """The live file record of ``file_id`` (``None``: unknown or closed)."""
        rec = self._files.get(file_id)
        browse_path = None
        file_path = getattr(self.browse, "file_path", None)
        if file_path is not None:
            browse_path = file_path(file_id)
        if rec is not None:
            if rec.path is None and browse_path is not None:
                rec.path = str(browse_path)
            return rec
        if browse_path is None:
            return None
        rec = self._files[file_id] = _File(file_id, str(browse_path))
        return rec

    def _handle(self, rec: _File) -> LocalH5File:
        if rec.handle is None:
            if rec.path is None:
                raise ObjectNotFoundError("/", detail=f"file {rec.file_id} has no HDF5 file")
            handle = LocalH5File(rec.path, self.budget)
            handle.open()
            rec.handle = handle
        return rec.handle

    def _close_rec(self, rec: _File) -> None:
        if rec.handle is not None:
            if self._slicer is not None:
                self._slicer.invalidate(rec.handle)
            rec.handle.close()
            rec.handle = None
        rec.root_attrs = None
        rec.specs.clear()
        rec.paths.clear()
        rec.path_bytes.clear()
        rec.missing.clear()
        rec.queue.clear()
        rec.inflight = ()
        rec.retried.clear()
        if rec.path_lease is not None:
            rec.path_lease.release()
            rec.path_lease = None

    def _forget_file(self, file_id: int, *, closed: bool) -> None:
        for view, fid in list(self._view_file.items()):
            if fid == file_id:
                self._gens.bump(view)
                self._drop_view(view, ("open", "tiles"))
        for item in list(self._scheduled):
            if item.file_id == file_id and item.op in ("conventions", "locate", "cell"):
                self._drop(item)
        for view, (item, request) in list(self._cells.items()):
            if request.file_id == file_id:
                self._drop(item)
                del self._cells[view]
        for _, job in list(self._copies.values()):
            if job.request.file_id == file_id:
                self._end_copy(job, emit=None)
        rec = self._files.get(file_id)
        if rec is None:
            return
        synthetic = rec.synthetic
        self._close_rec(rec)
        if closed and not synthetic:
            del self._files[file_id]

    def _on_file_closed(self, event: Any) -> None:
        self.file_closed(int(event.file_id))

    def _on_file_refreshed(self, event: Any) -> None:
        self.file_changed(int(event.file_id))

    def _on_file_state(self, event: Any) -> None:
        if getattr(event, "state", None) in ("changed", "gone"):
            self.file_changed(int(event.file_id))

    # ------------------------------------------------------------------ datasets
    def _dataset(self, rec: _File, path: str) -> tuple[NodeInfo, _Synthetic | None]:
        synth = rec.synthetic.get(normalize_path(path))
        if synth is not None:
            return synth.info, synth
        return self.slicer.info(self._handle(rec), path), None

    def _specs(self, rec: _File, info: NodeInfo) -> tuple[ColumnSpec, ...]:
        """Column specs without conventions (what post-processing needs: the kinds)."""
        specs = rec.specs.get(info.path)
        if specs is None:
            specs = rec.specs[info.path] = column_specs(info, {}, {})
        return specs

    def _read(
        self,
        rec: _File,
        path: str,
        selection: _Selection | None,
        *,
        fields: tuple[str, ...] | None = None,
        block_axis: int = 0,
        allowance: int = 0,
        use_cache: bool = True,
    ) -> _Read:
        synth = rec.synthetic.get(normalize_path(path))
        if synth is not None:
            shape = synth.info.shape or ()
            norm: _Selection = tuple(slice(0, n) for n in shape) if selection is None else selection
            array = np.asarray(synth.values(norm))
            if fields is not None:
                array = array[list(fields)]
            lease = self.budget.reserve(READ_SCRATCH, measure_object_bytes(array), force=True)
            return _Read(array, lease)
        handle = self._handle(rec)
        result = self.slicer.read(
            handle,
            ReadRequest(
                path,
                selection=selection,
                fields=fields,
                block_axis=block_axis,
                allow_temporary_budget=allowance,
                use_cache=use_cache,
            ),
        )
        return _Read(
            result.array,
            result.lease,
            result.cache_hits,
            result.fill_blocks,
            result.plan_blocks,
            result.warnings,
        )

    # ------------------------------------------------------------------ open
    def _open_done(self, view: ViewKey, gen: int, file_id: int, path: str) -> None:
        if self._stale(view, gen):
            return
        rec = self._file(file_id)
        injected = self._injected("open", path)
        try:
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {file_id}")
            opened = self._opened(rec, view, gen, path)
        except _Injected as exc:
            self.failed.emit(GridFailed(view, gen, file_id, path, "open", exc.error))
            return
        except TinyH5Error as exc:
            info = error_info(exc, file_path=rec.path if rec else None, object_path=path)
            self.failed.emit(GridFailed(view, gen, file_id, path, "open", info))
            return
        except Exception as exc:
            log.exception("FakeGrid could not open %s", path)
            self.failed.emit(GridFailed(view, gen, file_id, path, "open", error_info(exc)))
            return
        self.opened.emit(opened)

    def _opened(self, rec: _File, view: ViewKey, gen: int, path: str) -> GridOpened:
        info, synth = self._dataset(rec, path)
        if not info.is_dataset or info.dtype_info is None:
            raise ObjectNotFoundError(path, detail="not a dataset")
        attrs: list[tuple[str, str, object]] = []
        pending: list[tuple[str, tuple[str, ...]]] = []
        root: dict[str, object] = {}
        if synth is not None:
            names = convention_names(info, synth.attrs)
            fixed = {k: v for k, v in synth.attrs.items() if k in names}
            vlen: frozenset[str] = frozenset()
        else:
            handle = self._handle(rec)
            fixed, vlen = convention_attrs(handle, info.path, info)
            root = self._root_attrs(rec)
        attrs += [(info.path, name, value) for name, value in fixed.items()]
        if vlen:
            pending.append((info.path, tuple(sorted(vlen))))
        scales = self._scales(rec, info, attrs, pending)
        columns = column_specs(info, fixed, root, pending=vlen)
        record = _is_record(info.dtype_info)
        spec = SliceSpec.default(info.shape or (), compound=record)
        geometry = self._geometry(rec, info, spec, synth)
        return GridOpened(
            view=view,
            gen=gen,
            file_id=rec.file_id,
            path=path,
            info=info,
            spec=spec,
            geometry=geometry,
            columns=columns,
            scales=tuple(scales),
            attrs=tuple(attrs),
            root_attrs=tuple(root.items()),
            pending=tuple(pending),
            nbytes=measure_graph_bytes((columns, tuple(scales))),
        )

    def _root_attrs(self, rec: _File) -> dict[str, object]:
        if rec.root_attrs is None:
            listing = list_attrs(
                self._handle(rec), "/", value_limit=CONVENTION_VALUE_LIMIT, read_vlen=False
            )
            rec.root_attrs = {
                a.name: a.value
                for a in listing
                if a.name in CONVENTION_NAMES
                and a.error is None
                and not a.truncated
                and a.value is not None
            }
        return rec.root_attrs

    def _scales(
        self,
        rec: _File,
        info: NodeInfo,
        attrs: list[tuple[str, str, object]],
        pending: list[tuple[str, tuple[str, ...]]],
    ) -> list[ScaleSpec]:
        out: list[ScaleSpec] = []
        shape = info.shape
        if shape is None:
            return out
        for d, refs in enumerate(info.dim_scales):
            if d >= len(shape) or len(refs) != 1 or refs[0].path is None:
                continue
            ref = refs[0]
            assert ref.path is not None
            try:
                sinfo, synth = self._dataset(rec, ref.path)
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error:
                continue
            if not sinfo.is_dataset or sinfo.shape != (shape[d],):
                continue
            phantom = ref.name.startswith(PHANTOM_SCALE_PREFIX)
            column: ColumnSpec | None = None
            if not phantom:
                fixed: dict[str, object] = {}
                vlen: frozenset[str] = frozenset()
                if synth is None:
                    fixed, vlen = convention_attrs(self._handle(rec), sinfo.path, sinfo)
                attrs += [(sinfo.path, name, value) for name, value in fixed.items()]
                if vlen:
                    pending.append((sinfo.path, tuple(sorted(vlen))))
                column = column_specs(sinfo, fixed, {}, pending=vlen)[0]
            name = sinfo.name if phantom else ref.name
            out.append(ScaleSpec(d, sinfo.path, name, shape[d], phantom, column))
        return out

    def _geometry(
        self, rec: _File, info: NodeInfo, spec: SliceSpec, synth: _Synthetic | None
    ) -> TileGeometry:
        limit = self.budget.limit("block_cache")
        first = TileGeometry.for_dataset(
            info, spec, block_cache_limit=limit, elem_bytes=0, cache_bypass=False
        )
        if synth is not None:
            return first
        handle = self._handle(rec)
        bypass = False
        if info.layout is Layout.CHUNKED and not info.is_empty and info.size > 0:
            try:
                rdcc = handle.rdcc_for(info.path)
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error:
                rdcc = None
            bypass = rdcc is not None and rdcc.bypass
        estimate = 0
        if _holds_objects(info.dtype_info) and info.size > 0:
            estimate = self._estimate(rec, info, spec, first)
        return TileGeometry.for_dataset(
            info, spec, block_cache_limit=limit, elem_bytes=estimate, cache_bypass=bypass
        )

    def _estimate(self, rec: _File, info: NodeInfo, spec: SliceSpec, geometry: TileGeometry) -> int:
        """The Slicer's variable-length estimate of group 0, seeded by one read of
        :data:`SEED_ROWS` rows when there is none (3.4)."""
        handle = self._handle(rec)
        fields = geometry.group_fields[0] if geometry.group_fields else None
        estimate = self.slicer.vlen_estimate(handle, info.path, fields)
        if estimate is None:
            selection: _Selection | None = None
            if spec.row_dim >= 0:
                items: list[int | slice] = []
                for d, extent in enumerate(spec.shape):
                    if d == spec.row_dim:
                        items.append(slice(0, min(SEED_ROWS, extent)))
                    elif d == spec.col_dim:
                        items.append(slice(0, min(geometry.tile_cols, extent)))
                    else:
                        items.append(0)
                selection = tuple(items)
            try:
                seed = self._read(
                    rec,
                    info.path,
                    selection,
                    fields=fields,
                    block_axis=max(0, spec.row_dim),
                )
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error:
                pass  # a refused seed still leaves the estimate (slicer.py's probe)
            else:
                seed.lease.release()
                del seed
            estimate = self.slicer.vlen_estimate(handle, info.path, fields)
        return 0 if estimate is None else math.ceil(estimate)

    # ------------------------------------------------------------------ tiles
    def _tiles_step(
        self,
        request: TileRequest,
        key: Hashable,
        token: object,
        keys: list[TileKey],
        *,
        first: bool,
    ) -> None:
        """Read the next tiles of a request and deliver them (``Continue``-like slices with
        ``tiles_per_delivery``). A request whose key a newer one took over, or whose view's
        generation moved on, stops here."""
        if self._tile_owner.get(key) is not token:
            return
        view, gen = request.view, request.gen
        if self._stale(view, gen):
            self._release_key(key, token)
            return
        rec = self._file(request.file_id)
        t0 = time.perf_counter()
        injected = self._injected("tiles", request) if first else None
        tiles: list[GridTile] = []
        failed: list[TileFailure] = []
        count = len(keys) if self.tiles_per_delivery is None else self.tiles_per_delivery
        batch, rest = keys[: max(1, count)], keys[max(1, count) :]
        try:
            if injected is not None:
                raise _Injected(injected)
            if rec is None:
                raise FileGoneError(f"file {request.file_id}")
            for tile_key in batch:
                tile_error = self._injected("tile", tile_key)
                if tile_error is not None:
                    failed.append(TileFailure(tile_key, tile_error))
                    continue
                try:
                    tiles.append(self._read_tile(rec, request, tile_key))
                except (FileChangedError, FileGoneError):
                    raise
                except TinyH5Error as exc:
                    # Built inside the except block: no exception travels with the failure.
                    failed.append(
                        TileFailure(
                            tile_key, error_info(exc, file_path=rec.path, object_path=request.path)
                        )
                    )
        except Exception as exc:
            for tile in tiles:
                tile.release()
            if isinstance(exc, _Injected):
                info = exc.error
            else:
                if not isinstance(exc, TinyH5Error):
                    log.exception("FakeGrid could not read tiles of %s", request.path)
                info = error_info(exc, object_path=request.path)
            self._release_key(key, token)
            self.failed.emit(GridFailed(view, gen, request.file_id, request.path, "tiles", info))
            return
        self.tiles_read.extend(tile.key for tile in tiles)
        out = GridTiles(
            view,
            gen,
            request.file_id,
            request.path,
            tuple(tiles),
            tuple(failed),
            final=not rest,
            elapsed_ms=(time.perf_counter() - t0) * 1e3,
        )
        if not rest:
            self._release_key(key, token)  # before the signal: a slot may request again
        self.tilesReady.emit(out)
        if rest and self._tile_owner.get(key) is token and not self._stale(view, gen):
            self._later(
                "tiles",
                lambda: self._tiles_step(request, key, token, rest, first=False),
                file_id=request.file_id,
                view=view,
                key=key,
            )

    def _release_key(self, key: Hashable, token: object) -> None:
        """The request ``token`` of ``key`` ended: its task finishes."""
        if self._tile_owner.get(key) is token:
            del self._tile_owner[key]
            self._finish_tile_task(key)

    def _read_tile(self, rec: _File, request: TileRequest, key: TileKey) -> GridTile:
        """One tile as ``grid_jobs.read_tile`` reads it (contract 3.4)."""
        if key.source == 0:
            path, geometry = request.path, request.geometry
            row_dim, col_dim = key.dims
            index = key.index
        else:
            for source, scale_path, scale_geometry in request.sources:
                if source == key.source:
                    path, geometry = scale_path, scale_geometry
                    break
            else:
                raise ObjectNotFoundError(request.path, detail=f"no scale source {key.source}")
            row_dim, col_dim, index = 0, None, ()
        info, _ = self._dataset(rec, path)
        specs = self._specs(rec, info)
        shape = info.shape or ()
        kind = geometry.kind
        r0, r1, c0, c1 = geometry.tile_rect(key)
        br0, br1, bc0, bc1 = geometry.read_box(key)
        selection: _Selection | None = None
        if kind != "scalar":
            items: list[int | slice] = []
            for d in range(len(shape)):
                if d == row_dim:
                    items.append(slice(br0, br1))
                elif d == col_dim and kind == "matrix":
                    items.append(slice(bc0, bc1))
                else:
                    items.append(index[d] if d < len(index) else 0)
            selection = tuple(items)
        fields = None
        if kind == "record" and geometry.group_fields is not None:
            fields = geometry.group_fields[key.tc]
        read = self._read(
            rec,
            path,
            selection,
            fields=fields,
            block_axis=max(0, row_dim),
            allowance=request.allow_temporary_budget,
        )
        data = read.array
        lease = read.lease
        try:
            if kind == "matrix" and col_dim is not None and row_dim > col_dim:
                data = data.swapaxes(0, 1)  # grid orientation (a view)
            if kind != "scalar" and (br0, br1, bc0, bc1) != (r0, r1, c0, c1):
                if kind == "matrix":
                    view = data[r0 - br0 : r1 - br0, c0 - bc0 : c1 - bc0]
                else:
                    view = data[r0 - br0 : r1 - br0]
                # A copy of its own: a view would keep the whole box alive behind the tile.
                cut = np.array(view, order="C", copy=True)
                cut_lease = self.budget.reserve(READ_SCRATCH, measure_object_bytes(cut), force=True)
                lease.release()
                data, lease = cut, cut_lease
            leaves: tuple[tuple[str, ...], ...] = ()
            if _is_record(info.dtype_info) and key.source == 0:
                leaves = tuple(spec.member_path for spec in specs[c0:c1])
            lengths: dict[int, np.ndarray[Any, Any]] = {}
            refs: dict[int, tuple[RefCell, ...]] = {}
            if data.dtype.hasobject:
                for j, values in enumerate(_columns_of(data, kind, leaves)):
                    if not values.dtype.hasobject:
                        continue
                    spec = specs[min(c0 + j, len(specs) - 1)] if leaves else specs[0]
                    if spec.kind in _REF_KINDS:
                        refs[j] = resolve_refs(self._handle(rec), values)
                        values[...] = None
                        continue
                    clipped = _clip(values)
                    if clipped is not None:
                        lengths[j] = clipped
            nbytes = measure_object_bytes(data)
            nbytes += sum(int(a.nbytes) for a in lengths.values())
            if refs:
                nbytes += measure_graph_bytes(refs)
            lease.resize(nbytes)
        except BaseException:
            lease.release()
            raise
        return GridTile(
            key=key,
            kind=kind,
            rows=(r0, r1),
            cols=(c0, c1),
            data=data,
            leaves=leaves,
            lengths=lengths,
            refs=refs,
            nbytes=nbytes,
            lease=lease,
            cache_hits=read.cache_hits,
            fill_blocks=read.fill_blocks,
            plan_blocks=read.plan_blocks,
            warnings=read.warnings,
        )

    # ------------------------------------------------------------------ conventions
    def _emit_conventions(
        self,
        view: ViewKey,
        gen: int,
        file_id: int,
        wanted: Sequence[tuple[str, str]],
        error: str,
    ) -> None:
        values = tuple((path, name, None, error) for path, name in wanted)
        self.conventionsReady.emit(Conventions(view, gen, file_id, values))

    def _conventions_done(
        self,
        view: ViewKey,
        gen: int,
        file_id: int,
        pending: tuple[tuple[str, tuple[str, ...]], ...],
        wanted: list[tuple[str, str]],
    ) -> None:
        if self._stale(view, gen):
            return
        rec = self._file(file_id)
        if rec is None:
            return
        if not self._worker_available:
            self._emit_conventions(view, gen, file_id, wanted, WORKER_UNAVAILABLE.kind)
            return
        injected = self._injected("conventions", pending)
        if injected is not None:
            self._emit_conventions(view, gen, file_id, wanted, injected.kind)
            return
        try:
            values = self._convention_values(rec, wanted)
        except TinyH5Error as exc:
            self._emit_conventions(view, gen, file_id, wanted, error_info(exc).kind)
            return
        self.conventionsReady.emit(Conventions(view, gen, file_id, values))

    def _convention_values(
        self, rec: _File, wanted: list[tuple[str, str]]
    ) -> tuple[tuple[str, str, str | None, str | None], ...]:
        if rec.path is None:  # synthetic only: every attribute is fixed-size and absent here
            return tuple((path, name, None, None) for path, name in wanted)
        return read_conventions(self._handle(rec), self.budget, wanted)

    # ------------------------------------------------------------------ locate
    def _send_locate(self, rec: _File) -> None:
        if rec.inflight or not rec.queue:
            return
        batch = tuple(rec.queue[:LOCATE_ADDRS_MAX])
        del rec.queue[: len(batch)]
        rec.inflight = batch
        self.locate_batches.append((rec.file_id, batch))
        self._later(
            "locate",
            lambda: self._locate_done(rec, batch),
            file_id=rec.file_id,
            view=None,
            on_drop=lambda: self._locate_dropped(rec, batch),
        )

    def _locate_dropped(self, rec: _File, batch: tuple[int, ...]) -> None:
        if rec.inflight == batch:
            rec.inflight = ()

    def _locate_done(self, rec: _File, batch: tuple[int, ...]) -> None:
        rec.inflight = ()
        if self._files.get(rec.file_id) is not rec:
            return
        error: ErrorInfo | None = self._injected("locate", batch)
        found: dict[int, str] = {}
        if error is None and not self._worker_available:
            error = WORKER_UNAVAILABLE
        if error is None:
            try:
                if rec.path is not None:
                    found = locate_addresses(self._handle(rec), batch)
            except TinyH5Error as exc:
                error = error_info(exc)
        if error is not None:
            # Sent once more (the real service waits for the respawn), then not found (3.5).
            again = [a for a in batch if a not in rec.retried]
            given_up = tuple(a for a in batch if a in rec.retried)
            rec.retried.update(again)
            rec.queue[:0] = again
            rec.missing.update(given_up)
            if given_up:
                self.pathsReady.emit(LocatedAddrs(rec.file_id, (), given_up))
        else:
            paths = tuple((a, found[a]) for a in batch if a in found)
            missing = tuple(a for a in batch if a not in found)
            for addr, path in paths:
                self._remember(rec, addr, path)
            rec.missing.update(missing)
            self.pathsReady.emit(LocatedAddrs(rec.file_id, paths, missing))
        self._send_locate(rec)

    def _remember(self, rec: _File, addr: int, path: str) -> None:
        """Keep ``addr -> path`` in the file's LRU (at most :data:`ADDR_CACHE_ENTRIES`),
        charged to ``decoded_strings`` without borrowing; a refused growth evicts the oldest
        entries, and an entry that does not fit alone is not kept (3.6)."""
        if addr in rec.paths:
            rec.paths.move_to_end(addr)
            return
        if rec.path_lease is None:
            rec.path_lease = self.budget.reserve(DECODED_STRINGS, 0)
        cost = sys.getsizeof(path) + _ADDR_ENTRY_OVERHEAD
        while len(rec.paths) >= ADDR_CACHE_ENTRIES:
            self._evict_oldest(rec)
        while not rec.path_lease.grow(cost):
            if not rec.paths:
                return
            self._evict_oldest(rec)
        rec.paths[addr] = path
        rec.path_bytes[addr] = cost

    @staticmethod
    def _evict_oldest(rec: _File) -> None:
        old, _ = rec.paths.popitem(last=False)
        freed = rec.path_bytes.pop(old, 0)
        if rec.path_lease is not None:
            rec.path_lease.shrink(rec.path_lease.nbytes - freed)

    # ------------------------------------------------------------------ cells
    def _cell_done(self, request: CellRequest, route: str) -> None:
        view = request.view
        held = self._cells.get(view)
        if held is not None and held[1] is request:
            del self._cells[view]
        if self._stale(view, request.gen):
            return  # a reply for an older generation: nothing is reserved
        rec = self._file(request.file_id)
        if rec is None:
            return

        def fail(error: ErrorInfo) -> None:
            self.failed.emit(
                GridFailed(view, request.gen, request.file_id, request.path, "cell", error)
            )

        injected = self._injected("cell", request)
        if injected is not None:
            fail(injected)
            return
        if route == "worker" and not self._worker_available:
            fail(WORKER_UNAVAILABLE)
            return
        try:
            text = self._cell_text(rec, request, use_cache=route == "io")
        except TinyH5Error as exc:
            fail(error_info(exc, file_path=rec.path, object_path=request.path))
            return
        nbytes = attr_text_nbytes(text)
        allowance = request.allow_temporary_budget > 0
        if not self.budget.try_reserve(DECODED_STRINGS, nbytes, force=allowance):
            refusal = BudgetExceededError(
                nbytes, self.budget.available(DECODED_STRINGS), account=DECODED_STRINGS
            )
            fail(error_info(refusal))
            return
        lease = BudgetLease(self.budget, DECODED_STRINGS, nbytes)
        self.cellReady.emit(
            CellValue(
                view,
                request.gen,
                request.file_id,
                request.path,
                request.title,
                text,
                len(text) > ATTR_TEXT_MAX,
                nbytes,
                lease,
            )
        )

    def _cell_text(self, rec: _File, request: CellRequest, *, use_cache: bool) -> str:
        synth = rec.synthetic.get(normalize_path(request.path))
        if synth is not None:
            value = np.asarray(synth.values(tuple(request.index)))
            return format_value(value[()], synth.info.dtype_info, max_chars=ATTR_TEXT_MAX)
        handle = self._handle(rec)
        try:
            return cell_text(
                self.slicer,
                handle,
                request.path,
                request.index,
                member=request.member,
                leaf=request.leaf,
                use_cache=use_cache,
                allow_temporary_budget=request.allow_temporary_budget,
            )
        finally:
            if not use_cache and request.allow_temporary_budget > 0:
                handle.release_raised_cache(request.path)  # the worker's raise is per read

    # ------------------------------------------------------------------ copy
    def _current(self, job: _Copy) -> bool:
        held = self._copies.get(job.request.view)
        return held is not None and held[1] is job

    def _schedule_copy(self, job: _Copy, fn: Callable[[], None]) -> None:
        if not self._current(job):
            return  # replaced or cancelled meanwhile (a slot may start another copy)
        item = self._later(
            "copy", fn, file_id=job.request.file_id, view=job.request.view, defer=True
        )
        self._copies[job.request.view] = (item, job)
        self._start(item)

    def _end_copy(self, job: _Copy, *, emit: GridFailed | CopyText | None) -> None:
        """End ``job`` (if it is still the view's copy): drop its next step, finish its task,
        release its lease unless the ``CopyText`` carries it, then emit."""
        if not self._current(job):
            return
        item, _ = self._copies.pop(job.request.view)
        if item is not None and not item.dropped:
            self._drop(item)
        if job.task_id is not None and self.tasks is not None:
            self.tasks.finish(job.task_id)
        job.parts.clear()
        if not isinstance(emit, CopyText):
            job.lease.release()
        if isinstance(emit, GridFailed):
            self.failed.emit(emit)
        elif isinstance(emit, CopyText):
            self.copyReady.emit(emit)

    def _copy_step(self, job: _Copy) -> None:
        if not self._current(job):
            return
        request = job.request
        view = request.view
        try:
            done = self._copy_chunk(job)
        except Exception as exc:
            if isinstance(exc, _Injected):
                info = exc.error
            else:
                if not isinstance(exc, TinyH5Error):
                    log.exception("FakeGrid could not copy from %s", request.path)
                info = error_info(exc, object_path=request.path)
            self._end_copy(
                job,
                emit=GridFailed(view, request.gen, request.file_id, request.path, "copy", info),
            )
            return
        progress = CopyProgress(view, job.rows_done, job.rows_total)
        if job.task_id is not None and self.tasks is not None:
            self.tasks.set_progress(job.task_id, progress.fraction)
        self.copyProgress.emit(progress)
        if not done:
            self._schedule_copy(job, lambda: self._copy_step(job))
            return
        text = "\n".join(job.parts)
        result = CopyText(
            view, text, job.rows_total, len(request.columns), job.lease.nbytes, job.lease
        )
        if self._current(job):
            self._end_copy(job, emit=result)
        else:  # a slot of copyProgress replaced or cancelled it: nothing is delivered
            job.lease.release()

    def _copy_chunk(self, job: _Copy) -> bool:
        """Copy the next row chunk into ``job.parts``; True when the copy is complete."""
        request = job.request
        if job.span == 0 and job.row < 0 and request.headers:
            head = [tsv_field(request.row_label or "row")]
            head += [tsv_field(t) for t in request.header_texts]
            self._add_line(job, "\t".join(head))
        if job.span >= len(job.spans):
            return True
        a, b = job.spans[job.span]
        start = a if job.row < 0 else job.row
        stop = min(b, start + job.chunk_rows)
        columns = self._copy_columns(job, start, stop)
        labels: list[str] | None = None
        if request.headers:
            labels = self._row_labels(job, start, stop)
        visual = job.visual
        for i, r in enumerate(range(start, stop)):
            fields: list[str] = [] if labels is None else [tsv_field(labels[i])]
            for k, texts in enumerate(columns):
                v = visual[k]
                selected = any(rng.contains(r, v) for rng in request.ranges)
                fields.append(tsv_field(texts[i]) if selected else "")
            self._add_line(job, "\t".join(fields))
        job.rows_done += stop - start
        if stop >= b:
            job.span += 1
            job.row = -1
        else:
            job.row = stop
        return job.span >= len(job.spans)

    def _add_line(self, job: _Copy, line: str) -> None:
        job.chars += len(line) + (1 if job.parts else 0)
        if job.chars > COPY_TEXT_MAX_CHARS:
            raise TinyH5Error(_TOO_MANY_CHARS)
        size = sys.getsizeof(line)
        if not job.lease.grow(size, borrow=True):
            raise BudgetExceededError(
                size,
                self.budget.available(DECODED_STRINGS, borrow=True),
                account=DECODED_STRINGS,
            )
        job.parts.append(line)

    def _copy_columns(self, job: _Copy, start: int, stop: int) -> list[list[str]]:
        """Canonical texts of every copied column for rows ``[start, stop)``."""
        request, rec = job.request, job.rec
        paths = dict(request.paths)
        leases: list[BudgetLease] = []
        try:
            values = self._copy_values(job, start, stop, leases)
            out: list[list[str]] = []
            for k, column in enumerate(request.columns):
                data = values[k]
                refs = None
                if column.kind in _REF_KINDS:
                    refs = resolve_refs(self._handle(rec), data)
                precision = request.precisions[k] if k < len(request.precisions) else None
                out.append(copy_texts(data, column, refs=refs, paths=paths, precision=precision))
        finally:  # the values are held (read_scratch) until they are formatted
            for lease in leases:
                lease.release()
        return out

    def _copy_values(
        self, job: _Copy, start: int, stop: int, leases: list[BudgetLease]
    ) -> list[np.ndarray[Any, Any]]:
        """The values of every copied column for rows ``[start, stop)``, in copy order; the
        leases of the reads are appended to ``leases`` (the caller releases them)."""
        request, rec = job.request, job.rec
        info, _ = self._dataset(rec, request.path)
        spec = request.selection.spec

        def selection(cols: tuple[int, int] | None) -> _Selection:
            items: list[int | slice] = []
            for d in range(len(spec.shape)):
                if d == spec.row_dim:
                    items.append(slice(start, stop))
                elif d == spec.col_dim and cols is not None:
                    items.append(slice(cols[0], cols[1]))
                else:
                    items.append(spec.index[d])
            return tuple(items)

        if spec.row_dim < 0:  # a scalar
            read = self._read(rec, request.path, None)
            leases.append(read.lease)
            data = read.array[np.newaxis]
            if _is_record(info.dtype_info):
                return [self._leaf(data, c.member_path) for c in request.columns]
            return [data for _ in request.columns]
        if _is_record(info.dtype_info):
            members = tuple(dict.fromkeys(c.member for c in request.columns if c.member))
            read = self._read(
                rec,
                request.path,
                selection(None),
                fields=members or None,
                block_axis=spec.row_dim,
            )
            leases.append(read.lease)
            return [self._leaf(read.array, c.member_path) for c in request.columns]
        if spec.col_dim is None:
            read = self._read(rec, request.path, selection(None), block_axis=spec.row_dim)
            leases.append(read.lease)
            return [read.array for _ in request.columns]
        out: list[np.ndarray[Any, Any]] = []
        logical = list(request.column_index)
        k = 0
        while k < len(logical):  # one read per run of consecutive logical columns
            end = k + 1
            while end < len(logical) and logical[end] == logical[end - 1] + 1:
                end += 1
            c0, c1 = logical[k], logical[end - 1] + 1
            read = self._read(rec, request.path, selection((c0, c1)), block_axis=spec.row_dim)
            leases.append(read.lease)
            block = read.array
            if spec.transposed:
                block = block.swapaxes(0, 1)
            out.extend(block[:, j] for j in range(end - k))
            k = end
        return out

    @staticmethod
    def _leaf(data: np.ndarray[Any, Any], names: tuple[str, ...]) -> np.ndarray[Any, Any]:
        out = data
        for name in names:
            out = out[name]
        return out

    def _row_labels(self, job: _Copy, start: int, stop: int) -> list[str]:
        """The first column of Copy with Headers: the row scale's canonical values when the
        row dimension has one, else the row numbers."""
        request, rec = job.request, job.rec
        spec = request.selection.spec
        numbers = [str(r) for r in range(start, stop)]
        if request.row_label in (None, "row") or spec.row_dim < 0:
            return numbers
        info, _ = self._dataset(rec, request.path)
        scales = info.dim_scales[spec.row_dim] if spec.row_dim < len(info.dim_scales) else ()
        if len(scales) != 1 or scales[0].path is None:
            return numbers
        try:
            sinfo, _ = self._dataset(rec, scales[0].path)
            if sinfo.shape != (spec.shape[spec.row_dim],):
                return numbers
            read = self._read(rec, sinfo.path, (slice(start, stop),))
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            return numbers
        with read.lease:
            return copy_texts(read.array, self._specs(rec, sinfo)[0])

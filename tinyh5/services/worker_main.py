"""The background worker process (contract 3.5). Qt-free: it never imports Qt (rule R6).

Some HDF5 calls hold the GIL for hundreds of milliseconds whichever thread makes them: counting
the 2,000,004 links of an old-style group (345-457 ms), skipping to a deep offset (190 ms at 1M
links), walking names to locate one (0.35 µs per link), sizing a dataset with millions of
chunks (95-112 ms at 1.6M) and reading a large variable-length attribute (321 ms for 1M
strings) [G5][C1][C2]. In a spawned child the UI process's longest pause stayed at 2.83 ms
[Q4b], so these jobs run here.

:func:`worker_main` is the child's entry point (``multiprocessing`` spawn target). It builds a
:class:`WorkerLoop` over the duplex pipe, its own :class:`MemoryBudget` (the parent's
``worker`` share, updated by ``SET_BUDGET``), the shared cancel slot and the shared running
slot, and runs it until ``SHUTDOWN`` or until the parent goes away. The loop:

* before each job, reads every message waiting on the pipe: cancels, budget changes, file
  closes and new jobs; then runs the queued job with the lowest ``(priority, seq)``, so twenty
  queued counts never delay a locate the user is waiting for;
* answers every job request with exactly one :class:`WReply` (``ok=False`` with an
  ``ErrorInfo`` of kind ``"Cancelled"`` for a cancelled one, so the client knows it ended);
* writes the rid of the job it runs into the shared running slot (0 while idle), so the client
  kills the process only for a cancelled job that is actually running, never for one that
  waits behind a long job it did not cancel;
* stops a long walk (child pages every 1,000 links, locate every 10,000, badge batches every
  row) when the shared ``cancel_rid`` names the running job, or when a CANCEL or SHUTDOWN for
  it is waiting on the pipe (the pipe is polled at the same checks, so a cancel that came
  after another one overwrote the shared slot is still seen);
* keeps one :class:`LocalH5File` per file with a 4 MiB metadata cap plus 10 MiB of reserved
  slack (B-tree nodes cost about 3.4x their nominal size) [G7b], checks its identity against
  the UI process's ``file_key`` on every request, and closes it on ``CLOSE_FILE`` or after
  :data:`WORKER_IDLE_CLOSE_S` unused;
* measures the metadata cache of the file a job used again before replying (the job may have
  loaded a large local heap), so each reply's ``worker_used`` includes what the job left
  cached; and sends ``WReply(rid=0)`` (no job has rid 0) after closing files on its own, so the
  parent's mirror of :meth:`MemoryBudget.used` follows the memory that was returned.

:func:`worker_main` forwards the child's ``tinyh5`` log records at INFO and above to the parent
as :class:`WLog` messages; the parent logs them under ``tinyh5.worker``, so they reach
``tinyh5.log`` (the child has no log file of its own: rotating one file from two processes is
unsafe, and a second file would be one more place to look). It then runs the start hook named
by ``TINYH5_CHILD_HOOK`` (``"module:function"``; tests set ``tests.guard:install`` so the
runtime read-path guard covers the child too); a hook that cannot be imported or fails is
logged as one WARNING and the worker goes on (a console-script or session child may not have
``tests`` on its path).

The data grid's jobs (M3 contract 3.5):

* ``CONVENTIONS``: the convention attributes (``units``, ``calendar``, ...) whose type holds
  variable-length data, which the I/O thread must not read (``H5Aread`` of such data holds the
  GIL for the whole read and cannot be sized first): :func:`read_conventions`;
* ``LOCATE_ADDRS``: the paths of reference targets, one ``H5Lvisit`` walk that stops when every
  address is found (1.18 µs per link; 2.36-2.79 s for 2,000,004 links), cancelled at its
  10,000-link checks;
* ``READ_CELL``: the full text of one cell whose value holds more than 64 KiB, read by a child
  :class:`~tinyh5.core.slicer.Slicer` created on first use (``use_cache=False``: nothing is kept
  between requests; closed when the last file closes) and formatted with
  ``describe.format_value`` (:func:`cell_text`). A raised chunk cache the read needed is
  released right after it: the raise was approved for this one read.

The plot's step jobs (M4 contract 3.7, 4.2.6):

* ``SCAN`` (``WRequest.spec`` a ``plot_types.ScanSpec``) and ``M4_RANGE`` (a ``RangeSpec``) are
  the jobs of ``STEP_OPS``. Each runs as a generator, one bounded step per ``next()``: the plan
  (``plot_scan.plan_scan`` / ``plan_range``), then one read or fill segment per step. The heap
  holds ``(priority, seq, arrival, rid)`` with a fresh ``seq`` at arrival and at every re-queue,
  so every better job runs between two steps and jobs of equal priority (two scans; a scan and
  a count) take turns step by step. ``SCAN`` runs at METADATA, ``M4_RANGE`` at VISIBLE (the
  priorities the client gives them). The running slot holds a step's rid while it runs, 0
  between steps.
* A scan sends ``WProgress(rid, ScanPartial, worker_used, files_open)`` when its cadence is due,
  at most once per step, before its one reply (the ``ScanResult``; ``M4_RANGE``: a
  ``ViewResult`` with ``served=True, exact=True, level=0``).
* **Files of step jobs.** Each step reopens or checks its file (``_handle_for``, which
  refreshes ``last_used``); the idle close skips files a live step job uses; ``CLOSE_FILE`` for
  such a file first closes its step jobs (each answered ``Cancelled``), then the handle; the
  child Slicer (shared with READ_CELL) is never closed while a step job lives.
* **Room for a scan.** Before a plan the loop closes every open file that neither the job nor
  a queued job uses (each open file holds about 12.5 MiB of the child's budget). When a plan or
  a step is refused for memory (``BudgetExceededError``), the loop also closes the files of
  queued jobs that have not started (they reopen when they run) and retries once.
* **The cache file** (3.9): a ``SCAN`` with ``file_levels`` and a cache folder writes a
  ``PyramidWriter`` at ``PlotCache.temp_path(key, os.getpid())`` as the scan's ``LevelSink``,
  and at the end, when the scan ran at least ``spec.min_cache_s`` and ``can_store`` still
  holds, finishes it and commits it (``ScanResult.cache_path``). A cache error (``OSError``, or
  a delta the file refuses) aborts the writer with a WARNING and the scan goes on without it.
  The generator's ``finally`` closes the scan and aborts an uncommitted writer, so a cancelled,
  failed or closed step job leaves no temporary file.
* The column specs a step job needs are built here as the grid builds them (the dataset's and
  the root's convention attributes, variable-length ones included: :func:`dataset_columns`);
  a time or duration series is placed relative to its first finite value
  (:func:`series_origin`), the origin its ``SeriesInfo.axis`` has.

The data export (Milestone 5a contract 3.6, 3.7):

* ``EXPORT`` (``WRequest.spec`` an ``export_types.ExportSpec``, METADATA) is a step job of the
  same shape: ``export_jobs.plan_export`` (a step; a matrix gets the written tiles of the
  grid's plane, ``Slicer.plane_tiles`` along ``(row_dim, col_dim)``, as its ``TileMap``, so
  unwritten tiles are never read), then one ``export_jobs.export_step`` per step (a header
  piece, a read, a format or write step, the flush, the ``fsync``), a ``DataExportProgress``
  yielded when its cadence is due, then ``finish_export`` as a step of its own (the part file
  is closed and renamed onto the target there with ``os.replace``, so a CANCEL read between
  the sync and the finish leaves the target untouched); the reply is the ``DataExportDone``. The
  generator's ``finally`` calls ``abort_export``, which deletes the part file unless the export
  finished: a cancelled, failed or closed export (``CLOSE_FILE``, ``close_all`` at SHUTDOWN)
  leaves no part file. Only a process killed in the middle of an export leaves one, which the
  UI process's ``ExportService`` deletes (``job_export_cleanup``).

The Image tab's step jobs (Milestone 5a contract 3.3, 3.4, 3.7), both on ``image_scan``:

* ``IMAGE_OVERVIEW`` (``WRequest.spec`` an ``image_types.OverviewSpec``, METADATA): the plan (a
  step: the dataset's column spec and the plane's written tiles, ``Slicer.plane_tiles`` along
  ``(row_dim, col_dim)`` with the colour dimension of an RGB image, so unwritten tiles are never
  read and bands without a written tile are finished by arithmetic), then one
  ``image_scan.overview_step`` per step (one read of one tile, batch or window), each yielding
  the ``OverviewPart`` when its cadence is due (``None`` otherwise); the reply is the
  ``OverviewDone`` with the rows not yet sent and the plane's exact statistics.
* ``IMAGE_REGION`` (``WRequest.spec`` an ``image_types.RegionRequest``, VISIBLE): the same plan
  for the region's box at ``(kr, kc)``, then one ``image_scan.region_step`` per step; after
  every step the band it finished leaves at once as a ``WProgress(RegionPart)`` (never
  throttled), and after the last step the rows still waiting go out one band per step, so the
  child never holds a whole region, only one band accumulator and that band's rows (3.4 #4).
  The reply is the ``RegionResult`` with ``values=None`` and ``route="worker"``.
* Both close their state (and its ``read_scratch`` reservation) in the generator's ``finally``;
  a plan or step refused for memory is retried once after making room, as a scan's is, and a
  refusal that stands is the job's ``BudgetExceededError`` (with ``required_raise``).

The whole-file search (Milestone 5b contract 3.3, 3.7, rule 67):

* ``SEARCH`` (``WRequest.spec`` a ``search_types.SearchSpec``, METADATA) is a step job of the
  same shape on ``search_scan`` (``core.linkwalk``): ``plan_search`` (a step, with room: a plan
  refused for memory is retried once after making room), then one ``search_step`` per step with
  the handle taken afresh (no h5py object is held between steps: the walk reopens its current
  group by path), each yielding the ``SearchPart`` (its hits may be empty: the counters move);
  the reply is the ``SearchDone`` with the hits not yet sent. The generator's ``finally`` calls
  ``close_search`` (the walk's lease in ``read_scratch`` is released). A step that raised is
  never retried (a walk state that raised is not stepped again), so a step refused for memory
  ends the search with that error.
* **When a step ends** is ``search_scan.yield_due``'s rule, asked at the walk's checks (every
  256 work units) with :meth:`WorkerLoop.better_waiting` (the search's own priority) and
  :meth:`WorkerLoop.others_waiting`. Both drain the pipe without blocking (as
  :meth:`WorkerLoop.interrupted` does, so a tree page sent during a search is seen at the next
  check) and count only **live** queued jobs: a heap entry whose job is still queued under that
  ``seq`` and is not the running job. Stale entries of re-queued step jobs, cancelled jobs and the
  search itself never count. A scan of the heap that meets many stale entries compacts it
  (they would only be skipped by :meth:`WorkerLoop.run_next`).
* **Files.** Each step's ``_handle_for`` checks the request's key: a file replaced on disk and
  reopened for a newer key (the UI refreshed it) ends the search with ``FileChangedError``; a file
  unlinked on POSIX stays readable through the open handle, and the UI's file events cancel the
  search then (3.3 #7). ``CLOSE_FILE`` closes a live search first (``Cancelled``).

Every exception is converted to an :class:`ErrorInfo` here, where it was raised; the reply
holds only plain values.
"""

from __future__ import annotations

import contextlib
import faulthandler
import functools
import heapq
import importlib
import itertools
import logging
import os
import pickle
import signal
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.budget import MIN_TOTAL, READ_SCRATCH, MemoryBudget
from tinyh5.core.decimate import NAT, PyramidLevel
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import WORKER_MDC_MAX, WORKER_MDC_SLACK, FileKey, LocalH5File
from tinyh5.core.nodeinfo import (
    NodeInfo,
    child_entries,
    count_children,
    list_attrs,
    locate_child,
    read_attr,
    storage_size,
)
from tinyh5.core.pyramidfile import PyramidWriter
from tinyh5.core.refs import locate_addresses
from tinyh5.core.slicer import PlaneTiles, ReadRequest, Slicer
from tinyh5.services import export_jobs, image_scan, plot_scan, search_scan
from tinyh5.services.badges import BadgeRows, compute_badges
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    ColumnSpec,
    column_specs,
    convention_names,
)
from tinyh5.services.describe import PREVIEW_CHARS, decode_bytes, display_text, format_value
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error, strip_exception
from tinyh5.services.export_types import DataExportDone, ExportSpec
from tinyh5.services.image_types import (
    ImageShape,
    OverviewDone,
    OverviewSpec,
    RegionRequest,
    RegionResult,
)
from tinyh5.services.io_context import (
    ATTR_TEXT_MAX,
    ROOT_ATTR_VALUE_LIMIT,
    listed_conventions,
    page_nbytes,
)
from tinyh5.services.page_cost import WORKER_PAGE_SIZE
from tinyh5.services.plot_axes import AxisSpec, axis_for, numeric_block
from tinyh5.services.plot_cache import CacheKey, PlotCache
from tinyh5.services.plot_types import ColumnRef, RangeSpec, ScanSpec, ViewResult
from tinyh5.services.requests import Cancelled
from tinyh5.services.runtime import MALLOC_LARGE_CACHE_ENV
from tinyh5.services.search_types import SearchDone, SearchSpec
from tinyh5.services.worker_protocol import (
    JOB_OPS,
    STEP_OPS,
    WLog,
    WOp,
    WProgress,
    WReply,
    WRequest,
)

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.sharedctypes import Synchronized

    from tinyh5.core.dtypes import DtypeInfo
    from tinyh5.core.filehandle import FileHandle

__all__ = [
    "CANCELLED",
    "CHILD_HOOK_ENV",
    "CONVENTION_TEXT_MAX",
    "CONVENTION_TOO_LONG",
    "CONVENTION_VALUE_LIMIT",
    "LOCATE_ADDRS_MAX",
    "MAX_PAGE_COUNT",
    "NO_KEY",
    "ORIGIN_ROWS_MAX",
    "QT_MODULES",
    "WORKER_IDLE_CLOSE_S",
    "WorkerLoop",
    "cell_text",
    "convention_text",
    "dataset_columns",
    "dataset_conventions",
    "keys_match",
    "leaf_path",
    "read_conventions",
    "run_child_hook",
    "series_origin",
    "vlen_attr_previews",
    "worker_main",
]

log = logging.getLogger(__name__)

#: A file unused this long is closed (its metadata cache returned) [contract 3.5].
WORKER_IDLE_CLOSE_S: Final = 30.0
#: Most links one PAGE reply carries, whatever ``count`` asks: bounds the reply's memory (the
#: tree's window holds at most 100,000 rows of a group).
MAX_PAGE_COUNT: Final = 100_000
#: ``file_key`` meaning "do not check the file's identity" (tests and tools).
NO_KEY: Final = (0, 0, 0, 0)
#: Top-level modules that must never be imported in the worker (reported by PING).
QT_MODULES: Final = frozenset(
    {"PySide6", "shiboken6", "PyQt5", "PyQt6", "PySide2", "shiboken2", "qtpy", "pyqtgraph"}
)
#: Reply error of a job that was cancelled (the client has already dropped its callback).
CANCELLED: Final = plain_error("Cancelled", "The background request was cancelled.")
#: CANCELs for requests not seen yet that are remembered (requests arrive before their
#: cancel, so this only guards against a reordering that should not happen).
_EARLY_CANCELS_KEPT: Final = 1024
#: ``"module:function"`` the child imports and calls when it starts (M3 contract 4.2.11).
CHILD_HOOK_ENV: Final = "TINYH5_CHILD_HOOK"
#: Longest convention text a CONVENTIONS reply carries; a longer one is reported as too long
#: (``grid_jobs.CONVENTION_VALUE_LIMIT``, M3 contract 3.5).
CONVENTION_TEXT_MAX: Final = 4_096
#: The ``error`` of a CONVENTIONS value longer than :data:`CONVENTION_TEXT_MAX`.
CONVENTION_TOO_LONG: Final = f"Attribute is longer than {CONVENTION_TEXT_MAX:,} characters"
#: Most addresses one LOCATE_ADDRS request may carry (M3 contract 3.5): bounds its reply.
LOCATE_ADDRS_MAX: Final = 4_096
#: A UTF-8 character takes at most this many bytes, so a string of more bytes than this many
#: times the limit is too long whatever it holds (escapes only lengthen text).
_UTF8_MAX_BYTES: Final = 4
#: Largest fixed-size convention value read with a dataset's column specs, as the grid reads
#: them (``grid_jobs.CONVENTION_VALUE_LIMIT``, M3 contract 3.5; the tests check they agree).
CONVENTION_VALUE_LIMIT: Final = 4_096
#: Rows read to find a time or duration series' origin (its first finite value) before the
#: fill value is used instead (the rule ``FakePlot`` follows too).
ORIGIN_ROWS_MAX: Final = 1 << 16
#: Axis kinds whose plot coordinates depend on the series' origin.
_ORIGIN_KINDS: Final = frozenset({"time", "duration"})
#: A scan of the job heap by :meth:`WorkerLoop.better_waiting` or
#: :meth:`WorkerLoop.others_waiting` that met at least this many stale entries (cancelled jobs,
#: older entries of re-queued step jobs) rebuilds the heap without them, so the search's checks
#: (every 256 work units) never keep walking a heap full of dead entries.
_HEAP_STALE_COMPACT: Final = 64


def run_child_hook(spec: str | None) -> bool:
    """Import and call the ``"module:function"`` named by ``spec`` (the child's
    :data:`CHILD_HOOK_ENV`); True if it ran. A missing or malformed name, an import that fails
    and a hook that raises are logged as one WARNING and the worker goes on: the hook only adds
    a check (the tests' read-path guard), and a console-script or session child may not have
    ``tests`` on its path."""
    if not spec:
        return False
    module_name, sep, function_name = spec.strip().partition(":")
    try:
        if not sep or not module_name or not function_name:
            raise ValueError("expected 'module:function'")
        hook = getattr(importlib.import_module(module_name), function_name)
        hook()
    except (Exception, SystemExit) as exc:  # a module that exits on import: the worker stays
        log.warning(
            "the background worker goes on without its start hook %r (%s: %s)",
            spec,
            type(exc).__name__,
            exc,
        )
        strip_exception(exc)
        return False
    return True


# ------------------------------------------------------------------------------ M3 jobs
def convention_text(value: object, *, max_chars: int = CONVENTION_TEXT_MAX) -> str | None:
    """A convention attribute's value as a CONVENTIONS reply's text, or ``None`` when that text
    is longer than ``max_chars`` characters: strings decoded as UTF-8 with escapes for
    undecodable bytes and control characters (trailing NULs dropped), a one-element array or
    sequence as its element, anything else as ``describe.format_value`` writes it. Only about
    ``max_chars`` characters are ever decoded or formatted, so a 60 MiB string costs a prefix."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return convention_text(value.reshape(-1)[0], max_chars=max_chars)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return convention_text(value[0], max_chars=max_chars)
    if isinstance(value, (bytes, np.bytes_)):
        raw = bytes(value).rstrip(b"\x00")
        if len(raw) > _UTF8_MAX_BYTES * max_chars:
            return None
        text = decode_bytes(raw)
    elif isinstance(value, (str, np.str_)):
        stripped = str(value).rstrip("\x00")
        if len(stripped) > max_chars:
            return None
        text = display_text(stripped)
    else:
        text = format_value(value, None, max_chars=max_chars + 1)
    return text if len(text) <= max_chars else None


def read_conventions(
    handle: FileHandle,
    budget: MemoryBudget,
    paths: Iterable[str],
    names: Iterable[str],
    *,
    check: Callable[[], None] | None = None,
) -> tuple[tuple[str, str, str | None, str | None], ...]:
    """The CONVENTIONS reply: ``(path, name, text, error)`` for each of ``names`` on each of
    ``paths`` (``"/"`` for the root), in that order, each read with core ``read_attr`` under
    ``budget``. ``text`` is :func:`convention_text`; it is ``None`` with ``error`` ``None`` when
    the attribute is absent or empty, with :data:`CONVENTION_TOO_LONG` when its text is longer
    than :data:`CONVENTION_TEXT_MAX` characters, and with the error's message when it (or its
    object) cannot be read. A file that is gone or changed raises: the whole request fails.
    ``check`` runs before each attribute (it raises to stop the job)."""
    wanted = tuple(names)
    out: list[tuple[str, str, str | None, str | None]] = []
    reachable: dict[str, str | None] = {}  # path -> None, or why its object cannot be read
    for path in paths:
        if path not in reachable:
            if check is not None:
                check()
            try:
                list_attrs(handle, path, max_attrs=0, value_limit=0, total_limit=0)
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error as exc:
                reachable[path] = error_info(exc).user_message
            else:
                reachable[path] = None
        problem = reachable[path]
        for name in wanted:
            if problem is not None:
                out.append((path, name, None, problem))
                continue
            if check is not None:
                check()
            out.append(_convention(handle, budget, path, name))
    return tuple(out)


def _convention(
    handle: FileHandle, budget: MemoryBudget, path: str, name: str
) -> tuple[str, str, str | None, str | None]:
    """One value of :func:`read_conventions` (the object at ``path`` is known to exist)."""
    try:
        with read_attr(handle, path, name, budget) as attr:
            value = attr.value
            text = None if value is None else convention_text(value)
            too_long = value is not None and text is None
            del value
    except (FileChangedError, FileGoneError):
        raise
    except ObjectNotFoundError as exc:  # the object exists: the attribute is absent
        strip_exception(exc)
        return (path, name, None, None)
    except TinyH5Error as exc:
        return (path, name, None, error_info(exc).user_message)
    if too_long:
        return (path, name, None, CONVENTION_TOO_LONG)
    return (path, name, text, None)


def _is_record(dtype: DtypeInfo) -> bool:
    """A compound shown as columns (a complex number stored as a compound is one value)."""
    return dtype.hdf5_class == "compound" and not dtype.is_complex


def _leaves(dtype: DtypeInfo, prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """The member path of every leaf of a compound, in ``flat_fields`` order."""
    for member in dtype.fields:
        here = (*prefix, member.name)
        if _is_record(member.type) and member.type.fields:
            yield from _leaves(member.type, here)
        else:
            yield here


def _member_type(dtype: DtypeInfo, names: tuple[str, ...]) -> DtypeInfo:
    """The type of the member ``names`` reaches (``dtype`` itself for ``()``)."""
    out = dtype
    for name in names:
        for member in out.fields:
            if member.name == name:
                out = member.type
                break
        else:
            raise ObjectNotFoundError(name, detail=f"no compound member {name!r}")
    return out


def leaf_path(dtype: DtypeInfo, member: str | None, dotted: str) -> tuple[str, ...]:
    """The member path of the grid column ``dotted`` (a ``ColumnSpec.name``, the dotted leaf)
    under the top-level ``member``: ``()`` for a plain dataset (``member`` empty), ``(member,)``
    for a top-level leaf, e.g. ``("pos", "err", "sx")`` for ``"pos.err.sx"``. Names holding
    dots are matched against the type, not split. A ``dotted`` naming the member itself gives
    the whole member. Raises :class:`ObjectNotFoundError` when the type has no such member."""
    if not member:
        return ()
    if not any(m.name == member for m in dtype.fields):
        raise ObjectNotFoundError(member, detail=f"no compound member {member!r}")
    wanted = dotted or member
    for path in _leaves(dtype):
        if path[0] == member and ".".join(path) == wanted:
            return path
    if wanted == member:
        return (member,)
    raise ObjectNotFoundError(wanted, detail=f"no compound member {wanted!r}")


def cell_text(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    index: tuple[int, ...],
    *,
    member: str | None = None,
    leaf: str = "",
    use_cache: bool = False,
    allow_temporary_budget: int = 0,
    max_chars: int = ATTR_TEXT_MAX,
) -> str:
    """The text of one cell's full value (READ_CELL): the element at ``index`` (one int per
    dimension; ``()`` for a scalar) of the dataset at ``path``, read by ``slicer`` (only the
    top-level ``member`` of a compound), its leaf ``leaf`` (the dotted ``ColumnSpec.name``)
    taken out, written by ``describe.format_value`` with the leaf's type: at most
    ``max_chars`` characters plus "…" when clipped. The read's lease is released before this
    returns. Raises like ``Slicer.read`` (``ObjectNotFoundError`` for a path that is not a
    dataset or a member the type does not have)."""
    info = slicer.info(handle, path)
    dtype = info.dtype_info
    if dtype is None or not info.is_dataset:
        raise ObjectNotFoundError(path, detail="not a dataset")
    names = leaf_path(dtype, member, leaf)
    leaf_type = _member_type(dtype, names)
    request = ReadRequest(
        path,
        selection=tuple(int(i) for i in index) if index else None,
        fields=(member,) if member else None,
        use_cache=use_cache,
        allow_temporary_budget=allow_temporary_budget,
    )
    with slicer.read(handle, request) as result:
        value: Any = result.array
        for name in names:
            value = value[name]
        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value[()]
        text = format_value(value, leaf_type, max_chars=max_chars)
        del value
    return text


class _Conn(Protocol):
    """The child's end of the pipe (``multiprocessing.connection.Connection``)."""

    def poll(self, timeout: float | None = 0.0) -> bool: ...
    def recv(self) -> Any: ...
    def send(self, obj: Any) -> None: ...


class _Slot(Protocol):
    """A shared ``multiprocessing.Value('q')`` slot: the rid of the job to stop (cancel slot)
    or of the job that runs (running slot)."""

    value: int


def keys_match(opened: FileKey, wanted: tuple[int, int, int, int], *, swmr: bool) -> bool:
    """Whether the file a handle opened is the file version the UI process opened.

    ``wanted`` is ``(size, mtime_ns, inode, dev)`` as the UI's ``FileOpened.file_key``; for a
    SWMR file only ``(inode, dev)`` are compared, as ``FileKey.same_file`` does, because size
    and mtime change while a writer appends. :data:`NO_KEY` matches anything."""
    if tuple(wanted) == NO_KEY:
        return True
    size, mtime_ns, inode, dev = wanted
    if (opened.inode, opened.dev) != (inode, dev):
        return False
    return swmr or (opened.size, opened.mtime_ns) == (size, mtime_ns)


def vlen_attr_previews(
    handle: LocalH5File, path: str
) -> tuple[tuple[str, str, bool, str | None], ...]:
    """The ``ATTR_PREVIEWS`` reply: ``(name, preview, truncated, error)`` of every attribute of
    the object at ``path`` whose type holds variable-length data, the values the I/O thread's
    listing leaves unread (``list_attrs(read_vlen=False)``, contract 3.3). Read with the
    listing's limits, so a value larger than ``DEFAULT_VALUE_LIMIT`` is read once, measured and
    dropped (``truncated``); the caller's process pays that read and the values die in it."""
    out: list[tuple[str, str, bool, str | None]] = []
    for a in list_attrs(handle, path):
        if a.dtype is None or not a.dtype.has_vlen or a.shape is None:
            continue
        if a.error is not None:
            out.append((a.name, "", False, a.error))
        elif a.truncated:
            out.append((a.name, "", True, None))
        else:
            text = format_value(a.value, a.dtype, max_chars=PREVIEW_CHARS)
            out.append((a.name, text, len(text) > PREVIEW_CHARS, None))
    return tuple(out)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


# ------------------------------------------------------------------------------ M4 step jobs
def dataset_columns(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    budget: MemoryBudget,
    *,
    check: Callable[[], None] | None = None,
) -> tuple[ColumnSpec, ...]:
    """The column specs of the dataset at ``path`` as the grid and the plot's open build them:
    ``colspec.column_specs`` with the dataset's convention attributes (fixed-size values of at
    most :data:`CONVENTION_VALUE_LIMIT` bytes, and the variable-length ones the UI process asks
    this worker for with ``CONVENTIONS``, read here by :func:`read_conventions`) and the root's
    fixed-size convention attributes (``IoContext.root_attrs``' rule). A listing that fails
    (other than the file changing or going) gives no conventions. Raises
    :class:`ObjectNotFoundError` for anything but a dataset."""
    info, attrs, root = dataset_conventions(slicer, handle, path, budget, check=check)
    return column_specs(info, attrs, root)


def dataset_conventions(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    budget: MemoryBudget,
    *,
    check: Callable[[], None] | None = None,
) -> tuple[NodeInfo, dict[str, object], dict[str, object]]:
    """The dataset's NodeInfo, its convention attributes and the root's, as
    :func:`dataset_columns` builds its specs with them (Milestone 5b: an element ref's spec,
    ``plot_scan.column_of_ref``, needs them too)."""
    info = slicer.info(handle, path)
    if not info.is_dataset or info.dtype_info is None:
        raise ObjectNotFoundError(path, detail=f"'{info.path}' is not a dataset")

    def wanted(name: str) -> bool:
        return bool(convention_names(info, (name,)))

    try:
        fixed, vlen = listed_conventions(
            handle, info.path, wanted, value_limit=CONVENTION_VALUE_LIMIT
        )
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error as exc:
        log.debug("the attributes of %s cannot be listed", info.path, exc_info=True)
        strip_exception(exc)
        fixed, vlen = {}, frozenset()
    try:
        root, _ = listed_conventions(
            handle, "/", CONVENTION_NAMES.__contains__, value_limit=ROOT_ATTR_VALUE_LIMIT
        )
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error as exc:
        log.debug("the root attributes cannot be listed", exc_info=True)
        strip_exception(exc)
        root = {}
    attrs: dict[str, object] = dict(fixed)
    if vlen:
        texts = read_conventions(handle, budget, (info.path,), sorted(vlen), check=check)
        attrs.update({name: text for _path, name, text, _error in texts})
    return info, attrs, dict(root)


def _column_for(ref: ColumnRef, columns: Sequence[ColumnSpec]) -> ColumnSpec:
    """The spec of ``columns`` (one dataset's) whose member path is ``ref.member``."""
    for spec in columns:
        if spec.member_path == ref.member:
            return spec
    name = ".".join(ref.member) or ref.path
    raise ObjectNotFoundError(ref.path, detail=f"no column '{name}' in '{ref.path}'")


def _finite_mask(agg: NDArray[Any]) -> NDArray[np.bool_]:
    """Which aggregation values are finite (int64 ``NAT`` is not, as in ``decimate``)."""
    if agg.dtype.kind in "fc":
        return np.asarray(np.isfinite(agg), dtype=np.bool_)
    if agg.dtype == np.dtype(np.int64):
        return np.asarray(agg != NAT, dtype=np.bool_)
    return np.ones(agg.shape, dtype=np.bool_)


def series_origin(
    slicer: Slicer,
    handle: FileHandle,
    ref: ColumnRef,
    spec: ColumnSpec,
    *,
    check: Callable[[], None] | None = None,
    allow_temporary_budget: int = 0,
) -> int | float | None:
    """The origin of a time or duration series (``AxisSpec.origin``): its first finite
    aggregation value (``plot_axes.numeric_block``) as a Python scalar, looked for in the first
    :data:`ORIGIN_ROWS_MAX` rows that may hold data (the written runs of its ``FillRuns``), else
    the fill value when it is finite; ``None`` when there is none. Reads go through ``slicer``
    (``use_cache=False``, with the job's approved raise); ``check`` runs before each read."""
    info = slicer.info(handle, ref.path)
    shape = info.shape or ()
    if ref.axis >= len(shape):
        return None
    n = int(shape[ref.axis])
    fill = slicer.fill_runs(handle, ref.path, axis=ref.axis, index=ref.index)
    runs: list[tuple[int, int]]
    if fill is not None and fill.fill is not None:
        runs = [(int(a), int(b)) for a, b in fill.written.tolist()]
    else:
        runs = [(0, n)] if n else []
    remaining = ORIGIN_ROWS_MAX
    fields = (ref.member[0],) if ref.member else None
    for a, b in runs:
        if remaining <= 0:
            break
        stop = min(b, a + remaining)
        if check is not None:
            check()
        selection = tuple(
            slice(a, stop) if dim == ref.axis else int(i) for dim, i in enumerate(ref.index)
        )
        request = ReadRequest(
            ref.path,
            selection,
            fields=fields,
            use_cache=False,
            allow_temporary_budget=allow_temporary_budget,
        )
        with slicer.read(handle, request) as result:
            values: Any = plot_scan.ref_values(result.array, ref)
            agg = numeric_block(np.asarray(values).reshape(-1), spec, ref.part)
            del values
        good = np.flatnonzero(_finite_mask(agg))
        if good.shape[0]:
            first: int | float = agg[int(good[0])].item()
            return first
        remaining -= stop - a
    if fill is None or fill.fill is None:
        return None
    try:
        leaf: Any = plot_scan.ref_values(fill.fill, ref)
        agg = numeric_block(np.asarray(leaf).reshape(1), spec, ref.part)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    if not bool(_finite_mask(agg)[0]):
        return None
    value: int | float = agg[0].item()
    return value


class _CacheSink:
    """A scan's ``plot_scan.LevelSink``: the ``PyramidWriter`` of its cache file (3.9). A cache
    error never fails the scan: an ``OSError`` (or a delta the file refuses) aborts the writer,
    is logged once at WARNING, and the sink drops everything after it (:attr:`failed`)."""

    __slots__ = ("cache", "committed", "dataset", "key", "writer")

    def __init__(self, cache: PlotCache, key: CacheKey, writer: PyramidWriter, dataset: str):
        self.cache = cache
        self.key = key
        self.writer: PyramidWriter | None = writer
        self.dataset = dataset
        self.committed: str | None = None

    @classmethod
    def open(cls, spec: ScanSpec) -> _CacheSink | None:
        """The sink of ``spec``'s cache file, or ``None`` when the scan writes none (no file
        levels, no cache folder or key, a cap of 0, no pyramid) or the file cannot be created
        (a WARNING: a read-only folder, no space, a malformed key)."""
        if not (
            spec.pyramid
            and spec.file_levels
            and spec.cache_dir
            and spec.cache_key is not None
            and spec.cache_cap > 0
        ):
            return None
        try:
            cache = PlotCache(Path(spec.cache_dir), spec.cache_cap, min_free=spec.cache_min_free)
            key = CacheKey.from_json(spec.cache_key)
            tmp = cache.temp_path(key, os.getpid())
            writer = PyramidWriter(
                str(tmp), spec.n, np.dtype(key.dtype), spec.file_levels, key.as_json()
            )
        except (OSError, ValueError, TypeError) as exc:
            log.warning(
                "the plot cache file of %s cannot be written (%s: %s); the scan goes on without it",
                spec.path,
                type(exc).__name__,
                exc,
            )
            strip_exception(exc)
            return None
        return cls(cache, key, writer, spec.path)

    @property
    def failed(self) -> bool:
        """The writer was aborted (or committed): nothing more is written."""
        return self.writer is None

    @property
    def temp_path(self) -> str | None:
        """The temporary file being written, while it is."""
        return None if self.writer is None else self.writer.path

    def _fail(self, what: str, exc: BaseException) -> None:
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.abort()
        log.warning(
            "%s the plot cache file of %s failed (%s: %s); the scan goes on without it",
            what,
            self.dataset,
            type(exc).__name__,
            exc,
        )
        strip_exception(exc)

    def write(self, delta: PyramidLevel) -> None:
        writer = self.writer
        if writer is None:
            return
        try:
            writer.write(delta)
        except (OSError, ValueError) as exc:
            self._fail("writing", exc)

    def touch(self) -> None:
        writer = self.writer
        if writer is None:
            return
        try:
            writer.touch()
        except OSError as exc:
            self._fail("touching", exc)

    def commit(self, state: plot_scan.ScanState, *, elapsed_s: float, min_s: float) -> str | None:
        """Finish and commit the file of a completed scan that ran ``elapsed_s`` seconds, when
        that is at least ``min_s`` and ``PlotCache.can_store`` still holds; the committed path,
        or ``None`` (the writer is then left for :meth:`abort`)."""
        writer = self.writer
        if writer is None or elapsed_s < min_s or not self.cache.can_store(writer.nbytes):
            return None
        try:
            writer.finish(*plot_scan.sink_header(state))
        except (OSError, ValueError) as exc:
            self._fail("finishing", exc)
            return None
        self.writer = None
        final = self.cache.commit(Path(writer.path), self.key)  # logs its own WARNING
        if final is None:
            writer.abort()
            return None
        self.committed = str(final)
        return self.committed

    def abort(self) -> None:
        """Remove the temporary file unless it was committed; never raises."""
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.abort()


@dataclass(slots=True, eq=False)
class _Job:
    """A queued job. A step job (``STEP_OPS``) keeps its generator while it lives; ``seq`` is
    the heap entry that is current (older entries of a re-queued step job are skipped)."""

    request: WRequest
    seq: int
    arrival: int
    path: str  #: the normalized file path ("" for PING)
    gen: Generator[object, None, object] | None = None
    started: float = 0.0  #: the loop clock when the first step ran
    elapsed_ms: float = 0.0  #: summed over its steps


@dataclass(slots=True)
class _OpenFile:
    handle: LocalH5File
    last_used: float


class WorkerLoop:
    """The worker's state and main loop. Single-threaded: everything runs on the thread that
    calls :meth:`run` (the child's main thread), or on the test's thread in-process.

    ``conn`` is the child's end of the pipe, ``cancel_rid`` the shared slot the client writes
    the rid of a cancelled job into, ``running_rid`` (optional) the shared slot this loop writes
    the rid of the running job into (0 while idle), ``budget`` the child's own budget (handles
    reserve their metadata caches in it; attribute and cell reads borrow from it). ``clock``
    drives the idle close. ``child_hook`` is the start hook that ran in this process (PING
    reports it).
    """

    def __init__(
        self,
        conn: _Conn,
        cancel_rid: _Slot,
        budget: MemoryBudget,
        *,
        running_rid: _Slot | None = None,
        idle_close_s: float = WORKER_IDLE_CLOSE_S,
        clock: Callable[[], float] = time.monotonic,
        child_hook: str | None = None,
    ) -> None:
        self.budget = budget
        self.child_hook = child_hook
        self._conn = conn
        self._cancel_rid = cancel_rid
        self._running_rid = running_rid
        self._idle_close_s = float(idle_close_s)
        self._clock = clock
        #: The child Slicer of READ_CELL and the step jobs: created on first use, closed when
        #: the last file closes and no step job lives.
        self._slicer: Slicer | None = None
        #: ``(priority, seq, arrival, rid)``: ``seq`` is fresh at arrival and at every
        #: re-queue of a step job (M4 contract 3.7), so equal priorities take turns.
        self._heap: list[tuple[int, int, int, int]] = []
        self._arrivals = itertools.count()
        self._seqs = itertools.count(1)
        #: rid -> queued job; a live step job stays here while it runs and between steps.
        self._queued: dict[int, _Job] = {}
        self._files: dict[str, _OpenFile] = {}
        #: ``(file, dataset) -> column specs`` and ``(file, dataset, column) -> origin`` of
        #: the step jobs, dropped when the file closes.
        self._columns: dict[tuple[str, str], tuple[ColumnSpec, ...]] = {}
        self._origins: dict[tuple[str, str, str], int | float | None] = {}
        self._current = 0  # rid of the running job; 0 while idle
        self._current_cancelled = False
        self._deferred_closes: list[str] = []
        self._early_cancels: OrderedDict[int, None] = OrderedDict()
        #: True after SHUTDOWN or once the parent went away (EOF or a broken pipe).
        self.stopped = False
        #: True once the parent's end of the pipe is gone.
        self.parent_gone = False

    # ------------------------------------------------------------------ introspection
    def pending(self) -> list[WRequest]:
        """Queued jobs (live step jobs included) in the order they will run next (lowest
        ``(priority, seq)`` first)."""
        out: list[WRequest] = []
        for _priority, seq, _arrival, rid in sorted(self._heap):
            job = self._queued.get(rid)
            if job is not None and job.seq == seq:
                out.append(job.request)
        return out

    def open_files(self) -> list[str]:
        """Normalized paths of the files open now."""
        return list(self._files)

    def live_steps(self) -> list[int]:
        """The rids of the step jobs that have started and not ended (running or between
        steps)."""
        return [rid for rid, job in self._queued.items() if job.gen is not None]

    @property
    def has_slicer(self) -> bool:
        """Whether the child Slicer exists now (created on first use)."""
        return self._slicer is not None

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        """Serve requests until SHUTDOWN or until the parent goes away."""
        while not self.stopped:
            self.drain(0.0 if self._queued else self._idle_timeout())
            if not self.stopped:
                self.close_idle()
                self.run_next()

    def drain(self, timeout: float | None = 0.0) -> None:
        """Apply every message waiting on the pipe, first waiting up to ``timeout`` seconds
        (``None``: until one arrives) when none is waiting."""
        conn = self._conn
        try:
            if not conn.poll(timeout):
                return
            while True:
                self._apply(conn.recv())
                if self.stopped or not conn.poll(0.0):
                    return
        except (EOFError, OSError):
            self.stopped = True
            self.parent_gone = True

    def run_next(self) -> bool:
        """Run the queued job with the lowest ``(priority, seq)``, or one step of it for a step
        job; False when none is queued."""
        while self._heap:
            _priority, seq, _arrival, rid = heapq.heappop(self._heap)
            job = self._queued.get(rid)
            if job is None or job.seq != seq:
                continue  # cancelled while queued, or an older entry of a step job
            if job.request.op in STEP_OPS:
                self._step(job)
            else:
                del self._queued[rid]
                self._run(job.request)
            return True
        return False

    def close_idle(self, now: float | None = None) -> int:
        """Close files unused for :data:`WORKER_IDLE_CLOSE_S` that no live step job uses;
        returns how many."""
        when = self._clock() if now is None else now
        live = self._step_paths()
        stale = [
            p
            for p, f in self._files.items()
            if when - f.last_used >= self._idle_close_s and p not in live
        ]
        for path in stale:
            self._close_file(path)
        if stale:
            self._send_usage()
        return len(stale)

    def close_all(self) -> None:
        """Close every step job (no reply: the process ends), every file and the Slicer."""
        jobs = list(self._queued.values())
        self._queued.clear()
        self._heap.clear()
        for job in jobs:
            self._close_gen(job)
        for path in list(self._files):
            self._close_file(path)
        self._close_slicer()

    def interrupted(self) -> bool:
        """Whether the running job must stop: its rid is in the shared cancel slot, or a
        CANCEL for it (or SHUTDOWN) is waiting on the pipe. Called by long walks."""
        current = self._current
        if current and self._cancel_rid.value == current:
            self._current_cancelled = True
        if not (self._current_cancelled or self.stopped):
            self.drain(0.0)
        return self._current_cancelled or self.stopped

    def check(self) -> None:
        """Raise :class:`Cancelled` if the running job must stop (badge batches)."""
        if self.interrupted():
            raise Cancelled("cancelled by the client")

    def better_waiting(self, priority: int) -> bool:
        """Whether a live queued job has a smaller priority number than ``priority`` (the
        search's yield rule (a), Milestone 5b 3.7). Drains the pipe first without blocking, as
        :meth:`interrupted` does. A live entry is one whose job is still queued under that
        ``seq`` and is not the running job: stale entries of re-queued step jobs, cancelled jobs
        and the running search itself never count. True as well once the running job was
        cancelled or SHUTDOWN arrived, so its step ends at once."""
        self._poll_pipe()
        if self._current_cancelled or self.stopped:
            return True
        heap = self._heap
        limit = int(priority)
        todo = [0] if heap else []
        stale = 0
        while todo:
            i = todo.pop()
            entry = heap[i]
            if entry[0] >= limit:
                continue  # a heap node's subtree holds no smaller priority
            if self._live_entry(entry):
                return True
            stale += 1
            todo.extend(c for c in (2 * i + 1, 2 * i + 2) if c < len(heap))
        self._compact_if_stale(stale)
        return False

    def others_waiting(self) -> bool:
        """Whether any other live queued job waits (the search's yield rule (b)); drains the
        pipe first, counts live entries only (:meth:`better_waiting`). True as well once the
        running job was cancelled or SHUTDOWN arrived."""
        self._poll_pipe()
        if self._current_cancelled or self.stopped:
            return True
        stale = 0
        for entry in self._heap:
            if self._live_entry(entry):
                return True
            stale += 1
        self._compact_if_stale(stale)
        return False

    def _poll_pipe(self) -> None:
        """Apply what waits on the pipe (cancels, new jobs) without blocking; the shared cancel
        slot is read too, as :meth:`interrupted` reads it."""
        current = self._current
        if current and self._cancel_rid.value == current:
            self._current_cancelled = True
        if not self.stopped:
            self.drain(0.0)

    def _live_entry(self, entry: tuple[int, int, int, int]) -> bool:
        """``entry`` is the current heap entry of a queued job that is not the running one."""
        _priority, seq, _arrival, rid = entry
        if rid == self._current:
            return False
        job = self._queued.get(rid)
        return job is not None and job.seq == seq

    def _compact_if_stale(self, stale: int) -> None:
        """Rebuild the heap without its stale entries once a scan met
        :data:`_HEAP_STALE_COMPACT` of them (:meth:`run_next` would only skip them)."""
        if stale < _HEAP_STALE_COMPACT:
            return
        queued = self._queued
        kept = [
            entry
            for entry in self._heap
            if (job := queued.get(entry[3])) is not None and job.seq == entry[1]
        ]
        heapq.heapify(kept)
        self._heap = kept

    # ------------------------------------------------------------------ messages
    def _apply(self, msg: object) -> None:
        if not isinstance(msg, WRequest):
            log.warning("ignored a message that is not a WRequest: %s", type(msg).__name__)
            return
        op = msg.op
        if op is WOp.CANCEL:
            self._cancel(msg.rid)
        elif op is WOp.SET_BUDGET:
            self.budget.set_total(max(MIN_TOTAL, int(msg.value)))
        elif op is WOp.CLOSE_FILE:
            if self._current:  # never close a handle a running job uses
                self._deferred_closes.append(msg.file_path)
            else:
                self._close_requested(msg.file_path)
        elif op is WOp.SHUTDOWN:
            self.stopped = True
        elif op in JOB_OPS:
            if msg.rid in self._early_cancels:
                del self._early_cancels[msg.rid]
                self._send(WReply(msg.rid, False, error=CANCELLED, worker_used=self._used()))
                return
            path = _norm(msg.file_path) if msg.file_path else ""
            job = _Job(msg, 0, next(self._arrivals), path)
            previous = self._queued.get(msg.rid)
            if previous is not None and previous.gen is not None:
                # a rid that came twice while its step job lives: that job answers it once
                log.warning("ignored a second request %d while its step job runs", msg.rid)
                return
            self._queued[msg.rid] = job  # otherwise the newer request wins, as before
            self._push(job)
        else:  # pragma: no cover  (WOp is closed; a new member must be handled here)
            log.warning("ignored unknown worker operation %r", op)

    def _push(self, job: _Job) -> None:
        """Queue ``job`` (again) under a fresh ``seq``."""
        job.seq = next(self._seqs)
        heapq.heappush(
            self._heap, (int(job.request.priority), job.seq, job.arrival, job.request.rid)
        )

    def _cancel(self, rid: int) -> None:
        if rid and rid == self._current:
            self._current_cancelled = True
            return
        job = self._queued.pop(rid, None)
        if job is not None:
            self._close_gen(job)  # a started step job: its finally frees what it holds
            self._send(WReply(rid, False, error=CANCELLED, worker_used=self._used()))
            self._release_slicer_if_idle()
            return
        self._early_cancels[rid] = None
        while len(self._early_cancels) > _EARLY_CANCELS_KEPT:
            self._early_cancels.popitem(last=False)

    def _close_requested(self, file_path: str) -> None:
        path = _norm(file_path)
        cancelled = self._cancel_steps_on(path)
        if self._close_file(path) or cancelled:
            self._send_usage()

    def _cancel_steps_on(self, path: str) -> int:
        """Close the live step jobs of the file ``path`` (not a running one), each answered
        ``Cancelled``, before its handle closes (``CLOSE_FILE``)."""
        doomed = [
            job
            for rid, job in self._queued.items()
            if job.gen is not None and job.path == path and rid != self._current
        ]
        for job in doomed:
            rid = job.request.rid
            del self._queued[rid]
            self._close_gen(job)
            self._send(WReply(rid, False, error=CANCELLED, worker_used=self._used()))
        return len(doomed)

    def _close_gen(self, job: _Job) -> None:
        """Close a step job's generator (its ``finally`` closes the scan or view and aborts an
        uncommitted cache file). Never the running one."""
        gen, job.gen = job.gen, None
        if gen is None:
            return
        try:
            gen.close()
        except Exception:
            log.warning("closing a background plot job failed", exc_info=True)

    def _step_paths(self) -> set[str]:
        """The files live step jobs use."""
        return {job.path for job in self._queued.values() if job.gen is not None and job.path}

    # ------------------------------------------------------------------ jobs
    def _run(self, req: WRequest) -> None:
        self._current = req.rid
        self._current_cancelled = False
        running = self._running_rid
        if running is not None:
            running.value = req.rid
        t0 = time.perf_counter()
        ok = False
        value: object = None
        error: ErrorInfo | None = CANCELLED
        try:
            result = self._job(req)
        except (Cancelled, InterruptedError) as exc:
            strip_exception(exc)
        except Exception as exc:
            if self._current_cancelled or self.stopped:
                strip_exception(exc)
            else:
                error = error_info(
                    exc, file_path=req.file_path or None, object_path=req.group or None
                )
                if isinstance(exc, (FileGoneError, FileChangedError)):
                    self._drop_if_stale(req.file_path)
        else:
            if not self._current_cancelled:
                ok, value, error = True, result, None
            del result
        finally:
            self._current = 0
            self._current_cancelled = False
            if running is not None:
                running.value = 0
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        self._apply_deferred_closes()  # the reply carries the usage after closing
        self._measure(req)
        reply = WReply(req.rid, ok, value, error, worker_used=self._used(), elapsed_ms=elapsed_ms)
        del value
        self._send(reply)

    def _apply_deferred_closes(self) -> None:
        """The ``CLOSE_FILE``\\ s that arrived while a job or step ran: the file's step jobs are
        closed first (answered ``Cancelled``), then its handle."""
        paths, self._deferred_closes = self._deferred_closes, []
        for file_path in paths:
            path = _norm(file_path)
            self._cancel_steps_on(path)
            self._close_file(path)

    # ------------------------------------------------------------------ step jobs
    def _step(self, job: _Job) -> None:
        """Run one step of the step job ``job`` (its plan, or one segment), then send its
        progress (when the step yielded a partial) and re-queue it under a fresh ``seq``, or
        send its one reply when it ended (finished, failed or cancelled)."""
        req = job.request
        rid = req.rid
        self._current = rid
        self._current_cancelled = False
        running = self._running_rid
        if running is not None:
            running.value = rid
        t0 = time.perf_counter()
        done = False
        ok = False
        value: object = None
        error: ErrorInfo | None = CANCELLED
        cancelled = False
        try:
            gen = job.gen
            if gen is None:
                job.started = self._clock()
                gen = job.gen = self._step_job(job)
            value = next(gen)
        except StopIteration as stop:
            done = True
            if not self._current_cancelled:
                ok, value, error = True, stop.value, None
        except (Cancelled, InterruptedError) as exc:
            done = True
            strip_exception(exc)
        except Exception as exc:
            done = True
            if self._current_cancelled or self.stopped:
                strip_exception(exc)
            else:
                spec_path = getattr(req.spec, "path", None)
                object_path = req.group or (spec_path if isinstance(spec_path, str) else None)
                error = error_info(exc, file_path=req.file_path or None, object_path=object_path)
                if isinstance(exc, (FileGoneError, FileChangedError)):
                    self._drop_if_stale(req.file_path)
        finally:
            cancelled = self._current_cancelled
            self._current = 0
            self._current_cancelled = False
            if running is not None:
                running.value = 0
        job.elapsed_ms += (time.perf_counter() - t0) * 1e3
        if done:
            job.gen = None  # the generator ended: its finally ran
        elif cancelled:  # the step ended normally, but a cancel came during it
            self._close_gen(job)
            done, value = True, None
        if done and self._queued.get(rid) is job:
            del self._queued[rid]
        self._apply_deferred_closes()
        self._measure(req)
        if done:
            reply = WReply(
                rid, ok, value, error, worker_used=self._used(), elapsed_ms=job.elapsed_ms
            )
            del value
            self._send(reply)
            self._release_slicer_if_idle()
            return
        if self._queued.get(rid) is not job:  # closed by a deferred CLOSE_FILE (answered)
            return
        if value is not None:
            progress = WProgress(rid, value, self._used(), len(self._files))
            del value
            self._send(progress)
        self._push(job)

    def _step_job(self, job: _Job) -> Generator[object, None, object]:
        op = job.request.op
        if op is WOp.SCAN:
            return self._scan_job(job)
        if op is WOp.M4_RANGE:
            return self._range_job(job)
        if op is WOp.EXPORT:
            return self._export_job(job)
        if op is WOp.IMAGE_OVERVIEW:
            return self._overview_job(job)
        if op is WOp.IMAGE_REGION:
            return self._region_job(job)
        if op is WOp.SEARCH:
            return self._search_job(job)
        raise ValueError(f"{op} is not a step job this worker runs")

    def _step_slicer(self) -> Slicer:
        """The child Slicer (READ_CELL's), created on first use."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        return self._slicer

    def _scan_job(self, job: _Job) -> Generator[object, None, object]:
        """``SCAN``: plan (a step), then one segment per step, each yielding the partial when
        its cadence is due (``None`` otherwise); returns the ``ScanResult`` with the committed
        cache file's path."""
        req = job.request
        spec = req.spec
        if not isinstance(spec, ScanSpec):
            raise ValueError("a SCAN request carries a plot_types.ScanSpec")
        self.check()
        slicer = self._step_slicer()
        handle = self._handle_for(req)
        self._make_room(job.path)
        columns = self._columns_of(slicer, handle, job.path, spec.refs)
        sink = _CacheSink.open(spec)
        state: plot_scan.ScanState | None = None
        try:
            state = self._with_room(
                job.path,
                functools.partial(
                    plot_scan.plan_scan, slicer, handle, spec, columns=columns, sink=sink
                ),
            )
            del handle  # each step takes the handle afresh (no handle held between steps)
            yield None
            while True:
                step = functools.partial(
                    plot_scan.scan_step, state, slicer, self._handle_for(req), check=self.check
                )
                more = self._with_room(job.path, step)
                del step
                if not more:
                    break
                partial = plot_scan.scan_partial(state, now=time.monotonic())
                if sink is not None and sink.failed:
                    plot_scan.detach_sink(state)
                yield partial
                del partial
            result = plot_scan.scan_result(state)
            cache_path = None
            if sink is not None:
                cache_path = sink.commit(
                    state, elapsed_s=self._clock() - job.started, min_s=spec.min_cache_s
                )
            return replace(result, cache_path=cache_path)
        finally:
            if state is not None:
                plot_scan.close_scan(state)
            if sink is not None:
                sink.abort()
            if spec.allow_temporary_budget > 0:
                self._release_raised(job.path, spec.refs)

    def _range_job(self, job: _Job) -> Generator[object, None, object]:
        """``M4_RANGE``: plan (a step), then one segment per step; returns the exact
        ``ViewResult`` of the view."""
        req = job.request
        spec = req.spec
        if not isinstance(spec, RangeSpec):
            raise ValueError("an M4_RANGE request carries a plot_types.RangeSpec")
        self.check()
        slicer = self._step_slicer()
        handle = self._handle_for(req)
        self._make_room(job.path)
        refs = (*spec.refs, *(() if spec.x is None else (spec.x,)))
        columns = self._columns_of(slicer, handle, job.path, refs)
        axes = [
            self._axis_of(slicer, handle, job.path, ref, column, spec.allow_temporary_budget)
            for ref, column in zip(refs, columns, strict=True)
        ]
        state: plot_scan.RangeState | None = None
        try:
            state = self._with_room(
                job.path,
                functools.partial(
                    plot_scan.plan_range, slicer, handle, spec, columns=columns, axes=axes
                ),
            )
            del handle  # each step takes the handle afresh (no handle held between steps)
            yield None
            while True:
                step = functools.partial(
                    plot_scan.range_step, state, slicer, self._handle_for(req), check=self.check
                )
                more = self._with_room(job.path, step)
                del step
                if not more:
                    break
                yield None
            points = plot_scan.range_points(state)
            handle = self._handle_for(req)
            decode = sum(
                plot_scan.decode_estimate(
                    slicer.info(handle, ref.path),
                    slicer.fill_runs(handle, ref.path, axis=ref.axis, index=ref.index),
                    spec.i0,
                    spec.i1,
                )
                for ref in refs
            )
            return ViewResult(
                view=spec.view,
                gen=spec.gen,
                seq=spec.seq,
                x0=spec.x0,
                x1=spec.x1,
                i0=spec.i0,
                i1=spec.i1,
                grid=spec.grid,
                served=True,
                exact=True,
                level=0,
                points=points,
                decode_bytes=decode,
            )
        finally:
            if state is not None:
                plot_scan.close_range(state)
            if spec.allow_temporary_budget > 0:
                self._release_raised(job.path, refs)

    def _export_job(self, job: _Job) -> Generator[object, None, object]:
        """``EXPORT``: the plan (a step), then one ``export_step`` per step, each yielding the
        progress when its cadence is due (``None`` otherwise), then the finish as a step of its
        own; returns the ``DataExportDone``. The ``finally`` deletes the part file of an export
        that did not finish (module docstring)."""
        req = job.request
        spec = req.spec
        if not isinstance(spec, ExportSpec):
            raise ValueError("an EXPORT request carries an export_types.ExportSpec")
        self.check()
        slicer = self._step_slicer()
        handle = self._handle_for(req)
        self._make_room(job.path)
        state: export_jobs.ExportState | None = None
        try:
            state = self._with_room(
                job.path, functools.partial(self._plan_export, slicer, handle, spec)
            )
            del handle  # each step takes the handle afresh (no handle held between steps)
            yield None
            while True:
                step = functools.partial(
                    export_jobs.export_step,
                    state,
                    slicer,
                    self._handle_for(req),
                    check=self.check,
                )
                more = self._with_room(job.path, step)
                del step
                if not more:
                    break
                yield export_jobs.export_progress(state, now=time.monotonic())
            yield None  # the sync step ended; the finish (os.replace) is a step of its own
            done: DataExportDone = export_jobs.finish_export(state)
            return done
        finally:
            if state is not None:
                export_jobs.abort_export(state)
            if spec.allow_temporary_budget > 0:
                self._release_raised_paths(job.path, (spec.path,))

    @staticmethod
    def _plan_export(
        slicer: Slicer, handle: FileHandle, spec: ExportSpec
    ) -> export_jobs.ExportState:
        """``export_jobs.plan_export`` with the written tiles of the grid's plane of a matrix
        (``Slicer.plane_tiles`` along ``(row_dim, col_dim)`` at the grid's slice; no channel
        dimension) as its ``TileMap``. Records, vectors, scalars and an NPY of every dimension
        get none, and so does a matrix whose listing fails (every tile then counts as written,
        which reads more but writes the same bytes); a changed or gone file and a memory
        refusal still raise (the latter is retried after making room)."""
        ss = spec.slice_spec
        tiles: export_jobs.TileMap | None = None
        if ss.row_dim >= 0 and ss.col_dim is not None and not (spec.all_dims and spec.fmt == "npy"):
            try:
                tiles = slicer.plane_tiles(
                    handle, spec.path, dims=(ss.row_dim, ss.col_dim), index=ss.index
                )
            except (FileChangedError, FileGoneError, BudgetExceededError):
                raise
            except TinyH5Error as exc:
                log.debug("the written tiles of %s are not listed", spec.path, exc_info=True)
                strip_exception(exc)
                tiles = None
        return export_jobs.plan_export(slicer, handle, spec, tiles=tiles)

    def _overview_job(self, job: _Job) -> Generator[object, None, object]:
        """``IMAGE_OVERVIEW``: the plan (a step, which hands out the rows of the bands it
        finished by arithmetic when they are due), then one ``overview_step`` per step, each
        yielding the ``OverviewPart`` when its cadence is due (``None`` otherwise); returns the
        ``OverviewDone`` (module docstring)."""
        req = job.request
        spec = req.spec
        if not isinstance(spec, OverviewSpec):
            raise ValueError("an IMAGE_OVERVIEW request carries an image_types.OverviewSpec")
        self.check()
        slicer = self._step_slicer()
        handle = self._handle_for(req)
        self._make_room(job.path)
        state: image_scan.OverviewState | None = None
        try:
            state = self._with_room(
                job.path,
                functools.partial(self._plan_overview, slicer, handle, job.path, spec),
            )
            del handle  # each step takes the handle afresh (no handle held between steps)
            yield image_scan.overview_part(state, now=time.monotonic())
            while True:
                step = functools.partial(
                    image_scan.overview_step, state, slicer, self._handle_for(req), check=self.check
                )
                more = self._with_room(job.path, step)
                del step
                if not more:
                    break
                yield image_scan.overview_part(state, now=time.monotonic())
            done: OverviewDone = image_scan.overview_done(state)
            return done
        finally:
            if state is not None:
                image_scan.close_overview(state)
            if spec.allow_temporary_budget > 0:
                self._release_raised_paths(job.path, (spec.path,))

    def _region_job(self, job: _Job) -> Generator[object, None, object]:
        """``IMAGE_REGION``: the plan (a step), then one ``region_step`` per step, each yielding
        the band it finished as a ``RegionPart`` (``None`` when none finished), then the rows
        still waiting one band per step; returns the ``RegionResult`` (``values=None``,
        ``route="worker"``). The child holds one band at most (module docstring)."""
        req = job.request
        spec = req.spec
        if not isinstance(spec, RegionRequest):
            raise ValueError("an IMAGE_REGION request carries an image_types.RegionRequest")
        self.check()
        slicer = self._step_slicer()
        handle = self._handle_for(req)
        self._make_room(job.path)
        state: image_scan.RegionState | None = None
        try:
            state = self._with_room(
                job.path,
                functools.partial(self._plan_region, slicer, handle, job.path, spec),
            )
            del handle  # each step takes the handle afresh (no handle held between steps)
            yield image_scan.region_part(state)
            while True:
                step = functools.partial(
                    image_scan.region_step, state, slicer, self._handle_for(req), check=self.check
                )
                more = self._with_room(job.path, step)
                del step
                if not more:
                    break
                yield image_scan.region_part(state)
            while (part := image_scan.region_part(state)) is not None:
                yield part
                del part
            result: RegionResult = image_scan.region_result(state, route="worker")
            return result
        finally:
            if state is not None:
                image_scan.close_region(state)
            if spec.allow_temporary_budget > 0:
                self._release_raised_paths(job.path, (spec.path,))

    def _search_job(self, job: _Job) -> Generator[object, None, object]:
        """``SEARCH``: the plan (a step, with room), then one ``search_step`` per step with the
        handle taken afresh, each yielding the ``SearchPart`` (the step's hits and the
        counters); returns the ``SearchDone`` (module docstring). A step ends by
        ``search_scan.yield_due`` with :meth:`better_waiting` at the request's priority and
        :meth:`others_waiting`."""
        req = job.request
        spec = req.spec
        if not isinstance(spec, SearchSpec):
            raise ValueError("a SEARCH request carries a search_types.SearchSpec")
        self.check()
        handle = self._handle_for(req)
        self._make_room(job.path)
        state: search_scan.SearchState | None = None
        try:
            state = self._with_room(
                job.path, functools.partial(search_scan.plan_search, handle, spec, self.budget)
            )
            del handle  # each step takes the handle afresh (no handle held between steps)
            yield None
            better = functools.partial(self.better_waiting, int(req.priority))
            while search_scan.search_step(
                state,
                self._handle_for(req),
                check=self.check,
                better_waiting=better,
                others_waiting=self.others_waiting,
            ):
                yield search_scan.search_partial(state)
            done: SearchDone = search_scan.search_result(state)
            return done
        finally:
            if state is not None:
                search_scan.close_search(state)

    def _plan_overview(
        self, slicer: Slicer, handle: FileHandle, file: str, spec: OverviewSpec
    ) -> image_scan.OverviewState:
        """``image_scan.plan_overview`` with the dataset's column spec and the plane's written
        tiles (:meth:`_image_inputs`)."""
        column, tiles = self._image_inputs(slicer, handle, file, spec.path, spec.shape, spec.index)
        return image_scan.plan_overview(slicer, handle, spec, column=column, tiles=tiles)

    def _plan_region(
        self, slicer: Slicer, handle: FileHandle, file: str, spec: RegionRequest
    ) -> image_scan.RegionState:
        """``image_scan.plan_region`` on the worker route (finished rows handed out band by
        band, never kept), with the inputs of :meth:`_image_inputs`."""
        column, tiles = self._image_inputs(slicer, handle, file, spec.path, spec.shape, spec.index)
        return image_scan.plan_region(
            slicer, handle, spec, column=column, tiles=tiles, keep_rows=False
        )

    def _image_inputs(  # noqa: PLR0917  (the job's context)
        self,
        slicer: Slicer,
        handle: FileHandle,
        file: str,
        path: str,
        shape: ImageShape,
        index: tuple[int, ...],
    ) -> tuple[ColumnSpec, PlaneTiles | None]:
        """The image dataset's one column spec (built once per open file, as the grid builds it)
        and the written tiles of its plane at ``index`` (the colour dimension read whole for
        RGB). A listing that fails for another reason than a changed or gone file or a memory
        refusal counts every tile as written (more reads, the same pixels)."""
        key = (file, path)
        columns = self._columns.get(key)
        if columns is None:
            columns = dataset_columns(slicer, handle, path, self.budget, check=self.check)
            self._columns[key] = columns
        if not columns:
            raise ObjectNotFoundError(path, detail=f"'{path}' has no values to show as an image")
        tiles: PlaneTiles | None
        try:
            tiles = slicer.plane_tiles(
                handle,
                path,
                dims=(shape.row_dim, shape.col_dim),
                index=index,
                channel_dim=shape.channel_dim,
            )
        except (FileChangedError, FileGoneError, BudgetExceededError):
            raise
        except TinyH5Error as exc:
            log.debug("the written tiles of %s are not listed", path, exc_info=True)
            strip_exception(exc)
            tiles = None
        return columns[0], tiles

    def _columns_of(
        self, slicer: Slicer, handle: FileHandle, file: str, refs: Sequence[ColumnRef]
    ) -> list[ColumnSpec]:
        """One column spec per ref (its dataset's specs, built once per open file)."""
        out: list[ColumnSpec] = []
        for ref in refs:
            key = (file, ref.path)
            columns = self._columns.get(key)
            if columns is None:
                columns = dataset_columns(slicer, handle, ref.path, self.budget, check=self.check)
                self._columns[key] = columns
            spec = _column_for(ref, columns)
            if ref.element is not None:  # an element of an array member (Milestone 5b, 4.1.5)
                _info, attrs, _root = dataset_conventions(
                    slicer, handle, ref.path, self.budget, check=self.check
                )
                try:
                    spec = plot_scan.column_of_ref(ref, (spec,), attrs)
                except ValueError as exc:
                    raise ObjectNotFoundError(ref.path, detail=str(exc)) from None
            out.append(spec)
        return out

    def _axis_of(  # noqa: PLR0917  (the job's context)
        self,
        slicer: Slicer,
        handle: FileHandle,
        file: str,
        ref: ColumnRef,
        column: ColumnSpec,
        allowance: int,
    ) -> AxisSpec:
        """The series' axis, a time or duration one placed at the series' origin (found once
        per open file; a read refused for memory makes room once, as a plan does)."""
        axis = axis_for(column, ref.part)
        if axis.kind not in _ORIGIN_KINDS:
            return axis
        key = (file, ref.path, ref.cache_column())
        if key not in self._origins:
            self._origins[key] = self._with_room(
                file,
                functools.partial(
                    series_origin,
                    slicer,
                    handle,
                    ref,
                    column,
                    check=self.check,
                    allow_temporary_budget=allowance,
                ),
            )
        origin = self._origins[key]
        return axis if origin is None else axis_for(column, ref.part, origin=origin)

    def _make_room(self, keep: str, *, aggressive: bool = False) -> int:
        """Close every open file but ``keep`` and those queued jobs use (``aggressive``: only
        those of live step jobs, whose handles must survive; the others reopen when they run);
        returns how many closed (3.7)."""
        used = {keep}
        for job in self._queued.values():
            if job.path and (job.gen is not None or not aggressive):
                used.add(job.path)
        stale = [path for path in self._files if path not in used]
        for path in stale:
            self._close_file(path)
        if stale:
            self._send_usage()
        return len(stale)

    def _with_room[T](self, keep: str, call: Callable[[], T]) -> T:
        """``call()``; refused for memory, once more after :meth:`_make_room` (aggressive)
        closed at least one file (nothing closed: the refusal stands)."""
        try:
            return call()
        except BudgetExceededError:
            if not self._make_room(keep, aggressive=True):
                raise
        return call()

    def _release_raised(self, file: str, refs: Iterable[ColumnRef]) -> None:
        """Give back a chunk cache an approved raise made for these datasets (READ_CELL's
        rule: the raise was for this job only)."""
        self._release_raised_paths(file, {ref.path for ref in refs})

    def _release_raised_paths(self, file: str, paths: Iterable[str]) -> None:
        """:meth:`_release_raised` for dataset paths."""
        entry = self._files.get(file)
        if entry is None or not entry.handle.is_open:
            return
        for path in dict.fromkeys(paths):
            try:
                entry.handle.release_raised_cache(path)
            except Exception as exc:
                log.debug("releasing the raised cache of %r failed", path, exc_info=True)
                strip_exception(exc)

    def _release_slicer_if_idle(self) -> None:
        """Close the Slicer once no file is open and no step job lives."""
        if not self._files and not self.live_steps():
            self._close_slicer()

    def _job(self, req: WRequest) -> object:
        op = req.op
        if op is WOp.PING:
            return self._ping_info()
        handle = self._handle_for(req)
        if op is WOp.COUNT:
            return count_children(handle, req.group)
        if op is WOp.PAGE:
            return self._page(handle, req)
        if op is WOp.LOCATE:
            return locate_child(handle, req.group, req.name, cancelled=self.interrupted)
        if op is WOp.BADGES:
            return self._badges(handle, req)
        if op is WOp.STORAGE_SIZE:
            return storage_size(handle, req.group)
        if op is WOp.READ_ATTR:
            return self._read_attr(handle, req)
        if op is WOp.ATTR_PREVIEWS:
            return self._attr_previews(handle, req)
        if op is WOp.CONVENTIONS:
            return read_conventions(handle, self.budget, req.paths, req.names, check=self.check)
        if op is WOp.LOCATE_ADDRS:
            return self._locate_addrs(handle, req)
        if op is WOp.READ_CELL:
            return self._read_cell(handle, req)
        raise ValueError(f"{op} is not a worker job")

    def _ping_info(self) -> dict[str, object]:
        """What PING reports: the process, whether any Qt module is loaded, the budget, the
        allocator policy it started with (``env_malloc``: its ``MallocLargeCache``, M3 contract
        3.7), the start hook that ran (``child_hook``), and the bytes held in ``read_scratch``
        with the number of live step jobs (``read_scratch``, ``steps_live``: 0 and 0 once every
        step job ended, so a search lease left behind shows; the memory session's step 11)."""
        qt = sorted(name for name in sys.modules if name.partition(".")[0] in QT_MODULES)
        return {
            "pid": os.getpid(),
            "pyside6": "PySide6" in sys.modules,
            "qt_modules": qt,
            "budget_total": self.budget.total,
            "files": len(self._files),
            "files_open": len(self._files),
            "threads": threading.active_count(),
            "env_malloc": os.environ.get(MALLOC_LARGE_CACHE_ENV),
            "child_hook": self.child_hook,
            "read_scratch": self.budget.used(READ_SCRATCH),
            "steps_live": len(self.live_steps()),
        }

    def _locate_addrs(self, handle: LocalH5File, req: WRequest) -> tuple[tuple[int, str], ...]:
        """``(address, path)`` of each requested address a hard link leads to, in request
        order (each once); one walk, stopped at its 10,000-link checks when cancelled."""
        if len(req.addrs) > LOCATE_ADDRS_MAX:
            raise ValueError(
                f"LOCATE_ADDRS carries {len(req.addrs):,} addresses; at most "
                f"{LOCATE_ADDRS_MAX:,} per request"
            )
        wanted = tuple(dict.fromkeys(int(a) for a in req.addrs))
        found = locate_addresses(handle, wanted, cancelled=self.interrupted)
        return tuple((addr, found[addr]) for addr in wanted if addr in found)

    def _read_cell(self, handle: LocalH5File, req: WRequest) -> tuple[str, bool]:
        """``(text, clipped)`` of one cell's full value (``group`` the dataset, ``index`` the
        cell, ``fields`` its top-level member or empty, ``name`` its dotted leaf, ``value`` the
        approved temporary raise). A raised one-chunk cache is released after the read."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        member = req.fields[0] if req.fields else None
        try:
            text = cell_text(
                self._slicer,
                handle,
                req.group,
                req.index,
                member=member,
                leaf=req.name,
                use_cache=False,
                allow_temporary_budget=req.value,
            )
        finally:
            if req.value > 0:  # the raise was approved for this read only
                handle.release_raised_cache(req.group)
        return text, len(text) > ATTR_TEXT_MAX

    def _page(self, handle: LocalH5File, req: WRequest) -> tuple[object, ...]:
        count = req.count if req.count > 0 else WORKER_PAGE_SIZE
        entries = child_entries(
            handle, req.group, req.start, min(count, MAX_PAGE_COUNT), cancelled=self.interrupted
        )
        nbytes = page_nbytes(entries.names, entries.kinds, entries.addrs.itemsize)
        return (
            entries.names,
            entries.kinds,
            entries.addrs,
            entries.index_type,
            entries.exhausted,
            nbytes,
        )

    def _badges(self, handle: LocalH5File, req: WRequest) -> tuple[object, ...]:
        out = BadgeRows()
        compute_badges(handle, req.group, req.rows, out, check=self.check, deadline=None)
        return (
            out.rows,
            out.badges,
            out.sizes,
            bytes(out.kinds),
            out.counts,
            out.errors,
            out.size_pending,
        )

    def _read_attr(self, handle: LocalH5File, req: WRequest) -> tuple[str, bool]:
        attr = read_attr(handle, req.group, req.name, self.budget, allow_temporary_budget=req.value)
        try:
            dtype = self._attr_dtype(handle, req.group, req.name)
            text = format_value(attr.value, dtype, max_chars=ATTR_TEXT_MAX)
        finally:
            attr.release()
        return text, len(text) > ATTR_TEXT_MAX

    @staticmethod
    def _attr_previews(
        handle: LocalH5File, req: WRequest
    ) -> tuple[tuple[str, str, bool, str | None], ...]:
        return vlen_attr_previews(handle, req.group)

    @staticmethod
    def _attr_dtype(handle: LocalH5File, path: str, name: str) -> DtypeInfo | None:
        """The attribute's type description (enum labels, float32 forms), from a metadata-only
        listing (no value is read: ``value_limit=0``); ``None`` if it cannot be found."""
        try:
            infos = list_attrs(handle, path, value_limit=0, total_limit=0)
        except Exception as exc:
            log.debug("attribute types of %r unavailable", path, exc_info=True)
            strip_exception(exc)
            return None
        for info in infos:
            if info.name == name:
                return info.dtype
        return None

    # ------------------------------------------------------------------ files
    def _handle_for(self, req: WRequest) -> LocalH5File:
        """The open handle of ``req.file_path``, opened on first use, checked against the UI
        process's ``file_key``. A handle opened on an older version of the file than the one
        the UI now shows (the UI refreshed it) is reopened; a file whose current version is
        not the one the UI opened raises :class:`FileChangedError`."""
        path = _norm(req.file_path)
        entry = self._files.get(path)
        if entry is not None and not keys_match(entry.handle.key, req.file_key, swmr=req.swmr):
            if entry.handle.modified():
                self._close_file(path)
                entry = None
            else:
                raise FileChangedError(
                    req.file_path, detail="the file on disk is not the version the UI opened"
                )
        if entry is None:
            handle = LocalH5File(
                req.file_path,
                self.budget,
                metadata_cache_max=WORKER_MDC_MAX,
                metadata_slack=WORKER_MDC_SLACK,
            )
            try:
                handle.open()
            except BaseException:
                handle.close()
                raise
            entry = _OpenFile(handle, self._clock())
            self._files[path] = entry
            if not keys_match(handle.key, req.file_key, swmr=req.swmr):
                raise FileChangedError(
                    req.file_path, detail="the file on disk is not the version the UI opened"
                )
        entry.last_used = self._clock()
        return entry.handle

    def _measure(self, req: WRequest) -> None:
        """Measure the metadata-cache reservation of the file ``req`` used again. Core measures
        it when a job starts (``LocalH5File.h5``), so what the job itself loaded (the 44 MiB
        local heap of a 2M-link old-style group on its first deep page) would otherwise reach
        ``worker_used`` only with the next job on that file, or never if none follows."""
        if not req.file_path:
            return
        entry = self._files.get(_norm(req.file_path))
        if entry is None or not entry.handle.is_open:
            return
        try:
            entry.handle.metadata_cache_status()
        except Exception as exc:  # a file that went away: the next job reports it
            log.debug("measuring the metadata cache of %r failed", req.file_path, exc_info=True)
            strip_exception(exc)

    def _drop_if_stale(self, file_path: str) -> None:
        """Close the handle of ``file_path`` if its file was deleted, replaced or changed."""
        path = _norm(file_path)
        entry = self._files.get(path)
        if entry is not None and (not entry.handle.alive() or entry.handle.modified()):
            self._close_file(path)

    def _close_file(self, path: str) -> bool:
        entry = self._files.pop(path, None)
        if entry is None:
            return False
        if self._slicer is not None:
            self._slicer.invalidate(entry.handle)  # its snapshots of this file go first
        try:
            entry.handle.close()
        except Exception:
            log.warning("closing %r in the background worker failed", path, exc_info=True)
        for key in [k for k in self._columns if k[0] == path]:
            del self._columns[key]
        for okey in [k for k in self._origins if k[0] == path]:
            del self._origins[okey]
        self._release_slicer_if_idle()  # never under a live step job (M4 contract 3.7)
        return True

    def _close_slicer(self) -> None:
        """Close READ_CELL's Slicer (its metadata snapshots go back to the budget)."""
        slicer, self._slicer = self._slicer, None
        if slicer is not None:
            try:
                slicer.close()
            except Exception:
                log.warning("closing the background worker's reader failed", exc_info=True)

    def _idle_timeout(self) -> float | None:
        if not self._files:
            return None
        oldest = min(f.last_used for f in self._files.values())
        return max(0.0, oldest + self._idle_close_s - self._clock())

    # ------------------------------------------------------------------ replies
    def _used(self) -> int:
        return self.budget.used()

    def _send_usage(self) -> None:
        """``WReply(rid=0)``: no job, only the new ``worker_used`` for the parent's mirror."""
        self._send(WReply(0, True, None, worker_used=self._used()))

    def _send(self, reply: WReply | WProgress) -> None:
        if self.parent_gone:
            return
        try:
            try:
                self._conn.send(reply)
            except (pickle.PicklingError, TypeError, AttributeError) as exc:
                # pickling happens before anything is written: send the failure instead (a
                # progress message answers nothing: it is dropped, the reply still comes)
                if isinstance(reply, WProgress):
                    log.warning("a progress message of request %d could not be sent", reply.rid)
                    strip_exception(exc)
                    return
                info = error_info(exc)
                self._conn.send(WReply(reply.rid, False, error=info, worker_used=reply.worker_used))
        except (EOFError, OSError, ValueError):
            self.stopped = True
            self.parent_gone = True


class _SerialConn:
    """The child's end of the pipe with ``send`` serialized, so a log record sent by
    :class:`_PipeLogHandler` never interleaves with a reply on the pipe."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()  # re-entrant: a record logged while pickling a reply

    def poll(self, timeout: float | None = 0.0) -> bool:
        return self._conn.poll(timeout)

    def recv(self) -> Any:
        return self._conn.recv()

    def send(self, obj: Any) -> None:
        with self._lock:
            self._conn.send(obj)


class _PipeLogHandler(logging.Handler):
    """Sends each record to the parent as a :class:`WLog` (the message with its traceback);
    a record that cannot be sent (the parent is gone) is dropped."""

    def __init__(self, conn: _SerialConn) -> None:
        super().__init__(logging.INFO)
        self._conn = conn
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._conn.send(WLog(record.levelno, record.name, self.format(record)))


def _forward_logs(conn: _SerialConn) -> Callable[[], None]:
    """Forward the ``tinyh5`` log records of this process at INFO and above to the parent
    (the level the parent's log file keeps); returns the function that stops it."""
    logger = logging.getLogger("tinyh5")
    handler = _PipeLogHandler(conn)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def stop() -> None:
        logger.removeHandler(handler)

    return stop


def _quiet_signals() -> None:
    """Ctrl+C in the terminal reaches the whole process group: the parent decides, so the
    child ignores SIGINT instead of dying with a traceback in the middle of a job."""
    with contextlib.suppress(ValueError, OSError):  # not the main thread / not supported
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def worker_main(
    conn: Connection,
    cancel_rid: Synchronized[int],
    budget_total: int,
    running_rid: Synchronized[int] | None = None,
) -> None:
    """Entry point of the spawned worker process ``tinyh5-worker``.

    ``conn``: the child's end of the duplex pipe; ``cancel_rid``: shared slot
    (``multiprocessing.Value("q", lock=False)``) holding the rid of the job to stop;
    ``budget_total``: the parent's ``worker`` account limit, the total of the child's own
    :class:`MemoryBudget` (at least ``MIN_TOTAL``); ``running_rid``: shared slot of the same
    kind this process writes the rid of its running job into (0 while idle). The start hook of
    :data:`CHILD_HOOK_ENV` runs once the log records reach the parent."""
    _quiet_signals()
    if sys.stderr is not None:
        with contextlib.suppress(Exception):  # no usable stderr (pythonw): no crash dumps
            faulthandler.enable(file=sys.stderr)
    serial = _SerialConn(conn)
    stop_forwarding = _forward_logs(serial)
    hook = os.environ.get(CHILD_HOOK_ENV) or None
    loop = WorkerLoop(
        serial,
        cancel_rid,
        MemoryBudget(max(MIN_TOTAL, int(budget_total))),
        running_rid=running_rid,
        child_hook=hook if run_child_hook(hook) else None,
    )
    try:
        loop.run()
    except Exception:
        log.exception("the background worker stopped on an internal error")
        raise
    finally:
        loop.close_all()
        stop_forwarding()
        with contextlib.suppress(OSError):
            conn.close()

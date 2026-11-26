"""Messages between the UI process and the worker child process (Qt-free, picklable).

The UI process sends :class:`WRequest` objects over one duplex ``multiprocessing`` pipe; the
child answers each job request with exactly one :class:`WReply` (control messages CANCEL,
SET_BUDGET, CLOSE_FILE and SHUTDOWN get none). Reply values by operation:

* ``PAGE``: ``(names, kinds, addrs, index_type, exhausted, nbytes)``, the fields of a core
  ``ChildEntries`` plus the producer-computed footprint (contract 3.6);
* ``BADGES``: ``(rows, badges, sizes, kinds, counts, errors, size_pending)``, the fields of a
  ``badges.BadgeRows`` (``kinds`` as ``bytes``);
* ``STORAGE_SIZE``: ``int``; ``COUNT``: ``int``; ``LOCATE``: ``int | None``;
* ``READ_ATTR``: ``(text, clipped)``, formatted in the child with ``describe.format_value``;
* ``ATTR_PREVIEWS``: a tuple of ``(name, preview, truncated, error)`` for each attribute of the
  object at ``group`` whose type holds variable-length data, with ``preview`` formatted in the
  child by ``describe.format_value(max_chars=PREVIEW_CHARS)`` (the I/O thread's listing does
  not read such values, contract 3.3);
* ``CONVENTIONS`` (M3 contract 3.5): a tuple of ``(path, name, text, error)`` for each attribute
  ``names`` asks for on each of ``paths`` (``"/"`` for the root); ``text`` decoded UTF-8 with
  escapes, ``None`` when the attribute is absent or longer than 4,096 characters;
* ``LOCATE_ADDRS``: a tuple of ``(address, path)`` for each of ``addrs`` (at most 4,096 per
  request) that one walk of the file's links found; addresses not found are absent;
* ``READ_CELL``: ``(text, clipped)``, the value at ``index`` of the dataset at ``group``
  (``fields``: its top-level member, ``name``: the dotted leaf, both empty for a plain
  dataset), formatted with ``describe.format_value`` like ``READ_ATTR``;
* ``PING``: the real worker answers a ``dict`` (``pid``, ``pyside6``, ``qt_modules``,
  ``budget_total``, ``files``, ``threads``, ``env_malloc``: the child's ``MallocLargeCache``
  or ``None``, ``read_scratch``: the bytes its ``read_scratch`` account holds, ``steps_live``:
  its live step jobs; ``WorkerClient.worker_info``), ``FakeWorker`` ``None``;
* ``SCAN`` (M4 contract 3.7, 4.2.6): a ``plot_types.ScanResult``; the request's ``spec`` is
  the dataset's ``plot_types.ScanSpec``. Before its reply the child may send any number of
  :class:`WProgress` messages for it, each carrying a ``plot_types.ScanPartial``;
* ``M4_RANGE``: a ``plot_types.ViewResult`` (``served=True, exact=True, level=0``); ``spec``
  is a ``plot_types.RangeSpec``.

Milestone 5a (contract 3.6, 3.7, 4.2.1, 4.2.5):

* ``EXPORT``: an ``export_types.DataExportDone`` once the part file was synced and moved onto
  its target with ``os.replace``; ``spec`` is the ``export_types.ExportSpec`` (its
  ``part_path`` is chosen by the UI process). Its :class:`WProgress` messages carry
  ``export_types.DataExportProgress``, at most every ``EXPORT_PROGRESS_MS``. A cancelled or
  failed export deletes its part file in the job's ``finally``;
* ``IMAGE_OVERVIEW``: an ``image_types.OverviewDone`` (the exact stats and the overview rows
  not yet sent as partials); ``spec`` is the ``image_types.OverviewSpec``; its progress
  messages carry ``image_types.OverviewPart`` (finished overview rows, at most every
  ``OVERVIEW_PARTIAL_MS``);
* ``IMAGE_REGION``: an ``image_types.RegionResult`` with ``values=None`` and ``route="worker"``
  (the child never holds a whole region); ``spec`` is the ``image_types.RegionRequest``; each
  finished band arrives first as one progress message carrying an ``image_types.RegionPart``,
  never throttled.

Milestone 5b (contract 3.3, 3.7, 4.2.8):

* ``SEARCH``: a ``search_types.SearchDone`` (the counters, the error samples, why it stopped
  and the hits not yet sent); ``spec`` is the ``search_types.SearchSpec``; its
  :class:`WProgress` messages carry ``search_types.SearchPart`` (at most every
  ``SEARCH_PROGRESS_MS`` of walking). A cancelled search answers ``Cancelled`` like any job.

``SCAN``, ``M4_RANGE``, ``EXPORT``, ``IMAGE_OVERVIEW``, ``IMAGE_REGION`` and ``SEARCH`` are the
step jobs of :data:`STEP_OPS`: the child runs them one bounded step at a time, interleaved with
other jobs (M4 contract 3.7, M5a rule 55, 5b rule 67). Like every job they get exactly one
:class:`WReply`, and a client never sends one again to a new process
(``worker_client.WORKER_RESTARTED``).

The real worker also sends ``WReply(rid=0, ok=True)`` usage updates after closing files without
a job (idle close, ``CLOSE_FILE``); no job has rid 0 and ``WorkerClient`` consumes them. It
forwards its log records as :class:`WLog` messages, which ``WorkerClient`` logs under
``tinyh5.worker`` (they answer no request).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from tinyh5.services.errorinfo import ErrorInfo

__all__ = [
    "CONTROL_OPS",
    "JOB_OPS",
    "STEP_OPS",
    "WLog",
    "WOp",
    "WProgress",
    "WReply",
    "WRequest",
]


class WOp(StrEnum):
    COUNT = "count"
    PAGE = "page"
    LOCATE = "locate"
    BADGES = "badges"
    STORAGE_SIZE = "storage_size"
    READ_ATTR = "read_attr"
    ATTR_PREVIEWS = "attr_previews"
    CONVENTIONS = "conventions"
    LOCATE_ADDRS = "locate_addrs"
    READ_CELL = "read_cell"
    SCAN = "scan"
    M4_RANGE = "m4_range"
    EXPORT = "export"
    IMAGE_OVERVIEW = "image_overview"
    IMAGE_REGION = "image_region"
    SEARCH = "search"
    CLOSE_FILE = "close_file"
    SET_BUDGET = "set_budget"
    CANCEL = "cancel"
    PING = "ping"
    SHUTDOWN = "shutdown"


#: Operations that run as a job in the child and get exactly one reply.
JOB_OPS: Final = frozenset(
    {
        WOp.COUNT,
        WOp.PAGE,
        WOp.LOCATE,
        WOp.BADGES,
        WOp.STORAGE_SIZE,
        WOp.READ_ATTR,
        WOp.ATTR_PREVIEWS,
        WOp.CONVENTIONS,
        WOp.LOCATE_ADDRS,
        WOp.READ_CELL,
        WOp.SCAN,
        WOp.M4_RANGE,
        WOp.EXPORT,
        WOp.IMAGE_OVERVIEW,
        WOp.IMAGE_REGION,
        WOp.SEARCH,
        WOp.PING,
    }
)
#: Jobs the child runs as resumable steps (a generator per job, M4 contract 3.7; the export and
#: the image jobs of M5a 3.7; the whole-file search of 5b 3.7); a subset of :data:`JOB_OPS`. A
#: client must never send one of them again to a new process (one it starts after ending the
#: old one itself): the job would start over at its first row, so it is failed with
#: ``worker_client.WORKER_RESTARTED`` instead.
STEP_OPS: Final = frozenset(
    {WOp.SCAN, WOp.M4_RANGE, WOp.EXPORT, WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION, WOp.SEARCH}
)
#: Operations the child applies as soon as it reads them (no reply).
CONTROL_OPS: Final = frozenset({WOp.CLOSE_FILE, WOp.SET_BUDGET, WOp.CANCEL, WOp.SHUTDOWN})


@dataclass(frozen=True, slots=True)
class WRequest:
    rid: int
    op: WOp
    file_path: str = ""
    #: ``(size, mtime_ns, inode, dev)`` of the file as the UI process opened it.
    file_key: tuple[int, int, int, int] = (0, 0, 0, 0)
    swmr: bool = False  #: compare only ``(inode, dev)`` of ``file_key``
    group: str = ""  #: group path (COUNT, PAGE, LOCATE, BADGES) or object path (others)
    start: int = 0
    count: int = 0
    #: LOCATE: child name; READ_ATTR: attribute name; READ_CELL: the dotted leaf (or empty)
    name: str = ""
    rows: tuple[tuple[int, str, int], ...] = ()  #: BADGES: ``(row, name, Kind)``
    #: SET_BUDGET: total; READ_ATTR and READ_CELL: allow_temporary_budget
    value: int = 0
    priority: int = 0  #: a Priority value; the child runs the lowest priority first
    #: CONVENTIONS: dataset and scale paths (``"/"`` for the root)
    paths: tuple[str, ...] = ()
    #: CONVENTIONS: the attribute names wanted on each of ``paths``
    names: tuple[str, ...] = ()
    #: LOCATE_ADDRS: object addresses (at most 4,096 per request)
    addrs: tuple[int, ...] = ()
    #: READ_CELL: the cell's index, one int per dimension of the dataset
    index: tuple[int, ...] = ()
    #: READ_CELL: the top-level member holding the cell's leaf (empty for a plain dataset)
    fields: tuple[str, ...] = ()
    #: SCAN: a ``plot_types.ScanSpec``; M4_RANGE: a ``plot_types.RangeSpec``; EXPORT: an
    #: ``export_types.ExportSpec``; IMAGE_OVERVIEW: an ``image_types.OverviewSpec``;
    #: IMAGE_REGION: an ``image_types.RegionRequest``; SEARCH: a ``search_types.SearchSpec``
    #: (plain, picklable records); ``None`` for every other operation
    spec: object = None


@dataclass(frozen=True, slots=True, eq=False)
class WReply:
    rid: int
    ok: bool
    value: object = None
    error: ErrorInfo | None = None
    worker_used: int = 0  #: the child's ``budget.used()`` when the reply was made
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class WProgress:
    """A partial result of the running step job ``rid`` (a :data:`STEP_OPS` job), sent before
    its one :class:`WReply` and at most once per step (M4 contract 3.7). It answers nothing: the
    request stays outstanding until its reply."""

    rid: int
    #: SCAN: a ``plot_types.ScanPartial``; EXPORT: an ``export_types.DataExportProgress``;
    #: IMAGE_OVERVIEW: an ``image_types.OverviewPart``; IMAGE_REGION: an
    #: ``image_types.RegionPart``; SEARCH: a ``search_types.SearchPart``
    value: object
    worker_used: int  #: the child's ``budget.used()`` when the progress was made
    files_open: int  #: open file handles in the child (PING reports them too)


@dataclass(frozen=True, slots=True)
class WLog:
    """A log record of the worker process, for the UI process's log."""

    level: int  #: ``logging`` level number
    name: str  #: the child's logger name, e.g. ``"tinyh5.services.worker_main"``
    message: str  #: the formatted message, followed by its traceback if it has one

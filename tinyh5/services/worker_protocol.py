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
* ``PING``: the real worker answers a ``dict`` (``pid``, ``pyside6``, ``qt_modules``,
  ``budget_total``, ``files``, ``threads``; ``WorkerClient.worker_info``), ``FakeWorker`` ``None``.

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

__all__ = ["CONTROL_OPS", "JOB_OPS", "WLog", "WOp", "WReply", "WRequest"]


class WOp(StrEnum):
    COUNT = "count"
    PAGE = "page"
    LOCATE = "locate"
    BADGES = "badges"
    STORAGE_SIZE = "storage_size"
    READ_ATTR = "read_attr"
    ATTR_PREVIEWS = "attr_previews"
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
        WOp.PING,
    }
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
    name: str = ""  #: LOCATE: child name; READ_ATTR: attribute name
    rows: tuple[tuple[int, str, int], ...] = ()  #: BADGES: ``(row, name, Kind)``
    value: int = 0  #: SET_BUDGET: total; READ_ATTR: allow_temporary_budget
    priority: int = 0  #: a Priority value; the child runs the lowest ``(priority, rid)``


@dataclass(frozen=True, slots=True, eq=False)
class WReply:
    rid: int
    ok: bool
    value: object = None
    error: ErrorInfo | None = None
    worker_used: int = 0  #: the child's ``budget.used()`` when the reply was made
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class WLog:
    """A log record of the worker process, for the UI process's log."""

    level: int  #: ``logging`` level number
    name: str  #: the child's logger name, e.g. ``"tinyh5.services.worker_main"``
    message: str  #: the formatted message, followed by its traceback if it has one

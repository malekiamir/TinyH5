"""Badges, sizes and refined kinds of tree rows (Qt-free; I/O thread and worker child).

The tree asks for the rows it painted. For each row :func:`compute_badges` describes the
object with :func:`~tinyh5.core.nodeinfo.inspect_node` and records:

* the badge text (``"float32 · 4096×4096×300"``, ``"12 items"``, ``"→ /target"``,
  ``"broken → /target"``; ``"can't read"`` when the row cannot be described);
* the dataset's storage size, or -1 (groups, links, unknown); a dataset whose chunk grid
  exceeds :data:`~tinyh5.core.nodeinfo.STORAGE_SIZE_IO_MAX_CHUNKS` is not sized here
  (``H5Dget_storage_size`` walks the chunk index holding the GIL: 95-112 ms at 1.6 million
  chunks [C1]) and goes to ``size_pending`` instead;
* the refined kind: a soft link whose target cannot be reached becomes ``BROKEN``, a
  user-defined link ``USER_LINK``; external links are never resolved here (the badge shows the
  stored target, ``→ file.h5:/path``), so a missing or unreachable external file never costs
  anything while browsing;
* the child count of groups that track and index creation order (0.13-0.19 ms at 500,000
  links [G8]); other groups get -1 (counting them may take 345-457 ms, so the tree asks the
  worker for those, contract 7.2).

Milestone 5b (contract 4.2.7, 5.4): a group whose ``pandas_type`` names a pandas key (read by
``inspect_node``: one ``H5Aexists`` and one fixed-length read per group row) gets "pandas
DataFrame", "pandas Series" or "pandas table" before its count text ("pandas DataFrame · 9
items"; :func:`pandas_badge`).

The same function runs on the I/O thread (``io_context.job_badges``, sliced at
:data:`BADGE_SLICE_MS` with ``Continue``) and in the worker child (``WOp.BADGES`` for files whose
local heap does not fit the metadata cache, contract 7.1).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final

from tinyh5.core.adapters import table_kind
from tinyh5.core.errors import FileChangedError, FileGoneError, TinyH5Error
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    NodeInfo,
    NodeKind,
    count_children,
    inspect_node,
)
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.types import Kind

__all__ = [
    "BADGE_SLICE_MS",
    "UNREADABLE_BADGE",
    "BadgeRows",
    "child_path",
    "compute_badges",
    "pandas_badge",
    "refined_kind",
]

#: Wall time after which a badge job on the I/O thread returns the rows done so far and
#: continues later (contract 3.3, work-unit rule).
BADGE_SLICE_MS: Final = 20.0
#: Badge of a row that could not be described (its ErrorInfo is in ``BadgeRows.errors``).
UNREADABLE_BADGE: Final = "can't read"

#: Row kinds a badge may refine: hard-link kinds (an UNKNOWN row whose header reads after all
#: becomes what it is) and link kinds (SOFT -> BROKEN, ...). Other kinds (CYCLE, file rows,
#: MORE rows) keep the kind the tree gave them.
_REFINABLE: Final = frozenset(
    {
        Kind.UNKNOWN,
        Kind.GROUP,
        Kind.DATASET,
        Kind.DATATYPE,
        Kind.SOFT,
        Kind.EXTERNAL,
        Kind.BROKEN,
        Kind.USER_LINK,
    }
)
_KIND_OF_NODE: Final = {
    NodeKind.GROUP: Kind.GROUP,
    NodeKind.DATASET: Kind.DATASET,
    NodeKind.DATATYPE: Kind.DATATYPE,
    NodeKind.SOFT_LINK: Kind.SOFT,
    NodeKind.EXTERNAL_LINK: Kind.EXTERNAL,
    NodeKind.BROKEN_LINK: Kind.BROKEN,
    NodeKind.UNKNOWN_LINK: Kind.USER_LINK,
}


#: The word of a pandas key's group badge, by table kind (5.4).
_PANDAS_WORDS: Final = {
    "pandas_frame": "pandas DataFrame",
    "pandas_series": "pandas Series",
    "pandas_frame_table": "pandas table",
    "pandas_series_table": "pandas table",
}


def pandas_badge(pandas_type: str | None, count_text: str | None = None) -> str | None:
    """5.4's tree badge of a pandas key's group: "pandas DataFrame" / "pandas Series" /
    "pandas table", then " · " and ``count_text`` (the group's count text) when given;
    ``None`` for a group that is no pandas key (other storers included)."""
    kind = table_kind(pandas_type)
    if kind is None:
        return None
    word = _PANDAS_WORDS[kind]
    return f"{word} · {count_text}" if count_text else word


@dataclass(slots=True)
class BadgeRows:
    """Results accumulated for one batch of rows (the caller builds a ``BadgeBatch`` from
    it); every list is parallel to ``rows``. Field order is part of the worker protocol
    (``WOp.BADGES`` replies carry these fields as a tuple)."""

    rows: list[int] = field(default_factory=list)
    badges: list[str] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)  #: -1: unknown or not applicable
    kinds: bytearray = field(default_factory=bytearray)  #: refined Kind per row
    counts: list[int] = field(default_factory=list)  #: child count of groups, else -1
    errors: dict[int, ErrorInfo] = field(default_factory=dict)  #: row -> why "can't read"
    size_pending: list[int] = field(default_factory=list)  #: rows sized by the worker [C1]

    def __len__(self) -> int:
        return len(self.rows)


def child_path(group: str, name: str) -> str:
    """The path of link ``name`` in ``group`` (``"/"`` + name for the root)."""
    return f"{group.rstrip('/')}/{name}"


def refined_kind(requested: int, info: NodeInfo) -> int:
    """The row kind after describing it: what ``info`` says for hard links and links,
    ``requested`` for kinds a badge does not decide (CYCLE rows stay cycles)."""
    try:
        kind = Kind(requested)
    except ValueError:
        return requested
    if kind not in _REFINABLE:
        return int(kind)
    return int(_KIND_OF_NODE.get(info.kind, kind))


def compute_badges(
    handle: FileHandle,
    group: str,
    rows: Sequence[tuple[int, str, int]],
    out: BadgeRows,
    *,
    check: Callable[[], None],
    deadline: float | None = None,
) -> int:
    """Describe ``rows`` (``(row, name, Kind)`` of links in ``group``) in order and append the
    results to ``out``; returns how many rows were done.

    ``check()`` runs before every row and raises to cancel (``CancelToken.check`` on the I/O
    thread, the cancel flag in the worker child). With ``deadline`` (a ``time.perf_counter()``
    value) the work stops before the next row once the deadline has passed; at least one row is
    done per call, so a caller that continues with the rest always makes progress. A row that
    cannot be described gets the badge "can't read", size -1, its kind unchanged and its
    :class:`ErrorInfo` in ``out.errors``; :class:`FileChangedError` and :class:`FileGoneError`
    end the batch (raised), since every later row would fail the same way. Thread: the thread
    that owns ``handle``.
    """
    done = 0
    for row, name, kind in rows:
        check()
        if done and deadline is not None and time.perf_counter() > deadline:
            break
        _one_row(handle, group, int(row), name, int(kind), out=out)
        done += 1
    return done


def _one_row(
    handle: FileHandle, group: str, row: int, name: str, kind: int, *, out: BadgeRows
) -> None:
    path = child_path(group, name)
    try:
        info = inspect_node(
            handle,
            path,
            resolve_links=kind != Kind.EXTERNAL,
            storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS,
        )
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error as exc:
        out.rows.append(row)
        out.badges.append(UNREADABLE_BADGE)
        out.sizes.append(-1)
        out.kinds.append(kind & 0xFF)
        out.counts.append(-1)
        out.errors[row] = error_info(exc, file_path=handle.path, object_path=path)
        return
    refined = refined_kind(kind, info)
    count = -1
    if (
        refined == Kind.GROUP
        and info.kind is NodeKind.GROUP
        and info.index_type == "creation_order"
    ):
        try:
            count = count_children(handle, path)
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:  # the badge stays without a count; the row is still described
            count = -1
        else:
            info = dataclasses.replace(info, child_count=count)
    size = -1
    if info.kind is NodeKind.DATASET:
        if info.storage_pending:
            out.size_pending.append(row)
        else:
            size = info.storage_bytes
    badge = info.badge
    if info.kind is NodeKind.GROUP and info.link is None:
        count_text = badge if info.child_count is not None else None
        badge = pandas_badge(info.pandas_type, count_text) or badge
    out.rows.append(row)
    out.badges.append(badge)
    out.sizes.append(size)
    out.kinds.append(refined & 0xFF)
    out.counts.append(count)

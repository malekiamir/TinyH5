"""State and jobs of the interactive I/O thread (Qt-free; I/O thread only).

:class:`IoContext` owns every :class:`~tinyh5.core.filehandle.LocalH5File` of the UI process:
they are opened, used, closed and last referenced on the I/O thread, so no h5py object, file
handle or core exception ever reaches the UI thread [G3][G4]. It also keeps what the thread
learns about each file: the index each listed group iterates (group hints), the metadata-cache
cap it raised (contract 7.1), whether the file holds a local heap too large for any cap
(``huge_heap``), the liveness state last reported and the file root's fixed-size convention
attributes (:meth:`IoContext.root_attrs`, M3 contract 4.2.8).

The context owns one :class:`~tinyh5.core.slicer.Slicer` for the thread (:attr:`IoContext.slicer`,
with its own ``BlockCache``): every grid read of ``grid_jobs`` goes through it, and
:func:`job_inspect` shares its NodeInfo snapshots, so the Inspector, the summary and the grid
describe a dataset with one object (M3 contract 4.2.8 [RD6][UX2]). Its snapshots are charged to
``decoded_strings`` while their file is open; closing or refreshing a file drops what the Slicer
knows about it, and :meth:`IoContext.close_all` closes the Slicer before the handles.

Milestone 4 (contract 4.2.7, 3.9): with a ``cache_root`` the context owns the plot's disk cache
(:attr:`IoContext.plot_cache`, one :class:`~tinyh5.services.plot_cache.PlotCache`; without a
root the disk cache is off and nothing is written) and at most :data:`PYRAMID_READERS_MAX` open
:class:`~tinyh5.core.pyramidfile.PyramidReader` s of its files (:meth:`IoContext.pyramid_reader`,
least recently used closed first), which :meth:`IoContext.close_readers` and
:meth:`IoContext.close_all` (before the handles) close. The first use of the cache in a session
removes temporary files older than ``TEMP_MAX_AGE_S`` (writers that died, 3.9). Milestone 5b
(contract 3.5.3): :meth:`IoContext.set_plot_cache_root` moves the cache to another folder (the
old folder's readers closed; ``job_plot_cache(op="clear_root")`` empties it). Its inspect job
(contract 3.6.1) resolves a table target (``"<group>\\x00table"``) through the Slicer and
marks a pandas key's group with its table kind and notes, or the note of why it stays raw.

The ``job_*`` functions are the units ``BrowseService`` submits to the ``IoService``, always as
``functools.partial(job, **plain_values)``; each runs on the I/O thread as ``job(ctx, token)``
and returns plain records of ``services/types.py`` (the payload rule of contract 3.3).

Metadata-cache tuning (7.1): after every job that opened a group, :meth:`IoContext.tune_metadata`
compares the bytes HDF5 caches with the cap applied. A cache holding more than its cap holds an
entry larger than the cap (a local heap: 44 MiB for 2,000,004 links), and every lookup in that
group reloads it (28-30 ms per row instead of 0.07-0.3 ms [G7][T9]); the cap is then raised to
``round_up(cur_size + MDC_HEADROOM, 4 MiB)``, which costs no memory beyond what the page already
loaded [G7c]. A heap that cannot fit under the ceiling marks the file ``huge_heap``: its badges
go to the worker. The trigger is the bytes cached, never HDF5's adaptive maximum, so files whose
entries fit never reconfigure the cache [C11].
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from tinyh5.core.adapters import metadata_reason, split_target, table_kind, table_target
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.dtypes import DtypeInfo
from tinyh5.core.errors import (
    BrokenLinkError,
    BudgetExceededError,
    FileChangedError,
    FileGoneError,
    TableRefusedError,
    TinyH5Error,
)
from tinyh5.core.filehandle import MDC_CEILING, MDC_HEADROOM, MDC_MAX_SIZE, FileHandle, LocalH5File
from tinyh5.core.nodeinfo import (
    DEFAULT_MAX_ATTRS,
    STORAGE_SIZE_IO_MAX_CHUNKS,
    AttrInfo,
    ChildEntries,
    NodeInfo,
    NodeKind,
    child_entries,
    count_children,
    inspect_node,
    list_attrs,
    read_attr,
)
from tinyh5.core.pyramidfile import PyramidReader
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import KiB, MiB, ceil_div, fmt_shape, measure_graph_bytes
from tinyh5.services.badges import BADGE_SLICE_MS, BadgeRows, compute_badges
from tinyh5.services.colspec import CONVENTION_NAMES
from tinyh5.services.describe import PREVIEW_CHARS, format_value
from tinyh5.services.errorinfo import error_info
from tinyh5.services.page_cost import PAGE_SIZE
from tinyh5.services.plot_cache import CACHE_CAP_DEFAULT, PlotCache
from tinyh5.services.requests import CancelToken, Continue, ViewKey
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.types import (
    AttrList,
    AttrRow,
    AttrValue,
    BadgeBatch,
    FileOpened,
    FileState,
    FileStateEvent,
    GroupCount,
    GroupHint,
    IndexKind,
    Inspected,
    PageData,
)

__all__ = [
    "ATTR_TEXT_MAX",
    "EXTERNAL_NOT_CHECKED_NOTE",
    "EXTERNAL_STAT_TIMEOUT_S",
    "MDC_RAISE_STEP",
    "PYRAMID_READERS_MAX",
    "RAW_TABLE_PREFIX",
    "ROOT_ATTR_VALUE_LIMIT",
    "TABLE_MEMORY_NOTE",
    "IoContext",
    "attr_text_nbytes",
    "external_target_folder",
    "job_attr_value",
    "job_attrs",
    "job_badges",
    "job_check_files",
    "job_close",
    "job_count",
    "job_inspect",
    "job_open",
    "job_page",
    "job_refresh",
    "listed_conventions",
    "page_nbytes",
]

log = logging.getLogger(__name__)

#: Characters of a full attribute value ("Show more"); longer values are clipped.
ATTR_TEXT_MAX: Final = 1_000_000
#: A raised metadata-cache cap is a multiple of this (contract 7.1).
MDC_RAISE_STEP: Final = 4 * MiB
#: How long the I/O thread waits for an external link's target folder to answer a stat before
#: it opens the target file (a hung mount would otherwise block the thread inside HDF5).
EXTERNAL_STAT_TIMEOUT_S: Final = 1.0
EXTERNAL_NOT_CHECKED_NOTE: Final = (
    "The target file's storage did not answer within 1 s, so it was not opened."
)
#: Bytes of each fixed-size root attribute :meth:`IoContext.root_attrs` keeps (convention names
#: only; M3 contract 4.2.8).
ROOT_ATTR_VALUE_LIMIT: Final = 4 * KiB
#: Open plot cache readers kept by :meth:`IoContext.pyramid_reader` (contract 4.2.7).
PYRAMID_READERS_MAX: Final = 8
#: Group hints kept per file (index type of listed groups); the oldest are forgotten first.
_MAX_HINTS_PER_FILE: Final = 4_096
#: Link kinds of inspected paths kept per file (see ``_OpenFile.link_kinds``).
_MAX_LINK_KINDS_PER_FILE: Final = 256
# What the "Show more" popup holds per value text besides the Python string, measured with
# malloc_zone_statistics (Qt 6.9.3, macOS arm64) for three 1,000,001-character texts:
#: Qt's text document per line beyond its UTF-16 text (block and layout): 574-595 B measured.
_TEXT_BLOCK_BYTES: Final = 600
#: The popup's list of inserted line breaks: 198,248 B for 5,396 breaks.
_TEXT_BREAK_BYTES: Final = 37
#: Average display line the popup splits a long line into (at most 200 characters, after the
#: last ", " or space): 185 for numbers (1,000,001 characters in 5,397 lines), 200 without
#: separators.
_TEXT_LINE_CHARS: Final = 180
_TEXT_FIXED_BYTES: Final = 64
#: The note of a pandas key shown as raw HDF5 starts with this (5.4).
RAW_TABLE_PREFIX: Final = "Shown as raw HDF5: "
#: A key whose column labels do not fit in the budget now (3.6.1; not cached, planned again).
TABLE_MEMORY_NOTE: Final = RAW_TABLE_PREFIX + "its column labels do not fit in memory now."
#: Display lines the popup's editor holds at most (``tinyh5.ui.inspector.attributes.
#: DISPLAY_BLOCKS_MAX``; services must not import the UI, so the value is repeated here):
#: the per-line overhead is charged for these only.
_TEXT_LINES_MAX: Final = 10_000


def attr_text_nbytes(text: str) -> int:
    """Bytes a "Show more" value text holds while the popup shows it (reserved in
    ``decoded_strings``): the Python string itself, the editor's UTF-16 copy with its inserted
    line breaks, Qt's per-line document overhead and the popup's break positions. Lines are
    the text's own plus the display lines its long lines are split into (estimated from
    :data:`_TEXT_LINE_CHARS`), at most :data:`_TEXT_LINES_MAX` of them: the popup shows only
    that many. O(1) apart from one ``str.count``.

    Measured against the popup (three 1,000,001-character texts): held 7.33 / 7.17 / 56.7 MB
    (numbers, no separators, 91,819 short lines); this gives 7.55 / 7.55 / 62.6 MB, where
    ``4 × len + 64`` gave 4.0 MB for each."""
    n = len(text)
    # A UCS-4 string may hold characters outside the BMP: two UTF-16 units each in Qt.
    units = 2 * n if sys.getsizeof(text) >= 4 * n else n
    breaks = n // _TEXT_LINE_CHARS
    lines = min(text.count("\n") + 1 + breaks, _TEXT_LINES_MAX)
    return (
        sys.getsizeof(text)
        + 2 * (units + breaks)
        + _TEXT_BLOCK_BYTES * lines
        + _TEXT_BREAK_BYTES * breaks
        + _TEXT_FIXED_BYTES
    )


def page_nbytes(names: Sequence[str], kinds: bytes, addrs_itemsize: int) -> int:
    """Footprint of a page in the tree's store (contract 3.6): the name strings and their
    list slots, the kinds, the addresses and the node's ``sizes`` slots."""
    n = len(names)
    return sum(map(sys.getsizeof, names)) + 8 * n + len(kinds) + addrs_itemsize * n + 8 * n


def external_target_folder(source_file: str, filename: str) -> str:
    """The folder of an external link's target file: its own folder when the stored name is
    absolute, else the folder of the file holding the link joined with the stored name."""
    if os.path.isabs(filename):
        return os.path.dirname(filename) or filename
    base = os.path.dirname(os.path.abspath(source_file))
    return os.path.dirname(os.path.join(base, filename)) or base


def _round_up(n: int, step: int) -> int:
    return ceil_div(n, step) * step


def listed_conventions(
    handle: FileHandle, path: str, wanted: Callable[[str], bool], *, value_limit: int
) -> tuple[dict[str, object], frozenset[str]]:
    """``(fixed values, variable-length names)`` of the attributes of ``path`` whose names
    ``wanted`` accepts, from one core ``list_attrs`` that reads no variable-length data
    (``read_vlen=False``: ``H5Aread`` of such data holds the GIL for the whole read and cannot be
    sized first, M2 contract 3.3). A fixed-size value of at most ``value_limit`` bytes is
    returned as core read it; a value holding variable-length data is named in the second item
    (``WOp.CONVENTIONS`` reads it in the worker, M3 contract 3.5). Attributes that cannot be read,
    that are empty, larger than ``value_limit`` or that hold references (h5py objects, which
    must not leave this thread) are left out. Thread: I/O. Raises what ``list_attrs`` raises."""
    fixed: dict[str, object] = {}
    vlen: set[str] = set()
    for attr in list_attrs(handle, path, value_limit=value_limit, read_vlen=False):
        if attr.error is not None or not wanted(attr.name):
            continue
        dtype = attr.dtype
        if dtype is not None and dtype.has_refs:
            continue
        holds_vlen = dtype is not None and (dtype.has_vlen or dtype.is_object)
        if holds_vlen and attr.truncated:
            vlen.add(attr.name)
        elif not attr.truncated and attr.value is not None:
            fixed[attr.name] = attr.value
    return fixed, frozenset(vlen)


@dataclass(eq=False)
class _OpenFile:
    handle: LocalH5File
    path: str
    huge_heap: bool = False
    state: FileState = "ok"
    hints: dict[str, IndexKind] = field(default_factory=dict)
    #: Kind of the last link of recently inspected paths (unresolved), so an attribute job
    #: knows without describing the object again whether it would open an external file.
    link_kinds: dict[str, NodeKind] = field(default_factory=dict)
    #: The root's fixed-size convention attributes (``None``: not read yet; M3 4.2.8).
    root_attrs: dict[str, object] | None = None


class IoContext:
    """Everything the I/O thread owns. Every method runs on the I/O thread (in manual mode:
    the thread that runs the jobs); none is thread-safe.

    :attr:`slicer` is created on first use (``Slicer(budget)``, its own BlockCache); closing or
    refreshing a file first makes it forget the file (``Slicer.invalidate``), and
    :meth:`close_all` closes it before the handles, which returns its NodeInfo snapshots and
    cached blocks to the budget (M3 contract 4.2.8).

    ``mdc_ceiling`` and ``handle_mdc_max`` are test hooks for contract 7.1: the highest cap
    :meth:`tune_metadata` may apply and the cap each handle starts with.

    ``cache_root`` is the plot's disk-cache folder (``AppPaths.cache_dir / "pyramids"``); with
    ``None`` (the default, every test and custom factory) the disk cache is off: no cache file
    is looked up, read or written, and ``AppPaths.default()`` is never used as a fallback
    (M4 contract 4.2.7, 13 L-4).
    """

    def __init__(
        self,
        budget: MemoryBudget,
        *,
        stat_probe: StatProbe | None = None,
        mdc_ceiling: int = MDC_CEILING,
        handle_mdc_max: int = MDC_MAX_SIZE,
        cache_root: Path | None = None,
    ) -> None:
        if not 0 < handle_mdc_max <= mdc_ceiling <= MDC_CEILING:
            raise ValueError(
                "need 0 < handle_mdc_max <= mdc_ceiling <= MDC_CEILING, got "
                f"handle_mdc_max={handle_mdc_max}, mdc_ceiling={mdc_ceiling}"
            )
        self.budget = budget
        self.stat_probe = stat_probe
        self.mdc_ceiling = int(mdc_ceiling)
        self.handle_mdc_max = int(handle_mdc_max)
        self._files: dict[int, _OpenFile] = {}
        self._slicer: Slicer | None = None
        self._cache_root: Path | None = None if cache_root is None else Path(cache_root)
        self._cache_cap = CACHE_CAP_DEFAULT
        self._plot_cache: PlotCache | None = None
        self._cache_cleaned = False
        #: cache path -> open reader, least recently used first
        self._readers: OrderedDict[str, PyramidReader] = OrderedDict()

    # ------------------------------------------------------------------ plot cache
    @property
    def cache_root(self) -> Path | None:
        """The disk cache's folder, or ``None`` (the disk cache is off). Thread: any."""
        return self._cache_root

    @property
    def plot_cache(self) -> PlotCache | None:
        """The plot's disk cache (one :class:`PlotCache` with the current cap), or ``None``
        when the context has no ``cache_root``. Its first use in a session removes temporary
        files older than ``TEMP_MAX_AGE_S`` (3.9; failures are only logged). Thread: I/O."""
        if self._cache_root is None:
            return None
        cache = self._plot_cache
        if cache is None:
            cache = self._plot_cache = PlotCache(self._cache_root, self._cache_cap)
        if not self._cache_cleaned:
            self._cache_cleaned = True
            try:
                cache.cleanup_temps()
            except Exception:  # cleaning saves disk only: the plot goes on
                log.warning("cleaning the plot cache %s failed", self._cache_root, exc_info=True)
        return cache

    def set_plot_cache_cap(self, cap: int) -> None:
        """The disk cache's cap in bytes (0: nothing is written) for later lookups and
        decisions. Thread: I/O."""
        cap = int(cap)
        if cap < 0:
            raise ValueError(f"the plot cache cap must not be negative, not {cap}")
        self._cache_cap = cap
        if self._plot_cache is not None:
            self._plot_cache.cap = cap

    def set_plot_cache_root(self, root: Path | None) -> None:
        """Use ``root`` as the plot's disk-cache folder from now on (``None``: no disk cache;
        Milestone 5b contract 3.5.3, 4.2.5). The readers of the old root's files are closed;
        later lookups, decisions and every ``PlotOpened.cache_dir`` use the new root with the
        current cap, and its first use removes its temporaries older than ``TEMP_MAX_AGE_S``.
        The old root's files are not touched here (``job_plot_cache(op="clear_root")``). A
        root spelled as the current one changes nothing. Thread: I/O."""
        new = None if root is None else Path(root)
        old = self._cache_root
        if new is not None and (not new.is_absolute() or "\x00" in str(new)):
            raise ValueError(f"a plot cache root is an absolute folder path, not {str(new)!r}")
        if old is not None and new is not None and _same_text(old, new):
            return
        if old is not None:
            self.close_readers([p for p in self._readers if _same_text(Path(p).parent, old)])
        self._cache_root = new
        self._plot_cache = None
        self._cache_cleaned = False

    def pyramid_reader(self, path: str) -> PyramidReader:
        """The open :class:`PyramidReader` of the cache file ``path``, opened on first use; at
        most :data:`PYRAMID_READERS_MAX` stay open (the least recently used is closed first).
        Raises what opening raises (``FileNotFoundError``, ``CacheFileError``); nothing is kept
        then. Thread: I/O."""
        key = os.fspath(path)
        reader = self._readers.get(key)
        if reader is not None and not reader.closed:
            self._readers.move_to_end(key)
            return reader
        self._readers.pop(key, None)
        reader = PyramidReader(key)
        self._readers[key] = reader
        while len(self._readers) > PYRAMID_READERS_MAX:
            _, oldest = self._readers.popitem(last=False)
            _close_reader(oldest)
        return reader

    def close_readers(self, paths: Collection[str]) -> None:
        """Close the readers of the cache files ``paths`` (unknown ones are ignored).
        Thread: I/O."""
        for path in paths:
            reader = self._readers.pop(os.fspath(path), None)
            if reader is not None:
                _close_reader(reader)

    def reader_paths(self) -> list[str]:
        """Cache files with an open reader, least recently used first (tests)."""
        return list(self._readers)

    @property
    def slicer(self) -> Slicer:
        """The I/O thread's Slicer (and its BlockCache), created on first use. Thread: I/O."""
        if self._slicer is None:
            self._slicer = Slicer(self.budget)
        return self._slicer

    def root_attrs(self, file_id: int) -> dict[str, object]:
        """The fixed-size convention attributes (``colspec.CONVENTION_NAMES``) of the file's
        root of at most :data:`ROOT_ATTR_VALUE_LIMIT` bytes each, read once per file and kept
        until it is closed or refreshed (a copy of the dict is returned). Variable-length ones
        are not read here (no ``H5Aread`` of variable-length data on this thread). A root whose
        attributes cannot be listed gives ``{}``; a changed or gone file raises. Thread: I/O."""
        entry = self._entry(file_id)
        if entry.root_attrs is None:
            try:
                fixed, _ = listed_conventions(
                    entry.handle,
                    "/",
                    CONVENTION_NAMES.__contains__,
                    value_limit=ROOT_ATTR_VALUE_LIMIT,
                )
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error:
                log.debug("the root attributes of %s cannot be listed", entry.path, exc_info=True)
                fixed = {}
            entry.root_attrs = fixed
        return dict(entry.root_attrs)

    # ------------------------------------------------------------------ files
    def open(self, file_id: int, path: str) -> FileOpened:
        """Sniff, open, inspect the root and list its first :data:`PAGE_SIZE` links. On
        failure nothing stays open and the core error propagates."""
        if file_id in self._files:  # a retry under the same id: start afresh
            self.close(file_id)
        handle = LocalH5File(path, self.budget, metadata_cache_max=self.handle_mdc_max)
        try:
            handle.open()
            root, entries, elapsed = _root_of(handle)
        except BaseException:
            handle.close()
            raise
        entry = _OpenFile(handle, handle.path)
        self._files[file_id] = entry
        self._note_hint(entry, "/", entries.index_type)
        self.tune_metadata(file_id)
        return self._opened(file_id, entry, root, entries, elapsed)

    def close(self, file_id: int) -> None:
        """Close the file's handle (unknown ids are ignored); the Slicer forgets the file
        first."""
        entry = self._files.pop(file_id, None)
        if entry is not None:
            if self._slicer is not None:
                self._slicer.invalidate(entry.handle)
            entry.handle.close()

    def close_all(self) -> None:
        """Close the plot cache's readers, the Slicer, then every handle (the I/O thread's
        ``finally``). A later use of :attr:`slicer` creates a new one."""
        self.close_readers(list(self._readers))
        slicer, self._slicer = self._slicer, None
        if slicer is not None:
            try:
                slicer.close()
            except Exception:
                log.exception("closing the I/O thread's Slicer failed")
        for file_id in list(self._files):
            try:
                self.close(file_id)
            except Exception:
                log.exception("closing file %s failed", file_id)

    def refresh(self, file_id: int) -> FileOpened:
        """Reopen the file (core ``refresh``: new key, raised cap re-applied) and list its root
        again. If reopening fails the file is forgotten (its handle is closed) and the error
        propagates."""
        entry = self._entry(file_id)
        if self._slicer is not None:
            self._slicer.invalidate(entry.handle)
        entry.root_attrs = None
        try:
            entry.handle.refresh()
            root, entries, elapsed = _root_of(entry.handle)
        except BaseException:
            self.close(file_id)
            raise
        entry.state = "ok"
        entry.hints.clear()
        entry.link_kinds.clear()
        self._note_hint(entry, "/", entries.index_type)
        self.tune_metadata(file_id)
        return self._opened(file_id, entry, root, entries, elapsed)

    def handle(self, file_id: int) -> LocalH5File:
        """The open handle of ``file_id``; raises :class:`TinyH5Error` if it is not open."""
        return self._entry(file_id).handle

    def file_ids(self) -> list[int]:
        """Ids of the files open on this thread."""
        return list(self._files)

    def tune_metadata(self, file_id: int) -> int | None:
        """Raise the file's metadata-cache cap when an entry larger than the cap is cached
        (contract 7.1); returns the cap applied by this call, ``None`` when nothing changed.
        Marks the file ``huge_heap`` when the entry cannot fit under the ceiling."""
        entry = self._files.get(file_id)
        if entry is None or not entry.handle.is_open:
            return None
        try:
            return self._tune(entry)
        except TinyH5Error:  # tuning only saves time: the job that called it goes on
            log.warning("tuning the metadata cache of %s failed", entry.path, exc_info=True)
            return None

    def _tune(self, entry: _OpenFile) -> int | None:
        status = entry.handle.metadata_cache_status()
        if status.cur_size <= status.configured_max:
            return None
        if status.cur_size + MDC_HEADROOM > self.mdc_ceiling:
            if not entry.huge_heap:
                log.info(
                    "%s caches %d bytes of metadata, more than a %d-byte cap can hold: its "
                    "badges are computed by the background worker",
                    entry.path,
                    status.cur_size,
                    self.mdc_ceiling,
                )
            entry.huge_heap = True
            return None
        target = min(_round_up(status.cur_size + MDC_HEADROOM, MDC_RAISE_STEP), self.mdc_ceiling)
        if target <= status.configured_max:
            return None
        return entry.handle.raise_metadata_cache(target)

    def huge_heap(self, file_id: int) -> bool:
        """The file holds a local heap that does not fit the metadata cache at the ceiling."""
        entry = self._files.get(file_id)
        return entry is not None and entry.huge_heap

    def hint(self, file_id: int, group: str) -> GroupHint | None:
        """The index type last seen while listing ``group``, if any."""
        entry = self._files.get(file_id)
        if entry is None:
            return None
        index_type = entry.hints.get(group)
        return GroupHint(index_type) if index_type is not None else None

    def check_files(self, file_ids: Sequence[int]) -> list[FileStateEvent]:
        """Confirm through core whether listed files changed on disk or were deleted, moved or
        replaced; returns the files whose state changed since the last report (unknown ids are
        skipped). A gone file is reported as ``"gone"`` (never as ``"changed"``); SWMR files
        are never reported as changed (a writer appends to them by design)."""
        events: list[FileStateEvent] = []
        for file_id in file_ids:
            entry = self._files.get(file_id)
            if entry is None or not entry.handle.is_open:
                continue
            handle = entry.handle
            state: FileState = "ok"
            error: TinyH5Error | None = None
            if not handle.alive():
                state = "gone"
                error = FileGoneError(
                    handle.path, detail=f"{handle.path} no longer names the file that was opened."
                )
            elif not handle.is_swmr and handle.modified():
                state = "changed"
                error = FileChangedError(handle.path)
            if state != entry.state:
                entry.state = state
                info = None if error is None else error_info(error, file_path=handle.path)
                events.append(FileStateEvent(file_id, state, info))
        return events

    def note_page(self, file_id: int, group: str, index_type: IndexKind) -> None:
        """Remember the index ``group`` iterates (from a page just listed)."""
        entry = self._files.get(file_id)
        if entry is not None:
            self._note_hint(entry, group, index_type)

    def note_link_kind(self, file_id: int, path: str, kind: NodeKind) -> None:
        """Remember the (unresolved) kind of the last link of ``path``."""
        entry = self._files.get(file_id)
        if entry is not None:
            _remember(entry.link_kinds, path, kind, _MAX_LINK_KINDS_PER_FILE)

    def link_kind(self, file_id: int, path: str) -> NodeKind | None:
        """The kind :meth:`note_link_kind` recorded for ``path``, if still known."""
        entry = self._files.get(file_id)
        return entry.link_kinds.get(path) if entry is not None else None

    # ------------------------------------------------------------------ internals
    def _entry(self, file_id: int) -> _OpenFile:
        entry = self._files.get(file_id)
        if entry is None:
            raise TinyH5Error(
                "This file is no longer open.", detail=f"file id {file_id} is not open"
            )
        return entry

    def _note_hint(self, entry: _OpenFile, group: str, index_type: IndexKind) -> None:
        _remember(entry.hints, group, index_type, _MAX_HINTS_PER_FILE)

    def _opened(
        self,
        file_id: int,
        entry: _OpenFile,
        root: NodeInfo,
        entries: ChildEntries,
        elapsed_ms: float,
    ) -> FileOpened:
        handle = entry.handle
        key = handle.key
        page = _page_data(
            file_id,
            node_id=0,
            gen=0,
            start=0,
            entries=entries,
            elapsed_ms=elapsed_ms,
            slow_badges=entry.huge_heap,
        )
        return FileOpened(
            file_id=file_id,
            path=handle.path,
            display_name=handle.display_name,
            size_bytes=key.size,
            key_digest=key.digest(),
            file_key=(key.size, key.mtime_ns, key.inode, key.dev),
            notice=handle.notice,
            is_swmr=handle.is_swmr,
            swmr_capable=handle.swmr_capable,
            locking=handle.locking,
            root=root,
            root_page=page,
        )


def _close_reader(reader: PyramidReader) -> None:
    try:
        reader.close()
    except Exception:  # closing a descriptor of a cache file must not stop the others
        log.warning("closing the plot cache file %s failed", reader.path, exc_info=True)


def _same_text(a: Path, b: Path) -> bool:
    """Two folder paths spelled alike (``normpath`` + ``normcase``; no file-system call)."""
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def _remember[K, V](table: dict[K, V], key: K, value: V, limit: int) -> None:
    """Insert ``key`` as the newest entry of an insertion-ordered table of at most ``limit``
    entries (the oldest go first)."""
    table.pop(key, None)
    table[key] = value
    while len(table) > limit:
        del table[next(iter(table))]


def _root_of(handle: LocalH5File) -> tuple[NodeInfo, ChildEntries, float]:
    """Root NodeInfo (with its child count when it is free: the first page came back short,
    or the root tracks and indexes creation order) and the first page of its links."""
    root = inspect_node(handle, "/")
    t0 = time.perf_counter()
    entries = child_entries(handle, "/", 0, PAGE_SIZE)
    elapsed = (time.perf_counter() - t0) * 1e3
    if entries.exhausted:
        root = dataclasses.replace(root, child_count=len(entries.names))
    elif root.index_type == "creation_order":
        root = dataclasses.replace(root, child_count=count_children(handle, "/"))
    return root, entries, elapsed


def _page_data(
    file_id: int,
    *,
    node_id: int,
    gen: int,
    start: int,
    entries: ChildEntries,
    elapsed_ms: float,
    slow_badges: bool,
) -> PageData:
    return PageData(
        file_id=file_id,
        node_id=node_id,
        gen=gen,
        start=start,
        names=entries.names,
        kinds=entries.kinds,
        addrs=entries.addrs,
        exhausted=entries.exhausted,
        index_type=entries.index_type,
        source="io",
        elapsed_ms=elapsed_ms,
        nbytes=page_nbytes(entries.names, entries.kinds, entries.addrs.itemsize),
        slow_badges=slow_badges,
    )


def _shape_text(shape: tuple[int, ...] | None) -> str:
    if shape is None:
        return "empty"
    if shape == ():
        return "scalar"
    return fmt_shape(shape)


def _last_link_kind(ctx: IoContext, file_id: int, handle: LocalH5File, path: str) -> NodeKind:
    """The kind of the last link of ``path`` (unresolved); raises a :class:`TinyH5Error`
    when it is an external link whose target folder does not answer a stat within
    :data:`EXTERNAL_STAT_TIMEOUT_S`, so the caller never opens a file on a hung mount."""
    kind = ctx.link_kind(file_id, path)
    info: NodeInfo | None = None
    if kind is None or kind is NodeKind.EXTERNAL_LINK:
        info = inspect_node(handle, path, resolve_links=False, storage_size_max_chunks=0)
        kind = info.kind
        ctx.note_link_kind(file_id, path, kind)
    if info is not None and kind is NodeKind.EXTERNAL_LINK and not _external_ok(ctx, handle, info):
        target = info.link.text if info.link is not None else path
        raise TinyH5Error(
            EXTERNAL_NOT_CHECKED_NOTE,
            detail=f"the folder of the external link target {target} did not answer a stat "
            f"within {EXTERNAL_STAT_TIMEOUT_S:g} s",
            hint="Retry when the storage responds.",
        )
    return kind


def _external_ok(ctx: IoContext, handle: LocalH5File, info: NodeInfo) -> bool:
    """Whether an external link's target folder answered a stat within
    :data:`EXTERNAL_STAT_TIMEOUT_S` (present or missing). True without a stat probe."""
    probe = ctx.stat_probe
    link = info.link
    if probe is None or link is None or link.filename is None:
        return True
    folder = external_target_folder(handle.path, link.filename)
    return probe.key_now(folder, EXTERNAL_STAT_TIMEOUT_S) != "timeout"


# ---------------------------------------------------------------------------------- jobs
# Every job: module level, run as ``functools.partial(job, **plain)(ctx, token)`` on the I/O
# thread; only plain values cross back (contract 3.3).


def job_open(ctx: IoContext, token: CancelToken, *, file_id: int, path: str) -> FileOpened:
    """Open ``path`` as ``file_id``; a request cancelled while it opened closes the file again
    (so a cancelled open never leaves a handle behind)."""
    opened = ctx.open(file_id, path)
    if token.cancelled:
        ctx.close(file_id)
        token.check()
    return opened


def job_close(ctx: IoContext, token: CancelToken, *, file_id: int) -> None:
    """Close ``file_id`` (no-op if it is not open)."""
    del token
    ctx.close(file_id)


def job_refresh(ctx: IoContext, token: CancelToken, *, file_id: int) -> FileOpened:
    """Reopen ``file_id`` to read its current state."""
    del token
    return ctx.refresh(file_id)


def job_page(
    ctx: IoContext,
    token: CancelToken,
    *,
    file_id: int,
    node_id: int,
    gen: int,
    group: str,
    start: int,
    count: int,
) -> PageData:
    """Up to ``count`` links of ``group`` from ``start`` (one ``H5Literate``); a cancelled or
    stale request stops within 1,000 links."""
    handle = ctx.handle(file_id)
    t0 = time.perf_counter()
    entries = child_entries(handle, group, start, count, cancelled=lambda: token.cancelled)
    elapsed = (time.perf_counter() - t0) * 1e3
    ctx.note_page(file_id, group, entries.index_type)
    ctx.tune_metadata(file_id)
    return _page_data(
        file_id,
        node_id=node_id,
        gen=gen,
        start=start,
        entries=entries,
        elapsed_ms=elapsed,
        slow_badges=ctx.huge_heap(file_id),
    )


def job_badges(
    ctx: IoContext,
    token: CancelToken,
    *,
    file_id: int,
    node_id: int,
    gen: int,
    group: str,
    rows: tuple[tuple[int, str, int], ...],
) -> BadgeBatch | Continue:
    """Badges of ``rows`` of ``group``: after :data:`BADGE_SLICE_MS` of wall time the rows
    done so far are delivered as a partial batch and the rest continues as a new job, so
    VISIBLE work never waits for a whole screen of badges."""
    handle = ctx.handle(file_id)
    out = BadgeRows()
    deadline = time.perf_counter() + BADGE_SLICE_MS / 1e3
    done = compute_badges(handle, group, rows, out, check=token.check, deadline=deadline)
    ctx.tune_metadata(file_id)
    rest = rows[done:]
    batch = BadgeBatch(
        file_id=file_id,
        node_id=node_id,
        gen=gen,
        rows=out.rows,
        badges=out.badges,
        sizes=out.sizes,
        kinds=bytes(out.kinds),
        counts=out.counts,
        errors=out.errors,
        size_pending=out.size_pending,
        final=not rest,
    )
    if rest:
        return Continue(
            batch,
            functools.partial(
                job_badges, file_id=file_id, node_id=node_id, gen=gen, group=group, rows=rest
            ),
        )
    return batch


def job_count(ctx: IoContext, token: CancelToken, *, file_id: int, group: str) -> GroupCount:
    """Links in ``group`` counted on the I/O thread (only for groups known to be cheap to
    count: creation order tracked and indexed, contract 7.2)."""
    del token
    return GroupCount(file_id, group, count_children(ctx.handle(file_id), group), "io")


def job_inspect(
    ctx: IoContext, token: CancelToken, *, token_id: int, view: ViewKey, file_id: int, path: str
) -> Inspected:
    """The NodeInfo of ``path`` for the Inspector or the summary. Soft links are described
    resolved; an external link is resolved only once its target folder answered a stat within
    1 s (else the unresolved record comes with a note); new-style groups get their child count.
    Storage sizes above the chunk limit are left to the worker (``storage_pending``).

    Datasets share one NodeInfo with the grid (M3 contract 4.2.8): a snapshot the I/O thread's
    Slicer keeps for ``path`` is delivered as it is when the path's last link is a hard link to
    a dataset (``kind is DATASET``; whether it is soft or external cannot be known before
    inspecting, and one ``inspect_node`` of a path gives the Slicer and the Inspector the same
    answer); otherwise the path is inspected, and a dataset's snapshot is handed to
    ``Slicer.adopt_info``, whose returned object is delivered."""
    handle = ctx.handle(file_id)
    if split_target(path) is not None:  # a table target: only the Slicer resolves it
        token.check()
        target = ctx.slicer.info(handle, path)
        return Inspected(token_id, view, file_id, path, target, measure_graph_bytes(target), None)
    cached = ctx.slicer.peek_info(handle, path)
    if cached is not None and cached.kind is NodeKind.DATASET:
        ctx.note_link_kind(file_id, path, cached.kind)
        return Inspected(token_id, view, file_id, path, cached, measure_graph_bytes(cached), None)
    info = inspect_node(
        handle, path, resolve_links=False, storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS
    )
    ctx.note_link_kind(file_id, path, info.kind)
    note: str | None = None
    if info.kind is NodeKind.SOFT_LINK or (
        info.kind is NodeKind.EXTERNAL_LINK and _external_ok(ctx, handle, info)
    ):
        token.check()
        info = inspect_node(
            handle, path, resolve_links=True, storage_size_max_chunks=STORAGE_SIZE_IO_MAX_CHUNKS
        )
    elif info.kind is NodeKind.EXTERNAL_LINK:
        note = EXTERNAL_NOT_CHECKED_NOTE
    if info.is_group:
        if info.index_type == "creation_order" and info.child_count is None:
            info = dataclasses.replace(info, child_count=count_children(handle, path))
        if table_kind(info.pandas_type) is not None:
            token.check()
            info = _with_table(ctx, handle, path, info)
        ctx.tune_metadata(file_id)
    elif info.is_dataset:
        try:
            info = ctx.slicer.adopt_info(handle, path, info)
        except ValueError:  # a snapshot the Slicer cannot keep under this path: not shared
            log.warning("the NodeInfo of %s cannot be shared with the grid", path, exc_info=True)
    return Inspected(token_id, view, file_id, path, info, measure_graph_bytes(info), note)


def _with_table(ctx: IoContext, handle: LocalH5File, path: str, info: NodeInfo) -> NodeInfo:
    """A pandas key's group NodeInfo marked with its table view (contract 3.6.1): the Slicer
    plans ``table_target(path)`` (cached per file generation); on success ``table_kind`` and
    the plan's notes, on ``TableRefusedError`` no kind and "Shown as raw HDF5: {reason}", on
    ``BudgetExceededError`` (labels that do not fit now) :data:`TABLE_MEMORY_NOTE` (not cached:
    the next inspect plans again). Any other failure of the plan but a changed or gone file
    gives the metadata note: the group's own inspect never fails because of its plan."""
    try:
        target = ctx.slicer.info(handle, table_target(path))
    except TableRefusedError as exc:
        return dataclasses.replace(
            info, table_kind=None, table_notes=(RAW_TABLE_PREFIX + exc.reason,)
        )
    except BudgetExceededError:
        log.debug("the table plan of %s does not fit now", path, exc_info=True)
        return dataclasses.replace(info, table_kind=None, table_notes=(TABLE_MEMORY_NOTE,))
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error as exc:
        log.debug("the table plan of %s failed", path, exc_info=True)
        detail = exc.user_message or type(exc).__name__
        note = RAW_TABLE_PREFIX + metadata_reason(detail)
        return dataclasses.replace(info, table_kind=None, table_notes=(note,))
    return dataclasses.replace(info, table_kind=target.table_kind, table_notes=target.table_notes)


def job_attrs(
    ctx: IoContext, token: CancelToken, *, token_id: int, view: ViewKey, file_id: int, path: str
) -> AttrList:
    """The attributes of ``path`` as display rows (values formatted here, never sent). Links
    that lead nowhere have none; an external link whose target folder does not answer within
    1 s is not opened. Values holding variable-length data are not read on the I/O thread
    (H5Aread of vlen data holds the GIL for the whole read and cannot be sized first,
    contract 3.3), so their rows come back truncated with an empty preview and ``vlen=True``;
    "Show more" goes to ``WOp.READ_ATTR`` and their previews to ``WOp.ATTR_PREVIEWS``."""
    handle = ctx.handle(file_id)
    if _last_link_kind(ctx, file_id, handle, path) is NodeKind.UNKNOWN_LINK:
        return AttrList(token_id, view, file_id, path, (), 0, 0)
    token.check()
    try:
        infos = list_attrs(handle, path, read_vlen=False)
    except BrokenLinkError:
        return AttrList(token_id, view, file_id, path, (), 0, 0)
    rows = tuple(_attr_row(a) for a in infos)
    total = len(rows)
    if total >= DEFAULT_MAX_ATTRS:  # the listing stopped at its cap: ask for the real count
        total = max(
            total,
            inspect_node(handle, path, storage_size_max_chunks=0).num_attrs,
        )
    del infos  # values (possibly h5py references) die here, on the I/O thread
    return AttrList(token_id, view, file_id, path, rows, total, measure_graph_bytes(rows))


def _attr_row(a: AttrInfo) -> AttrRow:
    preview = ""
    truncated = a.truncated
    if a.error is None and not a.truncated and a.shape is not None:
        preview = format_value(a.value, a.dtype, max_chars=PREVIEW_CHARS)
        truncated = len(preview) > PREVIEW_CHARS  # clipped: "Show more" shows the rest
    return AttrRow(
        name=a.name,
        dtype=a.dtype.short if a.dtype is not None else "",
        shape=_shape_text(a.shape),
        preview=preview,
        storage_bytes=a.storage_bytes,
        truncated=truncated,
        error=a.error,
        vlen=bool(a.dtype is not None and a.dtype.has_vlen),
    )


def _attr_dtype(handle: LocalH5File, path: str, name: str) -> DtypeInfo | None:
    """The attribute's type (enum labels, float32 form) from a metadata-only listing."""
    try:
        infos = list_attrs(handle, path, value_limit=0, total_limit=0)
    except TinyH5Error:
        return None
    for a in infos:
        if a.name == name:
            return a.dtype
    return None


def job_attr_value(
    ctx: IoContext,
    token: CancelToken,
    *,
    token_id: int,
    view: ViewKey,
    file_id: int,
    path: str,
    name: str,
    allow_temporary_budget: int = 0,
) -> AttrValue:
    """The whole value of attribute ``name`` as text of at most :data:`ATTR_TEXT_MAX`
    characters ("Show more"). The value is read under the budget (core ``read_attr``), formatted
    and dropped here; the text keeps :func:`attr_text_nbytes` bytes (what the popup holds
    while it shows the text) reserved in ``decoded_strings`` without borrowing (``force`` only
    with a user-approved temporary raise) until :meth:`AttrValue.release`. Raises
    :class:`BudgetExceededError` when that does not fit."""
    handle = ctx.handle(file_id)
    _last_link_kind(ctx, file_id, handle, path)
    dtype = _attr_dtype(handle, path, name)
    token.check()
    with read_attr(
        handle, path, name, ctx.budget, allow_temporary_budget=allow_temporary_budget
    ) as attr:
        text = format_value(attr.value, dtype, max_chars=ATTR_TEXT_MAX)
    clipped = len(text) > ATTR_TEXT_MAX
    nbytes = attr_text_nbytes(text)
    lease = ctx.budget.reserve(DECODED_STRINGS, nbytes, force=allow_temporary_budget > 0)
    return AttrValue(token_id, view, file_id, path, name, text, clipped, nbytes, lease)


def job_check_files(
    ctx: IoContext, token: CancelToken, *, file_ids: tuple[int, ...]
) -> list[FileStateEvent]:
    """Confirm liveness differences the stat probe saw (contract 4.4)."""
    del token
    return ctx.check_files(file_ids)

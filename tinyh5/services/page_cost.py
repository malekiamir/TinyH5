"""Where a page of a group's links is listed: on the I/O thread or in the worker process.

Qt-free; :class:`PageRouter` is used on the UI thread only (``BrowseService`` asks it before
submitting a page and tells it how long each I/O-thread page took).

Why a router at all: HDF5 holds the GIL for the whole of every group, link and object-header
call, and listing links from offset ``o`` makes HDF5 skip ``o`` links inside one C call. On the
I/O thread such a call stalls the window for its whole duration, in the worker it does not.
The skip costs (measured on HDF5 2.0 / h5py 3.16, Apple M1):

* old-style (symbol-table) groups, and groups whose index is unknown: 0.19 µs per skipped link
  uncached (190 ms at 1,000,000 links, 370 ms at 2,000,000); dense name-indexed groups are
  cheaper (0.05-0.09 µs/link), so the old-style rate is the conservative choice for both;
* groups that track and index creation order: about 0.05 µs per skipped link.

A page at offset ``o`` therefore runs on the I/O thread when ``o × rate`` stays within
:data:`IO_MAX_HOLD_MS` (15 ms): up to offset 78,947 for name-indexed groups and 300,000 for
creation-order-indexed ones. The first page (offset 0) always runs there: it skips nothing
(cold 26.6 ms wall, longest single hold about 9-10 ms while HDF5 loads the local heap).
A group whose I/O-thread page took more than :data:`SLOW_PAGE_MS` (40 ms wall) is marked slow,
and every later page of it at a larger offset goes to the worker.
"""

from __future__ import annotations

import math
from typing import Final, Literal

from tinyh5.core.util import MiB

__all__ = [
    "ATTR_IO_MAX_BYTES",
    "IO_MAX_HOLD_MS",
    "PAGE_SIZE",
    "RATE_CRT_INDEX_US",
    "RATE_NAME_INDEX_US",
    "SLOW_PAGE_MS",
    "WORKER_PAGE_SIZE",
    "PageRouter",
]

#: Longest GIL hold one HDF5 call may have on the I/O thread (ms).
IO_MAX_HOLD_MS: Final = 15.0
#: Skip cost per link of old-style groups and groups of unknown index (µs; measured uncached).
RATE_NAME_INDEX_US: Final = 0.19
#: Skip cost per link of groups that track and index creation order (µs).
RATE_CRT_INDEX_US: Final = 0.05
#: Wall time of an I/O-thread page above which the group's later pages go to the worker (ms).
SLOW_PAGE_MS: Final = 40.0
#: Links per I/O-thread page (the tree's page).
PAGE_SIZE: Final = 1_000
#: Links per worker page: one skip, then 10,000 callbacks (about 40 ms in the child).
WORKER_PAGE_SIZE: Final = 10_000
#: Largest fixed-size attribute read on the I/O thread: a 16 MB float64 value reads and
#: formats in 8.2-8.3 ms there; larger or variable-length values go to the worker.
ATTR_IO_MAX_BYTES: Final = 16 * MiB

#: Index types whose skip runs at the creation-order rate.
_CREATION_ORDER: Final = "creation_order"


class PageRouter:
    """Decides I/O thread vs worker for a page of a group's links (UI thread only).

    ``max_hold_ms`` is the GIL hold allowed per call on the I/O thread; tests pass ``0`` so
    that every page past the first goes to the worker.
    """

    __slots__ = ("_max_hold_ms", "_slow")

    def __init__(self, *, max_hold_ms: float = IO_MAX_HOLD_MS) -> None:
        if not math.isfinite(max_hold_ms) or max_hold_ms < 0:
            raise ValueError(f"max_hold_ms must be a finite number >= 0, got {max_hold_ms!r}")
        self._max_hold_ms = float(max_hold_ms)
        # (file_id, group) -> the smallest offset whose I/O-thread page was slow.
        self._slow: dict[tuple[int, str], int] = {}

    @property
    def max_hold_ms(self) -> float:
        return self._max_hold_ms

    def io_offset_limit(self, index_type: str | None) -> int:
        """Largest offset a page may start at on the I/O thread: 78,947 for name-indexed
        (and unknown) groups and 300,000 for creation-order-indexed ones at 15 ms."""
        rate = RATE_CRT_INDEX_US if index_type == _CREATION_ORDER else RATE_NAME_INDEX_US
        # The epsilon keeps float rounding from losing the last link (15,000 / 0.05 is exact
        # in decimal but not necessarily in binary).
        return math.floor(self._max_hold_ms * 1000.0 / rate + 1e-6)

    def place(
        self, file_id: int, group: str, start: int, index_type: str | None
    ) -> Literal["io", "worker"]:
        """``"io"`` for the first page (``start == 0``) always; otherwise ``"io"`` iff ``start``
        is within :meth:`io_offset_limit` and the group was not marked slow at a smaller
        offset."""
        if start < 0:
            raise ValueError(f"a page cannot start at a negative offset, got {start}")
        if start == 0:
            return "io"
        if start > self.io_offset_limit(index_type):
            return "worker"
        slow_from = self._slow.get((file_id, group))
        if slow_from is not None and start > slow_from:
            return "worker"
        return "io"

    def record(self, file_id: int, group: str, start: int, elapsed_ms: float) -> None:
        """Report the wall time of an I/O-thread page; above :data:`SLOW_PAGE_MS` the group's
        later pages (larger offsets) go to the worker."""
        if not elapsed_ms > SLOW_PAGE_MS:  # also refuses NaN
            return
        key = (file_id, group)
        known = self._slow.get(key)
        if known is None or start < known:
            self._slow[key] = start

    def is_slow(self, file_id: int, group: str) -> bool:
        """Whether a page of this group was slow on the I/O thread."""
        return (file_id, group) in self._slow

    def forget(self, file_id: int) -> None:
        """Drop everything known about a file's groups (the file was closed or refreshed)."""
        for key in [k for k in self._slow if k[0] == file_id]:
            del self._slow[key]

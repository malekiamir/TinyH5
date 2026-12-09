"""Request bookkeeping shared by the I/O service, the worker client and their callers (Qt-free).

* :class:`Priority`: VISIBLE work (what the user is looking at) runs before PREFETCH (tail
  pages, badges of painted rows) and METADATA (counts, liveness checks).
* :class:`Generations` / :class:`CancelToken`: a view bumps its generation when what it shows
  changes, which makes every earlier request of that view stale. Stale requests are dropped
  when popped, at ``token.check()`` inside long jobs, and again at delivery. ``token.check()``
  is also a safe point of the I/O thread's GIL pacing (:mod:`tinyh5.core.gilpace`).
* :class:`Continue`: a job that sliced its work returns the part done so far and the job that
  does the rest (badge batches stop after 20 ms of wall time).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

from tinyh5.core.gilpace import yield_point
from tinyh5.services.errorinfo import ErrorInfo

if TYPE_CHECKING:
    from tinyh5.services.io_context import IoContext

__all__ = [
    "CancelToken",
    "Cancelled",
    "Continue",
    "Generations",
    "Job",
    "Outcome",
    "Priority",
    "RequestHandle",
    "TaskTrace",
    "ViewKey",
]


class Priority(IntEnum):
    VISIBLE = 0
    PREFETCH = 1
    METADATA = 2


type ViewKey = tuple[str, int]


class Cancelled(Exception):
    """Raised by :meth:`CancelToken.check`; never shown."""


class Generations:
    """``view -> generation``. :meth:`bump` on the UI thread only; :meth:`current` on any
    thread (a dict get is atomic under the GIL)."""

    __slots__ = ("_gens",)

    def __init__(self) -> None:
        self._gens: dict[ViewKey, int] = {}

    def current(self, view: ViewKey) -> int:
        """Thread: any."""
        return self._gens.get(view, 0)

    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale; returns the new generation.
        Thread: UI."""
        generation = self._gens.get(view, 0) + 1
        self._gens[view] = generation
        return generation


class CancelToken:
    """Cancellation state of one request. Thread: any."""

    __slots__ = ("_cancelled", "_generation", "_gens", "_view")

    def __init__(self, gens: Generations, view: ViewKey, generation: int) -> None:
        self._gens = gens
        self._view = view
        self._generation = generation
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True  # a plain attribute store: atomic under the GIL

    @property
    def cancelled(self) -> bool:
        """Explicitly cancelled, or the view's generation moved on."""
        return self._cancelled or self._gens.current(self._view) != self._generation

    @property
    def explicitly_cancelled(self) -> bool:
        return self._cancelled

    @property
    def view(self) -> ViewKey:
        return self._view

    @property
    def generation(self) -> int:
        return self._generation

    def check(self) -> None:
        """Raise :class:`Cancelled` if the request was cancelled or became stale. First a safe
        point of the calling thread's GIL pacer (:func:`tinyh5.core.gilpace.yield_point`; on
        the I/O thread a pause once it has worked a slice), so a cancel the UI made during
        that pause is seen here."""
        yield_point()
        if self.cancelled:
            raise Cancelled


type Job = Callable[["IoContext", CancelToken], object]


@dataclass(frozen=True, slots=True)
class Continue:
    """Returned by a job that did part of its work: ``value`` is delivered as a partial
    :class:`Outcome` (nothing is delivered when it is ``None``) and ``next_job`` is queued
    under the same request id, view, generation and key."""

    value: object
    next_job: Callable[[IoContext, CancelToken], object]


@dataclass(frozen=True, slots=True)
class Outcome:
    rid: int
    view: ViewKey
    generation: int
    ok: bool
    value: object = None
    error: ErrorInfo | None = None
    partial: bool = False
    t_submit_ns: int = 0
    t_start_ns: int = 0
    t_end_ns: int = 0


@dataclass(frozen=True, slots=True)
class TaskTrace:
    label: str
    view: ViewKey
    priority: Priority
    t_start_ns: int
    t_end_ns: int  #: 0 while running (``busy()``)
    partial: bool = False


@dataclass(frozen=True, slots=True)
class RequestHandle:
    rid: int
    view: ViewKey
    generation: int

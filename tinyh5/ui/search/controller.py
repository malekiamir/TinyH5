"""``SearchController``: the Search Results pane's state, between the pane and the search port
(Milestone 5b contract 4.4.1, 3.3 #1, #5-#8, 5.1). UI thread.

**Starting.** :meth:`SearchController.search` parses the text with the persisted options
(``search/attr_names``, ``search/attr_values``): an empty or whitespace query does nothing, one
over 256 characters is refused inline (``field_error``). The file is the one
``file_of_selection()`` names (the current selection's file, else the first open file; ``None``:
no file is open, the "No file to search" state). With the worker unavailable the pane shows its
"unavailable" state. Otherwise the model is reset (its lease released) and the port starts the
search (one at a time: the port cancels the previous one); Return while a search runs restarts
it.

**Streaming** (rule 70, 3.3 #5). Parts of the current search are merged and appended at most
every :data:`~tinyh5.services.search_types.SEARCH_UI_APPEND_MS` (100 ms): the first part at once,
later ones when 100 ms have passed since the last append (a precise single-shot timer, and a
clock as fine: ``time.perf_counter``; Python 3.12's ``time.monotonic`` steps by 15.6 ms on
Windows, which let appends come up to that much early), the hits of the final reply too.
``stateChanged`` follows the same rhythm while a search streams (the counters of parts that
carry no hits included), and comes at once with every change of phase.
``matches`` counts the appended hits and those waiting for their append, so the header never
says "No names contain" while hits wait. The UI keeps at most 10,000 results and 8 MiB of
``hit_bytes`` (the worker stops first; a search that would pass them is cancelled with the
``"results"`` or ``"bytes"`` banner), and a batch the model's lease cannot take stops it with
``"memory"`` (3.8).

**Ends** (3.3 #7). The reply gives ``done`` (with the worker's stop reason, error count and
samples). :meth:`stop` (Stop, Escape, the task's Cancel arriving as ``Cancelled``) gives
``stopped``. ``SearchFailed`` updates are told apart by their error's kind:

* ``FileClosedError``: ``stopped``, notice ``"closed"``, results cleared;
* ``FileRefreshedError``, ``FileChangedError``, ``FileGoneError``: ``stopped``, notice
  ``"changed"``, results kept;
* ``WorkerRestarted``: ``stopped``, notice ``"restarted"``, results kept;
* ``Cancelled`` (the task's Cancel): ``stopped``, results kept;
* ``WorkerUnavailable``: ``unavailable``;
* anything else (``WorkerCrashed``, file errors): ``failed`` with the error (ErrorPresenter).

Updates of an older search (another ``search_id``) are ignored, also those that arrive while
:meth:`SearchPort.start` runs for the new one (they are held and sorted out by the id it
returns). Results stay after a search ends until a new search, :meth:`clear`, the pane's close
or :meth:`file_closed` of their file.

**Activation** (3.3 #8): :meth:`activate` emits ``activated((file_id, path))``; the window
navigates the tree (``NavigationController.go``).

Thread: UI.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.search_types import (
    SEARCH_MAX_RESULTS,
    SEARCH_QUERY_MAX_CHARS,
    SEARCH_RESULT_MAX_BYTES,
    SEARCH_UI_APPEND_MS,
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    StopReason,
    hit_bytes,
)
from tinyh5.ui.search.model import SearchResultsModel

__all__ = [
    "CHANGED_KINDS",
    "CLOSED_KINDS",
    "QUERY_TOO_LONG_TEXT",
    "Notice",
    "Phase",
    "SearchController",
    "SearchPortLike",
    "SearchViewState",
    "SettingsLike",
]

log = logging.getLogger(__name__)

type Phase = Literal["idle", "running", "done", "stopped", "failed", "unavailable"]
type Notice = Literal["closed", "changed", "restarted"]

#: 5.1 "Query too long" (inline under the field).
QUERY_TOO_LONG_TEXT: Final = f"A search can be at most {SEARCH_QUERY_MAX_CHARS} characters long."
#: ``SearchFailed`` kinds of a file closed while it was searched (results cleared).
CLOSED_KINDS: Final = frozenset({"FileClosedError"})
#: Kinds of a file refreshed, changed or gone while it was searched (results kept).
CHANGED_KINDS: Final = frozenset({"FileRefreshedError", "FileChangedError", "FileGoneError"})
_RESTARTED: Final = "WorkerRestarted"
_UNAVAILABLE: Final = "WorkerUnavailable"
_CANCELLED: Final = "Cancelled"


class SearchPortLike(Protocol):
    """``services.ports.SearchPort`` (4.3.2) with its three signals, each a ``Signal(object)``
    (``partReady``: ``SearchPart``, ``finished``: ``SearchDone``, ``failed``:
    ``SearchFailed``); a local Protocol, so the pane never imports the service (rule 76)."""

    @property
    def partReady(self) -> Any: ...  # noqa: N802
    @property
    def finished(self) -> Any: ...
    @property
    def failed(self) -> Any: ...
    def start(self, file_id: int, query: SearchQuery) -> int: ...
    def cancel(self) -> None: ...
    def current(self) -> tuple[int, int] | None: ...
    def available(self) -> bool: ...


class SettingsLike(Protocol):
    """The search options of ``services.settings.Settings`` (4.6)."""

    def search_attr_names(self) -> bool: ...
    def set_search_attr_names(self, v: bool) -> None: ...
    def search_attr_values(self) -> bool: ...
    def set_search_attr_values(self, v: bool) -> None: ...


@dataclass(frozen=True, slots=True)
class SearchViewState:
    """What the pane shows (4.4.1; the fields after ``elapsed_ms`` are additions)."""

    phase: Phase
    query: str  #: the query as typed (stripped), "" before the first search
    file_name: str  #: display name of the searched file
    matches: int  #: results appended or waiting for their append
    links: int
    groups: int
    errors: int
    stopped: StopReason | None  #: why a finished search stopped early (cap banners)
    error: ErrorInfo | None  #: phase "failed" / "unavailable"
    elapsed_ms: float
    has_file: bool = True  #: a file is open (else "No file to search", Search disabled)
    attributes: bool = False  #: the search matched attribute names or values too
    notice: Notice | None = None  #: why a search stopped: closed, changed, restarted
    error_samples: tuple[tuple[str, str], ...] = ()  #: unreadable groups (path, message)
    field_error: str | None = None  #: the inline message under the field
    current: str = ""  #: the group being walked (the header's tooltip)
    file_id: int | None = None  #: the file the results belong to


_IDLE: Final = SearchViewState("idle", "", "", 0, 0, 0, 0, None, None, 0.0)


class SearchController(QObject):
    """The search pane's state (module notes). UI thread."""

    stateChanged = Signal(object)  # noqa: N815  SearchViewState
    activated = Signal(object)  # (file_id, path)

    def __init__(
        self,
        port: SearchPortLike,
        model: SearchResultsModel,
        file_of_selection: Callable[[], tuple[int, str] | None],
        settings: SettingsLike,
        parent: QObject | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        super().__init__(parent)
        self._port = port
        self._model = model
        self._file_of_selection = file_of_selection
        self._settings = settings
        self._clock = clock
        self._released = False
        self._phase: Phase = "idle"
        self._query: SearchQuery | None = None
        self._file: tuple[int, str] | None = None
        self._search_id: int | None = None
        self._links = self._groups = self._errors = 0
        self._current = ""
        self._samples: tuple[tuple[str, str], ...] = ()
        self._stopped: StopReason | None = None
        self._error: ErrorInfo | None = None
        self._elapsed_ms = 0.0
        self._notice: Notice | None = None
        self._field_error: str | None = None
        self._started = 0.0
        self._pending: list[SearchHit] = []
        self._kept_bytes = 0
        self._last_append: float | None = None
        self._dirty = False
        self._starting = False
        self._early: list[object] = []
        self._has_file = True
        self._state = _IDLE
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        # Precise: a coarse timer may fire 5 % early, and the append interval is a lower bound.
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_timer)
        port.partReady.connect(self._on_part)
        port.finished.connect(self._on_done)
        port.failed.connect(self._on_failed)
        self._has_file = self._selection_file() is not None
        self._state = self._snapshot()

    # ================================================================== API (4.4.1)
    @property
    def model(self) -> SearchResultsModel:
        return self._model

    def search(self, text: str) -> None:
        """Search the file of the selection for ``text`` (module notes)."""
        if self._released:
            return
        had_error = self._field_error is not None
        self._field_error = None
        try:
            query = SearchQuery.parse(
                text,
                attr_names=self._settings.search_attr_names(),
                attr_values=self._settings.search_attr_values(),
            )
        except ValueError:
            if text.strip():
                self._field_error = QUERY_TOO_LONG_TEXT
                self._emit()
            elif had_error:
                self._emit()
            return
        file = self._selection_file()
        self._has_file = file is not None
        if self._phase == "running":
            self._cancel_port()  # one search at a time (Return while running restarts)
        self._forget_running()
        if file is None:
            self._clear_results()
            self._phase = "idle"
            self._emit()
            return
        if not self._port.available():
            self._clear_results()
            self._query = query
            self._file = file
            self._phase = "unavailable"
            self._error = None
            self._emit()
            return
        self._clear_results()
        self._query = query
        self._file = file
        self._model.set_query(query)
        self._phase = "running"
        self._started = self._clock()
        self._starting = True
        self._early = []
        try:
            search_id = self._port.start(file[0], query)
        except Exception as exc:
            log.exception("starting a search failed")
            self._starting = False
            self._early = []
            self._phase = "failed"
            self._error = error_info(exc)
            self._emit()
            return
        self._starting = False
        self._search_id = search_id
        early, self._early = self._early, []
        self._emit()
        for update in early:
            self._dispatch(update)

    def search_again(self) -> None:
        """Search for the last query again (Search Again)."""
        if self._query is not None:
            self.search(self._query.text)

    def stop(self) -> None:
        """Stop the running search: its results so far stay ("Search stopped")."""
        if self._released or self._phase != "running":
            return
        self._cancel_port()
        self._phase = "stopped"
        self._notice = None
        self._emit()
        self._schedule()

    def clear(self) -> None:
        """Stop a running search and drop the results: the ready (or no-file) state."""
        if self._released:
            return
        if self._phase == "running":
            self._cancel_port()
        self._forget_running()
        self._clear_results()
        self._query = None
        self._file = None
        self._phase = "idle"
        self._has_file = self._selection_file() is not None
        self._emit()

    def activate(self, row: int) -> None:
        """Show result ``row`` in the tree: ``activated((file_id, path))``."""
        if self._released or self._file is None:
            return
        if not 0 <= row < self._model.rowCount():
            return
        self.activated.emit((self._file[0], self._model.hit(row).path))

    def state(self) -> SearchViewState:
        return self._state

    def release(self) -> None:
        """Stop and forget everything (``MainWindow.release()``): the running search is
        cancelled, the model's lease released, the port's signals disconnected. Idempotent."""
        if self._released:
            return
        if self._phase == "running":
            self._cancel_port()
        self._forget_running()
        self._clear_results()
        self._released = True
        self._phase = "idle"
        port = self._port
        for name, slot in (
            ("partReady", self._on_part),
            ("finished", self._on_done),
            ("failed", self._on_failed),
        ):
            # the port may be gone already at shutdown (its C++ object deleted)
            with contextlib.suppress(RuntimeError, TypeError, AttributeError):
                getattr(port, name).disconnect(slot)
        self._state = self._snapshot()

    # ================================================================== additions
    def file_closed(self, file_id: int) -> None:
        """``BrowseService.fileClosed`` (wired by the window): a search of that file ends with
        the "was closed" state; finished results of it are dropped (3.3 #7)."""
        if self._released:
            return
        self._has_file = self._selection_file() is not None
        if self._file is None or self._file[0] != file_id:
            self._emit_if_changed()
            return
        if self._phase == "running":
            self._cancel_port()
            self._forget_running()
            self._clear_results()
            self._phase = "stopped"
            self._notice = "closed"
            self._emit()
            return
        if self._notice == "closed":
            self._emit_if_changed()
            return
        self._forget_running()
        self._clear_results()
        self._query = None
        self._file = None
        self._phase = "idle"
        self._emit()

    def refresh_availability(self) -> None:
        """Files opened or closed, or the worker's state changed (wired by the window): the
        no-file state and the unavailable state follow."""
        if self._released:
            return
        self._has_file = self._selection_file() is not None
        if self._phase == "unavailable" and self._port.available():
            self._phase = "idle"
            self._error = None
        self._emit_if_changed()

    def options(self) -> tuple[bool, bool]:
        """(Match Attribute Names, Match Attribute Text Values), persisted."""
        return self._settings.search_attr_names(), self._settings.search_attr_values()

    def set_options(
        self, *, attr_names: bool | None = None, attr_values: bool | None = None
    ) -> None:
        """Persist the options; they apply to the next search."""
        if attr_names is not None:
            self._settings.set_search_attr_names(bool(attr_names))
        if attr_values is not None:
            self._settings.set_search_attr_values(bool(attr_values))

    def query(self) -> SearchQuery | None:
        """The query of the current or last search."""
        return self._query

    def results_file(self) -> int | None:
        """The file the results belong to."""
        return None if self._file is None else self._file[0]

    def pending(self) -> int:
        """Hits received and not appended yet (at most one append interval old)."""
        return len(self._pending)

    # ================================================================== port updates
    def _on_part(self, part: object) -> None:
        try:
            self._dispatch(part)
        except Exception:
            log.exception("a search part could not be shown")

    def _on_done(self, done: object) -> None:
        try:
            self._dispatch(done)
        except Exception:
            log.exception("a search reply could not be shown")

    def _on_failed(self, failed: object) -> None:
        try:
            self._dispatch(failed)
        except Exception:
            log.exception("a search failure could not be shown")

    def _dispatch(self, update: object) -> None:
        if self._released:
            return
        if self._starting:
            self._early.append(update)
            return
        search_id = getattr(update, "search_id", None)
        if search_id is None or search_id != self._search_id or self._phase != "running":
            return
        if isinstance(update, SearchPart):
            self._counters(update.links, update.groups, update.errors)
            self._current = update.current
            self._pending.extend(update.hits)
            self._dirty = True
            self._schedule()
        elif isinstance(update, SearchDone):
            self._counters(update.links, update.groups, update.errors)
            self._pending.extend(update.hits)
            self._samples = update.error_samples
            self._stopped = update.stopped
            self._elapsed_ms = float(update.elapsed_ms)
            self._search_id = None
            self._phase = "done"
            self._current = ""
            self._emit()
            self._schedule()
        elif isinstance(update, SearchFailed):
            self._failed(update.error)

    def _failed(self, error: ErrorInfo) -> None:
        kind = error.kind
        self._search_id = None
        self._current = ""
        if kind in CLOSED_KINDS:
            self._forget_running()
            self._clear_results()
            self._phase = "stopped"
            self._notice = "closed"
        elif kind in CHANGED_KINDS or kind in (_RESTARTED, _CANCELLED):
            self._phase = "stopped"
            if kind == _RESTARTED:
                self._notice = "restarted"
            elif kind != _CANCELLED:
                self._notice = "changed"
        elif kind == _UNAVAILABLE:
            self._phase = "unavailable"
            self._error = error
        else:
            self._phase = "failed"
            self._error = error
        self._emit()
        self._schedule()

    def _counters(self, links: int, groups: int, errors: int) -> None:
        self._links, self._groups, self._errors = int(links), int(groups), int(errors)

    # ================================================================== appends
    def _schedule(self) -> None:
        """Append (or refresh the header) now, or when the append interval has passed."""
        if not (self._pending or self._dirty) or self._timer.isActive():
            return
        last = self._last_append
        wait_s = 0.0 if last is None else last + SEARCH_UI_APPEND_MS / 1000.0 - self._clock()
        if wait_s <= 0.0:
            self._flush()
        else:
            self._timer.start(max(1, math.ceil(wait_s * 1000.0)))

    def _on_timer(self) -> None:
        try:
            self._flush()
        except Exception:
            log.exception("appending search results failed")

    def _flush(self) -> None:
        self._timer.stop()
        hits, self._pending = self._pending, []
        dirty, self._dirty = self._dirty, False
        if not hits:
            if dirty:
                self._emit()
            return
        capped: StopReason | None = None
        room = SEARCH_MAX_RESULTS - self._model.rowCount()
        if len(hits) > room:
            hits = hits[: max(0, room)]
            capped = "results"
        take = 0
        total = self._kept_bytes
        for hit in hits:
            size = hit_bytes(hit)
            if total + size > SEARCH_RESULT_MAX_BYTES:
                capped = "bytes"
                break
            total += size
            take += 1
        if take:
            if self._model.append(hits[:take]):
                self._kept_bytes = total
            else:
                capped = "memory"
        self._last_append = self._clock()
        if capped is not None:
            self._cap(capped)
        self._emit()

    def _cap(self, reason: StopReason) -> None:
        """The UI's own caps (3.3 #6, 3.8): the search ends as done with ``reason``."""
        if self._phase == "running":
            self._cancel_port()
            self._phase = "done"
            self._elapsed_ms = (self._clock() - self._started) * 1000.0
            self._current = ""
        if self._phase == "done":
            self._stopped = reason
        self._pending = []
        self._dirty = False
        self._timer.stop()

    # ================================================================== helpers
    def _cancel_port(self) -> None:
        """Cancel our running search at the port; its id is forgotten first, so an update the
        cancel itself emits (``Cancelled``) is ignored."""
        search_id, self._search_id = self._search_id, None
        if search_id is None:
            return
        try:
            current = self._port.current()
            if current is not None and current[0] != search_id:
                return  # the port runs another search (not ours to cancel)
            self._port.cancel()
        except RuntimeError:
            log.debug("the search port is gone; nothing to cancel", exc_info=True)
        except Exception:
            log.exception("cancelling a search failed")

    def _selection_file(self) -> tuple[int, str] | None:
        """The window's ``file_of_selection()``; a failing callable counts as no file."""
        try:
            file = self._file_of_selection()
        except Exception:
            log.exception("file_of_selection failed")
            return None
        if file is None:
            return None
        return int(file[0]), str(file[1])

    def _forget_running(self) -> None:
        self._search_id = None
        self._starting = False
        self._early = []

    def _clear_results(self) -> None:
        self._timer.stop()
        self._pending = []
        self._dirty = False
        self._kept_bytes = 0
        self._last_append = None
        self._links = self._groups = self._errors = 0
        self._current = ""
        self._samples = ()
        self._stopped = None
        self._error = None
        self._elapsed_ms = 0.0
        self._notice = None
        self._model.reset()
        self._model.set_query(None)

    def _snapshot(self) -> SearchViewState:
        query = self._query
        file = self._file
        return SearchViewState(
            phase=self._phase,
            query=query.text if query is not None else "",
            file_name=file[1] if file is not None else "",
            matches=self._model.rowCount() + len(self._pending),
            links=self._links,
            groups=self._groups,
            errors=self._errors,
            stopped=self._stopped,
            error=self._error,
            elapsed_ms=self._elapsed_ms,
            has_file=self._has_file,
            attributes=query is not None and (query.attr_names or query.attr_values),
            notice=self._notice,
            error_samples=self._samples,
            field_error=self._field_error,
            current=self._current,
            file_id=file[0] if file is not None else None,
        )

    def _emit(self) -> None:
        self._state = self._snapshot()
        self.stateChanged.emit(self._state)

    def _emit_if_changed(self) -> None:
        state = self._snapshot()
        if state != self._state:
            self._state = state
            self.stateChanged.emit(state)

"""``StatsController``: the Column Statistics pane's target, requests and texts (Milestone 5a
contract 4.4.4, 3.5, 5.2).

The window tells the controller what the grid points at (:meth:`StatsController.set_target`:
the file and the grid's ``StatsSelection``, the selected columns or the current one) and
whether the pane is shown (:meth:`StatsController.set_active`). The controller asks a
``StatsPort`` (``StatsService``; ``FakeStats`` in tests) for the statistics of that target
**300 ms after it last changed** (``STATS_DEBOUNCE_MS``, product decision 7 #9) and only while
the pane is shown: a hidden pane requests nothing, and hiding it cancels the running work.

* **Requests.** One view, ``STATS_VIEW``: each request first bumps it (the port then stops the
  previous target's scan) and carries the new generation; updates of another generation are
  ignored. A target equal to the one requested is not requested again unless the port moved
  the view since (a file closed, refreshed or changed bumps it), a column waits for a worker
  that is available again, or :meth:`StatsController.compute_again` asks.
* **What is shown.** :attr:`StatsController.rows` are the ``ColumnStatsState`` records of the
  last update (request order); they stay until the new target's first update arrives (3.5),
  so moving across columns never blanks the table. :attr:`StatsController.empty_text` replaces
  the table when there is nothing to compute ("Select a column of numbers to see its
  statistics.", also for scalar, null and zero-size datasets) or too much ("Statistics of at
  most 8 columns at once (12 are selected)."); :attr:`StatsController.note` says how many
  selected columns hold values without statistics. :meth:`StatsController.texts` writes a
  row's statistics in the grid's number format (``stats_types.stats_texts``),
  :meth:`StatsController.status_text` its Status cell, :meth:`StatsController.row_actions` the
  buttons beside it, and :meth:`StatsController.presentation` a failed row's error in the
  ``"stats"`` context (with the temporary-raise bands of this computer's memory when the
  controller knows the budget).
* **Raises.** A budget refusal offers "Compute with a temporary {size} raise":
  :meth:`StatsController.raise_budget` asks again carrying it; the raise is held for that
  target and ended (``StatsPort.end_raise``) when the target changes, the pane hides or the
  controller is released.

Thread: UI.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import operator
from typing import TYPE_CHECKING, Any, Final, Protocol

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.services.cells import NumberFormat
from tinyh5.services.stats_types import (
    NOT_NUMERIC_TEXT,
    STATS_DEBOUNCE_MS,
    STATS_MAX_COLUMNS,
    STATS_VIEW,
    UNAVAILABLE_TEXT,
    ColumnStatsState,
    StatsRequest,
    StatsTexts,
    StatsUpdate,
    stats_texts,
)
from tinyh5.ui import errors
from tinyh5.ui.errors import ErrorPresenter, Presentation, budget_raise, guarded

if TYPE_CHECKING:
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.services.errorinfo import ErrorInfo
    from tinyh5.services.plot_types import ColumnRef
    from tinyh5.services.requests import ViewKey
    from tinyh5.services.settings import Settings
    from tinyh5.ui.grid.controller import StatsSelection

__all__ = [
    "ACTION_COMPUTE_AGAIN",
    "ACTION_DETAILS",
    "ACTION_RAISE",
    "ACTION_RESTART",
    "ACTION_RETRY",
    "COMPUTE_AGAIN_TEXT",
    "DETAILS_TEXT",
    "RESTART_WORKER_TEXT",
    "STATS_EMPTY_TEXT",
    "STATS_SKIPPED_TEXT",
    "STATS_TOO_MANY_TEXT",
    "STATUS_EXACT",
    "STATUS_QUEUED",
    "STATUS_SCANNING",
    "STATUS_STOPPED",
    "StatsController",
    "StatsPortLike",
]

log = logging.getLogger(__name__)

# Exact strings of contract 5.2.
STATS_EMPTY_TEXT: Final = "Select a column of numbers to see its statistics."
STATS_TOO_MANY_TEXT: Final = "Statistics of at most {limit} columns at once ({n:,} are selected)."
STATS_SKIPPED_TEXT: Final = "{k:,} selected columns hold text or other values without statistics."
STATUS_QUEUED: Final = "Waiting…"
STATUS_SCANNING: Final = "Approximate · {p}% scanned"
STATUS_EXACT: Final = "Exact"
STATUS_STOPPED: Final = "Approximate · stopped at {p}% scanned"
COMPUTE_AGAIN_TEXT: Final = "Compute Again"
RESTART_WORKER_TEXT: Final = "Restart Background Worker"
DETAILS_TEXT: Final = "Details"
#: The generic title of a failed row (``ErrorPresenter``'s for the ``"stats"`` context).
_FAILED_TITLE: Final = "Cannot compute these statistics"

# Ids of a row's buttons (:meth:`StatsController.row_actions`).
ACTION_COMPUTE_AGAIN: Final = "compute_again"
ACTION_RESTART: Final = errors.RESTART_WORKER
ACTION_DETAILS: Final = "details"
ACTION_RETRY: Final = errors.RETRY
ACTION_RAISE: Final = errors.RAISE_BUDGET

#: Phases a column leaves only by the port answering.
_WAITING: Final = frozenset({"queued", "scanning"})

type _Key = tuple[int, tuple[ColumnRef, ...]]


class StatsPortLike(Protocol):
    """``StatsPort`` (contract 4.3) with its ``updated`` signal (``StatsUpdate``); a local
    Protocol, so the pane never imports the service (rule 62)."""

    @property
    def updated(self) -> Any: ...
    def bump(self, view: ViewKey) -> int: ...
    def request(self, request: StatsRequest) -> None: ...
    def stop(self, view: ViewKey) -> None: ...
    def cancel(self, view: ViewKey) -> None: ...
    def end_raise(self, view: ViewKey) -> None: ...
    def worker_available(self) -> bool: ...


class StatsController(QObject):
    """The statistics pane's state (module notes). ``changed()`` after the rows, the empty
    text, the note or the number format changed. UI thread."""

    changed = Signal()

    def __init__(
        self,
        port: StatsPortLike,
        settings: Settings,
        parent: QObject,
        *,
        budget: MemoryBudget | None = None,
    ) -> None:
        super().__init__(parent)
        self._port = port
        self._settings = settings
        #: The budget whose total bounds a failed row's temporary raise (13 L-1's bands).
        self._budget = budget
        self._fmt: NumberFormat = settings.number_format()
        self._active = False
        self._released = False
        self._target: tuple[int | None, StatsSelection | None] = (None, None)
        #: The target last requested (or found empty), and the generation of its request.
        self._requested: _Key | None = None
        self._gen: int | None = None
        self._labels: tuple[str, ...] = ()
        self._pending_note: str | None = None
        self._allowance = 0
        self._raised_for: _Key | None = None
        self._rows: tuple[ColumnStatsState, ...] = ()
        self._empty_text: str | None = STATS_EMPTY_TEXT
        self._note: str | None = None
        #: Presentations of the shown rows' errors (a refresh asks for each several times).
        self._presented: dict[tuple[int, int], tuple[ErrorInfo, Presentation]] = {}
        self._ceiling: int | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        # A coarse timer may fire 5 % early (286 ms measured): the debounce is a lower bound.
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._fire)
        port.updated.connect(self._on_updated)

    # ================================================================== state
    @property
    def rows(self) -> tuple[ColumnStatsState, ...]:
        """The columns of the last update, in request order (``()`` with an empty text)."""
        return self._rows

    @property
    def empty_text(self) -> str | None:
        """What the pane shows instead of the table, or None when it shows rows."""
        return self._empty_text

    @property
    def note(self) -> str | None:
        """The note "{k:,} selected columns hold text or other values without statistics."
        when some selected columns were left out, else None."""
        return self._note

    @property
    def active(self) -> bool:
        return self._active

    @property
    def number_format(self) -> NumberFormat:
        return self._fmt

    @property
    def allowance(self) -> int:
        """Bytes of the temporary raise the requests carry now (0: none)."""
        return self._allowance

    def pending(self) -> bool:
        """A target change waits for its debounce."""
        return self._timer.isActive()

    # ================================================================== API (4.4.4)
    def set_target(self, file_id: int | None, selection: StatsSelection | None) -> None:
        """What the grid points at now: ``selection`` of the dataset of ``file_id`` (None:
        nothing, e.g. no grid). While the pane is shown the target is requested
        :data:`STATS_DEBOUNCE_MS` after it last changed; setting the same target again
        neither restarts the wait nor requests, unless its last request will never finish
        (the port moved the view: a file was refreshed, changed or closed) or one of its
        columns waits for a worker that is back."""
        if self._released:
            return
        target = (None if file_id is None else operator.index(file_id), selection)
        if target == self._target:
            if self._timer.isActive() or not self._active:
                return
            if self._gen is None or not (self._port_moved() or self._worker_back()):
                return
        self._target = target
        if self._active:
            self._timer.start(STATS_DEBOUNCE_MS)

    def set_number_format(self, fmt: NumberFormat) -> None:
        """The grid's number formats: texts are written again (nothing is requested)."""
        if fmt == self._fmt:
            return
        self._fmt = fmt
        self.changed.emit()

    def stop(self) -> None:
        """Stop the running scan: its columns become "stopped" keeping their last partial
        (the port's update follows)."""
        if self._gen is not None and not self._released:
            self._port.stop(STATS_VIEW)

    def compute_again(self) -> None:
        """Request the current target again now (Compute Again, Retry, after a worker
        restart), keeping a held raise; while the pane is hidden it runs when shown."""
        if self._released:
            return
        self._requested = None
        if self._active:
            self._timer.stop()
            self._fire()

    def raise_budget(self, amount: int) -> None:
        """Request the current target again with a temporary raise of ``amount`` bytes
        (approved by the user); the raise is held until the target changes."""
        amount = max(0, operator.index(amount))
        file_id, selection = self._target
        if self._released or amount == 0 or file_id is None or selection is None:
            return
        if not selection.refs:
            return
        self._allowance = amount
        self._raised_for = (file_id, selection.refs)
        self.compute_again()

    def set_active(self, on: bool) -> None:
        """The pane shown (``True``) or hidden: requests run only while shown. Hiding cancels
        the running work (results that were still coming are asked for again when it shows);
        showing requests the target at once when it is not current."""
        on = bool(on)
        if self._released or on == self._active:
            return
        self._active = on
        if on:
            self._timer.start(0)
            return
        self._timer.stop()
        if self._gen is not None:
            self._port.cancel(STATS_VIEW)
            if not self._rows or any(row.phase in _WAITING for row in self._rows):
                self._requested = None  # cut short: asked again when shown
                self._gen = None
        self._end_raise()

    def texts(self, row: ColumnStatsState) -> StatsTexts | None:
        """The row's statistics as the pane writes them, or None while it has none."""
        if row.stats is None or row.axis is None:
            return None
        return stats_texts(row.stats, row.axis, self._fmt)

    def release(self) -> None:
        """Stop and forget everything (``MainWindow.release()``): the port's work for the
        view is cancelled, a held raise ended, the port's signal disconnected."""
        if self._released:
            return
        self._timer.stop()
        if self._gen is not None or self._requested is not None:
            self._port.cancel(STATS_VIEW)
        self._end_raise()
        self._released = True
        self._active = False
        self._gen = None
        self._requested = None
        with contextlib.suppress(RuntimeError, TypeError):
            self._port.updated.disconnect(self._on_updated)
        self._target = (None, None)
        self._rows = ()
        self._empty_text = STATS_EMPTY_TEXT
        self._note = None
        self.changed.emit()

    # ================================================================== row texts (5.2)
    def status_text(self, row: ColumnStatsState) -> str:
        """The Status cell of ``row`` (contract 5.2)."""
        phase = row.phase
        if phase == "queued":
            return STATUS_QUEUED
        if phase == "scanning":
            return STATUS_SCANNING.format(p=row.percent)
        if phase == "exact":
            return STATUS_EXACT
        if phase == "stopped":
            return STATUS_STOPPED.format(p=row.percent)
        if phase == "not_numeric":
            return row.reason or NOT_NUMERIC_TEXT
        if phase == "unavailable":
            return UNAVAILABLE_TEXT
        presented = self.presentation(row)
        return presented.title if presented is not None else _FAILED_TITLE

    def tooltip(self, row: ColumnStatsState) -> str | None:
        """The tooltip of a failed row's cells: the presented message (5.2)."""
        presented = self.presentation(row)
        if presented is None:
            return None
        return presented.message or presented.title

    def presentation(self, row: ColumnStatsState) -> Presentation | None:
        """A failed row's error in the ``"stats"`` context (title, message, raise offer within
        this computer's memory when the budget is known), or None."""
        error = row.error
        if row.phase != "failed" or error is None:
            return None
        key = (id(error), self._allowance)
        hit = self._presented.get(key)
        if hit is not None and hit[0] is error:
            return hit[1]
        room: int | None = None
        warn: int | None = None
        if self._budget is not None:
            if self._ceiling is None:  # looked up once: it may read a cgroup file (Linux)
                self._ceiling = errors.memory_ceiling_bytes()
            room = errors.raise_room(self._budget.total, self._ceiling)
            warn = errors.raise_warn_room(self._budget.total, self._ceiling)
        presented = ErrorPresenter.present(
            self._error_of(error), context="stats", raise_room=room, raise_warn_room=warn
        )
        self._presented[key] = (error, presented)
        return presented

    def row_actions(self, row: ColumnStatsState) -> tuple[tuple[str, str], ...]:
        """The buttons beside a row's status, ``(action id, label)``: Compute Again for a
        stopped row, Restart Background Worker for an unavailable one; a failed row's Details
        and the presenter's Retry, temporary raise or worker restart."""
        if row.phase == "stopped":
            return ((ACTION_COMPUTE_AGAIN, COMPUTE_AGAIN_TEXT),)
        if row.phase == "unavailable":
            return ((ACTION_RESTART, RESTART_WORKER_TEXT),)
        presented = self.presentation(row)
        if presented is None:
            return ()
        wanted = (ACTION_RETRY, ACTION_RAISE, ACTION_RESTART)
        extra = tuple((a, label) for a, label in presented.actions if a in wanted)
        return ((ACTION_DETAILS, DETAILS_TEXT), *extra)

    def raise_amount(self, row: ColumnStatsState) -> int | None:
        """The temporary raise a failed row's budget refusal asks for (None: none)."""
        if row.phase != "failed" or row.error is None:
            return None
        return budget_raise(self._error_of(row.error))

    def _error_of(self, error: ErrorInfo) -> ErrorInfo:
        """``error`` of a request sent with the held raise, with the raise that lets it through
        as ``required_raise``: core counts the allowance as free memory, so ``needed -
        available`` is only the gap above it (the grid's and the plot's rule)."""
        allowance = self._allowance
        if allowance <= 0 or error.kind != "BudgetExceededError":
            return error
        if error.get("required_raise") is not None:
            return error
        needed, available = error.get("needed"), error.get("available")
        if not isinstance(needed, int) or not isinstance(available, int) or needed <= available:
            return error
        extra = (*error.extra, ("required_raise", allowance + needed - available))
        return dataclasses.replace(error, extra=extra)

    # ================================================================== internals
    def _end_raise(self) -> None:
        self._raised_for = None
        if self._allowance:
            self._allowance = 0
            self._port.end_raise(STATS_VIEW)

    def _port_moved(self) -> bool:
        """The port bumped the view behind the controller's back (a file event), so the last
        request will never finish: it must be asked again."""
        generation = getattr(self._port, "generation", None)
        if self._gen is None or not callable(generation):
            return self._gen is None
        try:
            return int(generation(STATS_VIEW)) != self._gen
        except Exception:  # a port without a usable generation: trust the last request
            log.debug("statistics port generation unavailable", exc_info=True)
            return False

    def _worker_back(self) -> bool:
        """Some shown column waits for the worker and the worker is available again."""
        if not any(row.phase == "unavailable" for row in self._rows):
            return False
        try:
            return bool(self._port.worker_available())
        except Exception:
            log.debug("statistics port availability unknown", exc_info=True)
            return False

    def _show_empty(self, text: str) -> None:
        changed = self._rows != () or self._empty_text != text or self._note is not None
        self._rows = ()
        self._presented.clear()
        self._empty_text = text
        self._note = None
        if changed:
            self.changed.emit()

    @guarded
    def _fire(self) -> None:
        """The target settled (or the pane was shown): request it unless it is current."""
        if not self._active or self._released:
            return
        file_id, selection = self._target
        if file_id is None or selection is None or not selection.refs:
            if self._gen is not None:
                self._port.cancel(STATS_VIEW)
                self._gen = None
            self._end_raise()
            self._requested = None
            if selection is not None and selection.refs is None:
                text = STATS_TOO_MANY_TEXT.format(limit=STATS_MAX_COLUMNS, n=selection.count)
            else:
                text = STATS_EMPTY_TEXT
            self._show_empty(text)
            return
        refs = selection.refs
        note = STATS_SKIPPED_TEXT.format(k=selection.skipped) if selection.skipped > 0 else None
        key: _Key = (file_id, refs)
        if key == self._requested and not self._port_moved() and not self._worker_back():
            self._relabel(selection.labels, note)
            return
        if self._raised_for is not None and key != self._raised_for:
            self._end_raise()  # the raise was for another target
        self._requested = key
        self._labels = selection.labels
        self._pending_note = note
        gen = self._port.bump(STATS_VIEW)
        self._gen = gen  # before the request: a synchronous port may answer inside it
        self._port.request(
            StatsRequest(
                view=STATS_VIEW,
                gen=gen,
                file_id=file_id,
                refs=refs,
                labels=selection.labels,
                allow_temporary_budget=self._allowance,
            )
        )

    def _relabel(self, labels: tuple[str, ...], note: str | None) -> None:
        """The same columns under new names (a column scale's value loaded) or a new note:
        shown without asking the port again."""
        changed = False
        if labels != self._labels:
            self._labels = labels
            if len(self._rows) == len(labels):
                self._rows = tuple(
                    row if row.label == label else dataclasses.replace(row, label=label)
                    for row, label in zip(self._rows, labels, strict=True)
                )
                changed = True
        self._pending_note = note
        if self._rows and note != self._note:
            self._note = note
            changed = True
        if changed:
            self.changed.emit()

    @guarded
    def _on_updated(self, update: object) -> None:
        if not isinstance(update, StatsUpdate) or self._released:
            return
        if update.view != STATS_VIEW or self._gen is None or update.gen != self._gen:
            return
        rows = update.columns
        if len(rows) == len(self._labels):
            rows = tuple(
                row if row.label == label else dataclasses.replace(row, label=label)
                for row, label in zip(rows, self._labels, strict=True)
            )
        self._rows = rows
        self._presented.clear()
        self._empty_text = None if rows else STATS_EMPTY_TEXT
        self._note = self._pending_note if rows else None
        self.changed.emit()

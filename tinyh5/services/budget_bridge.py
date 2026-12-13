"""Memory-budget listener (any thread) to a throttled ``changed`` signal on the UI thread.

``MemoryBudget`` calls its listeners on whichever thread changed it. Posting one Qt event per
call flooded the UI (373,718 events, a 2.9 s stall); a pending flag plus a 100 ms leading-
and trailing-edge timer turned 265,584 listener calls into 14 deliveries that ended on the
final state [Q15].

Foreign threads never touch a :class:`BudgetBridge`: the listener stores the snapshot in a
plain :class:`_State` and emits on one module-level ``_Kicker`` QObject that is created on the
UI thread and never freed, so no QObject is ever dereferenced or released on a foreign thread
[C3]. The kick is delivered (queued) on the UI thread, which looks the bridge up through a
weak reference.

``MemoryBudget`` calls listeners only when total usage crosses a 1 % step of the total (20 MB
of a 2 GiB budget), so a change inside one step was never shown: the gauge read "0 B" with
15.8 MB in use (measured by W3-A). The bridge therefore also re-reads the budget every
:data:`REFRESH_MS` on the UI thread and delivers the snapshot when it differs from the newest
one, through the same throttle.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from functools import partial
from typing import Final

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from shiboken6 import isValid

from tinyh5.core.budget import BudgetSnapshot, MemoryBudget

__all__ = ["REFRESH_MS", "BudgetBridge"]

log = logging.getLogger(__name__)

#: Interval of the UI-thread re-read that shows changes smaller than the budget's 1 % listener
#: step (one ``snapshot()`` per second: 3.3 us, plus 0.9 us to compare, measured).
REFRESH_MS: Final = 1000


class _State:
    """Plain state shared with the listener thread(s)."""

    __slots__ = ("bridge_ref", "closed", "latest", "pending")

    def __init__(self, bridge: BudgetBridge, latest: BudgetSnapshot) -> None:
        self.bridge_ref: weakref.ref[BudgetBridge] = weakref.ref(bridge)
        self.latest = latest
        self.pending = False
        self.closed = False


class _Kicker(QObject):
    kick = Signal(object)  # _State


_KICKER: list[_Kicker] = []  # at most one; never freed (see the module docstring)


def _kicker() -> _Kicker:
    """The process-wide kicker (created on first use, on the UI thread)."""
    if _KICKER and isValid(_KICKER[-1]):
        return _KICKER[-1]
    kicker = _Kicker()
    kicker.kick.connect(_on_kick, Qt.ConnectionType.QueuedConnection)
    _KICKER.append(kicker)
    return kicker


def _on_kick(state: _State) -> None:
    """UI thread (queued)."""
    try:
        state.pending = False  # clear first, then read ``latest`` (see _listener)
        if state.closed:
            return
        bridge = state.bridge_ref()
        if bridge is not None:
            bridge._on_kick()
    except Exception:
        log.exception("budget bridge delivery failed")


def _listener(state: _State, kicker: _Kicker, snapshot: BudgetSnapshot) -> None:
    """Any thread; must be cheap. Writes ``latest`` before reading ``pending`` so a kick
    being handled on the UI thread always sees this snapshot or schedules another kick."""
    state.latest = snapshot
    if state.pending or state.closed:
        return
    state.pending = True
    try:
        kicker.kick.emit(state)
    except RuntimeError:  # the kicker's C++ object is gone: the application is exiting
        state.pending = False


class BudgetBridge(QObject):
    """Throttled budget snapshots for the UI (status-bar gauge, debug overlay).

    Thread: UI for construction, :meth:`latest`, :meth:`close` and ``changed``.
    """

    changed = Signal(object)  # BudgetSnapshot; UI thread, at most about 10 per second

    def __init__(
        self, budget: MemoryBudget, interval_ms: int = 100, *, refresh_ms: int = REFRESH_MS
    ) -> None:
        super().__init__()
        self._budget = budget
        self._dirty = False
        self._closed = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(max(0, int(interval_ms)))
        self._timer.timeout.connect(self._on_timer)
        self._state = _State(self, budget.snapshot())
        kicker = _kicker()
        self._kicker = kicker
        self._unsubscribe: Callable[[], None] = budget.add_listener(
            partial(_listener, self._state, kicker)
        )
        # Changes inside one 1 % listener step: re-read the budget now and then (module doc).
        self._refresh = QTimer(self)
        self._refresh.setInterval(max(1, int(refresh_ms)))
        self._refresh.timeout.connect(self._on_refresh)
        self._refresh.start()
        # The first ``changed`` carries the snapshot of construction (or a newer one); it is
        # queued so that slots connected right after construction receive it.
        _listener(self._state, kicker, self._state.latest)

    def latest(self) -> BudgetSnapshot:
        """The newest snapshot any listener call delivered (or the one taken at
        construction)."""
        return self._state.latest

    def close(self) -> None:
        """Stop listening; nothing is emitted afterwards. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._state.closed = True
        self._unsubscribe()
        self._timer.stop()
        self._refresh.stop()

    # ------------------------------------------------------------------ UI thread
    def _on_kick(self) -> None:
        if self._closed:
            return
        if self._timer.isActive():
            self._dirty = True  # trailing edge: emitted when the timer fires
            return
        self._emit_latest()
        self._timer.start()

    def _on_timer(self) -> None:
        try:
            if self._dirty and not self._closed:
                self._dirty = False
                self._emit_latest()
                self._timer.start()
        except Exception:
            log.exception("budget bridge timer failed")

    def _on_refresh(self) -> None:
        """Deliver the budget's state when it moved within a listener step. A listener call
        racing this one may be overwritten by this (older) snapshot; the next refresh, one
        interval later, shows the newer state again."""
        try:
            if self._closed:
                return
            fresh = self._budget.snapshot()
            if fresh != self._state.latest:
                _listener(self._state, self._kicker, fresh)
        except Exception:
            log.exception("budget bridge refresh failed")

    def _emit_latest(self) -> None:
        self.changed.emit(self._state.latest)

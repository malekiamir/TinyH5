"""Cooperative GIL pacing for a thread that works for a long time (the I/O thread).

CPython hands the GIL to a waiting thread in one of two ways: the holder releases it while the
waiter is awake to take it, or the waiter's wait of one switch interval runs out and it asks the
holder to drop it (a forced switch). Every release of the GIL wakes the waiter and restarts that
wait, also when the holder takes the GIL back before the waiter could run. h5py releases the GIL
for well under a microsecond around ``H5Idec_ref`` (every h5py object dropped: 2.2 per cached
inspect job) and around each Python callback of ``H5Dchunk_iter`` (one per chunk), so a thread
that runs such jobs without a pause restarts the UI thread's wait every 35-100 µs: the wait never
runs out, the switch is never forced, and the UI thread gets the GIL only when it wins a race it
often loses (locally on macOS it waited up to 26 ms for one entry; on CI's Linux runner, where a
woken thread likely re-takes the mutex behind the thread that just released it, the UI did not
tick for 249 ms while the I/O thread ran 1,075 such jobs).

A :class:`GilPacer` bounds that wait: once its thread has worked for ``slice_ns`` since its last
pause (or since it was last idle), :meth:`GilPacer.poll` sleeps ``pause_s`` (releasing the GIL for
long enough that a waiting thread wakes and takes it, and then keeps it through its own Python
calls while this thread waits behind it).

One such pause is not a turn of the UI thread. Between two ticks of its event loop it enters Python
10-20 times and runs C++ in between, and a pause of 0.35 ms often ended in one of those gaps: on
CI's slowest Linux runners (AMD EPYC 7763) the UI then waited for the next pause, and the next, for
up to 181 ms in all (CI runs 26 and 44). So a pacer can be told how to see that the other thread
had its turn (:meth:`GilPacer.wait_for`), and then pauses until it did, for at most ``turn_ns``.

The thread calls :meth:`GilPacer.poll` at safe points only: between jobs, in
:meth:`tinyh5.services.requests.CancelToken.check`, and every :data:`YIELD_EVERY` chunks of an
``H5Dchunk_iter`` walk. Code that may run on any thread calls :func:`yield_point`, which polls the
calling thread's pacer (:func:`install`) and does nothing on a thread without one (the UI thread,
the worker process, tests that run jobs synchronously).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Final

__all__ = ["YIELD_EVERY", "GilPacer", "current", "install", "yield_point"]

#: Loops that call back into Python per item (an ``H5Dchunk_iter`` walk) call
#: :func:`yield_point` once per this many items (a power of two: ``n & (YIELD_EVERY - 1)``).
YIELD_EVERY: Final = 1024


class GilPacer:
    """Pauses its thread once it has worked ``slice_ns`` since its last pause or
    :meth:`restart`: a sleep of ``pause_s``, repeated while the thread found the GIL taken when
    it woke, for at most ``hold_ns`` in all. Another thread then holds it in the middle of its
    work, and would otherwise wait again at its next call into Python (a UI pass is many
    calls). The GIL counts as taken when a sleep lasted more than ``busy_ns`` beyond the
    shortest sleep this pacer has seen: how much longer than asked a sleep takes differs by
    platform and load (macOS 1.5 times as long, Linux 50 µs more), so the shortest one stands
    for the time it takes when nobody holds the GIL. With :meth:`wait_for` the sleep is also
    repeated until the other thread had its turn. ``clock`` (nanoseconds) and ``sleep``
    (seconds) are injectable for tests. Not thread-safe: one pacer per thread; read the
    counters from anywhere."""

    __slots__ = (
        "_clock",
        "_had_turn",
        "_shortest_ns",
        "_since",
        "_sleep",
        "busy_ns",
        "hold_ns",
        "pause_s",
        "paused_ns",
        "pauses",
        "polls",
        "slice_ns",
        "turn_ns",
    )

    def __init__(
        self,
        slice_ns: int,
        pause_s: float,
        *,
        busy_ns: int | None = None,
        hold_ns: int | None = None,
        clock: Callable[[], int] = time.perf_counter_ns,
        sleep: Callable[[float], object] = time.sleep,
    ) -> None:
        """``busy_ns`` defaults to twice the pause, ``hold_ns`` to one slice: beside another
        thread that keeps the GIL busy, this one still has at least half of the time."""
        if slice_ns <= 0 or pause_s <= 0:
            raise ValueError(f"need slice_ns > 0 and pause_s > 0, got {slice_ns!r}, {pause_s!r}")
        self.slice_ns = int(slice_ns)
        self.pause_s = float(pause_s)
        self.busy_ns = int(2 * pause_s * 1e9) if busy_ns is None else int(busy_ns)
        self.hold_ns = self.slice_ns if hold_ns is None else int(hold_ns)
        self._clock = clock
        self._sleep = sleep
        self._since = clock()
        self._shortest_ns: int | None = None
        self._had_turn: Callable[[], bool] | None = None
        self.turn_ns = 0
        #: Polls that paused, sleeps taken, and the pauses' summed wall time (the waits for the
        #: GIL after each sleep included).
        self.polls = 0
        self.pauses = 0
        self.paused_ns = 0

    @property
    def shortest_ns(self) -> int | None:
        """The shortest sleep seen (``None`` before the first)."""
        return self._shortest_ns

    def wait_for(self, had_turn: Callable[[], bool] | None, turn_ns: int) -> None:
        """Pause until the other thread had its turn: each pause goes on until ``had_turn``
        returns True, for at most ``turn_ns``. It runs on the paced thread, at its safe points: it
        must not block and must not raise. ``None`` ends this. Call on the paced thread."""
        self._had_turn = had_turn
        self.turn_ns = int(turn_ns)

    def restart(self) -> None:
        """Start a fresh slice now (the thread was idle: it held no GIL while it waited)."""
        self._since = self._clock()

    def poll(self) -> bool:
        """Pause if the slice is used up; True when it paused. Call only where the thread holds
        no lock that another thread waits for without a timeout."""
        start = self._clock()
        if start - self._since < self.slice_ns:
            return False
        self.polls += 1
        had_turn = self._had_turn
        woke = start
        while True:
            self._sleep(self.pause_s)
            before, woke = woke, self._clock()
            self.pauses += 1
            took = woke - before
            shortest = took if self._shortest_ns is None else min(self._shortest_ns, took)
            self._shortest_ns = shortest
            spent = woke - start
            taken = took > shortest + self.busy_ns and spent < self.hold_ns
            waiting = had_turn is not None and spent < self.turn_ns and not had_turn()
            if not taken and not waiting:
                break
        self._since = woke
        self.paused_ns += woke - start
        return True


class _Local(threading.local):
    pacer: GilPacer | None = None


_local: Final = _Local()


def install(pacer: GilPacer | None) -> None:
    """Make ``pacer`` the calling thread's (``None``: the thread has none)."""
    _local.pacer = pacer


def current() -> GilPacer | None:
    """The calling thread's pacer, if any."""
    return _local.pacer


def yield_point() -> bool:
    """A safe point of the calling thread's work: :meth:`GilPacer.poll` of its pacer; False
    without one."""
    pacer = _local.pacer
    return pacer is not None and pacer.poll()

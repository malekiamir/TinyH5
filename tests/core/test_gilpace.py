"""The cooperative GIL pacer (``tinyh5.core.gilpace``): when it pauses, how long, and on which
thread. Every test drives the pacer's own clock and sleep, so none depends on timing."""

from __future__ import annotations

import threading

import pytest

from tinyh5.core import gilpace
from tinyh5.core.gilpace import YIELD_EVERY, GilPacer

MS = 1_000_000


class FakeTime:
    """A clock in nanoseconds that only moves when told to; each sleep moves it by the next of
    ``sleeps`` (nanoseconds; the requested pause when there are none left)."""

    def __init__(self, sleeps: list[int] | None = None) -> None:
        self.now = 0
        self.sleeps = list(sleeps or [])
        self.slept: list[float] = []

    def clock(self) -> int:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += self.sleeps.pop(0) if self.sleeps else round(seconds * 1e9)


def pacer(fake: FakeTime, **kw: int) -> GilPacer:
    return GilPacer(5 * MS, 0.00025, clock=fake.clock, sleep=fake.sleep, **kw)


@pytest.fixture(autouse=True)
def _no_pacer_left() -> object:
    yield
    gilpace.install(None)


def test_no_pause_before_the_slice_is_used_up() -> None:
    fake = FakeTime()
    p = pacer(fake)
    fake.now = 5 * MS - 1
    assert p.poll() is False
    assert fake.slept == []
    assert (p.polls, p.pauses, p.paused_ns) == (0, 0, 0)


def test_one_pause_once_the_slice_is_used_up_then_a_fresh_slice() -> None:
    fake = FakeTime()
    p = pacer(fake)
    fake.now = 5 * MS
    assert p.poll() is True
    assert fake.slept == [0.00025]
    assert (p.polls, p.pauses, p.paused_ns) == (1, 1, 250_000)
    # the next slice starts when the pause ended
    fake.now += 5 * MS - 1
    assert p.poll() is False
    fake.now += 1
    assert p.poll() is True
    assert p.polls == 2


def test_restart_starts_a_fresh_slice() -> None:
    """After an idle wait (no GIL held) the thread gets a whole slice again."""
    fake = FakeTime()
    p = pacer(fake)
    fake.now = 4 * MS
    p.restart()
    fake.now = 8 * MS
    assert p.poll() is False
    fake.now = 9 * MS
    assert p.poll() is True


def test_pauses_repeat_while_the_gil_was_taken_when_the_thread_woke() -> None:
    """A sleep that lasted more than ``busy_ns`` (twice the pause by default) beyond the
    shortest one seen means another thread held the GIL when this one woke: it is in the
    middle of its work, so the thread pauses again; a sleep of the usual length ends the
    pause."""
    fake = FakeTime(sleeps=[300_000, 3 * MS, 900_000, 700_000])
    p = pacer(fake)
    assert p.busy_ns == 500_000
    fake.now = 5 * MS
    assert p.poll() is True  # the first sleep: nothing to compare it with yet
    assert p.shortest_ns == 300_000
    fake.now += 5 * MS
    assert p.poll() is True
    assert len(fake.slept) == 4  # 3 ms and 0.9 ms: taken; 0.7 ms: free
    assert (p.polls, p.pauses) == (2, 4)
    assert p.paused_ns == 300_000 + 4_600_000
    # the slice restarts at the end of the last sleep
    fake.now += 5 * MS - 1
    assert p.poll() is False


def test_a_platform_that_sleeps_longer_than_asked_does_not_look_busy() -> None:
    """Sleeps of 1 ms for the 0.25 ms asked (a coarse timer), or a first sleep that was itself
    held up: only a sleep longer than the shortest one by ``busy_ns`` repeats."""
    fake = FakeTime(sleeps=[2 * MS, MS, MS, 1_400_000, MS])
    p = pacer(fake)
    for _ in range(5):
        fake.now += 5 * MS
        assert p.poll() is True
    assert (p.polls, p.pauses) == (5, 5)
    assert p.shortest_ns == MS


def test_repeated_pauses_end_after_hold_ns() -> None:
    """Another thread that keeps the GIL for long (a 100 ms batch) does not stop this one for
    more than ``hold_ns`` (one slice by default: it keeps at least half of the time) per
    poll."""
    fake = FakeTime(sleeps=[250_000] + [2 * MS] * 100)
    p = pacer(fake)
    assert p.hold_ns == 5 * MS
    fake.now = 5 * MS
    assert p.poll() is True
    fake.now += 5 * MS
    assert p.poll() is True
    assert p.pauses == 1 + 3  # 2, 4, then 6 ms >= the hold
    assert p.paused_ns == 250_000 + 6 * MS


def test_a_pause_lasts_until_the_other_thread_had_its_turn() -> None:
    """R5 on CI runs 26 and 44: one sleep ended while the UI thread was between two entries into
    Python, in the middle of its pass. The pause goes on until the turn is over."""
    fake = FakeTime()
    p = pacer(fake)
    over_at = 6 * MS
    p.wait_for(lambda: fake.now >= over_at, 4 * MS)
    fake.now = 5 * MS
    assert p.poll() is True
    assert fake.now == 6 * MS  # four sleeps of 0.25 ms
    assert (p.polls, p.pauses, p.paused_ns) == (1, 4, MS)
    fake.now += 5 * MS  # nothing to wait for: one sleep, as without wait_for
    assert p.poll() is True
    assert (p.polls, p.pauses) == (2, 5)


def test_a_pause_ends_after_turn_ns_at_the_latest() -> None:
    """A UI thread in a long paint never stops this one for more than ``turn_ns`` per slice."""
    fake = FakeTime()
    p = pacer(fake)
    p.wait_for(lambda: False, 2 * MS)
    fake.now = 5 * MS
    assert p.poll() is True
    assert p.paused_ns == 2 * MS
    assert p.pauses == 8


def test_a_taken_gil_is_waited_for_after_the_turn_and_beyond_turn_ns() -> None:
    """Both reasons to go on are independent: the turn's end does not end the pause while the GIL
    is found taken, and ``turn_ns`` does not shorten ``hold_ns``."""
    fake = FakeTime(sleeps=[250_000, 2 * MS, 2 * MS, 250_000])
    p = pacer(fake)
    p.wait_for(lambda: True, MS)
    fake.now = 5 * MS
    assert p.poll() is True  # learns the usual length
    fake.now += 5 * MS
    assert p.poll() is True
    assert p.pauses == 1 + 3
    assert p.paused_ns == 250_000 + 4_250_000


def test_wait_for_none_ends_the_waiting() -> None:
    fake = FakeTime()
    p = pacer(fake)
    p.wait_for(lambda: False, 4 * MS)
    p.wait_for(None, 0)
    fake.now = 5 * MS
    assert p.poll() is True
    assert p.pauses == 1


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="slice_ns"):
        GilPacer(0, 0.001)
    with pytest.raises(ValueError, match="pause_s"):
        GilPacer(MS, 0.0)


def test_yield_point_without_a_pacer_does_nothing() -> None:
    assert gilpace.current() is None
    assert gilpace.yield_point() is False


def test_yield_point_polls_the_calling_threads_pacer_only() -> None:
    fake = FakeTime()
    p = pacer(fake)
    gilpace.install(p)
    assert gilpace.current() is p
    fake.now = 5 * MS
    other: list[object] = []

    def elsewhere() -> None:
        other.append(gilpace.current())
        other.append(gilpace.yield_point())

    thread = threading.Thread(target=elsewhere)
    thread.start()
    thread.join(10)
    assert other == [None, False]  # another thread has no pacer: this one's is untouched
    assert p.polls == 0
    assert gilpace.yield_point() is True
    assert p.polls == 1
    gilpace.install(None)
    assert gilpace.current() is None
    fake.now += 10 * MS
    assert gilpace.yield_point() is False


def test_yield_every_is_a_power_of_two() -> None:
    """Loops test ``n & (YIELD_EVERY - 1)``."""
    assert YIELD_EVERY > 0
    assert YIELD_EVERY & (YIELD_EVERY - 1) == 0

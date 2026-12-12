"""Tests for ``tinyh5.core.budget``: the global memory budget, its accounts, leases and
listeners."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import FrozenInstanceError

import pytest

from tinyh5.core import budget as budget_mod
from tinyh5.core.budget import (
    ACCOUNTS,
    BLOCK_CACHE,
    DECODED_STRINGS,
    DEFAULT_SHARES,
    HDF5_CACHES,
    MAX_DEFAULT_TOTAL,
    MIN_DEFAULT_TOTAL,
    MIN_TOTAL,
    PLOT_BUFFERS,
    READ_SCRATCH,
    WORKER,
    AccountSnapshot,
    BudgetLease,
    BudgetSnapshot,
    MemoryBudget,
    default_total,
)
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.util import GiB, MiB, TiB, fmt_bytes

TOTAL = 100 * MiB
STEP = TOTAL // 100  # listeners hear about usage in steps of 1 % of the total
LOGGER = "tinyh5.core.budget"


class Events:
    """A listener that records the snapshots it receives."""

    def __init__(self) -> None:
        self.snapshots: list[BudgetSnapshot] = []

    def __call__(self, snapshot: BudgetSnapshot) -> None:
        self.snapshots.append(snapshot)

    def __len__(self) -> int:
        return len(self.snapshots)

    def clear(self) -> None:
        self.snapshots.clear()

    @property
    def last(self) -> BudgetSnapshot:
        return self.snapshots[-1]

    def last_over_limit(self) -> tuple[str, ...]:
        return self.snapshots[-1].over_limit


class _Cycle:
    """Holds a lease in a reference cycle, so only the cyclic garbage collector frees it."""

    def __init__(self, lease: BudgetLease) -> None:
        self.lease = lease
        self.me = self


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(total=TOTAL)


# ---------------------------------------------------------------------------------- defaults


def test_account_names_and_default_shares() -> None:
    assert ACCOUNTS == (
        "block_cache",
        "hdf5_caches",
        "read_scratch",
        "plot_buffers",
        "decoded_strings",
        "worker",
    )
    assert (BLOCK_CACHE, HDF5_CACHES, READ_SCRATCH, PLOT_BUFFERS, DECODED_STRINGS, WORKER) == (
        ACCOUNTS
    )
    assert dict(DEFAULT_SHARES) == {
        BLOCK_CACHE: 0.40,
        HDF5_CACHES: 0.15,
        READ_SCRATCH: 0.15,
        PLOT_BUFFERS: 0.10,
        DECODED_STRINGS: 0.05,
        WORKER: 0.15,
    }
    assert math.isclose(sum(DEFAULT_SHARES.values()), 1.0)
    with pytest.raises(TypeError):
        DEFAULT_SHARES[WORKER] = 0.5  # type: ignore[index]


@pytest.mark.parametrize(
    ("ram", "expected"),
    [
        (0, 256 * MiB),
        (512 * MiB, 256 * MiB),
        (1 * GiB, 256 * MiB),
        (4 * GiB, 1 * GiB),
        (6 * GiB, 1536 * MiB),
        (8 * GiB, 2 * GiB),
        (64 * GiB, 2 * GiB),
        (2 * TiB, 2 * GiB),
    ],
)
def test_default_total_is_a_quarter_of_ram_clamped(ram: int, expected: int) -> None:
    assert default_total(ram) == expected


def test_default_total_bounds() -> None:
    assert (256 * MiB, 2 * GiB) == (MIN_DEFAULT_TOTAL, MAX_DEFAULT_TOTAL)
    assert default_total(-1) == MIN_DEFAULT_TOTAL  # a nonsensical probe result still clamps
    assert default_total(4 * MAX_DEFAULT_TOTAL - 4) == MAX_DEFAULT_TOTAL - 1
    assert default_total(4 * MIN_DEFAULT_TOTAL + 4) == MIN_DEFAULT_TOTAL + 1


def test_default_total_reads_the_memory_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(budget_mod, "memory_ceiling_bytes", lambda: 4 * GiB)
    assert default_total() == 1 * GiB
    assert MemoryBudget().total == 1 * GiB


def test_limits_are_int_total_times_share(budget: MemoryBudget) -> None:
    assert budget.total == TOTAL
    assert budget.accounts == ACCOUNTS
    for account in ACCOUNTS:
        assert budget.share(account) == DEFAULT_SHARES[account]
        assert budget.limit(account) == int(TOTAL * DEFAULT_SHARES[account])
    odd = MemoryBudget(total=123_456_789)
    limits = [odd.limit(a) for a in ACCOUNTS]
    assert limits == [int(123_456_789 * DEFAULT_SHARES[a]) for a in ACCOUNTS]
    assert sum(limits) <= 123_456_789


def test_custom_accounts() -> None:
    budget = MemoryBudget(total=10 * MiB, shares={"a": 0.5, "b": 0.25})
    assert budget.accounts == ("a", "b")
    assert (budget.limit("a"), budget.limit("b")) == (5 * MiB, int(10 * MiB * 0.25))
    with pytest.raises(ValueError, match="unknown budget account"):
        budget.used(READ_SCRATCH)


def test_invalid_totals(budget: MemoryBudget) -> None:
    for bad in (0, -1, MIN_TOTAL - 1):
        with pytest.raises(ValueError, match="at least"):
            MemoryBudget(total=bad)
        with pytest.raises(ValueError, match="at least"):
            budget.set_total(bad)
    assert budget.total == TOTAL
    assert MemoryBudget(total=MIN_TOTAL).total == MIN_TOTAL


@pytest.mark.parametrize(
    "shares",
    [
        {},
        {"a": -0.1},
        {"a": math.nan},
        {"a": math.inf},
        {"a": 0.5, "b": -math.inf},
        {"a": 0.6, "b": 0.5},
    ],
    ids=["empty", "negative", "nan", "inf", "minus-inf", "sum-above-1"],
)
def test_invalid_shares(shares: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"account|shares"):
        MemoryBudget(total=TOTAL, shares=shares)


def test_shares_may_sum_to_one_with_rounding_error() -> None:
    budget = MemoryBudget(total=TOTAL, shares={"a": 0.5, "b": 0.5 + 1e-12})
    assert budget.limit("b") == int(TOTAL * (0.5 + 1e-12))


@pytest.mark.parametrize(
    "shares",
    [
        {BLOCK_CACHE: 1.0},  # accounts removed
        {**DEFAULT_SHARES, "extra": 0.0},  # account added
        {**DEFAULT_SHARES, READ_SCRATCH: math.nan},
        {**DEFAULT_SHARES, READ_SCRATCH: -0.15},
        {**DEFAULT_SHARES, READ_SCRATCH: 0.5},  # sums to 1.35
    ],
    ids=["removed", "added", "nan", "negative", "sum-above-1"],
)
def test_failed_set_shares_changes_nothing(budget: MemoryBudget, shares: dict[str, float]) -> None:
    events = Events()
    budget.add_listener(events)
    with pytest.raises(ValueError, match=r"account|shares"):
        budget.set_shares(shares)
    assert budget.accounts == ACCOUNTS
    for account in ACCOUNTS:
        assert budget.share(account) == DEFAULT_SHARES[account]
        assert budget.limit(account) == int(TOTAL * DEFAULT_SHARES[account])
    assert len(events) == 0


# ---------------------------------------------------------------------------------- reserving


def test_try_reserve_respects_the_account_limit(budget: MemoryBudget) -> None:
    limit = budget.limit(READ_SCRATCH)
    assert budget.try_reserve(READ_SCRATCH, limit)
    assert not budget.try_reserve(READ_SCRATCH, 1)
    assert budget.used(READ_SCRATCH) == budget.used() == limit
    assert budget.available(READ_SCRATCH) == 0
    assert budget.available() == budget.available(None, borrow=True) == TOTAL - limit
    assert budget.available(BLOCK_CACHE) == budget.limit(BLOCK_CACHE)
    assert budget.try_reserve(BLOCK_CACHE, 1)  # other accounts are unaffected


def test_try_reserve_respects_the_total(budget: MemoryBudget) -> None:
    assert budget.try_reserve(READ_SCRATCH, 95 * MiB, borrow=True)
    assert budget.available(BLOCK_CACHE) == 5 * MiB  # the total is the tighter bound
    assert not budget.try_reserve(BLOCK_CACHE, 5 * MiB + 1)
    assert budget.try_reserve(BLOCK_CACHE, 5 * MiB)
    assert budget.used() == TOTAL
    assert budget.available() == 0
    assert not budget.try_reserve(WORKER, 1, borrow=True)


def test_borrow_ignores_the_account_limit_but_not_the_total(budget: MemoryBudget) -> None:
    assert budget.try_reserve(READ_SCRATCH, 50 * MiB, borrow=True)
    assert budget.used(READ_SCRATCH) == 50 * MiB > budget.limit(READ_SCRATCH)
    assert budget.snapshot().over_limit == (READ_SCRATCH,)
    assert budget.available(READ_SCRATCH) == 0
    assert budget.available(READ_SCRATCH, borrow=True) == 50 * MiB
    assert not budget.try_reserve(READ_SCRATCH, 50 * MiB + 1, borrow=True)
    assert budget.try_reserve(READ_SCRATCH, 50 * MiB, borrow=True)
    assert budget.available(READ_SCRATCH, borrow=True) == 0


def test_force_enforces_nothing(budget: MemoryBudget) -> None:
    assert budget.try_reserve(HDF5_CACHES, 150 * MiB, force=True)
    snapshot = budget.snapshot()
    assert snapshot.used == 150 * MiB
    assert snapshot.over_limit == (HDF5_CACHES, "total")
    assert budget.available() == 0
    assert budget.available(READ_SCRATCH) == budget.available(READ_SCRATCH, borrow=True) == 0
    assert not budget.try_reserve(READ_SCRATCH, 1)
    assert not budget.try_reserve(READ_SCRATCH, 1, borrow=True)
    lease = budget.reserve(PLOT_BUFFERS, MiB, force=True)
    assert lease.nbytes == MiB
    assert budget.used() == 151 * MiB
    lease.release()


def test_zero_byte_reservations_always_fit(budget: MemoryBudget) -> None:
    # Forced metadata-cache reservations can push usage past the total; an empty read must
    # still go through instead of failing with "needs 0 B of memory".
    held = budget.reserve(HDF5_CACHES, 150 * MiB, force=True)
    assert budget.try_reserve(HDF5_CACHES, 0)  # account over its limit
    assert budget.try_reserve(READ_SCRATCH, 0)  # total exceeded
    lease = budget.reserve(READ_SCRATCH, 0, borrow=True)
    assert (lease.nbytes, lease.released) == (0, False)
    lease.release()
    held.release()
    assert budget.used() == 0


def test_reserve_raises_budget_exceeded(budget: MemoryBudget) -> None:
    held = budget.reserve(READ_SCRATCH, 10 * MiB)
    free = budget.limit(READ_SCRATCH) - 10 * MiB
    with pytest.raises(BudgetExceededError) as info:
        budget.reserve(READ_SCRATCH, 10 * MiB)
    err = info.value
    assert (err.needed, err.available, err.account) == (10 * MiB, free, READ_SCRATCH)
    assert str(err) == (
        f"This needs 10.0 MB of memory, but only {fmt_bytes(free)} of the memory budget is free."
    )
    assert budget.used(READ_SCRATCH) == 10 * MiB  # a failed reservation changes nothing
    with pytest.raises(BudgetExceededError) as info:
        budget.reserve(READ_SCRATCH, 95 * MiB, borrow=True)
    assert info.value.available == TOTAL - 10 * MiB  # with borrow: the free part of the total
    held.release()
    assert budget.used() == 0


def test_release_clamps_and_logs_over_release(
    budget: MemoryBudget, caplog: pytest.LogCaptureFixture
) -> None:
    assert budget.try_reserve(READ_SCRATCH, 10 * MiB)
    assert budget.try_reserve(BLOCK_CACHE, 3 * MiB)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        budget.release(READ_SCRATCH, 20 * MiB)
    assert budget.used(READ_SCRATCH) == 0
    assert budget.used() == 3 * MiB  # the total lost only what the account held
    records = [r for r in caplog.records if r.name == LOGGER]
    assert [r.levelno for r in records] == [logging.WARNING]
    assert records[0].getMessage() == (
        f"budget account read_scratch released {20 * MiB} bytes but only {10 * MiB} were reserved"
    )


def test_negative_amounts_raise(budget: MemoryBudget) -> None:
    with pytest.raises(ValueError, match="negative"):
        budget.try_reserve(READ_SCRATCH, -1)
    with pytest.raises(ValueError, match="negative"):
        budget.reserve(READ_SCRATCH, -1)
    with pytest.raises(ValueError, match="negative"):
        budget.release(READ_SCRATCH, -1)
    assert budget.used() == 0


def test_unknown_accounts_raise(budget: MemoryBudget) -> None:
    calls: list[Callable[[], object]] = [
        lambda: budget.try_reserve("nope", 1),
        lambda: budget.reserve("nope", 1),
        lambda: budget.release("nope", 1),
        lambda: budget.used("nope"),
        lambda: budget.peak("nope"),
        lambda: budget.limit("nope"),
        lambda: budget.share("nope"),
        lambda: budget.available("nope"),
        lambda: budget.available("nope", borrow=True),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="unknown budget account 'nope'"):
            call()
    assert budget.used() == 0


def test_peak_and_reset_peaks(budget: MemoryBudget) -> None:
    assert budget.try_reserve(READ_SCRATCH, 10 * MiB)
    assert budget.try_reserve(READ_SCRATCH, 5 * MiB)
    budget.release(READ_SCRATCH, 12 * MiB)
    assert budget.used(READ_SCRATCH) == 3 * MiB
    assert budget.peak(READ_SCRATCH) == 15 * MiB
    assert budget.peak(BLOCK_CACHE) == 0
    assert budget.snapshot().account(READ_SCRATCH).peak == 15 * MiB
    budget.reset_peaks()
    assert budget.peak(READ_SCRATCH) == 3 * MiB  # a reset starts from current usage
    budget.release(READ_SCRATCH, 3 * MiB)
    assert budget.peak(READ_SCRATCH) == 3 * MiB
    budget.reset_peaks()
    assert budget.peak(READ_SCRATCH) == 0
    assert budget.try_reserve(WORKER, 200 * MiB, force=True)
    assert budget.peak(WORKER) == 200 * MiB  # forced reservations count too


# ---------------------------------------------------------------------------------- configuration


def test_set_total_resplits_and_notifies(budget: MemoryBudget) -> None:
    events = Events()
    budget.add_listener(events)
    assert budget.try_reserve(BLOCK_CACHE, 30 * MiB)
    events.clear()
    budget.set_total(200 * MiB)
    assert budget.total == 200 * MiB
    for account in ACCOUNTS:
        assert budget.limit(account) == int(200 * MiB * DEFAULT_SHARES[account])
    assert len(events) == 1
    assert (events.last.total, events.last.used) == (200 * MiB, 30 * MiB)
    assert {a.name: a.limit for a in events.last.accounts} == {a: budget.limit(a) for a in ACCOUNTS}
    budget.set_total(200 * MiB)  # every configuration change notifies
    assert len(events) == 2
    budget.set_total(50 * MiB)  # block_cache limit 20 MB < 30 MB used
    assert events.last_over_limit() == (BLOCK_CACHE,)
    budget.set_total(16 * MiB)  # below the used total as well
    assert events.last_over_limit() == (BLOCK_CACHE, "total")
    assert len(events) == 4


def test_set_shares_resplits_keeps_order_and_notifies(budget: MemoryBudget) -> None:
    events = Events()
    budget.add_listener(events)
    new = {  # a different key order than ACCOUNTS
        WORKER: 0.30,
        BLOCK_CACHE: 0.30,
        HDF5_CACHES: 0.10,
        READ_SCRATCH: 0.20,
        PLOT_BUFFERS: 0.05,
        DECODED_STRINGS: 0.05,
    }
    budget.set_shares(new)
    assert budget.accounts == ACCOUNTS  # display order stays stable
    for account in ACCOUNTS:
        assert budget.share(account) == new[account]
        assert budget.limit(account) == int(TOTAL * new[account])
    assert len(events) == 1
    assert tuple(a.name for a in events.last.accounts) == ACCOUNTS
    assert events.last.account(READ_SCRATCH).limit == int(TOTAL * 0.20)


# ---------------------------------------------------------------------------------- listeners


def test_unsubscribe(budget: MemoryBudget) -> None:
    events = Events()
    unsubscribe = budget.add_listener(events)
    budget.set_total(TOTAL)
    assert len(events) == 1
    unsubscribe()
    unsubscribe()  # a second call is a no-op
    budget.set_total(TOTAL)
    assert budget.try_reserve(READ_SCRATCH, 10 * MiB)
    assert len(events) == 1


def test_unsubscribe_removes_only_its_own_registration(budget: MemoryBudget) -> None:
    """Regression test: unsubscribe() used to remove any registration of an equal callable, so
    calling it twice also silenced a second subscriber that used the same function."""
    events = Events()
    first = budget.add_listener(events)
    second = budget.add_listener(events)  # the same callable, registered again
    budget.set_total(TOTAL)
    assert len(events) == 2
    first()
    first()
    events.clear()
    budget.set_total(TOTAL)
    assert len(events) == 1  # the second registration still hears changes
    second()
    second()
    budget.set_total(TOTAL)
    assert len(events) == 1


@pytest.mark.allow_logged_errors  # the listener failure is logged on purpose
def test_a_raising_listener_is_logged_and_later_listeners_still_run(
    budget: MemoryBudget, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[str] = []

    def bad(snapshot: BudgetSnapshot) -> None:
        calls.append("bad")
        raise RuntimeError("listener bug")

    def good(snapshot: BudgetSnapshot) -> None:
        calls.append("good")

    budget.add_listener(bad)
    budget.add_listener(good)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        assert budget.try_reserve(READ_SCRATCH, 5 * MiB)
    assert calls == ["bad", "good"]
    assert budget.used(READ_SCRATCH) == 5 * MiB
    records = [r for r in caplog.records if r.name == LOGGER]
    assert [r.levelno for r in records] == [logging.ERROR]
    assert "memory budget listener" in records[0].getMessage()
    assert records[0].exc_info is not None
    assert isinstance(records[0].exc_info[1], RuntimeError)


def test_listeners_run_on_the_mutating_thread_outside_the_lock(budget: MemoryBudget) -> None:
    seen: list[tuple[int | None, bool]] = []

    def listener(snapshot: BudgetSnapshot) -> None:
        probe = threading.Thread(target=budget.used, daemon=True)  # needs the budget lock
        probe.start()
        probe.join(5)
        seen.append((threading.get_ident(), probe.is_alive()))

    budget.add_listener(listener)
    worker = threading.Thread(target=budget.try_reserve, args=(READ_SCRATCH, 5 * MiB))
    worker.start()
    worker.join(30)
    assert seen == [(worker.ident, False)]


def test_notifications_are_throttled_to_one_percent_steps(budget: MemoryBudget) -> None:
    events = Events()
    budget.add_listener(events)
    for _ in range(1000):
        assert budget.try_reserve(READ_SCRATCH, 1000)  # 1,000,000 bytes: still below 1 %
    assert len(events) == 0
    assert budget.try_reserve(READ_SCRATCH, STEP - 1_000_000)  # exactly 1 %
    assert len(events) == 1
    assert events.last.used == STEP
    for _ in range(100):
        assert budget.try_reserve(READ_SCRATCH, 100)  # within the same step
    assert len(events) == 1
    assert budget.try_reserve(READ_SCRATCH, 5 * STEP)  # several steps at once: one notification
    assert len(events) == 2
    budget.release(READ_SCRATCH, budget.used(READ_SCRATCH))
    assert len(events) == 3
    assert events.last.used == 0


def test_over_limit_transitions_notify() -> None:
    budget = MemoryBudget(total=TOTAL, shares={"small": 0.001, "big": 0.999})
    events = Events()
    budget.add_listener(events)
    limit = budget.limit("small")  # 104,857 bytes: far less than one 1 % step
    assert budget.try_reserve("small", limit)
    assert len(events) == 0
    assert budget.try_reserve("small", 1000, force=True)
    assert len(events) == 1
    assert events.last_over_limit() == ("small",)
    assert budget.try_reserve("small", 1000, force=True)  # still over: nothing changed
    assert len(events) == 1
    budget.release("small", 2000)
    assert len(events) == 2
    assert events.last_over_limit() == ()


# ---------------------------------------------------------------------------------- leases


def test_lease_attributes_and_repr(budget: MemoryBudget) -> None:
    lease = budget.reserve(READ_SCRATCH, 1024)
    assert isinstance(lease, BudgetLease)
    assert (lease.account, lease.nbytes, lease.released) == (READ_SCRATCH, 1024, False)
    assert repr(lease) == "BudgetLease('read_scratch', 1024 bytes)"
    lease.release()
    assert (lease.nbytes, lease.released) == (0, True)
    assert repr(lease) == "BudgetLease('read_scratch', released)"


def test_lease_release_is_idempotent(
    budget: MemoryBudget, caplog: pytest.LogCaptureFixture
) -> None:
    assert budget.try_reserve(READ_SCRATCH, 4 * MiB)  # held by someone else
    lease = budget.reserve(READ_SCRATCH, MiB)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        lease.release()
        lease.release()
        lease.release()
    assert budget.used(READ_SCRATCH) == 4 * MiB
    assert not [r for r in caplog.records if r.name == LOGGER]


def test_lease_context_manager(budget: MemoryBudget) -> None:
    with budget.reserve(READ_SCRATCH, 2 * MiB) as lease:
        assert budget.used(READ_SCRATCH) == 2 * MiB
    assert lease.released
    assert budget.used(READ_SCRATCH) == 0

    leases: list[BudgetLease] = []

    def fail_inside() -> None:
        with budget.reserve(PLOT_BUFFERS, MiB) as inner:
            leases.append(inner)
            raise RuntimeError("inside")

    with pytest.raises(RuntimeError, match="inside"):
        fail_inside()
    assert leases[0].released
    assert budget.used(PLOT_BUFFERS) == 0


def test_lease_shrink(budget: MemoryBudget) -> None:
    lease = budget.reserve(READ_SCRATCH, 10 * MiB)
    lease.shrink(4 * MiB)
    assert lease.nbytes == budget.used(READ_SCRATCH) == 4 * MiB
    lease.shrink(4 * MiB)  # no change
    assert budget.used(READ_SCRATCH) == 4 * MiB
    for bad in (-1, 4 * MiB + 1):
        with pytest.raises(ValueError, match="outside"):
            lease.shrink(bad)
    assert lease.nbytes == 4 * MiB
    lease.shrink(0)
    assert (lease.nbytes, lease.released) == (0, False)
    assert budget.used(READ_SCRATCH) == 0
    lease.release()
    assert lease.released
    with pytest.raises(ValueError, match="released"):
        lease.shrink(0)
    assert budget.used() == 0


def test_lease_gc_backstop(budget: MemoryBudget) -> None:
    lease = budget.reserve(READ_SCRATCH, 3 * MiB)
    del lease
    gc.collect()
    assert budget.used(READ_SCRATCH) == 0
    _Cycle(budget.reserve(READ_SCRATCH, 2 * MiB))  # only the cyclic collector can free it
    gc.collect()
    assert budget.used(READ_SCRATCH) == budget.used() == 0
    assert budget.snapshot().used == 0


def test_gc_backstop_returns_bytes_at_the_next_call_without_notifying(
    budget: MemoryBudget,
) -> None:
    events = Events()
    budget.add_listener(events)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        _Cycle(budget.reserve(READ_SCRATCH, 10 * MiB))
        events.clear()
        gc.collect()  # finalizes the lease: no listener may run inside the collector
        assert len(events) == 0
    finally:
        if was_enabled:
            gc.enable()
    assert budget.used(READ_SCRATCH) == 0  # returned at the next budget call
    assert budget.try_reserve(READ_SCRATCH, 1)  # the next change reports the new level
    assert len(events) == 1
    assert events.last.used == 1


def test_gc_finalized_lease_never_runs_listeners_under_the_lock(budget: MemoryBudget) -> None:
    """Regression test. The cyclic collector can finalize a forgotten lease while this thread
    is inside one of the budget's locked sections. The finalizer used to release right there:
    the RLock let it in, so listeners ran with the budget lock held (a deadlock risk with the
    block cache's cache-then-budget lock order) and a counter update could be lost.

    A GC threshold of 1, with the garbage made while collection is disabled, makes the
    collector run at the first allocation inside ``snapshot()``/``try_reserve()``. With the
    old code 20 of 40 listener calls ran under the lock in this scenario."""
    blocked: list[bool] = []

    def listener(snapshot: BudgetSnapshot) -> None:
        probe = threading.Thread(target=budget.used, daemon=True)  # needs the budget lock
        probe.start()
        probe.join(1.0)
        blocked.append(probe.is_alive())

    budget.add_listener(listener)
    thresholds = gc.get_threshold()
    was_enabled = gc.isenabled()
    gc.set_threshold(1)
    try:
        for i in range(10):
            gc.disable()
            _Cycle(budget.reserve(READ_SCRATCH, 10 * MiB + i))
            gc.enable()
            budget.snapshot()
            assert budget.try_reserve(BLOCK_CACHE, 11 * MiB)
            budget.release(BLOCK_CACHE, 11 * MiB)
    finally:
        gc.set_threshold(*thresholds)
        if was_enabled:
            gc.enable()
        else:
            gc.disable()
    gc.collect()
    assert blocked
    assert not any(blocked)
    snapshot = budget.snapshot()
    assert snapshot.used == sum(a.used for a in snapshot.accounts) == 0


# ---------------------------------------------------------------------------------- threads


def test_the_last_notification_shows_the_current_state() -> None:
    """Regression test: each thread delivered the snapshot it took under the lock, after
    releasing it. Thread A reserved (40 MiB used) and was still in its first, slow listener when
    thread B released 30 MiB and delivered first (10 MiB): A's older snapshot then arrived last,
    and the gauge showed 40 MiB until usage next crossed a 1 % step."""
    budget = MemoryBudget(TOTAL)
    assert budget.try_reserve(BLOCK_CACHE, 30 * MiB)
    a_in_listener = threading.Event()
    b_delivered = threading.Event()
    gauge: list[tuple[str, int]] = []

    def slow(snapshot: BudgetSnapshot) -> None:  # a cache trim or a signal emit, say
        if threading.current_thread().name == "A" and not a_in_listener.is_set():
            a_in_listener.set()
            assert b_delivered.wait(10)

    def record(snapshot: BudgetSnapshot) -> None:
        gauge.append((threading.current_thread().name, snapshot.used // MiB))
        if threading.current_thread().name == "B":
            b_delivered.set()

    budget.add_listener(slow)
    budget.add_listener(record)
    a = threading.Thread(target=budget.try_reserve, args=(READ_SCRATCH, 10 * MiB), name="A")
    b = threading.Thread(target=budget.release, args=(BLOCK_CACHE, 30 * MiB), name="B")
    a.start()
    assert a_in_listener.wait(10)
    b.start()
    for thread in (a, b):
        thread.join(30)
    assert not a.is_alive()
    assert not b.is_alive()
    assert budget.used() == 10 * MiB
    assert gauge[-1][1] == 10
    assert ("B", 10) in gauge


def test_concurrent_reserve_release_balances(budget: MemoryBudget) -> None:
    events = Events()
    budget.add_listener(events)  # exercise the notification path as well
    failures: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker(index: int) -> None:
        account = ACCOUNTS[index % len(ACCOUNTS)]
        try:
            barrier.wait()
            for i in range(10_000):
                nbytes = 1 + (i * 7919 + index) % 4096
                if index % 2:
                    lease = budget.reserve(account, nbytes, borrow=True)
                    lease.release()
                else:
                    assert budget.try_reserve(account, nbytes)
                    budget.release(account, nbytes)
        except BaseException as exc:  # report everything, including assertion failures
            failures.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert not any(thread.is_alive() for thread in threads)
    assert failures == []
    assert budget.used() == 0
    assert all(budget.used(a) == 0 for a in ACCOUNTS)
    snapshot = budget.snapshot()
    assert (snapshot.used, snapshot.over_limit) == (0, ())
    assert max(budget.peak(a) for a in ACCOUNTS) <= 2 * 4096  # at most two threads per account


def test_reserve_release_with_a_listener_stays_cheap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The block cache keeps a listener registered, so every reserve/release pays for the
    notification check. Changes within a 1 % step must not build a snapshot or call listeners.
    Measured on an M-series Mac: ~1.6 us per try_reserve+release pair and ~2.6 us per
    reserve+lease.release() pair with one listener; the bound below is about 20x that."""
    budget = MemoryBudget(total=512 * MiB)
    events = Events()
    budget.add_listener(events)
    snapshots = [0]
    build_snapshot = MemoryBudget._snapshot_locked

    def counting_snapshot(self: MemoryBudget) -> BudgetSnapshot:
        snapshots[0] += 1
        return build_snapshot(self)

    monkeypatch.setattr(MemoryBudget, "_snapshot_locked", counting_snapshot)
    pairs = 5_000
    best = math.inf
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(pairs):
            budget.try_reserve(READ_SCRATCH, 4096)
            budget.release(READ_SCRATCH, 4096)
            budget.reserve(PLOT_BUFFERS, 4096).release()
        best = min(best, time.perf_counter() - start)
    assert budget.used() == 0
    assert (snapshots[0], len(events)) == (0, 0)  # 4 KiB never crosses a 1 % step (5.4 MB)
    per_pair = best / (2 * pairs)
    assert per_pair < 50e-6, f"{per_pair * 1e6:.1f} us per reserve+release pair"


# ---------------------------------------------------------------------------------- snapshots


def test_snapshot_and_account_lookup(budget: MemoryBudget) -> None:
    assert budget.try_reserve(READ_SCRATCH, 5 * MiB)
    snapshot = budget.snapshot()
    assert snapshot.account(READ_SCRATCH) == AccountSnapshot(
        READ_SCRATCH, budget.limit(READ_SCRATCH), 5 * MiB, 5 * MiB
    )
    assert tuple(a.name for a in snapshot.accounts) == ACCOUNTS
    assert (snapshot.total, snapshot.used, snapshot.over_limit) == (TOTAL, 5 * MiB, ())
    with pytest.raises(KeyError):
        snapshot.account("nope")
    with pytest.raises(FrozenInstanceError):
        snapshot.used = 0  # type: ignore[misc]
    budget.release(READ_SCRATCH, 5 * MiB)
    assert snapshot.used == 5 * MiB  # a snapshot is a copy


def test_budget_repr(budget: MemoryBudget) -> None:
    assert budget.try_reserve(WORKER, 1234)
    assert repr(budget) == f"MemoryBudget(total={TOTAL}, used=1234)"


# ---------------------------------------------------------------------------- lease growth


def test_lease_grow_within_the_account(budget: MemoryBudget) -> None:
    lease = budget.reserve(READ_SCRATCH, 1 * MiB)
    assert lease.grow(2 * MiB)
    assert lease.nbytes == budget.used(READ_SCRATCH) == budget.used() == 3 * MiB
    assert budget.peak(READ_SCRATCH) == 3 * MiB
    assert lease.grow(0)  # nothing to add always fits
    assert lease.nbytes == 3 * MiB
    lease.release()
    assert budget.used() == 0


def test_lease_grow_over_the_account_changes_nothing(budget: MemoryBudget) -> None:
    limit = budget.limit(DECODED_STRINGS)
    lease = budget.reserve(DECODED_STRINGS, limit - 10)
    assert not lease.grow(11)
    assert lease.nbytes == budget.used(DECODED_STRINGS) == limit - 10
    assert lease.grow(10)  # exactly up to the limit fits
    assert lease.nbytes == limit
    assert budget.snapshot().over_limit == ()


def test_lease_grow_borrow_ignores_the_account_but_not_the_total(budget: MemoryBudget) -> None:
    lease = budget.reserve(DECODED_STRINGS, budget.limit(DECODED_STRINGS))
    assert not lease.grow(1)
    assert lease.grow(1 * MiB, borrow=True)
    assert budget.snapshot().over_limit == (DECODED_STRINGS,)
    free = budget.available()
    assert not lease.grow(free + 1, borrow=True)  # the total still binds
    assert lease.grow(free, borrow=True)
    assert budget.used() == TOTAL
    assert budget.available() == 0


def test_lease_grow_force_ignores_every_limit(budget: MemoryBudget) -> None:
    lease = budget.reserve(WORKER, 0)
    assert lease.grow(2 * TOTAL, force=True)
    assert lease.nbytes == budget.used(WORKER) == 2 * TOTAL
    assert budget.snapshot().over_limit == (WORKER, "total")
    lease.release()
    assert budget.used() == 0
    assert budget.snapshot().over_limit == ()


def test_lease_grow_rejects_a_released_lease_and_negative_amounts(budget: MemoryBudget) -> None:
    lease = budget.reserve(READ_SCRATCH, 10)
    with pytest.raises(ValueError, match="negative"):
        lease.grow(-1)
    assert lease.nbytes == 10
    lease.release()
    with pytest.raises(ValueError, match="released"):
        lease.grow(1)
    with pytest.raises(ValueError, match="released"):
        lease.grow(0)
    assert budget.used() == 0


def test_lease_grow_notifies_listeners(budget: MemoryBudget) -> None:
    events = Events()
    budget.add_listener(events)
    lease = budget.reserve(READ_SCRATCH, 0)
    events.clear()
    assert lease.grow(STEP // 2)
    assert len(events) == 0  # below a 1 % step, as for reservations
    assert lease.grow(STEP)
    assert len(events) == 1
    assert events.last.used == STEP + STEP // 2
    events.clear()
    assert lease.grow(budget.limit(READ_SCRATCH), borrow=True)  # over its limit now
    assert events.last_over_limit() == (READ_SCRATCH,)


def test_lease_grow_is_returned_by_release_and_by_the_gc_backstop(budget: MemoryBudget) -> None:
    lease = budget.reserve(READ_SCRATCH, 1 * MiB)
    assert lease.grow(1 * MiB)
    lease.shrink(512 * 1024)
    assert budget.used(READ_SCRATCH) == 512 * 1024
    assert lease.grow(3 * MiB)
    del lease
    gc.collect()
    assert budget.used(READ_SCRATCH) == budget.used() == 0
    held = budget.reserve(READ_SCRATCH, 1)
    assert held.grow(5 * MiB)
    _Cycle(held)
    del held
    gc.collect()
    assert budget.used() == 0


def test_concurrent_lease_growth_never_exceeds_the_total() -> None:
    budget = MemoryBudget(total=TOTAL)
    events = Events()
    budget.add_listener(events)
    barrier = threading.Barrier(4)
    failures: list[BaseException] = []
    grown = [0] * 4
    leases = [budget.reserve(BLOCK_CACHE if k % 2 else WORKER, 0) for k in range(4)]

    def worker(index: int) -> None:
        lease = leases[index]
        try:
            barrier.wait()
            for _ in range(20_000):
                if lease.grow(4096, borrow=True):
                    grown[index] += 4096
                    assert budget.used() <= TOTAL
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert not any(thread.is_alive() for thread in threads)
    assert failures == []
    # 80,000 tries of 4 KiB (312 MiB) against 100 MiB: the budget filled up exactly.
    assert budget.used() == sum(grown) == sum(lease.nbytes for lease in leases)
    assert TOTAL - 4096 < budget.used() <= TOTAL
    assert "total" not in budget.snapshot().over_limit
    for lease in leases:
        lease.release()
    assert budget.used() == 0


def test_concurrent_grow_and_release_of_one_lease_keep_the_books(budget: MemoryBudget) -> None:
    """A grow racing the lease's release either lands first (and is returned with it) or sees
    the lease released: no byte stays reserved."""

    def grow(target: BudgetLease, barrier: threading.Barrier, outcome: list[object]) -> None:
        barrier.wait()
        try:
            outcome.append(target.grow(64))
        except ValueError as exc:
            outcome.append(exc)

    for _ in range(200):
        lease = budget.reserve(READ_SCRATCH, 64)
        barrier = threading.Barrier(2)
        outcome: list[object] = []
        thread = threading.Thread(target=grow, args=(lease, barrier, outcome))
        thread.start()
        barrier.wait()
        lease.release()
        thread.join(30)
        assert not thread.is_alive()
        assert len(outcome) == 1
        assert budget.used() == 0


def test_lease_resize_shrinks_and_grows(budget: MemoryBudget) -> None:
    lease = budget.reserve(WORKER, 10 * MiB)
    lease.resize(4 * MiB)
    assert lease.nbytes == budget.used(WORKER) == 4 * MiB
    lease.resize(4 * MiB)  # no change
    assert lease.nbytes == 4 * MiB
    lease.resize(2 * TOTAL)  # force by default: the worker's mirror lease shows what it uses
    assert lease.nbytes == budget.used(WORKER) == 2 * TOTAL
    assert budget.snapshot().over_limit == (WORKER, "total")
    lease.resize(0)
    assert (lease.nbytes, lease.released, budget.used()) == (0, False, 0)


def test_lease_resize_without_force_refuses_what_does_not_fit(budget: MemoryBudget) -> None:
    limit = budget.limit(WORKER)
    lease = budget.reserve(WORKER, 1 * MiB)
    with pytest.raises(BudgetExceededError) as info:
        lease.resize(limit + 1, force=False)
    assert info.value.account == WORKER
    assert lease.nbytes == budget.used(WORKER) == 1 * MiB  # unchanged
    lease.resize(limit, force=False)
    assert lease.nbytes == limit
    lease.resize(10, force=False)  # shrinking always works
    assert lease.nbytes == 10


def test_lease_resize_rejects_a_released_lease_and_negative_sizes(budget: MemoryBudget) -> None:
    lease = budget.reserve(WORKER, 10)
    with pytest.raises(ValueError, match="negative"):
        lease.resize(-1)
    lease.release()
    for size in (0, 10, 20):
        with pytest.raises(ValueError, match="released"):
            lease.resize(size)
    assert budget.used() == 0

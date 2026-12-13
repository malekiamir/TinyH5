"""The single global memory budget.

Every byte TinyH5 holds on purpose (decoded blocks, HDF5 chunk and metadata caches, read
buffers, plot buffers, decoded strings, the worker process's share) is reserved here before it
is allocated and released when it is freed. The default total is 25 % of physical RAM clamped
to [256 MB, 2 GB]; the user can change it at runtime.

Listeners are plain callables (no Qt here); the services layer forwards them as signals. They
run outside the budget's lock, on whichever thread changed it, so two threads can notify at
once; every delivery takes a fresh snapshot and the last one each listener receives shows the
current state (see :meth:`MemoryBudget._deliver`).
"""

from __future__ import annotations

import logging
import math
import threading
import weakref
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import Final

from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.sysmem import memory_ceiling_bytes
from tinyh5.core.util import GiB, MiB, clamp

log = logging.getLogger(__name__)

BLOCK_CACHE: Final = "block_cache"
HDF5_CACHES: Final = "hdf5_caches"
READ_SCRATCH: Final = "read_scratch"
PLOT_BUFFERS: Final = "plot_buffers"
DECODED_STRINGS: Final = "decoded_strings"
WORKER: Final = "worker"

ACCOUNTS: Final = (BLOCK_CACHE, HDF5_CACHES, READ_SCRATCH, PLOT_BUFFERS, DECODED_STRINGS, WORKER)

DEFAULT_SHARES: Final[Mapping[str, float]] = MappingProxyType(
    {
        BLOCK_CACHE: 0.40,
        HDF5_CACHES: 0.15,
        READ_SCRATCH: 0.15,
        PLOT_BUFFERS: 0.10,
        DECODED_STRINGS: 0.05,
        WORKER: 0.15,
    }
)

MIN_DEFAULT_TOTAL: Final = 256 * MiB
MAX_DEFAULT_TOTAL: Final = 2 * GiB
#: Smallest total accepted by :class:`MemoryBudget`; user-facing clamps live in the settings UI.
MIN_TOTAL: Final = 1 * MiB


def default_total(ram: int | None = None) -> int:
    """25 % of physical RAM (or of a lower cgroup memory limit) clamped to [256 MB, 2 GB]."""
    physical = memory_ceiling_bytes() if ram is None else ram
    return clamp(physical // 4, MIN_DEFAULT_TOTAL, MAX_DEFAULT_TOTAL)


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    name: str
    limit: int
    used: int
    peak: int


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    total: int
    used: int
    accounts: tuple[AccountSnapshot, ...]
    #: Accounts whose usage exceeds their limit, plus ``"total"`` when the total is exceeded.
    over_limit: tuple[str, ...]

    def account(self, name: str) -> AccountSnapshot:
        for acc in self.accounts:
            if acc.name == name:
                return acc
        raise KeyError(name)


def _finalize_lease(budget: MemoryBudget, account: str, remaining: list[int]) -> None:
    """GC backstop for a lease that was never released.

    The cyclic garbage collector can run this between any two bytecodes on any thread: inside
    one of the budget's own locked sections (the RLock lets the same thread back in, so a direct
    release could lose a counter update or call listeners under the lock) or in the middle of a
    listener's critical section. So it only queues the bytes (``deque.append`` is atomic); the
    budget returns them under its lock at the start of its next call.
    """
    nbytes = remaining[0]
    remaining[0] = 0
    if nbytes:
        budget._orphans.append((account, nbytes))


class BudgetLease:
    """A reservation that is released exactly once: explicitly, by ``with``, or (as a safety
    net) when the lease is garbage-collected."""

    __slots__ = ("__weakref__", "_account", "_budget", "_finalizer", "_remaining")

    def __init__(self, budget: MemoryBudget, account: str, nbytes: int) -> None:
        self._budget = budget
        self._account = account
        self._remaining = [nbytes]
        self._finalizer = weakref.finalize(self, _finalize_lease, budget, account, self._remaining)
        self._finalizer.atexit = False

    @property
    def account(self) -> str:
        return self._account

    @property
    def nbytes(self) -> int:
        return self._remaining[0]

    @property
    def released(self) -> bool:
        return not self._finalizer.alive

    def release(self) -> None:
        """Return the reserved bytes to the budget. Idempotent."""
        # Under the budget's lock, so a concurrent grow() either lands before (and is
        # returned here) or sees the lease released.
        with self._budget._lock:
            if self._finalizer.detach() is None:  # already released
                return
            nbytes = self._remaining[0]
            self._remaining[0] = 0
        if nbytes:
            self._budget.release(self._account, nbytes)

    def shrink(self, new_nbytes: int) -> None:
        """Keep only ``new_nbytes`` reserved and return the rest."""
        with self._budget._lock:
            if self.released:
                raise ValueError("cannot shrink a released lease")
            current = self._remaining[0]
            if new_nbytes < 0 or new_nbytes > current:
                raise ValueError(f"shrink target {new_nbytes} outside [0, {current}]")
            self._remaining[0] = new_nbytes
        if current - new_nbytes:
            self._budget.release(self._account, current - new_nbytes)

    def grow(self, nbytes: int, *, borrow: bool = False, force: bool = False) -> bool:
        """Add ``nbytes`` to this lease if they fit, atomically (under the budget's lock), by
        the rules of :meth:`MemoryBudget.try_reserve`: the account limit unless ``borrow``,
        the total unless ``force``. Returns whether it grew; nothing changes otherwise.
        Listeners are notified as for a reservation. Any thread.

        Releasing and reserving again instead is racy: another thread can take the bytes in
        between. Raises :class:`ValueError` on a released lease or a negative ``nbytes``."""
        if nbytes < 0:
            raise ValueError(f"cannot grow a lease by a negative amount ({nbytes})")
        return self._budget._grow_lease(self, nbytes, borrow=borrow, force=force)

    def resize(self, nbytes: int, *, force: bool = True) -> None:
        """Keep exactly ``nbytes`` reserved: shrink, or grow by the difference (``force``:
        past the account limit and the total, as the worker's mirror lease does). A growth
        that does not fit without ``force`` raises :class:`BudgetExceededError` and leaves the
        lease as it was. Raises :class:`ValueError` on a released lease or a negative
        ``nbytes``. Any thread."""
        if nbytes < 0:
            raise ValueError(f"cannot resize a lease to a negative amount ({nbytes})")
        if self.released:
            raise ValueError("cannot resize a released lease")
        current = self._remaining[0]
        if nbytes < current:
            self.shrink(nbytes)
        elif nbytes > current and not self.grow(nbytes - current, force=force):
            raise BudgetExceededError(
                nbytes - current, self._budget.available(self._account), account=self._account
            )

    def __enter__(self) -> BudgetLease:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def __repr__(self) -> str:
        state = "released" if self.released else f"{self.nbytes} bytes"
        return f"BudgetLease({self._account!r}, {state})"


class _Listener:
    """One registration of a listener and the sequence numbers (see ``MemoryBudget._sequence``)
    of what it was given: ``started`` the newest state a delivery to it began with, ``finished``
    the state of the delivery that returned last."""

    __slots__ = ("active", "callback", "finished", "started")

    def __init__(self, callback: Callable[[BudgetSnapshot], None]) -> None:
        self.callback = callback
        self.active = True
        self.started = 0
        self.finished = 0


class MemoryBudget:
    """Thread-safe accountant with named accounts, each a share of one total.

    A reservation succeeds only if it fits both its account's limit and the total. With
    ``borrow=True`` the account limit is ignored but the total is still enforced (used for
    transient read buffers that may use any free memory). With ``force=True`` nothing is
    enforced and the overage is reported in :attr:`BudgetSnapshot.over_limit`.
    """

    def __init__(self, total: int | None = None, shares: Mapping[str, float] | None = None) -> None:
        self._lock = threading.RLock()
        #: (account, nbytes) of leases the garbage collector finalized; see _finalize_lease.
        self._orphans: deque[tuple[str, int]] = deque()
        self._total = default_total() if total is None else self._validate_total(total)
        self._shares = self._validate_shares(DEFAULT_SHARES if shares is None else shares)
        self._limits: dict[str, int] = {}
        self._used: dict[str, int] = dict.fromkeys(self._shares, 0)
        self._peak: dict[str, int] = dict.fromkeys(self._shares, 0)
        self._used_total = 0
        self._listeners: list[_Listener] = []
        #: Bumped under the lock by every change listeners must hear about.
        self._sequence = 0
        self._last_bucket = 0
        self._last_over: tuple[str, ...] = ()
        self._recompute_limits()

    # ------------------------------------------------------------------ validation helpers
    @staticmethod
    def _validate_total(total: int) -> int:
        if total < MIN_TOTAL:
            raise ValueError(f"memory budget must be at least {MIN_TOTAL} bytes, got {total}")
        return int(total)

    @staticmethod
    def _validate_shares(shares: Mapping[str, float]) -> dict[str, float]:
        if not shares:
            raise ValueError("at least one account is required")
        if any(not (math.isfinite(s) and s >= 0) for s in shares.values()):
            raise ValueError("account shares must be finite and non-negative")
        if sum(shares.values()) > 1.0 + 1e-9:
            raise ValueError(f"account shares sum to {sum(shares.values()):.3f} > 1")
        return dict(shares)

    def _recompute_limits(self) -> None:
        self._limits = {name: int(self._total * share) for name, share in self._shares.items()}

    def _check_account(self, account: str) -> None:
        if account not in self._used:
            raise ValueError(f"unknown budget account {account!r}")

    # ------------------------------------------------------------------ queries
    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    @property
    def accounts(self) -> tuple[str, ...]:
        return tuple(self._shares)

    def share(self, account: str) -> float:
        with self._lock:
            self._check_account(account)
            return self._shares[account]

    def limit(self, account: str) -> int:
        with self._lock:
            self._check_account(account)
            return self._limits[account]

    def used(self, account: str | None = None) -> int:
        with self._lock:
            self._reclaim_locked()
            if account is None:
                return self._used_total
            self._check_account(account)
            return self._used[account]

    def peak(self, account: str) -> int:
        with self._lock:
            self._check_account(account)
            self._reclaim_locked()
            return self._peak[account]

    def available(self, account: str | None = None, *, borrow: bool = False) -> int:
        """Bytes ``account`` could reserve now (``None``: free bytes of the total)."""
        with self._lock:
            self._reclaim_locked()
            free_total = max(0, self._total - self._used_total)
            if account is None or borrow:
                if account is not None:
                    self._check_account(account)
                return free_total
            self._check_account(account)
            return max(0, min(self._limits[account] - self._used[account], free_total))

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            self._reclaim_locked()
            return self._snapshot_locked()

    def _snapshot_locked(self) -> BudgetSnapshot:
        accounts = tuple(
            AccountSnapshot(name, self._limits[name], self._used[name], self._peak[name])
            for name in self._shares
        )
        return BudgetSnapshot(self._total, self._used_total, accounts, self._over_limit_locked())

    # ------------------------------------------------------------------ reservations
    def try_reserve(
        self, account: str, nbytes: int, *, borrow: bool = False, force: bool = False
    ) -> bool:
        """Reserve ``nbytes`` for ``account`` if it fits; return whether it did."""
        if nbytes < 0:
            raise ValueError(f"cannot reserve a negative amount ({nbytes})")
        with self._lock:
            self._check_account(account)
            self._reclaim_locked()
            used = self._used[account]
            if not force and nbytes:  # a zero-byte reservation always fits
                if self._used_total + nbytes > self._total:
                    return False
                if not borrow and used + nbytes > self._limits[account]:
                    return False
            self._used[account] = used + nbytes
            self._used_total += nbytes
            self._peak[account] = max(self._peak[account], self._used[account])
            pending = self._pending_notification_locked(force_notify=False)
        if pending:
            self._notify()
        return True

    def reserve(
        self, account: str, nbytes: int, *, borrow: bool = False, force: bool = False
    ) -> BudgetLease:
        """Reserve or raise :class:`BudgetExceededError`; release through the returned lease."""
        if not self.try_reserve(account, nbytes, borrow=borrow, force=force):
            raise BudgetExceededError(
                nbytes, self.available(account, borrow=borrow), account=account
            )
        return BudgetLease(self, account, nbytes)

    def _grow_lease(self, lease: BudgetLease, nbytes: int, *, borrow: bool, force: bool) -> bool:
        """:meth:`BudgetLease.grow`: the fit check and both counters change under the lock."""
        with self._lock:
            if lease.released:
                raise ValueError("cannot grow a released lease")
            account = lease.account
            self._reclaim_locked()
            used = self._used[account]
            if not force and nbytes:
                if self._used_total + nbytes > self._total:
                    return False
                if not borrow and used + nbytes > self._limits[account]:
                    return False
            self._used[account] = used + nbytes
            self._used_total += nbytes
            self._peak[account] = max(self._peak[account], self._used[account])
            lease._remaining[0] += nbytes
            pending = self._pending_notification_locked(force_notify=False)
        if pending:
            self._notify()
        return True

    def release(self, account: str, nbytes: int) -> None:
        """Return ``nbytes`` to ``account``. Never raises on over-release (it clamps and logs)."""
        if nbytes < 0:
            raise ValueError(f"cannot release a negative amount ({nbytes})")
        with self._lock:
            self._check_account(account)
            self._reclaim_locked()
            self._release_locked(account, nbytes)
            pending = self._pending_notification_locked(force_notify=False)
        if pending:
            self._notify()

    def _release_locked(self, account: str, nbytes: int) -> None:
        used = self._used[account]
        if nbytes > used:
            log.warning(
                "budget account %s released %d bytes but only %d were reserved",
                account,
                nbytes,
                used,
            )
            nbytes = used
        self._used[account] = used - nbytes
        self._used_total -= nbytes

    def _reclaim_locked(self) -> None:
        """Return the bytes of leases the garbage collector finalized (see _finalize_lease)."""
        while self._orphans:
            account, nbytes = self._orphans.popleft()
            self._release_locked(account, nbytes)

    def reset_peaks(self) -> None:
        with self._lock:
            self._reclaim_locked()
            self._peak = dict(self._used)

    # ------------------------------------------------------------------ configuration
    def set_total(self, total: int) -> None:
        """Change the total and re-split account limits; holders trim via listeners."""
        with self._lock:
            self._reclaim_locked()
            self._total = self._validate_total(total)
            self._recompute_limits()
            pending = self._pending_notification_locked(force_notify=True)
        if pending:
            self._notify()

    def set_shares(self, shares: Mapping[str, float]) -> None:
        """Change the account split. The set of accounts must stay the same."""
        validated = self._validate_shares(shares)
        with self._lock:
            if set(validated) != set(self._shares):
                raise ValueError("set_shares cannot add or remove accounts")
            self._reclaim_locked()
            self._shares = {name: validated[name] for name in self._shares}  # keep the order
            self._recompute_limits()
            pending = self._pending_notification_locked(force_notify=True)
        if pending:
            self._notify()

    # ------------------------------------------------------------------ listeners
    def add_listener(self, callback: Callable[[BudgetSnapshot], None]) -> Callable[[], None]:
        """Register ``callback``; returns a function that unregisters it.

        Callbacks run on the thread that changed the budget, outside the budget's lock. They
        fire on every configuration change and whenever total usage crosses a 1 % step of the
        total or the set of over-limit accounts changes, with a snapshot taken just before the
        call; the last one a callback receives shows the current state.
        """
        listener = _Listener(callback)
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            # Removes this registration only: a second call must not remove another
            # registration of the same callable.
            with self._lock:
                if listener.active:
                    listener.active = False
                    self._listeners.remove(listener)

        return unsubscribe

    def _pending_notification_locked(self, *, force_notify: bool) -> bool:
        """Whether listeners must hear about the change just made (if so, it gets the next
        sequence number)."""
        if not self._listeners:
            return False
        step = max(1, self._total // 100)
        bucket = self._used_total // step
        # Cheap checks first: building a full snapshot on every reserve/release made each call
        # about 10x slower whenever a listener (the block cache) was registered.
        over = self._over_limit_locked()
        if force_notify or bucket != self._last_bucket or over != self._last_over:
            self._last_bucket = bucket
            self._last_over = over
            self._sequence += 1
            return True
        return False

    def _over_limit_locked(self) -> tuple[str, ...]:
        over = [name for name in self._shares if self._used[name] > self._limits[name]]
        if self._used_total > self._total:
            over.append("total")
        return tuple(over)

    def _notify(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            self._deliver(listener)

    def _deliver(self, listener: _Listener) -> None:
        """Give ``listener`` the current state, unless a delivery of it (or of a newer one) has
        already begun on another thread.

        Snapshots are taken under the lock and delivered after releasing it, so deliveries from
        two threads can overlap and return in either order: a thread that reserved and was
        still in a slow first listener delivered its older snapshot after another thread that
        had released memory since (measured: the gauge showed 40 MiB used while 10 MiB were,
        until usage next crossed a 1 % step). So a delivery that returns after a newer one to
        the same listener is made again, with the state of that moment.
        """
        again = False
        while True:
            with self._lock:
                sequence = self._sequence
                if not listener.active or (listener.started >= sequence and not again):
                    return
                listener.started = max(listener.started, sequence)
                snapshot = self._snapshot_locked()
            try:
                listener.callback(snapshot)
            except Exception:
                log.exception("memory budget listener %r failed", listener.callback)
            with self._lock:
                if listener.finished <= sequence:
                    listener.finished = sequence
                    return
            again = True  # a newer delivery returned during ours, which arrived after it

    def __repr__(self) -> str:
        return f"MemoryBudget(total={self._total}, used={self._used_total})"

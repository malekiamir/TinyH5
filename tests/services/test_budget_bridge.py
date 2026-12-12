"""BudgetBridge (contract 3.6, 4.21, [Q15]): any-thread budget listener to a throttled
``changed`` on the UI thread that always ends on the newest snapshot."""

from __future__ import annotations

import random
import threading
import time

import pytest
from pytestqt.qtbot import QtBot

from tinyh5.core.budget import ACCOUNTS, BLOCK_CACHE, DECODED_STRINGS, BudgetSnapshot, MemoryBudget
from tinyh5.services.budget_bridge import BudgetBridge

pytestmark = pytest.mark.gui

MiB = 1 << 20


class Recorder:
    def __init__(self) -> None:
        self.snapshots: list[BudgetSnapshot] = []
        self.times: list[float] = []
        self.on_ui_thread = True

    def __call__(self, snap: BudgetSnapshot) -> None:
        self.snapshots.append(snap)
        self.times.append(time.monotonic())
        if threading.current_thread() is not threading.main_thread():
            self.on_ui_thread = False


def _hammer(budget: MemoryBudget, account: str, seed: int, stop_at: float) -> int:
    """Reserve and release 2-6 % of the total (each crosses a 1 % notification step)."""
    rnd = random.Random(seed)
    total = budget.total
    ops = 0
    while time.monotonic() < stop_at:
        nbytes = rnd.randint(total // 50, 3 * total // 50)
        if budget.try_reserve(account, nbytes, force=True):
            budget.release(account, nbytes)
        ops += 2
    return ops


def test_two_threads_hammering_are_throttled_and_end_on_final_state(qtbot: QtBot) -> None:
    budget = MemoryBudget(100 * MiB)
    bridge = BudgetBridge(budget)
    rec = Recorder()
    bridge.changed.connect(rec)
    listener_calls = [0]
    budget.add_listener(lambda _snap: listener_calls.__setitem__(0, listener_calls[0] + 1))

    duration = 1.0
    start = time.monotonic()
    stop_at = start + duration
    ops: list[int] = []
    threads = [
        threading.Thread(
            target=lambda a=account, s=seed: ops.append(_hammer(budget, a, s, stop_at)),
            name=f"hammer-{seed}",
        )
        for seed, account in enumerate((BLOCK_CACHE, DECODED_STRINGS))
    ]
    for t in threads:
        t.start()
    qtbot.waitUntil(lambda: not any(t.is_alive() for t in threads), timeout=30_000)
    final = budget.snapshot()
    assert final.used == 0
    # trailing edge: the last delivery equals the budget's state once the threads stopped
    qtbot.waitUntil(lambda: bool(rec.snapshots) and rec.snapshots[-1] == final, timeout=10_000)
    elapsed = time.monotonic() - start
    assert sum(ops) > 1000, "the threads must actually hammer the budget"
    assert listener_calls[0] > 100
    # at most 15 emissions in any one-second window (100 ms throttle: about 10)
    times = rec.times
    worst = max(sum(1 for u in times if t <= u < t + 1.0) for t in times)
    assert worst <= 15, (worst, len(times), elapsed)
    assert len(times) <= 15 * (elapsed + 1)
    assert rec.on_ui_thread
    assert bridge.latest() == final
    bridge.close()


def test_emits_once_at_construction(qtbot: QtBot) -> None:
    budget = MemoryBudget(64 * MiB)
    lease = budget.reserve(BLOCK_CACHE, 3 * MiB)
    bridge = BudgetBridge(budget)
    assert bridge.latest() == budget.snapshot()
    with qtbot.waitSignal(bridge.changed, timeout=10_000) as blocker:
        pass
    snap = blocker.args[0]
    assert isinstance(snap, BudgetSnapshot)
    assert snap.used == 3 * MiB
    assert {a.name for a in snap.accounts} == set(ACCOUNTS)
    bridge.close()
    lease.release()


def test_change_on_ui_thread_is_delivered(qtbot: QtBot) -> None:
    budget = MemoryBudget(64 * MiB)
    bridge = BudgetBridge(budget, interval_ms=20)
    rec = Recorder()
    bridge.changed.connect(rec)
    qtbot.waitUntil(lambda: len(rec.snapshots) >= 1, timeout=10_000)
    lease = budget.reserve(DECODED_STRINGS, 2 * MiB)
    qtbot.waitUntil(lambda: rec.snapshots[-1].used == 2 * MiB, timeout=10_000)
    lease.release()
    qtbot.waitUntil(lambda: rec.snapshots[-1].used == 0, timeout=10_000)
    bridge.close()


def test_nothing_after_close(qtbot: QtBot) -> None:
    budget = MemoryBudget(64 * MiB)
    bridge = BudgetBridge(budget, interval_ms=10)
    rec = Recorder()
    bridge.changed.connect(rec)
    qtbot.waitUntil(lambda: len(rec.snapshots) >= 1, timeout=10_000)
    bridge.close()
    bridge.close()  # idempotent
    count = len(rec.snapshots)
    lease = budget.reserve(BLOCK_CACHE, 10 * MiB)
    worker = threading.Thread(target=lease.release)
    worker.start()
    worker.join()
    # a timer-driven bridge that still listened would deliver within 10 ms; give it a
    # generous chance through an unrelated wait condition
    marker = MemoryBudget(64 * MiB)
    other = BudgetBridge(marker, interval_ms=10)
    with qtbot.waitSignal(other.changed, timeout=10_000):
        pass
    other.close()
    assert len(rec.snapshots) == count


def test_dropped_bridge_is_harmless(qtbot: QtBot) -> None:
    """A bridge dropped (after close) while another thread changes the budget: no crash, no
    delivery to a dead object."""
    budget = MemoryBudget(64 * MiB)
    for _ in range(20):
        bridge = BudgetBridge(budget, interval_ms=5)
        stop_at = time.monotonic() + 0.02
        t = threading.Thread(target=_hammer, args=(budget, BLOCK_CACHE, 1, stop_at))
        t.start()
        bridge.close()
        del bridge
        t.join()
    probe = BudgetBridge(budget, interval_ms=5)
    with qtbot.waitSignal(probe.changed, timeout=10_000):
        pass
    probe.close()


def test_a_change_inside_one_listener_step_is_shown(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget notifies listeners only on 1 % steps of the total; the bridge's refresh
    re-reads it, so 3 MiB of a 2 GiB budget (0.15 %) reaches ``changed`` (lead fix, wave 3:
    the gauge read "0 B" with 15.8 MB in use)."""
    budget = MemoryBudget(2048 * MiB)
    bridge = BudgetBridge(budget, interval_ms=20, refresh_ms=50)
    rec = Recorder()
    bridge.changed.connect(rec)
    qtbot.waitUntil(lambda: len(rec.snapshots) >= 1, timeout=10_000)
    heard: list[BudgetSnapshot] = []
    budget.add_listener(heard.append)
    lease = budget.reserve(DECODED_STRINGS, 3 * MiB)
    assert heard == [], "below one step the budget itself notifies nobody"
    qtbot.waitUntil(lambda: rec.snapshots[-1].used == 3 * MiB, timeout=10_000)
    assert bridge.latest() == budget.snapshot()
    assert rec.on_ui_thread
    lease.release()
    qtbot.waitUntil(lambda: rec.snapshots[-1].used == 0, timeout=10_000)
    count = len(rec.snapshots)
    reads = [0]
    snapshot = budget.snapshot

    def counted() -> BudgetSnapshot:
        reads[0] += 1
        return snapshot()

    monkeypatch.setattr(budget, "snapshot", counted)
    # four refreshes with nothing changed: nothing is emitted
    qtbot.waitUntil(lambda: reads[0] >= 4, timeout=10_000)
    assert len(rec.snapshots) == count
    bridge.close()
    assert not bridge._refresh.isActive()  # closed: the refresh is stopped too

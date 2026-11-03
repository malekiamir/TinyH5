"""``WorkerClient`` with a real spawned worker process (contract 3.5, 8.1).

A frozen child (``SIGSTOP``) stands for a job stuck in one long HDF5 call: it reads nothing
and answers nothing until it is killed. To freeze it in the middle of a job, the test waits
until the child's running slot names a long job (reading a 400,000-string attribute, about
250 ms) and stops it then. Those tests need ``SIGSTOP`` and are skipped on Windows; the others
run everywhere.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import psutil
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tests.timing import ui_limit
from tinyh5.core.budget import WORKER, MemoryBudget
from tinyh5.core.filehandle import FileKey
from tinyh5.core.util import MiB
from tinyh5.services import worker_client as wc
from tinyh5.services.ports import WorkerPort
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp, WReply

pytestmark = pytest.mark.gui

#: Spawning imports numpy, h5py and tinyh5.core in a fresh interpreter (124-191 ms measured
#: [G14]); several test suites run at once on this machine, so waits are generous.
SPAWN_MS = 30_000
REPLY_MS = 30_000
WIDE_LINKS = 20_004
#: Strings of the long job's attribute: reading and formatting it took 251 ms in the worker.
LONG_STRINGS = 400_000
#: Budget of the tests that run the long job: its read needs more than the worker share of
#: 256 MiB leaves once the wide group's file is open too.
LONG_BUDGET = 1024 * MiB
FREEZE = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP (POSIX)")


class Replies:
    def __init__(self) -> None:
        self.items: list[WReply] = []

    def __call__(self, reply: WReply) -> None:
        assert threading.current_thread() is threading.main_thread()
        self.items.append(reply)

    @property
    def last(self) -> WReply:
        return self.items[-1]


def _v(reply: WReply) -> Any:
    """A reply's value, typed loosely for indexing and unpacking."""
    return reply.value


def _key(path: Path) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


def _state(client: WorkerClient) -> str:
    return client.state  # a call, so the type checker does not narrow the property


def _hard_kill(pid: int) -> None:
    os.kill(pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.fixture
def wide(fixtures: FixtureStore) -> Path:
    return fixtures.path("wide_group", "wide_group.h5")


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture(scope="module")
def long_attr(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A file whose ``/g`` attribute ``vlen`` takes the worker about 250 ms to read."""
    path = tmp_path_factory.mktemp("long") / "long_vlen.h5"
    with h5py.File(path, "w", libver="latest") as f:
        values = np.array([f"s{i}" for i in range(LONG_STRINGS)], dtype=object)
        f.create_group("g").attrs.create("vlen", values, dtype=h5py.string_dtype())
    return path


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture
def make_client(qtbot: QtBot, budget: MemoryBudget) -> Iterator[Callable[..., WorkerClient]]:
    clients: list[WorkerClient] = []

    def make(**kwargs: Any) -> WorkerClient:
        client = WorkerClient(kwargs.pop("budget", budget), **kwargs)
        clients.append(client)
        return client

    yield make
    for client in clients:
        pid = client.pid
        if pid is not None and hasattr(signal, "SIGCONT"):
            with contextlib.suppress(OSError):  # a frozen child must be able to exit
                os.kill(pid, signal.SIGCONT)
        client.close()


def _ready(qtbot: QtBot, client: WorkerClient) -> int:
    qtbot.waitUntil(lambda: _state(client) == "ready", timeout=SPAWN_MS)
    pid = client.pid
    assert pid is not None
    return pid


def _respawned(qtbot: QtBot, client: WorkerClient, old_pid: int) -> int:
    qtbot.waitUntil(
        lambda: _state(client) == "ready" and client.pid not in (None, old_pid),
        timeout=SPAWN_MS,
    )
    pid = client.pid
    assert pid is not None
    return pid


def _sent(client: WorkerClient, rid: int) -> bool:
    with client._shared.lock:
        return rid in client._shared.sent


def _count(client: WorkerClient, wide: Path, got: Replies, **kw: Any) -> int:
    return client.submit(
        WOp.COUNT, file_path=str(wide), file_key=_key(wide), group="/wide", on_reply=got, **kw
    )


def _long_job(client: WorkerClient, long_attr: Path, got: Replies) -> int:
    return client.submit(
        WOp.READ_ATTR,
        file_path=str(long_attr),
        file_key=_key(long_attr),
        group="/g",
        name="vlen",
        on_reply=got,
    )


def _running(client: WorkerClient) -> int:
    """The rid the child says it runs (0 while idle)."""
    with client._shared.lock:
        slot = client._shared.running_slot
    return int(slot.value) if slot is not None else 0


def _freeze_while_running(qtbot: QtBot, client: WorkerClient, rid: int, pid: int) -> None:
    """Stop the child in the middle of job ``rid`` ("one long HDF5 call")."""
    qtbot.waitUntil(lambda: _running(client) == rid, timeout=REPLY_MS)
    os.kill(pid, signal.SIGSTOP)


# ---------------------------------------------------------------------------------- spawn
def test_spawn_ready_without_qt_in_the_child(
    qtbot: QtBot, make_client: Callable[..., WorkerClient]
) -> None:
    client = make_client()
    port: WorkerPort = client  # the type checker verifies the protocol
    assert port.state == "starting"
    states: list[object] = []
    client.stateChanged.connect(states.append)
    assert client.available  # requests queue until the process runs
    t0 = time.perf_counter()
    client.start()
    # the spawn happens on the writer thread: start() only starts that thread (0.07 ms)
    assert (time.perf_counter() - t0) * 1e3 <= ui_limit(20)
    pid = _ready(qtbot, client)
    assert states == ["ready"]
    assert pid != os.getpid()
    info = client.worker_info
    assert info is not None
    assert info["pid"] == pid
    assert info["pyside6"] is False  # the child never imports Qt (rule R6)
    assert info["qt_modules"] == []
    assert "PySide6" in sys.modules  # while this process has it
    got = Replies()
    client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.ok
    assert _v(got.last)["pyside6"] is False
    names = {t.name for t in threading.enumerate()}
    assert {"tinyh5-worker-writer", "tinyh5-worker-reader"} <= names


def test_jobs_and_the_mirrored_budget(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    budget: MemoryBudget,
    wide: Path,
    zoo: Path,
) -> None:
    client = make_client()
    got = Replies()
    key = _key(wide)
    # submitted before start(): queued and sent once the process runs
    _count(client, wide, got, priority=Priority.METADATA)
    client.start()
    client.submit(
        WOp.PAGE,
        file_path=str(wide),
        file_key=key,
        group="/wide",
        start=15_000,
        count=10_000,
        on_reply=got,
    )
    client.submit(
        WOp.LOCATE,
        file_path=str(wide),
        file_key=key,
        group="/wide",
        name="c0012345",
        on_reply=got,
    )
    client.submit(
        WOp.BADGES,
        file_path=str(zoo),
        file_key=_key(zoo),
        group="/links",
        rows=((0, "soft_broken", int(Kind.SOFT)), (1, "external", int(Kind.EXTERNAL))),
        on_reply=got,
    )
    client.submit(
        WOp.STORAGE_SIZE,
        file_path=str(zoo),
        file_key=_key(zoo),
        group="/layouts/chunked_all_builtin",
        on_reply=got,
    )
    client.submit(
        WOp.READ_ATTR,
        file_path=str(zoo),
        file_key=_key(zoo),
        group="/attrs/on_group",
        name="enum",
        on_reply=got,
    )
    qtbot.waitUntil(lambda: len(got.items) == 6, timeout=REPLY_MS)
    assert all(r.ok for r in got.items), [r.error for r in got.items]
    by_rid = sorted(got.items, key=lambda r: r.rid)
    count, page, locate, badges, size, attr = by_rid
    assert count.value == WIDE_LINKS
    names, kinds, addrs, index_type, exhausted, nbytes = _v(page)
    assert len(names) == WIDE_LINKS - 15_000
    assert names[0] == "c0015000"
    assert exhausted
    assert index_type == "name"
    assert len(kinds) == len(addrs) == len(names)
    assert nbytes > 0
    assert locate.value == 12_345
    assert _v(badges)[3][0] == Kind.BROKEN
    assert _v(badges)[3][1] == Kind.EXTERNAL
    assert _v(size) > 0
    assert attr.value == ("BLUE", False)
    for reply in got.items:
        assert_plain(reply)
    # the parent's worker account mirrors the child's usage (two open files)
    last = got.items[-1]
    assert last.worker_used > 0
    assert budget.used(WORKER) == last.worker_used


def test_large_vlen_attribute_is_read_in_the_worker(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], tmp_path: Path
) -> None:
    path = tmp_path / "données é 数据.h5"  # a Unicode path crosses the pipe too
    with h5py.File(path, "w", libver="latest") as f:
        values = np.array([f"s{i}" for i in range(200_000)], dtype=object)
        f.create_group("g").attrs.create("vlen", values, dtype=h5py.string_dtype())
    client = make_client()
    client.start()
    got = Replies()
    client.submit(
        WOp.READ_ATTR,
        file_path=str(path),
        file_key=_key(path),
        group="/g",
        name="vlen",
        on_reply=got,
    )
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    text, clipped = _v(got.last)
    assert clipped
    assert len(text) == 1_000_001
    assert text.startswith('["s0", "s1", "s2"')


def test_set_budget_follows_the_worker_limit(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], budget: MemoryBudget
) -> None:
    client = make_client()
    client.start()
    _ready(qtbot, client)
    info = client.worker_info
    assert info is not None
    assert info["budget_total"] == budget.limit(WORKER)
    budget.set_total(512 * MiB)
    got = Replies()

    def ping() -> None:
        client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)

    ping()
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert _v(got.last)["budget_total"] == budget.limit(WORKER)  # SET_BUDGET came first


def test_close_file_returns_the_memory(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], budget: MemoryBudget, wide: Path
) -> None:
    client = make_client()
    client.start()
    got = Replies()
    _count(client, wide, got)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert budget.used(WORKER) > 0
    client.close_file(str(wide))
    qtbot.waitUntil(lambda: budget.used(WORKER) == 0, timeout=REPLY_MS)  # usage update
    client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)
    qtbot.waitUntil(lambda: len(got.items) == 2, timeout=REPLY_MS)
    assert _v(got.last)["files"] == 0


# ---------------------------------------------------------------------------------- cancel
def test_cancel_drops_the_callback_at_once(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    client.start()
    _ready(qtbot, client)
    cancelled = Replies()
    rids = [_count(client, wide, cancelled) for _ in range(5)]
    for rid in rids:
        client.cancel(rid)
    after = Replies()
    _count(client, wide, after)
    qtbot.waitUntil(lambda: bool(after.items), timeout=REPLY_MS)
    assert after.last.value == WIDE_LINKS
    assert cancelled.items == []
    assert client._deadlines == {}  # every cancelled job answered (a "Cancelled" reply)


@FREEZE
def test_stuck_cancelled_job_is_killed_without_counting_as_a_crash(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path, long_attr: Path
) -> None:
    """Four cancel-kills within 60 s leave the worker ready; an uncancelled request that was
    waiting in the killed process is sent to the new one and answered."""
    client = make_client(kill_after_s=0.3, budget=MemoryBudget(LONG_BUDGET))
    states: list[object] = []
    client.stateChanged.connect(states.append)
    client.start()
    pid = _ready(qtbot, client)
    for _ in range(4):
        stuck = Replies()
        bystander = Replies()
        rid = _long_job(client, long_attr, stuck)
        _count(client, wide, bystander)
        _freeze_while_running(qtbot, client, rid, pid)  # stuck in "one long HDF5 call"
        client.cancel(rid)
        new_pid = _respawned(qtbot, client, pid)
        qtbot.waitUntil(lambda b=bystander: bool(b.items), timeout=REPLY_MS)  # type: ignore[misc]
        assert bystander.last.value == WIDE_LINKS
        assert stuck.items == []
        assert _gone(pid)
        pid = new_pid
    assert client.state == "ready"
    assert "unavailable" not in states
    assert states.count("restarting") == 4


@FREEZE
def test_cancelling_a_queued_request_never_kills_the_running_job(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path, long_attr: Path
) -> None:
    """A request cancelled while it waits behind a long job nobody cancelled is answered when
    that job ends; the process is not killed (which would start the long job over)."""
    client = make_client(kill_after_s=0.3, budget=MemoryBudget(LONG_BUDGET))
    states: list[object] = []
    client.stateChanged.connect(states.append)
    client.start()
    pid = _ready(qtbot, client)
    long_job = Replies()
    rid = _long_job(client, long_attr, long_job)
    _freeze_while_running(qtbot, client, rid, pid)  # the long job outlasts kill_after_s
    queued = Replies()
    other = _count(client, wide, queued)
    qtbot.waitUntil(lambda: _sent(client, other), timeout=REPLY_MS)
    client.cancel(other)
    qtbot.wait(1_000)  # more than three kill deadlines
    assert client.pid == pid
    assert "restarting" not in states
    os.kill(pid, signal.SIGCONT)
    qtbot.waitUntil(lambda: bool(long_job.items), timeout=REPLY_MS)
    text, clipped = _v(long_job.last)
    assert text.startswith('["s0", "s1"')
    assert clipped
    qtbot.waitUntil(lambda: client._deadlines == {}, timeout=REPLY_MS)  # "Cancelled" came
    assert queued.items == []
    assert client.pid == pid
    assert states == ["ready"]


def test_a_reply_received_before_restart_is_delivered(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    wide: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reader took the reply (and its request out of the ones to re-send) but the UI
    thread had not dispatched it yet when the process was ended: it is still delivered."""
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    got = Replies()
    arrived = threading.Event()
    real_emit = wc._emit
    wanted: list[int] = []

    def spy(shared: Any, bridge_ref: Any, item: object) -> None:
        real_emit(shared, bridge_ref, item)
        if isinstance(item, wc._Reply) and item.reply.rid in wanted:
            arrived.set()

    monkeypatch.setattr(wc, "_emit", spy)
    rid = _count(client, wide, got)
    wanted.append(rid)
    assert arrived.wait(REPLY_MS / 1000)  # the UI thread dispatches nothing meanwhile
    with client._shared.lock:
        assert rid not in client._shared.sent
        assert rid not in client._shared.backlog
    assert got.items == []
    client.restart()
    _respawned(qtbot, client, pid)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert [r.value for r in got.items] == [WIDE_LINKS]
    assert rid not in client._callbacks
    with client._shared.lock:
        assert rid not in client._shared.live


def test_worker_log_records_reach_the_parent_log(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], caplog: pytest.LogCaptureFixture
) -> None:
    """The child's warnings are logged in this process under ``tinyh5.worker`` (so they reach
    ``tinyh5.log``), not left on the child's stderr."""
    client = make_client()
    client.start()
    _ready(qtbot, client)
    got = Replies()
    with caplog.at_level(logging.INFO, logger="tinyh5.worker"):
        client._shared.queue.put(("control", "not a request"))  # the child warns and goes on
        client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)
        qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.ok
    records = [r for r in caplog.records if r.name == "tinyh5.worker"]
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (
            logging.WARNING,
            "tinyh5.services.worker_main: ignored a message that is not a WRequest: str",
        )
    ]


# ---------------------------------------------------------------------------------- crashes
@FREEZE
def test_crash_fails_outstanding_requests_and_respawns(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], budget: MemoryBudget, wide: Path
) -> None:
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    warm = Replies()
    _count(client, wide, warm)
    qtbot.waitUntil(lambda: bool(warm.items), timeout=REPLY_MS)
    assert budget.used(WORKER) > 0
    os.kill(pid, signal.SIGSTOP)
    got = Replies()
    rids = [_count(client, wide, got) for _ in range(3)]
    qtbot.waitUntil(lambda: _sent(client, rids[0]), timeout=REPLY_MS)
    os.kill(pid, signal.SIGKILL)
    qtbot.waitUntil(lambda: len(got.items) == 3, timeout=REPLY_MS)
    assert sorted(r.rid for r in got.items) == rids
    for reply in got.items:
        assert not reply.ok
        assert reply.error is not None
        assert reply.error.kind == "WorkerCrashed"
        assert reply.error.hint == "TinyH5 restarted it. Try again."
    assert budget.used(WORKER) == 0  # the dead process's memory is gone
    again = Replies()
    _count(client, wide, again)  # submitted while restarting: waits for the new process
    _respawned(qtbot, client, pid)
    qtbot.waitUntil(lambda: bool(again.items), timeout=REPLY_MS)
    assert again.last.value == WIDE_LINKS


def test_fourth_crash_makes_the_worker_unavailable_until_restart(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    states: list[object] = []
    client.stateChanged.connect(states.append)
    client.start()
    pid = _ready(qtbot, client)
    for _ in range(3):
        _hard_kill(pid)
        pid = _respawned(qtbot, client, pid)
    assert states == ["ready", "restarting", "ready"] * 1 + ["restarting", "ready"] * 2
    _hard_kill(pid)
    qtbot.waitUntil(lambda: _state(client) == "unavailable", timeout=SPAWN_MS)
    assert not client.available
    qtbot.waitUntil(lambda: client.pid is None, timeout=SPAWN_MS)  # retired, not respawned
    got = Replies()
    _count(client, wide, got)
    assert got.items == []  # fails on the next event-loop pass, not inside submit()
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.error is not None
    assert got.last.error.kind == "WorkerUnavailable"
    assert got.last.error.user_message.startswith("Background work stopped")
    client.restart()
    assert _state(client) == "restarting"
    _ready(qtbot, client)
    assert bool(client.available)  # a call: not narrowed by the earlier assertion
    _count(client, wide, got)
    qtbot.waitUntil(lambda: len(got.items) == 2, timeout=REPLY_MS)
    assert got.last.value == WIDE_LINKS


def test_restart_of_a_healthy_worker_resends_its_requests(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    got = Replies()
    for _ in range(3):
        _count(client, wide, got)
    client.restart()
    _respawned(qtbot, client, pid)
    qtbot.waitUntil(lambda: len(got.items) == 3, timeout=REPLY_MS)
    assert [r.value for r in got.items] == [WIDE_LINKS] * 3  # none failed: not a crash


# ---------------------------------------------------------------------------------- close
def test_close_ends_the_process_within_2_s(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    got = Replies()
    _count(client, wide, got)
    t0 = time.perf_counter()
    client.close()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert _gone(pid)
    assert client.state == "stopped"
    assert not client.available
    assert client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got) > 0
    client.restart()  # no effect once closed
    assert _state(client) == "stopped"
    assert got.items == []  # nothing is delivered after close


@FREEZE
def test_close_with_a_frozen_child_within_2_s(
    qtbot: QtBot, make_client: Callable[..., WorkerClient]
) -> None:
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    os.kill(pid, signal.SIGSTOP)
    t0 = time.perf_counter()
    client.close()
    assert time.perf_counter() - t0 < 2.0
    qtbot.waitUntil(lambda: _gone(pid), timeout=REPLY_MS)


def test_dropped_client_kills_its_process(qtbot: QtBot, budget: MemoryBudget) -> None:
    client = WorkerClient(budget)
    client.start()
    pid = _ready(qtbot, client)
    del client
    gc.collect()
    qtbot.waitUntil(lambda: _gone(pid), timeout=REPLY_MS)
    assert budget.used(WORKER) == 0  # the lease went with the client


def test_orphaned_bridge_20_times(
    qtbot: QtBot, budget: MemoryBudget, wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[C3] A helper thread that outlives close() never emits afterwards and never frees
    the bridge. The reader's first emit after close (its EOF, or a late reply) is held until
    the client is dropped, so the reader outlives close(0) every time; without the gate that
    was a race the reader sometimes lost on a fast, idle machine (wave-2 integration)."""
    real_emit = wc._emit
    late: list[object] = []
    gate = threading.Event()

    def spy(shared: Any, bridge_ref: Any, item: object) -> None:
        if shared.closed:
            late.append(item)  # an emit attempted after close: must deliver nothing
            gate.wait(REPLY_MS / 1000)
        real_emit(shared, bridge_ref, item)

    monkeypatch.setattr(wc, "_emit", spy)
    parked_before = len(wc._ORPHANED_BRIDGES)
    parked = 0
    for _ in range(20):
        gate.clear()
        client = WorkerClient(budget)
        client.start()
        _ready(qtbot, client)
        got = Replies()
        _count(client, wide, got)
        threads = [client._writer, *client._shared.readers]
        bridge = client._bridge
        client.close(0.0)
        alive = any(t is not None and t.is_alive() for t in threads)
        if alive:
            parked += 1
            assert any(b is bridge for b in wc._ORPHANED_BRIDGES)
        del client, bridge
        gc.collect()
        gate.set()  # the held reader goes on: its emit must deliver nothing
        qtbot.waitUntil(
            lambda ts=threads: not any(t is not None and t.is_alive() for t in ts),  # type: ignore[misc]
            timeout=REPLY_MS,
        )
        assert got.items == []
    assert parked == 20
    assert len(wc._ORPHANED_BRIDGES) == parked_before + parked
    assert any(isinstance(item, wc._Eof) for item in late)  # readers ended after close

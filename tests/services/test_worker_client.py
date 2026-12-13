"""``WorkerClient`` with a real spawned worker process (contract 3.5, 8.1); the M3 request
fields and the allocator policy around each spawn (M3 contract 3.7, 4.2.11), which the child
reports in its PING (``env_malloc``), its start hook, and the grid's jobs in a real child.

A frozen child (``SIGSTOP``) stands for a job stuck in one long HDF5 call: it reads nothing
and answers nothing until it is killed. To freeze it in the middle of a job, the test waits
until the child's running slot names a long job (reading a 400,000-string attribute, about
250 ms) and stops it then. Those tests need ``SIGSTOP`` and are skipped on Windows; the others
run everywhere.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import gc
import logging
import multiprocessing
import multiprocessing.context
import os
import pickle
import queue
import signal
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import psutil
import pytest
from pytestqt.qtbot import QtBot

from tests import guard
from tests.conftest import FixtureStore
from tests.fakes import worker as fake_worker
from tests.services.plain import assert_plain
from tests.timing import limit, ui_limit
from tinyh5.core.budget import WORKER, MemoryBudget
from tinyh5.core.filehandle import FileKey, LocalH5File
from tinyh5.core.nodeinfo import child_entries
from tinyh5.core.util import MiB
from tinyh5.services import worker_client as wc
from tinyh5.services.plot_types import ColumnRef, ScanPartial, ScanResult, ScanSpec
from tinyh5.services.ports import WorkerPort
from tinyh5.services.requests import Priority
from tinyh5.services.runtime import MALLOC_LARGE_CACHE_ENV, malloc_env
from tinyh5.services.types import Kind
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_main import CANCELLED, CHILD_HOOK_ENV
from tinyh5.services.worker_protocol import WOp, WProgress, WReply, WRequest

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


def _pid(port: WorkerPort) -> int | None:
    return port.pid  # a call, so the type checker does not narrow the property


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


def test_the_reader_ends_when_its_process_dies_with_the_pipe_still_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows a spawned child takes its end of the pipe over from a copy the parent made
    when it pickled the arguments: a child killed before it unpickled them leaves that copy
    open in the parent, and the pipe never reports EOF (CI: a worker killed while starting
    stayed "starting" and no crash was seen). Here the parent keeps the child's end open
    itself, on every OS: the reader still ends, with an EOF, once the process is gone."""
    items: list[object] = []
    monkeypatch.setattr(wc, "_emit", lambda _shared, _bridge, item: items.append(item))
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)  # child_conn stays open: the leaked copy
    process = ctx.Process(target=time.sleep, args=(60,), daemon=True)
    process.start()
    bridge_ref: Any = lambda: None  # noqa: E731 (never dereferenced: _emit is replaced)
    reader = threading.Thread(
        target=wc._reader_loop,
        args=(parent_conn, process.sentinel, bridge_ref, wc._Shared(MemoryBudget(64 * MiB)), 7),
        daemon=True,
    )
    try:
        reader.start()
        process.kill()
        reader.join(10.0)
        assert not reader.is_alive(), "the reader still waits on a pipe no process will write"
        assert items == [wc._Eof(7)]
    finally:
        process.join(10.0)
        child_conn.close()
        parent_conn.close()


# ------------------------------------------------------------------ M3 request fields (4.2.11)
def test_submit_passes_the_m3_fields_through_as_plain_values(
    make_client: Callable[..., WorkerClient],
) -> None:
    """The five M3 keywords become the WRequest fields of the same names; NumPy integers and
    strings arrive as Python ``int`` and ``str`` (rule 0.12, the payload rule)."""
    client = make_client()  # not started: the requests wait in the writer's queue
    got = Replies()
    key = (1, 2, 3, 4)
    client.submit(
        WOp.CONVENTIONS,
        file_path="/data/données.h5",
        file_key=key,
        paths=("/netcdf/time", "/"),
        names=(np.str_("units"), "calendar"),
        on_reply=got,
    )
    client.submit(
        WOp.LOCATE_ADDRS,
        file_path="/data/données.h5",
        file_key=key,
        addrs=(np.uint64(2**64 - 1), 800, np.int64(2**40)),  # type: ignore[arg-type]
        priority=Priority.PREFETCH,
        on_reply=got,
    )
    client.submit(
        WOp.READ_CELL,
        file_path="/data/données.h5",
        file_key=key,
        group="/grid_1e10x1e6",
        index=(np.int64(9_999_999_999), np.intp(999_999)),  # type: ignore[arg-type]
        fields=(np.str_("note"),),
        name="note",
        value=np.int64(3 * 2**30),  # type: ignore[arg-type]
        on_reply=got,
    )
    sent = []
    while True:
        try:
            item = client._shared.queue.get_nowait()
        except queue.Empty:
            break
        assert item[0] == "send"
        sent.append(item[1])
    conventions, locate, cell = sent
    assert (conventions.op, conventions.paths, conventions.names) == (
        WOp.CONVENTIONS, ("/netcdf/time", "/"), ("units", "calendar"),
    )  # fmt: skip
    assert locate.addrs == (2**64 - 1, 800, 2**40)
    assert locate.priority == int(Priority.PREFETCH)
    assert (cell.group, cell.index, cell.fields, cell.name, cell.value) == (
        "/grid_1e10x1e6", (9_999_999_999, 999_999), ("note",), "note", 3 * 2**30,
    )  # fmt: skip
    for request in sent:
        assert all(type(v) is int for v in (*request.addrs, *request.index, request.value))
        assert all(type(v) is str for v in (*request.paths, *request.names, *request.fields))
        assert_plain(request)
    assert got.items == []


# ------------------------------------------------------------------ step jobs (M4 4.2.6)
@dataclasses.dataclass(frozen=True, slots=True)
class _Spec:
    """Stands for a ``plot_types.ScanSpec`` (a frozen, plain record)."""

    path: str
    n: int
    key: dict[str, object]


def _drain(client: WorkerClient) -> list[WRequest]:
    """The requests waiting in the writer's queue of a client that was not started."""
    sent: list[WRequest] = []
    while True:
        try:
            item = client._shared.queue.get_nowait()
        except queue.Empty:
            return sent
        if item[0] == "send":
            sent.append(item[1])


def test_submit_passes_the_spec_through_and_keeps_on_progress(
    make_client: Callable[..., WorkerClient],
) -> None:
    """``spec`` becomes ``WRequest.spec`` as given (the same object, never converted);
    ``on_progress`` is kept beside ``on_reply`` and dropped by ``cancel`` (M4 4.2.6)."""
    client = make_client()  # not started: the requests wait in the writer's queue
    got = Replies()
    progress: list[WProgress] = []
    spec = _Spec("/series_1e9", 10**9, {"size": np.int64(2**40)})
    scan = client.submit(
        WOp.SCAN,
        file_path="/data/données.h5",
        file_key=(1, 2, 3, 4),
        group="/series_1e9",
        spec=spec,
        priority=Priority.METADATA,
        on_reply=got,
        on_progress=progress.append,
    )
    view = client.submit(
        WOp.M4_RANGE,
        file_path="/data/données.h5",
        file_key=(1, 2, 3, 4),
        spec=spec,
        on_reply=got,
    )
    count = client.submit(WOp.COUNT, file_path="/x.h5", file_key=(1, 2, 3, 4), on_reply=got)
    first, second, third = _drain(client)
    assert (first.rid, first.op, first.priority) == (scan, WOp.SCAN, int(Priority.METADATA))
    assert first.spec is spec
    assert (second.rid, second.op, second.spec) == (view, WOp.M4_RANGE, spec)
    assert (third.rid, third.spec) == (count, None)
    assert client._progress == {scan: progress.append}  # only the request that gave one
    assert set(client._callbacks) == {scan, view, count}
    client.cancel(scan)
    assert scan not in client._progress
    assert scan not in client._callbacks
    client.close()
    assert client._progress == {}
    assert got.items == []
    assert progress == []


def test_on_progress_is_dropped_with_the_reply(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    client.start()
    _ready(qtbot, client)
    got = Replies()
    progress: list[WProgress] = []
    rid = _count(client, wide, got, on_progress=progress.append)
    assert rid in client._progress
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.value == WIDE_LINKS
    assert client._progress == {}
    assert progress == []


def test_on_progress_is_dropped_when_the_worker_is_unavailable(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    client._set_state("unavailable")  # as after a fourth crash (degraded mode)
    got = Replies()
    progress: list[WProgress] = []
    _count(client, wide, got, on_progress=progress.append)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.error is not None
    assert got.last.error.kind == "WorkerUnavailable"
    assert client._progress == {}
    assert progress == []


@FREEZE
def test_on_progress_is_dropped_on_a_crash(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    os.kill(pid, signal.SIGSTOP)  # nothing is answered before the crash
    got = Replies()
    progress: list[WProgress] = []
    rids = [_count(client, wide, got, on_progress=progress.append) for _ in range(2)]
    assert set(client._progress) == set(rids)
    qtbot.waitUntil(lambda: _sent(client, rids[0]), timeout=REPLY_MS)
    os.kill(pid, signal.SIGKILL)
    qtbot.waitUntil(lambda: len(got.items) == 2, timeout=REPLY_MS)
    assert {r.error.kind for r in got.items if r.error is not None} == {"WorkerCrashed"}
    assert client._progress == {}
    assert progress == []
    _respawned(qtbot, client, pid)


def test_worker_restarted_error() -> None:
    """The reply of a step job whose process the client ended (M4 3.7, 4.2.6)."""
    error = wc.WORKER_RESTARTED
    assert "WORKER_RESTARTED" in wc.__all__
    assert error.kind == "WorkerRestarted"
    assert error.user_message == "The background worker was restarted before this work finished."
    assert error.hint == "TinyH5 restarted it. Try again."
    assert error.kind not in {wc.WORKER_CRASHED.kind, wc.WORKER_UNAVAILABLE.kind}
    assert error == fake_worker.WORKER_RESTARTED  # the fake answers its step jobs alike
    assert_plain(error)
    assert pickle.loads(pickle.dumps(error)) == error  # noqa: S301


def test_pid_names_the_current_process(
    qtbot: QtBot, make_client: Callable[..., WorkerClient]
) -> None:
    client = make_client()
    port: WorkerPort = client
    assert _pid(port) is None  # nothing runs before start()
    client.start()
    pid = _ready(qtbot, client)
    assert _pid(port) == pid
    info = client.worker_info
    assert info is not None
    assert info["pid"] == pid
    client.restart()
    new_pid = _respawned(qtbot, client, pid)
    assert _pid(port) == new_pid != pid
    client.close()
    assert _pid(port) is None  # the process ended with the client


# ------------------------------------------------------------------ allocator policy (M3 3.7)
#: The variables a spawned worker must start with on this platform.
POLICY = malloc_env()


class StartSpy:
    """Records the policy variables of ``os.environ`` at each spawned ``Process.start()``."""

    def __init__(self, fail: bool = False) -> None:
        self.seen: list[dict[str, str | None]] = []
        self.fail = fail

    def __call__(self, process: BaseProcess) -> None:
        self.seen.append({name: os.environ.get(name) for name in POLICY})
        if self.fail:
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
        BaseProcess.start(process)


def _spy_on_spawn(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> StartSpy:
    spy = StartSpy(fail)

    def start(process: BaseProcess) -> None:  # a function, so it binds like the real method
        spy(process)

    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", start)
    return spy


def _without_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process's environment without the policy: the first variable holds another value
    (it must come back), the others are unset (they must be removed again)."""
    for i, name in enumerate(POLICY):
        if i == 0:
            monkeypatch.setenv(name, "7")
        else:
            monkeypatch.delenv(name, raising=False)


def _child_environ(pid: int) -> dict[str, str] | None:
    """The environment a child started with, where the OS lets this process read it."""
    try:
        environ: dict[str, str] = psutil.Process(pid).environ()
    except (psutil.AccessDenied, psutil.ZombieProcess, psutil.NoSuchProcess):
        return None
    return environ


def test_each_spawn_gets_the_policy_and_the_environment_is_restored(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``malloc_env()`` is in ``os.environ`` exactly during each ``Process.start()``: the child
    starts with it, this process's environment is the same before and after (contract 3.7)."""
    _without_policy(monkeypatch)
    spy = _spy_on_spawn(monkeypatch)
    before = dict(os.environ)
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    assert spy.seen == [POLICY]
    assert dict(os.environ) == before
    child = _child_environ(pid)
    if sys.platform == "darwin":
        assert child is not None  # psutil reads a same-user child's environment on macOS
    if child is not None:
        assert {name: child.get(name) for name in POLICY} == POLICY
    client.restart()  # a new process: the policy again, around its start only
    new_pid = _respawned(qtbot, client, pid)
    assert spy.seen == [POLICY, POLICY]
    assert dict(os.environ) == before
    child = _child_environ(new_pid)
    if child is not None:
        assert {name: child.get(name) for name in POLICY} == POLICY
    got = Replies()
    client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.ok
    assert dict(os.environ) == before


def test_spawn_keeps_an_environment_that_has_the_policy(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The re-executed app and every test session already hold the policy: nothing changes."""
    for name, value in POLICY.items():
        monkeypatch.setenv(name, value)
    spy = _spy_on_spawn(monkeypatch)
    before = dict(os.environ)
    client = make_client()
    client.start()
    _ready(qtbot, client)
    assert spy.seen == [POLICY]
    assert dict(os.environ) == before


def test_failed_spawns_restore_the_environment(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``Process.start()`` that raises still gets the environment back; four failures in a
    row make the worker unavailable as before (each counts as a crash)."""
    _without_policy(monkeypatch)
    spy = _spy_on_spawn(monkeypatch, fail=True)
    before = dict(os.environ)
    client = make_client()
    client.start()
    qtbot.waitUntil(lambda: _state(client) == "unavailable", timeout=SPAWN_MS)
    assert spy.seen == [POLICY] * (wc.MAX_CRASH_RESTARTS + 1)
    assert dict(os.environ) == before
    assert client.pid is None


def test_policy_environ_writes_only_what_differs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The context around ``Process.start()``: a missing variable is set and removed again, a
    different value is replaced and restored, an equal value is never written; the lock is
    held throughout; an exception inside still restores."""

    class RecordingEnviron(dict[str, str]):
        def __init__(self, values: dict[str, str]) -> None:
            super().__init__(values)
            self.writes: list[tuple[str, str | None]] = []

        def __setitem__(self, key: str, value: str) -> None:
            self.writes.append((key, value))
            super().__setitem__(key, value)

        def pop(self, key: str, *default: Any) -> Any:
            self.writes.append((key, None))
            return super().pop(key, *default)

    policy = {"POLICY_A": "0", "POLICY_B": "1", "POLICY_C": "2"}
    environ = RecordingEnviron({"POLICY_B": "1", "POLICY_C": "5", "HOME": "/Users/é"})
    monkeypatch.setattr(wc, "malloc_env", lambda: dict(policy))
    monkeypatch.setattr(wc, "os", types.SimpleNamespace(environ=environ))
    original = dict(environ)
    with wc._malloc_policy_environ():
        assert wc._SPAWN_ENV_LOCK.locked()
        assert {k: environ.get(k) for k in policy} == policy
    assert not wc._SPAWN_ENV_LOCK.locked()
    assert dict(environ) == original
    assert environ.writes == [
        ("POLICY_A", "0"), ("POLICY_C", "2"), ("POLICY_A", None), ("POLICY_C", "5"),
    ]  # fmt: skip
    environ.writes.clear()
    with pytest.raises(RuntimeError, match="spawn failed"), wc._malloc_policy_environ():
        raise RuntimeError("spawn failed")
    assert dict(environ) == original
    assert not wc._SPAWN_ENV_LOCK.locked()
    environ.update(policy)
    environ.writes.clear()
    with wc._malloc_policy_environ():
        pass
    assert environ.writes == []  # a process that has the policy is never written to


# ------------------------------------------------------------------ M3 child additions (W2-B)
def test_child_reports_the_allocator_policy_and_its_start_hook(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PING reply's ``env_malloc`` is the child's own ``MallocLargeCache``: ``"0"`` on
    macOS even when this process holds another value (the spawn applied the policy, 3.7);
    ``child_hook`` names the start hook that ran (the session's read-path guard), and the child
    still imports no Qt."""
    _without_policy(monkeypatch)
    expected = POLICY.get(MALLOC_LARGE_CACHE_ENV, os.environ.get(MALLOC_LARGE_CACHE_ENV))
    client = make_client()
    client.start()
    _ready(qtbot, client)
    info = client.worker_info
    assert info is not None
    assert info["env_malloc"] == expected
    if sys.platform == "darwin":
        assert info["env_malloc"] == "0"
        assert os.environ.get(MALLOC_LARGE_CACHE_ENV) == "7"  # this process was left alone
    assert info["child_hook"] == (os.environ.get(CHILD_HOOK_ENV) or None)
    if guard.is_installed():
        assert info["child_hook"] == "tests.guard:install"
    assert info["pyside6"] is False
    assert info["qt_modules"] == []


def test_a_start_hook_that_fails_is_one_warning(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A hook the child cannot import is logged once, as a WARNING in this process's log
    (``tinyh5.worker``), and the worker serves requests without it."""
    monkeypatch.setenv(CHILD_HOOK_ENV, "tinyh5_no_such_hook_module:install")
    client = make_client()
    with caplog.at_level(logging.INFO, logger="tinyh5.worker"):
        client.start()
        _ready(qtbot, client)
        got = Replies()
        client.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)
        qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert got.last.ok
    assert _v(got.last)["child_hook"] is None
    records = [r for r in caplog.records if r.name == "tinyh5.worker"]
    assert [r.levelno for r in records] == [logging.WARNING]
    assert "tinyh5_no_such_hook_module:install" in records[0].getMessage()


def test_grid_jobs_in_the_worker_process(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], budget: MemoryBudget, zoo: Path
) -> None:
    """CONVENTIONS, LOCATE_ADDRS and READ_CELL through a real child: the values arrive as plain
    data (a 1,000,001-character popover text crosses the pipe), the worker account mirrors the
    child's usage."""
    client = make_client()
    client.start()
    key = _key(zoo)
    with LocalH5File(zoo, MemoryBudget(64 * MiB)) as handle:
        entries = child_entries(handle, "/dtypes", 0, 1_000)
    int32 = int(entries.addrs[list(entries.names).index("int32")])
    got = Replies()
    client.submit(
        WOp.CONVENTIONS,
        file_path=str(zoo),
        file_key=key,
        paths=("/dtypes/time_cf",),
        names=("units", "calendar"),
        on_reply=got,
    )
    client.submit(
        WOp.LOCATE_ADDRS,
        file_path=str(zoo),
        file_key=key,
        addrs=(int32, 1 << 40),
        priority=Priority.PREFETCH,
        on_reply=got,
    )
    client.submit(
        WOp.READ_CELL,
        file_path=str(zoo),
        file_key=key,
        group="/dtypes/long_text",
        index=(0,),
        on_reply=got,
    )
    qtbot.waitUntil(lambda: len(got.items) == 3, timeout=REPLY_MS)
    assert all(r.ok for r in got.items), [r.error for r in got.items]
    conventions, located, cell = sorted(got.items, key=lambda r: r.rid)
    assert conventions.value == (
        ("/dtypes/time_cf", "units", "seconds since 1970-01-01 00:00:00", None),
        ("/dtypes/time_cf", "calendar", "standard", None),
    )
    assert located.value == ((int32, "/dtypes/int32"),)
    text, clipped = _v(cell)
    assert clipped
    assert len(text) == 1_000_001
    assert text.startswith("long text ✓ 日本語")
    for reply in got.items:
        assert_plain(reply, max_items=None)
    assert budget.used(WORKER) == got.items[-1].worker_used > 0


# ------------------------------------------------------------------ step jobs in a real child
#: The scan column: float64 in gzip 8 MiB chunks (2**20 rows), the saw of ``/series_1e9``, so
#: the file stays small while each chunk takes a real gzip decode [SC15].
SCAN_CHUNK = 1 << 20
SCAN_CHUNKS = 16
SCAN_N = SCAN_CHUNK * SCAN_CHUNKS
#: Budget of the step-job tests: the panel harness's 512 MiB (worker share 76.8 MiB).
STEP_BUDGET = 512 * MiB
#: Repeats of the cancel timing (rule 44: the median of at least 5).
CANCEL_REPEATS = 5


@pytest.fixture(scope="module")
def gzip_column(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("scan") / "gzip_8m.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "/col",
            shape=(SCAN_N,),
            dtype="f8",
            chunks=(SCAN_CHUNK,),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        for k in range(SCAN_CHUNKS):
            rows = np.arange(k * SCAN_CHUNK, (k + 1) * SCAN_CHUNK, dtype=np.int64)
            ds[k * SCAN_CHUNK : (k + 1) * SCAN_CHUNK] = (rows % 65_536).astype(np.float64)
    return path


def _scan_spec(scan_id: int, *, partial_ms: float = 0.0) -> ScanSpec:
    return ScanSpec(
        view=("plot", 0),
        gen=1,
        scan_id=scan_id,
        path="/col",
        refs=(ColumnRef("/col"),),
        roles=("y",),
        n=SCAN_N,
        pyramid=True,
        emit_from=1,
        ui_from=2,
        file_levels=(),
        cache_dir=None,
        cache_cap=0,
        cache_min_free=0,
        cache_final=None,
        cache_key=None,
        min_cache_s=0.0,
        hist=None,
        density=None,
        known_stats=(),
        partial_ms=partial_ms,
        hist_ms=0.0,
        density_ms=0.0,
    )


class Progress:
    """``on_progress`` of a request: every ``WProgress`` with the parent's ``worker`` mirror
    as it was when the message was delivered."""

    def __init__(self, budget: MemoryBudget) -> None:
        self.budget = budget
        self.items: list[WProgress] = []
        self.mirrored: list[int] = []

    def __call__(self, progress: WProgress) -> None:
        assert threading.current_thread() is threading.main_thread()
        self.items.append(progress)
        self.mirrored.append(self.budget.used(WORKER))


def _scan(
    client: WorkerClient,
    path: Path,
    got: Replies,
    progress: Progress,
    scan_id: int = 1,
    **kw: Any,
) -> int:
    return client.submit(
        WOp.SCAN,
        file_path=str(path),
        file_key=_key(path),
        group="/col",
        spec=_scan_spec(scan_id),
        priority=Priority.METADATA,
        on_reply=got,
        on_progress=progress,
        **kw,
    )


def _spy_on_sends(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The rids the writer thread sends (or keeps for the next process) from now on: the
    requests still live when it takes them (it skips the others)."""
    sent: list[int] = []
    real = wc._send_job

    def spy(shared: Any, request: WRequest) -> None:
        with shared.lock:
            live = request.rid in shared.live
        if live:
            sent.append(request.rid)
        real(shared, request)

    monkeypatch.setattr(wc, "_send_job", spy)
    return sent


def test_progress_reaches_on_progress_and_mirrors_the_worker_usage(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], gzip_column: Path
) -> None:
    """A real child's ``WProgress`` messages reach ``on_progress`` on the UI thread before the
    reply, each mirrored into the parent's ``worker`` account first; the reply is the exact
    ``ScanResult``."""
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    _ready(qtbot, client)
    got = Replies()
    progress = Progress(budget)
    rid = _scan(client, gzip_column, got, progress)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    reply = got.last
    assert reply.ok, reply.error
    result = reply.value
    assert isinstance(result, ScanResult)
    assert result.rows_done == SCAN_N
    assert result.stats[0].n_finite == SCAN_N
    assert (result.stats[0].min, result.stats[0].max) == (0.0, 65_535.0)
    assert progress.items, "no progress arrived"
    assert all(p.rid == rid for p in progress.items)
    assert all(isinstance(p.value, ScanPartial) for p in progress.items)
    assert all(p.files_open == 1 for p in progress.items)
    assert progress.mirrored == [p.worker_used for p in progress.items]
    assert max(progress.mirrored) > 0  # the scan's reservation, seen from the parent
    rows = [p.value.rows_done for p in progress.items if isinstance(p.value, ScanPartial)]
    assert rows == sorted(rows)
    assert rid not in client._progress
    assert rid not in client._steps


def test_progress_stops_after_cancel_and_cancel_answers_quickly(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    gzip_column: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """Cancelling a running scan of gzip 8 MiB chunks: nothing more reaches the request, and
    the child answers its CANCEL within ``limit(200, 1000)`` ms (median of 5; measured 2.0-23.3
    ms in the prototype [SC15]); the parent's mirror returns to the child's usage."""
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    _ready(qtbot, client)
    answered: dict[int, float] = {}
    real_emit = wc._emit

    def spy(shared: Any, bridge_ref: Any, item: object) -> None:
        if isinstance(item, wc._Reply) and item.reply.rid > 0:
            answered.setdefault(item.reply.rid, time.perf_counter())
        real_emit(shared, bridge_ref, item)

    monkeypatch.setattr(wc, "_emit", spy)
    latencies: list[float] = []
    for i in range(CANCEL_REPEATS):
        got = Replies()
        progress = Progress(budget)
        rid = _scan(client, gzip_column, got, progress, scan_id=i + 1)
        qtbot.waitUntil(lambda p=progress: bool(p.items), timeout=REPLY_MS)  # type: ignore[misc]
        t0 = time.perf_counter()
        client.cancel(rid)
        qtbot.waitUntil(lambda r=rid: r in answered, timeout=REPLY_MS)  # type: ignore[misc]
        latencies.append((answered[rid] - t0) * 1e3)
        seen = len(progress.items)
        qtbot.wait(50)  # any late message is dispatched by now
        assert len(progress.items) == seen
        assert got.items == []
        assert rid not in client._progress
    latencies.sort()
    median = latencies[len(latencies) // 2]
    record_property("cancel_to_reply_ms", {"median": median, "max": latencies[-1]})
    assert median <= limit(200, 1000), latencies
    qtbot.waitUntil(lambda: client._deadlines == {}, timeout=REPLY_MS)


def test_progress_of_an_ended_process_is_dropped(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], budget: MemoryBudget
) -> None:
    """``_Progress`` of an epoch that is not the current one, or that the client ended, never
    reaches ``on_progress`` and never moves the mirror; the current one does."""
    client = make_client()
    client.start()
    _ready(qtbot, client)
    got = Replies()
    progress = Progress(budget)
    rid = client.submit(
        WOp.SCAN,
        file_path="/nowhere.h5",
        file_key=(1, 2, 3, 4),
        spec=_scan_spec(1),
        on_reply=got,
        on_progress=progress,
    )
    with client._shared.lock:
        epoch = client._shared.epoch
    before = budget.used(WORKER)
    client._on_item(wc._Progress(epoch - 1, WProgress(rid, "old", before + 1_000_000, 1)))
    assert progress.items == []
    assert budget.used(WORKER) == before
    client._on_item(wc._Progress(epoch, WProgress(rid, "now", before + 4_096, 1)))
    assert [p.value for p in progress.items] == ["now"]
    assert progress.mirrored == [before + 4_096]
    with client._shared.lock:
        client._shared.ended.add(epoch)
    client._on_item(wc._Progress(epoch, WProgress(rid, "ended", 1, 1)))
    assert [p.value for p in progress.items] == ["now"]
    with client._shared.lock:
        client._shared.ended.discard(epoch)
    client.cancel(rid)
    client._on_item(wc._Progress(epoch, WProgress(rid, "cancelled", 1, 1)))
    assert [p.value for p in progress.items] == ["now"]


@FREEZE
def test_restart_answers_a_scan_worker_restarted_and_resends_one_shots(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    gzip_column: Path,
    wide: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``restart()`` with a SCAN in flight and a COUNT waiting in the same (frozen) process:
    the scan is answered ``WORKER_RESTARTED`` at once on the UI thread and never sent to the new
    process; the COUNT is sent again and answered there."""
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    pid = _ready(qtbot, client)
    scan_got = Replies()
    progress = Progress(budget)
    scan = _scan(client, gzip_column, scan_got, progress)
    qtbot.waitUntil(lambda: bool(progress.items), timeout=REPLY_MS)
    os.kill(pid, signal.SIGSTOP)  # the scan stays outstanding in this process
    count_got = Replies()
    count = _count(client, wide, count_got)
    qtbot.waitUntil(lambda: _sent(client, count), timeout=REPLY_MS)
    assert _sent(client, scan)
    sends = _spy_on_sends(monkeypatch)
    seen = len(progress.items)
    client.restart()
    assert [r.rid for r in scan_got.items] == [scan]  # answered inside restart()
    assert scan_got.last.error == wc.WORKER_RESTARTED
    assert scan not in client._callbacks
    assert scan not in client._steps
    with client._shared.lock:
        assert scan not in client._shared.live
        assert scan not in client._shared.sent
        assert scan not in client._shared.backlog
    _respawned(qtbot, client, pid)
    qtbot.waitUntil(lambda: bool(count_got.items), timeout=REPLY_MS)
    assert count_got.last.value == WIDE_LINKS
    assert count in sends
    assert scan not in sends
    assert len(progress.items) == seen
    assert len(scan_got.items) == 1
    assert _gone(pid)


@FREEZE
def test_the_kill_of_an_overdue_cancel_answers_a_scan_worker_restarted(  # noqa: PLR0917
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    gzip_column: Path,
    long_attr: Path,
    wide: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long job runs between two steps of a METADATA scan and is cancelled while it is stuck
    (frozen): the kill after ``kill_after_s`` answers the scan ``WORKER_RESTARTED`` and never
    re-sends it; a COUNT waiting in the killed process is answered by the new one; the kill is
    not a crash."""
    budget = MemoryBudget(LONG_BUDGET)
    client = make_client(kill_after_s=0.3, budget=budget)
    states: list[object] = []
    client.stateChanged.connect(states.append)
    client.start()
    pid = _ready(qtbot, client)
    scan_got = Replies()
    progress = Progress(budget)
    scan = _scan(client, gzip_column, scan_got, progress)
    qtbot.waitUntil(lambda: bool(progress.items), timeout=REPLY_MS)
    stuck = Replies()
    long_rid = _long_job(client, long_attr, stuck)  # VISIBLE: runs before the next scan step
    _freeze_while_running(qtbot, client, long_rid, pid)
    count_got = Replies()
    count = _count(client, wide, count_got)
    qtbot.waitUntil(lambda: _sent(client, count), timeout=REPLY_MS)
    sends = _spy_on_sends(monkeypatch)
    client.cancel(long_rid)
    qtbot.waitUntil(lambda: bool(scan_got.items), timeout=REPLY_MS)
    assert scan_got.last.rid == scan
    assert scan_got.last.error == wc.WORKER_RESTARTED
    _respawned(qtbot, client, pid)
    qtbot.waitUntil(lambda: bool(count_got.items), timeout=REPLY_MS)
    assert count_got.last.value == WIDE_LINKS
    assert count in sends
    assert scan not in sends
    assert long_rid not in sends
    assert stuck.items == []
    assert len(scan_got.items) == 1
    assert client.state == "ready"
    assert "unavailable" not in states
    assert _gone(pid)


def test_a_step_job_answered_before_a_restart_is_delivered(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    gzip_column: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reader took a scan's reply but the UI thread had not dispatched it when the client
    ended the process: it is delivered as the scan's result, not ``WORKER_RESTARTED``."""
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    pid = _ready(qtbot, client)
    arrived = threading.Event()
    wanted: list[int] = []
    real_emit = wc._emit

    def spy(shared: Any, bridge_ref: Any, item: object) -> None:
        real_emit(shared, bridge_ref, item)
        if isinstance(item, wc._Reply) and item.reply.rid in wanted:
            arrived.set()

    monkeypatch.setattr(wc, "_emit", spy)
    got = Replies()
    progress = Progress(budget)
    rid = _scan(client, gzip_column, got, progress)
    wanted.append(rid)
    assert arrived.wait(REPLY_MS / 1000)  # the UI thread dispatches nothing meanwhile
    client.restart()
    assert got.items == []  # not failed: its reply is on its way
    _respawned(qtbot, client, pid)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    assert len(got.items) == 1
    assert got.last.ok, got.last.error
    assert isinstance(got.last.value, ScanResult)


# ------------------------------------------------------------------ keep_reply and the export (M5a)
def _export_spec(path: Path, out: Path, export_id: int = 1) -> Any:
    from tests.fakes import export as export_fakes

    return export_fakes.export_spec(path, "/col", out, export_id=export_id)


def _export(
    client: WorkerClient,
    path: Path,
    spec: Any,
    got: Replies,
    progress: Progress | None = None,
) -> int:
    return client.submit(
        WOp.EXPORT,
        file_path=str(path),
        file_key=_key(path),
        spec=spec,
        priority=Priority.METADATA,
        on_reply=got,
        on_progress=progress,
    )


def _part_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.tinyh5-part"))


def test_keep_reply_answers_a_request_not_sent_cancelled_on_a_later_pass(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    wide: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before the writer runs, a request is not sent: ``cancel(keep_reply=True)`` answers it
    ``Cancelled`` on a later event-loop pass (never inside the call), progress dropped, and the
    writer skips it; a plain cancel of another delivers nothing (unchanged)."""
    client = make_client()
    sends = _spy_on_sends(monkeypatch)
    got = Replies()
    progress = Progress(client._budget)
    kept = client.submit(
        WOp.COUNT,
        file_path=str(wide),
        file_key=_key(wide),
        group="/wide",
        on_reply=got,
        on_progress=progress,
    )
    dropped_got = Replies()
    dropped = _count(client, wide, dropped_got)
    client.cancel(kept, keep_reply=True)
    client.cancel(dropped)
    assert got.items == []  # never inside the call
    assert kept not in client._progress
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    (reply,) = got.items
    assert (reply.rid, reply.ok) == (kept, False)
    assert reply.error is not None
    assert reply.error.kind == "Cancelled"
    assert kept not in client._callbacks
    client.start()
    _ready(qtbot, client)
    probe = Replies()
    _count(client, wide, probe)
    qtbot.waitUntil(lambda: bool(probe.items), timeout=REPLY_MS)
    assert kept not in sends
    assert dropped not in sends
    assert dropped_got.items == []
    assert len(got.items) == 1
    assert progress.items == []


def test_keep_reply_of_a_request_in_flight_delivers_its_one_final_reply(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    """A request the child has got keeps ``on_reply``: whichever the child answers (the COUNT's
    value when it ran first, or ``Cancelled``), exactly one reply arrives. A reply that arrives
    for it from the reader after the cancel is delivered as it is."""
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    del pid
    got = Replies()
    rid = _count(client, wide, got)
    qtbot.waitUntil(lambda: _sent(client, rid) or bool(got.items), timeout=REPLY_MS)
    client.cancel(rid, keep_reply=True)
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    qtbot.wait(50)
    (reply,) = got.items
    if reply.ok:
        assert reply.value == WIDE_LINKS
    else:
        assert reply.error is not None
        assert reply.error.kind == "Cancelled"
    assert rid not in client._callbacks
    assert rid not in client._kept

    # The result won the race: a reply taken by the reader after the cancel is delivered.
    raced = Replies()
    other = client.submit(
        WOp.COUNT,
        file_path="/nowhere/at/all.h5",
        file_key=(1, 2, 3, 4),
        group="/",
        on_reply=raced,
    )
    with client._shared.lock:
        epoch = client._shared.epoch
        client._shared.sent[other] = WRequest(other, WOp.COUNT)  # as if in flight
    client.cancel(other, keep_reply=True)
    assert other in client._kept
    client._on_item(wc._Reply(epoch, WReply(other, True, 42)))
    assert [r.value for r in raced.items] == [42]
    client._on_item(wc._Reply(epoch, WReply(other, False, error=CANCELLED)))
    assert len(raced.items) == 1
    assert other not in client._kept


def test_keep_reply_answers_worker_restarted_when_the_client_ends_the_process(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], wide: Path
) -> None:
    """A one-shot request cancelled with ``keep_reply`` and still in flight is answered
    ``WORKER_RESTARTED`` by a restart, never re-sent; a crash would answer ``WorkerCrashed``."""
    client = make_client()
    client.start()
    pid = _ready(qtbot, client)
    got = Replies()
    other = client.submit(
        WOp.COUNT, file_path="/nowhere/at/all.h5", file_key=(1, 2, 3, 4), group="/", on_reply=got
    )
    with client._shared.lock:
        client._shared.sent[other] = WRequest(other, WOp.COUNT)  # as if in flight
    client.cancel(other, keep_reply=True)
    client.restart()
    assert [(r.rid, r.error) for r in got.items] == [(other, wc.WORKER_RESTARTED)]
    _respawned(qtbot, client, pid)
    qtbot.wait(50)
    assert len(got.items) == 1


def test_an_export_cancel_answers_within_200_ms_and_leaves_no_part_file(  # noqa: PLR0917
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    gzip_column: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """A real child's export of the gzip column, cancelled with ``keep_reply`` once its part
    file exists: the child answers ``Cancelled`` within ``limit(200, 1000)`` ms (median of 5,
    from the cancel to the reader's receipt), the reply reaches ``on_reply``, no progress after
    the cancel, and the part file is gone."""
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    _ready(qtbot, client)
    answered: dict[int, float] = {}
    real_emit = wc._emit

    def spy(shared: Any, bridge_ref: Any, item: object) -> None:
        if isinstance(item, wc._Reply) and item.reply.rid > 0:
            answered.setdefault(item.reply.rid, time.perf_counter())
        real_emit(shared, bridge_ref, item)

    monkeypatch.setattr(wc, "_emit", spy)
    latencies: list[float] = []
    for i in range(CANCEL_REPEATS):
        spec = _export_spec(gzip_column, tmp_path / f"cancel{i}.csv", export_id=i + 1)
        got = Replies()
        progress = Progress(budget)
        rid = _export(client, gzip_column, spec, got, progress)
        qtbot.waitUntil(lambda s=spec: os.path.exists(s.part_path), timeout=REPLY_MS)  # type: ignore[misc]
        qtbot.waitUntil(lambda r=rid: _running(client) == r, timeout=REPLY_MS)  # type: ignore[misc]
        t0 = time.perf_counter()
        client.cancel(rid, keep_reply=True)
        seen = len(progress.items)
        qtbot.waitUntil(lambda g=got: bool(g.items), timeout=REPLY_MS)  # type: ignore[misc]
        latencies.append((answered[rid] - t0) * 1e3)
        (reply,) = got.items
        assert reply.error is not None
        assert reply.error.kind == "Cancelled"
        assert len(progress.items) == seen
        assert not os.path.exists(spec.part_path)
        assert not os.path.exists(spec.out_path)
    latencies.sort()
    median = latencies[len(latencies) // 2]
    record_property("export_cancel_to_reply_ms", {"median": median, "max": latencies[-1]})
    assert median <= limit(200, 1000), latencies
    assert _part_files(tmp_path) == []


@FREEZE
def test_restart_answers_an_export_in_flight_worker_restarted_and_never_resends_it(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    gzip_column: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    pid = _ready(qtbot, client)
    spec = _export_spec(gzip_column, tmp_path / "restart.csv")
    got = Replies()
    rid = _export(client, gzip_column, spec, got)
    qtbot.waitUntil(lambda: os.path.exists(spec.part_path), timeout=REPLY_MS)
    os.kill(pid, signal.SIGSTOP)
    sends = _spy_on_sends(monkeypatch)
    client.restart()
    assert [(r.rid, r.error) for r in got.items] == [(rid, wc.WORKER_RESTARTED)]
    _respawned(qtbot, client, pid)
    qtbot.wait(100)
    assert rid not in sends
    assert len(got.items) == 1


def _image_spec(path: Path, dataset: str) -> Any:
    """The ``OverviewSpec`` ``ImageService`` sends for ``dataset`` (partials at every step)."""
    from tinyh5.core.decimate import Selector
    from tinyh5.core.imaging import OVERVIEW_MAX_PIXELS, SQUARE_MAX_ASPECT, overview_factors
    from tinyh5.core.slicer import Slicer
    from tinyh5.services.image_types import ImageShape, OverviewSpec, image_shape

    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            info = slicer.info(handle, dataset)
    finally:
        slicer.close()
    shape = image_shape(info)
    assert isinstance(shape, ImageShape)
    dims = info.shape or ()
    rows, cols = int(dims[shape.row_dim]), int(dims[shape.col_dim])
    square = max(rows, cols) <= SQUARE_MAX_ASPECT * min(rows, cols)
    factors = overview_factors(rows, cols, OVERVIEW_MAX_PIXELS, square=square)
    return OverviewSpec(
        ("image", 0), 1, 1, dataset, shape, tuple(0 for _ in dims), Selector.ABS, rows, cols, 0,
        factors, 0.0,
    )  # fmt: skip


@FREEZE
def test_restart_answers_an_image_overview_in_flight_worker_restarted_and_never_resends_it(
    qtbot: QtBot,
    make_client: Callable[..., WorkerClient],
    fixtures: FixtureStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``restart()`` with an ``IMAGE_OVERVIEW`` in flight (``/sparse``, its first part
    delivered, the child frozen): answered ``WORKER_RESTARTED`` inside the call, its progress
    dropped, and never sent to the new process (the image service resubmits it itself)."""
    from tinyh5.services.image_types import OverviewPart

    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    pid = _ready(qtbot, client)
    got = Replies()
    progress = Progress(budget)
    rid = client.submit(
        WOp.IMAGE_OVERVIEW,
        file_path=str(sparse),
        file_key=_key(sparse),
        spec=_image_spec(sparse, "/sparse"),
        priority=Priority.METADATA,
        on_reply=got,
        on_progress=progress,
    )
    qtbot.waitUntil(lambda: bool(progress.items), timeout=REPLY_MS)
    os.kill(pid, signal.SIGSTOP)
    assert got.items == []
    assert isinstance(progress.items[0].value, OverviewPart)
    seen = len(progress.items)
    sends = _spy_on_sends(monkeypatch)
    client.restart()
    assert [(r.rid, r.error) for r in got.items] == [(rid, wc.WORKER_RESTARTED)]
    _respawned(qtbot, client, pid)
    qtbot.wait(100)
    assert rid not in sends
    assert len(got.items) == 1
    assert len(progress.items) == seen
    assert _gone(pid)


def test_a_region_streams_its_bands_through_the_client(
    qtbot: QtBot, make_client: Callable[..., WorkerClient], fixtures: FixtureStore
) -> None:
    """An ``IMAGE_REGION`` of ``/sparse`` (512 MiB budget): one ``RegionPart`` per band reaches
    ``on_progress`` on the UI thread before the one reply, a ``RegionResult`` without values;
    the worker's usage mirror returns to its idle value."""
    from tinyh5.core.decimate import Selector
    from tinyh5.services.image_types import RegionPart, RegionRequest, RegionResult

    sparse = fixtures.path("huge_sparse", "huge_sparse.h5")
    overview = _image_spec(sparse, "/sparse")
    budget = MemoryBudget(STEP_BUDGET)
    client = make_client(budget=budget)
    client.start()
    _ready(qtbot, client)
    r0, c0 = 511 * 1024, 63 * 1024
    region = RegionRequest(
        ("image", 0), 1, 4, 1, "/sparse", overview.shape, overview.index, Selector.ABS, r0,
        r0 + 4096, c0, c0 + 4096, 2, 2, None,
    )  # fmt: skip
    got = Replies()
    progress = Progress(budget)
    client.submit(
        WOp.IMAGE_REGION,
        file_path=str(sparse),
        file_key=_key(sparse),
        spec=region,
        priority=Priority.VISIBLE,
        on_reply=got,
        on_progress=progress,
    )
    qtbot.waitUntil(lambda: bool(got.items), timeout=REPLY_MS)
    reply = got.last
    assert reply.ok, reply.error
    assert isinstance(reply.value, RegionResult)
    assert (reply.value.route, reply.value.values) == ("worker", None)
    parts = [p.value for p in progress.items]
    assert len(parts) == 4
    assert all(isinstance(p, RegionPart) and p.values.shape[0] <= 512 for p in parts)
    assert sorted(p.row0 for p in parts if isinstance(p, RegionPart)) == [0, 512, 1024, 1536]


@dataclass
class ExportRig:
    export: Any
    browse: Any
    finished: list[Any] = dataclasses.field(default_factory=list)
    failed: list[Any] = dataclasses.field(default_factory=list)


@pytest.fixture
def export_rig(
    qtbot: QtBot, make_client: Callable[..., WorkerClient]
) -> Iterator[Callable[..., tuple[ExportRig, WorkerClient]]]:
    """``ExportService`` on a real client (``make_client``), a threaded ``IoService`` and the
    real ``BrowseService``."""
    from tinyh5.services.browse import BrowseService
    from tinyh5.services.export_service import ExportService
    from tinyh5.services.io_context import IoContext
    from tinyh5.services.io_service import IoService
    from tinyh5.services.statprobe import StatProbe
    from tinyh5.services.tasks import TaskRegistry

    made: list[tuple[ExportRig, Any, Any, Any]] = []

    def make(**kw: Any) -> tuple[ExportRig, WorkerClient]:
        budget = MemoryBudget(STEP_BUDGET)
        client = make_client(budget=budget, **kw)
        client.start()
        probe = StatProbe(timeout_s=2.0)
        io = IoService(lambda: IoContext(budget, stat_probe=probe), mode="thread")
        tasks = TaskRegistry()
        browse = BrowseService(io, client, tasks, budget, probe)
        export = ExportService(client, io, browse, tasks)
        rig = ExportRig(export, browse)
        export.finished.connect(rig.finished.append)
        export.failed.connect(rig.failed.append)
        made.append((rig, probe, tasks, client))
        _ready(qtbot, client)
        return rig, client

    yield make
    for rig, probe, tasks, _client in made:
        rig.export.shutdown()
        assert rig.browse.shutdown(2.0) is True
        probe.close()
        assert len(tasks) == 0


def _open(qtbot: QtBot, rig: ExportRig, path: Path) -> int:
    with qtbot.waitSignal(rig.browse.fileOpened, timeout=REPLY_MS) as blocker:
        file_id = rig.browse.open_file(str(path))
    assert blocker.args[0].file_id == file_id
    return int(file_id)


def test_a_worker_killed_mid_export_leaves_no_part_file_after_the_cleanup(
    qtbot: QtBot,
    export_rig: Callable[..., tuple[ExportRig, WorkerClient]],
    gzip_column: Path,
    tmp_path: Path,
) -> None:
    """``os.kill`` of the child while it exports: the export fails with ``WorkerCrashed`` and
    ``ExportService`` deletes the part file the dead process left (``job_export_cleanup``)."""
    from tinyh5.services.export_service import task_label

    rig, client = export_rig()
    file_id = _open(qtbot, rig, gzip_column)
    spec = _export_spec(gzip_column, tmp_path / "killed.csv")
    rig.export.start(file_id, spec, label=task_label("col", "csv"))
    qtbot.waitUntil(lambda: os.path.exists(spec.part_path), timeout=REPLY_MS)
    pid = client.pid
    assert pid is not None
    _hard_kill(pid)
    qtbot.waitUntil(lambda: bool(rig.failed), timeout=REPLY_MS)
    (failed,) = rig.failed
    assert failed.error.kind == "WorkerCrashed"
    assert not failed.cancelled
    assert rig.export.cleanups == [spec.part_path]
    qtbot.waitUntil(lambda: not os.path.exists(spec.part_path), timeout=REPLY_MS)
    assert _part_files(tmp_path) == []
    assert not os.path.exists(spec.out_path)
    assert rig.finished == []


@FREEZE
def test_a_cancelled_export_whose_step_overruns_the_kill_is_cleaned_up(
    qtbot: QtBot,
    export_rig: Callable[..., tuple[ExportRig, WorkerClient]],
    gzip_column: Path,
    tmp_path: Path,
) -> None:
    """The child is stuck in the export's step (frozen) when it is cancelled: after
    ``kill_after_s`` the client kills it, the kept reply is ``WORKER_RESTARTED``, the export ends
    ``cancelled`` and its part file is deleted by the cleanup; the worker is ready again and
    the kill is not a crash."""
    from tinyh5.services.export_service import task_label

    rig, client = export_rig(kill_after_s=0.3)
    states: list[object] = []
    client.stateChanged.connect(states.append)
    file_id = _open(qtbot, rig, gzip_column)
    spec = _export_spec(gzip_column, tmp_path / "stuck.csv")
    rig.export.start(file_id, spec, label=task_label("col", "csv"))
    qtbot.waitUntil(lambda: os.path.exists(spec.part_path), timeout=REPLY_MS)
    pid = client.pid
    assert pid is not None
    rid = next(iter(client._callbacks))
    _freeze_while_running(qtbot, client, rid, pid)
    rig.export.cancel(spec.export_id)
    qtbot.waitUntil(lambda: bool(rig.failed), timeout=REPLY_MS)
    (failed,) = rig.failed
    assert failed.cancelled
    assert failed.error.kind == "WorkerRestarted"
    qtbot.waitUntil(lambda: not os.path.exists(spec.part_path), timeout=REPLY_MS)
    _respawned(qtbot, client, pid)
    assert "unavailable" not in states
    assert _part_files(tmp_path) == []
    assert rig.finished == []

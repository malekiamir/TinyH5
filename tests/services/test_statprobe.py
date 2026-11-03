"""StatProbe: existence and liveness keys off the UI and I/O threads, with timeouts
(contract 4.13, 8.1). Slow and hung stats are simulated by patching ``os.stat`` for marked
paths only; every wait is an ``Event.wait`` with a timeout."""

from __future__ import annotations

import os
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tinyh5.core.filehandle import FileKey
from tinyh5.services.statprobe import KeyResult, StatProbe

SLOW = "slow-mount"
HUNG = "hung-mount"
WAIT_S = 10.0


class Collector:
    """Receives ``done`` callbacks: the results and the thread they ran on."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.results: dict[str, Any] | None = None
        self.thread: str | None = None
        self.calls = 0

    def __call__(self, results: dict[str, Any]) -> None:
        self.calls += 1
        self.results = results
        self.thread = threading.current_thread().name
        self.event.set()

    def wait(self, timeout: float = WAIT_S) -> dict[str, Any]:
        assert self.event.wait(timeout), "the stat probe did not answer"
        assert self.results is not None
        return self.results


class Stats:
    """Control of the patched ``os.stat``: ``hung`` is set when a HUNG stat starts; setting
    ``release`` lets it return."""

    def __init__(self) -> None:
        self.hung = threading.Event()
        self.release = threading.Event()


@pytest.fixture
def slow_stats(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stats]:
    """``os.stat`` of a path containing SLOW takes 0.5 s; one containing HUNG blocks until
    ``release`` is set (set again at teardown so the stat thread finishes)."""
    real_stat = os.stat
    control = Stats()

    def fake_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        text = os.fspath(path)
        if isinstance(text, str) and SLOW in text:
            threading.Event().wait(0.5)
        elif isinstance(text, str) and HUNG in text:
            control.hung.set()
            control.release.wait(60)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)
    try:
        yield control
    finally:
        control.release.set()


@pytest.fixture
def probe() -> Iterator[StatProbe]:
    p = StatProbe(timeout_s=2.0)
    try:
        yield p
    finally:
        p.close()


def wait_until(condition: Callable[[], bool], timeout: float = WAIT_S) -> None:
    """Poll ``condition`` every 5 ms until it holds (fails after ``timeout``)."""
    deadline = time.monotonic() + timeout
    tick = threading.Event()
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        tick.wait(0.005)


def make_file(path: Path, data: bytes = b"hdf") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def key_tuple(path: str) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


def test_existing_missing_and_timeout(tmp_path: Path, slow_stats: Stats) -> None:
    existing = make_file(tmp_path / "a.h5")
    missing = str(tmp_path / "nope.h5")
    # The hung stat makes the timeout certain; the deadline leaves the healthy stats room on a
    # loaded machine (0.25 s timed out a healthy stat once while several suites ran at once).
    slow = make_file(tmp_path / HUNG / "b.h5")
    probe = StatProbe(timeout_s=1.0)
    try:
        done = Collector()
        probe.check([existing, missing, slow], done)
        assert done.wait() == {existing: True, missing: False, slow: None}
        assert done.thread == "tinyh5-statprobe"
    finally:
        probe.close()


def test_slow_stat_within_timeout_answers(
    tmp_path: Path, probe: StatProbe, slow_stats: Stats
) -> None:
    slow = make_file(tmp_path / SLOW / "b.h5")
    done = Collector()
    probe.check([slow], done)
    assert done.wait() == {slow: True}


def test_keys_match_filekey(tmp_path: Path, slow_stats: Stats) -> None:
    existing = make_file(tmp_path / "a.h5", b"x" * 1234)
    link = tmp_path / "link.h5"
    try:
        link.symlink_to(existing)
        linked: str | None = str(link)
    except (OSError, NotImplementedError):  # no symlink privilege (Windows)
        linked = None
    missing = str(tmp_path / "gone.h5")
    slow = make_file(tmp_path / HUNG / "c.h5")
    probe = StatProbe(timeout_s=1.0)
    try:
        done = Collector()
        # The hung path goes last: its stat outlives the request's deadline, so every path after
        # it in the same request would time out too. The 1 s deadline leaves the healthy stats
        # room on a loaded machine (0.25 s timed one out while several suites ran at once).
        paths = [existing, missing] + ([linked] if linked else []) + [slow]
        probe.keys(paths, done)
        results = done.wait()
        assert results[existing] == key_tuple(existing)
        assert results[existing][0] == 1234
        assert results[missing] == "missing"
        assert results[slow] == "timeout"
        if linked:
            assert results[linked] == key_tuple(existing)  # realpath: the target's key
        assert done.thread == "tinyh5-statprobe"
    finally:
        probe.close()


def test_keys_timeout_argument_overrides_default(
    tmp_path: Path, probe: StatProbe, slow_stats: Stats
) -> None:
    slow = make_file(tmp_path / SLOW / "c.h5")
    done = Collector()
    probe.keys([slow], done, timeout_s=0.1)
    assert done.wait() == {slow: "timeout"}
    done = Collector()
    probe.keys([slow], done, timeout_s=5.0)
    assert done.wait() == {slow: key_tuple(slow)}


def test_key_now_returns_within_its_timeout_while_a_stat_hangs(
    tmp_path: Path, slow_stats: Stats
) -> None:
    hung = make_file(tmp_path / HUNG / "a.h5")
    healthy = make_file(tmp_path / "ok.h5")
    probe = StatProbe(timeout_s=0.6)
    try:
        first = Collector()
        probe.check([hung], first)
        assert slow_stats.hung.wait(WAIT_S)

        started = time.perf_counter()
        assert probe.key_now(healthy, timeout_s=0.3) == "timeout"
        elapsed = time.perf_counter() - started
        assert 0.25 <= elapsed < 1.5

        # The hung request answers by its own deadline, not when the stat returns.
        assert first.wait() == {hung: None}
        # Later requests time out too while the stat thread is stuck ...
        later = Collector()
        probe.check([healthy], later)
        assert later.wait() == {healthy: None}

        # ... and the probe recovers once the stat returns.
        slow_stats.release.set()
        assert probe.key_now(healthy, timeout_s=WAIT_S) == key_tuple(healthy)
    finally:
        probe.close()


def test_key_now_goes_ahead_of_queued_requests(
    tmp_path: Path, probe: StatProbe, slow_stats: Stats
) -> None:
    slow = make_file(tmp_path / SLOW / "s.h5")
    healthy = make_file(tmp_path / "ok.h5")
    queued = [Collector() for _ in range(4)]
    for c in queued:
        probe.check([slow], c)  # each takes 0.5 s
    started = time.perf_counter()
    assert probe.key_now(healthy, timeout_s=WAIT_S) == key_tuple(healthy)
    # behind at most the stat already running, not the three queued after it
    assert time.perf_counter() - started < 1.4
    for c in queued:
        c.wait()


def test_requests_answer_in_order_and_once(tmp_path: Path, probe: StatProbe) -> None:
    order: list[int] = []
    finished = threading.Event()

    def done_for(i: int) -> Callable[[dict[str, bool | None]], None]:
        def done(_results: dict[str, bool | None]) -> None:
            order.append(i)
            if i == 19:
                finished.set()

        return done

    path = make_file(tmp_path / "a.h5")
    for i in range(20):
        probe.check([path], done_for(i))
    assert finished.wait(WAIT_S)
    assert order == list(range(20))


def test_empty_duplicate_and_odd_paths(tmp_path: Path, probe: StatProbe) -> None:
    unicode_path = make_file(tmp_path / "données é 数据" / "file 😀.h5")
    long_path = make_file(tmp_path / ("d" * 120) / ("e" * 120) / "long.h5")
    done = Collector()
    probe.check([], done)
    assert done.wait() == {}
    done = Collector()
    probe.check([unicode_path, unicode_path, long_path, "bad\0path", ""], done)
    results = done.wait()
    assert results == {unicode_path: True, long_path: True, "bad\0path": False, "": False}
    done2 = Collector()
    probe.keys(["bad\0path", "", str(tmp_path / "missing" / "x.h5")], done2)
    assert set(done2.wait().values()) == {"missing"}


def test_directories_and_files_under_files(tmp_path: Path, probe: StatProbe) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    file_path = make_file(tmp_path / "plain.h5")
    done = Collector()
    probe.check([str(folder), os.path.join(file_path, "child.h5")], done)
    assert done.wait() == {str(folder): True, os.path.join(file_path, "child.h5"): False}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_permission_denied_is_unknown(tmp_path: Path, probe: StatProbe) -> None:
    locked = tmp_path / "locked"
    inside = make_file(locked / "a.h5")
    locked.chmod(0)
    try:
        if os.access(locked, os.X_OK):
            pytest.skip("running with privileges that ignore permissions")
        done = Collector()
        probe.check([inside], done)
        assert done.wait() == {inside: None}
        keys = Collector()
        probe.keys([inside], keys)
        assert keys.wait() == {inside: "missing"}
    finally:
        locked.chmod(stat.S_IRWXU)


@pytest.mark.allow_logged_errors
def test_a_failing_callback_is_logged_and_the_probe_goes_on(
    tmp_path: Path, probe: StatProbe, caplog: pytest.LogCaptureFixture
) -> None:
    path = make_file(tmp_path / "a.h5")

    def broken(_results: dict[str, bool | None]) -> None:
        raise RuntimeError("callback bug")

    probe.check([path], broken)
    done = Collector()
    probe.check([path], done)
    assert done.wait() == {path: True}
    assert any("callback failed" in r.getMessage() for r in caplog.records)


def test_close_drops_pending_callbacks_and_wakes_waiters(tmp_path: Path, slow_stats: Stats) -> None:
    hung = make_file(tmp_path / HUNG / "a.h5")
    probe = StatProbe(timeout_s=30.0)
    first = Collector()
    queued = Collector()
    probe.check([hung], first)
    assert slow_stats.hung.wait(WAIT_S)
    probe.check([hung], queued)
    result: list[KeyResult] = []
    waiter = threading.Thread(
        target=lambda: result.append(probe.key_now(hung, timeout_s=30.0)), name="waiter"
    )
    waiter.start()
    wait_until(lambda: len(probe._state.requests) == 2)  # key_now's request is queued
    started = time.perf_counter()
    probe.close()
    waiter.join(WAIT_S)
    assert not waiter.is_alive()
    assert result == ["timeout"]
    assert time.perf_counter() - started < 2.0
    assert probe.closed
    assert first.calls == 0
    assert queued.calls == 0
    # After close: callbacks are never called and key_now answers at once.
    after = Collector()
    probe.check([hung], after)
    probe.keys([hung], after)
    assert probe.key_now(hung, timeout_s=5.0) == "timeout"
    assert not after.event.wait(0.2)
    probe.close()  # idempotent


def test_close_stops_the_probe_thread(tmp_path: Path) -> None:
    probe = StatProbe()
    done = Collector()
    probe.check([make_file(tmp_path / "a.h5")], done)
    done.wait()
    names = {t.name for t in threading.enumerate()}
    assert {"tinyh5-statprobe", "tinyh5-statprobe-stat"} <= names
    probe_thread = next(t for t in threading.enumerate() if t.name == "tinyh5-statprobe")
    probe.close()
    probe_thread.join(WAIT_S)
    assert not probe_thread.is_alive()


def test_invalid_timeout() -> None:
    with pytest.raises(ValueError, match="positive"):
        StatProbe(timeout_s=0)
    assert StatProbe(timeout_s=1.5).timeout_s == 1.5


def test_close_parks_a_callback_that_is_still_running(tmp_path: Path) -> None:
    """A callback still running when ``close`` gives up waiting is kept alive forever, so the
    probe thread never drops the last reference to its target [C3]."""
    from tinyh5.services import statprobe

    entered = threading.Event()
    release = threading.Event()

    class SlowTarget:
        def __call__(self, _results: dict[str, bool | None]) -> None:
            entered.set()
            release.wait(WAIT_S)

    target = SlowTarget()
    probe = StatProbe()
    try:
        probe.check([make_file(tmp_path / "a.h5")], target)
        assert entered.wait(WAIT_S)
        started = time.perf_counter()
        probe.close()
        assert 0.9 <= time.perf_counter() - started < 3.0
        assert any(parked is target for parked in statprobe._ORPHANED_CALLBACKS)
    finally:
        release.set()

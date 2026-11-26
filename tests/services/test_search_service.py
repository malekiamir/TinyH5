"""``SearchService`` (Milestone 5b contract 4.3.1, 3.3 #1 and #7, 3.7, 8.1.2).

First with a queued ``FakeWorker`` whose ``SEARCH`` step jobs run on ``search_scan``
(``tests/fakes/search.py``, as the child runs them) and ``FakeBrowse`` serving the real ci files:
the request and the task, parts streamed and the reply equal to the in-process search, the
user's stop and the task's Cancel (``failed`` with ``SEARCH_STOPPED`` on the next pass), a newer
search replacing the previous one silently, the file closed, refreshed, changed or gone (5.1's
texts), the worker's own ``FileChangedError`` and a ``Cancelled`` nobody asked for,
``WORKER_RESTARTED`` (never submitted again), ``WorkerCrashed``, the worker unavailable at
start, a file that is not open, shutdown. Then with the real worker (``WorkerClient``, thread
mode): zoo.h5 "temp" and wide_group.h5 "c00" equal the in-process search, a stop drops
everything after it, a file closed during a search, and a restart answered ``WorkerRestarted``
with the search never sent to the new process.
"""

from __future__ import annotations

import contextlib
import functools
import os
import signal
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import search as search_fakes
from tests.fakes.browse import FakeBrowse
from tests.fakes.worker import WORKER_RESTARTED, FakeWorker
from tests.services.plain import assert_plain
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import FileChangedError
from tinyh5.core.util import MiB
from tinyh5.services import search_scan
from tinyh5.services import worker_client as wc
from tinyh5.services.ports import BrowsePort, SearchPort, WorkerPort
from tinyh5.services.requests import Priority
from tinyh5.services.search_service import (
    QUERY_CHARS,
    SEARCH_STOPPED,
    SearchService,
    changed_error,
    closed_error,
    query_text,
    task_label,
)
from tinyh5.services.search_types import (
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    SearchSpec,
)
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp, WRequest

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
FREEZE = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP (POSIX)")


# ---------------------------------------------------------------------------------- harness
@dataclass
class Rig:
    search: SearchService
    browse: FakeBrowse
    worker: Any  # FakeWorker or WorkerClient
    tasks: TaskRegistry
    parts: list[SearchPart] = field(default_factory=list)
    finished: list[SearchDone] = field(default_factory=list)
    failed: list[SearchFailed] = field(default_factory=list)

    def ends(self) -> list[SearchDone | SearchFailed]:
        return [*self.finished, *self.failed]

    def searches(self) -> list[WRequest]:
        return [r for r in self.worker.requests if r.op == WOp.SEARCH]

    def open_file(self, path: Path) -> int:
        file_id = self.browse.open_file(str(path))
        assert self.browse.file_info(file_id) is not None
        return file_id

    def hits(self) -> list[SearchHit]:
        found = [h for part in self.parts for h in part.hits]
        for done in self.finished:
            found.extend(done.hits)
        return found


def _record(into: list[Any], kind: type, value: object) -> None:
    assert isinstance(value, kind)
    assert_plain(value, max_items=None)
    into.append(value)


def _wire(rig: Rig) -> Rig:
    rig.search.partReady.connect(functools.partial(_record, rig.parts, SearchPart))
    rig.search.finished.connect(functools.partial(_record, rig.finished, SearchDone))
    rig.search.failed.connect(functools.partial(_record, rig.failed, SearchFailed))
    return rig


@pytest.fixture
def make(qapp: Any) -> Iterator[Callable[..., Rig]]:
    del qapp
    made: list[Rig] = []

    def factory(worker: Any = None) -> Rig:
        if worker is None:
            worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs=search_fakes.handlers())
        browse = FakeBrowse(MemoryBudget(512 * MiB), delay_ms=None)
        tasks = TaskRegistry()
        service = SearchService(cast(WorkerPort, worker), cast(BrowsePort, browse), tasks)
        rig = _wire(Rig(service, browse, worker, tasks))
        made.append(rig)
        return rig

    yield factory
    for rig in made:
        rig.search.shutdown()
        if isinstance(rig.worker, FakeWorker):
            rig.worker.close()
            assert rig.worker.budget.used() == 0, rig.worker.budget.snapshot()
        rig.browse.close()
        assert len(rig.tasks) == 0
        rig.search.deleteLater()
        rig.tasks.deleteLater()


@pytest.fixture
def rig(make: Callable[..., Rig]) -> Rig:
    return make()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def wide(fixtures: FixtureStore) -> Path:
    return fixtures.path("wide_group", "wide_group.h5")


@pytest.fixture
def every_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A part at every check (the 100 ms cadence would leave a fast test none)."""
    monkeypatch.setattr(search_scan, "SEARCH_PROGRESS_MS", 0)


def _q(text: str, **kw: bool) -> SearchQuery:
    return SearchQuery.parse(text, **kw)


def _run(rig: Rig) -> int:
    worker = rig.worker
    assert isinstance(worker, FakeWorker)
    return worker.run_pending()


def _expected(path: Path, text: str, search_id: int, **kw: bool) -> list[SearchHit]:
    spec = SearchSpec(search_id, text, kw.get("attr_names", False), kw.get("attr_values", False))
    return search_fakes.run_search(path, spec).hits()


# ---------------------------------------------------------------------------------- port, texts
def test_the_service_is_a_search_port(rig: Rig) -> None:
    port: SearchPort = rig.search  # the type checker verifies the protocol (gate 2 (a))
    fake: SearchPort = search_fakes.FakeSearch()  # and the fake's
    assert port.current() is None
    assert port.available()
    assert fake.current() is None
    cast("search_fakes.FakeSearch", fake).deleteLater()


def test_texts() -> None:
    """3.3 #1's task and 5.1's file texts; ``{q}`` is made safe and clipped at 60 characters."""
    assert task_label("zoo.h5", "temp") == "Searching zoo.h5 for “temp”"
    long = "x" * 300
    clipped = query_text(long)
    # 60 characters, then "…" (5.1), as every text of the pane shows it (review finding 5)
    assert clipped == "x" * QUERY_CHARS + "…"
    assert query_text("x" * QUERY_CHARS) == "x" * QUERY_CHARS
    assert query_text("\x01" * 30) == "\\x01" * 15 + "…"
    assert task_label("a.h5", long) == f"Searching a.h5 for “{clipped}”"
    assert query_text("a\nb") == "a\\nb"
    closed = closed_error("zoo.h5")
    assert (closed.kind, closed.user_message) == (
        "FileClosedError",
        "The search stopped because zoo.h5 was closed.",
    )
    for kind in ("FileChangedError", "FileRefreshedError", "FileGoneError"):
        changed = changed_error("zoo.h5", kind)
        text = (
            "The search stopped because zoo.h5 changed on disk. "
            "Search again to see its current contents."
        )
        assert (changed.kind, changed.user_message) == (kind, text)
    assert (SEARCH_STOPPED.kind, SEARCH_STOPPED.internal) == ("Cancelled", False)


# ---------------------------------------------------------------------------------- flows
@pytest.mark.usefixtures("every_check")
def test_a_search_runs_as_a_task_streams_its_parts_and_finishes(rig: Rig, wide: Path) -> None:
    """``start`` submits one ``WOp.SEARCH`` (METADATA) with the file's path, key and the spec of
    the parsed query, and adds the task; every step's part is forwarded, then ``finished``: the
    hits, in order, are the in-process search's; the task is gone, nothing stays reserved."""
    file_id = rig.open_file(wide)
    sid = rig.search.start(file_id, _q("  c001 "))
    assert sid == 1
    assert rig.search.current() == (1, file_id)
    (task,) = rig.tasks._tasks.values()
    assert task.label == "Searching wide_group.h5 for “c001”"
    assert task.progress is None
    (req,) = rig.searches()
    opened = rig.browse.file_info(file_id)
    assert opened is not None
    assert (req.file_path, req.file_key) == (opened.path, opened.file_key)
    assert req.spec == SearchSpec(1, "c001", False, False)
    assert req.priority == Priority.METADATA
    _run(rig)
    assert rig.failed == []
    (done,) = rig.finished
    assert done.search_id == 1
    assert len(rig.parts) >= 10
    assert all(p.search_id == 1 for p in rig.parts)
    assert rig.hits() == _expected(wide, "c001", 1)
    assert rig.search.current() is None
    assert len(rig.tasks) == 0


def test_attribute_options_reach_the_spec(rig: Rig, zoo: Path) -> None:
    file_id = rig.open_file(zoo)
    rig.search.start(file_id, _q("units", attr_names=True, attr_values=True))
    (req,) = rig.searches()
    assert req.spec == SearchSpec(1, "units", True, True)
    _run(rig)
    assert rig.hits() == _expected(zoo, "units", 1, attr_names=True, attr_values=True)
    assert any(h.match == "attr_name" for h in rig.hits())


def test_stop_ends_the_task_at_once_and_fails_stopped_on_the_next_pass(
    qtbot: QtBot, rig: Rig, wide: Path
) -> None:
    """The user's stop: the job is cancelled (callbacks dropped), the task ends now, and
    ``failed(SEARCH_STOPPED)`` follows once, on the next event-loop pass; a second stop and
    later worker activity change nothing; the walk's lease is released."""
    file_id = rig.open_file(wide)
    rig.search.start(file_id, _q("zzz"))
    rig.worker.run_pending(max_jobs=1)  # the plan
    (req,) = rig.searches()
    rig.search.cancel()
    assert len(rig.tasks) == 0
    assert rig.worker.cancelled == [req.rid]
    assert rig.search.current() is None
    assert rig.ends() == []  # never inside cancel()
    rig.search.cancel()
    qtbot.waitUntil(lambda: bool(rig.failed), timeout=WAIT_MS)
    (failed,) = rig.failed
    assert (failed.search_id, failed.error) == (1, SEARCH_STOPPED)
    assert _run(rig) == 0
    assert rig.finished == []
    assert rig.worker.budget.used(READ_SCRATCH) == 0


def test_the_tasks_cancel_stops_the_search(qtbot: QtBot, rig: Rig, zoo: Path) -> None:
    file_id = rig.open_file(zoo)
    rig.search.start(file_id, _q("temp"))
    (task_id,) = rig.tasks._tasks
    rig.tasks.cancel(task_id)
    qtbot.waitUntil(lambda: bool(rig.failed), timeout=WAIT_MS)
    assert [f.error for f in rig.failed] == [SEARCH_STOPPED]
    assert _run(rig) == 0
    assert rig.finished == []


def test_a_newer_search_replaces_the_previous_one_silently(
    qtbot: QtBot, rig: Rig, zoo: Path, wide: Path
) -> None:
    """One search at a time (cut 1.3 #1): a second ``start`` cancels the first without a
    signal; only the second's parts and reply arrive; a stop followed at once by a new search
    drops the stale stop's signal."""
    first = rig.open_file(wide)
    second = rig.open_file(zoo)
    a = rig.search.start(first, _q("zzz"))
    rig.worker.run_pending(max_jobs=1)
    b = rig.search.start(second, _q("temp"))
    assert (a, b) == (1, 2)
    assert rig.worker.cancelled == [rig.searches()[0].rid]
    assert len(rig.tasks) == 1
    _run(rig)
    assert [d.search_id for d in rig.finished] == [2]
    assert rig.failed == []
    assert rig.hits() == _expected(zoo, "temp", 2)
    rig.search.start(second, _q("temp"))
    rig.search.cancel()
    c = rig.search.start(second, _q("temp"))
    _run(rig)
    qtbot.wait(10)
    assert [d.search_id for d in rig.finished] == [2, c]
    assert rig.failed == []


@pytest.mark.parametrize("event", ["closed", "refreshed", "changed", "gone"])
def test_file_events_fail_the_search_with_the_51_texts(
    rig: Rig, wide: Path, zoo: Path, event: str
) -> None:
    """3.3 #7: the file of a running search closed, refreshed, changed or gone: the job is
    cancelled and ``failed`` comes at once with 5.1's text (the kinds the pane switches on);
    nothing follows. An event of another file changes nothing."""
    file_id = rig.open_file(wide)
    other = rig.open_file(zoo)
    rig.search.start(file_id, _q("zzz"))
    rig.worker.run_pending(max_jobs=1)
    rig.browse.set_file_state(other, "changed")
    assert rig.failed == []
    if event == "closed":
        rig.browse.close_file(file_id)
        expected = closed_error("wide_group.h5")
    elif event == "refreshed":
        rig.browse.refresh_file(file_id)
        expected = changed_error("wide_group.h5", "FileRefreshedError")
    else:
        rig.browse.set_file_state(file_id, cast("Any", event))
        kind = "FileGoneError" if event == "gone" else "FileChangedError"
        expected = changed_error("wide_group.h5", kind)
    (failed,) = rig.failed
    assert failed.search_id == 1
    assert (failed.error.kind, failed.error.user_message) == (
        expected.kind,
        expected.user_message,
    )
    assert len(rig.tasks) == 0
    assert _run(rig) == 0
    assert rig.finished == []


@pytest.mark.parametrize("closed", [True, False])
def test_a_cancelled_reply_nobody_asked_for_is_the_files_event(
    rig: Rig, wide: Path, closed: bool
) -> None:
    """The worker closed the file under the search (``CLOSE_FILE`` of a close, or of a refresh
    that has not answered yet): its ``Cancelled`` is the closed text when the file is gone from
    the browse service, else the changed text (``FileRefreshedError``)."""
    file_id = rig.open_file(wide)
    rig.search.start(file_id, _q("zzz"))
    rig.worker.run_pending(max_jobs=1)
    opened = rig.browse.file_info(file_id)
    assert opened is not None
    if closed:  # gone from the browse service, its signal not delivered yet
        handle = rig.browse._files.pop(file_id).handle
        if handle is not None:
            handle.close()
    rig.worker.close_file(opened.path)
    (failed,) = rig.failed
    expected = (
        closed_error("wide_group.h5")
        if closed
        else changed_error("wide_group.h5", "FileRefreshedError")
    )
    assert (failed.error.kind, failed.error.user_message) == (
        expected.kind,
        expected.user_message,
    )


def test_the_workers_file_changed_error_is_the_changed_text(rig: Rig, wide: Path) -> None:
    """A file replaced between steps ends the job with ``FileChangedError`` (3.7): the pane
    gets 5.1's changed text, the worker's detail kept."""
    file_id = rig.open_file(wide)
    rig.worker.fail(WOp.SEARCH, FileChangedError(str(wide), detail="replaced"), after_steps=1)
    rig.search.start(file_id, _q("zzz"))
    _run(rig)
    (failed,) = rig.failed
    assert failed.error.kind == "FileChangedError"
    assert failed.error.user_message == changed_error("wide_group.h5").user_message
    assert failed.error.detail


def test_worker_restarted_and_crashed_fail_and_are_never_resubmitted(rig: Rig, wide: Path) -> None:
    """``WORKER_RESTARTED`` and ``WorkerCrashed`` fail the search with the client's error; it is
    never submitted again (M4 3.7)."""
    file_id = rig.open_file(wide)
    rig.search.start(file_id, _q("zzz"))
    rig.worker.run_pending(max_jobs=1)
    rig.worker.restart()
    (failed,) = rig.failed
    assert failed.error == WORKER_RESTARTED
    assert len(rig.searches()) == 1
    assert len(rig.tasks) == 0
    rig.worker.crash_on(WOp.SEARCH, after_steps=1)
    rig.search.start(file_id, _q("zzz"))
    _run(rig)
    assert [f.error.kind for f in rig.failed] == ["WorkerRestarted", "WorkerCrashed"]
    assert len(rig.searches()) == 2
    assert _run(rig) == 0


def test_unavailable_worker_and_unopened_file_fail_on_the_next_pass(
    qtbot: QtBot, rig: Rig, zoo: Path
) -> None:
    """M2's record: a worker that is unavailable at start fails the search with
    ``WorkerUnavailable`` (nothing submitted); a file that is not open fails it closed; both on
    the next event-loop pass, without a task."""
    file_id = rig.open_file(zoo)
    rig.worker.state = "unavailable"
    assert not rig.search.available()
    sid = rig.search.start(file_id, _q("temp"))
    assert rig.failed == []
    assert len(rig.tasks) == 0
    assert rig.search.current() is None
    qtbot.waitUntil(lambda: bool(rig.failed), timeout=WAIT_MS)
    (failed,) = rig.failed
    assert (failed.search_id, failed.error.kind) == (sid, "WorkerUnavailable")
    assert rig.searches() == []
    rig.worker.state = "ready"
    missing = rig.search.start(99, _q("temp"))
    qtbot.waitUntil(lambda: len(rig.failed) == 2, timeout=WAIT_MS)
    assert (rig.failed[1].search_id, rig.failed[1].error.kind) == (missing, "FileClosedError")
    assert rig.searches() == []


def test_shutdown_during_a_search_emits_nothing_more(qtbot: QtBot, rig: Rig, wide: Path) -> None:
    file_id = rig.open_file(wide)
    rig.search.start(file_id, _q("zzz"))
    rig.worker.run_pending(max_jobs=1)
    rig.search.cancel()  # its deferred signal must not come after the shutdown either
    rig.search.shutdown()
    rig.search.shutdown()
    assert len(rig.tasks) == 0
    qtbot.wait(20)
    assert _run(rig) == 0
    assert rig.ends() == []
    assert rig.search.start(file_id, _q("zzz")) == 2  # an id, but nothing runs
    assert len(rig.searches()) == 1


def test_a_slot_may_start_the_next_search(rig: Rig, zoo: Path) -> None:
    """Re-entrancy: a search started from the ``finished`` slot of the previous one runs."""
    file_id = rig.open_file(zoo)

    def again(done: object) -> None:
        if isinstance(done, SearchDone) and done.search_id == 1:
            rig.search.start(file_id, _q("lat"))

    rig.search.finished.connect(again)
    rig.search.start(file_id, _q("temp"))
    _run(rig)
    assert [d.search_id for d in rig.finished] == [1, 2]


# ---------------------------------------------------------------------------------- real worker
@pytest.fixture
def real(make: Callable[..., Rig], qtbot: QtBot) -> Iterator[Rig]:
    client = WorkerClient(MemoryBudget(512 * MiB))
    client.start()
    qtbot.waitUntil(lambda: client.state == "ready", timeout=WAIT_MS)
    rig = make(client)
    try:
        yield rig
    finally:
        pid = client.pid
        if pid is not None and hasattr(signal, "SIGCONT"):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGCONT)
        rig.search.shutdown()
        client.close()


def test_with_the_real_worker_searches_equal_the_in_process_search(
    qtbot: QtBot, real: Rig, zoo: Path, wide: Path
) -> None:
    """Thread mode (8.1.2): zoo.h5 "temp" and wide_group.h5 "c00" (10,000 results,
    ``"results"``) through ``WorkerClient`` and the spawned child equal the in-process search;
    every record is plain."""
    file_id = real.open_file(zoo)
    real.search.start(file_id, _q("temp"))
    qtbot.waitUntil(lambda: bool(real.ends()), timeout=WAIT_MS)
    assert real.failed == []
    assert real.hits() == _expected(zoo, "temp", 1)
    wide_id = real.open_file(wide)
    real.search.start(wide_id, _q("c00"))
    qtbot.waitUntil(lambda: len(real.ends()) == 2, timeout=WAIT_MS)
    assert real.failed == []
    done = real.finished[-1]
    assert done.stopped == "results"
    found = [h for p in real.parts if p.search_id == 2 for h in p.hits] + list(done.hits)
    assert found == _expected(wide, "c00", 2)
    assert len(found) == 10_000


def test_with_the_real_worker_a_stop_and_a_close_end_the_search(
    qtbot: QtBot, real: Rig, wide: Path
) -> None:
    """A stop right after the start, and closing the file during a search: one ``failed``
    each (stopped, closed text) and nothing more, though the child goes on until its CANCEL."""
    file_id = real.open_file(wide)
    real.search.start(file_id, _q("zzz", attr_names=True))
    real.search.cancel()
    qtbot.waitUntil(lambda: bool(real.failed), timeout=WAIT_MS)
    assert [f.error for f in real.failed] == [SEARCH_STOPPED]
    real.search.start(file_id, _q("zzz", attr_names=True))
    real.browse.close_file(file_id)
    assert [f.error.kind for f in real.failed] == ["Cancelled", "FileClosedError"]
    qtbot.wait(300)
    assert real.finished == []
    assert real.parts == []
    assert len(real.failed) == 2


@FREEZE
def test_with_the_real_worker_a_restart_answers_worker_restarted_never_resent(
    qtbot: QtBot, real: Rig, wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.3 #7, M4 3.7: the client restarts the process while a search is in flight (the child
    frozen, as one long HDF5 call): the search fails with ``WorkerRestarted`` at once and is
    never sent to the new process."""
    client = real.worker
    assert isinstance(client, WorkerClient)
    file_id = real.open_file(wide)
    real.search.start(file_id, _q("zzz", attr_names=True))
    running = real.search._search
    assert running is not None
    rid = running.rid
    assert rid in client._callbacks
    qtbot.waitUntil(lambda: _sent(client, rid), timeout=WAIT_MS)
    pid = client.pid
    assert pid is not None
    os.kill(pid, signal.SIGSTOP)
    sends: list[int] = []
    real_send = wc._send_job

    def spy(shared: Any, request: WRequest) -> None:
        sends.append(request.rid)
        real_send(shared, request)

    monkeypatch.setattr(wc, "_send_job", spy)
    client.restart()
    (failed,) = real.failed
    assert failed.error == wc.WORKER_RESTARTED
    assert len(real.tasks) == 0
    qtbot.waitUntil(lambda: client.state == "ready" and client.pid != pid, timeout=WAIT_MS)
    qtbot.wait(100)
    assert rid not in sends
    assert real.finished == []


def _sent(client: WorkerClient, rid: int) -> bool:
    with client._shared.lock:
        return rid in client._shared.sent

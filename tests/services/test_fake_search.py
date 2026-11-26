"""The search fakes (``tests/fakes/search.py``, Milestone 5b contract 4.3.2, 3.7, 8.1.2).

* ``search_handler`` on ``FakeWorker``: ``SEARCH`` as the child runs it (the same hits and
  counters as the in-process search, plain parts, a cancel or a closed file releasing the
  walk's lease, a wrong spec refused as the worker refuses it).
* ``FakeSearch``: a ``SearchPort`` whose behaviour matches ``SearchService``'s where the UI can
  see it (scripted parts then one end, a real search of a ``FakeBrowse`` file, the stop on the
  next tick, a newer search replacing the previous one silently, the worker unavailable,
  crashed or restarted, file events with the service's texts, paused delivery, shutdown).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import search as search_fakes
from tests.fakes.browse import FakeBrowse
from tests.fakes.search import FakeSearch
from tests.fakes.worker import STEP_CANCELLED, WORKER_CRASHED, WORKER_RESTARTED, FakeWorker
from tests.services.plain import assert_plain
from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import CorruptFileError
from tinyh5.core.util import MiB
from tinyh5.services.ports import SearchPort
from tinyh5.services.requests import Priority
from tinyh5.services.search_service import SEARCH_STOPPED, changed_error, closed_error
from tinyh5.services.search_types import (
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    SearchSpec,
)
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

pytestmark = pytest.mark.gui

WAIT_MS = 10_000


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def wide(fixtures: FixtureStore) -> Path:
    return fixtures.path("wide_group", "wide_group.h5")


def _q(text: str, **kw: bool) -> SearchQuery:
    return SearchQuery.parse(text, **kw)


# ---------------------------------------------------------------------------------- the handler
@pytest.fixture
def worker(qtbot: QtBot) -> Iterator[FakeWorker]:
    del qtbot
    fake = FakeWorker(MemoryBudget(256 * MiB), step_jobs=search_fakes.handlers())
    yield fake
    fake.close()
    assert fake.budget.used(READ_SCRATCH) == 0


def _submit(
    worker: FakeWorker,
    path: Path,
    spec: object,
    got: list[WReply],
    progress: list[WProgress] | None = None,
) -> int:
    return worker.submit(
        WOp.SEARCH,
        file_path=str(path),
        file_key=(0, 0, 0, 0),
        spec=spec,
        priority=Priority.METADATA,
        on_reply=got.append,
        on_progress=None if progress is None else progress.append,
    )


@pytest.mark.parametrize(
    ("fixture", "text", "names"),
    [("zoo", "temp", False), ("zoo", "units", True), ("wide_group", "c00", False)],
)
def test_the_handler_equals_the_in_process_search(
    worker: FakeWorker, fixtures: FixtureStore, fixture: str, text: str, names: bool
) -> None:
    path = fixtures.path(fixture, f"{fixture}.h5")
    spec = SearchSpec(3, text, names, False)
    got: list[WReply] = []
    progress: list[WProgress] = []
    rid = _submit(worker, path, spec, got, progress)
    worker.run_pending()
    (reply,) = got
    assert reply.rid == rid
    done = reply.value
    assert isinstance(done, SearchDone), reply.error
    parts = [p.value for p in progress]
    assert all(isinstance(p, SearchPart) for p in parts)
    for message in (*progress, reply):
        assert_plain(message, max_items=None)
    found = [h for p in parts if isinstance(p, SearchPart) for h in p.hits] + list(done.hits)
    expected = search_fakes.run_search(path, spec)
    assert found == expected.hits()
    assert (done.links, done.groups, done.stopped) == (
        expected.done.links,
        expected.done.groups,
        expected.done.stopped,
    )


def test_run_search_collects_parts_when_others_wait(wide: Path) -> None:
    """``run_search`` with ``others_waiting`` true ends steps by rule (b): parts arrive, and the
    hits are the same as one uninterrupted run's."""
    spec = SearchSpec(1, "c001", False, False)
    split = search_fakes.run_search(wide, spec, others_waiting=lambda: True)
    whole = search_fakes.run_search(wide, spec)
    assert split.hits() == whole.hits()
    assert split.done.links == whole.done.links == 21_096


def test_the_handler_releases_the_walk_on_cancel_and_close(worker: FakeWorker, wide: Path) -> None:
    """A cancel between steps closes the generator (its ``finally`` releases the lease); a
    ``close_file`` ends a live search ``Cancelled``; a wrong spec is refused as the worker
    refuses it."""
    got: list[WReply] = []
    rid = _submit(worker, wide, SearchSpec(1, "zzz", False, False), got)
    worker.run_pending(max_jobs=1)  # the plan
    assert worker.budget.used(READ_SCRATCH) > 0
    worker.cancel(rid)
    assert worker.budget.used(READ_SCRATCH) == 0
    assert got == []
    again = _submit(worker, wide, SearchSpec(2, "zzz", False, False), got)
    worker.run_pending(max_jobs=1)
    worker.close_file(str(wide))
    assert [(r.rid, r.error) for r in got] == [(again, STEP_CANCELLED)]
    assert worker.budget.used(READ_SCRATCH) == 0
    _submit(worker, wide, "not a spec", got)
    worker.run_pending()
    assert got[-1].error is not None
    assert got[-1].error.kind == "ValueError"


# ---------------------------------------------------------------------------------- FakeSearch
class Seen:
    def __init__(self, fake: FakeSearch) -> None:
        self.parts: list[SearchPart] = []
        self.finished: list[SearchDone] = []
        self.failed: list[SearchFailed] = []
        fake.partReady.connect(functools.partial(self._add, self.parts))
        fake.finished.connect(functools.partial(self._add, self.finished))
        fake.failed.connect(functools.partial(self._add, self.failed))

    @staticmethod
    def _add(into: list[Any], value: object) -> None:
        assert_plain(value, max_items=None)
        into.append(value)

    def ends(self) -> int:
        return len(self.finished) + len(self.failed)


@pytest.fixture
def make_fake(qapp: Any) -> Iterator[Callable[..., FakeSearch]]:
    del qapp
    made: list[FakeSearch] = []

    def factory(**kw: Any) -> FakeSearch:
        fake = FakeSearch(**kw)
        made.append(fake)
        return fake

    yield factory
    for fake in made:
        fake.shutdown()
        fake.deleteLater()


def _hit(path: str) -> SearchHit:
    return SearchHit(path, 2, "name")


def test_fake_search_is_a_port_and_plays_a_script(make_fake: Callable[..., FakeSearch]) -> None:
    """Scripted parts (counters growing) then ``finished`` with the reply's hits, one item per
    synchronous delivery; ids grow; ``current`` names the running search."""
    fake = make_fake(delay_ms=None, paused=True)
    port: SearchPort = fake
    seen = Seen(fake)
    fake.script([_hit("/a")], [_hit("/b"), _hit("/c")], done_hits=[_hit("/d")], errors=2,
                error_samples=[("/x", "damaged")], stopped="results")  # fmt: skip
    sid = port.start(4, _q("a"))
    assert sid == 1
    assert port.current() == (1, 4)
    assert fake.pending == 3
    assert fake.deliver(1) == 1
    assert [p.hits for p in seen.parts] == [(_hit("/a"),)]
    fake.deliver()
    assert [(p.links, p.groups) for p in seen.parts] == [(100, 1), (200, 2)]
    (done,) = seen.finished
    assert (done.search_id, done.hits, done.errors, done.stopped) == (
        1,
        (_hit("/d"),),
        2,
        "results",
    )
    assert done.error_samples == (("/x", "damaged"),)
    assert port.current() is None
    assert [r.op for r in fake.calls()] == ["start"]
    assert fake.calls("start")[0].query == _q("a")


def test_fake_search_stop_replace_and_failures(
    qtbot: QtBot, make_fake: Callable[..., FakeSearch]
) -> None:
    fake = make_fake()
    seen = Seen(fake)
    fake.script([_hit("/a")], [_hit("/b")])
    fake.start(1, _q("a"))
    fake.cancel()
    assert fake.current() is None
    fake.cancel()  # a second stop changes nothing
    assert seen.ends() == 0  # on the next tick, as the service
    qtbot.waitUntil(lambda: seen.ends() == 1, timeout=WAIT_MS)
    assert [(f.search_id, f.error) for f in seen.failed] == [(1, SEARCH_STOPPED)]
    assert seen.parts == []
    # a newer search drops the previous one silently
    fake.script([_hit("/old")])
    fake.script(done_hits=[_hit("/new")])
    fake.start(1, _q("a"))
    second = fake.start(1, _q("b"))
    qtbot.waitUntil(lambda: seen.ends() == 2, timeout=WAIT_MS)
    assert [d.search_id for d in seen.finished] == [second]
    assert [h.path for h in seen.finished[0].hits] == ["/new"]
    assert seen.parts == []
    # an injected error instead of the reply, after the parts
    fake.script([_hit("/p")], error=CorruptFileError("/f.h5", where="/g"))
    fake.start(1, _q("c"))
    qtbot.waitUntil(lambda: seen.ends() == 3, timeout=WAIT_MS)
    assert [p.hits for p in seen.parts] == [(_hit("/p"),)]
    assert seen.failed[-1].error.kind == "CorruptFileError"
    # the worker unavailable, crashed, restarted
    fake.set_available(False)
    assert not fake.available()
    fake.start(1, _q("d"))
    qtbot.waitUntil(lambda: seen.ends() == 4, timeout=WAIT_MS)
    assert seen.failed[-1].error.kind == "WorkerUnavailable"
    fake.set_available(True)
    fake.paused = True
    fake.script([_hit("/q")])
    fake.start(1, _q("e"))
    fake.crash_worker()
    assert seen.failed[-1].error == WORKER_CRASHED
    fake.script([_hit("/q")])
    fake.start(1, _q("f"))
    fake.restart_worker()
    assert seen.failed[-1].error == WORKER_RESTARTED
    assert fake.deliver() == 0


def test_fake_search_runs_a_real_search_of_a_browse_file(
    qtbot: QtBot, make_fake: Callable[..., FakeSearch], zoo: Path, wide: Path
) -> None:
    """Without a script the fake searches the file the browse port names (one part per step):
    the in-process search's hits; the browse port's file events end it with the service's
    texts."""
    browse = FakeBrowse(MemoryBudget(512 * MiB), delay_ms=None)
    try:
        fake = make_fake(browse=browse)
        seen = Seen(fake)
        file_id = browse.open_file(str(zoo))
        fake.start(file_id, _q("temp"))
        qtbot.waitUntil(lambda: seen.ends() == 1, timeout=WAIT_MS)
        expected = search_fakes.run_search(zoo, SearchSpec(1, "temp", False, False))
        found = [h for p in seen.parts for h in p.hits] + list(seen.finished[0].hits)
        assert found == expected.hits()
        wide_id = browse.open_file(str(wide))
        for event, error in (
            ("closed", closed_error("wide_group.h5")),
            ("refreshed", changed_error("wide_group.h5", "FileRefreshedError")),
            ("gone", changed_error("wide_group.h5", "FileGoneError")),
        ):
            fake.paused = True
            fake.start(wide_id, _q("zzz"))
            if event == "closed":
                browse.close_file(wide_id)
            elif event == "refreshed":
                browse.refresh_file(wide_id)
            else:
                browse.set_file_state(wide_id, "gone")
            failure = seen.failed[-1]
            assert (failure.error.kind, failure.error.user_message) == (
                error.kind,
                error.user_message,
            )
            fake.paused = False
            if event == "closed":
                wide_id = browse.open_file(str(wide))
        assert fake.budget.used() == 0
    finally:
        browse.close()


def test_fake_search_shutdown_ends_everything(
    qtbot: QtBot, make_fake: Callable[..., FakeSearch]
) -> None:
    fake = make_fake()
    seen = Seen(fake)
    fake.script([_hit("/a")], [_hit("/b")])
    fake.start(1, _q("a"))
    fake.shutdown()
    qtbot.wait(20)
    assert seen.ends() == 0
    assert seen.parts == []
    assert fake.start(1, _q("b")) == 2
    qtbot.wait(20)
    assert seen.ends() == 0
    assert [r.op for r in fake.calls()] == ["start", "shutdown", "start"]

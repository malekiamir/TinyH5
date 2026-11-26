"""Gate 2 (a) of the Milestone 5b contract (section 9): ``FakeSearch`` and ``SearchService`` are
assignable to ``SearchPort`` under mypy.

The check is made by mypy itself, not only by the whole-tree run: :func:`test_mypy_checks_the_ports`
runs mypy (the project's configuration, a fresh cache under ``tmp_path``) on this file and on a
negative-control module written next to it. This file holds the positive assignments (the
annotated assignments in :func:`_typed_wiring`); the negative module holds doubles that must
*not* be assignable (a missing member, a wrong parameter type, a wrong return type, no signals)
and ``reveal_type`` probes that prove the names resolved to the real classes, so a missing
import (``Any``) cannot make the positives pass vacuously.

Beyond the contract's two assignments, the consumer's side is checked too (rule 76: wave 2's
W2-C pane was written against local Protocols): both ports are assignable to
``ui.search.controller.SearchPortLike``, ``services.settings.Settings`` to its
``SettingsLike``, and ``SearchController`` accepts the real service and the fake as built by
the window (W3-A). At run time both implementations keep ``SearchPort``'s promises the pane
relies on: a stop is reported on a later event-loop pass with kind ``"Cancelled"``, a newer
search ends the older one silently, a closed file fails the search with 5.1's text, an
unavailable worker fails a start on a later pass, and the hits of a finished search equal the
in-process oracle (``tests.fakes.search.run_search``).
"""

from __future__ import annotations

import functools
import inspect
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes import search as search_fakes
from tests.fakes.browse import FakeBrowse
from tests.fakes.search import FakeSearch
from tests.fakes.worker import FakeWorker
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.ports import BrowsePort, SearchPort, WorkerPort
from tinyh5.services.search_service import SEARCH_STOPPED, SearchService, closed_error
from tinyh5.services.search_types import (
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    SearchSpec,
)
from tinyh5.services.settings import Settings
from tinyh5.services.tasks import TaskRegistry
from tinyh5.ui.search.controller import SearchController, SearchPortLike, SettingsLike
from tinyh5.ui.search.model import SearchResultsModel
from tinyh5.ui.theme.icons import IconSet

pytestmark = pytest.mark.gui

REPO: Path = Path(__file__).resolve().parents[2]
WAIT_MS = 30_000
#: mypy, cold (a fresh cache): 2.6-2.7 s on the development machine.
MYPY_TIMEOUT_S = 300


# ---------------------------------------------------------------------------------- positives
def _typed_wiring(
    service: SearchService,
    fake: FakeSearch,
    settings: Settings,
    model: SearchResultsModel,
    file_of_selection: Callable[[], tuple[int, str] | None],
) -> tuple[SearchController, SearchController]:
    """The assignments mypy must accept (gate 2 (a)) and the controller as W3-A builds it."""
    port: SearchPort = service
    fake_port: SearchPort = fake
    like: SearchPortLike = service
    fake_like: SearchPortLike = fake
    options: SettingsLike = settings
    for p in (port, fake_port):
        assert p.current() is None
    del like, fake_like, options
    real = SearchController(service, model, file_of_selection, settings)
    double = SearchController(fake, model, file_of_selection, settings)
    return real, double


# ---------------------------------------------------------------------------------- negatives
#: The negative-control module: every line marked ``# expect`` must hold exactly one mypy error
#: of that code; nothing else may be reported in it except the ``reveal_type`` notes.
NEGATIVE = textwrap.dedent(
    """\
    from __future__ import annotations

    from tests.fakes.search import FakeSearch
    from tinyh5.services.ports import SearchPort
    from tinyh5.services.search_service import SearchService
    from tinyh5.services.search_types import SearchQuery
    from tinyh5.services.settings import Settings
    from tinyh5.ui.search.controller import SearchPortLike


    class NoAvailable:
        def start(self, file_id: int, query: SearchQuery) -> int:
            return file_id

        def cancel(self) -> None:
            pass

        def current(self) -> tuple[int, int] | None:
            return None


    class WrongStart(NoAvailable):
        def start(self, file_id: str, query: SearchQuery) -> int:  # type: ignore[override]
            return len(file_id)

        def available(self) -> bool:
            return True


    class WrongCurrent(NoAvailable):
        def current(self) -> tuple[int, int, int] | None:  # type: ignore[override]
            return None

        def available(self) -> bool:
            return True


    class NoSignals(NoAvailable):
        def available(self) -> bool:
            return True


    def negatives(settings: Settings) -> None:
        a: SearchPort = NoAvailable()  # expect: assignment
        b: SearchPort = WrongStart()  # expect: assignment
        c: SearchPort = WrongCurrent()  # expect: assignment
        d: SearchPort = settings  # expect: assignment
        e: SearchPortLike = NoSignals()  # expect: assignment
        f: SearchPort = NoSignals()  # a SearchPort carries no signal members (4.3.2)
        del a, b, c, d, e, f


    def probes(service: SearchService, fake: FakeSearch) -> None:
        reveal_type(service)  # reveal: tinyh5.services.search_service.SearchService
        reveal_type(fake)  # reveal: tests.fakes.search.FakeSearch
        reveal_type(service.start)  # reveal: START
        reveal_type(fake.start)  # reveal: START
        reveal_type(service.partReady)  # reveal: PySide6.QtCore.SignalInstance
        reveal_type(fake.failed)  # reveal: PySide6.QtCore.SignalInstance
    """
)

#: Long ``# reveal:`` expectations by name.
REVEALS = {
    "START": (
        "def (file_id: builtins.int, query: tinyh5.services.search_types.SearchQuery)"
        " -> builtins.int"
    ),
}

_LINE = re.compile(r"^(?P<file>.+?):(?P<line>\d+): (?P<sev>error|note): (?P<msg>.*)$")


@dataclass(frozen=True)
class MypyLine:
    file: str
    line: int
    severity: str
    message: str


def _run_mypy(files: list[Path], cache: Path) -> tuple[int, list[MypyLine], str]:
    env = dict(os.environ)
    env["MallocLargeCache"] = "0"
    env.pop("MYPYPATH", None)
    cmd = [
        sys.executable,
        "-m",
        "mypy",
        "--config-file",
        str(REPO / "pyproject.toml"),
        "--cache-dir",
        str(cache),
        "--no-color-output",
        "--no-error-summary",
        "--show-absolute-path",
        *[str(f) for f in files],
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=MYPY_TIMEOUT_S, check=False
    )
    out = proc.stdout + proc.stderr
    lines = []
    for raw in out.splitlines():
        m = _LINE.match(raw)
        if m is not None:
            lines.append(
                MypyLine(os.path.realpath(m["file"]), int(m["line"]), m["sev"], m["msg"].strip())
            )
    return proc.returncode, lines, out


def test_mypy_checks_the_ports(tmp_path: Path) -> None:
    """mypy accepts this file's assignments (``SearchService`` and ``FakeSearch`` as
    ``SearchPort`` and as W2-C's ``SearchPortLike``, ``Settings`` as ``SettingsLike``, the
    controller built on both) and refuses every negative control, on the real classes."""
    negative = tmp_path / "m5b_g2a_negative.py"
    negative.write_text(NEGATIVE, encoding="utf-8")
    me = os.path.realpath(__file__)
    neg = os.path.realpath(negative)
    code, lines, out = _run_mypy([Path(me), negative], tmp_path / "mypy-cache")

    mine = [x for x in lines if x.file == me]
    assert not mine, f"mypy refuses the positive assignments:\n{out}"
    for bad in ("import-not-found", "import-untyped", "no-redef", "attr-defined"):
        assert f"[{bad}]" not in out, f"mypy could not resolve a name ({bad}):\n{out}"

    text = NEGATIVE.splitlines()
    expected_errors = {
        i + 1: row.split("# expect:", 1)[1].strip()
        for i, row in enumerate(text)
        if "# expect:" in row
    }
    expected_reveals = {
        i + 1: REVEALS.get(tag, tag)
        for i, row in enumerate(text)
        if "# reveal:" in row
        for tag in [row.split("# reveal:", 1)[1].strip()]
    }
    errors = [x for x in lines if x.file == neg and x.severity == "error"]
    got_errors: dict[int, list[str]] = {}
    for x in errors:
        got_errors.setdefault(x.line, []).append(x.message)
    assert set(got_errors) == set(expected_errors), (
        f"negative controls: expected errors on lines {sorted(expected_errors)}, "
        f"got {sorted(got_errors)}:\n{out}"
    )
    for line, code_name in expected_errors.items():
        (message,) = got_errors[line]
        assert message.endswith(f"[{code_name}]"), (line, message)
        assert "Incompatible types in assignment" in message, (line, message)
    notes = {x.line: x.message for x in lines if x.file == neg and x.severity == "note"}
    for line, wanted in expected_reveals.items():
        got = notes.get(line, "").replace("builtins.", "")
        assert got == f'Revealed type is "{wanted.replace("builtins.", "")}"', (line, got, out)
    # the missing member is named (the protocol check, not a coincidental mismatch)
    missing = [x.message for x in lines if x.file == neg and x.severity == "note"]
    assert any(m.strip() == "available" for m in missing), out
    assert code == 1, out  # errors were found (in the negative module only)


def test_both_implementations_have_the_ports_members_with_its_signatures(
    qapp: Any, tmp_path: Path
) -> None:
    """At run time: every ``SearchPort`` method exists with the protocol's signature on both, the
    three signals are bound signals, and the controller connects to both."""
    del qapp
    settings = Settings(tmp_path / "settings.ini")
    worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs=search_fakes.handlers())
    browse = FakeBrowse(MemoryBudget(256 * MiB), delay_ms=None)
    tasks = TaskRegistry()
    service = SearchService(cast(WorkerPort, worker), cast(BrowsePort, browse), tasks)
    fake = FakeSearch(cast(BrowsePort, browse))
    model = SearchResultsModel(MemoryBudget(64 * MiB), IconSet())
    try:
        members = [n for n in vars(SearchPort) if not n.startswith("_")]
        assert sorted(members) == ["available", "cancel", "current", "start"]
        for name in members:
            want = inspect.signature(getattr(SearchPort, name))
            for impl in (SearchService, FakeSearch):
                got = inspect.signature(getattr(impl, name))
                assert list(got.parameters) == list(want.parameters), (impl, name, got)
                assert got.return_annotation == want.return_annotation, (impl, name, got)
                for p, q in zip(got.parameters.values(), want.parameters.values(), strict=True):
                    assert (p.kind, p.annotation) == (q.kind, q.annotation), (impl, name, p)
        for impl_obj in (service, fake):
            for signal in ("partReady", "finished", "failed"):
                assert type(getattr(impl_obj, signal)).__name__ == "SignalInstance"
        real, double = _typed_wiring(service, fake, settings, model, lambda: None)
        assert real.state().phase == "idle"
        assert double.state().phase == "idle"
        real.release()
        double.release()
    finally:
        service.shutdown()
        fake.shutdown()
        worker.close()
        browse.close()
        assert len(tasks) == 0
        for obj in (service, fake, tasks, model):
            obj.deleteLater()


# ---------------------------------------------------------------------------------- behaviour
@dataclass
class Port:
    """One ``SearchPort`` implementation with its recorder and its way of making progress."""

    name: str
    port: Any  # SearchService or FakeSearch
    browse: FakeBrowse
    advance: Callable[[], None]
    set_unavailable: Callable[[], None]
    parts: list[SearchPart] = field(default_factory=list)
    finished: list[SearchDone] = field(default_factory=list)
    failed: list[SearchFailed] = field(default_factory=list)

    def ends(self) -> list[SearchDone | SearchFailed]:
        return [*self.finished, *self.failed]

    def emitted(self) -> int:
        return len(self.parts) + len(self.finished) + len(self.failed)


def _record(into: list[Any], value: object) -> None:
    into.append(value)


@pytest.fixture(params=["service", "fake"])
def make_port(request: pytest.FixtureRequest, qapp: Any) -> Iterator[Callable[[], Port]]:
    del qapp
    made: list[tuple[Port, FakeWorker | None, TaskRegistry | None]] = []

    def factory() -> Port:
        browse = FakeBrowse(MemoryBudget(512 * MiB), delay_ms=None)
        if request.param == "service":
            worker = FakeWorker(MemoryBudget(256 * MiB), step_jobs=search_fakes.handlers())
            tasks = TaskRegistry()
            service = SearchService(cast(WorkerPort, worker), cast(BrowsePort, browse), tasks)

            def advance_service() -> None:
                worker.run_pending(1)

            def off_service() -> None:
                worker.state = "unavailable"

            port = Port("service", service, browse, advance_service, off_service)
            made.append((port, worker, tasks))
        else:
            fake = FakeSearch(cast(BrowsePort, browse))

            def advance_fake() -> None:
                pass  # the fake delivers on its own timer

            port = Port(
                "fake", fake, browse, advance_fake, functools.partial(fake.set_available, False)
            )
            made.append((port, None, None))
        port.port.partReady.connect(functools.partial(_record, port.parts))
        port.port.finished.connect(functools.partial(_record, port.finished))
        port.port.failed.connect(functools.partial(_record, port.failed))
        return port

    yield factory
    for port, worker, tasks in made:
        port.port.shutdown()
        if worker is not None:
            worker.close()
            assert worker.budget.used() == 0, worker.budget.snapshot()
        port.browse.close()
        if tasks is not None:
            assert len(tasks) == 0
            tasks.deleteLater()
        port.port.deleteLater()


def _run_until(qtbot: QtBot, port: Port, done: Callable[[], bool]) -> None:
    def step() -> bool:
        port.advance()
        return done()

    qtbot.waitUntil(step, timeout=WAIT_MS)


def _q(text: str) -> SearchQuery:
    return SearchQuery.parse(text)


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


def test_a_stop_is_reported_on_a_later_pass_as_cancelled(
    qtbot: QtBot, make_port: Callable[[], Port], zoo: Path
) -> None:
    """``cancel()``: nothing inside the call, ``current()`` is ``None`` at once, then exactly one
    ``failed`` with kind ``"Cancelled"`` (``SEARCH_STOPPED``) and nothing more."""
    p = make_port()
    file_id = p.browse.open_file(str(zoo))
    sid = p.port.start(file_id, _q("temp"))
    assert p.port.current() == (sid, file_id)
    before = p.emitted()
    p.port.cancel()
    assert p.emitted() == before, f"{p.name}: a signal inside cancel()"
    assert p.port.current() is None
    qtbot.waitUntil(lambda: len(p.failed) == 1, timeout=WAIT_MS)
    (stopped,) = p.failed
    assert (stopped.search_id, stopped.error) == (sid, SEARCH_STOPPED)
    assert stopped.error.kind == "Cancelled"
    for _ in range(20):  # nothing of the stopped search arrives afterwards
        p.advance()
        qtbot.wait(5)
    assert p.finished == []
    assert [x.search_id for x in p.ends()] == [sid]


def test_a_newer_search_ends_the_older_silently_and_finishes_like_the_oracle(
    qtbot: QtBot, make_port: Callable[[], Port], zoo: Path
) -> None:
    """Two starts in one pass: ids grow, the first never reports anything, the second finishes
    with the hits of the in-process search (both implementations run ``search_scan``)."""
    p = make_port()
    file_id = p.browse.open_file(str(zoo))
    first = p.port.start(file_id, _q("a"))
    second = p.port.start(file_id, _q("temp"))
    assert second > first
    assert p.port.current() == (second, file_id)
    _run_until(qtbot, p, lambda: bool(p.ends()))
    assert p.failed == []
    (done,) = p.finished
    assert done.search_id == second
    assert all(part.search_id == second for part in p.parts)
    hits: list[SearchHit] = [h for part in p.parts for h in part.hits]
    hits.extend(done.hits)
    oracle = search_fakes.run_search(zoo, SearchSpec(second, "temp", False, False)).hits()
    assert hits == oracle
    assert hits, "the oracle finds 'temp' in zoo.h5"
    assert p.port.current() is None


def test_a_closed_file_fails_the_search_with_the_51_text(
    qtbot: QtBot, make_port: Callable[[], Port], zoo: Path
) -> None:
    p = make_port()
    file_id = p.browse.open_file(str(zoo))
    sid = p.port.start(file_id, _q("a"))
    p.browse.close_file(file_id)
    qtbot.waitUntil(lambda: bool(p.ends()), timeout=WAIT_MS)
    for _ in range(10):
        p.advance()
        qtbot.wait(5)
    assert p.finished == []
    (failed,) = p.failed
    assert failed.search_id == sid
    assert failed.error == closed_error("zoo.h5")
    assert failed.error.user_message == "The search stopped because zoo.h5 was closed."
    assert p.port.current() is None


def test_an_unavailable_worker_fails_a_start_on_a_later_pass(
    qtbot: QtBot, make_port: Callable[[], Port], zoo: Path
) -> None:
    p = make_port()
    file_id = p.browse.open_file(str(zoo))
    p.set_unavailable()
    assert not p.port.available()
    sid = p.port.start(file_id, _q("a"))
    assert p.emitted() == 0, f"{p.name}: a signal inside start()"
    qtbot.waitUntil(lambda: bool(p.ends()), timeout=WAIT_MS)
    (failed,) = p.failed
    assert failed.search_id == sid
    assert failed.error.kind == "WorkerUnavailable"
    assert p.finished == []

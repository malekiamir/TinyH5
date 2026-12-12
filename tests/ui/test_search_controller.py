"""SearchController (Milestone 5b contract 4.4.1, 3.3 UI side, 5.1, 8.2): starting, the append
throttle (rule 70: rowsInserted only, at most one append per 100 ms), the end states and the
SearchFailed matrix, the UI's caps and lease, activation, file events, options, release.

The port is a local stub (``StubPort``, rule 76: W2-A's ``FakeSearch`` is a same-wave module);
the gate switches the cross tests to the real service.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tinyh5.core.budget import DECODED_STRINGS, MIN_TOTAL, READ_SCRATCH, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.search_types import (
    SEARCH_MAX_RESULTS,
    SEARCH_UI_APPEND_MS,
    SearchDone,
    SearchFailed,
    SearchHit,
    SearchPart,
    SearchQuery,
    StopReason,
    hit_bytes,
)
from tinyh5.services.settings import Settings
from tinyh5.services.types import Kind
from tinyh5.ui.search import controller as controller_mod
from tinyh5.ui.search.controller import (
    QUERY_TOO_LONG_TEXT,
    SearchController,
    SearchViewState,
)
from tinyh5.ui.search.model import ROW_SLOT_BYTES, SearchResultsModel

pytestmark = pytest.mark.gui

WAIT_MS = 5_000
FILE = (7, "zoo.h5")


class StubPort(QObject):
    """A ``SearchPort`` double: records starts and cancels; tests emit the updates."""

    partReady = Signal(object)  # noqa: N815
    finished = Signal(object)
    failed = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.starts: list[tuple[int, SearchQuery]] = []
        self.cancels = 0
        self.is_available = True
        self._next = 100
        self._current: tuple[int, int] | None = None
        #: called inside start() with the new id (an update emitted before start returns)
        self.during_start: Callable[[int], None] | None = None

    def start(self, file_id: int, query: SearchQuery) -> int:
        self._next += 1
        self.starts.append((file_id, query))
        self._current = (self._next, file_id)
        if self.during_start is not None:
            self.during_start(self._next)
        return self._next

    def cancel(self) -> None:
        self.cancels += 1
        self._current = None

    def current(self) -> tuple[int, int] | None:
        return self._current

    def available(self) -> bool:
        return self.is_available

    # -- helpers for the tests
    @property
    def sid(self) -> int:
        return self._next

    def part(self, hits: tuple[SearchHit, ...] = (), *, links: int = 0, sid: int | None = None,
             groups: int = 1, errors: int = 0, current: str = "/") -> None:  # fmt: skip
        self.partReady.emit(
            SearchPart(self.sid if sid is None else sid, hits, links, groups, 0, errors, current)
        )

    def done(
        self,
        hits: tuple[SearchHit, ...] = (),
        *,
        links: int = 10,
        groups: int = 2,
        errors: int = 0,
        samples: tuple[tuple[str, str], ...] = (),
        stopped: StopReason | None = None,
        elapsed_ms: float = 1_234.0,
        sid: int | None = None,
    ) -> None:
        self._current = None
        self.finished.emit(
            SearchDone(
                self.sid if sid is None else sid,
                hits,
                links,
                groups,
                0,
                errors,
                samples,
                stopped,
                elapsed_ms,
            )
        )

    def fail(self, error: ErrorInfo, *, sid: int | None = None) -> None:
        self._current = None
        self.failed.emit(SearchFailed(self.sid if sid is None else sid, error))


def hits(n: int, start: int = 0, *, prefix: str = "/g/d") -> tuple[SearchHit, ...]:
    return tuple(
        SearchHit(f"{prefix}{i:06d}", int(Kind.DATASET), "name") for i in range(start, start + n)
    )


class Rig:
    """Budget, model, stub port, settings and a controller with a parent."""

    def __init__(
        self,
        qtbot: QtBot,
        settings: Settings,
        *,
        budget: MemoryBudget | None = None,
        clock: Callable[[], float] = time.perf_counter,  # the controller's own default
    ) -> None:
        self.qtbot = qtbot
        self.owner = QObject()
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.icons = _icons()
        self.model = SearchResultsModel(self.budget, self.icons, self.owner)
        self.port = StubPort(self.owner)
        self.settings = settings
        self.file: tuple[int, str] | None = FILE
        self.controller = SearchController(
            self.port, self.model, lambda: self.file, settings, self.owner, clock=clock
        )
        self.states: list[SearchViewState] = []
        self.controller.stateChanged.connect(self.states.append)
        self.inserts = 0
        self.resets = 0
        self.model.rowsInserted.connect(self._count_insert)
        self.model.modelReset.connect(self._count_reset)

    def _count_insert(self, *_args: object) -> None:
        self.inserts += 1

    def _count_reset(self) -> None:
        self.resets += 1

    def state(self) -> SearchViewState:
        """A call, not a property: mypy would keep a narrowed ``phase`` across actions."""
        return self.controller.state()

    def settle(self) -> None:
        """Wait until every received hit is appended (the throttle's timer has fired)."""
        self.qtbot.waitUntil(lambda: self.controller.pending() == 0, timeout=WAIT_MS)

    def close(self) -> None:
        self.controller.release()
        shiboken6.delete(self.owner)


_ICONS: list[Any] = []


def _icons() -> Any:
    from tinyh5.ui.theme.icons import IconSet

    if not _ICONS:
        _ICONS.append(IconSet())
    return _ICONS[0]


@pytest.fixture
def rig(qtbot: QtBot, qapp: QApplication, settings: Settings) -> Iterator[Rig]:
    r = Rig(qtbot, settings)
    yield r
    r.close()


# ---------------------------------------------------------------------------------- starting
def test_initial_state_is_ready(rig: Rig) -> None:
    s = rig.state()
    assert (s.phase, s.query, s.matches, s.has_file, s.notice, s.field_error) == (
        "idle", "", 0, True, None, None,
    )  # fmt: skip
    assert rig.port.starts == []


def test_search_starts_on_the_file_of_the_selection(rig: Rig, settings: Settings) -> None:
    settings.set_search_attr_names(True)
    rig.controller.search("  temp  ")
    assert len(rig.port.starts) == 1
    file_id, query = rig.port.starts[0]
    assert file_id == FILE[0]
    assert (query.text, query.folded, query.attr_names, query.attr_values) == (
        "temp", "temp", True, False,
    )  # fmt: skip
    s = rig.state()
    assert (s.phase, s.query, s.file_name, s.file_id, s.attributes) == (
        "running", "temp", "zoo.h5", 7, True,
    )  # fmt: skip
    assert rig.states[-1] == s
    assert rig.model.query() == query
    assert rig.controller.query() == query
    assert rig.controller.results_file() == 7


def test_an_empty_query_does_nothing(rig: Rig) -> None:
    rig.controller.search("   ")
    rig.controller.search("")
    assert rig.port.starts == []
    assert rig.states == []


def test_a_query_over_256_characters_is_refused_inline(rig: Rig) -> None:
    rig.controller.search("a" * 256)
    assert len(rig.port.starts) == 1
    rig.controller.search("b" * 257)
    assert len(rig.port.starts) == 1  # the running search goes on
    s = rig.state()
    assert s.field_error == QUERY_TOO_LONG_TEXT == "A search can be at most 256 characters long."
    assert s.phase == "running"
    assert rig.port.cancels == 0
    rig.controller.search("c")  # a valid search clears the message
    assert rig.state().field_error is None


def test_no_file_open(rig: Rig) -> None:
    rig.file = None
    rig.controller.search("x")
    assert rig.port.starts == []
    s = rig.state()
    assert (s.phase, s.has_file) == ("idle", False)
    rig.file = FILE
    rig.controller.refresh_availability()
    assert rig.state().has_file


def test_worker_unavailable_at_start(rig: Rig) -> None:
    rig.port.is_available = False
    rig.controller.search("x")
    assert rig.port.starts == []
    assert rig.state().phase == "unavailable"
    rig.controller.refresh_availability()
    assert rig.state().phase == "unavailable"
    rig.port.is_available = True
    rig.controller.refresh_availability()
    assert rig.state().phase == "idle"


def test_return_while_running_restarts(rig: Rig) -> None:
    rig.controller.search("a")
    first = rig.port.sid
    rig.port.part(hits(3))
    rig.settle()
    assert rig.model.rowCount() == 3
    rig.controller.search("a")
    assert rig.port.cancels == 1
    assert len(rig.port.starts) == 2
    assert rig.model.rowCount() == 0
    assert rig.model.nbytes == 0
    rig.port.part(hits(5), sid=first)  # the old search: ignored
    rig.port.done(hits(2), sid=first)
    assert rig.state().phase == "running"
    assert rig.controller.pending() == 0
    rig.port.part(hits(4))
    rig.settle()
    assert rig.model.rowCount() == 4


def test_updates_emitted_inside_start_are_sorted_by_id(rig: Rig) -> None:
    rig.port.during_start = lambda sid: rig.port.fail(
        plain_error("WorkerUnavailable", "The background worker stopped."), sid=sid
    )
    rig.controller.search("x")
    assert rig.state().phase == "unavailable"
    rig.port.during_start = lambda sid: rig.port.part(hits(1), sid=sid - 1)  # an old id
    rig.controller.search("y")
    assert rig.state().phase == "running"
    assert rig.controller.pending() == 0


@pytest.mark.allow_logged_errors
def test_a_port_that_raises_on_start_fails_the_search(rig: Rig) -> None:
    def boom(_sid: int) -> None:
        raise RuntimeError("no")

    rig.port.during_start = boom
    rig.controller.search("x")
    s = rig.state()
    assert s.phase == "failed"
    assert s.error is not None
    assert s.error.internal


# ---------------------------------------------------------------------------------- streaming
def test_parts_append_with_rows_inserted_and_grow_the_lease(rig: Rig) -> None:
    rig.controller.search("d")
    total = 0
    for k in range(3):
        batch = hits(10, 10 * k)
        rig.port.part(batch, links=100 * (k + 1))
        rig.settle()
        total += sum(hit_bytes(h) + ROW_SLOT_BYTES for h in batch)
        assert rig.model.nbytes == total
        assert rig.budget.used(DECODED_STRINGS) == total
    assert rig.model.rowCount() == 30
    assert rig.inserts == 3
    assert rig.resets == 1  # the search's own reset, before it started
    assert rig.state().links == 300
    assert [rig.model.hit(i).path for i in range(30)] == [h.path for h in hits(30)]


def test_first_part_is_appended_at_once(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part(hits(2))
    assert rig.model.rowCount() == 2  # no timer for the first append


def test_a_burst_of_50_parts_in_200_ms_gives_at_most_3_appends(
    rig: Rig, qapp: QApplication
) -> None:
    rig.controller.search("d")
    rig.inserts = 0
    rig.resets = 0
    emitted_states = len(rig.states)
    t0 = time.perf_counter()
    for i in range(50):
        due = t0 + i * 0.004
        while time.perf_counter() < due:
            qapp.processEvents()
        rig.port.part(hits(2, 2 * i), links=i)
    assert time.perf_counter() - t0 < 0.200 + SEARCH_UI_APPEND_MS / 1000.0
    rig.settle()
    assert rig.model.rowCount() == 100
    assert rig.inserts <= 3
    assert rig.resets == 0  # no modelReset during the search
    assert len(rig.states) - emitted_states <= 3
    assert rig.state().links == 49


def test_appends_are_at_least_100_ms_apart(
    qtbot: QtBot, qapp: QApplication, settings: Settings
) -> None:
    times: list[float] = []
    r = Rig(qtbot, settings)
    try:
        # perf_counter: Python 3.12's monotonic steps by 15.6 ms on Windows (a 100 ms gap then
        # reads 93.75 or 109.4 ms)
        r.model.rowsInserted.connect(lambda *_: times.append(time.perf_counter()))
        r.controller.search("d")
        t0 = time.perf_counter()
        i = 0
        while time.perf_counter() - t0 < 0.45:
            r.port.part(hits(1, i))
            i += 1
            qtbot.wait(3)
        r.settle()
        assert r.model.rowCount() == i
        gaps = [b - a for a, b in itertools.pairwise(times)]
        assert gaps
        assert min(gaps) >= (SEARCH_UI_APPEND_MS - 1) / 1000.0
    finally:
        r.close()


def test_counter_only_parts_refresh_the_state(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part((), links=500, groups=9, current="/deep/l1")
    rig.qtbot.waitUntil(lambda: rig.state().links == 500, timeout=WAIT_MS)
    assert (rig.state().groups, rig.state().current) == (9, "/deep/l1")


def test_matches_count_hits_waiting_for_their_append(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part(hits(1))
    rig.port.part(hits(4, 1))  # within 100 ms: waits
    assert rig.model.rowCount() == 1
    assert rig.controller.pending() == 4
    rig.port.done(hits(2, 5))
    s = rig.state()
    assert (s.phase, s.matches) == ("done", 7)
    rig.settle()
    assert rig.model.rowCount() == 7
    assert rig.state().matches == 7


# ---------------------------------------------------------------------------------- endings
def test_done_keeps_counters_samples_and_stop_reason(rig: Rig) -> None:
    rig.controller.search("d")
    samples = (("/bad", "Cannot read"),)
    rig.port.done(hits(3), links=21_096, groups=1_028, errors=1, samples=samples,
                  stopped="results", elapsed_ms=456.0)  # fmt: skip
    rig.settle()
    s = rig.state()
    assert (s.phase, s.matches, s.links, s.groups, s.errors) == ("done", 3, 21_096, 1_028, 1)
    assert (s.error_samples, s.stopped, s.elapsed_ms, s.current) == (samples, "results", 456.0, "")
    rig.port.part(hits(1))  # late: ignored
    assert rig.controller.pending() == 0


def test_stop_cancels_and_keeps_the_results(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part(hits(3))
    rig.port.part(hits(2, 3))  # waiting
    rig.controller.stop()
    assert rig.port.cancels == 1
    s = rig.state()
    assert (s.phase, s.notice, s.matches) == ("stopped", None, 5)
    rig.settle()
    assert rig.model.rowCount() == 5
    rig.port.done(hits(9, 10))  # after the stop: ignored
    assert rig.model.rowCount() == 5
    rig.controller.stop()  # not running: nothing
    assert rig.port.cancels == 1


def kind_error(kind: str) -> ErrorInfo:
    return plain_error(kind, f"{kind} happened.", hint="A hint.")


@pytest.mark.parametrize(
    ("kind", "phase", "notice", "kept"),
    [
        ("FileClosedError", "stopped", "closed", False),
        ("FileRefreshedError", "stopped", "changed", True),
        ("FileChangedError", "stopped", "changed", True),
        ("FileGoneError", "stopped", "changed", True),
        ("WorkerRestarted", "stopped", "restarted", True),
        ("Cancelled", "stopped", None, True),
        ("WorkerUnavailable", "unavailable", None, True),
        ("WorkerCrashed", "failed", None, True),
        ("CorruptFileError", "failed", None, True),
        ("NotHDF5Error", "failed", None, True),
    ],
)
def test_failure_matrix(rig: Rig, kind: str, phase: str, notice: str | None, kept: bool) -> None:
    rig.controller.search("d")
    rig.port.part(hits(4))
    rig.port.part(hits(2, 4))  # waiting for its append
    rig.port.fail(kind_error(kind))
    rig.settle()
    s = rig.state()
    assert (s.phase, s.notice) == (phase, notice)
    assert rig.model.rowCount() == (6 if kept else 0)
    if phase in ("failed", "unavailable"):
        assert s.error is not None
        assert s.error.kind == kind
    else:
        assert s.error is None
    if not kept:
        assert rig.model.nbytes == 0
        assert s.file_name == "zoo.h5"
    assert rig.port.cancels == 0  # the port ended it itself


def test_a_failure_of_another_search_is_ignored(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.fail(kind_error("WorkerCrashed"), sid=rig.port.sid - 1)
    assert rig.state().phase == "running"


def test_search_again_repeats_the_last_query(rig: Rig) -> None:
    rig.controller.search_again()  # nothing searched yet
    assert rig.port.starts == []
    rig.controller.search("abc")
    rig.port.fail(kind_error("WorkerRestarted"))
    rig.controller.search_again()
    assert [q.text for _f, q in rig.port.starts] == ["abc", "abc"]
    assert rig.state().phase == "running"
    assert rig.state().notice is None


# ---------------------------------------------------------------------------------- caps and lease
def test_a_refused_lease_stops_with_memory(
    qtbot: QtBot, qapp: QApplication, settings: Settings
) -> None:
    budget = MemoryBudget(MIN_TOTAL)
    r = Rig(qtbot, settings, budget=budget)
    try:
        r.controller.search("d")
        r.port.part(hits(2))
        assert r.model.rowCount() == 2
        hog = budget.reserve(READ_SCRATCH, budget.available(READ_SCRATCH, borrow=True), borrow=True)
        try:
            r.qtbot.wait(SEARCH_UI_APPEND_MS + 10)
            r.port.part(hits(3, 2))
            r.settle()
            s = r.state()
            assert (s.phase, s.stopped) == ("done", "memory")
            assert r.model.rowCount() == 2  # nothing of the refused batch
            assert r.port.cancels == 1
            assert s.elapsed_ms >= 0.0
        finally:
            hog.release()
    finally:
        r.close()
    assert budget.used(DECODED_STRINGS) == 0


def test_the_result_cap_of_the_ui(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part(hits(SEARCH_MAX_RESULTS - 5))
    rig.qtbot.wait(SEARCH_UI_APPEND_MS + 10)
    rig.port.part(hits(20, SEARCH_MAX_RESULTS))
    rig.settle()
    s = rig.state()
    assert rig.model.rowCount() == SEARCH_MAX_RESULTS
    assert (s.phase, s.stopped, s.matches) == ("done", "results", SEARCH_MAX_RESULTS)
    assert rig.port.cancels == 1


def test_the_byte_cap_of_the_ui(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = hits(10)
    cap = sum(hit_bytes(h) for h in batch[:6])
    monkeypatch.setattr(controller_mod, "SEARCH_RESULT_MAX_BYTES", cap)
    rig.controller.search("d")
    rig.port.part(batch)
    rig.settle()
    s = rig.state()
    assert rig.model.rowCount() == 6
    assert (s.phase, s.stopped) == ("done", "bytes")


def test_a_cap_at_the_final_append_marks_the_done_search(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(controller_mod, "SEARCH_RESULT_MAX_BYTES", 1)
    rig.controller.search("d")
    rig.port.done(hits(3))
    rig.settle()
    s = rig.state()
    assert (s.phase, s.stopped, s.matches) == ("done", "bytes", 0)
    assert rig.port.cancels == 0  # it had ended already


# ---------------------------------------------------------------------------------- activation etc.
def test_activate_emits_the_file_and_path(rig: Rig) -> None:
    seen: list[object] = []
    rig.controller.activated.connect(seen.append)
    rig.controller.activate(0)  # no results
    rig.controller.search("d")
    rig.port.part(hits(3))
    rig.controller.activate(2)
    rig.controller.activate(3)
    rig.controller.activate(-1)
    assert seen == [(7, "/g/d000002")]


def test_clear_drops_results_and_releases_the_lease(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part(hits(3))
    assert rig.budget.used(DECODED_STRINGS) > 0
    rig.controller.clear()
    assert rig.port.cancels == 1
    s = rig.state()
    assert (s.phase, s.query, s.matches, s.file_id) == ("idle", "", 0, None)
    assert rig.model.rowCount() == 0
    assert rig.budget.used(DECODED_STRINGS) == 0
    rig.port.part(hits(3))  # the cleared search: ignored
    assert rig.model.rowCount() == 0


def test_file_closed_while_searching_and_after(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port.part(hits(3))
    rig.controller.file_closed(99)  # another file
    assert rig.state().phase == "running"
    rig.controller.file_closed(FILE[0])
    s = rig.state()
    assert (s.phase, s.notice, s.file_name, s.matches) == ("stopped", "closed", "zoo.h5", 0)
    assert rig.port.cancels == 1
    rig.port.fail(kind_error("FileClosedError"))  # the service's own ending: ignored
    assert rig.state().notice == "closed"
    rig.controller.file_closed(FILE[0])
    assert rig.state().notice == "closed"
    # a finished search's results go with their file
    rig.controller.search("d")
    rig.port.done(hits(4))
    rig.settle()
    assert rig.model.rowCount() == 4
    rig.file = None
    rig.controller.file_closed(FILE[0])
    s = rig.state()
    assert (s.phase, s.matches, s.has_file, s.notice) == ("idle", 0, False, None)
    assert rig.budget.used(DECODED_STRINGS) == 0


def test_options_are_persisted(rig: Rig, settings: Settings) -> None:
    assert rig.controller.options() == (False, False)
    rig.controller.set_options(attr_names=True)
    assert (settings.search_attr_names(), settings.search_attr_values()) == (True, False)
    rig.controller.set_options(attr_values=True)
    assert rig.controller.options() == (True, True)
    rig.controller.search("x")
    query = rig.port.starts[-1][1]
    assert (query.attr_names, query.attr_values) == (True, True)


def test_release_cancels_disconnects_and_is_idempotent(
    qtbot: QtBot, qapp: QApplication, settings: Settings
) -> None:
    r = Rig(qtbot, settings)
    r.controller.search("d")
    r.port.part(hits(3))
    r.controller.release()
    assert r.port.cancels == 1
    assert r.budget.used(DECODED_STRINGS) == 0
    r.port.part(hits(3))  # disconnected
    assert r.model.rowCount() == 0
    r.controller.search("d")
    assert len(r.port.starts) == 1
    r.close()  # releases again


def test_a_hit_of_the_root_and_unusual_kinds_activate(rig: Rig) -> None:
    seen: list[object] = []
    rig.controller.activated.connect(seen.append)
    rig.controller.search("units")
    rig.port.part((SearchHit("/", int(Kind.GROUP), "attr_name", "units"),))
    rig.controller.activate(0)
    assert seen == [(7, "/")]


def test_release_after_the_port_is_gone(
    qtbot: QtBot, qapp: QApplication, settings: Settings
) -> None:
    """Shutdown order: the service may be deleted before the window releases the pane."""
    r = Rig(qtbot, settings)
    r.controller.search("d")
    r.port.part(hits(2))
    shiboken6.delete(r.port)
    r.controller.release()
    assert r.budget.used(DECODED_STRINGS) == 0
    r.close()


@pytest.mark.allow_logged_errors
def test_a_failing_file_of_selection_counts_as_no_file(rig: Rig) -> None:
    def broken() -> tuple[int, str] | None:
        raise RuntimeError("the window is gone")

    rig.controller._file_of_selection = broken
    rig.controller.search("x")
    assert rig.port.starts == []
    assert (rig.state().phase, rig.state().has_file) == ("idle", False)


def test_a_cancel_never_reaches_another_search_of_the_port(rig: Rig) -> None:
    rig.controller.search("d")
    rig.port._current = (rig.port.sid + 50, 3)  # the port runs someone else's search now
    rig.controller.stop()
    assert rig.port.cancels == 0
    assert rig.state().phase == "stopped"

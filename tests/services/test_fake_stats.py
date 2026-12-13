"""``FakeStats`` (Milestone 5a contract 4.3, 8.1.2): a structural ``StatsPort`` whose updates
follow the real service's states with real values (``plot_scan`` over the fixtures), in every
delivery mode, with failure, restart, crash, stop and generation handling."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import h5py
import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.stats import FakeStats
from tests.fakes.worker import FAKE_PID_FIRST
from tests.guard import allow_direct_reads
from tests.services.plain import assert_plain
from tinyh5.core import stats as st
from tinyh5.core.errors import CorruptFileError
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.requests import ViewKey
from tinyh5.services.stats_types import (
    NOT_NUMERIC_TEXT,
    STATS_VIEW,
    UNAVAILABLE_TEXT,
    StatsRequest,
    StatsUpdate,
)
from tinyh5.services.tasks import TaskRegistry

pytestmark = pytest.mark.gui

VIEW: ViewKey = STATS_VIEW
TABLE, SERIES_FILE, CONTIG = 1, 2, 3
VALUE = ColumnRef("/table", ("value",))
IDENT = ColumnRef("/table", ("id",))
NOTE = ColumnRef("/table", ("note",))
SERIES = ColumnRef("/series_1e9")


class StatsPortLike(Protocol):
    """Contract 4.3's ``StatsPort`` (``ports.py`` gains it in wave 2), with ``updated``."""

    @property
    def updated(self) -> Any: ...
    def bump(self, view: ViewKey) -> int: ...
    def request(self, request: StatsRequest) -> None: ...
    def stop(self, view: ViewKey) -> None: ...
    def cancel(self, view: ViewKey) -> None: ...
    def end_raise(self, view: ViewKey) -> None: ...
    def worker_available(self) -> bool: ...


class Browse(QObject):
    """The browse port's file events and paths (FakeStats follows them)."""

    fileClosed = Signal(object)  # noqa: N815
    fileRefreshed = Signal(object)  # noqa: N815
    fileStateChanged = Signal(object)  # noqa: N815

    def __init__(self, paths: dict[int, Path]) -> None:
        super().__init__()
        self.paths = paths

    def file_path(self, file_id: int) -> str | None:
        path = self.paths.get(file_id)
        return None if path is None else str(path)


class Event:
    def __init__(self, file_id: int, state: str = "") -> None:
        self.file_id = file_id
        self.state = state


@pytest.fixture
def paths(fixtures: FixtureStore) -> dict[int, Path]:
    return {
        TABLE: fixtures.path("big_table", "big_table.h5"),
        SERIES_FILE: fixtures.path("huge_sparse", "huge_sparse.h5"),
        CONTIG: fixtures.path("huge_contig", "huge_contig.h5"),
    }


@pytest.fixture
def made(qapp: Any) -> Iterator[list[FakeStats]]:
    del qapp
    fakes: list[FakeStats] = []
    yield fakes
    for fake in fakes:
        fake.close()
        assert fake.budget.used() == 0, fake.budget.snapshot()
        fake.deleteLater()


def make(
    made: list[FakeStats], paths: dict[int, Path], **kw: Any
) -> tuple[FakeStats, list[StatsUpdate]]:
    fake = FakeStats(**kw)
    for file_id, path in paths.items():
        fake.add_file(file_id, path)
    events: list[StatsUpdate] = []

    def record(update: object) -> None:
        assert_plain(update, max_items=None)
        assert isinstance(update, StatsUpdate)
        events.append(update)

    fake.updated.connect(record)
    made.append(fake)
    return fake, events


def ask(fake: FakeStats, file_id: int, *refs: ColumnRef) -> StatsRequest:
    gen = fake.bump(VIEW)
    req = StatsRequest(VIEW, gen, file_id, refs, tuple(r.label() for r in refs))
    fake.request(req)
    return req


def oracle(path: Path, name: str) -> st.ColumnStats:
    with h5py.File(path, "r") as f, allow_direct_reads():
        values = np.ascontiguousarray(f["/table"].fields([name])[:][name])
    moments = st.Moments()
    moments.update(values)
    return moments.result(rows=values.shape[0], exact=True)


# ---------------------------------------------------------------------------------- tests
def test_fake_stats_is_a_stats_port(made: list[FakeStats], paths: dict[int, Path]) -> None:
    fake, _ = make(made, paths)
    port: StatsPortLike = fake
    assert port.worker_available()
    assert port.bump(VIEW) == 1
    assert fake.generation(VIEW) == 1
    assert [r.op for r in fake.requests] == ["bump"]


def test_io_scan_with_partials_and_columns_without_statistics(
    made: list[FakeStats], paths: dict[int, Path]
) -> None:
    fake, events = make(made, paths, delay_ms=None, scan_parts=2)
    req = ask(fake, TABLE, VALUE, IDENT, NOTE)
    phases = [[c.phase for c in u.columns] for u in events]
    assert phases == [
        ["queued", "queued", "not_numeric"],
        ["scanning", "scanning", "not_numeric"],
        ["scanning", "scanning", "not_numeric"],
        ["exact", "exact", "not_numeric"],
    ]
    assert [u.columns[0].rows_done for u in events] == [0, 87_381, 174_762, 262_144]
    assert all(u.gen == req.gen for u in events)
    final = events[-1]
    for col, name in zip(final.columns[:2], ("value", "id"), strict=True):
        want = oracle(paths[TABLE], name)
        assert col.stats is not None
        assert col.stats.exact
        assert (col.stats.n_finite, col.stats.min, col.stats.max) == (
            want.n_finite,
            want.min,
            want.max,
        )
        assert col.stats.mean == pytest.approx(want.mean, rel=1e-12)
        assert col.axis is not None
    assert events[1].columns[0].stats is not None
    assert not events[1].columns[0].stats.exact
    note = final.columns[2]
    assert (note.reason, note.axis, note.stats) == (NOT_NUMERIC_TEXT, None, None)
    (scan,) = fake.scans
    assert scan.refs == (VALUE, IDENT)
    assert not scan.worker
    assert not fake.is_cached(TABLE, VALUE)  # an I/O scan writes no cache file


def test_worker_scan_task_and_cache(
    made: list[FakeStats], paths: dict[int, Path], fixtures: FixtureStore, qtbot: QtBot
) -> None:
    tasks = TaskRegistry()
    try:
        fake, events = make(made, paths, delay_ms=None, tasks=tasks)
        fake.paused = True
        req = ask(fake, SERIES_FILE, SERIES)
        fake.deliver(1)
        assert events[-1].columns[0].phase == "queued"
        assert len(tasks) == 1
        fake.resume()
        assert len(tasks) == 0
        final = events[-1].columns[0]
        assert final.phase == "exact"
        record = fixtures.info("huge_sparse")["series_1e9"]
        n, c = record["shape"][0], record["chunks"][0]
        written = sum(min((k + 1) * c, n) - k * c for k in record["written_chunks"])
        assert final.stats is not None
        assert (final.stats.n_finite, final.stats.n_nan) == (written, n - written)
        assert (final.stats.min, final.stats.max) == (-1e6, 1e6)
        assert fake.scans[-1].worker
        assert fake.scans[-1].pid == FAKE_PID_FIRST
        assert fake.is_cached(SERIES_FILE, SERIES)
        count = len(events)
        req2 = ask(fake, SERIES_FILE, SERIES)
        assert req2.gen > req.gen
        assert len(events) == count + 1  # cached: exact at once
        again = events[-1].columns[0]
        assert again.phase == "exact"
        assert again.stats == final.stats
    finally:
        tasks.deleteLater()


def test_constant_and_unavailable(made: list[FakeStats], paths: dict[int, Path]) -> None:
    fake, events = make(made, paths, delay_ms=None)
    ask(fake, CONTIG, ColumnRef("/contig_200g"))
    (only,) = events
    col = only.columns[0]
    assert col.phase == "exact"
    assert col.stats is not None
    assert (col.stats.min, col.stats.max, col.stats.n_finite) == (-2.0, -2.0, 26_843_545_600)
    fake.set_worker_available(False)
    assert not fake.worker_available()
    ask(fake, SERIES_FILE, SERIES)
    col = events[-1].columns[0]
    assert (col.phase, col.reason) == ("unavailable", UNAVAILABLE_TEXT)
    assert not [s for s in fake.scans if s.refs == (SERIES,)]


def test_failures(made: list[FakeStats], paths: dict[int, Path]) -> None:
    fake, events = make(made, paths, delay_ms=None)
    fake.fail("open", CorruptFileError("/table"))
    ask(fake, TABLE, VALUE, IDENT)
    assert [c.phase for c in events[-1].columns] == ["failed", "failed"]
    error = events[-1].columns[0].error
    assert error is not None
    assert error.kind == "CorruptFileError"
    fake.fail("scan", after=1)
    ask(fake, TABLE, VALUE)
    phases = [u.columns[0].phase for u in events[1:]]
    assert phases == ["queued", "scanning", "failed"]
    ask(fake, TABLE, ColumnRef("/table", ("nope",)))
    col = events[-1].columns[0]
    assert col.phase == "failed"
    assert col.error is not None
    assert col.error.kind == "ObjectNotFoundError"


def test_stop_keeps_the_last_partial(made: list[FakeStats], paths: dict[int, Path]) -> None:
    fake, events = make(made, paths, delay_ms=None, scan_parts=3)
    fake.paused = True
    ask(fake, TABLE, VALUE)
    fake.deliver(2)  # the open and one partial
    partial = events[-1].columns[0]
    assert partial.phase == "scanning"
    fake.stop(VIEW)
    fake.resume()
    stopped = events[-1].columns[0]
    assert stopped.phase == "stopped"
    assert stopped.stats == partial.stats
    assert stopped.rows_done == partial.rows_done
    assert stopped.percent == 25
    assert [r.op for r in fake.requests][-1] == "stop"


def test_restart_then_crash(made: list[FakeStats], paths: dict[int, Path]) -> None:
    fake, events = make(made, paths, delay_ms=None, io_scan_max_bytes=0)
    fake.restart_scan(after=1)
    ask(fake, TABLE, VALUE)
    restarted = [u for u in events if u.restarted]
    assert len(restarted) == 1
    assert restarted[0].columns[0].phase == "queued"
    assert events[-1].columns[0].phase == "exact"
    assert fake.cleanups == [FAKE_PID_FIRST]
    assert [s.restarted for s in fake.scans] == [False, True]
    fake.restart_scan(after=0)
    fake.restart_scan(after=0)
    ask(fake, TABLE, IDENT)
    col = events[-1].columns[0]
    assert col.phase == "failed"
    assert col.error is not None
    assert col.error.kind == "WorkerCrashed"


def test_crash_worker_mid_scan(made: list[FakeStats], paths: dict[int, Path]) -> None:
    fake, events = make(made, paths, delay_ms=None, io_scan_max_bytes=0)
    fake.paused = True
    ask(fake, TABLE, VALUE)
    fake.deliver(2)
    pid = fake.worker_pid
    fake.crash_worker()
    col = events[-1].columns[0]
    assert col.phase == "failed"
    assert col.error is not None
    assert col.error.kind == "WorkerCrashed"
    assert fake.cleanups == [pid]
    assert fake.worker_pid == pid + 1
    assert fake.resume() == 0  # the scan's next payload was dropped


def test_timer_delivery_generations_and_file_events(
    made: list[FakeStats], paths: dict[int, Path], qtbot: QtBot
) -> None:
    browse = Browse(paths)
    try:
        fake, events = make(made, {}, delay_ms=0, browse=browse)
        req = ask(fake, TABLE, VALUE)
        assert events == []  # never inside the call
        qtbot.waitUntil(lambda: bool(events) and events[-1].columns[0].phase == "exact")
        assert all(u.gen == req.gen for u in events)
        # a bump makes the view's earlier results stale
        old = ask(fake, TABLE, IDENT)
        fake.bump(VIEW)
        qtbot.wait(20)
        assert not [u for u in events if u.gen == old.gen]
        # an older generation is dropped unanswered
        count = len(events)
        fake.request(StatsRequest(VIEW, old.gen, TABLE, (VALUE,), ("value",)))
        qtbot.wait(20)
        assert len(events) == count
        # a closed file bumps its views
        busy = ask(fake, TABLE, VALUE)
        browse.fileClosed.emit(Event(TABLE))
        assert fake.generation(VIEW) > busy.gen
        qtbot.wait(20)
        assert not [u for u in events if u.gen == busy.gen]
        # cancel drops the view's results; end_raise is logged
        ask(fake, TABLE, VALUE)
        fake.cancel(VIEW)
        fake.end_raise(VIEW)
        qtbot.wait(20)
        assert len(events) == count
        assert [r.op for r in fake.requests][-2:] == ["cancel", "end_raise"]
        assert len(fake.calls("request")) == 5
    finally:
        browse.deleteLater()


def test_scalar_null_and_zero_size_have_no_statistics(
    made: list[FakeStats], tmp_path: Path
) -> None:
    path = tmp_path / "odd.h5"
    with h5py.File(path, "w") as f:
        f["scalar"] = 7.0
        f["empty"] = np.zeros((0,))
        f.create_dataset("null", dtype="f8", data=h5py.Empty("f8"))
        f["one"] = np.array([math.pi])
    fake, events = make(made, {9: path}, delay_ms=None)
    for name in ("scalar", "empty", "null"):
        ask(fake, 9, ColumnRef(f"/{name}"))
        assert events[-1].columns[0].phase == "not_numeric", name
    ask(fake, 9, ColumnRef("/one"))
    col = events[-1].columns[0]
    assert col.phase == "exact"
    assert col.stats is not None
    assert col.stats.mean == math.pi

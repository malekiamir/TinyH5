"""``StatsController`` and ``StatsPane`` (Milestone 5a contract 4.4.4, 5.2, 5.4; section 8.2's
``test_stats_pane.py`` row), on ``FakeStats`` (real values from ``plot_scan`` over the ci
fixtures) behind a recording proxy.

Covered: the 5.2 strings (title, headers, the Std tooltip, the empty, too-many and skipped
texts, every status text and its buttons, a failed row's presented title, tooltip, Details and
Copy, the temporary raise); the 300 ms debounce (five target changes in 100 ms make one
request); a hidden pane requests nothing, hiding cancels and showing requests at once; the same
target is not requested again unless the port moved the view (a file refreshed) or the worker
came back; Compute Again; relabelled columns without a request; the number format; Copy as TSV
(also Ctrl+C on the table); keyboard focus and accessible names; ``release()``; the grid's
``stats_selection`` feeding the pane.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
import shiboken6
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.browse import FakeBrowse
from tests.fakes.grid import FakeGrid
from tests.fakes.stats import FakeStats
from tests.timing import ui_limit
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.errors import BudgetExceededError, CorruptFileError
from tinyh5.core.util import MiB, fmt_bytes
from tinyh5.services.cells import NumberFormat
from tinyh5.services.errorinfo import error_info
from tinyh5.services.gridgeom import CellMetrics
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.ports import GridPort
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.stats_types import (
    STATS_DEBOUNCE_MS,
    STATS_VIEW,
    StatsRequest,
    StatsUpdate,
    stats_texts,
)
from tinyh5.ui import errors
from tinyh5.ui.grid.controller import GridController, StatsSelection
from tinyh5.ui.stats.controller import StatsController, StatsPortLike
from tinyh5.ui.stats.pane import HEADERS, STATS_TITLE, STD_TOOLTIP, StatsPane

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
TABLE, SERIES_FILE, CONTIG = 1, 2, 3
VALUE = ColumnRef("/table", ("value",))
IDENT = ColumnRef("/table", ("id",))
NOTE = ColumnRef("/table", ("note",))
STAMP = ColumnRef("/table", ("ts",))
SERIES = ColumnRef("/series_1e9")

EMPTY = "Select a column of numbers to see its statistics."


# =================================================================================== harness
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


class Port:
    """Records every ``StatsPort`` call the controller makes (with its time), then forwards
    it; ``updated`` and ``generation`` pass through."""

    def __init__(self, inner: FakeStats) -> None:
        self.inner = inner
        self.log: list[tuple[str, Any, float]] = []

    @property
    def updated(self) -> Any:
        return self.inner.updated

    def _rec(self, op: str, value: Any) -> None:
        self.log.append((op, value, time.monotonic()))

    def bump(self, view: ViewKey) -> int:
        gen = self.inner.bump(view)
        self._rec("bump", gen)
        return gen

    def request(self, request: StatsRequest) -> None:
        self._rec("request", request)
        self.inner.request(request)

    def stop(self, view: ViewKey) -> None:
        self._rec("stop", view)
        self.inner.stop(view)

    def cancel(self, view: ViewKey) -> None:
        self._rec("cancel", view)
        self.inner.cancel(view)

    def end_raise(self, view: ViewKey) -> None:
        self._rec("end_raise", view)
        self.inner.end_raise(view)

    def worker_available(self) -> bool:
        return self.inner.worker_available()

    def generation(self, view: ViewKey) -> int:
        return self.inner.generation(view)

    def calls(self, op: str) -> list[Any]:
        return [value for name, value, _ in self.log if name == op]

    def times(self, op: str) -> list[float]:
        return [t for name, _, t in self.log if name == op]


@dataclass
class Rig:
    qtbot: QtBot
    fake: FakeStats
    port: Port
    browse: Browse
    controller: StatsController
    pane: StatsPane
    host: QWidget
    budget: MemoryBudget
    restarts: list[int] = field(default_factory=list)
    updates: list[StatsUpdate] = field(default_factory=list)

    def target(self, file_id: int | None, sel: StatsSelection | None) -> None:
        self.controller.set_target(file_id, sel)

    def requests(self) -> list[StatsRequest]:
        return cast(list[StatsRequest], self.port.calls("request"))

    def wait_phase(self, *phases: str, labels: tuple[str, ...] | None = None) -> None:
        """Until every row is in one of ``phases`` (and the rows are ``labels``: the rows of
        the previous target stay until the new target's first update)."""

        def done() -> bool:
            rows = self.controller.rows
            if labels is not None and tuple(row.label for row in rows) != labels:
                return False
            asked = self.requests()
            if asked and not any(u.gen == asked[-1].gen for u in self.updates):
                return False  # the rows are still the previous request's
            return bool(rows) and all(row.phase in phases for row in rows)

        self.qtbot.waitUntil(done, timeout=WAIT_MS)

    def cells(self, row: int) -> list[str]:
        table = self.pane.table
        out = []
        for j in range(table.columnCount()):
            item = table.item(row, j)
            out.append(item.text() if item is not None else "")
        return out

    def buttons(self, row: int) -> list[str]:
        cell = self.pane.status_cell(row)
        return [] if cell is None else [b.text() for b in cell.buttons]


def select(refs: tuple[ColumnRef, ...] | None, labels: tuple[str, ...] = (), *, count: int = 0,
           skipped: int = 0) -> StatsSelection:  # fmt: skip
    """A ``StatsSelection`` as the grid makes it (labels default to the leaf names)."""
    if refs is not None and not labels:
        labels = tuple(".".join(r.member) or r.path.rsplit("/", 1)[-1] for r in refs)
    return StatsSelection(refs, labels, count or len(refs or ()), skipped)


@pytest.fixture
def paths(fixtures: FixtureStore) -> dict[int, Path]:
    return {
        TABLE: fixtures.path("big_table", "big_table.h5"),
        SERIES_FILE: fixtures.path("huge_sparse", "huge_sparse.h5"),
        CONTIG: fixtures.path("huge_contig", "huge_contig.h5"),
    }


@pytest.fixture
def make_rig(
    qtbot: QtBot, settings: Settings, paths: dict[int, Path]
) -> Iterator[Callable[..., Rig]]:
    made: list[Rig] = []

    def make(*, active: bool = True, **kw: Any) -> Rig:
        browse = Browse(paths)
        fake = FakeStats(browse=browse, **kw)
        for file_id, path in paths.items():
            fake.add_file(file_id, path)
        port = Port(fake)
        budget = MemoryBudget(512 * MiB)
        host = QWidget()
        controller = StatsController(cast(StatsPortLike, port), settings, host, budget=budget)
        pane = StatsPane(controller, host)
        host.resize(1000, 260)
        host.show()
        pane.resize(1000, 260)
        qtbot.waitExposed(host)
        rig = Rig(qtbot, fake, port, browse, controller, pane, host, budget)
        pane.restartWorkerRequested.connect(lambda: rig.restarts.append(1))
        fake.updated.connect(rig.updates.append)
        if active:
            controller.set_active(True)
        made.append(rig)
        return rig

    try:
        yield make
    finally:
        for rig in made:
            rig.controller.release()
            rig.fake.close()
            assert rig.fake.budget.used() == 0
            rig.host.close()
            for obj in (rig.host, rig.fake, rig.browse):
                if shiboken6.isValid(obj):
                    shiboken6.delete(obj)


# =================================================================================== strings
def test_the_empty_pane_and_its_names(make_rig: Callable[..., Rig]) -> None:
    """5.2, 5.4: title, headers, the Std tooltip, the empty text, object and accessible
    names; nothing is requested without a target."""
    rig = make_rig()
    pane = rig.pane
    assert pane.objectName() == "statsPane"
    assert pane.accessibleName() == "Column statistics"
    assert pane.table.accessibleName() == "Column statistics table"
    assert pane.title.text() == STATS_TITLE == "Column Statistics"
    assert HEADERS == ("Column", "Values", "NaN", "Min", "Max", "Mean", "Std", "Status")
    headers = [pane.table.horizontalHeaderItem(j) for j in range(pane.table.columnCount())]
    assert [h.text() for h in headers if h is not None] == list(HEADERS)
    std = headers[HEADERS.index("Std")]
    assert std is not None
    assert std.toolTip() == STD_TOOLTIP == "Population standard deviation"
    assert pane.empty.isVisible()
    assert pane.empty.text() == EMPTY
    assert not pane.table.isVisible()
    assert pane.empty.foregroundRole() == QPalette.ColorRole.PlaceholderText  # theme roles
    assert pane.copy_text() == "\t".join(HEADERS)
    assert rig.controller.empty_text == EMPTY
    assert rig.requests() == []


def test_exact_rows_show_the_statistics_texts(make_rig: Callable[..., Rig]) -> None:
    """Exact rows (flow C on big_table): label, the texts of ``stats_texts`` in the grid's
    number format, "Exact"; the NaN tooltip; the skipped note."""
    rig = make_rig()
    rig.target(TABLE, select((IDENT, VALUE, STAMP), skipped=2))
    rig.wait_phase("exact")
    c = rig.controller
    assert [row.label for row in c.rows] == ["id", "value", "ts"]
    for r, row in enumerate(c.rows):
        assert row.stats is not None
        assert row.axis is not None
        texts = stats_texts(row.stats, row.axis, c.number_format)
        assert rig.cells(r) == [
            row.label, texts.values, texts.nan, texts.min, texts.max, texts.mean, texts.std,
            "Exact",
        ]  # fmt: skip
        nan = rig.pane.table.item(r, 2)
        assert nan is not None
        assert nan.toolTip() == texts.nan_tooltip
        assert rig.buttons(r) == []
    assert rig.cells(0)[1] == "262,144"  # every id is finite
    assert rig.pane.note.isVisible()
    assert rig.pane.note.text() == (
        "2 selected columns hold text or other values without statistics."
    )
    assert rig.pane.table.isVisible()
    assert not rig.pane.empty.isVisible()
    request = rig.requests()[-1]
    assert (request.view, request.file_id, request.refs) == (
        STATS_VIEW,
        TABLE,
        (IDENT, VALUE, STAMP),
    )
    assert request.labels == ("id", "value", "ts")


def test_scan_statuses_waiting_approximate_then_exact(make_rig: Callable[..., Rig]) -> None:
    """5.2: "Waiting…" while queued, "Approximate · {p}% scanned" per partial, then
    "Exact" (FakeStats delivers two partials at 33 % and 66 %)."""
    rig = make_rig(scan_parts=2)
    rig.fake.paused = True
    rig.target(TABLE, select((VALUE,)))
    rig.qtbot.waitUntil(lambda: rig.fake.pending > 0, timeout=WAIT_MS)
    seen: list[str] = []
    while rig.fake.pending:
        rig.fake.deliver(1)
        if rig.controller.rows:
            seen.append(rig.cells(0)[7])
    assert seen[0] == "Waiting…"
    assert seen[1:3] == ["Approximate · 33% scanned", "Approximate · 66% scanned"]
    assert seen[-1] == "Exact"
    rig.fake.paused = False


def test_stop_keeps_the_partial_and_compute_again_asks_again(
    make_rig: Callable[..., Rig],
) -> None:
    """Stop: "Approximate · stopped at 33% scanned" keeping the partial's values, with
    [Compute Again], which requests the same columns under a new generation."""
    rig = make_rig(scan_parts=2)
    rig.fake.paused = True
    rig.target(TABLE, select((VALUE,)))
    rig.qtbot.waitUntil(lambda: rig.fake.pending > 0, timeout=WAIT_MS)
    rig.fake.deliver(2)  # the open, then the first partial
    assert rig.cells(0)[7] == "Approximate · 33% scanned"
    partial = rig.cells(0)[1:7]
    rig.controller.stop()
    assert rig.port.calls("stop") == [STATS_VIEW]
    rig.fake.deliver()
    rig.wait_phase("stopped")
    assert rig.cells(0)[7] == "Approximate · stopped at 33% scanned"
    assert rig.cells(0)[1:7] == partial
    assert rig.buttons(0) == ["Compute Again"]
    rig.fake.paused = False
    before = len(rig.requests())
    cell = rig.pane.status_cell(0)
    assert cell is not None
    cell.buttons[0].click()
    assert len(rig.requests()) == before + 1
    assert rig.requests()[-1].gen > rig.requests()[-2].gen
    rig.wait_phase("exact")
    assert rig.buttons(0) == []


def test_not_numeric_too_many_and_empty_targets(make_rig: Callable[..., Rig]) -> None:
    """5.2: a text column's status; more than 8 columns and no numeric column replace the
    table with their texts (no request); a target of nothing is the empty text."""
    rig = make_rig()
    rig.target(TABLE, select((NOTE, VALUE)))
    rig.wait_phase("exact", "not_numeric")
    assert rig.cells(0)[0] == "note"
    assert rig.cells(0)[7] == "Statistics need numbers, booleans, enums or times."
    assert rig.cells(0)[1:7] == [""] * 6
    asked = len(rig.requests())
    rig.target(TABLE, StatsSelection(None, (), 12, 0))
    rig.qtbot.waitUntil(lambda: rig.controller.empty_text is not None, timeout=WAIT_MS)
    assert rig.pane.empty.text() == "Statistics of at most 8 columns at once (12 are selected)."
    assert not rig.pane.table.isVisible()
    assert not rig.pane.note.isVisible()
    rig.target(TABLE, StatsSelection(None, (), 1_234, 0))
    rig.qtbot.waitUntil(lambda: "1,234" in rig.pane.empty.text(), timeout=WAIT_MS)
    rig.target(TABLE, StatsSelection((), (), 0, 3))
    rig.qtbot.waitUntil(lambda: rig.pane.empty.text() == EMPTY, timeout=WAIT_MS)
    rig.target(None, None)
    rig.target(TABLE, select((VALUE,)))
    rig.wait_phase("exact")
    rig.target(None, None)
    rig.qtbot.waitUntil(lambda: rig.controller.empty_text == EMPTY, timeout=WAIT_MS)
    assert len(rig.requests()) == asked + 1  # only the numeric target was requested
    assert rig.port.calls("cancel")  # leaving a requested target cancels its work


def test_unavailable_rows_offer_a_worker_restart(make_rig: Callable[..., Rig]) -> None:
    """Flow E: "Background work stopped." with [Restart Background Worker]
    (``restartWorkerRequested``); once the worker is back the same target is asked again."""
    rig = make_rig(io_scan_max_bytes=0)  # every scan needs the worker
    rig.fake.set_worker_available(False)
    rig.target(TABLE, select((VALUE,)))
    rig.wait_phase("unavailable")
    assert rig.cells(0)[7] == "Background work stopped."
    assert rig.buttons(0) == ["Restart Background Worker"]
    cell = rig.pane.status_cell(0)
    assert cell is not None
    cell.buttons[0].click()
    assert rig.restarts == [1]
    rig.fake.set_worker_available(True)
    asked = len(rig.requests())
    rig.target(TABLE, select((VALUE,)))  # the same target: asked again, the worker is back
    rig.wait_phase("exact")
    assert len(rig.requests()) == asked + 1


def test_a_budget_refusal_offers_a_raise_with_details_and_copy(
    make_rig: Callable[..., Rig],
) -> None:
    """5.2, 3.5: a failed row shows the presented title, the message as its tooltip, [Details]
    (the full text with Copy) and "Compute with a temporary {size} raise", which asks again
    carrying the raise; changing the target ends it."""
    rig = make_rig()
    refusal = error_info(BudgetExceededError(70 * MiB, 10 * MiB, account=DECODED_STRINGS))
    rig.fake.fail("open", refusal)
    rig.target(TABLE, select((VALUE, IDENT)))
    rig.wait_phase("failed")
    presented = errors.ErrorPresenter.present(refusal, context="stats")
    raise_text = errors.raise_label(60 * MiB, "Compute")
    assert raise_text == f"Compute with a temporary {fmt_bytes(60 * MiB)} raise"
    for r in range(2):
        assert rig.cells(r)[7] == presented.title == "Not enough memory budget"
        assert rig.buttons(r) == ["Details", raise_text]
        item = rig.pane.table.item(r, 0)
        assert item is not None
        assert item.toolTip() == presented.message
    cell = rig.pane.status_cell(0)
    assert cell is not None
    assert not rig.pane.details.isVisible()
    cell.buttons[0].click()  # Details
    assert rig.pane.details.isVisible()
    assert rig.pane.details_text.toPlainText() == presented.copy_text
    assert refusal.user_message in rig.pane.details_text.toPlainText()
    QGuiApplication.clipboard().setText("")
    rig.pane.details_copy.click()
    assert QGuiApplication.clipboard().text() == presented.copy_text
    cell = rig.pane.status_cell(0)
    assert cell is not None
    cell.buttons[0].click()  # Details again: hidden
    assert not rig.pane.details.isVisible()
    cell.buttons[1].click()  # the raise
    request = rig.requests()[-1]
    assert request.allow_temporary_budget == 60 * MiB
    assert rig.controller.allowance == 60 * MiB
    rig.wait_phase("exact")
    rig.controller.compute_again()  # the same target keeps its raise
    assert rig.requests()[-1].allow_temporary_budget == 60 * MiB
    assert rig.port.calls("end_raise") == []
    rig.target(TABLE, select((IDENT,)))
    rig.qtbot.waitUntil(lambda: bool(rig.port.calls("end_raise")), timeout=WAIT_MS)
    assert rig.requests()[-1].allow_temporary_budget == 0
    assert rig.controller.allowance == 0


def test_other_failures_offer_retry(make_rig: Callable[..., Rig]) -> None:
    """A damaged part of the file: "Part of this file is damaged" with [Details] [Retry];
    Retry asks again."""
    rig = make_rig()
    rig.fake.fail("open", CorruptFileError("/table", detail="bad chunk"))
    rig.target(TABLE, select((VALUE,)))
    rig.wait_phase("failed")
    assert rig.cells(0)[7] == "Part of this file is damaged"
    assert rig.buttons(0) == ["Details", "Retry"]
    cell = rig.pane.status_cell(0)
    assert cell is not None
    asked = len(rig.requests())
    cell.buttons[1].click()
    assert len(rig.requests()) == asked + 1
    rig.wait_phase("exact")
    assert rig.pane.status_cell(0) is None


# =================================================================================== requests
def test_five_target_changes_in_100_ms_make_one_request(make_rig: Callable[..., Rig]) -> None:
    """7 #9, 8.2: targets set at 0, 25, 50, 75 and 100 ms give one request, for the last
    target, at least ``STATS_DEBOUNCE_MS`` after it was set."""
    rig = make_rig()
    targets = [select((r,)) for r in (IDENT, VALUE, STAMP, IDENT, VALUE)]
    set_at: list[float] = []

    def later(sel: StatsSelection) -> Callable[[], None]:
        def run() -> None:
            set_at.append(time.monotonic())
            rig.target(TABLE, sel)

        return run

    for k, sel in enumerate(targets):
        QTimer.singleShot(25 * k, rig.host, later(sel))
    rig.qtbot.waitUntil(lambda: bool(rig.requests()), timeout=WAIT_MS)
    assert len(set_at) == 5
    assert set_at[-1] - set_at[0] <= 0.1 + ui_limit(50) / 1e3
    assert not rig.controller.pending()  # nothing more can be requested
    assert len(rig.requests()) == 1
    assert rig.requests()[0].refs == (VALUE,)
    waited_ms = (rig.port.times("request")[0] - set_at[-1]) * 1e3
    assert waited_ms >= STATS_DEBOUNCE_MS - 5
    assert len(rig.port.calls("bump")) == 1


def test_a_hidden_pane_requests_nothing(make_rig: Callable[..., Rig]) -> None:
    """7 #9: hidden, a target waits (no timer, no request); shown, it is requested at once;
    hiding while it scans cancels it, and showing again asks again; an exact result is kept
    across hide and show."""
    rig = make_rig(active=False)
    c = rig.controller
    rig.target(TABLE, select((VALUE,)))
    assert not c.pending()
    assert rig.port.log == []
    started = time.monotonic()
    c.set_active(True)
    rig.qtbot.waitUntil(lambda: bool(rig.requests()), timeout=WAIT_MS)
    assert (rig.port.times("request")[0] - started) * 1e3 < STATS_DEBOUNCE_MS
    rig.wait_phase("exact")
    c.set_active(False)
    assert rig.port.calls("cancel") == [STATS_VIEW]
    c.set_active(True)  # the exact rows are current: no new request
    rig.qtbot.waitUntil(lambda: not c.pending(), timeout=WAIT_MS)
    assert len(rig.requests()) == 1
    rig.fake.paused = True
    rig.target(TABLE, select((IDENT,)))
    rig.qtbot.waitUntil(lambda: len(rig.requests()) == 2, timeout=WAIT_MS)
    rig.fake.deliver(1)  # the open only: the scan waits
    c.set_active(False)  # cut short
    rig.fake.paused = False
    c.set_active(True)
    rig.qtbot.waitUntil(lambda: len(rig.requests()) == 3, timeout=WAIT_MS)
    rig.wait_phase("exact")
    assert [row.label for row in c.rows] == ["id"]


def test_the_same_target_is_not_asked_again_unless_the_file_changed(
    make_rig: Callable[..., Rig],
) -> None:
    """A target equal to the requested one (also after a detour within the debounce) makes no
    request; new labels for the same columns are shown without one; after the file is
    refreshed (the port moved the view) the same target is asked again."""
    rig = make_rig()
    c = rig.controller
    rig.target(TABLE, select((VALUE, IDENT)))
    rig.wait_phase("exact")
    assert len(rig.requests()) == 1
    rig.target(TABLE, select((VALUE, IDENT)))  # equal: nothing
    assert not c.pending()
    rig.target(TABLE, select((STAMP,)))
    rig.target(TABLE, select((VALUE, IDENT)))  # back within the debounce
    rig.qtbot.waitUntil(lambda: not c.pending(), timeout=WAIT_MS)
    assert len(rig.requests()) == 1
    rig.target(TABLE, select((VALUE, IDENT), ("Value (m)", "Ident")))
    rig.qtbot.waitUntil(lambda: c.rows[0].label == "Value (m)", timeout=WAIT_MS)
    assert rig.cells(1)[0] == "Ident"
    assert len(rig.requests()) == 1
    rig.browse.fileRefreshed.emit(Event(TABLE))  # FakeStats bumps the view (3.5)
    rig.target(TABLE, select((VALUE, IDENT), ("Value (m)", "Ident")))
    rig.qtbot.waitUntil(lambda: len(rig.requests()) == 2, timeout=WAIT_MS)
    rig.wait_phase("exact")
    assert [row.label for row in c.rows] == ["Value (m)", "Ident"]


def test_rows_stay_until_the_new_targets_first_update(make_rig: Callable[..., Rig]) -> None:
    """3.5: moving to another column keeps the last exact rows (no blank table) until the new
    target's first update arrives; updates of an older generation are ignored."""
    rig = make_rig()
    c = rig.controller
    rig.target(TABLE, select((VALUE,)))
    rig.wait_phase("exact")
    old = c.rows
    rig.fake.paused = True
    rig.target(TABLE, select((IDENT,)))
    rig.qtbot.waitUntil(lambda: len(rig.requests()) == 2, timeout=WAIT_MS)
    assert c.rows == old
    assert rig.cells(0)[0] == "value"
    stale = StatsUpdate(STATS_VIEW, rig.requests()[0].gen, old)
    rig.fake.updated.emit(stale)  # an older generation: ignored
    assert c.rows == old
    rig.fake.resume()
    rig.wait_phase("exact")
    assert rig.cells(0)[0] == "id"


def test_a_number_format_change_rewrites_the_texts_without_a_request(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig()
    rig.target(TABLE, select((VALUE,)))
    rig.wait_phase("exact")
    before = rig.cells(0)
    fmt = NumberFormat(float_mode="fixed", float_decimals=2)
    rig.controller.set_number_format(fmt)
    row = rig.controller.rows[0]
    assert row.stats is not None
    assert row.axis is not None
    expected = stats_texts(row.stats, row.axis, fmt)
    assert rig.cells(0)[5] == expected.mean
    assert rig.cells(0) != before
    assert len(rig.requests()) == 1


def test_copy_as_tsv_and_the_keyboard(make_rig: Callable[..., Rig]) -> None:
    """5.2, 5.4: Copy gives the table as TSV with its header line, also as Ctrl/⌘+C on the
    focused table; the table takes focus and Tab leaves it for the row buttons."""
    rig = make_rig()
    rig.fake.fail("open", CorruptFileError("/table", detail="bad"), match=lambda r: NOTE in r.refs)
    rig.target(TABLE, select((VALUE, IDENT)))
    rig.wait_phase("exact")
    lines = rig.pane.copy_text().split("\n")
    assert lines[0] == "\t".join(HEADERS)
    assert len(lines) == 3
    assert lines[1].split("\t") == rig.cells(0)
    assert lines[2].split("\t") == rig.cells(1)
    table = rig.pane.table
    table.setFocus(Qt.FocusReason.TabFocusReason)
    rig.qtbot.waitUntil(table.hasFocus, timeout=WAIT_MS)
    assert rig.pane.has_focus_within()
    QGuiApplication.clipboard().setText("")
    QTest.keySequence(table, QKeySequence.StandardKey.Copy)
    assert QGuiApplication.clipboard().text() == rig.pane.copy_text()
    rig.target(TABLE, select((VALUE, NOTE)))  # a failed row: its buttons follow the table
    rig.wait_phase("failed")
    cell = rig.pane.status_cell(0)
    assert cell is not None
    table.setFocus(Qt.FocusReason.TabFocusReason)
    rig.qtbot.waitUntil(table.hasFocus, timeout=WAIT_MS)
    QTest.keyClick(table, Qt.Key.Key_Tab)
    focus = QApplication.focusWidget()
    assert isinstance(focus, QPushButton)
    assert rig.pane.isAncestorOf(focus)
    assert focus.text() == "Details"
    assert rig.pane.has_focus_within()


def test_release_cancels_and_ignores_late_updates(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig()
    c = rig.controller
    rig.fake.paused = True
    rig.target(TABLE, select((VALUE,)))
    rig.qtbot.waitUntil(lambda: bool(rig.requests()), timeout=WAIT_MS)
    changes: list[int] = []
    c.changed.connect(lambda: changes.append(1))
    c.release()
    assert rig.port.calls("cancel") == [STATS_VIEW]
    assert changes == [1]
    assert (c.rows, c.empty_text) == ((), EMPTY)
    rig.fake.paused = False
    rig.fake.deliver()
    rig.target(TABLE, select((IDENT,)))
    c.set_active(True)
    c.compute_again()
    assert len(rig.requests()) == 1
    assert c.rows == ()


def test_the_grid_selection_feeds_the_pane(
    make_rig: Callable[..., Rig], qtbot: QtBot, paths: dict[int, Path]
) -> None:
    """``GridController.stats_selection`` → ``set_target``: the current column, then three
    selected columns of big_table (``id``, ``value``, ``ts``) with the text field between them
    skipped, exact."""
    rig = make_rig()
    grid_budget = MemoryBudget(512 * MiB)
    fake = FakeGrid(grid_budget, delay_ms=0)
    fake.add_file(TABLE, paths[TABLE])
    browse = FakeBrowse()
    grid = GridController(
        cast(GridPort, fake), browse, MemoryBudget(512 * MiB), metrics=CellMetrics(7.22, 24, 40)
    )
    try:
        grid.set_viewport(1200, 800)
        grid.open(TABLE, "/table")
        qtbot.waitUntil(lambda: grid.phase == "ready", timeout=WAIT_MS)
        names = [grid.header(i)[0] for i in range(grid.layout.count)]
        grid.selection.click(0, names.index("value"))
        rig.target(TABLE, grid.stats_selection())
        rig.wait_phase("exact")
        assert [row.label for row in rig.controller.rows] == ["value"]
        grid.selection.select_cols(names.index("id"), names.index("value"))
        grid.selection.ctrl_click(0, names.index("ts"))
        grid.selection.select_cols(0, len(names) - 1)
        selected = grid.stats_selection()
        assert selected.refs is not None
        assert selected.labels == ("id", "value", "flag", "kind", "ts")
        assert selected.skipped == 2  # code, note
        rig.target(TABLE, selected)
        rig.wait_phase("exact", labels=selected.labels)
        assert [rig.cells(r)[0] for r in range(5)] == list(selected.labels)
        assert rig.pane.note.text() == (
            "2 selected columns hold text or other values without statistics."
        )
    finally:
        grid.close()
        fake.close()
        browse.close()
        shiboken6.delete(grid)

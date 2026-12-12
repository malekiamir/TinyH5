"""SearchPane and SearchResultDelegate (Milestone 5b contract 4.4.1, 5.1, 5.5, 6.4, 8.2, 8.4):
the 5.1 state matrix with exact strings, the keys of the field and the list, activation that
keeps the focus in the list, the list's menu and Copy, the options, accessible names, painting
in both themes at DPR 1 and 2, and the results-append timing with the real delegate (8.4: 40
batches into a 360 × 600 list, median ≤ 16 ms, max ≤ 25 ms strict; ``ui_limit`` elsewhere).

The port is ``StubPort`` (a local double, rule 76)."""

from __future__ import annotations

import statistics
import time
from collections.abc import Iterator
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import QApplication, QHeaderView, QStyleOptionViewItem, QWidget
from pytestqt.qtbot import QtBot

from tests.timing import ui_limit
from tests.ui.test_search_controller import FILE, StubPort, hits, kind_error
from tinyh5.core.budget import DECODED_STRINGS, MIN_TOTAL, READ_SCRATCH, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.search_types import SEARCH_UI_APPEND_MS, SearchHit, SearchQuery
from tinyh5.services.settings import Settings
from tinyh5.services.types import Kind
from tinyh5.ui.errors import ErrorPresenter
from tinyh5.ui.search.controller import SearchController
from tinyh5.ui.search.model import SearchResultsModel
from tinyh5.ui.search.pane import (
    ATTR_NAMES_TEXT,
    ATTR_VALUES_TEXT,
    CLOSE_TOOLTIP,
    FIELD_NAME,
    FIELD_PLACEHOLDER,
    LIST_NAME,
    NO_FILE_MESSAGE,
    NO_FILE_TITLE,
    OPTIONS_NAME,
    PANE_NAME,
    READY_MESSAGE,
    READY_TITLE,
    RESTART_WORKER_TEXT,
    RESTARTED_TEXT,
    STOP_NAME,
    UNAVAILABLE_MESSAGE,
    UNAVAILABLE_TITLE,
    ResultsView,
    SearchPane,
    SearchResultDelegate,
    cap_text,
    changed_text,
    closed_text,
    counts_text,
    done_detail,
    done_title,
    error_details,
    make_results_view,
    no_match_message,
    no_match_title,
    running_title,
    stopped_title,
    unreadable_text,
)
from tinyh5.ui.theme.fonts import ui_font

pytestmark = pytest.mark.gui

WAIT_MS = 5_000


class PaneRig:
    def __init__(
        self,
        qtbot: QtBot,
        icons_theme: Any,
        settings: Settings,
        *,
        budget: MemoryBudget | None = None,
    ) -> None:
        self.qtbot = qtbot
        self.icons = icons_theme.icons
        self.theme = icons_theme.theme
        self.host = QWidget()
        self.budget = budget if budget is not None else MemoryBudget(512 * MiB)
        self.model = SearchResultsModel(self.budget, self.icons, self.host)
        self.port = StubPort(self.host)
        self.file: tuple[int, str] | None = FILE
        self.controller = SearchController(
            self.port, self.model, lambda: self.file, settings, self.host
        )
        self.pane = SearchPane(self.controller, self.theme, self.icons, ErrorPresenter(), self.host)
        self.pane.resize(360, 520)
        self.host.resize(360, 520)
        self.host.show()
        qtbot.waitExposed(self.host)
        self.activated: list[object] = []
        self.controller.activated.connect(self.activated.append)

    def settle(self) -> None:
        self.qtbot.waitUntil(lambda: self.controller.pending() == 0, timeout=WAIT_MS)
        QApplication.processEvents()

    def run(self, text: str = "temp") -> None:
        self.pane.start(text)

    def done(self, n: int = 3, **kwargs: Any) -> None:
        self.run()
        self.port.done(hits(n), **kwargs)
        self.settle()

    def focus(self, widget: QWidget) -> None:
        self.host.activateWindow()
        self.qtbot.waitUntil(self.host.isActiveWindow, timeout=WAIT_MS)
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self.qtbot.waitUntil(widget.hasFocus, timeout=WAIT_MS)

    def close(self) -> None:
        self.pane.release()
        self.host.close()
        shiboken6.delete(self.host)


@pytest.fixture
def prig(qtbot: QtBot, icons_theme: Any, settings: Settings) -> Iterator[PaneRig]:
    r = PaneRig(qtbot, icons_theme, settings)
    yield r
    r.close()


def visible(widget: QWidget) -> bool:
    return not widget.isHidden()


# ---------------------------------------------------------------------------------- strings
def test_text_helpers_are_exact() -> None:
    assert running_title("zoo.h5", "temp") == "Searching zoo.h5 for “temp”…"
    assert counts_text(12_345, 21_096, 1_028) == "12,345 matches · 21,096 links in 1,028 groups"
    assert counts_text(1, 1, 1) == "1 match · 1 link in 1 group"
    assert done_title(3, "temp", "zoo.h5") == "3 matches for “temp” in zoo.h5"
    assert done_title(1, "temp", "zoo.h5") == "1 match for “temp” in zoo.h5"
    assert done_detail(5_149, 5_022, 1_234.0) == "5,149 links in 5,022 groups searched in 1.2 s"
    assert done_detail(5_149, 5_022, 99.9) == "5,149 links in 5,022 groups searched in under 0.1 s"
    assert done_detail(10, 2, 100.0) == "10 links in 2 groups searched in 0.1 s"
    assert stopped_title(2_000) == "Search stopped · 2,000 matches so far"
    assert stopped_title(1) == "Search stopped · 1 match so far"
    assert no_match_title("zzz", False) == "No names contain “zzz”"
    assert no_match_title("zzz", True) == "No names or attributes contain “zzz”"
    assert no_match_message(5_149, "zoo.h5") == "Searched 5,149 links in zoo.h5."
    assert running_title("f.h5", "q" * 70) == f"Searching f.h5 for “{'q' * 60}…”…"
    assert cap_text("results", 10_000) == (
        "Showing the first 10,000 matches. Refine the search to see the rest."
    )
    assert cap_text("bytes", 7_321) == (
        "Showing the first 7,321 matches: the result list is full. Refine the search to see "
        "the rest."
    )
    assert cap_text("visited", 5) == (
        "Search stopped: more than 100,000 groups or objects are reachable through several "
        "hard links."
    )
    assert cap_text("memory", 5) == "Search stopped: not enough memory for more results."
    assert unreadable_text(1) == "1 group could not be read; its links were skipped."
    assert unreadable_text(1_234) == "1,234 groups could not be read; their links were skipped."
    assert closed_text("zoo.h5") == "The search stopped because zoo.h5 was closed."
    assert changed_text("zoo.h5") == (
        "The search stopped because zoo.h5 changed on disk. Search again to see its current "
        "contents."
    )
    assert RESTARTED_TEXT == "The search stopped because the background worker restarted."
    samples = [(f"/g{i}", "Cannot read") for i in range(100)]
    text = error_details(samples, 1_250)
    lines = text.split("\n")
    assert len(lines) == 101
    assert lines[0] == "/g0: Cannot read"
    assert lines[-1] == "…and 1,150 more"
    assert error_details([("/a\x01", "bad\udcff")], 1) == "/a\\x01: bad\\xff"


# ---------------------------------------------------------------------------------- states
def test_ready_state_names_and_layout(prig: PaneRig) -> None:
    pane = prig.pane
    assert pane.objectName() == "searchPane"
    assert pane.accessibleName() == PANE_NAME == "Search results"
    assert pane.field.placeholderText() == FIELD_PLACEHOLDER == "Search names in the whole file"
    assert pane.field.accessibleName() == FIELD_NAME == "Search whole file"
    assert pane.list.accessibleName() == LIST_NAME == "Search results list"
    assert pane.stop_button.accessibleName() == STOP_NAME == "Stop search"
    assert pane.options_button.accessibleName() == OPTIONS_NAME == "Search options"
    assert pane.options_button.text() == "Options"
    assert pane.close_button.toolTip() == CLOSE_TOOLTIP == "Close search results"
    assert pane.close_button.accessibleName() == CLOSE_TOOLTIP
    assert [a.text() for a in pane.options_menu.actions()] == [
        "Match Attribute Names",
        "Match Attribute Text Values",
    ]
    assert (ATTR_NAMES_TEXT, ATTR_VALUES_TEXT) == (
        "Match Attribute Names",
        "Match Attribute Text Values",
    )
    assert pane.state_page.state() == "empty"
    assert pane.empty_state.title() == READY_TITLE == "Search the whole file"
    assert pane.empty_state.message() == READY_MESSAGE
    assert READY_MESSAGE == "Finds names in every group, including groups the tree has not loaded."
    assert visible(pane.search_button)
    assert pane.search_button.text() == "Search"
    assert pane.search_button.isEnabled()
    assert not visible(pane.stop_button)
    assert not visible(pane.header)
    for banner in (pane.cap_banner, pane.notice_banner, pane.errors_banner):
        assert not visible(banner)
    assert isinstance(pane.list, ResultsView)
    header = pane.list.verticalHeader()
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Fixed  # one row height
    assert header.defaultSectionSize() == 24
    assert isinstance(pane.list.itemDelegate(), SearchResultDelegate)
    focusable = [
        w
        for w in pane.findChildren(QWidget)
        if w.isVisible() and w.focusPolicy() != Qt.FocusPolicy.NoFocus
    ]
    for widget in focusable:
        name = widget.accessibleName() or getattr(widget, "text", lambda: "")()
        assert name, widget


def test_no_file_open(prig: PaneRig) -> None:
    prig.file = None
    prig.controller.refresh_availability()
    pane = prig.pane
    assert pane.empty_state.title() == NO_FILE_TITLE == "No file to search"
    assert pane.empty_state.message() == NO_FILE_MESSAGE == "Open a file first."
    assert not pane.search_button.isEnabled()
    prig.qtbot.keyClicks(pane.field, "x")
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Return)
    assert prig.port.starts == []
    prig.file = FILE
    prig.controller.refresh_availability()
    assert pane.search_button.isEnabled()
    assert pane.empty_state.title() == READY_TITLE


def test_running_then_stopped(prig: PaneRig) -> None:
    pane = prig.pane
    prig.run("temp")
    prig.port.part(hits(2), links=300, groups=12, current="/group_0001")
    QApplication.processEvents()
    assert pane.title.text() == "Searching zoo.h5 for “temp”…"
    assert pane.detail.text() == "2 matches · 300 links in 12 groups"
    assert pane.header.toolTip() == "/group_0001"
    assert visible(pane.progress)
    assert pane.progress.objectName() == "searchProgress"
    assert (pane.progress.minimum(), pane.progress.maximum()) == (0, 0)  # indeterminate
    assert visible(pane.stop_button)
    assert not visible(pane.search_button)
    assert pane.stop_button.text() == "Stop"
    assert pane.state_page.state() == "content"
    prig.qtbot.mouseClick(pane.stop_button, Qt.MouseButton.LeftButton)
    assert prig.port.cancels == 1
    assert pane.title.text() == "Search stopped · 2 matches so far"
    assert pane.detail.text() == "2 matches · 300 links in 12 groups"
    assert not visible(pane.progress)
    assert visible(pane.search_button)
    assert pane.header.toolTip() == ""
    assert pane.state_page.state() == "content"


def test_done_with_matches(prig: PaneRig) -> None:
    prig.done(3, links=5_149, groups=5_022, elapsed_ms=33.0)
    pane = prig.pane
    assert pane.title.text() == "3 matches for “temp” in zoo.h5"
    assert pane.detail.text() == "5,149 links in 5,022 groups searched in under 0.1 s"
    assert pane.state_page.state() == "content"
    assert not visible(pane.progress)
    assert not visible(pane.cap_banner)
    assert not visible(pane.errors_banner)
    assert pane.list.model().rowCount() == 3
    prig.done(1, links=7, groups=1, elapsed_ms=2_345.0)
    assert pane.title.text() == "1 match for “temp” in zoo.h5"
    assert pane.detail.text() == "7 links in 1 group searched in 2.3 s"


@pytest.mark.parametrize("attributes", [False, True])
def test_done_with_no_match(prig: PaneRig, settings: Settings, attributes: bool) -> None:
    settings.set_search_attr_values(attributes)
    prig.done(0, links=5_149)
    pane = prig.pane
    assert pane.state_page.state() == "empty"
    what = "names or attributes" if attributes else "names"
    assert pane.empty_state.title() == f"No {what} contain “temp”"
    assert pane.empty_state.message() == "Searched 5,149 links in zoo.h5."
    assert not visible(pane.header)


@pytest.mark.parametrize("reason", ["results", "bytes", "visited", "memory"])
def test_cap_banners(prig: PaneRig, reason: Any) -> None:
    prig.done(4, stopped=reason)
    pane = prig.pane
    assert visible(pane.cap_banner)
    assert pane.cap_banner.message() == cap_text(reason, 4)
    assert pane.cap_banner.severity == "info"
    assert pane.title.text() == "4 matches for “temp” in zoo.h5"  # as Done


@pytest.mark.parametrize("reason", ["visited", "memory"])
def test_a_cap_with_no_row_never_claims_no_match(prig: PaneRig, reason: Any) -> None:
    """A search stopped by a cap before a row was added (memory refused the first batch, or
    the visited cap) did not search everything: 5.1's "Done, no match" EmptyState would be
    false. It is shown as Done with the cap's banner over an empty list (gate 2, cross test b)."""
    prig.done(0, links=11_261, groups=1_028, stopped=reason)
    pane = prig.pane
    assert pane.state_page.state() == "content"
    assert visible(pane.cap_banner)
    assert pane.cap_banner.message() == cap_text(reason, 0)
    assert pane.title.text() == "0 matches for “temp” in zoo.h5"  # as Done
    assert pane.list.model().rowCount() == 0
    prig.done(0, links=5_149)  # a full walk without a match still says so
    assert pane.state_page.state() == "empty"
    assert pane.empty_state.title() == "No names contain “temp”"
    assert not visible(pane.cap_banner)


def test_a_refused_lease_stops_with_the_memory_banner(
    qtbot: QtBot, icons_theme: Any, settings: Settings
) -> None:
    budget = MemoryBudget(MIN_TOTAL)
    r = PaneRig(qtbot, icons_theme, settings, budget=budget)
    try:
        r.run()
        r.port.part(hits(2))
        hog = budget.reserve(READ_SCRATCH, budget.available(READ_SCRATCH, borrow=True), borrow=True)
        try:
            qtbot.wait(SEARCH_UI_APPEND_MS + 10)
            r.port.part(hits(3, 2))
            r.settle()
            pane = r.pane
            assert visible(pane.cap_banner)
            assert (
                pane.cap_banner.message() == "Search stopped: not enough memory for more results."
            )
            assert pane.title.text() == "2 matches for “temp” in zoo.h5"
            assert not visible(pane.progress)
            assert r.port.cancels == 1
            assert r.model.rowCount() == 2
        finally:
            hog.release()
    finally:
        r.close()
    assert budget.used(DECODED_STRINGS) == 0


def test_unreadable_groups_banner_details_and_copy(prig: PaneRig) -> None:
    samples = tuple((f"/bad{i}", "Cannot read the group") for i in range(100))
    prig.done(2, errors=150, samples=samples)
    pane = prig.pane
    assert visible(pane.errors_banner)
    assert pane.errors_banner.severity == "warning"
    assert pane.errors_banner.message() == "150 groups could not be read; their links were skipped."
    assert [b.text() for b in pane.errors_banner.buttons()] == ["Details", "Copy"]
    assert not visible(pane.error_details)
    pane.errors_banner.buttons()[0].click()
    assert visible(pane.error_details)
    text = pane.error_details.toPlainText()
    assert text.split("\n")[0] == "/bad0: Cannot read the group"
    assert text.endswith("…and 50 more")
    pane.errors_banner.buttons()[1].click()
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert clipboard.text() == text
    pane.errors_banner.buttons()[0].click()
    assert not visible(pane.error_details)
    prig.done(1, errors=1, samples=(("/x", "Corrupt"),))
    assert pane.errors_banner.message() == "1 group could not be read; its links were skipped."
    prig.run()
    assert not visible(pane.errors_banner)
    assert not visible(pane.error_details)


def test_file_closed_state(prig: PaneRig) -> None:
    prig.run()
    prig.port.part(hits(3))
    prig.port.fail(kind_error("FileClosedError"))
    pane = prig.pane
    assert pane.state_page.state() == "empty"
    assert pane.empty_state.title() == "The search stopped because zoo.h5 was closed."
    assert pane.empty_state.message() == ""
    assert prig.model.rowCount() == 0
    assert not visible(pane.header)


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        ("FileRefreshedError", changed_text("zoo.h5")),
        ("FileChangedError", changed_text("zoo.h5")),
        ("WorkerRestarted", RESTARTED_TEXT),
    ],
)
def test_changed_and_restarted_banners_search_again(prig: PaneRig, kind: str, text: str) -> None:
    prig.run("abc")
    prig.port.part(hits(3))
    prig.port.fail(kind_error(kind))
    prig.settle()
    pane = prig.pane
    assert visible(pane.notice_banner)
    assert pane.notice_banner.message() == text
    assert [b.text() for b in pane.notice_banner.buttons()] == ["Search Again"]
    assert pane.state_page.state() == "content"
    assert prig.model.rowCount() == 3  # results kept
    assert pane.title.text() == "Search stopped · 3 matches so far"
    pane.notice_banner.buttons()[0].click()
    assert [query.text for _f, query in prig.port.starts] == ["abc", "abc"]
    assert not visible(pane.notice_banner)
    assert prig.controller.state().phase == "running"


def test_worker_unavailable(prig: PaneRig) -> None:
    prig.port.is_available = False
    restarts: list[bool] = []
    prig.pane.restartWorkerRequested.connect(lambda: restarts.append(True))
    prig.run()
    page = prig.pane.state_page
    assert page.state() == "error"
    assert page.error_state.title() == UNAVAILABLE_TITLE == "Search needs the background worker"
    assert page.error_state.message() == UNAVAILABLE_MESSAGE == "The background worker stopped."
    buttons = page.error_state.action_buttons()
    assert [b.text() for b in buttons] == [RESTART_WORKER_TEXT] == ["Restart Background Worker"]
    buttons[0].click()
    assert restarts == [True]
    prig.port.is_available = True
    prig.controller.refresh_availability()
    assert page.state() == "empty"


def test_failure_through_the_presenter(prig: PaneRig) -> None:
    prig.run("abc")
    error = plain_error("SomethingOdd", "The search could not go on.", hint="Try once more.")
    prig.port.fail(error)
    page = prig.pane.state_page
    assert page.state() == "error"
    state = page.error_state
    assert state.title() == "Cannot search this file"
    assert state.message() == "The search could not go on."
    assert state.hint() == "Try once more."
    assert [b.text() for b in state.action_buttons()] == ["Search Again"]
    assert state.copy_button().isVisible()
    state.action_buttons()[0].click()
    assert [query.text for _f, query in prig.port.starts] == ["abc", "abc"]


def test_failure_actions_reach_the_window(prig: PaneRig) -> None:
    closes: list[int] = []
    refreshes: list[int] = []
    prig.pane.closeFileRequested.connect(closes.append)
    prig.pane.refreshFileRequested.connect(refreshes.append)
    prig.run()
    prig.port.fail(plain_error("FileOpenError", "The worker cannot open zoo.h5."))
    buttons = prig.pane.state_page.error_state.action_buttons()
    assert [b.text() for b in buttons] == ["Close", "Search Again"]
    buttons[0].click()
    assert closes == [FILE[0]]
    prig.pane._on_action("refresh")
    prig.pane._on_action("close")
    prig.pane._on_action("goto_parent")
    assert refreshes == [FILE[0]]
    assert closes == [FILE[0], FILE[0]]
    assert prig.activated == [(FILE[0], "/")]


def test_query_too_long_is_shown_inline(prig: PaneRig) -> None:
    pane = prig.pane
    pane.start("q" * 257)
    assert visible(pane.field_error)
    assert pane.field_error.text() == "A search can be at most 256 characters long."
    assert prig.port.starts == []
    error_color = QColor(prig.theme.tokens.error)
    assert pane.field_error.palette().color(pane.field_error.foregroundRole()) == error_color
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Backspace)
    assert not visible(pane.field_error)
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Return)
    assert len(prig.port.starts) == 1


# ---------------------------------------------------------------------------------- keys
def test_field_keys(prig: PaneRig) -> None:
    pane = prig.pane
    tree_focus: list[bool] = []
    pane.treeFocusRequested.connect(lambda: tree_focus.append(True))
    prig.focus(pane.field)
    prig.qtbot.keyClicks(pane.field, "temp")
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Return)
    assert len(prig.port.starts) == 1
    first = prig.port.sid
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Enter)  # Return while running restarts
    assert len(prig.port.starts) == 2
    assert prig.port.cancels == 1
    assert prig.port.sid != first
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Escape)  # stops
    assert prig.controller.state().phase == "stopped"
    assert tree_focus == []
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Escape)  # not running: the tree
    assert tree_focus == [True]
    prig.port.part(hits(3))  # the stopped search: ignored
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Return)
    prig.port.part(hits(3))
    prig.settle()
    prig.qtbot.keyClick(pane.field, Qt.Key.Key_Down)
    prig.qtbot.waitUntil(pane.list.hasFocus, timeout=WAIT_MS)
    assert pane.list.currentIndex().row() == 0


def test_list_keys_activate_and_keep_the_focus(prig: PaneRig) -> None:
    pane = prig.pane
    prig.done(4)
    pane.focus_results()
    prig.qtbot.waitUntil(pane.list.hasFocus, timeout=WAIT_MS)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Return)
    assert prig.activated == [(FILE[0], "/g/d000000")]
    assert pane.list.hasFocus()
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Down)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Enter)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Down)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Return)
    assert prig.activated[1:] == [(FILE[0], "/g/d000001"), (FILE[0], "/g/d000002")]
    assert pane.list.hasFocus()
    assert pane.search_focus()
    assert pane.search_selection()
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Escape)
    prig.qtbot.waitUntil(pane.field.hasFocus, timeout=WAIT_MS)
    assert not pane.search_focus()


def test_activation_keeps_the_focus_when_the_window_moves_it(prig: PaneRig) -> None:
    pane = prig.pane
    elsewhere = QWidget(prig.host)
    elsewhere.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    elsewhere.show()
    prig.controller.activated.connect(lambda _x: elsewhere.setFocus())  # a tree taking focus
    prig.done(2)
    pane.focus_results()
    prig.qtbot.waitUntil(pane.list.hasFocus, timeout=WAIT_MS)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Return)
    assert pane.list.hasFocus()


def test_click_activates_and_modified_clicks_only_select(prig: PaneRig) -> None:
    pane = prig.pane
    prig.done(3)
    rect = pane.list.visualRect(prig.model.index(1))
    prig.qtbot.mouseClick(pane.list.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert prig.activated == [(FILE[0], "/g/d000001")]
    rect2 = pane.list.visualRect(prig.model.index(2))
    prig.qtbot.mouseClick(
        pane.list.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ShiftModifier,
        rect2.center(),
    )
    assert len(prig.activated) == 1
    assert pane.selected_rows() == [1, 2]


def test_menu_keys_and_actions(prig: PaneRig) -> None:
    pane = prig.pane
    prig.done(3)
    pane.focus_results()
    prig.qtbot.waitUntil(pane.list.hasFocus, timeout=WAIT_MS)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_Down)
    for key, mods in (
        (Qt.Key.Key_Menu, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier),
    ):
        prig.qtbot.keyClick(pane.list, key, mods)
        prig.qtbot.waitUntil(pane.menu.isVisible, timeout=WAIT_MS)
        assert pane.menu.objectName() == "searchResultsMenu"
        assert [a.text() for a in pane.menu.actions()] == ["Show in Tree", "Copy Path"]
        pane.menu.hide()
    pane.show_action.trigger()
    assert prig.activated == [(FILE[0], "/g/d000001")]
    pane.copy_action.trigger()
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert clipboard.text() == "/g/d000001"


def test_context_menu_by_mouse(prig: PaneRig) -> None:
    pane = prig.pane
    prig.done(3)
    rect = pane.list.visualRect(prig.model.index(2))
    pane._on_context_menu(rect.center())
    prig.qtbot.waitUntil(pane.menu.isVisible, timeout=WAIT_MS)
    assert pane.list.currentIndex().row() == 2
    pane.menu.hide()
    pane._on_context_menu(QPoint(5, 400))  # below the rows
    prig.qtbot.waitUntil(pane.menu.isVisible, timeout=WAIT_MS)
    pane.menu.hide()


def test_copy_of_selected_paths(prig: PaneRig) -> None:
    pane = prig.pane
    prig.run()
    prig.port.done(
        (
            SearchHit("/a/one", int(Kind.DATASET), "name"),
            SearchHit("/b\udcff/two", int(Kind.DATASET), "name"),
            SearchHit("/c/three", int(Kind.GROUP), "name"),
        )
    )
    prig.settle()
    assert not pane.copy_selection()  # nothing selected or current
    pane.focus_results()
    prig.qtbot.waitUntil(pane.list.hasFocus, timeout=WAIT_MS)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    prig.qtbot.keyClick(pane.list, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert clipboard.text() == "/a/one\n/b\\xff/two\n/c/three"
    assert pane.selected_rows() == [0, 1, 2]


def test_options_are_persisted(prig: PaneRig, settings: Settings) -> None:
    pane = prig.pane
    assert not pane.attr_names_action.isChecked()
    pane.attr_names_action.trigger()
    assert settings.search_attr_names()
    pane.attr_values_action.trigger()
    assert settings.search_attr_values()
    settings.set_search_attr_names(False)  # changed elsewhere (the Settings dialog)
    pane.options_menu.aboutToShow.emit()
    assert not pane.attr_names_action.isChecked()
    assert pane.attr_values_action.isChecked()
    pane.start("x")
    query = prig.port.starts[-1][1]
    assert (query.attr_names, query.attr_values) == (False, True)


def test_close_button_clears_and_requests_closing(prig: PaneRig) -> None:
    pane = prig.pane
    closed: list[bool] = []
    pane.closeRequested.connect(lambda: closed.append(True))
    prig.run()
    prig.port.part(hits(5))
    prig.qtbot.mouseClick(pane.close_button, Qt.MouseButton.LeftButton)
    assert closed == [True]
    assert prig.port.cancels == 1
    assert prig.model.rowCount() == 0
    assert prig.budget.used(DECODED_STRINGS) == 0
    assert pane.empty_state.title() == READY_TITLE


def test_context_changes_follow_focus_and_selection(prig: PaneRig) -> None:
    pane = prig.pane
    changes: list[bool] = []
    pane.contextChanged.connect(lambda: changes.append(True))
    prig.done(2)
    pane.focus_results()
    prig.qtbot.waitUntil(pane.list.hasFocus, timeout=WAIT_MS)
    assert changes


def test_release_releases_the_lease(qtbot: QtBot, icons_theme: Any, settings: Settings) -> None:
    r = PaneRig(qtbot, icons_theme, settings)
    try:
        r.run()
        r.port.part(hits(4))
        assert r.budget.used(DECODED_STRINGS) > 0
        r.pane.release()
        assert r.budget.used(DECODED_STRINGS) == 0
        assert r.port.cancels == 1
    finally:
        r.close()


# ---------------------------------------------------------------------------------- painting
def _accent_pixels(
    image: QImage, color: QColor, rows: tuple[int, int]
) -> list[tuple[int, int, str]]:
    """``(x, y, colour)`` of each pixel of the image rows near ``color``."""
    found: list[tuple[int, int, str]] = []
    for y in range(rows[0], rows[1]):
        for x in range(image.width()):
            c = image.pixelColor(x, y)
            if (
                abs(c.red() - color.red()) < 24
                and abs(c.green() - color.green()) < 24
                and abs(c.blue() - color.blue()) < 24
            ):
                found.append((x, y, c.name()))
    return found


@pytest.mark.parametrize("theme_name", ["light", "dark"])
@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_rows_paint_the_match_in_the_accent_colour(
    prig: PaneRig, theme_name: str, dpr: float
) -> None:
    prig.theme.set_preference(theme_name)
    prig.run("temp")
    prig.port.done(
        (
            SearchHit("/g/temperature", int(Kind.DATASET), "name"),
            SearchHit("/g/other", int(Kind.DATASET), "attr_name", "temp_units"),
            SearchHit("/g/temp_link", int(Kind.SOFT), "name"),
            SearchHit("/cycle/temp_root", int(Kind.GROUP), "name", "cycle"),
        )
    )
    prig.settle()
    # Grey anti-aliasing, as macOS draws text: a platform's subpixel text (FreeType's on Linux)
    # gives every glyph coloured fringes, and a fringe of dark text on white can come within
    # the light accent's tolerance (8 such pixels in the attribute hit's row on Linux CI).
    font = QFont(ui_font())
    font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
    prig.pane.delegate.set_font(font)
    view = prig.pane.list
    viewport = view.viewport()
    pixmap = QPixmap(viewport.size() * dpr)
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(QColor(prig.theme.tokens.base))
    viewport.render(pixmap)
    image = pixmap.toImage()
    accent = QColor(prig.theme.tokens.accent_fg)
    row = view.visualRect(prig.model.index(0))
    row1 = view.visualRect(prig.model.index(1))
    scale = int(dpr)
    assert _accent_pixels(image, accent, (row.top() * scale, (row.bottom() + 1) * scale))
    # an attribute hit has no span in its name: no accent pixels in its row
    assert _accent_pixels(image, accent, (row1.top() * scale, (row1.bottom() + 1) * scale)) == []
    # selected (focused and not) rows paint too
    view.selectAll()
    viewport.render(pixmap)
    prig.pane.focus_results()
    viewport.render(pixmap)


def test_huge_names_and_paths_paint_fast(prig: PaneRig) -> None:
    deep = "/" + "/".join(f"l{i}" for i in range(4_000))
    prig.run("n")
    prig.port.done(
        (
            SearchHit(deep + "/" + "n" * 1_000_000, int(Kind.DATASET), "name"),
            SearchHit("/" + "x" * 500_000 + "/n", int(Kind.DATASET), "name"),
            SearchHit("/g/" + "日本語" * 1_000, int(Kind.DATASET), "path"),
        )
    )
    prig.settle()
    viewport = prig.pane.list.viewport()
    viewport.repaint()
    t0 = time.perf_counter()
    viewport.repaint()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= ui_limit(50.0)


def _batch(k: int, size: int) -> list[SearchHit]:
    kinds = (int(Kind.DATASET), int(Kind.GROUP), int(Kind.SOFT), int(Kind.DATASET))
    out: list[SearchHit] = []
    for i in range(size):
        n = k * size + i
        out.append(
            SearchHit(f"/group_{n // 1_000:04d}/sub/dataset_{n:07d}", kinds[n % len(kinds)], "name")
        )
    return out


def measure_appends(icons: Any, theme: Any, *, batches: int = 40, size: int = 256) -> list[float]:
    """8.4's results append: ``batches`` batches of ``size`` hits appended to the real model
    and repainted in a 360 × 600 list (the pane's :class:`ResultsView`) with the real delegate
    (the first paint excluded, as SR3 did); one time per batch in ms (append, reservation and
    repaint)."""
    owner = QWidget()
    try:
        model = SearchResultsModel(MemoryBudget(512 * MiB), icons, owner)
        model.set_query(SearchQuery.parse("dataset"))
        delegate = SearchResultDelegate(icons, theme, ui_font())
        view = make_results_view(model, delegate, owner)
        view.resize(360, 600)
        owner.resize(360, 600)
        owner.show()
        QApplication.processEvents()
        view.viewport().repaint()
        times: list[float] = []
        for k in range(batches):
            batch = _batch(k, size)
            t0 = time.perf_counter()
            assert model.append(batch)
            view.viewport().repaint()
            times.append((time.perf_counter() - t0) * 1000.0)
        assert model.rowCount() == batches * size
        model.reset()
        return times
    finally:
        owner.close()
        shiboken6.delete(owner)


def test_results_append_timing_with_the_real_delegate(qapp: QApplication, icons_theme: Any) -> None:
    """8.4: median ≤ 16 ms, max ≤ 25 ms (strict); measured before the limit binds (8.2)."""
    times = measure_appends(icons_theme.icons, icons_theme.theme)
    assert len(times) == 40
    assert statistics.median(times) <= ui_limit(16.0), times
    assert max(times) <= ui_limit(25.0), times


def test_type_ahead_looks_at_names_only(prig: PaneRig, qapp: QApplication) -> None:
    prig.run()
    prig.port.done(
        tuple(
            SearchHit(f"/g/{name}", int(Kind.DATASET), "name")
            for name in ("alpha", "beta", "Gamma", "beta2", "ünï")
        )
    )
    prig.settle()
    view = prig.pane.list
    view.setCurrentIndex(prig.model.index(0))
    view.keyboardSearch("b")
    assert view.currentIndex().row() == 1
    view._typed_at = 0.0  # a new search: from the row after the current one
    view.keyboardSearch("b")
    assert view.currentIndex().row() == 3
    view._typed_at = 0.0
    view.keyboardSearch("g")
    assert view.currentIndex().row() == 2  # casefolded
    view._typed_at = 0.0
    view.keyboardSearch("Ü")
    assert view.currentIndex().row() == 4
    view._typed_at = 0.0
    view.keyboardSearch("zz")
    assert view.currentIndex().row() == 4
    assert prig.model.find_prefix("al", 3) == 0  # wraps
    assert prig.model.find_prefix("", 0) is None


def test_delegate_size_hint_is_one_row(prig: PaneRig) -> None:
    delegate = prig.pane.delegate
    option = QStyleOptionViewItem()
    option.rect = QRect(0, 0, 300, 10)  # type: ignore[attr-defined]  # PySide6 stub gap
    hint = delegate.sizeHint(option, prig.model.index(0))
    assert (hint.width(), hint.height()) == (300, 24)
    delegate.set_font(ui_font())
    assert delegate.sizeHint(option, prig.model.index(0)).height() == 24


def test_append_interval_constant() -> None:
    assert SEARCH_UI_APPEND_MS == 100

"""Designed states as a matrix: panel x state (contract 8.2 "test_panel_states.py", W3-B).

Panels: the tree panel (and its filter), the inspector, its attributes section, the object
summary (with the center's empty-selection page) and the welcome page. States: empty, loading
(``FakeBrowse`` with a 300 ms delay: the loading page appears only after the 120 ms delay, never
at once), partial (the memory MORE row, "Showing the first 10,000 ...", the filter's incomplete
note, "1,000+ links (counting...)") and error (an ``ErrorState`` with Details and Copy). Each
case asserts which ``StatePage`` page is visible and its exact text.

The panels are built the way the main window builds them: ``connect_browse`` first, then the
inspector and the summary (which connect themselves to the service), on one ``FakeBrowse``.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QScrollArea, QWidget
from pytestqt.exceptions import TimeoutError as QtTimeoutError
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SAttr, SDataset, SGroup, SWide
from tinyh5.core.budget import MIN_TOTAL, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.describe import CARD_GROUP, CARD_STORAGE
from tinyh5.services.recent import RecentEntry
from tinyh5.services.types import Kind
from tinyh5.ui.center.stack import EMPTY_SELECTION_TITLE, CenterStack, empty_selection_state
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.welcome import EMPTY_RECENT, WelcomePage
from tinyh5.ui.inspector.panel import EMPTY_TITLE, NO_ATTRIBUTES, InspectorPanel, partial_text
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.tree import model as model_mod
from tinyh5.ui.tree.model import (
    BADGE_ROLE,
    ERROR_ROLE,
    KIND_ROLE,
    STATE_ROLE,
    FlatTreeModel,
    RowState,
    connect_browse,
)
from tinyh5.ui.tree.panel import (
    FILTER_INCOMPLETE_NOTE,
    NO_FILES_MESSAGE,
    NO_FILES_TITLE,
    NO_MATCH_MESSAGE,
    TreePanel,
    no_match_title,
)
from tinyh5.ui.tree.view import FlatTreeView
from tinyh5.ui.widgets import states as states_mod
from tinyh5.ui.widgets.states import ErrorState, StatePage

pytestmark = pytest.mark.gui

WAIT_MS = 10_000
SLOW_MS = 300  # FakeBrowse delay of the loading cases
DEMO = "/virtual/states/demo.h5"
SPEC = SGroup(
    {
        "x": SDataset("float32", (8,), attrs={"units": "m/s"}),
        "bare": SDataset("int8", (1,)),
        "wide": SWide(5_000),
        "a": {"b": SDataset("int8", (2,))},
        "tagged": SDataset(
            "int16", (3,), attrs={"huge": SAttr(list(range(10)), truncated=True), "n": 1}
        ),
    }
)


@dataclass
class Panels:
    qtbot: QtBot
    budget: MemoryBudget
    fake: FakeBrowse
    model: FlatTreeModel
    view: FlatTreeView
    tree: TreePanel
    inspector: InspectorPanel
    summary: ObjectSummaryPage
    welcome: WelcomePage
    center: CenterStack
    window: QWidget
    states: dict[str, list[tuple[str, float]]] = field(default_factory=dict)

    def open(self, path: str = DEMO) -> int:
        fid = self.fake.open_file(path)
        self.qtbot.waitUntil(
            lambda: self.model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR), timeout=WAIT_MS
        )
        return fid

    def flat(self, fid: int, path: str) -> int:
        flat = self.model.flat_row_of(fid, path)
        assert flat is not None, path
        return flat

    def record(self, name: str, page: StatePage) -> None:
        """Timestamps of every page switch of ``page`` (``stateChanged``)."""
        log = self.states.setdefault(name, [])
        page.stateChanged.connect(lambda state: log.append((state, time.perf_counter())))


def make_panels(qtbot: QtBot, theme: Any, *, budget: MemoryBudget | None = None) -> Panels:
    budget = budget if budget is not None else MemoryBudget(512 * MiB)
    fake = FakeBrowse(budget, delay_ms=0)
    fake.add_synthetic(DEMO, SPEC)
    model = FlatTreeModel(fake, budget)
    connect_browse(model, fake)  # first: the panels below connect themselves after it
    view = FlatTreeView()
    tree = TreePanel(model, view, theme.theme)
    data_font = fallback_data_font()
    inspector = InspectorPanel(fake, theme.theme, data_font, budget)
    summary = ObjectSummaryPage(fake, model, theme.theme, theme.icons, data_font, budget=budget)
    welcome = WelcomePage(theme.theme, theme.icons)
    center = CenterStack(welcome, summary, empty_selection_state(theme.icons))
    window = QWidget()
    layout = QHBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(tree, 1)
    layout.addWidget(center, 2)
    layout.addWidget(inspector, 1)
    window.resize(1400, 800)
    window.show()
    qtbot.waitExposed(window)
    return Panels(
        qtbot, budget, fake, model, view, tree, inspector, summary, welcome, center, window
    )


def close_panels(p: Panels) -> None:
    p.inspector.popup.close()
    p.inspector.release_memory()
    p.tree.filter_controller.clear()
    p.model.close()
    p.fake.close()
    for obj in (p.window, p.model, p.fake):
        if shiboken6.isValid(obj):
            shiboken6.delete(obj)


@pytest.fixture
def panels(qtbot: QtBot, icons_theme: Any) -> Iterator[Panels]:
    p = make_panels(qtbot, icons_theme)
    try:
        yield p
    finally:
        close_panels(p)


@pytest.fixture(scope="session")
def many_attrs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A group with 12,345 attributes: core lists the first 10,000 (11.2)."""
    path = tmp_path_factory.mktemp("panel_states") / "many_attrs.h5"
    with h5py.File(path, "w", libver="latest") as f:
        group = f.create_group("g")
        for i in range(12_345):
            group.attrs[f"a{i:05d}"] = i
    return path


# ------------------------------------------------------------------ assertions
def assert_error_state(page: StatePage, title: str) -> ErrorState:
    """The error page is visible, titled ``title``, with a collapsed Details and a Copy that
    puts the full text on the clipboard."""
    assert page.state() == "error"
    assert page.currentWidget() is page.error_state
    error = page.error_state
    assert error.title() == title
    assert error.message()
    assert not error.details_visible()
    error.details_button().click()
    assert error.details_visible()
    assert error.details_widget().toPlainText()
    error.copy_button().click()
    presentation = error.presentation()
    assert presentation is not None
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    assert clipboard.text() == presentation.copy_text
    return error


def assert_loading_after_delay(
    p: Panels, name: str, page: StatePage, t0: float, *, then: str = "content"
) -> None:
    """``page`` showed the loading page no earlier than LOADING_DELAY_MS after ``t0``, then
    ``then`` when the slow result arrived."""
    log = p.states[name]
    p.qtbot.waitUntil(lambda: any(s == "loading" for s, _ in log), timeout=WAIT_MS)
    shown = next(t for s, t in log if s == "loading")
    assert (shown - t0) * 1000.0 >= states_mod.LOADING_DELAY_MS * 0.99
    assert page.currentWidget() is page.loading_state
    p.qtbot.waitUntil(lambda: page.state() == then, timeout=WAIT_MS)


# ================================================================== tree panel
def case_tree_empty(p: Panels, request: pytest.FixtureRequest) -> None:
    page = p.tree.state_page
    assert page.state() == "empty"
    assert page.currentWidget() is p.tree.empty_state
    assert p.tree.empty_state.title() == NO_FILES_TITLE == "No files open"
    assert p.tree.empty_state.message() == NO_FILES_MESSAGE
    fid = p.open()
    assert page.state() == "content"
    p.fake.close_file(fid)
    assert page.state() == "empty"


def case_tree_filter_empty(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.model.expand_row(p.flat(fid, "/wide"))  # 1,000 of 5,000 links: an incomplete group
    p.qtbot.waitUntil(lambda: p.model.incomplete_nodes() > 0, timeout=WAIT_MS)
    p.tree.filter_edit.setText("q")
    page = p.tree.state_page
    p.qtbot.waitUntil(lambda: page.state() == "empty", timeout=WAIT_MS)
    assert page.currentWidget() is p.tree.empty_state
    assert p.tree.empty_state.title() == no_match_title("q") == 'No loaded names contain "q"'
    assert p.tree.empty_state.message() == NO_MATCH_MESSAGE
    p.tree.filter_controller.clear()  # Escape / clearing restores the tree
    assert page.state() == "content"


def case_tree_loading(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.op_delays["request_page"] = SLOW_MS
    wide = p.flat(fid, "/wide")
    t0 = time.perf_counter()
    p.model.expand_row(wide)
    index = p.model.index(wide, 0)
    assert index.data(STATE_ROLE) == RowState.EXPANDED  # no flash of the loading state

    def loading() -> bool:
        return bool(p.model.index(wide, 0).data(STATE_ROLE) == RowState.LOADING)

    p.qtbot.waitUntil(loading, timeout=WAIT_MS)
    assert (time.perf_counter() - t0) * 1000.0 >= model_mod.LOADING_DELAY_MS * 0.99
    assert p.tree.state_page.state() == "content"  # rows show their own loading state
    p.qtbot.waitUntil(lambda: not loading(), timeout=WAIT_MS)
    assert p.model.index(wide, 0).data(STATE_ROLE) == RowState.EXPANDED
    # an opening file: a skeleton badge, then "Still opening (slow storage)…"
    p.fake.add_synthetic("/virtual/states/slow.h5", SPEC)
    p.fake.op_delays["open_file"] = SLOW_MS
    other = p.fake.open_file("/virtual/states/slow.h5")
    row = p.flat(other, "/")
    assert p.model.index(row, 0).data(STATE_ROLE) == RowState.LOADING
    assert p.model.index(row, 1).data(BADGE_ROLE) is None
    p.qtbot.waitUntil(
        lambda: p.model.index(row, 1).data(BADGE_ROLE) == "Still opening (slow storage)…",
        timeout=WAIT_MS,
    )
    p.qtbot.waitUntil(lambda: p.model.file_kind(other) == Kind.FILE, timeout=WAIT_MS)


def case_tree_partial(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.model.expand_row(p.flat(fid, "/wide"))
    p.qtbot.waitUntil(
        lambda: p.tree.footer_text() == "1,000 of 5,000 links loaded in /wide", timeout=WAIT_MS
    )
    assert p.tree.footer.isVisible()
    # the filter's partial note
    p.tree.filter_edit.setText("c000012")  # c0000120 .. c0000129
    p.qtbot.waitUntil(lambda: FILTER_INCOMPLETE_NOTE in p.tree.footer_text(), timeout=WAIT_MS)
    assert p.tree.footer_text().startswith("10 matches in ")
    assert p.tree.state_page.state() == "content"


def case_tree_partial_memory(p: Panels, request: pytest.FixtureRequest) -> None:
    theme = request.getfixturevalue("icons_theme")
    p = make_panels(p.qtbot, theme, budget=MemoryBudget(MIN_TOTAL))  # decoded_strings ~52 KB
    try:
        fid = p.open()
        wide = p.flat(fid, "/wide")
        p.model.expand_row(wide)
        more = p.model.index(wide + 1, 0)
        p.qtbot.waitUntil(lambda: more.data(KIND_ROLE) == Kind.MORE_AFTER, timeout=WAIT_MS)
        assert more.data() == "Memory budget reached: 0 links shown"
        assert p.tree.state_page.state() == "content"
        assert p.tree.footer_text() == "0 links loaded in /wide (more not loaded yet)"
    finally:
        close_panels(p)


def case_tree_error(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.fail("request_page", path="/a")
    flat = p.flat(fid, "/a")
    p.model.expand_row(flat)
    index = p.model.index(flat, 0)
    p.qtbot.waitUntil(lambda: index.data(STATE_ROLE) == RowState.ERROR, timeout=WAIT_MS)
    error = index.data(ERROR_ROLE)
    assert error is not None
    assert error.kind == "CorruptFileError"
    assert p.model.index(flat, 1).data(BADGE_ROLE) == "can't list links"
    # never only an icon: the inspector shows the page error with Details and Copy
    p.inspector.show_page_error(fid, "/a", error)
    assert_error_state(p.inspector.overview_page, "Part of this file is damaged")
    p.center.show_page_error(fid, "/a", error)
    p.qtbot.waitUntil(lambda: p.summary.page_error_panel is not None, timeout=WAIT_MS)
    assert p.summary.page_error_panel is not None
    banner = p.summary.page_error_panel.banner
    assert banner.message().startswith("Part of this file is damaged: ")
    assert error.user_message in banner.message()
    labels = [b.text().replace("&", "") for b in banner.buttons()]
    assert "Retry" in labels


# ================================================================== inspector
def case_inspector_empty(p: Panels, request: pytest.FixtureRequest) -> None:
    page = p.inspector.state
    assert page.state() == "empty"
    assert page.currentWidget() is p.inspector.empty_state
    assert p.inspector.empty_state.title() == EMPTY_TITLE == "Select an object to inspect it"
    fid = p.open()
    p.inspector.show_object(fid, "/x")
    assert page.state() == "content"
    p.inspector.clear()
    assert page.state() == "empty"


def case_inspector_loading(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.op_delays["inspect"] = SLOW_MS
    page = p.inspector.overview_page
    p.record("overview", page)
    t0 = time.perf_counter()
    p.inspector.show_object(fid, "/x")
    assert page.state() != "loading"  # not at once
    assert page.loading_pending()
    assert_loading_after_delay(p, "overview", page, t0)
    info = p.inspector.info()
    assert info is not None
    assert info.path == "/x"


def case_inspector_error(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.fail("inspect", path="/x")
    p.inspector.show_object(fid, "/x")
    page = p.inspector.overview_page
    p.qtbot.waitUntil(lambda: page.state() == "error", timeout=WAIT_MS)
    assert_error_state(page, "Part of this file is damaged")


# ================================================================== attributes
def case_attributes_empty(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.inspector.show_object(fid, "/bare")
    page = p.inspector.attributes_page
    p.qtbot.waitUntil(lambda: page.state() == "empty", timeout=WAIT_MS)
    assert page.currentWidget() is page.empty_state
    assert page.empty_state.title() == NO_ATTRIBUTES == "No attributes"


def case_attributes_loading(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.op_delays["list_attrs"] = SLOW_MS
    page = p.inspector.attributes_page
    p.record("attributes", page)
    t0 = time.perf_counter()
    p.inspector.show_object(fid, "/x")
    assert page.state() != "loading"
    assert_loading_after_delay(p, "attributes", page, t0)
    assert p.inspector.attributes_model.rowCount() == 1


def case_attributes_partial(p: Panels, request: pytest.FixtureRequest) -> None:
    many_attrs: Path = request.getfixturevalue("many_attrs")
    fid = p.open(str(many_attrs))
    p.inspector.show_object(fid, "/g")
    page = p.inspector.attributes_page
    note = p.inspector.attributes_note
    p.qtbot.waitUntil(lambda: page.state() == "content" and note.isVisible(), timeout=WAIT_MS)
    assert note.text() == partial_text(10_000, 12_345)
    assert note.text() == "Showing the first 10,000 of 12,345 attributes."
    assert p.inspector.attributes_model.rowCount() == 10_000


def case_attributes_error(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.fail("list_attrs", path="/x")
    p.inspector.show_object(fid, "/x")
    page = p.inspector.attributes_page
    p.qtbot.waitUntil(lambda: page.state() == "error", timeout=WAIT_MS)
    assert_error_state(page, "Part of this file is damaged")


# ================================================================== summary / center
def case_summary_empty(p: Panels, request: pytest.FixtureRequest) -> None:
    assert p.center.page() == "welcome"  # no file open
    fid = p.open()
    p.center.show_empty()  # files open, nothing selected
    assert p.center.page() == "empty"
    assert p.center.currentWidget() is p.center.empty
    empty = p.center.empty
    assert empty.title() == EMPTY_SELECTION_TITLE
    assert empty.title() == "Select an object in the tree to see its summary"
    p.center.show_summary(fid, "/x")
    assert p.center.page() == "summary"


def case_summary_loading(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.op_delays["inspect"] = SLOW_MS
    page = p.summary.state
    p.record("summary", page)
    t0 = time.perf_counter()
    p.center.show_summary(fid, "/x")
    assert page.state() != "loading"
    assert_loading_after_delay(p, "summary", page, t0)
    assert p.summary.info() is not None


def case_summary_partial(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.op_delays["request_count"] = SLOW_MS
    p.model.expand_row(p.flat(fid, "/wide"))
    p.qtbot.waitUntil(lambda: p.model.group_stats(fid, "/wide") is not None, timeout=WAIT_MS)
    p.center.show_summary(fid, "/wide")

    def links() -> str | None:
        card = p.summary.card(CARD_GROUP)
        if card is None or card.rows is None:
            return None
        return card.rows.value_text("Links")

    p.qtbot.waitUntil(lambda: links() == "1,000+ links (counting...)", timeout=WAIT_MS)
    assert p.summary.state.state() == "content"
    p.qtbot.waitUntil(lambda: links() == "5,000 links", timeout=WAIT_MS)


def case_summary_error(p: Panels, request: pytest.FixtureRequest) -> None:
    fid = p.open()
    p.fake.fail("inspect", path="/x")
    p.center.show_summary(fid, "/x")
    page = p.summary.state
    p.qtbot.waitUntil(lambda: page.state() == "error", timeout=WAIT_MS)
    assert_error_state(page, "Part of this file is damaged")


# ================================================================== welcome
def case_welcome_empty(p: Panels, request: pytest.FixtureRequest) -> None:
    p.welcome.set_recent([])
    assert p.center.currentWidget() is p.welcome
    assert p.welcome.recent_rows() == []
    assert p.welcome.empty_recent.isVisible()
    assert p.welcome.empty_recent.text() == EMPTY_RECENT == "Files you open appear here."


def case_welcome_content(p: Panels, request: pytest.FixtureRequest) -> None:
    entries = [
        RecentEntry("/data/run 1/a.h5", True),
        RecentEntry("/data/gone.h5", False),
        RecentEntry("/net/slow.h5", None),  # the stat probe has not answered: shown normally
    ]
    p.welcome.set_recent(entries)
    rows = p.welcome.recent_rows()
    assert [r.entry for r in rows] == entries
    assert [r.missing for r in rows] == [False, True, False]
    assert not p.welcome.empty_recent.isVisible()
    # new rows are shown on the next pass (QLayout shows added children queued)
    assert [r.tag.isHidden() for r in rows] == [True, False, True]
    assert rows[1].tag.text() == "Missing"


# ================================================================== the matrix
PanelCase = Callable[[Panels, pytest.FixtureRequest], None]
CASES: dict[tuple[str, str], PanelCase] = {
    ("tree", "empty"): case_tree_empty,
    ("tree", "loading"): case_tree_loading,
    ("tree", "partial"): case_tree_partial,
    ("tree", "partial-memory"): case_tree_partial_memory,
    ("tree", "error"): case_tree_error,
    ("filter", "empty"): case_tree_filter_empty,
    ("inspector", "empty"): case_inspector_empty,
    ("inspector", "loading"): case_inspector_loading,
    ("inspector", "error"): case_inspector_error,
    ("attributes", "empty"): case_attributes_empty,
    ("attributes", "loading"): case_attributes_loading,
    ("attributes", "partial"): case_attributes_partial,
    ("attributes", "error"): case_attributes_error,
    ("summary", "empty"): case_summary_empty,
    ("summary", "loading"): case_summary_loading,
    ("summary", "partial"): case_summary_partial,
    ("summary", "error"): case_summary_error,
    ("welcome", "empty"): case_welcome_empty,
    ("welcome", "content"): case_welcome_content,
}


@pytest.mark.parametrize(("panel", "state"), list(CASES), ids=[f"{a}-{b}" for a, b in CASES])
def test_panel_state(
    panels: Panels,
    panel: str,
    state: str,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_mod, "OPEN_SLOW_MS", 50)
    CASES[(panel, state)](panels, request)


# ================================================================== the default window layout
def _sideways(area: QScrollArea) -> list[str]:
    """What makes ``area`` scroll sideways, and buttons outside its viewport."""
    problems = []
    if area.horizontalScrollBar().maximum() > 0:
        problems.append(f"scrolls sideways by {area.horizontalScrollBar().maximum()} px")
    viewport = area.viewport()
    for button in area.widget().findChildren(QPushButton):
        if button.isVisibleTo(area.widget()):
            rect = button.rect().translated(button.mapTo(viewport, button.rect().topLeft()))
            if not viewport.rect().contains(rect):
                problems.append(f"button {button.text()!r} at {rect.x()}..{rect.right()}")
    return problems


def _shown_texts(root: QWidget) -> list[str]:
    return [lab.text() for lab in root.findChildren(QLabel) if lab.isVisibleTo(root)]


def test_failed_opens_fit_the_default_window_layout(
    qtbot: QtBot,
    make_main_window: Callable[..., Any],
    settings: Any,
    ci_fixture_path: Callable[[str], Path],
    tmp_path: Path,
) -> None:
    """At the default layout the Inspector (320 px) showed a failed open's Close, Try Again and
    Details with Copy off-screen, a 40-character name pushed every value out of view, and a
    file that cannot be opened at all was told "Other objects in the file may still be
    readable." (review). The dataset is shown on its Summary tab, chosen before the window is
    built (M3 7 #1: M2 tests that expect a dataset's summary)."""
    from tests.ui.test_main_window import go, open_file, roomy

    settings.set_dataset_tab("summary")
    main_window = make_main_window()

    w = main_window
    inspector, summary = w.inspector(), w.summary()
    area = inspector.findChild(QScrollArea, "inspectorScroll")
    assert area is not None
    assert inspector.width() == 320

    def settled(check: Callable[[], list[str]]) -> list[str]:
        # The panes' layout runs from posted events: a check made at once, before the splitter
        # and the scroll area resized, saw no sideways scroll that was there a moment later (M5b
        # wave 3 gate: a quoted 25-character file name scrolled the Inspector by 51 px).
        for _ in range(3):
            QCoreApplication.sendPostedEvents()
            QCoreApplication.processEvents()
        with contextlib.suppress(QtTimeoutError):
            qtbot.waitUntil(lambda: not check(), timeout=2_000)
        return check()

    page = inspector.overview_page
    error = page.error_state

    def failed_open(name: str) -> None:
        fid = open_file(qtbot, w, ci_fixture_path(name))
        title = f"Cannot open '{name}'"
        qtbot.waitUntil(lambda: page.state() == "error" and error.title() == title, timeout=WAIT_MS)
        qtbot.waitUntil(lambda: summary.state.error_state.title() == title, timeout=WAIT_MS)
        assert [b.text() for b in error.action_buttons()] == ["Close", "Try Again"]
        assert not settled(lambda: _sideways(area)), name
        for root in (inspector, summary):
            assert not any("may still be readable" in t for t in _shown_texts(root)), name
        w.services.browse.close_file(fid)
        qtbot.waitUntil(lambda: inspector.state.state() == "empty", timeout=WAIT_MS)

    failed_open("bad_hdf4.hdf")
    failed_open("bad_truncated_noopen.h5")
    path = tmp_path / "longnames.h5"
    name = "temperature_measurements_north_array_v2x"
    with h5py.File(path, "w") as f:
        f.create_dataset(name, data=[1, 2, 3])
    fid = open_file(qtbot, w, path)
    go(qtbot, w, fid, "/" + name)
    qtbot.waitUntil(lambda: inspector.overview.value_text("Path") == "/" + name, timeout=WAIT_MS)
    assert not settled(lambda: _sideways(area))
    # The summary: at the product's default 1200 x 800 window. On the 800 px offscreen screen
    # the center keeps 194 px, below the 240 px the window guarantees it (_CENTER_MIN_WIDTH),
    # and a dataset's Storage card needs 230. The summary is filled by its own inspect job,
    # which can land before or after the Inspector's, so wait for this dataset's Storage card:
    # a check made earlier sees the previous object (M3 wave-1 gate: it passed only then).
    roomy(qtbot, w)
    assert inspector.width() == 320

    def storage_card_shown() -> bool:
        card = summary.scroll_area.widget().findChild(QWidget, f"card:{CARD_STORAGE}")
        return summary.current() == (fid, "/" + name) and card is not None and card.isVisible()

    qtbot.waitUntil(storage_card_shown, timeout=WAIT_MS)
    assert not settled(lambda: _sideways(summary.scroll_area))

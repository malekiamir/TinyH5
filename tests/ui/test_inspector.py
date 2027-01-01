"""InspectorPanel with FakeBrowse (contract 4.7, 8.2): Overview per kind on zoo.h5, stale
results, the NodeInfo LRU and its budget, page/inspect/file errors, links reachable by Tab,
storage size computed by the worker, Fields of compound types, Copy as code; and (M3 8.2) the
code view following the grid selection while visible (coalesced, caught up when shown, the
newer of an attribute and a grid selection winning)."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
import shiboken6
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget
from pytestqt.exceptions import TimeoutError as QtTimeoutError
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SDataset, SGroup, SLink
from tests.fakes.grid import FakeGrid
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import MiB, fmt_bytes
from tinyh5.services.codegen import snippet_for
from tinyh5.services.describe import (
    FIELDS_MAX_LINES,
    OverviewRow,
    display_text,
    overview_rows,
)
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.gridgeom import GridSelection, SliceSpec
from tinyh5.services.ports import GridPort
from tinyh5.services.settings import Settings
from tinyh5.services.types import AttrList, FileOpenFailed, Inspected
from tinyh5.ui.errors import ErrorPresenter
from tinyh5.ui.grid.panel import GridPanel
from tinyh5.ui.inspector import panel as panel_module
from tinyh5.ui.inspector.overview import (
    DISPLAY_TEXT_MAX,
    ELLIPSIS,
    ZWSP,
    FieldsBlock,
    LinkLabel,
    OverviewSection,
    TokenLabel,
    breakable,
    elide_middle,
    unbreakable,
)
from tinyh5.ui.inspector.panel import (
    CODE_LINE_EDGE,
    CODE_LINE_MAX,
    CODE_SHORTENED_NOTE,
    EMPTY_TITLE,
    LRU_ENTRIES,
    STORAGE_WORKER_STOPPED,
    VIEW,
    InspectorPanel,
    display_code,
)
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = [
    pytest.mark.gui,
    # Offscreen, showing a Qt.Popup (the value popup) warns that keyboard grabs and raise()
    # are not supported: platform noise like the ini's "propagateSizeHints" entry.
    pytest.mark.qt_log_ignore(
        "This plugin does not support grabbing the keyboard",
        "This plugin does not support raise",
    ),
]

WAIT_MS = 10_000


@dataclass
class Env:
    fake: FakeBrowse
    panel: InspectorPanel
    budget: MemoryBudget
    qtbot: QtBot

    def open(self, path: str | Path) -> int:
        file_id = self.fake.open_file(str(path))
        self.qtbot.waitUntil(lambda: self.fake.file_info(file_id) is not None, timeout=WAIT_MS)
        return file_id

    def show(self, file_id: int, path: str) -> None:
        self.panel.show_object(file_id, path)
        self.wait_loaded(path)

    def wait_loaded(self, path: str) -> None:
        panel = self.panel

        def done() -> bool:
            info = panel.info()
            return (
                info is not None
                and info.path == path
                and not panel._inspect.active
                and not panel._attrs.active
            )

        self.qtbot.waitUntil(done, timeout=WAIT_MS)


def make_env(
    qtbot: QtBot, icons_theme, budget: MemoryBudget | None = None, *, width: int = 420
) -> Iterator[Env]:
    budget = budget if budget is not None else MemoryBudget(256 * MiB)
    fake = FakeBrowse(budget)
    panel = InspectorPanel(fake, icons_theme.theme, fallback_data_font(), budget)
    qtbot.addWidget(panel)
    panel.resize(width, 900)
    panel.show()
    try:
        yield Env(fake, panel, budget, qtbot)
    finally:
        panel.release_memory()
        fake.close()


@pytest.fixture
def env(qtbot: QtBot, icons_theme, request: pytest.FixtureRequest) -> Iterator[Env]:
    """``@pytest.mark.parametrize("env", [total], indirect=True)`` picks the budget total."""
    total = getattr(request, "param", 256 * MiB)
    yield from make_env(qtbot, icons_theme, MemoryBudget(total))


#: The Inspector's width in the default window layout (280 | 598 | 320 px).
DEFAULT_WIDTH = 320


@pytest.fixture
def narrow(qtbot: QtBot, icons_theme) -> Iterator[Env]:
    """The panel at its width in the default window layout."""
    yield from make_env(qtbot, icons_theme, width=DEFAULT_WIDTH)


@pytest.fixture
def zoo(ci_fixture_path) -> Path:
    return ci_fixture_path("zoo.h5")


def eventually(qtbot: QtBot, problems: Callable[[], list[str]], timeout: int = 2_000) -> list[str]:
    """``problems()`` once it reports none (layouts settle over a few event-loop passes), or
    what it still reports after ``timeout`` ms."""
    with contextlib.suppress(QtTimeoutError):
        qtbot.waitUntil(lambda: not problems(), timeout=timeout)
    return problems()


# ------------------------------------------------------------------ states
def test_nothing_selected_shows_the_empty_state(env: Env) -> None:
    assert env.panel.objectName() == "inspectorPanel"
    assert env.panel.state.state() == "empty"
    assert env.panel.empty_state.title() == EMPTY_TITLE == "Select an object to inspect it"
    assert env.panel.current() is None


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/", "group"),
        ("/groups/compact_3", "group"),
        ("/dtypes/int32", "dataset"),
        ("/dtypes/compound_nested", "dataset"),
        ("/shapes/scalar_f8", "dataset"),
        ("/shapes/null_f4", "dataset"),
        ("/shapes/zero_2d", "dataset"),
        ("/types/enum_t", "named datatype"),
        ("/links/soft", "soft link → dataset"),
        ("/links/external", "external link → dataset"),
        ("/links/soft_broken", "broken link"),
        ("/vds/missing", "dataset"),
        ("/netcdf/temperature", "dataset"),
        ("/filters/blosc", "dataset"),
    ],
)
def test_overview_for_each_kind_on_zoo(env: Env, zoo: Path, path: str, kind: str) -> None:
    file_id = env.open(zoo)
    env.show(file_id, path)
    panel = env.panel
    info = panel.info()
    assert info is not None
    assert panel.overview_page.state() == "content"
    expected = overview_rows(info, budget_total=env.budget.total)
    assert list(panel.overview.rows()) == expected
    assert panel.overview.value_text("Path") == display_text(info.path)
    assert panel.overview.value_text("Kind") == kind
    for row in expected:  # one value widget per row
        assert panel.overview.value_widget(row.label) is not None
    assert panel.current() == (file_id, path)
    snippet = panel.snippet()
    assert snippet is not None
    assert snippet.startswith("import h5py")
    assert panel.attributes_page.state() in ("content", "empty")


def test_severity_rows_show_the_icon_colour_and_hint(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/vds/missing")
    box = env.panel.overview.value_widget("Virtual sources")
    assert box is not None
    labels = box.findChildren(TokenLabel)
    value = next(lab for lab in labels if lab.role() == "warning")
    assert value.color() == LIGHT.warning
    hint = next(lab for lab in labels if "missing" in lab.text() and lab is not value)
    assert hint.text().startswith("1 source file of this virtual dataset is missing")


def test_stale_results_are_dropped_on_fast_selection(env: Env, zoo: Path, monkeypatch) -> None:
    file_id = env.open(zoo)
    env.fake.delay_ms = 30
    shown: list[str] = []
    original = OverviewSection.set_rows

    def record(self, rows, **kwargs):
        shown.append(rows[0].value if rows else "")
        return original(self, rows, **kwargs)

    monkeypatch.setattr(OverviewSection, "set_rows", record)
    paths = [f"/dtypes/{n}" for n in ("int8", "int16", "int32", "int64", "uint8", "uint16")]
    paths += [f"/shapes/{n}" for n in ("scalar_f8", "zero_1d", "five_d", "six_d", "null_f4")]
    paths += [f"/netcdf/{n}" for n in ("lat", "lon", "time", "nv", "height", "time_bnds")]
    paths += ["/layouts/compact", "/layouts/contiguous", "/images/gray"]
    assert len(paths) == 20
    for path in paths:
        env.panel.show_object(file_id, path)
    env.wait_loaded(paths[-1])
    assert shown == [display_text(paths[-1])]
    # a late result of an earlier request is ignored even if it reaches the panel
    old = env.fake.calls("inspect")[0]
    info = env.panel.info()
    assert info is not None
    stale = dataclasses.replace(info, path=paths[0])
    env.fake.inspected.emit(Inspected(old.token, VIEW, file_id, paths[0], stale, 100))
    assert env.panel.info() is info
    assert shown == [display_text(paths[-1])]


def test_lru_answers_back_at_once_and_charges_decoded_strings(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    before = env.budget.used(DECODED_STRINGS)
    env.show(file_id, "/dtypes/int32")
    env.show(file_id, "/dtypes/float64")
    assert env.panel.cached_entries() == 2
    assert env.budget.used(DECODED_STRINGS) > before
    env.fake.op_delays["inspect"] = 400
    env.panel.show_object(file_id, "/dtypes/int32")
    info = env.panel.info()  # from the cache, before the fresh inspect answers
    assert info is not None
    assert info.path == "/dtypes/int32"
    assert env.panel.overview.value_text("Path") == "/dtypes/int32"
    env.wait_loaded("/dtypes/int32")

    # 32 MiB: decoded_strings holds 1.6 MiB, so the LRU and the lists must fit in it


@pytest.mark.parametrize("env", [32 * MiB], indirect=True)
def test_lru_keeps_32_entries_and_never_borrows(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    names = [
        *(f"/dtypes/{n}" for n in ("int8", "int16", "int32", "int64", "uint8", "uint16")),
        *(f"/dtypes/{n}" for n in ("uint32", "uint64", "float16", "float32", "float64")),
        *(f"/dtypes/{n}" for n in ("bool", "complex64", "complex128", "be_i4", "be_f8")),
        *(f"/shapes/{n}" for n in ("scalar_f8", "zero_1d", "zero_2d", "five_d", "six_d")),
        *(f"/netcdf/{n}" for n in ("lat", "lon", "time", "nv", "height", "time_bnds")),
        *(f"/images/{n}" for n in ("gray", "rgb", "stack", "large")),
        *(f"/layouts/{n}" for n in ("compact", "contiguous", "resizable")),
    ]
    assert len(names) > LRU_ENTRIES
    for path in names:
        env.show(file_id, path)
        snapshot = env.budget.snapshot()
        assert DECODED_STRINGS not in snapshot.over_limit
    assert env.panel.cached_entries() == LRU_ENTRIES
    env.fake.close_file(file_id)
    env.qtbot.waitUntil(lambda: env.panel.cached_entries() == 0, timeout=WAIT_MS)
    assert env.budget.used(DECODED_STRINGS) == 0
    assert env.panel.state.state() == "empty"


# ------------------------------------------------------------------ errors
def test_forced_page_failure_shows_the_error_state(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    error = plain_error(
        "CorruptFileError",
        "'zoo.h5' is damaged or truncated at '/groups'.",
        hint="Other objects in the file may still be readable.",
        detail="injected: H5Literate failed",
    )
    retried: list[object] = []
    env.panel.retryPageRequested.connect(retried.append)
    env.panel.show_page_error(file_id, "/groups", error)
    env.wait_loaded("/groups")
    panel = env.panel
    assert panel.overview_page.state() == "error"
    state = panel.overview_page.error_state
    p = ErrorPresenter.present(error, context="page")
    assert state.title() == p.title == "Part of this file is damaged"
    assert state.message() == error.user_message
    assert state.details_button().isVisible()
    state.details_button().click()
    assert state.details_visible()
    assert "injected: H5Literate failed" in state.details_widget().toPlainText()
    state.copy_button().click()
    assert QGuiApplication.clipboard().text() == error.full_text()
    assert [b.text() for b in state.action_buttons()] == ["Retry"]
    state.action_buttons()[0].click()
    assert retried == [(file_id, "/groups")]
    assert panel.attributes_page.state() in ("content", "empty")  # attributes still loaded


def test_inspect_failure_shows_object_error_and_retry_reloads(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.fake.fail("inspect", path="/dtypes/int32")
    env.panel.show_object(file_id, "/dtypes/int32")
    qtbot = env.qtbot
    qtbot.waitUntil(lambda: env.panel.overview_page.state() == "error", timeout=WAIT_MS)
    state = env.panel.overview_page.error_state
    assert state.title() == "Part of this file is damaged"
    assert env.panel.code_page.state() == "empty"
    state.action_buttons()[0].click()  # Retry
    env.wait_loaded("/dtypes/int32")
    assert env.panel.overview_page.state() == "content"


def test_file_changed_error_offers_refresh_and_close(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    error = plain_error(
        "FileChangedError",
        "'zoo.h5' cannot be read because the file changed on disk after it was opened.",
        hint="Use Refresh to read the file again.",
    )
    env.fake.fail("inspect", path="/dtypes/int8", error=error)
    env.panel.show_object(file_id, "/dtypes/int8")
    env.qtbot.waitUntil(lambda: env.panel.overview_page.state() == "error", timeout=WAIT_MS)
    buttons = env.panel.overview_page.error_state.action_buttons()
    assert [b.text() for b in buttons] == ["Refresh File", "Close File"]
    buttons[0].click()
    assert env.fake.calls("refresh_file")[-1].args == {"file_id": file_id}
    env.wait_loaded("/dtypes/int8")  # the refreshed file is inspected again
    env.fake.fail("inspect", path="/dtypes/int8", error=error)
    env.panel.show_object(file_id, "/dtypes/int8")
    env.qtbot.waitUntil(lambda: env.panel.overview_page.state() == "error", timeout=WAIT_MS)
    env.panel.overview_page.error_state.action_buttons()[1].click()
    assert env.fake.calls("close_file")[-1].args == {"file_id": file_id}
    assert env.panel.state.state() == "empty"


def test_failed_open_shows_the_file_error_and_try_again(env: Env, zoo: Path) -> None:
    failures: list[FileOpenFailed] = []
    env.fake.fileOpenFailed.connect(failures.append)
    env.fake.fail("open_file", path=str(zoo))
    file_id = env.fake.open_file(str(zoo))
    env.qtbot.waitUntil(lambda: bool(failures), timeout=WAIT_MS)
    env.panel.show_file_error(failures[0].error)
    panel = env.panel
    assert panel.overview_page.state() == "error"
    assert panel.overview_page.error_state.title() == "Cannot open 'zoo.h5'"
    assert not panel.attributes_page.isVisibleTo(panel)
    assert not panel.code_page.isVisibleTo(panel)
    assert panel.current() == (file_id, "/")
    buttons = panel.overview_page.error_state.action_buttons()
    assert [b.text() for b in buttons] == ["Close", "Try Again"]
    buttons[1].click()  # the fake opens the failed file again under the same id
    env.wait_loaded("/")
    assert panel.overview_page.state() == "content"
    assert panel.attributes_page.isVisibleTo(panel)


def test_selecting_an_opening_file_waits_then_inspects(env: Env, zoo: Path) -> None:
    env.fake.op_delays["open_file"] = 400
    file_id = env.fake.open_file(str(zoo))
    env.panel.show_object(file_id, "/")
    assert env.panel.state.loading_pending()
    env.qtbot.waitUntil(lambda: env.panel.state.state() == "loading", timeout=WAIT_MS)
    env.wait_loaded("/")
    assert env.panel.state.state() == "content"


def test_closing_the_shown_file_clears_the_panel(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    assert env.budget.used(DECODED_STRINGS) > 0
    env.fake.close_file(file_id)
    assert env.panel.state.state() == "empty"
    assert env.panel.current() is None
    assert env.budget.used(DECODED_STRINGS) == 0


def test_external_link_note_is_shown_with_retry(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.fake.op_delays["inspect"] = 200
    env.panel.show_object(file_id, "/links/external")
    token = env.fake.calls("inspect")[-1].token
    info = dataclasses.replace(
        env.fake._inspect(env.fake._files[file_id], "/links/external"), target_kind=None
    )
    note = "The target file's storage did not answer within 1 s, so it was not opened."
    env.fake.inspected.emit(Inspected(token, VIEW, file_id, "/links/external", info, 64, note))
    banner = env.panel.note_banner
    assert banner.isVisibleTo(env.panel)
    assert banner.message() == note
    calls = len(env.fake.calls("inspect"))
    banner.buttons()[0].click()  # Retry
    assert len(env.fake.calls("inspect")) == calls + 1


# ------------------------------------------------------------------ links and keyboard
def test_tab_reaches_an_overview_link_and_enter_navigates(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/netcdf/temperature")
    links = env.panel.overview.links()
    assert [link.target for link in links] == ["/netcdf/time", "/netcdf/lat", "/netcdf/lon"]
    link = links[0]
    assert link.font().underline()
    assert link.color() == LIGHT.accent_fg
    assert link.focusPolicy() == Qt.FocusPolicy.StrongFocus
    flags = link.textInteractionFlags()
    assert flags & Qt.TextInteractionFlag.LinksAccessibleByKeyboard
    navigated: list[object] = []
    env.panel.navigateRequested.connect(navigated.append)
    env.panel.activateWindow()
    env.qtbot.waitUntil(env.panel.isActiveWindow, timeout=WAIT_MS)
    path_value = env.panel.overview.value_widget("Path")
    assert path_value is not None
    path_value.setFocus(Qt.FocusReason.OtherFocusReason)
    for _ in range(40):
        if QApplication.focusWidget() is link:
            break
        env.qtbot.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
    assert QApplication.focusWidget() is link
    env.qtbot.keyClick(link, Qt.Key.Key_Return)
    assert navigated == [(file_id, "/netcdf/time")]


def test_link_colour_follows_the_theme(env: Env, zoo: Path, icons_theme) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/links/soft")
    link = env.panel.overview.links()[0]
    assert link.target == "/dtypes/int32"
    icons_theme.theme.set_preference("dark")
    env.qtbot.waitUntil(
        lambda: link.palette().color(link.foregroundRole()).name() == DARK.accent_fg,
        timeout=WAIT_MS,
    )


def test_copy_value_and_breakable_paths(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/dtypes/int32")
    assert env.panel.overview.copy_value("Path")
    assert QGuiApplication.clipboard().text() == "/dtypes/int32"
    assert not env.panel.overview.copy_value("No such row")
    deep = "/" + "/".join(f"level{i:04d}" for i in range(1024))
    shown = breakable(deep)
    assert ZWSP in shown
    assert unbreakable(shown) == deep
    assert breakable("short") == "short"


def test_long_path_value_wraps_instead_of_widening(qtbot: QtBot, icons_theme) -> None:
    section = OverviewSection(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(section)
    deep = "/" + "/".join(f"level{i:04d}" for i in range(1024))
    section.set_rows([OverviewRow("Path", deep, mono=True)])
    section.resize(400, 200)
    section.show()
    label = section.value_widget("Path")
    assert isinstance(label, TokenLabel)
    assert label.copy_text == deep
    assert label.minimumSizeHint().width() < 400


#: Row sets that differ in every kind of value widget: plain, mono, link, hint, severity, block.
ROW_SETS = {
    "plain": [
        OverviewRow("Path", "/a/first/object", mono=True),
        OverviewRow("Kind", "Dataset"),
        OverviewRow("Shape", "10 x 10"),
        OverviewRow("Note", "a longer value that wraps in a narrow panel " * 3),
    ],
    "other plain": [
        OverviewRow("Path", "/b", mono=True),
        OverviewRow("Kind", "Group"),
        OverviewRow("Members", "3", full="3 members"),
    ],
    "mixed": [
        OverviewRow("Path", "/c/link", mono=True),
        OverviewRow("Target", "/a/first/object", mono=True, link="/a/first/object"),
        OverviewRow("Shape", "10 x 10", hint="converted"),
        OverviewRow("Filter", "missing", severity="warning", hint="install it"),
        OverviewRow("Fields", "compound (2 fields)\n  x: int32\n  y: int32", mono=True),
        OverviewRow("Kind", "Dataset", mono=True),
    ],
    "other link": [
        OverviewRow("Path", "/c/link", mono=True),
        OverviewRow("Target", "/b", mono=True, link="/b"),
        OverviewRow("Shape", "10 x 10", hint="converted"),
        OverviewRow("Parent", "/c", mono=True, link="/c"),
    ],
    "none": [],
}


def _looks(section: OverviewSection) -> list[tuple[object, ...]]:
    """What the section shows, cell by cell: each label's place, text, colours, font and what it
    copies and reads out."""
    out: list[tuple[object, ...]] = []
    for w in section.findChildren(QWidget):
        if not w.isVisibleTo(section):
            continue
        at = w.mapTo(section, w.rect().topLeft()).toTuple(), w.size().toTuple()
        text = (w.text(), w.copy_text, w.role()) if isinstance(w, TokenLabel) else ()
        names = (w.accessibleName(), w.accessibleDescription(), w.toolTip())
        out.append((at, type(w).__name__, text, names, w.font().toString(), w.focusPolicy().name))
    return sorted(out, key=repr)


def _order(section: OverviewSection) -> tuple[list[str], list[str]]:
    """The section's shown widgets in the order a screen reader takes them (the children's), and
    those that Tab stops at, in its order."""

    def name(w: QWidget) -> str:
        return w.text() if isinstance(w, TokenLabel) else w.accessibleName() or type(w).__name__

    read = [name(w) for w in section.findChildren(QWidget) if w.isVisibleTo(section)]
    stops: list[str] = []
    w = section.nextInFocusChain()
    while w is not None and w is not section:
        tab = bool(w.focusPolicy() & Qt.FocusPolicy.TabFocus)
        if tab and section.isAncestorOf(w) and w.isVisibleTo(section):
            stops.append(name(w))
        w = w.nextInFocusChain()
    return read, stops


@pytest.mark.parametrize("before", ROW_SETS)
@pytest.mark.parametrize("after", ROW_SETS)
def test_new_rows_look_as_in_a_new_section(
    qtbot: QtBot, icons_theme, before: str, after: str
) -> None:
    """``set_rows`` keeps what it can of the rows before; nothing of them shows, nor in the order
    of Tab and of a screen reader."""
    shown = []
    for sets in ((before, after), (after,)):
        section = OverviewSection(icons_theme.theme, fallback_data_font())
        qtbot.addWidget(section)
        section.resize(300, 600)
        section.show()
        for name in sets:
            section.set_rows(ROW_SETS[name])
            QApplication.processEvents()
        assert list(section.rows()) == ROW_SETS[after]
        shown.append((_looks(section), _order(section)))
    assert shown[0] == shown[1]
    links = [row.link for row in ROW_SETS[after] if row.link is not None]
    assert len(shown[0][1][1]) >= len(links)  # Tab stops at each link at least


def test_rows_that_did_not_change_are_left_alone(qtbot: QtBot, icons_theme) -> None:
    """The panel sets its rows again for each fact that arrives: often the same ones."""
    section = OverviewSection(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(section)
    section.resize(300, 600)
    section.show()
    rows = ROW_SETS["mixed"]
    section.set_rows(rows, fields_members=2)
    QApplication.processEvents()
    widgets = {row.label: section.value_widget(row.label) for row in rows}
    block = widgets["Fields"]
    assert isinstance(block, FieldsBlock)
    block.toggle_button().click()  # the user closes the block
    for _ in range(3):  # its layout requests, one after the other
        QApplication.processEvents()
    with _geometry_events(section) as events:
        section.set_rows(list(rows), fields_members=2)
        QApplication.processEvents()
    assert events == []
    assert not block.expanded()
    # one fact more: only its row changes, a plain value in the label it has
    changed = [dataclasses.replace(r, value="/c/other") if r.label == "Path" else r for r in rows]
    section.set_rows(changed, fields_members=2)
    assert {row.label: section.value_widget(row.label) for row in rows} == widgets
    assert not block.expanded()
    assert section.copy_value("Path")
    assert QGuiApplication.clipboard().text() == "/c/other"


def test_the_rows_are_laid_out_once(qtbot: QtBot, icons_theme) -> None:
    """Every child shown in a visible parent activates the parent's layout, so 18 rows were laid
    out 36 times, 11 moves for each label (P4's freezes on CI's slowest runners)."""
    section = OverviewSection(icons_theme.theme, fallback_data_font())
    qtbot.addWidget(section)
    section.resize(300, 600)
    section.show()
    QApplication.processEvents()
    rows = [OverviewRow(f"Label {i}", f"value {i}", mono=i % 2 == 0) for i in range(18)]
    with _geometry_events(section) as events:
        section.set_rows(rows)
        QApplication.processEvents()
    assert section.value_widget("Label 17") is not None
    moves = [name for name in events if name == "Move"]
    assert 0 < len(moves) <= 2 * 2 * len(rows), len(moves)


def test_the_rows_have_their_room_at_once(qtbot: QtBot, icons_theme) -> None:
    """The section has no height before its first rows, and its parent gives it one. Left to the
    event loop, that came a pass after the rows were laid out, in no height at all."""
    host = QWidget()
    qtbot.addWidget(host)
    section = OverviewSection(icons_theme.theme, fallback_data_font())
    layout = QVBoxLayout(host)
    layout.addWidget(section)
    layout.addStretch(1)
    host.resize(300, 600)
    host.show()
    QApplication.processEvents()
    for name in ("plain", "mixed", "other plain"):
        section.set_rows(ROW_SETS[name])
        at_once = _looks(section)
        for _ in range(3):
            QApplication.processEvents()
        assert at_once == _looks(section), name
        assert all(w.height() > 0 for w in section.findChildren(TokenLabel) if w.isVisible())


@contextlib.contextmanager
def _geometry_events(section: OverviewSection) -> Iterator[list[str]]:
    """The moves, resizes and layout requests of ``section``'s children meanwhile."""
    seen: list[str] = []

    class Spy(QObject):
        def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
            kinds = (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.LayoutRequest)
            ours = isinstance(watched, QWidget) and (
                section is watched or section.isAncestorOf(watched)
            )
            if ours and event.type() in kinds:
                seen.append(event.type().name)
            return False

    spy = Spy()
    app = QApplication.instance()
    assert app is not None
    app.installEventFilter(spy)
    try:
        yield seen
    finally:
        app.removeEventFilter(spy)


def _deep_path(levels: int = 1024) -> str:
    """The ci ``wide_group.h5`` chain: ``/deep/l0/.../l1023/leaf`` (5,044 characters)."""
    return "/deep" + "".join(f"/l{i}" for i in range(levels)) + "/leaf"


# ------------------------------------------------------------------ layout at the default width
def _wrapped_labels(root: QWidget) -> list[QLabel]:
    return [
        lab
        for lab in root.findChildren(QLabel)
        if lab.wordWrap() and lab.isVisibleTo(root) and lab.text()
    ]


def _clipped(root: QWidget) -> list[str]:
    """Word-wrapped labels under ``root`` given less height than their text needs. Showing none
    counts too: a layout shows new widgets an event-loop pass later, and a check in between
    found nothing clipped among no labels (CI runs 4 and 32)."""
    labels = _wrapped_labels(root)
    if not labels:
        return ["no word-wrapped label is shown"]
    return [
        f"{lab.text()[-30:]!r}: {lab.height()} < {lab.heightForWidth(lab.width())}"
        for lab in labels
        if lab.height() < lab.heightForWidth(lab.width())
    ]


def test_wrapped_overview_values_get_their_whole_height(narrow: Env, ci_fixture_path) -> None:
    """The Overview capped its height at its size hint, below the height its wrapped values
    need: the Path of /deep/l0/.../l59 lost its last lines (it read like the path of l56) and
    bad_filter.h5 /gz lost the end of its install hint (review)."""
    env = narrow
    deep = "/deep" + "".join(f"/l{i}" for i in range(60))  # 235 characters, shown whole
    for name, path in (("wide_group.h5", deep), ("bad_filter.h5", "/gz")):
        env.show(env.open(ci_fixture_path(name)), path)
        assert not eventually(env.qtbot, lambda: _clipped(env.panel.overview)), (name, path)
    labels = _wrapped_labels(env.panel.overview)
    hints = [lab for lab in labels if "plugin" in lab.text()]
    info = env.panel.info()
    assert hints, (
        [lab.text()[:80] for lab in labels],
        None if info is None else (info.path, getattr(info, "filters", None)),
    )
    assert hints[0].text().endswith("this computer yet.")


def _overflow(env: Env) -> list[str]:
    """What makes the panel scroll sideways, and buttons outside its viewport."""
    area = env.panel.scroll_area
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


@pytest.mark.parametrize(
    "path",
    [  # the zoo objects that made the default-width Inspector scroll sideways (review)
        "/dtypes/compound_nested",
        "/dtypes/compound_simple",
        "/dtypes/compound_wide",
        "/types/compound_t",
        "/types/uses_compound_t",
        "/shapes/scalar_compound",
        "/dtypes/opaque16",
        "/dtypes/opaque_tagged",
        "/dtypes/datetime64_opaque",
        "/filters/stacked_shuffle_zstd_gzip",
    ],
)
def test_the_overview_fits_the_default_width(narrow: Env, zoo: Path, path: str) -> None:
    env = narrow
    env.show(env.open(zoo), path)
    assert not eventually(env.qtbot, lambda: _overflow(env))
    block = env.panel.overview.value_widget("Fields")
    if isinstance(block, FieldsBlock):  # the toggle is shortened, its tooltip has it all
        info = env.panel.info()
        assert info is not None
        assert info.dtype_info is not None
        header = info.dtype_info.long.splitlines()[0]
        assert block.header_text() == header
        assert block.toggle_button().toolTip() == header
        assert block.toggle_button().accessibleDescription() == header


def test_long_names_and_a_failed_open_fit_the_default_width(narrow: Env, ci_fixture_path) -> None:
    """Values were broken every 40 characters (about 290 px of data font against a 214 px
    column), and the failed open's four buttons needed 424 px: Copy sat at 304-384 px."""
    env = narrow
    env.fake.add_synthetic(
        "/virtual/names.h5",
        SGroup(
            {
                "temperature_measurements_north_array_v2x": SDataset("int8", (3,)),
                "short30_" + "x" * 22: SDataset("int8", (1,)),
            }
        ),
    )
    file_id = env.open("/virtual/names.h5")
    for name in ("temperature_measurements_north_array_v2x", "short30_" + "x" * 22):
        env.show(file_id, "/" + name)
        assert not eventually(env.qtbot, lambda: _overflow(env)), name
    failures: list[FileOpenFailed] = []
    env.fake.fileOpenFailed.connect(failures.append)
    env.fake.open_file(str(ci_fixture_path("bad_hdf4.hdf")))
    env.qtbot.waitUntil(lambda: bool(failures), timeout=WAIT_MS)
    env.panel.show_file_error(failures[0].error)
    error = env.panel.overview_page.error_state
    assert [b.text() for b in error.action_buttons()] == ["Close", "Try Again"]
    assert not eventually(env.qtbot, lambda: _overflow(env))
    assert not eventually(env.qtbot, lambda: _clipped(error))


def test_the_overview_is_as_tall_as_its_rows_after_an_error(narrow: Env, ci_fixture_path) -> None:
    """Once the Overview had shown a file's ErrorState, every later object's rows were laid
    out in a box as tall as that error page (63 px down, 159 px with Details open)."""
    env = narrow
    failures: list[FileOpenFailed] = []
    env.fake.fileOpenFailed.connect(failures.append)
    env.fake.open_file(str(ci_fixture_path("bad_hdf4.hdf")))
    env.qtbot.waitUntil(lambda: bool(failures), timeout=WAIT_MS)
    env.panel.show_file_error(failures[0].error)
    page = env.panel.overview_page
    page.error_state.set_details_visible(True)
    env.qtbot.waitUntil(lambda: page.height() > 300, timeout=WAIT_MS)
    file_id = env.open(ci_fixture_path("zoo.h5"))
    for path in ("/groups", "/attrs"):
        env.show(file_id, path)

        def gap() -> list[str]:
            first = env.panel.overview.findChildren(TokenLabel)[0]
            want = page.content.heightForWidth(page.width())
            out = []
            if page.height() != want:
                out.append(f"overview page {page.height()} px for {want} px of content")
            if first.mapTo(env.panel.overview, first.rect().topLeft()).y() != 0:
                out.append("the first row does not start at the top")
            return out

        assert not eventually(env.qtbot, gap), path


def test_a_right_to_left_path_is_laid_out_left_to_right(narrow: Env) -> None:
    """A path is code: '/مرحبا بالعالم' was laid out as a right-to-left paragraph, right-aligned
    with its '/' at the right end. Mono values start with a left-to-right mark; copying is
    unchanged."""
    env = narrow
    name = "مرحبا بالعالم"
    env.fake.add_synthetic("/virtual/rtl.h5", SGroup({name: SDataset("int8", (2,))}))
    env.show(env.open("/virtual/rtl.h5"), "/" + name)
    label = env.panel.overview.value_widget("Path")
    assert isinstance(label, TokenLabel)
    env.qtbot.waitUntil(lambda: label.width() > 100, timeout=WAIT_MS)
    assert ink_left(label) <= 4
    assert label.copy_text == "/" + name
    assert label.accessibleDescription() == "/" + name
    assert env.panel.overview.copy_value("Path")
    assert QGuiApplication.clipboard().text() == "/" + name


def ink_left(widget: QWidget) -> int:
    """The x of the leftmost pixel of ``widget`` that differs from its background."""
    image = widget.grab().toImage()
    background = image.pixelColor(image.width() - 1, image.height() - 1)
    for x in range(image.width()):
        for y in range(image.height()):
            if image.pixelColor(x, y) != background:
                return round(x / image.devicePixelRatio())
    return image.width()


def test_elide_middle_keeps_short_text_and_cuts_long_paths_at_components() -> None:
    deep = _deep_path()
    assert len(deep) > 5_000
    shown = elide_middle(deep)
    assert len(shown) <= DISPLAY_TEXT_MAX
    assert shown.startswith("/deep/l0/l1/")
    assert shown.endswith("/l1022/l1023/leaf")
    head, tail = shown.split(ELLIPSIS)
    assert head.endswith("/")
    assert tail.startswith("/")
    assert deep.startswith(head)
    assert deep.endswith(tail)
    exact = "/x" * (DISPLAY_TEXT_MAX // 2)
    assert elide_middle(exact) == exact  # at the limit: unchanged
    assert elide_middle("short") == "short"
    assert len(elide_middle("y" * 10_000, 50)) == 50  # no "/": a plain middle cut


def test_a_deep_path_is_shown_shortened_and_copied_whole(env: Env, ci_fixture_path) -> None:
    """Laying a 5,039-character path out in a word-wrapped label stalled every selection in
    the deep chain for 250-500 ms (wave-4 integration): the Overview shows it shortened in the
    middle, while Copy value and the accessible description keep the whole path."""
    file_id = env.open(ci_fixture_path("wide_group.h5"))
    deep = _deep_path()
    env.show(file_id, deep)
    label = env.panel.overview.value_widget("Path")
    assert isinstance(label, TokenLabel)
    assert unbreakable(label.text()) == elide_middle(deep)
    assert len(unbreakable(label.text())) <= DISPLAY_TEXT_MAX
    assert label.accessibleDescription() == deep
    assert env.panel.overview.value_text("Path") == deep
    assert env.panel.overview.copy_value("Path")
    assert QGuiApplication.clipboard().text() == deep


# ------------------------------------------------------------------ storage size
def _pending_file(fake: FakeBrowse) -> str:
    path = "/virtual/chunks.h5"
    fake.add_synthetic(
        path,
        SGroup(
            {
                "big": SDataset(
                    "int8", (400_000,), chunks=(1,), storage=400_000, storage_pending=True
                ),
                "small": SDataset("float32", (10,)),
            }
        ),
    )
    return path


def test_storage_size_computing_then_the_size(env: Env) -> None:
    env.fake.op_delays["request_storage_size"] = 300
    file_id = env.open(_pending_file(env.fake))
    env.show(file_id, "/big")
    assert env.panel.overview.value_text("Storage size") == "Computing…"
    calls = env.fake.calls("request_storage_size")
    assert len(calls) == 1
    assert calls[0].args["view"] == VIEW
    env.qtbot.waitUntil(
        lambda: env.panel.overview.value_text("Storage size") == fmt_bytes(400_000),
        timeout=WAIT_MS,
    )
    info = env.panel.info()
    assert info is not None
    assert not info.storage_pending
    assert info.storage_bytes == 400_000


def test_storage_size_not_computed_while_worker_unavailable(env: Env) -> None:
    file_id = env.open(_pending_file(env.fake))
    env.fake.set_worker_state("unavailable")
    env.show(file_id, "/big")
    env.qtbot.waitUntil(
        lambda: env.panel.overview.value_text("Storage size") == STORAGE_WORKER_STOPPED,
        timeout=WAIT_MS,
    )
    assert STORAGE_WORKER_STOPPED == "Not computed (background worker stopped)"
    env.fake.set_worker_state("ready")  # the restarted worker computes it
    env.qtbot.waitUntil(
        lambda: env.panel.overview.value_text("Storage size") == fmt_bytes(400_000),
        timeout=WAIT_MS,
    )


# ------------------------------------------------------------------ fields
def test_big_table_compound_shows_every_field(env: Env, ci_fixture_path) -> None:
    file_id = env.open(ci_fixture_path("big_table.h5"))
    env.show(file_id, "/table")
    block = env.panel.overview.value_widget("Fields")
    assert isinstance(block, FieldsBlock)
    assert block.expanded()  # 7 members: expanded by default
    text = block.view.toPlainText()
    for name in ("id", "value", "flag", "kind", "code", "note", "ts"):
        assert f"{name}:" in text
    assert block.show_all is None
    assert not block.more_label.isVisibleTo(block)


def test_wide_compound_shows_200_lines_and_show_all(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/dtypes/compound_wide")
    info = env.panel.info()
    assert info is not None
    assert info.dtype_info is not None
    total_lines = len(info.dtype_info.long.splitlines())
    block = env.panel.overview.value_widget("Fields")
    assert isinstance(block, FieldsBlock)
    assert not block.expanded()  # 2,340 members: collapsed by default
    assert block.header_text() == info.dtype_info.long.splitlines()[0]
    assert 1 + block.view.blockCount() == FIELDS_MAX_LINES == 200
    assert block.more_label.text() == f"… {total_lines - FIELDS_MAX_LINES:,} more fields"
    block.toggle_button().click()
    assert block.expanded()
    assert block.show_all is not None
    block.show_all.activated.emit(block.show_all.target)
    popup = env.panel.popup
    env.qtbot.waitUntil(popup.isVisible, timeout=WAIT_MS)
    assert popup.title() == "Fields of compound_wide"
    assert popup.text() == display_text(info.dtype_info.long, keep_lines=True)
    assert popup.editor.blockCount() >= total_lines
    popup.close()


# ------------------------------------------------------------------ copy as code
def test_copy_as_code_follows_the_selected_attribute(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    copied: list[object] = []
    env.panel.copyCodeRequested.connect(copied.append)
    object_snippet = env.panel.snippet()
    assert object_snippet is not None
    assert 'f["/attrs/on_dataset"]' in object_snippet
    env.panel.copy_code_button.click()
    assert QGuiApplication.clipboard().text() == object_snippet
    assert copied == [(file_id, "/attrs/on_dataset", None)]
    model = env.panel.attributes_model
    row = model.find("int32")
    assert row is not None
    env.panel.attributes_view.setCurrentIndex(model.index(row, 0))
    snippet = env.panel.snippet()
    assert snippet is not None
    assert '.attrs["int32"]' in snippet
    assert env.panel.code_view.toPlainText() == snippet
    env.panel.copy_code()
    assert copied[-1] == (file_id, "/attrs/on_dataset", "int32")


def test_copy_as_code_writes_locking_and_swmr(env: Env, zoo: Path, monkeypatch) -> None:
    file_id = env.open(zoo)
    opened = env.fake.file_info(file_id)
    assert opened is not None
    special = dataclasses.replace(opened, locking=False, is_swmr=True)
    monkeypatch.setattr(env.fake, "file_info", lambda fid: special if fid == file_id else None)
    env.show(file_id, "/dtypes/int32")
    snippet = env.panel.snippet()
    assert snippet is not None
    assert "locking=False" in snippet
    assert "swmr=True" in snippet


def test_display_code_shortens_only_long_lines() -> None:
    short = 'import h5py\n\nwith h5py.File("/tmp/x.h5", "r") as f:\n    obj = f["/g"]\n'
    assert display_code(short) == short
    edge = "x" * CODE_LINE_MAX
    assert display_code(edge) == edge
    name = "n" + "a" * 100_000
    text = f'import h5py\n\nwith h5py.File("/tmp/x.h5", "r") as f:\n    obj = f["/g/{name}"]\n'
    long_line = f'    obj = f["/g/{name}"]'
    shown = display_code(text).split("\n")
    assert shown[0] == CODE_SHORTENED_NOTE
    assert shown[1:4] == text.split("\n")[:3]  # the short lines are kept as they are
    assert shown[5:] == text.split("\n")[4:]
    assert shown[4] == (
        f"{long_line[:CODE_LINE_EDGE]} … {len(long_line) - 2 * CODE_LINE_EDGE:,} characters … "
        f"{long_line[-CODE_LINE_EDGE:]}"
    )
    assert max(len(line) for line in shown) <= CODE_LINE_MAX


def test_a_huge_name_is_shortened_in_the_code_view_and_copied_whole(
    env: Env, tmp_path: Path
) -> None:
    """A 100,001-character name (R13): the code view lays out no line longer than
    CODE_LINE_MAX (a whole such line took about 100 ms per selection, CI run 18), while the
    snippet and the clipboard keep the exact code."""
    import h5py

    name = "n" + "a" * 100_000
    path = tmp_path / "long_name.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("g").create_group(name)
    file_id = env.open(path)
    env.show(file_id, f"/g/{name}")
    snippet = env.panel.snippet()
    assert snippet is not None
    assert f'f["/g/{name}"]' in snippet
    shown = env.panel.code_view.toPlainText()
    assert shown == display_code(snippet) != snippet
    assert shown.startswith(CODE_SHORTENED_NOTE)
    assert max(len(line) for line in shown.split("\n")) <= CODE_LINE_MAX
    env.panel.copy_code_button.click()
    assert QGuiApplication.clipboard().text() == snippet


# ------------------------------------------------------------------ synthetic objects
def test_synthetic_link_navigates_from_the_overview(env: Env) -> None:
    env.fake.add_synthetic(
        "/virtual/links.h5",
        SGroup({"data": SDataset("float32", (4, 3)), "alias": SLink("/data")}),
    )
    file_id = env.open("/virtual/links.h5")
    env.show(file_id, "/alias")
    navigated: list[object] = []
    env.panel.navigateRequested.connect(navigated.append)
    links = env.panel.overview.links()
    assert [link.target for link in links] == ["/data"]
    env.qtbot.mouseClick(links[0], Qt.MouseButton.LeftButton)
    assert navigated == [(file_id, "/data")]


def test_link_label_keys_and_focus_ring(qtbot: QtBot, icons_theme) -> None:
    host = QWidget()
    layout = QVBoxLayout(host)
    edit = QLineEdit()
    link = LinkLabel("/target", "/target", icons_theme.theme)
    layout.addWidget(edit)
    layout.addWidget(link)
    qtbot.addWidget(host)
    host.show()
    got: list[str] = []
    link.activated.connect(got.append)
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
        qtbot.keyClick(link, key)
    assert got == ["/target"] * 3
    assert link.accessibleName() == "Go to /target"
    host.activateWindow()
    qtbot.waitUntil(host.isActiveWindow, timeout=WAIT_MS)
    unfocused = link.grab().toImage()
    link.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(link.hasFocus, timeout=WAIT_MS)
    focused = link.grab().toImage()
    ring = 0
    for y in range(focused.height()):
        for x in (0, 1, focused.width() - 1, focused.width() - 2):
            if focused.pixelColor(x, y) != unfocused.pixelColor(x, y):
                ring += 1
    assert ring >= 20


@pytest.mark.parametrize("env", [16 * MiB], indirect=True)
def test_an_entry_larger_than_the_account_is_shown_not_cached(env: Env, zoo: Path) -> None:
    """The 2,340-field compound's NodeInfo (1.9 MB) exceeds decoded_strings at a 16 MiB budget
    (0.84 MB): it is shown, and the cached entries are kept rather than evicted for nothing."""
    file_id = env.open(zoo)
    env.show(file_id, "/dtypes/int8")
    env.show(file_id, "/dtypes/int16")
    assert env.panel.cached_entries() == 2
    env.show(file_id, "/dtypes/compound_wide")
    assert isinstance(env.panel.overview.value_widget("Fields"), FieldsBlock)
    assert env.panel.cached_entries() == 2
    assert DECODED_STRINGS not in env.budget.snapshot().over_limit


def test_a_new_attribute_list_replaces_the_shown_one(env: Env) -> None:
    """The next object's attribute list was reserved while the shown one was still held: two
    lists that each fit alone were refused together, and the refusal reported more free memory
    than it said was missing (review). The shown list goes back first; a refusal's numbers
    agree with each other."""
    small = {f"attribute_{i:05d}": "v" * 200 for i in range(2_000)}
    large = {f"attribute_{i:05d}": "v" * 200 for i in range(6_000)}
    env.fake.add_synthetic(
        "/virtual/lists.h5",
        SGroup(
            {
                "a": SDataset("int8", (1,), attrs=small),
                "b": SDataset("int8", (1,), attrs=small),
                "c": SDataset("int8", (1,), attrs=large),
            }
        ),
    )
    lists: dict[str, AttrList] = {}
    env.fake.attrsReady.connect(lambda ev: lists.__setitem__(ev.path, ev))
    file_id = env.open("/virtual/lists.h5")
    env.show(file_id, "/a")
    shown = env.panel._attr_lease
    assert shown is not None
    size = shown.nbytes
    assert size > 400_000
    # room for one list of this size next to the shown one's lease, not for two
    filler = env.budget.reserve(DECODED_STRINGS, env.budget.available(DECODED_STRINGS) - size // 2)
    page = env.panel.attributes_page
    env.show(file_id, "/b")
    assert page.state() == "content"
    assert shown.released
    assert env.panel.attributes_model.rowCount() == 2_000
    env.panel.show_object(file_id, "/c")  # three times as large: refused
    env.qtbot.waitUntil(lambda: page.state() == "error", timeout=WAIT_MS)
    needed = lists["/c"].nbytes
    available = env.budget.available(DECODED_STRINGS)
    assert available < needed
    message = page.error_state.message()
    assert message == (
        f"Showing this needs {fmt_bytes(needed)} of memory, but only {fmt_bytes(available)} "
        "of the memory budget is free."
    )
    filler.release()


def test_file_error_releases_the_hidden_attribute_list(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/attrs/on_dataset")
    lease = env.panel._attr_lease
    assert lease is not None
    assert lease.nbytes > 0
    env.panel.show_file_error(plain_error("FileOpenError", "Cannot open it."))
    assert lease.released
    assert env.panel.attributes_model.rowCount() == 0


# ------------------------------------------------------------------ the grid selection (M3)
def _matrix_selection(
    shape: tuple[int, ...], rows: tuple[int, int], cols: tuple[int, int]
) -> GridSelection:
    spec = SliceSpec.default(shape, compound=False)
    return GridSelection(spec, rows, cols, None, (), False)


def test_code_view_follows_the_grid_selection_while_visible(
    env: Env, zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3 4.5.5 [UX22]: while the Data tab shows the dataset the code view reads the grid's
    selection (``snippet_for(..., selection=...)``), coalesced on a 0 ms timer: 40 changes in
    one event-loop pass build one snippet; ``None`` gives the object's snippet back."""
    file_id = env.open(zoo)
    path = "/layouts/contiguous"
    env.show(file_id, path)
    panel = env.panel
    info = panel.info()
    assert info is not None
    assert info.shape == (100, 100)
    object_snippet = panel.snippet()
    file_path = env.fake.file_path(file_id)
    assert file_path is not None
    calls: list[object] = []

    def spy(*args: object, **kwargs: object) -> str:
        calls.append(kwargs.get("selection"))
        return snippet_for(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(panel_module, "snippet_for", spy)
    selections = [_matrix_selection((100, 100), (i, i + 3), (2, 5)) for i in range(40)]
    for selection in selections:
        panel.set_grid_selection(file_id, path, selection)
    assert calls == []  # nothing yet: the timer coalesces
    last = selections[-1]
    want = snippet_for(file_path, info, selection=last)
    assert "dset[39:42, 2:5]" in want
    env.qtbot.waitUntil(lambda: panel.snippet() == want, timeout=WAIT_MS)
    assert calls == [last]  # one snippet for 40 changes
    assert panel.code_view.toPlainText() == want
    copied: list[object] = []
    panel.copyCodeRequested.connect(copied.append)
    panel.copy_code_button.click()
    assert QGuiApplication.clipboard().text() == want
    assert copied == [(file_id, path, None)]
    panel.set_grid_selection(file_id, path, last)  # unchanged: nothing to do
    assert not panel._code_timer.isActive()
    panel.set_grid_selection(file_id, path, None)  # the Data tab is gone
    env.qtbot.waitUntil(lambda: panel.snippet() == object_snippet, timeout=WAIT_MS)


def test_a_hidden_inspector_catches_up_when_shown(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    path = "/layouts/contiguous"
    env.show(file_id, path)
    panel = env.panel
    info = panel.info()
    file_path = env.fake.file_path(file_id)
    assert info is not None
    assert file_path is not None
    object_snippet = panel.snippet()
    panel.hide()
    selection = _matrix_selection((100, 100), (10, 20), (0, 100))
    panel.set_grid_selection(file_id, path, selection)
    assert not panel._code_timer.isActive()  # no work while hidden
    assert panel.snippet() == object_snippet
    panel.show()
    want = snippet_for(file_path, info, selection=selection)
    env.qtbot.waitUntil(lambda: panel.snippet() == want, timeout=WAIT_MS)


def test_attribute_and_grid_selection_the_newer_choice_wins(env: Env, zoo: Path) -> None:
    """Picking an attribute shows its snippet over the grid selection; a new grid selection
    takes the code view back; a selection of another dataset or of another shape is ignored."""
    file_id = env.open(zoo)
    path = "/attrs/on_dataset"
    env.show(file_id, path)
    panel = env.panel
    info = panel.info()
    assert info is not None
    shape = info.shape
    assert shape is not None
    assert len(shape) == 1
    n = shape[0]

    def rows(r0: int, r1: int) -> GridSelection:
        return GridSelection(
            SliceSpec.default(shape, compound=False), (r0, r1), None, None, (), False
        )

    panel.set_grid_selection(file_id, path, rows(0, 1))
    env.qtbot.waitUntil(lambda: "dset[0:1]" in (panel.snippet() or ""), timeout=WAIT_MS)
    model = panel.attributes_model
    row = model.find("int32")
    assert row is not None
    panel.attributes_view.setCurrentIndex(model.index(row, 0))
    assert '.attrs["int32"]' in (panel.snippet() or "")
    copied: list[object] = []
    panel.copyCodeRequested.connect(copied.append)
    panel.copy_code()
    assert copied == [(file_id, path, "int32")]
    panel.set_grid_selection(file_id, path, rows(0, n))
    env.qtbot.waitUntil(lambda: f"dset[0:{n}]" in (panel.snippet() or ""), timeout=WAIT_MS)
    panel.copy_code()
    assert copied[-1] == (file_id, path, None)
    # the grid moved to another dataset (one grid): this object's own snippet again, and a
    # selection whose shape is not this dataset's (a refreshed file) is not read either
    panel.set_grid_selection(file_id, "/dtypes/int32", rows(1, 2))
    env.qtbot.waitUntil(lambda: f"dset[0:{n}]" not in (panel.snippet() or ""), timeout=WAIT_MS)
    assert '.attrs["int32"]' in (panel.snippet() or "")  # the attribute still selected
    panel.set_grid_selection(file_id + 1, path, rows(1, 2))
    env.qtbot.waitUntil(lambda: not panel._code_timer.isActive(), timeout=WAIT_MS)
    assert "dset[1:2]" not in (panel.snippet() or "")
    stale = GridSelection(
        SliceSpec.default((n + 7,), compound=False), (2, 3), None, None, (), False
    )
    panel.set_grid_selection(file_id, path, stale)
    env.qtbot.waitUntil(lambda: not panel._code_timer.isActive(), timeout=WAIT_MS)
    assert "dset[2:3]" not in (panel.snippet() or "")
    assert '.attrs["int32"]' in (panel.snippet() or "")
    # a new object forgets the old dataset's selection; clear() forgets everything
    env.show(file_id, "/dtypes/int32")
    assert panel._grid is None
    panel.set_grid_selection(file_id, "/dtypes/int32", rows(1, 2))
    panel.clear()
    assert panel._grid is None


def test_the_real_grid_panels_selection_drives_the_code_view(
    env: Env, zoo: Path, settings: Settings, icons_theme
) -> None:
    """Wave-3a integration of W3-A1's ``set_grid_selection`` with W3-B's real ``GridPanel`` (on
    FakeGrid): the selections the panel emits (``GridSelection`` of the controller) give the
    Inspector exactly the snippet of the panel's own Copy as Code; leaving the dataset (None)
    gives the object's snippet back."""
    file_id = env.open(zoo)
    path = "/layouts/contiguous"
    env.show(file_id, path)
    inspector = env.panel
    object_snippet = inspector.snippet()
    grid = FakeGrid(env.budget, delay_ms=0)
    grid.add_file(file_id, zoo)
    data = GridPanel(
        cast(GridPort, grid),
        env.fake,
        env.budget,
        settings,
        icons_theme.theme,
        fallback_data_font(),
    )
    data.selectionChanged.connect(lambda sel: inspector.set_grid_selection(file_id, path, sel))
    data.resize(700, 500)
    data.show()
    try:
        data.show_dataset(file_id, path)
        env.qtbot.waitUntil(lambda: data.controller.filled, timeout=WAIT_MS)
        c = data.controller
        c.selection.click(10, 3)
        c.selection.shift_click(19, 7)
        want = data.copy_code()
        assert want is not None
        assert "dset[10:20, 3:8]" in want
        env.qtbot.waitUntil(lambda: inspector.snippet() == want, timeout=WAIT_MS)
        assert inspector.code_view.toPlainText() == want
        data.clear()  # the controller closes: its selection is gone
        inspector.set_grid_selection(file_id, path, None)
        env.qtbot.waitUntil(lambda: inspector.snippet() == object_snippet, timeout=WAIT_MS)
    finally:
        data.release()
        grid.close()
        shiboken6.delete(data)

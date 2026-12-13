"""ObjectSummaryPage and CenterStack with FakeBrowse and a GroupStatsSource stub (contract 4.8,
8.2): cards per kind, group counts "1,000+ links (counting...)" then exact, the ERROR group
row banner with Details, Copy and Retry, link and expand actions, loading and errors."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import h5py
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget
from pytestqt.exceptions import TimeoutError as QtTimeoutError
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SDataset, SGroup, SLink, SWide
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import MiB, fmt_bytes
from tinyh5.services.describe import (
    CARD_DIMENSIONS,
    CARD_EXTERNAL_FILES,
    CARD_GROUP,
    CARD_LINK,
    CARD_STORAGE,
    CARD_TYPE,
    CARD_VIRTUAL_SOURCES,
)
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.types import FileOpenFailed, GroupStats, Inspected
from tinyh5.ui.center.stack import EMPTY_SELECTION_TITLE, CenterStack, empty_selection_state
from tinyh5.ui.center.summary import (
    ACTION_REFRESH,
    CARD_FILE,
    TEXT_MAX_LINES,
    VIEW,
    ObjectSummaryPage,
    kind_icon,
)
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.inspector.overview import DISPLAY_TEXT_MAX, elide_middle, unbreakable
from tinyh5.ui.inspector.panel import STORAGE_WORKER_STOPPED
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = pytest.mark.gui

WAIT_MS = 10_000


@dataclass
class StubStats:
    """GroupStatsSource stub: what a tree would report, per (file id, path)."""

    values: dict[tuple[int, str], GroupStats] = field(default_factory=dict)

    def group_stats(self, file_id: int, path: str) -> GroupStats | None:
        return self.values.get((file_id, path))


@dataclass
class Env:
    fake: FakeBrowse
    page: ObjectSummaryPage
    stats: StubStats
    budget: MemoryBudget
    qtbot: QtBot

    def open(self, path: str | Path) -> int:
        file_id = self.fake.open_file(str(path))
        self.qtbot.waitUntil(lambda: self.fake.file_info(file_id) is not None, timeout=WAIT_MS)
        return file_id

    def show(self, file_id: int, path: str) -> None:
        page = self.page
        page.show_object(file_id, path)

        def done() -> bool:
            info = page.info()
            return info is not None and info.path == path

        self.qtbot.waitUntil(done, timeout=WAIT_MS)

    def links_text(self) -> str | None:
        card = self.page.card(CARD_GROUP)
        if card is None or card.rows is None:
            return None
        return card.rows.value_text("Links")

    def keys(self) -> list[str]:
        return [c.card.key for c in self.page.cards()]


def make_env(qtbot: QtBot, icons_theme, budget: MemoryBudget) -> Iterator[Env]:
    fake = FakeBrowse(budget)
    stats = StubStats()
    page = ObjectSummaryPage(
        fake, stats, icons_theme.theme, icons_theme.icons, fallback_data_font(), budget=budget
    )
    qtbot.addWidget(page)
    page.resize(820, 900)
    page.show()
    try:
        yield Env(fake, page, stats, budget, qtbot)
    finally:
        fake.close()


@pytest.fixture
def env(qtbot: QtBot, icons_theme, request: pytest.FixtureRequest) -> Iterator[Env]:
    """``@pytest.mark.parametrize("env", [total], indirect=True)`` picks the budget total."""
    total = getattr(request, "param", 256 * MiB)
    yield from make_env(qtbot, icons_theme, MemoryBudget(total))


@pytest.fixture
def zoo(ci_fixture_path) -> Path:
    return ci_fixture_path("zoo.h5")


def _wide(fake: FakeBrowse, count: int = 5_000) -> str:
    path = "/virtual/wide.h5"
    fake.add_synthetic(
        path,
        SGroup(
            {
                "wide": SWide(count),
                "data": SDataset("float32", (4,)),
                "alias": SLink("/data"),
            }
        ),
    )
    return path


# ------------------------------------------------------------------ cards per kind
@pytest.mark.parametrize(
    ("path", "keys", "icon"),
    [
        ("/dtypes/int32", [CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE], "dataset"),
        ("/groups/compact_3", [CARD_GROUP], "group"),
        ("/types/enum_t", [CARD_TYPE], "datatype"),
        ("/links/soft", [CARD_LINK, CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE], "soft_link"),
        ("/links/external", [CARD_LINK, CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE], "external_link"),
        ("/links/soft_broken", [CARD_LINK], "broken_link"),
        (
            "/vds/missing",
            [CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE, CARD_VIRTUAL_SOURCES],
            "dataset",
        ),
        (
            "/layouts/external_raw",
            [CARD_DIMENSIONS, CARD_TYPE, CARD_STORAGE, CARD_EXTERNAL_FILES],
            "dataset",
        ),
        ("/", [CARD_FILE, CARD_GROUP], "file"),
    ],
)
def test_cards_per_kind(env: Env, zoo: Path, path: str, keys: list[str], icon: str) -> None:
    file_id = env.open(zoo)
    env.show(file_id, path)
    assert env.page.objectName() == "summaryPage"
    assert env.page.state.state() == "content"
    assert env.keys() == keys
    info = env.page.info()
    assert info is not None
    assert kind_icon(info) == icon
    header = env.page.header
    assert header.icon.icon_name() == icon
    assert header.raw_path() == path
    if path == "/":
        assert header.name.text() == "zoo.h5"


def test_a_deep_path_is_shown_shortened_and_copied_whole(env: Env, ci_fixture_path) -> None:
    """The header shows a 1,024-level path (5,044 characters) shortened in the middle (laying
    it out word-wrapped stalled each deep selection, wave-4 integration); the copy button and
    the accessible description keep the whole path."""
    file_id = env.open(ci_fixture_path("wide_group.h5"))
    deep = "/deep" + "".join(f"/l{i}" for i in range(1024)) + "/leaf"
    env.show(file_id, deep)
    header = env.page.header
    assert header.raw_path() == deep
    shown = unbreakable(header.path.text())
    assert shown == elide_middle(deep)
    assert len(shown) <= DISPLAY_TEXT_MAX
    assert header.path.copy_text == deep
    assert header.path.accessibleDescription() == deep
    header.copy.click()
    assert QGuiApplication.clipboard().text() == deep


def test_dataset_cards_show_dimensions_type_and_storage(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/netcdf/temperature")
    dims = env.page.card(CARD_DIMENSIONS)
    assert dims is not None
    table = dims.tables[0]
    assert table.alternatingRowColors()
    assert table.rowCount() == 3
    cells = [table.item(r, 1) for r in range(3)]
    assert [c.text() for c in cells if c is not None] == ["24", "10", "20"]
    first = cells[0]
    assert first is not None
    assert first.textAlignment() & Qt.AlignmentFlag.AlignRight
    assert table.link_at(0, 4) == "/netcdf/time"
    navigated: list[object] = []
    env.page.navigateRequested.connect(navigated.append)
    rect = table.visualRect(table.model().index(0, 4))
    env.qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert navigated == [(file_id, "/netcdf/time")]
    table.setFocus()
    table.setCurrentCell(1, 0)
    env.qtbot.keyClick(table, Qt.Key.Key_Return)
    assert navigated[-1] == (file_id, "/netcdf/lat")
    type_card = env.page.card(CARD_TYPE)
    assert type_card is not None
    assert type_card.text is not None
    assert type_card.text.toPlainText() == "float32"
    storage = env.page.card(CARD_STORAGE)
    assert storage is not None
    assert storage.bar is not None
    info = env.page.info()
    assert info is not None
    assert storage.bar.ratio == pytest.approx(info.storage_bytes / info.logical_bytes)
    assert storage.rows is not None
    assert storage.rows.value_text("Chunks per dimension") == "4 × 1 × 1"


def test_type_card_grows_to_twelve_lines_then_scrolls(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/dtypes/compound_wide")
    card = env.page.card(CARD_TYPE)
    assert card is not None
    assert card.text is not None
    info = env.page.info()
    assert info is not None
    assert info.dtype_info is not None
    assert card.text.toPlainText().splitlines()[1].strip().startswith("f0000")
    assert card.text.blockCount() == len(info.dtype_info.long.splitlines())
    line = card.text.fontMetrics().lineSpacing()
    assert card.text.height() < (TEXT_MAX_LINES + 3) * line
    assert card.text.verticalScrollBar().maximum() > 0


def test_virtual_sources_warning_banner(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/vds/missing")
    card = env.page.card(CARD_VIRTUAL_SOURCES)
    assert card is not None
    messages = [b.message() for b in card.banners]
    assert messages == ["1 of 4 source files is missing: its part reads as the fill value"]
    assert card.banners[0].severity == "warning"
    assert card.tables[0].rowCount() == 4


@pytest.mark.parametrize("env", [4 * MiB], indirect=True)
def test_chunk_warning_banner_with_a_small_budget(env: Env) -> None:
    env.fake.add_synthetic(
        "/virtual/chunky.h5",
        SGroup({"big": SDataset("float64", (1_000, 1_000), chunks=(1_000, 1_000))}),
    )
    file_id = env.open("/virtual/chunky.h5")
    env.show(file_id, "/big")
    storage = env.page.card(CARD_STORAGE)
    assert storage is not None
    banners = [b for b in storage.banners if b.severity == "error"]
    assert len(banners) == 1
    assert banners[0].message() == (
        "Chunk too large for memory budget (7.6 MB chunk, 4.0 MB budget). Reading values "
        "will need a temporary budget raise."
    )


def test_file_card_and_refresh(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/")
    card = env.page.card(CARD_FILE)
    assert card is not None
    assert card.rows is not None
    assert card.rows.value_text("Mode") == "normal"
    opened = env.fake.file_info(file_id)
    assert opened is not None
    assert f"{opened.size_bytes:,} bytes" in (card.rows.value_text("Size on disk") or "")
    refreshed: list[object] = []
    env.page.refreshRequested.connect(refreshed.append)
    card.buttons[ACTION_REFRESH].click()
    assert refreshed == [file_id]


# ------------------------------------------------------------------ groups
def test_group_count_counting_then_exact(env: Env) -> None:
    env.fake.op_delays["request_count"] = 400
    file_id = env.open(_wide(env.fake))
    env.stats.values[(file_id, "/wide")] = GroupStats(
        loaded=1_000,
        base=0,
        total=None,
        exhausted=False,
        groups=0,
        datasets=1_000,
        links=0,
        others=0,
    )
    env.show(file_id, "/wide")
    card = env.page.card(CARD_GROUP)
    assert card is not None
    assert card.rows is not None
    assert card.rows.value_text("Links") == "1,000+ links (counting...)"
    assert card.rows.value_text("Loaded") == "1,000 loaded"
    assert card.rows.value_text("Among loaded") == "1,000 datasets"
    calls = env.fake.calls("request_count")
    assert [c.args["group"] for c in calls] == ["/wide"]
    env.qtbot.waitUntil(lambda: env.links_text() == "5,000 links", timeout=WAIT_MS)
    info = env.page.info()
    assert info is not None
    assert env.page.header.badge.text() == replace(info, child_count=5_000).badge


def test_group_count_unavailable_while_the_worker_is_stopped(env: Env) -> None:
    file_id = env.open(_wide(env.fake))
    env.stats.values[(file_id, "/wide")] = GroupStats(1_000, 0, None, False, 0, 1_000, 0, 0)
    env.fake.set_worker_state("unavailable")
    env.show(file_id, "/wide")
    env.qtbot.waitUntil(
        lambda: env.links_text() == "1,000+ links (count unavailable)", timeout=WAIT_MS
    )


def test_known_counts_are_not_requested(env: Env) -> None:
    file_id = env.open(_wide(env.fake, count=12))
    env.stats.values[(file_id, "/wide")] = GroupStats(12, 0, 12, True, 0, 12, 0, 0)
    env.show(file_id, "/wide")
    card = env.page.card(CARD_GROUP)
    assert card is not None
    assert card.rows is not None
    assert card.rows.value_text("Links") == "12 links"
    assert env.page.header.badge.text() == "12 items"
    assert env.fake.calls("request_count") == []


def test_expand_in_tree(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/groups/compact_3")
    expanded: list[object] = []
    env.page.expandRequested.connect(expanded.append)
    card = env.page.card(CARD_GROUP)
    assert card is not None
    card.buttons["expand"].click()
    assert expanded == [(file_id, "/groups/compact_3")]


def test_error_group_row_shows_the_banner_with_details_copy_and_retry(env: Env) -> None:
    file_id = env.open(_wide(env.fake))
    error = plain_error(
        "CorruptFileError",
        "'wide.h5' is damaged or truncated at '/wide'.",
        hint="Other objects in the file may still be readable.",
        detail="injected: H5Literate failed",
    )
    retried: list[object] = []
    env.page.retryPageRequested.connect(retried.append)
    env.page.show_page_error(file_id, "/wide", error)
    env.qtbot.waitUntil(lambda: env.page.page_error_panel is not None, timeout=WAIT_MS)
    panel = env.page.page_error_panel
    assert panel is not None
    card = env.page.card(CARD_GROUP)
    assert card is not None
    assert panel.parent() is card
    banner = panel.banner
    assert banner.severity == "error"
    assert "Part of this file is damaged" in banner.message()
    assert error.user_message in banner.message()
    assert [b.text() for b in banner.buttons()] == ["Details", "Copy", "Retry"]
    details, copy, retry = banner.buttons()
    assert not panel.details_visible()
    details.click()
    assert panel.details_visible()
    assert "injected: H5Literate failed" in panel.details.toPlainText()
    copy.click()
    assert QGuiApplication.clipboard().text() == error.full_text()
    retry.click()
    assert retried == [(file_id, "/wide")]


def test_page_error_with_two_actions_keeps_both(env: Env) -> None:
    file_id = env.open(_wide(env.fake))
    error = plain_error(
        "FileChangedError",
        "'wide.h5' cannot be read because the file changed on disk after it was opened.",
        hint="Use Refresh to read the file again.",
    )
    env.page.show_page_error(file_id, "/wide", error)
    env.qtbot.waitUntil(lambda: env.page.page_error_panel is not None, timeout=WAIT_MS)
    panel = env.page.page_error_panel
    assert panel is not None
    assert [b.text() for b in panel.banner.buttons()] == ["Details", "Copy", "Refresh File"]
    assert [b.text() for b in panel.extra_buttons] == ["Close File"]
    refreshed: list[object] = []
    env.page.refreshRequested.connect(refreshed.append)
    panel.banner.buttons()[2].click()
    assert refreshed == [file_id]


# ------------------------------------------------------------------ links
def test_go_to_target_emits_the_normalised_target(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/links/soft_relative")
    navigated: list[object] = []
    env.page.navigateRequested.connect(navigated.append)
    card = env.page.card(CARD_LINK)
    assert card is not None
    card.buttons["goto_target"].click()
    info = env.page.info()
    assert info is not None
    assert len(navigated) == 1
    target = navigated[0][1]  # type: ignore[index]
    assert target.startswith("/")
    assert ".." not in target
    assert navigated[0][0] == file_id  # type: ignore[index]


def test_open_target_file_resolves_next_to_the_open_file(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/links/external")
    opened: list[str] = []
    env.page.openFileRequested.connect(opened.append)
    card = env.page.card(CARD_LINK)
    assert card is not None
    button = card.buttons["open_target_file"]
    assert button.isEnabled()
    button.click()
    assert opened == [os.path.join(os.path.dirname(str(zoo)), "zoo_external.h5")]


def test_broken_link_card_shows_the_reason(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/links/soft_broken")
    card = env.page.card(CARD_LINK)
    assert card is not None
    assert card.rows is not None
    reason = card.rows.value_text("Resolution")
    assert reason is not None
    assert "does not exist" in reason
    assert card.buttons == {}


# ------------------------------------------------------------------ loading and errors
def test_loading_skeleton_appears_after_the_delay(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.fake.op_delays["inspect"] = 500
    env.page.show_object(file_id, "/dtypes/int32")
    assert env.page.state.loading_pending()
    env.qtbot.waitUntil(lambda: env.page.state.state() == "loading", timeout=WAIT_MS)
    env.qtbot.waitUntil(lambda: env.page.state.state() == "content", timeout=WAIT_MS)


def test_inspect_failure_fills_the_page_with_an_error_state(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.fake.fail("inspect", path="/dtypes/int32")
    env.page.show_object(file_id, "/dtypes/int32")
    env.qtbot.waitUntil(lambda: env.page.state.state() == "error", timeout=WAIT_MS)
    state = env.page.state.error_state
    assert state.title() == "Part of this file is damaged"
    state.action_buttons()[0].click()  # Retry
    env.qtbot.waitUntil(lambda: env.page.state.state() == "content", timeout=WAIT_MS)


def test_failed_open_is_presented_as_a_file_error(env: Env, zoo: Path) -> None:
    failures: list[FileOpenFailed] = []
    env.fake.fileOpenFailed.connect(failures.append)
    env.fake.fail("open_file", path=str(zoo))
    file_id = env.fake.open_file(str(zoo))
    env.qtbot.waitUntil(lambda: bool(failures), timeout=WAIT_MS)
    env.page.show_error(failures[0].error)
    state = env.page.state.error_state
    assert env.page.state.state() == "error"
    assert state.title() == "Cannot open 'zoo.h5'"
    buttons = state.action_buttons()
    assert [b.text() for b in buttons] == ["Close", "Try Again"]
    buttons[1].click()  # the failed file is opened again
    env.qtbot.waitUntil(
        lambda: env.page.info() is not None and env.page.state.state() == "content",
        timeout=WAIT_MS,
    )
    assert env.page.current() == (file_id, "/")


def test_navigation_error_goes_to_the_enclosing_group(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    error = replace(
        plain_error("ObjectNotFoundError", "Nothing exists at '/x/y' in this file."),
        object_path="/x/y",
    )
    env.page.show_error(error, file_id=file_id)
    state = env.page.state.error_state
    assert state.message() == "Nothing exists at '/x/y' in this file."
    navigated: list[object] = []
    env.page.navigateRequested.connect(navigated.append)
    state.action_buttons()[0].click()
    assert navigated == [(file_id, "/x")]


def test_stale_results_only_the_last_selection_is_shown(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.fake.delay_ms = 20
    paths = [f"/dtypes/{n}" for n in ("int8", "int16", "int32", "int64", "uint8")]
    paths += ["/netcdf/lat", "/netcdf/lon", "/groups/compact_3", "/links/soft", "/shapes/five_d"]
    for path in paths:
        env.page.show_object(file_id, path)
    env.qtbot.waitUntil(
        lambda: env.page.info() is not None and env.page.state.state() == "content",
        timeout=WAIT_MS,
    )
    info = env.page.info()
    assert info is not None
    assert info.path == paths[-1]
    assert [c.args["view"] for c in env.fake.calls("inspect")] == [VIEW] * len(paths)


def test_closing_the_file_clears_the_page(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/dtypes/int32")
    env.fake.close_file(file_id)
    assert env.page.current() is None
    assert env.page.cards() == []


# ------------------------------------------------------------------ center stack
def test_center_stack_pages(qtbot: QtBot, icons_theme, zoo: Path) -> None:
    budget = MemoryBudget(256 * MiB)
    fake = FakeBrowse(budget)
    try:
        icons, theme = icons_theme.icons, icons_theme.theme
        summary = ObjectSummaryPage(fake, StubStats(), theme, icons, fallback_data_font())
        welcome = WelcomePage(theme, icons)
        empty = empty_selection_state(icons)
        stack = CenterStack(welcome, summary, empty)
        qtbot.addWidget(stack)
        stack.show()
        assert stack.objectName() == "centerStack"
        assert stack.page() == "welcome"
        assert empty.title() == EMPTY_SELECTION_TITLE
        assert EMPTY_SELECTION_TITLE == "Select an object in the tree to see its summary"
        file_id = fake.open_file(str(zoo))
        qtbot.waitUntil(lambda: fake.file_info(file_id) is not None, timeout=WAIT_MS)
        stack.show_summary(file_id, "/dtypes/int32")
        assert stack.page() == "summary"
        qtbot.waitUntil(lambda: summary.info() is not None, timeout=WAIT_MS)
        stack.show_empty()
        assert stack.page() == "empty"
        assert summary.current() is None
        stack.show_error(plain_error("WorkerCrashed", "The background worker stopped."))
        assert stack.page() == "summary"
        assert summary.state.state() == "error"
        stack.show_welcome()
        assert stack.page() == "welcome"
    finally:
        fake.close()


@pytest.mark.parametrize(
    ("path", "note"),
    [
        ("/shapes/scalar_f8", "Scalar: one element."),
        ("/shapes/null_f4", "Empty dataspace: no elements."),
    ],
)
def test_scalar_and_null_dimensions(env: Env, zoo: Path, path: str, note: str) -> None:
    file_id = env.open(zoo)
    env.show(file_id, path)
    dims = env.page.card(CARD_DIMENSIONS)
    assert dims is not None
    assert dims.tables == []
    assert [n.text() for n in dims.table_notes] == [note]


def test_zero_size_dataset_has_no_ratio_bar(env: Env, zoo: Path) -> None:
    file_id = env.open(zoo)
    env.show(file_id, "/shapes/zero_2d")
    storage = env.page.card(CARD_STORAGE)
    assert storage is not None
    assert storage.bar is None
    dims = env.page.card(CARD_DIMENSIONS)
    assert dims is not None
    assert dims.tables[0].rowCount() == 2


def test_card_table_colours_follow_the_theme(env: Env, zoo: Path, icons_theme) -> None:
    from tinyh5.ui.theme.tokens import DARK

    file_id = env.open(zoo)
    env.show(file_id, "/netcdf/temperature")
    dims = env.page.card(CARD_DIMENSIONS)
    assert dims is not None
    table = dims.tables[0]
    item = table.item(0, 4)
    assert item is not None
    assert item.foreground().color().name() == LIGHT.accent_fg
    icons_theme.theme.set_preference("dark")
    env.qtbot.waitUntil(lambda: item.foreground().color().name() == DARK.accent_fg, timeout=WAIT_MS)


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
            }
        ),
    )
    return path


def _stored_size(env: Env) -> str | None:
    card = env.page.card(CARD_STORAGE)
    if card is None or card.rows is None:
        return None
    return card.rows.value_text("Stored size")


def test_storage_size_computing_then_the_size(env: Env) -> None:
    """A dataset of more than 25,000 chunks is sized by the worker: the Storage card read
    "Computing…" for good, while the Inspector showed the size within 100 ms (review)."""
    env.fake.op_delays["request_storage_size"] = 300
    file_id = env.open(_pending_file(env.fake))
    env.show(file_id, "/big")
    assert _stored_size(env) == "Computing…"
    calls = env.fake.calls("request_storage_size")
    assert [c.args["view"] for c in calls] == [VIEW]
    env.qtbot.waitUntil(
        lambda: _stored_size(env) == f"{fmt_bytes(400_000)} (400,000 bytes)", timeout=WAIT_MS
    )
    info = env.page.info()
    assert info is not None
    assert not info.storage_pending
    storage = env.page.card(CARD_STORAGE)
    assert storage is not None
    assert storage.bar is not None  # the logical/stored bar is back


def test_storage_size_of_a_real_sparse_dataset(env: Env, ci_fixture_path) -> None:
    file_id = env.open(ci_fixture_path("huge_sparse.h5"))
    env.show(file_id, "/sparse")
    env.qtbot.waitUntil(lambda: _stored_size(env) not in (None, "Computing…"), timeout=WAIT_MS)
    storage = env.page.card(CARD_STORAGE)
    assert storage is not None
    assert storage.rows is not None
    assert storage.rows.value_text("Compression ratio") is not None


def test_storage_size_not_computed_while_the_worker_is_unavailable(env: Env) -> None:
    file_id = env.open(_pending_file(env.fake))
    env.fake.set_worker_state("unavailable")
    env.show(file_id, "/big")
    env.qtbot.waitUntil(lambda: _stored_size(env) == STORAGE_WORKER_STOPPED, timeout=WAIT_MS)
    env.fake.set_worker_state("ready")  # the restarted worker computes it
    env.qtbot.waitUntil(
        lambda: _stored_size(env) == f"{fmt_bytes(400_000)} (400,000 bytes)", timeout=WAIT_MS
    )


# ------------------------------------------------------------------ memory
def test_the_shown_node_info_is_charged(env: Env, zoo: Path) -> None:
    """The summary keeps its own NodeInfo (1.9 MB for the 2,340-field compound): it reserves
    the producer-measured size in decoded_strings while shown (contract 3.6), as the
    Inspector's cache does."""
    inspected: list[Inspected] = []
    env.fake.inspected.connect(inspected.append)
    file_id = env.open(zoo)
    env.show(file_id, "/dtypes/compound_wide")
    nbytes = inspected[-1].nbytes
    assert nbytes > 1_000_000
    assert env.budget.used(DECODED_STRINGS) == nbytes
    env.show(file_id, "/dtypes/int8")  # replaced: the old reservation goes back
    assert env.budget.used(DECODED_STRINGS) == inspected[-1].nbytes
    env.page.clear()
    assert env.budget.used(DECODED_STRINGS) == 0
    env.show(file_id, "/dtypes/int8")
    env.fake.close_file(file_id)
    assert env.budget.used(DECODED_STRINGS) == 0
    env.show(env.open(zoo), "/dtypes/int8")
    env.page.release_memory()
    assert env.budget.used(DECODED_STRINGS) == 0


# ------------------------------------------------------------------ long and right-to-left names
#: The center's width in the default window layout (280 | 598 | 320 px).
DEFAULT_WIDTH = 598


def _names_file(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "names.h5"
    with h5py.File(path, "w") as f:
        for name in names:
            f.create_dataset(name, data=[1, 2, 3])
    return path


def _overflow(env: Env) -> list[str]:
    page = env.page
    problems = []
    bar = page.scroll_area.horizontalScrollBar()
    if bar.maximum() > 0:
        problems.append(f"scrolls sideways by {bar.maximum()} px")
    copy = page.header.copy
    right = copy.mapTo(page, copy.rect().topRight()).x()
    if right > page.width():
        problems.append(f"Copy path ends at {right} of {page.width()} px")
    return problems


def test_a_long_name_wraps_and_a_huge_one_is_shortened(env: Env, tmp_path: Path) -> None:
    """A name without spaces set the header's minimum width: above about 57 characters the
    center scrolled sideways and the copy button went out of view (review); a 100,000-character
    name was laid out whole, 650 ms per selection. Names wrap like paths and are shortened in
    the middle above DISPLAY_TEXT_MAX characters; copying and the accessible description keep
    the whole name."""
    long = (
        "sample_measurement_temperature_calibrated_2024_10_31_run_003_channel_A_extra_padding_xyz"
    )
    huge = "n" + "a" * 100_000
    file_id = env.open(_names_file(tmp_path, [long, huge]))
    env.page.resize(DEFAULT_WIDTH, 900)
    for name in (long, huge):
        env.show(file_id, "/" + name)
        with contextlib.suppress(QtTimeoutError):
            env.qtbot.waitUntil(lambda: not _overflow(env), timeout=2_000)
        assert not _overflow(env), len(name)
        label = env.page.header.name
        assert unbreakable(label.text()) == elide_middle(name)
        assert label.copy_text == name
        assert label.accessibleDescription() == name
    assert len(unbreakable(env.page.header.name.text())) <= DISPLAY_TEXT_MAX


def ink_left(widget: QWidget) -> int:
    """The x of the leftmost pixel of ``widget`` that differs from its background."""
    image = widget.grab().toImage()
    background = image.pixelColor(image.width() - 1, image.height() - 1)
    for x in range(image.width()):
        for y in range(image.height()):
            if image.pixelColor(x, y) != background:
                return round(x / image.devicePixelRatio())
    return image.width()


def test_a_right_to_left_name_and_path_stay_left_aligned(env: Env, tmp_path: Path) -> None:
    """'/مرحبا بالعالم' was laid out as right-to-left paragraphs: the title at the far right,
    away from its icon, and the path as 'مرحبا بالعالم/' (review). The path is laid out
    left-to-right; the name keeps its reading order and stays left-aligned."""
    name = "مرحبا بالعالم"
    file_id = env.open(_names_file(tmp_path, [name]))
    env.page.resize(DEFAULT_WIDTH, 900)
    env.show(file_id, "/" + name)
    header = env.page.header
    env.qtbot.waitUntil(lambda: header.path.width() > 200, timeout=WAIT_MS)
    assert ink_left(header.path) <= 4
    assert ink_left(header.name) <= 4
    assert header.path.copy_text == "/" + name
    header.copy.click()
    assert QGuiApplication.clipboard().text() == "/" + name

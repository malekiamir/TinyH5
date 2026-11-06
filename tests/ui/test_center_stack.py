"""CenterStack's Milestone 3 data page (contract 4.5.5, 7 #1, 3.9) with FakeBrowse and a
stand-in for ``GridPanel`` (the window test with the real panel is W3-A2's): ``data`` keyword-
only (M2's three-argument form unchanged), ``show_dataset`` with the Data and Summary tabs, the
Summary tab inspecting only when shown, tab switches of one dataset neither re-opening nor
re-inspecting, every other page closing the grid, ``pending_bbox`` passed through."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
import shiboken6
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse
from tests.fakes.grid import FakeGrid
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.gridgeom import CellRange
from tinyh5.services.ports import GridPort
from tinyh5.services.settings import Settings
from tinyh5.services.types import GroupStats
from tinyh5.ui.center.stack import CenterStack, empty_selection_state
from tinyh5.ui.center.summary import VIEW, ObjectSummaryPage
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.grid.panel import GridPanel
from tinyh5.ui.theme.fonts import fallback_data_font

pytestmark = pytest.mark.gui

WAIT_MS = 10_000


@dataclass
class _Stats:
    values: dict[tuple[int, str], GroupStats] = field(default_factory=dict)

    def group_stats(self, file_id: int, path: str) -> GroupStats | None:
        return self.values.get((file_id, path))


class FakeGridPanel(QWidget):
    """What CenterStack uses of ``GridPanel`` (4.5.4): ``show_dataset``, ``clear``, ``current``;
    it logs the calls. ``current()`` keeps the path as given, like the real panel may."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("gridPanel")
        self.calls: list[tuple[Any, ...]] = []
        self._current: tuple[int, str] | None = None

    def show_dataset(
        self,
        file_id: int,
        path: str,
        *,
        pending_bbox: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        self.calls.append(("show", file_id, path, pending_bbox))
        self._current = (file_id, path)

    def clear(self) -> None:
        self.calls.append(("clear",))
        self._current = None

    def current(self) -> tuple[int, str] | None:
        return self._current

    def last_call(self) -> tuple[Any, ...]:
        return self.calls[-1]


@dataclass
class Env:
    qtbot: QtBot
    fake: FakeBrowse
    budget: MemoryBudget
    summary: ObjectSummaryPage
    data: FakeGridPanel
    stack: CenterStack
    file_id: int = 0

    def inspects(self) -> int:
        return len([c for c in self.fake.calls("inspect") if c.args["view"] == VIEW])

    def summary_loaded(self, path: str) -> None:
        def done() -> bool:
            info = self.summary.info()
            return info is not None and info.path == path

        self.qtbot.waitUntil(done, timeout=WAIT_MS)


@pytest.fixture
def env(qtbot: QtBot, icons_theme: Any, ci_fixture_path: Any) -> Iterator[Env]:
    budget = MemoryBudget(256 * MiB)
    fake = FakeBrowse(budget)
    icons, theme = icons_theme.icons, icons_theme.theme
    summary = ObjectSummaryPage(fake, _Stats(), theme, icons, fallback_data_font(), budget=budget)
    data = FakeGridPanel()
    welcome, empty = WelcomePage(theme, icons), empty_selection_state(icons)
    stack = CenterStack(welcome, summary, empty, data=cast(Any, data))
    qtbot.addWidget(stack)
    stack.show()
    zoo: Path = ci_fixture_path("zoo.h5")
    file_id = fake.open_file(str(zoo))
    qtbot.waitUntil(lambda: fake.file_info(file_id) is not None, timeout=WAIT_MS)
    try:
        yield Env(qtbot, fake, budget, summary, data, stack, file_id)
    finally:
        summary.release_memory()
        fake.close()


def test_the_data_page_is_the_fourth_page(env: Env) -> None:
    stack = env.stack
    assert stack.count() == 4
    assert cast(Any, stack.data) is env.data
    assert stack.page() == "welcome"
    stack.show_dataset(env.file_id, "/dtypes/int32", "data")
    assert stack.page() == "data"
    assert stack.currentWidget() is env.data
    assert env.data.calls == [("show", env.file_id, "/dtypes/int32", None)]
    with pytest.raises(ValueError, match="dataset tab"):
        stack.show_dataset(env.file_id, "/dtypes/int32", "plot")  # type: ignore[arg-type]


def test_the_summary_inspects_only_when_its_tab_is_shown(env: Env) -> None:
    """7 #1 [UX2]: the Data tab does not inspect for the summary; Summary inspects the first
    time it is shown for the dataset; switching back and forth re-opens and re-inspects
    nothing; selecting the dataset again on the same tab does, as M2's re-selection did."""
    fid, stack, data = env.file_id, env.stack, env.data
    stack.show_dataset(fid, "/dtypes/int32", "data")
    assert env.inspects() == 0
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    assert stack.page() == "summary"
    assert env.inspects() == 1
    env.summary_loaded("/dtypes/int32")
    assert data.current() == (fid, "/dtypes/int32")  # kept open behind the Summary tab
    stack.show_dataset(fid, "/dtypes/int32", "data")
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    stack.show_dataset(fid, "dtypes/int32/", "data")  # the same path, written differently
    assert env.inspects() == 1
    assert data.calls == [("show", fid, "/dtypes/int32", None)]
    assert stack.page() == "data"
    stack.show_dataset(fid, "/dtypes/int32", "data")  # selected again: opened again
    assert data.last_call() == ("show", fid, "/dtypes/int32", None)
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    stack.show_dataset(fid, "/dtypes/int32", "summary")  # selected again: inspected again
    assert env.inspects() == 2


def test_a_new_dataset_replaces_the_hidden_views_of_the_old_one(env: Env) -> None:
    """One dataset view at a time (3.9): the grid of a dataset left on the Summary tab is
    closed, and a summary replaced by the Data tab releases its NodeInfo reservation."""
    fid, stack, data, summary = env.file_id, env.stack, env.data, env.summary
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    env.summary_loaded("/dtypes/int32")
    assert env.budget.used(DECODED_STRINGS) > 0
    stack.show_dataset(fid, "/dtypes/float64", "data")
    assert summary.current() is None  # cleared: nothing hidden holds the old object
    assert summary.info() is None
    assert data.current() == (fid, "/dtypes/float64")
    stack.show_dataset(fid, "/layouts/contiguous", "summary")
    assert data.last_call() == ("clear",)
    assert data.current() is None
    env.summary_loaded("/layouts/contiguous")
    stack.show_dataset(fid, "/dtypes/int32", "data", pending_bbox=((2, 5), (3, 4)))
    assert data.last_call() == ("show", fid, "/dtypes/int32", ((2, 5), (3, 4)))
    # a followed region reference on the dataset already shown is applied (not skipped)
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    stack.show_dataset(fid, "/dtypes/int32", "data", pending_bbox=((0, 1),))
    assert data.last_call() == ("show", fid, "/dtypes/int32", ((0, 1),))


@pytest.mark.parametrize("page", ["summary", "page_error", "error", "empty", "welcome"])
def test_every_other_page_closes_the_grid(env: Env, page: str) -> None:
    fid, stack, data = env.file_id, env.stack, env.data
    stack.show_dataset(fid, "/dtypes/int32", "data")
    error = plain_error("WorkerCrashed", "The background worker stopped.")
    if page == "summary":
        stack.show_summary(fid, "/groups")
    elif page == "page_error":
        stack.show_page_error(fid, "/groups", error)
    elif page == "error":
        stack.show_error(error)
    elif page == "empty":
        stack.show_empty()
    else:
        stack.show_welcome()
    assert data.calls == [("show", fid, "/dtypes/int32", None), ("clear",)]
    assert data.current() is None
    assert stack.page() == ("summary" if page in ("page_error", "error") else page)
    stack.show_empty()  # nothing open: no second clear
    assert data.calls.count(("clear",)) == 1


def test_without_a_data_page_datasets_show_the_summary(
    qtbot: QtBot, icons_theme: Any, ci_fixture_path: Any
) -> None:
    """M2's ``CenterStack(welcome, summary, empty)`` stays valid (test_summary.py,
    test_panel_states.py): ``show_dataset`` then shows the summary whatever the tab."""
    budget = MemoryBudget(256 * MiB)
    fake = FakeBrowse(budget)
    icons, theme = icons_theme.icons, icons_theme.theme
    summary = ObjectSummaryPage(fake, _Stats(), theme, icons, fallback_data_font())
    stack = CenterStack(WelcomePage(theme, icons), summary, empty_selection_state(icons))
    qtbot.addWidget(stack)
    try:
        assert stack.data is None
        assert stack.count() == 3
        file_id = fake.open_file(str(ci_fixture_path("zoo.h5")))
        qtbot.waitUntil(lambda: fake.file_info(file_id) is not None, timeout=WAIT_MS)
        stack.show_dataset(file_id, "/dtypes/int32", "data")
        assert stack.page() == "summary"
        assert summary.current() == (file_id, "/dtypes/int32")
    finally:
        summary.release_memory()
        fake.close()


def test_the_real_grid_panel_follows_the_stack(
    env: Env, settings: Settings, icons_theme: Any, ci_fixture_path: Any
) -> None:
    """Wave-3a integration of W3-A1's stack with W3-B's real ``GridPanel`` (on FakeGrid): the
    Data tab opens the grid; switching to the Summary tab of the same dataset and back neither
    re-opens it nor loses its view; another page closes it (its reservation released, its view
    state kept), and showing the dataset again restores that state; a followed region box is
    applied to the dataset already shown."""
    fid, fake = env.file_id, env.fake
    grid = FakeGrid(env.budget, delay_ms=0)
    grid.add_file(fid, ci_fixture_path("zoo.h5"))
    panel = GridPanel(
        cast(GridPort, grid),
        fake,
        env.budget,
        settings,
        icons_theme.theme,
        fallback_data_font(),
    )
    icons, theme = icons_theme.icons, icons_theme.theme
    summary = ObjectSummaryPage(
        fake, _Stats(), theme, icons, fallback_data_font(), budget=env.budget
    )
    stack = CenterStack(
        WelcomePage(theme, icons), summary, empty_selection_state(icons), data=panel
    )
    stack.resize(900, 600)
    stack.show()
    path = "/layouts/contiguous"

    def summary_loaded() -> bool:
        info = summary.info()
        return info is not None and info.path == path

    try:
        stack.show_dataset(fid, path, "data")
        assert stack.page() == "data"
        env.qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        c = panel.controller
        assert panel.current() == (fid, path)
        assert len(grid.calls("open")) == 1
        assert env.inspects() == 0  # the Summary tab inspects only when shown
        c.selection.click(7, 2)
        stack.show_dataset(fid, path, "summary")
        assert stack.page() == "summary"
        env.qtbot.waitUntil(summary_loaded, timeout=WAIT_MS)
        assert env.inspects() == 1
        assert panel.current() == (fid, path)  # the hidden grid keeps its view
        stack.show_dataset(fid, path, "data")
        assert stack.page() == "data"
        assert len(grid.calls("open")) == 1
        assert env.inspects() == 1
        assert c.selection.current == (7, 2)
        stack.show_summary(fid, "/groups")  # another page closes the grid
        assert panel.current() is None
        assert c.phase == "idle"
        assert c.opened_payload is None
        stack.show_dataset(fid, path, "data")
        env.qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        assert len(grid.calls("open")) == 2
        assert c.selection.current == (7, 2)  # GridState restored the view
        stack.show_dataset(fid, path, "data", pending_bbox=((2, 5), (3, 4)))
        assert len(grid.calls("open")) == 2
        assert c.selection.ranges == [CellRange(2, 5, 3, 4)]
        stack.show_welcome()
        assert panel.current() is None
    finally:
        panel.release()
        summary.release_memory()
        grid.close()
        shiboken6.delete(stack)

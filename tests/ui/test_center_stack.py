"""CenterStack's data page (M3 contract 4.5.5, 7 #1, 3.9) and plot page (M4 contract 4.5.2,
7 #1-#4, 8.2) with FakeBrowse, a stand-in for ``GridPanel`` and a stub ``PlotPage`` (the real
``PlotPanel`` arrives in wave 3a; the window test with both is W3-A2's): ``data`` and ``plot``
keyword-only (M2's three-argument form and M3's ``data=`` form unchanged), ``show_dataset`` with
the Data, Plot and Summary tabs, the Summary tab inspecting only when shown, tab switches of one
dataset neither re-opening, re-plotting nor re-inspecting, the Plot tab keeping the same
dataset's grid open and hidden, every other page closing the grid and the plot, Show Data Below
Plot moving the real ``GridPanel`` without a reopen [UX8], pending targets passed through.

Milestone 5a (4.5 #2, 3.3, 8.2): the image page with a stub ``ImagePage`` (the real
``ImagePanel`` is W3-B's, the window's use of both W4-A's): ``image`` keyword-only and a
``QWidget``, ``show_dataset(..., "image")`` showing it (without one ``"image"`` is ``"data"``),
tab switches of one dataset keeping the image, every other dataset and page closing it, and the
Image tab closing the grid and plot of another dataset while leaving this dataset's grid where it
is (pending targets applied to it)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
import shiboken6
from PySide6.QtWidgets import QSplitter, QVBoxLayout, QWidget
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
from tinyh5.ui.center.stack import CenterStack, ImagePage, PlotPage, empty_selection_state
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
        pending_column: int | None = None,
    ) -> None:
        if pending_column is None:
            self.calls.append(("show", file_id, path, pending_bbox))
        else:
            self.calls.append(("show", file_id, path, pending_bbox, pending_column))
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
    assert stack.plot is None
    assert stack.page() == "welcome"
    stack.show_dataset(env.file_id, "/dtypes/int32", "data")
    assert stack.page() == "data"
    # the data page is a container holding the panel, so the panel can move (M4 4.5.2)
    assert stack.data_page is not None
    assert stack.currentWidget() is stack.data_page
    assert stack.data_page.objectName() == "centerDataPage"
    assert env.data.parentWidget() is stack.data_page
    assert env.data.calls == [("show", env.file_id, "/dtypes/int32", None)]
    with pytest.raises(ValueError, match="dataset tab"):
        stack.show_dataset(env.file_id, "/dtypes/int32", "graph")  # type: ignore[arg-type]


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


# =================================================================================== plot page
class FakePlotPage(QWidget):
    """A stub of what CenterStack uses of ``PlotPanel`` (the ``PlotPage`` Protocol, M4 4.5.2):
    ``show_dataset``, ``clear``, ``current``, ``grid_host`` and ``set_data_below``; it logs the
    calls. ``host`` picks the grid host: a widget with a layout (as ``PlotPanel``'s splitter
    half), a bare widget, or a splitter."""

    def __init__(self, host: str = "layout") -> None:
        super().__init__()
        self.setObjectName("plotPanel")
        self.calls: list[tuple[Any, ...]] = []
        self._current: tuple[int, str] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.area = QWidget(self)
        layout.addWidget(self.area, 1)
        self.host: QWidget = QSplitter(self) if host == "splitter" else QWidget(self)
        if host == "layout":
            QVBoxLayout(self.host).setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.host, 1)
        self.host.hide()

    def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None:
        self.calls.append(("show", file_id, path, spec))
        self._current = (file_id, path)

    def clear(self) -> None:
        self.calls.append(("clear",))
        self._current = None

    def current(self) -> tuple[int, str] | None:
        return self._current

    def grid_host(self) -> QWidget:
        return self.host

    def set_data_below(self, on: bool) -> None:
        self.calls.append(("below", on))
        self.host.setVisible(on)

    def shows(self) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] == "show"]

    def clears(self) -> int:
        return self.calls.count(("clear",))


@dataclass
class PlotEnv:
    env: Env
    plot: FakePlotPage
    stack: CenterStack

    @property
    def data(self) -> FakeGridPanel:
        return self.env.data


@pytest.fixture
def make_plot_stack(env: Env, icons_theme: Any) -> Iterator[Callable[[FakePlotPage], CenterStack]]:
    """A second stack holding the env's summary and grid stand-in (the env's own stack gives
    them up: a widget has one parent) and a plot page. At teardown the env's stack takes its
    pages back before the plot stack is deleted, so the env's teardown finds them alive."""
    made: list[CenterStack] = []
    icons, theme = icons_theme.icons, icons_theme.theme

    def make(plot: FakePlotPage) -> CenterStack:
        stack = CenterStack(
            WelcomePage(theme, icons),
            env.summary,
            empty_selection_state(icons),
            data=cast(Any, env.data),
            plot=plot,
        )
        stack.resize(800, 600)
        stack.show()
        made.append(stack)
        return stack

    try:
        yield make
    finally:
        for stack in made:
            env.stack.addWidget(env.summary)
            env.stack.addWidget(env.data)
            shiboken6.delete(stack)


@pytest.fixture
def penv(env: Env, make_plot_stack: Callable[[FakePlotPage], CenterStack]) -> PlotEnv:
    plot = FakePlotPage()
    return PlotEnv(env, plot, make_plot_stack(plot))


def test_the_plot_page_is_the_fifth_page(penv: PlotEnv) -> None:
    stack, plot, data = penv.stack, penv.plot, penv.data
    assert stack.count() == 5
    assert stack.plot is plot
    assert stack.indexOf(plot) == 4
    fid = penv.env.file_id
    stack.show_dataset(fid, "/dtypes/int32", "plot")
    assert stack.page() == "plot"
    assert stack.currentWidget() is plot
    assert plot.shows() == [("show", fid, "/dtypes/int32", None)]
    assert data.calls == []  # the Plot tab does not open the grid (data below is off)
    assert not stack.data_below()
    assert not stack.grid_below()
    with pytest.raises(ValueError, match="dataset tab"):
        stack.show_dataset(fid, "/dtypes/int32", "graph")  # type: ignore[arg-type]


def test_the_plot_page_must_be_a_widget(env: Env, icons_theme: Any) -> None:
    icons, theme = icons_theme.icons, icons_theme.theme

    class NotAWidget:
        def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None: ...

        def clear(self) -> None: ...

        def current(self) -> tuple[int, str] | None:
            return None

        def grid_host(self) -> QWidget:
            return QWidget()

        def set_data_below(self, on: bool) -> None: ...

    page: PlotPage = NotAWidget()
    with pytest.raises(TypeError, match="QWidget"):
        CenterStack(WelcomePage(theme, icons), env.summary, empty_selection_state(icons), plot=page)


def test_without_a_plot_page_the_plot_tab_shows_the_data(env: Env) -> None:
    """M4 4.5.2: without a plot page ``"plot"`` behaves as ``"data"`` (M3's window, wave 2)."""
    fid, stack, data = env.file_id, env.stack, env.data
    stack.show_dataset(fid, "/dtypes/int32", "plot")
    assert stack.page() == "data"
    assert data.calls == [("show", fid, "/dtypes/int32", None)]
    stack.show_dataset(fid, "/dtypes/int32", "plot", pending_bbox=((3, 4),), pending_column=0)
    assert data.last_call() == ("show", fid, "/dtypes/int32", ((3, 4),), 0)


def test_the_plot_tab_keeps_the_same_datasets_grid_open_and_hidden(penv: PlotEnv) -> None:
    """M4 4.5.2, 7 #3: switching the tabs of one dataset keeps the grid, the plot (with its
    scans) and the summary; nothing is opened, plotted or inspected again."""
    env, stack, plot, data = penv.env, penv.stack, penv.plot, penv.data
    fid, path = env.file_id, "/dtypes/int32"
    stack.show_dataset(fid, path, "data")
    stack.show_dataset(fid, path, "plot")
    assert stack.page() == "plot"
    assert data.calls == [("show", fid, path, None)]  # not closed, not re-opened
    assert data.current() == (fid, path)
    assert not data.isVisible()  # hidden behind the plot page
    assert plot.shows() == [("show", fid, path, None)]
    stack.show_dataset(fid, path, "summary")
    env.summary_loaded(path)
    stack.show_dataset(fid, "dtypes/int32/", "plot")  # the same path, written differently
    stack.show_dataset(fid, path, "data")
    assert data.calls == [("show", fid, path, None)]
    assert plot.shows() == [("show", fid, path, None)]
    assert plot.clears() == 0
    assert plot.current() == (fid, path)  # kept behind the Data tab
    assert env.inspects() == 1
    stack.show_dataset(fid, path, "plot")
    stack.show_dataset(fid, path, "plot")  # selected again on the Plot tab: plotted again
    assert plot.shows() == [("show", fid, path, None)] * 2
    assert data.calls == [("show", fid, path, None)]


def test_another_dataset_closes_the_views_of_the_old_one(penv: PlotEnv) -> None:
    """One dataset view at a time (M3 3.9, M4 7 #3): a plot or grid of another dataset is
    closed by every tab, and the summary of another object is cleared by the Plot tab."""
    env, stack, plot, data = penv.env, penv.stack, penv.plot, penv.data
    fid, summary = env.file_id, env.summary
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    env.summary_loaded("/dtypes/int32")
    assert env.budget.used(DECODED_STRINGS) > 0
    stack.show_dataset(fid, "/dtypes/float64", "plot")
    assert summary.current() is None  # cleared: nothing hidden holds the old object
    assert plot.current() == (fid, "/dtypes/float64")
    stack.show_dataset(fid, "/dtypes/float64", "data")
    assert data.current() == (fid, "/dtypes/float64")
    stack.show_dataset(fid, "/dtypes/int32", "plot")  # another dataset: the grid closes
    assert data.last_call() == ("clear",)
    assert plot.current() == (fid, "/dtypes/int32")
    assert plot.clears() == 0  # the plot page replaces its own dataset
    stack.show_dataset(fid, "/dtypes/float64", "data")  # the Data tab closes the old plot
    assert plot.calls[-1] == ("clear",)
    assert plot.current() is None
    stack.show_dataset(fid, "/dtypes/float64", "plot")
    stack.show_dataset(fid, "/layouts/contiguous", "summary")  # Summary of another object
    assert plot.calls[-1] == ("clear",)
    assert data.last_call() == ("clear",)
    env.summary_loaded("/layouts/contiguous")


@pytest.mark.parametrize("page", ["summary", "page_error", "error", "empty", "welcome"])
def test_every_other_page_closes_the_grid_and_the_plot(penv: PlotEnv, page: str) -> None:
    stack, plot, data = penv.stack, penv.plot, penv.data
    fid = penv.env.file_id
    stack.show_dataset(fid, "/dtypes/int32", "data")
    stack.show_dataset(fid, "/dtypes/int32", "plot")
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
    assert plot.calls == [("show", fid, "/dtypes/int32", None), ("clear",)]
    assert (data.current(), plot.current()) == (None, None)
    assert stack.page() == ("summary" if page in ("page_error", "error") else page)
    stack.show_empty()  # nothing open: no second clear
    assert (data.calls.count(("clear",)), plot.clears()) == (1, 1)


@pytest.mark.parametrize("host", ["layout", "bare", "splitter"])
def test_data_below_moves_the_grid_under_the_plot_and_back(
    env: Env, make_plot_stack: Callable[[FakePlotPage], CenterStack], host: str
) -> None:
    """M4 4.5.2, 7 #4 [UX8]: with data below on, the Plot tab puts the grid (showing this
    dataset) into the plot's grid host; the Data tab moves it back; turning it off on the Plot
    tab moves it back too, keeping the dataset; nothing is opened twice."""
    plot = FakePlotPage(host)
    stack = make_plot_stack(plot)
    data, fid, path = env.data, env.file_id, "/dtypes/int32"
    page = stack.data_page
    assert page is not None
    stack.set_data_below(True)
    assert stack.data_below()
    assert plot.calls == [("below", True)]
    assert data.parentWidget() is page  # not on the Plot tab: nothing moves yet
    stack.show_dataset(fid, path, "plot")
    assert stack.grid_below()
    assert data.parentWidget() is plot.host
    assert data.isVisible()
    assert data.calls == [("show", fid, path, None)]  # opened below the plot
    assert plot.shows() == [("show", fid, path, None)]
    stack.show_dataset(fid, path, "data")
    assert not stack.grid_below()
    assert data.parentWidget() is page
    assert data.isVisible()
    assert stack.page() == "data"
    stack.show_dataset(fid, path, "plot")
    assert data.parentWidget() is plot.host
    assert data.calls == [("show", fid, path, None)]  # moved, never re-opened
    stack.set_data_below(False)
    assert plot.calls[-1] == ("below", False)
    assert data.parentWidget() is page
    assert data.current() == (fid, path)  # kept hidden, as behind the Summary tab
    assert not plot.host.isVisible()
    stack.set_data_below(True)  # on the Plot tab: moved now
    assert data.parentWidget() is plot.host
    assert data.isVisible()
    assert data.calls == [("show", fid, path, None)]
    stack.show_dataset(fid, "/dtypes/float64", "plot")  # another dataset: the grid follows
    assert data.calls[-2:] == [("clear",), ("show", fid, "/dtypes/float64", None)]
    assert data.parentWidget() is plot.host


def test_data_below_shows_the_plotted_dataset_when_switched_on(penv: PlotEnv) -> None:
    """Switching data below on while the Plot tab shows a dataset the grid does not hold
    opens it in the grid below the plot; without a plotted dataset the grid only moves."""
    stack, plot, data = penv.stack, penv.plot, penv.data
    fid = penv.env.file_id
    stack.show_dataset(fid, "/dtypes/int32", "plot")
    assert data.calls == []
    stack.set_data_below(True)
    assert data.parentWidget() is plot.host
    assert data.calls == [("show", fid, "/dtypes/int32", None)]
    plot.clear()
    stack.set_data_below(False)
    stack.set_data_below(True)
    assert data.calls == [("show", fid, "/dtypes/int32", None)]


def test_turning_data_below_off_on_another_tab_brings_the_grid_home(penv: PlotEnv) -> None:
    """The grid is never left in a hidden host: switching data below off while the Summary
    tab shows moves it back at once, and the Plot tab then leaves it in the data page."""
    stack, plot, data = penv.stack, penv.plot, penv.data
    fid, path = penv.env.file_id, "/dtypes/int32"
    stack.set_data_below(True)
    stack.show_dataset(fid, path, "plot")
    assert stack.grid_below()
    stack.show_dataset(fid, path, "summary")
    assert stack.grid_below()  # the Summary tab does not move it (the plot keeps it)
    assert data.current() == (fid, path)
    stack.set_data_below(False)
    assert not stack.grid_below()
    assert data.parentWidget() is stack.data_page
    stack.show_dataset(fid, path, "plot")
    assert not stack.grid_below()
    assert data.calls == [("show", fid, path, None)]
    assert plot.shows() == [("show", fid, path, None)]  # a tab switch: not plotted again
    assert stack.page() == "plot"


def test_pending_targets_reach_the_grid_from_the_plot_tab(penv: PlotEnv) -> None:
    """A pending grid target (a plotted point's cell and column, M4 4.5.5) given with the Plot
    tab is applied to the grid below the plot, or to the hidden grid holding this dataset;
    otherwise it is left to the window (the grid is not opened behind the plot)."""
    stack, plot, data = penv.stack, penv.plot, penv.data
    fid, path = penv.env.file_id, "/dtypes/int32"
    stack.show_dataset(fid, path, "plot", pending_bbox=((5, 6),), pending_column=0)
    assert data.calls == []
    stack.show_dataset(fid, path, "data")
    stack.show_dataset(fid, path, "plot", pending_bbox=((7, 8),), pending_column=0)
    assert data.last_call() == ("show", fid, path, ((7, 8),), 0)
    assert stack.page() == "plot"
    assert plot.shows() == [("show", fid, path, None)]  # the plot already shows it
    stack.set_data_below(True)
    stack.show_dataset(fid, path, "plot", pending_bbox=((9, 10),))
    assert data.last_call() == ("show", fid, path, ((9, 10),))
    assert data.parentWidget() is plot.host
    stack.show_dataset(fid, path, "data", pending_bbox=((1, 2),), pending_column=0)
    assert data.last_call() == ("show", fid, path, ((1, 2),), 0)
    assert data.parentWidget() is stack.data_page


def test_data_below_moves_the_real_grid_panel_without_a_reopen(
    env: Env, settings: Settings, icons_theme: Any, ci_fixture_path: Any
) -> None:
    """[UX8] with the real ``GridPanel`` on FakeGrid: Show Data Below Plot moves the live panel
    under the plot and back; the port's ``open`` count stays 1, the view (selection, phase)
    is kept, and the grid below the plot still answers the linked cursor (``show_point``)."""
    fid, fake = env.file_id, env.fake
    grid = FakeGrid(env.budget, delay_ms=0)
    grid.add_file(fid, ci_fixture_path("zoo.h5"))
    panel = GridPanel(
        cast(GridPort, grid), fake, env.budget, settings, icons_theme.theme, fallback_data_font()
    )
    icons, theme = icons_theme.icons, icons_theme.theme
    summary = ObjectSummaryPage(
        fake, _Stats(), theme, icons, fallback_data_font(), budget=env.budget
    )
    plot = FakePlotPage()
    stack = CenterStack(
        WelcomePage(theme, icons),
        summary,
        empty_selection_state(icons),
        data=panel,
        plot=plot,
    )
    stack.resize(900, 600)
    stack.show()
    path = "/layouts/contiguous"
    try:
        stack.show_dataset(fid, path, "data")
        env.qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        c = panel.controller
        c.selection.click(7, 2)
        assert len(grid.calls("open")) == 1
        stack.show_dataset(fid, path, "plot")  # data below off: the grid stays, hidden
        assert panel.current() == (fid, path)
        assert not panel.isVisible()
        assert panel.show_point((12, 0), 1)  # the hidden grid follows the plot [UX7]
        assert c.selection.current == (12, 1)
        stack.set_data_below(True)
        assert panel.parentWidget() is plot.host
        assert panel.isVisible()
        env.qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        assert c.phase == "ready"
        assert c.selection.current == (12, 1)
        assert panel.show_point((3, 0), None)
        assert c.selection.current == (3, 1)
        stack.show_dataset(fid, path, "data")
        assert panel.parentWidget() is stack.data_page
        assert panel.isVisible()
        env.qtbot.waitUntil(lambda: panel.controller.filled, timeout=WAIT_MS)
        stack.show_dataset(fid, path, "plot")
        assert panel.parentWidget() is plot.host
        stack.set_data_below(False)
        assert panel.parentWidget() is stack.data_page
        assert len(grid.calls("open")) == 1  # every move kept the open view [UX8]
        assert c.phase == "ready"
        assert c.selection.current == (3, 1)
        stack.show_welcome()
        assert panel.current() is None
        assert plot.current() is None
    finally:
        panel.release()
        summary.release_memory()
        grid.close()
        shiboken6.delete(stack)


# ================================================================================== image page
class FakeImagePage(QWidget):
    """A stub of what CenterStack uses of ``ImagePanel`` (the ``ImagePage`` Protocol, M5a
    4.5 #2): ``show_dataset``, ``clear`` and ``current``; it logs the calls."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("imagePanel")
        self.calls: list[tuple[Any, ...]] = []
        self._current: tuple[int, str] | None = None

    def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None:
        self.calls.append(("show", file_id, path, spec))
        self._current = (file_id, path)

    def clear(self) -> None:
        self.calls.append(("clear",))
        self._current = None

    def current(self) -> tuple[int, str] | None:
        return self._current

    def shows(self) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] == "show"]

    def clears(self) -> int:
        return self.calls.count(("clear",))


@dataclass
class ImageEnv:
    env: Env
    plot: FakePlotPage
    image: FakeImagePage
    stack: CenterStack

    @property
    def data(self) -> FakeGridPanel:
        return self.env.data

    @property
    def fid(self) -> int:
        return self.env.file_id


@pytest.fixture
def ienv(env: Env, icons_theme: Any) -> Iterator[ImageEnv]:
    """A stack holding the env's summary and grid stand-in, a plot page and an image page (the
    env's stack gets its pages back at teardown, as ``make_plot_stack`` does)."""
    icons, theme = icons_theme.icons, icons_theme.theme
    plot, image = FakePlotPage(), FakeImagePage()
    stack = CenterStack(
        WelcomePage(theme, icons),
        env.summary,
        empty_selection_state(icons),
        data=cast(Any, env.data),
        plot=plot,
        image=image,
    )
    stack.resize(800, 600)
    stack.show()
    try:
        yield ImageEnv(env, plot, image, stack)
    finally:
        env.stack.addWidget(env.summary)
        env.stack.addWidget(env.data)
        shiboken6.delete(stack)


def test_the_image_page_is_the_sixth_page(ienv: ImageEnv) -> None:
    stack, image, plot, data, fid = ienv.stack, ienv.image, ienv.plot, ienv.data, ienv.fid
    assert stack.count() == 6
    assert stack.image is image
    assert stack.indexOf(image) == 5
    assert stack.indexOf(plot) == 4
    stack.show_dataset(fid, "/images/gray", "image")
    assert stack.page() == "image"
    assert stack.currentWidget() is image
    assert image.shows() == [("show", fid, "/images/gray", None)]
    assert data.calls == []  # the Image tab does not open the grid
    assert plot.calls == []  # nor plot
    assert ienv.env.inspects() == 0  # nor inspect for the summary
    with pytest.raises(ValueError, match="dataset tab"):
        stack.show_dataset(fid, "/images/gray", "graph")  # type: ignore[arg-type]


def test_the_image_page_must_be_a_widget(env: Env, icons_theme: Any) -> None:
    icons, theme = icons_theme.icons, icons_theme.theme

    class NotAWidget:
        def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None: ...

        def clear(self) -> None: ...

        def current(self) -> tuple[int, str] | None:
            return None

    page: ImagePage = NotAWidget()
    with pytest.raises(TypeError, match="image page must be a QWidget"):
        CenterStack(
            WelcomePage(theme, icons), env.summary, empty_selection_state(icons), image=page
        )
    assert env.summary.parentWidget() is env.stack  # nothing was adopted


def test_without_an_image_page_the_image_tab_shows_the_data(
    env: Env, penv: PlotEnv, qtbot: QtBot, icons_theme: Any, ci_fixture_path: Any
) -> None:
    """M5a 4.5 #2: without an image page ``"image"`` behaves as ``"data"`` (with a plot page
    too, the plot of another dataset closing); without a data page the summary shows."""
    stack, data, plot, fid = penv.stack, penv.data, penv.plot, env.file_id
    assert stack.image is None
    stack.show_dataset(fid, "/dtypes/float64", "plot")
    stack.show_dataset(fid, "/images/gray", "image")
    assert stack.page() == "data"
    assert data.calls == [("show", fid, "/images/gray", None)]
    assert plot.calls[-1] == ("clear",)
    stack.show_dataset(fid, "/images/gray", "image", pending_bbox=((3, 4),), pending_column=0)
    assert data.last_call() == ("show", fid, "/images/gray", ((3, 4),), 0)
    budget = MemoryBudget(256 * MiB)
    fake = FakeBrowse(budget)
    icons, theme = icons_theme.icons, icons_theme.theme
    summary = ObjectSummaryPage(fake, _Stats(), theme, icons, fallback_data_font())
    bare = CenterStack(WelcomePage(theme, icons), summary, empty_selection_state(icons))
    qtbot.addWidget(bare)
    try:
        file_id = fake.open_file(str(ci_fixture_path("zoo.h5")))
        qtbot.waitUntil(lambda: fake.file_info(file_id) is not None, timeout=WAIT_MS)
        bare.show_dataset(file_id, "/images/gray", "image")
        assert bare.page() == "summary"
        assert summary.current() == (file_id, "/images/gray")
    finally:
        summary.release_memory()
        fake.close()


def test_tab_switches_of_one_dataset_keep_the_image(ienv: ImageEnv) -> None:
    """M5a 3.3: switching the tabs of one dataset keeps the image (its overview): nothing is
    shown, opened, plotted or inspected again; selecting it again on the Image tab shows it
    again, as a new selection does."""
    env, stack, image, plot, data, fid = (
        ienv.env,
        ienv.stack,
        ienv.image,
        ienv.plot,
        ienv.data,
        ienv.fid,
    )
    path = "/images/gray"
    stack.show_dataset(fid, path, "data")
    stack.show_dataset(fid, path, "image")
    assert stack.page() == "image"
    assert data.calls == [("show", fid, path, None)]  # kept open and hidden
    assert data.current() == (fid, path)
    assert not data.isVisible()
    stack.show_dataset(fid, path, "plot")
    stack.show_dataset(fid, "images/gray/", "image")  # the same path, written differently
    stack.show_dataset(fid, path, "summary")
    env.summary_loaded(path)
    stack.show_dataset(fid, path, "image")
    stack.show_dataset(fid, path, "data")
    assert image.shows() == [("show", fid, path, None)]
    assert image.clears() == 0
    assert image.current() == (fid, path)  # kept behind the Data tab
    assert plot.shows() == [("show", fid, path, None)]
    assert plot.clears() == 0
    assert data.calls == [("show", fid, path, None)]
    assert env.inspects() == 1
    stack.show_dataset(fid, path, "image")
    stack.show_dataset(fid, path, "image")  # selected again on the Image tab: shown again
    assert image.shows() == [("show", fid, path, None)] * 2


@pytest.mark.parametrize("tab", ["data", "plot", "summary"])
def test_another_dataset_closes_the_image(ienv: ImageEnv, tab: str) -> None:
    """One dataset view at a time (M5a 3.3): every tab of another dataset closes the image of
    the old one (its build and region jobs cancelled, its overview dropped)."""
    env, stack, image, fid = ienv.env, ienv.stack, ienv.image, ienv.fid
    stack.show_dataset(fid, "/images/gray", "image")
    stack.show_dataset(fid, "/images/large", tab)  # type: ignore[arg-type]
    assert image.calls == [("show", fid, "/images/gray", None), ("clear",)]
    assert image.current() is None
    assert stack.page() == tab
    if tab == "summary":
        env.summary_loaded("/images/large")
    stack.show_dataset(fid, "/images/large", "data")  # nothing open: no second clear
    assert image.clears() == 1


def test_the_image_tab_closes_the_views_of_another_dataset(ienv: ImageEnv) -> None:
    """The Image tab closes the grid and the plot of another dataset and clears the summary of
    another object (releasing its NodeInfo reservation); the image page replaces its own
    dataset (no clear)."""
    env, stack, image, plot, data, fid = (
        ienv.env,
        ienv.stack,
        ienv.image,
        ienv.plot,
        ienv.data,
        ienv.fid,
    )
    stack.show_dataset(fid, "/dtypes/int32", "summary")
    env.summary_loaded("/dtypes/int32")
    assert env.budget.used(DECODED_STRINGS) > 0
    stack.show_dataset(fid, "/images/gray", "image")
    assert env.summary.current() is None
    assert env.summary.info() is None
    stack.show_dataset(fid, "/dtypes/int32", "data")
    stack.show_dataset(fid, "/dtypes/int32", "plot")
    assert image.calls[-1] == ("clear",)
    stack.show_dataset(fid, "/images/large", "image")
    assert data.last_call() == ("clear",)
    assert plot.calls[-1] == ("clear",)
    assert (data.current(), plot.current()) == (None, None)
    assert image.current() == (fid, "/images/large")
    stack.show_dataset(fid, "/images/gray", "image")  # another image: replaced, not cleared
    assert image.shows()[-1] == ("show", fid, "/images/gray", None)
    assert image.calls[-2:] == [
        ("show", fid, "/images/large", None),
        ("show", fid, "/images/gray", None),
    ]


@pytest.mark.parametrize("page", ["summary", "page_error", "error", "empty", "welcome"])
def test_every_other_page_closes_the_grid_the_plot_and_the_image(ienv: ImageEnv, page: str) -> None:
    stack, image, plot, data, fid = ienv.stack, ienv.image, ienv.plot, ienv.data, ienv.fid
    path = "/images/gray"
    for tab in ("data", "plot", "image"):
        stack.show_dataset(fid, path, tab)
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
    assert data.calls == [("show", fid, path, None), ("clear",)]
    assert plot.calls == [("show", fid, path, None), ("clear",)]
    assert image.calls == [("show", fid, path, None), ("clear",)]
    assert (data.current(), plot.current(), image.current()) == (None, None, None)
    assert stack.page() == ("summary" if page in ("page_error", "error") else page)
    stack.show_empty()  # nothing open: no second clear
    assert (data.calls.count(("clear",)), plot.clears(), image.clears()) == (1, 1, 1)


def test_pending_targets_reach_the_grid_from_the_image_tab(ienv: ImageEnv) -> None:
    """A pending grid target given with the Image tab (Show Pixel in Data's cell, kept by the
    window) is applied to the hidden grid holding this dataset; otherwise it is left to the
    window (the grid is not opened behind the image)."""
    stack, image, data, fid = ienv.stack, ienv.image, ienv.data, ienv.fid
    path = "/images/gray"
    stack.show_dataset(fid, path, "image", pending_bbox=((5, 6),), pending_column=7)
    assert data.calls == []
    stack.show_dataset(fid, path, "data")
    stack.show_dataset(fid, path, "image", pending_bbox=((7, 8),), pending_column=9)
    assert data.last_call() == ("show", fid, path, ((7, 8),), 9)
    assert stack.page() == "image"
    assert image.shows() == [("show", fid, path, None)]  # a tab switch: not shown again
    stack.show_dataset(fid, path, "image", pending_bbox=((1, 2),))
    assert data.last_call() == ("show", fid, path, ((1, 2),))


def test_the_image_tab_leaves_the_grid_below_the_plot(ienv: ImageEnv) -> None:
    """With Show Data Below Plot on, the Image tab does not move the grid out of the plot's grid
    host (the plot keeps it, as behind the Summary tab); the Data tab brings it home."""
    stack, plot, data, fid = ienv.stack, ienv.plot, ienv.data, ienv.fid
    path = "/images/gray"
    stack.set_data_below(True)
    stack.show_dataset(fid, path, "plot")
    assert data.parentWidget() is plot.host
    stack.show_dataset(fid, path, "image")
    assert stack.grid_below()
    assert data.current() == (fid, path)
    assert data.calls == [("show", fid, path, None)]
    stack.show_dataset(fid, path, "data")
    assert not stack.grid_below()
    assert data.parentWidget() is stack.data_page
    assert data.calls == [("show", fid, path, None)]

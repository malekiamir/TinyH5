"""The center area: welcome page, object summary, empty selection, or a dataset's data grid,
plot or image (contract 4.8; Milestone 3 contract 4.5.5, 7 #1; Milestone 4 contract 4.5.2,
7 #1-#4; Milestone 5a contract 4.5 #2, 3.3). UI thread only.

``MainWindow`` shows the welcome page while no file row exists, the summary for the selected
object, and the empty-selection page ("Select an object in the tree to see its summary") when
files are open but nothing is selected. A dataset row shows the Data | Plot | Summary | Image tab
bar above the stack (the window's) and :meth:`CenterStack.show_dataset` with the chosen tab:
``"data"`` shows the data page (a container holding the ``GridPanel`` given as ``data``),
``"plot"`` the plot page (the ``PlotPanel`` given as ``plot``), ``"summary"`` the summary,
``"image"`` the image page (the ``ImagePanel`` given as ``image``).

* **The Summary tab inspects only when it is shown** [UX2]: ``show_dataset(..., "data")`` does
  not ask the summary to inspect, and switching between the tabs of one dataset (the summary,
  the grid or the plot already shows it, hidden) shows it again without a new inspect, open or
  scan.
* **One dataset view at a time** (M3 3.9, M4 7 #3, M5a 3.3): every page other than this
  dataset's closes the grid (``GridPanel.clear()``: its view state is kept for Back/Forward, its
  requests cancelled and its tiles released), the plot (``PlotPage.clear()``: its view state
  saved, its scans cancelled) and the image (``ImagePage.clear()``: its build and region jobs
  cancelled, its overview dropped, its view state kept for the session), so a dataset left for a
  group, another dataset, the welcome page or an error never keeps reading, scanning or holding
  memory while hidden; and the summary forgets an object the Data, Plot or Image tab replaced,
  releasing its NodeInfo reservation. Switching the tabs of one dataset keeps its grid, its plot
  (with their scans) and its image (with its overview).
* **Show Data Below Plot** (:meth:`CenterStack.set_data_below`, M4 7 #4 [UX8]): while it is on
  and the Plot tab is shown, the live ``GridPanel`` is re-parented into the plot's
  ``grid_host()`` (it shows the plotted dataset there); showing the Data tab moves it back into
  the data page. A move never re-opens the grid (1.41-2.64 ms, 0 extra opens [UX8]).

``data``, ``plot`` and ``image`` are keyword-only with defaults, so M2's ``CenterStack(welcome,
summary, empty)``, M3's ``CenterStack(..., data=panel)`` and M4's ``plot=`` form keep working:
without a data page ``show_dataset`` shows the summary for ``"data"``; without a plot page
``"plot"`` behaves as ``"data"``; without an image page ``"image"`` behaves as ``"data"``.

**pandas tables** (Milestone 5b, 4.5 #5): :meth:`CenterStack.show_dataset` also takes a table
target (``"<group>\x00table"``, ``core.adapters.table_target``): the data, plot and image pages
see an ordinary path, the Summary tab shows the key's group (``split_target``: a path holding
a NUL is never shown, rule 64), and the Image tab is never used for a table (``"image"`` shows
the data). The summary asks the ``GridPanel`` what its open found
(``ObjectSummaryPage.set_grid_facts``: a table's plan, PyTables and CF coordinate facts) and
builds its cards again when the grid opens the object it shows.

The plot page is typed by the local :class:`PlotPage` Protocol: ``ui/plot/panel.py`` is written
after this module (M4 wave 3a), and naming it here, even under ``TYPE_CHECKING``, would make the
stack depend on a module that does not exist yet [CP5]. The image page is typed by the local
:class:`ImagePage` Protocol for the same reason (``ui/image/panel.py`` is written in the same
wave as this change, M5a rule 62).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

import shiboken6
from PySide6.QtWidgets import QSplitter, QStackedWidget, QVBoxLayout, QWidget

from tinyh5.core.adapters import split_target
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.settings import DatasetTab
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.errors import Context
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.widgets.states import EmptyState

if TYPE_CHECKING:
    from tinyh5.services.grid_types import GridOpened
    from tinyh5.ui.grid.panel import GridPanel

__all__ = [
    "EMPTY_SELECTION_TITLE",
    "CenterPage",
    "CenterStack",
    "ImagePage",
    "PlotPage",
    "empty_selection_state",
]

EMPTY_SELECTION_TITLE: Final = "Select an object in the tree to see its summary"

type CenterPage = Literal["welcome", "summary", "empty", "data", "plot", "image"]

_TABS: Final[frozenset[str]] = frozenset({"data", "plot", "summary", "image"})


class PlotPage(Protocol):
    """What the stack needs of ``PlotPanel`` (M4 contract 4.4.11); the page itself must be a
    ``QWidget``. ``show_dataset`` shows a dataset's plot, ``clear`` saves its view state and
    closes it (scans cancelled), ``current`` is ``(file_id, path)`` of the plotted dataset or
    None, ``grid_host`` is the widget under the plot that holds the data grid with Show Data
    Below Plot, ``set_data_below`` shows or hides that host."""

    def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None: ...

    def clear(self) -> None: ...

    def current(self) -> tuple[int, str] | None: ...

    def grid_host(self) -> QWidget: ...

    def set_data_below(self, on: bool) -> None: ...


class ImagePage(Protocol):
    """What the stack needs of ``ImagePanel`` (M5a contract 4.4.3, 4.5 #2); the page itself must
    be a ``QWidget``. ``show_dataset`` shows a dataset as an image (it inspects, then opens),
    ``clear`` closes it (build and region jobs cancelled, overview dropped, view state kept),
    ``current`` is ``(file_id, path)`` of the image shown or None."""

    def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None: ...

    def clear(self) -> None: ...

    def current(self) -> tuple[int, str] | None: ...


def _same(current: tuple[int, str] | None, key: tuple[int, str]) -> bool:
    """Whether a page's ``current()`` is ``key`` (paths compared normalised)."""
    return current is not None and (current[0], normalize_path(current[1])) == key


def empty_selection_state(icons: IconSet, parent: QWidget | None = None) -> EmptyState:
    """The empty-selection page: files are open but nothing is selected."""
    state = EmptyState("info", EMPTY_SELECTION_TITLE, icons=icons, parent=parent)
    state.setObjectName("emptySelectionPage")
    return state


def _place(widget: QWidget, host: QWidget) -> None:
    """Re-parent ``widget`` into ``host`` (a splitter, or a widget whose layout holds it; a
    host without a layout gets a margin-free vertical one) and keep it shown. The widget keeps
    its state: nothing is re-created or re-opened [UX8]."""
    if widget.parentWidget() is host:
        pass  # already there (a splitter would move it to its end; a layout re-adds it)
    elif isinstance(host, QSplitter):
        host.addWidget(widget)
    else:
        layout = host.layout()
        if layout is None:
            layout = QVBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)
    # A new parent hides the widget, and a layout shows it again only from a queued call: shown
    # now, so the page that is about to appear never has an empty hole for one frame.
    widget.setVisible(True)


def _show_grid(
    data: GridPanel,
    file_id: int,
    path: str,
    pending_bbox: tuple[tuple[int, int], ...] | None,
    pending_column: int | None,
) -> None:
    """``GridPanel.show_dataset`` with the pending target (``pending_column`` passed only when
    there is one, so M3 stand-ins of the panel keep working)."""
    if pending_column is None:
        data.show_dataset(file_id, path, pending_bbox=pending_bbox)
    else:
        data.show_dataset(file_id, path, pending_bbox=pending_bbox, pending_column=pending_column)


def _summary_key(file_id: int, path: str) -> tuple[tuple[int, str], str]:
    """``(key, path)`` the summary shows for ``path``: a table target's group (5b 4.5 #5)."""
    target = split_target(path)
    shown = target[0] if target is not None else path
    return (file_id, normalize_path(shown)), shown


def _grid_facts(data: object) -> Callable[[], GridOpened | None] | None:
    """What the summary asks of the ``GridPanel``: its controller's ``opened_payload`` (None
    once the grid or its controller is gone, or for a stand-in without one)."""
    controller = getattr(data, "controller", None)
    if controller is None or not hasattr(controller, "opened_payload"):
        return None

    def facts() -> GridOpened | None:
        if not shiboken6.isValid(controller):
            return None
        opened: GridOpened | None = controller.opened_payload
        return opened

    return facts


def _close_other(page: PlotPage | ImagePage | None, key: tuple[int, str]) -> None:
    """Close ``page`` when it shows a dataset other than ``key`` (one dataset view at a time);
    a page showing ``key``, or nothing, is left alone."""
    if page is None:
        return
    current = page.current()
    if current is not None and not _same(current, key):
        page.clear()


class CenterStack(QStackedWidget):
    """Welcome | summary | empty selection | data | plot | image (objectName "centerStack")."""

    def __init__(
        self,
        welcome: WelcomePage,
        summary: ObjectSummaryPage,
        empty: EmptyState,
        parent: QWidget | None = None,
        *,
        data: GridPanel | None = None,
        plot: PlotPage | None = None,
        image: ImagePage | None = None,
    ) -> None:
        # checked before any page is adopted: a half-built stack would delete them
        if plot is not None and not isinstance(plot, QWidget):
            raise TypeError(f"the plot page must be a QWidget, not {type(plot).__name__}")
        if image is not None and not isinstance(image, QWidget):
            raise TypeError(f"the image page must be a QWidget, not {type(image).__name__}")
        super().__init__(parent)
        self.setObjectName("centerStack")
        self.setAccessibleName("Center")
        self.welcome = welcome
        self.summary = summary
        self.empty = empty
        #: The ``GridPanel`` (it moves between :attr:`data_page` and the plot's grid host).
        self.data = data
        #: The plot page (``PlotPanel``), or None.
        self.plot: PlotPage | None = plot
        #: The image page (``ImagePanel``), or None.
        self.image: ImagePage | None = image
        #: The data page: a margin-free container holding :attr:`data` (None without a grid).
        self.data_page: QWidget | None = None
        self._plot_widget: QWidget | None = None
        self._image_widget: QWidget | None = None
        self._data_below = False
        for page in (welcome, summary, empty):
            self.addWidget(page)
        if data is not None:
            container = QWidget(self)
            container.setObjectName("centerDataPage")
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            layout.addWidget(data)
            self.data_page = container
            self.addWidget(container)
            facts = _grid_facts(data)
            if facts is not None:  # 5b: the summary's Table card uses the grid's plan
                summary.set_grid_facts(facts)
                opened = getattr(getattr(data, "controller", None), "opened", None)
                if opened is not None:
                    opened.connect(summary.grid_opened)
        if isinstance(plot, QWidget):
            self._plot_widget = plot
            self.addWidget(plot)
        if isinstance(image, QWidget):
            self._image_widget = image
            self.addWidget(image)
        self.setCurrentWidget(welcome)

    # =============================================================================== queries
    def page(self) -> CenterPage:
        """The page shown now."""
        current = self.currentWidget()
        if current is self.summary:
            return "summary"
        if current is self.empty:
            return "empty"
        if self.data_page is not None and current is self.data_page:
            return "data"
        if self._plot_widget is not None and current is self._plot_widget:
            return "plot"
        if self._image_widget is not None and current is self._image_widget:
            return "image"
        return "welcome"

    def data_below(self) -> bool:
        """Show Data Below Plot is on (:meth:`set_data_below`)."""
        return self._data_below

    def grid_below(self) -> bool:
        """The ``GridPanel`` sits in the plot's grid host now (it moved there for the Plot
        tab with data below the plot)."""
        data, page = self.data, self.data_page
        return data is not None and page is not None and data.parentWidget() is not page

    # =============================================================================== pages
    def show_welcome(self) -> None:
        self._close_views()
        self.summary.clear()
        self.setCurrentWidget(self.welcome)

    def show_summary(self, file_id: int, path: str) -> None:
        """Summarise ``path`` of ``file_id`` (the summary bumps its view and inspects)."""
        self._close_views()
        self.summary.show_object(file_id, path)
        self.setCurrentWidget(self.summary)

    def show_dataset(
        self,
        file_id: int,
        path: str,
        tab: DatasetTab,
        *,
        pending_bbox: tuple[tuple[int, int], ...] | None = None,
        pending_column: int | None = None,
    ) -> None:
        """A dataset row on the Data | Plot | Summary | Image tab ``tab`` (M3 4.5.5, M4 4.5.2,
        M5a 4.5 #2).

        * ``"data"``: ``GridPanel.show_dataset`` (with ``pending_bbox``, a followed region
          reference's box or a plotted point's cell, and ``pending_column``, the logical
          column made current there); the grid moves back from under the plot first.
        * ``"plot"``: the grid is closed only when it shows another dataset; with data below
          the plot it moves into the plot's grid host and shows this dataset (pending targets
          applied there). A pending target with the grid neither below the plot nor holding
          this dataset is not used (the window keeps it for the next Data show).
          ``PlotPage.show_dataset`` follows. Without a plot page ``"plot"`` is ``"data"``.
        * ``"summary"``: ``ObjectSummaryPage.show_object``, which inspects when it is first
          shown.
        * ``"image"``: ``ImagePage.show_dataset`` (the panel inspects, then opens). The grid
          stays where it is: closed when it shows another dataset, else kept hidden with this
          dataset, where a pending target is applied (otherwise it is left to the window, as
          for the Plot tab). Without an image page ``"image"`` is ``"data"``.

        Every tab closes the views that hold another dataset (the grid, the plot, the image) and
        clears a summary of another object. Switching the tab of the dataset already shown
        re-shows the page that holds it without a new open, inspect or scan; selecting it again
        (the same tab) opens, plots, inspects or shows the image again, as a new selection
        does. Without a data page the summary is shown for ``"data"``. ``ValueError`` for an
        unknown tab."""
        if tab not in _TABS:
            raise ValueError(f"unknown dataset tab {tab!r}")
        key = (file_id, normalize_path(path))
        summary_key, summary_path = _summary_key(file_id, path)
        if tab == "image" and summary_path != path:
            tab = "data"  # a table target never shows as an image (5b 4.5 #5)
        image, image_widget = self.image, self._image_widget
        if tab == "image":
            if image is not None and image_widget is not None:
                self._show_image(
                    image, image_widget, file_id, path, key, pending_bbox, pending_column
                )
                return
            tab = "data"  # without an image page the Image tab shows the data (4.5 #2)
        plot, widget = self.plot, self._plot_widget
        _close_other(image, key)  # one dataset view at a time: the image of another dataset
        if tab == "plot" and plot is not None and widget is not None:
            self._show_plot(plot, widget, file_id, path, key, pending_bbox, pending_column)
            return
        data, page = self.data, self.data_page
        _close_other(plot, key)  # one dataset view at a time: the plot of another dataset stops
        if tab == "summary" or data is None or page is None:
            if data is not None and not _same(data.current(), key):
                self._close_grid()
            current = self.summary.current()
            if self.currentWidget() is self.summary or not _same(current, summary_key):
                self.summary.show_object(file_id, summary_path)
            self.setCurrentWidget(self.summary)
            return
        if not _same(self.summary.current(), summary_key):
            self.summary.clear()  # releases the replaced object's NodeInfo reservation
        self._grid_home()
        shown = _same(data.current(), key)
        if (
            self.currentWidget() is page
            or not shown
            or pending_bbox is not None
            or pending_column is not None
        ):
            _show_grid(data, file_id, path, pending_bbox, pending_column)
        self.setCurrentWidget(page)

    def show_page_error(self, file_id: int, path: str, error: ErrorInfo) -> None:
        """An ERROR group row: its group card with the page error banner."""
        self._close_views()
        self.summary.show_page_error(file_id, path, error)
        self.setCurrentWidget(self.summary)

    def show_error(
        self, error: ErrorInfo, *, context: Context | None = None, file_id: int | None = None
    ) -> None:
        """An error for the selection (a failed open, a navigation failure) on the summary."""
        self._close_views()
        self.summary.show_error(error, context=context, file_id=file_id)
        self.setCurrentWidget(self.summary)

    def show_empty(self) -> None:
        self._close_views()
        self.summary.clear()
        self.setCurrentWidget(self.empty)

    def set_data_below(self, on: bool) -> None:
        """Show Data Below Plot (View menu, persisted by the window): tells the plot page to
        show or hide its grid host, and while the Plot tab is shown moves the live
        ``GridPanel`` there (showing the plotted dataset) or back into the data page. The grid
        is never re-opened for a move, and it keeps the plotted dataset when it moves back
        (hidden, as behind the Summary tab)."""
        on = bool(on)
        self._data_below = on
        plot = self.plot
        if plot is None:
            return
        plot.set_data_below(on)
        if not on:
            self._grid_home()  # never left in a hidden host, whatever page is shown
            return
        data = self.data
        if data is None or self.currentWidget() is not self._plot_widget:
            return  # the grid moves when the Plot tab is shown next
        _place(data, plot.grid_host())
        current = plot.current()
        if current is not None:
            key = (current[0], normalize_path(current[1]))
            if not _same(data.current(), key):
                data.show_dataset(current[0], current[1])

    # =============================================================================== helpers
    def _show_image(  # noqa: PLR0917  (one call site, all positional)
        self,
        image: ImagePage,
        widget: QWidget,
        file_id: int,
        path: str,
        key: tuple[int, str],
        pending_bbox: tuple[tuple[int, int], ...] | None,
        pending_column: int | None,
    ) -> None:
        """The Image tab: the views of another dataset close (grid, plot, summary), the grid
        holding this dataset stays where it is (hidden, also under the plot) and takes a pending
        target; the image page shows the dataset unless it already does (a tab switch)."""
        if not _same(self.summary.current(), _summary_key(file_id, path)[0]):
            self.summary.clear()  # releases the replaced object's NodeInfo reservation
        _close_other(self.plot, key)
        data = self.data
        if data is not None:
            if not _same(data.current(), key):
                self._close_grid()  # a grid of another dataset (one view at a time)
            elif pending_bbox is not None or pending_column is not None:
                # the grid holds this dataset hidden: the target is applied there now
                _show_grid(data, file_id, path, pending_bbox, pending_column)
        if self.currentWidget() is widget or not _same(image.current(), key):
            image.show_dataset(file_id, path)
        self.setCurrentWidget(widget)

    def _show_plot(  # noqa: PLR0917  (one call site, all positional)
        self,
        plot: PlotPage,
        widget: QWidget,
        file_id: int,
        path: str,
        key: tuple[int, str],
        pending_bbox: tuple[tuple[int, int], ...] | None,
        pending_column: int | None,
    ) -> None:
        if not _same(self.summary.current(), _summary_key(file_id, path)[0]):
            self.summary.clear()
        data = self.data
        pending = pending_bbox is not None or pending_column is not None
        if data is not None:
            shown = _same(data.current(), key)
            if not shown:
                self._close_grid()  # a grid of another dataset (one view at a time)
            if self._data_below:
                _place(data, plot.grid_host())
                if not shown or pending:
                    _show_grid(data, file_id, path, pending_bbox, pending_column)
            else:
                self._grid_home()
                if shown and pending:
                    # the grid holds this dataset hidden: the target is applied there now
                    _show_grid(data, file_id, path, pending_bbox, pending_column)
        if self.currentWidget() is widget or not _same(plot.current(), key):
            plot.show_dataset(file_id, path)
        self.setCurrentWidget(widget)

    def _grid_home(self) -> None:
        """Move the ``GridPanel`` back into the data page when it sits under the plot."""
        data, page = self.data, self.data_page
        if data is None or page is None or not self.grid_below():
            return
        _place(data, page)

    def _close_views(self) -> None:
        """Close the dataset views (another object, the welcome or empty page, an error): the
        grid, the plot and the image, each keeping its view state (Back/Forward, the image's
        session state)."""
        self._close_grid()
        for page in (self.plot, self.image):
            if page is not None and page.current() is not None:
                page.clear()

    def _close_grid(self) -> None:
        """Close the dataset view of the grid (its state is kept for Back/Forward)."""
        data = self.data
        if data is not None and data.current() is not None:
            data.clear()

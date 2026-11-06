"""The center area: welcome page, object summary, empty selection, or a dataset's data grid
(contract 4.8; Milestone 3 contract 4.5.5, 7 #1). UI thread only.

``MainWindow`` shows the welcome page while no file row exists, the summary for the selected
object, and the empty-selection page ("Select an object in the tree to see its summary") when
files are open but nothing is selected. A dataset row shows the Data | Summary tab bar above
the stack (the window's) and :meth:`CenterStack.show_dataset` with the chosen tab: ``"data"``
shows the ``GridPanel`` page (the fourth page, given as ``data``), ``"summary"`` the summary.

* **The Summary tab inspects only when it is shown** [UX2]: ``show_dataset(..., "data")`` does
  not ask the summary to inspect, and switching between the two tabs of one dataset (the summary
  or the grid already shows it, hidden) shows it again without a new inspect or open.
* **One dataset view at a time** (3.9): every page other than the data page for the dataset the
  grid shows closes the grid (``GridPanel.clear()``: its view state is kept for Back/Forward,
  its requests cancelled and its tiles released), so a dataset left for a group, another
  dataset, the welcome page or an error never keeps reading or holding memory while hidden; and
  the summary forgets an object the Data tab replaced, releasing its NodeInfo reservation.

``data`` is keyword-only with a default, so M2's ``CenterStack(welcome, summary, empty)`` keeps
working: without it ``show_dataset`` always shows the summary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from PySide6.QtWidgets import QStackedWidget, QWidget

from tinyh5.core.nodeinfo import normalize_path
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.settings import DatasetTab
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.errors import Context
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.widgets.states import EmptyState

if TYPE_CHECKING:
    from tinyh5.ui.grid.panel import GridPanel

__all__ = ["EMPTY_SELECTION_TITLE", "CenterPage", "CenterStack", "empty_selection_state"]

EMPTY_SELECTION_TITLE: Final = "Select an object in the tree to see its summary"

type CenterPage = Literal["welcome", "summary", "empty", "data"]


def _same(current: tuple[int, str] | None, key: tuple[int, str]) -> bool:
    """Whether a page's ``current()`` is ``key`` (paths compared normalised)."""
    return current is not None and (current[0], normalize_path(current[1])) == key


def empty_selection_state(icons: IconSet, parent: QWidget | None = None) -> EmptyState:
    """The empty-selection page: files are open but nothing is selected."""
    state = EmptyState("info", EMPTY_SELECTION_TITLE, icons=icons, parent=parent)
    state.setObjectName("emptySelectionPage")
    return state


class CenterStack(QStackedWidget):
    """Welcome | summary | empty selection | data grid (objectName "centerStack")."""

    def __init__(
        self,
        welcome: WelcomePage,
        summary: ObjectSummaryPage,
        empty: EmptyState,
        parent: QWidget | None = None,
        *,
        data: GridPanel | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("centerStack")
        self.setAccessibleName("Center")
        self.welcome = welcome
        self.summary = summary
        self.empty = empty
        self.data = data
        for page in (welcome, summary, empty):
            self.addWidget(page)
        if data is not None:
            self.addWidget(data)
        self.setCurrentWidget(welcome)

    def page(self) -> CenterPage:
        """The page shown now."""
        current = self.currentWidget()
        if current is self.summary:
            return "summary"
        if current is self.empty:
            return "empty"
        if self.data is not None and current is self.data:
            return "data"
        return "welcome"

    def show_welcome(self) -> None:
        self._close_grid()
        self.summary.clear()
        self.setCurrentWidget(self.welcome)

    def show_summary(self, file_id: int, path: str) -> None:
        """Summarise ``path`` of ``file_id`` (the summary bumps its view and inspects)."""
        self._close_grid()
        self.summary.show_object(file_id, path)
        self.setCurrentWidget(self.summary)

    def show_dataset(
        self,
        file_id: int,
        path: str,
        tab: DatasetTab,
        *,
        pending_bbox: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        """A dataset row on the Data | Summary tab ``tab`` (M3 4.5.5). ``"data"``:
        ``GridPanel.show_dataset`` (with ``pending_bbox``, a followed region reference's box);
        ``"summary"``: ``ObjectSummaryPage.show_object``, which inspects when it is first shown.
        Switching the tab of the dataset already shown re-shows the page that holds it without
        a new open or inspect; selecting it again (the same tab) opens or inspects again, as a
        new selection does. Without a data page the summary is shown. ``ValueError`` for an
        unknown tab."""
        if tab not in ("data", "summary"):
            raise ValueError(f"unknown dataset tab {tab!r}")
        key = (file_id, normalize_path(path))
        data = self.data
        if tab == "summary" or data is None:
            if data is not None and not _same(data.current(), key):
                self._close_grid()
            if self.currentWidget() is self.summary or not _same(self.summary.current(), key):
                self.summary.show_object(file_id, path)
            self.setCurrentWidget(self.summary)
            return
        if not _same(self.summary.current(), key):
            self.summary.clear()  # releases the replaced object's NodeInfo reservation
        shown = _same(data.current(), key)
        if self.currentWidget() is data or not shown or pending_bbox is not None:
            data.show_dataset(file_id, path, pending_bbox=pending_bbox)
        self.setCurrentWidget(data)

    def show_page_error(self, file_id: int, path: str, error: ErrorInfo) -> None:
        """An ERROR group row: its group card with the page error banner."""
        self._close_grid()
        self.summary.show_page_error(file_id, path, error)
        self.setCurrentWidget(self.summary)

    def show_error(
        self, error: ErrorInfo, *, context: Context | None = None, file_id: int | None = None
    ) -> None:
        """An error for the selection (a failed open, a navigation failure) on the summary."""
        self._close_grid()
        self.summary.show_error(error, context=context, file_id=file_id)
        self.setCurrentWidget(self.summary)

    def show_empty(self) -> None:
        self._close_grid()
        self.summary.clear()
        self.setCurrentWidget(self.empty)

    def _close_grid(self) -> None:
        """Close the dataset view of the data page (its state is kept for Back/Forward)."""
        data = self.data
        if data is not None and data.current() is not None:
            data.clear()

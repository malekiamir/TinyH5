"""The center area: welcome page, object summary or empty selection (contract 4.8).

M2 has no Data/Plot/Image tabs (they arrive in M3-M5); the center is a ``QStackedWidget``
with three real pages. ``MainWindow`` shows the welcome page while no file row exists, the
summary for the selected object, and the empty-selection page ("Select an object in the tree
to see its summary") when files are open but nothing is selected. UI thread only.
"""

from __future__ import annotations

from typing import Final, Literal

from PySide6.QtWidgets import QStackedWidget, QWidget

from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.errors import Context
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.widgets.states import EmptyState

__all__ = ["EMPTY_SELECTION_TITLE", "CenterPage", "CenterStack", "empty_selection_state"]

EMPTY_SELECTION_TITLE: Final = "Select an object in the tree to see its summary"

type CenterPage = Literal["welcome", "summary", "empty"]


def empty_selection_state(icons: IconSet, parent: QWidget | None = None) -> EmptyState:
    """The empty-selection page: files are open but nothing is selected."""
    state = EmptyState("info", EMPTY_SELECTION_TITLE, icons=icons, parent=parent)
    state.setObjectName("emptySelectionPage")
    return state


class CenterStack(QStackedWidget):
    """Welcome | summary | empty selection (objectName "centerStack")."""

    def __init__(
        self,
        welcome: WelcomePage,
        summary: ObjectSummaryPage,
        empty: EmptyState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("centerStack")
        self.setAccessibleName("Center")
        self.welcome = welcome
        self.summary = summary
        self.empty = empty
        for page in (welcome, summary, empty):
            self.addWidget(page)
        self.setCurrentWidget(welcome)

    def page(self) -> CenterPage:
        """The page shown now."""
        current = self.currentWidget()
        if current is self.summary:
            return "summary"
        if current is self.empty:
            return "empty"
        return "welcome"

    def show_welcome(self) -> None:
        self.summary.clear()
        self.setCurrentWidget(self.welcome)

    def show_summary(self, file_id: int, path: str) -> None:
        """Summarise ``path`` of ``file_id`` (the summary bumps its view and inspects)."""
        self.summary.show_object(file_id, path)
        self.setCurrentWidget(self.summary)

    def show_page_error(self, file_id: int, path: str, error: ErrorInfo) -> None:
        """An ERROR group row: its group card with the page error banner."""
        self.summary.show_page_error(file_id, path, error)
        self.setCurrentWidget(self.summary)

    def show_error(
        self, error: ErrorInfo, *, context: Context | None = None, file_id: int | None = None
    ) -> None:
        """An error for the selection (a failed open, a navigation failure) on the summary."""
        self.summary.show_error(error, context=context, file_id=file_id)
        self.setCurrentWidget(self.summary)

    def show_empty(self) -> None:
        self.summary.clear()
        self.setCurrentWidget(self.empty)

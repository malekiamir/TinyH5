"""The center's Data | Plot | Summary tab bar, shown above the center stack for dataset rows
only (M3 contract 4.5.5, 7 #1; M4 contract 4.5.1, 7 #1 [UX1]).

:class:`CenterTabs` holds three tabs, "Data", "Plot" and "Summary", in that order (Plot is the
middle tab, M4 7 #1). ``tabChosen("data" | "plot" | "summary")`` is emitted when the user picks a
tab (a click, or the arrow keys while the bar has focus); :meth:`CenterTabs.set_tab` shows a tab
without emitting it (the window restores the persisted choice, ``center/dataset_tab``, and
follows the View menu's Show Data / Show Plot / Show Summary). The window hides the bar for
every row that is not a dataset. UI thread only.
"""

from __future__ import annotations

from typing import Final

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QTabBar, QWidget

from tinyh5.services.settings import DatasetTab
from tinyh5.ui.errors import guarded

__all__ = ["TAB_TEXTS", "CenterTabs"]

_TABS: Final[tuple[DatasetTab, ...]] = ("data", "plot", "summary")
#: The visible text of each tab, in order.
TAB_TEXTS: Final[dict[DatasetTab, str]] = {"data": "Data", "plot": "Plot", "summary": "Summary"}


class CenterTabs(QTabBar):
    """Data | Plot | Summary (objectName "centerTabs", accessible name "Dataset views"); each
    tab's tooltip reads "Show the dataset's data" / "… plot" / "… summary"."""

    tabChosen = Signal(object)  # noqa: N815  Literal["data", "plot", "summary"]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("centerTabs")
        self.setAccessibleName("Dataset views")
        self.setDocumentMode(True)
        self.setExpanding(False)
        self.setDrawBase(True)
        self.setUsesScrollButtons(False)
        # Tab reaches the bar on every platform (6.2: tree -> center tab bar -> ...); on macOS
        # a tab bar otherwise takes focus only with Full Keyboard Access turned on.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._setting = False
        for tab in _TABS:
            index = self.addTab(TAB_TEXTS[tab])
            self.setTabToolTip(index, f"Show the dataset's {TAB_TEXTS[tab].lower()}")
            self.setTabData(index, tab)
        self.currentChanged.connect(self._on_current_changed)

    def tab(self) -> DatasetTab:
        """The tab shown now."""
        return _TABS[max(0, self.currentIndex())]

    def set_tab(self, tab: DatasetTab) -> None:
        """Show ``tab`` without emitting ``tabChosen``."""
        if tab not in _TABS:
            raise ValueError(f"unknown dataset tab {tab!r}")
        index = _TABS.index(tab)
        if index == self.currentIndex():
            return
        self._setting = True
        try:
            self.setCurrentIndex(index)
        finally:
            self._setting = False

    @guarded
    def _on_current_changed(self, index: int) -> None:
        if self._setting or not 0 <= index < len(_TABS):
            return
        self.tabChosen.emit(_TABS[index])

"""The center's Data | Plot | Summary | Image tab bar, shown above the center stack for dataset
rows only (M3 contract 4.5.5, 7 #1; M4 contract 4.5.1, 7 #1 [UX1]; M5a contract 4.5 #1, 7 #1).

:class:`CenterTabs` holds four tabs, "Data", "Plot", "Summary" and "Image", in that order (Plot is
the middle tab, M4 7 #1; Image is the fourth, M5a 7 #1). The Image tab is **hidden by default**
and shown only while the selected dataset qualifies as an image: the window calls
:meth:`CenterTabs.set_image_available` when the selection's ``NodeInfo`` arrives
(``image_types.image_shape``, M5a 4.5 #6). A conditional tab at the end never moves the other
three.

``tabChosen("data" | "plot" | "summary" | "image")`` is emitted when the user picks a tab (a
click, or the arrow keys while the bar has focus; the arrow keys skip a hidden Image tab);
:meth:`CenterTabs.set_tab` shows a tab without emitting it (the window restores the persisted
choice, ``center/dataset_tab``, and follows the View menu's Show Data / Show Plot / Show Summary /
Show Image). ``set_tab("image")`` while the Image tab is hidden is refused with ``ValueError``
(the window shows Data for a dataset without an Image tab, keeping the setting, 4.5 #6). Hiding
the Image tab while it is shown moves the bar to Data without emitting ``tabChosen``: hiding is
the window's decision, never a user's choice. The window hides the bar for every row that is not
a dataset. UI thread only.

Milestone 5b (4.5 #5): a pandas key's group is shown as a table with the tabs Data, Plot and
Summary: :meth:`CenterTabs.set_tabs_for` ``("table")`` hides the Image tab (moving the bar to
Data when it was shown, without ``tabChosen``) and keeps it hidden whatever
:meth:`set_image_available` is told until ``set_tabs_for("dataset")``.
"""

from __future__ import annotations

from typing import Final, Literal

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QTabBar, QWidget

from tinyh5.services.settings import DatasetTab
from tinyh5.ui.errors import guarded

__all__ = ["IMAGE_TAB_TIP", "TAB_TEXTS", "TAB_TIPS", "CenterTabs", "TabsKind"]

#: What the tab bar is shown for (5b): a dataset, or a pandas table (no Image tab).
type TabsKind = Literal["dataset", "table"]

_TABS: Final[tuple[DatasetTab, ...]] = ("data", "plot", "summary", "image")
#: The visible text of each tab, in order.
TAB_TEXTS: Final[dict[DatasetTab, str]] = {
    "data": "Data",
    "plot": "Plot",
    "summary": "Summary",
    "image": "Image",
}
#: The Image tab's tooltip (M5a 4.5 #1).
IMAGE_TAB_TIP: Final = "Show the dataset as an image"
#: Each tab's tooltip: "Show the dataset's data" / "… plot" / "… summary", and the Image tab's.
TAB_TIPS: Final[dict[DatasetTab, str]] = {
    "data": "Show the dataset's data",
    "plot": "Show the dataset's plot",
    "summary": "Show the dataset's summary",
    "image": IMAGE_TAB_TIP,
}
_IMAGE_INDEX: Final = _TABS.index("image")
_DATA_INDEX: Final = _TABS.index("data")


class CenterTabs(QTabBar):
    """Data | Plot | Summary | Image (objectName "centerTabs", accessible name "Dataset views");
    each tab's tooltip is :data:`TAB_TIPS`; the Image tab starts hidden."""

    tabChosen = Signal(object)  # noqa: N815  Literal["data", "plot", "summary", "image"]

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
        self._kind: TabsKind = "dataset"
        #: what ``set_image_available`` was told last (kept while a table is shown)
        self._image_wanted = False
        for tab in _TABS:
            index = self.addTab(TAB_TEXTS[tab])
            self.setTabToolTip(index, TAB_TIPS[tab])
            self.setTabData(index, tab)
        self.setTabVisible(_IMAGE_INDEX, False)  # shown only for image datasets (7 #1)
        #: The last tab shown that may be shown (a hidden tab made current is put back to it).
        self._shown = max(0, self.currentIndex())
        self.currentChanged.connect(self._on_current_changed)

    def tab(self) -> DatasetTab:
        """The tab shown now."""
        return _TABS[max(0, self.currentIndex())]

    def tabs(self) -> tuple[DatasetTab, ...]:
        """The tabs the bar offers now, in order (the Image tab only while it is available)."""
        return tuple(t for i, t in enumerate(_TABS) if self.isTabVisible(i))

    def image_available(self) -> bool:
        """The Image tab is shown (:meth:`set_image_available`)."""
        return self.isTabVisible(_IMAGE_INDEX)

    def tabs_kind(self) -> TabsKind:
        """What the bar is shown for (:meth:`set_tabs_for`)."""
        return self._kind

    def set_tabs_for(self, kind: TabsKind) -> None:
        """The tabs of a dataset (Data, Plot, Summary and Image when it qualifies) or of a
        pandas table (5b 4.5 #5: Data, Plot, Summary; the Image tab never shows for a table).
        Hiding the Image tab while it is shown moves the bar to Data without ``tabChosen``;
        back to ``"dataset"``, the Image tab shows again if :meth:`set_image_available` last
        said so. ``ValueError`` for another kind."""
        if kind not in ("dataset", "table"):
            raise ValueError(f"unknown tab set {kind!r}")
        if kind == self._kind:
            return
        self._kind = kind
        self._apply_image(self._image_wanted and kind == "dataset")

    def set_image_available(self, on: bool) -> None:
        """Show or hide the fourth tab, Image (M5a 4.5 #1). Hiding it while it is the tab shown
        moves the bar to Data first; neither emits ``tabChosen``. While a table is shown
        (:meth:`set_tabs_for`) the tab stays hidden."""
        self._image_wanted = bool(on)
        self._apply_image(self._image_wanted and self._kind == "dataset")

    def _apply_image(self, on: bool) -> None:
        on = bool(on)
        if on == self.isTabVisible(_IMAGE_INDEX):
            return
        self._setting = True
        try:
            if not on and self.currentIndex() == _IMAGE_INDEX:
                self.setCurrentIndex(_DATA_INDEX)
                self._shown = _DATA_INDEX
            self.setTabVisible(_IMAGE_INDEX, on)
        finally:
            self._setting = False

    def set_tab(self, tab: DatasetTab) -> None:
        """Show ``tab`` without emitting ``tabChosen``. ``ValueError`` for an unknown tab, and
        for ``"image"`` while the Image tab is hidden."""
        if tab not in _TABS:
            raise ValueError(f"unknown dataset tab {tab!r}")
        index = _TABS.index(tab)
        if not self.isTabVisible(index):
            raise ValueError(f"the {TAB_TEXTS[tab]} tab is hidden (dataset tab {tab!r})")
        if index == self.currentIndex():
            return
        self._setting = True
        try:
            self.setCurrentIndex(index)
            self._shown = index
        finally:
            self._setting = False

    @guarded
    def _on_current_changed(self, index: int) -> None:
        if self._setting or not 0 <= index < len(_TABS):
            return
        if not self.isTabVisible(index):
            # Qt lets setCurrentIndex pick a hidden tab: it is not a choice, so the bar goes
            # back to the tab shown before, silently.
            self._setting = True
            try:
                self.setCurrentIndex(self._shown if self.isTabVisible(self._shown) else 0)
            finally:
                self._setting = False
            return
        self._shown = index
        self.tabChosen.emit(_TABS[index])

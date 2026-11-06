"""The main window: layout, wiring, persistence and close handling (contract 4.17). UI thread.

Layout: a toolbar (``mainToolbar``: Open, Back, Forward and the breadcrumb), the central
``mainSplitter`` with the tree panel | the center (file banners above the ``CenterStack``) | the
inspector, and the status bar. The inspector is the splitter's third pane, not a dock; M2 has no
dock widgets, so ``window/state`` holds only the toolbar.

Wiring order matters (Qt calls slots in connection order): ``connect_browse(model, browse)``
runs first, then the inspector and the summary are built (they connect themselves to the
browse service), then the navigation and open controllers, which wait on the model's own
``pageApplied`` / ``fileReady`` / ``fileFailed``. The window then connects what remains: the
tree's current row drives the navigation history, the inspector, the summary, the breadcrumb,
the status bar and the enabled state of every action (:meth:`ActionRegistry.update_state` on
selection, file, task, history, filter and worker changes).

Panes: hiding the tree or the inspector (View > Toggle Sidebar / Toggle Inspector, or dragging
it to zero width) writes ``panels/*`` and keeps its last non-zero width in
``splitter/last_widths``; showing it again restores that width. A pane dragged to zero is hidden
when the drag ends, so a collapsed pane is never reached with Tab.

Per-file banners above the center: changed on disk (Refresh, Close File), deleted or replaced
(Close File, and Reopen once the stat probe finds the path again: at once for a replaced file,
else when one of the file's objects is selected later), not responding (Close File; removed
when the file answers again), and the file's open notice (no locking, SWMR) while one of its
objects is selected. Banners name files by their disambiguated display name with the full path
in the tooltip.

The data grid (Milestone 3 contract 4.7): below the banners, ``centerArea`` holds the Data |
Summary tab bar (``CenterTabs``, shown for dataset rows only) above the ``CenterStack``, whose
fourth page is the ``GridPanel``. A dataset row opens on the tab last chosen for datasets
(``center/dataset_tab``, Data by default); every other row keeps Milestone 2's summary. The
window routes by focus: Copy copies a text selection, else the grid's selection when the grid
has focus, else the row's path; Select All selects a focused text view's text, else the grid's
cells when it has focus. Copy as Code on the Data tab copies the grid selection's snippet, and
the Inspector's code view follows the grid selection while the Data tab shows it. A followed
reference cell navigates to its target and, once that dataset is shown, selects the region's
bounding box there (a pending grid target, dropped by any other selection). The Data menu's
actions act on the shown grid; number formats and the pinned index are written to the
settings and handed to the grid and the menus together.
"""

from __future__ import annotations

import functools
import logging
import ntpath
import os
import posixpath
import sys
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, TypedDict, cast

import shiboken6
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFont,
    QGuiApplication,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPen,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QScrollArea,
    QSlider,
    QSplitter,
    QSplitterHandle,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.util import library_versions
from tinyh5.services.browse import BrowseService
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.cells import NumberFormat
from tinyh5.services.cli import CliArgs
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.grid_service import GridService
from tinyh5.services.io_service import IoService
from tinyh5.services.paths import AppPaths
from tinyh5.services.ports import WorkerPort, WorkerState
from tinyh5.services.recent import RecentEntry, RecentFiles
from tinyh5.services.sample import SampleFile
from tinyh5.services.settings import DEFAULT_LAST_WIDTHS, DatasetTab, Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import (
    FileClosed,
    FileOpened,
    FileStateEvent,
    Inspected,
    Kind,
    RequestFailed,
)
from tinyh5.services.worker_client import WorkerClient
from tinyh5.ui.about import AboutDialog
from tinyh5.ui.actions import (
    DATA_FORMAT_IDS,
    ActionContext,
    ActionRegistry,
    GridArea,
    cycled_number_format,
    number_format_for,
)
from tinyh5.ui.breadcrumb import BreadcrumbBar
from tinyh5.ui.center.stack import CenterStack, empty_selection_state
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.tabs import CenterTabs
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.crash import CrashHandler
from tinyh5.ui.debug_overlay import DebugOverlay
from tinyh5.ui.errors import CLOSE, REFRESH, REOPEN, guarded
from tinyh5.ui.grid.panel import GridPanel
from tinyh5.ui.inspector.overview import TokenLabel, elide_middle
from tinyh5.ui.inspector.panel import InspectorPanel
from tinyh5.ui.navigation import NavigationController
from tinyh5.ui.open_flows import AppEventFilter, OpenController
from tinyh5.ui.statusbar import WORKER_NOTICE, MainStatusBar
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import Preference, ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.tree.model import (
    BADGE_ROLE,
    ERROR_ROLE,
    STATE_ROLE,
    FlatTreeModel,
    RowRef,
    RowState,
    connect_browse,
)
from tinyh5.ui.tree.panel import TreePanel
from tinyh5.ui.tree.view import FlatTreeView
from tinyh5.ui.watchdog import APP_INTERVAL_MS, EventLoopWatchdog
from tinyh5.ui.widgets.banner import Banner

if TYPE_CHECKING:
    from tinyh5.services.gridgeom import GridSelection

__all__ = [
    "DEFAULT_HEIGHT",
    "DEFAULT_INSPECTOR_WIDTH",
    "DEFAULT_TREE_COLUMNS",
    "DEFAULT_TREE_WIDTH",
    "DEFAULT_WIDTH",
    "INSPECTOR_MIN_WIDTH",
    "TREE_MIN_WIDTH",
    "AppServices",
    "MainWindow",
]

log = logging.getLogger(__name__)

APP_TITLE: Final = "TinyH5"
#: Characters of a file's display name the window title shows at most (shortened in the
#: middle): the title is laid out by the window system on every change.
TITLE_NAME_MAX: Final = 200
#: A restored last pane width above this share of the screen's available width falls back to
#: the default (saved on a larger monitor).
LAST_WIDTH_SCREEN_SHARE: Final = 0.6
DEFAULT_WIDTH: Final = 1200
DEFAULT_HEIGHT: Final = 800
DEFAULT_TREE_WIDTH: Final = 280
DEFAULT_INSPECTOR_WIDTH: Final = 320
TREE_MIN_WIDTH: Final = 200
#: Type and Size column widths of a first start (product decision): the view's own defaults
#: (170 + 80 px) leave the Name column about 15 px in the default 280 px pane.
DEFAULT_TREE_COLUMNS: Final = (76, 60)
INSPECTOR_MIN_WIDTH: Final = 260
#: The center never gets narrower than this when a pane is shown again.
_CENTER_MIN_WIDTH: Final = 240

_SIDEBAR: Final = 0
_CENTER: Final = 1
_INSPECTOR: Final = 2
_PANEL_NAMES: Final[dict[int, Literal["sidebar", "inspector"]]] = {
    _SIDEBAR: "sidebar",
    _INSPECTOR: "inspector",
}
_PANEL_ACTIONS: Final = {_SIDEBAR: "view.sidebar", _INSPECTOR: "view.inspector"}

_FILE_ROWS: Final = frozenset({Kind.FILE, Kind.FILE_OPENING, Kind.FILE_ERROR})
_MORE: Final = frozenset({Kind.MORE_BEFORE, Kind.MORE_AFTER})
_LINKS: Final = frozenset({Kind.SOFT, Kind.EXTERNAL, Kind.BROKEN})
_INSPECTOR_VIEW: Final = ("inspector", 0)
#: Status notices of Copy as Code (M2's texts, also for the grid selection's snippet).
_CODE_COPIED: Final = "Copied the h5py code."
_CODE_NOT_READY: Final = "The code appears once the object's details have loaded."

type FileState = Literal["ok", "changed", "gone", "unreachable"]
#: A followed reference cell's target: ``(file_id, path, region bounding box | None)``.
type _GridTarget = tuple[int, str, tuple[tuple[int, int], ...] | None]


class _GridFields(TypedDict, total=False):
    """The Milestone 3 fields of ``ActionContext`` (4.7) the window computes from the grid."""

    dataset_selected: bool
    grid_shown: bool
    grid_focus: bool
    grid_cells: int
    grid_sliders: bool
    grid_playing: bool
    grid_swappable: bool
    grid_columns_visible: int
    grid_columns_hidden: int
    grid_time_column: bool
    grid_value: bool


# ---------------------------------------------------------------------------------------------
# services
# ---------------------------------------------------------------------------------------------
@dataclass
class AppServices:
    """Everything the window uses that outlives a widget (built by ``app.build_services`` or
    by tests). ``shutdown`` stops them in order; UI thread."""

    budget: MemoryBudget
    io: IoService
    worker: WorkerClient | WorkerPort
    browse: BrowseService
    tasks: TaskRegistry
    bridge: BudgetBridge
    recent: RecentFiles
    stat: StatProbe
    sample: SampleFile
    paths: AppPaths
    #: The data grid's service (M3 4.3), stopped before the browse service.
    grid: GridService
    _done: bool = field(default=False, init=False, repr=False)
    _clean: bool = field(default=True, init=False, repr=False)

    def shutdown(self, timeout: float = 1.0) -> bool:
        """Stop the grid service (it cancels its requests and copies and releases what it
        holds, M3 3.9), the browse service (it cancels the worker's requests, then closes the
        I/O service, whose thread closes every handle), the worker process, the stat probe and
        the budget bridge. True when the I/O thread ended within ``timeout``. Idempotent."""
        if self._done:
            return self._clean
        self._done = True
        clean = False
        try:
            self.grid.shutdown()
        except Exception:
            log.exception("stopping the grid service failed")
        try:
            clean = bool(self.browse.shutdown(timeout))
        except Exception:
            log.exception("stopping the browse service failed")
        try:
            if isinstance(self.worker, WorkerClient):
                self.worker.close(timeout)
            else:  # another WorkerPort (tests): its own close, if it has one
                close = getattr(self.worker, "close", None)
                if callable(close):
                    close()
        except Exception:
            log.exception("stopping the background worker failed")
        for name, stop in (("stat probe", self.stat.close), ("budget bridge", self.bridge.close)):
            try:
                stop()
            except Exception:
                log.exception("stopping the %s failed", name)
        if clean:  # the sample may be a temporary copy: only once no thread can still read it
            try:
                self.sample.close()
            except Exception:
                log.exception("releasing the sample file failed")
        self._clean = clean
        return clean


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
class _StatBridge(QObject):
    """Carries stat-probe answers to the UI thread. One per process, never freed: the probe
    thread's callbacks hold only a weak reference to the window and emit here, so no QObject is
    ever released on that thread [C3]."""

    result = Signal(object)  # (weakref to the window, {path: exists})


_STAT_BRIDGES: list[_StatBridge] = []


def _stat_bridge() -> _StatBridge:
    if not _STAT_BRIDGES:
        bridge = _StatBridge()
        bridge.result.connect(_on_stat_result, Qt.ConnectionType.QueuedConnection)
        _STAT_BRIDGES.append(bridge)
    return _STAT_BRIDGES[0]


def _stat_done(window_ref: weakref.ref[MainWindow], results: dict[str, bool | None]) -> None:
    """Stat-probe thread: hand the answer to the UI thread (never touches a widget)."""
    if _STAT_BRIDGES:
        _STAT_BRIDGES[0].result.emit((window_ref, results))


def _on_stat_result(payload: object) -> None:
    try:
        window_ref, results = cast(tuple[weakref.ref[MainWindow], dict[str, bool | None]], payload)
        window = window_ref()
        if window is not None and shiboken6.isValid(window):
            window._on_paths_exist(results)
    except Exception:
        log.exception("applying path existence failed")


class _SplitterHandle(QSplitterHandle):
    """A 1 px line in the ``border`` token (Qt keeps a 5 px grab area for thin handles)."""

    def __init__(self, orientation: Qt.Orientation, parent: QSplitter, theme: ThemeManager):
        super().__init__(orientation, parent)
        self._theme = theme

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            painter = QPainter(self)
            painter.fillRect(self.contentsRect(), QColor(self._theme.tokens.border))
            painter.end()
        except Exception:
            log.exception("painting the splitter handle failed")


class _FocusRing(QWidget):
    """The 2 px ``focus_ring`` drawn over a focused text view or scroll area, which neither
    Fusion nor TinyStyle marks when it has focus (WCAG 2.4.7 [H5]). It lives as a child of
    the widget it marks (so it moves, clips and grabs with it), ignores the mouse and never
    takes focus."""

    def __init__(self, target: QWidget, theme: ThemeManager) -> None:
        super().__init__(target)
        self._theme = theme
        self.setObjectName("focusRing")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setGeometry(target.rect())
        target.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if watched is self.parent() and event.type() == QEvent.Type.Resize:
                parent = self.parentWidget()
                if parent is not None:
                    self.setGeometry(parent.rect())
                    self.raise_()
        except Exception:
            log.exception("following the focused widget's size failed")
        return False

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pen = QPen(QColor(self._theme.tokens.focus_ring), Space.FOCUS_WIDTH)
            painter.setPen(pen)
            half = Space.FOCUS_WIDTH / 2
            painter.drawRoundedRect(
                QRectF(self.rect()).adjusted(half, half, -half, -half), Space.RADIUS, Space.RADIUS
            )
            painter.end()
        except Exception:
            log.exception("painting the focus ring failed")


#: Focusable widgets that show no focus indicator of their own (the slice bar's sliders drew
#: no focused pixel either, M3 W3-A2's accessibility check).
_RINGLESS: Final = (QPlainTextEdit, QTextEdit, QScrollArea, QSlider)


def _needs_ring(widget: QWidget | None) -> bool:
    """Whether the window marks ``widget`` with its focus ring: the ringless kinds above, and
    a plain label selectable by keyboard (the value card's values showed only a 14 px caret).
    A ``TokenLabel`` paints its own ring."""
    if isinstance(widget, _RINGLESS):
        return True
    return (
        isinstance(widget, QLabel)
        and not isinstance(widget, TokenLabel)
        and bool(widget.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByKeyboard)
    )


class _Splitter(QSplitter):
    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        self._theme = theme
        super().__init__(Qt.Orientation.Horizontal, parent)

    def createHandle(self) -> QSplitterHandle:  # noqa: N802
        return _SplitterHandle(self.orientation(), self, self._theme)


def _open_url(url: QUrl) -> bool:
    """Open ``url`` with the desktop (tests replace this function)."""
    return bool(QDesktopServices.openUrl(url))


_LABEL_SELECTABLE: Final = (
    Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
)


def _is_text_widget(widget: QWidget | None) -> bool:
    """``ActionContext.text_focus`` (M3 4.7): a ``QLineEdit``, ``QPlainTextEdit``,
    ``QTextEdit`` or selectable ``QLabel``, whose own Select All the window's Ctrl/Cmd+A does."""
    if isinstance(widget, QLineEdit | QPlainTextEdit | QTextEdit):
        return True
    return isinstance(widget, QLabel) and bool(widget.textInteractionFlags() & _LABEL_SELECTABLE)


def _selected_text(widget: QWidget | None) -> str | None:
    if isinstance(widget, QLineEdit) and widget.hasSelectedText():
        return widget.selectedText()
    if isinstance(widget, QPlainTextEdit | QTextEdit) and widget.textCursor().hasSelection():
        return widget.textCursor().selectedText().replace(" ", "\n")
    if isinstance(widget, QLabel) and widget.hasSelectedText():
        return widget.selectedText()
    return None


def _first_focusable(root: QWidget) -> QWidget | None:
    """The first widget inside ``root`` (or ``root`` itself) that Tab would reach."""
    candidates = [root, *root.findChildren(QWidget)]
    for widget in candidates:
        if (
            widget.isVisible()
            and widget.isEnabled()
            and widget.focusPolicy() & Qt.FocusPolicy.TabFocus
            and widget.width() > 0
        ):
            return widget
    return None


# ---------------------------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """TinyH5's main window (objectName "mainWindow"). UI thread.

    Additive keyword arguments: ``crash`` (the welcome page's last-crash notice and its
    Dismiss), ``event_filter`` (the application's ``AppEventFilter``; the window makes and
    installs one when not given), ``dialog_factory`` (passed to the ``OpenController``) and
    ``platform`` (which shortcut table the actions use, ``sys.platform`` by default)."""

    def __init__(
        self,
        services: AppServices,
        theme: ThemeManager,
        icons: IconSet,
        settings: Settings,
        data_font: QFont,
        *,
        watchdog_enabled: bool = False,
        crash: CrashHandler | None = None,
        event_filter: AppEventFilter | None = None,
        dialog_factory: Callable[[QWidget], QFileDialog] | None = None,
        platform: str = sys.platform,
    ) -> None:
        super().__init__()
        self.setObjectName("mainWindow")
        self.setWindowTitle(APP_TITLE)
        self.setAccessibleName(APP_TITLE)
        self.setDockNestingEnabled(False)
        self._services = services
        self._theme = theme
        self._icons = icons
        self._settings = settings
        self._data_font = data_font
        self._crash = crash
        self._released = False
        browse = services.browse
        budget = services.budget
        self._browse = browse

        # ---- actions (handlers are connected at the end) ----
        self._registry = ActionRegistry(icons, self, platform=platform)

        # ---- the tree: connect_browse FIRST (4.6) ----
        self._model = FlatTreeModel(browse, budget, self)
        connect_browse(self._model, browse)
        # Before the view's own slots (Qt calls slots in connection order): which file held the
        # selection when rows go, before the view moves it (_on_file_closed).
        self._model.rowsAboutToBeRemoved.connect(self._before_rows_removed)
        self._model.modelAboutToBeReset.connect(self._before_rows_removed)
        self._view = FlatTreeView()
        self._tree_panel = TreePanel(
            self._model, self._view, theme, open_action=self._registry.action("file.open")
        )
        self._tree_panel.setMinimumWidth(TREE_MIN_WIDTH)
        self._view.addActions(self._registry.tree_actions())

        # ---- the panels that connect themselves to the service ----
        self._inspector = InspectorPanel(browse, theme, data_font, budget)
        self._inspector.setMinimumWidth(INSPECTOR_MIN_WIDTH)
        self._welcome = WelcomePage(theme, icons)
        self._summary = ObjectSummaryPage(
            browse, self._model, theme, icons, data_font, budget=budget
        )
        #: The Data tab's page: one dataset's values (M3 4.5.4).
        self._grid_panel = GridPanel(services.grid, browse, budget, settings, theme, data_font)
        self._center = CenterStack(
            self._welcome, self._summary, empty_selection_state(icons), data=self._grid_panel
        )
        #: Data | Summary, above the stack for dataset rows only (M3 4.5.5, 7 #1).
        self._center_tabs = CenterTabs()
        self._center_tabs.hide()
        self._center_area = QWidget()
        self._center_area.setObjectName("centerArea")
        area_layout = QVBoxLayout(self._center_area)
        area_layout.setContentsMargins(0, 0, 0, 0)
        area_layout.setSpacing(0)
        area_layout.addWidget(self._center_tabs)
        area_layout.addWidget(self._center, 1)
        self._banner_box = QVBoxLayout()
        self._banner_box.setContentsMargins(0, 0, 0, 0)
        self._banner_box.setSpacing(0)
        self._center_pane = QWidget()
        self._center_pane.setObjectName("centerPane")
        center_layout = QVBoxLayout(self._center_pane)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addLayout(self._banner_box)
        center_layout.addWidget(self._center_area, 1)

        # ---- controllers (they wait on the model's own signals) ----
        # A Qt child of the window: destroyed with it on the UI thread, never by a cyclic GC
        # pass on another thread (rule [C3]; its dwell timer's slot forms a reference cycle).
        self._nav = NavigationController(self._model, self._view, browse, self)
        self._open = OpenController(
            browse,
            services.recent,
            settings,
            services.sample,
            self._nav,
            self,
            dialog_factory=dialog_factory,
        )
        self._own_events = event_filter is None
        if event_filter is None:
            event_filter = AppEventFilter(self)
            event_filter.install()
        self._events = event_filter

        # ---- chrome ----
        self._breadcrumb = BreadcrumbBar(icons, data_font=data_font)
        self._toolbar = QToolBar("Main toolbar", self)
        self._toolbar.setObjectName("mainToolbar")
        self._toolbar.setAccessibleName("Main toolbar")
        self._toolbar.setMovable(False)
        self._toolbar.setFloatable(False)
        self._toolbar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self._toolbar.setFixedHeight(Space.TOOLBAR)
        self._toolbar.setIconSize(QSize(Space.ICON, Space.ICON))
        for action_id in ("file.open", "go.back", "go.forward"):
            action = self._registry.action(action_id)
            self._toolbar.addAction(action)
            button = self._toolbar.widgetForAction(action)
            if isinstance(button, QToolButton):
                button.setFixedSize(Space.TOOLBAR_BUTTON, Space.TOOLBAR_BUTTON)
                button.setAccessibleName(action.text().replace("...", ""))
                button.setObjectName(f"toolbar:{action_id}")
        self._toolbar.addWidget(self._breadcrumb)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self._toolbar)

        self._splitter = _Splitter(theme)
        self._splitter.setObjectName("mainSplitter")
        self._splitter.setHandleWidth(Space.SPLITTER)
        self._splitter.setChildrenCollapsible(True)
        self._splitter.addWidget(self._tree_panel)
        self._splitter.addWidget(self._center_pane)
        self._splitter.addWidget(self._inspector)
        self._splitter.setCollapsible(_SIDEBAR, True)
        self._splitter.setCollapsible(_CENTER, False)
        self._splitter.setCollapsible(_INSPECTOR, True)
        self._splitter.setStretchFactor(_SIDEBAR, 0)
        self._splitter.setStretchFactor(_CENTER, 1)
        self._splitter.setStretchFactor(_INSPECTOR, 0)
        central = QWidget()
        central.setObjectName("centralWidget")
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self._splitter)
        self.setCentralWidget(central)
        self._panes: dict[int, QWidget] = {
            _SIDEBAR: self._tree_panel,
            _CENTER: self._center_pane,
            _INSPECTOR: self._inspector,
        }
        self._last_widths: dict[int, int] = {
            _SIDEBAR: DEFAULT_TREE_WIDTH,
            _INSPECTOR: DEFAULT_INSPECTOR_WIDTH,
        }
        for i in range(1, self._splitter.count()):
            handle = self._splitter.handle(i)
            if handle is not None:
                handle.installEventFilter(self)

        self._status = MainStatusBar(services.bridge, services.tasks, theme, icons)
        self.setStatusBar(self._status)

        self._watchdog = EventLoopWatchdog(APP_INTERVAL_MS, io=services.io, parent=self)
        self._overlay = DebugOverlay(
            central,
            self._watchdog,
            theme=theme,
            data_font=data_font,
            io=services.io,
            worker=services.worker,
            budget=budget,
        )
        #: The grid's paint trace: stalls are attributed to its paints too, and the overlay
        #: shows its paint times (M3 4.7 [TS5]).
        self._paint_entries = self._grid_panel.controller.paint_trace.entries
        self._watchdog.add_ui_trace(self._paint_entries)
        self._overlay.set_paint_trace(self._paint_entries)
        if watchdog_enabled:
            self._watchdog.start()

        self._registry.build_menu_bar(self)
        self.addActions(self._registry.window_actions())

        # ---- state ----
        self._can_back = False
        self._can_forward = False
        self._file_states: dict[int, FileState] = {}
        self._notices: dict[int, FileOpened] = {}
        self._dismissed_notices: set[int] = set()
        self._banners: dict[tuple[int, str], Banner] = {}
        #: Gone files whose path the stat probe found again (their banner offers Reopen), and
        #: gone files with a probe outstanding.
        self._gone_reopen: set[int] = set()
        self._gone_checks: set[int] = set()
        self._worker_notice = False
        self._shown: tuple[object, ...] | None = None
        self._current: RowRef | None = None
        self._pending_target: tuple[int, str] | None = None
        #: The dataset row whose Data | Summary tabs are shown (None for every other row).
        self._dataset: tuple[int, str] | None = None
        #: A followed reference cell's target, applied when that dataset is shown and dropped
        #: on any other selection (M3 4.7).
        self._pending_grid: _GridTarget | None = None
        #: The center shows a navigation failure (navigationFailed) rather than the selection.
        self._nav_error = False
        self._nav_failures = 0
        #: The file of the selected row just before the tree last removed rows (a closed
        #: file's rows: the view then selects another row by itself, recording no history).
        self._selected_file_at_removal: int | None = None
        self._after_close_pending = False
        self._recent_exists: dict[str, bool | None] = {}
        #: The recent list changed while the welcome page was hidden (rebuilt when shown).
        self._welcome_stale = False
        self._about: AboutDialog | None = None
        self._focus_ring: _FocusRing | None = None
        #: The default geometry was applied: the first show fits the frame on the screen again.
        self._fit_on_show = False
        #: Coalesces the action-state updates that closing files causes (three per file: the
        #: window's and the open controller's fileClosed, the tree's rowsRemoved) into one.
        self._actions_timer = QTimer(self)
        self._actions_timer.setSingleShot(True)
        self._actions_timer.setInterval(0)
        self._actions_timer.timeout.connect(self._update_actions)

        self._wire()
        self._events.set_target_window(self)
        self._registry.set_theme_preference(theme.preference())
        # The grid reads the same two settings when it is built: menus and grid start in step.
        self._registry.set_number_format(settings.number_format())
        self._registry.set_index_pinned(settings.pin_index())
        self._registry.action("view.sidebar").setChecked(True)
        self._registry.action("view.inspector").setChecked(True)
        self._welcome.set_shortcut_hint(
            self._registry.action("file.open")
            .shortcut()
            .toString(QKeySequence.SequenceFormat.NativeText)
        )
        if crash is not None:
            last = crash.last_crash_log()
            self._welcome.set_last_crash(str(last) if last is not None else None)
        self._refresh_recent()
        self._center.show_welcome()
        self._breadcrumb.clear()
        self._update_actions()

    # ================================================================== public API
    def restore_layout(self) -> None:
        """Geometry, toolbar state, pane sizes and visibility, tree column widths. Anything
        missing or unreadable falls back to the default layout (1200x800, 280 | stretch |
        320) [S15]."""
        settings = self._settings
        geometry = settings.geometry()
        if geometry is None or not self.restoreGeometry(geometry):
            self._default_geometry()
        state = settings.window_state()
        if state is not None and not self.restoreState(state):
            log.info("the saved toolbar state could not be restored; using the default")
        # Nothing in the window can show a hidden toolbar again (createPopupMenu), and Go to
        # Path edits inside it: a state saved with it hidden (an older build) does not hide it.
        self._toolbar.setVisible(True)
        tree_w, inspector_w = settings.last_widths()
        screen = self.screen()
        if screen is not None:  # saved on a larger monitor: do not crowd this screen
            room = int(screen.availableGeometry().width() * LAST_WIDTH_SCREEN_SHARE)
            if room > 0:
                tree_w = tree_w if tree_w <= room else DEFAULT_LAST_WIDTHS[0]
                inspector_w = inspector_w if inspector_w <= room else DEFAULT_LAST_WIDTHS[1]
        self._last_widths = {_SIDEBAR: tree_w, _INSPECTOR: inspector_w}
        sizes_state = settings.splitter("main")
        if sizes_state is None or not self._splitter.restoreState(sizes_state):
            self._default_sizes()
        for index, name in _PANEL_NAMES.items():
            pane = self._panes[index]
            if not settings.panel_visible(name):
                pane.hide()
            else:
                pane.show()
                if self._splitter.sizes()[index] == 0:
                    self._show_pane_at(index, self._last_widths[index])
        self._sync_pane_actions()
        widths = settings.tree_column_widths()
        header = self._view.horizontalHeader()
        if len(widths) != header.count():
            widths = [0, *DEFAULT_TREE_COLUMNS]
        for column in range(1, header.count()):  # column 0 (Name) stretches
            header.resizeSection(column, widths[column])

    def save_layout(self) -> None:
        """Write geometry, toolbar state, pane sizes and visibility, last pane widths, tree
        column widths, recent files and the theme preference, and sync the INI file."""
        settings = self._settings
        self._remember_widths()
        settings.set_geometry(self.saveGeometry())
        settings.set_window_state(self.saveState())
        settings.set_splitter("main", self._splitter.saveState())
        settings.set_last_widths((self._last_widths[_SIDEBAR], self._last_widths[_INSPECTOR]))
        for index, name in _PANEL_NAMES.items():
            settings.set_panel_visible(name, self._pane_visible(index))
        header = self._view.horizontalHeader()
        settings.set_tree_column_widths([header.sectionSize(i) for i in range(header.count())])
        settings.set_recent(self._services.recent.paths())
        settings.set_theme(self._theme.preference())
        settings.sync()

    def tree_view(self) -> FlatTreeView:
        return self._view

    def inspector(self) -> InspectorPanel:
        return self._inspector

    def center(self) -> CenterStack:
        return self._center

    # additive accessors (app.main, tests)
    @property
    def services(self) -> AppServices:
        return self._services

    @property
    def registry(self) -> ActionRegistry:
        return self._registry

    def model(self) -> FlatTreeModel:
        return self._model

    def tree_panel(self) -> TreePanel:
        return self._tree_panel

    def summary(self) -> ObjectSummaryPage:
        return self._summary

    def grid_panel(self) -> GridPanel:
        """The Data tab's page (the center stack's ``"data"`` page)."""
        return self._grid_panel

    def center_tabs(self) -> CenterTabs:
        """The Data | Summary tab bar (visible for dataset rows only)."""
        return self._center_tabs

    def welcome(self) -> WelcomePage:
        return self._welcome

    def breadcrumb(self) -> BreadcrumbBar:
        return self._breadcrumb

    def status(self) -> MainStatusBar:
        return self._status

    def splitter(self) -> QSplitter:
        return self._splitter

    def toolbar(self) -> QToolBar:
        return self._toolbar

    def navigation(self) -> NavigationController:
        return self._nav

    def opener(self) -> OpenController:
        return self._open

    def watchdog(self) -> EventLoopWatchdog:
        return self._watchdog

    def overlay(self) -> DebugOverlay:
        return self._overlay

    def banners(self) -> list[Banner]:
        """The file banners above the center, top to bottom."""
        out: list[Banner] = []
        for i in range(self._banner_box.count()):
            widget = self._banner_box.itemAt(i).widget()
            if isinstance(widget, Banner):
                out.append(widget)
        return out

    def pane_visible(self, name: Literal["sidebar", "inspector"]) -> bool:
        return self._pane_visible(_SIDEBAR if name == "sidebar" else _INSPECTOR)

    def set_pane_visible(self, name: Literal["sidebar", "inspector"], visible: bool) -> None:
        self._set_pane_visible(_SIDEBAR if name == "sidebar" else _INSPECTOR, visible)

    def pane_widths(self) -> tuple[int, int, int]:
        sizes = self._splitter.sizes()
        return sizes[0], sizes[1], sizes[2]

    def last_widths(self) -> tuple[int, int]:
        self._remember_widths()
        return self._last_widths[_SIDEBAR], self._last_widths[_INSPECTOR]

    def process_cli(self, args: CliArgs) -> None:
        """Open what the command line asked for and show its notices (app.main)."""
        if args.notices:
            self._status.show_notice(" ".join(args.notices))
        for request in args.requests:
            self._open.open_request(request)

    def release(self) -> None:
        """Stop the window's timers and release every budget reservation it holds (before the
        services shut down). Idempotent."""
        if self._released:
            return
        self._released = True
        try:
            self._watchdog.stop()
            self._watchdog.remove_ui_trace(self._paint_entries)
            self._overlay.set_active(False)
            self._overlay.set_paint_trace(None)
            self._open.close()
            self._nav.close()
            if self._own_events:
                self._events.uninstall()
            self._pending_grid = None
            self._inspector.release_memory()
            self._summary.release_memory()
            # The grid's stored tiles, text cache, GridOpened reservation, saved view states
            # and popover value; its requests and a copy in progress are cancelled (3.9).
            self._grid_panel.release()
            self._actions_timer.stop()
            self._model.close()
        except Exception:
            log.exception("releasing the window's memory failed")

    # ================================================================== wiring
    def _wire(self) -> None:
        browse = self._browse
        model = self._model
        view = self._view
        view.currentRefChanged.connect(self._on_current_ref)
        view.activatedRef.connect(self._on_activated)
        view.contextRequested.connect(self._on_context_requested)
        model.fileReady.connect(self._on_tree_changed)
        model.fileFailed.connect(self._on_file_failed)
        model.rowStateChanged.connect(self._on_row_state)
        model.rowsInserted.connect(self._on_tree_changed)
        model.rowsRemoved.connect(self._on_tree_changed)
        model.modelReset.connect(self._on_tree_changed)
        model.dataChanged.connect(self._on_data_changed)
        browse.fileOpened.connect(self._on_file_opened)
        browse.fileOpenFailed.connect(self._on_file_event)
        browse.fileOpening.connect(self._on_file_event)
        browse.fileClosed.connect(self._on_file_closed)
        browse.fileRefreshed.connect(self._on_file_refreshed)
        browse.fileStateChanged.connect(self._on_file_state)
        browse.workerStateChanged.connect(self._on_worker_state)
        browse.displayNameChanged.connect(self._on_display_name)
        browse.inspected.connect(self._on_inspected)
        browse.requestFailed.connect(self._on_request_failed)
        if self._crash is not None:  # internal errors reach the error dialog too (7.5)
            for signal in (browse.requestFailed, browse.pageFailed, browse.fileOpenFailed):
                signal.connect(self._report_internal_error)
        self._services.tasks.changed.connect(self._update_actions)
        self._open.recentChanged.connect(self._on_recent_changed)
        self._center.currentChanged.connect(self._on_center_page)
        self._open.closedChanged.connect(self._update_actions_soon)
        self._open.attach(self._events)
        self._nav.historyChanged.connect(self._on_history)
        self._nav.navigationFailed.connect(self._on_navigation_failed)
        self._breadcrumb.segmentActivated.connect(self._go)
        self._breadcrumb.pathEntered.connect(self._go)
        self._inspector.navigateRequested.connect(self._go)
        self._inspector.retryPageRequested.connect(self._retry_page)
        self._inspector.copyCodeRequested.connect(self._on_code_copied)
        self._summary.navigateRequested.connect(self._go)
        self._summary.retryPageRequested.connect(self._retry_page)
        self._summary.openFileRequested.connect(self._open_target_file)
        self._summary.expandRequested.connect(self._expand_in_tree)
        self._summary.refreshRequested.connect(self._refresh_file)
        self._welcome.openRequested.connect(self._open.open_dialog)
        self._welcome.openSampleRequested.connect(self._open.open_sample)
        self._welcome.openRecentRequested.connect(self._open.open_recent)
        self._welcome.removeRecentRequested.connect(self._open.remove_recent)
        self._welcome.showLogsRequested.connect(self._show_logs)
        self._welcome.crash_banner.actionTriggered.connect(self._on_crash_banner)
        self._registry.recentTriggered.connect(self._open.open_recent)
        self._events.dragActive.connect(self._welcome.set_drag_active)
        self._tree_panel.filter_controller.resultReady.connect(self._update_actions)
        self._splitter.splitterMoved.connect(self._on_splitter_moved)
        self._theme.changed.connect(self._on_theme)
        self._wire_grid()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.focusChanged.connect(self._on_focus_changed)
        grid = self._grid_panel
        handlers: dict[str, Callable[..., None]] = {
            "file.open": self._open.open_dialog,
            "file.open_sample": self._open.open_sample,
            "file.reopen_closed": self._open.reopen_last_closed,
            "file.close": self._close_current_file,
            "file.close_all": self._close_all,
            "file.refresh": self._refresh_current_file,
            "file.open_target": self._open_current_target_file,
            "file.reveal": self._reveal_current_file,
            "file.quit": self._quit,
            "edit.copy": self._copy,
            "data.select_all": self._select_all,
            "edit.copy_name": self._copy_name,
            "edit.copy_path": self._copy_path,
            "edit.copy_code": self._copy_code,
            "edit.filter": self._focus_filter,
            "edit.goto_path": self._goto_path,
            "go.back": lambda: self._navigate(self._nav.back),
            "go.forward": lambda: self._navigate(self._nav.forward),
            "go.up": lambda: self._navigate(self._nav.up),
            "go.target": self._go_target,
            "view.sidebar": self._toggle_sidebar,
            "view.inspector": self._toggle_inspector,
            "view.focus_tree": self._focus_tree,
            "view.focus_center": self._focus_center,
            "view.focus_inspector": self._focus_inspector,
            "view.next_pane": self._next_pane,
            "view.prev_pane": self._prev_pane,
            "view.collapse_all": self._collapse_all,
            "view.theme_cycle": self._cycle_theme,
            "view.theme_system": lambda: self._set_theme("system"),
            "view.theme_light": lambda: self._set_theme("light"),
            "view.theme_dark": lambda: self._set_theme("dark"),
            "view.fullscreen": self._toggle_fullscreen,
            "view.debug_overlay": self._toggle_overlay,
            "view.tasks": self._show_tasks,
            "view.memory": self._show_memory,
            "view.restart_worker": self._restart_worker,
            "tree.toggle": self._view.toggle_current,
            "tree.activate": self._view.activate_current,
            "help.about": self._show_about,
            # Milestone 3 (6.1): the Data menu and the grid's Edit and View entries
            "data.copy_headers": self._copy_with_headers,
            "data.goto_row": self._goto_row,
            "view.center_data": lambda: self._choose_tab("data"),
            "view.center_summary": lambda: self._choose_tab("summary"),
            "data.show_value": self._show_value,
            "data.prev_slice": lambda: self._grid_command(lambda: grid.step_slice(-1)),
            "data.next_slice": lambda: self._grid_command(lambda: grid.step_slice(1)),
            "data.play": self._toggle_play,
            "data.swap_dims": lambda: self._grid_command(grid.swap_dims),
            "data.hide_column": lambda: self._grid_command(grid.grid.hide_current_column),
            "data.show_columns": lambda: self._grid_command(grid.grid.show_all_columns),
            "data.move_column_left": lambda: self._grid_command(
                lambda: grid.grid.move_current_column(-1)
            ),
            "data.move_column_right": lambda: self._grid_command(
                lambda: grid.grid.move_current_column(1)
            ),
            "data.widen_column": lambda: self._grid_command(
                lambda: grid.grid.resize_current_column(1)
            ),
            "data.narrow_column": lambda: self._grid_command(
                lambda: grid.grid.resize_current_column(-1)
            ),
            "data.fit_column": self._fit_column,
            "data.pin_index": self._toggle_pin_index,
            "data.time_as_number": self._toggle_time_as_number,
            "data.cycle_float": lambda: self._cycle_number_format("float"),
            "data.cycle_int": lambda: self._cycle_number_format("int"),
        }
        for action_id in DATA_FORMAT_IDS:
            handlers[action_id] = functools.partial(self._set_number_format_radio, action_id)
        for action_id, handler in handlers.items():
            self._registry.action(action_id).triggered.connect(self._guard(action_id, handler))

    def _wire_grid(self) -> None:
        """The data grid's signals (M3 4.7). The panel connected its own slots first, so the
        window sees each change after the panel applied it."""
        panel = self._grid_panel
        panel.selectionChanged.connect(self._on_grid_selection)
        panel.noticeRequested.connect(self._on_grid_notice)
        panel.showSummaryRequested.connect(self._on_show_sources)
        panel.referenceActivated.connect(self._on_grid_reference)
        panel.grid.contextMenuRequested.connect(self._on_grid_context_menu)
        c = panel.controller
        c.opened.connect(self._on_grid_opened)
        # What the Data menu's enablement reads (ActionContext's grid fields): coalesced into one
        # update per event-loop pass (tiles arrive in bursts, keys repeat).
        for signal in (
            c.phaseChanged,
            c.selectionChanged,
            c.currentChanged,
            c.rectsDirty,
            c.headersDirty,
            c.sliceShown,
            c.raiseChanged,
        ):
            signal.connect(self._update_actions_soon)
        self._center_tabs.tabChosen.connect(self._on_tab_chosen)

    def _guard(self, action_id: str, handler: Callable[..., None]) -> Callable[[bool], None]:
        """A ``triggered`` slot that never lets an exception escape into Qt (3.7)."""

        def run(_checked: bool = False) -> None:
            try:
                handler()
            except Exception:
                log.exception("the action %s failed", action_id)

        return run

    # ================================================================== selection
    @guarded
    def _on_current_ref(self, event: tuple[RowRef | None, str]) -> None:
        ref, reason = event
        self._nav.on_selection(ref, reason)
        self._current = ref
        pending = self._pending_target
        if pending is not None and (ref is None or (ref.file_id, ref.path) != pending):
            self._pending_target = None  # the user moved on: the old link's file stays shut
        self._show_selection(ref, grid_target=self._take_grid_target(ref))
        self._update_actions()

    def _take_grid_target(self, ref: RowRef | None) -> _GridTarget | None:
        """The pending grid target when ``ref`` is its dataset; it is dropped either way (a
        selection of anything else drops it, M3 4.7)."""
        target, self._pending_grid = self._pending_grid, None
        if target is None or ref is None or ref.kind != Kind.DATASET:
            return None
        if (ref.file_id, normalize_path(ref.path)) != (target[0], normalize_path(target[1])):
            return None
        return target

    def _row_of(self, ref: RowRef) -> int | None:
        current = self._view.currentIndex()
        if current.isValid():
            here = self._model.ref_at(current.row())
            if here == ref:
                return current.row()
        return self._model.flat_row_of(ref.file_id, ref.path)

    def _row_state(self, ref: RowRef) -> RowState | None:
        flat = self._row_of(ref)
        if flat is None:
            return None
        value = self._model.index(flat, 0).data(STATE_ROLE)
        return RowState(value) if isinstance(value, int) else None

    def _row_error(self, ref: RowRef) -> ErrorInfo | None:
        flat = self._row_of(ref)
        if flat is None:
            return None
        value = self._model.index(flat, 0).data(ERROR_ROLE)
        return value if isinstance(value, ErrorInfo) else None

    def _show_selection(
        self, ref: RowRef | None, *, force: bool = False, grid_target: _GridTarget | None = None
    ) -> None:
        """Feed the inspector, the center (a dataset's Data | Summary tab, else the summary),
        the breadcrumb and the status bar. ``grid_target``: a followed reference's target, which
        ``ref`` is (its region's bounding box is selected in the grid)."""
        if ref is None:
            self._shown = None
            self._nav_error = False
            self._set_dataset(None)
            self._inspector.clear()
            if self._model.files():
                self._center.show_empty()
            else:
                self._center.show_welcome()
            self._breadcrumb.clear()
            self._breadcrumb.set_edit_file(self._first_open_file())
            self._status.set_selection(None, None)
            self._sync_notice_banner(None)
            self.setWindowTitle(APP_TITLE)
            return
        state = self._row_state(ref)
        error = self._row_error(ref)
        kind = ref.kind
        path = "/" if kind in _FILE_ROWS else ref.path
        page_error = error if state == RowState.ERROR and kind == Kind.GROUP else None
        key = (ref.file_id, path, kind, page_error is not None, kind == Kind.FILE_ERROR)
        changed = force or key != self._shown
        if changed or (grid_target is not None and kind == Kind.DATASET):
            self._shown = key
            self._nav_error = False
            if kind == Kind.FILE_ERROR and error is not None:
                self._set_dataset(None)
                self._inspector.show_file_error(error)
                self._center.show_error(error, context="file", file_id=ref.file_id)
            elif page_error is not None:
                self._set_dataset(None)
                self._inspector.show_page_error(ref.file_id, path, page_error)
                self._center.show_page_error(ref.file_id, path, page_error)
            elif kind == Kind.DATASET:
                if changed:
                    self._inspector.show_object(ref.file_id, path)
                self._show_dataset(ref.file_id, path, grid_target)
            else:
                self._set_dataset(None)
                self._inspector.show_object(ref.file_id, path)
                self._center.show_summary(ref.file_id, path)
        name = self._display_name(ref.file_id)
        self._breadcrumb.set_location(ref.file_id, name, path)
        title = elide_middle(display_text(name), TITLE_NAME_MAX)
        self.setWindowTitle(f"{title} — {APP_TITLE}" if name else APP_TITLE)
        self._update_status_selection(ref)
        self._sync_notice_banner(ref.file_id)
        if self._file_states.get(ref.file_id) == "gone":
            self._check_gone_path(ref.file_id)

    def _update_status_selection(self, ref: RowRef) -> None:
        flat = self._row_of(ref)
        badge = None
        if flat is not None and ref.kind not in _MORE:
            value = self._model.index(flat, 1).data(BADGE_ROLE)
            badge = value if isinstance(value, str) else None
        info = self._browse.file_info(ref.file_id)
        self._status.set_selection(badge, info.size_bytes if info is not None else None)

    # ================================================================== data grid
    def _show_dataset(self, file_id: int, path: str, target: _GridTarget | None) -> None:
        """A dataset row: the Data | Summary tab bar and the chosen tab (``center/dataset_tab``;
        a followed reference shows its target's data with the region selected)."""
        tab = self._settings.dataset_tab()
        bbox = None
        if target is not None:
            bbox = target[2]
            if tab != "data":  # the reference was followed from the data: show its target's
                tab = "data"
                self._settings.set_dataset_tab(tab)
        self._set_dataset((file_id, path))
        self._center_tabs.set_tab(tab)
        self._center.show_dataset(file_id, path, tab, pending_bbox=bbox)
        self._sync_inspector_grid()

    def _set_dataset(self, dataset: tuple[int, str] | None) -> None:
        """The dataset row whose tabs are shown; ``None`` hides the tab bar (any other row)."""
        self._dataset = dataset
        visible = dataset is not None
        if self._center_tabs.isHidden() == visible:
            self._center_tabs.setVisible(visible)

    def _data_shown(self) -> bool:
        """The Data tab shows the selected dataset."""
        dataset = self._dataset
        current = self._grid_panel.current()
        return (
            dataset is not None
            and current is not None
            and self._center.page() == "data"
            and (current[0], normalize_path(current[1])) == (dataset[0], normalize_path(dataset[1]))
        )

    def _grid_focused(self) -> bool:
        """The keyboard focus is on the shown grid (its parts or the value card)."""
        return self._data_shown() and self._grid_panel.has_focus_within()

    def _grid_ready(self) -> bool:
        """The Data tab shows an opened dataset."""
        return self._data_shown() and self._grid_panel.controller.phase == "ready"

    @guarded
    def _on_tab_chosen(self, tab: object) -> None:
        """A tab of the Data | Summary bar was picked (click or arrow keys): show it and
        remember it for the next dataset (``center/dataset_tab``)."""
        if tab in ("data", "summary"):
            self._show_tab(tab)

    def _choose_tab(self, tab: DatasetTab) -> None:
        """View > Show Data / Show Summary (and the VDS banner's Show Sources)."""
        if self._dataset is None:
            return
        self._center_tabs.set_tab(tab)
        self._show_tab(tab)

    def _show_tab(self, tab: DatasetTab) -> None:
        self._settings.set_dataset_tab(tab)
        dataset = self._dataset
        if dataset is not None:
            self._center.show_dataset(dataset[0], dataset[1], tab)
        self._sync_inspector_grid()
        self._update_actions()

    @guarded
    def _on_show_sources(self) -> None:
        self._choose_tab("summary")

    def _sync_inspector_grid(self) -> None:
        """The Inspector's code view reads the grid selection while the Data tab shows the
        dataset, the object's snippet otherwise [UX22]."""
        dataset = self._dataset
        if dataset is None:
            return
        selection: GridSelection | None = None
        if self._data_shown():
            selection = self._grid_panel.controller.grid_selection()
        self._inspector.set_grid_selection(dataset[0], dataset[1], selection)

    @guarded
    def _on_grid_selection(self, selection: object) -> None:
        current = self._grid_panel.current()
        if current is not None and self._data_shown():
            self._inspector.set_grid_selection(
                current[0], current[1], cast("GridSelection | None", selection)
            )
        self._update_actions_soon()

    @guarded
    def _on_grid_opened(self, _opened: object) -> None:
        self._sync_inspector_grid()
        self._update_actions_soon()

    @guarded
    def _on_grid_notice(self, text: str) -> None:
        self._status.show_notice(text)

    @guarded
    def _on_grid_reference(self, target: object) -> None:
        """A reference cell was followed (or the grid's error state asked for the enclosing
        group): go there; once that dataset is shown its region is selected."""
        file_id, path, bbox = cast(_GridTarget, target)
        ref = self._view.current_ref()
        if (
            ref is not None
            and ref.kind == Kind.DATASET
            and ref.file_id == file_id
            and normalize_path(ref.path) == normalize_path(path)
        ):  # the dataset shown (a region of itself): select there, no navigation
            self._pending_grid = None
            self._show_selection(ref, grid_target=(file_id, path, bbox))
            return
        pending: _GridTarget = (int(file_id), path, bbox)
        self._pending_grid = pending
        self._navigate(lambda: self._nav.go(file_id, path))
        if not self._nav.busy and self._pending_grid is pending:
            self._pending_grid = None  # the go ended without selecting it (no such row)

    @guarded
    def _on_grid_context_menu(self, request: object) -> None:
        """The grid made the clicked cell current; its menu acts on it (M3 4.7, 6.3)."""
        pos, _row, _logical, area = cast(tuple[QPoint, object, object, GridArea], request)
        self._update_actions()
        menu: QMenu = self._registry.grid_context_menu(area, self)
        menu.popup(pos)

    def _grid_current(self) -> tuple[int, int] | None:
        """``(row, logical column)`` of the shown grid's current cell, or None."""
        if not self._grid_ready():
            return None
        c = self._grid_panel.controller
        row, visual = c.selection.current
        lay = c.layout
        if not (0 <= row < c.rows.count and 0 <= visual < lay.visual_count):
            return None
        return row, lay.logical(visual)

    def _grid_context(self) -> _GridFields:
        """The ``ActionContext`` grid fields (M3 4.7)."""
        out: _GridFields = {"dataset_selected": self._dataset is not None}
        if not self._grid_ready():
            return out
        panel = self._grid_panel
        c = panel.controller
        geometry = c.geometry
        if geometry is None:
            return out
        out["grid_focus"] = panel.has_focus_within()
        if geometry.kind == "scalar":  # the value card: Copy and Show Full Value
            out["grid_cells"] = 1
            out["grid_value"] = c.scalar_tile() is not None
            return out
        lay = c.layout
        spec = c.spec
        out["grid_shown"] = True
        out["grid_cells"] = c.selection.copy_cells()
        out["grid_sliders"] = panel.slicebar is not None
        out["grid_playing"] = panel.playing
        out["grid_swappable"] = (
            geometry.kind == "matrix" and spec is not None and spec.col_dim is not None
        )
        out["grid_columns_visible"] = lay.visual_count
        out["grid_columns_hidden"] = lay.hidden_count
        current = self._grid_current()
        if current is not None:
            row, logical = current
            out["grid_time_column"] = c.is_time_column(logical)
            out["grid_value"] = c.cell_flags(row, logical) is not None
        return out

    @guarded
    def _before_rows_removed(self, *_args: object) -> None:
        ref = self._view.current_ref()
        self._selected_file_at_removal = ref.file_id if ref is not None else None

    @guarded
    def _on_row_state(self, ref: RowRef) -> None:
        current = self._current
        if current is not None and (current.file_id, current.path) == (ref.file_id, ref.path):
            fresh = self._view.current_ref()
            if fresh is not None:
                self._current = fresh
                self._show_selection(fresh)
        path = "/" if ref.kind in _FILE_ROWS else ref.path
        if self._summary.current() == (ref.file_id, path):  # "Expand in Tree" follows the row
            self._summary.refresh_stats()
        self._update_actions()

    @guarded
    def _on_data_changed(self, top_left, bottom_right, _roles=()) -> None:
        current = self._view.currentIndex()
        ref = self._current
        if ref is None or not current.isValid():
            return
        if top_left.row() <= current.row() <= bottom_right.row():
            self._update_status_selection(ref)

    @guarded
    def _on_tree_changed(self, *_args: object) -> None:
        files = self._model.files()
        if not files:
            if self._center.page() != "welcome":  # back on the welcome page: check again
                self._recent_exists.clear()
                self._refresh_recent()
            self._set_dataset(None)
            self._center.show_welcome()
            self._breadcrumb.clear()
            self._breadcrumb.set_edit_file(None)
        elif self._view.current_ref() is None and self._center.page() == "welcome":
            self._set_dataset(None)
            self._center.show_empty()
        if self._view.current_ref() is None:
            self._breadcrumb.set_edit_file(self._first_open_file())
        self._update_actions_soon()

    @guarded
    def _on_file_failed(self, file_id: int) -> None:
        current = self._view.current_ref()
        if current is not None and current.file_id == file_id:
            self._current = current
            self._show_selection(current, force=True)
        self._update_actions()

    # ================================================================== navigation
    @guarded
    def _go(self, target: tuple[int, str]) -> None:
        file_id, path = target
        self._navigate(lambda: self._nav.go(file_id, path))

    def _navigate(self, run: Callable[[], None]) -> None:
        """Run a navigation request. A request that ends at once on the row that is already
        selected (Go to Enclosing Group from a "Nothing exists" page, a breadcrumb segment, Back
        onto the same row) changes no selection, so the center would keep showing the earlier
        navigation failure: show the selection again."""
        failures = self._nav_failures
        run()
        if self._nav_error and not self._nav.busy and self._nav_failures == failures:
            ref = self._view.current_ref()
            if ref is not None:
                self._show_selection(ref, force=True)

    @guarded
    def _retry_page(self, target: tuple[int, str]) -> None:
        file_id, path = target
        flat = self._model.flat_row_of(file_id, path)
        if flat is not None:
            self._model.retry(flat)

    @guarded
    def _expand_in_tree(self, target: tuple[int, str]) -> None:
        file_id, path = target
        flat = self._model.flat_row_of(file_id, path)
        if flat is None:
            self._nav.go(file_id, path)
            return
        self._model.expand_row(flat)
        self._view.select_flat(flat, center=False)
        self._view.setFocus(Qt.FocusReason.OtherFocusReason)

    @guarded
    def _on_history(self, can_back: bool, can_forward: bool) -> None:
        self._can_back = bool(can_back)
        self._can_forward = bool(can_forward)
        self._update_actions()

    @guarded
    def _on_navigation_failed(self, error: ErrorInfo) -> None:
        self._nav_failures += 1
        self._pending_grid = None
        file_id = self._current.file_id if self._current is not None else None
        self._set_dataset(None)
        self._center.show_error(error, context="object", file_id=file_id)
        self._nav_error = True

    @guarded
    def _on_activated(self, ref: RowRef) -> None:
        """Enter / double click on a leaf or link: links go to their target (a soft link
        selects it, an external link opens its file there, a broken link says why not)."""
        if ref.kind in _LINKS:
            self._nav.go_target(ref.file_id, ref.path)

    def _open_link_file(self, ref: RowRef) -> None:
        """Open the file an external link points to, once the inspector knows the link (the
        selection already asked for it)."""
        self._pending_target = (ref.file_id, ref.path)
        info = self._inspector.info()
        if self._inspector.current() == (ref.file_id, ref.path) and info is not None:
            self._resolve_pending(info)
        elif self._inspector.current() != (ref.file_id, ref.path):
            self._inspector.show_object(ref.file_id, ref.path)

    @guarded
    def _on_inspected(self, ev: Inspected) -> None:
        pending = self._pending_target
        if (
            pending is None
            or ev.view != _INSPECTOR_VIEW
            or (ev.file_id, ev.path) != (pending[0], pending[1])
        ):
            return
        self._resolve_pending(ev.info)

    @guarded
    def _report_internal_error(self, ev: object) -> None:
        """An internal error (a bug) a panel shows is also reported to the crash handler's
        dialog (contract 7.5); file problems are shown only where they happened."""
        error = getattr(ev, "error", None)
        if self._crash is not None and isinstance(error, ErrorInfo) and error.internal:
            self._crash.report_error(error)

    @guarded
    def _on_request_failed(self, ev: RequestFailed) -> None:
        pending = self._pending_target
        if (
            pending is not None
            and ev.view == _INSPECTOR_VIEW
            and ev.op == "inspect"
            and (ev.file_id, ev.path) == pending
        ):
            self._pending_target = None

    def _resolve_pending(self, info: NodeInfo) -> None:
        pending = self._pending_target
        if pending is None:
            return
        self._pending_target = None
        file_id = pending[0]
        link = info.link
        if link is None or link.kind != "external":
            return
        target_file = self._external_file(file_id, link.filename)
        if target_file is None:
            self._status.show_notice("The link does not name a target file.", severity="warning")
            return
        self._open.open_paths([target_file])

    def _external_file(self, file_id: int, filename: str | None) -> str | None:
        if not filename:
            return None
        if os.path.isabs(filename) or ntpath.isabs(filename):
            return os.path.normpath(filename)
        source = self._browse.file_path(file_id)
        if source is None:
            return None
        return os.path.normpath(os.path.join(os.path.dirname(source), filename))

    # ================================================================== files
    @guarded
    def _on_file_opened(self, ev: FileOpened) -> None:
        self._file_states.pop(ev.file_id, None)
        self._forget_gone(ev.file_id)
        self._remove_banner(ev.file_id, "state")
        if ev.notice:
            self._notices[ev.file_id] = ev
            self._status.show_notice(f"{display_text(ev.display_name)}: {ev.notice}")
        else:
            self._notices.pop(ev.file_id, None)
            self._remove_banner(ev.file_id, "notice")
        self._refresh_recent()
        current = self._view.current_ref()
        self._sync_notice_banner(current.file_id if current is not None else None)
        self._update_actions()

    @guarded
    def _on_file_event(self, *_args: object) -> None:
        self._update_actions()

    @guarded
    def _on_file_closed(self, ev: FileClosed) -> None:
        self._file_states.pop(ev.file_id, None)
        self._forget_gone(ev.file_id)
        self._notices.pop(ev.file_id, None)
        self._dismissed_notices.discard(ev.file_id)
        for kind in ("state", "notice"):
            self._remove_banner(ev.file_id, kind)
        if self._pending_target is not None and self._pending_target[0] == ev.file_id:
            self._pending_target = None
        if self._selected_file_at_removal == ev.file_id:  # the closed file held the selection
            self._selected_file_at_removal = None
            if not self._after_close_pending:  # next pass: Close All closes every file first
                self._after_close_pending = True
                QTimer.singleShot(0, self, self._restore_after_close)
        self._update_actions_soon()

    @guarded
    def _restore_after_close(self) -> None:
        """The closed file held the selection: the history dropped the file's entries (its
        current entry is now the nearest one left), while the tree selected a neighbouring row
        without recording it (4.9). Go to the history's current entry, without a new entry, as
        after a refresh, so the place shown is the one Back and Forward start from. Nothing
        happens while a walk runs or a file opens (its open request selects it when ready:
        Reopen closes the file and opens it again)."""
        self._after_close_pending = False
        if self._released:
            return
        entry = self._nav.history.current()
        if entry is None or self._nav.busy or self._browse.file_info(entry.file_id) is None:
            return
        model = self._model
        if any(model.file_kind(fid) == Kind.FILE_OPENING for fid, _name in model.files()):
            return
        ref = self._view.current_ref()
        if ref is not None:
            path = "/" if ref.kind in _FILE_ROWS else ref.path
            if (ref.file_id, path) == (entry.file_id, entry.path):
                return
        self._nav.go(entry.file_id, entry.path, push=False)

    @guarded
    def _on_file_refreshed(self, ev: FileOpened) -> None:
        self._file_states.pop(ev.file_id, None)
        self._forget_gone(ev.file_id)
        self._dismissed_notices.discard(ev.file_id)
        self._remove_banner(ev.file_id, "state")
        self._remove_banner(ev.file_id, "notice")
        if ev.notice:
            self._notices[ev.file_id] = ev
        else:
            self._notices.pop(ev.file_id, None)
            self._remove_banner(ev.file_id, "notice")
        current = self._view.current_ref()
        self._restore_after_refresh(ev.file_id, current)
        self._sync_notice_banner(current.file_id if current is not None else None)
        self._update_actions()

    def _restore_after_refresh(self, file_id: int, current: RowRef | None) -> None:
        """A refresh reloads the file's rows, so the selection fell back to its file row; go
        back to where the user was (the history's current entry), without a new entry."""
        entry = self._nav.history.current()
        if (
            entry is None
            or entry.file_id != file_id
            or entry.path in ("", "/")
            or current is None
            or current.file_id != file_id
            or current.kind != Kind.FILE
        ):
            return
        self._nav.go(file_id, entry.path, push=False)

    @guarded
    def _on_file_state(self, ev: FileStateEvent) -> None:
        state: FileState = ev.state
        self._file_states[ev.file_id] = state
        name = display_text(self._display_name(ev.file_id))
        if state == "ok":
            self._remove_banner(ev.file_id, "state")
        elif state == "changed":
            self._set_banner(
                ev.file_id,
                "state",
                "warning",
                f"'{name}' changed on disk.",
                ((REFRESH, "Refresh File"), (CLOSE, "Close File")),
            )
        elif state == "gone":
            self._set_gone_banner(ev.file_id)
            self._check_gone_path(ev.file_id)
        elif state == "unreachable":
            self._set_banner(
                ev.file_id,
                "state",
                "warning",
                f"'{name}' is not responding (slow or network storage).",
                ((CLOSE, "Close File"),),
            )
        self._update_actions()

    def _set_gone_banner(self, file_id: int) -> None:
        """The error banner of a deleted, moved or replaced file: Close File, and Reopen only
        once its path exists again (7.5)."""
        name = display_text(self._display_name(file_id))
        close = (CLOSE, "Close File")
        actions = ((REOPEN, "Reopen"), close) if file_id in self._gone_reopen else (close,)
        message = f"'{name}' was deleted, moved or replaced."
        self._set_banner(file_id, "state", "error", message, actions)

    def _check_gone_path(self, file_id: int) -> None:
        """Ask the stat probe (off the UI thread) whether a gone file's path exists again;
        the answer arrives in :meth:`_on_paths_exist`."""
        path = self._browse.file_path(file_id)
        if not path or file_id in self._gone_checks or file_id in self._gone_reopen:
            return
        self._gone_checks.add(file_id)
        window_ref = weakref.ref(self)
        _stat_bridge()
        self._services.stat.check([path], lambda results: _stat_done(window_ref, results))

    def _forget_gone(self, file_id: int) -> None:
        self._gone_reopen.discard(file_id)
        self._gone_checks.discard(file_id)

    @guarded
    def _on_display_name(self, ev: tuple[int, str]) -> None:
        file_id, _name = ev
        current = self._view.current_ref()
        if current is not None and current.file_id == file_id:
            path = "/" if current.kind in _FILE_ROWS else current.path
            name = self._display_name(file_id)
            self._breadcrumb.set_location(file_id, name, path)
            self.setWindowTitle(f"{elide_middle(display_text(name), TITLE_NAME_MAX)} — {APP_TITLE}")
        for (fid, _kind), banner in self._banners.items():
            if fid == file_id:
                banner.setToolTip(self._browse.file_path(file_id) or "")
        state = self._file_states.get(file_id)
        if state not in (None, "ok") and state is not None:
            self._on_file_state(FileStateEvent(file_id, state, None))
        if file_id in self._notices:
            self._remove_banner(file_id, "notice")
            self._sync_notice_banner(current.file_id if current is not None else None)

    def _display_name(self, file_id: int) -> str:
        info = self._browse.file_info(file_id)
        if info is not None:
            return info.display_name
        for fid, name in self._model.files():
            if fid == file_id:
                return name
        path = self._browse.file_path(file_id)
        return os.path.basename(path) if path else ""

    def _first_open_file(self) -> int | None:
        for file_id, _name in self._model.files():
            if self._browse.file_info(file_id) is not None:
                return file_id
        return None

    # ---- banners
    def _set_banner(
        self,
        file_id: int,
        kind: str,
        severity: Literal["info", "warning", "error"],
        message: str,
        actions: Sequence[tuple[str, str]],
    ) -> None:
        self._remove_banner(file_id, kind)
        banner = Banner(severity, message, actions, closable=True, icons=self._icons)
        banner.setObjectName(f"fileBanner:{kind}")
        banner.setToolTip(self._browse.file_path(file_id) or "")
        banner.actionTriggered.connect(
            lambda action_id, fid=file_id: self._on_banner_action(fid, action_id)
        )
        if kind == "notice":  # dismissed: not shown again for this file until it reloads
            banner.closed.connect(lambda fid=file_id: self._dismissed_notices.add(fid))
        position = 0 if kind == "state" else self._banner_box.count()
        self._banner_box.insertWidget(position, banner)
        self._banners[(file_id, kind)] = banner

    def _remove_banner(self, file_id: int, kind: str) -> None:
        banner = self._banners.pop((file_id, kind), None)
        if banner is None:
            return
        self._banner_box.removeWidget(banner)
        banner.hide()
        banner.deleteLater()

    def _sync_notice_banner(self, file_id: int | None) -> None:
        """The open notice of the selected object's file is shown; others are removed."""
        for fid, _kind in [k for k in self._banners if k[1] == "notice"]:
            if fid != file_id:
                self._remove_banner(fid, "notice")
        if (
            file_id is None
            or (file_id, "notice") in self._banners
            or file_id in self._dismissed_notices
        ):
            return
        opened = self._notices.get(file_id)
        if opened is None or not opened.notice:
            return
        actions = ((REFRESH, "Refresh File"),) if opened.is_swmr else ()
        self._set_banner(file_id, "notice", "info", opened.notice, actions)

    @guarded
    def _on_banner_action(self, file_id: int, action_id: str) -> None:
        if action_id == REFRESH:
            self._browse.refresh_file(file_id)
        elif action_id == CLOSE:
            self._browse.close_file(file_id)
        elif action_id == REOPEN and self._browse.file_info(file_id) is not None:
            # Closing puts it last in Reopen Closed File, which opens it anew at its object.
            self._browse.close_file(file_id)
            self._open.reopen_last_closed()

    # ================================================================== worker, tasks, theme
    @guarded
    def _on_worker_state(self, state: WorkerState) -> None:
        if state == "unavailable":
            self._status.show_notice(
                WORKER_NOTICE,
                severity="warning",
                action=self._registry.action("view.restart_worker"),
                persistent=True,
            )
            self._worker_notice = True
        elif self._worker_notice and state in ("ready", "starting", "restarting"):
            self._status.clear_notice()
            self._worker_notice = False
        self._update_actions()

    @guarded
    def _on_theme(self, _tokens: object) -> None:
        self._registry.set_theme_preference(self._theme.preference())
        self._splitter.update()
        for i in range(1, self._splitter.count()):
            handle = self._splitter.handle(i)
            if handle is not None:
                handle.update()

    @guarded
    def _on_focus_changed(self, _old: QWidget | None, new: QWidget | None) -> None:
        if self._released:
            return
        self._follow_focus(new)
        self._update_actions_soon()  # grid_focus and text_focus (M3 4.7)

    def _follow_focus(self, widget: QWidget | None) -> None:
        """Mark a focused text view or scroll area of this window with the focus ring."""
        ring = self._focus_ring
        if ring is not None and not shiboken6.isValid(ring):
            ring = self._focus_ring = None  # deleted with the widget it marked
        target = (
            widget
            if _needs_ring(widget) and widget is not None and widget.window() is self
            else None
        )
        if ring is not None and (target is None or ring.parent() is not target):
            ring.hide()
            ring.deleteLater()
            ring = self._focus_ring = None
        if target is not None and ring is None:
            ring = _FocusRing(target, self._theme)
            ring.show()
            ring.raise_()
            self._focus_ring = ring

    def _update_actions_soon(self, *_args: object) -> None:
        """:meth:`_update_actions` on the next event-loop pass, once for any number of calls
        before it (closing many files)."""
        if not self._actions_timer.isActive():
            self._actions_timer.start()

    def _update_actions(self, *_args: object) -> None:
        self._actions_timer.stop()
        try:
            ctx = self._action_context()
            self._registry.update_state(ctx)
            # Show Times as Numbers is checked for the current column when it shows numbers.
            times = self._registry.action("data.time_as_number")
            current = self._grid_current() if ctx.grid_time_column else None
            on = current is not None and current[1] in self._grid_panel.controller.times_as_numbers
            if times.isChecked() != on:
                times.setChecked(on)
        except Exception:
            log.exception("updating the actions failed")

    def _action_context(self) -> ActionContext:
        ref = self._view.current_ref()
        file_open = False
        file_state: FileState | None = None
        row_state: RowState | None = None
        if ref is not None:
            info = self._browse.file_info(ref.file_id)
            file_open = info is not None and ref.kind not in (Kind.FILE_OPENING, Kind.FILE_ERROR)
            file_state = self._file_states.get(ref.file_id, "ok" if file_open else None)
            row_state = self._row_state(ref)
        return ActionContext(
            selected=ref,
            file_open=file_open,
            file_state=file_state,
            files=len(self._model.files()),
            closed_files=self._open.closed_files(),
            tasks=len(self._services.tasks.tasks()),
            can_back=self._can_back,
            can_forward=self._can_forward,
            filtering=self._model.filtering,
            worker_unavailable=not self._browse.worker_available(),
            text_focus=_is_text_widget(QApplication.focusWidget()),
            row_state=row_state,
            expanded=row_state in (RowState.EXPANDED, RowState.LOADING),
            **self._grid_context(),
        )

    # ================================================================== recent files
    def _refresh_recent(self) -> None:
        paths = self._services.recent.paths()
        self._registry.set_recent(paths)
        self._update_welcome_recent()
        unknown = [p for p in paths if os.path.normcase(p) not in self._recent_exists]
        if unknown:
            window_ref = weakref.ref(self)
            _stat_bridge()
            self._services.stat.check(unknown, lambda results: _stat_done(window_ref, results))

    def _on_paths_exist(self, results: dict[str, bool | None]) -> None:
        """Stat-probe answers (UI thread): recent-file existence and gone files' paths."""
        self._on_recent_exists(results)
        found = {os.path.normcase(p) for p, exists in results.items() if exists is True}
        asked = {os.path.normcase(p) for p in results}
        for file_id in list(self._gone_checks):
            path = os.path.normcase(self._browse.file_path(file_id) or "")
            if path not in asked:
                continue
            self._gone_checks.discard(file_id)
            if path in found and self._file_states.get(file_id) == "gone":
                self._gone_reopen.add(file_id)
                self._set_gone_banner(file_id)

    def _on_recent_exists(self, results: dict[str, bool | None]) -> None:
        for path, exists in results.items():
            self._recent_exists[os.path.normcase(path)] = exists
        self._update_welcome_recent()

    def _update_welcome_recent(self) -> None:
        """Rebuild the welcome page's recent rows, but only while that page is shown: every
        open and every stat answer changes the list, and rebuilding the hidden rows for each of
        25 dropped files stalled the event loop for 120-190 ms (scenario R1). A hidden page is
        rebuilt when it is shown again (``_on_center_page``)."""
        if self._center.page() != "welcome":
            self._welcome_stale = True
            return
        self._welcome_stale = False
        paths = self._services.recent.paths()
        self._welcome.set_recent(
            [RecentEntry(p, self._recent_exists.get(os.path.normcase(p))) for p in paths]
        )

    @guarded
    def _on_center_page(self, _index: int) -> None:
        page = self._center.page()
        if page in ("welcome", "empty"):
            self._set_dataset(None)  # no object: no Data | Summary tabs
        if self._welcome_stale and page == "welcome":
            self._update_welcome_recent()

    @guarded
    def _on_recent_changed(self, _paths: object) -> None:
        self._refresh_recent()

    # ================================================================== action handlers
    def _current_ref(self) -> RowRef | None:
        return self._view.current_ref()

    def _close_current_file(self) -> None:
        ref = self._current_ref()
        if ref is None:
            return
        if ref.kind == Kind.FILE_OPENING:
            self._browse.cancel_open(ref.file_id)
        else:
            self._browse.close_file(ref.file_id)

    def _close_all(self) -> None:
        # One batch: the services update the display names once, and the tree removes the
        # rows per run of adjacent file rows when the block ends (not once per file).
        with self._model.removing_files():
            self._browse.close_files([file_id for file_id, _name in self._model.files()])
        self._update_actions()  # once, now (the per-file updates were coalesced)

    def _refresh_current_file(self) -> None:
        ref = self._current_ref()
        if ref is not None:
            self._browse.refresh_file(ref.file_id)

    @guarded
    def _refresh_file(self, file_id: int) -> None:
        self._browse.refresh_file(file_id)

    def _open_current_target_file(self) -> None:
        ref = self._current_ref()
        if ref is not None and ref.kind == Kind.EXTERNAL:
            self._open_link_file(ref)

    @guarded
    def _open_target_file(self, path: str) -> None:
        self._open.open_paths([path])

    def _reveal_current_file(self) -> None:
        ref = self._current_ref()
        if ref is None:
            return
        path = self._browse.file_path(ref.file_id)
        if path:
            _open_url(QUrl.fromLocalFile(os.path.dirname(path)))

    def _quit(self) -> None:
        self.close()

    def _clipboard(self, text: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def _copy(self) -> None:
        """``edit.copy`` routes by focus (M3 4.7, 7 #27): a focused widget's text selection;
        else, with the grid (or a scalar's value card) focused, the grid's selection as TSV
        (built off the UI thread; the value card's text at once); else the row's path."""
        text = _selected_text(QApplication.focusWidget())
        if text is not None:
            self._clipboard(text)
            return
        if self._grid_focused():
            self._grid_panel.copy(headers=False)
            return
        self._copy_path()

    def _copy_with_headers(self) -> None:
        """``data.copy_headers``: the grid's selection with a line of column names and a column
        of row numbers, under Copy's focus rule."""
        if self._grid_focused():
            self._grid_panel.copy(headers=True)

    def _select_all(self) -> None:
        """``data.select_all`` (M3 4.7): the window-wide Ctrl/Cmd+A takes the key from text
        views, so it does their Select All: a focused ``QLineEdit``, ``QPlainTextEdit`` or
        ``QTextEdit`` selects its text, a selectable ``QLabel`` all of its text; with the grid
        focused, every cell of the grid (the selection is ranges: 10^16 cells cost nothing)."""
        focus = QApplication.focusWidget()
        if isinstance(focus, QLineEdit | QPlainTextEdit | QTextEdit):
            focus.selectAll()
        elif isinstance(focus, QLabel) and focus.textInteractionFlags() & _LABEL_SELECTABLE:
            focus.setSelection(0, len(focus.text()))
        elif self._grid_focused():
            self._grid_panel.select_all()
            self._update_actions_soon()

    def _copy_name(self) -> None:
        ref = self._current_ref()
        if ref is None or ref.kind in _MORE:
            return
        if ref.kind in _FILE_ROWS:
            path = self._browse.file_path(ref.file_id) or ""
            self._clipboard(os.path.basename(path))
            return
        name = posixpath.basename(ref.path) or "/"
        self._clipboard(display_text(name))

    def _copy_path(self) -> None:
        ref = self._current_ref()
        if ref is None or ref.kind in _MORE:
            return
        if ref.kind in _FILE_ROWS:
            self._clipboard(self._browse.file_path(ref.file_id) or "")
            return
        self._clipboard(display_text(ref.path))

    def _copy_code(self) -> None:
        """``edit.copy_code``: on the Data tab the snippet that reads the grid's selection in
        grid orientation (M3 4.7); else the Inspector's snippet (M2)."""
        if self._data_shown():
            snippet = self._grid_panel.copy_code()
            if snippet is None:  # the grid has not opened yet
                self._status.show_notice(_CODE_NOT_READY)
                return
            self._clipboard(snippet)
            self._status.show_notice(_CODE_COPIED)
            return
        if self._inspector.snippet() is None:
            self._status.show_notice(_CODE_NOT_READY)
            return
        self._inspector.copy_code()

    @guarded
    def _on_code_copied(self, _payload: object) -> None:
        self._status.show_notice(_CODE_COPIED)

    # ---- the Data menu (M3 6.1): each acts on the shown grid's current cell or column
    def _grid_command(self, command: Callable[[], object]) -> None:
        """Run a grid command when the Data tab shows an opened grid, then refresh the
        actions (column counts, sliders, Play)."""
        if self._grid_ready():
            command()
        self._update_actions()

    def _goto_row(self) -> None:
        """``data.goto_row``: the inline Go to Row bar (it takes the focus)."""
        self._grid_command(self._grid_panel.open_goto)

    def _show_value(self) -> None:
        """``data.show_value``: the popover of the current cell, as Space does (the value card's
        Show Full Value for a scalar)."""
        if not self._grid_ready():
            return
        panel = self._grid_panel
        geometry = panel.controller.geometry
        if geometry is not None and geometry.kind == "scalar":
            panel.card.valueRequested.emit()
            return
        current = self._grid_current()
        if current is not None and panel.controller.cell_flags(*current) is not None:
            panel.grid.valueRequested.emit(current)

    def _fit_column(self) -> None:
        current = self._grid_current()
        if current is not None:
            self._grid_command(lambda: self._grid_panel.grid.fit_column(current[1]))

    def _toggle_play(self) -> None:
        on = self._registry.action("data.play").isChecked()
        self._grid_command(lambda: self._grid_panel.set_playing(on))

    def _toggle_pin_index(self) -> None:
        """``data.pin_index``: the grid, the setting and the menu together."""
        on = self._registry.action("data.pin_index").isChecked()
        self._grid_panel.grid.set_index_pinned(on)
        self._settings.set_pin_index(on)
        self._registry.set_index_pinned(on)
        self._update_actions()

    def _toggle_time_as_number(self) -> None:
        """``data.time_as_number``: the current time column shows its stored numbers (session
        only, per column)."""
        current = self._grid_current()
        if current is not None:
            on = self._registry.action("data.time_as_number").isChecked()
            self._grid_panel.controller.set_times_as_numbers(current[1], on)
        self._update_actions()

    def _apply_number_format(self, fmt: NumberFormat) -> None:
        """A new global number format: persisted, the grid formats again from what it read (no
        I/O), the radios follow."""
        self._settings.set_number_format(fmt)
        self._grid_panel.set_number_format(fmt)
        self._registry.set_number_format(fmt)
        self._update_actions()

    def _cycle_number_format(self, which: Literal["float", "int"]) -> None:
        self._apply_number_format(cycled_number_format(self._settings.number_format(), which))

    def _set_number_format_radio(self, action_id: str) -> None:
        self._apply_number_format(number_format_for(action_id, self._settings.number_format()))

    def _focus_filter(self) -> None:
        self._set_pane_visible(_SIDEBAR, True)
        self._tree_panel.focus_filter()

    def _goto_path(self) -> None:
        if self._view.current_ref() is None:
            self._breadcrumb.set_edit_file(self._first_open_file())
        self._breadcrumb.begin_edit()

    def _go_target(self) -> None:
        ref = self._current_ref()
        if ref is not None and ref.kind in (Kind.SOFT, Kind.EXTERNAL):
            self._nav.go_target(ref.file_id, ref.path)

    def _collapse_all(self) -> None:
        self._model.collapse_all()

    def _cycle_theme(self) -> None:
        pref = self._theme.cycle_preference()
        self._registry.set_theme_preference(pref)

    def _set_theme(self, pref: Preference) -> None:
        self._theme.set_preference(pref)
        self._registry.set_theme_preference(pref)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self._registry.action("view.fullscreen").setChecked(self.isFullScreen())

    def _toggle_overlay(self) -> None:
        shown = self._overlay.toggle()
        self._registry.action("view.debug_overlay").setChecked(shown)

    def _show_tasks(self) -> None:
        self._status.task_indicator().show_popup()

    def _show_memory(self) -> None:
        self._status.gauge().show_details()

    def _restart_worker(self) -> None:
        self._browse.restart_worker()

    def _show_about(self) -> None:
        """Non-modal: ``show()``, never ``exec()`` (``open()`` would make it window-modal)."""
        dialog = self._about
        if dialog is None or not shiboken6.isValid(dialog):
            dialog = AboutDialog(self._services.paths, library_versions(), self, open_url=_open_url)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            self._about = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @guarded
    def _show_logs(self) -> None:
        log_dir = self._services.paths.log_dir
        _open_url(QUrl.fromLocalFile(str(log_dir)))

    @guarded
    def _on_crash_banner(self, action_id: str) -> None:
        if action_id == "dismiss" and self._crash is not None:
            self._crash.dismiss_last_crash()

    # ---- context menu
    @guarded
    def _on_context_requested(self, ref: RowRef, pos: QPoint) -> None:
        self._update_actions()
        menu: QMenu = self._registry.context_menu(ref, self)
        menu.popup(pos)

    # ================================================================== panes
    def _pane_visible(self, index: int) -> bool:
        pane = self._panes[index]
        return not pane.isHidden() and self._splitter.sizes()[index] > 0

    def _remember_widths(self) -> None:
        sizes = self._splitter.sizes()
        for index in _PANEL_NAMES:
            if not self._panes[index].isHidden() and sizes[index] > 0:
                self._last_widths[index] = sizes[index]

    def _set_pane_visible(self, index: int, visible: bool) -> None:
        if visible == self._pane_visible(index):
            self._sync_pane_actions()
            return
        pane = self._panes[index]
        if visible:
            self._show_pane_at(index, self._last_widths[index])
        else:
            self._remember_widths()
            moved_focus = self._holds_focus(pane)
            pane.hide()
            if moved_focus:
                self._focus_pane(_CENTER)
        self._settings.set_panel_visible(_PANEL_NAMES[index], visible)
        self._sync_pane_actions()

    @staticmethod
    def _holds_focus(pane: QWidget) -> bool:
        focus = QApplication.focusWidget()
        return focus is not None and (focus is pane or pane.isAncestorOf(focus))

    def _show_pane_at(self, index: int, width: int) -> None:
        pane = self._panes[index]
        pane.show()
        sizes = self._splitter.sizes()
        total = sum(sizes)
        if total <= 0:
            total = max(self._splitter.width() - 2 * Space.SPLITTER, 0)
        minimum = TREE_MIN_WIDTH if index == _SIDEBAR else INSPECTOR_MIN_WIDTH
        want = max(width, minimum)
        others = sum(s for i, s in enumerate(sizes) if i not in (index, _CENTER))
        center = total - want - others
        if center < _CENTER_MIN_WIDTH:  # make room: shrink the pane, never the center below
            want = max(minimum, total - others - _CENTER_MIN_WIDTH)
            center = max(_CENTER_MIN_WIDTH, total - want - others)
        sizes[index] = want
        sizes[_CENTER] = center
        self._splitter.setSizes(sizes)

    def _default_sizes(self) -> None:
        width = max(self._splitter.width(), DEFAULT_WIDTH)
        center = max(_CENTER_MIN_WIDTH, width - DEFAULT_TREE_WIDTH - DEFAULT_INSPECTOR_WIDTH)
        self._splitter.setSizes([DEFAULT_TREE_WIDTH, center, DEFAULT_INSPECTOR_WIDTH])

    def _default_geometry(self) -> None:
        """First start: 1200x800, or less on a screen whose available area is smaller (1366 x
        768 with a taskbar, 1920 x 1080 at 150 %), centred with the whole frame on the screen.
        The frame's margins are known only once the native window exists, so the first show
        fits the frame again (:meth:`showEvent`)."""
        self.resize(DEFAULT_WIDTH, DEFAULT_HEIGHT)
        self._fit_frame()
        self._fit_on_show = True

    def _fit_frame(self) -> None:
        """Shrink the window until its frame fits the screen's available area, then centre the
        frame there, never above or left of it (the title bar stays reachable)."""
        area: QRect = self.screen().availableGeometry()
        frame = self.frameGeometry()
        margin_w = frame.width() - self.width()
        margin_h = frame.height() - self.height()
        width = max(1, min(self.width(), area.width() - margin_w))
        height = max(1, min(self.height(), area.height() - margin_h))
        if (width, height) != (self.width(), self.height()):
            self.resize(width, height)  # not below the minimum size: then it stays larger
            frame = self.frameGeometry()
        frame.moveCenter(area.center())
        left = max(area.left(), min(frame.left(), area.right() + 1 - frame.width()))
        top = max(area.top(), min(frame.top(), area.bottom() + 1 - frame.height()))
        self.move(left, top)

    def _sync_pane_actions(self) -> None:
        for index, action_id in _PANEL_ACTIONS.items():
            action = self._registry.action(action_id)
            visible = self._pane_visible(index)
            if action.isChecked() != visible:
                action.setChecked(visible)

    def _toggle_sidebar(self) -> None:
        self._set_pane_visible(_SIDEBAR, not self._pane_visible(_SIDEBAR))

    def _toggle_inspector(self) -> None:
        self._set_pane_visible(_INSPECTOR, not self._pane_visible(_INSPECTOR))

    @guarded
    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        self._remember_widths()
        self._sync_pane_actions()

    def _finish_drag(self) -> None:
        """After a handle drag: a pane dragged to zero width is hidden (and remembered)."""
        sizes = self._splitter.sizes()
        for index, name in _PANEL_NAMES.items():
            pane = self._panes[index]
            if not pane.isHidden() and sizes[index] == 0:
                moved_focus = self._holds_focus(pane)
                pane.hide()
                self._settings.set_panel_visible(name, False)
                if moved_focus:
                    self._focus_pane(_CENTER)
        self._remember_widths()
        self._sync_pane_actions()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if (
                isinstance(watched, QSplitterHandle)
                and event.type() == QEvent.Type.MouseButtonRelease
            ):
                QTimer.singleShot(0, self._finish_drag)
        except Exception:
            log.exception("watching the splitter handle failed")
        return False

    # ---- focus
    def _focus_tree(self) -> None:
        self._focus_pane(_SIDEBAR)

    def _focus_center(self) -> None:
        self._focus_pane(_CENTER)

    def _focus_inspector(self) -> None:
        self._focus_pane(_INSPECTOR)

    def _focus_pane(self, index: int) -> None:
        if index in _PANEL_NAMES and not self._pane_visible(index):
            self._set_pane_visible(index, True)
        if index == _SIDEBAR and self._view.isVisible():
            self._view.setFocus(Qt.FocusReason.ShortcutFocusReason)
            if not self._view.currentIndex().isValid() and self._model.rowCount() > 0:
                self._view.select_flat(0, center=False)
            return
        root: QWidget | None = self._panes[index]
        if index == _CENTER:
            grid = self._grid_panel.grid
            if self._grid_ready() and grid.isVisible():  # the Data tab: the grid's cells (4.7)
                grid.focus_cells()
                return
            root = self._center.currentWidget()
        if root is None:
            return
        target = _first_focusable(root)
        if target is not None:
            target.setFocus(Qt.FocusReason.ShortcutFocusReason)
        else:
            root.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _pane_of_focus(self) -> int | None:
        focus = QApplication.focusWidget()
        if focus is None:
            return None
        for index, pane in self._panes.items():
            if pane is focus or pane.isAncestorOf(focus):
                return index
        return None

    def _visible_panes(self) -> list[int]:
        return [i for i in (_SIDEBAR, _CENTER, _INSPECTOR) if i == _CENTER or self._pane_visible(i)]

    def _next_pane(self) -> None:
        self._cycle_pane(+1)

    def _prev_pane(self) -> None:
        self._cycle_pane(-1)

    def _cycle_pane(self, step: int) -> None:
        panes = self._visible_panes()
        here = self._pane_of_focus()
        if here not in panes:
            target = panes[0] if step > 0 else panes[-1]
        else:
            target = panes[(panes.index(here) + step) % len(panes)]
        self._focus_pane(target)

    # ================================================================== chrome
    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        try:
            if self._fit_on_show:  # the first show after the default geometry: margins known
                self._fit_on_show = False
                self._fit_frame()
        except Exception:
            log.exception("fitting the window on the screen failed")

    def createPopupMenu(self) -> QMenu | None:  # type: ignore[override]  # noqa: N802
        """No context menu for the menu bar and the toolbar area (Qt accepts a null menu; the
        stub does not say so). QMainWindow's offers a "Main toolbar" toggle (Windows/Linux,
        right-click on the menu bar) that hides Back, Forward and the breadcrumb, is saved with
        the window state, and has no menu item to undo it."""
        return None

    # ================================================================== close
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        try:
            self.save_layout()
        except Exception:
            log.exception("saving the window layout failed")
        super().closeEvent(event)
        if event.isAccepted():
            bar = self._registry.menu_bar()
            if bar is not None and bar.parent() is None and shiboken6.isValid(bar):
                bar.deleteLater()  # the parentless macOS menu bar goes with the window

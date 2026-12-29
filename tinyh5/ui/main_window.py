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

The plot (Milestone 4 contract 4.5.5): the tab bar reads Data | Plot | Summary and the stack's
fifth page is the ``PlotPanel``. pyqtgraph is imported by the window's ``PlotRuntime`` on its
helper thread, started from a 0 ms timer after the first show. Plot, Plot Selected and Plot
Row build a ``PlotSpec`` from the grid (its current column when it has focus, else the
dataset's plot or defaults; the selected plottable columns; the current row of a matrix),
against the column chosen with Use Column as X Axis, else the row dimension's scale. Show Data
Below Plot moves the live grid under the plot, where it counts as shown: Copy, Go to Row, the
column commands and Plot Selected act on it. The linked cursor: a picked point's row becomes
the grid's current cell at once when the grid holds the plotted dataset, else it waits for the
next Data show (Show Row in Data); the grid's current row is the plot's row marker. Copy with
the plot focused copies the selected point's stored values; Focus Center on the Plot tab
focuses the plot. Clear Plot Cache… asks first (a message box shown with ``open()``). The Plot
tab's Tab order is tree → tab bar → plot → series panel → banners → the grid below →
Inspector.

Milestone 5a (contract 4.5 #6, 5.3, 6.3):

* **Image.** The stack's sixth page is the ``ImagePanel``; the tab bar's fourth tab, Image, is
  shown only while the selected dataset qualifies (``image_types.image_shape`` of its
  ``NodeInfo``: the Inspector's, cached or when its ``inspected`` arrives). A remembered Image
  tab (``center/dataset_tab``) shows Data for any other dataset, keeping the setting, and comes
  back with the next image: a dataset whose ``NodeInfo`` is not known yet opens on Data and
  moves to Image when it arrives, unless another tab was chosen meanwhile. Zoom In / Zoom Out /
  Reset Zoom and Previous / Next Slice / Play Slices act on the shown tab (the image, its stack;
  else the plot and the grid); the Image menu's actions act on the shown image and their checks
  follow it. Show Pixel in Data shows the Data tab at the pixel (its row and column current,
  the sliders at its plane). The image's paint trace joins the watchdog and the overlay. The
  Image tab's Tab order is tree → tab bar → canvas → controls → banners → Inspector.
* **Column statistics.** The ``StatsPane`` sits below the grid in ``GridPanel.stats_host()``
  (also when the grid is below the plot); View > Show Column Statistics shows it (persisted).
  Its controller is active only while the pane is shown with the selected dataset's grid; its
  target is the grid's ``stats_selection()`` (current column, or the selected columns).
* **Export.** Data > Export Data… (also the grid menus and the copy banner's Export
  Selection…) opens a non-modal ``ExportDialog`` on an ``ExportContext`` built from the grid in
  O(runs + leaves); the export runs in ``ExportService``. Done: "Exported {rows:,} rows to
  '{file}' ({size})." with Show in Finder / Explorer / File Manager (plus the missing-sources
  sentence); a cancel: "Export of '{file}' cancelled." (a ``DataExportDone`` that wins the race
  is the done notice); a failure: a warning box shown with ``open()`` ("Could not export
  '{file}'", the presented message, hint and details, [Copy] [Close], and [Export with a
  temporary {size} raise] when the presenter offers one, which starts the same export again
  with that allowance).
* **Copy** routes by focus: a text selection, the grid, the plot, the image's selected pixel
  (``row\\tcolumn\\tvalue``), the statistics pane (TSV), else the row's path.

Milestone 5b (contract 4.5 #6, 3.3-3.6, 6):

* **Whole-file search.** The sidebar is a vertical splitter (``sidebarSplitter``): the tree
  panel above the ``SearchPane`` (hidden until first used; View > Show Search Results toggles
  it, ``sidebar/search_shown``; its heights are ``sidebar/search_sizes``). The tree filter's
  "Search whole file for “q”" (``TreePanel.searchRequested``) and Edit > Search Whole File…
  (⇧⌘F; the filter's text, else the pane's field takes the focus) start a search of the file of
  the selection (the first open file when nothing is selected) through
  ``AppServices.search``; a result's activation navigates the tree (lazily, paging) while the
  focus stays in the list. Copy with the results list focused copies the selected paths.
* **Command palette.** ⌘K / Ctrl+K (``view.command_palette``) or the toolbar's last button
  toggles the in-window overlay; its object picks navigate and focus the tree. A
  ``PaletteShortcutFilter`` on the application lets ⌘K / Ctrl+K reach the window from text
  fields (removed by ``release()``).
* **Settings.** Edit > Settings… (⌘, ; in the TinyH5 menu on macOS) shows one non-modal
  ``SettingsDialog``; its ``SettingsApplier`` applies values live through the window, which
  implements ``SettingsTargets`` with the services it owns (``MemoryBudget.set_total``, the
  plot cache's cap, folder and clear, the theme, number formats, the grid's prefetch). A stored
  cache folder is used only once the I/O thread's check (``create_parents=False``) accepts it;
  until then no cache folder is open, and one that fails (or does not answer within
  :data:`CACHE_CHECK_TIMEOUT_MS`) gives the default folder for the session with 5.3's notice.
* **pandas tables.** A group row whose inspected ``NodeInfo`` has a ``table_kind`` shows its
  table: the Data | Plot | Summary tabs (never Image; a remembered Image tab reads as Data) on
  the table target ``"<group>\\x00table"``, while the tree, the breadcrumb and the history keep
  the group's path. Every ``ColumnRef`` the window builds from the grid goes through
  ``GridController.column_ref`` and ``services.tables.scale_ref`` (rule 65); Plot Row is
  refused on a table (its grid is no matrix).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import logging
import ntpath
import os
import posixpath
import sys
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypedDict, cast, runtime_checkable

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
    QAction,
    QCloseEvent,
    QColor,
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
    QMessageBox,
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

from tinyh5.core.adapters import split_target, table_target
from tinyh5.core.budget import BudgetSnapshot, MemoryBudget, default_total
from tinyh5.core.decimate import Selector
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.util import fmt_bytes, library_versions
from tinyh5.services import runtime
from tinyh5.services.browse import BrowseService
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.cells import NumberFormat
from tinyh5.services.cli import CliArgs
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.export_types import (
    DataExportDone,
    DataExportFailed,
    ExportScope,
    ExportSpec,
    part_path,
)
from tinyh5.services.grid_service import GridService
from tinyh5.services.grid_types import GridOpened, RowLabels
from tinyh5.services.image_types import image_shape
from tinyh5.services.io_service import IoService
from tinyh5.services.paths import AppPaths
from tinyh5.services.plot_axes import plottable, x_capable
from tinyh5.services.plot_cache import CACHE_SUBDIR, CacheDirCheck
from tinyh5.services.plot_types import MAX_SERIES, CacheInfo, ColumnRef, PlotFailed, PlotUpdate
from tinyh5.services.ports import WorkerPort, WorkerState
from tinyh5.services.preferences import CACHE_FALLBACK_TEXT
from tinyh5.services.recent import RecentEntry, RecentFiles
from tinyh5.services.sample import SampleFile
from tinyh5.services.settings import DEFAULT_LAST_WIDTHS, DatasetTab, Settings
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tables import scale_ref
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
from tinyh5.ui import errors, external
from tinyh5.ui.about import AboutDialog
from tinyh5.ui.actions import (
    DATA_FORMAT_IDS,
    IMAGE_COLORMAP_IDS,
    IMAGE_CONTRAST_IDS,
    PLOT_COMPLEX_IDS,
    PLOT_TYPE_IDS,
    ActionContext,
    ActionRegistry,
    GridArea,
    chart_for_radio,
    colormap_for_radio,
    contrast_for_radio,
    cycled_chart,
    cycled_number_format,
    cycled_part,
    number_format_for,
    part_for_radio,
    stepped_bins,
)
from tinyh5.ui.breadcrumb import BreadcrumbBar
from tinyh5.ui.center.stack import CenterStack, empty_selection_state
from tinyh5.ui.center.summary import ObjectSummaryPage
from tinyh5.ui.center.tabs import CenterTabs
from tinyh5.ui.center.welcome import WelcomePage
from tinyh5.ui.crash import CrashHandler
from tinyh5.ui.debug_overlay import DebugOverlay
from tinyh5.ui.errors import (
    CLOSE,
    RAISE_BUDGET,
    REFRESH,
    REOPEN,
    ErrorPresenter,
    budget_raise,
    guarded,
)
from tinyh5.ui.export.dialog import ContextKind, ExportContext, ExportDialog, ExportRequest
from tinyh5.ui.grid.panel import GridPanel
from tinyh5.ui.image.panel import ImagePanel
from tinyh5.ui.inspector.overview import TokenLabel, elide_middle
from tinyh5.ui.inspector.panel import InspectorPanel
from tinyh5.ui.navigation import NavigationController
from tinyh5.ui.open_flows import AppEventFilter, OpenController
from tinyh5.ui.palette.button import PaletteButton
from tinyh5.ui.palette.popup import CommandPalette, PaletteShortcutFilter
from tinyh5.ui.palette.sources import CommandSource, ObjectSource
from tinyh5.ui.plot.controller import PlotController, PlotSpec
from tinyh5.ui.plot.model import PlotBin, PlotPoint
from tinyh5.ui.plot.panel import PlotPanel
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.search.controller import SearchController
from tinyh5.ui.search.model import SearchResultsModel
from tinyh5.ui.search.pane import SearchPane
from tinyh5.ui.settings.apply import (
    KEY_EXPORT_DIR,
    KEY_EXPORT_FORMAT,
    KEY_EXPORT_HEADER,
    KEY_EXPORT_ROW_NUMBERS,
    KEY_HIST_BINS,
    KEY_IMAGE_COLORBAR,
    KEY_IMAGE_COLORMAP,
    KEY_IMAGE_CONTRAST,
    KEY_SEARCH_ATTR_NAMES,
    KEY_SEARCH_ATTR_VALUES,
    KEY_THEME,
    NUMBER_FORMAT_KEYS,
    SettingsApplier,
)
from tinyh5.ui.settings.dialog import SettingsDialog
from tinyh5.ui.stats.controller import StatsController
from tinyh5.ui.stats.pane import StatsPane
from tinyh5.ui.statusbar import WORKER_NOTICE, MainStatusBar
from tinyh5.ui.theme.fonts import warm_fallback_fonts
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
    from tinyh5.services.export_service import ExportService
    from tinyh5.services.gridgeom import GridSelection
    from tinyh5.services.image_service import ImageService
    from tinyh5.services.plot_service import PlotService
    from tinyh5.services.search_service import SearchService
    from tinyh5.services.stats_service import StatsService

__all__ = [
    "CACHE_CHECK_TIMEOUT_MS",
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

#: Plot > Zoom In / Zoom Out: 1.25× about the centre, as the plot's + and - keys (6.1, 6.2).
_PLOT_ZOOM_STEP: Final = 1.25
#: Exact texts of M4 4.5.5 and 4.6.
_TOO_MANY_SERIES: Final = "Plot at most {limit} series at once ({n:,} columns are selected)."
_SKIPPED_COLUMNS: Final = (
    "{k:,} selected columns hold text or other values that cannot be plotted; they were left out."
)
_X_ELSEWHERE: Final = "'{x}' is the X axis of this dataset's plots."
_CLEAR_CACHE_TITLE: Final = "Clear the plot cache?"
_CLEAR_CACHE_TEXT: Final = (
    "The cache holds {size} of plot overviews. Plots of large datasets are built again when shown."
)
_CLEAR_CACHE_BUTTON: Final = "Clear Cache"
_CACHE_CLEARED: Final = "Plot cache cleared ({size} freed)."
#: The status notice's button after an export (4.6), per platform.
_SHOW_EXPORT: Final = {"darwin": "Show in Finder", "win32": "Show in Explorer"}
_SHOW_EXPORT_OTHER: Final = "Show in File Manager"
#: Plot phases with something drawn (``PlotController.phase``; ``ActionContext.plot_ready``).
_PLOT_ACTIVE: Final = frozenset({"coarse", "scanning", "ready"})
#: The Plot page's minimum size: no larger than the grid's (128 x 187 px), so the default layout
#: (280 | stretch | 320) of M2 keeps its side panes on an 800 px screen and the window still
#: fits 760 x 560 [S15].
_PLOT_PAGE_MIN_SIZE: Final = (120, 180)
#: A bound on the window's focus chain walked when the Plot tab's Tab order is set (a ring).
_FOCUS_CHAIN_MAX: Final = 100_000
#: Image phases with a canvas drawing something (``ActionContext.image_ready``, M5a 6.3).
_IMAGE_ACTIVE: Final = frozenset({"building", "ready", "stopped"})
#: Grid phases an export can start from (``ActionContext.export_ready``): an open dataset, also
#: a null or zero-size one (it exports a header line or an empty array, M5a W1-B B-10).
_EXPORT_PHASES: Final = frozenset({"ready", "empty"})
#: Exact texts of M5a 5.3.
_EXPORTED: Final = "Exported {rows:,} rows to '{file}' ({size})."
_EXPORTED_MISSING: Final = (
    " Some source files were missing; their values were exported as fill values."
)
_EXPORT_CANCELLED: Final = "Export of '{file}' cancelled."
_EXPORT_FAILED_TITLE: Final = "Could not export '{file}'"
_EXPORT_COPY: Final = "Copy"
#: The export context's kind of each grid kind (a plain 1-D grid is a "vector", M5a 4.4.4).
_CONTEXT_KINDS: Final[dict[str, ContextKind]] = {
    "scalar": "scalar",
    "plain": "vector",
    "matrix": "matrix",
    "record": "record",
}
#: Milestone 5b (3.5.3): the start-time check of a stored cache folder is given up after this
#: long (a hung volume holds the single I/O thread): the session then uses the default folder.
CACHE_CHECK_TIMEOUT_MS: Final = 10_000
#: The results pane's least height in the sidebar splitter (its field row and a few rows).
_SEARCH_MIN_HEIGHT: Final = 120


# Milestone 5b (rule 76): W3-B's additions to the grid panel and the tab bar, named by local
# Protocols (checked at run time) so this module imports nothing a same-wave agent adds.
@runtime_checkable
class _PrefetchGrid(Protocol):
    """``GridPanel.set_prefetch_screens`` (4.5 #3)."""

    def set_prefetch_screens(self, n: int) -> None: ...


@runtime_checkable
class _RowLabelGrid(Protocol):
    """``GridPanel.apply_row_labels`` (4.5 #3)."""

    def apply_row_labels(self, labels: RowLabels) -> None: ...


@runtime_checkable
class _TableTabs(Protocol):
    """``CenterTabs.set_tabs_for`` (4.5 #5)."""

    def set_tabs_for(self, kind: Literal["dataset", "table"]) -> None: ...


type FileState = Literal["ok", "changed", "gone", "unreachable"]
#: A followed reference cell's target: ``(file_id, path, region bounding box | None)``.
type _GridTarget = tuple[int, str, tuple[tuple[int, int], ...] | None]
#: A plotted point's grid target (``PlotPanel.pointPicked``): ``(file_id, path, index, logical
#: column | None)`` of the plotted dataset (M4 4.5.5).
type _PointTarget = tuple[int, str, tuple[int, ...], int | None]


class _GridFields(TypedDict, total=False):
    """The Milestone 3 and 4 fields of ``ActionContext`` (M3 4.7, M4 4.5.4) the window computes
    from the grid."""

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
    grid_column_plottable: bool
    grid_column_x: bool
    grid_plot_columns: int
    grid_matrix: bool


class _PlotFields(TypedDict, total=False):
    """The Milestone 4 plot fields of ``ActionContext`` (4.5.4) the window computes."""

    plot_shown: bool
    plot_focus: bool
    plot_ready: bool
    plot_kind: str
    plot_series: int
    plot_complex: bool
    plot_point: bool
    plot_bin: bool
    plot_line_ok: bool
    plot_scatter_ok: bool
    plot_exportable: bool
    plot_cache_known: bool


class _ImageFields(TypedDict, total=False):
    """The Milestone 5a fields of ``ActionContext`` (6.3) the window computes from the image
    panel, the statistics pane and the grid."""

    image_available: bool
    image_shown: bool
    image_ready: bool
    image_focus: bool
    image_rgb: bool
    image_complex: bool
    image_stack: bool
    image_pixel: bool
    stats_focus: bool
    export_ready: bool


@dataclass(frozen=True, slots=True)
class _Export:
    """An export the window started (M5a 5.3): what its failure box's raise starts again."""

    file_id: int
    spec: ExportSpec
    label: str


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
    #: The plot service (M4 4.3), stopped after the Milestone 5a services.
    plot: PlotService
    #: The image service (M5a 4.3), stopped first.
    image: ImageService
    #: The column statistics service (M5a 4.3), stopped second.
    stats: StatsService
    #: The data export service (M5a 4.3), stopped third: running exports are cancelled
    #: without asking (the worker deletes their part files, 3.9).
    export: ExportService
    #: The whole-file search service (Milestone 5b 4.3.1), stopped first of all (3.9).
    search: SearchService
    #: A stored cache folder (``cache/dir``) the window checks on the I/O thread before it is
    #: used (Milestone 5b 3.5.3): the I/O context then starts without a cache folder. ``None``:
    #: the context starts with the default folder, or has none (a custom context factory).
    cache_check: str | None = None
    _done: bool = field(default=False, init=False, repr=False)
    _clean: bool = field(default=True, init=False, repr=False)

    def shutdown(self, timeout: float = 1.0) -> bool:
        """Stop the search service (its walk cancelled, its task finished, nothing emitted
        after, Milestone 5b 3.9), the image, statistics and export services (each cancels its
        requests, jobs and tasks and releases its leases, M5a 3.9; running exports are
        cancelled without asking), the plot service (it cancels its requests, scans and
        exports, finishes its tasks and releases what it holds, M4 3.11), the grid service (it
        cancels its requests and copies and releases what it holds, M3 3.9), the browse service
        (it cancels the worker's requests, then closes the I/O service, whose thread closes
        every handle), the worker process, the stat probe and the budget bridge. A service that
        fails to stop is logged and the others still stop. True when the I/O thread ended
        within ``timeout``. Idempotent."""
        if self._done:
            return self._clean
        self._done = True
        clean = False
        try:
            self.search.shutdown()
        except Exception:
            log.exception("stopping the search service failed")
        for name, service in (
            ("image", self.image),
            ("statistics", self.stats),
            ("export", self.export),
            ("plot", self.plot),
        ):
            try:
                service.shutdown()
            except Exception:
                log.exception("stopping the %s service failed", name)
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
    def __init__(
        self,
        theme: ThemeManager,
        parent: QWidget | None = None,
        *,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
    ) -> None:
        self._theme = theme
        super().__init__(orientation, parent)

    def createHandle(self) -> QSplitterHandle:  # noqa: N802
        return _SplitterHandle(self.orientation(), self, self._theme)


def _open_url(url: QUrl) -> bool:
    """Open ``url`` with the desktop (tests replace this function): ``external.open_url``, which
    gives a frozen app's opener a clean environment (Milestone 6 4.5.6, rule 93)."""
    return external.open_url(url)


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


def _file_name(path: str) -> str:
    """The file name of an export target, as 5.3's notices name it."""
    return os.path.basename(path.rstrip("/\\")) or path


def _same_dataset(a: tuple[int, str] | None, b: tuple[int, str] | None) -> bool:
    """Whether two ``(file_id, path)`` name one dataset (paths compared normalised)."""
    if a is None or b is None:
        return False
    return a[0] == b[0] and normalize_path(a[1]) == normalize_path(b[1])


def _shows(ref: RowRef | None, file_id: int, path: str) -> bool:
    """Whether selecting ``ref`` shows the dataset ``path`` of ``file_id``: its dataset row,
    or for a table target (Milestone 5b) its pandas key's group row."""
    if ref is None or ref.file_id != file_id:
        return False
    target = split_target(path)
    if target is not None:
        return ref.kind == Kind.GROUP and normalize_path(ref.path) == target[0]
    return ref.kind == Kind.DATASET and normalize_path(ref.path) == normalize_path(path)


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
        # The fallback fonts for CJK, Hangul and emoji now, not in the first paint showing them.
        log.debug("fallback fonts found in %.1f ms", warm_fallback_fonts(data_font, self.font()))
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
        # ---- Milestone 5b: the Search Results pane under the tree (4.5 #6, 7 #4) ----
        #: The search pane's results (``decoded_strings`` lease) and state; the pane is hidden
        #: until first used (``sidebar/search_shown``).
        self._search_model = SearchResultsModel(budget, icons, self)
        self._search = SearchController(
            services.search, self._search_model, self._search_file, settings, self
        )
        self._search_pane = SearchPane(self._search, theme, icons, ErrorPresenter())
        self._search_pane.setMinimumHeight(_SEARCH_MIN_HEIGHT)
        self._search_pane.hide()
        self._sidebar = _Splitter(theme, orientation=Qt.Orientation.Vertical)
        self._sidebar.setObjectName("sidebarSplitter")
        self._sidebar.setHandleWidth(Space.SPLITTER)
        self._sidebar.setChildrenCollapsible(False)
        self._sidebar.addWidget(self._tree_panel)
        self._sidebar.addWidget(self._search_pane)
        self._sidebar.setStretchFactor(0, 1)
        self._sidebar.setStretchFactor(1, 0)
        self._sidebar.setMinimumWidth(TREE_MIN_WIDTH)

        # ---- the panels that connect themselves to the service ----
        self._inspector = InspectorPanel(browse, theme, data_font, budget)
        self._inspector.setMinimumWidth(INSPECTOR_MIN_WIDTH)
        self._welcome = WelcomePage(theme, icons)
        self._summary = ObjectSummaryPage(
            browse, self._model, theme, icons, data_font, budget=budget
        )
        #: The Data tab's page: one dataset's values (M3 4.5.4).
        self._grid_panel = GridPanel(services.grid, browse, budget, settings, theme, data_font)
        #: pyqtgraph for this window, imported on ``tinyh5-pgimport`` after the first show
        #: (M4 4.4.1; a Qt child of the window, rule 25).
        self._plot_runtime = PlotRuntime(self)
        #: The Plot tab's page: one dataset's plot (M4 4.4.11).
        self._plot_panel = PlotPanel(
            services.plot, browse, budget, settings, theme, icons, self._plot_runtime
        )
        # The stack is as large as its largest page's minimum: the plot and its series panel
        # (264 x 533 px) would take room from the tree and the Inspector at their default
        # widths on small screens and keep the window from 760 x 560 (M2 [S15]); below this
        # the page clips, as the grid's cells do.
        self._plot_panel.setMinimumSize(_PLOT_PAGE_MIN_SIZE[0], _PLOT_PAGE_MIN_SIZE[1])
        #: The Image tab's page: one dataset's image (M5a 4.4.3); its canvas is built after
        #: ``PlotRuntime.ready``.
        self._image_panel = ImagePanel(
            services.image, browse, budget, settings, self._plot_runtime, icons, theme=theme
        )
        self._image_panel.setMinimumSize(_PLOT_PAGE_MIN_SIZE[0], _PLOT_PAGE_MIN_SIZE[1])
        #: Column Statistics (M5a 4.4.4): below the grid, in its statistics host, so it travels
        #: with the grid under the plot (7 #17); a Qt child of the window.
        self._stats = StatsController(services.stats, settings, self, budget=budget)
        self._stats_pane = StatsPane(self._stats)
        self._grid_panel.stats_host().addWidget(self._stats_pane)
        self._grid_panel.set_stats_visible(settings.stats_pane())
        self._center = CenterStack(
            self._welcome,
            self._summary,
            empty_selection_state(icons),
            data=self._grid_panel,
            plot=self._plot_panel,
            image=self._image_panel,
        )
        # 5b (5.4): the Inspector's Table and Coordinates rows come from the grid's open of the
        # shown object (a pandas key's plan, PyTables and CF facts), as the summary's Table card
        grid_controller = self._grid_panel.controller

        def grid_facts() -> GridOpened | None:
            return grid_controller.opened_payload if shiboken6.isValid(grid_controller) else None

        self._inspector.set_grid_facts(grid_facts)
        grid_controller.opened.connect(self._inspector.grid_opened)
        #: Data | Plot | Summary, above the stack for dataset rows only (M3 4.5.5, M4 4.5.1).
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
        # Milestone 5b (5.2): "Search commands and objects" at the toolbar's end
        palette_action = self._registry.action("view.command_palette")
        self._palette_button = PaletteButton(palette_action, platform, self._toolbar)
        self._toolbar.addWidget(self._palette_button)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self._toolbar)

        self._splitter = _Splitter(theme)
        self._splitter.setObjectName("mainSplitter")
        self._splitter.setHandleWidth(Space.SPLITTER)
        self._splitter.setChildrenCollapsible(True)
        self._splitter.addWidget(self._sidebar)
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
            _SIDEBAR: self._sidebar,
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
        #: The plot's paint trace (the panel's, which exists before its view): stalls read
        #: "UI plot … ms", and the overlay shows the plot's paint times (M4 4.5.6).
        self._plot_entries = self._plot_panel.paint_trace.entries
        self._watchdog.add_ui_trace(self._plot_entries)
        self._overlay.set_plot_trace(self._plot_entries)
        #: The image's paint trace (the panel's, which exists before its canvas): stalls read
        #: "UI image … ms", and the overlay shows "Image paint …" (M5a 4.5 #6-#7).
        self._image_entries = self._image_panel.paint_trace.entries
        self._watchdog.add_ui_trace(self._image_entries)
        self._overlay.set_image_trace(self._image_entries)
        if watchdog_enabled:
            self._watchdog.start()

        self._registry.build_menu_bar(self)
        self.addActions(self._registry.window_actions())

        # ---- Milestone 5b: the command palette, its key filter, Settings (4.5 #6) ----
        #: The palette's sources: enabled commands and Open Recent; the tree's loaded names
        #: in one mask arena (``decoded_strings``, given back by ``release()``).
        self._palette_commands = CommandSource(self._registry, services.recent.paths)
        self._palette_objects = ObjectSource(self._model, budget)
        #: The in-window overlay (a child of the window, not a popup window, 3.4 #1).
        self._palette = CommandPalette(
            self._palette_commands,
            self._palette_objects,
            icons,
            self,
            sequence=palette_action.shortcut(),
        )
        #: ⌘K / Ctrl+K from text fields (Linux binds Ctrl+K to DeleteEndOfLine), installed on
        #: the application while the window lives.
        self._palette_filter = PaletteShortcutFilter(palette_action.shortcut(), self)
        self._palette_filter_on = False
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.installEventFilter(self._palette_filter)
            self._palette_filter_on = True
        #: Settings: every value through the applier, applied live by this window (it is the
        #: ``SettingsTargets``); one non-modal dialog, made when first shown.
        self._applier = SettingsApplier(settings, self, self)
        self._settings_dialog: SettingsDialog | None = None
        #: The stored cache folder checked at start (3.5.3) while its answer is awaited.
        self._start_cache: str | None = None
        self._start_cache_timer = QTimer(self)
        self._start_cache_timer.setSingleShot(True)
        self._start_cache_timer.setInterval(CACHE_CHECK_TIMEOUT_MS)
        self._start_cache_timer.timeout.connect(self._on_start_cache_timeout)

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
        # ---- the plot (M4 4.5.5) ----
        #: A plotted point's grid target kept for the next Data show of its dataset (the grid
        #: held another dataset or none when the point was picked); dropped by any other
        #: selection.
        self._pending_point: _PointTarget | None = None
        #: Use Column as X Axis: the X of each dataset's plots (session only, dropped with its
        #: file), for the specs the window builds from the grid (Plot, Plot Selected).
        self._x_choice: dict[tuple[int, str], ColumnRef] = {}
        #: The plot runtime's start is scheduled (once, after the first show).
        self._runtime_scheduled = False
        #: Clear Plot Cache…: the cache request in flight ("size" before the question, "clear"
        #: after it) and the question box.
        self._cache_step: Literal["size", "clear"] | None = None
        self._cache_box: QMessageBox | None = None
        #: The cache may hold files (``ActionContext.plot_cache_known``): False after a clear
        #: until a scan commits a file.
        self._cache_known = True
        #: The file of the export that just finished: the next plot notice offers to show it.
        self._exported: str | None = None
        self._last_export: str | None = None
        self._show_export = QAction(_SHOW_EXPORT.get(platform, _SHOW_EXPORT_OTHER), self)
        self._show_export.setObjectName("plot.show_export")
        self._show_export.triggered.connect(self._reveal_export)
        #: A context menu of the plot (or of the grid) is open: Copy and Plot act on what it
        #: was opened on even when the focus is elsewhere (cleared one pass after it hides).
        self._plot_menu_open = False
        self._grid_menu_open = False
        #: Puts the Plot tab's Tab order right one pass after its widgets change (6.2).
        self._tab_order_timer = QTimer(self)
        self._tab_order_timer.setSingleShot(True)
        self._tab_order_timer.setInterval(0)
        self._tab_order_timer.timeout.connect(self._sync_tab_order)
        # ---- Milestone 5a (4.5 #6) ----
        #: Whether the selected dataset has an Image tab: ``(file_id, normalised path,
        #: available)`` from its ``NodeInfo`` (None: not known yet).
        self._image_avail: tuple[int, str, bool] | None = None
        #: A dataset shown on Data in place of the remembered Image tab while its ``NodeInfo``
        #: was not known: it moves to Image when the info says it is an image.
        self._image_wait: tuple[int, str] | None = None
        #: The image's context menu is open: Copy and the image actions act on the image.
        self._image_menu_open = False
        #: Coalesces the statistics pane's target and activity (grid moves come in bursts).
        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(0)
        self._stats_timer.timeout.connect(self._sync_stats)
        #: Export ids (one sequence for the dialogs and the failure boxes' raises).
        self._export_ids = itertools.count(1)
        #: The open Export Data dialog (it deletes itself when it closes).
        self._export_dialog: ExportDialog | None = None
        #: Exports started by this window, by export id, until their final signal.
        self._exports: dict[int, _Export] = {}
        #: Export failure boxes shown (``open()``), closed by ``release()``.
        self._export_boxes: list[QMessageBox] = []

        self._wire()
        self._events.set_target_window(self)
        self._registry.set_theme_preference(theme.preference())
        # The grid reads the same two settings when it is built: menus and grid start in step.
        self._registry.set_number_format(settings.number_format())
        self._registry.set_index_pinned(settings.pin_index())
        self._registry.action("view.sidebar").setChecked(True)
        self._registry.action("view.inspector").setChecked(True)
        data_below = settings.data_below()
        self._registry.action("view.data_below").setChecked(data_below)
        self._center.set_data_below(data_below)
        self._registry.action("view.column_stats").setChecked(settings.stats_pane())
        # Milestone 5b: the grid's prefetch margin (4.6), the results pane's toggle (shown by
        # restore_layout) and the worker's state for the tree's search button
        self._set_grid_prefetch(settings.prefetch_screens())
        self._registry.action("view.search_results").setChecked(settings.search_shown())
        self._tree_panel.set_search_available(browse.worker_available())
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
        # Milestone 5b (3.5.3): a stored cache folder is checked before any file is opened
        # (process_cli follows); until its answer no cache folder is open.
        stored = services.cache_check
        if stored:
            self._start_cache = stored
            self._start_cache_timer.start()
            services.plot.check_cache_dir(stored, create_parents=False)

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
        # Milestone 5b: the Search Results pane under the tree (sidebar/search_shown, _sizes);
        # a sidebar restored hidden stays hidden
        self._set_search_shown(settings.search_shown(), persist=False, reveal=False)

    def save_layout(self) -> None:
        """Write geometry, toolbar state, pane sizes and visibility, last pane widths, tree
        column widths, the Search Results pane's visibility and heights, recent files and the
        theme preference, and sync the INI file."""
        settings = self._settings
        self._remember_widths()
        self._remember_search_sizes()
        settings.set_search_shown(not self._search_pane.isHidden())
        settings.set_geometry(self.saveGeometry())
        settings.set_window_state(self.saveState())
        settings.set_splitter("main", self._splitter.saveState())
        settings.set_last_widths((self._last_widths[_SIDEBAR], self._last_widths[_INSPECTOR]))
        for index, name in _PANEL_NAMES.items():
            settings.set_panel_visible(name, self._pane_visible(index))
        header = self._view.horizontalHeader()
        settings.set_tree_column_widths([header.sectionSize(i) for i in range(header.count())])
        self._save_plot_layout()
        self._save_image_and_stats_layout()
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

    def plot_panel(self) -> PlotPanel:
        """The Plot tab's page (the center stack's ``"plot"`` page)."""
        return self._plot_panel

    def plot_runtime(self) -> PlotRuntime:
        """The window's pyqtgraph runtime (tests make it ready with ``ensure_ready()``)."""
        return self._plot_runtime

    def image_panel(self) -> ImagePanel:
        """The Image tab's page (the center stack's ``"image"`` page, M5a 4.4.3)."""
        return self._image_panel

    def stats_pane(self) -> StatsPane:
        """The Column Statistics pane below the grid (M5a 4.4.4)."""
        return self._stats_pane

    def stats_controller(self) -> StatsController:
        """The statistics pane's controller."""
        return self._stats

    def export_dialog(self) -> ExportDialog | None:
        """The Export Data dialog while it is open."""
        dialog = self._export_dialog
        if dialog is None or not shiboken6.isValid(dialog):
            return None
        return dialog

    def export_boxes(self) -> list[QMessageBox]:
        """The export failure boxes shown now (oldest first)."""
        return [box for box in self._export_boxes if shiboken6.isValid(box)]

    def center_tabs(self) -> CenterTabs:
        """The Data | Plot | Summary tab bar (visible for dataset rows only)."""
        return self._center_tabs

    # Milestone 5b accessors (tests, app)
    def search_pane(self) -> SearchPane:
        """The Search Results pane under the tree (hidden until first used)."""
        return self._search_pane

    def search_controller(self) -> SearchController:
        return self._search

    def sidebar(self) -> QSplitter:
        """The sidebar: the tree panel above the Search Results pane (``sidebarSplitter``)."""
        return self._sidebar

    def command_palette(self) -> CommandPalette:
        """The command palette's overlay."""
        return self._palette

    def palette_objects(self) -> ObjectSource:
        """The palette's object source (the tree's loaded names in one mask arena)."""
        return self._palette_objects

    def palette_button(self) -> PaletteButton:
        return self._palette_button

    def settings_applier(self) -> SettingsApplier:
        return self._applier

    def settings_dialog(self) -> SettingsDialog | None:
        """The Settings dialog once it was shown (it is hidden, not deleted, by Close)."""
        dialog = self._settings_dialog
        if dialog is None or not shiboken6.isValid(dialog):
            return None
        return dialog

    def table_shown(self) -> tuple[int, str] | None:
        """``(file_id, group path)`` of the pandas key whose table the center shows (5b)."""
        return self._table_group()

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
            # Milestone 5b (4.5 #6): the search pane (its search cancelled, its results'
            # lease released), the palette and its mask arena, the Settings dialog, the
            # palette's key filter and the start-time cache check
            self._release_5b()
        except Exception:
            log.exception("releasing the search, palette and settings failed")
        try:
            self._watchdog.stop()
            self._watchdog.remove_ui_trace(self._paint_entries)
            self._watchdog.remove_ui_trace(self._plot_entries)
            self._watchdog.remove_ui_trace(self._image_entries)
            self._overlay.set_active(False)
            self._overlay.set_paint_trace(None)
            self._overlay.set_plot_trace(None)
            self._overlay.set_image_trace(None)
            self._stats_timer.stop()
            self._close_export_windows()
            self._open.close()
            # A recent list saved from now on (a welcome-page Remove) no longer reaches the
            # window's menu and welcome rows, which go with the window.
            with contextlib.suppress(RuntimeError, TypeError):
                self._open.recentChanged.disconnect(self._on_recent_changed)
            self._nav.close()
            if self._own_events:
                self._events.uninstall()
            self._pending_grid = None
            self._pending_point = None
            self._x_choice.clear()
            self._cache_step = None
            box = self._cache_box
            self._cache_box = None
            if box is not None and shiboken6.isValid(box):
                box.close()
            self._inspector.release_memory()
            self._summary.release_memory()
            self._image_wait = None
            self._exports.clear()
            # The image's overview and detail layers, their leases and its saved states; its
            # open, build, region and pixel requests are cancelled (M5a 3.9).
            self._image_panel.release()
            # The statistics pane's requests are cancelled and a held raise ended (3.9).
            self._stats.release()
            # The grid goes back to the data page first: under the plot it is a child of the
            # plot's grid host (M4 4.5.2).
            self._center.set_data_below(False)
            # The plot's level buffers, views and leases, its saved states and column specs;
            # its requests, scans and a CSV export in progress are cancelled (M4 3.11).
            self._plot_panel.release()
            # The grid's stored tiles, text cache, GridOpened reservation, saved view states
            # and popover value; its requests and a copy in progress are cancelled (3.9).
            self._grid_panel.release()
            self._actions_timer.stop()
            self._model.close()
        except Exception:
            log.exception("releasing the window's memory failed")

    def _release_5b(self) -> None:
        """``release()``'s Milestone 5b part, in the order of the wave-2 notes: the search
        pane, the palette, its object source, the Settings dialog; then the application's key
        filter and the services' signals into the applier."""
        self._start_cache = None
        self._start_cache_timer.stop()
        self._search_pane.release()
        self._palette.release()
        self._palette_objects.release()
        dialog = self.settings_dialog()
        self._settings_dialog = None
        if dialog is not None:
            dialog.release()
            dialog.close()
        app = QApplication.instance()
        if self._palette_filter_on and isinstance(app, QApplication):
            app.removeEventFilter(self._palette_filter)
        self._palette_filter_on = False
        plots = self._services.plot
        for signal, slot in (
            (plots.cacheDirChecked, self._applier.cache_dir_checked),
            (plots.cacheInfo, self._applier.cache_info_received),
            (self._services.grid.rowLabelsReady, self._on_row_labels),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)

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
        self._wire_plot()
        self._wire_image()
        self._wire_stats_and_export()
        self._wire_5b()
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
            # the shown image's stack, else the grid's slider (M5a 6.3)
            "data.prev_slice": lambda: self._step_slice(-1),
            "data.next_slice": lambda: self._step_slice(1),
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
            # Milestone 4 (4.5.5, 6.1): the Plot menu and View's Show Plot, Show Data Below Plot
            "view.center_plot": lambda: self._choose_tab("plot"),
            "view.data_below": self._toggle_data_below,
            "plot.plot": self._plot_column,
            "plot.plot_selected": self._plot_selected,
            "plot.plot_row": self._plot_row,
            "plot.use_as_x": self._use_as_x,
            "plot.show_in_data": self._show_selected_in_data,
            # the shown image, else the shown plot (M5a 6.3)
            "plot.reset_zoom": self._reset_zoom,
            "plot.zoom_in": lambda: self._zoom(_PLOT_ZOOM_STEP),
            "plot.zoom_out": lambda: self._zoom(1.0 / _PLOT_ZOOM_STEP),
            "plot.log_x": lambda: self._plot_toggle("log_x", "plot.log_x"),
            "plot.log_y": lambda: self._plot_toggle("log_y", "plot.log_y"),
            "plot.grid_lines": lambda: self._plot_toggle("grid", "plot.grid_lines"),
            "plot.legend": lambda: self._plot_toggle("legend", "plot.legend"),
            "plot.right_axis": self._toggle_right_axis,
            "plot.cycle_type": self._cycle_chart,
            "plot.cycle_complex": self._cycle_part,
            "plot.more_bins": lambda: self._step_bins(1),
            "plot.fewer_bins": lambda: self._step_bins(-1),
            "plot.export_png": lambda: self._export_plot("png"),
            "plot.export_svg": lambda: self._export_plot("svg"),
            "plot.export_csv": lambda: self._export_plot("csv"),
            "plot.add_dataset": self._add_dataset,
            "plot.clear_cache": self._clear_plot_cache,
            # Milestone 5a (6.1): View's Show Image and Show Column Statistics, Export Data…,
            # the Image menu
            "view.center_image": lambda: self._choose_tab("image"),
            "view.column_stats": self._toggle_column_stats,
            "data.export": lambda: self._export_data(None),
            "image.actual_pixels": lambda: self._image_command(lambda p: p.actual_pixels()),
            "image.square_pixels": self._toggle_square_pixels,
            "image.cycle_colormap": lambda: self._image_command(lambda p: p.cycle_colormap()),
            "image.cycle_contrast": lambda: self._image_command(lambda p: p.cycle_contrast()),
            "image.auto_contrast_visible": lambda: self._image_command(
                lambda p: p.fit_contrast_visible()
            ),
            "image.colorbar": self._toggle_colorbar,
            "image.show_in_data": self._show_pixel_in_data,
            "image.export_png": lambda: self._image_command(lambda p: p.export_png()),
            "image.cycle_complex": self._cycle_image_part,
            # Milestone 5b (6.1): the palette, the whole-file search, its pane, Settings…
            "view.command_palette": self._toggle_palette,
            "edit.search_file": self._search_whole_file,
            "view.search_results": self._toggle_search_results,
            "edit.settings": self._show_settings,
        }
        for action_id in DATA_FORMAT_IDS:
            handlers[action_id] = functools.partial(self._set_number_format_radio, action_id)
        for action_id in PLOT_TYPE_IDS:
            handlers[action_id] = functools.partial(self._set_chart_radio, action_id)
        for action_id in PLOT_COMPLEX_IDS:
            handlers[action_id] = functools.partial(self._set_part_radio, action_id)
        for action_id in IMAGE_COLORMAP_IDS:
            handlers[action_id] = functools.partial(self._set_colormap_radio, action_id)
        for action_id in IMAGE_CONTRAST_IDS:
            handlers[action_id] = functools.partial(self._set_contrast_radio, action_id)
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
        # The plot's row marker follows the grid's current row (M4 4.5.5, 7 #5).
        c.currentChanged.connect(self._sync_row_marker)
        c.phaseChanged.connect(self._sync_row_marker)
        # The statistics pane's target is the grid's current column or selected columns
        # (M5a 4.5 #6); the copy banner's Export Selection… opens the export dialog (5.3).
        for signal in (c.phaseChanged, c.selectionChanged, c.currentChanged, c.headersDirty):
            signal.connect(self._sync_stats_soon)
        c.opened.connect(self._sync_stats_soon)
        panel.exportRequested.connect(self._on_grid_export)

    def _wire_plot(self) -> None:
        """The plot panel's signals and the plot service's cache answers (M4 4.5.5). The
        panel connected its own slots first."""
        panel = self._plot_panel
        panel.pointPicked.connect(self._on_point_picked)
        panel.showInDataRequested.connect(self._on_show_in_data)
        panel.noticeRequested.connect(self._on_plot_notice)
        panel.exportFinished.connect(self._on_exported)
        panel.showDataRequested.connect(self._on_show_data)
        panel.restartWorkerRequested.connect(self._on_restart_requested)
        panel.contextMenuRequested.connect(self._on_plot_context_menu)
        panel.showSummaryRequested.connect(self._on_show_sources)
        panel.referenceActivated.connect(self._on_grid_reference)
        c = panel.controller
        # What the Plot menu's enablement reads (ActionContext's plot fields), coalesced.
        for signal in (c.phaseChanged, c.chartChanged, c.selectionChanged, c.pointsChanged):
            signal.connect(self._update_actions_soon)
        c.phaseChanged.connect(self._sync_row_marker)
        # the view is built and banners come and go with these: the Tab order follows (6.2)
        for signal in (c.phaseChanged, c.chartChanged, c.noticeRaised):
            signal.connect(self._sync_tab_order_soon)
        self._plot_runtime.ready.connect(self._sync_tab_order_soon)
        # The Image menu needs the image's canvas, which the panel builds on ready: an image
        # ready before pyqtgraph was would otherwise keep the menu disabled (coalesced: the
        # panel's own slot has run when the update does).
        self._plot_runtime.ready.connect(self._update_actions_soon)
        # the plot's view is built a pass after its show: the Tab order and the Plot menu follow
        panel.viewBuilt.connect(self._sync_tab_order_soon)
        panel.viewBuilt.connect(self._update_actions_soon)
        plots = self._services.plot
        plots.cacheInfo.connect(self._on_cache_info)
        plots.failed.connect(self._on_plot_failed)
        plots.updated.connect(self._on_plot_updated)

    def _wire_image(self) -> None:
        """The image panel's signals (M5a 4.5 #6). The panel connected its own slots first."""
        panel = self._image_panel
        panel.pixelPicked.connect(self._on_pixel_picked)
        panel.showDataRequested.connect(self._on_show_data)
        panel.restartWorkerRequested.connect(self._on_restart_requested)
        panel.noticeRequested.connect(self._on_plot_notice)  # PNG exports: as the plot's (4.6)
        panel.exportFinished.connect(self._on_exported)
        panel.contextMenuRequested.connect(self._on_image_context_menu)
        panel.showSummaryRequested.connect(self._on_show_sources)
        panel.referenceActivated.connect(self._on_grid_reference)
        c = panel.controller
        # What the Image menu's enablement reads (ActionContext's image fields), coalesced.
        for signal in (c.phaseChanged, c.openedChanged, c.readoutChanged, c.planeShown):
            signal.connect(self._update_actions_soon)
        # The Image menu's radios and checks follow the shown image (6.1).
        c.settingsChanged.connect(self._sync_image_checks)
        c.openedChanged.connect(self._sync_image_checks)
        # the canvas is built and banners come and go with these: the Tab order follows (5.4)
        for signal in (c.phaseChanged, c.bannerChanged):
            signal.connect(self._sync_tab_order_soon)
        panel.controls.indexChanged.connect(self._update_actions_soon)  # Play Slices' check

    def _wire_stats_and_export(self) -> None:
        """The statistics pane and the export service (M5a 4.5 #6, 5.3)."""
        self._stats_pane.restartWorkerRequested.connect(self._on_stats_restart)
        export = self._services.export
        export.finished.connect(self._on_export_finished)
        export.failed.connect(self._on_export_failed)

    def _wire_5b(self) -> None:
        """Milestone 5b (4.5 #6): the search pane and the tree's search button, the palette,
        the Settings applier's answers, the start-time cache check and late row labels."""
        tree = self._tree_panel
        tree.searchRequested.connect(self._on_search_requested)
        search, pane = self._search, self._search_pane
        search.activated.connect(self._on_search_activated)
        pane.closeRequested.connect(self._on_search_closed)
        pane.restartWorkerRequested.connect(self._on_restart_requested)
        pane.refreshFileRequested.connect(self._on_search_refresh_file)
        pane.closeFileRequested.connect(self._on_search_close_file)
        pane.treeFocusRequested.connect(self._focus_tree)
        pane.contextChanged.connect(self._update_actions_soon)
        self._palette.navigateRequested.connect(self._on_palette_navigate)
        plots = self._services.plot
        # The window's own start-time check first, then the applier (it ignores answers it did
        # not ask for: CacheDirCheck.requested).
        plots.cacheDirChecked.connect(self._on_cache_dir_checked)
        plots.cacheDirChecked.connect(self._applier.cache_dir_checked)
        plots.cacheInfo.connect(self._applier.cache_info_received)
        self._services.grid.rowLabelsReady.connect(self._on_row_labels)
        self._image_panel.controller.settingsChanged.connect(self._notify_image_settings)
        # Settings stored outside the dialog reach an open one (3.5.1): connected after the
        # writers' own slots (the pane's options, the series panel's bins), so the dialog reads
        # the stored value.
        pane.attr_names_action.toggled.connect(
            functools.partial(self._notify_settings, (KEY_SEARCH_ATTR_NAMES,))
        )
        pane.attr_values_action.toggled.connect(
            functools.partial(self._notify_settings, (KEY_SEARCH_ATTR_VALUES,))
        )
        self._plot_panel.series_panel.binsEdited.connect(
            functools.partial(self._notify_settings, (KEY_HIST_BINS,))
        )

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
        point = self._pending_point
        if point is not None and not _shows(ref, point[0], point[1]):
            self._pending_point = None  # a plotted point's target is dropped by another selection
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
                self._inspector.show_object(ref.file_id, path)
                if kind == Kind.GROUP and self._group_is_table(ref.file_id, path):
                    # a pandas key whose NodeInfo is known (cached): its table (5b 4.5 #6)
                    self._show_table(ref.file_id, path)
                else:  # its inspected NodeInfo may still route it (_apply_group_info)
                    self._set_dataset(None)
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
        """A dataset row: the Data | Plot | Summary | Image tab bar and the chosen tab
        (``center/dataset_tab``; a followed reference shows its target's data with the region
        selected; a plotted point's pending target is applied when the grid shows it). The
        Image tab is offered when the dataset's ``NodeInfo`` says it is an image (M5a 4.5 #6);
        a remembered Image tab shows Data for any other dataset, keeping the setting, and for
        a dataset whose ``NodeInfo`` is not known yet until it arrives."""
        remembered = self._settings.dataset_tab()
        tab = remembered
        self._set_dataset((file_id, path))
        available = self._image_known(file_id, path)
        self._tabs_for("dataset")
        self._center_tabs.set_image_available(bool(available))
        if tab == "image" and not available:
            tab = "data"  # the setting stays: the next image shows its Image tab again
            if available is None:
                self._image_wait = (file_id, normalize_path(path))
        bbox = None
        column = None
        if target is not None:
            bbox = target[2]
            self._image_wait = None  # the region is shown on Data, whatever the info says
            if remembered != "data":  # the reference was followed from the data: its target's
                tab = "data"
                self._settings.set_dataset_tab(tab)
        else:
            bbox, column = self._take_point_target((file_id, path), tab)
        self._center_tabs.set_tab(tab)
        self._center.show_dataset(file_id, path, tab, pending_bbox=bbox, pending_column=column)
        self._sync_inspector_grid()
        self._sync_row_marker()
        self._after_tab_shown(tab)

    def _after_tab_shown(self, tab: DatasetTab) -> None:
        """What follows a tab shown: the Tab order of the Plot and Image tabs, the Image menu's
        checks and the statistics pane's activity."""
        if tab in ("plot", "image"):
            self._sync_tab_order_soon()
        if tab == "image":
            self._sync_image_checks()
        self._sync_stats_soon()

    def _set_dataset(self, dataset: tuple[int, str] | None) -> None:
        """The dataset row whose tabs are shown; ``None`` hides the tab bar (any other row).
        A pandas key's table is shown as its table target (Milestone 5b)."""
        if dataset is None or not _same_dataset(dataset, self._dataset):
            self._image_wait = None
        self._dataset = dataset
        visible = dataset is not None
        if self._center_tabs.isHidden() == visible:
            self._center_tabs.setVisible(visible)

    # ---- pandas tables (Milestone 5b 4.5 #6, 3.6.4)
    def _table_group(self) -> tuple[int, str] | None:
        """``(file_id, group path)`` of the table the tabs show, else None."""
        dataset = self._dataset
        if dataset is None:
            return None
        target = split_target(dataset[1])
        return None if target is None else (dataset[0], target[0])

    def _group_is_table(self, file_id: int, path: str) -> bool:
        """The inspector shows ``path``'s ``NodeInfo`` (cached or fresh) and it is a group
        the I/O thread planned as a table (``table_kind``, 3.6.1)."""
        info = self._inspector.info()
        return (
            info is not None
            and info.is_group
            and info.table_kind is not None
            and self._inspector.current() == (int(file_id), normalize_path(path))
        )

    def _tabs_for(self, kind: Literal["dataset", "table"]) -> None:
        """The tab bar for a dataset or a table (a table never offers Image, 4.5 #5)."""
        tabs = self._center_tabs
        if kind == "table":
            tabs.set_image_available(False)
        if isinstance(tabs, _TableTabs):
            tabs.set_tabs_for(kind)

    def _show_table(self, file_id: int, group: str) -> None:
        """A pandas key's group: its Data | Plot | Summary tabs on the table target, on the
        remembered tab (``"image"`` reads as ``"data"``, the setting kept). The tree, the
        breadcrumb and the history keep the group's path (4.5 #6)."""
        try:
            target = table_target(group)
        except ValueError:  # a group path HDF5 could not hold (never a tree row)
            log.warning("no table view for the group %r", group)
            self._set_dataset(None)
            self._center.show_summary(file_id, group)
            return
        tab = self._settings.dataset_tab()
        if tab == "image":
            tab = "data"
        self._set_dataset((file_id, target))
        self._tabs_for("table")
        self._center_tabs.set_tab(tab)
        bbox, column = self._take_point_target((file_id, target), tab)
        self._center.show_dataset(file_id, target, tab, pending_bbox=bbox, pending_column=column)
        self._sync_row_marker()
        self._after_tab_shown(tab)
        self._update_actions_soon()

    def _apply_group_info(self, file_id: int, path: str, info: NodeInfo) -> None:
        """The selected group's ``NodeInfo`` arrived (the Inspector's inspect): a pandas key
        moves from its summary to its table; a key that is no longer one (its file changed)
        goes back to its summary."""
        ref = self._view.current_ref()
        if (
            ref is None
            or ref.kind != Kind.GROUP
            or ref.file_id != file_id
            or normalize_path(ref.path) != normalize_path(path)
            or self._nav_error
            or self._row_state(ref) == RowState.ERROR
        ):
            return
        key = (int(file_id), normalize_path(path))
        shown = self._table_group() == key
        if info.table_kind is not None and not shown:
            self._show_table(file_id, path)
        elif info.table_kind is None and shown:
            self._set_dataset(None)
            self._center.show_summary(file_id, path)
            self._update_actions_soon()

    def _on_row_labels(self, labels: object) -> None:
        """``GridService.rowLabelsReady``: late CF auxiliary row labels (3.6.5) for the grid."""
        try:
            panel = self._grid_panel
            if isinstance(labels, RowLabels) and isinstance(panel, _RowLabelGrid):
                panel.apply_row_labels(labels)
        except Exception:
            log.exception("applying late row labels failed")

    def _set_grid_prefetch(self, n: int) -> None:
        """The grid's prefetch margin in screens (``grid/prefetch_screens``, 3.5.4)."""
        panel = self._grid_panel
        if isinstance(panel, _PrefetchGrid):
            panel.set_prefetch_screens(n)

    def _image_known(self, file_id: int, path: str) -> bool | None:
        """Whether the dataset has an Image tab (``image_shape`` of its ``NodeInfo`` is not
        None: an image, or a ``CLASS="IMAGE"`` dataset shown with its empty state), from the
        Inspector's info when it shows this dataset (cached or fresh); None while unknown."""
        key = (int(file_id), normalize_path(path))
        info = self._inspector.info()
        if info is not None and self._inspector.current() == key:
            available = image_shape(info) is not None
            self._image_avail = (key[0], key[1], available)
            return available
        known = self._image_avail
        if known is not None and known[:2] == key:
            return known[2]
        return None

    def _image_available(self) -> bool:
        """``ActionContext.image_available``: the selected dataset has an Image tab."""
        dataset = self._dataset
        known = self._image_avail
        return (
            dataset is not None
            and known is not None
            and known[2]
            and known[:2] == (dataset[0], normalize_path(dataset[1]))
        )

    def _apply_image_info(self, file_id: int, path: str, info: NodeInfo) -> None:
        """The selected dataset's ``NodeInfo`` arrived: offer the Image tab when it is an image;
        a dataset that opened on Data in place of the remembered Image tab moves there (unless
        another tab was chosen meanwhile); an Image tab shown for a dataset that is no longer
        an image (its file changed) goes back to Data."""
        dataset = self._dataset
        if dataset is None or not _same_dataset(dataset, (file_id, path)):
            return
        key = (dataset[0], normalize_path(dataset[1]))
        available = image_shape(info) is not None
        self._image_avail = (key[0], key[1], available)
        self._center_tabs.set_image_available(available)
        wait, self._image_wait = self._image_wait, None
        page = self._center.page()
        if (
            available
            and wait == key
            and self._settings.dataset_tab() == "image"
            and self._center_tabs.tab() == "data"
            and page == "data"
        ):
            self._center_tabs.set_tab("image")
            self._center.show_dataset(dataset[0], dataset[1], "image")
            self._sync_inspector_grid()
            self._after_tab_shown("image")
        elif not available and page == "image":
            self._center_tabs.set_tab("data")  # the hidden Image tab moved the bar already
            self._center.show_dataset(dataset[0], dataset[1], "data")
            self._sync_inspector_grid()
            self._after_tab_shown("data")
        self._update_actions_soon()

    def _data_tab_shown(self) -> bool:
        """The Data tab itself shows the selected dataset's grid."""
        return self._center.page() == "data" and _same_dataset(
            self._grid_panel.current(), self._dataset
        )

    def _data_shown(self) -> bool:
        """The selected dataset's grid is shown: on the Data tab, or under the plot with Show
        Data Below Plot (M4 4.5.5: Copy, Go to Row, the column commands and Plot Selected act
        on the grid below the plot as on the Data tab)."""
        if not _same_dataset(self._grid_panel.current(), self._dataset):
            return False
        page = self._center.page()
        if page == "data":
            return True
        return (
            page == "plot"
            and _same_dataset(self._plot_panel.current(), self._dataset)
            and self._plot_panel.data_below_shown()
        )

    def _grid_focused(self) -> bool:
        """The keyboard focus is on the shown grid (its parts or the value card)."""
        return self._data_shown() and self._grid_panel.has_focus_within()

    def _grid_ready(self) -> bool:
        """The Data tab shows an opened dataset."""
        return self._data_shown() and self._grid_panel.controller.phase == "ready"

    @guarded
    def _on_tab_chosen(self, tab: object) -> None:
        """A tab of the Data | Plot | Summary | Image bar was picked (click or arrow keys): show
        it and remember it for the next dataset (``center/dataset_tab``)."""
        if tab == "data":
            self._show_tab("data")
        elif tab == "plot":
            self._show_tab("plot")
        elif tab == "summary":
            self._show_tab("summary")
        elif tab == "image" and self._image_available():
            self._show_tab("image")

    def _choose_tab(self, tab: DatasetTab) -> None:
        """View > Show Data / Show Plot / Show Summary / Show Image (and the VDS banner's Show
        Sources, Show Row in Data, Show Pixel in Data, the plot's and image's Show Data). The
        Image tab only for a dataset that has one."""
        if self._dataset is None:
            return
        if tab == "image" and not self._image_available():
            return
        self._center_tabs.set_tab(tab)
        self._show_tab(tab)

    def _show_tab(self, tab: DatasetTab) -> None:
        self._settings.set_dataset_tab(tab)
        self._image_wait = None  # a tab chosen: a dataset waiting for its info stays there
        dataset = self._dataset
        if dataset is not None:
            bbox, column = self._take_point_target(dataset, tab)
            self._center.show_dataset(
                dataset[0], dataset[1], tab, pending_bbox=bbox, pending_column=column
            )
        self._sync_inspector_grid()
        self._sync_row_marker()
        self._after_tab_shown(tab)
        self._update_actions()

    @guarded
    def _on_show_sources(self) -> None:
        self._choose_tab("summary")

    def _sync_inspector_grid(self) -> None:
        """The Inspector's code view reads the grid selection while the Data tab shows the
        dataset, the object's snippet otherwise (also on the Plot tab, M4 4.5.5) [UX22]."""
        dataset = self._dataset
        if dataset is None or split_target(dataset[1]) is not None:
            return  # a table's Inspector shows its group (the grid's code is pandas', 5.4)
        selection: GridSelection | None = None
        if self._data_tab_shown():
            selection = self._grid_panel.controller.grid_selection()
        self._inspector.set_grid_selection(dataset[0], dataset[1], selection)

    @guarded
    def _on_grid_selection(self, selection: object) -> None:
        current = self._grid_panel.current()
        if current is not None and self._data_tab_shown() and split_target(current[1]) is None:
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
        self._grid_menu_open = True  # Plot acts on the clicked column (M4 7 #2)
        self._update_actions()
        menu: QMenu = self._registry.grid_context_menu(area, self)
        menu.aboutToHide.connect(self._menu_hiding)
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
        # a context menu of the grid acts on its clicked cell as a focused grid does
        out["grid_focus"] = panel.has_focus_within() or self._grid_menu_open
        if geometry.kind == "scalar":  # the value card: Copy and Show Full Value
            out["grid_cells"] = 1
            out["grid_value"] = c.scalar_tile() is not None
            return out
        lay = c.layout
        spec = c.spec
        # a table's grid is no matrix: Plot Row and Swap Dimensions never act on it (5b 4.5 #6)
        matrix = (
            geometry.kind == "matrix"
            and spec is not None
            and spec.col_dim is not None
            and self._table_group() is None
        )
        out["grid_shown"] = True
        out["grid_cells"] = c.selection.copy_cells()
        out["grid_sliders"] = panel.slicebar is not None
        out["grid_playing"] = panel.playing
        out["grid_swappable"] = matrix
        out["grid_columns_visible"] = lay.visual_count
        out["grid_columns_hidden"] = lay.hidden_count
        out["grid_matrix"] = matrix
        out["grid_plot_columns"] = c.plot_selection(MAX_SERIES).count
        current = self._grid_current()
        if current is not None:
            row, logical = current
            out["grid_time_column"] = c.is_time_column(logical)
            out["grid_value"] = c.cell_flags(row, logical) is not None
            column = self._grid_column_spec(logical)
            if column is not None:
                # a column without a ref (a pickled table column, a table without rows: 5b)
                # is neither plotted nor an X
                routed = self._grid_ref(logical) is not None
                out["grid_column_plottable"] = routed and plottable(column) is None
                out["grid_column_x"] = routed and x_capable(column)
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
        if ev.view == _INSPECTOR_VIEW and ev.info.is_dataset:
            # the selected dataset's NodeInfo decides its Image tab (M5a 4.5 #6)
            self._apply_image_info(ev.file_id, ev.path, ev.info)
        elif ev.view == _INSPECTOR_VIEW and ev.info.is_group:
            # the selected group's NodeInfo decides its table view (5b 4.5 #6)
            self._apply_group_info(ev.file_id, ev.path, ev.info)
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
        if (
            ev.view == _INSPECTOR_VIEW
            and ev.op == "inspect"
            and self._image_wait is not None
            and _same_dataset(self._image_wait, (ev.file_id, ev.path))
        ):
            self._image_wait = None  # no NodeInfo: the dataset stays on Data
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
        self._search.refresh_availability()  # the "No file to search" state goes (5b 5.1)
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
        if self._pending_point is not None and self._pending_point[0] == ev.file_id:
            self._pending_point = None
        for key in [k for k in self._x_choice if k[0] == ev.file_id]:
            del self._x_choice[key]
        self._forget_file_images(ev.file_id)
        self._close_export_dialog_of(ev.file_id)
        # 5b 3.3 #7: a search of the file stops ("was closed"); results of it go
        self._search.file_closed(ev.file_id)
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
        self._forget_file_images(ev.file_id)
        self._close_export_dialog_of(ev.file_id)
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

    def _forget_file_images(self, file_id: int) -> None:
        """A closed or refreshed file: what was known of its datasets' Image tabs is read
        again from the next ``NodeInfo``."""
        known = self._image_avail
        if known is not None and known[0] == file_id:
            self._image_avail = None
        wait = self._image_wait
        if wait is not None and wait[0] == file_id:
            self._image_wait = None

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
        dialog = self.export_dialog()
        if dialog is not None:  # its note and Export… follow the worker (5.3)
            dialog.set_worker_available(self._export_worker_available())
        self._sync_stats_soon()  # a column waiting for the worker is asked again (3.5 E)
        # 5b: the whole-file search runs in the worker (the tree's button, the pane's state)
        self._tree_panel.set_search_available(self._browse.worker_available())
        self._search.refresh_availability()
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
            self._sync_plot_checks(ctx)
        except Exception:
            log.exception("updating the actions failed")

    def _sync_plot_checks(self, ctx: ActionContext) -> None:
        """The checked states of the plot's toggles (M4 6.1): the log axes and the right axis
        of the shown plot, the global grid lines and legend, Show Data Below Plot, and the
        Complex Part radio of the plotted part."""
        c = self._plot_panel.controller
        settings = self._settings
        checks: dict[str, bool] = {
            "view.data_below": self._center.data_below(),
            "plot.grid_lines": settings.plot_grid_lines(),
            "plot.legend": settings.plot_legend(),
        }
        if ctx.plot_ready:
            histogram = ctx.plot_kind == "histogram"
            checks["plot.log_x"] = c.log_x and not histogram
            checks["plot.log_y"] = settings.hist_log_y() if histogram else c.log_y
            styles, spec = c.styles, c.spec
            right = False
            if spec is not None and 0 <= spec.current < len(styles):
                right = styles[spec.current].right
            checks["plot.right_axis"] = right
            if ctx.plot_complex and spec is not None:
                part = spec.part if spec.part != Selector.VALUE else Selector.ABS
                self._registry.set_plot_part(part)
        for action_id, on in checks.items():
            action = self._registry.action(action_id)
            if action.isChecked() != on:
                action.setChecked(on)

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
        grid = self._grid_context()
        image = self._image_context()
        # Milestone 5b (6.3): Copy copies the selected search results while their list has focus
        search_focus = self._search_shown() and self._search_pane.search_focus()
        if image.get("image_shown") and image.get("image_stack"):
            # Play Slices' check follows the shown stack, the grid's or the image's (M5a 6.3)
            grid["grid_playing"] = self._image_panel.controls.slice_bar is not None and bool(
                self._image_panel.controls.slice_bar.playing
            )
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
            search_focus=search_focus,
            search_selection=search_focus and self._search_pane.search_selection(),
            **grid,
            **self._plot_context(),
            **image,
        )

    def _image_context(self) -> _ImageFields:
        """The ``ActionContext`` fields of Milestone 5a (6.3): the image of the selected
        dataset shown on the Image tab, the statistics pane's focus and whether the selected
        dataset's grid is open for an export."""
        out: _ImageFields = {
            "image_available": self._image_available(),
            "stats_focus": self._stats_pane.has_focus_within(),
            "export_ready": self._export_ready(),
        }
        if not self._image_shown():
            return out
        panel = self._image_panel
        c = panel.controller
        info, shape = c.info, c.shape
        out["image_shown"] = True
        out["image_ready"] = self._image_ready()
        out["image_focus"] = panel.has_focus_within() or self._image_menu_open
        out["image_rgb"] = bool(c.rgb)
        dti = info.dtype_info if info is not None else None
        out["image_complex"] = dti is not None and bool(dti.is_complex)
        out["image_stack"] = shape is not None and shape.kind == "stack"
        out["image_pixel"] = c.selected is not None
        return out

    def _plot_context(self) -> _PlotFields:
        """The ``ActionContext`` plot fields (M4 4.5.4)."""
        out: _PlotFields = {"plot_cache_known": self._cache_known}
        if not self._plot_shown():
            return out
        panel = self._plot_panel
        c = panel.controller
        spec, selected = c.spec, c.selected
        out["plot_shown"] = True
        out["plot_focus"] = panel.has_focus_within() or self._plot_menu_open
        out["plot_series"] = len(spec.ys) if spec is not None else 0
        out["plot_point"] = isinstance(selected, PlotPoint)
        out["plot_bin"] = isinstance(selected, PlotBin)
        if c.phase not in _PLOT_ACTIVE or panel.view is None:
            return out
        chart = c.chart
        opened = c.opened
        out["plot_ready"] = True
        out["plot_kind"] = chart
        out["plot_complex"] = opened is not None and any(
            info.reason is None and info.column.kind == "complex" for info in opened.ys
        )
        out["plot_line_ok"] = c.line_allowed()
        out["plot_scatter_ok"] = c.scatter_allowed()
        if chart == "histogram":
            exportable = c.histogram() is not None
        elif chart == "density":
            exportable = c.density() is not None
        else:
            exportable = any(
                c.drawn(i) is not None or c.scatter(i) is not None for i in range(len(c.styles))
            )
        out["plot_exportable"] = exportable
        return out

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
        self._sync_stats_soon()  # the pane is active only while the grid shows

    @guarded
    def _on_recent_changed(self, _paths: object) -> None:
        if self._released:
            return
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
        # rows per run of adjacent file rows when the block ends (not once per file). The I/O
        # thread starts the 200 closes only after it: running beside the batch they made the
        # UI thread wait for the GIL for longer than it worked (82 ms for 28 ms of work).
        with self._services.io.hold(), self._model.removing_files():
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
        """``edit.copy`` routes by focus (M3 4.7, 7 #27; M4 4.5.5, 7 #20): a focused widget's
        text selection; else, with the grid (or a scalar's value card) focused, also below the
        plot, the grid's selection as TSV (built off the UI thread; the value card's text at
        once); else, with the plot focused (or its context menu open), the selected point's
        stored values ``row\\tx\\ty`` (a bar's or bin's ``lo\\thi\\tcount``); else, with the
        image focused (or its context menu open), the selected pixel's ``row\\tcolumn\\tvalue``
        (M5a 3.4 #6); else, with the statistics pane focused, its table as TSV (5.2); else,
        with the search results list focused, the selected results' paths, one per line (5b
        5.1); else the row's path."""
        text = _selected_text(QApplication.focusWidget())
        if text is not None:
            self._clipboard(text)
            return
        pane = self._search_pane
        if self._search_shown() and pane.search_focus() and pane.copy_selection():
            return
        if self._grid_focused():
            self._grid_panel.copy(headers=False)
            return
        if self._plot_focused() and self._plot_panel.copy_readout() is not None:
            return
        if self._image_focused() and self._image_panel.copy_readout() is not None:
            return
        if self._stats_pane.has_focus_within():
            self._clipboard(self._stats_pane.copy_text())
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
        grid orientation (M3 4.7); else, the Plot tab included (M4 4.5.5), the Inspector's
        snippet of the object (M2)."""
        if self._data_tab_shown():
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
        """Play Slices: the shown image's stack (M5a 6.3), else the grid's slider."""
        on = self._registry.action("data.play").isChecked()
        if self._image_stack_shown():
            self._image_panel.play(on)
            self._update_actions()
            return
        self._grid_command(lambda: self._grid_panel.set_playing(on))

    def _step_slice(self, delta: int) -> None:
        """Previous / Next Slice: the shown image's stack (M5a 6.3), else the grid's slider."""
        if self._image_stack_shown():
            self._image_panel.step_slice(delta)
            self._update_actions()
            return
        self._grid_command(lambda: self._grid_panel.step_slice(delta))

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
        """A new global number format from the Data menu: persisted, applied (:meth:`
        set_number_format`), and an open Settings dialog follows it (5b 3.5.1)."""
        self._settings.set_number_format(fmt)
        self.set_number_format(fmt)
        for key in NUMBER_FORMAT_KEYS:
            self._applier.notify(key)

    def _cycle_number_format(self, which: Literal["float", "int"]) -> None:
        self._apply_number_format(cycled_number_format(self._settings.number_format(), which))

    def _set_number_format_radio(self, action_id: str) -> None:
        self._apply_number_format(number_format_for(action_id, self._settings.number_format()))

    # ================================================================== the plot (M4 4.5.5)
    @guarded
    def _start_plot_runtime(self) -> None:
        if not self._released:
            self._plot_runtime.start()

    def _plot_shown(self) -> bool:
        """The Plot tab shows the selected dataset's plot."""
        return self._center.page() == "plot" and _same_dataset(
            self._plot_panel.current(), self._dataset
        )

    def _plot_focused(self) -> bool:
        """The keyboard focus is on a part of the shown plot (not the grid below it), or the
        plot's context menu is open."""
        return self._plot_shown() and (self._plot_panel.has_focus_within() or self._plot_menu_open)

    def _plot_ready(self) -> bool:
        """The shown plot draws something (phase coarse, scanning or ready)."""
        return self._plot_shown() and self._plot_panel.controller.phase in _PLOT_ACTIVE

    @guarded
    def _menu_hiding(self) -> None:
        """A context menu hides before the action chosen in it is triggered: what it was
        opened on is forgotten one event-loop pass later."""
        QTimer.singleShot(0, self, self._menus_closed)

    @guarded
    def _menus_closed(self) -> None:
        self._plot_menu_open = False
        self._grid_menu_open = False
        self._image_menu_open = False
        self._update_actions_soon()

    # ---- what to plot, from the grid (4.5.5, 7 #2)
    def _grid_column_spec(self, logical: int) -> ColumnSpec | None:
        """The column spec of the shown grid's logical column: a compound's leaf, else the
        dataset's one spec."""
        columns = self._grid_panel.controller.columns
        if not columns or logical < 0:
            return None
        if len(columns) > 1:
            return columns[logical] if logical < len(columns) else None
        return columns[0]

    def _grid_ref(self, logical: int) -> ColumnRef | None:
        """The series of the grid's logical column along the grid's row dimension, at the
        grid's slice (7 #6): a compound's field, a matrix column, or a 1-D dataset; a table's
        column as its source dataset's (Milestone 5b rule 65: ``GridController.column_ref``
        routes every spec through ``services.tables``). None when it has none (a pickled
        column, a table without rows). A ref that would name a table target is refused by
        ``ColumnRef`` (``ValueError``): logged as an error, and no series."""
        grid = self._grid_panel
        current = grid.current()
        if current is None:
            return None
        try:
            return grid.controller.column_ref(logical, current[1])
        except ValueError as exc:
            log.error("column %d of %r has no valid series: %s", logical, current[1], exc)
            return None

    def _scale_x(self, dim: int) -> ColumnRef | None:
        """The 1-D dimension scale of the grid's dimension ``dim`` as an X (5.2, 7 #7): one of
        the dimension's length that can be an X axis; else None (the index). A table's index
        is its source dataset's (``services.tables.scale_ref``, rule 65); a phantom scale or
        one only a table target reaches has none."""
        grid = self._grid_panel
        c = grid.controller
        spec, current = c.spec, grid.current()
        if spec is None or current is None or not 0 <= dim < len(spec.shape):
            return None
        scale = c.scales.get(dim)
        if scale is None or scale.phantom or scale.column is None:
            return None
        if scale.length != spec.shape[dim] or not x_capable(scale.column):
            return None
        if normalize_path(scale.path) == normalize_path(current[1]):
            return None  # the dataset is its own scale (a coordinate variable)
        return scale_ref(scale)

    def _grid_x(self) -> ColumnRef | None:
        """The X of plots built from the grid: the column chosen with Use Column as X Axis,
        else the row dimension's scale, else the row index."""
        grid = self._grid_panel
        current, spec = grid.current(), grid.controller.spec
        if current is None or spec is None:
            return None
        chosen = self._x_choice.get((current[0], normalize_path(current[1])))
        return chosen if chosen is not None else self._scale_x(spec.row_dim)

    def _column_plot(self, logical: int) -> PlotSpec | None:
        """A Line of the grid's logical column (None when it cannot be plotted)."""
        column = self._grid_column_spec(logical)
        ref = self._grid_ref(logical)
        if column is None or ref is None or plottable(column) is not None:
            return None
        x = self._grid_x()
        return PlotSpec((ref,), None if x == ref else x, "line", True, Selector.VALUE)

    def _show_plot(self, spec: PlotSpec | None) -> None:
        """Show the Plot tab of the selected dataset, plotting ``spec`` (None: the plot it
        has, its saved plot, or its defaults)."""
        dataset = self._dataset
        if dataset is None:
            return
        if spec is not None:
            self._plot_panel.show_dataset(dataset[0], dataset[1], spec=spec)
        self._choose_tab("plot")

    def _plot_column(self) -> None:
        """``plot.plot`` (7 #2): the grid's current column when the grid has focus (or its
        context menu was opened on it), else the dataset's plot or defaults (5.2)."""
        if self._dataset is None:
            return
        spec: PlotSpec | None = None
        grid_acts = self._grid_panel.has_focus_within() or self._grid_menu_open
        if self._grid_ready() and grid_acts:
            current = self._grid_current()
            if current is not None:
                spec = self._column_plot(current[1])
        self._show_plot(spec)

    def _plot_selected(self) -> None:
        """``plot.plot_selected`` (4.5.5, 7 #2): the selected plottable columns in file order;
        a selection of some rows plots whole columns and zooms X to those rows."""
        if not self._grid_ready():
            return
        selection = self._grid_panel.controller.plot_selection(MAX_SERIES)
        if selection.columns is None:
            self._status.show_notice(_TOO_MANY_SERIES.format(limit=MAX_SERIES, n=selection.count))
            return
        refs = [ref for logical in selection.columns if (ref := self._grid_ref(logical))]
        if refs:
            x = self._grid_x()
            if x in refs:  # the X column is not plotted against itself
                if len(refs) > 1:
                    refs.remove(x)
                else:
                    x = None
            self._show_plot(
                PlotSpec(tuple(refs), x, "line", True, Selector.VALUE, rows=selection.rows)
            )
        if selection.skipped > 0:
            self._status.show_notice(_SKIPPED_COLUMNS.format(k=selection.skipped))

    def _plot_row(self) -> None:
        """``plot.plot_row`` (1.3 #12, 5.2): the grid's current row of a matrix as a series
        along the column dimension, against the column dimension's scale or index."""
        current = self._grid_current()
        grid = self._grid_panel
        spec, dataset, geometry = grid.controller.spec, grid.current(), grid.controller.geometry
        if current is None or spec is None or dataset is None or geometry is None:
            return
        if geometry.kind != "matrix" or spec.col_dim is None:
            return
        if split_target(dataset[1]) is not None:
            return  # a table's grid is no matrix: Plot Row stays off (5b 4.5 #6)
        index = list(spec.index)
        index[spec.row_dim] = current[0]
        ref = ColumnRef(dataset[1], (), spec.col_dim, tuple(index))
        self._show_plot(PlotSpec((ref,), self._scale_x(spec.col_dim), "line", True, Selector.VALUE))

    def _use_as_x(self) -> None:
        """``plot.use_as_x`` (4.5.5): the grid's current column becomes the X of the dataset's
        plots: re-plotted when the Plot tab shows it, else a status notice says so."""
        current = self._grid_current()
        dataset = self._grid_panel.current()
        if current is None or dataset is None:
            return
        column = self._grid_column_spec(current[1])
        ref = self._grid_ref(current[1])
        if column is None or ref is None or not x_capable(column):
            return
        self._x_choice[(dataset[0], normalize_path(dataset[1]))] = ref
        shown = self._plot_shown()
        self._plot_panel.use_as_x(dataset[0], dataset[1], ref)
        if not shown:
            name = ref.label(self._grid_panel.controller.columns)
            self._status.show_notice(_X_ELSEWHERE.format(x=name))

    # ---- the linked cursor (4.5.5 [UX7])
    def _point_pending(
        self, index: tuple[int, ...], logical: int | None
    ) -> tuple[tuple[tuple[int, int], ...], int | None]:
        """A plotted point's grid target for ``GridPanel.show_dataset``: the one cell's box
        (per dimension ``[start, stop)``) and, for a compound's field (or a 1-D dataset), its
        logical column (a matrix's column is the box's)."""
        bbox = tuple((int(i), int(i) + 1) for i in index)
        compound = any(spec.member_path for spec in self._plot_panel.column_specs())
        column = logical if logical is not None and (len(index) == 1 or compound) else None
        return bbox, column

    def _grid_logical(self, index: tuple[int, ...], logical: int | None) -> int | None:
        """The grid's logical column of a plotted point: a matrix's column is its index on
        the grid's column dimension (also when the grid swapped its dimensions)."""
        if logical is None:
            return None
        c = self._grid_panel.controller
        spec = c.spec
        if spec is None or spec.col_dim is None or any(col.member_path for col in c.columns):
            return logical
        return index[spec.col_dim] if spec.col_dim < len(index) else logical

    def _take_point_target(
        self, dataset: tuple[int, str], tab: DatasetTab
    ) -> tuple[tuple[tuple[int, int], ...] | None, int | None]:
        """The pending plotted point of ``dataset`` for a show of ``tab`` that brings its grid
        (the Data tab, or the Plot tab with the grid below it), taken; else ``(None, None)``."""
        point = self._pending_point
        if point is None or not _same_dataset((point[0], point[1]), dataset):
            return None, None
        if tab == "summary" or (tab == "plot" and not self._center.data_below()):
            return None, None
        if tab == "image" and not _same_dataset(self._grid_panel.current(), dataset):
            return None, None  # the Image tab applies it only to a grid holding the dataset
        self._pending_point = None
        return self._point_pending(point[2], point[3])

    @guarded
    def _on_point_picked(self, target: object) -> None:
        """A clicked point, once the double-click interval passed: its row becomes current in
        the grid at once when the grid holds the plotted dataset (shown, hidden or below the
        plot); otherwise it waits for the next Data show (4.5.5)."""
        point = cast(_PointTarget, target)
        file_id, path, index, logical = point
        grid = self._grid_panel
        current = grid.current()
        if current is None or not _same_dataset(current, (file_id, path)):
            self._pending_point = point
            return
        self._pending_point = None
        if grid.show_point(index, self._grid_logical(index, logical)):
            return
        bbox, column = self._point_pending(index, logical)  # still opening: applied when ready
        grid.show_dataset(current[0], current[1], pending_bbox=bbox, pending_column=column)

    @guarded
    def _on_show_in_data(self, target: object) -> None:
        """Show Row in Data (the action, Return on the plot): the Data tab at the point's row."""
        point = cast(_PointTarget, target)
        if not _same_dataset((point[0], point[1]), self._dataset):
            return
        keyboard = self._plot_panel.has_focus_within()
        self._pending_point = point
        self._choose_tab("data")
        if keyboard:
            self._focus_pane(_CENTER)

    def _show_selected_in_data(self) -> None:
        if self._plot_shown():
            self._plot_panel.show_selected_in_data()

    @guarded
    def _sync_row_marker(self, *_args: object) -> None:
        """The grid's current row as the plot's row marker (7 #5), while the grid holds the
        plotted dataset with the plot's row dimension as its rows. A table's grid rows are its
        plotted rows whatever its sources (Milestone 5b: every column of a table has its rows
        along its source's row dimension)."""
        panel, grid = self._plot_panel, self._grid_panel
        plotted, spec = panel.current(), panel.controller.spec
        c = grid.controller
        gspec = c.spec
        row: int | None = None
        if (
            plotted is not None
            and spec is not None
            and gspec is not None
            and c.phase == "ready"
            and _same_dataset(grid.current(), plotted)
            and (
                split_target(plotted[1]) is not None
                or (
                    normalize_path(spec.ys[0].path) == normalize_path(plotted[1])
                    and spec.ys[0].axis == gspec.row_dim
                )
            )
        ):
            r = c.selection.current[0]
            if 0 <= r < c.rows.count:
                row = r
        panel.set_grid_row(row)

    def _toggle_data_below(self) -> None:
        """``view.data_below``: the live grid moves under the plot (or back), persisted
        (M4 7 #4 [UX8]); a plotted point's pending target is applied there."""
        on = self._registry.action("view.data_below").isChecked()
        self._settings.set_data_below(on)
        self._center.set_data_below(on)
        point = self._pending_point
        if on and point is not None and self._plot_shown():
            self._on_point_picked(point)
        self._sync_row_marker()
        self._sync_tab_order_soon()
        self._sync_stats_soon()  # the pane travels with the grid (M5a 7 #17)
        self._update_actions()

    def _sync_tab_order_soon(self, *_args: object) -> None:
        if not self._tab_order_timer.isActive():
            self._tab_order_timer.start()

    @guarded
    def _sync_tab_order(self) -> None:
        """The Plot tab's Tab order (6.2): tree → center tab bar → the plot → the series panel
        → the banners → the grid below the plot when shown → Inspector. Widgets made after
        the window (the ``PlotView``, banners) join the window's focus chain at its end, and
        the grid keeps its Data-page place when it moves under the plot, so the window puts
        them after the tab bar in this order (the chain order of the others is kept)."""
        if self._released:
            return
        panel = self._plot_panel
        grid = self._grid_panel if panel.data_below_shown() else None
        start: QWidget = self._center_tabs
        plot_widgets: list[QWidget] = []
        grid_widgets: list[QWidget] = []
        widget = start.nextInFocusChain()
        for _ in range(_FOCUS_CHAIN_MAX):
            if widget is None or widget is start:
                break
            if widget.focusPolicy() & Qt.FocusPolicy.TabFocus and widget.focusProxy() is None:
                if grid is not None and grid.isAncestorOf(widget):
                    grid_widgets.append(widget)
                elif panel.isAncestorOf(widget):
                    plot_widgets.append(widget)
            widget = widget.nextInFocusChain()
        view = panel.view
        if view is not None and view in plot_widgets:
            plot_widgets.remove(view)
            plot_widgets.insert(0, view)
        before = start
        for widget in (*plot_widgets, *grid_widgets):
            QWidget.setTabOrder(before, widget)
            before = widget
        self._sync_image_tab_order()

    def _sync_image_tab_order(self) -> None:
        """The Image tab's Tab order (M5a 5.4): tab bar → canvas → controls (colormap,
        contrast, Low, High, color bar, part, slice bar) → banners → Inspector. The canvas is
        made after the window, so it joins the focus chain at its end: the image's widgets are
        put right after the tab bar, in the panel's own order (they are hidden on the other
        tabs, where Tab skips them)."""
        panel = self._image_panel
        start: QWidget = self._center_tabs
        inside: list[QWidget] = []
        widget = start.nextInFocusChain()
        for _ in range(_FOCUS_CHAIN_MAX):
            if widget is None or widget is start:
                break
            if (
                widget.focusPolicy() & Qt.FocusPolicy.TabFocus
                and widget.focusProxy() is None
                and panel.isAncestorOf(widget)
            ):
                inside.append(widget)
            widget = widget.nextInFocusChain()
        present = set(inside)
        ordered = [w for w in panel.tab_order() if w in present]
        chosen = set(ordered)
        ordered.extend(w for w in inside if w not in chosen)
        before = start
        for widget in ordered:
            QWidget.setTabOrder(before, widget)
            before = widget

    # ---- commands on the shown plot (6.1)
    def _plot_command(self, command: Callable[[PlotController], object]) -> None:
        if self._plot_ready():
            command(self._plot_panel.controller)
        self._update_actions()

    def _plot_toggle(self, key: str, action_id: str) -> None:
        """Log X, Log Y, Show Grid Lines, Show Legend: as the series panel's checkboxes do
        (the panel applies, persists and shows them)."""
        on = self._registry.action(action_id).isChecked()
        if self._plot_ready():
            self._plot_panel.series_panel.togglesEdited.emit({key: on})
        self._update_actions()

    def _toggle_right_axis(self) -> None:
        """Show Series on Right Axis: the series list's current series (7 #9)."""
        on = self._registry.action("plot.right_axis").isChecked()
        if self._plot_ready():
            c = self._plot_panel.controller
            spec, styles = c.spec, c.styles
            if spec is not None and 0 <= spec.current < len(styles):
                style = styles[spec.current]
                if style.right != on:
                    change = (spec.current, dataclasses.replace(style, right=on))
                    self._plot_panel.series_panel.styleEdited.emit(change)
        self._update_actions()

    def _set_chart_radio(self, action_id: str) -> None:
        self._plot_command(lambda c: c.set_chart(chart_for_radio(action_id)))

    def _cycle_chart(self) -> None:
        self._plot_command(
            lambda c: c.set_chart(
                cycled_chart(c.chart, line_ok=c.line_allowed(), scatter_ok=c.scatter_allowed())
            )
        )

    def _set_plot_part(self, part: Selector) -> None:
        if self._plot_ready():
            self._plot_panel.controller.set_part(part)
            self._registry.set_plot_part(part)
        self._update_actions()

    def _set_part_radio(self, action_id: str) -> None:
        self._set_plot_part(part_for_radio(action_id))

    def _cycle_part(self) -> None:
        spec = self._plot_panel.controller.spec
        if spec is not None:
            self._set_plot_part(
                cycled_part(Selector.ABS if spec.part == Selector.VALUE else spec.part)
            )

    def _step_bins(self, step: int) -> None:
        """More Bins / Fewer Bins: the next ``BIN_CHOICES`` entry, as the series panel's Bins
        box does (display only, no request)."""
        c = self._plot_panel.controller
        if self._plot_ready() and c.chart == "histogram":
            self._plot_panel.series_panel.binsEdited.emit(stepped_bins(c.bins, step))
        self._update_actions()

    def _export_plot(self, kind: Literal["png", "svg", "csv"]) -> None:
        if self._plot_ready():
            self._plot_panel.export(kind)

    def _add_dataset(self) -> None:
        if self._plot_ready():
            self._plot_panel.open_add_dataset()

    # ---- the plot panel's requests
    @guarded
    def _on_plot_notice(self, text: str) -> None:
        """A status-bar notice of the plot; an export's names its file with a button that shows
        it (4.6)."""
        path, self._exported = self._exported, None
        if path is None:
            self._status.show_notice(text)
            return
        self._last_export = path
        self._status.show_notice(text, action=self._show_export)

    @guarded
    def _on_exported(self, path: object) -> None:
        self._exported = str(path)

    @guarded
    def _reveal_export(self, _checked: bool = False) -> None:
        path = self._last_export
        if path:
            _open_url(QUrl.fromLocalFile(os.path.dirname(path)))

    @guarded
    def _on_show_data(self) -> None:
        self._choose_tab("data")

    @guarded
    def _on_restart_requested(self) -> None:
        self._restart_worker()

    @guarded
    def _on_plot_context_menu(self, pos: object) -> None:
        """Right-click, Menu or Shift+F10 on the plot: the registry's plot menu (4.5.4)."""
        self._plot_menu_open = True
        self._update_actions()
        menu: QMenu = self._registry.plot_context_menu(self)
        menu.aboutToHide.connect(self._menu_hiding)
        menu.popup(cast(QPoint, pos))

    # ---- Clear Plot Cache… (4.6, 7 #17)
    def _clear_plot_cache(self) -> None:
        """Ask the cache's size (I/O thread), then the question; Clear Cache clears it."""
        self._cache_step = "size"
        self._services.plot.cache_info()

    @guarded
    def _on_cache_info(self, info: object) -> None:
        """Clear Plot Cache…'s steps take only their own answers (Milestone 5b: the Settings
        dialog's size requests, cap evictions and folder moves answer here too, told apart by
        ``CacheInfo.op``; ``""`` is an answer of unknown op). A clear the dialog made empties
        the cache as the menu's does."""
        if not isinstance(info, CacheInfo):
            return
        if info.op == "set_root" and not self._cache_known:
            self._cache_known = True  # another folder: it may hold files
            self._update_actions_soon()
        step = self._cache_step
        if step is None or info.op not in ("", step):
            if info.op == "clear":  # the Settings dialog's Clear Cache…
                self._cache_known = False
                self._update_actions_soon()
            return
        self._cache_step = None
        if step == "size":
            self._ask_clear_cache(info)
        else:
            self._cache_known = False
            self._status.show_notice(_CACHE_CLEARED.format(size=fmt_bytes(info.freed)))
            self._update_actions_soon()

    def _ask_clear_cache(self, info: CacheInfo) -> None:
        """The non-modal question (``open()``, never ``exec()``)."""
        old = self._cache_box
        if old is not None and shiboken6.isValid(old):
            old.close()
        box = QMessageBox(self)
        box.setObjectName("clearPlotCacheDialog")
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(_CLEAR_CACHE_TITLE)
        box.setText(_CLEAR_CACHE_TITLE)
        box.setInformativeText(_CLEAR_CACHE_TEXT.format(size=fmt_bytes(info.nbytes)))
        clear = box.addButton(_CLEAR_CACHE_BUTTON, QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.finished.connect(functools.partial(self._on_clear_answer, box, clear))
        self._cache_box = box
        box.open()

    @guarded
    def _on_clear_answer(self, box: QMessageBox, clear: QWidget, _result: int = 0) -> None:
        if self._cache_box is box:
            self._cache_box = None
        if self._released or not shiboken6.isValid(box) or box.clickedButton() is not clear:
            return
        self._cache_step = "clear"
        self._services.plot.clear_cache()

    @guarded
    def _on_plot_failed(self, failed: object) -> None:
        if not isinstance(failed, PlotFailed) or failed.op != "cache" or self._cache_step is None:
            return
        self._cache_step = None
        self._status.show_notice(failed.error.user_message, severity="warning")

    @guarded
    def _on_plot_updated(self, update: object) -> None:
        if self._cache_known or not isinstance(update, PlotUpdate):
            return
        result = update.result
        if result is not None and result.cache_path is not None:
            self._cache_known = True  # a scan committed a file after the clear
            self._update_actions_soon()

    def _save_plot_layout(self) -> None:
        """The plot's layout keys (4.2.8), saved with the window's layout: the series panel's
        width and collapsed state while the Plot tab shows, the plot and grid heights while
        the grid is below the plot (the panel also writes them when a splitter moves)."""
        panel, settings = self._plot_panel, self._settings
        side = panel.side_splitter
        sizes = side.sizes()
        if side.isVisible() and len(sizes) == 2 and sizes[0] > 0:
            width = sizes[1] if sizes[1] > 0 else settings.series_panel()[0]
            settings.set_series_panel(width, sizes[1] == 0)
        if panel.data_below_shown() and panel.below_splitter.isVisible():
            below = panel.below_splitter.sizes()
            if len(below) == 2 and below[0] > 0 and below[1] > 0:
                settings.set_below_sizes(below[0], below[1])

    def _save_image_and_stats_layout(self) -> None:
        """The image and statistics layout keys (M5a 4.6), saved with the window's layout: the
        image controls' width and collapsed state while the Image tab shows, the grid and
        statistics pane heights while the pane is shown (both panels also write them when
        their splitter moves)."""
        settings = self._settings
        side = self._image_panel.side_splitter
        sizes = side.sizes()
        if side.isVisible() and len(sizes) == 2 and sizes[0] > 0:
            width = sizes[1] if sizes[1] > 0 else settings.image_controls()[0]
            with contextlib.suppress(ValueError, TypeError):
                settings.set_image_controls(width, sizes[1] == 0)
        grid = self._grid_panel
        if grid.stats_visible() and grid.stats_host().isVisible():
            heights = grid.stats_sizes()
            with contextlib.suppress(ValueError, TypeError):
                settings.set_stats_sizes(heights[0], heights[1])

    # ================================================================== the image (M5a 4.5 #6)
    def _image_shown(self) -> bool:
        """The Image tab shows the selected dataset's image."""
        return self._center.page() == "image" and _same_dataset(
            self._image_panel.current(), self._dataset
        )

    def _image_ready(self) -> bool:
        """The shown image's canvas draws something (phase building, ready or stopped)."""
        return (
            self._image_shown()
            and self._image_panel.canvas() is not None
            and self._image_panel.controller.phase in _IMAGE_ACTIVE
        )

    def _image_focused(self) -> bool:
        """The keyboard focus is on a part of the shown image, or its context menu is open."""
        return self._image_shown() and (
            self._image_panel.has_focus_within() or self._image_menu_open
        )

    def _image_stack_shown(self) -> bool:
        """The Image tab shows a stack (Previous / Next Slice and Play Slices act on it)."""
        shape = self._image_panel.controller.shape
        return self._image_shown() and shape is not None and shape.kind == "stack"

    def _zoom(self, factor: float) -> None:
        """Zoom In / Zoom Out: the shown image (1.25× about the centre), else the shown plot."""
        if self._image_ready():
            if factor >= 1.0:
                self._image_panel.zoom_in()
            else:
                self._image_panel.zoom_out()
            self._update_actions()
            return
        self._plot_command(lambda c: c.zoom(factor))

    def _reset_zoom(self) -> None:
        """Reset Zoom: the shown image fits the view, else the shown plot resets its ranges."""
        if self._image_ready():
            self._image_panel.reset_zoom()
            self._update_actions()
            return
        self._plot_command(lambda c: c.reset_ranges())

    def _image_command(self, command: Callable[[ImagePanel], object]) -> None:
        """Run an Image menu command on the shown image when it draws something, then bring the
        menus' checks and enablement up to date."""
        if self._image_ready():
            command(self._image_panel)
        self._sync_image_checks()
        self._update_actions()

    def _toggle_square_pixels(self) -> None:
        """Image > Square Pixels: square or stretched (per dataset, session only, 7 #18)."""
        on = self._registry.action("image.square_pixels").isChecked()
        self._image_command(lambda p: p.set_square(on))

    def _toggle_colorbar(self) -> None:
        """Image > Show Color Bar (the panel persists it, 4.6)."""
        on = self._registry.action("image.colorbar").isChecked()
        self._image_command(lambda p: p.set_colorbar(on))

    def _cycle_image_part(self) -> None:
        """Image > Cycle Complex Part: Magnitude → Phase → Real → Imaginary (complex images)."""
        info = self._image_panel.controller.info
        dti = info.dtype_info if info is not None else None
        if dti is not None and dti.is_complex:
            self._image_command(lambda p: p.cycle_complex())

    def _set_colormap_radio(self, action_id: str) -> None:
        name = colormap_for_radio(action_id)
        self._image_command(lambda p: p.set_colormap(name))

    def _set_contrast_radio(self, action_id: str) -> None:
        mode = contrast_for_radio(action_id)
        self._image_command(lambda p: p.set_contrast(mode))

    @guarded
    def _sync_image_checks(self, *_args: object) -> None:
        """The Image menu's radios and checks show the shown image's colormap, contrast mode,
        color bar and square pixels (6.1); they keep their last state while no image shows."""
        c = self._image_panel.controller
        if c.shape is None or self._released:
            return
        self._registry.set_image_colormap(c.colormap)
        self._registry.set_image_contrast(c.contrast)
        for action_id, on in (("image.colorbar", c.colorbar), ("image.square_pixels", c.square)):
            action = self._registry.action(action_id)
            if action.isChecked() != on:
                action.setChecked(on)

    def _show_pixel_in_data(self) -> None:
        """Image > Show Pixel in Data: the panel emits ``pixelPicked`` of its selected pixel."""
        if self._image_shown():
            self._image_panel.show_selected_in_data()

    @guarded
    def _on_pixel_picked(self, target: object) -> None:
        """Show Pixel in Data (the action, Return on the canvas, the image menu): the Data tab
        of the image's dataset with the pixel's cell current, the sliders at its plane. A grid
        that holds the dataset ready goes there at once (``GridPanel.show_point``); otherwise
        the cell is the grid's pending target, applied when it has opened (M5a 4.5 #6)."""
        file_id, path, index = cast(tuple[int, str, tuple[int, ...]], target)
        if not _same_dataset((file_id, path), self._dataset):
            return
        keyboard = self._image_panel.has_focus_within()
        point = tuple(int(i) for i in index)
        grid = self._grid_panel
        c = grid.controller
        spec = c.spec
        if (
            _same_dataset(grid.current(), (file_id, path))
            and c.phase == "ready"
            and spec is not None
            and len(point) == len(spec.shape)
        ):
            logical = None
            if spec.col_dim is not None and not any(col.member_path for col in c.columns):
                logical = point[spec.col_dim]
            if grid.show_point(point, logical):
                self._pending_point = None
                self._choose_tab("data")
                if keyboard:
                    self._focus_pane(_CENTER)
                return
        self._pending_point = (int(file_id), path, point, None)
        self._choose_tab("data")
        if keyboard:
            self._focus_pane(_CENTER)

    @guarded
    def _on_image_context_menu(self, pos: object) -> None:
        """Right-click, Menu or Shift+F10 on the image: the registry's image menu (M5a 6.2)."""
        self._image_menu_open = True
        self._update_actions()
        menu: QMenu = self._registry.image_context_menu(self)
        menu.aboutToHide.connect(self._menu_hiding)
        menu.popup(cast(QPoint, pos))

    # ================================================================== column statistics
    def _toggle_column_stats(self) -> None:
        """View > Show Column Statistics: the pane below the grid, persisted (M5a 4.6)."""
        on = self._registry.action("view.column_stats").isChecked()
        self._settings.set_stats_pane(on)
        self._grid_panel.set_stats_visible(on)
        self._sync_stats()
        self._update_actions()

    def _sync_stats_soon(self, *_args: object) -> None:
        if not self._stats_timer.isActive() and not self._released:
            self._stats_timer.start()

    @guarded
    def _sync_stats(self) -> None:
        """The statistics pane's activity and target: active while it is shown below the
        selected dataset's grid (the Data tab, or the grid below the plot); its target the
        grid's current column or selected columns (``stats_selection``), nothing for a grid
        that is not open (a hidden pane requests nothing, 7 #9)."""
        self._stats_timer.stop()
        if self._released:
            return
        on = self._settings.stats_pane() and self._data_shown()
        if on:
            grid = self._grid_panel
            current = grid.current()
            c = grid.controller
            if current is not None and c.phase == "ready":
                self._stats.set_target(current[0], c.stats_selection())
            else:
                self._stats.set_target(None, None)
        self._stats.set_active(on)

    @guarded
    def _on_stats_restart(self) -> None:
        """The pane's Restart Background Worker: restart it, then compute again (its columns
        wait for the worker to be ready, 3.5 E)."""
        self._restart_worker()
        self._stats.compute_again()

    # ================================================================== data export (5.3)
    def _export_worker_available(self) -> bool:
        try:
            return bool(self._services.export.worker_available())
        except Exception:
            log.exception("asking the export service for the worker failed")
            return False

    def _next_export_id(self) -> int:
        return next(self._export_ids)

    def _export_ready(self) -> bool:
        """``ActionContext.export_ready``: the selected dataset's grid is open (shown or held
        behind another tab), so an export can follow its orientation, slice and columns."""
        dataset = self._dataset
        grid = self._grid_panel
        c = grid.controller
        return (
            dataset is not None
            and _same_dataset(grid.current(), dataset)
            and c.phase in _EXPORT_PHASES
            and c.spec is not None
            and c.geometry is not None
            and c.info is not None
        )

    def _export_context(self) -> ExportContext | None:
        """The ``ExportContext`` of the selected dataset's grid (M5a 4.4.4), in O(runs +
        leaves): the grid's orientation and slice, its visible columns as logical runs sharing
        one spec for a matrix, Copy's header texts, row label and precisions, its selection
        and every open file. None when no grid is open for the selected dataset."""
        if not self._export_ready():
            return None
        grid = self._grid_panel
        current = grid.current()
        c = grid.controller
        info, spec, geometry = c.info, c.spec, c.geometry
        if current is None or info is None or spec is None or geometry is None:
            return None
        file_id = current[0]
        kind = _CONTEXT_KINDS.get(geometry.kind)
        if kind is None:
            return None
        rows = c.export_rows(0, c.rows.count)
        row_label = "row"
        scale = c.scales.get(spec.row_dim) if geometry.kind != "scalar" else None
        if scale is not None and not scale.phantom and scale.column is not None:
            row_label = display_text(scale.name)  # Copy with Headers' rule (M3 7 #4)
        open_paths: list[str] = []
        for fid, _name in self._model.files():
            if self._browse.file_info(fid) is None:
                continue
            path = self._browse.file_path(fid)
            if path:
                open_paths.append(os.path.abspath(path))
        try:
            return ExportContext(
                file_id=file_id,
                file_path=self._browse.file_path(file_id) or "",
                path=info.path,
                name=info.name,
                shape=info.shape,
                slice_spec=spec,
                kind=kind,
                columns=rows.columns,
                col_runs=rows.col_runs,
                ncols=sum(n for _start, n in rows.col_runs),
                hidden=c.layout.hidden_count,
                header_texts=rows.header_texts,
                row_label=row_label,
                precisions=rows.precisions,
                selection=c.export_selection(),
                open_paths=tuple(open_paths),
            )
        except (TypeError, ValueError):  # an inconsistent grid state: no dialog, logged
            log.exception("building the export context of %s failed", info.path)
            return None

    def _export_data(self, scope: ExportScope | None) -> None:
        """Data > Export Data… (also the grid menus and the copy banner's Export Selection…):
        the non-modal Export Data dialog on the grid's context, ``scope`` chosen when the
        dataset offers it. A dialog already open is replaced."""
        ctx = self._export_context()
        if ctx is None:
            return
        old = self.export_dialog()
        if old is not None:
            old.close()
        dialog = ExportDialog(
            ctx,
            self._settings,
            worker_available=self._export_worker_available(),
            next_id=self._next_export_id,
            is_target=self._services.export.is_target,
            parent=self,
        )
        me = weakref.ref(dialog)
        # direct: a refusal must reach the dialog before its emit returns (W3-C C3-3)
        dialog.exportRequested.connect(
            functools.partial(self._on_export_request, me, ctx.file_id),
            Qt.ConnectionType.DirectConnection,
        )
        dialog.restartWorkerRequested.connect(self._on_restart_requested)
        dialog.finished.connect(functools.partial(self._forget_export_dialog, me))
        if scope is not None and scope in dialog.scopes():
            dialog.set_scope(scope)
        self._export_dialog = dialog
        dialog.open()

    @guarded
    def _forget_export_dialog(self, dialog_ref: weakref.ref[ExportDialog], _result: int) -> None:
        """The dialog finished (it deletes itself): the window keeps no reference to it."""
        if self._export_dialog is dialog_ref():
            self._export_dialog = None
        # the dialog remembered its format, CSV options and folder: an open Settings follows
        self._notify_settings(
            (KEY_EXPORT_FORMAT, KEY_EXPORT_ROW_NUMBERS, KEY_EXPORT_HEADER, KEY_EXPORT_DIR)
        )
        self._update_actions_soon()

    @guarded
    def _on_grid_export(self, scope: object) -> None:
        """The copy banner's Export Selection… (``GridPanel.exportRequested(scope)``)."""
        if scope == "selection" or scope == "rows" or scope == "dataset":  # noqa: PLR1714
            self._export_data(scope)

    @guarded
    def _on_export_request(
        self, dialog_ref: weakref.ref[ExportDialog], file_id: int, request: object
    ) -> None:
        """The dialog's ``exportRequested``: start it in the export service; a refusal (another
        export of that target started first) goes back under the dialog's buttons."""
        req = cast(ExportRequest, request)
        try:
            export_id = self._services.export.start(file_id, req.spec, label=req.label)
        except ValueError as exc:
            dialog = dialog_ref()
            if dialog is not None and shiboken6.isValid(dialog):
                dialog.refuse(str(exc))
            return
        self._exports[export_id] = _Export(int(file_id), req.spec, req.label)
        self._update_actions_soon()

    @guarded
    def _on_export_finished(self, done: object) -> None:
        """5.3's done notice with the button that shows the file (a ``DataExportDone`` that
        arrives after a cancel lands here too: it finished first)."""
        if not isinstance(done, DataExportDone) or self._released:
            return
        self._exports.pop(done.export_id, None)
        text = _EXPORTED.format(
            rows=done.rows, file=_file_name(done.out_path), size=fmt_bytes(done.nbytes)
        )
        if done.warnings:
            text += _EXPORTED_MISSING
        self._exported = None  # a PNG notice waiting for its file is not this one
        self._last_export = done.out_path
        self._status.show_notice(text, action=self._show_export)

    @guarded
    def _on_export_failed(self, failed: object) -> None:
        """A cancelled export's notice, or the failure box of 5.3."""
        if not isinstance(failed, DataExportFailed) or self._released:
            return
        record = self._exports.pop(failed.export_id, None)
        if failed.cancelled:
            self._status.show_notice(_EXPORT_CANCELLED.format(file=_file_name(failed.out_path)))
            return
        self._show_export_failure(failed, record)

    def _show_export_failure(self, failed: DataExportFailed, record: _Export | None) -> None:
        """The non-modal warning box of a failed export (shown with ``open()``): the presented
        message (context ``"export"``, with this computer's raise bands), its hint and details,
        [Copy] [Close], and the presenter's raise offer, which starts the export again."""
        ceiling = errors.memory_ceiling_bytes()
        total = self._services.budget.total
        shown = ErrorPresenter.present(
            failed.error,
            context="export",
            raise_room=errors.raise_room(total, ceiling),
            raise_warn_room=errors.raise_warn_room(total, ceiling),
        )
        box = QMessageBox(self)
        box.setObjectName("exportFailedBox")
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setWindowTitle(_EXPORT_FAILED_TITLE.format(file=_file_name(failed.out_path)))
        box.setText(shown.message)
        if shown.hint:
            box.setInformativeText(shown.hint)
        if shown.details:
            box.setDetailedText(shown.details)
        amount = budget_raise(failed.error)
        offer = next((label for action, label in shown.actions if action == RAISE_BUDGET), None)
        raise_button = None
        if offer is not None and amount is not None and record is not None:
            raise_button = box.addButton(offer, QMessageBox.ButtonRole.AcceptRole)
        copy = box.addButton(_EXPORT_COPY, QMessageBox.ButtonRole.ActionRole)
        close = box.addButton(QMessageBox.StandardButton.Close)
        box.setDefaultButton(close)
        box.setEscapeButton(close)
        box.finished.connect(
            functools.partial(
                self._on_failure_answer,
                box,
                copy,
                raise_button,
                shown.copy_text,
                record,
                amount or 0,
            )
        )
        self._export_boxes.append(box)
        box.open()

    @guarded
    def _on_failure_answer(  # noqa: PLR0917  (bound with functools.partial)
        self,
        box: QMessageBox,
        copy: QWidget,
        raise_button: QWidget | None,
        copy_text: str,
        record: _Export | None,
        amount: int,
        _result: int = 0,
    ) -> None:
        if box in self._export_boxes:
            self._export_boxes.remove(box)
        if self._released or not shiboken6.isValid(box):
            return
        clicked: QWidget | None = box.clickedButton()
        if clicked is None:
            return
        if clicked is copy:
            self._clipboard(copy_text)
        elif raise_button is not None and clicked is raise_button and record is not None:
            self._start_raised(record, amount)

    def _start_raised(self, record: _Export, amount: int) -> None:
        """[Export with a temporary {size} raise]: the same export again (a new id and part
        file) carrying ``allow_temporary_budget``."""
        export_id = self._next_export_id()
        spec = dataclasses.replace(
            record.spec,
            export_id=export_id,
            part_path=part_path(record.spec.out_path, export_id, os.getpid()),
            allow_temporary_budget=max(0, int(amount)),
        )
        try:
            self._services.export.start(record.file_id, spec, label=record.label)
        except ValueError as exc:  # its target is being exported meanwhile
            self._status.show_notice(str(exc), severity="warning")
            return
        self._exports[export_id] = _Export(record.file_id, spec, record.label)

    def _close_export_dialog_of(self, file_id: int) -> None:
        """A closed or refreshed file closes the export dialog of its dataset."""
        dialog = self.export_dialog()
        if dialog is not None and dialog.context.file_id == file_id:
            dialog.close()
            self._export_dialog = None

    def _close_export_windows(self) -> None:
        """``release()``: the export dialog and the failure boxes close."""
        dialog = self.export_dialog()
        self._export_dialog = None
        if dialog is not None:
            dialog.close()
        boxes, self._export_boxes = self._export_boxes, []
        for box in boxes:
            if shiboken6.isValid(box):
                box.close()

    # ================================================================== whole-file search (5b)
    def _search_file(self) -> tuple[int, str] | None:
        """The search's ``file_of_selection`` (3.3 #1): ``(file_id, display name)`` of the
        selected row's file when it is open, else of the first open file; None with no file
        open."""
        ref = self._view.current_ref()
        file_id: int | None = None
        if ref is not None and self._browse.file_info(ref.file_id) is not None:
            file_id = ref.file_id
        if file_id is None:
            file_id = self._first_open_file()
        if file_id is None:
            return None
        return file_id, display_text(self._display_name(file_id))

    def _search_shown(self) -> bool:
        """The Search Results pane is shown in a shown sidebar."""
        return not self._search_pane.isHidden() and self._pane_visible(_SIDEBAR)

    def _remember_search_sizes(self) -> None:
        """``sidebar/search_sizes`` from the sidebar while the pane is shown."""
        if self._search_pane.isHidden() or not self._sidebar.isVisible():
            return
        sizes = self._sidebar.sizes()
        if len(sizes) == 2 and sizes[0] > 0 and sizes[1] > 0:
            with contextlib.suppress(ValueError, TypeError):
                self._settings.set_search_sizes(sizes[0], sizes[1])

    def _set_search_shown(self, on: bool, *, persist: bool = True, reveal: bool = True) -> None:
        """Show or hide the Search Results pane under the tree (``view.search_results``,
        ``sidebar/search_shown``); showing it restores the heights and, with ``reveal``, shows
        the sidebar too. Hiding keeps the results (the pane's own close button clears them,
        5.1); a pane that held the focus gives it to the tree."""
        pane = self._search_pane
        if on:
            if pane.isHidden():
                pane.show()
                tree_h, results_h = self._settings.search_sizes()
                self._sidebar.setSizes([tree_h, results_h])
            if reveal and not self._pane_visible(_SIDEBAR):
                self._set_pane_visible(_SIDEBAR, True)
        elif not pane.isHidden():
            self._remember_search_sizes()
            moved = self._holds_focus(pane)
            pane.hide()
            if moved and self._view.isVisible():
                self._view.setFocus(Qt.FocusReason.OtherFocusReason)
        action = self._registry.action("view.search_results")
        if action.isChecked() != on:
            action.setChecked(on)
        if persist:
            self._settings.set_search_shown(on)
        self._update_actions_soon()

    def _toggle_search_results(self) -> None:
        """View > Show Search Results."""
        if not self._released:
            self._set_search_shown(self._registry.action("view.search_results").isChecked())

    def _search_whole_file(self) -> None:
        """Edit > Search Whole File… (⇧⌘F, and the tree's context menu): the pane shows and
        searches for the tree filter's text, else its field takes the focus."""
        if self._released:
            return
        self._set_search_shown(True)
        text = self._tree_panel.filter_edit.text().strip()
        if text:
            self._search_pane.start(text)
        self._search_pane.focus_field()

    @guarded
    def _on_search_requested(self, text: str) -> None:
        """The tree filter's "Search whole file for “q”" (or Shift+Return in the filter)."""
        if self._released:
            return
        self._set_search_shown(True)
        self._search_pane.start(text)
        self._search_pane.focus_field()

    @guarded
    def _on_search_activated(self, target: object) -> None:
        """A result's Return or click (3.3 #8): select it in the tree, expanding and paging
        lazily; the focus stays in the results list."""
        file_id, path = cast(tuple[int, str], target)
        self._go((int(file_id), str(path)))

    @guarded
    def _on_search_closed(self) -> None:
        """The pane's close button (its results are cleared by the pane)."""
        self._set_search_shown(False)

    @guarded
    def _on_search_refresh_file(self, file_id: object) -> None:
        if isinstance(file_id, int):
            self._browse.refresh_file(file_id)

    @guarded
    def _on_search_close_file(self, file_id: object) -> None:
        if isinstance(file_id, int) and self._browse.file_info(file_id) is not None:
            self._browse.close_file(file_id)

    # ================================================================== command palette (5b)
    def _toggle_palette(self) -> None:
        """⌘K / Ctrl+K and the toolbar button: open the palette, or close it when open."""
        if self._released:
            return
        if self._palette.is_open():
            self._palette.close_palette()
        else:
            self._palette.open_palette()

    @guarded
    def _on_palette_navigate(self, target: object) -> None:
        """A loaded object picked in the palette (3.4 #5): go there and focus the tree."""
        file_id, path = cast(tuple[int, str], target)
        if not self._pane_visible(_SIDEBAR):
            self._set_pane_visible(_SIDEBAR, True)
        self._go((int(file_id), str(path)))
        if self._view.isVisible():
            self._view.setFocus(Qt.FocusReason.OtherFocusReason)

    # ================================================================== settings (5b 3.5)
    def _show_settings(self) -> None:
        """Edit > Settings… (⌘, ): the one non-modal dialog, shown with ``show()`` and raised
        (rule 7: never ``exec()``); a second ⌘, raises it."""
        if self._released:
            return
        dialog = self.settings_dialog()
        if dialog is None:
            dialog = SettingsDialog(self._applier, self._settings, self._icons, self)
            self._settings_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @guarded
    def _notify_settings(self, keys: tuple[str, ...], *_args: object) -> None:
        """Settings stored by a writer outside the dialog: an open dialog follows (3.5.1)."""
        if self._released:
            return
        for key in keys:
            self._applier.notify(key)

    @guarded
    def _notify_image_settings(self, *_args: object) -> None:
        """The image controls changed what the Image page shows: an open dialog follows."""
        if self._released:
            return
        for key in (KEY_IMAGE_COLORMAP, KEY_IMAGE_CONTRAST, KEY_IMAGE_COLORBAR):
            self._applier.notify(key)

    # -- SettingsTargets (4.4.3): what the Settings dialog changes live
    def set_budget_total(self, nbytes: int | None) -> None:
        """The memory budget's total on the UI thread (rule 73): ``None`` is automatic
        (``budget.default_total()``). The holders trim through their own listeners (block
        cache, chunk caches, the worker's ``SET_BUDGET``, the gauge)."""
        total = default_total() if nbytes is None else int(nbytes)
        self._services.budget.set_total(total)

    def budget_snapshot(self) -> BudgetSnapshot:
        return self._services.budget.snapshot()

    def memory_ceiling(self) -> int:
        return int(errors.memory_ceiling_bytes())

    def set_theme(self, pref: Preference) -> None:
        """The theme preference (the View menu's radios follow)."""
        self._theme.set_preference(pref)
        self._registry.set_theme_preference(pref)

    def set_number_format(self, fmt: NumberFormat) -> None:
        """Number formats: the grid formats again from what it read (no I/O), the statistics
        pane writes its texts again, the Data menu's radios follow. The caller stored it."""
        self._grid_panel.set_number_format(fmt)
        self._stats.set_number_format(fmt)
        self._registry.set_number_format(fmt)
        self._update_actions()

    def set_prefetch_screens(self, n: int) -> None:
        """The grid's prefetch margin in screens, applied to the live grid (3.5.4)."""
        self._set_grid_prefetch(int(n))

    def set_cache_cap(self, nbytes: int) -> None:
        """The plot cache's cap; a lower one evicts at once (3.5.3)."""
        self._services.plot.set_cache_cap(int(nbytes))

    def check_cache_dir(self, path: str) -> None:
        """Check a folder for the cache on the I/O thread (answered through the plot
        service's ``cacheDirChecked``, which reaches the applier)."""
        self._services.plot.check_cache_dir(path)

    def set_cache_dir(self, path: str | None) -> None:
        """Move the plot and statistics caches to ``path/pyramids`` (``None``: the default
        folder); the folder left becomes a former root of both (3.5.3). A start-time check
        still awaited is dropped: the user's choice wins."""
        self._start_cache = None
        self._start_cache_timer.stop()
        folder = self._services.paths.cache_dir if path is None else Path(path)
        self._set_cache_root(folder / CACHE_SUBDIR)

    def clear_cache(self) -> None:
        self._services.plot.clear_cache()

    def request_cache_size(self) -> None:
        self._services.plot.cache_info()

    def default_cache_dir(self) -> str:
        return str(self._services.paths.cache_dir)

    def _set_cache_root(self, root: Path) -> None:
        services = self._services
        services.plot.set_cache_root(root)
        services.stats.set_cache_root(root)

    # -- the start-time check of a stored cache folder (3.5.3)
    @guarded
    def _on_cache_dir_checked(self, check: object) -> None:
        """The answer of the start-time check: an accepted folder becomes the caches' root;
        one that failed gives the default folder for the session (the stored value is kept)
        with 5.3's notice. Answers of other checks (the dialog's) are not this one's."""
        stored = self._start_cache
        if stored is None or not isinstance(check, CacheDirCheck) or check.requested != stored:
            return
        if check.create_parents:
            return  # a user's check of the same text (the dialog's), not the start-time one
        self._start_cache = None
        self._start_cache_timer.stop()
        if check.ok:
            log.info("plot cache: the stored folder %s is used", check.path)
            self._set_cache_root(Path(check.path) / CACHE_SUBDIR)
            return
        log.warning("plot cache: the stored folder %r is not available: %s", stored, check.problem)
        self._cache_fallback(stored)

    @guarded
    def _on_start_cache_timeout(self) -> None:
        stored = self._start_cache
        if stored is None or self._released:
            return
        self._start_cache = None
        log.warning(
            "plot cache: no answer for the stored folder %r within %d ms (a slow or hung "
            "volume); the default folder is used",
            stored,
            CACHE_CHECK_TIMEOUT_MS,
        )
        self._cache_fallback(stored)

    def _cache_fallback(self, stored: str) -> None:
        """The default folder for this session, the stored value kept, and 5.3's notice."""
        self._set_cache_root(self._services.paths.cache_dir / CACHE_SUBDIR)
        self._status.show_notice(
            CACHE_FALLBACK_TEXT.format(path=display_text(stored)), severity="warning"
        )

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
        self._applier.notify(KEY_THEME)

    def _set_theme(self, pref: Preference) -> None:
        """View > Theme's radios: as the Settings dialog's General page, which follows."""
        self.set_theme(pref)
        self._applier.notify(KEY_THEME)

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
            dialog = AboutDialog(
                self._services.paths,
                library_versions(),
                self,
                open_url=_open_url,
                licenses_dir=runtime.licenses_dir(),  # Milestone 6 4.5.5: frozen apps only
            )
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
            if self._center.page() == "plot":  # the Plot tab: the plot itself (M4 4.5.5)
                view = self._plot_panel.view
                if view is not None and view.isVisible():
                    view.setFocus(Qt.FocusReason.ShortcutFocusReason)
                    return
            if self._center.page() == "image":  # the Image tab: the canvas (M5a 5.4)
                canvas = self._image_panel.canvas()
                if canvas is not None and canvas.isVisible():
                    canvas.setFocus(Qt.FocusReason.ShortcutFocusReason)
                    return
            grid = self._grid_panel.grid
            if self._data_tab_shown() and self._grid_ready() and grid.isVisible():
                grid.focus_cells()  # the Data tab: the grid's cells (M3 4.7)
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
        if not self._runtime_scheduled:
            # pyqtgraph is imported on its helper thread once the window has painted (M4 4.4.1,
            # 7 #18): start-up is unchanged and the first Plot does not stall.
            self._runtime_scheduled = True
            QTimer.singleShot(0, self, self._start_plot_runtime)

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

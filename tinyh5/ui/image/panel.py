"""``ImagePanel``: the center's "image" page, one dataset's image (Milestone 5a contract 4.4.3,
5.1, 5.4, 3.3).

Top to bottom, as the plot's page [M4 4.4.11]:

* the **open-time banner box**: ``ImageOpened.warnings`` (a virtual dataset with missing
  sources, the M3 text verbatim with [Show Sources]; conversion notes), so they never move the
  image later;
* a horizontal splitter of the **image area** (the :class:`~tinyh5.ui.image.canvas.ImageCanvas`,
  or the loading skeleton until :attr:`PlotRuntime.ready`, or one of the states of 5.1, with the
  "Approximate" chip at its top right, outside the scene) and the
  :class:`~tinyh5.ui.image.controls.ImageControls` (width and collapsed state
  ``image/controls_*``);
* the **late banner strip** (a stopped overview, a crash, the worker gone, pixels that could not
  be read, a held raise, a failed PNG export): below the image, never over it;
* the readout ``imageReadout`` and the status line ``imageStatus``.

**What a dataset shows** (:meth:`ImagePanel.show_dataset`): the panel asks for the dataset's
``NodeInfo`` through ``BrowsePort.inspect`` (as ``PlotPanel`` does; the loading state
meanwhile), derives its :class:`~tinyh5.services.image_types.ImageShape` with ``image_shape``
(a text is 5.1's empty state with Show Data) and opens it in its
:class:`~tinyh5.ui.image.controller.ImageController` with the session's saved state of the
dataset (:class:`~tinyh5.ui.image.model.ImageState`, 32 entries, keyed by file, file generation
and path).

**pyqtgraph** is imported only inside functions here, after the window's ``PlotRuntime`` is
ready (rule 48): the canvas is built at the first show after ``ready``; until then the image area
shows the loading skeleton, and when the import failed it shows "Cannot show images".

**Wiring.** Controller → canvas: ``layersChanged`` hands the overview and detail layers to the
canvas, ``openedChanged`` sizes it (a new dataset or plane size fits the view; the saved view
rectangle comes back), ``settingsChanged`` sets the lookup table, color bar and square pixels,
``levelsChanged`` the color bar's texts. Canvas → controller: ``rangeChanged`` with the canvas'
device target (``on_view``), ``pixelHovered`` / ``pixelClicked`` (``hover`` / ``select``),
PgUp / PgDown (the slice bar), Return (Show Pixel in Data: ``pixelPicked((file_id, path,
index))``) and the image menu (``contextMenuRequested(QPoint)``). Every frame is recorded in
:attr:`ImagePanel.paint_trace` as an ``"image"`` entry.

**PNG export** (5.1): Export Image as PNG… renders the canvas at 2× on the UI thread
(``canvas.render_png``) and writes it on ``tinyh5-export`` (M4's PNG path, through a part file);
the notice "Exported '{file}' ({size})." goes to ``noticeRequested`` with ``exportFinished(path)``;
a failure shows the late banner "Could not export '{file}': {strerror}." [Retry] [Details] [Copy].

Additions to contract 4.4.3: the keyword ``theme`` (the window's ``ThemeManager``: the states'
skeleton, the canvas' colours and theme switches, as ``PlotPanel`` takes it); signals
``showSummaryRequested()`` (Show Sources) and ``referenceActivated((file_id, path, None))`` (the
error state's Go to Enclosing Group); attributes ``states``, ``state``, ``controls``, ``chip``,
``readout``, ``status``, ``late_strip``, ``open_box``; methods :meth:`readout_text`,
:meth:`status_text`, :meth:`banner_texts`, :meth:`late_banner`, :meth:`export_to`.

Everything here runs on the UI thread; the panel never touches HDF5 or a file (rule 60).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import os
import posixpath
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, cast

import shiboken6
from PySide6.QtCore import QEvent, QObject, QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.util import fmt_bytes
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.gridgeom import SliceSpec
from tinyh5.services.image_types import ImageShape, image_shape
from tinyh5.ui import errors
from tinyh5.ui.errors import ErrorPresenter, Presentation, budget_raise, guarded
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.image.colormaps import lut
from tinyh5.ui.image.controller import (
    ACTION_COPY,
    ACTION_DETAILS,
    ACTION_RESTART_WORKER,
    BANNER_ORDER,
    BANNER_RAISE_HELD,
    ImageBanner,
    ImageController,
    ImagePortLike,
)
from tinyh5.ui.image.controls import ImageControls
from tinyh5.ui.image.model import (
    COLORMAP_NAMES,
    CONTRAST_MODES,
    ColormapName,
    ContrastMode,
    ImageState,
    ImageViewState,
)
from tinyh5.ui.plot.picker import PART_TEXTS
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.banner import Banner, Severity
from tinyh5.ui.widgets.states import EmptyState, LoadingState, StatePage, StatePane
from tinyh5.ui.widgets.valuepopup import ValuePopup

if TYPE_CHECKING:
    from tinyh5.services.ports import BrowsePort
    from tinyh5.services.settings import Settings
    from tinyh5.ui.image.canvas import ImageCanvas
    from tinyh5.ui.theme.icons import IconSet
    from tinyh5.ui.theme.manager import ThemeManager
    from tinyh5.ui.theme.tokens import Palette

__all__ = [
    "APPROXIMATE_NAME",
    "APPROXIMATE_TEXT",
    "CANNOT_MESSAGE",
    "CANNOT_TITLE",
    "DIALOG_FILTER",
    "DIALOG_TITLE",
    "EMPTY_TITLE",
    "FILE_NOT_OPEN_TEXT",
    "IMAGE_INFO_VIEW",
    "NOT_IMAGE_TEXT",
    "SHOW_DATA_TEXT",
    "ImagePanel",
    "export_failed_text",
    "exported_text",
]

log = logging.getLogger(__name__)

# Exact strings of contract 5.1.
CANNOT_TITLE: Final = "Cannot show images"
CANNOT_MESSAGE: Final = "The plotting library could not be loaded."
EMPTY_TITLE: Final = "Cannot show this image"
SHOW_DATA_TEXT: Final = "Show Data"
APPROXIMATE_TEXT: Final = "Approximate"
APPROXIMATE_NAME: Final = "Approximate image"
DIALOG_TITLE: Final = "Export Image as PNG"
DIALOG_FILTER: Final = "PNG image, 2× (*.png)"
#: The empty state of a dataset that is no image at all (the tab is hidden for those; a stale
#: selection can still reach the page).
NOT_IMAGE_TEXT: Final = (
    "Images need numbers in a 2-D dataset of at least 64 × 64 values, or a dataset marked as an "
    "image (CLASS=IMAGE)."
)
#: The error state of a dataset whose file is not open (the window never shows one; nothing
#: would answer its description).
FILE_NOT_OPEN_TEXT: Final = "The file of this dataset is not open."
#: The view of the panel's ``BrowsePort.inspect`` requests (4.4.3).
IMAGE_INFO_VIEW: Final = ("image-info", 0)

_EXPORT: Final = "export"
_EXPORT_RETRY: Final = "export_retry"
_EXPORT_DETAILS: Final = "export_details"
_EXPORT_COPY: Final = "export_copy"
_SHOW_SOURCES: Final = "show_sources"
_CHIP_MARGIN: Final = Space.S1
_CHIP_QSS: Final = (
    "QLabel#imageApproximate { background: $window; color: $secondary_text; "
    "border: 1px solid $border; border-radius: 4px; padding: 1px 6px; }"
)
#: The phases in which the canvas shows the image (or the previous plane while one loads).
_SHOWN: Final = frozenset({"building", "ready", "stopped"})


def exported_text(file: str, size: int | None) -> str:
    """M4 4.6's export notice: "Exported '{file}' ({size})." (no size when unknown)."""
    if size is None:
        return f"Exported '{file}'."
    return f"Exported '{file}' ({fmt_bytes(size)})."


def export_failed_text(file: str, strerror: str) -> str:
    """M4 4.6's failed export: "Could not export '{file}': {strerror}."."""
    return f"Could not export '{file}': {strerror.rstrip('.')}."


def _with_allowance(error: ErrorInfo, allowance: int) -> ErrorInfo:
    """``error`` of a request sent with a temporary raise of ``allowance`` bytes, with the
    raise that lets it through as ``required_raise`` (core counts the allowance as free
    memory, so ``needed - available`` is only the gap above it; as ``PlotPanel``)."""
    import dataclasses  # noqa: PLC0415  (rarely needed)

    if allowance <= 0 or error.kind != "BudgetExceededError":
        return error
    if error.get("required_raise") is not None:
        return error
    needed, available = error.get("needed"), error.get("available")
    if not isinstance(needed, int) or not isinstance(available, int) or needed <= available:
        return error
    extra = (*error.extra, ("required_raise", allowance + needed - available))
    return dataclasses.replace(error, extra=extra)


def _call_alive(ref: weakref.ref[ImagePanel], method: str, *args: object) -> None:
    """Call ``method`` of the panel ``ref`` names while it is alive (the export's helper thread
    answers after the panel may have been deleted)."""
    panel = ref()
    if panel is None or not shiboken6.isValid(panel):
        return
    getattr(panel, method)(*args)


# =================================================================================== ImagePanel
class ImagePanel(QWidget):
    """The Image tab's page (objectName ``imagePanel``; contract 4.4.3). UI thread."""

    showDataRequested = Signal()  # noqa: N815  the empty state's Show Data
    pixelPicked = Signal(object)  # noqa: N815  (file_id, path, index tuple): Show Pixel in Data
    contextMenuRequested = Signal(object)  # noqa: N815  global QPoint
    restartWorkerRequested = Signal()  # noqa: N815
    noticeRequested = Signal(str)  # noqa: N815  status-bar notices (exports)
    exportFinished = Signal(str)  # noqa: N815  the written PNG's path
    showSummaryRequested = Signal()  # noqa: N815  Show Sources of the VDS banner
    referenceActivated = Signal(object)  # noqa: N815  (file_id, path, None)

    def __init__(  # noqa: PLR0917  (the signature is contract 4.4.3's)
        self,
        port: ImagePortLike,
        browse: BrowsePort,
        budget: MemoryBudget,
        settings: Settings,
        runtime: PlotRuntime,
        icons: IconSet,
        parent: QWidget | None = None,
        *,
        theme: ThemeManager,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("imagePanel")
        self.setAccessibleName("Image")
        self._port = port
        self._browse = browse
        self._budget = budget
        self._settings = settings
        self._runtime = runtime
        self._icons = icons
        self._theme = theme
        self._plot_theme = PlotTheme.from_tokens(theme.tokens, dark=self._dark())

        self._current: tuple[int, str] | None = None
        self._file_gens: dict[int, int] = {}
        self._info_token: int | None = None
        self._inspect_error: ErrorInfo | None = None
        self._runtime_error: str | None = runtime.error if not runtime.is_ready else None
        self._page_key: tuple[object, ...] | None = None
        self._sized: tuple[object, ...] | None = None
        self._worker_retry = False
        self._dismissed: set[str] = set()
        self._sizes: dict[str, int] = {}
        self._export_error: tuple[str, str, str] | None = None  # message, details, path
        self._export_dialog: QFileDialog | None = None
        self._side_applied = False
        self._canvas: ImageCanvas | None = None
        self._spec: ImageViewState | None = None  # a state to open the next image with

        #: One image's state and requests.
        self.controller = ImageController(port, budget, settings, self)
        #: Saved per-dataset image states (session only).
        self.states = ImageState(budget)
        #: The image's frames (the window registers it with the watchdog and the overlay).
        self.paint_trace = PaintTrace()

        # -- open-time banners ------------------------------------------------------------
        self.open_box = QWidget(self)
        self.open_box.setObjectName("imageOpenBanners")
        self._open_layout = QVBoxLayout(self.open_box)
        self._open_layout.setContentsMargins(0, 0, 0, 0)
        self._open_layout.setSpacing(0)
        self.open_box.hide()

        # -- the image area: states over the canvas host, the chip on top ---------------------
        self.image_area = QWidget(self)
        self.image_area.setObjectName("imageArea")
        self._canvas_host = StatePane()
        self._canvas_host.setObjectName("imageCanvasHost")
        self._canvas_layout = QVBoxLayout(self._canvas_host)
        self._canvas_layout.setContentsMargins(0, 0, 0, 0)
        self._canvas_layout.setSpacing(0)
        self._empty_action = QAction(SHOW_DATA_TEXT, self)
        self._empty_action.triggered.connect(self._on_empty_action)
        self.empty_state = EmptyState(
            "info", EMPTY_TITLE, "", icons=icons, action=self._empty_action
        )
        self.empty_state.setObjectName("imageEmptyState")
        self.state = StatePage(
            self._canvas_host,
            icons=icons,
            theme=theme,
            empty=self.empty_state,
            loading=LoadingState(theme=theme),
            parent=self.image_area,
        )
        self.state.setObjectName("imageStates")
        area = QVBoxLayout(self.image_area)
        area.setContentsMargins(0, 0, 0, 0)
        area.setSpacing(0)
        area.addWidget(self.state, 1)
        self.chip = QLabel(APPROXIMATE_TEXT, self.image_area)
        self.chip.setObjectName("imageApproximate")
        self.chip.setAccessibleName(APPROXIMATE_NAME)
        self.chip.setTextFormat(Qt.TextFormat.PlainText)
        self.chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chip.hide()
        theme.register_qss(self.chip, _CHIP_QSS)
        self.image_area.installEventFilter(self)

        # -- controls and the splitter --------------------------------------------------------
        self.controls = ImageControls(theme)
        self.side_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.side_splitter.setObjectName("imageSideSplitter")
        self.side_splitter.setChildrenCollapsible(True)
        self.side_splitter.addWidget(self.image_area)
        self.side_splitter.addWidget(self.controls)
        self.side_splitter.setCollapsible(0, False)
        self.side_splitter.setStretchFactor(0, 1)
        self.side_splitter.setStretchFactor(1, 0)

        # -- late banners, readout, status ----------------------------------------------------
        self.late_strip = QWidget(self)
        self.late_strip.setObjectName("imageLateBanners")
        self._late_layout = QVBoxLayout(self.late_strip)
        self._late_layout.setContentsMargins(0, 0, 0, 0)
        self._late_layout.setSpacing(0)
        self.late_strip.hide()
        self._late: dict[str, tuple[Banner, tuple[object, ...]]] = {}
        self.readout = QLabel(self)
        self.readout.setObjectName("imageReadout")  # no accessible name: its text is read
        self.status = QLabel(self)
        self.status.setObjectName("imageStatus")
        self.status.setAccessibleName("Image status")
        self.status.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        for label in (self.readout, self.status):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            label.setContentsMargins(Space.S1, 0, Space.S1, 0)
            label.setFixedHeight(label.fontMetrics().height() + Space.HALF * 2)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        #: Details of a banner (an error's text).
        self.popup = ValuePopup(
            theme,
            fallback_data_font(),
            self,
            object_name="imageDetailsPopup",
            accessible_name="Details",
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.open_box)
        layout.addWidget(self.side_splitter, 1)
        layout.addWidget(self.late_strip)
        layout.addWidget(self.readout)
        layout.addWidget(self.status)

        # -- wiring ---------------------------------------------------------------------------
        c = self.controller
        c.phaseChanged.connect(self._on_phase)
        c.layersChanged.connect(self._on_layers)
        c.levelsChanged.connect(self._on_levels)
        c.statusChanged.connect(self._on_status)
        c.readoutChanged.connect(self._on_readout)
        c.noticeRequested.connect(self.noticeRequested)
        c.bannerChanged.connect(self._on_banner)
        c.settingsChanged.connect(self._on_settings)
        c.openedChanged.connect(self._on_opened)
        c.planeShown.connect(self.controls.slice_shown)
        ct = self.controls
        ct.colormapChosen.connect(self._on_colormap_chosen)
        ct.contrastChosen.connect(self._on_contrast_chosen)
        ct.colorbarToggled.connect(self.set_colorbar)
        ct.partChosen.connect(self._on_part_chosen)
        ct.indexChanged.connect(self._on_index_chosen)
        ct.dimsChanged.connect(self._on_dims_chosen)
        self.state.actionTriggered.connect(self._on_error_action)
        self.side_splitter.splitterMoved.connect(self._on_side_moved)
        runtime.ready.connect(self._on_runtime_ready)
        runtime.failed.connect(self._on_runtime_failed)
        theme.changed.connect(self._on_theme)
        for name, slot in (
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_refreshed),
            ("fileStateChanged", self._on_file_state),
            ("inspected", self._on_inspected),
            ("requestFailed", self._on_request_failed),
            ("workerStateChanged", self._on_worker_state),
        ):
            signal = getattr(browse, name, None)
            if signal is not None:
                signal.connect(slot)
        self._update_page()
        self._update_labels()

    # =============================================================================== API
    def show_dataset(self, file_id: int, path: str, *, spec: Any = None) -> None:
        """Show the dataset ``path`` of ``file_id`` as an image: its ``NodeInfo`` through
        ``browse.inspect`` (loading meanwhile), then its plane with the session's saved state
        (``spec``: an :class:`ImageViewState` to use instead). Showing the dataset already shown
        keeps its image (one in the error state is tried again)."""
        file_id = int(file_id)
        key = (file_id, normalize_path(path))
        c = self.controller
        if self._current == key and (c.phase != "idle" or self._info_token is not None):
            if c.phase == "error" and self._inspect_error is None:
                c.retry()
            return
        self._leave(save=True)
        self._current = key
        self._ensure_canvas()
        if self._canvas is not None:
            self._canvas.set_dataset(self._dataset_name())
        self._spec = spec if isinstance(spec, ImageViewState) else None
        if self._browse.file_info(file_id) is None:  # not an open file: nothing will answer
            self._inspect_error = plain_error("FileClosedError", FILE_NOT_OPEN_TEXT)
        else:
            self._inspect(file_id, key[1])
        self._update_page()
        self._update_labels()

    def clear(self) -> None:
        """Leave the dataset: its image state is kept in :attr:`states`, the controller closes
        (requests and builds cancelled, the overview dropped, every lease released)."""
        self._leave(save=True)

    def current(self) -> tuple[int, str] | None:
        """``(file_id, path)`` of the dataset shown, or None."""
        return self._current

    def set_square(self, on: bool) -> None:
        """Image > Square Pixels."""
        self.controller.set_square(on)

    def canvas(self) -> ImageCanvas | None:
        """The canvas (built after ``PlotRuntime.ready``)."""
        return self._canvas

    def zoom_in(self) -> None:
        if self._canvas is not None and self._ready():
            self._canvas.zoom(_KEY_ZOOM)

    def zoom_out(self) -> None:
        if self._canvas is not None and self._ready():
            self._canvas.zoom(1.0 / _KEY_ZOOM)

    def reset_zoom(self) -> None:
        """Fit the whole image (Reset Zoom)."""
        if self._canvas is not None and self._ready():
            self._canvas.fit()

    def actual_pixels(self) -> None:
        if self._canvas is not None and self._ready():
            self._canvas.actual_pixels()

    def cycle_colormap(self) -> None:
        """Viridis → Magma → Gray → Blue–White–Red → Viridis."""
        order = COLORMAP_NAMES
        current = self.controller.colormap
        self.set_colormap(order[(order.index(current) + 1) % len(order)])

    def set_colormap(self, name: ColormapName) -> None:
        if self.controller.rgb or self.controller.shape is None:
            return
        self.controller.set_colormap(name)

    def cycle_contrast(self) -> None:
        """Auto → Min to Max → Visible Area → Custom (the levels shown now) → Auto."""
        order = CONTRAST_MODES
        current = self.controller.contrast
        self.set_contrast(order[(order.index(current) + 1) % len(order)])

    def set_contrast(self, mode: ContrastMode) -> None:
        """Choose a contrast mode (Custom keeps the levels shown until Low and High are typed)."""
        if self.controller.rgb or self.controller.shape is None:
            return
        with contextlib.suppress(ValueError):
            self.controller.set_contrast(mode)
            self.controls.set_error(None)

    def fit_contrast_visible(self) -> None:
        if self.controller.rgb or self.controller.shape is None:
            return
        self.controller.fit_contrast_visible()
        self.controls.set_error(None)

    def set_colorbar(self, on: bool) -> None:
        self.controller.set_colorbar(on)

    def cycle_complex(self) -> None:
        """Magnitude → Phase → Real Part → Imaginary Part → Magnitude (complex images)."""
        order = [part for part, _text in PART_TEXTS]
        current = self.controller.part
        nxt = order[(order.index(current) + 1) % len(order)] if current in order else order[0]
        self.controller.set_part(nxt)

    def step_slice(self, delta: int) -> None:
        """Previous / Next Slice of a stack."""
        bar = self.controls.slice_bar
        if bar is not None:
            bar.step(int(delta))

    def play(self, on: bool) -> None:
        """Play Slices of a stack."""
        bar = self.controls.slice_bar
        if bar is not None:
            bar.play(bool(on))

    def show_selected_in_data(self) -> bool:
        """Show Pixel in Data: ``pixelPicked((file_id, path, index))`` of the selected pixel;
        False when none is selected."""
        index = self.controller.selected_index()
        current = self._current
        if index is None or current is None:
            return False
        self.pixelPicked.emit((current[0], current[1], index))
        return True

    def export_png(self) -> None:
        """Export Image as PNG…: the non-modal save dialog of 5.1 (``open()``), then
        :meth:`export_to`."""
        canvas, current = self._canvas, self._current
        if canvas is None or current is None or not self._ready():
            return
        from tinyh5.ui.plot import export as ex  # noqa: PLC0415  (R13: after PlotRuntime.ready)

        old = self._export_dialog
        if old is not None and shiboken6.isValid(old):
            old.close()
        directory = self._settings.export_dir() or QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        dialog = QFileDialog(self, DIALOG_TITLE)
        dialog.setObjectName("imageExportPNG")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setFileMode(QFileDialog.FileMode.AnyFile)
        dialog.setNameFilter(DIALOG_FILTER)
        dialog.setDefaultSuffix("png")
        if directory:
            dialog.setDirectory(directory)
        dialog.selectFile(ex.default_name(current[1], "", "png"))
        dialog.fileSelected.connect(self.export_to)
        self._export_dialog = dialog
        dialog.open()

    def export_to(self, path: str) -> None:
        """Render the canvas at 2× now and write it to ``path`` on ``tinyh5-export``; the folder
        becomes ``plot/export_dir``."""
        canvas = self._canvas
        if canvas is None or not self._ready():
            return
        from tinyh5.ui.image.canvas import render_png  # noqa: PLC0415  (R13: after ready)
        from tinyh5.ui.plot import export as ex  # noqa: PLC0415  (R13: after ready)

        path = str(path)
        with contextlib.suppress(ValueError, TypeError):
            self._settings.set_export_dir(os.path.dirname(path))
        self._set_export_banner(None)
        image = render_png(canvas)
        me = weakref.ref(self)
        sized = functools.partial(_call_alive, me, "_on_sized", path)
        done = functools.partial(_call_alive, me, "_on_written", path)
        ex.encode_png(image, path, done, sized=sized)

    def copy_readout(self) -> str | None:
        """Copy ``row\\tcolumn\\tvalue`` of the selected pixel to the clipboard and return it;
        None when no pixel is selected."""
        text = self.controller.copy_text()
        if text is None:
            return None
        self._copy(text)
        return text

    def has_focus_within(self) -> bool:
        """The keyboard focus is on a part of the Image tab."""
        focus = QApplication.focusWidget()
        return focus is not None and (focus is self or self.isAncestorOf(focus))

    def tab_order(self) -> list[QWidget]:
        """The tab's focusable widgets in focus order (5.4): the canvas, the controls (colormap,
        contrast, Low, High, color bar, part, slice bar), the banners' buttons."""
        out: list[QWidget] = []
        if self._canvas is not None:
            out.append(self._canvas)
        out.extend(self.controls.tab_order())
        for kind in (*BANNER_ORDER, _EXPORT):
            entry = self._late.get(kind)
            if entry is not None:
                out.extend(
                    w
                    for w in entry[0].findChildren(QWidget)
                    if w.focusPolicy().value & Qt.FocusPolicy.TabFocus.value
                )
        return out

    def release(self) -> None:
        """Close the image and give back what the panel holds: the controller's leases and the
        saved states (``MainWindow.release()``)."""
        self._leave(save=False)
        self.controller.release()
        self.states.release()
        self._file_gens.clear()
        dialog, self._export_dialog = self._export_dialog, None
        if dialog is not None and shiboken6.isValid(dialog):
            dialog.close()
        self._set_export_banner(None)

    # -- additions the window and the tests use -------------------------------------------------
    def readout_text(self) -> str:
        return self.readout.text()

    def status_text(self) -> str:
        return self.status.text()

    def banner_texts(self) -> list[str]:
        """The banners' messages: the open-time box, then the late strip, top to bottom."""
        out: list[str] = []
        for i in range(self._open_layout.count()):
            widget = self._open_layout.itemAt(i).widget()
            if isinstance(widget, Banner):
                out.append(widget.message())
        out.extend(self._late[k][0].message() for k in (*BANNER_ORDER, _EXPORT) if k in self._late)
        return out

    def late_banner(self, kind: str) -> Banner | None:
        """The late strip's banner of ``kind`` (a ``BANNER_*`` kind or ``"export"``)."""
        entry = self._late.get(kind)
        return None if entry is None else entry[0]

    # =============================================================================== leaving
    def _leave(self, *, save: bool) -> None:
        state = self.controller.close()
        current = self._current
        if save and current is not None and state is not None:
            file_id, path = current
            self.states.put((file_id, self._file_gens.get(file_id, 0), path), state)
        if self._info_token is not None:
            self._browse.bump(IMAGE_INFO_VIEW)  # its answer is dropped
        self._info_token = None
        self._current = None
        self._inspect_error = None
        self._spec = None
        self._sized = None
        self._worker_retry = False
        self._dismissed.clear()
        self._clear_open_banners()
        self.popup.close()
        self.controls.set_slices(None)
        self.controls.set_error(None)
        canvas = self._canvas
        if canvas is not None:
            canvas.set_overview(None)
            canvas.set_detail(None)
            canvas.set_selected(None)
            canvas.set_backdrop(None)
            canvas.set_dataset("")
        self._page_key = None
        self._update_page()
        self._update_labels()

    # =============================================================================== the canvas
    def _dark(self) -> bool:
        return self._theme.current == "dark"

    def _ready(self) -> bool:
        return self.controller.phase in _SHOWN

    def _ensure_canvas(self) -> None:
        """Build the canvas once pyqtgraph is ready (rule 48: imported here, inside a function,
        only after ``PlotRuntime.ready``)."""
        if self._canvas is not None or not self._runtime.is_ready:
            return
        from tinyh5.ui.image.canvas import ImageCanvas  # noqa: PLC0415  (R13: after ready)

        canvas = ImageCanvas(self._plot_theme, self._canvas_host)
        self._canvas_layout.addWidget(canvas)
        canvas.set_paint_trace(self.paint_trace)
        canvas.rangeChanged.connect(self._on_range)
        canvas.pixelHovered.connect(self._on_hover)
        canvas.pixelClicked.connect(self._on_click)
        canvas.sliceStepRequested.connect(self._on_slice_step)
        canvas.showInDataRequested.connect(self.show_selected_in_data)
        canvas.contextMenuRequested.connect(self.contextMenuRequested)
        self._canvas = canvas
        self._chain_focus()
        self._full_sync()

    def _full_sync(self) -> None:
        """Push everything the controller holds into the canvas."""
        if self._canvas is None:
            return
        self._sized = None
        if self.controller.opened is not None:
            self._on_opened()
        self._on_settings()
        self._on_layers()
        self._update_backdrop()

    def _dataset_name(self) -> str:
        current = self._current
        if current is None:
            return ""
        return display_text(posixpath.basename(current[1].rstrip("/")) or "/")

    def _chain_focus(self) -> None:
        for a, b in itertools.pairwise(self.tab_order()):
            QWidget.setTabOrder(a, b)

    def _update_backdrop(self) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        building = self.controller.approximate
        canvas.set_backdrop(QColor(self._theme.tokens.skeleton) if building else None)

    # =============================================================================== pages
    def _update_page(self) -> None:
        """Show the image, the loading skeleton or the state of 5.1 the image is in."""
        c = self.controller
        phase = c.phase
        if self._current is None:
            key: tuple[object, ...] = ("content",)
        elif self._runtime_error is not None:
            key = ("cannot", self._runtime_error)
        elif self._inspect_error is not None:
            key = ("error", self._inspect_error)
        elif phase == "error" and c.error is not None:
            key = ("error", c.error)
        elif phase == "empty":
            key = ("empty", c.empty_reason or NOT_IMAGE_TEXT)
        elif self._canvas is not None and (
            phase in _SHOWN or (phase == "loading" and c.overview is not None)
        ):
            key = ("content",)
        else:
            key = ("loading",)
        if key != self._page_key:
            self._page_key = key
            kind = key[0]
            if kind == "content":
                self.state.show_content()
            elif kind == "loading":
                self.state.show_loading()
            elif kind == "cannot":
                self.state.show_error(self._cannot_presentation(str(key[1])))
            elif kind == "error":
                self.state.show_error(self._presentation(cast("ErrorInfo", key[1])))
            else:
                self.empty_state.set_text(EMPTY_TITLE, str(key[1]))
                self.state.show_empty()
        self._update_chip()
        self._update_backdrop()

    def _cannot_presentation(self, detail: str) -> Presentation:
        copy = f"{CANNOT_TITLE}\n{CANNOT_MESSAGE}\n\n{detail}".rstrip()
        return Presentation(
            title=CANNOT_TITLE,
            message=CANNOT_MESSAGE,
            hint=None,
            severity="error",
            icon="error",
            actions=(),
            details=detail,
            copy_text=copy,
        )

    def _presentation(self, error: ErrorInfo) -> Presentation:
        """``error`` in the image context, with the temporary-raise bands of this computer's
        memory (M3 13 L-1)."""
        ceiling = errors.memory_ceiling_bytes()
        total = self._budget.total
        return ErrorPresenter.present(
            _with_allowance(error, self.controller.allowance),
            context="image",
            raise_room=errors.raise_room(total, ceiling),
            raise_warn_room=errors.raise_warn_room(total, ceiling),
        )

    def _update_chip(self) -> None:
        shown = (
            self._current is not None
            and self._page_key == ("content",)
            and self.controller.approximate
        )
        if shown:
            self._place_chip()
        self.chip.setVisible(shown)

    def _place_chip(self) -> None:
        chip, area = self.chip, self.image_area
        chip.adjustSize()
        chip.move(max(0, area.width() - chip.width() - _CHIP_MARGIN), _CHIP_MARGIN)
        chip.raise_()

    def _update_labels(self) -> None:
        c = self.controller
        readout = c.readout_text() if self._current is not None else ""
        status = c.status_text() if self._current is not None else ""
        if readout != self.readout.text():
            self.readout.setText(readout)
        if status != self.status.text():
            self.status.setText(status)
            self.status.setAccessibleDescription(status)
        canvas = self._canvas
        if canvas is not None:
            canvas.set_description(c.description() if self._current is not None else "")

    # =============================================================================== banners
    def _sync_banners(self) -> None:
        """The late strip shows the controller's banners (5.1) and the panel's export banner."""
        wanted: dict[str, tuple[ImageBanner, tuple[object, ...]]] = {}
        for banner in self.controller.banners():
            if banner.text in self._dismissed:
                continue
            wanted[banner.kind] = (banner, (banner.text, banner.actions, banner.severity))
        for kind in [k for k in self._late if k != _EXPORT and k not in wanted]:
            self._remove_late(kind)
        for kind, (banner, key) in wanted.items():
            entry = self._late.get(kind)
            if entry is not None and entry[1] == key:
                continue
            widget = self._banner(
                banner.text,
                banner.actions,
                closable=kind != BANNER_RAISE_HELD,
                severity=banner.severity,
                on_action=functools.partial(self._on_banner_action, kind),
            )
            self._put_late(kind, widget, key)
        self._chain_focus()

    def _banner(
        self,
        message: str,
        actions: Sequence[tuple[str, str]],
        *,
        closable: bool,
        severity: Severity,
        on_action: Any,
    ) -> Banner:
        banner = Banner(severity, message, actions, closable=closable, icons=self._icons)
        banner.actionTriggered.connect(on_action)
        return banner

    def _put_late(self, kind: str, banner: Banner, key: tuple[object, ...]) -> None:
        self._remove_late(kind)
        self._late[kind] = (banner, key)
        order = [k for k in (*BANNER_ORDER, _EXPORT) if k in self._late]
        self._late_layout.insertWidget(order.index(kind), banner)
        banner.closed.connect(functools.partial(self._on_late_closed, kind, banner))
        self.late_strip.setVisible(True)

    def _remove_late(self, kind: str) -> None:
        entry = self._late.pop(kind, None)
        if entry is not None:
            old = entry[0]
            self._late_layout.removeWidget(old)
            old.hide()
            old.deleteLater()
        self.late_strip.setVisible(bool(self._late))

    @guarded
    def _on_late_closed(self, kind: str, banner: Banner) -> None:
        entry = self._late.get(kind)
        if entry is None or entry[0] is not banner:
            return
        if kind == _EXPORT:
            self._set_export_banner(None)
            return
        self._dismissed.add(banner.message())
        self._remove_late(kind)
        self.controller.dismiss_banner(kind)

    @guarded
    def _on_banner_action(self, kind: str, action_id: str) -> None:
        found = next((b for b in self.controller.banners() if b.kind == kind), None)
        if action_id == ACTION_RESTART_WORKER:
            self._restart_worker()
            return
        if action_id in (ACTION_DETAILS, ACTION_COPY):
            error = found.error if found is not None else None
            text = (
                ErrorPresenter.present(error, context="image").copy_text
                if error is not None
                else (found.text if found is not None else "")
            )
            if action_id == ACTION_COPY:
                self._copy(text)
            else:
                entry = self._late.get(kind)
                self._show_details("Details", text, entry[0] if entry is not None else None)
            return
        self.controller.banner_action(kind, action_id)

    def _add_open_banner(self, text: str) -> None:
        """An open-time banner: a virtual dataset with missing sources (Show Sources), or a
        conversion note."""
        for i in range(self._open_layout.count()):
            widget = self._open_layout.itemAt(i).widget()
            if isinstance(widget, Banner) and widget.message() == display_text(text):
                return
        vds = "virtual dataset" in text
        banner = Banner(
            "warning" if vds else "info",
            display_text(text),
            ((_SHOW_SOURCES, "Show Sources"),) if vds else (),
            closable=True,
            icons=self._icons,
        )
        banner.actionTriggered.connect(self._on_open_banner_action)
        self._open_layout.addWidget(banner)
        self.open_box.setVisible(True)

    @guarded
    def _on_open_banner_action(self, action_id: str) -> None:
        if action_id == _SHOW_SOURCES:
            self.showSummaryRequested.emit()

    def _clear_open_banners(self) -> None:
        while self._open_layout.count():
            widget = self._open_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.open_box.hide()

    def _show_details(self, title: str, text: str, anchor: QWidget | None) -> None:
        self.popup.set_text(title, text)
        self.popup.show_near(anchor if anchor is not None else self)

    @staticmethod
    def _copy(text: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def _restart_worker(self) -> None:
        self._worker_retry = True
        self.restartWorkerRequested.emit()

    # ===================================================================== slots: controller
    @guarded
    def _on_phase(self, _phase: str) -> None:
        # open-time banners belong to the dataset: they stay through plane changes (so the
        # image never moves while a stack plays) and go with the dataset (``_leave``)
        self._update_page()
        self._update_labels()

    @guarded
    def _on_opened(self) -> None:
        c, canvas = self.controller, self._canvas
        opened, shape, info = c.opened, c.shape, c.info
        if opened is None or shape is None:
            return
        for text in opened.warnings:
            self._add_open_banner(text)
        self.controls.set_rgb(c.rgb)
        self.controls.set_complex(info is not None and c.part is not Selector.VALUE)
        if canvas is None:
            return
        key = (opened.file_id, opened.path, opened.rows, opened.cols, shape.row_dim, shape.col_dim)
        canvas.set_square(c.square)
        if key != self._sized:
            self._sized = key
            canvas.set_image_size(opened.rows, opened.cols)
        rect = c.restore_rect()
        if rect is not None:
            canvas.set_view_rect(rect)
        canvas.set_dataset(self._dataset_name())
        self._on_range(canvas.view_rect())

    @guarded
    def _on_layers(self) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        c = self.controller
        canvas.set_overview(c.overview)
        canvas.set_detail(c.detail)
        if self._page_key != ("content",):
            self._update_page()

    @guarded
    def _on_levels(self, _levels: object) -> None:
        lo, hi = self.controller.level_texts()
        self.controls.set_level_texts(lo, hi)
        canvas = self._canvas
        c = self.controller
        if canvas is not None:
            canvas.set_colorbar(c.colorbar and not c.rgb, (lo, hi))
        self._update_labels()

    @guarded
    def _on_status(self, _text: str) -> None:
        self._update_labels()

    @guarded
    def _on_readout(self, _text: str) -> None:
        self._update_labels()

    @guarded
    def _on_banner(self, _banner: object) -> None:
        self._sync_banners()

    @guarded
    def _on_settings(self) -> None:
        c = self.controller
        self.controls.set_values(c.colormap, c.contrast, c.colorbar, c.part)
        self.controls.set_rgb(c.rgb)
        canvas = self._canvas
        if canvas is None:
            return
        canvas.set_lut(lut(c.colormap))
        canvas.set_colorbar(c.colorbar and not c.rgb and c.shape is not None, c.level_texts())
        canvas.set_square(c.square)
        self._update_labels()

    # ===================================================================== slots: canvas
    @guarded
    def _on_range(self, rect: object) -> None:
        canvas = self._canvas
        if canvas is None or self._current is None:
            return
        from tinyh5.ui.image.model import ViewRect  # noqa: PLC0415  (no pg; local for clarity)

        if isinstance(rect, ViewRect):
            self.controller.on_view(rect, canvas.device_target())

    @guarded
    def _on_hover(self, pixel: object) -> None:
        self.controller.hover(cast("tuple[int, int] | None", pixel))

    @guarded
    def _on_click(self, pixel: object) -> None:
        self.controller.select(cast("tuple[int, int] | None", pixel))
        canvas = self._canvas
        if canvas is not None:
            canvas.set_selected(self.controller.selected)
        self._update_labels()

    @guarded
    def _on_slice_step(self, delta: object) -> None:
        if isinstance(delta, int):
            self.step_slice(delta)

    # ===================================================================== slots: controls
    @guarded
    def _on_colormap_chosen(self, name: str) -> None:
        if name in COLORMAP_NAMES:
            self.set_colormap(name)

    @guarded
    def _on_contrast_chosen(self, choice: object) -> None:
        mode, texts = cast("tuple[ContrastMode, tuple[str, str] | None]", choice)
        try:
            self.controller.set_contrast(mode, texts)
        except ValueError as exc:
            self.controls.set_error(str(exc))
            c = self.controller
            self.controls.set_values(c.colormap, c.contrast, c.colorbar, c.part)
            return
        self.controls.set_error(None)

    @guarded
    def _on_part_chosen(self, part: object) -> None:
        self.controller.set_part(Selector(cast("str", part)))

    @guarded
    def _on_index_chosen(self, index: object) -> None:
        c = self.controller
        before = c.index
        c.set_index(tuple(cast("tuple[int, ...]", index)))
        if c.index == before:  # nothing to show: the slice bar's throttle goes on
            self.controls.slice_shown()

    @guarded
    def _on_dims_chosen(self, dims: object) -> None:
        row_dim, col_dim = cast("tuple[int, int]", dims)
        c = self.controller
        before = c.shape
        c.set_dims(row_dim, col_dim)
        if c.shape == before:
            self.controls.slice_shown()
            return
        canvas = self._canvas
        if canvas is not None:
            canvas.set_selected(None)

    # ===================================================================== slots: states
    @guarded
    def _on_empty_action(self, _checked: bool = False) -> None:
        self.showDataRequested.emit()

    @guarded
    def _on_error_action(self, action_id: str) -> None:
        c = self.controller
        current = self._current
        if action_id == errors.RETRY:
            if self._inspect_error is not None and current is not None:
                self._inspect_error = None
                self._inspect(*current)
                self._update_page()
            else:
                c.retry()
        elif action_id == errors.RAISE_BUDGET:
            error = c.error
            amount = budget_raise(_with_allowance(error, c.allowance)) if error else None
            if amount is None:
                c.retry()
            else:
                c.raise_budget(amount)
        elif action_id == errors.REFRESH and current is not None:
            self._browse.refresh_file(current[0])
        elif action_id == errors.CLOSE and current is not None:
            self._browse.close_file(current[0])
        elif action_id == errors.RESTART_WORKER:
            self._restart_worker()
        elif action_id == errors.GOTO_PARENT and current is not None:
            parent = posixpath.dirname(current[1].rstrip("/")) or "/"
            self.referenceActivated.emit((current[0], parent, None))

    # ===================================================================== slots: describe
    def _inspect(self, file_id: int, path: str) -> None:
        """Ask for the dataset's description (the Slicer's NodeInfo, shared with the grid and
        the Inspector)."""
        browse = self._browse
        browse.bump(IMAGE_INFO_VIEW)
        self._info_token = browse.inspect(IMAGE_INFO_VIEW, file_id, path)

    @guarded
    def _on_inspected(self, result: object) -> None:
        token = getattr(result, "token", None)
        current = self._current
        if token is None or current is None or token != self._info_token:
            return
        info = getattr(result, "info", None)
        if not isinstance(info, NodeInfo):
            return
        self._info_token = None
        self._open_info(current, info)

    def _open_info(self, current: tuple[int, str], info: NodeInfo) -> None:
        file_id, path = current
        found = image_shape(info)
        shape: ImageShape | str = found if found is not None else NOT_IMAGE_TEXT
        state = self._spec or self.states.get((file_id, self._file_gens.get(file_id, 0), path))
        self._spec = None
        self.controller.open(file_id, path, info, shape, state=state)
        self._setup_slices(info)
        self._update_page()
        self._update_labels()

    def _setup_slices(self, info: NodeInfo) -> None:
        c = self.controller
        shape = c.shape
        dims = info.shape or ()
        if shape is None or not shape.slider_dims or 0 in dims:
            self.controls.set_slices(None)
            return
        spec = SliceSpec(tuple(dims), shape.row_dim, shape.col_dim, c.index)
        self.controls.set_slices(spec, [self._dim_label(info, d) for d in range(len(dims))])
        self._chain_focus()

    @staticmethod
    def _dim_label(info: NodeInfo, dim: int) -> str:
        """A dimension's label: its own label, else its first scale's name, else ``dim {d}``."""
        if dim < len(info.dim_labels) and info.dim_labels[dim]:
            return display_text(info.dim_labels[dim])
        if dim < len(info.dim_scales) and info.dim_scales[dim]:
            scale = info.dim_scales[dim][0]
            name = posixpath.basename(str(getattr(scale, "path", "")).rstrip("/"))
            if name:
                return display_text(name)
        return f"dim {dim}"

    @guarded
    def _on_request_failed(self, failed: object) -> None:
        token = getattr(failed, "token", None)
        if token is None or self._current is None or token != self._info_token:
            return
        self._info_token = None
        error = getattr(failed, "error", None)
        if isinstance(error, ErrorInfo):
            self._inspect_error = error
            self._update_page()

    # ===================================================================== slots: files, worker
    @staticmethod
    def _file_of(event: object) -> int | None:
        file_id = getattr(event, "file_id", None)
        return int(file_id) if isinstance(file_id, int) else None

    @guarded
    def _on_file_closed(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is None:
            return
        self.states.drop_file(file_id)
        self._file_gens.pop(file_id, None)
        if self._current is not None and self._current[0] == file_id:
            self._leave(save=False)

    @guarded
    def _on_file_refreshed(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is not None:
            self._reload_file(file_id)

    @guarded
    def _on_file_state(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is not None and getattr(event, "state", None) in ("changed", "gone"):
            self._reload_file(file_id)

    def _reload_file(self, file_id: int) -> None:
        """The file was refreshed or changed on disk: its saved states are stale and the image
        of it opens again under the file's next generation (described afresh)."""
        self.states.drop_file(file_id)
        self._file_gens[file_id] = self._file_gens.get(file_id, 0) + 1
        current = self._current
        if current is None or current[0] != file_id:
            return
        state = self.controller.close()
        self._spec = state
        self._sized = None
        self._inspect_error = None
        self._clear_open_banners()
        self._inspect(*current)
        self._update_page()

    @guarded
    def _on_worker_state(self, state: object) -> None:
        if state != "ready":
            return
        retry = self._worker_retry or self.controller.needs_worker()
        self._worker_retry = False
        if retry and self._current is not None and self.controller.shape is not None:
            self.controller.retry()

    # ===================================================================== slots: exports
    def _on_sized(self, path: str, nbytes: int) -> None:
        self._sizes[path] = int(nbytes)

    def _on_written(self, path: str, error: str | None) -> None:
        size = self._sizes.pop(path, None)
        file = os.path.basename(path)
        if error is not None:
            message = export_failed_text(file, error)
            self._export_error = (message, error, path)
            self._set_export_banner(message)
            return
        self._set_export_banner(None)
        self.exportFinished.emit(path)
        self.noticeRequested.emit(exported_text(file, size))

    def _set_export_banner(self, message: str | None) -> None:
        if message is None:
            self._export_error = None
            self._remove_late(_EXPORT)
            return
        banner = self._banner(
            message,
            ((_EXPORT_RETRY, "Retry"), (_EXPORT_DETAILS, "Details"), (_EXPORT_COPY, "Copy")),
            closable=True,
            severity="warning",
            on_action=self._on_export_action,
        )
        self._put_late(_EXPORT, banner, (message,))

    @guarded
    def _on_export_action(self, action_id: str) -> None:
        failure = self._export_error
        if failure is None:
            return
        message, details, path = failure
        text = f"{message}\n\n{details}".rstrip() if details != message else message
        if action_id == _EXPORT_RETRY:
            self._set_export_banner(None)
            self.export_to(path)
        elif action_id == _EXPORT_COPY:
            self._copy(text)
        elif action_id == _EXPORT_DETAILS:
            entry = self._late.get(_EXPORT)
            self._show_details("Export failed", text, entry[0] if entry is not None else None)

    # ===================================================================== slots: layout, theme
    @guarded
    def _on_side_moved(self, _pos: int, _index: int) -> None:
        sizes = self.side_splitter.sizes()
        if len(sizes) != 2:
            return
        width = self._settings.image_controls()[0]
        if sizes[1] > 0:
            width = sizes[1]
        with contextlib.suppress(ValueError, TypeError):
            self._settings.set_image_controls(width, sizes[1] == 0)

    def _apply_side_sizes(self) -> None:
        total = self.side_splitter.width()
        if total <= 0:
            return
        self._side_applied = True
        width, collapsed = self._settings.image_controls()
        side = 0 if collapsed else min(width, max(0, total // 2))
        self.side_splitter.setSizes([max(1, total - side), side])

    @guarded
    def _on_runtime_ready(self) -> None:
        self._runtime_error = None
        if self._current is not None:
            self._ensure_canvas()
        self._update_page()
        self._update_labels()

    @guarded
    def _on_runtime_failed(self, text: str) -> None:
        self._runtime_error = text or CANNOT_MESSAGE
        self._update_page()

    @guarded
    def _on_theme(self, palette: object) -> None:
        self._plot_theme = PlotTheme.from_tokens(cast("Palette", palette), dark=self._dark())
        if self._canvas is not None:
            self._canvas.apply_theme(self._plot_theme)
        self._update_backdrop()

    # =============================================================================== Qt overrides
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            resized = watched is self.image_area and event.type() == QEvent.Type.Resize
            if resized and self.chip.isVisible():
                self._place_chip()
        except Exception:
            log_override_error(self, "eventFilter")
        return False

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        try:
            super().resizeEvent(event)
            if not self._side_applied:
                self._apply_side_sizes()
        except Exception:
            log_override_error(self, "resizeEvent")

    def showEvent(self, event: Any) -> None:  # noqa: N802
        try:
            super().showEvent(event)
            if not self._side_applied:
                self._apply_side_sizes()
            if self._current is not None and self._canvas is None and self._runtime.is_ready:
                self._ensure_canvas()
                self._update_page()
        except Exception:
            log_override_error(self, "showEvent")


#: The keyboard zoom step of the menu's Zoom In / Zoom Out (the canvas' ``KEY_ZOOM_FACTOR``).
_KEY_ZOOM: Final = 1.25

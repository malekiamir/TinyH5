"""``ImageController``: one image's state, requests and readouts (Milestone 5a contract 4.4.3,
3.3, 3.4, 3.8, 5.1).

The controller sits between the Image tab's widgets (``ImageCanvas``, ``ImageControls``, the
readout and status lines of ``ImagePanel``) and the image service (a local
:class:`ImagePortLike`: rule 62 keeps ``image_service`` out of this module). It never touches
HDF5 or a file (rule 60) and imports no pyqtgraph (rule 48): it holds the layers' arrays and
maps them to colormap indices; the panel hands the layers to the canvas.

**Opening** (3.3). :meth:`ImageController.open` bumps both views (``("image", 0)`` for the
open, the overview and pixels; ``("image-region", 0)`` for regions, 3.9) and sends an
``ImageRequest`` whose ``overview_max_pixels`` is ``min(OVERVIEW_MAX_PIXELS, limit(plot_buffers)
// 10)``. When ``opened`` arrives the overview is **reserved** in ``plot_buffers`` without
borrowing (5 B per pixel: ``float32`` residuals plus ``uint8`` indices; RGB 4 B as RGBA, so
unbuilt rows stay transparent); a refusal halves ``overview_max_pixels`` and opens again (the
service chooses coarser factors) down to ``OVERVIEW_MIN_PIXELS``, then the error state offers a
temporary raise (3.8). ``ImageOpened`` itself is charged to ``decoded_strings`` (forced).

**Overview** (3.3). Flow ``"constant"`` arrives complete; ``"io_build"`` and
``"worker_build"`` deliver ``OverviewPart``\\ s placed by ``row0`` (unbuilt rows stay NaN, drawn
transparent over the panel's skeleton colour) and an ``OverviewDone`` with the exact statistics;
``"detail_only"`` (no worker) builds nothing and shows the 5.1 banner. A stopped build keeps its
rows (phase ``"stopped"``, banner with Build Overview Again).

**Mapping** (rule 50). Values become indices only through ``imaging.map_to_index``, at most
``MAP_SLICE_PIXELS`` per event-loop turn, driven by a parented 0 ms ``QTimer``. The drawn layers
stay drawn while a new one is mapped: a new detail replaces the old one only when it is fully
mapped, and while a new plane builds the previous plane's overview stays drawn (and reserved)
until the new one has something to show.

**Detail** (3.4). :meth:`on_view` takes the canvas' visible rectangle and device target: the
stride ``s`` keeps ``ceil(w/s) × ceil(h/s)`` within ``DETAIL_MAX_PIXELS``, the free
``plot_buffers`` (5 B per pixel) and the free ``read_scratch`` minus 24 MiB (4 B per pixel);
``reduce_factors`` gives ``(kr, kc)`` for the visible box, snapped outward to them. No detail
when the overview is at least as fine. Requests are single flight, latest wins. **Leases:** when
a request is sent the detail lease grows by the new layer's bytes (no borrow), so a result is
accounted on arrival and both layers are reserved through the mapping; after the swap the lease
shrinks to the new layer; a dropped, failed or cancelled request shrinks it back. A refused grow
clears the old detail first and tries again; a second refusal, and any ``BudgetExceededError``
of a region, is retried once at stride ``2s``, then the status says the view is drawn from the
overview for lack of memory (never a raise offer).

**Levels** (4.4.1). :class:`~tinyh5.ui.image.model.ImageLevels` keep contrast levels as
residuals of the first layer's offset, so int64 times near 1.7e18 keep their precision; every
layer maps with ``levels.for_layer(layer.offset)``. Auto: 1st-99th percentile of the overview
(at most ``PERCENTILE_SAMPLES`` values per call), recomputed per partial and adopted only when it
moves by at least 1/255 of the range; Min to Max: the image statistics; Visible Area: once, when
chosen, from what is shown; Custom: typed values. A diverging colormap centres the levels at 0
when they span it.

**Readout** (3.4 #6, 5.1). Hover: the detail's value where it covers the pixel (exact at 1:1 for
dtypes float32 holds and integers within 2**24 of the offset, else "≈"), else the overview's
block mean. A click selects the pixel and asks for its stored value (``PixelRequest``); Copy
gives ``row\\tcolumn\\tvalue``.

Additions to contract 4.4.3 (the panel and the tests use them): signals ``settingsChanged``
(colormap, contrast mode, color bar, square pixels or complex part changed), ``openedChanged``
(a new image size or plane was adopted) and ``planeShown`` (the plane's first pixels are
drawable: the slice bar's throttle); phase ``"idle"`` (nothing open); :class:`ImageBanner`
and the ``BANNER_*`` / ``ACTION_*`` names; properties ``phase``, ``opened``, ``error``,
``empty_reason``, ``colormap``, ``contrast``, ``colorbar``, ``square``, ``levels``, ``index``,
``part``, ``shape``, ``info``, ``selected``, ``allowance``, ``rgb``, ``axis``, ``factors``,
``no_room``; methods :meth:`banners`, :meth:`banner_action`, :meth:`dismiss_banner`,
:meth:`set_colorbar`, :meth:`set_dims`, :meth:`retry`, :meth:`raise_budget`,
:meth:`stop_raise`, :meth:`selected_index`, :meth:`description`, :meth:`restore_rect`,
:meth:`level_texts`, :meth:`needs_worker`, :meth:`mapping_pending`; the keywords ``view`` and
``region_view`` of the constructor.

Thread: UI only.
"""

from __future__ import annotations

import logging
import math
import operator
import posixpath
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final, Literal, Protocol, get_args

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core import imaging
from tinyh5.core.budget import (
    DECODED_STRINGS,
    PLOT_BUFFERS,
    READ_SCRATCH,
    BudgetLease,
    MemoryBudget,
)
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.stats import ColumnStats
from tinyh5.core.util import MiB, fmt_bytes
from tinyh5.services.cells import NumberFormat
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.image_types import (
    IMAGE_VIEW,
    ImageFailed,
    ImageOpened,
    ImageRequest,
    ImageShape,
    ImageUpdate,
    OverviewDone,
    OverviewPart,
    PixelRequest,
    PixelValue,
    RegionPart,
    RegionRequest,
    RegionResult,
)
from tinyh5.services.plot_axes import AxisSpec
from tinyh5.services.requests import ViewKey
from tinyh5.services.settings import Settings
from tinyh5.ui.errors import guarded
from tinyh5.ui.image.model import (
    COLORMAP_NAMES,
    COLORMAP_TEXTS,
    CONTRAST_MODES,
    READOUT_IDLE,
    ColormapName,
    ContrastMode,
    ImageLayer,
    ImageLevels,
    ImageViewState,
    ViewRect,
    default_colormap,
    level_text,
    readout_text,
    selected_readout_text,
)

__all__ = [
    "ACTION_BUILD_AGAIN",
    "ACTION_COPY",
    "ACTION_DETAILS",
    "ACTION_RESTART_WORKER",
    "ACTION_RETRY",
    "ACTION_STOP_RAISE",
    "BANNER_ORDER",
    "BANNER_RAISE_HELD",
    "BANNER_READ_FAILURE",
    "BANNER_STOPPED",
    "BANNER_WORKER_CRASHED",
    "BANNER_WORKER_UNAVAILABLE",
    "LOW_HIGH_TEXT",
    "NO_ROOM_SUFFIX",
    "REGION_VIEW",
    "SCRATCH_RESERVE",
    "ImageBanner",
    "ImageController",
    "ImagePhase",
    "ImagePortLike",
    "build_percent",
    "crashed_text",
    "raise_held_text",
    "stopped_text",
]

log = logging.getLogger(__name__)

type ImagePhase = Literal["idle", "loading", "building", "ready", "stopped", "empty", "error"]
type _Which = Literal["overview", "detail", "flight"]

#: The view of region requests (3.9); the open, the overview and pixels use ``IMAGE_VIEW``.
REGION_VIEW: Final[ViewKey] = ("image-region", 0)
#: ``read_scratch`` kept free for one band accumulator and one read beside a region's result
#: (3.4 #2).
SCRATCH_RESERVE: Final = 24 * MiB
#: Bytes per pixel of a gray layer: ``float32`` residuals and ``uint8`` indices (3.8).
_GRAY_BYTES: Final = 5
#: Bytes per pixel the I/O route's result takes in ``read_scratch`` (3.4 #2).
_SCRATCH_BYTES: Final = 4
#: Levels move by at least this share of their range before Auto re-maps (3.3).
_LEVEL_MOVE: Final = 1.0 / 255.0
#: Integer residuals below this are exact in float32 (3.4 #6).
_FLOAT32_EXACT_INT: Final = 1 << 24
#: What :meth:`ImageController._want` answers instead of a region: no memory for one, or the
#: overview is at least as fine as the view needs.
_NO_ROOM: Final = "no_room"
_OVERVIEW_FINE: Final = "overview"

# Banner kinds (5.1) in their order in the panel's late strip, and their actions.
BANNER_RAISE_HELD: Final = "raise_held"
BANNER_WORKER_CRASHED: Final = "worker_crashed"
BANNER_WORKER_UNAVAILABLE: Final = "worker_unavailable"
BANNER_STOPPED: Final = "stopped"
BANNER_READ_FAILURE: Final = "read_failure"
BANNER_ORDER: Final[tuple[str, ...]] = (
    BANNER_RAISE_HELD,
    BANNER_WORKER_CRASHED,
    BANNER_WORKER_UNAVAILABLE,
    BANNER_STOPPED,
    BANNER_READ_FAILURE,
)
ACTION_BUILD_AGAIN: Final = "build_again"
ACTION_RESTART_WORKER: Final = "restart_worker"
ACTION_RETRY: Final = "retry"
ACTION_DETAILS: Final = "details"
ACTION_COPY: Final = "copy"
ACTION_STOP_RAISE: Final = "stop_raise"
_ERROR_ACTIONS: Final = (
    (ACTION_RETRY, "Retry"),
    (ACTION_DETAILS, "Details"),
    (ACTION_COPY, "Copy"),
)

# Exact strings of contract 5.1.
WORKER_UNAVAILABLE_TEXT: Final = (
    "Background work stopped, so the image overview cannot be built. Zoomed-in views still read "
    "pixels directly."
)
READ_FAILURE_TEXT: Final = "Some pixels could not be read; they are left blank."
NO_ROOM_SUFFIX: Final = " · drawn from the overview (not enough memory for a sharper view)"
LOADING_SUFFIX: Final = " · loading a sharper view…"
STRETCHED_SUFFIX: Final = " · stretched to fit"
EVERY_PIXEL_SUFFIX: Final = " · every pixel drawn"
LOW_HIGH_TEXT: Final = "Low must be below High."
LOW_NUMBER_TEXT: Final = "Low must be a number."
HIGH_NUMBER_TEXT: Final = "High must be a number."

#: Kinds of failure that leave a build or region to the worker's restart (no read failure).
_WORKER_GONE: Final = frozenset({"WorkerCrashed", "WorkerRestarted", "WorkerUnavailable"})
#: Failures a temporary raise can fix (the error state offers it, 5.1).
_RAISE_KINDS: Final = frozenset({"BudgetExceededError", "ChunkTooLargeError"})
_PHASES: Final = frozenset(get_args(ImagePhase.__value__))
#: Phases in which an image is drawn (the canvas shows layers).
_SHOWN: Final = frozenset({"building", "ready", "stopped"})


# =============================================================================================
# texts
# =============================================================================================
def build_percent(done: int, total: int) -> int:
    """Whole percent of ``done`` of ``total`` rows (0 when ``total`` is 0), never above 100."""
    if total <= 0:
        return 0
    return max(0, min(100, (100 * int(done)) // int(total)))


def stopped_text(percent: int) -> str:
    """5.1 "Stopped": the late banner."""
    return f"The image overview stopped at {percent}%; zooming in reads pixels directly."


def crashed_text(name: str) -> str:
    """5.1 "Worker crashed": the late banner."""
    return f"The background worker stopped while building the overview of '{name}'."


def raise_held_text(nbytes: int) -> str:
    """5.1 "Raise held": the late banner."""
    return f"Showing with a temporary {fmt_bytes(nbytes)} memory raise."


# =============================================================================================
# records
# =============================================================================================
class ImagePortLike(Protocol):
    """``ImagePort`` (contract 4.3) with its six signals (``opened``, ``updated``,
    ``regionPart``, ``regionReady``, ``pixelReady``, ``failed``): a local Protocol, so the Image
    tab never imports the service (rule 62). ``ImageService`` and ``tests.fakes.image.FakeImage``
    satisfy it."""

    @property
    def opened(self) -> Any: ...
    @property
    def updated(self) -> Any: ...
    @property
    def regionPart(self) -> Any: ...  # noqa: N802
    @property
    def regionReady(self) -> Any: ...  # noqa: N802
    @property
    def pixelReady(self) -> Any: ...  # noqa: N802
    @property
    def failed(self) -> Any: ...
    def bump(self, view: ViewKey) -> int: ...
    def open(self, request: ImageRequest) -> None: ...
    def request_region(self, request: RegionRequest) -> None: ...
    def request_pixel(self, request: PixelRequest) -> None: ...
    def stop_overview(self, view: ViewKey) -> None: ...
    def rebuild_overview(self, view: ViewKey) -> None: ...
    def cancel(self, view: ViewKey) -> None: ...
    def end_raise(self, view: ViewKey) -> None: ...
    def worker_available(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class ImageBanner:
    """A late banner of 5.1: its ``kind`` (``BANNER_*``), exact text, buttons as ``(action id,
    label)`` pairs, severity and the error behind Details and Copy."""

    kind: str
    text: str
    actions: tuple[tuple[str, str], ...]
    severity: Literal["info", "warning"]
    error: ErrorInfo | None = None


@dataclass(frozen=True, slots=True)
class _Want:
    """A detail region the view wants: data box (snapped), factors, stride, its layer's
    bytes."""

    r0: int
    r1: int
    c0: int
    c1: int
    kr: int
    kc: int
    stride: int
    nbytes: int
    retried: bool = False

    @property
    def key(self) -> tuple[int, int, int, int, int, int]:
        return (self.r0, self.r1, self.c0, self.c1, self.kr, self.kc)


@dataclass(eq=False)
class _Flight:
    """The region request in flight: what was asked, the bytes grown for it, and the layer its
    result or parts fill."""

    want: _Want
    seq: int
    layer: ImageLayer | None = None
    rows_in: int = 0  #: output rows received (worker parts)
    done: bool = False  #: the final RegionResult arrived
    route: str = ""


@dataclass(eq=False)
class _Job:
    """A mapping job: flat elements ``[pos, stop)`` of ``layer``."""

    layer: ImageLayer
    pos: int
    stop: int
    which: _Which


@dataclass(eq=False)
class _Overview:
    """The overview being built or shown, and its reservation."""

    layer: ImageLayer
    lease: BudgetLease | None
    built: NDArray[np.bool_]  #: per overview row
    build_id: int = -1
    offset_known: bool = False
    drawable: bool = False  #: something of it is mapped (or it is RGB with rows)


def _adoptable(values: NDArray[Any], shape: tuple[int, ...]) -> bool:
    """``values`` can be the overview layer itself: its shape, ``float32`` residuals or
    ``uint8`` channels, C-contiguous and writeable."""
    dtype = np.dtype(np.uint8) if len(shape) == 3 else np.dtype(np.float32)
    return (
        values.shape == shape
        and values.dtype == dtype
        and values.flags.c_contiguous
        and values.flags.writeable
    )


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _python_number(value: object) -> int | float | None:
    """A finite Python number, or None (NaN, ±Inf, anything else)."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _shift(a: int | float, b: int | float) -> float:
    """``float(a - b)`` correctly rounded (ints and floats mixed)."""
    if isinstance(a, int) and isinstance(b, int):
        return float(a - b)
    return float(Fraction(a) - Fraction(b))


# =============================================================================================
# the controller
# =============================================================================================
class ImageController(QObject):
    """One image's state (module notes). Parent: the ``ImagePanel``. Thread: UI."""

    phaseChanged = Signal(str)  # noqa: N815  ImagePhase
    layersChanged = Signal()  # noqa: N815  overview or detail indices ready to draw
    levelsChanged = Signal(object)  # noqa: N815  ImageLevels
    statusChanged = Signal(str)  # noqa: N815
    readoutChanged = Signal(str)  # noqa: N815
    noticeRequested = Signal(str)  # noqa: N815
    bannerChanged = Signal(object)  # noqa: N815  ImageBanner shown, or None (one removed)
    settingsChanged = Signal()  # noqa: N815  colormap, contrast, color bar, square, part
    openedChanged = Signal()  # noqa: N815  a new ImageOpened (size, plane) was adopted
    planeShown = Signal()  # noqa: N815  the plane's first pixels are drawable (or it ended)

    def __init__(
        self,
        port: ImagePortLike,
        budget: MemoryBudget,
        settings: Settings,
        parent: QObject,
        *,
        view: ViewKey = IMAGE_VIEW,
        region_view: ViewKey = REGION_VIEW,
    ) -> None:
        super().__init__(parent)
        self._port = port
        self._budget = budget
        self._settings = settings
        self._view = view
        self._rview = region_view
        self._released = False
        # what is open
        self._file_id = -1
        self._path = ""
        self._info: NodeInfo | None = None
        self._shape: ImageShape | None = None
        self._empty_reason: str | None = None
        self._index: tuple[int, ...] = ()
        self._part = Selector.VALUE
        self._gen = 0
        self._rgen = 0
        self._phase: ImagePhase = "idle"
        self._error: ErrorInfo | None = None
        self._allow = 0
        self._max_pixels = imaging.OVERVIEW_MAX_PIXELS
        self._opened: ImageOpened | None = None
        self._opened_lease: BudgetLease | None = None
        self._ov: _Overview | None = None
        self._prev: _Overview | None = None  # the previous plane's overview, drawn until then
        self._rows_done = 0
        self._rows_total = 0
        self._stats: ColumnStats | None = None
        self._crashed = False
        self._plane_announced = False
        # appearance
        self._colormap: ColormapName = "viridis"
        self._contrast: ContrastMode = "auto"
        self._colorbar = True
        self._square_choice: bool | None = None
        self._base: int | float | None = None
        self._levels: ImageLevels | None = None
        self._raw: ImageLevels | None = None  #: the contrast mode's levels before symmetry
        self._restore: ViewRect | None = None
        # detail
        self._rect: ViewRect | None = None
        self._target: tuple[int, int] = (0, 0)
        self._detail: ImageLayer | None = None
        self._detail_bytes = 0
        self._lease: BudgetLease | None = None  # the detail lease: drawn layer + in flight
        self._flight: _Flight | None = None
        self._pending: _Want | None = None
        self._seq = 0
        self._no_room = False
        self._too_large: tuple[int, int, int, int, int, int] | None = None
        #: Regions refused for lack of memory (each want and its stride-2 retry): not asked
        #: again until the view wants another region.
        self._refused: set[tuple[int, int, int, int, int, int]] = set()
        self._failed_want: _Want | None = None
        # readout
        self._hovered: tuple[int, int] | None = None
        self._selected: tuple[int, int] | None = None
        self._stored: object = None
        self._stored_known = False
        self._readout = ""
        self._status = ""
        # banners
        self._banners: dict[str, ImageBanner] = {}
        # mapping (rule 50)
        self._jobs: deque[_Job] = deque()
        self._map_timer = QTimer(self)
        self._map_timer.setSingleShot(True)
        self._map_timer.setInterval(0)
        self._map_timer.timeout.connect(self._map_slice)

        for name, slot in (
            ("opened", self._on_opened),
            ("updated", self._on_updated),
            ("regionPart", self._on_region_part),
            ("regionReady", self._on_region_ready),
            ("pixelReady", self._on_pixel),
            ("failed", self._on_failed),
        ):
            getattr(port, name).connect(slot)

    # =========================================================================== properties
    @property
    def phase(self) -> ImagePhase:
        return self._phase

    @property
    def opened(self) -> ImageOpened | None:
        """The adopted ``ImageOpened`` of the plane shown."""
        return self._opened

    @property
    def error(self) -> ErrorInfo | None:
        """Why the phase is ``"error"``."""
        return self._error

    @property
    def empty_reason(self) -> str | None:
        """The 5.1 empty-state text of phase ``"empty"``."""
        return self._empty_reason

    @property
    def info(self) -> NodeInfo | None:
        return self._info

    @property
    def shape(self) -> ImageShape | None:
        return self._shape

    @property
    def index(self) -> tuple[int, ...]:
        """The plane's index (one int per dimension; the plane's own dimensions 0)."""
        return self._index

    @property
    def part(self) -> Selector:
        return self._part

    @property
    def colormap(self) -> ColormapName:
        return self._colormap

    @property
    def contrast(self) -> ContrastMode:
        return self._contrast

    @property
    def colorbar(self) -> bool:
        return self._colorbar

    @property
    def square(self) -> bool:
        """Square pixels: the user's choice, else the image's default (``ImageOpened.square``)."""
        if self._square_choice is not None:
            return self._square_choice
        opened = self._opened
        return True if opened is None else bool(opened.square)

    @property
    def levels(self) -> ImageLevels | None:
        return self._levels

    @property
    def allowance(self) -> int:
        """The temporary raise in force (bytes; 0: none)."""
        return self._allow

    @property
    def rgb(self) -> bool:
        """The image is RGB or RGBA (drawn as stored, no colormap)."""
        shape = self._shape
        return shape is not None and shape.kind in ("rgb", "rgba")

    @property
    def axis(self) -> AxisSpec | None:
        opened = self._opened
        return None if opened is None else opened.axis

    @property
    def factors(self) -> tuple[int, int] | None:
        """``(fr, fc)`` of the overview."""
        opened = self._opened
        return None if opened is None else opened.factors

    @property
    def selected(self) -> tuple[int, int] | None:
        return self._selected

    @property
    def no_room(self) -> bool:
        """The last detail was refused for lack of memory (the status says so)."""
        return self._no_room

    @property
    def overview(self) -> ImageLayer | None:
        """The overview layer to draw: the plane's own once it has something mapped, else the
        previous plane's (kept drawn while a new plane builds)."""
        ov = self._ov
        if ov is not None and ov.drawable:
            return ov.layer
        prev = self._prev
        return prev.layer if prev is not None else None

    @property
    def detail(self) -> ImageLayer | None:
        """The detail layer to draw (fully mapped)."""
        return self._detail

    @property
    def approximate(self) -> bool:
        """The overview is incomplete (the panel's "Approximate" chip)."""
        return self._phase in ("building", "stopped")

    # =========================================================================== open, close
    def open(
        self,
        file_id: int,
        path: str,
        info: NodeInfo,
        shape: ImageShape | str,
        *,
        state: ImageViewState | None = None,
    ) -> None:
        """Show plane ``state.index`` (else the first) of the image ``path`` of ``file_id``:
        ``shape`` from ``image_shape(info)``; a str is 5.1's empty-state text (phase
        ``"empty"``). ``state`` restores the session's colormap, contrast, levels, view
        rectangle, plane, part, color bar and square pixels."""
        self.close()
        self._released = False
        self._file_id = operator.index(file_id)
        self._path = normalize_path(path)
        self._info = info
        if isinstance(shape, str):
            self._shape = None
            self._empty_reason = shape
            self._set_phase("empty")
            self._emit_texts()
            self.planeShown.emit()
            return
        if not isinstance(shape, ImageShape):
            raise TypeError(f"shape must be an ImageShape or a str, not {type(shape).__name__}")
        self._shape = shape
        self._empty_reason = None
        dims = info.shape or ()
        self._index = self._valid_index(state.index if state is not None else None, dims, shape)
        complex_ = self._is_complex(info)
        part = state.part if state is not None else Selector.ABS
        self._part = (
            (part if part is not Selector.VALUE else Selector.ABS) if complex_ else (Selector.VALUE)
        )
        preferred = self._settings.image_colormap()
        if state is not None:
            self._colormap = state.colormap
            self._contrast = state.contrast
            self._colorbar = state.colorbar
            self._square_choice = state.square
            self._restore = state.rect
            if state.contrast in ("custom", "visible") and state.levels is not None:
                self._levels = state.levels
                self._raw = state.levels
                self._base = state.levels.base
        else:
            self._colormap = default_colormap(info, shape, preferred)
            self._contrast = self._settings.image_contrast()
            self._colorbar = self._settings.image_colorbar()
            self._square_choice = None
            self._restore = None
        self._max_pixels = min(
            imaging.OVERVIEW_MAX_PIXELS, max(1, self._budget.limit(PLOT_BUFFERS) // 10)
        )
        self.settingsChanged.emit()
        self._send_open()

    def close(self) -> ImageViewState | None:
        """Cancel every request and job of the image, release every lease and return the state
        to keep for the dataset (None when nothing was shown)."""
        state = self._state()
        had = self._phase != "idle" or self._shape is not None
        if had:
            self._port.cancel(self._view)
            self._port.cancel(self._rview)
        if self._allow:
            self._port.end_raise(self._view)  # a raise belongs to the image it was granted for
            self._allow = 0
        self._reset_image(keep_prev=False)
        self._file_id = -1
        self._path = ""
        self._info = None
        self._shape = None
        self._empty_reason = None
        self._index = ()
        self._part = Selector.VALUE
        self._base = None
        self._levels = None
        self._raw = None
        self._restore = None
        self._rect = None
        self._square_choice = None
        self._error = None
        # the selected and hovered pixels belong to the image closed: never carried to the next
        # one (its Copy, Show Pixel in Data and readout would name another dataset's pixel)
        self._selected = None
        self._hovered = None
        self._stored_known = False
        self._stored = None
        self._banners.clear()
        self._set_phase("idle")
        self._emit_texts()
        return state

    def release(self) -> None:
        """Close and drop every later reply (``ImagePanel.release()``)."""
        self.close()
        self._released = True

    def retry(self) -> None:
        """Open the plane again (Retry of the error state or a banner, a refreshed file, a
        worker that came back); the view rectangle is kept."""
        if self._shape is None or self._info is None:
            return
        rect = self._rect
        self._reset_image(keep_prev=False)
        self._restore = rect
        self._error = None
        self._send_open()

    def raise_budget(self, amount: int) -> None:
        """Show with a temporary memory raise of ``amount`` bytes (an approved raise bumps)."""
        self._allow = max(0, operator.index(amount))
        self.retry()

    def stop_raise(self) -> None:
        """End the raise (Stop Raise): later requests carry none."""
        if self._allow == 0:
            return
        self._allow = 0
        self._port.end_raise(self._view)
        self._drop_banner(BANNER_RAISE_HELD)

    # =========================================================================== view
    def on_view(self, rect: ViewRect, target: tuple[int, int]) -> None:
        """The canvas shows ``rect`` on ``target = (rows, cols)`` device pixels (3.4): ask for
        the detail this view needs (or none)."""
        if not isinstance(rect, ViewRect):
            raise TypeError("rect must be a ViewRect")
        self._rect = rect
        self._target = (max(0, int(target[0])), max(0, int(target[1])))
        self._update_detail()
        self._emit_texts()

    def set_square(self, on: bool) -> None:
        """Square pixels or stretched (Image > Square Pixels): later regions follow; no
        rebuild."""
        on = bool(on)
        if on == self.square and self._square_choice is not None:
            return
        self._square_choice = on
        self.settingsChanged.emit()
        self._emit_texts()

    def set_colormap(self, name: ColormapName) -> None:
        """Choose the colormap; it becomes the ``image/colormap`` setting (7 #4)."""
        if name not in COLORMAP_NAMES:
            raise ValueError(f"unknown colormap {name!r}")
        if name == self._colormap:
            return
        diverging = "diverging" in (name, self._colormap)
        self._colormap = name
        try:
            self._settings.set_image_colormap(name)
        except (ValueError, TypeError):
            log.warning("image: could not save the colormap %r", name)
        self.settingsChanged.emit()
        raw = self._raw
        if diverging and raw is not None and self._contrast != "custom" and not self.rgb:
            self._adopt_levels(self._symmetric(raw) if name == "diverging" else raw, force=True)

    def set_contrast(self, mode: ContrastMode, texts: tuple[str, str] | None = None) -> None:
        """Choose the contrast: ``"auto"`` and ``"minmax"`` become the ``image/contrast``
        setting; ``"visible"`` is computed once from what is shown; ``"custom"`` takes the
        typed Low and High (``texts``; None keeps the current levels). ``ValueError`` with the
        5.1 text when Low is not below High (or not a number); nothing changes then."""
        if mode not in CONTRAST_MODES:
            raise ValueError(f"unknown contrast mode {mode!r}")
        if self.rgb:
            return
        if mode == "custom":
            levels = self._levels if texts is None else self._parse_custom(texts)
            self._contrast = "custom"
            self.settingsChanged.emit()
            if levels is not None:
                self._raw = levels
                self._adopt_levels(levels, force=True)
            return
        self._contrast = mode
        if mode in ("auto", "minmax"):
            try:
                self._settings.set_image_contrast(mode)
            except (ValueError, TypeError):
                log.warning("image: could not save the contrast %r", mode)
        self.settingsChanged.emit()
        self._recompute_levels(force=True)

    def fit_contrast_visible(self) -> None:
        """Fit Contrast to Visible Area: percentiles of what is shown now, once (7 #5)."""
        self.set_contrast("visible")

    def set_colorbar(self, on: bool) -> None:
        """Show or hide the color bar (the ``image/colorbar`` setting)."""
        on = bool(on)
        if on == self._colorbar:
            return
        self._colorbar = on
        try:
            self._settings.set_image_colorbar(on)
        except (ValueError, TypeError):
            log.warning("image: could not save the color bar choice")
        self.settingsChanged.emit()

    def set_index(self, index: tuple[int, ...]) -> None:
        """Show another plane of a stack (bumps, rebuilds; the view, colormap and contrast mode
        stay; the selected pixel's stored value is asked again)."""
        shape, info = self._shape, self._info
        if shape is None or info is None:
            return
        new = self._valid_index(tuple(index), info.shape or (), shape)
        if new == self._index:
            return
        self._index = new
        self._new_plane()

    def set_dims(self, row_dim: int, col_dim: int) -> None:
        """Show another pair of dimensions of a stack as the plane (the slice bar's pickers):
        bumps and rebuilds; the selection is cleared and the view fitted."""
        shape, info = self._shape, self._info
        if shape is None or info is None or shape.kind != "stack":
            return
        dims = info.shape or ()
        row_dim, col_dim = operator.index(row_dim), operator.index(col_dim)
        if (row_dim, col_dim) == (shape.row_dim, shape.col_dim):
            return
        if not (0 <= row_dim < len(dims) and 0 <= col_dim < len(dims)) or row_dim == col_dim:
            raise ValueError(f"({row_dim}, {col_dim}) are not two dimensions of {dims}")
        sliders = tuple(d for d in range(len(dims)) if d not in (row_dim, col_dim))
        self._shape = ImageShape("stack", row_dim, col_dim, None, sliders)
        self._index = self._valid_index(self._index, dims, self._shape)
        self._selected = None
        self._stored_known = False
        self._restore = None
        self._reset_image(keep_prev=False)
        self._send_open()

    def set_part(self, part: Selector) -> None:
        """The complex part drawn (bumps and rebuilds)."""
        part = Selector(part)
        info = self._info
        if info is None or not self._is_complex(info) or part is Selector.VALUE:
            return
        if part == self._part:
            return
        self._part = part
        self.settingsChanged.emit()
        self._new_plane()

    def stop_overview(self) -> None:
        """Stop the overview build (the task's Cancel): phase ``"stopped"``, rows kept."""
        if self._phase == "building":
            self._port.stop_overview(self._view)

    def rebuild_overview(self) -> None:
        """Build Overview Again (a new build)."""
        if self._opened is None or self._phase not in ("stopped", "ready"):
            return
        self._drop_banner(BANNER_STOPPED)
        self._drop_banner(BANNER_WORKER_CRASHED)
        self._drop_banner(BANNER_WORKER_UNAVAILABLE)
        self._crashed = False
        if self._opened.flow in ("constant", "detail_only"):
            self.retry()
            return
        self._port.rebuild_overview(self._view)
        self._set_phase("building")
        self._emit_texts()

    # =========================================================================== readout
    def hover(self, pixel: tuple[int, int] | None) -> None:
        """The pointer is over data pixel ``(row, col)`` (None: off the image)."""
        self._hovered = None if pixel is None else (int(pixel[0]), int(pixel[1]))
        self._emit_texts()

    def select(self, pixel: tuple[int, int] | None) -> None:
        """Select a pixel (None clears) and ask for its stored value (3.4 #6)."""
        if pixel is None:
            self._selected = None
            self._stored_known = False
            self._stored = None
            self._emit_texts()
            return
        row, col = int(pixel[0]), int(pixel[1])
        opened = self._opened
        if opened is None or not (0 <= row < opened.rows and 0 <= col < opened.cols):
            return
        self._selected = (row, col)
        self._stored_known = False
        self._stored = None
        self._request_pixel()
        self._emit_texts()

    def selected_index(self) -> tuple[int, ...] | None:
        """The full N-D index of the selected pixel (channel dimension 0), or None."""
        sel = self._selected
        return None if sel is None else self._pixel_index(*sel)

    def copy_text(self) -> str | None:
        """``row\\tcolumn\\tvalue`` of the selected pixel (its stored value once known, else the
        drawn one); None without a selection."""
        sel = self._selected
        opened = self._opened
        if sel is None or opened is None:
            return None
        row, col = sel
        if self._stored_known:
            value = self._stored
        else:
            found = self._drawn_value(row, col)
            if found is None:
                return None
            value = found[0]
        try:
            body = self._value_body(row, col, value)
        except (TypeError, ValueError):
            body = str(value)
        return f"{row}\t{col}\t{body}"

    def readout_text(self) -> str:
        """The readout line (5.1)."""
        return self._readout

    def status_text(self) -> str:
        """The status line (5.1)."""
        return self._status

    def level_texts(self) -> tuple[str, str]:
        """The low and high level texts (the color bar's and the Low / High fields')."""
        levels, axis = self._levels, self.axis
        if levels is None or axis is None:
            return ("", "")
        return levels.texts(axis, self._fmt())

    def description(self) -> str:
        """The canvas' accessible description (5.4): "{rows:,} × {cols:,} pixels;
        {colormap}; contrast {lo} to {hi}; {status}", plus the selected pixel's readout."""
        opened = self._opened
        if opened is None or self._phase not in _SHOWN:
            return self._status
        parts = [f"{opened.rows:,} × {opened.cols:,} pixels"]
        if not self.rgb:
            parts.append(COLORMAP_TEXTS[self._colormap])
            lo, hi = self.level_texts()
            if lo or hi:
                parts.append(f"contrast {lo} to {hi}")
        parts.append(self._status)
        text = "; ".join(p for p in parts if p)
        if self._selected is not None:
            text = f"{text}; {self._selected_text()}"
        return text

    def restore_rect(self) -> ViewRect | None:
        """The view rectangle to show once the image is sized (the session's state), taken
        once."""
        rect, self._restore = self._restore, None
        return rect

    def mapping_pending(self) -> bool:
        """Values wait to be mapped to indices (the 0 ms mapping timer runs), or a region is in
        flight."""
        return bool(self._jobs) or self._map_timer.isActive() or self._flight is not None

    def needs_worker(self) -> bool:
        """The image waits for the background worker (flow ``"detail_only"``, or a build the
        worker became unavailable for): a worker that is ready again should :meth:`retry`. A
        crashed build is not waiting: the client respawns a crashed worker by itself, and an
        automatic retry would repeat a crash that the data causes until the worker is retired;
        its banner's Retry is the user's (5.1, as the plot's)."""
        return BANNER_WORKER_UNAVAILABLE in self._banners

    # =========================================================================== banners
    def banners(self) -> tuple[ImageBanner, ...]:
        """The late banners shown, in strip order."""
        return tuple(self._banners[k] for k in BANNER_ORDER if k in self._banners)

    def banner_action(self, kind: str, action_id: str) -> None:
        """A banner's button: Build Overview Again, Retry, Stop Raise (Details, Copy and Restart
        Background Worker are the panel's)."""
        if action_id == ACTION_BUILD_AGAIN:
            self.rebuild_overview()
        elif action_id == ACTION_STOP_RAISE:
            self.stop_raise()
        elif action_id == ACTION_RETRY:
            if kind == BANNER_READ_FAILURE:
                self._drop_banner(BANNER_READ_FAILURE)
                self._refused.clear()
                self._failed_want = None
                self._update_detail(force=True)
                self._emit_texts()
            elif kind == BANNER_WORKER_CRASHED:
                self.rebuild_overview()

    def dismiss_banner(self, kind: str) -> None:
        """The banner's close button."""
        self._drop_banner(kind)

    # =========================================================================== state
    def _state(self) -> ImageViewState | None:
        shape = self._shape
        if shape is None:
            return None
        keep = self._contrast in ("custom", "visible")
        return ImageViewState(
            colormap=self._colormap,
            contrast=self._contrast,
            levels=self._levels if keep else None,
            rect=self._rect,
            index=self._index,
            part=self._part,
            colorbar=self._colorbar,
            square=self._square_choice,
        )

    @staticmethod
    def _is_complex(info: NodeInfo) -> bool:
        dti = info.dtype_info
        if dti is None:
            return False
        rd = dti.read_dtype
        return bool(dti.is_complex) or (rd is not None and rd.kind == "c")

    @staticmethod
    def _valid_index(
        index: tuple[int, ...] | None, dims: tuple[int, ...], shape: ImageShape
    ) -> tuple[int, ...]:
        out = [0] * len(dims)
        if index is not None and len(index) == len(dims):
            for d in shape.slider_dims:
                out[d] = min(max(0, operator.index(index[d])), max(0, dims[d] - 1))
        return tuple(out)

    def _pixel_index(self, row: int, col: int) -> tuple[int, ...]:
        shape = self._shape
        index = list(self._index)
        if shape is not None and index:
            index[shape.row_dim] = row
            index[shape.col_dim] = col
            if shape.channel_dim is not None:
                index[shape.channel_dim] = 0
        return tuple(index)

    def _fmt(self) -> NumberFormat:
        try:
            return self._settings.number_format()
        except (ValueError, TypeError):
            return NumberFormat()

    def _name(self) -> str:
        return display_text(posixpath.basename(self._path.rstrip("/")) or "/")

    # =========================================================================== requests
    def _send_open(self) -> None:
        shape = self._shape
        if shape is None:
            return
        self._gen = self._port.bump(self._view)
        self._rgen = self._port.bump(self._rview)
        request = ImageRequest(
            self._view,
            self._gen,
            self._file_id,
            self._path,
            shape,
            self._index,
            self._part,
            self._max_pixels,
            self._allow,
        )
        self._set_phase("loading")
        self._emit_texts()
        self._port.open(request)

    def _new_plane(self) -> None:
        """A plane or part change: bump and rebuild, keeping the old overview drawn."""
        rect = self._rect
        self._reset_image(keep_prev=True)
        self._rect = rect
        self._stored_known = False
        self._stored = None
        self._send_open()
        if self._selected is not None:
            self._request_pixel()

    def _request_pixel(self) -> None:
        sel, opened = self._selected, self._opened
        shape = self._shape
        if sel is None or shape is None or self._phase in ("idle", "empty", "error"):
            return
        channels = 0 if opened is None else opened.channels
        if opened is None and shape.channel_dim is not None and self._info is not None:
            channels = int((self._info.shape or ())[shape.channel_dim])
        self._port.request_pixel(
            PixelRequest(
                self._view,
                self._gen,
                self._file_id,
                self._path,
                self._pixel_index(*sel),
                channels,
                self._part,
            )
        )

    # =========================================================================== reset
    def _reset_image(self, *, keep_prev: bool) -> None:
        """Drop the plane's layers, requests and leases (a new open follows or not)."""
        self._map_timer.stop()
        self._jobs.clear()
        if keep_prev and self._ov is not None and self._ov.drawable:
            self._drop_prev()
            self._prev = self._ov
        else:
            self._drop_prev()
            self._drop_overview(self._ov)
        self._ov = None
        self._drop_flight()
        self._pending = None
        self._clear_detail(emit=False)
        if self._lease is not None:
            self._lease.release()
            self._lease = None
        if self._opened_lease is not None:
            self._opened_lease.release()
            self._opened_lease = None
        self._opened = None
        self._rows_done = 0
        self._rows_total = 0
        self._stats = None
        self._crashed = False
        self._no_room = False
        self._too_large = None
        self._refused.clear()
        self._failed_want = None
        self._plane_announced = False
        self._hovered = None
        if self._contrast not in ("custom", "visible"):
            self._levels = None
            self._raw = None
            self._base = None
        for kind in (
            BANNER_WORKER_CRASHED,
            BANNER_WORKER_UNAVAILABLE,
            BANNER_STOPPED,
            BANNER_READ_FAILURE,
            BANNER_RAISE_HELD,
        ):
            self._banners.pop(kind, None)
        self.bannerChanged.emit(None)
        self.layersChanged.emit()

    @staticmethod
    def _drop_overview(ov: _Overview | None) -> None:
        if ov is not None and ov.lease is not None:
            ov.lease.release()
            ov.lease = None

    def _drop_prev(self) -> None:
        prev, self._prev = self._prev, None
        self._drop_overview(prev)

    # =========================================================================== service slots
    def _current(self, view: ViewKey, gen: int) -> bool:
        return not self._released and view == self._view and gen == self._gen

    @guarded
    def _on_opened(self, opened: object) -> None:
        if not isinstance(opened, ImageOpened) or not self._current(opened.view, opened.gen):
            return
        if self._phase != "loading" or opened.file_id != self._file_id:
            return
        channels = int(opened.channels)
        fr, fc = opened.factors
        orows, ocols = imaging.reduced_shape(opened.rows, opened.cols, fr, fc)
        constant = opened.flow == "constant" and opened.overview is not None
        if opened.flow == "detail_only":
            nbytes = 0
        elif channels:
            nbytes = orows * ocols * (channels if constant else 4)
        else:
            nbytes = orows * ocols * _GRAY_BYTES
        lease = self._reserve_overview(nbytes)
        if isinstance(lease, BudgetExceededError):
            self._overview_refused(lease)
            return
        try:
            self._opened_lease = self._budget.reserve(
                DECODED_STRINGS, max(0, int(opened.nbytes)), force=True
            )
        except BudgetExceededError:  # force never refuses; kept for type checkers
            self._opened_lease = None
        self._opened = opened
        self._rows_total = opened.rows
        if opened.flow != "detail_only":
            self._ov = self._new_overview(opened, orows, ocols, lease)
        else:
            lease.release()
        if opened.flow == "constant":
            self._stats = opened.stats
            self._rows_done = opened.rows
            self._set_phase("ready")
        elif opened.flow == "detail_only":
            self._set_phase("ready")
            self._set_banner(
                ImageBanner(
                    BANNER_WORKER_UNAVAILABLE,
                    WORKER_UNAVAILABLE_TEXT,
                    ((ACTION_RESTART_WORKER, "Restart Background Worker"),),
                    "warning",
                )
            )
        else:
            self._set_phase("building")
        if self._allow > 0:
            self._set_banner(
                ImageBanner(
                    BANNER_RAISE_HELD,
                    raise_held_text(self._allow),
                    ((ACTION_STOP_RAISE, "Stop Raise"),),
                    "info",
                )
            )
        self.openedChanged.emit()
        ov = self._ov
        if constant and ov is not None:
            self._place_constant(ov, opened)
        if opened.flow == "detail_only":
            self._announce_plane()
        self._update_detail()
        self._emit_texts()

    def _reserve_overview(self, nbytes: int) -> BudgetLease | BudgetExceededError:
        """The overview's ``plot_buffers`` reservation (no borrow), or the refusal; with a
        raise in force the raise counts as room beyond the account (as core counts an
        allowance)."""
        try:
            return self._budget.reserve(PLOT_BUFFERS, nbytes)
        except BudgetExceededError as exc:
            refusal = exc
        if self._prev is not None:  # the previous plane's overview gives way first
            self._drop_prev()
            self.layersChanged.emit()
            try:
                return self._budget.reserve(PLOT_BUFFERS, nbytes)
            except BudgetExceededError as exc:
                refusal = exc
        if self._allow > 0 and nbytes <= refusal.available + self._allow:
            return self._budget.reserve(PLOT_BUFFERS, nbytes, force=True)
        return refusal

    def _overview_refused(self, refusal: BudgetExceededError) -> None:
        """3.8: halve the overview's pixels and open again, down to ``OVERVIEW_MIN_PIXELS``;
        then the error state with the raise offer (the refusal's own needed and available
        bytes)."""
        half = self._max_pixels // 2
        if half >= imaging.OVERVIEW_MIN_PIXELS:
            self._max_pixels = half
            self._send_open()
            return
        exc = BudgetExceededError(refusal.needed, refusal.available, account=PLOT_BUFFERS)
        self._fail(error_info(exc, object_path=self._path))

    def _new_overview(
        self, opened: ImageOpened, orows: int, ocols: int, lease: BudgetLease
    ) -> _Overview:
        channels = int(opened.channels)
        fr, fc = opened.factors
        given = opened.overview if opened.flow == "constant" else None
        want = (orows, ocols, channels) if channels else (orows, ocols)
        if given is not None and _adoptable(given, want):
            # the constant flow's complete overview is used as it is (no second copy)
            index = None if channels else np.zeros((orows, ocols), dtype=np.uint8)
            layer = ImageLayer(given, index, 0, 0, fr, fc, 0, bool(channels))
        elif channels:
            values: NDArray[Any] = np.zeros(
                (orows, ocols, channels if opened.flow == "constant" else 4), dtype=np.uint8
            )
            layer = ImageLayer(values, None, 0, 0, fr, fc, 0, True)
        else:
            values = np.full((orows, ocols), np.nan, dtype=np.float32)
            index = np.zeros((orows, ocols), dtype=np.uint8)
            layer = ImageLayer(values, index, 0, 0, fr, fc, 0, False)
        return _Overview(layer, lease, np.zeros(orows, dtype=np.bool_))

    def _place_constant(self, ov: _Overview, opened: ImageOpened) -> None:
        overview = opened.overview
        if overview is None:
            return
        layer = ov.layer
        if layer.values is not overview:
            src = np.asarray(overview)
            if src.shape == layer.values.shape:
                layer.values[...] = src
        if not layer.rgb:
            layer.offset = opened.offset
            ov.offset_known = True
        ov.built[:] = True
        self._place_done(ov)

    def _place_done(self, ov: _Overview) -> None:
        """Rows placed: map them (gray) or show them (RGB)."""
        if ov.layer.rgb:
            ov.drawable = True
            self._announce_plane()
            self.layersChanged.emit()
            return
        if self._base is None:
            self._base = ov.layer.offset
        self._recompute_levels(force=False, remap=False)
        self._queue(ov.layer, 0, ov.layer.values.size, "overview")

    @guarded
    def _on_updated(self, update: object) -> None:
        if not isinstance(update, ImageUpdate) or not self._current(update.view, update.gen):
            return
        ov, opened = self._ov, self._opened
        if opened is None or ov is None or self._phase not in ("building", "stopped", "ready"):
            return
        if update.part is not None:
            self._place_part(ov, update.part, update.build_id)
        done = update.done
        if done is not None:
            # One level pass for the whole batch, not one per part: the end of a build that
            # finished out of order brings a part per run of rows (CI run 19: I1 stalled
            # 211 ms on the Linux runner with the UI thread in these per-part percentiles).
            placed = [
                rows
                for part in done.parts
                if (rows := self._place_part(ov, part, update.build_id, levels=False)) is not None
            ]
            if placed and not self._recompute_levels(force=False, remap=True):
                width = ov.layer.values.shape[1]
                for a, b in placed:
                    self._queue(ov.layer, a * width, b * width, "overview")
            self._place_end(ov, done)
        if update.phase == "complete":
            self._drop_banner(BANNER_STOPPED)
            self._set_phase("ready")
        elif update.phase == "stopped":
            self._set_phase("stopped")
            self._set_banner(
                ImageBanner(
                    BANNER_STOPPED,
                    stopped_text(build_percent(self._rows_done, self._rows_total)),
                    ((ACTION_BUILD_AGAIN, "Build Overview Again"),),
                    "info",
                )
            )
            self._announce_plane()
        elif self._phase != "building":
            self._set_phase("building")
        self._emit_texts()

    def _place_part(
        self, ov: _Overview, part: OverviewPart, build_id: int, *, levels: bool = True
    ) -> tuple[int, int] | None:
        """Place ``part``'s rows in the overview. With ``levels`` the contrast levels follow
        and the rows are queued for mapping (``None`` returned); without, the caller does both
        once for a batch: the rows placed come back (``None`` when none or an RGB part)."""
        layer = ov.layer
        if build_id != ov.build_id:
            if (
                ov.build_id >= 0
                and not layer.rgb
                and ov.offset_known
                and (part.offset != layer.offset)
            ):
                layer.values[...] = np.nan  # another build's offset: its rows start again
                if layer.index is not None:
                    layer.index[...] = imaging.NAN_INDEX
                ov.built[:] = False
                ov.offset_known = False
            if ov.build_id >= 0:
                self._rows_done = 0  # a new build's progress
            ov.build_id = build_id
        values = np.asarray(part.values)
        n = int(values.shape[0]) if values.ndim else 0
        a = int(part.row0)
        b = min(a + n, layer.values.shape[0])
        self._rows_done = max(self._rows_done, int(part.rows_done))
        self._rows_total = max(1, int(part.rows_total))
        self._stats = part.stats
        if b <= a:
            return None
        if layer.rgb:
            channels = values.shape[2] if values.ndim == 3 else 0
            if channels in (3, 4) and values.shape[1] == layer.values.shape[1]:
                layer.values[a:b, :, :channels] = values[: b - a]
                if layer.values.shape[2] == 4 and channels == 3:
                    layer.values[a:b, :, 3] = 255
            ov.built[a:b] = True
            ov.drawable = True
            self._announce_plane()
            self.layersChanged.emit()
            return None
        if values.ndim != 2 or values.shape[1] != layer.values.shape[1]:
            log.warning("image: an overview part of shape %s does not fit", values.shape)
            return None
        if not ov.offset_known:
            layer.offset = part.offset
            ov.offset_known = True
        layer.values[a:b] = values[: b - a]
        ov.built[a:b] = True
        if self._base is None:
            self._base = layer.offset
        if not levels:
            return a, b
        if self._recompute_levels(force=False, remap=True):
            return None  # every layer is re-mapped
        width = layer.values.shape[1]
        self._queue(layer, a * width, b * width, "overview")
        return None

    def _place_end(self, ov: _Overview, done: OverviewDone) -> None:
        self._stats = done.stats
        self._rows_done = max(self._rows_done, int(done.rows_total))
        self._rows_total = max(1, int(done.rows_total))
        if self._contrast == "minmax":
            self._recompute_levels(force=False, remap=True)
        if ov.layer.rgb:
            ov.drawable = True
            self._announce_plane()
            self.layersChanged.emit()

    @guarded
    def _on_failed(self, failed: object) -> None:
        if not isinstance(failed, ImageFailed) or self._released:
            return
        err = failed.error
        if failed.op == "region":
            self._region_failed(failed)
            return
        if not self._current(failed.view, failed.gen):
            return
        if failed.op == "open":
            if err.kind != "Cancelled":
                self._fail(err)
            return
        if failed.op == "overview":
            self._overview_failed(err)
        # "pixel": the selected pixel keeps its drawn value

    def _overview_failed(self, err: ErrorInfo) -> None:
        if err.kind == "Cancelled" or self._phase not in ("building", "stopped", "ready"):
            return
        built = self._ov is not None and bool(self._ov.built.any())
        if err.kind in ("WorkerCrashed", "WorkerRestarted"):
            self._crashed = True
            self._set_banner(
                ImageBanner(
                    BANNER_WORKER_CRASHED,
                    crashed_text(self._name()),
                    _ERROR_ACTIONS,
                    "warning",
                    err,
                )
            )
            self._set_phase("stopped")
        elif err.kind == "WorkerUnavailable":
            self._set_banner(
                ImageBanner(
                    BANNER_WORKER_UNAVAILABLE,
                    WORKER_UNAVAILABLE_TEXT,
                    ((ACTION_RESTART_WORKER, "Restart Background Worker"),),
                    "warning",
                    err,
                )
            )
            self._set_phase("stopped")
        elif err.kind in _RAISE_KINDS or not built:
            self._fail(err)  # 5.1 "Error": the build failed at once (or wants a raise)
            return
        else:
            self._set_banner(
                ImageBanner(BANNER_READ_FAILURE, READ_FAILURE_TEXT, _ERROR_ACTIONS, "warning", err)
            )
            self._set_phase("stopped")
        self._announce_plane()
        self._emit_texts()

    def _fail(self, err: ErrorInfo) -> None:
        self._error = err
        self._map_timer.stop()
        self._jobs.clear()
        self._drop_prev()
        self._drop_overview(self._ov)
        self._ov = None
        self._drop_flight()
        self._pending = None
        self._clear_detail(emit=False)
        self._set_phase("error")
        self.layersChanged.emit()
        self._announce_plane()
        self._emit_texts()

    @guarded
    def _on_pixel(self, value: object) -> None:
        if not isinstance(value, PixelValue) or not self._current(value.view, value.gen):
            return
        sel = self._selected
        if sel is None or tuple(value.index) != self._pixel_index(*sel):
            return
        self._stored = value.value
        self._stored_known = True
        self._emit_texts()

    # =========================================================================== detail
    def _update_detail(self, *, force: bool = False) -> None:
        """Compute the region the view wants and ask for it (single flight)."""
        opened = self._opened
        if opened is None or self._phase not in _SHOWN or self._rect is None:
            return
        want = self._want(stride=1)
        if not isinstance(want, _Want):
            self._pending = None
            if want == _NO_ROOM:
                self._no_room = True
            else:
                self._no_room = False
                self._drop_far_detail()
            return
        if self._flight is not None:
            if self._flight.want.key != want.key:
                self._pending = want
            else:
                self._pending = None
            return
        if not force and self._satisfied(want):
            self._pending = None
            return
        self._send(want)

    def _want(self, *, stride: int, retried: bool = False) -> _Want | str | None:
        """The region the current view needs at stride ``stride`` or more (3.4 #2-#3), or
        why there is none: ``_NO_ROOM`` (the rooms are below ``DETAIL_MIN_PIXELS``),
        ``_OVERVIEW_FINE`` (the overview is at least as fine), None (nothing visible). No
        side effects."""
        opened, rect = self._opened, self._rect
        if opened is None or rect is None:
            return None
        rows, cols = opened.rows, opened.cols
        th, tw = self._target
        if th <= 0 or tw <= 0:
            return None
        r0 = max(0, math.floor(rect.r0))
        r1 = min(rows, math.ceil(rect.r1))
        c0 = max(0, math.floor(rect.c0))
        c1 = min(cols, math.ceil(rect.c1))
        if r1 <= r0 or c1 <= c0:
            return None
        bpp = int(opened.channels) if opened.channels else _GRAY_BYTES
        plot_room = self._budget.available(PLOT_BUFFERS)
        scratch_room = self._budget.available(READ_SCRATCH, borrow=True) - SCRATCH_RESERVE
        cap = min(imaging.DETAIL_MAX_PIXELS, plot_room // bpp, scratch_room // _SCRATCH_BYTES)
        if cap < min(imaging.DETAIL_MIN_PIXELS, th * tw):
            return _NO_ROOM
        s = max(1, stride)
        while _ceil_div(th, s) * _ceil_div(tw, s) > cap:
            s += 1
        eth, etw = _ceil_div(th, s), _ceil_div(tw, s)
        kr, kc = imaging.reduce_factors(r1 - r0, c1 - c0, eth, etw, square=self.square)
        fr, fc = opened.factors
        if self._ov is not None and kr >= fr and kc >= fc:
            return _OVERVIEW_FINE
        r0s, c0s = (r0 // kr) * kr, (c0 // kc) * kc
        r1s = min(rows, _ceil_div(r1, kr) * kr)
        c1s = min(cols, _ceil_div(c1, kc) * kc)
        orows, ocols = imaging.reduced_shape(r1s - r0s, c1s - c0s, kr, kc)
        return _Want(r0s, r1s, c0s, c1s, kr, kc, s, orows * ocols * bpp, retried)

    def _satisfied(self, want: _Want) -> bool:
        """The drawn detail already covers ``want`` at least as finely, or the same request
        was answered "too large" / refused / failed."""
        key = want.key
        if key == self._too_large or key in self._refused:
            return True
        if self._failed_want is not None and self._failed_want.key == key:
            return True
        d = self._detail
        if d is None:
            return False
        dr0, dr1 = d.data_rows()
        dc0, dc1 = d.data_cols()
        opened = self._opened
        if opened is not None:
            dr1, dc1 = min(dr1, opened.rows), min(dc1, opened.cols)
        return (
            dr0 <= want.r0
            and want.r1 <= dr1
            and dc0 <= want.c0
            and want.c1 <= dc1
            and d.kr <= want.kr
            and d.kc <= want.kc
        )

    def _send(self, want: _Want) -> None:
        """Grow the detail lease by the new layer (no borrow) and send the request; a refused
        grow clears the old detail and tries again, then retries once at stride 2s (3.4 #5)."""
        if not self._grow(want.nbytes):
            if self._detail is not None:
                self._clear_detail(emit=True)
            if not self._grow(want.nbytes):
                self._refusal(want)
                return
        opened, shape = self._opened, self._shape
        if opened is None or shape is None:
            self._shrink_back()
            return
        self._seq += 1
        ov = self._ov
        offset: int | float | None
        if opened.channels or imaging.exact_in_float32(self._read_dtype()):
            offset = 0
        elif ov is not None and ov.offset_known:
            offset = ov.layer.offset
        else:
            offset = self._base
        request = RegionRequest(
            self._rview,
            self._rgen,
            self._seq,
            self._file_id,
            self._path,
            shape,
            self._index,
            self._part,
            want.r0,
            want.r1,
            want.c0,
            want.c1,
            want.kr,
            want.kc,
            offset,
            self._allow,
        )
        self._flight = _Flight(want, self._seq)
        self._no_room = False
        self._port.request_region(request)

    def _grow(self, nbytes: int) -> bool:
        lease = self._lease
        if lease is None:
            try:
                self._lease = self._budget.reserve(PLOT_BUFFERS, nbytes)
            except BudgetExceededError:
                return False
            return True
        return lease.grow(nbytes)

    def _refusal(self, want: _Want) -> None:
        """A refused region (the grow, or the service's ``BudgetExceededError``): once more at
        stride 2s, then the "not enough memory" status (3.4 #4); never a raise offer."""
        if len(self._refused) >= 64:
            self._refused.clear()
        self._refused.add(want.key)
        if not want.retried:
            again = self._want(stride=2 * want.stride, retried=True)
            if isinstance(again, _Want):
                self._send(again)
                return
        self._no_room = True
        self._emit_texts()

    def _shrink_back(self) -> None:
        """The flight's bytes leave the detail lease (dropped, failed, cancelled)."""
        lease = self._lease
        if lease is not None and not lease.released:
            lease.shrink(min(lease.nbytes, self._detail_bytes))

    def _drop_flight(self) -> None:
        flight, self._flight = self._flight, None
        if flight is not None:
            self._jobs = deque(j for j in self._jobs if j.which != "flight")
            self._shrink_back()

    def _clear_detail(self, *, emit: bool) -> None:
        """Forget the drawn detail (the overview shows there) and its bytes."""
        if self._detail is None and self._detail_bytes == 0:
            return
        self._detail = None
        self._jobs = deque(j for j in self._jobs if j.which != "detail")
        lease = self._lease
        drawn = self._detail_bytes
        self._detail_bytes = 0
        if lease is not None and not lease.released:
            lease.shrink(max(0, lease.nbytes - drawn))
        if emit:
            self.layersChanged.emit()

    def _drop_far_detail(self) -> None:
        """No region is wanted: a drawn detail that no longer overlaps the view is let go (one
        that still covers part of it stays, 3.4 #3)."""
        d, rect = self._detail, self._rect
        if d is None or rect is None:
            return
        r0, r1 = d.data_rows()
        c0, c1 = d.data_cols()
        if not (r0 < rect.r1 and rect.r0 < r1 and c0 < rect.c1 and rect.c0 < c1):
            self._clear_detail(emit=True)

    def _next_request(self) -> None:
        """After a flight ended: send the pending region, or what the view wants now."""
        pending, self._pending = self._pending, None
        if pending is not None and self._opened is not None and self._phase in _SHOWN:
            want = self._want(stride=1)
            if isinstance(want, _Want) and not self._satisfied(want):
                self._send(want)
                return
            if want == _NO_ROOM:
                self._no_room = True
        self._emit_texts()

    @guarded
    def _on_region_part(self, part: object) -> None:
        flight = self._flight
        if not isinstance(part, RegionPart) or flight is None or self._released:
            return
        if part.view != self._rview or part.gen != self._rgen or part.seq != flight.seq:
            return
        values = np.asarray(part.values)
        layer = self._flight_layer(flight, part.offset)
        if layer is None:
            return
        n = int(values.shape[0]) if values.ndim else 0
        a = int(part.row0)
        b = min(a + n, layer.values.shape[0])
        if b <= a:
            return
        if layer.rgb:
            ch = min(layer.values.shape[2], values.shape[2] if values.ndim == 3 else 0)
            layer.values[a:b, :, :ch] = values[: b - a, :, :ch]
        else:
            if values.ndim != 2 or values.shape[1] != layer.values.shape[1]:
                return
            layer.values[a:b] = values[: b - a]
            flight.rows_in += b - a
            if self._base is None:
                self._base = layer.offset
            if self._ov is None and self._recompute_levels(force=False, remap=True):
                return  # a detail-only image: Auto follows its bands; everything is re-mapped
            width = layer.values.shape[1]
            self._queue(layer, a * width, b * width, "flight")
            return
        flight.rows_in += b - a

    def _flight_layer(self, flight: _Flight, offset: int | float) -> ImageLayer | None:
        """The NaN-filled buffer the worker's parts fill (its bytes were grown when sent)."""
        if flight.layer is not None:
            return flight.layer
        opened = self._opened
        if opened is None:
            return None
        w = flight.want
        orows, ocols = imaging.reduced_shape(w.r1 - w.r0, w.c1 - w.c0, w.kr, w.kc)
        if opened.channels:
            values: NDArray[Any] = np.zeros((orows, ocols, int(opened.channels)), dtype=np.uint8)
            layer = ImageLayer(values, None, w.r0, w.c0, w.kr, w.kc, 0, True)
        else:
            values = np.full((orows, ocols), np.nan, dtype=np.float32)
            index = np.zeros((orows, ocols), dtype=np.uint8)
            layer = ImageLayer(values, index, w.r0, w.c0, w.kr, w.kc, offset, False)
        flight.layer = layer
        return layer

    @guarded
    def _on_region_ready(self, result: object) -> None:
        flight = self._flight
        if not isinstance(result, RegionResult) or flight is None or self._released:
            return
        if result.view != self._rview or result.gen != self._rgen or result.seq != flight.seq:
            return
        flight.done = True
        flight.route = result.route
        if result.route == "overview":
            self._too_large = flight.want.key
            self._drop_flight()
            self._next_request()
            return
        if result.route == "io":
            values = result.values
            if values is None:
                self._drop_flight()
                self._next_request()
                return
            arr = np.asarray(values)
            if arr.ndim == 3:
                layer = ImageLayer(
                    np.ascontiguousarray(arr, dtype=np.uint8), None, result.r0, result.c0,
                    result.kr, result.kc, 0, True,
                )  # fmt: skip
            else:
                arr = np.ascontiguousarray(arr, dtype=np.float32)
                index = np.zeros(arr.shape, dtype=np.uint8)
                layer = ImageLayer(
                    arr, index, result.r0, result.c0, result.kr, result.kc, result.offset, False
                )
                flight.layer = layer
                if self._base is None:
                    self._base = layer.offset
                remapped = False
                if self._levels is None or self._ov is None:
                    # the first layer, or a detail-only image whose Auto follows its regions
                    remapped = self._recompute_levels(force=False, remap=self._levels is not None)
                if not remapped:
                    self._queue(layer, 0, arr.size, "flight")
            flight.layer = layer
        elif flight.layer is None:  # a worker region with no rows at all
            self._drop_flight()
            self._next_request()
            return
        self._maybe_swap()

    def _region_failed(self, failed: ImageFailed) -> None:
        flight = self._flight
        if failed.view != self._rview or failed.gen != self._rgen or flight is None:
            return
        err = failed.error
        want = flight.want
        self._drop_flight()
        if err.kind == "Cancelled":
            self._next_request()
            return
        if err.kind in _RAISE_KINDS:
            self._refusal(want)
            if self._flight is None:
                self._next_request()
            return
        if err.kind in _WORKER_GONE:
            self._failed_want = want
            self._next_request()
            return
        self._failed_want = want
        self._set_banner(
            ImageBanner(BANNER_READ_FAILURE, READ_FAILURE_TEXT, _ERROR_ACTIONS, "warning", err)
        )
        self._next_request()

    def _maybe_swap(self) -> None:
        """Swap the flight's layer in once its result arrived and it is fully mapped (3.4 #5)."""
        flight = self._flight
        if flight is None or not flight.done or flight.layer is None:
            return
        if any(j.which == "flight" for j in self._jobs):
            return
        layer = flight.layer
        if not self._applicable(flight):
            self._drop_flight()
            self._next_request()
            return
        if not layer.rgb and self._levels is None:
            if self._base is None:
                self._base = layer.offset
            self._recompute_levels(force=False, remap=False)
            if self.levels is not None:  # found in this layer: map it first
                self._queue(layer, 0, layer.values.size, "flight")
                return
        nbytes = flight.want.nbytes
        self._flight = None
        self._detail = layer
        self.layersChanged.emit()  # the canvas draws the new layer: the old one is let go
        lease = self._lease
        if lease is not None and not lease.released:
            lease.shrink(min(lease.nbytes, nbytes))
        self._detail_bytes = nbytes
        self._next_request()
        self._emit_texts()

    def _applicable(self, flight: _Flight) -> bool:
        """3.4 #5: the result's factors are at most the wanted ones and it overlaps the view."""
        rect = self._rect
        if rect is None or self._phase not in _SHOWN:
            return False
        w = flight.want
        wanted = self._pending if self._pending is not None else self._want(stride=1)
        if isinstance(wanted, _Want) and (w.kr > wanted.kr or w.kc > wanted.kc):
            return False
        return w.r0 < rect.r1 and rect.r0 < w.r1 and w.c0 < rect.c1 and rect.c0 < w.c1

    # =========================================================================== levels
    def _read_dtype(self) -> np.dtype[Any]:
        opened = self._opened
        rd = None if opened is None else opened.column.dtype.read_dtype
        if rd is None and self._info is not None and self._info.dtype_info is not None:
            rd = self._info.dtype_info.read_dtype
        return np.dtype(rd) if rd is not None else np.dtype(np.float64)

    def _exact_dtype(self) -> bool:
        """Float32 residuals of offset 0 hold this image's values exactly: bool, (u)int8/16,
        float16/32, and the real and imaginary parts of complex64 (3.4 #6)."""
        rd = self._read_dtype()
        if rd.kind == "c":
            return rd.itemsize <= 8 and self._part in (Selector.REAL, Selector.IMAG)
        return imaging.exact_in_float32(rd)

    def _integer_kind(self) -> bool:
        opened = self._opened
        if opened is None:
            return False
        if opened.column.kind in ("int", "enum", "bitfield", "bool"):
            return True
        return self._read_dtype().kind in "iub"

    def _parse_custom(self, texts: tuple[str, str]) -> ImageLevels:
        integer = self._integer_kind()
        low = self._parse_level(texts[0], integer, LOW_NUMBER_TEXT)
        high = self._parse_level(texts[1], integer, HIGH_NUMBER_TEXT)
        if not low < high:
            raise ValueError(LOW_HIGH_TEXT)
        base = self._base
        if base is None:
            base = 0
        return ImageLevels.absolute(base, low, high)

    @staticmethod
    def _parse_level(text: str, integer: bool, message: str) -> int | float:
        t = str(text).strip().replace("−", "-")
        for ch in (",", "_", " ", " ", " ", "'"):
            t = t.replace(ch, "")
        if not t:
            raise ValueError(message)
        if integer:
            try:
                return int(t)
            except ValueError:
                pass
        try:
            number = float(t)
        except ValueError:
            raise ValueError(message) from None
        if not math.isfinite(number):
            raise ValueError(message)
        if integer and number.is_integer() and abs(number) < 2.0**63:
            return int(number)
        return number

    def _source_layers(self) -> list[ImageLayer]:
        """Gray layers whose values the Auto percentiles look at: the overview, else the
        detail, else the region in flight."""
        out: list[ImageLayer] = []
        ov = self._ov
        if ov is not None and not ov.layer.rgb and bool(ov.built.any()):
            out.append(ov.layer)
        flight = self._flight.layer if self._flight is not None else None
        out.extend(layer for layer in (self._detail, flight) if layer is not None and not layer.rgb)
        return out

    def _raw_levels(self) -> ImageLevels | None:
        """The levels the contrast mode gives now (before the diverging symmetry)."""
        base = self._base
        mode = self._contrast
        if base is None:
            return None
        if mode == "custom":
            return self._levels
        if mode == "minmax":
            stats = self._stats
            lo = None if stats is None else _python_number(stats.min)
            hi = None if stats is None else _python_number(stats.max)
            if lo is not None and hi is not None and lo <= hi:
                return ImageLevels.absolute(base, lo, hi)
            mode = "auto"  # no statistics yet: the overview's percentiles
        if mode == "visible":
            found = self._visible_levels()
            if found is not None:
                return found
        for layer in self._source_layers():
            pct = imaging.percentile_levels(layer.values)
            if pct is not None:
                d = _shift(layer.offset, base)
                return ImageLevels(base, pct[0] + d, pct[1] + d)
        return None

    def _visible_levels(self) -> ImageLevels | None:
        """Percentiles of what the view shows (the detail where it covers the view, else the
        overview), from a strided sample of at most ``PERCENTILE_SAMPLES`` values (rule 50)."""
        rect, base = self._rect, self._base
        if rect is None or base is None:
            return None
        candidates = [self._detail, self._ov.layer if self._ov is not None else None]
        for layer in candidates:
            if layer is None or layer.rgb:
                continue
            h, w = layer.shape
            i0 = max(0, math.floor((rect.r0 - layer.r0) / layer.kr))
            i1 = min(h, math.ceil((rect.r1 - layer.r0) / layer.kr))
            j0 = max(0, math.floor((rect.c0 - layer.c0) / layer.kc))
            j1 = min(w, math.ceil((rect.c1 - layer.c0) / layer.kc))
            if i1 <= i0 or j1 <= j0:
                continue
            n = (i1 - i0) * (j1 - j0)
            step = max(1, math.ceil(math.sqrt(n / imaging.PERCENTILE_SAMPLES)))
            while _ceil_div(i1 - i0, step) * _ceil_div(j1 - j0, step) > imaging.PERCENTILE_SAMPLES:
                step += 1
            sample = np.ascontiguousarray(layer.values[i0:i1:step, j0:j1:step])
            pct = imaging.percentile_levels(sample)
            if pct is None:
                continue
            d = _shift(layer.offset, base)
            return ImageLevels(base, pct[0] + d, pct[1] + d)
        return None

    def _symmetric(self, levels: ImageLevels) -> ImageLevels:
        """A diverging map centred at 0 when the levels span 0 (absolute values)."""
        lo_abs = Fraction(levels.base) + Fraction(levels.lo)
        hi_abs = Fraction(levels.base) + Fraction(levels.hi)
        if not lo_abs < 0 < hi_abs:
            return levels
        lo, hi = imaging.symmetric_levels(float(lo_abs), float(hi_abs))
        return ImageLevels.absolute(levels.base, lo, hi)

    def _recompute_levels(self, *, force: bool, remap: bool = True) -> bool:
        """Levels from the contrast mode; adopted when ``force`` or when they moved by at
        least 1/255 of the range (Auto and Min to Max during a build; Custom and Visible Area
        only when ``force``). Returns whether every layer was queued for re-mapping."""
        if self.rgb:
            return False
        if self._contrast in ("custom", "visible") and self._levels is not None and not force:
            return False
        raw = self._raw_levels()
        if raw is None:
            return False
        adopted = self._adopt_raw(raw, force=force, remap=remap)
        return adopted and remap

    def _adopt_raw(self, raw: ImageLevels, *, force: bool, remap: bool = True) -> bool:
        """Adopt the contrast mode's levels ``raw``, centred at 0 for a diverging map (7 #5);
        returns whether the levels changed."""
        shown = raw
        if self._colormap == "diverging" and self._contrast != "custom":
            shown = self._symmetric(raw)
        adopted = self._adopt_levels(shown, force=force, remap=remap)
        if adopted or self._raw is None:
            self._raw = raw
        return adopted

    def _adopt_levels(self, levels: ImageLevels, *, force: bool, remap: bool = True) -> bool:
        """Show ``levels`` (unless they moved by less than 1/255 of the range and ``force`` is
        off); every gray layer is mapped again when ``remap``. Returns whether they changed."""
        old = self._levels
        if not force and old is not None and old.base == levels.base:
            span = old.hi - old.lo
            move = max(abs(levels.lo - old.lo), abs(levels.hi - old.hi))
            if span > 0 and move < span * _LEVEL_MOVE:
                return False
            if span <= 0 and move == 0:
                return False
        if old is not None and old == levels:
            return False
        if self._base is None:
            self._base = levels.base
        self._levels = levels
        self.levelsChanged.emit(levels)
        if remap:
            self._remap_all()
        return True

    # =========================================================================== mapping
    def _queue(self, layer: ImageLayer, start: int, stop: int, which: _Which) -> None:
        if layer.rgb or layer.index is None or stop <= start:
            return
        self._jobs.append(_Job(layer, start, stop, which))
        if not self._map_timer.isActive():
            self._map_timer.start()

    def _remap_all(self) -> None:
        """Levels changed: every gray layer is mapped again (in slices)."""
        self._jobs.clear()
        ov = self._ov
        if ov is not None and not ov.layer.rgb:
            self._queue(ov.layer, 0, ov.layer.values.size, "overview")
        if self._detail is not None:
            self._queue(self._detail, 0, self._detail.values.size, "detail")
        flight = self._flight
        if flight is not None and flight.layer is not None:
            self._queue(flight.layer, 0, flight.layer.values.size, "flight")

    @guarded
    def _map_slice(self) -> None:
        """One mapping turn: at most ``MAP_SLICE_PIXELS`` values to indices (rule 50)."""
        room = imaging.MAP_SLICE_PIXELS
        finished: set[_Which] = set()
        levels = self._levels
        while self._jobs and room > 0:
            job = self._jobs[0]
            if levels is None:  # nothing finite yet: the indices stay transparent
                finished.update(j.which for j in self._jobs)
                self._jobs.clear()
                break
            index = job.layer.index
            if index is None:
                self._jobs.popleft()
                continue
            n = min(room, job.stop - job.pos)
            lo, hi = levels.for_layer(job.layer.offset)
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                imaging.map_to_index(job.layer.values, lo, hi, index, job.pos, job.pos + n)
            else:  # levels no float can reach from this layer's offset: left transparent
                n = job.stop - job.pos
            job.pos += n
            room -= n
            if job.pos >= job.stop:
                self._jobs.popleft()
                finished.add(job.which)
        if self._jobs:
            self._map_timer.start()
        remaining = {j.which for j in self._jobs}
        if "overview" in finished and "overview" not in remaining:
            ov = self._ov
            if ov is not None:
                ov.drawable = True
                if self._prev is not None:
                    self._drop_prev()
            self.layersChanged.emit()
            self._announce_plane()
        if "detail" in finished and "detail" not in remaining:
            self.layersChanged.emit()
        if "flight" in finished and "flight" not in remaining:
            self._maybe_swap()

    def _announce_plane(self) -> None:
        if not self._plane_announced:
            self._plane_announced = True
            self.planeShown.emit()

    # =========================================================================== texts
    def _set_phase(self, phase: ImagePhase) -> None:
        if phase not in _PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        if phase != self._phase:
            self._phase = phase
            self.phaseChanged.emit(phase)

    def _set_banner(self, banner: ImageBanner) -> None:
        if self._banners.get(banner.kind) == banner:
            return
        self._banners[banner.kind] = banner
        self.bannerChanged.emit(banner)

    def _drop_banner(self, kind: str) -> None:
        if self._banners.pop(kind, None) is not None:
            self.bannerChanged.emit(None)

    def _emit_texts(self) -> None:
        status = self._status_text()
        if status != self._status:
            self._status = status
            self.statusChanged.emit(status)
        readout = self._readout_text()
        if readout != self._readout:
            self._readout = readout
            self.readoutChanged.emit(readout)

    def _status_text(self) -> str:
        opened, phase = self._opened, self._phase
        if opened is None or phase not in _SHOWN:
            return ""
        if phase == "building":
            return f"Overview {build_percent(self._rows_done, self._rows_total)}% built"
        if phase == "stopped" and self._ov is not None:
            return f"Overview stopped at {build_percent(self._rows_done, self._rows_total)}%"
        head = f"{opened.rows:,} × {opened.cols:,} pixels"
        if opened.channels:
            head += " · RGBA" if opened.channels == 4 else " · RGB"
        else:
            stats, axis = self._stats, opened.axis
            lo = None if stats is None else _python_number(stats.min)
            hi = None if stats is None else _python_number(stats.max)
            if lo is not None and hi is not None and self._ov is not None:
                fmt = self._fmt()
                head += f" · min {level_text(lo, 0.0, axis, fmt)}"
                head += f" · max {level_text(hi, 0.0, axis, fmt)}"
        head += self._view_suffix()
        if self._flight is not None:
            head += LOADING_SUFFIX
        if not self.square:
            head += STRETCHED_SUFFIX
        return head

    def _view_suffix(self) -> str:
        opened, rect = self._opened, self._rect
        if opened is None:
            return ""
        d = self._detail
        if d is not None and rect is not None and self._covers_view(d, rect):
            if d.kr == 1 and d.kc == 1:
                return EVERY_PIXEL_SUFFIX
            return f" · 1 pixel per {d.kr:,} × {d.kc:,} pixels (mean)"
        if self._ov is None:
            return ""
        if self._no_room:
            return NO_ROOM_SUFFIX
        fr, fc = opened.factors
        if fr == 1 and fc == 1:
            return EVERY_PIXEL_SUFFIX
        return f" · drawn from the overview (1 pixel per {fr:,} × {fc:,} pixels)"

    def _covers_view(self, layer: ImageLayer, rect: ViewRect) -> bool:
        opened = self._opened
        if opened is None:
            return False
        r0, r1 = max(0.0, rect.r0), min(float(opened.rows), rect.r1)
        c0, c1 = max(0.0, rect.c0), min(float(opened.cols), rect.c1)
        dr0, dr1 = layer.data_rows()
        dc0, dc1 = layer.data_cols()
        return (
            dr0 <= r0 and r1 <= min(dr1, opened.rows) and dc0 <= c0 and c1 <= min(dc1, opened.cols)
        )

    def _drawn_value(self, row: int, col: int) -> tuple[object, bool, int, int] | None:
        """``(value, exact, kr, kc)`` drawn at ``(row, col)``: the detail's where it covers
        it, else the overview's; None where nothing is drawn yet."""
        d = self._detail
        if d is not None and d.covers(row, col):
            return self._layer_value(d, row, col)
        ov = self._ov
        if ov is not None and ov.layer.covers(row, col):
            i = (row - ov.layer.r0) // ov.layer.kr
            if 0 <= i < ov.built.shape[0] and not ov.built[i]:
                return None
            return self._layer_value(ov.layer, row, col)
        return None

    def _layer_value(self, layer: ImageLayer, row: int, col: int) -> tuple[object, bool, int, int]:
        value = layer.value_at(row, col)
        opened = self._opened
        channels = 0 if opened is None else int(opened.channels)
        if layer.rgb and isinstance(value, tuple) and channels:
            value = value[:channels]
        exact = layer.kr == 1 and layer.kc == 1
        if exact and not layer.rgb and not self._exact_dtype():
            i = (row - layer.r0) // layer.kr
            j = (col - layer.c0) // layer.kc
            residual = float(layer.values[i, j])
            exact = (
                self._integer_kind()
                and math.isfinite(residual)
                and abs(residual) < _FLOAT32_EXACT_INT
            )
        return value, exact, layer.kr, layer.kc

    def _value_body(self, row: int, col: int, value: object) -> str:
        """The readout's text of ``value`` alone (no "Row … · Column …", no "≈" or "mean of"):
        what Copy writes."""
        opened = self._opened
        if opened is None:
            return str(value)
        rgb = self.rgb
        if rgb and isinstance(value, (tuple, list)):
            value = tuple(int(v) for v in value)
        text = readout_text(
            row, col, value, exact=True, kr=1, kc=1, axis=opened.axis, fmt=self._fmt(), rgb=rgb
        )
        return text.removeprefix(f"Row {row:,} · Column {col:,} · ")

    def _readout_text(self) -> str:
        opened = self._opened
        if opened is None or self._phase not in _SHOWN:
            return ""
        axis, fmt, rgb = opened.axis, self._fmt(), self.rgb
        hovered = self._hovered
        if hovered is not None:
            found = self._drawn_value(*hovered)
            row, col = hovered
            if found is None:
                return f"Row {row:,} · Column {col:,}"
            value, exact, kr, kc = found
            return readout_text(
                row, col, value, exact=exact, kr=kr, kc=kc, axis=axis, fmt=fmt, rgb=rgb
            )
        if self._selected is not None:
            return self._selected_text()
        return READOUT_IDLE

    def _selected_text(self) -> str:
        sel, opened = self._selected, self._opened
        if sel is None or opened is None:
            return ""
        row, col = sel
        axis, fmt, rgb = opened.axis, self._fmt(), self.rgb
        if self._stored_known:
            value = self._stored
            if rgb and isinstance(value, (tuple, list)):
                value = tuple(int(v) for v in value)
            try:
                return selected_readout_text(row, col, value, axis=axis, fmt=fmt, rgb=rgb)
            except (TypeError, ValueError):
                log.warning("image: the stored value %r has no readout", value)
        found = self._drawn_value(row, col)
        if found is None:
            return f"Selected: Row {row:,} · Column {col:,}"
        value, exact, kr, kc = found
        return "Selected: " + readout_text(
            row, col, value, exact=exact, kr=kr, kc=kc, axis=axis, fmt=fmt, rgb=rgb
        )

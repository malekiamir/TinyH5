"""``FakeImage``: an ``ImagePort`` with ``ImageService``'s signals (Milestone 5a contract 4.3,
3.3, 3.4), for UI tests without the I/O thread or the worker.

It satisfies ``ports.ImagePort`` (``bump``, ``open``, ``request_region``, ``request_pixel``,
``stop_overview``, ``rebuild_overview``, ``cancel``, ``end_raise``, ``worker_available``) and
emits the ``image_types`` records the real service emits: ``opened`` (``ImageOpened``),
``updated`` (``ImageUpdate``), ``regionPart`` (``RegionPart``), ``regionReady``
(``RegionResult``), ``pixelReady`` (``PixelValue``) and ``failed`` (``ImageFailed``).

**Images are synthetic** (:meth:`FakeImage.add_image`): a dataset that exists nowhere, with a
core-like ``NodeInfo`` (``tests.fakes.grid.synthetic_info``, ``CLASS`` as given) and either
explicit stored values (``values``, at most :data:`ARRAY_MAX_ELEMENTS` elements; NaN, ±Inf,
complex, RGB all allowed), default values for small images (``row + 2 × column + 1000 × slice``
in the dataset's dtype, wrapping for small integers; RGB channel ``k``:
``(row + 2 × column + 85 × k) % 256``), or, for large images, the linear model ``base +
per_row × row + per_col × column + per_slice × slice`` (:class:`Linear`), whose block means,
pixels and statistics are exact arithmetic at any size (``10**10 × 10**6`` included). ``slice``
is the flat index of the slider dimensions.

**What the records hold.** The overview and regions are block means of the plane at
``request.index`` through ``core.imaging.BlockAccumulator`` (values through
``plot_axes.numeric_block`` with the request's complex part), as residuals of one offset per
build and per region (0 when ``imaging.exact_in_float32`` holds for the plane's numeric dtype,
else the first finite value met in C order; a region with ``offset=None`` fixes its own from its
box); RGB/RGBA stay ``uint8``. Statistics are ``core.stats.Moments`` over the plane (pixel counts
only for colour images); partials carry the final statistics marked ``exact=False``.

**Flows** (``ImageOpened.flow``): the one given to :meth:`add_image`, else ``"io_build"`` when the
plane decodes at most ``io_build_max_bytes``, ``"worker_build"`` otherwise, ``"detail_only"`` for
that when the worker is unavailable. ``"constant"`` opens with the complete overview and exact
statistics. A build delivers ``overview_parts`` partials (``updated``, phase ``"building"``;
overview rows in the order first, last, then the rest) and the end (phase ``"complete"``, its
``OverviewDone.parts`` holding the rows not yet delivered: the last ``overview_done_parts``
chunks, one by default, more as a worker build that finished out of order sends). A worker
build registers the task "Building image overview of {name}" with ``tasks`` (progress, Cancel
= :meth:`stop_overview`).
:meth:`stop_overview` delivers phase ``"stopped"``; :meth:`rebuild_overview` starts a new build
(a new ``build_id``) of the view's last plane.

**Regions** route by their decode estimate (the box's bytes): at most ``io_region_max_bytes``
answers ``RegionResult(route="io")`` with the values; at most ``worker_region_max_bytes`` with
the worker available sends ``region_bands`` ``RegionPart``\\ s (``regionPart``) then
``RegionResult(values=None, route="worker")``; else ``route="overview"``. One region per view is
pending: a newer request of the view drops the older one's deliveries. **Pixels** answer the
stored value (Python scalar, or a tuple of channel values).

**Failures and the worker.** ``fail(op, error, after=k)`` fails ``"open"``, ``"overview"``
(after ``k`` partials), ``"region"`` or ``"pixel"`` (``match`` gets the request);
:meth:`restart_build` makes the next worker build answer ``WORKER_RESTARTED`` after ``after``
partials (resubmitted once with a new ``build_id``, its next update ``restarted=True``; a second
restart is a crash); :meth:`crash_worker` fails running worker builds and worker regions with
``WorkerCrashed`` (a new :attr:`worker_pid`); :meth:`set_worker_available` (``False``) fails them
with ``WorkerUnavailable`` and makes later worker builds ``"detail_only"``.

Generations: :meth:`bump` makes every earlier result of the view stale (dropped, never emitted);
``open`` adopts ``request.gen`` (an older one is dropped unanswered). Delivery: after
``delay_ms`` through a ``QTimer`` single shot (``0`` still waits for the event loop; ``None``
delivers synchronously, before the call returns), per operation in ``op_delays`` (``"open"``,
``"overview"``, ``"region"``, ``"pixel"``, ``"stop"``); with ``paused`` set results wait for
:meth:`deliver` or :meth:`resume`. Every call is logged in :attr:`requests` (:meth:`calls`).

Thread: UI.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import logging
import math
import posixpath
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

from tests.fakes.grid import synthetic_info
from tests.fakes.worker import FAKE_PID_FIRST, WORKER_CRASHED, WORKER_UNAVAILABLE
from tinyh5.core import imaging
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import FileChangedError, ObjectNotFoundError, TinyH5Error
from tinyh5.core.nodeinfo import NodeInfo, normalize_path
from tinyh5.core.stats import ColumnStats, Moments
from tinyh5.core.util import MiB
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.image_types import (
    ImageFailed,
    ImageFlow,
    ImageOpened,
    ImagePhase,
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
    image_shape,
)
from tinyh5.services.plot_axes import AxisSpec, axis_for, numeric_block
from tinyh5.services.requests import ViewKey
from tinyh5.services.tasks import TaskRegistry

__all__ = [
    "ARRAY_MAX_ELEMENTS",
    "FakeImage",
    "FakeImageOp",
    "FakeImageRequest",
    "Linear",
    "build_label",
]

log = logging.getLogger("tinyh5.fakes.image")

type FakeImageOp = Literal["open", "overview", "region", "pixel", "stop"]

#: Largest dataset whose stored values the fake holds (and makes by default).
ARRAY_MAX_ELEMENTS: Final = 1 << 22
#: The real service's caps (``image_jobs``; restated: that module is another agent's).
IO_BUILD_MAX_BYTES: Final = 48 * MiB
IO_REGION_MAX_BYTES: Final = 24 * MiB
WORKER_REGION_MAX_BYTES: Final = 256 * MiB
_RESTARTED: Final = plain_error(
    "WorkerRestarted",
    "The background worker was restarted before this work finished.",
    hint="TinyH5 restarted it. Try again.",
)
_LABEL_CHARS: Final = 120


def build_label(name: str) -> str:
    """The worker build's task, "Building image overview of {name}" (at most 120
    characters, the name's end kept)."""
    prefix = "Building image overview of "
    room = _LABEL_CHARS - len(prefix)
    if len(name) > room:
        name = "..." + name[-(room - 3) :]
    return prefix + name


# ---------------------------------------------------------------------------------- records
@dataclass(frozen=True)
class Linear:
    """The linear model of a large synthetic image: ``base + per_row * row + per_col * column
    + per_slice * slice`` (Python numbers: ints stay exact near 2**63)."""

    base: int | float = 0
    per_row: int | float = 1
    per_col: int | float = 2
    per_slice: int | float = 1000


@dataclass
class FakeImageRequest:
    op: str  #: the ImagePort method name
    args: dict[str, Any]


@dataclass
class _Failure:
    op: str
    error: ErrorInfo
    times: int
    match: Callable[[Any], bool] | None
    after: int


@dataclass(eq=False)
class _Scheduled:
    op: str
    fn: Callable[[], None]
    view: ViewKey | None
    key: object = None
    dropped: bool = False


@dataclass(eq=False)
class _Image:
    info: NodeInfo
    values: NDArray[Any] | None
    linear: Linear
    flow: ImageFlow | None
    warnings: tuple[str, ...]


@dataclass(eq=False)
class _Plane:
    """One plane of an image as a request sees it."""

    image: _Image
    shape: ImageShape
    index: tuple[int, ...]
    part: Selector
    column: ColumnSpec
    axis: AxisSpec
    rows: int
    cols: int
    channels: int
    numeric: NDArray[Any] | None  #: (rows, cols[, channels]) numeric values; None: linear
    slice_no: int
    exact32: bool


@dataclass(eq=False)
class _Build:
    view: ViewKey
    gen: int
    build_id: int
    request: ImageRequest
    plane: _Plane
    factors: tuple[int, int]
    offset: int | float
    overview: NDArray[Any]
    stats: ColumnStats
    worker: bool
    pid: int
    order: list[tuple[int, int]] = field(default_factory=list)  #: overview row chunks
    delivered: int = 0
    rows_done: int = 0
    restarted: bool = False
    announce: bool = False
    task: int | None = None
    failure: _Failure | None = None
    restart_after: int | None = None
    ended: bool = False


# ---------------------------------------------------------------------------------- fake
class FakeImage(QObject):
    """ImagePort fake with ``ImageService``'s signals. Thread: UI."""

    opened = Signal(object)  # ImageOpened
    updated = Signal(object)  # ImageUpdate
    regionPart = Signal(object)  # noqa: N815  RegionPart
    regionReady = Signal(object)  # noqa: N815  RegionResult
    pixelReady = Signal(object)  # noqa: N815  PixelValue
    failed = Signal(object)  # ImageFailed

    def __init__(
        self,
        *,
        tasks: TaskRegistry | None = None,
        delay_ms: int | None = 0,
        overview_parts: int = 2,
        overview_done_parts: int = 1,
        region_bands: int = 2,
        io_build_max_bytes: int = IO_BUILD_MAX_BYTES,
        io_region_max_bytes: int = IO_REGION_MAX_BYTES,
        worker_region_max_bytes: int = WORKER_REGION_MAX_BYTES,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.tasks = tasks
        #: Default delay of every result; ``None`` delivers synchronously.
        self.delay_ms = delay_ms
        #: Per-operation delays (``FakeImageOp`` names), overriding ``delay_ms``.
        self.op_delays: dict[str, int | None] = {}
        #: While True results wait for :meth:`deliver` / :meth:`resume`.
        self.paused = False
        self.overview_parts = int(overview_parts)
        #: Chunks the build's end delivers together in ``OverviewDone.parts`` (at least 1).
        self.overview_done_parts = max(1, int(overview_done_parts))
        self.region_bands = max(1, int(region_bands))
        self.io_build_max_bytes = int(io_build_max_bytes)
        self.io_region_max_bytes = int(io_region_max_bytes)
        self.worker_region_max_bytes = int(worker_region_max_bytes)
        #: The worker's process id (a new one after each crash).
        self.worker_pid = FAKE_PID_FIRST
        #: Every ImagePort call, in order.
        self.requests: list[FakeImageRequest] = []
        #: Every build started: (view, gen, build_id, worker).
        self.builds: list[tuple[ViewKey, int, int, bool]] = []
        self._worker_available = True
        self._images: dict[tuple[int, str], _Image] = {}
        self._gens: dict[ViewKey, int] = {}
        self._builds: dict[ViewKey, _Build] = {}
        self._last: dict[ViewKey, ImageRequest] = {}
        self._failures: list[_Failure] = []
        self._restarts: list[int] = []
        self._build_ids = 0
        self._scheduled: list[_Scheduled] = []
        self._sync: collections.deque[_Scheduled] = collections.deque()
        self._draining = False
        self._closed = False

    # ------------------------------------------------------------------ configuration
    def add_image(
        self,
        file_id: int,
        path: str,
        *,
        shape: tuple[int, ...],
        dtype: str | np.dtype[Any] = "f4",
        values: NDArray[Any] | None = None,
        linear: Linear | None = None,
        chunks: tuple[int, ...] | None = None,
        class_name: str | None = None,
        flow: ImageFlow | None = None,
        warnings: Sequence[str] = (),
    ) -> NodeInfo:
        """Serve a synthetic dataset at ``path`` of ``file_id`` (module docstring); returns
        its ``NodeInfo`` (what ``browse.inspect`` would give the panel)."""
        info = synthetic_info(path, dtype, shape, chunks=chunks)
        if class_name is not None:
            info = dataclasses.replace(info, class_name=class_name)
        dt = np.dtype(dtype)
        size = math.prod(shape)
        array: NDArray[Any] | None = None
        if values is not None:
            array = np.asarray(values)
            if array.shape != tuple(shape):
                raise ValueError(f"values have shape {array.shape}, not {shape}")
            if array.size > ARRAY_MAX_ELEMENTS:
                raise ValueError("values larger than ARRAY_MAX_ELEMENTS: use a Linear model")
            array = np.array(array, dtype=dt, copy=True)
        elif linear is None and size <= ARRAY_MAX_ELEMENTS:
            array = _default_values(shape, dt, image_shape(info))
        elif linear is None:
            linear = Linear()
        if array is None and dt.kind not in "biuf":
            raise ValueError(f"a Linear image needs a real dtype, not {dt}")
        found = image_shape(info)
        if array is None and isinstance(found, ImageShape) and found.channel_dim is not None:
            raise ValueError("a colour image needs its values (at most ARRAY_MAX_ELEMENTS)")
        self._images[(int(file_id), normalize_path(path))] = _Image(
            info, array, linear if linear is not None else Linear(), flow, tuple(warnings)
        )
        return info

    def info(self, file_id: int, path: str) -> NodeInfo:
        """The ``NodeInfo`` of a dataset added with :meth:`add_image`."""
        return self._images[(int(file_id), normalize_path(path))].info

    def fail(
        self,
        op: FakeImageOp,
        error: ErrorInfo | TinyH5Error | None = None,
        *,
        times: int = 1,
        match: Callable[[Any], bool] | None = None,
        after: int = 0,
    ) -> None:
        """The next ``times`` operations ``op`` whose request ``match`` accepts fail with
        ``error`` (default: a CorruptFileError record); ``"overview"`` after ``after``
        partials."""
        if isinstance(error, TinyH5Error):
            error = error_info(error)
        if error is None:
            error = plain_error(
                "CorruptFileError",
                "Part of this file is damaged (injected by FakeImage).",
                hint="Other objects in the file may still be readable.",
            )
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._failures.append(_Failure(op, error, times, match, after))

    def restart_build(self, *, after: int = 0) -> None:
        """The next worker build answers ``WORKER_RESTARTED`` after ``after`` partials."""
        if after < 0:
            raise ValueError(f"after must not be negative, not {after}")
        self._restarts.append(after)

    def set_worker_available(self, available: bool) -> None:
        """Degraded mode (``False``): running worker builds fail with ``WorkerUnavailable``;
        later ones open ``"detail_only"``; worker regions route to the overview."""
        self._worker_available = bool(available)
        if not available:
            for build in [b for b in self._builds.values() if b.worker and not b.ended]:
                self._fail_build(build, WORKER_UNAVAILABLE)

    def crash_worker(self) -> None:
        """Running worker builds and worker regions fail with ``WorkerCrashed``; the next
        process gets a new pid."""
        self.worker_pid += 1
        for build in [b for b in self._builds.values() if b.worker and not b.ended]:
            self._fail_build(build, WORKER_CRASHED)
        for item in [i for i in self._scheduled if i.op == "region" and i.key == "worker"]:
            item.dropped = True
            view = item.view
            if view is not None:
                gen = self._gens.get(view, 0)
                self._emit_failed(view, gen, "region", WORKER_CRASHED)

    def calls(self, op: str | None = None) -> list[FakeImageRequest]:
        return [r for r in self.requests if op is None or r.op == op]

    def deliver(self, max_items: int | None = None) -> int:
        """While :attr:`paused`: deliver held results (oldest first); returns how many."""
        done = 0
        while self._scheduled and (max_items is None or done < max_items):
            item = self._scheduled.pop(0)
            if item.dropped:
                continue
            self._run(item)
            done += 1
        return done

    def resume(self) -> None:
        self.paused = False
        self.deliver()

    def pending(self) -> int:
        return sum(1 for item in self._scheduled if not item.dropped)

    # ------------------------------------------------------------------ ImagePort
    def bump(self, view: ViewKey) -> int:
        self.requests.append(FakeImageRequest("bump", {"view": view}))
        return self._bump(view)

    def generation(self, view: ViewKey) -> int:
        return self._gens.get(view, 0)

    def open(self, request: ImageRequest) -> None:
        self.requests.append(FakeImageRequest("open", {"request": request}))
        view = request.view
        current = self._gens.get(view, 0)
        if request.gen < current or self._closed:
            return
        while self._gens.get(view, 0) < request.gen:
            self._bump(view)
        self._end_build(view)
        self._drop(view)
        self._last[view] = request
        gen = request.gen
        self._schedule("open", view, lambda: self._open(request, gen))

    def request_region(self, request: RegionRequest) -> None:
        self.requests.append(FakeImageRequest("request_region", {"request": request}))
        if self._closed:
            return
        view = request.view
        for item in self._scheduled:
            if item.op == "region" and item.view == view:
                item.dropped = True  # single flight: the newer request wins
        gen = request.gen
        route = self._region_route(request)
        self._schedule("region", view, lambda: self._region(request, gen, route), key=route)

    def request_pixel(self, request: PixelRequest) -> None:
        self.requests.append(FakeImageRequest("request_pixel", {"request": request}))
        if self._closed:
            return
        gen = request.gen
        self._schedule("pixel", request.view, lambda: self._pixel(request, gen))

    def stop_overview(self, view: ViewKey) -> None:
        self.requests.append(FakeImageRequest("stop_overview", {"view": view}))
        build = self._builds.get(view)
        if build is None or build.ended or self._closed:
            return
        build.ended = True
        self._finish_task(build)
        for item in self._scheduled:
            if item.op == "overview" and item.view == view:
                item.dropped = True
        self._schedule("stop", view, lambda: self._emit_update(build, None, None, "stopped"))

    def rebuild_overview(self, view: ViewKey) -> None:
        self.requests.append(FakeImageRequest("rebuild_overview", {"view": view}))
        request = self._last.get(view)
        if request is None or self._closed or request.gen != self._gens.get(view, 0):
            return
        self._end_build(view)
        gen = request.gen
        self._schedule("overview", view, lambda: self._rebuild(request, gen))

    def cancel(self, view: ViewKey) -> None:
        self.requests.append(FakeImageRequest("cancel", {"view": view}))
        self._end_build(view)
        self._drop(view)

    def end_raise(self, view: ViewKey) -> None:
        self.requests.append(FakeImageRequest("end_raise", {"view": view}))

    def worker_available(self) -> bool:
        return self._worker_available

    def shutdown(self) -> None:
        """Drop everything without a signal and end every task."""
        self.requests.append(FakeImageRequest("shutdown", {}))
        self._closed = True
        for view in list(self._builds):
            self._end_build(view)
        for item in self._scheduled:
            item.dropped = True
        self._scheduled.clear()

    # ------------------------------------------------------------------ internals: scheduling
    def _bump(self, view: ViewKey) -> int:
        gen = self._gens.get(view, 0) + 1
        self._gens[view] = gen
        self._end_build(view)
        self._drop(view)
        return gen

    def _drop(self, view: ViewKey) -> None:
        for item in self._scheduled:
            if item.view == view:
                item.dropped = True
        self._scheduled = [i for i in self._scheduled if not i.dropped]

    def _schedule(
        self, op: str, view: ViewKey | None, fn: Callable[[], None], *, key: object = None
    ) -> None:
        item = _Scheduled(op, fn, view, key)
        if self.paused:
            self._scheduled.append(item)
            return
        delay = self.op_delays.get(op, self.delay_ms) if op in self.op_delays else self.delay_ms
        if delay is None:
            self._sync.append(item)
            if not self._draining:
                self._draining = True
                try:
                    while self._sync:
                        self._run(self._sync.popleft())
                finally:
                    self._draining = False
            return
        self._scheduled.append(item)
        QTimer.singleShot(int(delay), self, lambda: self._fire(item))

    def _fire(self, item: _Scheduled) -> None:
        if self.paused or item.dropped:
            return
        with contextlib.suppress(ValueError):
            self._scheduled.remove(item)
        self._run(item)

    def _run(self, item: _Scheduled) -> None:
        if item.dropped or self._closed:
            return
        item.dropped = True
        try:
            item.fn()
        except Exception:
            log.exception("FakeImage delivery failed")

    def _take(self, op: str, request: object) -> _Failure | None:
        for failure in self._failures:
            if failure.op != op or failure.times <= 0:
                continue
            if failure.match is not None and not failure.match(request):
                continue
            failure.times -= 1
            return failure
        return None

    def _current(self, view: ViewKey, gen: int) -> bool:
        return not self._closed and self._gens.get(view, 0) == gen

    def _emit_failed(self, view: ViewKey, gen: int, op: Any, error: ErrorInfo) -> None:
        if self._current(view, gen):
            self.failed.emit(ImageFailed(view, gen, op, error))

    # ------------------------------------------------------------------ internals: planes
    def _plane(self, file_id: int, path: str, shape: ImageShape, index: tuple[int, ...],
               part: Selector) -> _Plane:  # fmt: skip
        image = self._images.get((int(file_id), normalize_path(path)))
        if image is None:
            raise ObjectNotFoundError(path)
        info = image.info
        derived = image_shape(info)
        if not isinstance(derived, ImageShape):
            raise TinyH5Error(derived if isinstance(derived, str) else "This is not an image.")
        if derived.kind != shape.kind or derived.channel_dim != shape.channel_dim:
            raise FileChangedError(path, where=info.path, detail="the image's shape changed")
        dims = info.shape or ()
        column = column_specs(info, {}, {})[0]
        axis = axis_for(column, part)
        rows, cols = int(dims[shape.row_dim]), int(dims[shape.col_dim])
        channels = 0 if shape.channel_dim is None else int(dims[shape.channel_dim])
        slice_no = 0
        for d in shape.slider_dims:
            slice_no = slice_no * int(dims[d]) + int(index[d])
        numeric: NDArray[Any] | None = None
        exact32: bool
        if image.values is not None:
            plane = _plane_of(image.values, shape, index)
            numeric = plane if channels else numeric_block(plane, column, part)
            exact32 = imaging.exact_in_float32(numeric.dtype)
        else:
            exact32 = imaging.exact_in_float32(_info_dtype(info))
        return _Plane(image, shape, index, part, column, axis, rows, cols, channels, numeric,
                      slice_no, exact32)  # fmt: skip

    def _offset(self, plane: _Plane, r0: int, r1: int, c0: int, c1: int) -> int | float:
        """0 for colour and exact-in-float32 planes, else the first finite value of the box."""
        if plane.channels or plane.exact32:
            return 0
        if plane.numeric is not None:
            box = plane.numeric[r0:r1, c0:c1].reshape(-1)
            if box.dtype.kind == "f":
                good = np.flatnonzero(np.isfinite(box))
                return box[int(good[0])].item() if good.shape[0] else 0
            return box[0].item() if box.shape[0] else 0
        return _linear_value(plane, r0, c0)

    def _means(  # noqa: PLR0917  (a box, its factors and its offset)
        self, plane: _Plane, r0: int, r1: int, c0: int, c1: int, kr: int, kc: int,
        offset: int | float,
    ) -> NDArray[Any]:  # fmt: skip
        """Block means of the box as residuals of ``offset`` (uint8 for colour)."""
        if plane.numeric is not None:
            acc = imaging.BlockAccumulator(
                r0, r1 - r0, c1 - c0, kr, kc, fill=None,
                offset=0 if plane.channels else offset, channels=plane.channels,
            )  # fmt: skip
            acc.add(np.ascontiguousarray(plane.numeric[r0:r1, c0:c1]), r0, 0)
            return acc.finish()
        lin = plane.image.linear
        mr = _block_centres(r0, r1, kr)
        mc = _block_centres(c0, c1, kc)
        const = float(lin.base - offset) + float(lin.per_slice) * plane.slice_no
        out = const + float(lin.per_row) * mr[:, None] + float(lin.per_col) * mc[None, :]
        return np.clip(out, -imaging.FLOAT32_MAX, imaging.FLOAT32_MAX).astype(np.float32)

    def _stats(self, plane: _Plane) -> ColumnStats:
        n = plane.rows * plane.cols
        if plane.channels:
            return ColumnStats(n, n, n, 0, 0, 0, None, None, None, None, exact=True)
        if plane.numeric is not None:
            moments = Moments()
            moments.update(plane.numeric.reshape(-1))
            return moments.result(rows=n, exact=True)
        lin = plane.image.linear
        lo = lin.base + lin.per_slice * plane.slice_no
        span_r, span_c = lin.per_row * (plane.rows - 1), lin.per_col * (plane.cols - 1)
        vmin = lo + min(0, span_r) + min(0, span_c)
        vmax = lo + max(0, span_r) + max(0, span_c)
        if _dtype(plane).kind == "f":
            vmin, vmax = float(vmin), float(vmax)
        mean = float(lo) + float(span_r) / 2 + float(span_c) / 2
        var = (float(lin.per_row) ** 2 * (plane.rows**2 - 1) + float(lin.per_col) ** 2
               * (plane.cols**2 - 1)) / 12  # fmt: skip
        return ColumnStats(n, n, n, 0, 0, 0, vmin, vmax, mean, math.sqrt(var), exact=True)

    # ------------------------------------------------------------------ internals: open, build
    def _open(self, request: ImageRequest, gen: int) -> None:
        view = request.view
        if not self._current(view, gen):
            return
        failure = self._take("open", request)
        if failure is not None:
            self._emit_failed(view, gen, "open", failure.error)
            return
        try:
            plane = self._plane(
                request.file_id, request.path, request.shape, request.index, request.part
            )
        except TinyH5Error as exc:
            self._emit_failed(view, gen, "open", error_info(exc))
            return
        rows, cols = plane.rows, plane.cols
        square = max(rows, cols) <= imaging.SQUARE_MAX_ASPECT * min(rows, cols)
        factors = imaging.overview_factors(rows, cols, request.overview_max_pixels, square=square)
        item = max(1, plane.channels) * _dtype(plane).itemsize
        decode = rows * cols * item
        flow = plane.image.flow
        if flow is None:
            if decode <= self.io_build_max_bytes:
                flow = "io_build"
            else:
                flow = "worker_build" if self._worker_available else "detail_only"
        elif flow == "worker_build" and not self._worker_available:
            flow = "detail_only"
        offset = self._offset(plane, 0, rows, 0, cols)
        stats = self._stats(plane)
        overview: NDArray[Any] | None = None
        if flow == "constant":
            overview = self._means(plane, 0, rows, 0, cols, *factors, offset)
        opened = ImageOpened(
            view=view, gen=gen, file_id=request.file_id, path=request.path,
            info=plane.image.info, shape=request.shape, index=request.index,
            part=request.part, column=plane.column, axis=plane.axis, rows=rows, cols=cols,
            channels=plane.channels, factors=factors, square=square, flow=flow,
            decode_bytes=decode, tiles=None, overview=overview,
            offset=offset if flow == "constant" else 0,
            stats=stats if flow == "constant" else None,
            warnings=plane.image.warnings, nbytes=4096,
        )  # fmt: skip
        self.opened.emit(opened)
        if flow in ("io_build", "worker_build") and self._current(view, gen):
            self._start_build(request, gen, plane, factors, offset, stats, flow == "worker_build")

    def _start_build(  # noqa: PLR0917  (one build's facts)
        self, request: ImageRequest, gen: int, plane: _Plane, factors: tuple[int, int],
        offset: int | float, stats: ColumnStats, worker: bool, *, restarted: bool = False,
    ) -> None:  # fmt: skip
        view = request.view
        self._build_ids += 1
        overview = self._means(plane, 0, plane.rows, 0, plane.cols, *factors, offset)
        build = _Build(
            view, gen, self._build_ids, request, plane, factors, offset, overview, stats,
            worker, self.worker_pid if worker else 0, restarted=restarted, announce=restarted,
        )  # fmt: skip
        build.order = _chunks(overview.shape[0], self.overview_parts)
        build.failure = self._take("overview", request)
        if worker and self._restarts:
            build.restart_after = self._restarts.pop(0)
        if worker and self.tasks is not None:
            name = posixpath.basename(normalize_path(request.path)) or "/"
            build.task = self.tasks.add(
                build_label(name), functools.partial(self.stop_overview, view), show_after_ms=300
            )
        self._builds[view] = build
        self.builds.append((view, gen, build.build_id, worker))
        self._schedule("overview", view, lambda: self._step(build))

    def _rebuild(self, request: ImageRequest, gen: int) -> None:
        if not self._current(request.view, gen):
            return
        try:
            plane = self._plane(
                request.file_id, request.path, request.shape, request.index, request.part
            )
        except TinyH5Error as exc:
            self._emit_failed(request.view, gen, "overview", error_info(exc))
            return
        square = max(plane.rows, plane.cols) <= imaging.SQUARE_MAX_ASPECT * min(
            plane.rows, plane.cols
        )
        factors = imaging.overview_factors(
            plane.rows, plane.cols, request.overview_max_pixels, square=square
        )
        item = max(1, plane.channels) * _dtype(plane).itemsize
        worker = plane.rows * plane.cols * item > self.io_build_max_bytes
        if worker and not self._worker_available:
            self._emit_failed(request.view, gen, "overview", WORKER_UNAVAILABLE)
            return
        offset = self._offset(plane, 0, plane.rows, 0, plane.cols)
        self._start_build(request, gen, plane, factors, offset, self._stats(plane), worker)

    def _part(self, build: _Build, chunk: tuple[int, int]) -> OverviewPart:
        a, b = chunk
        fr = build.factors[0]
        build.rows_done = min(build.plane.rows, build.rows_done + (b - a) * fr)
        return OverviewPart(
            build.view, build.gen, build.build_id, a, np.ascontiguousarray(build.overview[a:b]),
            build.offset, build.rows_done, build.plane.rows,
            dataclasses.replace(build.stats, exact=False), build.pid,
        )  # fmt: skip

    def _step(self, build: _Build) -> None:
        """One delivery of a build: a partial, or its end."""
        if build.ended or not self._current(build.view, build.gen):
            return
        if build.failure is not None and build.delivered >= build.failure.after:
            self._fail_build(build, build.failure.error)
            return
        if build.restart_after is not None and build.delivered >= build.restart_after:
            self._restart(build)
            return
        if build.delivered < len(build.order) - self.overview_done_parts:
            part = self._part(build, build.order[build.delivered])
            build.delivered += 1
            if build.task is not None and self.tasks is not None:
                self.tasks.set_progress(build.task, part.rows_done / max(1, part.rows_total))
            self._emit_update(build, part, None, "building")
            self._schedule("overview", build.view, lambda: self._step(build))
            return
        rest = tuple(self._part(build, c) for c in build.order[build.delivered :])
        build.delivered = len(build.order)
        build.ended = True
        self._finish_task(build)
        done = OverviewDone(
            build.view, build.gen, build.build_id, rest, build.stats, build.plane.rows, 1.0
        )
        self._emit_update(build, None, done, "complete")

    def _restart(self, build: _Build) -> None:
        """``WORKER_RESTARTED``: once resubmitted (a new build id), a second time a crash."""
        build.ended = True
        self._finish_task(build)
        if build.restarted:
            crashed = dataclasses.replace(
                _RESTARTED,
                kind="WorkerCrashed",
                user_message="The background worker stopped unexpectedly.",
            )
            self._emit_failed(build.view, build.gen, "overview", crashed)
            return
        self._start_build(
            build.request, build.gen, build.plane, build.factors, build.offset, build.stats,
            True, restarted=True,
        )  # fmt: skip

    def _emit_update(
        self, build: _Build, part: OverviewPart | None, done: OverviewDone | None,
        phase: ImagePhase,
    ) -> None:  # fmt: skip
        if not self._current(build.view, build.gen):
            return
        restarted, build.announce = build.announce, False
        self.updated.emit(
            ImageUpdate(build.view, build.gen, build.build_id, part, done, phase, restarted)
        )

    def _fail_build(self, build: _Build, error: ErrorInfo) -> None:
        build.ended = True
        self._finish_task(build)
        for item in self._scheduled:
            if item.op == "overview" and item.view == build.view:
                item.dropped = True
        self._emit_failed(build.view, build.gen, "overview", error)

    def _end_build(self, view: ViewKey) -> None:
        build = self._builds.pop(view, None)
        if build is not None:
            build.ended = True
            self._finish_task(build)

    def _finish_task(self, build: _Build) -> None:
        task, build.task = build.task, None
        if task is not None and self.tasks is not None:
            self.tasks.finish(task)

    # ------------------------------------------------------------------ internals: regions
    def _region_route(self, request: RegionRequest) -> Literal["io", "worker", "overview"]:
        image = self._images.get((int(request.file_id), normalize_path(request.path)))
        if image is None:
            return "io"
        dims = image.info.shape or ()
        channels = 1 if request.shape.channel_dim is None else int(dims[request.shape.channel_dim])
        itemsize = _info_dtype(image.info).itemsize
        decode = (request.r1 - request.r0) * (request.c1 - request.c0) * itemsize * channels
        if decode <= self.io_region_max_bytes:
            return "io"
        if decode <= self.worker_region_max_bytes and self._worker_available:
            return "worker"
        return "overview"

    def _region(self, request: RegionRequest, gen: int, route: str) -> None:
        view = request.view
        if not self._current(view, gen):
            return
        failure = self._take("region", request)
        if failure is not None:
            self._emit_failed(view, gen, "region", failure.error)
            return
        try:
            plane = self._plane(
                request.file_id, request.path, request.shape, request.index, request.part
            )
        except TinyH5Error as exc:
            self._emit_failed(view, gen, "region", error_info(exc))
            return
        r0, r1 = request.r0, min(request.r1, plane.rows)
        c0, c1 = request.c0, min(request.c1, plane.cols)
        item = max(1, plane.channels) * _dtype(plane).itemsize
        decode = max(0, r1 - r0) * max(0, c1 - c0) * item
        base = request.offset
        offset = self._offset(plane, r0, r1, c0, c1) if base is None else base
        if route == "overview":
            result = RegionResult(view, gen, request.seq, r0, r1, c0, c1, request.kr,
                                  request.kc, None, offset, "overview", decode)  # fmt: skip
            self.regionReady.emit(result)
            return
        values = self._means(plane, r0, r1, c0, c1, request.kr, request.kc, offset)
        if route == "io":
            result = RegionResult(view, gen, request.seq, r0, r1, c0, c1, request.kr,
                                  request.kc, values, offset, "io", decode)  # fmt: skip
            self.regionReady.emit(result)
            return
        for a, b in _chunks(values.shape[0], self.region_bands - 1):
            if not self._current(view, gen):
                return
            part = RegionPart(view, gen, request.seq, a, np.ascontiguousarray(values[a:b]), offset)
            self.regionPart.emit(part)
        if self._current(view, gen):
            result = RegionResult(view, gen, request.seq, r0, r1, c0, c1, request.kr,
                                  request.kc, None, offset, "worker", decode)  # fmt: skip
            self.regionReady.emit(result)

    def _pixel(self, request: PixelRequest, gen: int) -> None:
        view = request.view
        if not self._current(view, gen):
            return
        failure = self._take("pixel", request)
        if failure is not None:
            self._emit_failed(view, gen, "pixel", failure.error)
            return
        image = self._images.get((int(request.file_id), normalize_path(request.path)))
        if image is None:
            self._emit_failed(view, gen, "pixel", error_info(ObjectNotFoundError(request.path)))
            return
        self.pixelReady.emit(PixelValue(view, gen, request.index, _stored(image, request)))


# ---------------------------------------------------------------------------------- helpers
def _info_dtype(info: NodeInfo) -> np.dtype[Any]:
    """The dataset's read dtype (float64 when unknown)."""
    dti = info.dtype_info
    found = None if dti is None else dti.read_dtype
    return np.dtype(found) if found is not None else np.dtype(np.float64)


def _dtype(plane: _Plane) -> np.dtype[Any]:
    return _info_dtype(plane.image.info)


def _default_values(
    shape: tuple[int, ...], dtype: np.dtype[Any], found: ImageShape | str | None
) -> NDArray[Any]:
    """``row + 2 × column + 1000 × slice`` over the image's own dimensions (other datasets:
    the last two as row and column), cast to ``dtype`` with wraparound; RGB channel ``k``:
    ``(row + 2 × column + 85 × k) % 256``."""
    ndim = len(shape)
    if isinstance(found, ImageShape):
        rd, cd, chd, sliders = found.row_dim, found.col_dim, found.channel_dim, found.slider_dims
    else:
        rd, cd, chd = max(0, ndim - 2), max(0, ndim - 1), None
        sliders = tuple(d for d in range(ndim) if d not in (rd, cd))
    grids = np.indices(shape, dtype=np.int64, sparse=True) if ndim else ()
    total: Any = np.zeros(shape, dtype=np.int64)
    if ndim >= 1:
        total = total + grids[rd]
    if ndim >= 2:
        total = total + 2 * grids[cd]
    if chd is not None:
        return ((total + 85 * grids[chd]) % 256).astype(np.uint8)
    flat = np.zeros((1,) * ndim, dtype=np.int64)
    for d in sliders:
        flat = flat * shape[d] + grids[d]
    total = total + 1000 * flat
    if dtype.kind == "b":
        return (total % 2).astype(dtype)
    if dtype.kind in "iu":
        return total.astype(dtype)  # wraparound for small integers
    if dtype.kind == "c":
        return (total + 0.5j * total).astype(dtype)
    return total.astype(dtype)


def _plane_of(values: NDArray[Any], shape: ImageShape, index: tuple[int, ...]) -> NDArray[Any]:
    """The plane of ``values`` at ``index`` as ``(rows, cols[, channels])``."""
    keep = [shape.row_dim, shape.col_dim]
    if shape.channel_dim is not None:
        keep.append(shape.channel_dim)
    sel: list[Any] = []
    kept: list[int] = []
    for d in range(values.ndim):
        if d in keep:
            sel.append(slice(None))
            kept.append(d)
        else:
            sel.append(int(index[d]))
    sub = values[tuple(sel)]
    return np.ascontiguousarray(sub.transpose([kept.index(d) for d in keep]))


def _block_centres(a: int, b: int, k: int) -> NDArray[np.float64]:
    """The mean index of each ``k``-block of ``[a, b)`` (the last one clipped)."""
    n = -(-(b - a) // k) if b > a else 0
    starts = a + np.arange(n, dtype=np.float64) * k
    ends = np.minimum(starts + k, b)
    return (starts + ends - 1) / 2


def _linear_value(plane: _Plane, row: int, col: int) -> int | float:
    lin = plane.image.linear
    value = lin.base + lin.per_row * row + lin.per_col * col + lin.per_slice * plane.slice_no
    if _dtype(plane).kind == "f":
        return float(value)
    return value


def _stored(image: _Image, request: PixelRequest) -> object:
    """The stored value at ``request.index`` (all channels of a colour pixel)."""
    info = image.info
    found = image_shape(info)
    channel_dim = found.channel_dim if isinstance(found, ImageShape) else None
    if image.values is not None:
        if channel_dim is not None and request.channels:
            index = list(request.index)
            out: list[object] = []
            for k in range(request.channels):
                index[channel_dim] = k
                out.append(image.values[tuple(index)].item())
            return tuple(out)
        return image.values[tuple(request.index)].item()
    lin = image.linear
    dims = info.shape or ()
    if isinstance(found, ImageShape):
        rd, cd, sliders = found.row_dim, found.col_dim, found.slider_dims
    else:
        rd, cd, sliders = 0, 1, ()
    slice_no = 0
    for d in sliders:
        slice_no = slice_no * int(dims[d]) + int(request.index[d])
    value = (
        lin.base
        + lin.per_row * request.index[rd]
        + lin.per_col * request.index[cd]
        + lin.per_slice * slice_no
    )
    dt = _info_dtype(info)
    kind = dt.kind
    if kind == "f":
        return float(np.asarray(value, dtype=dt)[()])
    if kind == "b":
        return bool(value)
    return int(value)


def _chunks(n: int, parts: int) -> list[tuple[int, int]]:
    """``[0, n)`` cut into ``parts + 1`` chunks (fewer for small ``n``), in the order first,
    last, then the rest: the last of the list is the end's."""
    count = max(1, min(n, parts + 1)) if n else 1
    bounds = [n * i // count for i in range(count + 1)]
    chunks = [(bounds[i], bounds[i + 1]) for i in range(count)]
    if len(chunks) <= 2:
        return chunks
    return [chunks[0], chunks[-1], *chunks[1:-1]]

"""``ImageService``: the Image tab's facade for opens, overview builds, detail regions and pixel
values (Milestone 5a contract 4.3, 3.3, 3.4, 3.9; UI thread).

It implements ``ports.ImagePort``: it routes each request to the interactive I/O thread
(``IoService`` + ``image_jobs``) or to the background worker (``WOp.IMAGE_OVERVIEW``,
``WOp.IMAGE_REGION``), keeps the bookkeeping that makes late results harmless, and emits one
signal per answer, each a ``Signal(object)`` carrying an ``image_types`` record: ``opened``
(``ImageOpened``), ``updated`` (``ImageUpdate``), ``regionPart`` (``RegionPart``),
``regionReady`` (``RegionResult``), ``pixelReady`` (``PixelValue``) and ``failed``
(``ImageFailed``).

* **Views and generations** (3.9). Every request names its view and the generation it was made
  for; it is served only while that view's ``IoService`` generation is unchanged (an older one
  is dropped unanswered, never emitted). An image view ``("image", n)`` carries the open, the
  overview build and pixel values; its detail regions may name that view or ``("image-region",
  n)`` (both are served by the same per-image state, one region in flight at a time).
  :meth:`ImageService.bump` makes every earlier request of the view it names stale: bumping
  ``("image", n)`` stops the image's open, build, regions and pixel; bumping ``("image-region",
  n)`` stops its regions only. :meth:`ImageService.open` adopts ``request.gen`` (a newer
  generation bumps until it is current) and stops what the view still runs. Worker replies are
  checked here before anything is applied: the generation unchanged and the file still open in
  the version the job was made for.
* **Open flows** (3.3). ``job_image_open`` (VISIBLE, key ``("image-open", view)``) decides
  ``"constant"`` (the complete overview and exact statistics come with ``opened``; no build),
  ``"io_build"`` (``job_image_overview`` on the I/O thread, VISIBLE, key ``("image-overview",
  view)``; a partial per slice; no task) or ``"worker_build"``, which becomes
  ``"detail_only"`` here when the worker is unavailable (A2-9). A worker build is one
  ``WOp.IMAGE_OVERVIEW`` (METADATA) with the task "Building image overview of {name}" (shown
  after 300 ms, progress = data rows done / rows, Cancel = :meth:`stop_overview`). Every build
  gets a fresh ``build_id``.
* **Updates.** ``updated`` carries one ``ImageUpdate`` per overview part (phase
  ``"building"``), the build's end (``OverviewDone``, phase ``"complete"``), and the stop
  (phase ``"stopped"``, on the next event-loop pass, never inside the call).
  :meth:`rebuild_overview` starts a new build of the current plane (Build Overview Again,
  Retry). A build the worker answers ``Cancelled`` (its ``CLOSE_FILE`` of BrowseService's close
  or refresh, whose event bumps the view next) ends quietly with its task.
* **Regions** (3.4 #4). ``job_image_region`` (VISIBLE, key ``("image-region", n)``: a newer
  region of the image replaces a queued one) reads a region decoding at most
  ``io_region_max_bytes`` and answers ``RegionResult(route="io")``, emitted as ``regionReady``.
  A larger one answers ``route="worker"`` at once: with the worker available the service
  submits ``WOp.IMAGE_REGION`` (VISIBLE) after cancelling the image's previous worker region;
  its bands arrive as ``WProgress(RegionPart)`` and are emitted as ``regionPart`` (current
  request only), then its ``RegionResult`` (``values=None``) as ``regionReady``. Without the
  worker, and above ``worker_region_max_bytes``, the answer is ``route="overview"``.
* **Refusals and failures** become ``failed(ImageFailed)`` with the error unchanged: a region
  refused for memory (``BudgetExceededError`` on either route, after the worker's one retry
  with room made) is passed on as it is, so the controller retries once at twice the stride
  and then shows the overview with its status (3.4 #4; the service never retries a region at
  another stride, and never raises a budget for it). ``WORKER_RESTARTED`` resubmits a build
  (with a new ``build_id``; its first update carries ``restarted=True``) or a region once; a
  second restart is treated as a crash. ``WorkerCrashed`` and ``WorkerUnavailable`` of a build
  emit ``failed(op="overview")`` (the built rows stay with the controller); a worker region
  that the worker can no longer serve because it became unavailable is answered
  ``route="overview"``, a crashed one ``failed(op="region")``.
* **Files** closed, refreshed, changed or gone (``BrowseService`` signals): the image views of
  the file are bumped and every request of the file is stopped. :meth:`end_raise` drops the
  view's allowance and releases the raised chunk cache of its dataset on the I/O thread.

Nothing here holds image arrays: parts and results go straight to the signals' receivers.
Results that need no I/O are delivered on the next event-loop pass. Thread: UI (every method,
signal and callback).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import posixpath
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

from PySide6.QtCore import QObject, QTimer, Signal

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.nodeinfo import normalize_path
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.grid_jobs import job_grid_end_raise
from tinyh5.services.image_jobs import (
    IMAGE_IO_BUILD_MAX_BYTES,
    IMAGE_IO_REGION_MAX_BYTES,
    IMAGE_WORKER_REGION_MAX_BYTES,
    job_image_open,
    job_image_overview,
    job_image_pixel,
    job_image_region,
)
from tinyh5.services.image_types import (
    OVERVIEW_PARTIAL_MS,
    ImageFailed,
    ImageOpened,
    ImagePhase,
    ImageRequest,
    ImageUpdate,
    OverviewDone,
    OverviewPart,
    OverviewSpec,
    PixelRequest,
    PixelValue,
    RegionPart,
    RegionRequest,
    RegionResult,
)
from tinyh5.services.io_service import IoService
from tinyh5.services.ports import BrowsePort, WorkerPort
from tinyh5.services.requests import Outcome, Priority, RequestHandle, ViewKey
from tinyh5.services.settings import Settings
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import FileOpened
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

__all__ = [
    "FILE_NOT_OPEN",
    "IMAGE_VIEW_KIND",
    "LABEL_CHARS",
    "REGION_VIEW_KIND",
    "TASK_SHOW_AFTER_MS",
    "WORKER_UNAVAILABLE",
    "ImageService",
    "task_label",
]

log = logging.getLogger(__name__)

#: Longest task or job label (the I/O trace ring keeps 4,096 labels, uncharged).
LABEL_CHARS: Final = 120
#: A worker build's task is listed once it has run this long (3.3).
TASK_SHOW_AFTER_MS: Final = 300
#: The kind of an image view (``image_types.IMAGE_VIEW`` is ``("image", 0)``).
IMAGE_VIEW_KIND: Final = "image"
#: The kind of the view a detail region may name instead (3.9).
REGION_VIEW_KIND: Final = "image-region"
#: What a rebuild gets while the worker is down (5.1's "Worker unavailable" state).
WORKER_UNAVAILABLE: Final = plain_error(
    "WorkerUnavailable",
    "Background work stopped, so the image overview cannot be built.",
    hint="Restart the background worker.",
)
#: What an open of a file that is not open (any more) gets.
FILE_NOT_OPEN: Final = plain_error(
    "FileClosedError",
    "The file was closed before the image could be shown.",
    hint="Open the file again.",
)
_RESTARTED: Final = "WorkerRestarted"
_CRASHED: Final = "WorkerCrashed"
_UNAVAILABLE: Final = "WorkerUnavailable"
_CANCELLED_KIND: Final = "Cancelled"
#: An open may name a generation at most this far ahead of the view's (it is adopted).
_GEN_ADOPT_MAX: Final = 1_024

type _Op = Literal["open", "overview", "region", "pixel"]
type _Route = Literal["none", "io", "worker"]
type _FileKey = tuple[int, int, int, int]


def task_label(name: str) -> str:
    """The worker build's task, "Building image overview of {name}", at most
    :data:`LABEL_CHARS` characters (the name's end kept)."""
    return _label("Building image overview of ", name)


def _label(prefix: str, text: str) -> str:
    """``prefix + text`` of at most :data:`LABEL_CHARS` characters (the text's end kept)."""
    room = LABEL_CHARS - len(prefix)
    if len(text) > room:
        text = "..." + text[-(room - 3) :]
    return prefix + text


def _internal(detail: str) -> ErrorInfo:
    return ErrorInfo(
        kind="InternalError",
        user_message="TinyH5 hit an internal error.",
        hint=None,
        detail=detail,
        technical="",
        internal=True,
    )


def _crashed(error: ErrorInfo) -> ErrorInfo:
    """A second ``WORKER_RESTARTED`` of one job, reported as the crash it amounts to."""
    return dataclasses.replace(
        error, kind=_CRASHED, user_message="The background worker stopped unexpectedly."
    )


def _base(view: ViewKey) -> ViewKey:
    """The image view whose state serves ``view`` (a region view maps to its image's)."""
    if view[0] == REGION_VIEW_KIND:
        return (IMAGE_VIEW_KIND, view[1])
    return view


# ---------------------------------------------------------------------------------- records
@dataclass(eq=False)
class _Build:
    """One overview build of an image (I/O thread or worker)."""

    gen: int
    file_id: int
    file_key: _FileKey
    spec: OverviewSpec
    route: Literal["io", "worker"]
    handle: RequestHandle | None = None
    rid: int = 0
    pid: int | None = None
    restarted: bool = False  #: resubmitted once after WORKER_RESTARTED
    announce: bool = False  #: the next update carries restarted=True
    done: bool = False


@dataclass(eq=False)
class _Region:
    """The detail region in flight for an image: its I/O job, then its worker job."""

    request: RegionRequest
    file_key: _FileKey
    handle: RequestHandle | None = None
    rid: int = 0
    routed: RegionResult | None = None  #: the I/O job's answer that sent it to the worker
    restarted: bool = False
    done: bool = False


@dataclass(eq=False)
class _Pixel:
    request: PixelRequest
    file_key: _FileKey
    handle: RequestHandle | None = None


@dataclass(eq=False)
class _View:
    """What the service holds for one image view (no image array)."""

    view: ViewKey
    file_id: int = -1
    file_key: _FileKey = (0, 0, 0, 0)
    gen: int = -1  #: generation of the current open
    request: ImageRequest | None = None
    opened: ImageOpened | None = None  #: without its overview array
    route: _Route = "none"  #: how this plane's overview is built
    name: str = "/"
    allowance: int = 0
    open_handle: RequestHandle | None = None
    build: _Build | None = None
    task: int | None = None
    region: _Region | None = None
    pixel: _Pixel | None = None


# ---------------------------------------------------------------------------------- service
class ImageService(QObject):
    """UI-facing facade of the Image tab's reads and builds (implements ``ImagePort``).
    Thread: UI for every method, signal and callback."""

    opened = Signal(object)  # ImageOpened
    updated = Signal(object)  # ImageUpdate
    regionPart = Signal(object)  # noqa: N815  RegionPart (worker route, current request only)
    regionReady = Signal(object)  # noqa: N815  RegionResult
    pixelReady = Signal(object)  # noqa: N815  PixelValue
    failed = Signal(object)  # ImageFailed

    def __init__(  # noqa: PLR0917  (the signature is contract 4.3's)
        self,
        io: IoService,
        worker: WorkerPort,
        browse: BrowsePort,
        tasks: TaskRegistry,
        budget: MemoryBudget,
        settings: Settings,
        parent: QObject | None = None,
        *,
        io_build_max_bytes: int = IMAGE_IO_BUILD_MAX_BYTES,
        io_region_max_bytes: int = IMAGE_IO_REGION_MAX_BYTES,
        worker_region_max_bytes: int = IMAGE_WORKER_REGION_MAX_BYTES,
        partial_ms: float = OVERVIEW_PARTIAL_MS,
    ) -> None:
        super().__init__(parent)
        self._io = io
        self._worker = worker
        self._browse = browse
        self._tasks = tasks
        self._budget = budget
        self._settings = settings
        self._io_build_max = int(io_build_max_bytes)
        self._io_region_max = int(io_region_max_bytes)
        self._worker_region_max = int(worker_region_max_bytes)
        if partial_ms < 0:
            raise ValueError(f"partial_ms must not be negative, not {partial_ms}")
        self._partial_ms = float(partial_ms)
        self._closed = False
        self._views: dict[ViewKey, _View] = {}
        self._build_ids = 0
        self._connections: list[tuple[Any, Callable[..., None]]] = []
        for name, slot in (
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_changed),
            ("fileStateChanged", self._on_file_state),
        ):
            self._connect(browse, name, slot)

    def _connect(self, source: object, name: str, slot: Callable[..., None]) -> None:
        signal = getattr(source, name, None)
        if signal is not None:
            signal.connect(slot)
            self._connections.append((signal, slot))

    # ================================================================== ImagePort: generations
    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale and stop its jobs; returns the new
        generation. An image view stops the image's open, build (its task ends), regions and
        pixel; a region view its regions."""
        gen = self._io.bump(view)
        st = self._views.get(_base(view))
        if st is not None:
            if view[0] == REGION_VIEW_KIND:
                self._drop_region(st)
            else:
                self._stop(st)
        return gen

    def generation(self, view: ViewKey) -> int:
        """The view's current generation (the controller's and the tests' checks)."""
        return self._io.generation(view)

    def cancel(self, view: ViewKey) -> None:
        """Stop every request and job of ``view`` (of an image view: its open, build, regions
        and pixel; of a region view: its regions); nothing more is delivered for them."""
        st = self._views.get(_base(view))
        if st is None or self._closed:
            return
        if view[0] == REGION_VIEW_KIND:
            self._drop_region(st)
        else:
            self._stop(st)

    def worker_available(self) -> bool:
        """Whether the background worker can build overviews and read large regions (flow
        ``"detail_only"`` otherwise)."""
        return bool(self._worker.available)

    # ================================================================== ImagePort: open, build
    def open(self, request: ImageRequest) -> None:
        """Open one plane (``job_image_open``) and build its overview by the flow it names
        (module docstring): ``opened``, then ``updated``; ``failed(op="open")`` or
        ``failed(op="overview")``. Earlier work of the view is stopped."""
        if self._closed:
            return
        view = request.view
        current = self._io.generation(view)
        if request.gen < current:
            return  # made for an older generation: dropped unanswered
        if request.gen - current > _GEN_ADOPT_MAX:
            log.warning("image open of %s for generation %d dropped (now %d)", view, request.gen,
                        current)  # fmt: skip
            return
        while self._io.generation(view) < request.gen:
            self.bump(view)
        st = self._view(view)
        self._stop(st)
        st.gen = request.gen
        st.request = request
        st.opened = None
        st.route = "none"
        st.allowance = int(request.allow_temporary_budget)
        st.name = posixpath.basename(normalize_path(request.path)) or "/"
        opened_file = self._file(request.file_id)
        if opened_file is None:
            gen = request.gen
            self._soon(lambda: self._fail(st, view, gen, "open", FILE_NOT_OPEN))
            return
        st.file_id = request.file_id
        st.file_key = opened_file.file_key
        st.open_handle = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(
                job_image_open, request=request, io_build_max_bytes=self._io_build_max
            ),
            functools.partial(self._on_opened, st, request),
            key=("image-open", view),
            label=_label("image open ", request.path),
        )

    def stop_overview(self, view: ViewKey) -> None:
        """The user's stop of a running build: its built rows stay with the controller; its
        task ends; ``updated`` with phase ``"stopped"`` follows on the next event-loop pass."""
        st = self._views.get(_base(view))
        if st is None or self._closed:
            return
        self._stop_build(st, end_task=True)

    def rebuild_overview(self, view: ViewKey) -> None:
        """Build Overview Again (and Retry after a crash): a new build (a new ``build_id``) of
        the view's current plane by its route; a worker build while the worker is unavailable
        fails with :data:`WORKER_UNAVAILABLE` (``op="overview"``) on the next pass. Nothing for
        a constant image or before the open answered."""
        view = _base(view)
        st = self._views.get(view)
        if st is None or self._closed or st.opened is None:
            return
        if st.gen != self._io.generation(view) or st.route == "none":
            return
        if self._file(st.file_id) is None:
            return
        self._end_build(st)
        if st.route == "io":
            self._start_build(st, "io")
        elif self._worker.available:
            self._start_build(st, "worker")
        else:
            gen = st.gen
            self._soon(lambda: self._fail(st, view, gen, "overview", WORKER_UNAVAILABLE))

    def end_raise(self, view: ViewKey) -> None:
        """Drop the temporary memory raise held for ``view`` (Stop Raise): later builds,
        regions and pixels of the view carry none, and the raised chunk cache of its dataset is
        dropped on the I/O thread (``job_grid_end_raise``, METADATA). The worker releases what
        a raise made for each of its jobs when the job ends."""
        st = self._views.get(_base(view))
        if st is None or self._closed:
            return
        st.allowance = 0
        request = st.request
        if request is None or self._file(st.file_id) is None:
            return
        path = normalize_path(request.path)
        self._io.submit(
            Priority.METADATA,
            ("image-raise", st.view[1]),
            functools.partial(job_grid_end_raise, file_id=st.file_id, path=path),
            functools.partial(self._on_side_job, "end raise"),
            label=_label("image end raise ", path),
        )

    # ================================================================== ImagePort: regions, pixels
    def request_region(self, request: RegionRequest) -> None:
        """The block means of a region at the view's resolution (3.4 #4, module docstring):
        ``regionPart`` per band of a worker read, then ``regionReady``; ``failed(op="region")``.
        A newer request of the image replaces a pending one and cancels its worker region. A
        request of an older generation of its view, or of a file that is not open, is
        dropped."""
        if self._closed:
            return
        view = request.view
        if request.gen != self._io.generation(view):
            return
        opened_file = self._file(request.file_id)
        if opened_file is None:
            return
        st = self._view(_base(view))
        self._drop_region(st)
        region = _Region(request, opened_file.file_key)
        st.region = region
        region.handle = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(
                job_image_region,
                request=request,
                io_max_bytes=self._io_region_max,
                worker_max_bytes=self._worker_region_max,
            ),
            functools.partial(self._on_region_io, st, region),
            key=("image-region", st.view),
            label=_label("image region ", request.path),
        )

    def request_pixel(self, request: PixelRequest) -> None:
        """One pixel's stored value (``job_image_pixel``, VISIBLE, key ``("image-pixel",
        view)``): ``pixelReady`` or ``failed(op="pixel")``; a newer request replaces a pending
        one."""
        if self._closed:
            return
        view = request.view
        if request.gen != self._io.generation(view):
            return
        opened_file = self._file(request.file_id)
        if opened_file is None:
            return
        st = self._view(_base(view))
        self._drop_pixel(st)
        pixel = _Pixel(request, opened_file.file_key)
        st.pixel = pixel
        pixel.handle = self._io.submit(
            Priority.VISIBLE,
            view,
            functools.partial(job_image_pixel, request=request),
            functools.partial(self._on_pixel, st, pixel),
            key=("image-pixel", st.view),
            label=_label("image pixel ", request.path),
        )

    def shutdown(self) -> None:
        """Cancel everything, finish every task and disconnect; nothing is emitted afterwards.
        Called first by ``AppServices.shutdown`` (3.9)."""
        if self._closed:
            return
        for st in list(self._views.values()):
            self._stop(st)
        self._closed = True
        for signal, slot in self._connections:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._connections.clear()
        self._views.clear()

    # ================================================================== internals: state
    def _view(self, view: ViewKey) -> _View:
        st = self._views.get(view)
        if st is None:
            st = self._views[view] = _View(view)
        return st

    def _file(self, file_id: int) -> FileOpened | None:
        if self._closed:
            return None
        try:
            return self._browse.file_info(file_id)
        except Exception:
            log.exception("asking for file %s failed", file_id)
            return None

    def _file_is(self, file_id: int, file_key: _FileKey) -> bool:
        opened = self._file(file_id)
        return opened is not None and opened.file_key == file_key

    def _current(self, st: _View, gen: int) -> bool:
        """``st`` is still the view's state at generation ``gen`` and its file is open in the
        version the open saw."""
        if self._closed or self._views.get(st.view) is not st:
            return False
        if gen != st.gen or self._io.generation(st.view) != gen:
            return False
        return self._file_is(st.file_id, st.file_key)

    def _build_current(self, st: _View, build: _Build) -> bool:
        if build.done or st.build is not build:
            return False
        return self._current(st, build.gen) and build.file_key == st.file_key

    def _region_current(self, st: _View, region: _Region) -> bool:
        if region.done or st.region is not region or self._closed:
            return False
        if self._views.get(st.view) is not st:
            return False
        request = region.request
        if self._io.generation(request.view) != request.gen:
            return False
        return self._file_is(request.file_id, region.file_key)

    def _stop(self, st: _View) -> None:
        """Cancel every I/O request and worker job of the image, finish its task and forget its
        open (a later rebuild needs a new open)."""
        if st.open_handle is not None:
            self._io.cancel(st.open_handle)
            st.open_handle = None
        st.opened = None
        st.route = "none"
        self._end_build(st)
        self._drop_region(st)
        self._drop_pixel(st)

    def _halt_build(self, build: _Build) -> None:
        """Stop the build's job (nothing more is delivered for it)."""
        build.done = True
        if build.handle is not None:
            self._io.cancel(build.handle)
            build.handle = None
        if build.rid:
            self._worker_cancel(build.rid)
            build.rid = 0

    def _end_build(self, st: _View) -> None:
        build, st.build = st.build, None
        if build is not None:
            self._halt_build(build)
        self._finish_task(st)

    def _stop_build(self, st: _View, *, end_task: bool) -> None:
        """Stop the running build (the user's stop or the task's Cancel): phase ``"stopped"``
        on the next pass. ``end_task`` False: the registry removed the task already."""
        build = st.build
        if not end_task:
            st.task = None
        if build is None or build.done:
            return
        self._halt_build(build)
        self._finish_task(st)
        self._soon(lambda: self._emit_stopped(st, build))

    def _emit_stopped(self, st: _View, build: _Build) -> None:
        if st.build is not build or not self._current(st, build.gen):
            return
        self._update(st, build, phase="stopped")

    def _drop_region(self, st: _View) -> None:
        region, st.region = st.region, None
        if region is None or region.done:
            return
        region.done = True
        if region.handle is not None:
            self._io.cancel(region.handle)
            region.handle = None
        if region.rid:
            self._worker_cancel(region.rid)
            region.rid = 0

    def _drop_pixel(self, st: _View) -> None:
        pixel, st.pixel = st.pixel, None
        if pixel is not None and pixel.handle is not None:
            self._io.cancel(pixel.handle)
            pixel.handle = None

    def _worker_cancel(self, rid: int) -> None:
        try:
            self._worker.cancel(rid)
        except Exception:
            log.exception("cancelling worker request %s failed", rid)

    def _finish_task(self, st: _View) -> None:
        task_id, st.task = st.task, None
        if task_id is not None:
            self._tasks.finish(task_id)

    # ================================================================== internals: emission
    def _soon(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the next event-loop pass (never inside the caller's call)."""

        def run() -> None:
            if self._closed:
                return
            try:
                fn()
            except Exception:
                log.exception("deferred image result failed")

        QTimer.singleShot(0, self, run)

    def _fail(self, st: _View, view: ViewKey, gen: int, op: _Op, error: ErrorInfo) -> None:
        """Emit ``failed`` for ``view`` at ``gen`` (an internal error is logged at ERROR with
        its traceback first, rule 11) unless the view moved on."""
        if self._closed or self._views.get(st.view) is not st:
            return
        if self._io.generation(view) != gen:
            return
        if error.internal:
            log.error(
                "image %s of view %s failed with an internal error: %s\n%s",
                op,
                view,
                error.detail,
                error.technical,
            )
        self.failed.emit(ImageFailed(view, gen, op, error))

    def _update(
        self,
        st: _View,
        build: _Build,
        *,
        part: OverviewPart | None = None,
        done: OverviewDone | None = None,
        phase: ImagePhase,
    ) -> None:
        restarted, build.announce = build.announce, False
        self.updated.emit(
            ImageUpdate(st.view, build.gen, build.spec.build_id, part, done, phase, restarted)
        )

    def _on_side_job(self, what: str, out: Outcome) -> None:
        if out.ok or out.error is None:
            return
        if out.error.internal:
            log.error("image %s failed: %s\n%s", what, out.error.detail, out.error.technical)
        else:
            log.debug("image %s failed: %s", what, out.error.detail)

    # ================================================================== internals: open
    def _on_opened(self, st: _View, request: ImageRequest, out: Outcome) -> None:
        try:
            if st.open_handle is not None and st.open_handle.rid == out.rid:
                st.open_handle = None
            if not self._current(st, request.gen):
                return
            if not out.ok or not isinstance(out.value, ImageOpened):
                error = out.error if out.error is not None else _internal("open returned nothing")
                self._fail(st, st.view, request.gen, "open", error)
                return
            opened = out.value
            if opened.flow == "worker_build" and not self._worker.available:
                opened = dataclasses.replace(opened, flow="detail_only")
            # the controller adopts the overview array; the service keeps the rest only
            st.opened = dataclasses.replace(opened, overview=None)
            if opened.flow == "io_build":
                st.route = "io"
            elif opened.flow in ("worker_build", "detail_only"):
                st.route = "worker"
            else:
                st.route = "none"
            self.opened.emit(opened)
            if not self._current(st, request.gen):
                return
            if opened.flow == "io_build":
                self._start_build(st, "io")
            elif opened.flow == "worker_build":
                self._start_build(st, "worker")
        except Exception:
            log.exception("delivering an image open failed")

    # ================================================================== internals: builds
    def _start_build(self, st: _View, route: Literal["io", "worker"]) -> None:
        opened = st.opened
        if opened is None:
            return
        self._build_ids += 1
        spec = OverviewSpec(
            view=st.view,
            gen=st.gen,
            build_id=self._build_ids,
            path=opened.path,
            shape=opened.shape,
            index=opened.index,
            part=opened.part,
            rows=opened.rows,
            cols=opened.cols,
            channels=opened.channels,
            factors=opened.factors,
            partial_ms=self._partial_ms,
            allow_temporary_budget=st.allowance,
        )
        build = _Build(st.gen, st.file_id, st.file_key, spec, route)
        st.build = build
        if route == "io":
            build.handle = self._io.submit(
                Priority.VISIBLE,
                st.view,
                functools.partial(job_image_overview, spec=spec, file_id=st.file_id),
                functools.partial(self._on_build_io, st, build),
                key=("image-overview", st.view),
                label=_label("image overview ", spec.path),
            )
            return
        if st.task is None:
            st.task = self._tasks.add(
                task_label(st.name),
                functools.partial(self._on_task_cancel, st.view, st.gen),
                show_after_ms=TASK_SHOW_AFTER_MS,
            )
        self._submit_build(st, build)

    def _submit_build(self, st: _View, build: _Build) -> None:
        opened_file = self._file(build.file_id)
        if opened_file is None or opened_file.file_key != build.file_key:
            build.done = True
            self._finish_task(st)
            return
        build.pid = self._worker.pid
        try:
            rid = self._worker.submit(
                WOp.IMAGE_OVERVIEW,
                file_path=opened_file.path,
                file_key=opened_file.file_key,
                swmr=opened_file.is_swmr,
                spec=build.spec,
                priority=Priority.METADATA,
                on_reply=functools.partial(self._on_build_reply, st, build),
                on_progress=functools.partial(self._on_build_progress, st, build),
            )
        except Exception:
            log.exception("submitting an image overview to the worker failed")
            build.done = True
            self._finish_task(st)
            error = _internal("submitting an image overview to the worker failed")
            gen = build.gen
            self._soon(lambda: self._fail(st, st.view, gen, "overview", error))
            return
        if not build.done:
            build.rid = int(rid)

    def _on_task_cancel(self, view: ViewKey, gen: int) -> None:
        """The build task's Cancel (the registry removed the task): as :meth:`stop_overview`."""
        try:
            st = self._views.get(view)
            if st is None or st.gen != gen or self._closed:
                return
            self._stop_build(st, end_task=False)
        except Exception:
            log.exception("stopping an image overview failed")

    def _part_of(self, build: _Build, value: object) -> OverviewPart | None:
        if isinstance(value, OverviewPart) and value.build_id == build.spec.build_id:
            return value
        return None

    def _progress(self, st: _View, part: OverviewPart) -> None:
        if st.task is not None and part.rows_total > 0:
            self._tasks.set_progress(st.task, min(1.0, part.rows_done / part.rows_total))

    def _on_build_io(self, st: _View, build: _Build, out: Outcome) -> None:
        try:
            if not self._build_current(st, build):
                return
            if out.ok and out.partial:
                part = self._part_of(build, out.value)
                if part is not None:
                    self._update(st, build, part=part, phase="building")
                return
            build.handle = None
            build.done = True
            if out.ok and isinstance(out.value, OverviewDone):
                self._update(st, build, done=out.value, phase="complete")
                return
            error = out.error if out.error is not None else _internal("overview returned nothing")
            self._fail(st, st.view, build.gen, "overview", error)
        except Exception:
            log.exception("delivering an image overview failed")

    def _on_build_progress(self, st: _View, build: _Build, progress: WProgress) -> None:
        try:
            if not self._build_current(st, build):
                return
            part = self._part_of(build, progress.value)
            if part is None:
                return
            self._progress(st, part)
            self._update(st, build, part=part, phase="building")
        except Exception:
            log.exception("delivering an image overview's progress failed")

    def _on_build_reply(self, st: _View, build: _Build, reply: WReply) -> None:
        try:
            if not self._build_current(st, build):
                build.rid = 0
                return
            build.rid = 0
            value = reply.value
            if reply.ok and isinstance(value, OverviewDone):
                if value.build_id != build.spec.build_id:
                    return
                build.done = True
                self._finish_task(st)
                self._update(st, build, done=value, phase="complete")
                return
            error = reply.error if reply.error is not None else _internal("no image overview")
            if error.kind == _RESTARTED and not build.restarted:
                self._resubmit_build(st, build)
                return
            build.done = True
            self._finish_task(st)
            if error.kind == _RESTARTED:  # a second restart of the same build: a crash
                error = _crashed(error)
            if error.kind == _CANCELLED_KIND:
                # The worker closed the file under the build (BrowseService's close or refresh,
                # whose event bumps the view right after): the view moves on, as the plot's.
                return
            if error.kind == _UNAVAILABLE:
                error = WORKER_UNAVAILABLE
            self._fail(st, st.view, build.gen, "overview", error)
        except Exception:
            log.exception("delivering an image overview failed")

    def _resubmit_build(self, st: _View, build: _Build) -> None:
        """``WORKER_RESTARTED``: the build again from its first band with a new ``build_id``
        (once); its first update carries ``restarted=True``."""
        build.done = True
        self._build_ids += 1
        spec = dataclasses.replace(build.spec, build_id=self._build_ids)
        fresh = _Build(
            build.gen,
            build.file_id,
            build.file_key,
            spec,
            "worker",
            restarted=True,
            announce=True,
        )
        st.build = fresh
        if st.task is not None:
            self._tasks.set_progress(st.task, 0.0)
        log.info("image overview %d answered %s; resubmitted as %d", build.spec.build_id,
                 _RESTARTED, spec.build_id)  # fmt: skip
        self._submit_build(st, fresh)

    # ================================================================== internals: regions
    def _on_region_io(self, st: _View, region: _Region, out: Outcome) -> None:
        try:
            if not self._region_current(st, region):
                return
            region.handle = None
            request = region.request
            if not out.ok or not isinstance(out.value, RegionResult):
                region.done = True
                st.region = None
                error = out.error if out.error is not None else _internal("region returned nothing")
                self._fail(st, request.view, request.gen, "region", error)
                return
            result = out.value
            if result.route == "worker":
                if self._worker.available:
                    region.routed = result
                    self._submit_region(st, region)
                    return
                result = dataclasses.replace(result, route="overview")
            region.done = True
            st.region = None
            self.regionReady.emit(result)
        except Exception:
            log.exception("delivering an image region failed")

    def _submit_region(self, st: _View, region: _Region) -> None:
        """``WOp.IMAGE_REGION`` (VISIBLE) of the image's current region; the previous worker
        region was cancelled when this one replaced it."""
        request = region.request
        opened_file = self._file(request.file_id)
        if opened_file is None or opened_file.file_key != region.file_key:
            region.done = True
            st.region = None
            return
        try:
            rid = self._worker.submit(
                WOp.IMAGE_REGION,
                file_path=opened_file.path,
                file_key=opened_file.file_key,
                swmr=opened_file.is_swmr,
                spec=request,
                priority=Priority.VISIBLE,
                on_reply=functools.partial(self._on_region_reply, st, region),
                on_progress=functools.partial(self._on_region_progress, st, region),
            )
        except Exception:
            log.exception("submitting an image region to the worker failed")
            region.done = True
            st.region = None
            error = _internal("submitting an image region to the worker failed")
            self._soon(lambda: self._fail(st, request.view, request.gen, "region", error))
            return
        if not region.done:
            region.rid = int(rid)

    def _on_region_progress(self, st: _View, region: _Region, progress: WProgress) -> None:
        try:
            if not self._region_current(st, region):
                return
            part = progress.value
            request = region.request
            if not isinstance(part, RegionPart):
                return
            if (part.view, part.gen, part.seq) != (request.view, request.gen, request.seq):
                return
            self.regionPart.emit(part)
        except Exception:
            log.exception("delivering an image region's band failed")

    def _on_region_reply(self, st: _View, region: _Region, reply: WReply) -> None:
        try:
            if not self._region_current(st, region):
                region.rid = 0
                return
            region.rid = 0
            request = region.request
            value = reply.value
            if reply.ok and isinstance(value, RegionResult):
                region.done = True
                st.region = None
                if (value.view, value.gen, value.seq) == (request.view, request.gen, request.seq):
                    self.regionReady.emit(value)
                return
            error = reply.error if reply.error is not None else _internal("no image region")
            if error.kind == _RESTARTED and not region.restarted:
                region.restarted = True
                log.info("image region %d answered %s; resubmitted", request.seq, _RESTARTED)
                self._submit_region(st, region)
                return
            region.done = True
            st.region = None
            if error.kind == _RESTARTED:  # a second restart of the same region: a crash
                error = _crashed(error)
            if error.kind == _CANCELLED_KIND:  # the worker closed the file under the region
                return
            if error.kind == _UNAVAILABLE and region.routed is not None:
                self.regionReady.emit(dataclasses.replace(region.routed, route="overview"))
                return
            self._fail(st, request.view, request.gen, "region", error)
        except Exception:
            log.exception("delivering an image region failed")

    # ================================================================== internals: pixels
    def _on_pixel(self, st: _View, pixel: _Pixel, out: Outcome) -> None:
        try:
            if st.pixel is not pixel or self._closed or self._views.get(st.view) is not st:
                return
            st.pixel = None
            request = pixel.request
            if self._io.generation(request.view) != request.gen:
                return
            if not self._file_is(request.file_id, pixel.file_key):
                return
            if out.ok and isinstance(out.value, PixelValue):
                self.pixelReady.emit(out.value)
                return
            error = out.error if out.error is not None else _internal("pixel returned nothing")
            self._fail(st, request.view, request.gen, "pixel", error)
        except Exception:
            log.exception("delivering an image pixel failed")

    # ================================================================== internals: files
    def _forget_file(self, file_id: int) -> None:
        """Bump every image view of the file (its work stops) and stop the regions and pixels
        of the file that other views asked for."""
        for st in list(self._views.values()):
            if st.file_id == file_id:
                self.bump(st.view)
                continue
            if st.region is not None and st.region.request.file_id == file_id:
                self._drop_region(st)
            if st.pixel is not None and st.pixel.request.file_id == file_id:
                self._drop_pixel(st)

    def _on_file_closed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a closed file's image work failed")

    def _on_file_changed(self, event: Any) -> None:
        try:
            self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a refreshed file's image work failed")

    def _on_file_state(self, event: Any) -> None:
        try:
            if getattr(event, "state", None) in ("changed", "gone"):
                self._forget_file(int(event.file_id))
        except Exception:
            log.exception("forgetting a changed file's image work failed")

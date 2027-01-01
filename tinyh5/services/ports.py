"""Interfaces between waves (Qt-free ``typing.Protocol``s).

:class:`WorkerPort` is implemented by ``WorkerClient`` and ``tests.fakes.worker.FakeWorker``
(Milestone 4 adds the step jobs' ``spec`` and ``on_progress`` and the process id, M4 contract
4.2.6; Milestone 5a the ``keep_reply`` cancel, contract 3.6 #5); :class:`BrowsePort` by
``BrowseService`` and ``tests.fakes.browse.FakeBrowse``; :class:`GridPort` (M3 contract 4.3) by
``GridService`` and ``tests.fakes.grid.FakeGrid``; :class:`PlotPort` (M4 contract 4.3) by
``PlotService`` and ``tests.fakes.plot.FakePlot``; :class:`ImagePort`, :class:`StatsPort` and
:class:`ExportPort` (Milestone 5a contract 4.3) by ``ImageService``, ``StatsService`` and
``ExportService`` and by ``tests.fakes.image.FakeImage``, ``tests.fakes.stats.FakeStats`` and
``tests.fakes.export.FakeExport``; :class:`SearchPort` (Milestone 5b contract 4.3.2) by
``SearchService`` and ``tests.fakes.search.FakeSearch``. Every method is called on the UI
thread. The result signals of a BrowsePort implementation are documented on ``BrowseService``
(contract 4.4) and those of a GridPort on ``GridService``, each a ``Signal(object)`` carrying a
``grid_types`` record:
``opened`` (``GridOpened``),
``tilesReady`` (``GridTiles``), ``conventionsReady`` (``Conventions``), ``pathsReady``
(``LocatedAddrs``), ``cellReady`` (``CellValue``), ``copyProgress`` (``CopyProgress``),
``copyReady`` (``CopyText``) and ``failed`` (``GridFailed``); those of a PlotPort are listed on
:class:`PlotPort`, those of the Milestone 5a ports on each Protocol. Protocols cannot declare Qt
signals.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Sequence
from contextlib import AbstractContextManager
from typing import Literal, Protocol

from tinyh5.services.export_types import ExportSpec
from tinyh5.services.grid_types import CellRequest, CopyRequest, TileRequest
from tinyh5.services.image_types import ImageRequest, PixelRequest, RegionRequest
from tinyh5.services.plot_types import (
    ColumnRef,
    CsvRequest,
    DensitySpec,
    HistSpec,
    PlotRequest,
    PointsRequest,
    SiblingsRequest,
    ValueRequest,
    ViewRequest,
)
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.search_types import SearchQuery
from tinyh5.services.stats_types import StatsRequest
from tinyh5.services.types import FileOpened, GroupHint
from tinyh5.services.worker_protocol import WOp, WProgress, WReply

__all__ = [
    "BrowsePort",
    "ExportPort",
    "GridPort",
    "ImagePort",
    "PlotPort",
    "SearchPort",
    "StatsPort",
    "WorkerPort",
    "WorkerState",
]

type WorkerState = Literal["starting", "ready", "restarting", "unavailable", "stopped"]


class WorkerPort(Protocol):
    def submit(
        self,
        op: WOp,
        *,
        file_path: str,
        file_key: tuple[int, int, int, int],
        swmr: bool = False,
        group: str = "",
        start: int = 0,
        count: int = 0,
        name: str = "",
        rows: tuple[tuple[int, str, int], ...] = (),
        value: int = 0,
        paths: tuple[str, ...] = (),
        names: tuple[str, ...] = (),
        addrs: tuple[int, ...] = (),
        index: tuple[int, ...] = (),
        fields: tuple[str, ...] = (),
        spec: object = None,
        priority: Priority = Priority.VISIBLE,
        on_reply: Callable[[WReply], None],
        on_progress: Callable[[WProgress], None] | None = None,
    ) -> int:
        """Queue a job; ``on_reply`` runs on the UI thread with its one reply. Returns the
        request id. The keywords fill the ``WRequest`` fields of the same names (``spec``: the
        ``ScanSpec`` of a ``SCAN`` or the ``RangeSpec`` of an ``M4_RANGE``). ``on_progress``
        runs on the UI thread with each ``WProgress`` of the request (a step job's partial
        results) until its reply or its cancel; it is never called after either."""
        ...

    def cancel(self, rid: int, *, keep_reply: bool = False) -> None:
        """Stop the job. By default the callbacks are dropped at once (nothing more is
        delivered, progress included). With ``keep_reply`` (an export's cancel, Milestone 5a
        contract 3.6 #5) only ``on_progress`` is dropped: a request not sent yet is answered
        ``Cancelled`` on a later event-loop pass (never inside this call), and one the worker
        has already got keeps ``on_reply`` for its one final reply, whichever it is: ``Cancelled``,
        its result when it finished first, ``WORKER_RESTARTED`` when its process was ended
        (the kill of an overdue cancel, a restart) or ``WorkerCrashed``. A request whose reply
        is already on its way gets that reply."""
        ...

    def close_file(self, file_path: str) -> None: ...

    def restart(self) -> None:
        """Reset the crash count and spawn again (after ``unavailable``)."""
        ...

    @property
    def state(self) -> WorkerState: ...

    @property
    def available(self) -> bool:
        """``state`` is not ``"unavailable"`` or ``"stopped"``."""
        ...

    @property
    def pid(self) -> int | None:
        """Process id of the current worker process, ``None`` when none runs. Recorded when a
        scan is submitted, so the temporary cache files of a process that crashed or was
        ended can be removed by its pid (M4 contract 3.7)."""
        ...


class BrowsePort(Protocol):
    """What ``tinyh5/ui`` needs from the browse service."""

    def open_file(self, path: str) -> int: ...
    def cancel_open(self, file_id: int) -> None: ...
    def close_file(self, file_id: int) -> None: ...
    def close_files(self, file_ids: Iterable[int]) -> None: ...
    def refresh_file(self, file_id: int) -> None: ...
    def request_page(
        self,
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        start: int,
        *,
        priority: Priority = Priority.VISIBLE,
    ) -> int: ...
    def cancel_page(self, file_id: int, node_id: int) -> None: ...
    def request_badges(
        self,
        file_id: int,
        node_id: int,
        gen: int,
        group: str,
        rows: Sequence[tuple[int, str, int]],
    ) -> None: ...
    def request_count(self, file_id: int, group: str, hint: GroupHint | None) -> None: ...
    def cancel_count(self, file_id: int, group: str) -> None: ...
    def request_storage_size(
        self,
        file_id: int,
        path: str,
        *,
        view: ViewKey | None = None,
        node_id: int = -1,
        row: int = -1,
        gen: int = -1,
    ) -> int: ...
    def inspect(self, view: ViewKey, file_id: int, path: str) -> int: ...
    def list_attrs(self, view: ViewKey, file_id: int, path: str) -> int: ...
    def read_attr(
        self,
        view: ViewKey,
        file_id: int,
        path: str,
        name: str,
        *,
        vlen: bool = False,
        storage_bytes: int = 0,
        allow_temporary_budget: int = 0,
    ) -> int: ...
    def locate_child(self, file_id: int, group: str, name: str) -> int: ...
    def check_files(self) -> None: ...
    def restart_worker(self) -> None: ...
    def worker_available(self) -> bool: ...
    def bump(self, view: ViewKey) -> int: ...
    def file_path(self, file_id: int) -> str | None: ...
    def file_info(self, file_id: int) -> FileOpened | None: ...


class GridPort(Protocol):
    """What ``tinyh5/ui`` needs from the grid service (M3 contract 4.3). Results arrive through
    the implementation's signals; ``bump`` changes the view's generation (a new dataset, slice
    or dimensions, a refresh, a granted raise; never a scroll, 3.3 #5) and every result of an
    older generation is dropped and released. Milestone 5b adds ``rowLabelsReady``
    (``RowLabels``: a variable-length CF ``coordinates`` attribute resolved after the
    ``conventionsReady`` reply, 3.6.5), for ``GridController.apply_row_labels``."""

    def bump(self, view: ViewKey) -> int:
        """Make every earlier open and tile request of ``view`` stale; the new generation."""
        ...

    def open(self, view: ViewKey, file_id: int, path: str) -> int:
        """Bump ``view`` and open the dataset at ``path``: ``opened`` (``GridOpened``) or
        ``failed(op="open")``. Returns the new generation."""
        ...

    def request_tiles(
        self,
        request: TileRequest,
        *,
        priority: Priority,
        key: Hashable,
        task_label: str | None = None,
    ) -> None:
        """Read ``request.keys``: ``tilesReady`` (partial and final ``GridTiles``) or
        ``failed(op="tiles")``. A newer request with the same ``key`` stops this one at its
        next tile (tiles already delivered stay delivered). With ``task_label`` a task is
        registered (shown after 300 ms) whose button discards the result."""
        ...

    def cancel_tiles(self, view: ViewKey) -> None:
        """Stop every tile request of ``view``; nothing more is delivered for them."""
        ...

    def request_conventions(
        self,
        view: ViewKey,
        gen: int,
        file_id: int,
        pending: tuple[tuple[str, tuple[str, ...]], ...],
    ) -> None:
        """Read the variable-length convention attributes of ``pending`` (``GridOpened``'s)
        in the worker: ``conventionsReady``, also when the worker fails (every value ``None``
        with the error's text)."""
        ...

    def request_row_labels(
        self, view: ViewKey, gen: int, file_id: int, path: str, coordinates: str
    ) -> None:
        """Resolve the CF ``coordinates`` text of the view's dataset ``path`` again:
        ``rowLabelsReady`` (``RowLabels``) when it still applies. The view's owner calls it
        after a bump of its own while an answer was outstanding (Milestone 5b, gate 3)."""
        ...

    def locate(self, file_id: int, addrs: Collection[int]) -> None:
        """Find paths of object addresses in the worker (known, in-flight and not-found ones
        are skipped): ``pathsReady`` (``LocatedAddrs``) after each reply."""
        ...

    def path_of(self, file_id: int, addr: int) -> str | None:
        """The path found for ``addr`` (no I/O); ``None`` when unknown or not found."""
        ...

    def is_missing(self, file_id: int, addr: int) -> bool:
        """LOCATE found no link to ``addr`` (3.5)."""
        ...

    def paths_snapshot(self, file_id: int) -> tuple[tuple[int, str], ...]:
        """The known ``(address, path)`` pairs of the file, for a ``CopyRequest``."""
        ...

    def read_cell(self, request: CellRequest) -> None:
        """A cell's full value for its popover: ``cellReady`` (``CellValue``) or
        ``failed(op="cell")``."""
        ...

    def cancel_cell(self, view: ViewKey) -> None:
        """Stop the popover read of ``view``; it ends with ``failed(op="cell")`` and a
        ``Cancelled`` error."""
        ...

    def copy(self, request: CopyRequest, *, label: str) -> None:
        """Build the TSV of ``request`` off the UI thread as a task named ``label``:
        ``copyProgress`` then ``copyReady`` (``CopyText``), or ``failed(op="copy")``. One copy
        per view: a new one cancels the old; a bump does not touch it."""
        ...

    def cancel_copy(self, view: ViewKey) -> None:
        """Stop the copy of ``view``; its task finishes as cancelled."""
        ...

    def end_raise(self, view: ViewKey, file_id: int, path: str) -> None:
        """Drop the raised one-chunk chunk cache held for the dataset (Stop Raise, 4.1.3 #7)."""
        ...

    def clear_caches(self, file_id: int) -> None:
        """Drop the file's cached blocks and chunk caches (tests and ``measure_m3`` only)."""
        ...

    def worker_available(self) -> bool:
        """Whether the background worker can take requests (degraded mode otherwise)."""
        ...


class PlotPort(Protocol):
    """What ``tinyh5/ui/plot`` needs from the plot service (M4 contract 4.3, 3.3-3.11).

    Results arrive through the implementation's signals, each a ``Signal(object)`` carrying a
    ``plot_types`` record: ``opened`` (``PlotOpened``), ``updated`` (``PlotUpdate``: coarse
    parts, scan partials and results, histogram and density snapshots, rebuilt column specs),
    ``viewReady`` (``ViewResult``), ``pointsReady`` (``PointsResult``), ``valueReady``
    (``ValueResult``), ``exportProgress`` (``ExportProgress``), ``exportDone``
    (``ExportDone``), ``siblingsReady`` (``Siblings``), ``cacheInfo`` (``CacheInfo``) and
    ``failed`` (``PlotFailed``). A view ``("plot", v)`` has one generation: :meth:`bump`
    changes it only when what the plot means changes (another dataset, series set, X, chart,
    complex part, slice, a density plot's log axis, a file refresh, close or change, an
    approved raise), never on zoom or pan; results of an older generation are dropped and
    never emitted. Thread: UI (every method)."""

    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale and cancel its worker jobs (scans
        included); returns the new generation."""
        ...

    def open(self, request: PlotRequest) -> None:
        """Open the plot of ``request`` (``job_plot_open``, then the flow of 3.3 its
        ``PlotOpened.flow`` names): ``opened``, then ``updated`` (``PlotUpdate`` phases
        ``"coarse"``, ``"scanning"``, ``"complete"`` or ``"approximate"``), or
        ``failed(op="open")`` (``"coarse"``, ``"scan"`` for the later steps). Earlier work of
        the view is cancelled; results carry ``request.gen``."""
        ...

    def request_view(self, request: ViewRequest) -> None:
        """The visible range at screen resolution (3.6 #6): ``viewReady`` (``ViewResult``,
        raw M4, file levels or ``served=False``) and, for a settled non-exact answer, the
        worker's exact one (``M4_RANGE``) as a second ``viewReady``; ``failed(op="view")`` or
        ``failed(op="range")``. A newer request of the view replaces a queued one (key
        ``("plot-view", view)``)."""
        ...

    def request_points(self, request: PointsRequest) -> None:
        """The raw points of one scatter series: ``pointsReady`` (``PointsResult``) or
        ``failed(op="points")``."""
        ...

    def request_value(self, request: ValueRequest) -> None:
        """The stored values of one row (the selected point, 3.6 #9): ``valueReady``
        (``ValueResult``) or ``failed(op="value")``. A newer request of the view replaces a
        queued one."""
        ...

    def request_hist(self, view: ViewKey, ref: ColumnRef, spec: HistSpec) -> None:
        """A histogram scan of one series in the worker: ``updated`` with ``ScanPartial.hist``
        snapshots, then ``ScanResult.hist``; ``failed(op="hist")`` (``WorkerUnavailable`` when
        the worker is down)."""
        ...

    def request_density(
        self, view: ViewKey, x: ColumnRef | None, y: ColumnRef, spec: DensitySpec
    ) -> None:
        """A density scan of one series (``y`` against ``x``, or against the row index when
        ``x`` is ``None``) in the worker: ``updated`` with
        ``ScanPartial.density`` snapshots, then ``ScanResult.density``;
        ``failed(op="density")``."""
        ...

    def cancel(self, view: ViewKey) -> None:
        """Stop every request and worker job of ``view`` (scans included, 7 #3); nothing more
        is delivered for them. A CSV export is not touched (:meth:`cancel_export`)."""
        ...

    def export_csv(self, request: CsvRequest, *, label: str) -> None:
        """Write the plotted data of ``request`` off the UI thread as a task named ``label``
        (5.4, rule 16): ``exportProgress`` then ``exportDone``, or ``failed(op="export")``. One
        export per view: a new one replaces the old; a bump does not touch it."""
        ...

    def cancel_export(self, view: ViewKey) -> None:
        """Stop the CSV export of ``view``; its part file is removed and nothing more is
        delivered for it."""
        ...

    def siblings(self, request: SiblingsRequest) -> None:
        """Equal-length 1-D datasets among the first 1,000 links of ``request.group``
        [UX4]: ``siblingsReady`` (``Siblings``) or ``failed(op="siblings")``."""
        ...

    def cache_info(self) -> None:
        """The disk cache's size: ``cacheInfo`` (``CacheInfo``, ``freed`` 0) or
        ``failed(op="cache")``."""
        ...

    def clear_cache(self) -> None:
        """Delete the cache files (temporaries of live writers are kept): ``cacheInfo`` with
        what was freed, or ``failed(op="cache")``."""
        ...

    def set_cache_cap(self, cap: int) -> None:
        """The disk cache's cap in bytes (0: no disk cache) for later lookups and scans."""
        ...

    def end_raise(self, view: ViewKey) -> None:
        """Drop the temporary memory raise held for ``view`` (Stop Raise)."""
        ...

    def worker_available(self) -> bool:
        """Whether the background worker can take scans (flow E and the histogram and density
        state of 4.6 otherwise)."""
        ...

    def hold(self) -> AbstractContextManager[None]:
        """The I/O thread starts no job, of any view, until the block ends
        (``IoService.hold``): for UI work that its jobs would slow down by competing for the GIL.
        Short: every read of the window waits."""
        ...


class ImagePort(Protocol):
    """What ``tinyh5/ui/image`` needs from the image service (Milestone 5a contract 4.3, 3.3,
    3.4). Results arrive through the implementation's signals, each a ``Signal(object)`` carrying
    an ``image_types`` record: ``opened`` (``ImageOpened``), ``updated`` (``ImageUpdate``: the
    overview's partials and its end, phases ``"building"``, ``"complete"``, ``"stopped"``),
    ``regionPart`` (``RegionPart``: the bands of a worker region, current request only),
    ``regionReady`` (``RegionResult``), ``pixelReady`` (``PixelValue``) and ``failed``
    (``ImageFailed``). A view has one generation: :meth:`bump` changes it on a new dataset,
    plane, complex part or dimensions, a file refresh, close or change and an approved raise,
    never on zoom or pan; results of an older generation are dropped and never emitted.
    Thread: UI (every method)."""

    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale and stop its jobs; the new
        generation."""
        ...

    def open(self, request: ImageRequest) -> None:
        """Open one plane (``job_image_open``) and build its overview by the flow
        ``ImageOpened.flow`` names: ``opened``, then ``updated``; ``failed(op="open")`` or
        ``failed(op="overview")``. Earlier work of the view is stopped."""
        ...

    def request_region(self, request: RegionRequest) -> None:
        """The block means of a region at the view's resolution (3.4 #4): ``regionPart`` per
        band of a worker read, then ``regionReady`` (route ``"io"`` with values, ``"worker"``
        without, ``"overview"`` when too large to read); ``failed(op="region")``. A newer
        request of the view replaces a pending one and cancels the previous worker region."""
        ...

    def request_pixel(self, request: PixelRequest) -> None:
        """One pixel's stored value: ``pixelReady`` (``PixelValue``) or
        ``failed(op="pixel")``."""
        ...

    def stop_overview(self, view: ViewKey) -> None:
        """The user's stop of a running build: its built bands stay, ``updated`` with phase
        ``"stopped"``."""
        ...

    def rebuild_overview(self, view: ViewKey) -> None:
        """Build Overview Again: a new build of the view's current plane (a new
        ``build_id``)."""
        ...

    def cancel(self, view: ViewKey) -> None:
        """Stop every request and job of ``view``; nothing more is delivered for them."""
        ...

    def end_raise(self, view: ViewKey) -> None:
        """Drop the temporary memory raise held for ``view`` (Stop Raise)."""
        ...

    def worker_available(self) -> bool:
        """Whether the background worker can build overviews and read large regions (flow
        ``"detail_only"`` otherwise)."""
        ...


class StatsPort(Protocol):
    """What the column statistics pane needs from the statistics service (Milestone 5a contract
    4.3, 3.5). Results arrive through the implementation's ``updated`` signal
    (``Signal(object)``: a ``stats_types.StatsUpdate`` holding every requested column in request
    order). Thread: UI (every method)."""

    def bump(self, view: ViewKey) -> int:
        """Make every earlier request of ``view`` stale and stop its work; the new
        generation."""
        ...

    def request(self, request: StatsRequest) -> None:
        """The statistics of ``request.refs``: ``updated`` after the lookups and the open, per
        scan partial (``"scanning"``) and per result (``"exact"``), on stop and failure."""
        ...

    def stop(self, view: ViewKey) -> None:
        """The user's stop: the waiting columns become ``"stopped"`` keeping their last
        partial."""
        ...

    def cancel(self, view: ViewKey) -> None:
        """Stop every request and job of ``view``; nothing more is delivered for them."""
        ...

    def end_raise(self, view: ViewKey) -> None:
        """Drop the temporary memory raise held for ``view`` (Stop Raise)."""
        ...

    def worker_available(self) -> bool:
        """Whether the background worker can take scans (``"unavailable"`` otherwise)."""
        ...


class ExportPort(Protocol):
    """What the export dialog and the window need from the export service (Milestone 5a
    contract 4.3, 3.6). Results arrive through the implementation's signals, each a
    ``Signal(object)`` carrying an ``export_types`` record: ``progress``
    (``DataExportProgress``), ``finished`` (``DataExportDone``) and ``failed``
    (``DataExportFailed``, ``cancelled=True`` after :meth:`cancel`). Each started export ends
    with exactly one ``finished`` or ``failed``. Exports are not bound to a view: navigating
    away keeps them running; closing, refreshing or changing their file ends them. Thread: UI
    (every method)."""

    def start(self, file_id: int, spec: ExportSpec, *, label: str) -> int:
        """Run the export of ``spec`` in the worker as a task named ``label``; returns
        ``spec.export_id``. Raises ``ValueError`` when ``spec.out_path`` is the target of a
        running export (5.3) or the id is already running."""
        ...

    def cancel(self, export_id: int) -> None:
        """Stop the export (a ``keep_reply`` cancel, 3.6 #5): its task ends at once; ``failed``
        with ``cancelled=True`` follows, or ``finished`` when the export completed first."""
        ...

    def is_target(self, out_path: str) -> bool:
        """Whether a running export writes ``out_path`` (paths compared normalized)."""
        ...

    def running(self) -> tuple[int, ...]:
        """The ids of the exports that have not ended yet, in start order."""
        ...

    def worker_available(self) -> bool:
        """Whether the background worker can take exports (the dialog's Export… otherwise
        disabled)."""
        ...


class SearchPort(Protocol):
    """What the Search Results pane needs from the search service (Milestone 5b contract 4.3.1,
    4.3.2, 3.3). Results arrive through the implementation's signals, each a ``Signal(object)``
    carrying a ``search_types`` record: ``partReady`` (``SearchPart``: the hits found since the
    last part and the counters, the current search only), ``finished`` (``SearchDone``: the
    hits not yet sent, the counters, the error samples and why it stopped early) and ``failed``
    (``SearchFailed``: the user's stop, kind ``"Cancelled"``; the file closed, refreshed or
    changed with the 5.1 texts, kinds ``"FileClosedError"``, ``"FileRefreshedError"``,
    ``"FileChangedError"``, ``"FileGoneError"``; ``"WorkerRestarted"`` (never sent again),
    ``"WorkerCrashed"``, ``"WorkerUnavailable"``; any other error of the walk). Each started
    search ends with exactly one ``finished`` or ``failed``, except one replaced by a newer
    :meth:`start` or ended by ``shutdown``, which ends silently. Thread: UI (every method)."""

    def start(self, file_id: int, query: SearchQuery) -> int:
        """Search the whole file ``file_id`` for ``query`` in the background worker; returns
        the new search id. The previous search, if any, is cancelled first (one at a time)."""
        ...

    def cancel(self) -> None:
        """Stop the current search: ``failed`` with kind ``"Cancelled"`` follows on a later
        event-loop pass (the pane's "stopped" state); nothing more is delivered for it."""
        ...

    def current(self) -> tuple[int, int] | None:
        """``(search id, file id)`` of the search running now, ``None`` when none runs."""
        ...

    def available(self) -> bool:
        """Whether the background worker can take a search."""
        ...

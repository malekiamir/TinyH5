"""Interfaces between waves (Qt-free ``typing.Protocol``s).

:class:`WorkerPort` is implemented by ``WorkerClient`` and ``tests.fakes.worker.FakeWorker``;
:class:`BrowsePort` by ``BrowseService`` and ``tests.fakes.browse.FakeBrowse``;
:class:`GridPort` (M3 contract 4.3) by ``GridService`` and ``tests.fakes.grid.FakeGrid``. Every
method is called on the UI thread. The result signals of a BrowsePort implementation are
documented on ``BrowseService`` (contract 4.4) and those of a GridPort on ``GridService``, each
a ``Signal(object)`` carrying a ``grid_types`` record: ``opened`` (``GridOpened``),
``tilesReady`` (``GridTiles``), ``conventionsReady`` (``Conventions``), ``pathsReady``
(``LocatedAddrs``), ``cellReady`` (``CellValue``), ``copyProgress`` (``CopyProgress``),
``copyReady`` (``CopyText``) and ``failed`` (``GridFailed``). Protocols cannot declare Qt
signals.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Sequence
from typing import Literal, Protocol

from tinyh5.services.grid_types import CellRequest, CopyRequest, TileRequest
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.types import FileOpened, GroupHint
from tinyh5.services.worker_protocol import WOp, WReply

__all__ = ["BrowsePort", "GridPort", "WorkerPort", "WorkerState"]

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
        priority: Priority = Priority.VISIBLE,
        on_reply: Callable[[WReply], None],
    ) -> int:
        """Queue a job; ``on_reply`` runs on the UI thread with its one reply. Returns the
        request id. The keywords fill the ``WRequest`` fields of the same names."""
        ...

    def cancel(self, rid: int) -> None:
        """Drop the callback at once (nothing more is delivered) and stop the job."""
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
    older generation is dropped and released."""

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

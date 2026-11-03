"""Interfaces between waves (Qt-free ``typing.Protocol``s).

:class:`WorkerPort` is implemented by ``WorkerClient`` and ``tests.fakes.worker.FakeWorker``;
:class:`BrowsePort` by ``BrowseService`` and ``tests.fakes.browse.FakeBrowse``. Every method
is called on the UI thread. The result signals of a BrowsePort implementation are documented
on ``BrowseService`` (contract 4.4); Protocols cannot declare Qt signals.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal, Protocol

from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.types import FileOpened, GroupHint
from tinyh5.services.worker_protocol import WOp, WReply

__all__ = ["BrowsePort", "WorkerPort", "WorkerState"]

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
        priority: Priority = Priority.VISIBLE,
        on_reply: Callable[[WReply], None],
    ) -> int:
        """Queue a job; ``on_reply`` runs on the UI thread with its one reply. Returns the
        request id."""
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

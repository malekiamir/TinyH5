"""``BrowseService`` (contract 4.4 and 8.1) with a manual-mode ``IoService`` (jobs run when the
test calls ``run_pending``) and a queued ``FakeWorker`` (replies when the test calls its
``run_pending``): file ids and display names, live ids and stale results, routing between the
I/O thread and the worker, the count rules of 7.2, tasks, liveness, degraded mode, shutdown."""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.worker import FakeWorker
from tests.services.plain import assert_plain
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, MemoryBudget
from tinyh5.core.errors import FileChangedError, FileGoneError
from tinyh5.core.filehandle import FileKey
from tinyh5.core.nodeinfo import child_entries
from tinyh5.core.util import KiB, MiB, measure_graph_bytes
from tinyh5.services import browse as browse_mod
from tinyh5.services import io_context as jobs
from tinyh5.services.browse import BrowseService, disambiguate
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.io_context import IoContext
from tinyh5.services.io_service import IoService
from tinyh5.services.page_cost import ATTR_IO_MAX_BYTES, PAGE_SIZE, WORKER_PAGE_SIZE, PageRouter
from tinyh5.services.ports import WorkerPort
from tinyh5.services.requests import Priority
from tinyh5.services.statprobe import KeyResult, StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import (
    AttrList,
    AttrValue,
    BadgeBatch,
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    FileStateEvent,
    GroupCount,
    GroupHint,
    Inspected,
    Kind,
    Located,
    PageData,
    PageFailed,
    RequestFailed,
    StorageSize,
)
from tinyh5.services.worker_protocol import WOp, WRequest

pytestmark = pytest.mark.gui

INSPECTOR = ("inspector", 0)
#: Windows refuses to rename or delete a file another handle holds open (HDF5's sec2 driver
#: opens without FILE_SHARE_DELETE) and enforces HDF5's lock on a second writer.
needs_posix = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows cannot rename, delete or write a file another handle holds open",
)
SIGNALS = (
    "fileOpening",
    "fileOpened",
    "fileOpenFailed",
    "fileClosed",
    "fileRefreshed",
    "fileStateChanged",
    "pageReady",
    "pageFailed",
    "badgesReady",
    "countReady",
    "inspected",
    "attrsReady",
    "attrPreviewsReady",
    "attrValueReady",
    "located",
    "requestFailed",
    "storageSizeReady",
    "workerStateChanged",
    "displayNameChanged",
)


# ---------------------------------------------------------------------------------- harness
class FakeStatProbe:
    """Records ``keys`` requests; the test answers them (on the UI thread, which the service
    must handle like the probe thread's callback: through its queued bridge)."""

    def __init__(self) -> None:
        self.requests: list[
            tuple[list[str], Callable[[dict[str, KeyResult]], None], float | None]
        ] = []

    def keys(
        self,
        paths: Sequence[str],
        done: Callable[[dict[str, KeyResult]], None],
        *,
        timeout_s: float | None = None,
    ) -> None:
        self.requests.append((list(paths), done, timeout_s))

    def answer(self, result: Callable[[str], KeyResult]) -> None:
        paths, done, _ = self.requests.pop(0)
        done({p: result(p) for p in paths})

    def key_now(self, path: str, timeout_s: float) -> KeyResult:  # pragma: no cover
        del path, timeout_s
        return "timeout"

    def close(self) -> None:
        pass


@dataclass
class Harness:
    browse: BrowseService
    io: IoService
    worker: FakeWorker
    tasks: TaskRegistry
    stat: FakeStatProbe
    budget: MemoryBudget
    contexts: list[IoContext]
    events: list[tuple[str, object]] = field(default_factory=list)

    def of(self, name: str) -> list[Any]:
        return [value for signal, value in self.events if signal == name]

    def names(self) -> list[str]:
        return [signal for signal, _ in self.events]

    def run(self) -> int:
        """Run every queued I/O job (results are delivered synchronously)."""
        return self.io.run_pending()

    @property
    def ctx(self) -> IoContext:
        return self.contexts[0]

    def open(self, path: Path | str) -> FileOpened:
        file_id = self.browse.open_file(str(path))
        self.run()
        opened = self.browse.file_info(file_id)
        assert opened is not None, self.of("fileOpenFailed")
        return opened


def make_harness(
    budget: MemoryBudget,
    *,
    router: PageRouter | None = None,
    worker_mode: str = "queued",
    **ctx_kwargs: Any,
) -> Harness:
    contexts: list[IoContext] = []

    def factory() -> IoContext:
        ctx = IoContext(budget, **ctx_kwargs)
        contexts.append(ctx)
        return ctx

    io = IoService(factory, mode="manual", check_payloads=True)
    worker = FakeWorker(MemoryBudget(256 * MiB), mode=worker_mode)  # type: ignore[arg-type]
    tasks = TaskRegistry()
    stat = FakeStatProbe()
    browse = BrowseService(
        io, cast(WorkerPort, worker), tasks, budget, cast(StatProbe, stat), router=router
    )
    h = Harness(browse, io, worker, tasks, stat, budget, contexts)
    for name in SIGNALS:
        getattr(browse, name).connect(functools.partial(_record, h.events, name))
    # Manual mode creates the I/O context with its first job: run a no-op job now.
    io.submit(Priority.VISIBLE, ("files", 0), functools.partial(jobs.job_close, file_id=0), _ignore)
    io.run_pending()
    assert len(contexts) == 1
    return h


def _ignore(out: object) -> None:
    del out


def _record(events: list[tuple[str, object]], name: str, value: object) -> None:
    assert_plain(value)
    events.append((name, value))


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def make(qapp: Any, budget: MemoryBudget) -> Iterator[Callable[..., Harness]]:
    """``make(**options)``: a harness on the test's budget; all are shut down after the test."""
    del qapp
    made: list[Harness] = []

    def factory(**options: Any) -> Harness:
        harness = make_harness(options.pop("budget", budget), **options)
        made.append(harness)
        return harness

    yield factory
    for harness in made:
        harness.browse.shutdown()
        harness.worker.close()
        harness.tasks.deleteLater()
        harness.browse.deleteLater()
        assert harness.budget.used(HDF5_CACHES) == 0
        assert harness.budget.used(DECODED_STRINGS) == 0


@pytest.fixture
def h(make: Callable[..., Harness]) -> Harness:
    return make()


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def wide(fixtures: FixtureStore) -> Path:
    return fixtures.path("wide_group", "wide_group.h5")


@pytest.fixture
def scratch(fixtures: FixtureStore, tmp_path: Path) -> Path:
    path = tmp_path / "scratch.h5"
    shutil.copy(fixtures.path("zoo", "userblock.h5"), path)
    return path


def wait(qtbot: QtBot, condition: Callable[[], bool]) -> None:
    qtbot.waitUntil(condition, timeout=10_000)


# ---------------------------------------------------------------------------------- open
def test_open_emits_opening_then_opened(h: Harness, zoo: Path) -> None:
    file_id = h.browse.open_file(str(zoo))
    assert file_id == 1
    assert h.of("fileOpening") == [FileOpening(1, os.path.abspath(zoo))]  # synchronously
    assert h.browse.file_info(1) is None
    assert h.browse.file_path(1) == os.path.abspath(zoo)
    h.run()
    (opened,) = h.of("fileOpened")
    assert isinstance(opened, FileOpened)
    assert opened.file_id == 1
    assert opened.display_name == "zoo.h5"
    assert opened.root_page.names == child_entries(h.ctx.handle(1), "/", 0, PAGE_SIZE).names
    assert h.browse.file_info(1) is opened
    assert h.browse.open_file_ids() == [1]


def test_duplicate_open_returns_the_same_id(h: Harness, zoo: Path) -> None:
    first = h.browse.open_file(str(zoo))
    again = h.browse.open_file(str(zoo.parent / "." / zoo.name))  # same path, other spelling
    assert first == again
    assert len(h.of("fileOpening")) == 1
    h.run()
    assert h.browse.open_file(str(zoo)) == first
    assert len(h.of("fileOpening")) == 1
    assert len(h.of("fileOpened")) == 1


def test_failed_open_is_retried_under_the_same_id(h: Harness, fixtures: FixtureStore) -> None:
    bad = fixtures.path("bad", "bad_hdf4.hdf")
    file_id = h.browse.open_file(str(bad))
    h.run()
    (failed,) = h.of("fileOpenFailed")
    assert isinstance(failed, FileOpenFailed)
    assert failed.file_id == file_id
    assert failed.error.kind == "NotHDF5Error"
    assert not failed.error.internal
    assert h.browse.file_info(file_id) is None
    assert h.browse.open_file(str(bad)) == file_id  # "Try Again"
    assert len(h.of("fileOpening")) == 2
    h.run()
    assert len(h.of("fileOpenFailed")) == 2
    h.browse.refresh_file(file_id)  # refresh of a failed file opens it again too
    assert len(h.of("fileOpening")) == 3
    h.run()
    h.browse.close_file(file_id)
    assert h.of("fileClosed") == [FileClosed(file_id)]
    assert h.browse.file_path(file_id) is None


def test_close_while_opening_drops_the_late_result(h: Harness, zoo: Path) -> None:
    file_id = h.browse.open_file(str(zoo))
    h.browse.close_file(file_id)
    assert h.of("fileClosed") == [FileClosed(file_id)]
    h.run()
    assert h.of("fileOpened") == []
    assert h.ctx.file_ids() == []
    assert h.budget.used(HDF5_CACHES) == 0


def test_close_after_the_open_ran_closes_on_the_io_thread(
    h: Harness, zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = jobs.job_open

    def open_then_close(ctx: IoContext, token: Any, *, file_id: int, path: str) -> FileOpened:
        opened = real(ctx, token, file_id=file_id, path=path)
        h.browse.close_file(file_id)  # the user closes it while the result is on its way
        return opened

    monkeypatch.setattr(jobs, "job_open", open_then_close)
    file_id = h.browse.open_file(str(zoo))
    h.run()
    assert h.of("fileOpened") == []
    assert h.of("fileClosed") == [FileClosed(file_id)]
    assert h.ctx.file_ids() == []  # the late FileOpened was closed by job_close
    assert h.budget.used(HDF5_CACHES) == 0


def test_cancel_open(h: Harness, zoo: Path, wide: Path) -> None:
    file_id = h.browse.open_file(str(zoo))
    h.browse.cancel_open(file_id)
    assert h.of("fileClosed") == [FileClosed(file_id)]
    h.run()
    assert h.of("fileOpened") == []
    other = h.open(wide)
    h.browse.cancel_open(other.file_id)  # not opening: nothing happens
    assert h.browse.file_info(other.file_id) is other
    assert len(h.of("fileClosed")) == 1


def test_display_names_of_files_sharing_a_name(h: Harness, tmp_path: Path) -> None:
    paths = []
    for folder in ("run1", "run2"):
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / "data.h5"
        with h5py.File(path, "w") as f:
            f["x"] = np.arange(3)
        paths.append(path)
    first = h.open(paths[0])
    assert first.display_name == "data.h5"
    second = h.open(paths[1])
    assert second.display_name == "data.h5 — run2"
    assert h.of("displayNameChanged") == [(first.file_id, "data.h5 — run1")]
    info = h.browse.file_info(first.file_id)
    assert info is not None
    assert info.display_name == "data.h5 — run1"
    h.browse.close_file(second.file_id)
    assert h.of("displayNameChanged")[-1] == (first.file_id, "data.h5")


def _tiny_files(root: Path, names: int, folders: int) -> list[Path]:
    """``names`` basenames in each of ``folders`` folders (``run00/data_000.h5`` ...)."""
    paths = []
    for folder in range(folders):
        (root / f"run{folder:02d}").mkdir()
        for name in range(names):
            path = root / f"run{folder:02d}" / f"data_{name:03d}.h5"
            with h5py.File(path, "w") as f:
                f["x"] = 1
            paths.append(path)
    return paths


def test_display_names_look_only_at_files_sharing_the_name(
    h: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening or closing a file works out the names of the files sharing its basename only:
    200 files (20 names x 10 folders) cost O(files x group), not O(files^2) (Close All of 400
    files spent 157 ms here)."""
    paths = _tiny_files(tmp_path, 20, 10)
    seen: list[int] = []
    real = browse_mod.disambiguate

    def spy(group: Sequence[str]) -> list[str]:
        seen.append(len(group))
        return real(group)

    monkeypatch.setattr(browse_mod, "disambiguate", spy)
    ids = [h.open(path).file_id for path in paths]
    assert sum(seen) <= len(paths) * 10  # each open: its group of at most 10
    info = h.browse.file_info(ids[0])
    assert info is not None
    assert info.display_name == "data_000.h5 — run00"
    seen.clear()
    for file_id in ids[:-1]:
        h.browse.close_file(file_id)
    assert sum(seen) <= len(paths) * 10
    last = h.browse.file_info(ids[-1])
    assert last is not None
    assert last.display_name == "data_019.h5"  # alone with its name again
    h.run()


def test_close_files_closes_each_once_and_renames_the_rest_once(
    h: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _tiny_files(tmp_path, 2, 3)  # run00..02 / data_000.h5, data_001.h5
    ids = [h.open(path).file_id for path in paths]
    keep = ids[1]  # run00/data_001.h5
    gone = [i for i in ids if i != keep]
    seen: list[list[str]] = []
    real = browse_mod.disambiguate

    def spy(group: Sequence[str]) -> list[str]:
        seen.append(list(group))
        return real(group)

    monkeypatch.setattr(browse_mod, "disambiguate", spy)
    before = len(h.of("displayNameChanged"))
    h.browse.close_files([*gone, 999, gone[0]])  # unknown and repeated ids are ignored
    assert h.of("fileClosed") == [FileClosed(i) for i in gone]
    assert seen == [[os.path.abspath(paths[1])]]  # one pass, for the name that has files left
    assert h.of("displayNameChanged")[before:] == [(keep, "data_001.h5")]
    assert sorted(h.worker.closed_files) == sorted(
        os.path.abspath(paths[i]) for i in (0, 2, 3, 4, 5)
    )
    assert h.browse.open_file_ids() == [keep]
    h.run()
    assert h.ctx.file_ids() == [keep]  # the others were closed on the I/O thread
    h.browse.close_files([])
    assert len(h.of("fileClosed")) == len(gone)


def test_disambiguate() -> None:
    assert disambiguate(["/a/x/data.h5"]) == ["data.h5"]
    assert disambiguate(["/a/x/data.h5", "/b/y/data.h5"]) == ["data.h5 — x", "data.h5 — y"]
    assert disambiguate(["/a/x/data.h5", "/b/x/data.h5"]) == ["data.h5 — a/x", "data.h5 — b/x"]
    deep = ["/r/1/a/b/c/data.h5", "/r/2/a/b/c/data.h5"]
    assert disambiguate(deep) == ["data.h5 — /r/1/a/b/c", "data.h5 — /r/2/a/b/c"]
    assert disambiguate([r"C:\x\data.h5", r"D:\y\data.h5"]) == ["data.h5 — x", "data.h5 — y"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_same_file_under_another_path_is_the_open_one(h: Harness, scratch: Path) -> None:
    link = scratch.with_name("alias.h5")
    link.symlink_to(scratch)
    first = h.open(scratch)
    second_id = h.browse.open_file(str(link))
    assert second_id != first.file_id
    h.run()
    assert h.of("fileClosed") == [FileClosed(second_id)]
    assert h.of("fileOpened") == [first, first]  # reported as the existing file
    assert h.browse.file_path(second_id) is None
    assert h.ctx.file_ids() == [first.file_id]


# ---------------------------------------------------------------------------------- pages
def test_pages_and_late_results_after_close(h: Harness, wide: Path) -> None:
    opened = h.open(wide)
    fid = opened.file_id
    h.browse.request_page(fid, 5, 2, "/wide", 0)
    h.run()
    (page,) = h.of("pageReady")
    assert isinstance(page, PageData)
    assert (page.node_id, page.gen, page.start, page.source, len(page.names)) == (
        5,
        2,
        0,
        "io",
        PAGE_SIZE,
    )
    h.browse.request_page(fid, 5, 2, "/wide", 1_000)
    h.browse.inspect(INSPECTOR, fid, "/wide")
    h.browse.close_file(fid)
    h.run()
    assert len(h.of("pageReady")) == 1  # the late page was dropped
    assert h.of("inspected") == []
    assert h.ctx.file_ids() == []


def test_worker_requests_of_a_closed_file_are_cancelled(h: Harness, wide: Path) -> None:
    fid = h.open(wide).file_id
    h.browse.request_count(fid, "/wide", None)
    h.browse.locate_child(fid, "/wide", "c0000009")
    assert len(h.tasks) == 2
    h.browse.close_file(fid)
    jobs_sent = [r.rid for r in h.worker.requests if r.op in (WOp.COUNT, WOp.LOCATE)]
    assert sorted(h.worker.cancelled) == sorted(jobs_sent)
    assert h.worker.closed_files == [os.path.abspath(wide)]
    assert len(h.tasks) == 0
    h.worker.run_pending()
    assert h.of("countReady") == []
    assert h.of("located") == []
    assert h.of("requestFailed") == []


def test_unicode_path_and_folder_with_spaces(h: Harness, tmp_path: Path) -> None:
    folder = tmp_path / "a folder with spaces"
    folder.mkdir()
    path = folder / "données é 数据.h5"
    with h5py.File(path, "w") as f:
        f.create_group("组").attrs["ä"] = "ü"
    opened = h.open(path)
    assert opened.path == os.path.abspath(path)
    assert opened.display_name == "données é 数据.h5"
    assert opened.root_page.names == ["组"]
    h.browse.list_attrs(INSPECTOR, opened.file_id, "/组")
    h.run()
    (attrs,) = h.of("attrsReady")
    assert [(r.name, r.preview, r.vlen) for r in attrs.rows] == [("ä", "", True)]
    h.worker.run_pending()  # a str attribute is variable-length: its preview is the worker's
    (merged,) = h.of("attrPreviewsReady")
    assert [(r.name, r.preview) for r in merged.rows] == [("ä", "ü")]


def test_routing_between_io_and_worker(make: Callable[..., Harness], wide: Path) -> None:
    harness = make(router=PageRouter(max_hold_ms=0))
    fid = harness.open(wide).file_id
    harness.browse.request_page(fid, 1, 0, "/wide", 0)
    assert harness.io.pending_count() == 1
    assert harness.worker.requests == []
    harness.run()
    token = harness.browse.request_page(fid, 1, 0, "/wide", 15_000, priority=Priority.PREFETCH)
    assert token > 0
    (request,) = harness.worker.requests
    assert (request.op, request.group, request.start, request.count) == (
        WOp.PAGE,
        "/wide",
        15_000,
        WORKER_PAGE_SIZE,
    )
    assert request.priority == Priority.PREFETCH
    assert request.file_key == harness.browse.file_info(fid).file_key  # type: ignore[union-attr]
    assert len(harness.tasks) == 1
    harness.worker.run_pending()
    assert len(harness.tasks) == 0
    worker_page = harness.of("pageReady")[-1]
    assert worker_page.source == "worker"
    assert worker_page.start == 15_000
    assert worker_page.exhausted
    io_names = child_entries(harness.ctx.handle(fid), "/wide", 15_000, WORKER_PAGE_SIZE).names
    assert worker_page.names == io_names
    assert worker_page.nbytes == jobs.page_nbytes(
        worker_page.names, worker_page.kinds, worker_page.addrs.itemsize
    )


def test_one_worker_page_per_node(make: Callable[..., Harness], wide: Path) -> None:
    harness = make(router=PageRouter(max_hold_ms=0))
    fid = harness.open(wide).file_id
    harness.browse.request_page(fid, 9, 1, "/wide", 1_000)
    harness.browse.request_page(fid, 9, 1, "/wide", 2_000)
    first, second = (r.rid for r in harness.worker.requests if r.op is WOp.PAGE)
    assert harness.worker.cancelled == [first]
    assert len(harness.tasks) == 1
    harness.browse.cancel_page(fid, 9)
    assert harness.worker.cancelled == [first, second]
    assert len(harness.tasks) == 0
    harness.browse.request_page(fid, 9, 1, "/wide", 3_000)
    harness.browse.request_page(fid, 10, 1, "/wide", 4_000)  # another node: both stay
    assert len(harness.worker.pending()) == 2
    harness.worker.run_pending()
    starts = sorted(p.start for p in harness.of("pageReady") if p.source == "worker")
    assert starts == [3_000, 4_000]


def test_io_page_cancelled_by_a_newer_request(h: Harness, wide: Path) -> None:
    fid = h.open(wide).file_id
    h.browse.request_page(fid, 3, 0, "/wide", 1_000)
    h.browse.request_page(fid, 3, 0, "/wide", 2_000)
    h.run()
    assert [p.start for p in h.of("pageReady")] == [2_000]
    h.browse.request_page(fid, 3, 0, "/wide", 3_000)
    h.browse.cancel_page(fid, 3)
    h.run()
    assert [p.start for p in h.of("pageReady")] == [2_000]


def test_slow_pages_go_to_the_worker(
    h: Harness, wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fid = h.open(wide).file_id
    real = jobs.job_page

    def slow(*args: Any, **kwargs: Any) -> PageData:
        return dataclasses.replace(real(*args, **kwargs), elapsed_ms=99.0)

    monkeypatch.setattr(jobs, "job_page", slow)
    h.browse.request_page(fid, 1, 0, "/wide", 1_000)
    h.run()
    h.browse.request_page(fid, 1, 0, "/wide", 2_000)
    assert [r.op for r in h.worker.requests] == [WOp.PAGE]


def test_page_failure(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.request_page(fid, 4, 7, "/no/such/group", 0)
    h.run()
    (failed,) = h.of("pageFailed")
    assert isinstance(failed, PageFailed)
    assert (failed.file_id, failed.node_id, failed.gen, failed.start) == (fid, 4, 7, 0)
    assert failed.error.kind == "ObjectNotFoundError"


# ---------------------------------------------------------------------------------- counts
def test_count_rules(h: Harness, qtbot: QtBot, zoo: Path, wide: Path) -> None:
    zoo_id = h.open(zoo).file_id
    # A first page that came back short: the count is known, nothing runs.
    h.browse.request_count(zoo_id, "/", None)
    assert h.io.pending_count() == 0
    assert h.of("countReady") == []  # never inside the call
    wait(qtbot, lambda: len(h.of("countReady")) == 1)
    # 13 root links: M1's 12 plus 5b's /netcdf_dsg (wave 1-0, contract 8.1.1)
    assert h.of("countReady") == [GroupCount(zoo_id, "/", 13, "page")]
    # Creation order tracked and indexed: counted on the I/O thread.
    h.browse.request_count(zoo_id, "/groups/dense_5000", GroupHint("creation_order"))
    assert h.io.pending_count() == 1
    h.run()
    assert h.of("countReady")[-1] == GroupCount(zoo_id, "/groups/dense_5000", 5_000, "io")
    # Otherwise: the worker, with a task, at METADATA priority; one at a time per group.
    wide_id = h.open(wide).file_id
    h.browse.request_count(wide_id, "/wide", GroupHint("name"))
    h.browse.request_count(wide_id, "/wide", None)
    (request,) = h.worker.requests
    assert (request.op, request.group, request.priority) == (WOp.COUNT, "/wide", Priority.METADATA)
    assert len(h.tasks) == 1
    h.worker.run_pending()
    assert h.of("countReady")[-1] == GroupCount(wide_id, "/wide", 20_004, "worker")
    assert len(h.tasks) == 0
    # Known now: answered at once, from the worker's count.
    h.browse.request_count(wide_id, "/wide", None)
    wait(qtbot, lambda: len(h.of("countReady")) == 4)
    assert h.of("countReady")[-1] == GroupCount(wide_id, "/wide", 20_004, "worker")
    assert len(h.worker.requests) == 1


def test_cancel_count(h: Harness, wide: Path, qtbot: QtBot) -> None:
    fid = h.open(wide).file_id
    h.browse.request_count(fid, "/wide", None)
    (request,) = h.worker.requests
    h.browse.cancel_count(fid, "/wide")
    assert h.worker.cancelled == [request.rid]
    assert len(h.tasks) == 0
    h.browse.request_count(fid, "/wide", None)  # a new count may start again
    assert len(h.worker.pending()) == 1
    # A task cancelled from the status bar cancels the count too (shown after 300 ms).
    wait(qtbot, lambda: len(h.tasks.tasks()) == 1)
    (task,) = h.tasks.tasks()
    assert task.label == "Counting links in /wide"
    assert task.cancellable
    h.tasks.cancel(task.task_id)
    assert len(h.worker.cancelled) == 2
    h.worker.run_pending()
    assert h.of("countReady") == []


def test_a_shared_count_runs_until_every_requester_cancels(
    h: Harness, wide: Path, zoo: Path
) -> None:
    """A tree row and the summary can wait on one count; the row leaving the painted range
    (cancel_count) must not stop it for the summary (wave-2 integration)."""
    fid = h.open(wide).file_id
    h.browse.request_count(fid, "/wide", None)  # the tree row
    h.browse.request_count(fid, "/wide", GroupHint("name"))  # the summary
    (request,) = h.worker.requests
    h.browse.cancel_count(fid, "/wide")
    assert h.worker.cancelled == []
    h.worker.run_pending()
    assert h.of("countReady") == [GroupCount(fid, "/wide", 20_004, "worker")]
    # Once it is done a cancel changes nothing, and the next count is known at once.
    h.browse.cancel_count(fid, "/wide")
    assert h.worker.cancelled == []
    # The last holder's cancel stops it (here: an I/O count requested twice, cancelled twice).
    zoo_id = h.open(zoo).file_id
    hint = GroupHint("creation_order")
    h.browse.request_count(zoo_id, "/groups/dense_5000", hint)
    h.browse.request_count(zoo_id, "/groups/dense_5000", hint)
    assert h.io.pending_count() == 1
    h.browse.cancel_count(zoo_id, "/groups/dense_5000")
    h.browse.cancel_count(zoo_id, "/groups/dense_5000")
    h.run()
    assert [e.path for e in h.of("countReady")] == ["/wide"]
    assert request.op == WOp.COUNT


def test_count_on_the_io_thread_can_be_cancelled(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.request_count(fid, "/groups/dense_5000", GroupHint("creation_order"))
    h.browse.cancel_count(fid, "/groups/dense_5000")
    h.run()
    assert h.of("countReady") == []


# ---------------------------------------------------------------------------------- badges
def _rows(page: PageData, n: int) -> list[tuple[int, str, int]]:
    return [(i, name, page.kinds[i]) for i, name in enumerate(page.names[:n])]


def test_badges_on_the_io_thread(h: Harness, zoo: Path) -> None:
    opened = h.open(zoo)
    fid = opened.file_id
    h.browse.request_page(fid, 8, 1, "/links", 0)
    h.run()
    page = h.of("pageReady")[0]
    h.browse.request_badges(fid, 8, 1, "/links", _rows(page, 50))
    assert h.worker.requests == []
    h.run()
    batches = h.of("badgesReady")
    assert batches
    assert all(isinstance(b, BadgeBatch) for b in batches)
    assert batches[-1].final
    rows = [r for b in batches for r in b.rows]
    assert rows == list(range(len(page.names)))
    kinds = dict(zip(page.names, b"".join(b.kinds for b in batches), strict=True))
    assert kinds["soft_broken"] == Kind.BROKEN
    assert kinds["external"] == Kind.EXTERNAL


def test_newer_badge_request_replaces_the_older(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.request_page(fid, 8, 1, "/dtypes", 0)
    h.run()
    page = h.of("pageReady")[0]
    h.browse.request_badges(fid, 8, 1, "/dtypes", _rows(page, 10))
    h.browse.request_badges(fid, 8, 1, "/dtypes", _rows(page, 3))
    h.browse.request_badges(fid, 8, 1, "/dtypes", [])  # nothing wanted: nothing changes
    h.run()
    assert [r for b in h.of("badgesReady") for r in b.rows] == [0, 1, 2]


def test_huge_heap_badges_go_to_the_worker(make: Callable[..., Harness], wide: Path) -> None:
    # Files whose local heap never fits the metadata cache (contract 7.1, R4's injection).
    harness = make(mdc_ceiling=64 * KiB, handle_mdc_max=64 * KiB)
    fid = harness.open(wide).file_id
    harness.browse.request_page(fid, 2, 1, "/wide", 0)
    harness.run()
    page = harness.of("pageReady")[0]
    assert page.slow_badges
    harness.browse.request_badges(fid, 2, 1, "/wide", _rows(page, 40))
    assert harness.io.pending_count() == 0
    (request,) = harness.worker.requests
    assert (request.op, request.priority, len(request.rows)) == (
        WOp.BADGES,
        Priority.PREFETCH,
        40,
    )
    harness.worker.run_pending()
    (batch,) = harness.of("badgesReady")
    assert batch.final
    assert (batch.node_id, batch.gen) == (2, 1)
    assert batch.rows == list(range(40))
    # Degraded mode: the I/O thread, one row per job.
    harness.worker.state = "unavailable"
    harness.browse.request_badges(fid, 2, 1, "/wide", _rows(page, 5))
    assert harness.io.pending_count() == 5
    assert len(harness.worker.requests) == 1
    harness.run()
    assert [b.rows for b in harness.of("badgesReady")[1:]] == [[0], [1], [2], [3], [4]]


def test_huge_heap_badges_fall_back_when_the_worker_stops(
    make: Callable[..., Harness], wide: Path
) -> None:
    harness = make(mdc_ceiling=64 * KiB, handle_mdc_max=64 * KiB)
    fid = harness.open(wide).file_id
    harness.browse.request_page(fid, 2, 1, "/wide", 0)
    harness.run()
    page = harness.of("pageReady")[0]
    harness.browse.request_badges(fid, 2, 1, "/wide", _rows(page, 3))
    assert [r.op for r in harness.worker.requests] == [WOp.BADGES]
    harness.worker.state = "unavailable"  # the pending batch fails: the I/O thread takes it
    assert harness.io.pending_count() == 3
    harness.run()
    assert [b.rows for b in harness.of("badgesReady")] == [[0], [1], [2]]
    assert all(b.badges[0] != "can't read" for b in harness.of("badgesReady"))


# ---------------------------------------------------------------------------------- objects
def test_inspect_attrs_and_attr_values_on_the_io_thread(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.bump(INSPECTOR)
    t1 = h.browse.inspect(INSPECTOR, fid, "/attrs/on_dataset")
    t2 = h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_dataset")
    t3 = h.browse.read_attr(
        ("attr-value", 0), fid, "/attrs/on_dataset", "array_1d", storage_bytes=20
    )
    assert len({t1, t2, t3}) == 3
    assert h.worker.requests == []
    h.run()
    (inspected,) = h.of("inspected")
    assert isinstance(inspected, Inspected)
    assert (inspected.token, inspected.view) == (t1, INSPECTOR)
    (attrs,) = h.of("attrsReady")
    assert isinstance(attrs, AttrList)
    assert attrs.token == t2
    (value,) = h.of("attrValueReady")
    assert isinstance(value, AttrValue)
    assert (value.token, value.text) == (t3, "[0, 1, 2, 3, 4]")
    # The I/O thread's Slicer keeps the inspected dataset's NodeInfo, which it shares with the
    # grid, charged while the file is open (M3 contract 3.6, 4.2.8).
    shared = h.ctx.slicer.info_nbytes
    assert shared > 0
    assert h.budget.used(DECODED_STRINGS) == value.nbytes + shared
    value.release()
    assert h.budget.used(DECODED_STRINGS) == shared


def test_job_labels_keep_long_paths_short(h: Harness, wide: Path) -> None:
    """The I/O trace ring keeps the labels of 4,096 jobs, uncharged and after the file closes:
    a label carries the end of a long path, not all of it (the 1,024-level chain is 5,000
    characters long; 1,743 such labels held 5.7 MB)."""
    fid = h.open(wide).file_id
    deep = "/deep/" + "/".join(f"l{i}" for i in range(1_024))
    assert len(deep) > 5_000
    for _ in range(10):
        h.browse.inspect(INSPECTOR, fid, deep)
        h.browse.list_attrs(INSPECTOR, fid, deep)
        h.run()
    h.browse.request_page(fid, 7, 0, deep, 0)
    h.browse.request_badges(fid, 7, 0, deep, [(0, "l1024", int(Kind.GROUP))])
    h.browse.request_count(fid, deep, GroupHint("creation_order"))
    h.run()
    assert len(h.of("inspected")) == 10
    labels = [t.label for t in h.io.trace()]
    deep_labels = [label for label in labels if label.endswith(("/l1023", "rows)", "from 0"))]
    assert len(deep_labels) >= 23
    assert max(len(label) for label in labels) <= 140
    inspect = next(label for label in labels if label.startswith("inspect "))
    assert inspect.startswith("inspect ...")
    assert inspect.endswith("/l1022/l1023")


def test_stale_object_results_are_dropped(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    for path in ("/dtypes/int32", "/dtypes/float32", "/dtypes/bool"):
        h.browse.bump(INSPECTOR)
        h.browse.inspect(INSPECTOR, fid, path)
    h.run()
    assert [i.path for i in h.of("inspected")] == ["/dtypes/bool"]


def test_object_errors_become_request_failed(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    token = h.browse.inspect(INSPECTOR, fid, "/nothing/here")
    h.run()
    (failed,) = h.of("requestFailed")
    assert isinstance(failed, RequestFailed)
    assert (failed.token, failed.view, failed.op, failed.file_id, failed.path) == (
        token,
        INSPECTOR,
        "inspect",
        fid,
        "/nothing/here",
    )
    assert failed.error.kind == "ObjectNotFoundError"


def _previews(h: Harness) -> list[WRequest]:
    return [r for r in h.worker.requests if r.op == WOp.ATTR_PREVIEWS]


def test_vlen_attr_previews_come_from_the_worker(h: Harness, zoo: Path) -> None:
    """The I/O thread's listing leaves variable-length values unread (contract 3.3); one worker
    ATTR_PREVIEWS request per listing fills their previews in, delivered with the listing's
    token as ``attrPreviewsReady``."""
    fid = h.open(zoo).file_id
    h.browse.bump(INSPECTOR)
    token = h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_dataset")
    h.run()
    (listed,) = h.of("attrsReady")
    rows = {r.name: r for r in listed.rows}
    vlen = rows["vlen_utf8"]
    assert (vlen.vlen, vlen.truncated, vlen.preview, vlen.error) == (True, True, "", None)
    (request,) = _previews(h)
    assert (request.group, request.priority) == ("/attrs/on_dataset", Priority.VISIBLE)
    assert h.of("attrPreviewsReady") == []
    h.worker.run_pending()
    (merged,) = h.of("attrPreviewsReady")
    assert isinstance(merged, AttrList)
    assert (merged.token, merged.view, merged.file_id, merged.path, merged.total) == (
        token,
        INSPECTOR,
        fid,
        "/attrs/on_dataset",
        listed.total,
    )
    assert merged.nbytes == measure_graph_bytes(merged.rows)
    assert [r.name for r in merged.rows] == [r.name for r in listed.rows]
    after = {r.name: r for r in merged.rows}
    assert "héllo wörld" in after["vlen_utf8"].preview
    assert not after["vlen_utf8"].truncated
    for name, row in rows.items():
        if not row.vlen:
            assert after[name] is row  # fixed-size rows are passed on unchanged
    assert not any(r.vlen and r.truncated and not r.preview for r in merged.rows if r.error is None)
    assert h.of("requestFailed") == []


def test_listing_without_vlen_rows_asks_the_worker_nothing(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.list_attrs(INSPECTOR, fid, "/attrs/many_300")
    h.run()
    (listed,) = h.of("attrsReady")
    assert listed.rows
    assert not any(r.vlen for r in listed.rows)
    assert _previews(h) == []


def test_a_newer_listing_cancels_the_older_previews(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.bump(INSPECTOR)
    h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_dataset")
    h.run()
    (older,) = _previews(h)
    h.browse.bump(INSPECTOR)
    newer_token = h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_group")
    assert older.rid in h.worker.cancelled  # cancelled by the call, before the new listing ran
    h.run()
    assert [r.group for r in _previews(h)] == ["/attrs/on_dataset", "/attrs/on_group"]
    h.worker.run_pending()
    (merged,) = h.of("attrPreviewsReady")
    assert (merged.token, merged.path) == (newer_token, "/attrs/on_group")


def test_stale_previews_are_dropped(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.browse.bump(INSPECTOR)
    h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_dataset")
    h.run()
    assert len(_previews(h)) == 1
    h.browse.bump(INSPECTOR)  # the selection moved on (no new listing yet)
    h.worker.run_pending()
    assert h.of("attrPreviewsReady") == []


def test_previews_without_a_worker_send_and_fail_nothing(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.worker.state = "unavailable"
    h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_dataset")
    h.run()
    (listed,) = h.of("attrsReady")
    assert any(r.vlen and r.truncated for r in listed.rows)
    assert _previews(h) == []
    h.worker.run_pending()
    assert h.of("attrPreviewsReady") == []
    assert h.of("requestFailed") == []


def test_failed_previews_are_not_shown_as_failures(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    h.worker.fail(WOp.ATTR_PREVIEWS, times=1)
    h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_dataset")
    h.run()
    assert len(_previews(h)) == 1
    h.worker.run_pending()
    assert h.of("attrPreviewsReady") == []
    assert h.of("requestFailed") == []
    assert len(h.of("attrsReady")) == 1


def test_show_more_routing(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    view = ("attr-value", 0)
    h.browse.read_attr(view, fid, "/attrs/on_dataset", "int32", storage_bytes=4)
    assert h.io.pending_count() == 1
    h.browse.read_attr(view, fid, "/attrs/on_dataset", "big_f8", storage_bytes=ATTR_IO_MAX_BYTES)
    assert h.io.pending_count() == 1  # the newer read of the view replaced the older
    assert h.worker.requests == []  # at the limit: still the I/O thread
    h.run()
    (first,) = h.of("attrValueReady")
    assert first.name == "big_f8"
    first.release()
    vlen_token = h.browse.read_attr(view, fid, "/attrs/on_dataset", "vlen_utf8", vlen=True)
    (request,) = h.worker.requests
    assert (request.op, request.group, request.name, request.priority) == (
        WOp.READ_ATTR,
        "/attrs/on_dataset",
        "vlen_utf8",
        Priority.VISIBLE,
    )
    h.worker.run_pending()
    value = h.of("attrValueReady")[-1]
    assert (value.token, value.clipped) == (vlen_token, False)
    assert value.text
    assert value.nbytes == jobs.attr_text_nbytes(value.text)
    assert h.budget.used(DECODED_STRINGS) == value.nbytes
    value.release()
    big = h.browse.read_attr(
        view,
        fid,
        "/attrs/on_dataset",
        "big_f8",
        storage_bytes=ATTR_IO_MAX_BYTES + 1,
        allow_temporary_budget=3 * MiB,
    )
    assert h.worker.requests[-1].value == 3 * MiB
    h.worker.run_pending()
    value = h.of("attrValueReady")[-1]
    assert value.token == big
    value.release()
    assert h.budget.used(DECODED_STRINGS) == 0


def test_worker_attr_value_refused_by_the_budget(make: Callable[..., Harness], zoo: Path) -> None:
    small = MemoryBudget(16 * MiB)  # decoded_strings: 0.8 MiB
    harness = make(budget=small)
    fid = harness.open(zoo).file_id
    token = harness.browse.read_attr(
        ("attr-value", 0), fid, "/attrs/on_dataset", "big_f8", vlen=True
    )
    harness.worker.run_pending()
    assert harness.of("attrValueReady") == []
    (failed,) = harness.of("requestFailed")
    assert (failed.token, failed.op) == (token, "attr-value")
    assert failed.error.kind == "BudgetExceededError"
    assert isinstance(failed.error.get("needed"), int)
    assert isinstance(failed.error.get("available"), int)
    assert small.used(DECODED_STRINGS) == 0
    # With the user's approval the same text is forced in.
    harness.browse.read_attr(
        ("attr-value", 0),
        fid,
        "/attrs/on_dataset",
        "big_f8",
        vlen=True,
        allow_temporary_budget=8 * MiB,
    )
    harness.worker.run_pending()
    (value,) = harness.of("attrValueReady")
    assert small.used(DECODED_STRINGS) == value.nbytes
    value.release()


def test_stale_worker_attr_value_is_not_reserved(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    view = ("attr-value", 0)
    h.browse.read_attr(view, fid, "/attrs/on_dataset", "vlen_utf8", vlen=True)
    h.browse.bump(view)  # the popup closed
    h.worker.run_pending()
    assert h.of("attrValueReady") == []
    assert h.budget.used(DECODED_STRINGS) == 0


def test_storage_size_requests(h: Harness, zoo: Path) -> None:
    fid = h.open(zoo).file_id
    token = h.browse.request_storage_size(fid, "/dtypes/int32", view=INSPECTOR)
    tree = h.browse.request_storage_size(fid, "/dtypes/float32", node_id=4, row=7, gen=2)
    visible, prefetch = h.worker.requests
    assert (visible.op, visible.priority) == (WOp.STORAGE_SIZE, Priority.VISIBLE)
    assert (prefetch.group, prefetch.priority) == ("/dtypes/float32", Priority.PREFETCH)
    h.worker.run_pending()
    sizes = {s.token: s for s in h.of("storageSizeReady")}
    assert isinstance(sizes[token], StorageSize)
    assert (sizes[token].view, sizes[token].path) == (INSPECTOR, "/dtypes/int32")
    assert sizes[token].nbytes > 0
    assert (sizes[tree].node_id, sizes[tree].row, sizes[tree].gen) == (4, 7, 2)
    assert sizes[tree].view == ("", 0)
    h.browse.request_storage_size(fid, "/dtypes/int32", view=INSPECTOR)
    h.browse.bump(INSPECTOR)  # the inspector moved on
    h.worker.run_pending()
    assert len(h.of("storageSizeReady")) == 2


def test_locate(h: Harness, wide: Path) -> None:
    fid = h.open(wide).file_id
    first = h.browse.locate_child(fid, "/wide", "c0000005")
    token = h.browse.locate_child(fid, "/wide", "c0012345")  # a newer locate replaces it
    assert h.worker.cancelled == [h.worker.requests[0].rid]
    assert len(h.tasks) == 1
    h.worker.run_pending()
    assert h.of("located") == [Located(token, fid, "/wide", "c0012345", 12_345)]
    assert first != token
    h.browse.locate_child(fid, "/wide", "absent")
    h.worker.run_pending()
    assert h.of("located")[-1].position is None


# ---------------------------------------------------------------------------------- states
def test_file_state_is_reported_once_per_state(
    make: Callable[..., Harness], wide: Path, qtbot: QtBot
) -> None:
    harness = make(router=PageRouter(max_hold_ms=0))
    fid = harness.open(wide).file_id
    harness.worker.fail(WOp.PAGE, FileChangedError(str(wide)), times=2)
    harness.browse.request_page(fid, 1, 0, "/wide", 1_000)
    harness.worker.run_pending()
    harness.browse.request_page(fid, 1, 0, "/wide", 2_000)
    harness.worker.run_pending()
    assert len(harness.of("pageFailed")) == 2
    (event,) = harness.of("fileStateChanged")
    assert isinstance(event, FileStateEvent)
    assert (event.file_id, event.state) == (fid, "changed")
    harness.worker.fail(WOp.COUNT, FileGoneError(str(wide)))
    harness.browse.request_count(fid, "/wide", None)
    harness.worker.run_pending()
    assert [e.state for e in harness.of("fileStateChanged")] == ["changed", "gone"]
    # A gone file fails later requests at once (and never inside the call).
    harness.browse.request_page(fid, 1, 0, "/wide", 0)
    harness.browse.inspect(INSPECTOR, fid, "/wide")
    assert harness.io.pending_count() == 0
    wait(qtbot, lambda: len(harness.of("pageFailed")) == 3)
    wait(qtbot, lambda: len(harness.of("requestFailed")) == 2)
    assert harness.of("pageFailed")[-1].error.kind == "FileGoneError"


@needs_posix
def test_refresh(h: Harness, scratch: Path) -> None:
    opened = h.open(scratch)
    fid = opened.file_id
    subprocess.run([sys.executable, "-c", MODIFY, str(scratch)], check=True, timeout=60)
    h.browse.request_page(fid, 1, 0, "/", 0)  # made before the refresh: dropped
    h.browse.refresh_file(fid)
    assert h.worker.closed_files == [os.path.abspath(scratch)]
    h.run()
    assert h.of("pageReady") == []
    (refreshed,) = h.of("fileRefreshed")
    assert refreshed.file_id == fid
    assert refreshed.file_key != opened.file_key
    assert refreshed.file_key[2:] == opened.file_key[2:]  # same file
    assert "added" in refreshed.root_page.names
    assert h.browse.file_info(fid) is refreshed
    # The file is gone: the next refresh fails and leaves a failed row.
    scratch.unlink()
    h.browse.refresh_file(fid)
    h.run()
    (failed,) = h.of("fileOpenFailed")
    assert failed.file_id == fid
    assert h.browse.file_info(fid) is None
    assert h.ctx.file_ids() == []
    h.browse.close_file(fid)
    assert h.of("fileClosed") == [FileClosed(fid)]


MODIFY = """
import sys
import h5py

with h5py.File(sys.argv[1], "a", locking=False) as f:
    f.create_dataset("added", data=list(range(10)))
"""


def _key(path: Path) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


def _touch(path: Path) -> None:
    """Change the file's key (its mtime) the way any platform allows while HDF5 holds it open
    (Windows refuses a second writer)."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


def test_liveness(h: Harness, scratch: Path, qtbot: QtBot) -> None:
    opened = h.open(scratch)
    fid = opened.file_id
    path = opened.path
    # Equal key: nothing to confirm.
    h.browse.check_files()
    ((paths, _, timeout),) = h.stat.requests
    assert (paths, timeout) == ([path], browse_mod.LIVENESS_TIMEOUT_S)
    h.browse.check_files()  # one probe request at a time
    assert len(h.stat.requests) == 1
    h.stat.answer(lambda p: _key(Path(p)))
    wait(qtbot, lambda: not h.browse._probe_pending)
    assert h.io.pending_count() == 0
    # Timeout: unreachable once, then ok when it answers again.
    for _ in range(2):
        h.browse.check_files()
        h.stat.answer(lambda _: "timeout")
        wait(qtbot, lambda: not h.browse._probe_pending)
    assert [(e.file_id, e.state) for e in h.of("fileStateChanged")] == [(fid, "unreachable")]
    h.browse.check_files()
    h.stat.answer(lambda p: _key(Path(p)))
    wait(qtbot, lambda: len(h.of("fileStateChanged")) == 2)
    assert h.of("fileStateChanged")[-1] == FileStateEvent(fid, "ok", None)
    # A different key: one confirming job (the file did change).
    _touch(scratch)
    h.browse.check_files()
    h.stat.answer(lambda p: _key(Path(p)))
    wait(qtbot, lambda: h.io.pending_count() == 1)
    h.run()
    event = h.of("fileStateChanged")[-1]
    assert (event.state, event.error.kind) == ("changed", "FileChangedError")
    # The same difference again: no new confirming job, no new event.
    h.browse.check_files()
    h.stat.answer(lambda p: _key(Path(p)))
    wait(qtbot, lambda: not h.browse._probe_pending)
    assert h.io.pending_count() == 0
    assert len(h.of("fileStateChanged")) == 3
    # Refresh: back to ok.
    h.browse.refresh_file(fid)
    h.run()
    assert h.of("fileStateChanged")[-1] == FileStateEvent(fid, "ok", None)


def test_liveness_difference_confirmed_as_unchanged(
    h: Harness, scratch: Path, qtbot: QtBot
) -> None:
    fid = h.open(scratch).file_id
    h.browse.check_files()
    h.stat.answer(lambda _: (1, 2, 3, 4))  # the probe saw something else
    wait(qtbot, lambda: h.io.pending_count() == 1)
    h.run()
    assert h.of("fileStateChanged") == []  # core says it did not change
    h.browse.check_files()
    h.stat.answer(lambda _: "missing")
    wait(qtbot, lambda: h.io.pending_count() == 1)
    h.run()
    assert h.of("fileStateChanged") == []
    assert h.browse.file_info(fid) is not None


def test_check_files_with_nothing_open(h: Harness) -> None:
    h.browse.check_files()
    assert h.stat.requests == []


# ---------------------------------------------------------------------------------- worker
def test_degraded_mode(make: Callable[..., Harness], qtbot: QtBot, wide: Path, zoo: Path) -> None:
    harness = make(router=PageRouter(max_hold_ms=0))
    wide_id = harness.open(wide).file_id
    zoo_id = harness.open(zoo).file_id
    harness.worker.state = "unavailable"
    assert harness.of("workerStateChanged") == ["unavailable"]
    assert not harness.browse.worker_available()
    harness.browse.request_count(wide_id, "/wide", None)
    harness.browse.request_page(wide_id, 1, 0, "/wide", 1_000)
    harness.browse.locate_child(wide_id, "/wide", "c0000001")
    harness.browse.request_storage_size(zoo_id, "/dtypes/int32", view=INSPECTOR)
    harness.browse.read_attr(("attr-value", 0), zoo_id, "/attrs/on_dataset", "vlen_utf8", vlen=True)
    assert harness.worker.requests == []
    wait(qtbot, lambda: len(harness.of("requestFailed")) == 4)
    wait(qtbot, lambda: len(harness.of("pageFailed")) == 1)
    ops = sorted(f.op for f in harness.of("requestFailed"))
    assert ops == ["attr-value", "count", "locate", "storage"]
    errors = [f.error for f in harness.of("requestFailed")] + [harness.of("pageFailed")[0].error]
    assert {e.kind for e in errors} == {"WorkerUnavailable"}
    assert all("Settings" not in e.user_message for e in errors)
    # The I/O-thread work goes on.
    harness.browse.request_page(wide_id, 1, 0, "/wide", 0)
    harness.browse.request_count(zoo_id, "/groups/dense_5000", GroupHint("creation_order"))
    harness.run()
    assert harness.of("pageReady")[-1].start == 0
    assert harness.of("countReady")[-1].count == 5_000
    harness.browse.restart_worker()
    assert harness.worker.restarts == 1
    assert harness.of("workerStateChanged") == ["unavailable", "ready"]
    assert harness.browse.worker_available()


def test_outstanding_worker_requests_fail_when_it_becomes_unavailable(
    h: Harness, wide: Path
) -> None:
    fid = h.open(wide).file_id
    h.browse.request_count(fid, "/wide", None)
    h.worker.state = "unavailable"
    (failed,) = h.of("requestFailed")
    assert (failed.op, failed.error.kind) == ("count", "WorkerUnavailable")
    assert len(h.tasks) == 0


def test_worker_crash_fails_the_requests(h: Harness, wide: Path) -> None:
    fid = h.open(wide).file_id
    h.browse.request_count(fid, "/wide", None)
    h.browse.locate_child(fid, "/wide", "c0000002")
    h.worker.crash()
    assert sorted(f.op for f in h.of("requestFailed")) == ["count", "locate"]
    assert {f.error.kind for f in h.of("requestFailed")} == {"WorkerCrashed"}
    assert len(h.tasks) == 0


def test_immediate_worker_replies(make: Callable[..., Harness], wide: Path) -> None:
    """A reply delivered inside ``submit`` leaves no bookkeeping or task behind."""
    harness = make(worker_mode="immediate")
    fid = harness.open(wide).file_id
    harness.browse.request_count(fid, "/wide", None)
    assert harness.of("countReady")[-1].count == 20_004
    assert len(harness.tasks) == 0
    assert harness.browse._wreqs == {}
    assert harness.browse._wslots == {}
    harness.browse.request_count(fid, "/other", None)  # fails at once in the fake
    assert harness.of("requestFailed")[-1].op == "count"
    assert harness.browse._wslots == {}


def test_worker_reply_for_an_older_file_version_is_dropped(h: Harness, scratch: Path) -> None:
    """A worker request made while a refresh is under way carries the old file key; its reply
    (the worker sees a changed file) is stale, not a file-state change."""
    fid = h.open(scratch).file_id
    _touch(scratch)
    h.browse.refresh_file(fid)
    h.browse.request_count(fid, "/", None)  # the root page was short: answered from it
    h.browse.locate_child(fid, "/", "data")  # goes to the worker with the old key
    h.run()  # the refresh completes: new key
    assert len(h.of("fileRefreshed")) == 1
    h.worker.run_pending()
    assert h.worker.replies[-1].ok is False  # the worker refused the old key
    assert h.of("located") == []
    assert h.of("requestFailed") == []
    assert h.of("fileStateChanged") == []


@pytest.mark.allow_logged_errors
def test_malformed_worker_reply_is_a_failure(
    h: Harness, wide: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fid = h.open(wide).file_id
    monkeypatch.setattr(h.worker, "_job", lambda _request: "not a count")
    h.browse.request_count(fid, "/wide", None)
    with caplog.at_level(logging.ERROR, logger="tinyh5.services.browse"):
        h.worker.run_pending()
    (failed,) = h.of("requestFailed")
    assert failed.error.internal
    (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]  # logged: a bug
    assert "count of '/wide'" in record.getMessage()
    assert "_worker_value" in record.getMessage()  # the traceback of the reply handling


@pytest.mark.allow_logged_errors
def test_internal_errors_are_logged_with_their_traceback(
    h: Harness,
    zoo: Path,
    wide: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A bug in a job (an exception that is not a TinyH5Error) reaches the panel as an
    internal error and is logged at ERROR with its traceback, so tinyh5.log keeps it and the
    logged-errors gate fails the test that hit it (contract rule 0.11). File problems are not
    logged at ERROR."""

    def broken(*_args: object, **_kwargs: object) -> None:
        raise TypeError("a bug in the attribute job")

    monkeypatch.setattr(jobs, "job_attrs", broken)
    fid = h.open(zoo).file_id
    wide_id = h.open(wide).file_id
    with caplog.at_level(logging.ERROR, logger="tinyh5.services.browse"):
        h.browse.list_attrs(INSPECTOR, fid, "/attrs/on_group")
        h.run()
        h.worker.fail(WOp.COUNT, error_info(TypeError("a bug in the count job")))
        h.browse.request_count(wide_id, "/wide", None)
        h.worker.run_pending()
        h.browse.inspect(INSPECTOR, fid, "/no/such/object")  # a file problem: no ERROR
        h.run()
    failed = h.of("requestFailed")
    assert [(f.op, f.error.internal) for f in failed] == [
        ("attrs", True),
        ("count", True),
        ("inspect", False),
    ]
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 2
    attrs, count = (r.getMessage() for r in errors)
    assert "attrs of '/attrs/on_group'" in attrs
    assert "TypeError: a bug in the attribute job" in attrs
    assert "Traceback (most recent call last)" in attrs
    assert "count of '/wide'" in count
    assert "a bug in the count job" in count


# ---------------------------------------------------------------------------------- shutdown
def test_shutdown(h: Harness, wide: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fid = h.open(wide).file_id
    h.browse.request_count(fid, "/wide", None)
    (request,) = h.worker.requests
    h.browse.request_page(fid, 1, 0, "/wide", 0)
    order: list[str] = []
    real_close = h.io.close

    def close(timeout: float = 1.0) -> bool:
        order.append(f"io.close cancelled={list(h.worker.cancelled)}")
        return real_close(timeout)

    monkeypatch.setattr(h.io, "close", close)
    before = len(h.events)
    assert h.browse.shutdown(0.5) is True
    assert order == [f"io.close cancelled={[request.rid]}"]  # worker requests first, then io
    assert len(h.tasks) == 0
    assert h.ctx.file_ids() == []  # the I/O context closed every handle
    assert h.browse.shutdown() is True  # idempotent
    h.browse.open_file(str(wide))
    h.browse.inspect(INSPECTOR, fid, "/")
    h.browse.close_file(fid)
    h.worker.run_pending()
    assert len(h.events) == before  # nothing is emitted after shutdown
    assert h.of("fileStateChanged") == []


def test_errors_are_plain(h: Harness, fixtures: FixtureStore) -> None:
    h.browse.open_file(str(fixtures.path("bad", "bad_truncated_noopen.h5")))
    h.run()
    (failed,) = h.of("fileOpenFailed")
    assert isinstance(failed.error, ErrorInfo)
    assert not failed.error.internal
    info = error_info(FileGoneError("x"))
    assert_plain(info)


# ---------------------------------------------------------------------------------- thread mode
def test_thread_mode_with_a_real_stat_probe(
    qtbot: QtBot, budget: MemoryBudget, scratch: Path
) -> None:
    """The real I/O thread and stat-probe thread deliver through their queued bridges."""
    probe = StatProbe(timeout_s=2.0)
    io = IoService(lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True)
    worker = FakeWorker(MemoryBudget(256 * MiB))
    tasks = TaskRegistry()
    browse = BrowseService(io, cast(WorkerPort, worker), tasks, budget, probe)
    states: list[FileStateEvent] = []
    browse.fileStateChanged.connect(states.append)
    try:
        with qtbot.waitSignal(browse.fileOpened, timeout=10_000) as opened:
            file_id = browse.open_file(str(scratch))
        assert opened.args is not None
        assert opened.args[0].file_id == file_id
        browse.check_files()
        qtbot.waitUntil(lambda: not browse._probe_pending, timeout=10_000)
        assert states == []
        _touch(scratch)
        browse.check_files()
        qtbot.waitUntil(lambda: len(states) == 1, timeout=10_000)
        assert (states[0].file_id, states[0].state) == (file_id, "changed")
        with qtbot.waitSignal(browse.inspected, timeout=10_000):
            browse.inspect(INSPECTOR, file_id, "/data")
    finally:
        assert browse.shutdown(2.0) is True
        probe.close()
        worker.close()
        browse.deleteLater()
        tasks.deleteLater()
    assert budget.used(HDF5_CACHES) == 0


def test_worker_unavailable_texts_match_the_worker_client() -> None:
    """The service's own ``WorkerUnavailable`` record and the one the real worker client
    sends must read the same (they are defined in both modules; wave-2 open issue 4)."""
    from tinyh5.services.worker_client import WORKER_UNAVAILABLE

    own = browse_mod.worker_unavailable()
    assert (WORKER_UNAVAILABLE.kind, WORKER_UNAVAILABLE.user_message, WORKER_UNAVAILABLE.hint) == (
        own.kind,
        own.user_message,
        own.hint,
    )

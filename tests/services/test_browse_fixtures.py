"""BrowseService on the real I/O thread and the real worker process (contract 8.1,
"test_browse_fixtures.py"; moved from W2-A to W3-B because it needs ``WorkerClient``).

A ``PageRouter(max_hold_ms=0)`` sends every page at a non-zero offset to the worker, so the
worker paths run on the small ci fixtures: the ``/wide`` page at 15,000 from the worker equals
the I/O thread's pages, ``locate_child("/wide", "c0012345")`` is 12,345, the worker counts
20,004 links, the worker's storage size of a generated 400,000-chunk dataset equals core's
``storage_size`` (and the I/O thread left it pending), and a 1,000,000-element variable-length
string attribute is read through ``WOp.READ_ATTR``. Both generated files are written by a child
process once per session (building such files in the test process peaked at 1.96 GB [C1]).
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import STORAGE_SIZE_IO_MAX_CHUNKS, storage_size
from tinyh5.core.util import MiB
from tinyh5.services.browse import BrowseService
from tinyh5.services.io_context import IoContext, attr_text_nbytes, job_page
from tinyh5.services.io_service import IoService
from tinyh5.services.page_cost import PAGE_SIZE, WORKER_PAGE_SIZE, PageRouter
from tinyh5.services.requests import CancelToken, Generations
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import (
    AttrList,
    AttrValue,
    FileOpened,
    GroupCount,
    Inspected,
    Located,
    PageData,
    RequestFailed,
    StorageSize,
)
from tinyh5.services.worker_client import WorkerClient
from tinyh5.services.worker_protocol import WOp

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
WIDE_LINKS = 20_004  # ci profile: 20,000 numbered children + 4 awkward names
BIG_CHUNKS = 400_000
VLEN_ELEMENTS = 1_000_000

MAKE_CHUNKS = """
import sys
import h5py
import numpy as np

big = int(sys.argv[2])
with h5py.File(sys.argv[1], "w", libver="earliest") as f:  # v1 B-tree chunk index
    d = f.create_dataset("big", shape=(big,), chunks=(1,), dtype="u1")
    ones = np.ones(10_000, "u1")
    for i in range(0, big, 10_000):
        d[i : i + 10_000] = ones[: min(10_000, big - i)]
    f.create_dataset("small", data=np.arange(10))
"""

MAKE_VLEN = """
import sys
import h5py
import numpy as np

n = int(sys.argv[2])
with h5py.File(sys.argv[1], "w", libver="latest") as f:
    g = f.create_group("g")
    values = np.array([f"s{i}" for i in range(n)], dtype=object)
    g.attrs.create("vlen_1m", values, dtype=h5py.string_dtype())
    g.attrs["small"] = 7
"""


@pytest.fixture(scope="session")
def chunks_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("chunks") / "many_chunks.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_CHUNKS, str(path), str(BIG_CHUNKS)], check=True, timeout=240
    )
    return path


@pytest.fixture(scope="session")
def vlen_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("vlen") / "vlen_attr.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_VLEN, str(path), str(VLEN_ELEMENTS)], check=True, timeout=240
    )
    return path


@dataclass
class Live:
    qtbot: QtBot
    budget: MemoryBudget
    io: IoService
    worker: WorkerClient
    tasks: TaskRegistry
    browse: BrowseService
    failures: list[object] = field(default_factory=list)
    ops: list[WOp] = field(default_factory=list)

    def open(self, path: Path) -> FileOpened:
        with self.qtbot.waitSignal(self.browse.fileOpened, timeout=WAIT_MS) as blocker:
            self.browse.open_file(str(path))
        opened = blocker.args[0]
        assert isinstance(opened, FileOpened)
        return opened

    def io_labels(self) -> list[str]:
        return [t.label for t in self.io.trace()]


@pytest.fixture
def live(qtbot: QtBot) -> Iterator[Live]:
    budget = MemoryBudget(512 * MiB)
    probe = StatProbe(timeout_s=2.0)
    io = IoService(lambda: IoContext(budget, stat_probe=probe), mode="thread", check_payloads=True)
    worker = WorkerClient(budget)
    worker.start()
    tasks = TaskRegistry()
    browse = BrowseService(io, worker, tasks, budget, probe, router=PageRouter(max_hold_ms=0))
    state = Live(qtbot, budget, io, worker, tasks, browse)
    browse.requestFailed.connect(state.failures.append)
    browse.pageFailed.connect(state.failures.append)
    browse.fileOpenFailed.connect(state.failures.append)
    submit = worker.submit

    def spy(op: WOp, **kwargs: object) -> int:
        state.ops.append(op)
        return submit(op, **kwargs)  # type: ignore[arg-type]

    worker.submit = spy  # type: ignore[method-assign]
    try:
        qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
        yield state
    finally:
        assert browse.shutdown(2.0) is True
        worker.close()
        probe.close()
    assert budget.used(HDF5_CACHES) == 0


def _io_pages(path: Path, group: str, start: int) -> tuple[list[str], bytes, list[int], bool]:
    """Pages from ``start`` to the end as the I/O thread produces them (``job_page``)."""
    ctx = IoContext(MemoryBudget(256 * MiB))
    gens = Generations()
    names: list[str] = []
    kinds = bytearray()
    addrs: list[int] = []
    try:
        ctx.open(1, str(path))
        offset = start
        while True:
            token = CancelToken(gens, ("tree", 1), 0)
            page = job_page(
                ctx, token, file_id=1, node_id=0, gen=0, group=group, start=offset, count=PAGE_SIZE
            )
            assert page.source == "io"
            names.extend(page.names)
            kinds.extend(page.kinds)
            addrs.extend(page.addrs)
            offset += len(page.names)
            if page.exhausted:
                return names, bytes(kinds), addrs, True
    finally:
        ctx.close_all()


def test_worker_page_at_15000_equals_the_io_pages(live: Live, fixtures: FixtureStore) -> None:
    path = fixtures.path("wide_group", "wide_group.h5")
    wide = live.open(path)
    with live.qtbot.waitSignal(live.browse.pageReady, timeout=WAIT_MS) as blocker:
        live.browse.request_page(wide.file_id, 5, 0, "/wide", 15_000)
    page = blocker.args[0]
    assert isinstance(page, PageData)
    assert page.source == "worker"
    assert WOp.PAGE in live.ops
    assert (page.file_id, page.node_id, page.gen, page.start) == (wide.file_id, 5, 0, 15_000)
    assert len(page.names) == WIDE_LINKS - 15_000  # one reply of up to 10,000 names
    assert len(page.names) <= WORKER_PAGE_SIZE
    names, kinds, addrs, exhausted = _io_pages(path, "/wide", 15_000)
    assert page.names == names
    assert bytes(page.kinds) == kinds
    assert list(page.addrs) == addrs
    assert page.exhausted is exhausted is True
    assert page.index_type == "name"
    assert page.nbytes > 0
    assert not any(label.startswith("page /wide") for label in live.io_labels())
    assert live.failures == []


def test_worker_locates_a_child(live: Live, fixtures: FixtureStore) -> None:
    wide = live.open(fixtures.path("wide_group", "wide_group.h5"))
    with live.qtbot.waitSignal(live.browse.located, timeout=WAIT_MS) as blocker:
        token = live.browse.locate_child(wide.file_id, "/wide", "c0012345")
    located = blocker.args[0]
    assert isinstance(located, Located)
    assert located == Located(token, wide.file_id, "/wide", "c0012345", 12_345)
    with live.qtbot.waitSignal(live.browse.located, timeout=WAIT_MS) as blocker:
        live.browse.locate_child(wide.file_id, "/wide", "no_such_child")
    absent = blocker.args[0]
    assert isinstance(absent, Located)
    assert absent.position is None
    assert live.ops.count(WOp.LOCATE) == 2
    live.qtbot.waitUntil(lambda: live.tasks.tasks() == [], timeout=WAIT_MS)
    assert live.failures == []


def test_worker_counts_the_wide_group(live: Live, fixtures: FixtureStore) -> None:
    wide = live.open(fixtures.path("wide_group", "wide_group.h5"))
    with live.qtbot.waitSignal(live.browse.countReady, timeout=WAIT_MS) as blocker:
        live.browse.request_count(wide.file_id, "/wide", None)
    count = blocker.args[0]
    assert isinstance(count, GroupCount)
    assert count == GroupCount(wide.file_id, "/wide", WIDE_LINKS, "worker")
    assert WOp.COUNT in live.ops
    assert not any(label.startswith("count /wide") for label in live.io_labels())
    assert live.failures == []


def test_worker_storage_size_of_400k_chunks_equals_core(live: Live, chunks_file: Path) -> None:
    opened = live.open(chunks_file)
    fid = opened.file_id
    # The I/O thread leaves the size pending: H5Dget_storage_size would hold the GIL [C1].
    with live.qtbot.waitSignal(live.browse.inspected, timeout=WAIT_MS) as blocker:
        live.browse.bump(("inspector", 0))
        live.browse.inspect(("inspector", 0), fid, "/big")
    inspected = blocker.args[0]
    assert isinstance(inspected, Inspected)
    assert inspected.info.storage_pending is True
    assert inspected.info.chunk_grid == BIG_CHUNKS
    assert BIG_CHUNKS > STORAGE_SIZE_IO_MAX_CHUNKS
    with live.qtbot.waitSignal(live.browse.storageSizeReady, timeout=WAIT_MS) as blocker:
        token = live.browse.request_storage_size(fid, "/big", view=("inspector", 0))
    size = blocker.args[0]
    assert isinstance(size, StorageSize)
    assert (size.file_id, size.path, size.token, size.view) == (
        fid,
        "/big",
        token,
        ("inspector", 0),
    )
    assert WOp.STORAGE_SIZE in live.ops
    handle = LocalH5File(str(chunks_file), MemoryBudget(256 * MiB))
    handle.open()
    try:
        assert size.nbytes == storage_size(handle, "/big") == BIG_CHUNKS
    finally:
        handle.close()
    assert live.failures == []


def test_worker_reads_a_million_element_vlen_attribute(live: Live, vlen_file: Path) -> None:
    opened = live.open(vlen_file)
    fid = opened.file_id
    view = ("inspector", 0)
    with live.qtbot.waitSignal(live.browse.attrsReady, timeout=WAIT_MS) as blocker:
        live.browse.list_attrs(view, fid, "/g")
    attrs = blocker.args[0]
    assert isinstance(attrs, AttrList)
    row = next(r for r in attrs.rows if r.name == "vlen_1m")
    assert row.vlen is True
    assert row.truncated is True  # the listing keeps at most 64 KiB per value
    before = live.budget.used(DECODED_STRINGS)
    with live.qtbot.waitSignal(live.browse.attrValueReady, timeout=WAIT_MS) as blocker:
        token = live.browse.read_attr(
            ("attr-value", 0), fid, "/g", "vlen_1m", vlen=row.vlen, storage_bytes=row.storage_bytes
        )
    value = blocker.args[0]
    assert isinstance(value, AttrValue)
    try:
        assert (value.token, value.file_id, value.path, value.name) == (
            token,
            fid,
            "/g",
            "vlen_1m",
        )
        assert WOp.READ_ATTR in live.ops
        assert not any(label.startswith("attr-value") for label in live.io_labels())
        assert value.clipped is True  # more than ATTR_TEXT_MAX characters
        assert len(value.text) <= 1_000_001
        assert value.text.startswith('["s0", "s1", "s2"')
        assert value.nbytes == attr_text_nbytes(value.text)
        assert live.budget.used(DECODED_STRINGS) >= before + value.nbytes
    finally:
        value.release()
    assert live.budget.used(DECODED_STRINGS) <= before
    assert live.failures == []


def test_failures_from_the_worker_are_request_failures(live: Live, fixtures: FixtureStore) -> None:
    """A storage size of something that is not a dataset fails as requestFailed("storage")
    with the core error converted in the child (no exception crosses the pipe)."""
    zoo = live.open(fixtures.path("zoo", "zoo.h5"))
    with live.qtbot.waitSignal(live.browse.requestFailed, timeout=WAIT_MS) as blocker:
        live.browse.request_storage_size(zoo.file_id, "/dtypes", view=("summary", 0))
    failed = blocker.args[0]
    assert isinstance(failed, RequestFailed)
    assert failed.op == "storage"
    assert failed.error.kind == "NotADatasetError"
    assert failed.error.internal is False
    live.failures.clear()

"""Payload records (contract 4.3): Kind mirrors core's ENTRY_* values and every payload
dataclass is plain data (``assert_plain``), picklable where it crosses the process boundary."""

from __future__ import annotations

import array
import dataclasses
import os
import pickle
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core import nodeinfo as core_nodeinfo
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, inspect_node
from tinyh5.services import types as services_types
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.ports import BrowsePort, ExportPort, ImagePort, StatsPort, WorkerPort
from tinyh5.services.types import (
    AttrList,
    AttrRow,
    AttrValue,
    BadgeBatch,
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    FileStateEvent,
    GroupCount,
    GroupHint,
    GroupStats,
    GroupStatsSource,
    Inspected,
    Kind,
    Located,
    PageData,
    PageFailed,
    RequestFailed,
    StorageSize,
    TaskInfo,
)

MiB = 1 << 20


def test_kind_values() -> None:
    assert [(k.name, int(k)) for k in Kind] == [
        ("UNKNOWN", 0),
        ("GROUP", 1),
        ("DATASET", 2),
        ("DATATYPE", 3),
        ("SOFT", 4),
        ("EXTERNAL", 5),
        ("BROKEN", 6),
        ("USER_LINK", 7),
        ("CYCLE", 8),
        ("FILE", 9),
        ("FILE_ERROR", 10),
        ("FILE_OPENING", 11),
        ("MORE_BEFORE", 12),
        ("MORE_AFTER", 13),
    ]
    assert all(0 <= k <= 255 for k in Kind)  # stored as uint8


def test_kind_matches_core_entry_constants() -> None:
    entries = {
        "ENTRY_UNKNOWN": Kind.UNKNOWN,
        "ENTRY_GROUP": Kind.GROUP,
        "ENTRY_DATASET": Kind.DATASET,
        "ENTRY_DATATYPE": Kind.DATATYPE,
        "ENTRY_SOFT": Kind.SOFT,
        "ENTRY_EXTERNAL": Kind.EXTERNAL,
        "ENTRY_USER": Kind.USER_LINK,
    }
    missing = [name for name in entries if not hasattr(core_nodeinfo, name)]
    assert not missing, f"core ENTRY_* constants renamed or removed: {missing}"
    for name, kind in entries.items():
        assert getattr(core_nodeinfo, name) == int(kind), name


def test_group_hint() -> None:
    assert GroupHint("creation_order").new_style_known
    assert not GroupHint("name").new_style_known


@pytest.fixture
def root_info(fixtures: FixtureStore) -> Iterator[NodeInfo]:
    with LocalH5File(fixtures.path("zoo", "zoo.h5"), MemoryBudget(256 * MiB)) as handle:
        handle.open()
        yield inspect_node(handle, "/")


def _page() -> PageData:
    names = ["a", "b", "données"]
    return PageData(
        file_id=1,
        node_id=2,
        gen=3,
        start=0,
        names=names,
        kinds=bytes([Kind.GROUP, Kind.DATASET, Kind.SOFT]),
        addrs=array.array("q", [800, 1600, -1]),
        exhausted=True,
        index_type="name",
        source="io",
        elapsed_ms=0.5,
        nbytes=123,
    )


def _samples(root: NodeInfo) -> list[object]:
    err = plain_error("CorruptFileError", "Part of this file is damaged.", detail="x")
    budget = MemoryBudget(64 * MiB)
    lease = budget.reserve(DECODED_STRINGS, 100)
    page = _page()
    return [
        GroupHint("name"),
        page,
        PageFailed(1, 2, 3, 0, err),
        BadgeBatch(
            1,
            2,
            3,
            [0, 1],
            ["group", "float32 · 10"],
            [-1, 40],
            bytes([1, 2]),
            [5, -1],
            {1: err},
            [1],
            True,
        ),
        GroupCount(1, "/wide", 2_000_004, "worker"),
        StorageSize(1, "/d", 2**40, node_id=2, row=5, gen=3),
        StorageSize(1, "/d", 10, token=9, view=("inspector", 0)),
        FileOpening(1, "/data/x.h5"),
        FileOpened(
            1,
            "/data/x.h5",
            "x.h5",
            1000,
            "abcd",
            (1000, 1, 2, 3),
            None,
            False,
            False,
            True,
            root,
            page,
        ),
        FileOpenFailed(1, "/data/x.h5", err),
        FileClosed(1),
        FileStateEvent(1, "gone", err),
        FileStateEvent(1, "ok", None),
        Inspected(4, ("inspector", 0), 1, "/", root, 512, note="not checked"),
        AttrRow("units", "string", "scalar", "m/s", 3, False, None, False),
        AttrList(
            5,
            ("inspector", 0),
            1,
            "/",
            (AttrRow("a", "int32", "(3,)", "[1 2 3]", 12, False, None, False),),
            1,
            400,
        ),
        AttrValue(6, ("attr-value", 0), 1, "/", "a", "[1 2 3]", False, 92, lease),
        Located(7, 1, "/wide", "c0012345", 12_345),
        Located(8, 1, "/wide", "missing", None),
        RequestFailed(9, ("inspector", 0), "inspect", 1, "/x", err),
        TaskInfo(1, "Counting links in /wide", 123, True),
        TaskInfo(2, "Copying 100,000 cells", 456, True, progress=0.37),
        GroupStats(10, 0, None, False, 3, 5, 1, 1),
    ]


def test_every_payload_dataclass_is_plain(root_info: NodeInfo) -> None:
    samples = _samples(root_info)
    covered = {type(s).__name__ for s in samples}
    payload_classes = {
        name
        for name in services_types.__all__
        if dataclasses.is_dataclass(getattr(services_types, name))
    }
    assert payload_classes <= covered, payload_classes - covered
    for sample in samples:
        assert_plain(sample)


def test_records_crossing_the_process_boundary_pickle(root_info: NodeInfo) -> None:
    for sample in _samples(root_info):
        if isinstance(sample, AttrValue):
            continue  # holds a lease of this process's budget: never pickled
        clone = pickle.loads(pickle.dumps(sample))  # noqa: S301  (our own bytes)
        assert type(clone) is type(sample)
        for f in dataclasses.fields(sample):  # type: ignore[arg-type]
            a, b = getattr(clone, f.name), getattr(sample, f.name)
            if isinstance(b, array.array):
                assert a.tolist() == b.tolist()
            elif isinstance(b, NodeInfo | PageData):
                assert type(a) is type(b)
            else:
                assert a == b, f.name


def test_task_info_progress() -> None:
    """M3 contract 4.2.12 [UX24]: ``progress`` is optional (M2 constructions stay valid), a
    fraction 0..1 when the task reports one."""
    m2 = TaskInfo(1, "Counting links in /wide", 123, False)
    assert m2.progress is None
    copying = TaskInfo(2, "Copying 100,000 cells", 456, True, 0.37)
    assert copying.progress == 0.37
    assert copying == TaskInfo(2, "Copying 100,000 cells", 456, True, progress=0.37)
    assert copying != TaskInfo(2, "Copying 100,000 cells", 456, True, progress=0.38)
    assert [f.name for f in dataclasses.fields(TaskInfo)][-1] == "progress"
    with pytest.raises(dataclasses.FrozenInstanceError):
        copying.progress = 0.5  # type: ignore[misc]
    clone = pickle.loads(pickle.dumps(copying))  # noqa: S301  (our own bytes)
    assert clone == copying
    assert_plain(copying)


def test_attr_value_release_is_idempotent() -> None:
    budget = MemoryBudget(64 * MiB)
    lease = budget.reserve(DECODED_STRINGS, 1000)
    value = AttrValue(1, ("attr-value", 0), 1, "/", "a", "x", False, 1000, lease)
    assert budget.used(DECODED_STRINGS) == 1000
    value.release()
    value.release()
    assert budget.used(DECODED_STRINGS) == 0


def test_group_stats_source_protocol() -> None:
    class Stub:
        def group_stats(self, file_id: int, path: str) -> GroupStats | None:  # noqa: ARG002
            return GroupStats(1, 0, 1, True, 0, 1, 0, 0) if path == "/" else None

    source: GroupStatsSource = Stub()
    stats = source.group_stats(1, "/")
    assert stats is not None
    assert stats.datasets == 1
    assert source.group_stats(1, "/x") is None


@pytest.mark.gui
def test_fakes_satisfy_the_ports(qtbot: QtBot) -> None:
    """The test fakes are usable wherever the ports are expected: the annotated assignments
    are checked by mypy, the method names here."""
    from tests.fakes.browse import FakeBrowse
    from tests.fakes.worker import FakeWorker

    browse: BrowsePort = FakeBrowse()
    worker: WorkerPort = FakeWorker()
    for proto, impl in ((BrowsePort, browse), (WorkerPort, worker)):
        names = [n for n in vars(proto) if not n.startswith("_")]
        assert names
        for name in names:
            assert hasattr(impl, name), f"{type(impl).__name__} lacks {name}"
    assert worker.available
    assert browse.worker_available()


@pytest.mark.gui
def test_m5a_fakes_and_services_satisfy_their_ports(qtbot: QtBot) -> None:
    """``FakeImage``, ``FakeStats`` and ``FakeExport`` are usable wherever ``ImagePort``,
    ``StatsPort`` and ``ExportPort`` are expected, and so are ``StatsService`` and
    ``ExportService`` (the annotated assignments are checked by mypy, the names here)."""
    from typing import cast

    from tests.fakes.export import FakeExport
    from tests.fakes.image import FakeImage
    from tests.fakes.stats import FakeStats
    from tests.fakes.worker import FakeWorker
    from tinyh5.services.export_service import ExportService
    from tinyh5.services.io_context import IoContext
    from tinyh5.services.io_service import IoService
    from tinyh5.services.tasks import TaskRegistry

    del qtbot
    image: ImagePort = FakeImage()
    stats: StatsPort = FakeStats()
    export: ExportPort = FakeExport()
    budget = MemoryBudget(64 * 1024 * 1024)
    io = IoService(lambda: IoContext(budget), mode="manual")
    worker = FakeWorker()
    tasks = TaskRegistry()
    service: ExportPort = ExportService(
        cast(WorkerPort, worker), io, cast(BrowsePort, object()), tasks
    )
    for proto, impl in (
        (ImagePort, image),
        (StatsPort, stats),
        (ExportPort, export),
        (ExportPort, service),
    ):
        names = [n for n in vars(proto) if not n.startswith("_")]
        assert names
        for name in names:
            assert callable(getattr(impl, name)), f"{type(impl).__name__} lacks {name}"
    holders: tuple[tuple[object, tuple[str, ...]], ...] = (
        (image, ("opened", "updated", "regionPart", "regionReady", "pixelReady", "failed")),
        (stats, ("updated",)),
        (export, ("progress", "finished", "failed")),
        (service, ("progress", "finished", "failed")),
    )
    for holder, signals in holders:
        for signal in signals:
            assert hasattr(holder, signal), f"{type(holder).__name__} lacks {signal}"
    assert image.worker_available()
    assert stats.worker_available()
    assert export.worker_available()
    for obj in (image, stats, export, service):
        cast(Any, obj).deleteLater()
    io.close()
    tasks.deleteLater()


def test_nodekind_is_core_enum(root_info: NodeInfo) -> None:
    assert root_info.kind is NodeKind.GROUP


# ------------------------------------------------------------------ payloads of the fakes
class Emitted:
    """Collects every payload a FakeBrowse emits."""

    SIGNALS = (
        "fileOpening", "fileOpened", "fileOpenFailed", "fileClosed", "fileRefreshed",
        "fileStateChanged", "pageReady", "pageFailed", "badgesReady", "countReady", "inspected",
        "attrsReady", "attrPreviewsReady", "attrValueReady", "located", "requestFailed",
        "storageSizeReady",
        "workerStateChanged", "displayNameChanged",
    )  # fmt: skip

    def __init__(self, fake: object) -> None:
        self.items: list[tuple[str, object]] = []
        for name in self.SIGNALS:
            getattr(fake, name).connect(lambda value, name=name: self.items.append((name, value)))

    def of(self, name: str) -> list[Any]:
        return [v for n, v in self.items if n == name]


@pytest.mark.gui
def test_fake_browse_synthetic_payloads_are_plain(qtbot: QtBot) -> None:
    from tests.fakes.browse import (
        FakeBrowse,
        SAttr,
        SDataset,
        SGroup,
        SHard,
        SLink,
        SWide,
    )

    budget = MemoryBudget(64 * MiB)
    fake = FakeBrowse(budget, delay_ms=None)
    spec = SGroup(
        {
            "data": SDataset("float32", (100, 3), chunks=(10, 3), attrs={"units": "m/s"}),
            "big": SDataset("int8", (400_000,), chunks=(1,), storage_pending=True),
            "wide": SWide(2_500),
            "new": SGroup({"x": SDataset()}, index_type="creation_order"),
            "cycle": {"self": SHard("/cycle")},
            "link": SLink("/data"),
            "broken": SLink("/nowhere", kind="broken"),
            "ext": SLink("/x", kind="external", filename="other.h5"),
        },
        attrs={
            "title": "demo",
            "huge": SAttr(np.zeros(10 * MiB, dtype=np.uint8), truncated=True),
            "bad": SAttr(None, error="cannot read this attribute"),
        },
    )
    fake.add_synthetic("/virtual/a/demo.h5", spec)
    fake.add_synthetic("/virtual/b/demo.h5", {"only": SDataset()})
    got = Emitted(fake)
    fid = fake.open_file("/virtual/a/demo.h5")
    assert fake.open_file("/virtual/a/demo.h5") == fid  # duplicate open: same id
    (opened,) = got.of("fileOpened")
    assert opened.root_page.names == ["data", "big", "wide", "new", "cycle", "link", "broken",
                                      "ext"]  # fmt: skip
    root_addr = opened.root.address.addr
    fake.request_page(fid, 5, 0, "/cycle", 0)
    (cycle_page,) = got.of("pageReady")
    assert cycle_page.addrs.tolist() == [opened.root_page.addrs[4]]  # same group: a cycle
    assert root_addr > 0
    fake.request_page(fid, 3, 0, "/wide", 1_000)
    wide_page = got.of("pageReady")[-1]
    assert wide_page.names[0] == "c0001000"
    assert len(wide_page.names) == 1_000
    assert not wide_page.exhausted
    rows = [
        (i, n, k)
        for i, (n, k) in enumerate(zip(opened.root_page.names, opened.root_page.kinds, strict=True))
    ]
    fake.fail("badge_row", path="/new")
    fake.request_badges(fid, 1, 0, "/", rows)
    (batch,) = got.of("badgesReady")
    assert batch.badges[0] == "float32 · 100×3"
    assert batch.size_pending == [1]
    assert batch.kinds[6] == Kind.BROKEN
    assert batch.badges[7] == "→ other.h5:/x"
    assert batch.badges[3] == "can't read"
    assert 3 in batch.errors
    fake.request_count(fid, "/wide", None)
    fake.request_count(fid, "/new", GroupHint("creation_order"))
    assert [(c.count, c.source) for c in got.of("countReady")] == [(2_500, "worker"), (1, "io")]
    fake.request_storage_size(fid, "/big", node_id=1, row=1, gen=0)
    assert got.of("storageSizeReady")[0].nbytes == 400_000
    fake.inspect(("inspector", 0), fid, "/link")
    (inspected,) = got.of("inspected")
    assert inspected.info.kind is NodeKind.SOFT_LINK
    assert inspected.info.target_kind is NodeKind.DATASET
    fake.list_attrs(("inspector", 0), fid, "/")
    (attrs,) = got.of("attrsReady")
    assert [(r.name, r.truncated, r.error) for r in attrs.rows] == [
        ("title", False, None),
        ("huge", True, None),
        ("bad", False, "cannot read this attribute"),
    ]
    fake.read_attr(("attr-value", 0), fid, "/", "title")
    (value,) = got.of("attrValueReady")
    assert "demo" in value.text
    assert budget.used(DECODED_STRINGS) == value.lease.nbytes
    value.release()
    fake.read_attr(("attr-value", 0), fid, "/", "huge")  # 40 MiB of text > 3.2 MiB account
    (refused,) = got.of("requestFailed")
    assert refused.op == "attr-value"
    assert refused.error.kind == "BudgetExceededError"
    assert refused.error.get("needed") is not None
    fake.locate_child(fid, "/wide", "c0002345")
    assert got.of("located")[0].position == 2_345
    # generations: a bumped view drops the older request
    fake.op_delays["inspect"] = 0
    fake.inspect(("inspector", 0), fid, "/data")
    fake.bump(("inspector", 0))
    fake.inspect(("inspector", 0), fid, "/wide")
    qtbot.waitUntil(lambda: len(got.of("inspected")) == 2, timeout=10_000)
    assert got.of("inspected")[-1].path == "/wide"
    # a second file with the same name: both get the folder as suffix
    other = fake.open_file("/virtual/b/demo.h5")
    assert fake.file_info(other) is not None
    assert fake.file_info(other).display_name == "demo.h5 — b"  # type: ignore[union-attr]
    assert got.of("displayNameChanged") == [(fid, "demo.h5 — a")]
    # degraded mode
    fake.set_worker_state("unavailable")
    fake.request_count(fid, "/wide", None)
    assert got.of("requestFailed")[-1].error.kind == "WorkerUnavailable"
    fake.restart_worker()
    assert fake.worker_available()
    # close: late results are dropped, fileClosed at once
    fake.op_delays["request_page"] = 0
    fake.request_page(fid, 3, 0, "/wide", 2_000)
    pages_before = len(got.of("pageReady"))
    fake.close_file(fid)
    assert got.of("fileClosed")[-1] == FileClosed(fid)
    fake.request_page(other, 0, 0, "/", 0)
    qtbot.waitUntil(lambda: fake.pending == 0, timeout=10_000)
    assert len(got.of("pageReady")) == pages_before + 1
    assert got.of("displayNameChanged")[-1] == (other, "demo.h5")
    for _, payload in got.items:
        assert_plain(payload)
    assert {"inspect", "list_attrs", "read_attr", "request_page"} <= {r.op for r in fake.requests}
    fake.close()


@pytest.mark.gui
def test_fake_browse_real_file_payloads_are_plain(qtbot: QtBot, fixtures: FixtureStore) -> None:
    from tests.fakes.browse import FakeBrowse

    budget = MemoryBudget(256 * MiB)
    fake = FakeBrowse(budget, delay_ms=0)
    got = Emitted(fake)
    zoo = str(fixtures.path("zoo", "zoo.h5"))
    fid = fake.open_file(zoo)
    assert got.of("fileOpening") == [FileOpening(fid, os.path.abspath(zoo))]
    qtbot.waitUntil(lambda: bool(got.of("fileOpened")), timeout=10_000)
    opened = got.of("fileOpened")[0]
    assert opened.display_name == "zoo.h5"
    assert "links" in opened.root_page.names
    fake.request_page(fid, 7, 0, "/links", 0)
    qtbot.waitUntil(lambda: bool(got.of("pageReady")), timeout=10_000)
    page = got.of("pageReady")[0]
    rows = [(i, n, k) for i, (n, k) in enumerate(zip(page.names, page.kinds, strict=True))]
    fake.request_badges(fid, 7, 0, "/links", rows)
    fake.request_count(fid, "/groups/dense_5000", None)
    fake.inspect(("inspector", 0), fid, "/links/soft")
    fake.list_attrs(("inspector", 0), fid, "/attrs/many_300")
    fake.locate_child(fid, "/links", "soft")
    fake.request_storage_size(fid, "/dtypes/int32", view=("summary", 0))
    fake.fail("open_file", path=zoo + ".missing")
    bad = fake.open_file(zoo + ".missing")
    qtbot.waitUntil(lambda: bool(got.of("fileOpenFailed")), timeout=10_000)
    assert got.of("fileOpenFailed")[0].file_id == bad
    assert fake.file_info(bad) is None
    assert fake.open_file(zoo + ".missing") == bad  # "Try Again": same row, opened again
    qtbot.waitUntil(lambda: len(got.of("fileOpenFailed")) == 2, timeout=10_000)
    assert got.of("fileOpenFailed")[1].error.kind == "FileOpenError"  # the real failure now
    fake.close_file(bad)
    fake.fail("inspect", path="/dtypes")
    fake.inspect(("summary", 0), fid, "/dtypes")
    qtbot.waitUntil(lambda: fake.pending == 0, timeout=10_000)
    (batch,) = got.of("badgesReady")
    broken = page.names.index("soft_broken")
    assert batch.kinds[broken] == Kind.BROKEN
    assert got.of("countReady")[0].count == 5_000
    assert got.of("inspected")[0].info.target_kind is NodeKind.DATASET
    assert got.of("attrsReady")[0].total == 300
    assert got.of("located")[0].position == page.names.index("soft")
    assert got.of("storageSizeReady")[0].nbytes > 0
    assert got.of("requestFailed")[0].op == "inspect"
    for _, payload in got.items:
        assert_plain(payload)
    fake.close_file(fid)
    fake.close()


def test_fake_display_names_disambiguate_by_folder() -> None:
    from tests.fakes.browse import _disambiguate

    assert _disambiguate(["/a/data.h5"]) == ["data.h5"]
    assert _disambiguate(["/x/run1/data.h5", "/y/run2/data.h5"]) == [
        "data.h5 — run1",
        "data.h5 — run2",
    ]
    assert _disambiguate(["/x/run/data.h5", "/y/run/data.h5"]) == [
        "data.h5 — x/run",
        "data.h5 — y/run",
    ]
    assert _disambiguate(["C:\\proj\\a\\data.h5", "D:\\proj\\b\\data.h5"]) == [
        "data.h5 — a",
        "data.h5 — b",
    ]
    deep = ["/1/s/a/b/c/données.h5", "/2/s/a/b/c/données.h5"]
    assert _disambiguate(deep) == [
        "données.h5 — /1/s/a/b/c",
        "données.h5 — /2/s/a/b/c",
    ]

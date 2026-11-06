"""Worker messages (contract 4.5) pickle as they cross the pipe, and ``FakeWorker`` (the
WorkerPort fake used by the service tests) answers every job like the child does."""

from __future__ import annotations

import array
import os
import pickle
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.worker import WORKER_UNAVAILABLE, FakeWorker
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import FileKey
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import CONTROL_OPS, JOB_OPS, WLog, WOp, WReply, WRequest

MiB = 1 << 20


def _value(reply: object) -> Any:
    """A reply's value, typed loosely for unpacking."""
    assert isinstance(reply, WReply)
    return reply.value


def _state(worker: FakeWorker) -> str:
    return worker.state  # a call, so the type checker does not narrow the property


def _roundtrip(value: object) -> object:
    return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301


def test_wop_values() -> None:
    assert {op.value for op in WOp} == {
        "count", "page", "locate", "badges", "storage_size", "read_attr", "attr_previews",
        "conventions", "locate_addrs", "read_cell",
        "close_file", "set_budget", "cancel", "ping", "shutdown",
    }  # fmt: skip
    assert WOp.ATTR_PREVIEWS in JOB_OPS
    # M3 contract 3.5: the grid's three worker operations are jobs with one reply each.
    assert {WOp.CONVENTIONS, WOp.LOCATE_ADDRS, WOp.READ_CELL} <= JOB_OPS
    assert WOp("locate_addrs") is WOp.LOCATE_ADDRS
    assert set(WOp) == JOB_OPS | CONTROL_OPS
    assert not JOB_OPS & CONTROL_OPS
    assert WOp("page") is WOp.PAGE
    assert WOp.PAGE.value == "page"


def test_requests_pickle() -> None:
    requests = [
        WRequest(1, WOp.COUNT, "/data/x.h5", (10, 20, 30, 40), group="/wide", priority=2),
        WRequest(
            2,
            WOp.PAGE,
            "/data/données é 数据.h5",
            (1, 2, 3, 4),
            swmr=True,
            group="/wide",
            start=150_000,
            count=10_000,
            priority=1,
        ),
        WRequest(3, WOp.LOCATE, "C:\\data\\x.h5", group="/wide", name="c0012345"),
        WRequest(4, WOp.BADGES, "/x.h5", group="/g", rows=((0, "a", int(Kind.GROUP)),)),
        WRequest(5, WOp.READ_ATTR, "/x.h5", group="/g", name="units", value=64 * MiB),
        WRequest(6, WOp.SET_BUDGET, value=2**31 + 5),
        WRequest(7, WOp.CANCEL),
        WRequest(8, WOp.SHUTDOWN),
    ]
    for request in requests:
        clone = _roundtrip(request)
        assert clone == request
        assert isinstance(clone, WRequest)
        assert clone.op is request.op
        assert_plain(request)


def test_replies_pickle() -> None:
    err = plain_error("WorkerCrashed", "The background worker stopped unexpectedly.")
    page_value = (
        ["c0000000", "日本語"],
        bytes([2, 2]),
        array.array("q", [100, 200]),
        "name",
        False,
        512,
    )
    badges_value: tuple[object, ...] = (
        [0, 1], ["group", "can't read"], [-1, -1], bytes([1, 2]), [3, -1], {1: err}, [],
    )  # fmt: skip
    replies = [
        WReply(1, True, 2_000_004, worker_used=14 * MiB, elapsed_ms=402.5),
        WReply(2, True, page_value),
        WReply(3, True, None),
        WReply(4, True, badges_value),
        WReply(5, True, ("[1 2 3]", False)),
        WReply(6, False, error=err),
    ]
    for reply in replies:
        clone = _roundtrip(reply)
        assert isinstance(clone, WReply)
        assert (clone.rid, clone.ok, clone.error, clone.worker_used, clone.elapsed_ms) == (
            reply.rid, reply.ok, reply.error, reply.worker_used, reply.elapsed_ms,
        )  # fmt: skip
        if reply.value is page_value:
            value = _value(clone)
            assert value[0] == page_value[0]
            assert value[2].tolist() == page_value[2].tolist()
            assert value[3:] == page_value[3:]
        else:
            assert clone.value == reply.value
        assert_plain(reply)


def test_m3_request_fields_default_empty() -> None:
    """The five M3 fields have defaults, so every M2 request stays valid and equal."""
    request = WRequest(1, WOp.COUNT, "/x.h5", (1, 2, 3, 4), group="/wide")
    assert (request.paths, request.names, request.addrs, request.index, request.fields) == (
        (), (), (), (), (),
    )  # fmt: skip
    assert request == WRequest(1, WOp.COUNT, "/x.h5", (1, 2, 3, 4), group="/wide", paths=())
    assert request != WRequest(1, WOp.COUNT, "/x.h5", (1, 2, 3, 4), group="/wide", addrs=(1,))
    assert hash(request) == hash(_roundtrip(request))  # frozen, hashable, tuples only


def test_m3_requests_and_replies_pickle() -> None:
    """CONVENTIONS, LOCATE_ADDRS and READ_CELL requests and their reply values (contract 3.5)
    are plain and survive the pipe unchanged, 64-bit numbers and unicode included."""
    addrs = tuple(range(800, 800 + 4_096 * 8, 8))
    requests = [
        WRequest(
            1,
            WOp.CONVENTIONS,
            "/data/données é 数据.h5",
            (10, 20, 30, 40),
            paths=("/netcdf/time", "/", "/données/温度"),
            names=("units", "calendar", "time_units"),
            priority=int(Priority.VISIBLE),
        ),
        WRequest(
            2,
            WOp.LOCATE_ADDRS,
            "C:\\data\\x.h5",
            (1, 2, 3, 4),
            addrs=(*addrs[:-2], 2**63 - 1, 2**64 - 1),
            priority=int(Priority.PREFETCH),
        ),
        WRequest(
            3,
            WOp.READ_CELL,
            "/x.h5",
            (1, 2, 3, 4),
            group="/grid_1e10x1e6",
            index=(9_999_999_999, 999_999),
            value=3 * 2**30,
        ),
        WRequest(
            4,
            WOp.READ_CELL,
            "/x.h5",
            group="/dtypes/compound_refs",
            index=(2,),
            fields=("note",),
            name="note",
        ),
        WRequest(5, WOp.READ_CELL, "/x.h5", group="/shapes/six_d", index=(0, 1, 2, 3, 4, 5)),
    ]
    for request in requests:
        clone = _roundtrip(request)
        assert clone == request
        assert isinstance(clone, WRequest)
        assert clone.op is request.op
        assert all(type(a) is int for a in clone.addrs + clone.index)
        assert_plain(request)
    assert len(requests[1].addrs) == 4_096
    err = plain_error("FileChangedError", "The file changed on disk.")
    replies = [
        WReply(
            1,
            True,
            (
                ("/netcdf/time", "units", "hours since 2000-01-01 00:00:00", None),
                ("/netcdf/time", "calendar", None, None),
                ("/", "time_units", None, "Attribute is longer than 4,096 characters"),
            ),
        ),
        WReply(2, True, ((800, "/dtypes/int32"), (2**64 - 1, "/données/é"))),
        WReply(3, True, ("9999999999999999", False)),
        WReply(4, True, ("x" * 1_000_000, True)),
        WReply(5, False, error=err),
    ]
    for reply in replies:
        clone = _roundtrip(reply)
        assert isinstance(clone, WReply)
        assert (clone.rid, clone.ok, clone.value, clone.error) == (
            reply.rid, reply.ok, reply.value, reply.error,
        )  # fmt: skip
        assert_plain(reply)


def test_log_records_pickle() -> None:
    record = WLog(30, "tinyh5.services.worker_main", "closing 'données.h5' failed\nTraceback ...")
    clone = _roundtrip(record)
    assert clone == record
    assert_plain(clone)


def test_10000_name_page_pickles_small() -> None:
    names = [f"c{i:07d}" for i in range(10_000)]
    value = (names, bytes(10_000), array.array("q", range(10_000)), "name", False, 0)
    data = pickle.dumps(WReply(1, True, value), protocol=pickle.HIGHEST_PROTOCOL)
    assert len(data) < 400_000
    clone = pickle.loads(data)  # noqa: S301
    assert clone.value[0] == names


# ---------------------------------------------------------------------------------- FakeWorker
@pytest.fixture
def wide(fixtures: FixtureStore) -> Path:
    return fixtures.path("wide_group", "wide_group.h5")


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def worker(qtbot: QtBot) -> Iterator[FakeWorker]:
    fake = FakeWorker(MemoryBudget(256 * MiB))
    yield fake
    fake.close()


def _key(path: Path) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


class Replies:
    def __init__(self) -> None:
        self.items: list[WReply] = []

    def __call__(self, reply: WReply) -> None:
        self.items.append(reply)

    @property
    def last(self) -> WReply:
        return self.items[-1]


pytestmark_gui = pytest.mark.gui


@pytestmark_gui
def test_fake_worker_jobs_on_fixtures(worker: FakeWorker, wide: Path, zoo: Path) -> None:
    got = Replies()
    wkey = _key(wide)
    worker.submit(WOp.COUNT, file_path=str(wide), file_key=wkey, group="/wide", on_reply=got)
    worker.submit(
        WOp.PAGE,
        file_path=str(wide),
        file_key=wkey,
        group="/wide",
        start=15_000,
        count=10_000,
        on_reply=got,
    )
    worker.submit(
        WOp.LOCATE,
        file_path=str(wide),
        file_key=wkey,
        group="/wide",
        name="c0012345",
        on_reply=got,
    )
    worker.submit(
        WOp.LOCATE,
        file_path=str(wide),
        file_key=wkey,
        group="/wide",
        name="absent",
        on_reply=got,
    )
    zkey = _key(zoo)
    worker.submit(
        WOp.BADGES, file_path=str(zoo), file_key=zkey, group="/links",
        rows=((0, "soft", int(Kind.SOFT)), (1, "soft_broken", int(Kind.SOFT)),
              (2, "external", int(Kind.EXTERNAL))),
        on_reply=got,
    )  # fmt: skip
    worker.submit(
        WOp.STORAGE_SIZE,
        file_path=str(zoo),
        file_key=zkey,
        group="/dtypes/int32",
        on_reply=got,
    )
    worker.submit(
        WOp.READ_ATTR,
        file_path=str(zoo),
        file_key=zkey,
        group="/attrs/on_group",
        name=_first_attr(worker, zoo),
        on_reply=got,
    )
    worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got)
    assert worker.run_pending() == 8
    count, page, found, absent, badges, size, attr, ping = got.items
    assert all(r.ok for r in got.items), [r.error for r in got.items if not r.ok]
    assert count.value == 20_004
    names, kinds, addrs, index_type, exhausted, nbytes = _value(page)
    assert len(names) == 5_004
    assert names[0] == "c0015000"
    assert exhausted
    assert index_type == "name"
    assert set(kinds) == {int(Kind.DATASET)}
    assert len(addrs) == len(names)
    assert nbytes > 0
    assert found.value == 12_345
    assert absent.value is None
    rows, badge_texts, sizes, refined, counts, errors, pending = _value(badges)
    assert rows == [0, 1, 2]
    assert sizes == [-1, -1, -1]  # links have no size of their own
    assert counts == [-1, -1, -1]
    assert pending == []
    assert refined[1] == int(Kind.BROKEN)
    assert refined[2] == int(Kind.EXTERNAL)
    assert badge_texts[2].startswith("→ ")
    assert errors == {}
    assert _value(size) > 0
    text, clipped = _value(attr)
    assert isinstance(text, str)
    assert not clipped
    assert ping.value is None
    for reply in got.items:
        assert_plain(reply)
        assert reply.worker_used >= 0


def _first_attr(worker: FakeWorker, zoo: Path) -> str:
    from tinyh5.core.filehandle import LocalH5File
    from tinyh5.core.nodeinfo import list_attrs

    with LocalH5File(zoo, worker.budget) as handle:
        handle.open()
        return list_attrs(handle, "/attrs/on_group")[0].name


@pytestmark_gui
def test_fake_worker_runs_lowest_priority_then_rid(worker: FakeWorker, wide: Path) -> None:
    """With 20 COUNTs queued, a LOCATE submitted after them runs next (contract 3.5)."""
    got = Replies()
    key = _key(wide)
    for _ in range(20):
        worker.submit(
            WOp.COUNT,
            file_path=str(wide),
            file_key=key,
            group="/wide",
            priority=Priority.METADATA,
            on_reply=got,
        )
    locate = worker.submit(
        WOp.LOCATE,
        file_path=str(wide),
        file_key=key,
        group="/wide",
        name="c0000007",
        priority=Priority.VISIBLE,
        on_reply=got,
    )
    assert worker.pending()[0].rid == locate
    assert worker.run_pending(max_jobs=1) == 1
    assert got.last.rid == locate
    assert got.last.value == 7


@pytestmark_gui
def test_fake_worker_cancel_and_failures(worker: FakeWorker, wide: Path) -> None:
    got = Replies()
    key = _key(wide)
    rid = worker.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide",
                        on_reply=got)  # fmt: skip
    worker.cancel(rid)
    assert worker.run_pending() == 0
    assert got.items == []
    assert worker.cancelled == [rid]

    worker.fail(WOp.PAGE)
    worker.submit(WOp.PAGE, file_path=str(wide), file_key=key, group="/wide", on_reply=got)
    worker.submit(WOp.PAGE, file_path=str(wide), file_key=key, group="/wide", on_reply=got)
    worker.run_pending()
    assert [r.ok for r in got.items] == [False, True]
    assert got.items[0].error is not None
    assert got.items[0].error.kind == "CorruptFileError"

    worker.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got)
    worker.crash()
    assert got.last.error is not None
    assert got.last.error.kind == "WorkerCrashed"

    worker.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/no/such",
                  on_reply=got)  # fmt: skip
    worker.run_pending()
    assert not got.last.ok
    assert got.last.error is not None
    assert got.last.error.kind == "ObjectNotFoundError"
    with pytest.raises(ValueError, match="not a job"):
        worker.submit(WOp.SHUTDOWN, file_path="", file_key=(0, 0, 0, 0), on_reply=got)


@pytestmark_gui
def test_fake_worker_degraded_state(qtbot: QtBot, worker: FakeWorker, wide: Path) -> None:
    got = Replies()
    states: list[object] = []
    worker.stateChanged.connect(states.append)
    key = _key(wide)
    worker.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got)
    worker.state = "unavailable"
    assert states == ["unavailable"]
    assert not worker.available
    assert got.last.error == WORKER_UNAVAILABLE  # pending requests fail at once
    worker.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got)
    worker.run_pending()
    assert got.last.error == WORKER_UNAVAILABLE
    worker.restart()
    assert worker.restarts == 1
    assert _state(worker) == "ready"
    assert states == ["unavailable", "ready"]
    assert worker.available


@pytestmark_gui
def test_fake_worker_file_key_check(worker: FakeWorker, wide: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy.h5"
    shutil.copyfile(wide, copy)
    got = Replies()
    size, mtime_ns, inode, dev = _key(copy)
    stale = (size + 1, mtime_ns - 10, inode, dev)
    worker.submit(WOp.COUNT, file_path=str(copy), file_key=stale, group="/wide", on_reply=got)
    worker.submit(WOp.COUNT, file_path=str(copy), file_key=stale, swmr=True, group="/wide",
                  on_reply=got)  # fmt: skip
    worker.submit(
        WOp.COUNT,
        file_path=str(copy),
        file_key=(size, mtime_ns, inode + 1, dev),
        swmr=True,
        group="/wide",
        on_reply=got,
    )
    worker.run_pending()
    first, swmr_ok, other_inode = got.items
    assert first.error is not None
    assert first.error.kind == "FileChangedError"
    assert swmr_ok.ok
    assert swmr_ok.value == 20_004
    assert other_inode.error is not None
    assert other_inode.error.kind == "FileChangedError"
    worker.close_file(str(copy))
    assert worker.closed_files == [str(copy)]
    os.remove(copy)


@pytestmark_gui
def test_fake_worker_immediate_and_deferred(qtbot: QtBot, wide: Path) -> None:
    key = _key(wide)
    immediate = FakeWorker(mode="immediate")
    got = Replies()
    immediate.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide",
                     on_reply=got)  # fmt: skip
    assert got.last.value == 20_004
    immediate.close()

    deferred = FakeWorker(mode="deferred")
    got2 = Replies()
    deferred.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide",
                    on_reply=got2)  # fmt: skip
    assert got2.items == []
    qtbot.waitUntil(lambda: bool(got2.items), timeout=10_000)
    assert got2.last.value == 20_004
    deferred.close()

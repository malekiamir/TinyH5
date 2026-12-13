"""Worker messages (contract 4.5) pickle as they cross the pipe, and ``FakeWorker`` (the
WorkerPort fake used by the service tests) answers every job like the child does. Milestone 4
(contract 4.2.6, 8.1.2): the step jobs ``SCAN`` and ``M4_RANGE``, ``WRequest.spec``,
``WProgress``, and the fake's ``spec``, ``on_progress`` and ``pid``. Milestone 5a (contract
4.2.7, 3.7, 8.1.2): the step jobs ``EXPORT``, ``IMAGE_OVERVIEW`` and ``IMAGE_REGION``, their
specs and progress records (toy stand-ins: the real records are other agents' modules), the
reply table, and the fake running them through its generic step handlers. Milestone 5b (contract
4.2.8, 3.7, rule 74): ``SEARCH`` as a step job, the real ``search_types`` records crossing the
pipe as plain data, and the fake's ``StepJob.better_waiting`` / ``others_waiting``."""

from __future__ import annotations

import array
import dataclasses
import functools
import inspect
import os
import pickle
import shutil
from collections.abc import Callable, Generator, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore
from tests.fakes.worker import (
    FAKE_PID_FIRST,
    STEP_CANCELLED,
    WORKER_RESTARTED,
    WORKER_UNAVAILABLE,
    FakeWorker,
    StepHandler,
    StepJob,
)
from tests.services.plain import assert_plain
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileChangedError
from tinyh5.core.filehandle import FileKey
from tinyh5.services import worker_protocol
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import (
    CONTROL_OPS,
    JOB_OPS,
    STEP_OPS,
    WLog,
    WOp,
    WProgress,
    WReply,
    WRequest,
)

MiB = 1 << 20


def _value(reply: object) -> Any:
    """A reply's value, typed loosely for unpacking."""
    assert isinstance(reply, WReply)
    return reply.value


def _state(worker: FakeWorker) -> str:
    return worker.state  # a call, so the type checker does not narrow the property


def _pid(worker: FakeWorker) -> int | None:
    return worker.pid  # a call, so the type checker does not narrow the property


def _roundtrip(value: object) -> object:
    return pickle.loads(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301


def test_wop_values() -> None:
    assert {op.value for op in WOp} == {
        "count", "page", "locate", "badges", "storage_size", "read_attr", "attr_previews",
        "conventions", "locate_addrs", "read_cell", "scan", "m4_range",
        "export", "image_overview", "image_region",  # Milestone 5a (contract 4.2.7)
        "search",  # Milestone 5b (contract 4.2.8)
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


# ------------------------------------------------------------------ Milestone 4 (4.2.6)
@dataclasses.dataclass(frozen=True, slots=True)
class ToySpec:
    """Stands for a ``plot_types.ScanSpec``/``RangeSpec`` (a frozen, plain record)."""

    path: str
    refs: tuple[str, ...]
    n: int
    cache_key: dict[str, object] | None = None


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class ToyPartial:
    """Stands for a ``plot_types.ScanPartial`` (arrays owned by the payload)."""

    scan_id: int
    rows_done: int
    vmin: np.ndarray[Any, np.dtype[np.float64]]
    rows: np.ndarray[Any, np.dtype[np.int64]]


def test_step_ops_are_jobs() -> None:
    """``STEP_OPS`` ⊂ ``JOB_OPS``: a step job still gets exactly one reply."""
    assert {
        WOp.SCAN, WOp.M4_RANGE, WOp.EXPORT, WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION, WOp.SEARCH
    } == STEP_OPS  # fmt: skip
    assert STEP_OPS < JOB_OPS
    assert not STEP_OPS & CONTROL_OPS
    assert WOp("scan") is WOp.SCAN
    assert WOp("m4_range") is WOp.M4_RANGE
    assert WOp.SCAN.value == "scan"


def test_spec_defaults_to_none_and_keeps_old_requests_valid() -> None:
    request = WRequest(1, WOp.COUNT, "/x.h5", (1, 2, 3, 4), group="/wide")
    assert request.spec is None
    assert request == WRequest(1, WOp.COUNT, "/x.h5", (1, 2, 3, 4), group="/wide", spec=None)
    assert hash(request) == hash(_roundtrip(request))
    assert [f.name for f in dataclasses.fields(WRequest)][-1] == "spec"  # positional order kept


def test_step_requests_with_a_spec_pickle() -> None:
    """``WRequest(spec=...)`` crosses the pipe with its spec equal and plain (64-bit ints,
    unicode, a nested cache key)."""
    scan = ToySpec(
        "/données/series_1e9",
        ("value", "id", "温度"),
        2**63 - 1,
        {"path": "/data/données é.h5", "size": 2**40 + 3, "mtime_ns": 1_700_000_000_123_456_789},
    )
    view = ToySpec("/table", ("value",), 262_144)
    requests = [
        WRequest(
            1,
            WOp.SCAN,
            "/data/données é 数据.h5",
            (10, 20, 30, 40),
            group="/données/series_1e9",
            spec=scan,
            priority=int(Priority.METADATA),
        ),
        WRequest(2, WOp.M4_RANGE, "/x.h5", (1, 2, 3, 4), spec=view, priority=0),
    ]
    for request in requests:
        clone = _roundtrip(request)
        assert isinstance(clone, WRequest)
        assert clone == request
        assert clone.op is request.op
        assert clone.op in STEP_OPS
        assert clone.spec == request.spec
        assert type(clone.spec) is ToySpec
        assert_plain(request, max_items=None)


def test_progress_messages_pickle() -> None:
    partial = ToyPartial(
        7,
        2**40 + 1,
        np.array([np.nan, -np.inf, 1e308, -0.0]),
        np.array([0, 2**62, 999_999_999, 26_843_545_599], dtype=np.int64),
    )
    progress = WProgress(rid=12, value=partial, worker_used=37 * MiB + 5, files_open=1)
    data = pickle.dumps(progress, protocol=pickle.HIGHEST_PROTOCOL)
    clone = pickle.loads(data)  # noqa: S301
    assert isinstance(clone, WProgress)
    assert (clone.rid, clone.worker_used, clone.files_open) == (12, 37 * MiB + 5, 1)
    value = clone.value
    assert isinstance(value, ToyPartial)
    assert (value.scan_id, value.rows_done) == (7, 2**40 + 1)
    assert np.array_equal(value.vmin, partial.vmin, equal_nan=True)
    assert np.array_equal(value.rows, partial.rows)
    assert value.rows.dtype == np.int64
    assert_plain(progress, max_items=None)
    assert WProgress(1, None, 0, 0) != WProgress(1, None, 0, 0)  # eq=False: arrays inside
    with pytest.raises(dataclasses.FrozenInstanceError):
        progress.rid = 13  # type: ignore[misc]


# ------------------------------------------------------------------ Milestone 5a (4.2.7, 3.7)
@dataclasses.dataclass(frozen=True, slots=True)
class ToyExportSpec:
    """Stands for an ``export_types.ExportSpec``: O(spans + leaves) plain fields."""

    export_id: int
    path: str
    out_path: str
    part_path: str
    open_paths: tuple[str, ...]
    fmt: str
    row_spans: tuple[tuple[int, int], ...]
    col_runs: tuple[tuple[int, int], ...]
    header_texts: tuple[str, ...]
    allow_temporary_budget: int = 0


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class ToyBand:
    """Stands for an ``image_types.OverviewPart`` / ``RegionPart``: rows of a layer as a fresh,
    C-contiguous float32 (residuals of ``offset``) or uint8 RGB array owned by the payload."""

    gen: int
    row0: int
    values: np.ndarray[Any, np.dtype[Any]]
    offset: int | float


def test_m5a_ops_are_step_jobs() -> None:
    """Contract 4.2.7: the export and the two image jobs are resumable step jobs, so a client
    never sends one again to a new process (``WORKER_RESTARTED``)."""
    new = {WOp.EXPORT, WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION}
    assert {op.value for op in new} == {"export", "image_overview", "image_region"}
    assert new <= STEP_OPS < JOB_OPS
    assert not new & CONTROL_OPS
    for op in new:
        assert WOp(op.value) is op
        assert str(op) == op.value  # a StrEnum: the value crosses as text


def test_m5a_step_requests_and_progress_pickle() -> None:
    """The specs of the three jobs cross in ``WRequest.spec`` and their partials in
    ``WProgress.value`` as pickled copies: equal, plain, arrays keeping dtype, contiguity and
    64-bit offsets (rule 47)."""
    export = ToyExportSpec(
        2**40 + 3,
        "/données/series_1e9",
        "/Users/x/exports/温度, 1.csv",
        f"/Users/x/exports/温度, 1.csv.{os.getpid()}-{2**40 + 3}.tinyh5-part",
        ("/data/données é 数据.h5", "C:\\data\\b.h5"),
        "csv",
        ((0, 80_000_000), (2**62, 2**62 + 5)),
        ((0, 999_999), (1_000_000, 1)),
        ("value", "id", "a.b", "a.b~2"),
    )
    overview = ToySpec("/sparse", ("image",), 2049 * 257, {"factors": (512, 512)})
    region = ToySpec("/grid_1e10x1e6", ("image",), 10**10, {"r0": 9_999_998_976, "kr": 2})
    requests = [
        WRequest(1, WOp.EXPORT, "/data/données é 数据.h5", (1, 2, 3, 4), spec=export,
                 priority=int(Priority.METADATA)),
        WRequest(2, WOp.IMAGE_OVERVIEW, "/x.h5", (1, 2, 3, 4), spec=overview,
                 priority=int(Priority.METADATA)),
        WRequest(3, WOp.IMAGE_REGION, "/x.h5", (1, 2, 3, 4), spec=region,
                 priority=int(Priority.VISIBLE)),
    ]  # fmt: skip
    for request in requests:
        clone = _roundtrip(request)
        assert isinstance(clone, WRequest)
        assert clone == request
        assert clone.op is request.op
        assert clone.op in STEP_OPS
        assert type(clone.spec) is type(request.spec)
        assert clone.spec == request.spec
        assert_plain(request, max_items=None)
    gray = ToyBand(7, 1024, np.array([[np.nan, -1.5], [3.4e38, 0.0]], dtype=np.float32), 2**63 + 7)
    rgb = ToyBand(8, 0, np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3), 0)
    for band in (gray, rgb):
        progress = WProgress(rid=9, value=band, worker_used=38 * MiB, files_open=1)
        clone = pickle.loads(pickle.dumps(progress, protocol=pickle.HIGHEST_PROTOCOL))  # noqa: S301
        assert isinstance(clone, WProgress)
        value = clone.value
        assert isinstance(value, ToyBand)
        assert (value.gen, value.row0, value.offset) == (band.gen, band.row0, band.offset)
        assert type(value.offset) is int
        assert value.values.dtype == band.values.dtype
        assert value.values.flags.c_contiguous
        assert np.array_equal(value.values, band.values, equal_nan=True)
        assert_plain(progress, max_items=None)


def test_the_reply_table_names_every_job() -> None:
    """The module's reply table documents each job's reply (and each step job's spec and
    progress record), so the three 5a jobs are described where the protocol is."""
    doc = inspect.getdoc(worker_protocol) or ""
    for op in JOB_OPS:
        assert f"``{op.name}``" in doc, op
    for record in ("export_types.ExportSpec", "export_types.DataExportDone",
                   "export_types.DataExportProgress", "image_types.OverviewSpec",
                   "image_types.OverviewDone", "image_types.OverviewPart",
                   "image_types.RegionRequest", "image_types.RegionResult",
                   "image_types.RegionPart", "search_types.SearchSpec",
                   "search_types.SearchDone", "search_types.SearchPart"):  # fmt: skip
        assert record in doc, record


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


# ------------------------------------------------------------------ FakeWorker, Milestone 4
@pytestmark_gui
def test_fake_worker_is_a_worker_port_with_spec_progress_and_pid(worker: FakeWorker) -> None:
    from tinyh5.services.ports import WorkerPort

    port: WorkerPort = worker  # the type checker verifies the protocol (spec, on_progress, pid)
    assert port.pid == FAKE_PID_FIRST
    assert port.available


@pytestmark_gui
def test_fake_worker_passes_the_spec_into_the_request(worker: FakeWorker, wide: Path) -> None:
    spec = ToySpec("/wide", ("c0",), 20_004, {"size": 2**40})
    got = Replies()
    seen: list[WProgress] = []
    rid = worker.submit(
        WOp.SCAN,
        file_path=str(wide),
        file_key=_key(wide),
        group="/wide",
        spec=spec,
        priority=Priority.METADATA,
        on_reply=got,
        on_progress=seen.append,
    )
    request = worker.requests[-1]
    assert (request.rid, request.op, request.priority) == (rid, WOp.SCAN, int(Priority.METADATA))
    assert request.spec is spec  # as given, never copied or converted
    assert worker.pending() == [request]
    assert worker._pending[rid].on_progress == seen.append
    count = worker.submit(WOp.COUNT, file_path=str(wide), file_key=_key(wide), on_reply=got)
    assert worker.requests[-1].spec is None  # the default for every other job
    worker.cancel(rid)
    assert worker.cancelled == [rid]
    assert worker.run_pending() == 1
    assert [r.rid for r in got.items] == [count]  # the cancelled scan never answers
    assert seen == []


@pytestmark_gui
def test_fake_worker_drops_on_progress_with_the_request(worker: FakeWorker, wide: Path) -> None:
    got = Replies()
    progress: list[WProgress] = []
    key = _key(wide)
    answered = worker.submit(
        WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got,
        on_progress=progress.append,
    )  # fmt: skip
    held = worker.submit(
        WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got,
        on_progress=progress.append,
    )  # fmt: skip
    pending = {rid: worker._pending[rid] for rid in (answered, held)}
    assert all(p.on_progress is not None for p in pending.values())
    worker.hold(WOp.COUNT, match=lambda r: r.rid == held)
    assert worker.run_pending() == 2
    assert [r.rid for r in got.items] == [answered]
    assert pending[answered].on_progress is None  # nothing is delivered after the reply
    assert pending[held].on_progress is not None  # still outstanding (held)
    worker.cancel(held)
    assert pending[held].on_progress is None
    assert worker.release_held() == 0
    failing = worker.submit(
        WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got,
        on_progress=progress.append,
    )  # fmt: skip
    entry = worker._pending[failing]
    worker.crash()
    assert got.last.rid == failing
    assert got.last.error is not None
    assert got.last.error.kind == "WorkerCrashed"
    assert entry.on_progress is None
    assert progress == []


@pytestmark_gui
def test_fake_worker_pid_follows_its_processes(
    qtbot: QtBot, worker: FakeWorker, wide: Path
) -> None:
    """``pid`` names the process a request submitted now runs in: a new one after each crash,
    kill or restart, ``None`` while the worker is unavailable (as ``WorkerClient.pid``)."""
    got = Replies()
    key = _key(wide)
    first = _pid(worker)
    assert first == FAKE_PID_FIRST
    assert first > 4_194_304  # never a real process id
    worker.run_pending()
    assert _pid(worker) == first  # jobs do not change the process
    worker.crash(respawn=True)
    assert _pid(worker) == first + 1
    worker.crash_on(WOp.COUNT)
    worker.submit(WOp.COUNT, file_path=str(wide), file_key=key, group="/wide", on_reply=got)
    worker.run_pending()
    assert got.last.error is not None
    assert got.last.error.kind == "WorkerCrashed"
    assert _pid(worker) == first + 2
    worker.kill(respawn=False)
    assert _state(worker) == "restarting"
    assert _pid(worker) == first + 3  # the request submitted now runs in the next process
    worker.respawn()
    assert _pid(worker) == first + 3
    worker.restart()
    assert _pid(worker) == first + 4
    worker.state = "unavailable"
    assert _pid(worker) is None
    worker.crash()  # nothing runs: no new process
    worker.kill()
    assert _pid(worker) is None
    worker.restart()
    assert _pid(worker) == first + 5
    worker.state = "stopped"
    assert _pid(worker) is None


# ------------------------------------------------------------ FakeWorker step jobs (4.2.6, 3.7)
closed_rids: list[int] = []
SHARED_PARTIAL = ToyPartial(0, 0, np.zeros(1), np.zeros(1, dtype=np.int64))


def toy_steps(steps: int, *, quiet: Sequence[int] = (), shared: bool = False) -> StepHandler:
    """A toy step handler (no ``plot_scan``): ``steps`` steps, each ``check()``-ed and yielding
    a ``ToyPartial`` (``None`` for the steps in ``quiet``; the module's one object with
    ``shared``); returns ``("done", rid)``; its ``finally`` records the rid in ``closed_rids``."""

    def handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        try:
            for k in range(steps):
                job.check()
                if k in quiet:
                    yield None
                elif shared:
                    yield SHARED_PARTIAL
                else:
                    yield ToyPartial(request.rid, k + 1, np.array([k * 0.5]), np.arange(k + 1))
            return ("done", request.rid)
        finally:
            closed_rids.append(request.rid)

    return handler


def _scan(worker: FakeWorker, path: Path, got: Replies, *, op: WOp = WOp.SCAN,
          priority: Priority = Priority.METADATA, progress: list[WProgress] | None = None,
          key: tuple[int, int, int, int] = (0, 0, 0, 0)) -> int:  # fmt: skip
    return worker.submit(
        op,
        file_path=str(path),
        file_key=key,
        spec=ToySpec(str(path), ("value",), 10),
        priority=priority,
        on_reply=got,
        on_progress=None if progress is None else progress.append,
    )


@pytestmark_gui
def test_fake_worker_step_job_progress_then_reply(worker: FakeWorker, wide: Path) -> None:
    """Each step's yielded value arrives as ``WProgress`` (a pickled copy; ``None``: no
    progress); the generator's return value is the one reply; nothing follows it."""
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(4, quiet=(2,)))
    got = Replies()
    progress: list[WProgress] = []
    rid = _scan(worker, wide, got, progress=progress)
    for expected in (1, 2, 2, 3):
        assert worker.run_pending(max_jobs=1) == 1
        assert len(progress) == expected
        assert got.items == []
    assert worker.steps_done(rid) == 4
    assert worker.run_pending() == 1  # the step that returns
    assert [r.rid for r in got.items] == [rid]
    reply = got.last
    assert reply.ok
    assert reply.value == ("done", rid)
    assert reply.elapsed_ms > 0.0
    assert worker.steps_run == [rid] * 5
    assert closed_rids == [rid]
    assert [p.rid for p in progress] == [rid] * 3
    first = progress[0]
    assert isinstance(first, WProgress)
    assert (first.worker_used, first.files_open) == (worker.budget.used(), 0)
    value = first.value
    assert isinstance(value, ToyPartial)
    assert (value.scan_id, value.rows_done) == (rid, 1)
    assert worker.progress == progress
    # values cross as pickled copies (pickle_steps), as over the real pipe
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(1, shared=True))
    _scan(worker, wide, got, progress=progress)
    worker.run_pending()
    assert progress[-1].value is not SHARED_PARTIAL
    worker.pickle_steps = False
    _scan(worker, wide, got, progress=progress)
    worker.run_pending()
    assert progress[-1].value is SHARED_PARTIAL


@pytestmark_gui
def test_fake_worker_step_jobs_interleave_with_other_jobs(worker: FakeWorker, wide: Path) -> None:
    """Round-robin by a fresh seq per step (3.7): two scans at METADATA alternate, a COUNT
    queued behind them answers before they end, a VISIBLE M4_RANGE runs before the next scan
    step."""
    worker.set_step_job(WOp.SCAN, toy_steps(3))
    worker.set_step_job(WOp.M4_RANGE, toy_steps(2))
    got = Replies()
    a = _scan(worker, wide, got)
    b = _scan(worker, wide, got)
    count = worker.submit(WOp.COUNT, file_path=str(wide), file_key=_key(wide), group="/wide",
                          priority=Priority.METADATA, on_reply=got)  # fmt: skip
    worker.run_pending(max_jobs=2)  # a's first step, b's first step
    assert worker.steps_run == [a, b]
    worker.run_pending(max_jobs=1)  # the count, queued before the re-queued scans
    assert [r.rid for r in got.items] == [count]
    m4 = _scan(worker, wide, got, op=WOp.M4_RANGE, priority=Priority.VISIBLE)
    assert worker.pending()[0].rid == m4
    worker.run_pending(max_jobs=3)  # the range's two steps and its reply first
    assert worker.steps_run[2:] == [m4, m4, m4]
    assert [r.rid for r in got.items] == [count, m4]
    worker.run_pending()
    assert worker.steps_run[5:] == [a, b, a, b, a, b]
    assert [r.rid for r in got.items] == [count, m4, a, b]


@pytestmark_gui
def test_fake_worker_cancel_between_and_during_steps(worker: FakeWorker, wide: Path) -> None:
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(5))
    got = Replies()
    progress: list[WProgress] = []
    between = _scan(worker, wide, got, progress=progress)
    worker.run_pending(max_jobs=1)
    worker.cancel(between)  # between steps: the generator is closed at once
    assert closed_rids == [between]
    assert worker.run_pending() == 0
    assert got.items == []
    assert len(progress) == 1

    # from the progress callback: the job is still outstanding there, as with the client
    def cancel_on_progress(p: WProgress) -> None:
        progress.append(p)
        worker.cancel(p.rid)

    rid = worker.submit(WOp.SCAN, file_path=str(wide), file_key=(0, 0, 0, 0),
                        on_reply=got, on_progress=cancel_on_progress)  # fmt: skip
    assert worker.run_pending() == 1
    assert closed_rids == [between, rid]

    # from inside a step: its next check() raises Cancelled and nothing is answered
    def self_cancel(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        try:
            yield None
            worker.cancel(request.rid)
            job.check()
            yield None
            return "never"
        finally:
            closed_rids.append(request.rid)

    worker.set_step_job(WOp.SCAN, self_cancel)
    inside = _scan(worker, wide, got)
    worker.run_pending()
    assert closed_rids[-1] == inside
    assert got.items == []
    # a queued step job cancelled before it starts never calls its handler
    started: list[int] = []

    def never(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        started.append(request.rid)
        yield None
        return None

    worker.set_step_job(WOp.SCAN, never)
    queued = _scan(worker, wide, got)
    worker.cancel(queued)
    assert worker.run_pending() == 0
    assert started == []
    assert worker.cancelled == [between, rid, inside, queued]


@pytestmark_gui
def test_fake_worker_crash_mid_scan(qtbot: QtBot, worker: FakeWorker, wide: Path) -> None:
    """``crash_on(SCAN, after_steps=2)``: two partials arrive, then the scan and every other
    outstanding request fail with WorkerCrashed; the worker respawns as a new process."""
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(5))
    states: list[object] = []
    worker.stateChanged.connect(states.append)
    got = Replies()
    progress: list[WProgress] = []
    worker.crash_on(WOp.SCAN, after_steps=2)
    scan = _scan(worker, wide, got, progress=progress)
    pid = _pid(worker)
    assert worker.run_pending(max_jobs=2) == 2  # two steps, two partials
    assert len(progress) == 2
    count = worker.submit(WOp.COUNT, file_path=str(wide), file_key=_key(wide), group="/wide",
                          priority=Priority.METADATA, on_reply=got)  # fmt: skip
    worker.run_pending()  # the third step crashes the worker: both requests fail
    assert [(r.rid, r.error.kind if r.error else None) for r in got.items] == [
        (scan, "WorkerCrashed"),
        (count, "WorkerCrashed"),
    ]
    assert len(progress) == 2
    assert closed_rids == [scan]
    assert worker.crashes == 1
    assert _pid(worker) == (pid or 0) + 1
    assert states == ["restarting", "ready"]


@pytestmark_gui
def test_fake_worker_restart_and_kill_answer_step_jobs(worker: FakeWorker, wide: Path) -> None:
    """When the client ends the process itself, outstanding step jobs (running, queued or with
    a held reply) answer WORKER_RESTARTED at once and are never run again; one-shot requests
    stay and are answered by the new process (3.7)."""
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(3))
    got = Replies()
    started = _scan(worker, wide, got)
    worker.run_pending(max_jobs=1)
    held_steps = worker.step_jobs[WOp.SCAN]
    worker.set_step_job(WOp.SCAN, toy_steps(1))
    worker.hold(WOp.SCAN)
    held = _scan(worker, wide, got, priority=Priority.VISIBLE)
    worker.run_pending(max_jobs=2)  # its one step and its (held) reply
    assert worker.held()[0].rid == held
    worker.set_step_job(WOp.SCAN, held_steps)
    queued = _scan(worker, wide, got)
    count = worker.submit(WOp.COUNT, file_path=str(wide), file_key=_key(wide), group="/wide",
                          priority=Priority.METADATA, on_reply=got)  # fmt: skip
    pid = _pid(worker)
    worker.restart()
    assert [(r.rid, r.error) for r in got.items] == [
        (started, WORKER_RESTARTED), (held, WORKER_RESTARTED), (queued, WORKER_RESTARTED),
    ]  # fmt: skip
    assert closed_rids == [held, started]  # the started generator closed; the queued one never ran
    assert worker.held() == []
    assert _pid(worker) == (pid or 0) + 1
    assert [r.rid for r in worker.pending()] == [count]
    worker.run_pending()
    assert got.last.rid == count
    assert got.last.value == 20_004
    # kill(): the same for step jobs; restarting, then ready
    states: list[object] = []
    worker.stateChanged.connect(states.append)
    killed = _scan(worker, wide, got)
    worker.run_pending(max_jobs=1)
    worker.kill()
    assert got.last.rid == killed
    assert got.last.error == WORKER_RESTARTED
    assert states == ["restarting", "ready"]
    assert worker.kills == 1
    assert worker.run_pending() == 0


@pytestmark_gui
def test_fake_worker_step_failures(worker: FakeWorker, wide: Path, tmp_path: Path) -> None:
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(4))
    got = Replies()
    progress: list[WProgress] = []
    worker.fail(WOp.SCAN, FileChangedError(str(wide)), after_steps=1)
    failed = _scan(worker, wide, got, progress=progress)
    worker.run_pending()
    assert len(progress) == 1
    assert got.last.rid == failed
    assert got.last.error is not None
    assert got.last.error.kind == "FileChangedError"
    assert closed_rids == [failed]

    def raises(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        yield None
        raise FileChangedError(request.file_path)

    worker.set_step_job(WOp.SCAN, raises)
    _scan(worker, wide, got)
    worker.run_pending()
    assert got.last.error is not None
    assert got.last.error.kind == "FileChangedError"
    assert got.last.elapsed_ms >= 0.0

    def not_a_generator(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        return cast("Generator[object, None, object]", iter(()))

    worker.set_step_job(WOp.SCAN, not_a_generator)
    _scan(worker, wide, got)
    worker.run_pending()
    assert got.last.error is not None
    assert "not a generator" in got.last.error.technical

    # the handler's file is checked against the request's key, as the child does
    def opens(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        job.handle()
        yield None
        return job.rid

    worker.set_step_job(WOp.SCAN, opens)
    copy = tmp_path / "copy.h5"
    shutil.copyfile(wide, copy)
    size, mtime_ns, inode, dev = _key(copy)
    _scan(worker, copy, got, key=(size + 1, mtime_ns, inode, dev))
    worker.run_pending()
    assert got.last.error is not None
    assert got.last.error.kind == "FileChangedError"
    worker.close_file(str(copy))
    # a step op without a handler, and a handler for a one-shot op
    bare = FakeWorker(MemoryBudget(256 * MiB))
    bare.submit(WOp.M4_RANGE, file_path=str(wide), file_key=(0, 0, 0, 0), on_reply=got)
    bare.run_pending()
    assert got.last.error is not None
    assert "unsupported operation" in got.last.error.technical
    with pytest.raises(ValueError, match="not a step operation"):
        bare.set_step_job(WOp.COUNT, toy_steps(1))
    bare.close()


@pytestmark_gui
def test_fake_worker_holds_a_step_reply(worker: FakeWorker, wide: Path) -> None:
    worker.set_step_job(WOp.SCAN, toy_steps(2))
    got = Replies()
    progress: list[WProgress] = []
    worker.hold(WOp.SCAN, times=2)
    first = _scan(worker, wide, got, progress=progress)
    second = _scan(worker, wide, got, progress=progress)
    worker.run_pending()
    assert len(progress) == 4  # progress is never held
    assert got.items == []
    assert [r.rid for r in worker.held()] == [first, second]
    worker.cancel(second)  # a stale reply cancelled meanwhile never arrives
    assert worker.release_held() == 1
    assert [r.rid for r in got.items] == [first]


@pytestmark_gui
def test_fake_worker_close_file_ends_live_step_jobs(worker: FakeWorker, wide: Path) -> None:
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(3))
    got = Replies()
    live = _scan(worker, wide, got)
    worker.run_pending(max_jobs=1)
    waiting = _scan(worker, wide, got)  # not started: it opens the file again later
    worker.close_file(str(wide))
    assert [(r.rid, r.error) for r in got.items] == [(live, STEP_CANCELLED)]
    assert closed_rids == [live]
    assert worker.requests[-1].op is WOp.CLOSE_FILE
    worker.run_pending()
    assert got.last.rid == waiting
    assert got.last.ok


@pytestmark_gui
def test_fake_worker_step_jobs_in_immediate_and_deferred_modes(qtbot: QtBot, wide: Path) -> None:
    immediate = FakeWorker(mode="immediate", step_jobs={WOp.SCAN: toy_steps(3)})
    got = Replies()
    progress: list[WProgress] = []
    rid = _scan(immediate, wide, got, progress=progress)
    assert [r.rid for r in got.items] == [rid]  # the whole job ran inside submit
    assert len(progress) == 3
    immediate.close()
    deferred = FakeWorker(mode="deferred", step_jobs={WOp.SCAN: toy_steps(3)})
    got2 = Replies()
    progress2: list[WProgress] = []
    rid2 = _scan(deferred, wide, got2, progress=progress2)
    assert progress2 == []
    qtbot.waitUntil(lambda: bool(got2.items), timeout=10_000)
    assert got2.last.rid == rid2
    assert len(progress2) == 3
    deferred.close()


@pytestmark_gui
def test_fake_worker_runs_the_m5a_ops_as_step_jobs(worker: FakeWorker, wide: Path) -> None:
    """Contract 3.7: ``FakeWorker`` runs ``EXPORT``, ``IMAGE_OVERVIEW`` and ``IMAGE_REGION``
    through its generic step handlers: progress per step, one reply, round-robin with a
    ``SCAN`` and a ``COUNT``; a restart answers the live ones ``WORKER_RESTARTED`` (never
    re-sent)."""
    closed_rids.clear()
    with pytest.raises(ValueError, match="not a step operation"):
        worker.set_step_job(WOp.COUNT, toy_steps(1))
    ops = (WOp.EXPORT, WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION, WOp.SCAN)
    for op in ops:
        worker.set_step_job(op, toy_steps(2))
    got = Replies()
    progress: list[WProgress] = []
    rids = [_scan(worker, wide, got, op=op, progress=progress) for op in ops]
    count = worker.submit(WOp.COUNT, file_path=str(wide), file_key=_key(wide), group="/wide",
                          priority=Priority.METADATA, on_reply=got)  # fmt: skip
    assert [r.op for r in worker.requests[-5:]] == [*ops, WOp.COUNT]
    worker.run_pending(max_jobs=4)  # the first step of each job, in arrival order
    assert worker.steps_run == rids
    worker.run_pending(max_jobs=1)  # the count, queued before the re-queued steps
    assert [r.rid for r in got.items] == [count]
    worker.run_pending()
    assert worker.steps_run == [*rids, *rids, *rids]  # two steps and the returning one each
    assert [r.rid for r in got.items] == [count, *rids]
    assert [r.value for r in got.items[1:]] == [("done", rid) for rid in rids]
    assert sorted(p.rid for p in progress) == sorted(rids * 2)
    assert sorted(closed_rids) == sorted(rids)
    # a restart while an export and an overview run: answered, never sent again
    closed_rids.clear()
    export = _scan(worker, wide, got, op=WOp.EXPORT)
    overview = _scan(worker, wide, got, op=WOp.IMAGE_OVERVIEW)
    worker.run_pending(max_jobs=1)
    worker.restart()
    assert [(r.rid, r.error) for r in got.items[-2:]] == [
        (export, WORKER_RESTARTED), (overview, WORKER_RESTARTED),
    ]  # fmt: skip
    assert closed_rids == [export]  # the started generator closed; the queued one never ran
    assert worker.run_pending() == 0


@pytestmark_gui
def test_fake_worker_unavailable_fails_step_jobs(worker: FakeWorker, wide: Path) -> None:
    closed_rids.clear()
    worker.set_step_job(WOp.SCAN, toy_steps(3))
    got = Replies()
    live = _scan(worker, wide, got)
    worker.run_pending(max_jobs=1)
    worker.state = "unavailable"
    assert [(r.rid, r.error) for r in got.items] == [(live, WORKER_UNAVAILABLE)]
    assert closed_rids == [live]
    later = _scan(worker, wide, got)
    worker.run_pending()
    assert got.last.rid == later
    assert got.last.error == WORKER_UNAVAILABLE
    assert worker.pid is None


# ---------------------------------------------------------------------------------- Milestone 5b
def _plain_tree(value: object, *, depth: int = 0) -> None:
    """Rule 74: a search record holds only ``str``, ``int``, ``float``, ``bool``, tuples,
    ``None`` and nested search records (frozen dataclasses of those)."""
    assert depth < 8, "too deep"
    if value is None or type(value) in (str, int, float, bool):
        return
    if type(value) is tuple:
        for item in cast("tuple[object, ...]", value):
            _plain_tree(item, depth=depth + 1)
        return
    assert dataclasses.is_dataclass(value), type(value)
    assert not isinstance(value, type), value
    for f in dataclasses.fields(value):
        _plain_tree(getattr(value, f.name), depth=depth + 1)


def test_m5b_search_is_a_step_job() -> None:
    """Contract 4.2.8: ``SEARCH`` is a job and a resumable step job (never sent again to a new
    process: ``WORKER_RESTARTED``), never a control operation."""
    assert WOp.SEARCH.value == "search"
    assert WOp("search") is WOp.SEARCH
    assert WOp.SEARCH in JOB_OPS
    assert WOp.SEARCH in STEP_OPS
    assert WOp.SEARCH not in CONTROL_OPS
    assert str(WOp.SEARCH) == "search"


def test_search_requests_progress_and_replies_pickle_as_plain_records() -> None:
    """The real records of 4.2.1 cross the pipe: a ``SearchSpec`` in ``WRequest.spec``, a
    ``SearchPart`` in ``WProgress.value``, a ``SearchDone`` in ``WReply.value``, each equal
    after the round trip, plain by the payload rule and by rule 74 (only str, int, float,
    bool, tuples and None): unicode, undecodable (surrogate-escaped) and very long names
    included."""
    from tinyh5.services.search_types import (
        SearchDone,
        SearchFailed,
        SearchHit,
        SearchPart,
        SearchSpec,
    )

    odd = b"caf\xe9".decode("utf-8", "surrogateescape")
    long = "n" * 5_000
    hits = (
        SearchHit("/données/温度", int(Kind.DATASET), "name"),
        SearchHit(f"/raw/{odd}", int(Kind.GROUP), "path"),
        SearchHit("/cycle/self", int(Kind.GROUP), "name", "cycle"),
        SearchHit(f"/{long}", int(Kind.SOFT), "attr_value", "units=m/s"),
    )
    spec = SearchSpec(2**40 + 1, "*temp?[0-9]", True, True)
    part = SearchPart(spec.search_id, hits, 21_096, 1_028, 20_069, 3, "…" + "/l" * 512)
    done = SearchDone(
        spec.search_id,
        hits[:2],
        2**33,
        2**31,
        2**32,
        101,
        (("/bad", "Part of this file is damaged."), (f"…{long[-1023:]}", "unreadable")),
        "results",
        1234.5,
    )
    failed = SearchFailed(spec.search_id, plain_error("WorkerRestarted", "restarted"))
    request = WRequest(1, WOp.SEARCH, "/x/données.h5", (1, 2, 3, 4), spec=spec,
                       priority=int(Priority.METADATA))  # fmt: skip
    progress = WProgress(rid=1, value=part, worker_used=17 * MiB, files_open=1)
    reply = WReply(1, True, done, worker_used=3 * MiB, elapsed_ms=12.5)
    clone_request = _roundtrip(request)
    assert clone_request == request
    clone_progress = _roundtrip(progress)
    assert isinstance(clone_progress, WProgress)
    assert (clone_progress.rid, clone_progress.value) == (1, part)
    clone_reply = _roundtrip(reply)
    assert isinstance(clone_reply, WReply)  # replies compare by identity: compare the fields
    assert (clone_reply.ok, clone_reply.value, clone_reply.elapsed_ms) == (True, done, 12.5)
    for message in (request, progress, reply):
        assert_plain(message, max_items=None)
    for record in (spec, part, done):
        _plain_tree(record)
        assert _roundtrip(record) == record
    clone = _roundtrip(failed)
    assert clone == failed
    assert_plain(failed, max_items=None)
    hit = _roundtrip(hits[1])
    assert isinstance(hit, SearchHit)
    assert hit.path == hits[1].path  # the surrogate escape survives the pipe


def _waiting_probe(
    seen: list[tuple[bool, bool, bool]], hooks: Sequence[Callable[[], None]]
) -> StepHandler:
    """A step handler that runs ``hooks[k]`` inside its step ``k`` (submitting and cancelling
    other requests while it runs), then records ``(better_waiting(), better_waiting(METADATA +
    1), others_waiting())``."""

    def handler(request: WRequest, job: StepJob) -> Generator[object, None, object]:
        for hook in hooks:
            job.check()
            hook()
            seen.append(
                (
                    job.better_waiting(),
                    job.better_waiting(int(Priority.METADATA) + 1),
                    job.others_waiting(),
                )
            )
            yield None
        return request.rid

    return handler


@pytestmark_gui
def test_fake_step_jobs_ask_who_waits_as_the_child_does(worker: FakeWorker, wide: Path) -> None:
    """``StepJob.better_waiting`` / ``others_waiting`` (the fake's ``WorkerLoop`` counterparts,
    3.7), asked inside a METADATA step job's steps: the job itself never counts, nor does a
    request cancelled during the step, with or without ``keep_reply`` (one is dropped, the other
    answered next, neither runs); a live METADATA request is "other" only, a live VISIBLE one is
    better; once the job is cancelled both answer True (its step should end)."""
    seen: list[tuple[bool, bool, bool]] = []
    got = Replies()
    rids: dict[str, int] = {}

    def count(name: str, priority: Priority) -> None:
        rids[name] = worker.submit(WOp.COUNT, file_path=str(wide), file_key=(0, 0, 0, 0),
                                   group="/wide", priority=priority, on_reply=got)  # fmt: skip

    def cancelled_ones() -> None:
        count("dropped", Priority.VISIBLE)
        count("kept", Priority.VISIBLE)
        worker.cancel(rids["dropped"])
        worker.cancel(rids["kept"], keep_reply=True)

    def cancel_self() -> None:
        worker.cancel(rids["search"])

    hooks: list[Callable[[], None]] = [
        cancelled_ones,
        functools.partial(count, "other", Priority.METADATA),
        functools.partial(count, "better", Priority.VISIBLE),
        cancel_self,
    ]
    worker.set_step_job(WOp.SEARCH, _waiting_probe(seen, hooks))
    rids["search"] = worker.submit(WOp.SEARCH, file_path=str(wide), file_key=(0, 0, 0, 0),
                                   priority=Priority.METADATA, on_reply=got)  # fmt: skip
    worker.run_pending(max_jobs=1)  # step 0
    assert seen == [(False, False, False)]
    worker.run_pending(max_jobs=1)  # the kept cancel's answer comes before the next step
    assert [(r.rid, r.error) for r in got.items] == [(rids["kept"], STEP_CANCELLED)]
    worker.run_pending(max_jobs=1)  # step 1: a METADATA count arrives during it
    assert seen[-1] == (False, True, True)
    worker.run_pending(max_jobs=1)  # the count (queued before the re-queued search)
    assert got.last.rid == rids["other"]
    worker.run_pending(max_jobs=1)  # step 2: a VISIBLE count arrives during it
    assert seen[-1] == (True, True, True)
    worker.run_pending(max_jobs=1)  # the VISIBLE count runs before the next step
    assert got.last.rid == rids["better"]
    worker.run_pending(max_jobs=1)  # step 3 cancels the job itself: both answer True
    assert seen[-1] == (True, True, True)
    assert worker.run_pending() == 0
    assert rids["search"] not in [r.rid for r in got.items]  # a plain cancel drops its reply
    assert rids["dropped"] not in [r.rid for r in got.items]

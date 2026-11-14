"""The worker's job loop (``services.worker_main.WorkerLoop``) run in this process on fixtures.

The loop talks to an in-memory connection that pickles every message both ways, as the pipe
does, so every request and reply here also proves it crosses the process boundary. The real
child process is exercised by ``test_worker_client.py``.

The grid's jobs (M3 contract 3.5, 8.1.2): CONVENTIONS on zoo's CF time datasets and big_table's
``ts_units`` (equal to ``FakeWorker``'s values, edge values, budget refusals, a changed file),
LOCATE_ADDRS equal to ``core.refs.locate_addresses`` and cancelled within one 10,000-link check
on the ci ``/wide`` file, READ_CELL of ``long_text``'s 1 MiB value clipped at 1,000,000
characters, cells equal to ``FakeWorker``'s, errors, a raised chunk cache released after the
read, the child Slicer's lifetime; PING's ``env_malloc`` and ``child_hook``, and the start hook.
"""

from __future__ import annotations

import collections
import contextlib
import errno
import logging
import multiprocessing
import os
import pickle
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles as orc
from tests.fakes import worker as fake_worker
from tests.services.plain import assert_plain
from tinyh5.core import decimate as dm
from tinyh5.core.budget import (
    DECODED_STRINGS,
    HDF5_CACHES,
    MIN_TOTAL,
    READ_SCRATCH,
    WORKER,
    MemoryBudget,
)
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import ObjectNotFoundError
from tinyh5.core.filehandle import FileKey, LocalH5File
from tinyh5.core.nodeinfo import child_entries, inspect_node, storage_size
from tinyh5.core.pyramidfile import PyramidReader
from tinyh5.core.refs import locate_addresses
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import grid_jobs
from tinyh5.services.badges import BadgeRows, compute_badges
from tinyh5.services.describe import PREVIEW_CHARS
from tinyh5.services.io_context import ATTR_TEXT_MAX
from tinyh5.services.page_cost import WORKER_PAGE_SIZE
from tinyh5.services.plot_axes import agg_dtype_for, axis_for, numeric_block, to_coords
from tinyh5.services.plot_cache import CacheKey, PlotCache
from tinyh5.services.plot_types import (
    ColumnRef,
    RangeSpec,
    ScanPartial,
    ScanResult,
    ScanSpec,
    ViewResult,
)
from tinyh5.services.requests import Priority
from tinyh5.services.runtime import MALLOC_LARGE_CACHE_ENV
from tinyh5.services.types import Kind
from tinyh5.services.worker_main import (
    CANCELLED,
    CHILD_HOOK_ENV,
    CONVENTION_TEXT_MAX,
    CONVENTION_TOO_LONG,
    CONVENTION_VALUE_LIMIT,
    LOCATE_ADDRS_MAX,
    MAX_PAGE_COUNT,
    NO_KEY,
    WORKER_IDLE_CLOSE_S,
    WorkerLoop,
    convention_text,
    dataset_columns,
    keys_match,
    run_child_hook,
    series_origin,
    worker_main,
)
from tinyh5.services.worker_protocol import WOp, WProgress, WReply, WRequest

WIDE_LINKS = 20_004  # /wide of the ci wide_group.h5


class FakeConn:
    """The child's end of the pipe, in memory. ``poll_hook(n)`` runs at the n-th ``poll`` (from
    1), so a test can make a message arrive in the middle of a job."""

    def __init__(self) -> None:
        self.inbox: collections.deque[bytes] = collections.deque()
        self.replies: list[WReply] = []
        #: The step jobs' ``WProgress`` messages, in order (M4 contract 3.7).
        self.progress: list[WProgress] = []
        #: Every message sent, replies and progress, in order.
        self.sent: list[WReply | WProgress] = []
        self.polls = 0
        self.poll_hook: Callable[[int], None] | None = None
        self.eof = False

    def put(self, request: WRequest) -> None:
        self.inbox.append(pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL))

    def poll(self, timeout: float | None = 0.0) -> bool:
        del timeout  # in memory: never waits
        self.polls += 1
        if self.poll_hook is not None:
            self.poll_hook(self.polls)
        return bool(self.inbox) or self.eof

    def recv(self) -> Any:
        if not self.inbox:
            raise EOFError
        return pickle.loads(self.inbox.popleft())  # noqa: S301  (our own messages)

    def send(self, obj: Any) -> None:
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        message = pickle.loads(data)  # noqa: S301
        assert isinstance(message, (WReply, WProgress))
        assert_plain(message, max_items=None)
        self.sent.append(message)
        if isinstance(message, WProgress):
            self.progress.append(message)
        else:
            self.replies.append(message)

    def take(self) -> list[WReply]:
        out, self.replies = self.replies, []
        return out


class Slot:
    """The shared cancel slot; ``values`` (if set) are returned by successive reads."""

    def __init__(self) -> None:
        self._value = 0
        self.reads = 0
        self.values: list[int] | None = None

    @property
    def value(self) -> int:
        self.reads += 1
        if self.values:
            return self.values.pop(0)
        return self._value

    @value.setter
    def value(self, v: int) -> None:
        self._value = v


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Harness:
    def __init__(self, budget_total: int = 256 * MiB) -> None:
        self.conn = FakeConn()
        self.slot = Slot()
        self.clock = Clock()
        self.budget = MemoryBudget(budget_total)
        self.loop = WorkerLoop(self.conn, self.slot, self.budget, clock=self.clock)
        self._rid = 0

    def request(self, op: WOp, path: Path | str = "", **kw: Any) -> WRequest:
        self._rid += 1
        req = WRequest(self._rid, op, str(path), **kw)
        self.conn.put(req)
        return req

    def run_all(self) -> list[WReply]:
        self.loop.drain(0.0)
        while self.loop.run_next():
            self.loop.drain(0.0)
        return self.conn.take()


def _key(path: Path) -> tuple[int, int, int, int]:
    key = FileKey.from_path(path)
    return (key.size, key.mtime_ns, key.inode, key.dev)


def _value(reply: WReply) -> Any:
    assert reply.ok, reply.error
    return reply.value


@pytest.fixture
def wide(fixtures: FixtureStore) -> Path:
    return fixtures.path("wide_group", "wide_group.h5")


@pytest.fixture
def zoo(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def harness() -> Iterator[Harness]:
    h = Harness()
    yield h
    h.loop.close_all()


# ---------------------------------------------------------------------------------- jobs
def test_count_page_locate_on_wide(harness: Harness, wide: Path) -> None:
    key = _key(wide)
    harness.request(WOp.COUNT, wide, file_key=key, group="/wide")
    harness.request(WOp.PAGE, wide, file_key=key, group="/wide", start=15_000, count=10_000)
    harness.request(WOp.PAGE, wide, file_key=key, group="/wide", start=0, count=0)
    harness.request(WOp.PAGE, wide, file_key=key, group="/wide", start=WIDE_LINKS, count=10)
    harness.request(WOp.LOCATE, wide, file_key=key, group="/wide", name="c0012345")
    harness.request(WOp.LOCATE, wide, file_key=key, group="/wide", name="absent")
    count, deep, first, past, found, absent = harness.run_all()
    assert _value(count) == WIDE_LINKS
    names, kinds, addrs, index_type, exhausted, nbytes = _value(deep)
    assert len(names) == WIDE_LINKS - 15_000
    assert names[0] == "c0015000"
    assert names[-1] == "日本語"  # name order: the 4 non-"c" names sort last
    assert exhausted
    assert index_type == "name"
    assert set(kinds) == {int(Kind.DATASET)}
    assert len(addrs) == len(names)
    assert addrs.typecode == "q"
    assert min(addrs) > 0
    assert nbytes > 57 * len(names)  # names alone: 57 B per 8-character name [C5]
    names0, _, _, _, exhausted0, _ = _value(first)
    assert len(names0) == WORKER_PAGE_SIZE  # count 0: one worker page
    assert names0[:2] == ["c0000000", "c0000001"]
    assert not exhausted0
    past_names, _, _, _, past_exhausted, past_nbytes = _value(past)
    assert past_names == []
    assert past_exhausted
    assert past_nbytes == 0
    assert _value(found) == 12_345
    assert _value(absent) is None
    for reply in (count, deep, found):
        assert reply.worker_used > 0  # the handle's metadata reservation
        assert reply.elapsed_ms >= 0


def test_page_count_is_bounded(harness: Harness, wide: Path) -> None:
    harness.request(WOp.PAGE, wide, group="/wide", count=MAX_PAGE_COUNT * 10)
    (reply,) = harness.run_all()
    names = _value(reply)[0]
    assert len(names) == WIDE_LINKS  # fewer than the bound: all of them
    assert MAX_PAGE_COUNT >= 100_000


def test_storage_size_and_badges_on_zoo(harness: Harness, zoo: Path) -> None:
    key = _key(zoo)
    harness.request(WOp.STORAGE_SIZE, zoo, file_key=key, group="/layouts/chunked_all_builtin")
    rows = (
        (0, "soft", int(Kind.SOFT)),
        (1, "soft_broken", int(Kind.SOFT)),
        (2, "external", int(Kind.EXTERNAL)),
        (3, "hard", int(Kind.DATASET)),
        (4, "soft_to_group", int(Kind.SOFT)),
        (5, "external_missing", int(Kind.EXTERNAL)),
    )
    harness.request(WOp.BADGES, zoo, file_key=key, group="/links", rows=rows)
    size, badges = harness.run_all()
    with LocalH5File(zoo, MemoryBudget(256 * MiB)) as handle:
        handle.open()
        expected_size = storage_size(handle, "/layouts/chunked_all_builtin")
        assert inspect_node(handle, "/layouts/chunked_all_builtin").storage_bytes == expected_size
        expected = BadgeRows()
        compute_badges(handle, "/links", rows, expected, check=lambda: None)
    assert _value(size) == expected_size > 0
    got_rows, texts, sizes, kinds, counts, errors, pending = _value(badges)
    assert (got_rows, texts, sizes, kinds, counts, pending) == (
        expected.rows,
        expected.badges,
        expected.sizes,
        bytes(expected.kinds),
        expected.counts,
        expected.size_pending,
    )
    assert set(errors) == set(expected.errors)
    assert got_rows == [0, 1, 2, 3, 4, 5]
    assert kinds[1] == Kind.BROKEN
    assert kinds[2] == Kind.EXTERNAL
    assert kinds[5] == Kind.EXTERNAL  # never resolved: a missing target costs nothing
    assert texts[2].startswith("→ ")
    assert "zoo_external.h5" in texts[2]
    assert kinds[3] == Kind.DATASET
    assert sizes[3] >= 0


def test_read_attr_formats_with_the_attribute_type(harness: Harness, zoo: Path) -> None:
    key = _key(zoo)
    harness.request(WOp.READ_ATTR, zoo, file_key=key, group="/attrs/on_group", name="enum")
    harness.request(WOp.READ_ATTR, zoo, file_key=key, group="/attrs/on_group", name="vlen_utf8")
    harness.request(WOp.READ_ATTR, zoo, file_key=key, group="/attrs/on_group", name="nope")
    enum, vlen, missing = harness.run_all()
    assert _value(enum) == ("BLUE", False)  # the enum label, from the attribute's DtypeInfo
    text, clipped = _value(vlen)
    assert "héllo wörld 🚀" in text
    assert not clipped
    assert not missing.ok
    assert missing.error is not None
    assert missing.error.kind == "ObjectNotFoundError"
    assert harness.budget.used("decoded_strings") == 0  # the value's lease is released


def _vlen_attr_file(path: Path, n: int) -> Path:
    with h5py.File(path, "w", libver="latest") as f:  # dense attribute storage: > 64 KiB
        g = f.create_group("g")
        values = np.array([f"s{i}" for i in range(n)], dtype=object)
        g.attrs.create("vlen", values, dtype=h5py.string_dtype())
    return path


def test_read_attr_large_vlen_is_clipped(tmp_path: Path) -> None:
    path = _vlen_attr_file(tmp_path / "vlen.h5", 200_000)
    h = Harness()
    try:
        h.request(WOp.READ_ATTR, path, group="/g", name="vlen")
        (reply,) = h.run_all()
        text, clipped = _value(reply)
        assert clipped
        assert len(text) == ATTR_TEXT_MAX + 1
        assert text.endswith("…")
        assert h.budget.used("decoded_strings") == 0
    finally:
        h.loop.close_all()


def test_read_attr_budget_refusal_and_temporary_raise(tmp_path: Path) -> None:
    path = _vlen_attr_file(tmp_path / "vlen.h5", 200_000)
    h = Harness(budget_total=MIN_TOTAL * 16)  # far less than 200,000 Python strings take
    try:
        h.request(WOp.READ_ATTR, path, group="/g", name="vlen")
        (refused,) = h.run_all()
        assert not refused.ok
        assert refused.error is not None
        assert refused.error.kind == "BudgetExceededError"
        needed, available = refused.error.get("needed"), refused.error.get("available")
        assert isinstance(needed, int)
        assert isinstance(available, int)
        assert needed > available
        h.request(WOp.READ_ATTR, path, group="/g", name="vlen", value=64 * MiB)
        (granted,) = h.run_all()
        assert _value(granted)[1]  # clipped text
        assert h.budget.used("decoded_strings") == 0
    finally:
        h.loop.close_all()


def test_attr_previews_format_only_variable_length_values(tmp_path: Path) -> None:
    """ATTR_PREVIEWS: one ``(name, preview, truncated, error)`` per attribute whose type holds
    variable-length data (what the I/O thread's listing leaves unread); fixed-size and empty
    ones are left out. A value above the listing's limit is read here, measured and dropped."""
    path = tmp_path / "previews.h5"
    with h5py.File(path, "w", libver="latest") as f:  # dense attribute storage: > 64 KiB
        g = f.create_group("g")
        g.attrs["short"] = "hello"
        g.attrs["long_text"] = "x" * 1_000
        g.attrs["huge"] = "v" * (2 * MiB)
        g.attrs["fixed"] = np.int32(7)
        vlen_ints = np.empty(1, dtype=h5py.vlen_dtype("i4"))
        vlen_ints[0] = np.arange(3, dtype="i4")
        g.attrs.create("vlen_ints", vlen_ints)
        g.attrs["empty"] = h5py.Empty("i4")
    h = Harness()
    try:
        h.request(WOp.ATTR_PREVIEWS, path, group="/g")
        (reply,) = h.run_all()
        rows = {
            name: (preview, truncated, error) for name, preview, truncated, error in _value(reply)
        }
        assert set(rows) == {"short", "long_text", "huge", "vlen_ints"}
        assert rows["short"] == ("hello", False, None)
        preview, truncated, error = rows["long_text"]
        assert truncated
        assert error is None
        assert preview.endswith("…")
        assert len(preview) == PREVIEW_CHARS + 1
        assert rows["huge"] == ("", True, None)
        assert rows["vlen_ints"][1:] == (False, None)
        assert "0" in rows["vlen_ints"][0]
        assert h.budget.used("decoded_strings") == 0
    finally:
        h.loop.close_all()


def test_ping_reports_no_qt(harness: Harness) -> None:
    harness.request(WOp.PING)
    (reply,) = harness.run_all()
    info = _value(reply)
    assert info["pid"] > 0
    assert info["budget_total"] == harness.budget.total
    assert isinstance(info["pyside6"], bool)  # in this test process it may well be loaded
    assert isinstance(info["qt_modules"], list)


def test_errors_become_plain_records(harness: Harness, wide: Path, tmp_path: Path) -> None:
    harness.request(WOp.COUNT, wide, group="/no/such")
    harness.request(WOp.COUNT, tmp_path / "missing.h5", group="/")
    harness.request(WOp.STORAGE_SIZE, wide, group="/wide")  # a group: not a dataset
    not_found, missing_file, not_dataset = harness.run_all()
    assert not_found.error is not None
    assert not_found.error.kind == "ObjectNotFoundError"
    assert not_found.error.object_path == "/no/such"
    assert not not_found.error.internal
    assert missing_file.error is not None
    assert missing_file.error.kind == "FileOpenError"
    assert not_dataset.error is not None
    assert not_dataset.error.kind == "NotADatasetError"
    assert len(harness.loop.open_files()) == 1  # wide; the missing file is not kept


def test_names_that_are_not_utf8(harness: Harness, tmp_path: Path) -> None:
    """A link name with undecodable bytes travels as a surrogate-escaped str both ways."""
    path = tmp_path / "bytes.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g")
        g.create_group(b"bad\xff")
        g.create_group("ok")
    harness.request(WOp.PAGE, path, group="/g", count=10)
    (page,) = harness.run_all()
    names = _value(page)[0]
    bad = next(n for n in names if n.startswith("bad"))
    assert bad == "bad\udcff"
    harness.request(WOp.LOCATE, path, group="/g", name=bad)
    harness.request(WOp.BADGES, path, group="/g", rows=((0, bad, int(Kind.GROUP)),))
    found, badges = harness.run_all()
    assert _value(found) == names.index(bad)
    rows, texts, _, kinds, _, errors, _ = _value(badges)
    assert rows == [0]
    assert errors == {}
    assert kinds[0] == Kind.GROUP
    assert texts[0] == "group"  # name-indexed: its count is not computed with the badge


def test_unicode_path(harness: Harness, wide: Path, tmp_path: Path) -> None:
    folder = tmp_path / "a folder with spaces"
    folder.mkdir()
    copy = folder / "données é 数据.h5"
    shutil.copyfile(wide, copy)
    harness.request(WOp.COUNT, copy, file_key=_key(copy), group="/wide")
    (reply,) = harness.run_all()
    assert _value(reply) == WIDE_LINKS


# ---------------------------------------------------------------------------------- order
def test_locate_submitted_after_20_counts_runs_next(harness: Harness, wide: Path) -> None:
    key = _key(wide)
    counts = [
        harness.request(WOp.COUNT, wide, file_key=key, group="/wide", priority=Priority.METADATA)
        for _ in range(20)
    ]
    locate = harness.request(
        WOp.LOCATE, wide, file_key=key, group="/wide", name="c0000007", priority=Priority.VISIBLE
    )
    harness.loop.drain(0.0)
    assert harness.loop.pending()[0].rid == locate.rid
    assert harness.loop.run_next()
    (first,) = harness.conn.take()
    assert first.rid == locate.rid
    assert first.value == 7
    rest = harness.run_all()
    assert [r.rid for r in rest] == [r.rid for r in counts]  # then FIFO by rid


# ---------------------------------------------------------------------------------- cancel
def test_cancel_slot_stops_locate_within_one_check(harness: Harness, wide: Path) -> None:
    """The walk asks before it starts (slot empty) and at link 10,000 (slot names the job)."""
    req = harness.request(WOp.LOCATE, wide, group="/wide", name="c0019999")
    harness.loop.drain(0.0)
    harness.slot.values = [0, req.rid]
    reads_before = harness.slot.reads
    assert harness.loop.run_next()
    (reply,) = harness.conn.take()
    assert reply.rid == req.rid
    assert not reply.ok
    assert reply.error == CANCELLED
    assert harness.slot.reads - reads_before == 2  # stopped at the first 10,000-link check


def test_cancel_message_during_a_walk_stops_it(harness: Harness, wide: Path) -> None:
    """A CANCEL that arrives while the job runs is read at the walk's next check, even when
    the shared slot names another job (a later cancel overwrote it)."""
    req = harness.request(WOp.PAGE, wide, group="/wide", start=0, count=20_000)
    harness.loop.drain(0.0)
    harness.slot.value = 999  # another rid
    conn = harness.conn
    polls_at_start = conn.polls

    def inject(n: int) -> None:
        if n == polls_at_start + 2:  # during the walk (the loop polled once before starting)
            conn.put(WRequest(req.rid, WOp.CANCEL))

    conn.poll_hook = inject
    assert harness.loop.run_next()
    (reply,) = conn.take()
    assert reply.error == CANCELLED


def test_cancelled_queued_job_never_runs(harness: Harness, wide: Path) -> None:
    first = harness.request(WOp.COUNT, wide, group="/wide")
    second = harness.request(WOp.COUNT, wide, group="/wide")
    harness.conn.put(WRequest(first.rid, WOp.CANCEL))
    replies = harness.run_all()
    assert [(r.rid, r.ok) for r in replies] == [(first.rid, False), (second.rid, True)]
    assert replies[0].error == CANCELLED


def test_cancel_before_request_is_remembered(harness: Harness, wide: Path) -> None:
    harness.conn.put(WRequest(41, WOp.CANCEL))
    harness.loop.drain(0.0)
    harness.conn.put(WRequest(41, WOp.COUNT, str(wide), group="/wide"))
    (reply,) = harness.run_all()
    assert reply.rid == 41
    assert reply.error == CANCELLED


def test_cancelled_badges_batch(harness: Harness, zoo: Path) -> None:
    rows = tuple((i, "soft", int(Kind.SOFT)) for i in range(5))
    req = harness.request(WOp.BADGES, zoo, group="/links", rows=rows)
    harness.loop.drain(0.0)
    harness.slot.value = req.rid
    harness.loop.run_next()
    (reply,) = harness.conn.take()
    assert reply.error == CANCELLED


# ---------------------------------------------------------------------------------- files
def test_file_key_mismatch(harness: Harness, wide: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy.h5"
    shutil.copyfile(wide, copy)
    size, mtime_ns, inode, dev = _key(copy)
    stale = (size + 1, mtime_ns - 10, inode, dev)
    harness.request(WOp.COUNT, copy, file_key=stale, group="/wide")
    harness.request(WOp.COUNT, copy, file_key=stale, swmr=True, group="/wide")
    other = (size, mtime_ns, inode + 1, dev)
    harness.request(WOp.COUNT, copy, file_key=other, swmr=True, group="/wide")
    harness.request(WOp.COUNT, copy, file_key=NO_KEY, group="/wide")
    changed, swmr_ok, swmr_other, unchecked = harness.run_all()
    assert changed.error is not None
    assert changed.error.kind == "FileChangedError"
    assert _value(swmr_ok) == WIDE_LINKS  # SWMR: size and mtime may change
    assert swmr_other.error is not None
    assert swmr_other.error.kind == "FileChangedError"  # another inode: another file
    assert _value(unchecked) == WIDE_LINKS


def test_keys_match_rules(wide: Path) -> None:
    key = FileKey.from_path(wide)
    exact = (key.size, key.mtime_ns, key.inode, key.dev)
    assert keys_match(key, exact, swmr=False)
    assert keys_match(key, NO_KEY, swmr=False)
    assert not keys_match(key, (key.size + 1, key.mtime_ns, key.inode, key.dev), swmr=False)
    assert keys_match(key, (key.size + 1, key.mtime_ns + 5, key.inode, key.dev), swmr=True)
    assert not keys_match(key, (key.size, key.mtime_ns, key.inode, key.dev + 1), swmr=True)


def _groups_file(path: Path, n: int) -> None:
    with h5py.File(path, "w") as f:
        g = f.create_group("g")
        for i in range(n):
            g.create_group(f"c{i}")


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot replace a file another handle holds open"
)
def test_handle_reopened_when_the_ui_refreshed(harness: Harness, tmp_path: Path) -> None:
    """Another program replaced the file (written beside it, then renamed over it, as many
    writers save); the UI refreshed and sends the new key: the worker reopens."""
    path = tmp_path / "grows.h5"
    _groups_file(path, 1)
    old = _key(path)
    harness.request(WOp.COUNT, path, file_key=old, group="/g")
    assert _value(harness.run_all()[0]) == 1
    _groups_file(tmp_path / "next.h5", 6)
    (tmp_path / "next.h5").replace(path)
    new = _key(path)
    assert new != old
    harness.request(WOp.COUNT, path, file_key=new, group="/g")  # the UI refreshed
    harness.request(WOp.COUNT, path, file_key=old, group="/g")  # a request from before
    refreshed, stale = harness.run_all()
    assert _value(refreshed) == 6
    assert stale.error is not None
    assert stale.error.kind == "FileChangedError"
    assert len(harness.loop.open_files()) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot delete an open file")
def test_deleted_then_recreated_file(harness: Harness, wide: Path, tmp_path: Path) -> None:
    """A deleted file keeps answering through the open handle (POSIX keeps the inode; the UI's
    liveness check reports the deletion); once a new file has that path and the UI sends its
    key, the worker drops the stale handle and opens the new file."""
    copy = tmp_path / "gone.h5"
    shutil.copyfile(wide, copy)
    key = _key(copy)
    harness.request(WOp.COUNT, copy, file_key=key, group="/wide")
    assert _value(harness.run_all()[0]) == WIDE_LINKS
    copy.unlink()
    harness.request(WOp.COUNT, copy, file_key=key, group="/wide")
    assert _value(harness.run_all()[0]) == WIDE_LINKS
    _groups_file(copy, 3)
    harness.request(WOp.COUNT, copy, file_key=_key(copy), group="/g")
    assert _value(harness.run_all()[0]) == 3
    assert len(harness.loop.open_files()) == 1


def test_idle_close_returns_memory(harness: Harness, wide: Path) -> None:
    harness.request(WOp.COUNT, wide, group="/wide")
    (reply,) = harness.run_all()
    assert reply.worker_used == harness.budget.used() > 0
    assert len(harness.loop.open_files()) == 1
    harness.clock.now += WORKER_IDLE_CLOSE_S - 1
    assert harness.loop.close_idle() == 0
    harness.clock.now += 1
    assert harness.loop.close_idle() == 1
    assert harness.loop.open_files() == []
    assert harness.budget.used() == 0
    (usage,) = harness.conn.take()
    assert usage.rid == 0  # a usage update, not a job reply
    assert usage.worker_used == 0


def test_close_file_now_and_deferred_during_a_job(harness: Harness, wide: Path) -> None:
    harness.request(WOp.COUNT, wide, group="/wide")
    harness.run_all()
    harness.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(wide)))
    harness.loop.drain(0.0)
    assert harness.loop.open_files() == []
    (usage,) = harness.conn.take()
    assert (usage.rid, usage.worker_used) == (0, 0)

    req = harness.request(WOp.PAGE, wide, group="/wide", start=0, count=20_000)
    harness.loop.drain(0.0)
    conn = harness.conn
    start = conn.polls

    def inject(n: int) -> None:
        if n == start + 2:
            conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(wide)))

    conn.poll_hook = inject
    assert harness.loop.run_next()
    (reply,) = conn.take()
    assert reply.rid == req.rid
    assert len(_value(reply)[0]) == 20_000  # the job finished on its handle
    assert harness.loop.open_files() == []  # closed right after it
    assert reply.worker_used == 0


def test_reply_usage_includes_what_the_job_cached(harness: Harness, wide: Path) -> None:
    """A page loads metadata (B-tree nodes, the group's local heap) into the cache; the reply's
    ``worker_used`` is measured after the job, not left at what the job started with."""
    harness.request(WOp.COUNT, wide, group="/wide")
    harness.request(WOp.PAGE, wide, group="/wide", start=15_000, count=10_000)
    count, page = harness.run_all()
    assert _value(count) == WIDE_LINKS
    assert len(_value(page)[0]) == WIDE_LINKS - 15_000
    (path,) = harness.loop.open_files()
    harness.loop._files[path].handle.metadata_cache_status()  # measures the cache now
    assert page.worker_used == harness.budget.used()


def test_running_slot_names_the_running_job(wide: Path) -> None:
    """The loop writes the rid of the job it runs into the running slot (0 while idle), which
    the client reads to tell a running cancelled job from one waiting behind another."""
    harness = Harness()
    running = Slot()
    loop = WorkerLoop(harness.conn, harness.slot, harness.budget, running_rid=running)
    seen: list[int] = []
    harness.conn.poll_hook = lambda _n: seen.append(running.value)
    req = harness.request(WOp.PAGE, wide, group="/wide", start=0, count=5_000)
    loop.drain(0.0)
    assert running.value == 0
    try:
        assert loop.run_next()
    finally:
        loop.close_all()
    assert req.rid in seen  # the page polls the pipe every 1,000 links
    assert running.value == 0
    (reply,) = harness.conn.take()
    assert len(_value(reply)[0]) == 5_000


def test_set_budget(harness: Harness) -> None:
    harness.conn.put(WRequest(0, WOp.SET_BUDGET, value=64 * MiB))
    harness.loop.drain(0.0)
    assert harness.budget.total == 64 * MiB
    harness.conn.put(WRequest(0, WOp.SET_BUDGET, value=5))
    harness.loop.drain(0.0)
    assert harness.budget.total == MIN_TOTAL


# ---------------------------------------------------------------------------------- loop
def test_run_ends_on_shutdown_and_closes_nothing_twice(harness: Harness, wide: Path) -> None:
    harness.request(WOp.COUNT, wide, group="/wide")
    harness.conn.put(WRequest(0, WOp.SHUTDOWN))
    harness.loop.run()
    assert harness.loop.stopped
    assert not harness.loop.parent_gone
    # SHUTDOWN was read in the same drain as the job, which therefore never ran
    assert harness.conn.take() == []
    harness.loop.close_all()
    harness.loop.close_all()


def test_run_ends_on_eof(harness: Harness, wide: Path) -> None:
    harness.request(WOp.COUNT, wide, group="/wide")
    harness.conn.eof = True  # the parent is gone once the queue is read
    harness.loop.run()
    assert harness.loop.stopped
    assert harness.loop.parent_gone


def test_send_failure_stops_the_loop(harness: Harness, wide: Path) -> None:
    def broken(obj: Any) -> None:
        raise BrokenPipeError

    harness.conn.send = broken  # type: ignore[method-assign]
    harness.request(WOp.COUNT, wide, group="/wide")
    harness.run_all()
    assert harness.loop.stopped
    assert harness.loop.parent_gone


def test_unknown_message_is_ignored(harness: Harness, caplog: pytest.LogCaptureFixture) -> None:
    harness.conn.inbox.append(pickle.dumps(("not", "a", "request")))
    with caplog.at_level(logging.WARNING, logger="tinyh5.services.worker_main"):
        harness.loop.drain(0.0)
    assert "not a WRequest" in caplog.text
    assert not harness.loop.stopped
    harness.request(WOp.PING)
    assert _value(harness.run_all()[0])["pid"] > 0


# ------------------------------------------------------------------ M3 jobs (contract 3.5)
def _addresses(handle: LocalH5File, group: str) -> dict[str, int]:
    """``{path: object address}`` of the hard links in ``group`` (the tree's addresses)."""
    entries = child_entries(handle, group, 0, 10_000)
    return {
        f"{group.rstrip('/')}/{name}": int(addr)
        for name, addr in zip(entries.names, entries.addrs, strict=True)
        if addr > 0
    }


def test_conventions_match_the_fake_worker_and_the_files(
    harness: Harness, zoo: Path, fixtures: FixtureStore
) -> None:
    """CONVENTIONS: ``(path, name, text, error)`` for every name on every path, in order;
    absent attributes and the root give ``None`` with no error, a missing object its message;
    the values equal ``FakeWorker``'s (W2-0) and the files' variable-length strings."""
    table = fixtures.path("big_table", "big_table.h5")
    paths = ("/dtypes/time_cf", "/netcdf/time", "/", "/no/such", "/dtypes/time_cf_days_noleap")
    names = ("units", "calendar", "absent")
    harness.request(WOp.CONVENTIONS, zoo, file_key=_key(zoo), paths=paths, names=names)
    harness.request(
        WOp.CONVENTIONS, table, file_key=_key(table), paths=("/table",), names=("ts_units",)
    )
    zoo_reply, table_reply = harness.run_all()
    values = _value(zoo_reply)
    assert [(p, n) for p, n, _, _ in values] == [(p, n) for p in paths for n in names]
    by_key = {(p, n): (text, error) for p, n, text, error in values}
    assert by_key["/dtypes/time_cf", "units"] == ("seconds since 1970-01-01 00:00:00", None)
    assert by_key["/dtypes/time_cf", "calendar"] == ("standard", None)
    assert by_key["/netcdf/time", "units"] == ("hours since 2000-01-01 00:00:00", None)
    assert by_key["/dtypes/time_cf_days_noleap", "calendar"] == ("noleap", None)
    assert by_key["/dtypes/time_cf", "absent"] == (None, None)
    assert by_key["/", "units"] == (None, None)
    assert by_key["/no/such", "units"] == (None, "Nothing exists at '/no/such' in this file.")
    assert _value(table_reply) == (
        ("/table", "ts_units", "nanoseconds since 1970-01-01T00:00:00Z", None),
    )
    budget = MemoryBudget(256 * MiB)
    with LocalH5File(zoo, budget) as handle:
        wanted = [(p, n) for p in paths for n in names]
        assert values == fake_worker.read_conventions(handle, budget, wanted)
    assert harness.budget.used(DECODED_STRINGS) == 0  # every value's lease released


def _convention_file(path: Path) -> Path:
    with h5py.File(path, "w") as f:
        d = f.create_dataset("d", data=np.arange(3))
        d.attrs["units"] = "x" * (CONVENTION_TEXT_MAX + 1)  # variable-length, too long
        d.attrs["calendar"] = "c" * CONVENTION_TEXT_MAX  # exactly at the limit
        d.attrs["kind"] = np.bytes_(b"datetime\x00\x00\x00")  # fixed-size, NUL-padded
        d.attrs["tz"] = h5py.Empty("S1")
        raw = b"tab\there \xff"  # not UTF-8
        d.attrs.create("value_type", raw, dtype=h5py.string_dtype("ascii"))
        d.attrs["missing_value"] = np.array([7.5])
        d.attrs["TITLE"] = np.array([b"one", b"two"])
        f["broken"] = h5py.SoftLink("/nowhere")
    return path


def test_conventions_edge_values(harness: Harness, tmp_path: Path) -> None:
    path = _convention_file(tmp_path / "conventions.h5")
    names = ("units", "calendar", "kind", "tz", "value_type", "missing_value", "TITLE")
    harness.request(WOp.CONVENTIONS, path, paths=("/d", "/broken"), names=names)
    (reply,) = harness.run_all()
    rows = {(p, n): (text, error) for p, n, text, error in _value(reply)}
    assert rows["/d", "units"] == (None, CONVENTION_TOO_LONG)
    assert rows["/d", "calendar"] == ("c" * CONVENTION_TEXT_MAX, None)
    assert rows["/d", "kind"] == ("datetime", None)  # trailing NULs dropped
    assert rows["/d", "tz"] == (None, None)  # empty: no value to interpret
    assert rows["/d", "value_type"] == ("tab\\there \\xff", None)  # escaped, one line
    assert rows["/d", "missing_value"] == ("7.5", None)  # a one-element array: its element
    assert rows["/d", "TITLE"][1] is None
    assert "one" in str(rows["/d", "TITLE"][0])
    for name in names:
        text, error = rows["/broken", name]
        assert text is None
        assert error is not None
        assert "/nowhere" in error or "broken" in error.lower()
    assert CONVENTION_TOO_LONG == "Attribute is longer than 4,096 characters"
    assert harness.budget.used(DECODED_STRINGS) == 0
    # FakeWorker gives the same values on the readable object, the empty attribute included.
    budget = MemoryBudget(256 * MiB)
    with LocalH5File(path, budget) as handle:
        fake = fake_worker.read_conventions(handle, budget, [("/d", n) for n in names])
    assert fake == tuple(("/d", n, *rows["/d", n]) for n in names)


def test_convention_text_reads_only_a_prefix() -> None:
    huge = b"y" * (64 * MiB)
    assert convention_text(huge) is None  # decided by the byte count alone
    assert convention_text("z" * (CONVENTION_TEXT_MAX + 1)) is None
    assert convention_text(np.array([b"days since 2000-01-01"])) == "days since 2000-01-01"
    assert convention_text(["standard"]) == "standard"
    assert convention_text(b"\xff\xfe") == "\\xff\\xfe"
    escapes = b"\x01" * (CONVENTION_TEXT_MAX // 4 + 1)  # each control byte becomes \x01
    assert convention_text(escapes) is None
    assert convention_text(np.arange(3)) == "[0, 1, 2]"


def test_conventions_budget_refusal_is_the_attributes_error(tmp_path: Path) -> None:
    """A value the child's budget cannot hold is that attribute's error, not the request's."""
    path = tmp_path / "big_attr.h5"
    with h5py.File(path, "w", libver="latest") as f:
        d = f.create_dataset("d", data=np.arange(3))
        d.attrs["units"] = np.array([f"s{i}" for i in range(200_000)], dtype=object)
        d.attrs["calendar"] = "standard"
    h = Harness(budget_total=MIN_TOTAL * 16)  # far less than 200,000 Python strings take
    try:
        h.request(WOp.CONVENTIONS, path, paths=("/d",), names=("units", "calendar"))
        (reply,) = h.run_all()
        (units, calendar) = _value(reply)
        assert units[2] is None
        assert units[3] is not None
        assert "memory" in units[3]
        assert calendar == ("/d", "calendar", "standard", None)
        assert h.budget.used(DECODED_STRINGS) == 0
    finally:
        h.loop.close_all()


def test_conventions_fail_whole_on_a_changed_file(harness: Harness, zoo: Path) -> None:
    size, mtime_ns, inode, dev = _key(zoo)
    harness.request(
        WOp.CONVENTIONS,
        zoo,
        file_key=(size + 1, mtime_ns, inode, dev),
        paths=("/netcdf/time",),
        names=("units",),
    )
    (reply,) = harness.run_all()
    assert reply.error is not None
    assert reply.error.kind == "FileChangedError"


def test_locate_addrs_equals_locate_addresses(harness: Harness, zoo: Path) -> None:
    """LOCATE_ADDRS: ``(address, path)`` of each address a hard link leads to, in request
    order and once each, as ``core.refs.locate_addresses`` finds them; unknown and negative
    addresses are absent; more than 4,096 addresses are refused."""
    budget = MemoryBudget(256 * MiB)
    with LocalH5File(zoo, budget) as handle:
        dtypes = _addresses(handle, "/dtypes")
        types = _addresses(handle, "/types")
        address = inspect_node(handle, "/").address
        assert address is not None
        root = address.addr
        wanted = [dtypes["/dtypes/int32"], types["/types/compound_t"], root, 1 << 40, -5]
        wanted += [dtypes["/dtypes/int32"], dtypes["/dtypes/obj_refs"]]
        direct = locate_addresses(handle, wanted)
    harness.request(WOp.LOCATE_ADDRS, zoo, file_key=_key(zoo), addrs=tuple(wanted))
    harness.request(WOp.LOCATE_ADDRS, zoo, addrs=tuple(range(1, LOCATE_ADDRS_MAX + 2)))
    harness.request(WOp.LOCATE_ADDRS, zoo, addrs=())
    found, refused, nothing = harness.run_all()
    pairs = _value(found)
    assert pairs == (
        (dtypes["/dtypes/int32"], "/dtypes/int32"),
        (types["/types/compound_t"], "/types/compound_t"),
        (root, "/"),
        (dtypes["/dtypes/obj_refs"], "/dtypes/obj_refs"),
    )
    assert dict(pairs) == direct
    assert refused.error is not None
    assert refused.error.internal  # the client never sends more
    assert _value(nothing) == ()


def test_cancel_slot_stops_locate_addrs_within_one_check(harness: Harness, wide: Path) -> None:
    """A walk for an address nothing leads to asks before it starts (slot empty) and at link
    10,000 (slot names the job): it stops there."""
    req = harness.request(WOp.LOCATE_ADDRS, wide, addrs=(1 << 40,))
    harness.loop.drain(0.0)
    harness.slot.values = [0, req.rid]
    reads_before = harness.slot.reads
    assert harness.loop.run_next()
    (reply,) = harness.conn.take()
    assert reply.rid == req.rid
    assert reply.error == CANCELLED
    assert harness.slot.reads - reads_before == 2
    harness.request(WOp.LOCATE_ADDRS, wide, addrs=(1 << 40,))
    (whole,) = harness.run_all()
    assert _value(whole) == ()  # uncancelled, the same walk finds nothing


def test_read_cell_of_a_one_mebibyte_value_is_clipped(harness: Harness, zoo: Path) -> None:
    """READ_CELL: ``long_text`` row 0 (1,048,567 characters) clipped at 1,000,000 characters
    plus "…"; row 1 whole, with its tabs and line breaks (the popover's long form)."""
    harness.request(WOp.READ_CELL, zoo, file_key=_key(zoo), group="/dtypes/long_text", index=(0,))
    harness.request(WOp.READ_CELL, zoo, file_key=_key(zoo), group="/dtypes/long_text", index=(1,))
    first, second = harness.run_all()
    text, clipped = _value(first)
    assert clipped
    assert len(text) == ATTR_TEXT_MAX + 1
    assert text.startswith("long text ✓ 日本語 · The quick brown fox")
    assert text.endswith("…")
    line, line_clipped = _value(second)
    assert not line_clipped
    assert len(line) == 300
    assert "\t" in line
    assert "\n" in line
    assert harness.budget.used(READ_SCRATCH) == 0  # the read's lease went with the reply


#: (path, index, top-level member or "", dotted leaf or "") of READ_CELL cases on zoo.h5.
CELLS: tuple[tuple[str, tuple[int, ...], str, str], ...] = (
    ("/dtypes/int32", (3,), "", ""),
    ("/dtypes/float32", (1,), "", ""),
    ("/dtypes/enum_u16", (3,), "", ""),
    ("/dtypes/enum_u16", (1,), "", ""),
    ("/dtypes/be_vlen_i4", (3,), "", ""),
    ("/dtypes/vlen_f8_big", (3,), "", ""),
    ("/dtypes/float80_raw", (2,), "", ""),
    ("/dtypes/opaque_tagged", (0,), "", ""),
    ("/dtypes/time_unix_d64", (1,), "", ""),
    ("/dtypes/datetime64_opaque", (0,), "", ""),
    ("/dtypes/compound_nested", (1,), "pos", "pos.err.sx"),
    ("/dtypes/compound_nested", (2,), "pos", "pos.x"),
    ("/dtypes/compound_nested", (0,), "vals", "vals"),
    ("/dtypes/compound_nested", (1,), "note", "note"),
    ("/dtypes/compound_nested", (3,), "id", ""),
    ("/dtypes/compound_refs", (2,), "kind", "kind"),
    ("/dtypes/compound_refs", (1,), "note", "note"),
    ("/shapes/scalar_f8", (), "", ""),
    ("/shapes/scalar_compound", (), "tag", "tag"),
    ("/shapes/six_d", (1, 2, 3, 1, 2, 3), "", ""),
    ("/shapes/compound_2d", (999, 3), "c", "c"),
    ("/netcdf/temperature", (23, 9, 19), "", ""),
)


def test_read_cell_matches_the_fake_worker(harness: Harness, zoo: Path) -> None:
    """Every case's text equals ``FakeWorker``'s (core Slicer + ``describe.format_value`` of the
    leaf with its own type), so the popover reads the same through either."""
    for path, index, member, leaf in CELLS:
        harness.request(
            WOp.READ_CELL,
            zoo,
            file_key=_key(zoo),
            group=path,
            index=index,
            fields=(member,) if member else (),
            name=leaf,
        )
    replies = harness.run_all()
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(zoo, budget) as handle:
            for (path, index, member, leaf), reply in zip(CELLS, replies, strict=True):
                text, clipped = _value(reply)
                assert not clipped
                dtype = slicer.info(handle, path).dtype_info
                assert dtype is not None
                names = fake_worker.leaf_path(dtype, member or None, leaf)
                want = fake_worker.cell_text(
                    slicer, handle, path, index, member=member or None, leaf=names, use_cache=False
                )
                assert text == want, (path, index, member, leaf)
    finally:
        slicer.close()
    texts = {(c[0], c[1], c[3]): _value(r)[0] for c, r in zip(CELLS, replies, strict=True)}
    assert texts["/dtypes/enum_u16", (3,), ""] == "12345"  # no label: the number
    assert texts["/dtypes/enum_u16", (1,), ""] == "RUNNING_AT_FULL_SPEED"
    assert texts["/dtypes/be_vlen_i4", (3,), ""] == "[-2147483648, 2147483647, 0]"  # repaired
    assert texts["/shapes/compound_2d", (999, 3), "c"] == "r999c3"
    assert texts["/dtypes/compound_refs", (2,), "kind"] == "GREEN"


def test_read_cell_errors(harness: Harness, zoo: Path) -> None:
    for group, index, fields, name in (
        ("/dtypes/compound_nested", (0,), ("nope",), "nope"),  # no such member
        ("/dtypes/compound_nested", (0,), ("pos",), "pos.zz"),  # no such leaf
        ("/dtypes/int32", (0,), ("x",), "x"),  # not a compound
        ("/groups", (0,), (), ""),  # not a dataset
        ("/dtypes/int32", (99,), (), ""),  # outside the shape
        ("/no/such", (0,), (), ""),
    ):
        harness.request(WOp.READ_CELL, zoo, group=group, index=index, fields=fields, name=name)
    replies = harness.run_all()
    kinds = [r.error.kind if r.error is not None else None for r in replies]
    assert None not in kinds, kinds
    assert kinds[0] == kinds[1] == kinds[2] == kinds[3] == kinds[5] == "ObjectNotFoundError"
    assert all(not r.error.internal for r in replies if r.error is not None)
    assert harness.budget.used(READ_SCRATCH) == 0


def _big_chunk_file(path: Path) -> Path:
    """One written 8 MiB gzip chunk (1024 × 1024 float64), more than the hdf5_caches share of
    a 24 MiB worker budget, so its reads bypass the chunk cache."""
    with h5py.File(path, "w") as f:
        dset = f.create_dataset(
            "g", shape=(1024, 2048), chunks=(1024, 1024), dtype="<f8", compression="gzip"
        )
        dset[:, :1024] = np.arange(1024 * 1024, dtype="<f8").reshape(1024, 1024)
    return path


def test_read_cell_with_a_raise_releases_the_raised_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused without an allowance; read with one, which raises the child's one-chunk cache
    for the read; the reply comes after that cache was dropped (``hdf5_caches`` back to its
    earlier value). A read with no allowance never releases anything."""
    path = _big_chunk_file(tmp_path / "big chunk.h5")
    released: list[tuple[str, bool]] = []
    real = LocalH5File.release_raised_cache

    def spy(self: LocalH5File, dataset: str) -> bool:
        dropped = real(self, dataset)
        released.append((dataset, dropped))
        return dropped

    monkeypatch.setattr(LocalH5File, "release_raised_cache", spy)
    h = Harness(budget_total=24 * MiB)
    try:
        assert h.budget.limit(HDF5_CACHES) < 8 * MiB
        h.request(WOp.READ_CELL, path, group="/g", index=(5, 7))
        (refused,) = h.run_all()
        assert refused.error is not None
        assert refused.error.kind == "BudgetExceededError"
        assert released == []
        before = h.budget.used(HDF5_CACHES)
        h.request(WOp.READ_CELL, path, group="/g", index=(5, 7), value=64 * MiB)
        (granted,) = h.run_all()
        assert _value(granted) == (f"{5 * 1024 + 7}.0", False)
        assert released == [("/g", True)]  # the raise was held, then dropped
        assert h.budget.used(HDF5_CACHES) == before
        assert granted.worker_used == h.budget.used()
    finally:
        h.loop.close_all()
    assert h.budget.used() == 0


def _has_slicer(loop: WorkerLoop) -> bool:
    return loop.has_slicer  # a call, so the type checker does not narrow the property


def test_read_cell_slicer_lives_while_files_are_open(
    harness: Harness, zoo: Path, wide: Path
) -> None:
    """The Slicer is created on the first READ_CELL and closed with the last file; its
    snapshots of a closed file go with it, and the budget returns to 0."""
    assert not _has_slicer(harness.loop)
    harness.request(WOp.COUNT, wide, group="/wide")
    harness.run_all()
    assert not _has_slicer(harness.loop)  # other jobs do not need it
    harness.request(WOp.READ_CELL, zoo, group="/dtypes/int32", index=(0,))
    assert _value(harness.run_all()[0]) == ("-2147483648", False)
    assert _has_slicer(harness.loop)
    harness.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(zoo)))
    harness.loop.drain(0.0)
    assert _has_slicer(harness.loop)  # wide is still open
    harness.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(wide)))
    harness.loop.drain(0.0)
    assert not _has_slicer(harness.loop)
    assert harness.budget.used() == 0
    harness.request(WOp.READ_CELL, zoo, group="/dtypes/int32", index=(4,))
    assert _value(harness.run_all()[-1])[0] == "2147483647"  # a new one on demand


def test_m3_replies_cross_the_pipe(harness: Harness, zoo: Path) -> None:
    """Every M3 reply pickles both ways and holds plain values only (``FakeConn`` checks
    ``assert_plain``), including a reference cell's text."""
    harness.request(WOp.READ_CELL, zoo, group="/dtypes/obj_refs", index=(0,))
    harness.request(WOp.CONVENTIONS, zoo, paths=("/netcdf/time",), names=("units",))
    harness.request(WOp.LOCATE_ADDRS, zoo, addrs=(1 << 40,))
    replies = harness.run_all()
    assert all(r.ok for r in replies)
    for reply in replies:
        assert_plain(reply, max_items=None)


# ------------------------------------------------------------------ PING and the start hook
def test_ping_reports_the_allocator_policy_and_the_hook(harness: Harness) -> None:
    harness.request(WOp.PING)
    (reply,) = harness.run_all()
    info = _value(reply)
    assert info["env_malloc"] == os.environ.get(MALLOC_LARGE_CACHE_ENV)
    if sys.platform == "darwin":
        assert info["env_malloc"] == "0"  # rule 0.24: every test process has it
    assert info["child_hook"] is None
    loop = WorkerLoop(harness.conn, harness.slot, harness.budget, child_hook="tests.guard:install")
    harness.request(WOp.PING)
    loop.drain(0.0)
    assert loop.run_next()
    (hooked,) = harness.conn.take()
    assert _value(hooked)["child_hook"] == "tests.guard:install"


HOOK_CALLS: list[str] = []


def hook_target() -> None:
    """A start hook for the tests below (``tests.services.test_worker_main:hook_target``)."""
    HOOK_CALLS.append("called")


def hook_that_fails() -> None:
    raise RuntimeError("the hook failed on purpose")


def test_child_hook_runs_and_failures_are_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    HOOK_CALLS.clear()
    assert CHILD_HOOK_ENV == "TINYH5_CHILD_HOOK"
    assert not run_child_hook(None)
    assert not run_child_hook("")
    assert run_child_hook("tests.services.test_worker_main:hook_target")
    assert HOOK_CALLS == ["called"]
    assert run_child_hook("tests.guard:install")  # the session's own hook (idempotent)
    for spec in (
        "tinyh5_no_such_module:install",
        "tests.guard:no_such_function",
        "no colon",
        "tests.services.test_worker_main:hook_that_fails",
        ":install",
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="tinyh5.services.worker_main"):
            assert not run_child_hook(spec)
        records = [r for r in caplog.records if r.name == "tinyh5.services.worker_main"]
        assert len(records) == 1, spec
        assert records[0].levelno == logging.WARNING
        assert spec in records[0].getMessage()
    assert HOOK_CALLS == ["called"]


def test_fake_worker_agrees_with_the_worker() -> None:
    """``FakeWorker`` (W2-0) answers the M3 jobs with copies of these limits and texts."""
    assert fake_worker.CONVENTION_TEXT_MAX == CONVENTION_TEXT_MAX
    assert fake_worker.CONVENTION_TOO_LONG == CONVENTION_TOO_LONG
    assert fake_worker.LOCATE_ADDRS_MAX == LOCATE_ADDRS_MAX
    assert fake_worker.ATTR_TEXT_MAX == ATTR_TEXT_MAX
    # the step jobs' answers (M4 contract 3.7): a closed step job is "Cancelled" in both
    assert fake_worker.STEP_CANCELLED == CANCELLED


# ================================================================ M4 step jobs (contract 3.7)
#: The step-job column: 4 Mi float64 rows in chunks of 2**17 rows (1 MiB), so a scan reads it
#: in 4 windows of 8 MiB; chunks UNWRITTEN hold the fill and are fed by arithmetic.
COL_N = 1 << 22
COL_CHUNK = 1 << 17
COL_FILL = 2.5
COL_UNWRITTEN = (5, 20)
VIEW = ("plot", 0)


class RecordingSlot:
    """A running slot that records every value the loop writes into it."""

    def __init__(self) -> None:
        self.writes: list[int] = []
        self._value = 0

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, v: int) -> None:
        self._value = v
        self.writes.append(v)

    def runs(self) -> list[int]:
        """The rids of the steps (and one-shot jobs) in the order they ran."""
        return [v for v in self.writes if v]


def _make_column(path: Path) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(20261112)
    values = np.cumsum(rng.normal(size=COL_N))
    values[rng.integers(0, COL_N, 300)] = np.nan
    values[rng.integers(0, COL_N, 5)] = np.inf
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "/col", shape=(COL_N,), dtype="f8", chunks=(COL_CHUNK,), fillvalue=COL_FILL
        )
        for k in range(COL_N // COL_CHUNK):
            r0 = k * COL_CHUNK
            if k in COL_UNWRITTEN:
                values[r0 : r0 + COL_CHUNK] = COL_FILL
            else:
                ds[r0 : r0 + COL_CHUNK] = values[r0 : r0 + COL_CHUNK]
        f.create_group("g")
    return values


@pytest.fixture(scope="module")
def column(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray[Any, Any]]:
    path = tmp_path_factory.mktemp("steps") / "col.h5"
    return path, _make_column(path)


@pytest.fixture
def big_table(fixtures: FixtureStore) -> Path:
    return fixtures.path("big_table", "big_table.h5")


@pytest.fixture
def series(fixtures: FixtureStore) -> Path:
    return fixtures.path("huge_sparse", "huge_sparse.h5")


def _scan_spec(path: str, refs: tuple[ColumnRef, ...], n: int, **kw: Any) -> ScanSpec:
    fields: dict[str, Any] = {
        "view": VIEW,
        "gen": 1,
        "scan_id": 7,
        "path": path,
        "refs": refs,
        "roles": ("y",) * len(refs),
        "n": n,
        "pyramid": True,
        "emit_from": 1,
        "ui_from": 2,
        "file_levels": (),
        "cache_dir": None,
        "cache_cap": 0,
        "cache_min_free": 0,
        "cache_final": None,
        "cache_key": None,
        "min_cache_s": 0.0,
        "hist": None,
        "density": None,
        "known_stats": (),
        "partial_ms": 0.0,
        "hist_ms": 0.0,
        "density_ms": 0.0,
    }
    fields.update(kw)
    return ScanSpec(**fields)


def _col_spec(**kw: Any) -> ScanSpec:
    return _scan_spec("/col", (ColumnRef("/col"),), COL_N, **kw)


def _cache_key(path: Path, ref: ColumnRef) -> CacheKey:
    """The key ``job_plot_open`` builds (3.9), with the specs this worker builds."""
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            info = slicer.info(handle, ref.path)
            columns = dataset_columns(slicer, handle, ref.path, budget)
            spec = next(c for c in columns if c.member_path == ref.member)
            dtype = agg_dtype_for(spec, ref.part)
    finally:
        slicer.close()
    fk = FileKey.from_path(path)
    return CacheKey(
        fk.path, fk.size, fk.mtime_ns, ref.path, ref.cache_column(), str(dtype), info.shape or ()
    )


def _cached_spec(path: Path, cache_dir: Path, **kw: Any) -> ScanSpec:
    key = _cache_key(path, ColumnRef("/col"))
    fields: dict[str, Any] = {
        "file_levels": (1, 2),
        "cache_dir": str(cache_dir),
        "cache_cap": 256 * MiB,
        "cache_min_free": 0,
        "cache_key": key.as_json(),
        "cache_final": str(cache_dir / key.name()),
    }
    fields.update(kw)
    return _col_spec(**fields)


def _temporaries(cache_dir: Path) -> list[Path]:
    if not cache_dir.exists():
        return []
    return [p for p in cache_dir.iterdir() if ".tmp." in p.name]


def _replies_for(conn: FakeConn, rid: int) -> list[WReply]:
    return [r for r in conn.replies if r.rid == rid]


def _run_until_answered(h: Harness, rid: int, *, max_runs: int = 10_000) -> WReply:
    for _ in range(max_runs):
        h.loop.drain(0.0)
        found = _replies_for(h.conn, rid)
        if found:
            (reply,) = found
            return reply
        assert h.loop.run_next(), f"request {rid} was never answered"
    raise AssertionError(f"request {rid} did not finish in {max_runs} runs")


def _levels_of(
    progress: list[WProgress], result: ScanResult, n: int, dtype: str = "f8"
) -> dict[int, dm.LevelBuffer]:
    """The UI level buffers rebuilt from every partial's deltas and the result's."""
    buffers: dict[int, dm.LevelBuffer] = {}
    groups = [cast("ScanPartial", p.value).deltas[0] for p in progress]
    for deltas in [*groups, result.deltas[0]]:
        for delta in deltas:
            buffers.setdefault(delta.level, dm.LevelBuffer(delta.level, n, np.dtype(dtype)))
            buffers[delta.level].append(delta)
    return buffers


def _assert_levels(buffers: dict[int, dm.LevelBuffer], values: np.ndarray[Any, Any]) -> None:
    assert buffers
    for level, buf in buffers.items():
        view = buf.view()
        got = view.records(view.j0, view.j0 + view.count)
        assert orc.compare_records(got, orc.reduceat_level(values, level)) == [], level


def test_a_scan_runs_in_steps_with_progress_and_an_exact_result(
    column: tuple[Path, np.ndarray[Any, Any]],
) -> None:
    """A SCAN is a plan step plus one step per 8 MiB window; each read step but the last sends
    one ``WProgress`` (``partial_ms=0``) with ``files_open``; the deltas of the progress and of
    the reply rebuild every UI level exactly; the running slot holds the rid during each step
    and 0 between steps; the scan's reservation is freed after its reply."""
    path, values = column
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    seen: list[int] = []
    h.conn.poll_hook = lambda _n: seen.append(running.value)  # check() polls before each read
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec())
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        result = cast("ScanResult", reply.value)
        assert isinstance(result, ScanResult)
        assert result.cache_path is None
        assert result.rows_done == COL_N
        assert result.scan_id == 7
        steps = running.runs()
        assert steps == [req.rid] * len(steps)
        assert len(steps) >= 5  # the plan and at least 4 read windows
        assert running.writes == [req.rid, 0] * len(steps)  # 0 between steps
        assert req.rid in seen  # the slot names the step while it reads
        progress = h.conn.progress
        assert 1 <= len(progress) <= len(steps) - 1  # at most once per step, none for the plan
        assert all(p.rid == req.rid and p.files_open == 1 for p in progress)
        assert all(isinstance(p.value, ScanPartial) for p in progress)
        assert h.conn.sent[-1] is reply  # every progress message comes before the reply
        rows = [cast("ScanPartial", p.value).rows_done for p in progress]
        assert rows == sorted(rows)
        _assert_levels(_levels_of(progress, result, COL_N), values)
        stats = result.stats[0]
        want = orc.brute_counts(values)
        assert stats.n_finite == want["n_finite"]
        assert (stats.min, stats.max) == (want["min"], want["max"])
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
        assert reply.elapsed_ms > 0
    finally:
        h.loop.close_all()


def test_progress_follows_the_cadence(column: tuple[Path, np.ndarray[Any, Any]]) -> None:
    """With a cadence longer than the scan no ``WProgress`` is sent: the reply carries all."""
    path, values = column
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec(partial_ms=1e9))
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        assert h.conn.progress == []
        _assert_levels(_levels_of([], cast("ScanResult", reply.value), COL_N), values)
    finally:
        h.loop.close_all()


def test_a_scan_and_a_count_of_one_priority_interleave(
    column: tuple[Path, np.ndarray[Any, Any]], wide: Path
) -> None:
    """A one-shot COUNT queued at METADATA behind a METADATA scan runs after the scan's first
    step, not after the whole scan [SC15]."""
    path, _ = column
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        scan = h.request(
            WOp.SCAN, path, file_key=_key(path), spec=_col_spec(), priority=Priority.METADATA
        )
        count = h.request(WOp.COUNT, wide, group="/wide", priority=Priority.METADATA)
        _run_until_answered(h, scan.rid)
        order = [r.rid for r in h.conn.replies if r.rid]
        assert order == [count.rid, scan.rid]
        assert _value(_replies_for(h.conn, count.rid)[0]) == WIDE_LINKS
        assert running.runs()[:2] == [scan.rid, count.rid]
    finally:
        h.loop.close_all()


def test_two_scans_alternate_steps(column: tuple[Path, np.ndarray[Any, Any]]) -> None:
    path, values = column
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        first = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec(scan_id=1))
        second = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec(scan_id=2))
        _run_until_answered(h, first.rid)
        _run_until_answered(h, second.rid)
        steps = running.runs()
        both = len(steps) // 2
        assert steps[: 2 * both] == [first.rid, second.rid] * both
        for rid in (first.rid, second.rid):
            (reply,) = _replies_for(h.conn, rid)
            assert reply.ok, reply.error
            progress = [p for p in h.conn.progress if p.rid == rid]
            _assert_levels(_levels_of(progress, cast("ScanResult", reply.value), COL_N), values)
    finally:
        h.loop.close_all()


def test_a_visible_m4_range_runs_before_the_next_scan_step(
    column: tuple[Path, np.ndarray[Any, Any]],
) -> None:
    """A VISIBLE ``M4_RANGE`` submitted between two steps of a METADATA scan runs all its
    steps before the scan's next one; its points equal brute-force M4 on the view's pixel grid
    (``served``, ``exact``, level 0, ``decode_bytes`` of the range)."""
    path, values = column
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        scan = h.request(
            WOp.SCAN, path, file_key=_key(path), spec=_col_spec(), priority=Priority.METADATA
        )
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the scan's plan
        assert h.loop.run_next()  # and its first window
        grid = dm.PixelGrid(58.0, 1141.0)
        i0, i1 = 1_000, 3_000_001
        spec = RangeSpec(VIEW, 1, 4, "/col", (ColumnRef("/col"),), None, i0, i1, i0, i1, grid)
        rng = h.request(
            WOp.M4_RANGE, path, file_key=_key(path), spec=spec, priority=Priority.VISIBLE
        )
        reply = _run_until_answered(h, rng.rid)
        assert not _replies_for(h.conn, scan.rid)
        steps = running.runs()
        first = steps.index(rng.rid)
        assert steps[:first] == [scan.rid, scan.rid]
        assert set(steps[first:]) == {rng.rid}
        assert reply.ok, reply.error
        view = cast("ViewResult", reply.value)
        assert (view.served, view.exact, view.level) == (True, True, 0)
        assert (view.seq, view.i0, view.i1, view.grid) == (4, i0, i1, grid)
        edges = dm.pixel_edges(float(i0), float(i1), grid, COL_N)
        want = orc.brute_m4(values, 0, edges)
        expected = dm.line_points(dm.BucketRecords(*(getattr(want, f) for f in orc.M4_FIELDS)))
        (points,) = view.points
        assert np.array_equal(points.rows, expected.rows)
        assert np.array_equal(points.y, expected.y, equal_nan=True)
        chunks = {r // COL_CHUNK for r in range(i0, i1, COL_CHUNK)} | {(i1 - 1) // COL_CHUNK}
        assert view.decode_bytes == len(chunks - set(COL_UNWRITTEN)) * COL_CHUNK * 8
        assert _run_until_answered(h, scan.rid).ok
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_cancel_of_a_running_scan_answers_cancelled_and_leaves_no_temporary(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """A CANCEL read at a ``check()`` inside a step stops it: one ``Cancelled`` reply, no more
    progress, the cache file's temporary removed and the scan's memory freed."""
    path, _ = column
    cache_dir = tmp_path / "pyramids"
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        h.loop.drain(0.0)
        assert h.loop.run_next()  # plan: the temporary exists from here
        assert len(_temporaries(cache_dir)) == 1
        conn = h.conn
        start = conn.polls

        def inject(n: int) -> None:
            if n == start + 2:
                conn.put(WRequest(req.rid, WOp.CANCEL))

        conn.poll_hook = inject
        assert h.loop.run_next()
        conn.poll_hook = None
        (reply,) = _replies_for(conn, req.rid)
        assert reply.error == CANCELLED
        assert conn.progress == []
        assert _temporaries(cache_dir) == []
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
        assert not h.loop.run_next()
    finally:
        h.loop.close_all()


def test_cancel_between_steps_and_by_the_slot(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """A step job waiting between steps is closed and answered at once when its CANCEL is
    read; the shared cancel slot stops a running step at its next check."""
    path, _ = column
    cache_dir = tmp_path / "pyramids"
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert h.loop.live_steps() == [req.rid]
        h.conn.put(WRequest(req.rid, WOp.CANCEL))
        h.loop.drain(0.0)
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.error == CANCELLED
        assert _temporaries(cache_dir) == []
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []

        other = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        h.loop.drain(0.0)
        assert h.loop.run_next()
        h.slot.value = other.rid  # the client wrote the rid into the shared slot
        assert h.loop.run_next()
        (stopped,) = _replies_for(h.conn, other.rid)
        assert stopped.error == CANCELLED
        assert _temporaries(cache_dir) == []
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_a_step_jobs_file_survives_idle_time_between_steps(
    column: tuple[Path, np.ndarray[Any, Any]],
) -> None:
    """30 s of injected clock between two steps (a gzip 10**9 scan takes 26-30 s [TS18]): the
    idle close skips the live step job's file, each step refreshes its ``last_used``, and the
    scan finishes on its handle; afterwards the file is idle-closed as usual."""
    path, values = column
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec())
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        (opened,) = h.loop.open_files()
        h.clock.now += WORKER_IDLE_CLOSE_S + 1
        assert h.loop.close_idle() == 0
        assert h.loop.open_files() == [opened]
        assert h.loop.run_next()
        assert h.loop._files[opened].last_used == h.clock.now  # refreshed by the step
        h.clock.now += WORKER_IDLE_CLOSE_S + 1
        assert h.loop.close_idle() == 0
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        _assert_levels(_levels_of(h.conn.progress, cast("ScanResult", reply.value), COL_N), values)
        h.clock.now += WORKER_IDLE_CLOSE_S + 1
        assert h.loop.close_idle() == 1
        assert h.budget.used() == 0
    finally:
        h.loop.close_all()


def test_a_plan_first_closes_files_no_job_uses(
    column: tuple[Path, np.ndarray[Any, Any]], wide: Path, zoo: Path
) -> None:
    """Before a step job plans, the loop closes the open files that neither it nor a queued
    job uses (each holds its metadata cache and slack), and reports the usage."""
    path, _ = column
    h = Harness()
    try:
        h.request(WOp.COUNT, wide, group="/wide")
        h.run_all()
        assert len(h.loop.open_files()) == 1
        scan = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec())
        queued = h.request(WOp.COUNT, zoo, group="/", priority=Priority.METADATA)
        h.request(WOp.COUNT, zoo, group="/dtypes", priority=Priority.METADATA)
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the scan's plan (VISIBLE) runs before the zoo counts
        files = h.loop.open_files()
        assert len(files) == 1  # wide closed, the scan's own file open
        assert files[0].endswith("col.h5")
        assert any(r.rid == 0 for r in h.conn.replies)  # the usage update
        assert _run_until_answered(h, scan.rid).ok
        assert _run_until_answered(h, queued.rid).ok  # the counts reopen zoo when they run
    finally:
        h.loop.close_all()


def test_close_file_of_a_live_step_job_answers_it_cancelled_first(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """``CLOSE_FILE`` between steps closes the file's step job (answered ``Cancelled``, its
    temporary removed) before the handle, then the Slicer goes with the last file. Arriving
    during a step it waits for the step, then does the same (no progress for that step)."""
    path, _ = column
    cache_dir = tmp_path / "pyramids"
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert _has_slicer(h.loop)
        h.conn.take()
        h.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(path)))
        h.loop.drain(0.0)
        cancelled, usage = h.conn.take()
        assert (cancelled.rid, cancelled.error) == (req.rid, CANCELLED)
        assert (usage.rid, usage.worker_used) == (0, 0)
        assert h.loop.open_files() == []
        assert not _has_slicer(h.loop)
        assert _temporaries(cache_dir) == []
        assert h.budget.used() == 0

        again = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        h.loop.drain(0.0)
        assert h.loop.run_next()
        h.conn.progress.clear()
        conn = h.conn
        start = conn.polls

        def inject(n: int) -> None:
            if n == start + 1:
                conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(path)))

        conn.poll_hook = inject
        assert h.loop.run_next()  # the step finishes on its handle, then the close applies
        conn.poll_hook = None
        (reply,) = _replies_for(conn, again.rid)
        assert reply.error == CANCELLED
        assert conn.progress == []
        assert h.loop.open_files() == []
        assert _temporaries(cache_dir) == []
        assert h.budget.used() == 0
    finally:
        h.loop.close_all()


def test_the_slicer_is_never_closed_under_a_live_step_job(
    column: tuple[Path, np.ndarray[Any, Any]],
) -> None:
    """Closing the last open file (as ``_drop_if_stale`` does after another job found the file
    changed) keeps the Slicer while a step job lives; the scan reopens its file at its next
    step and finishes exactly; the Slicer goes with the step job."""
    path, values = column
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec())
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        (opened,) = h.loop.open_files()
        assert h.loop._close_file(opened)
        assert h.loop.open_files() == []
        assert _has_slicer(h.loop)  # a step job lives
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        _assert_levels(_levels_of(h.conn.progress, cast("ScanResult", reply.value), COL_N), values)
        h.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(path)))
        h.loop.drain(0.0)
        assert not _has_slicer(h.loop)
        assert h.budget.used() == 0
    finally:
        h.loop.close_all()


def test_a_changed_file_fails_the_step_job_mid_way(tmp_path: Path) -> None:
    """The step job's handle went (another job found the file changed) and the file on disk is
    no longer the version the UI opened: the scan's next step fails with ``FileChangedError``
    and nothing stays reserved."""
    path = tmp_path / "small.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("/col", data=np.arange(1 << 21, dtype="f8"), chunks=(1 << 17,))
    h = Harness()
    try:
        spec = _scan_spec("/col", (ColumnRef("/col"),), 1 << 21, partial_ms=1e9)
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=spec)
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert h.loop.live_steps() == [req.rid]
        (opened,) = h.loop.open_files()
        assert h.loop._close_file(opened)
        with h5py.File(path, "a") as f:
            f["/col"].attrs["touched"] = 1
        os.utime(path, ns=(10**18, 10**18))
        reply = _run_until_answered(h, req.rid)
        assert not reply.ok
        assert reply.error is not None
        assert reply.error.kind == "FileChangedError"
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_a_step_job_needs_its_spec(column: tuple[Path, np.ndarray[Any, Any]]) -> None:
    path, _ = column
    h = Harness()
    try:
        bad = h.request(WOp.SCAN, path, file_key=_key(path))
        wrong = h.request(WOp.M4_RANGE, path, file_key=_key(path), spec=_col_spec())
        replies = h.run_all()
        for req in (bad, wrong):
            (reply,) = [r for r in replies if r.rid == req.rid]
            assert not reply.ok
            assert reply.error is not None
            assert reply.error.kind == "ValueError"
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


# ------------------------------------------------------------------ room for a scan (3.7)
def _worker_share(total: int) -> int:
    """The child's budget total: the ``worker`` account of a parent budget of ``total``."""
    return MemoryBudget(total).limit(WORKER)


def _series_spec() -> ScanSpec:
    """``/series_1e9`` as a line chart's worker scan: levels from 3 up (``Lui``), no file."""
    return _scan_spec("/series_1e9", (ColumnRef("/series_1e9"),), 10**9, emit_from=3, ui_from=3)


def test_a_series_scan_after_a_big_table_job_fits_the_session_budget(
    big_table: Path, series: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the session's 256 MiB budget (worker share 38.4 MiB) a SCAN of ``/series_1e9`` right
    after a job on big_table.h5 succeeds, because its plan closes big_table first [RV1][CR2];
    with that close disabled the same scan is refused for memory."""
    share = _worker_share(256 * MiB)
    assert abs(share - 38.4 * MiB) < MiB  # the session's worker share [RV1]
    h = Harness(budget_total=share)
    try:
        h.request(WOp.READ_CELL, big_table, group="/table", index=(5,), fields=("value",))
        h.run_all()
        assert len(h.loop.open_files()) == 1
        req = h.request(WOp.SCAN, series, file_key=_key(series), spec=_series_spec())
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        result = cast("ScanResult", reply.value)
        assert result.stats[0].n_finite == 8_047_104
        (left,) = h.loop.open_files()
        assert left.endswith("huge_sparse.h5")
    finally:
        h.loop.close_all()

    h = Harness(budget_total=share)
    monkeypatch.setattr(WorkerLoop, "_make_room", lambda *_a, **_k: 0)
    try:
        h.request(WOp.READ_CELL, big_table, group="/table", index=(5,), fields=("value",))
        h.run_all()
        req = h.request(WOp.SCAN, series, file_key=_key(series), spec=_series_spec())
        reply = _run_until_answered(h, req.rid)
        assert not reply.ok
        assert reply.error is not None
        assert reply.error.kind == "BudgetExceededError"
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_a_refused_plan_succeeds_after_the_one_retry(
    big_table: Path, series: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """big_table.h5 stays open for a COUNT queued behind the scan, so the plan's first close
    keeps it; the scan is refused for memory (at its plan or a step), the loop closes the
    files no live step job uses and retries once, and the scan succeeds; the COUNT reopens its
    file when it runs and is answered."""
    share = _worker_share(256 * MiB)
    h = Harness(budget_total=share)
    calls: list[bool] = []
    real = WorkerLoop._make_room

    def spy(self: WorkerLoop, keep: str, *, aggressive: bool = False) -> int:
        calls.append(aggressive)
        return real(self, keep, aggressive=aggressive)

    monkeypatch.setattr(WorkerLoop, "_make_room", spy)
    try:
        h.request(WOp.READ_CELL, big_table, group="/table", index=(5,), fields=("value",))
        h.run_all()
        scan = h.request(
            WOp.SCAN, series, file_key=_key(series), spec=_series_spec(), priority=Priority.METADATA
        )
        count = h.request(WOp.COUNT, big_table, group="/", priority=Priority.METADATA)
        reply = _run_until_answered(h, scan.rid)
        assert reply.ok, reply.error
        assert True in calls  # refused once, then retried after the aggressive close
        (counted,) = _replies_for(h.conn, count.rid)
        assert counted.ok, counted.error
    finally:
        h.loop.close_all()


# ------------------------------------------------------------------ the cache file (3.9)
def _committed(cache_dir: Path) -> list[Path]:
    if not cache_dir.exists():
        return []
    return [p for p in cache_dir.iterdir() if p.name.endswith(".pyr")]


def test_the_cache_file_is_committed_after_min_cache_s(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """A scan that ran at least ``min_cache_s`` (injected clock) commits its file: the reply's
    ``cache_path`` is the key's name and holds levels 1-2 equal to brute force. A shorter scan
    commits nothing and leaves no temporary."""
    path, values = column
    cache_dir = tmp_path / "pyramids"
    h = Harness()
    try:
        short = h.request(
            WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir, min_cache_s=5)
        )
        reply = _run_until_answered(h, short.rid)
        assert reply.ok, reply.error
        assert cast("ScanResult", reply.value).cache_path is None
        assert _committed(cache_dir) == []
        assert _temporaries(cache_dir) == []

        spec = _cached_spec(path, cache_dir, min_cache_s=5)
        long = h.request(WOp.SCAN, path, file_key=_key(path), spec=spec)
        h.loop.drain(0.0)
        assert h.loop.run_next()
        h.clock.now += 6.0
        reply = _run_until_answered(h, long.rid)
        assert reply.ok, reply.error
        cache_path = cast("ScanResult", reply.value).cache_path
        assert cache_path is not None
        assert Path(cache_path) == cache_dir / CacheKey.from_json(spec.cache_key or {}).name()
        assert spec.cache_final == cache_path
        assert _temporaries(cache_dir) == []
        with PyramidReader(cache_path) as reader:
            assert reader.header.complete
            for level in (1, 2):
                entry = next(e for e in reader.header.levels if e.level == level)
                got = reader.read_level(level, 0, entry.count)
                records = got.records(got.j0, got.j0 + got.count)
                assert orc.compare_records(records, orc.reduceat_level(values, level)) == []
    finally:
        h.loop.close_all()


def test_the_cache_file_is_kept_only_when_can_store_holds_at_commit(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = column
    cache_dir = tmp_path / "pyramids"
    monkeypatch.setattr(PlotCache, "can_store", lambda *_a: False)
    h = Harness()
    try:
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        assert cast("ScanResult", reply.value).cache_path is None
        assert _committed(cache_dir) == []
        assert _temporaries(cache_dir) == []
    finally:
        h.loop.close_all()


def _cache_failure_case(
    h: Harness,
    path: Path,
    values: np.ndarray[Any, Any],
    cache_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> list[logging.LogRecord]:
    """Run a cached scan that hits a cache error: it finishes with ``cache_path=None``, the
    exact UI levels and no file left; returns the WARNING records."""
    with caplog.at_level(logging.WARNING, logger="tinyh5"):
        req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
        reply = _run_until_answered(h, req.rid)
    assert reply.ok, reply.error
    result = cast("ScanResult", reply.value)
    assert result.cache_path is None
    progress = [p for p in h.conn.progress if p.rid == req.rid]
    _assert_levels(_levels_of(progress, result, COL_N), values)
    assert _committed(cache_dir) == []
    assert _temporaries(cache_dir) == []
    assert h.budget.used(READ_SCRATCH) == 0
    return [r for r in caplog.records if r.levelno == logging.WARNING]


def test_a_full_disk_finishes_the_scan_without_its_cache_file(
    column: tuple[Path, np.ndarray[Any, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path, values = column
    real = os.pwrite
    calls = {"n": 0}

    def full_disk(fd: int, data: Any, offset: int) -> int:
        calls["n"] += 1
        if calls["n"] > 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", full_disk)
    h = Harness()
    try:
        warnings = _cache_failure_case(h, path, values, tmp_path / "pyramids", caplog)
    finally:
        h.loop.close_all()
    assert calls["n"] > 2
    assert any("No space left" in r.getMessage() for r in warnings)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_a_read_only_cache_folder_finishes_the_scan_without_its_file(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path, values = column
    cache_dir = tmp_path / "pyramids"
    cache_dir.mkdir()
    cache_dir.chmod(0o500)
    h = Harness()
    try:
        warnings = _cache_failure_case(h, path, values, cache_dir, caplog)
    finally:
        h.loop.close_all()
        cache_dir.chmod(0o700)
    assert any("cannot be written" in r.getMessage() for r in warnings)


def test_a_temporary_unlinked_before_commit_finishes_the_scan_without_its_file(
    column: tuple[Path, np.ndarray[Any, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Another instance's ``clear()`` removed the temporary: ``os.replace`` finds nothing."""
    path, values = column
    real = PlotCache.commit

    def unlink_first(self: PlotCache, tmp: Path, key: CacheKey) -> Path | None:
        Path(tmp).unlink()
        return real(self, tmp, key)

    monkeypatch.setattr(PlotCache, "commit", unlink_first)
    h = Harness()
    try:
        warnings = _cache_failure_case(h, path, values, tmp_path / "pyramids", caplog)
    finally:
        h.loop.close_all()
    assert any("vanished" in r.getMessage() for r in warnings)


# ------------------------------------------------------------------ specs and origins
def test_column_specs_follow_the_grid_conventions(big_table: Path, zoo: Path) -> None:
    """The worker builds a dataset's column specs as the grid does: big_table's ``ts`` is a
    time column only through its variable-length ``ts_units`` (read here), zoo's CF time through
    its ``units``; the value limit is the grid's."""
    assert CONVENTION_VALUE_LIMIT == grid_jobs.CONVENTION_VALUE_LIMIT
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(big_table, budget) as handle:
            columns = dataset_columns(slicer, handle, "/table", budget)
            ts = next(c for c in columns if c.member_path == ("ts",))
            assert axis_for(ts, Selector.VALUE).kind == "time"
            value = next(c for c in columns if c.member_path == ("value",))
            assert axis_for(value, Selector.VALUE).kind == "number"
            with pytest.raises(ObjectNotFoundError):
                dataset_columns(slicer, handle, "/", budget)
        with LocalH5File(zoo, budget) as handle:
            (cf,) = dataset_columns(slicer, handle, "/dtypes/time_cf", budget)
            assert cf.kind == "cf_time"
    finally:
        slicer.close()


def test_series_origin_is_the_first_finite_value(tmp_path: Path) -> None:
    """The origin of a time series: its first finite value past NaT rows and unwritten chunks,
    else a finite fill, else none; numbers are not read beyond what that needs."""
    path = tmp_path / "times.h5"
    nat = np.iinfo(np.int64).min
    with h5py.File(path, "w") as f:
        f.attrs["dummy"] = 0
        a = f.create_dataset("/a", shape=(1 << 18,), dtype="i8", chunks=(1 << 16,), fillvalue=nat)
        block = np.full(1 << 16, nat, dtype=np.int64)
        block[100:] = np.arange(5_000, 5_000 + (1 << 16) - 100)
        a[1 << 17 : (1 << 17) + (1 << 16)] = block  # chunks 0 and 1 unwritten
        a.attrs["units"] = "seconds since 1970-01-01"
        f.create_dataset("/b", shape=(1 << 17,), dtype="i8", chunks=(1 << 16,), fillvalue=42).attrs[
            "units"
        ] = "seconds since 1970-01-01"
        f.create_dataset(
            "/c", shape=(1 << 17,), dtype="i8", chunks=(1 << 16,), fillvalue=nat
        ).attrs["units"] = "seconds since 1970-01-01"
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            got = {}
            for name in ("/a", "/b", "/c"):
                (spec,) = dataset_columns(slicer, handle, name, budget)
                assert axis_for(spec, Selector.VALUE).kind == "time"
                got[name] = series_origin(slicer, handle, ColumnRef(name), spec)
    finally:
        slicer.close()
    assert got == {"/a": 5_000, "/b": 42, "/c": None}
    assert budget.used(READ_SCRATCH) == 0


def test_an_m4_range_of_a_time_column_is_placed_at_its_origin(big_table: Path) -> None:
    """``M4_RANGE`` of big_table's ``ts`` by row: y in seconds from the column's first finite
    value (the origin ``SeriesInfo.axis`` has), equal to brute-force M4 mapped the same way."""
    with h5py.File(big_table, "r") as f, guard.allow_direct_reads():
        ts = np.asarray(f["/table"]["ts"])
    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(big_table, budget) as handle:
            columns = dataset_columns(slicer, handle, "/table", budget)
    finally:
        slicer.close()
    spec_ts = next(c for c in columns if c.member_path == ("ts",))
    agg = numeric_block(ts, spec_ts, Selector.VALUE)
    first = int(agg[int(np.flatnonzero(agg != np.iinfo(np.int64).min)[0])])
    axis = axis_for(spec_ts, Selector.VALUE, origin=first)
    h = Harness()
    try:
        n = ts.shape[0]
        grid = dm.PixelGrid(0.0, 640.0)
        ref = ColumnRef("/table", member=("ts",))
        spec = RangeSpec(VIEW, 1, 9, "/table", (ref,), None, 0.0, float(n), 0, n, grid)
        req = h.request(WOp.M4_RANGE, big_table, file_key=_key(big_table), spec=spec)
        reply = _run_until_answered(h, req.rid)
    finally:
        h.loop.close_all()
    assert reply.ok, reply.error
    (points,) = cast("ViewResult", reply.value).points
    edges = dm.pixel_edges(0.0, float(n), grid, n)
    want = orc.brute_m4(ts, 0, edges, nat=True)
    expected = dm.line_points(
        dm.BucketRecords(*(getattr(want, f) for f in orc.M4_FIELDS)),
        y_of_values=lambda v: to_coords(v, axis),
    )
    assert np.array_equal(points.rows, expected.rows)
    assert np.array_equal(points.y, expected.y, equal_nan=True)
    assert np.isfinite(points.y).any()


# ------------------------------------------------------------------ a real child (PING)
def test_ping_reports_no_qt_after_a_scan_in_a_real_child(
    column: tuple[Path, np.ndarray[Any, Any]],
) -> None:
    """A spawned worker (the read-path hook installed, as the suite sets it) scans the column,
    sends its progress and reply, then PING reports no Qt module, the hook and ``files_open``
    [TS27]."""
    path, _ = column
    assert os.environ.get(CHILD_HOOK_ENV) == "tests.guard:install"
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    slot = ctx.Value("q", 0, lock=False)
    running = ctx.Value("q", 0, lock=False)
    process = ctx.Process(
        target=worker_main, args=(child, slot, 128 * MiB, running), name="tinyh5-worker-test"
    )
    process.start()
    child.close()
    messages: list[object] = []

    def until(rid: int) -> None:
        while not any(isinstance(m, WReply) and m.rid == rid for m in messages):
            assert parent.poll(60.0), "the child did not answer"
            messages.append(parent.recv())

    try:
        parent.send(WRequest(1, WOp.SCAN, str(path), _key(path), spec=_col_spec()))
        until(1)
        parent.send(WRequest(2, WOp.PING))
        until(2)
    finally:
        with contextlib.suppress(OSError):
            parent.send(WRequest(0, WOp.SHUTDOWN))
        process.join(10.0)
        if process.is_alive():
            process.kill()
            process.join(5.0)
        parent.close()
    replies = [m for m in messages if isinstance(m, WReply) and m.rid]
    assert [r.rid for r in replies] == [1, 2]
    scan, ping = replies
    assert scan.ok, scan.error
    assert any(isinstance(m, WProgress) and m.rid == 1 for m in messages)
    info = _value(ping)
    assert info["qt_modules"] == []
    assert info["pyside6"] is False
    assert info["child_hook"] == "tests.guard:install"
    assert info["files_open"] == 1
    assert process.exitcode == 0


def test_a_huge_chunk_scan_is_refused_with_its_raise_then_runs_with_it(series: Path) -> None:
    """``/bigchunk_128m`` column 0 (one written 128 MiB gzip chunk): at the panel harness's
    512 MiB budget (worker share 76.8 MiB) the scan is refused (``ChunkTooLargeError``: no
    room to make helps) with ``required_raise`` and
    nothing stays reserved; with that raise approved it runs, and the raised chunk cache is
    given back."""
    share = _worker_share(512 * MiB)
    ref = ColumnRef("/bigchunk_128m", axis=0, index=(0, 0))
    spec = _scan_spec("/bigchunk_128m", (ref,), 8192, ui_from=1)
    h = Harness(budget_total=share)
    try:
        req = h.request(WOp.SCAN, series, file_key=_key(series), spec=spec)
        reply = _run_until_answered(h, req.rid)
        assert not reply.ok
        assert reply.error is not None
        assert reply.error.kind == "ChunkTooLargeError"  # larger than the whole share
        raise_bytes = reply.error.get("required_raise")
        assert isinstance(raise_bytes, int)
        assert raise_bytes > 0
        assert h.budget.used(READ_SCRATCH) == 0
        raised = _scan_spec(
            "/bigchunk_128m", (ref,), 8192, ui_from=1, allow_temporary_budget=raise_bytes
        )
        again = h.request(WOp.SCAN, series, file_key=_key(series), spec=raised)
        reply = _run_until_answered(h, again.rid)
        assert reply.ok, reply.error
        stats = cast("ScanResult", reply.value).stats[0]
        assert (stats.n_finite, stats.min, stats.max) == (8192, 0.0, 1.0)
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_shutdown_while_a_step_job_lives_frees_it(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """SHUTDOWN between steps ends the loop; closing it closes the live scan (its temporary
    removed, its memory freed) without another reply."""
    path, _ = column
    cache_dir = tmp_path / "pyramids"
    h = Harness()
    req = h.request(WOp.SCAN, path, file_key=_key(path), spec=_cached_spec(path, cache_dir))
    h.loop.drain(0.0)
    assert h.loop.run_next()
    assert h.loop.run_next()
    assert len(_temporaries(cache_dir)) == 1
    h.conn.put(WRequest(0, WOp.SHUTDOWN))
    h.loop.run()
    assert h.loop.stopped
    h.loop.close_all()
    assert _replies_for(h.conn, req.rid) == []
    assert _temporaries(cache_dir) == []
    assert h.budget.used() == 0
    assert not _has_slicer(h.loop)

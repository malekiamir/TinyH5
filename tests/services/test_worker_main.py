"""The worker's job loop (``services.worker_main.WorkerLoop``) run in this process on fixtures.

The loop talks to an in-memory connection that pickles every message both ways, as the pipe
does, so every request and reply here also proves it crosses the process boundary. The real
child process is exercised by ``test_worker_client.py``.
"""

from __future__ import annotations

import collections
import logging
import pickle
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tinyh5.core.budget import MIN_TOTAL, MemoryBudget
from tinyh5.core.filehandle import FileKey, LocalH5File
from tinyh5.core.nodeinfo import inspect_node, storage_size
from tinyh5.core.util import MiB
from tinyh5.services.badges import BadgeRows, compute_badges
from tinyh5.services.describe import PREVIEW_CHARS
from tinyh5.services.io_context import ATTR_TEXT_MAX
from tinyh5.services.page_cost import WORKER_PAGE_SIZE
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_main import (
    CANCELLED,
    MAX_PAGE_COUNT,
    NO_KEY,
    WORKER_IDLE_CLOSE_S,
    WorkerLoop,
    keys_match,
)
from tinyh5.services.worker_protocol import WOp, WReply, WRequest

WIDE_LINKS = 20_004  # /wide of the ci wide_group.h5


class FakeConn:
    """The child's end of the pipe, in memory. ``poll_hook(n)`` runs at the n-th ``poll`` (from
    1), so a test can make a message arrive in the middle of a job."""

    def __init__(self) -> None:
        self.inbox: collections.deque[bytes] = collections.deque()
        self.replies: list[WReply] = []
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
        reply = pickle.loads(data)  # noqa: S301
        assert isinstance(reply, WReply)
        assert_plain(reply)
        self.replies.append(reply)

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

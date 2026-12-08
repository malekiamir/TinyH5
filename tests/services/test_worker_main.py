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

The whole-file search (Milestone 5b contract 3.3, 3.7, 8.1.2): ``SEARCH`` as a step job equal to
the in-process search (``tests/fakes/search.py``) on zoo.h5 and wide_group.h5, its parts,
``better_waiting`` / ``others_waiting`` counting only live heap entries (stale entries of the
search and of a re-queued job, cancelled jobs) and the heap's compaction, a page ending a walking
step, cancels, ``CLOSE_FILE``, a file replaced between steps (POSIX), a scan taking turns, the
room rule of the plan, refusals and shutdown; then in a spawned child on a raw pipe: zoo.h5
"temp", ``CLOSE_FILE``, cancel at the plan, mid ``/wide`` and mid ``/deep`` (≤ 200 ms, median of
5), a ``PAGE`` during a search (≤ 50 ms, median of 5) and a scan taking turns.
"""

from __future__ import annotations

import collections
import contextlib
import errno
import heapq
import logging
import multiprocessing
import os
import pickle
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tests.core import oracles as orc
from tests.fakes import export as export_fakes
from tests.fakes import search as search_fakes
from tests.fakes import worker as fake_worker
from tests.services.plain import assert_plain
from tests.timing import limit
from tinyh5.core import decimate as dm
from tinyh5.core import pyramidfile
from tinyh5.core.budget import (
    DECODED_STRINGS,
    HDF5_CACHES,
    MIN_TOTAL,
    READ_SCRATCH,
    WORKER,
    MemoryBudget,
)
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError, ObjectNotFoundError
from tinyh5.core.filehandle import FileKey, LocalH5File
from tinyh5.core.nodeinfo import child_entries, inspect_node, storage_size
from tinyh5.core.pyramidfile import PyramidReader
from tinyh5.core.refs import locate_addresses
from tinyh5.core.slicer import Slicer
from tinyh5.core.util import MiB
from tinyh5.services import grid_jobs, search_scan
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
from tinyh5.services.search_types import SearchDone, SearchHit, SearchPart, SearchSpec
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
    # the cache writer's positioned write: os.pwrite, or os.write after an lseek where there is
    # no os.pwrite (Windows; nothing else in the worker calls os.write)
    call = "pwrite" if pyramidfile._HAS_PWRITE else "write"
    real = getattr(os, call)
    calls = {"n": 0}

    def full_disk(fd: int, data: Any, *offset: int) -> int:
        calls["n"] += 1
        if calls["n"] > 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return int(real(fd, data, *offset))

    monkeypatch.setattr(os, call, full_disk)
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


# ------------------------------------------------------------------ the export (M5a 3.6, 3.7)
EXPORT_ROWS = 300_000  # rows of /col one export writes (about 5 MB of CSV)


def _reference_export(path: Path, spec: Any, out: Path) -> bytes:
    """The same export run in process (``export_jobs`` on a Slicer of its own): its bytes."""
    import dataclasses

    from tinyh5.services import export_jobs as ej
    from tinyh5.services.export_types import part_path

    budget = MemoryBudget(256 * MiB)
    slicer = Slicer(budget)
    other = dataclasses.replace(
        spec, out_path=str(out), part_path=part_path(str(out), spec.export_id + 10_000, 1)
    )
    try:
        with LocalH5File(path, budget) as handle:
            state = export_fakes.plan_with_tiles(slicer, handle, other)
            try:
                while ej.export_step(state, slicer, handle, check=lambda: None):
                    pass
                ej.finish_export(state)
            finally:
                ej.abort_export(state)
    finally:
        slicer.close()
    return out.read_bytes()


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.tinyh5-part"))


def _col_export(path: Path, out: Path, **kw: Any) -> Any:
    kw.setdefault("rows", (0, EXPORT_ROWS))
    return export_fakes.export_spec(path, "/col", out, **kw)


def test_an_export_runs_in_steps_and_replaces_the_target_last(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EXPORT is a plan step, bounded steps with throttled ``DataExportProgress``, the sync
    and the finish as its own last step: the target appears only then, holds the bytes of the
    in-process export, and no part file or reservation is left."""
    from tinyh5.services import export_jobs as ej
    from tinyh5.services.export_types import DataExportDone, DataExportProgress

    monkeypatch.setattr(ej, "EXPORT_PROGRESS_MS", 0.0)
    path, _ = column
    out = tmp_path / "col.csv"
    spec = _col_export(path, out)
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        req = h.request(WOp.EXPORT, path, file_key=_key(path), spec=spec)
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan: the part file exists, the target does not
        assert Path(spec.part_path).exists()
        assert not out.exists()
        steps = 1
        while not _replies_for(h.conn, req.rid):
            if not out.exists():
                assert Path(spec.part_path).exists()
            assert h.loop.run_next()
            steps += 1
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.ok, reply.error
        done = reply.value
        assert isinstance(done, DataExportDone)
        assert (done.export_id, done.rows, done.out_path) == (1, EXPORT_ROWS, str(out))
        assert done.nbytes == out.stat().st_size
        assert running.runs() == [req.rid] * steps
        progress = [p.value for p in h.conn.progress if p.rid == req.rid]
        assert progress
        assert all(isinstance(p, DataExportProgress) for p in progress)
        rows = [p.rows_done for p in progress if isinstance(p, DataExportProgress)]
        assert rows == sorted(rows)
        assert h.conn.sent[-1] is reply
        assert out.read_bytes() == _reference_export(path, spec, tmp_path / "ref.csv")
        assert _parts(tmp_path) == []
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_an_export_interleaves_with_a_scan_and_a_count(
    column: tuple[Path, np.ndarray[Any, Any]], wide: Path, tmp_path: Path
) -> None:
    """EXPORT, SCAN and COUNT at one priority take turns step by step (M4 3.7)."""
    path, _ = column
    out = tmp_path / "col.csv"
    spec = _col_export(path, out, rows=(0, 1 << 17))
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        export = h.request(
            WOp.EXPORT, path, file_key=_key(path), spec=spec, priority=Priority.METADATA
        )
        scan = h.request(
            WOp.SCAN, path, file_key=_key(path), spec=_col_spec(), priority=Priority.METADATA
        )
        count = h.request(WOp.COUNT, wide, group="/wide", priority=Priority.METADATA)
        _run_until_answered(h, export.rid)
        _run_until_answered(h, scan.rid)
        order = running.runs()
        assert order[:4] == [export.rid, scan.rid, count.rid, export.rid]
        first_scan_end = max(i for i, r in enumerate(order) if r == scan.rid)
        assert export.rid in order[order.index(scan.rid) : first_scan_end]
        assert _value(_replies_for(h.conn, count.rid)[0]) == WIDE_LINKS
        assert _replies_for(h.conn, export.rid)[0].ok
        assert _replies_for(h.conn, scan.rid)[0].ok
        assert out.exists()
        assert _parts(tmp_path) == []
    finally:
        h.loop.close_all()


def test_cancel_of_an_export_answers_cancelled_and_deletes_its_part_file(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """A CANCEL read between steps closes the export at once; one read at a ``check()`` inside
    a step stops that step: one ``Cancelled`` reply each, the part file deleted, the target
    never written, nothing reserved."""
    path, _ = column
    h = Harness()
    try:
        out = tmp_path / "between.csv"
        req = h.request(WOp.EXPORT, path, file_key=_key(path), spec=_col_export(path, out))
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert _parts(tmp_path)
        h.conn.put(WRequest(req.rid, WOp.CANCEL))
        h.loop.drain(0.0)
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.error == CANCELLED
        assert _parts(tmp_path) == []
        assert not out.exists()
        assert h.loop.live_steps() == []
        assert h.budget.used(READ_SCRATCH) == 0

        out = tmp_path / "during.csv"
        spec = _col_export(path, out, export_id=2)
        again = h.request(WOp.EXPORT, path, file_key=_key(path), spec=spec)
        h.loop.drain(0.0)
        assert h.loop.run_next()
        conn = h.conn
        start = conn.polls

        def inject(n: int) -> None:
            if n == start + 1:
                conn.put(WRequest(again.rid, WOp.CANCEL))

        conn.poll_hook = inject
        assert h.loop.run_next()
        conn.poll_hook = None
        (stopped,) = _replies_for(conn, again.rid)
        assert stopped.error == CANCELLED
        assert _parts(tmp_path) == []
        assert not out.exists()
        assert h.budget.used(READ_SCRATCH) == 0
        h.slot.value = 0
    finally:
        h.loop.close_all()


def test_a_cancel_between_the_sync_and_the_finish_leaves_the_target_untouched(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """The finish is a step of its own: a CANCEL read after the sync step (the part file
    complete) still deletes the part file and leaves an existing target as it was."""
    from tinyh5.services import export_jobs as ej

    path, _ = column
    out = tmp_path / "keep.csv"
    out.write_bytes(b"old\n")
    spec = _col_export(path, out, rows=(0, 1000))
    h = Harness()
    states: list[Any] = []
    real = ej.plan_export

    def spy(*args: Any, **kw: Any) -> Any:
        state = real(*args, **kw)
        states.append(state)
        return state

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ej, "plan_export", spy)
            req = h.request(WOp.EXPORT, path, file_key=_key(path), spec=spec)
            h.loop.drain(0.0)
            while not states or states[0].last_step != "sync":
                assert h.loop.run_next()
        assert Path(spec.part_path).exists()
        h.conn.put(WRequest(req.rid, WOp.CANCEL))
        h.loop.drain(0.0)
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.error == CANCELLED
        assert out.read_bytes() == b"old\n"
        assert _parts(tmp_path) == []
    finally:
        h.loop.close_all()


def test_close_file_and_close_all_end_live_exports_without_part_files(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """``CLOSE_FILE`` of the export's file between steps answers it ``Cancelled`` before the
    handle closes; ``close_all()`` (the child's ``finally`` at SHUTDOWN) closes a live export
    without a reply. Both delete the part file."""
    path, _ = column
    h = Harness()
    try:
        first = h.request(
            WOp.EXPORT, path, file_key=_key(path), spec=_col_export(path, tmp_path / "a.csv")
        )
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert _parts(tmp_path)
        h.conn.take()
        h.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(path)))
        h.loop.drain(0.0)
        cancelled, usage = h.conn.take()
        assert (cancelled.rid, cancelled.error) == (first.rid, CANCELLED)
        assert (usage.rid, usage.worker_used) == (0, 0)
        assert _parts(tmp_path) == []
        assert h.loop.open_files() == []

        second = h.request(
            WOp.EXPORT,
            path,
            file_key=_key(path),
            spec=_col_export(path, tmp_path / "b.csv", export_id=2),
        )
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert _parts(tmp_path)
        h.conn.put(WRequest(0, WOp.SHUTDOWN))
        h.loop.run()
        assert h.loop.stopped
    finally:
        h.loop.close_all()
    assert _replies_for(h.conn, second.rid) == []
    assert _parts(tmp_path) == []
    assert not (tmp_path / "b.csv").exists()
    assert h.budget.used() == 0
    assert not _has_slicer(h.loop)


def test_a_refused_export_plan_succeeds_after_the_one_retry(
    column: tuple[Path, np.ndarray[Any, Any]],
    wide: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan refused for memory makes room (the files no live step job uses close) and runs
    once more; a COUNT queued on the closed file reopens it when it runs."""
    from tinyh5.core.errors import BudgetExceededError
    from tinyh5.services import export_jobs as ej

    path, _ = column
    real = ej.plan_export
    calls: list[int] = []

    def refuse_once(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise BudgetExceededError(1 << 30, 0, account=READ_SCRATCH)
        return real(*args, **kw)

    monkeypatch.setattr(ej, "plan_export", refuse_once)
    h = Harness()
    try:
        h.request(WOp.COUNT, wide, group="/wide")
        h.run_all()
        out = tmp_path / "room.csv"
        req = h.request(
            WOp.EXPORT,
            path,
            file_key=_key(path),
            spec=_col_export(path, out, rows=(0, 5000)),
            priority=Priority.METADATA,
        )
        count = h.request(WOp.COUNT, wide, group="/wide", priority=Priority.METADATA)
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        assert len(calls) == 2
        assert out.exists()
        assert _value(_run_until_answered(h, count.rid)) == WIDE_LINKS
    finally:
        h.loop.close_all()


def _matrix_file(path: Path) -> tuple[np.ndarray[Any, Any], set[tuple[int, int]]]:
    """A 400 × 600 float32 matrix in 100 × 100 chunks with three written chunks (fill 7)."""
    values = np.full((400, 600), 7.0, dtype=np.float32)
    written = {(0, 0), (1, 4), (3, 5)}
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("/m", shape=(400, 600), dtype="f4", chunks=(100, 100), fillvalue=7)
        for tr, tc in written:
            block = np.arange(100 * 100, dtype=np.float32).reshape(100, 100) + tr * 1000 + tc
            ds[tr * 100 : (tr + 1) * 100, tc * 100 : (tc + 1) * 100] = block
            values[tr * 100 : (tr + 1) * 100, tc * 100 : (tc + 1) * 100] = block
    return values, written


def test_a_matrix_export_gets_the_planes_written_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matrix export plans with ``Slicer.plane_tiles`` of the grid's plane (dims
    ``(row_dim, col_dim)``, the grid's index): only written chunks are read, and the CSV equals
    the export planned without tiles."""
    path = tmp_path / "m.h5"
    values, written = _matrix_file(path)
    asked: list[tuple[Any, ...]] = []
    reads: list[Any] = []
    real_tiles = Slicer.plane_tiles
    real_read = Slicer.read

    def tiles_spy(self: Slicer, handle: Any, p: str, **kw: Any) -> Any:
        asked.append((p, kw["dims"], kw["index"]))
        return real_tiles(self, handle, p, **kw)

    def read_spy(self: Slicer, handle: Any, request: Any) -> Any:
        reads.append(request.selection)
        return real_read(self, handle, request)

    out = tmp_path / "m.csv"
    spec = export_fakes.export_spec(path, "/m", out)
    h = Harness()
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(Slicer, "plane_tiles", tiles_spy)
            mp.setattr(Slicer, "read", read_spy)
            req = h.request(WOp.EXPORT, path, file_key=_key(path), spec=spec)
            reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        assert asked == [("/m", (0, 1), (0, 0))]
        for sel in reads:
            rows, cols = sel
            tile = (rows.start // 100, cols.start // 100)
            assert tile in written, sel
    finally:
        h.loop.close_all()
    rows = [line.split(",") for line in out.read_text().splitlines()]
    assert rows[0] == ["row", *[str(c) for c in range(600)]]
    got = np.array([[float(x) for x in r[1:]] for r in rows[1:]], dtype=np.float32)
    assert np.array_equal(got, values)


def test_an_npy_export_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "m.h5"
    values, _ = _matrix_file(path)
    out = tmp_path / "m.npy"
    spec = export_fakes.export_spec(path, "/m", out, fmt="npy")
    h = Harness()
    try:
        req = h.request(WOp.EXPORT, path, file_key=_key(path), spec=spec)
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
    finally:
        h.loop.close_all()
    loaded = np.load(out)
    assert loaded.dtype == np.float32
    assert np.array_equal(loaded, values)


def test_an_export_needs_its_spec_and_its_refusals_are_plain(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """A wrong spec is a ``ValueError``; the same-file refusal of the plan is a plain reply
    with 5.3's text and leaves no part file."""
    path, _ = column
    h = Harness()
    try:
        bad = h.request(WOp.EXPORT, path, file_key=_key(path), spec=_col_spec())
        same = h.request(
            WOp.EXPORT,
            path,
            file_key=_key(path),
            spec=_col_export(path, path, open_paths=(str(path),), export_id=3),
        )
        replies = h.run_all()
        (wrong,) = [r for r in replies if r.rid == bad.rid]
        assert wrong.error is not None
        assert wrong.error.kind == "ValueError"
        (refused,) = [r for r in replies if r.rid == same.rid]
        assert refused.error is not None
        assert refused.error.user_message == "'col.h5' is an open HDF5 file; choose another name."
        assert _parts(path.parent) == []
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_ping_reports_no_qt_after_an_export_in_a_real_child(
    column: tuple[Path, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    """A spawned worker exports, sends its reply, then PING reports no Qt module."""
    path, _ = column
    out = tmp_path / "child.csv"
    spec = _col_export(path, out, rows=(0, 20_000))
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
        parent.send(WRequest(1, WOp.EXPORT, str(path), _key(path), spec=spec))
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
    exported, ping = replies
    assert exported.ok, exported.error
    assert out.exists()
    assert _value(ping)["qt_modules"] == []
    assert _parts(tmp_path) == []


# ------------------------------------------------------------------ FakeWorker's keep_reply (M5a)
def _toy_steps(log: list[str], steps: int = 3) -> Any:
    """A step handler of ``steps`` steps (each yields its number) that records its end."""

    def handler(request: WRequest, job: Any) -> Any:
        try:
            for k in range(steps):
                job.check()
                yield k + 1
            return "done"
        finally:
            log.append(f"closed {request.rid}")

    return handler


def _fake_with_steps(log: list[str], **kw: Any) -> fake_worker.FakeWorker:
    return fake_worker.FakeWorker(step_jobs={WOp.EXPORT: _toy_steps(log)}, **kw)


def test_fake_worker_keep_reply_answers_a_queued_job_cancelled_first(wide: Path) -> None:
    """Queued mode: a job cancelled with ``keep_reply`` before it ran is answered
    ``Cancelled`` (never inside the call) at the next ``run_pending``, before other jobs; its
    progress callback is dropped. A plain cancel still answers nothing."""
    replies: list[WReply] = []
    worker = fake_worker.FakeWorker()
    try:
        count = worker.submit(
            WOp.COUNT, file_path=str(wide), file_key=NO_KEY, group="/wide", on_reply=replies.append
        )
        kept = worker.submit(
            WOp.COUNT, file_path=str(wide), file_key=NO_KEY, group="/wide", on_reply=replies.append
        )
        dropped = worker.submit(
            WOp.COUNT, file_path=str(wide), file_key=NO_KEY, group="/wide", on_reply=replies.append
        )
        worker.cancel(kept, keep_reply=True)
        worker.cancel(dropped)
        assert replies == []
        assert worker.kept_cancels == [kept]
        assert [r.rid for r in worker.pending()] == [kept, count]
        worker.run_pending()
        assert [r.rid for r in replies] == [kept, count]
        assert replies[0].error == CANCELLED
        assert replies[1].value == WIDE_LINKS
    finally:
        worker.close()


def test_fake_worker_keep_reply_of_a_step_job_closes_it_and_answers_cancelled() -> None:
    """Between steps: the generator is closed and the job answered ``Cancelled`` at its next
    turn; from inside a step (its progress callback) the step ends first, then the same; no
    progress after the cancel."""
    log: list[str] = []
    replies: list[WReply] = []
    progress: list[WProgress] = []
    worker = _fake_with_steps(log)
    try:
        rid = worker.submit(
            WOp.EXPORT,
            file_path="",
            file_key=NO_KEY,
            on_reply=replies.append,
            on_progress=progress.append,
        )
        worker.run_pending(max_jobs=1)
        assert [p.value for p in progress] == [1]
        worker.cancel(rid, keep_reply=True)
        worker.run_pending()
        assert [(r.rid, r.error) for r in replies] == [(rid, CANCELLED)]
        assert log == [f"closed {rid}"]
        assert [p.value for p in progress] == [1]

        def cancel_inside(p: WProgress) -> None:
            progress.append(p)
            worker.cancel(p.rid, keep_reply=True)

        other = worker.submit(
            WOp.EXPORT,
            file_path="",
            file_key=NO_KEY,
            on_reply=replies.append,
            on_progress=cancel_inside,
        )
        worker.run_pending()
        assert [(r.rid, r.error) for r in replies][-1] == (other, CANCELLED)
        assert log[-1] == f"closed {other}"
        assert [p.value for p in progress if p.rid == other] == [1]
    finally:
        worker.close()


def test_fake_worker_keep_reply_delivers_a_held_result_and_restarts_answer_restarted() -> None:
    """A reply made before the cancel (held) is still delivered; a restart or kill answers a
    job cancelled with ``keep_reply`` ``WORKER_RESTARTED``, a crash ``WorkerCrashed``."""
    log: list[str] = []
    replies: list[WReply] = []
    worker = _fake_with_steps(log)
    try:
        worker.hold(WOp.EXPORT)
        held = worker.submit(WOp.EXPORT, file_path="", file_key=NO_KEY, on_reply=replies.append)
        worker.run_pending()
        assert replies == []
        worker.cancel(held, keep_reply=True)
        assert worker.release_held() == 1
        assert [(r.rid, r.value) for r in replies] == [(held, "done")]

        restarted = worker.submit(
            WOp.EXPORT, file_path="", file_key=NO_KEY, on_reply=replies.append
        )
        worker.run_pending(max_jobs=1)
        worker.cancel(restarted, keep_reply=True)
        worker.kill()
        assert replies[-1].rid == restarted
        assert replies[-1].error == fake_worker.WORKER_RESTARTED

        crashed = worker.submit(WOp.EXPORT, file_path="", file_key=NO_KEY, on_reply=replies.append)
        worker.run_pending(max_jobs=1)
        worker.cancel(crashed, keep_reply=True)
        worker.crash()
        assert replies[-1].rid == crashed
        assert replies[-1].error == fake_worker.WORKER_CRASHED
        assert len(replies) == 3
    finally:
        worker.close()


def test_fake_worker_keep_reply_in_deferred_mode(qtbot: Any) -> None:
    log: list[str] = []
    replies: list[WReply] = []
    worker = _fake_with_steps(log, mode="deferred")
    try:
        rid = worker.submit(WOp.EXPORT, file_path="", file_key=NO_KEY, on_reply=replies.append)
        worker.cancel(rid, keep_reply=True)
        assert replies == []
        qtbot.waitUntil(lambda: bool(replies), timeout=5_000)
        assert [(r.rid, r.error) for r in replies] == [(rid, CANCELLED)]
        qtbot.wait(20)
        assert len(replies) == 1
    finally:
        worker.close()


def _edge_file(path: Path) -> list[str]:
    """Datasets of the edge cases an export meets; their paths."""
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "zero_matrix", shape=(0, 64), maxshape=(None, 64), dtype="f4", chunks=(16, 16)
        )
        f.create_dataset("null", data=h5py.Empty("f8"))
        f.create_dataset("scalar", data=np.float64(2.5))
        f.create_dataset("big_endian", data=np.arange(50, dtype=">f8") / 3)
        f.create_dataset("u64", data=np.array([2**64 - 1, 2**63, 0, 2**64 - 2], dtype="u8"))
        nan = np.full((20, 30), np.nan, dtype="f4")
        f.create_dataset("all_nan", data=nan, chunks=(10, 10))
        f.create_dataset("unwritten", shape=(40, 50), dtype="i2", chunks=(10, 10), fillvalue=-7)
        rec = np.zeros(6, dtype=[("a", "i4"), ("b", [("x", "f8"), ("y", "S3")])])
        rec["a"] = np.arange(6)
        rec["b"]["x"] = np.linspace(0, 1, 6)
        rec["b"]["y"] = [b"p,q", b'"r"', b"s", b"t", b"u", b"v"]
        f.create_dataset("records", data=rec)
        f.create_dataset(
            "text",
            data=np.array(["plain", "a,b", 'q"t', "line\nbreak", "", "温度"], dtype=object),
            dtype=h5py.string_dtype(),
        )
        f.create_dataset("inf", data=np.array([np.inf, -np.inf, 1.0, np.nan], dtype="f8"))
    return [
        "/zero_matrix", "/null", "/scalar", "/big_endian", "/u64", "/all_nan", "/unwritten",
        "/records", "/text", "/inf",
    ]  # fmt: skip


@pytest.mark.parametrize("fmt", ["csv", "npy"])
def test_edge_case_exports_through_the_worker_equal_the_in_process_ones(
    tmp_path: Path, fmt: str
) -> None:
    """Every edge case answers through the worker as the in-process export does: the same
    bytes, or the same refusal (NPY of variable-length text); no part file is left."""
    path = tmp_path / "edge.h5"
    datasets = _edge_file(path)
    h = Harness()
    try:
        for k, name in enumerate(datasets, start=1):
            out = tmp_path / f"{name.strip('/')}.{fmt}"
            spec = export_fakes.export_spec(path, name, out, fmt=fmt, export_id=k)  # type: ignore[arg-type]
            req = h.request(WOp.EXPORT, path, file_key=_key(path), spec=spec)
            reply = _run_until_answered(h, req.rid)
            ref = tmp_path / f"ref{k}.{fmt}"
            try:
                want: bytes | str = _reference_export(path, spec, ref)
            except Exception as exc:
                want = str(getattr(exc, "user_message", exc))
            if isinstance(want, bytes):
                assert reply.ok, (name, reply.error)
                assert out.read_bytes() == want, name
            else:
                assert reply.error is not None, name
                assert reply.error.user_message == want, name
                assert not out.exists()
        assert _parts(tmp_path) == []
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


# ------------------------------------------------------------------ the image's step jobs (M5a 3.7)
#: Written chunk (tile row, tile column) of ``/sparse`` the regions centre on (8.6).
SPARSE_TILE = (512, 64)
SPARSE_CHUNK = 1024


def _image_shape(path: Path, dataset: str) -> tuple[Any, tuple[int, ...]]:
    from tinyh5.services.image_types import ImageShape, image_shape

    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            info = slicer.info(handle, dataset)
    finally:
        slicer.close()
    shape = image_shape(info)
    assert isinstance(shape, ImageShape), shape
    return shape, tuple(0 for _ in info.shape or ())


def _overview_spec(path: Path, dataset: str, *, build_id: int = 1) -> Any:
    """The ``OverviewSpec`` ``ImageService`` sends for ``dataset`` (default factors)."""
    from tinyh5.core.imaging import OVERVIEW_MAX_PIXELS, SQUARE_MAX_ASPECT, overview_factors
    from tinyh5.services.image_types import OverviewSpec

    shape, index = _image_shape(path, dataset)
    budget = MemoryBudget(64 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            dims = slicer.info(handle, dataset).shape
    finally:
        slicer.close()
    assert dims is not None
    rows, cols = int(dims[shape.row_dim]), int(dims[shape.col_dim])
    channels = int(dims[shape.channel_dim]) if shape.channel_dim is not None else 0
    square = max(rows, cols) <= SQUARE_MAX_ASPECT * min(rows, cols)
    factors = overview_factors(rows, cols, OVERVIEW_MAX_PIXELS, square=square)
    return OverviewSpec(
        ("image", 0), 1, build_id, dataset, shape, index, Selector.ABS, rows, cols, channels,
        factors, 0.0,
    )  # fmt: skip


def _sparse_region(path: Path, tiles: int, k: int, *, seq: int = 1, rows0: int = 0) -> Any:
    """A region of ``tiles`` × ``tiles`` chunks of ``/sparse`` from the chunk before
    :data:`SPARSE_TILE` (``rows0`` chunk rows lower), at ``kr = kc = k``."""
    from tinyh5.services.image_types import RegionRequest

    shape, index = _image_shape(path, "/sparse")
    r0 = (SPARSE_TILE[0] - 1 + rows0) * SPARSE_CHUNK
    c0 = (SPARSE_TILE[1] - 1) * SPARSE_CHUNK
    span = tiles * SPARSE_CHUNK
    return RegionRequest(
        ("image", 0), 1, seq, 1, "/sparse", shape, index, Selector.ABS, r0, r0 + span, c0,
        c0 + span, k, k, None,
    )  # fmt: skip


def _overview_in_process(path: Path, spec: Any) -> tuple[np.ndarray[Any, Any], int | float]:
    """``image_scan``'s overview of ``spec`` built in process: (residuals, offset)."""
    import time

    from tests.fakes import image_steps
    from tinyh5.services import image_scan as isc

    budget = MemoryBudget(512 * MiB)
    slicer = Slicer(budget)
    parts: list[Any] = []
    try:
        with LocalH5File(path, budget) as handle:
            column, tiles = image_steps.image_inputs(
                slicer, handle, spec.path, spec.shape, spec.index
            )
            state = isc.plan_overview(slicer, handle, spec, column=column, tiles=tiles)
            try:
                while isc.overview_step(state, slicer, handle, check=lambda: None):
                    part = isc.overview_part(state, now=time.monotonic(), force=True)
                    if part is not None:
                        parts.append(part)
                part = isc.overview_part(state, now=time.monotonic(), force=True)
                if part is not None:
                    parts.append(part)
                parts += list(isc.overview_done(state).parts)
            finally:
                isc.close_overview(state)
    finally:
        slicer.close()
    return _assemble(parts), parts[0].offset


def _region_in_process(path: Path, request: Any) -> Any:
    """The region read on the I/O route in process (``keep_rows=True``): its result."""
    from tests.fakes import image_steps
    from tinyh5.services import image_scan as isc

    budget = MemoryBudget(1024 * MiB)
    slicer = Slicer(budget)
    try:
        with LocalH5File(path, budget) as handle:
            column, tiles = image_steps.image_inputs(
                slicer, handle, request.path, request.shape, request.index
            )
            state = isc.plan_region(
                slicer, handle, request, column=column, tiles=tiles, keep_rows=True
            )
            try:
                while isc.region_step(state, slicer, handle, check=lambda: None):
                    pass
                return isc.region_result(state, route="io")
            finally:
                isc.close_region(state)
    finally:
        slicer.close()


def _assemble(parts: list[Any]) -> np.ndarray[Any, Any]:
    """Rows of ``parts`` (``row0``, ``values``) placed in one array, every row exactly once."""
    parts = [p for p in parts if p.values.shape[0]]
    rows = sum(int(p.values.shape[0]) for p in parts)
    first = parts[0].values
    out = np.full((rows, *first.shape[1:]), np.nan if first.dtype.kind == "f" else 0, first.dtype)
    seen = np.zeros(rows, dtype=np.int64)
    for p in parts:
        n = int(p.values.shape[0])
        out[p.row0 : p.row0 + n] = p.values
        seen[p.row0 : p.row0 + n] += 1
    assert bool(np.all(seen == 1))
    return out


def _same(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> bool:
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def _share(parent: int) -> int:
    return MemoryBudget(parent).limit(WORKER)


def test_an_image_overview_runs_in_steps_with_its_parts_and_done(zoo: Path) -> None:
    """``IMAGE_OVERVIEW`` of ``/images/large``: a plan step, one read per step with an
    ``OverviewPart`` per due step, then the ``OverviewDone``; every row once, equal to the
    in-process build; nothing reserved afterwards."""
    from tinyh5.services.image_types import OverviewDone, OverviewPart

    spec = _overview_spec(zoo, "/images/large")
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        req = h.request(WOp.IMAGE_OVERVIEW, zoo, file_key=_key(zoo), spec=spec)
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        done = reply.value
        assert isinstance(done, OverviewDone)
        assert (done.build_id, done.rows_total) == (1, 2048)
        progress: list[Any] = [p.value for p in h.conn.progress if p.rid == req.rid]
        assert progress
        assert all(isinstance(p, OverviewPart) for p in progress)
        rows = [p.rows_done for p in progress]
        assert rows == sorted(rows)
        steps = running.runs().count(req.rid)
        # the plan, then one step per band of 512 rows: its four 256 KiB chunks are batched
        # into one read (tiles under 1 MiB, up to 8 MiB)
        assert steps == 1 + 4
        got = _assemble([*progress, *done.parts])
        want, offset = _overview_in_process(zoo, spec)
        assert {p.offset for p in [*progress, *done.parts]} == {offset}
        assert _same(got, want)
        assert done.stats.exact
        assert done.stats.n_finite == 2048 * 2048
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_a_worker_region_streams_one_part_per_band_and_holds_one_band(series: Path) -> None:
    """``IMAGE_REGION`` of ``/sparse`` at ``kr = kc = 2`` (4 × 4 chunks, three written; the
    512 MiB budget's worker share): one ``WProgress(RegionPart)`` per band of 1,024 data rows
    (512 output rows), every output row once, equal to the I/O route's read; between steps the
    child holds at most the band accumulator, a band's output and one band of finished rows;
    the reply is the ``RegionResult`` without values. A region whose bands hold no written
    chunk (finished by the plan) still goes out one band per part."""
    from tinyh5.services.image_types import RegionPart, RegionResult

    h = Harness(budget_total=_share(512 * MiB))
    try:
        request = _sparse_region(series, 4, 2, seq=5)
        req = h.request(WOp.IMAGE_REGION, series, file_key=_key(series), spec=request)
        h.loop.drain(0.0)
        held: list[int] = []
        while not _replies_for(h.conn, req.rid):
            assert h.loop.run_next()
            held.append(h.budget.used(READ_SCRATCH))
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.ok, reply.error
        result = reply.value
        assert isinstance(result, RegionResult)
        assert (result.route, result.values, result.seq, result.kr) == ("worker", None, 5, 2)
        parts: list[Any] = [p.value for p in h.conn.progress if p.rid == req.rid]
        assert all(isinstance(p, RegionPart) and p.seq == 5 for p in parts)
        assert len(parts) == 4
        assert all(p.values.shape[0] <= SPARSE_CHUNK // 2 for p in parts)
        want = _region_in_process(series, request)
        assert {p.offset for p in parts} == {want.offset}
        assert _same(_assemble(parts), want.values)
        band = (SPARSE_CHUNK // 2) * 2048 * 4  # one band of output rows, float32
        assert max(held) <= 8 * MiB + band + band  # accumulator + band output + rows
        assert h.budget.used(READ_SCRATCH) == 0

        fill = _sparse_region(series, 4, 2, seq=6, rows0=-200)  # chunk rows 311..314: no data
        req = h.request(WOp.IMAGE_REGION, series, file_key=_key(series), spec=fill)
        _run_until_answered(h, req.rid)
        parts = [p.value for p in h.conn.progress if p.rid == req.rid]
        assert [p.values.shape[0] for p in parts] == [512, 512, 512, 512]
        assert sorted(p.row0 for p in parts) == [0, 512, 1024, 1536]
        assert all(bool(np.all(p.values == 0)) for p in parts)  # residual 0 of the fill
        assert {p.offset for p in parts} == {-1.0}
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_image_jobs_interleave_with_a_scan_and_a_count(
    series: Path, column: tuple[Path, np.ndarray[Any, Any]], wide: Path
) -> None:
    """IMAGE_OVERVIEW, IMAGE_REGION, SCAN and COUNT at one priority take turns step by step
    (M4 3.7); each answers, with nothing reserved afterwards."""
    path, _ = column
    h = Harness(budget_total=_share(512 * MiB))
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        meta = Priority.METADATA
        overview = h.request(
            WOp.IMAGE_OVERVIEW, series, file_key=_key(series),
            spec=_overview_spec(series, "/sparse"), priority=meta,
        )  # fmt: skip
        region = h.request(
            WOp.IMAGE_REGION, series, file_key=_key(series), spec=_sparse_region(series, 2, 2),
            priority=meta,
        )  # fmt: skip
        scan = h.request(WOp.SCAN, path, file_key=_key(path), spec=_col_spec(), priority=meta)
        count = h.request(WOp.COUNT, wide, group="/wide", priority=meta)
        for rid in (overview.rid, region.rid, scan.rid):
            reply = _run_until_answered(h, rid)
            assert reply.ok, reply.error
        order = running.runs()
        assert order[:5] == [overview.rid, region.rid, scan.rid, count.rid, overview.rid]
        assert order[5:7] == [region.rid, scan.rid]
        assert _value(_replies_for(h.conn, count.rid)[0]) == WIDE_LINKS
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


@pytest.mark.parametrize("op", [WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION])
def test_cancel_of_an_image_job_answers_cancelled_and_frees_its_state(
    series: Path, op: WOp
) -> None:
    """A CANCEL read between steps closes the job at once; one read at a ``check()`` inside a
    step stops that step: one ``Cancelled`` reply each, its reservation returned."""
    h = Harness(budget_total=_share(512 * MiB))

    def spec() -> Any:
        if op is WOp.IMAGE_OVERVIEW:
            return _overview_spec(series, "/sparse")
        return _sparse_region(series, 3, 2)

    try:
        req = h.request(op, series, file_key=_key(series), spec=spec())
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan
        assert h.loop.run_next()
        assert h.loop.live_steps() == [req.rid]
        h.conn.put(WRequest(req.rid, WOp.CANCEL))
        h.loop.drain(0.0)
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.error == CANCELLED
        assert h.loop.live_steps() == []
        assert h.budget.used(READ_SCRATCH) == 0

        again = h.request(op, series, file_key=_key(series), spec=spec())
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan
        conn = h.conn
        start = conn.polls

        def inject(n: int) -> None:
            if n == start + 1:
                conn.put(WRequest(again.rid, WOp.CANCEL))

        conn.poll_hook = inject
        assert h.loop.run_next()
        conn.poll_hook = None
        (stopped,) = _replies_for(conn, again.rid)
        assert stopped.error == CANCELLED
        assert h.loop.live_steps() == []
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_close_file_and_close_all_end_live_image_jobs(series: Path) -> None:
    """``CLOSE_FILE`` of their file between steps answers both image jobs ``Cancelled`` before
    the handle closes; ``close_all()`` (the child's ``finally`` at SHUTDOWN) closes live ones
    without a reply. Nothing stays reserved."""
    h = Harness(budget_total=_share(512 * MiB))
    try:
        overview = h.request(
            WOp.IMAGE_OVERVIEW, series, file_key=_key(series),
            spec=_overview_spec(series, "/sparse"),
        )  # fmt: skip
        region = h.request(
            WOp.IMAGE_REGION, series, file_key=_key(series), spec=_sparse_region(series, 3, 2)
        )
        h.loop.drain(0.0)
        for _ in range(4):
            assert h.loop.run_next()
        assert sorted(h.loop.live_steps()) == sorted([overview.rid, region.rid])
        h.conn.take()
        h.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(series)))
        h.loop.drain(0.0)
        replies = h.conn.take()
        assert {(r.rid, r.error) for r in replies[:2]} == {
            (overview.rid, CANCELLED),
            (region.rid, CANCELLED),
        }
        assert (replies[-1].rid, replies[-1].worker_used) == (0, 0)
        assert h.loop.open_files() == []
        assert h.budget.used() == 0

        later = h.request(
            WOp.IMAGE_REGION, series, file_key=_key(series), spec=_sparse_region(series, 3, 2)
        )
        h.loop.drain(0.0)
        assert h.loop.run_next()
        assert h.loop.run_next()
        assert h.loop.live_steps() == [later.rid]
        h.conn.put(WRequest(0, WOp.SHUTDOWN))
        h.loop.run()
        assert h.loop.stopped
    finally:
        h.loop.close_all()
    assert _replies_for(h.conn, later.rid) == []
    assert h.budget.used() == 0
    assert not _has_slicer(h.loop)


@pytest.mark.parametrize("which", ["plan_overview", "plan_region"])
def test_a_refused_image_plan_succeeds_after_the_one_retry(
    series: Path, wide: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    """A plan refused for memory makes room (the files no live step job uses close) and runs
    once more; a COUNT queued on the closed file reopens it when it runs."""
    from tinyh5.core.errors import BudgetExceededError
    from tinyh5.services import image_scan as isc

    real = getattr(isc, which)
    calls: list[int] = []

    def refuse_once(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise BudgetExceededError(1 << 30, 0, account=READ_SCRATCH)
        return real(*args, **kw)

    monkeypatch.setattr(isc, which, refuse_once)
    h = Harness(budget_total=_share(512 * MiB))
    try:
        h.request(WOp.COUNT, wide, group="/wide")
        h.run_all()
        if which == "plan_overview":
            op, spec = WOp.IMAGE_OVERVIEW, _overview_spec(series, "/sparse")
        else:
            op, spec = WOp.IMAGE_REGION, _sparse_region(series, 2, 2)
        req = h.request(op, series, file_key=_key(series), spec=spec, priority=Priority.METADATA)
        count = h.request(WOp.COUNT, wide, group="/wide", priority=Priority.METADATA)
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        assert len(calls) == 2
        assert _value(_run_until_answered(h, count.rid)) == WIDE_LINKS
    finally:
        h.loop.close_all()


def test_a_region_refused_for_memory_is_a_plain_budget_error(series: Path) -> None:
    """At the 256 MiB budget's worker share (38.4 MiB) the child's file holds 12.5 MiB and one
    8 MiB gzip chunk of ``/sparse`` is priced at 24 MiB (its chunk cache is smaller than the
    chunk), so no ``kr = kc = 2`` region accumulator fits: the reply is the
    ``BudgetExceededError`` with its ``required_raise``, after the one retry; nothing stays
    reserved and the next job runs. The overview of ``/sparse`` (a tiny accumulator) fits."""
    h = Harness(budget_total=_share(256 * MiB))
    try:
        req = h.request(
            WOp.IMAGE_REGION, series, file_key=_key(series), spec=_sparse_region(series, 3, 2)
        )
        reply = _run_until_answered(h, req.rid)
        assert not reply.ok
        assert reply.error is not None
        assert reply.error.kind == "BudgetExceededError"
        assert not reply.error.internal
        raise_bytes = reply.error.get("required_raise")
        assert isinstance(raise_bytes, int)
        assert raise_bytes > 0
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
        build = h.request(
            WOp.IMAGE_OVERVIEW, series, file_key=_key(series),
            spec=_overview_spec(series, "/sparse"),
        )  # fmt: skip
        done = _run_until_answered(h, build.rid)
        assert done.ok, done.error
    finally:
        h.loop.close_all()


def test_image_jobs_need_their_spec(series: Path) -> None:
    h = Harness()
    try:
        bad = h.request(WOp.IMAGE_OVERVIEW, series, file_key=_key(series), spec=_col_spec())
        worse = h.request(
            WOp.IMAGE_REGION, series, file_key=_key(series), spec=_overview_spec(series, "/sparse")
        )
        replies = {r.rid: r for r in h.run_all()}
        for rid, name in ((bad.rid, "OverviewSpec"), (worse.rid, "RegionRequest")):
            error = replies[rid].error
            assert error is not None
            assert error.kind == "ValueError"
            assert name in error.detail
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_ping_reports_no_qt_after_image_jobs_in_a_real_child(zoo: Path, series: Path) -> None:
    """A spawned worker (512 MiB budget's share) builds an overview and streams a region,
    sends their replies, then PING reports no Qt module."""
    from tinyh5.services.image_types import OverviewDone, RegionPart, RegionResult

    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    slot = ctx.Value("q", 0, lock=False)
    running = ctx.Value("q", 0, lock=False)
    process = ctx.Process(
        target=worker_main,
        args=(child, slot, _share(512 * MiB), running),
        name="tinyh5-worker-test",
    )
    process.start()
    child.close()
    messages: list[object] = []

    def until(rid: int) -> None:
        while not any(isinstance(m, WReply) and m.rid == rid for m in messages):
            assert parent.poll(60.0), "the child did not answer"
            messages.append(parent.recv())

    try:
        spec = _overview_spec(zoo, "/images/large")
        parent.send(WRequest(1, WOp.IMAGE_OVERVIEW, str(zoo), _key(zoo), spec=spec))
        until(1)
        region = _sparse_region(series, 4, 2)
        parent.send(WRequest(2, WOp.IMAGE_REGION, str(series), _key(series), spec=region))
        until(2)
        parent.send(WRequest(3, WOp.PING))
        until(3)
    finally:
        with contextlib.suppress(OSError):
            parent.send(WRequest(0, WOp.SHUTDOWN))
        process.join(10.0)
        if process.is_alive():
            process.kill()
            process.join(5.0)
        parent.close()
    replies = {m.rid: m for m in messages if isinstance(m, WReply) and m.rid}
    assert isinstance(replies[1].value, OverviewDone), replies[1].error
    assert isinstance(replies[2].value, RegionResult), replies[2].error
    parts = [m.value for m in messages if isinstance(m, WProgress) and m.rid == 2]
    assert len(parts) == 4
    assert all(isinstance(p, RegionPart) for p in parts)
    assert _value(replies[3])["qt_modules"] == []


# ------------------------------------------------------------------ the whole-file search (M5b)
#: Priority of a search (the service submits it at METADATA, contract 3.3 #1).
SEARCH_PRIORITY = int(Priority.METADATA)
#: Times each real-child timing is measured (8.1.2: the strict median of 5).
TIMING_RUNS = 5


def _search_spec(text: str, search_id: int = 1, **kw: Any) -> SearchSpec:
    names = bool(kw.pop("attr_names", False))
    values = bool(kw.pop("attr_values", False))
    return SearchSpec(search_id, text, names, values, **kw)


def _search(h: Harness, path: Path, text: str, **kw: Any) -> WRequest:
    return h.request(
        WOp.SEARCH,
        path,
        file_key=_key(path),
        spec=_search_spec(text, **kw),
        priority=SEARCH_PRIORITY,
    )


def _search_parts(conn: FakeConn, rid: int) -> list[SearchPart]:
    parts = [p.value for p in conn.progress if p.rid == rid]
    assert all(isinstance(p, SearchPart) for p in parts)
    return cast("list[SearchPart]", parts)


def _found(parts: list[SearchPart], done: SearchDone) -> list[SearchHit]:
    return [h for p in parts for h in p.hits] + list(done.hits)


def _same_counters(done: SearchDone, other: SearchDone) -> None:
    fields = ("links", "groups", "objects", "errors", "error_samples", "stopped")
    assert [getattr(done, f) for f in fields] == [getattr(other, f) for f in fields]


@pytest.mark.parametrize(
    ("fixture", "text", "attr_names", "attr_values"),
    [
        ("zoo", "temp", False, False),
        ("zoo", "a", True, True),
        ("wide_group", "c00", False, False),  # stops at 10,000 results
        ("wide_group", "/deep/l1*", False, False),  # a path-scope glob
    ],
)
def test_a_search_is_a_step_job_equal_to_the_in_process_search(
    fixtures: FixtureStore, fixture: str, text: str, attr_names: bool, attr_values: bool
) -> None:
    """``SEARCH`` (contract 3.7): the plan, then steps whose ``SearchPart`` messages and the
    ``SearchDone`` reply carry exactly the hits, in order, and the counters of the same search
    run in process (``tests/fakes/search.py``); every message crosses the pipe as plain data
    (``FakeConn``); the walk's lease is released at the end."""
    path = fixtures.path(fixture, f"{fixture}.h5")
    spec = _search_spec(text, attr_names=attr_names, attr_values=attr_values)
    h = Harness()
    try:
        req = h.request(WOp.SEARCH, path, file_key=_key(path), spec=spec, priority=SEARCH_PRIORITY)
        reply = _run_until_answered(h, req.rid)
        assert reply.ok, reply.error
        done = reply.value
        assert isinstance(done, SearchDone)
        assert done.search_id == spec.search_id
        parts = _search_parts(h.conn, req.rid)
        assert all(p.search_id == spec.search_id for p in parts)
        expected = search_fakes.run_search(path, spec)
        assert _found(parts, done) == expected.hits()
        _same_counters(done, expected.done)
        if text == "c00":
            assert (len(_found(parts, done)), done.stopped) == (10_000, "results")
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_search_parts_follow_the_walk(wide: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a part due at every check (``SEARCH_PROGRESS_MS`` 0), every step sends one
    ``SearchPart``: links never go back, ``current`` names the group being walked, and the
    parts' hits plus the reply's are the whole result."""
    monkeypatch.setattr(search_scan, "SEARCH_PROGRESS_MS", 0)
    h = Harness()
    try:
        req = _search(h, wide, "c001")
        reply = _run_until_answered(h, req.rid)
        done = reply.value
        assert isinstance(done, SearchDone), reply.error
        parts = _search_parts(h.conn, req.rid)
        assert len(parts) >= 10
        links = [p.links for p in parts] + [done.links]
        assert links == sorted(links)
        assert {p.current for p in parts} >= {"/wide"}
        assert any(p.current.startswith(("/deep", "…")) for p in parts)
        hits = _found(parts, done)
        assert [x.path for x in hits] == [
            x.path for x in search_fakes.run_search(wide, _search_spec("c001")).hits()
        ]
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_ping_reports_a_live_search_lease_and_none_after_it(
    wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PING's ``read_scratch`` and ``steps_live`` (the memory session's step 11 checks the
    child's search lease with them): between two steps of a search they show its lease and the
    live job; after its ``SearchDone`` both are 0."""
    monkeypatch.setattr(search_scan, "SEARCH_PROGRESS_MS", 0)  # a part (a step end) per check
    h = Harness()
    try:
        req = _search(h, wide, "c001")
        for _ in range(100):
            h.loop.drain(0.0)
            assert h.loop.run_next()
            if _search_parts(h.conn, req.rid):
                break
        assert _search_parts(h.conn, req.rid), "no step of the search ended"
        assert not _replies_for(h.conn, req.rid), "the search ended in one step"
        ping = h.request(WOp.PING)
        live = _value(_run_until_answered(h, ping.rid))
        assert not _replies_for(h.conn, req.rid), "the PING waited for the whole search"
        assert live["steps_live"] == 1, live
        assert live["read_scratch"] > 0, live
        done = _run_until_answered(h, req.rid)
        assert isinstance(done.value, SearchDone), done.error
        ping = h.request(WOp.PING)
        ended = _value(_run_until_answered(h, ping.rid))
        assert (ended["read_scratch"], ended["steps_live"]) == (0, 0), ended
    finally:
        h.loop.close_all()


def test_waiting_jobs_count_only_live_entries(
    wide: Path, zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.7: ``better_waiting`` / ``others_waiting`` asked during a search step ignore a
    cancelled VISIBLE job, a stale VISIBLE entry of the search itself and one of another job
    queued under a newer ``seq``; that other job's live METADATA entry counts for
    ``others_waiting`` only. Both drain the pipe: the jobs arrive during the step."""
    asked: list[tuple[bool, bool]] = []
    real = search_scan.yield_due
    h = Harness()
    search: WRequest | None = None
    count_rid, cancelled_rid = 91, 90

    def spy(walked_ms: float, skip_ms: float, **callbacks: Callable[[], bool]) -> bool:
        assert search is not None
        if not asked:
            h.conn.put(WRequest(cancelled_rid, WOp.COUNT, str(zoo), _key(zoo), group="/"))
            h.conn.put(WRequest(cancelled_rid, WOp.CANCEL))
            h.conn.put(WRequest(count_rid, WOp.COUNT, str(wide), _key(wide), group="/wide",
                                priority=SEARCH_PRIORITY))  # fmt: skip
            h.loop.drain(0.0)
            heapq.heappush(h.loop._heap, (0, 0, 0, search.rid))  # an older seq of the search
            heapq.heappush(h.loop._heap, (0, 0, 0, count_rid))  # an older seq of the count
        asked.append((callbacks["better_waiting"](), callbacks["others_waiting"]()))
        return real(walked_ms, skip_ms, **callbacks)

    monkeypatch.setattr(search_scan, "yield_due", spy)
    try:
        search = _search(h, wide, "c00x")
        reply = _run_until_answered(h, search.rid)
        assert isinstance(reply.value, SearchDone), reply.error
        assert asked, "the yield rule was never asked"
        assert asked[0] == (False, True)  # the count waits at the same priority
        assert not any(better for better, _ in asked)
        assert [r.error for r in _replies_for(h.conn, cancelled_rid)] == [CANCELLED]
        order = [r.rid for r in h.conn.replies if r.rid in (count_rid, search.rid)]
        assert order == [count_rid, search.rid]  # rule (b): the count ran between two steps
        assert _value(_replies_for(h.conn, count_rid)[0]) == WIDE_LINKS
        assert asked[-1] == (False, False)  # only stale entries were left
    finally:
        h.loop.close_all()


def test_a_page_sent_during_a_search_step_ends_it_at_the_next_check(wide: Path) -> None:
    """Rule (a): a VISIBLE ``PAGE`` read at a check of a walking step (no restart skip yet)
    ends that step; the page is answered before the search's next step and the search goes
    on to the same result."""
    h = Harness()
    try:
        search = _search(h, wide, "c0001")
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan
        conn = h.conn
        start = conn.polls
        page_rid = 77

        def inject(n: int) -> None:
            if n == start + 3:
                conn.put(WRequest(page_rid, WOp.PAGE, str(wide), _key(wide), group="/wide"))

        conn.poll_hook = inject
        assert h.loop.run_next()  # a walking step: it ends at the check after the page
        conn.poll_hook = None
        first = _search_parts(conn, search.rid)
        assert len(first) == 1
        assert _replies_for(conn, page_rid) == []
        assert h.loop.run_next()  # the page, before the search's next step
        (page,) = _replies_for(conn, page_rid)
        assert len(_value(page)[0]) == WORKER_PAGE_SIZE
        reply = _run_until_answered(h, search.rid)
        done = reply.value
        assert isinstance(done, SearchDone), reply.error
        assert first[0].links < done.links
        expected = search_fakes.run_search(wide, _search_spec("c0001"))
        assert _found(_search_parts(conn, search.rid), done) == expected.hits()
    finally:
        h.loop.close_all()


def test_a_heap_full_of_stale_entries_is_compacted(wide: Path) -> None:
    """100 cancelled VISIBLE jobs leave 100 dead heap entries; the first ``better_waiting``
    finds no live better job and rebuilds the heap without them, keeping the live one."""
    h = Harness()
    try:
        doomed = [h.request(WOp.COUNT, wide, group="/wide", priority=0) for _ in range(100)]
        keep = h.request(WOp.COUNT, wide, group="/wide", priority=SEARCH_PRIORITY)
        h.loop.drain(0.0)
        for req in doomed:
            h.conn.put(WRequest(req.rid, WOp.CANCEL))
        h.loop.drain(0.0)
        assert len(h.conn.take()) == 100  # each answered Cancelled at once
        assert len(h.loop._heap) == 101
        assert not h.loop.better_waiting(SEARCH_PRIORITY)
        assert len(h.loop._heap) == 1
        assert h.loop.others_waiting()
        assert h.loop.better_waiting(SEARCH_PRIORITY + 1)
        assert [r.rid for r in h.loop.pending()] == [keep.rid]
        (reply,) = h.run_all()
        assert (reply.rid, _value(reply)) == (keep.rid, WIDE_LINKS)
        assert not h.loop.others_waiting()
    finally:
        h.loop.close_all()


def test_a_cancel_mid_step_answers_cancelled_and_frees_the_walk(wide: Path) -> None:
    """A CANCEL read at a check inside a walking step, and the shared slot of another search,
    each end their search with one ``Cancelled`` and nothing more; the lease is released."""
    h = Harness()
    try:
        req = _search(h, wide, "zzz")
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan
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
        assert _search_parts(conn, req.rid) == []
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []

        other = _search(h, wide, "zzz", search_id=2)
        h.loop.drain(0.0)
        assert h.loop.run_next()
        h.slot.value = other.rid
        assert h.loop.run_next()
        (stopped,) = _replies_for(conn, other.rid)
        assert stopped.error == CANCELLED
        assert h.budget.used(READ_SCRATCH) == 0
        assert not h.loop.run_next()
    finally:
        h.loop.close_all()


def test_close_file_ends_a_live_search_first(wide: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``CLOSE_FILE`` between two steps answers the search ``Cancelled`` before the handle
    closes; one read during a step that leaves work (a part due at every check) is applied right
    after that step: the search is answered ``Cancelled`` too, without that step's part."""
    monkeypatch.setattr(search_scan, "SEARCH_PROGRESS_MS", 0)
    h = Harness()
    try:
        req = _search(h, wide, "zzz")
        h.loop.drain(0.0)
        assert h.loop.run_next()
        h.conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(wide)))
        h.loop.drain(0.0)
        (reply,) = _replies_for(h.conn, req.rid)
        assert reply.error == CANCELLED
        assert h.loop.open_files() == []
        assert h.budget.used(READ_SCRATCH) == 0

        again = _search(h, wide, "zzz", search_id=2)
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan
        conn = h.conn
        start = conn.polls

        def inject(n: int) -> None:
            if n == start + 2:
                conn.put(WRequest(0, WOp.CLOSE_FILE, file_path=str(wide)))

        conn.poll_hook = inject
        assert h.loop.run_next()
        conn.poll_hook = None
        (closed,) = _replies_for(conn, again.rid)
        assert closed.error == CANCELLED
        assert _search_parts(conn, again.rid) == []
        assert h.loop.open_files() == []
        assert h.loop.live_steps() == []
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot replace a file another handle holds open"
)
def test_a_file_replaced_between_steps_ends_the_search_with_file_changed(tmp_path: Path) -> None:
    """3.7, Minor 7: between two steps another program replaced the file (a new file renamed
    over it) and the UI, having refreshed, sends a job with the new key: the worker reopens the
    file for it, and the search's next step finds the open file is not the version its request
    names: ``FileChangedError``; nothing stays reserved."""
    path = tmp_path / "replaced.h5"
    _groups_file(path, 40)
    h = Harness()
    try:
        search = _search(h, path, "c1")
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan
        assert h.loop.live_steps() == [search.rid]
        _groups_file(tmp_path / "next.h5", 7)
        (tmp_path / "next.h5").replace(path)
        count = h.request(WOp.COUNT, path, file_key=_key(path), group="/g", priority=0)
        reply = _run_until_answered(h, search.rid)
        assert not reply.ok
        assert reply.error is not None
        assert reply.error.kind == "FileChangedError"
        (counted,) = _replies_for(h.conn, count.rid)
        assert _value(counted) == 7
        assert h.budget.used(READ_SCRATCH) == 0
        assert h.loop.live_steps() == []
    finally:
        h.loop.close_all()


def test_a_search_and_a_scan_of_one_priority_take_turns(
    column: tuple[Path, np.ndarray[Any, Any]], wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule (b) with ``SEARCH_STEP_MS`` 0: while a METADATA scan waits, every search step ends
    at its first check, so the two step jobs alternate (fresh ``seq`` per step) and both finish
    with their full results."""
    monkeypatch.setattr(search_scan, "SEARCH_STEP_MS", 0.0)
    path, values = column
    h = Harness()
    running = RecordingSlot()
    h.loop = WorkerLoop(h.conn, h.slot, h.budget, running_rid=running, clock=h.clock)
    try:
        search = _search(h, wide, "zzz")
        scan = h.request(
            WOp.SCAN, path, file_key=_key(path), spec=_col_spec(), priority=SEARCH_PRIORITY
        )
        _run_until_answered(h, search.rid)
        _run_until_answered(h, scan.rid)
        steps = [rid for rid in running.runs() if rid in (search.rid, scan.rid)]
        both = 2 * min(steps.count(search.rid), steps.count(scan.rid))
        assert both >= 4
        assert steps[:both] == [search.rid, scan.rid] * (both // 2)
        (found,) = _replies_for(h.conn, search.rid)
        assert isinstance(found.value, SearchDone), found.error
        assert found.value.links == 21_096
        (scanned,) = _replies_for(h.conn, scan.rid)
        assert scanned.ok, scanned.error
        progress = [p for p in h.conn.progress if p.rid == scan.rid]
        _assert_levels(_levels_of(progress, cast("ScanResult", scanned.value), COL_N), values)
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_a_refused_search_plan_succeeds_after_the_one_retry(
    wide: Path, zoo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The room rule (3.7): a plan refused for memory closes the files of queued jobs that
    have not started (aggressive room) and runs once more."""
    real = search_scan.plan_search
    calls: list[int] = []

    def refuse_once(*args: Any, **kwargs: Any) -> search_scan.SearchState:
        calls.append(1)
        if len(calls) == 1:
            raise BudgetExceededError(1 << 30, 0, account=READ_SCRATCH)
        return real(*args, **kwargs)

    monkeypatch.setattr(search_scan, "plan_search", refuse_once)
    h = Harness()
    try:
        h.request(WOp.COUNT, zoo, group="/")
        h.run_all()
        search = _search(h, wide, "zzz")
        later = h.request(WOp.COUNT, zoo, group="/", priority=SEARCH_PRIORITY)
        h.loop.drain(0.0)
        assert h.loop.run_next()  # the plan: refused, room made (zoo closed), planned again
        assert len(calls) == 2
        assert [Path(p).name for p in h.loop.open_files()] == ["wide_group.h5"]
        reply = _run_until_answered(h, search.rid)
        assert isinstance(reply.value, SearchDone), reply.error
        (counted,) = _replies_for(h.conn, later.rid)
        assert counted.ok, counted.error
    finally:
        h.loop.close_all()


def test_a_search_needs_its_spec_and_a_valid_query(wide: Path) -> None:
    h = Harness()
    try:
        bare = h.request(WOp.SEARCH, wide, file_key=_key(wide))
        empty = _search(h, wide, "   ")
        replies = h.run_all()
        for req in (bare, empty):
            (reply,) = [r for r in replies if r.rid == req.rid]
            assert not reply.ok
            assert reply.error is not None
            assert reply.error.kind == "ValueError"
        assert h.loop.live_steps() == []
        assert h.budget.used(READ_SCRATCH) == 0
    finally:
        h.loop.close_all()


def test_shutdown_while_a_search_lives_frees_it(wide: Path) -> None:
    h = Harness()
    req = _search(h, wide, "zzz")
    h.loop.drain(0.0)
    assert h.loop.run_next()
    assert h.budget.used(READ_SCRATCH) > 0
    h.conn.put(WRequest(0, WOp.SHUTDOWN))
    h.loop.run()
    h.loop.close_all()
    assert _replies_for(h.conn, req.rid) == []
    assert h.budget.used() == 0


# ------------------------------------------------------------------ the search in a real child
class _Child:
    """A spawned ``worker_main`` on a raw pipe (no ``WorkerClient``), so the test times the
    child alone: ``send`` and ``cancel`` as the client sends them (the shared slot first, then
    the message), ``recv`` stamps each message with its arrival."""

    def __init__(self, budget_total: int = 128 * MiB) -> None:
        ctx = multiprocessing.get_context("spawn")
        self.parent, child = ctx.Pipe(duplex=True)
        self.slot = ctx.Value("q", 0, lock=False)
        self.running = ctx.Value("q", 0, lock=False)
        self.process = ctx.Process(
            target=worker_main,
            args=(child, self.slot, budget_total, self.running),
            name="tinyh5-worker-test",
        )
        self.process.start()
        child.close()
        self.messages: list[tuple[float, WReply | WProgress]] = []
        self._rid = 0

    def send(self, op: WOp, path: Path | str = "", **kw: Any) -> WRequest:
        self._rid += 1
        req = WRequest(self._rid, op, str(path), **kw)
        self.parent.send(req)
        return req

    def cancel(self, rid: int) -> float:
        t0 = time.perf_counter()
        self.slot.value = rid
        self.parent.send(WRequest(rid, WOp.CANCEL))
        return t0

    def recv(self) -> WReply | WProgress:
        while True:
            assert self.parent.poll(60.0), "the child did not answer"
            message = self.parent.recv()
            if isinstance(message, (WReply, WProgress)):
                assert_plain(message, max_items=None)
                self.messages.append((time.perf_counter(), message))
                return message

    def until_reply(self, rid: int) -> tuple[float, WReply]:
        while True:
            message = self.recv()
            if isinstance(message, WReply) and message.rid == rid:
                return self.messages[-1][0], message

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.parent.send(WRequest(0, WOp.SHUTDOWN))
        self.process.join(10.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(5.0)
        self.parent.close()


def _search_request(child: _Child, path: Path, text: str, search_id: int, **kw: Any) -> WRequest:
    return child.send(
        WOp.SEARCH,
        path,
        file_key=_key(path),
        spec=_search_spec(text, search_id, **kw),
        priority=SEARCH_PRIORITY,
    )


def test_a_search_in_a_real_child_equals_the_in_process_search(zoo: Path, wide: Path) -> None:
    """8.1.2: zoo.h5 "temp" in a spawned worker (the read-path hook installed) gives the hits
    of the in-process search, its parts and reply are plain; ``CLOSE_FILE`` sent after the
    first part of a search of wide_group.h5 (VISIBLE PINGs kept waiting, so its steps are short
    and it is live after each) answers it ``Cancelled``; PING then reports no Qt module and no
    open file (zoo.h5 was closed to make room for that search's plan, wide_group.h5 by the
    ``CLOSE_FILE``)."""
    assert os.environ.get(CHILD_HOOK_ENV) == "tests.guard:install"
    child = _Child()
    try:
        spec = _search_spec("temp", 1)
        req = _search_request(child, zoo, "temp", 1)
        _, reply = child.until_reply(req.rid)
        assert isinstance(reply.value, SearchDone), reply.error
        parts = [m.value for _, m in child.messages if isinstance(m, WProgress)]
        assert all(isinstance(p, SearchPart) for p in parts)
        expected = search_fakes.run_search(zoo, spec)
        found = _found(cast("list[SearchPart]", parts), reply.value)
        assert found == expected.hits()
        assert len(found) == 2
        _same_counters(reply.value, expected.done)

        closing = _search_request(child, wide, "zzz", 2)
        filler = child.send(WOp.PING)
        sent = False
        while True:
            message = child.recv()
            if isinstance(message, WReply) and message.rid == filler.rid:
                # kept waiting until the reply, also after CLOSE_FILE: otherwise a loaded
                # machine let the search finish in one step before CLOSE_FILE (gate 3)
                filler = child.send(WOp.PING)
            elif isinstance(message, WProgress) and message.rid == closing.rid and not sent:
                child.parent.send(WRequest(0, WOp.CLOSE_FILE, file_path=str(wide)))
                sent = True
            elif isinstance(message, WReply) and message.rid == closing.rid:
                assert sent
                assert message.error == CANCELLED, message
                break
        ping = child.send(WOp.PING)
        _, info = child.until_reply(ping.rid)
        assert _value(info)["qt_modules"] == []
        assert _value(info)["files_open"] == 0
    finally:
        child.close()
    assert child.process.exitcode == 0


def _deep(current: str) -> bool:
    """A part's ``current`` lies in ``/deep`` below its 100th level."""
    return current.startswith(("/deep", "…")) and current.count("/l") > 100


def _cancel_at(child: _Child, path: Path, search_id: int, where: str) -> float | None:
    """Start a search of wide_group.h5 and cancel it at ``where`` ("plan", "wide", "deep");
    the ms from the cancel to its ``Cancelled`` reply, ``None`` when the search ended before the
    cancel reached it (the caller measures again). To reach a point, VISIBLE PINGs are kept
    waiting, so every search step ends at its first check with a part naming its group (rule
    (a)); once a part names the point the PINGs stop, and the cancel is sent while the child
    runs the search's next step (its running slot), so it lands inside a walking step and is
    seen at one of its checks."""
    req = _search_request(child, path, "zzz", search_id)
    if where == "plan":
        t0 = child.cancel(req.rid)
        t1, reply = child.until_reply(req.rid)
        assert reply.error == CANCELLED, reply.error
        return (t1 - t0) * 1000.0
    filler: WRequest | None = child.send(WOp.PING)
    while True:
        message = child.recv()
        if isinstance(message, WReply) and filler is not None and message.rid == filler.rid:
            filler = child.send(WOp.PING)
        elif isinstance(message, WProgress) and message.rid == req.rid and filler is not None:
            part = message.value
            assert isinstance(part, SearchPart)
            if (where == "wide" and part.current == "/wide") or (
                where == "deep" and _deep(part.current)
            ):
                break
        elif isinstance(message, WReply) and message.rid == req.rid:
            raise AssertionError(f"the search ended before reaching {where}: {message!r}")
    child.until_reply(filler.rid)  # the last PING: from here only the search runs
    while child.running.value != req.rid:
        if child.parent.poll(0.0):
            break  # it answered (or sent a part) already
        time.sleep(0.0002)
    t0 = child.cancel(req.rid)
    t1, reply = child.until_reply(req.rid)
    if reply.ok:
        return None  # it finished first
    assert reply.error == CANCELLED, reply.error
    return (t1 - t0) * 1000.0


def test_cancel_of_a_search_in_a_real_child_is_answered_within_200_ms(
    wide: Path, record_property: Callable[[str, object], None]
) -> None:
    """8.1.2 / 8.4: a search of wide_group.h5 cancelled at its plan, in the middle of
    ``/wide`` and deep in ``/deep`` answers ``Cancelled`` within 200 ms (median of 5 each,
    strict; the median and maximum are recorded as JUnit properties)."""
    child = _Child()
    try:
        ping = child.send(WOp.PING)
        child.until_reply(ping.rid)  # spawned and ready
        search_id = 0
        for where in ("plan", "wide", "deep"):
            times: list[float] = []
            while len(times) < TIMING_RUNS:
                search_id += 1
                assert search_id <= 6 * TIMING_RUNS, "the searches kept finishing first"
                ms = _cancel_at(child, wide, search_id, where)
                if ms is not None:
                    times.append(ms)
            median = statistics.median(times)
            record_property(f"cancel_{where}_median_ms", round(median, 2))
            record_property(f"cancel_{where}_max_ms", round(max(times), 2))
            assert median <= limit(200.0, 1000.0), (where, times)
        ping = child.send(WOp.PING)
        _, info = child.until_reply(ping.rid)
        assert _value(info)["qt_modules"] == []
    finally:
        child.close()


def test_a_page_sent_during_a_search_is_answered_within_50_ms(
    wide: Path, record_property: Callable[[str, object], None]
) -> None:
    """8.1.2 / 8.4: a tree ``PAGE`` (VISIBLE, the worker's page size) of ``/wide`` sent while
    the real child walks wide_group.h5 is answered within 50 ms of its send (median of 5,
    strict), before the search ends; the search still finds every link."""
    child = _Child()
    try:
        ping = child.send(WOp.PING)
        child.until_reply(ping.rid)
        page = child.send(WOp.PAGE, wide, file_key=_key(wide), group="/wide")  # warm the file
        child.until_reply(page.rid)
        times = []
        for search_id in range(1, TIMING_RUNS + 1):
            req = _search_request(child, wide, "zzz", search_id)
            while child.running.value != req.rid:
                time.sleep(0.0005)
            time.sleep(0.005)  # past the plan, into the walk
            t0 = time.perf_counter()
            page = child.send(WOp.PAGE, wide, file_key=_key(wide), group="/wide")
            t1, answer = child.until_reply(page.rid)
            assert len(_value(answer)[0]) == WORKER_PAGE_SIZE
            _, reply = child.until_reply(req.rid)
            assert isinstance(reply.value, SearchDone), reply.error
            assert reply.value.links == 21_096
            times.append((t1 - t0) * 1000.0)
        median = statistics.median(times)
        record_property("page_median_ms", round(median, 2))
        record_property("page_max_ms", round(max(times), 2))
        assert median <= limit(50.0, 250.0), times
    finally:
        child.close()


def test_a_scan_takes_turns_with_a_search_in_a_real_child(
    column: tuple[Path, np.ndarray[Any, Any]], wide: Path
) -> None:
    """A METADATA scan sent with a search of wide_group.h5 interleaves with it in the real
    child: some scan message arrives between two of the search's messages, and both end with
    their results."""
    path, _ = column
    child = _Child(budget_total=_share(512 * MiB))
    try:
        search = _search_request(child, wide, "zzz", 1, attr_names=True)
        scan = child.send(
            WOp.SCAN, path, file_key=_key(path), spec=_col_spec(), priority=SEARCH_PRIORITY
        )
        _, found = child.until_reply(search.rid)
        _, scanned = child.until_reply(scan.rid)
        assert isinstance(found.value, SearchDone), found.error
        assert found.value.links == 21_096
        assert scanned.ok, scanned.error
        order = [m.rid for _, m in child.messages if m.rid in (search.rid, scan.rid)]
        last_search = len(order) - 1 - order[::-1].index(search.rid)
        assert scan.rid in order[:last_search], order
    finally:
        child.close()

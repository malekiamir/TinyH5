"""``services.io_context`` (contract 4.4, 7.1 and 8.1): every job on every ci fixture, page
chaining, sliced badges, counts, cycles, metadata-cache tuning, liveness confirmation, the
external-link stat guard and the budget rules of the UI holders it produces; M3 (contract
4.2.8): the I/O thread's Slicer, the NodeInfo the Inspector and the grid share, and the root's
convention attributes.

Jobs run on the test thread exactly as the I/O thread runs them (``job(ctx, token)``)."""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.services.plain import assert_plain
from tests.timing import limit
from tinyh5.core import filehandle as fh_mod
from tinyh5.core import nodeinfo as ni
from tinyh5.core import slicer as slicer_mod
from tinyh5.core.budget import DECODED_STRINGS, HDF5_CACHES, MemoryBudget
from tinyh5.core.errors import BudgetExceededError, TinyH5Error
from tinyh5.core.filehandle import (
    MDC_HEADROOM,
    MDC_MAX_SIZE,
    FileKey,
    LocalH5File,
)
from tinyh5.core.nodeinfo import (
    DEFAULT_MAX_ATTRS,
    STORAGE_SIZE_IO_MAX_CHUNKS,
    NodeKind,
    child_entries,
)
from tinyh5.core.util import KiB, MiB, ceil_div
from tinyh5.services import badges as badges_mod
from tinyh5.services import io_context as ioc
from tinyh5.services import statprobe as statprobe_mod
from tinyh5.services.badges import BADGE_SLICE_MS
from tinyh5.services.colspec import CONVENTION_NAMES
from tinyh5.services.errorinfo import error_info
from tinyh5.services.io_context import (
    ATTR_TEXT_MAX,
    EXTERNAL_NOT_CHECKED_NOTE,
    MDC_RAISE_STEP,
    ROOT_ATTR_VALUE_LIMIT,
    IoContext,
    external_target_folder,
    job_attr_value,
    job_attrs,
    job_badges,
    job_check_files,
    job_close,
    job_count,
    job_inspect,
    job_open,
    job_page,
    job_refresh,
    listed_conventions,
    page_nbytes,
)
from tinyh5.services.page_cost import PAGE_SIZE
from tinyh5.services.requests import Cancelled, CancelToken, Continue, Generations
from tinyh5.services.statprobe import StatProbe
from tinyh5.services.types import (
    AttrList,
    AttrValue,
    BadgeBatch,
    FileOpened,
    GroupCount,
    Inspected,
    Kind,
    PageData,
)

VIEW = ("inspector", 0)
#: Windows refuses to rename, replace or delete a file another handle holds open (HDF5's sec2
#: driver opens without FILE_SHARE_DELETE) and enforces HDF5's lock on a second writer.
needs_posix = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows cannot rename, replace or write a file another handle holds open",
)

#: Every ci fixture file: (fixture, file name).
CI_FILES = [
    ("zoo", "zoo.h5"),
    ("zoo", "zoo_external.h5"),
    ("zoo", "userblock.h5"),
    ("zoo", "mat73.mat"),
    ("zoo", "vds_src_0.h5"),
    ("wide_group", "wide_group.h5"),
    ("huge_sparse", "huge_sparse.h5"),
    ("huge_contig", "huge_contig.h5"),
    ("big_table", "big_table.h5"),
    ("pandas_store", "pandas_store.h5"),
    ("bad", "bad_base.h5"),
    ("bad", "bad_truncated.h5"),
    ("bad", "bad_truncated_noopen.h5"),
    ("bad", "bad_corrupt.h5"),
    ("bad", "bad_corrupt_header.h5"),
    ("bad", "bad_filter.h5"),
    ("bad", "bad_not_hdf5.bin"),
    ("bad", "bad_hdf4.hdf"),
    ("bad", "bad_matv5.mat"),
    ("bad", "bad_netcdf3.nc"),
    ("bad", "bad_empty.h5"),
]


# ---------------------------------------------------------------------------------- helpers
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def ctx(budget: MemoryBudget) -> Iterator[IoContext]:
    context = IoContext(budget)
    yield context
    context.close_all()
    assert budget.used(HDF5_CACHES) == 0


def token() -> CancelToken:
    return CancelToken(Generations(), ("tree", 1), 0)


def cancelled_token() -> CancelToken:
    t = token()
    t.cancel()
    return t


def drain(ctx: IoContext, job: Callable[..., object]) -> tuple[list[object], list[float]]:
    """Run ``job`` and its continuations as the I/O thread does; values and slice times."""
    values: list[object] = []
    times: list[float] = []
    current: Callable[..., object] | None = job
    while current is not None:
        t0 = time.perf_counter()
        result = current(ctx, token())
        times.append((time.perf_counter() - t0) * 1e3)
        if isinstance(result, Continue):
            values.append(result.value)
            current = result.next_job
        else:
            values.append(result)
            current = None
    return values, times


def open_ok(ctx: IoContext, path: Path | str, file_id: int = 1) -> FileOpened:
    opened = job_open(ctx, token(), file_id=file_id, path=str(path))
    assert isinstance(opened, FileOpened)
    assert_plain(opened)
    return opened


def all_pages(ctx: IoContext, file_id: int, group: str, *, limit_pages: int = 10_000) -> list[str]:
    names: list[str] = []
    start = 0
    for _ in range(limit_pages):
        page = job_page(
            ctx,
            token(),
            file_id=file_id,
            node_id=7,
            gen=3,
            group=group,
            start=start,
            count=PAGE_SIZE,
        )
        assert isinstance(page, PageData)
        assert (page.node_id, page.gen, page.start, page.source) == (7, 3, start, "io")
        names.extend(page.names)
        start += len(page.names)
        if page.exhausted:
            break
    return names


def child(group: str, name: str) -> str:
    return f"{group.rstrip('/')}/{name}"


# ---------------------------------------------------------------------------------- open
def _expect_open(fixtures: FixtureStore, name: str, filename: str) -> bool:
    if name != "bad":
        return True
    return bool(fixtures.info("bad")["files"][filename]["opens"])


@pytest.mark.parametrize(("fixture", "filename"), CI_FILES, ids=[f for _, f in CI_FILES])
def test_every_job_on_every_ci_fixture(
    fixtures: FixtureStore, budget: MemoryBudget, fixture: str, filename: str
) -> None:
    path = fixtures.path(fixture, filename)
    ctx = IoContext(budget)
    try:
        if not _expect_open(fixtures, fixture, filename):
            with pytest.raises(TinyH5Error) as raised:
                job_open(ctx, token(), file_id=1, path=str(path))
            info = error_info(raised.value)
            assert not info.internal
            assert raised.value.__traceback__ is None  # stripped, as on the I/O thread
            assert ctx.file_ids() == []
            assert budget.used(HDF5_CACHES) == 0
            return
        opened = open_ok(ctx, path)
        key = FileKey.from_path(path)
        assert opened.file_key == (key.size, key.mtime_ns, key.inode, key.dev)
        assert opened.size_bytes == key.size == os.path.getsize(path)
        assert opened.key_digest == key.digest()
        assert opened.display_name == path.name
        assert opened.path == os.path.abspath(path)
        assert opened.root.path == "/"
        assert opened.locking is True
        root_page = opened.root_page
        assert (root_page.node_id, root_page.gen, root_page.start) == (0, 0, 0)
        expected = child_entries(ctx.handle(1), "/", 0, PAGE_SIZE)
        assert root_page.names == expected.names
        assert root_page.kinds == expected.kinds
        if root_page.exhausted:
            assert opened.root.child_count == len(root_page.names)
        _walk_every_job(ctx, budget)
        assert job_check_files(ctx, token(), file_ids=(1,)) == []
        job_close(ctx, token(), file_id=1)
        assert ctx.file_ids() == []
        assert budget.used(HDF5_CACHES) == 0
    finally:
        ctx.close_all()
    assert budget.used(DECODED_STRINGS) == 0


def _call(job: Callable[..., object], ctx: IoContext, **kwargs: object) -> object:
    """``job(ctx, token, **kwargs)``; a core error is converted as the I/O loop does and
    returned."""
    try:
        return job(ctx, token(), **kwargs)
    except TinyH5Error as exc:
        info = error_info(exc)
        assert not info.internal, info.technical
        return info


def _drained(
    ctx: IoContext, token_: CancelToken, *, group: str, rows: tuple[tuple[int, str, int], ...]
) -> list[object]:
    """Every batch of one badge request (continuations included)."""
    del token_
    job = functools.partial(job_badges, file_id=1, node_id=1, gen=1, group=group, rows=rows)
    return drain(ctx, job)[0]


def _walk_every_job(ctx: IoContext, budget: MemoryBudget) -> None:
    """Pages, badges, counts, inspects, attributes and attribute values over a breadth-first
    sample (at most 40 groups, 25 children each): every result plain, every failure a
    TinyH5Error."""
    queue = deque(["/"])
    groups = 0
    while queue and groups < 40:
        group = queue.popleft()
        groups += 1
        page = _call(
            job_page, ctx, file_id=1, node_id=1, gen=1, group=group, start=0, count=PAGE_SIZE
        )
        if not isinstance(page, PageData):
            continue
        assert_plain(page)
        rows = tuple(
            (i, n, k) for i, (n, k) in enumerate(zip(page.names, page.kinds, strict=True))
        )[:200]
        if rows:
            batches = _call(_drained, ctx, group=group, rows=rows)
            if isinstance(batches, list):
                assert_plain(batches)
                done = [r for b in batches if isinstance(b, BadgeBatch) for r in b.rows]
                assert done == [r for r, _, _ in rows]
        count = _call(job_count, ctx, file_id=1, group=group)
        if isinstance(count, GroupCount):
            assert count.count >= len(page.names)
        for name, kind in list(zip(page.names, page.kinds, strict=True))[:25]:
            path = child(group, name)
            insp = _call(job_inspect, ctx, token_id=5, view=VIEW, file_id=1, path=path)
            if isinstance(insp, Inspected):
                assert_plain(insp)
                assert insp.nbytes > 0
                if insp.info.is_group and kind == Kind.GROUP and path.count("/") < 4:
                    queue.append(path)
            attrs = _call(job_attrs, ctx, token_id=6, view=VIEW, file_id=1, path=path)
            if not isinstance(attrs, AttrList):
                continue
            assert_plain(attrs)
            for row in attrs.rows[:3]:
                if row.error is None and not row.vlen and row.storage_bytes <= 16 * MiB:
                    value = _call(
                        job_attr_value,
                        ctx,
                        token_id=7,
                        view=VIEW,
                        file_id=1,
                        path=path,
                        name=row.name,
                    )
                    if isinstance(value, AttrValue):
                        assert_plain(value)
                        assert value.lease.nbytes == value.nbytes
                        value.release()
    # Every UI holder was released; what stays charged is the NodeInfo cache of the I/O
    # thread's Slicer, which the dataset inspects share with the grid while the file is open
    # (M3 contract 3.6, 4.2.8), and the table plans its inspects of pandas keys made (5b, 3.6.1).
    assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes + ctx.slicer.plan_nbytes


def test_open_failure_closes_on_this_thread(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    ctx = IoContext(budget)
    with pytest.raises(TinyH5Error):
        ctx.open(1, str(fixtures.path("bad", "bad_hdf4.hdf")))
    with pytest.raises(TinyH5Error):
        ctx.open(2, "/no/such/file.h5")
    assert ctx.file_ids() == []
    assert budget.used() == 0


def test_cancelled_open_leaves_no_handle(fixtures: FixtureStore, ctx: IoContext) -> None:
    with pytest.raises(Cancelled):
        job_open(ctx, cancelled_token(), file_id=1, path=str(fixtures.path("zoo", "zoo.h5")))
    assert ctx.file_ids() == []
    assert ctx.budget.used(HDF5_CACHES) == 0


def test_reopening_an_id_replaces_its_handle(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    first = ctx.handle(1)
    open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"))
    assert not first.is_open
    assert ctx.handle(1).display_name == "wide_group.h5"


def test_unknown_ids(ctx: IoContext) -> None:
    with pytest.raises(TinyH5Error, match="no longer open"):
        ctx.handle(42)
    ctx.close(42)
    assert ctx.check_files([42]) == []
    assert ctx.tune_metadata(42) is None
    assert ctx.huge_heap(42) is False
    assert ctx.hint(42, "/") is None
    with pytest.raises(TinyH5Error):
        job_page(ctx, token(), file_id=42, node_id=0, gen=0, group="/", start=0, count=10)


def test_unicode_path(tmp_path: Path, ctx: IoContext) -> None:
    folder = tmp_path / "données é 数据"
    folder.mkdir()
    path = folder / "fichier 数据.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(3)
    opened = open_ok(ctx, path)
    assert opened.display_name == "fichier 数据.h5"
    assert opened.root_page.names == ["x"]
    assert opened.root.child_count == 1


# ---------------------------------------------------------------------------------- pages
@pytest.fixture
def wide(fixtures: FixtureStore, ctx: IoContext) -> IoContext:
    open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"))
    return ctx


def test_wide_pages_chain_to_exhaustion(wide: IoContext, fixtures: FixtureStore) -> None:
    names = all_pages(wide, 1, "/wide")
    children = fixtures.info("wide_group")["children"]
    assert len(names) == children == 20_004
    assert len(set(names)) == len(names)
    assert names[0] == fixtures.info("wide_group")["first_name"]
    assert names[-1] == fixtures.info("wide_group")["last_name"]
    assert wide.hint(1, "/wide") is not None


def test_page_payload(wide: IoContext) -> None:
    page = job_page(
        wide, token(), file_id=1, node_id=4, gen=9, group="/wide", start=19_500, count=PAGE_SIZE
    )
    assert len(page.names) == 504
    assert page.exhausted
    assert page.index_type == "name"
    assert page.elapsed_ms >= 0
    assert page.slow_badges is False
    assert page.nbytes == page_nbytes(page.names, page.kinds, page.addrs.itemsize)
    assert page.addrs.typecode == "q"
    assert_plain(page)
    past = job_page(
        wide, token(), file_id=1, node_id=4, gen=9, group="/wide", start=30_000, count=10
    )
    assert (past.names, past.exhausted) == ([], True)


def test_page_nbytes_formula() -> None:
    names = ["a", "bb", "日本"]
    expected = sum(sys.getsizeof(n) for n in names) + 8 * 3 + 3 + 8 * 3 + 8 * 3
    assert page_nbytes(names, b"\x01\x02\x04", 8) == expected
    assert page_nbytes([], b"", 8) == 0


def test_cancelled_page_stops(wide: IoContext) -> None:
    with pytest.raises(InterruptedError):
        job_page(
            wide,
            cancelled_token(),
            file_id=1,
            node_id=0,
            gen=0,
            group="/wide",
            start=0,
            count=5_000,
        )


def test_cycle_addresses_equal_their_ancestors(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    page = job_page(
        ctx, token(), file_id=1, node_id=1, gen=1, group="/cycle", start=0, count=PAGE_SIZE
    )
    addrs = dict(zip(page.names, page.addrs, strict=True))
    cycle = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/cycle").info
    root = job_inspect(ctx, token(), token_id=2, view=VIEW, file_id=1, path="/").info
    assert cycle.address is not None
    assert root.address is not None
    assert addrs["self"] == cycle.address.addr
    assert addrs["root"] == root.address.addr
    assert set(page.kinds) == {Kind.GROUP}


# ---------------------------------------------------------------------------------- badges
def test_badges_slice_with_continue(wide: IoContext, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = tuple(
        (i, n, int(k))
        for i, (n, k) in enumerate(zip(*_names_kinds(wide, "/wide", 0, 3_000), strict=True))
    )
    row_ms: list[float] = []
    real = ni.inspect_node

    def timed(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return real(*args, **kwargs)
        finally:
            row_ms.append((time.perf_counter() - t0) * 1e3)

    monkeypatch.setattr(badges_mod, "inspect_node", timed)
    values, times = drain(
        wide, functools.partial(job_badges, file_id=1, node_id=3, gen=2, group="/wide", rows=rows)
    )
    batches = [v for v in values if isinstance(v, BadgeBatch)]
    assert len(batches) == len(values) >= 2  # the work was sliced
    assert [b.final for b in batches] == [False] * (len(batches) - 1) + [True]
    assert [r for b in batches for r in b.rows] == list(range(len(rows)))
    assert all((b.node_id, b.gen, b.file_id) == (3, 2, 1) for b in batches)
    one_row = max(row_ms)
    for elapsed in times:
        assert elapsed <= BADGE_SLICE_MS + one_row + limit(5, 25), (elapsed, one_row)
    assert all(b.errors == {} for b in batches)
    assert_plain(batches)


def _names_kinds(ctx: IoContext, group: str, start: int, count: int) -> tuple[list[str], bytes]:
    page = job_page(
        ctx, token(), file_id=1, node_id=0, gen=0, group=group, start=start, count=count
    )
    return page.names, page.kinds


def test_badges_cancelled_between_rows(wide: IoContext) -> None:
    rows = ((0, "c0000000", int(Kind.DATASET)),)
    with pytest.raises(Cancelled):
        job_badges(wide, cancelled_token(), file_id=1, node_id=0, gen=0, group="/wide", rows=rows)


def test_counts(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    dense = job_count(ctx, token(), file_id=1, group="/groups/dense_5000")
    assert dense == GroupCount(1, "/groups/dense_5000", 5_000, "io")
    assert job_count(ctx, token(), file_id=1, group="/groups/empty").count == 0
    with pytest.raises(TinyH5Error):
        job_count(ctx, token(), file_id=1, group="/no/such/group")
    open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"), file_id=2)
    assert job_count(ctx, token(), file_id=2, group="/wide").count == 20_004


# ---------------------------------------------------------------------------------- inspect
def test_inspect_kinds(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))

    def inspect(path: str) -> Inspected:
        result = job_inspect(ctx, token(), token_id=11, view=VIEW, file_id=1, path=path)
        assert (result.token, result.view, result.file_id, result.path) == (11, VIEW, 1, path)
        assert result.nbytes > 0
        assert_plain(result)
        return result

    assert inspect("/groups/dense_5000").info.child_count == 5_000  # creation order: counted
    assert inspect("/groups/compact_3").info.child_count is None  # name index: not here
    soft = inspect("/links/soft").info
    assert (soft.kind, soft.target_kind) == (NodeKind.SOFT_LINK, NodeKind.DATASET)
    broken = inspect("/links/soft_broken").info
    assert broken.kind is NodeKind.BROKEN_LINK
    ext = inspect("/links/external")
    assert ext.note is None
    assert (ext.info.kind, ext.info.target_kind) == (NodeKind.EXTERNAL_LINK, NodeKind.DATASET)
    missing = inspect("/links/external_missing").info
    assert missing.kind is NodeKind.BROKEN_LINK
    wide = inspect("/dtypes/compound_wide").info
    assert wide.dtype_info is not None
    with pytest.raises(TinyH5Error):
        job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/no/such")


def test_external_link_resolved_after_its_folder_answers(
    fixtures: FixtureStore, budget: MemoryBudget
) -> None:
    probe = StatProbe()
    ctx = IoContext(budget, stat_probe=probe)
    try:
        open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
        result = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/links/external")
        assert result.note is None
        assert result.info.target_kind is NodeKind.DATASET
        attrs = job_attrs(ctx, token(), token_id=2, view=VIEW, file_id=1, path="/links/external")
        assert isinstance(attrs, AttrList)
    finally:
        ctx.close_all()
        probe.close()


def test_external_link_not_opened_when_its_folder_hangs(
    fixtures: FixtureStore, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    zoo = fixtures.path("zoo", "zoo.h5")
    folder = external_target_folder(str(zoo), "zoo_external.h5")
    assert folder == str(zoo.parent)
    release = threading.Event()
    real_key = statprobe_mod._key

    def hanging_key(path: str) -> Any:
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(folder):
            release.wait(30)  # a hung network mount
        return real_key(path)

    monkeypatch.setattr(statprobe_mod, "_key", hanging_key)
    probe = StatProbe()
    ctx = IoContext(budget, stat_probe=probe)
    opened_files: list[str] = []
    real_inspect = ni.inspect_node

    def spy(handle: LocalH5File, path: str, **kwargs: Any) -> Any:
        opened_files.append(f"{path} resolve={kwargs.get('resolve_links', True)}")
        return real_inspect(handle, path, **kwargs)

    monkeypatch.setattr(ioc, "inspect_node", spy)
    try:
        open_ok(ctx, zoo)
        t0 = time.perf_counter()
        result = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/links/external")
        elapsed = time.perf_counter() - t0
        assert result.note == EXTERNAL_NOT_CHECKED_NOTE
        assert result.info.kind is NodeKind.EXTERNAL_LINK
        assert result.info.target_kind is None  # unresolved: the external file was not opened
        assert "/links/external resolve=True" not in opened_files
        assert 0.9 <= elapsed < 1.0 + limit(0.5, 2.0)
        with pytest.raises(TinyH5Error, match="did not answer"):
            job_attrs(ctx, token(), token_id=2, view=VIEW, file_id=1, path="/links/external")
        with pytest.raises(TinyH5Error, match="did not answer"):
            job_attr_value(
                ctx, token(), token_id=3, view=VIEW, file_id=1, path="/links/external", name="x"
            )
        # Other objects never wait for the probe.
        plain = job_inspect(ctx, token(), token_id=4, view=VIEW, file_id=1, path="/links/soft")
        assert plain.note is None
    finally:
        release.set()
        ctx.close_all()
        probe.close()


def test_external_target_folder() -> None:
    src = os.path.abspath(os.path.join("data", "run", "a.h5"))
    base = os.path.dirname(src)
    assert external_target_folder(src, "b.h5") == base
    assert external_target_folder(src, os.path.join("sub", "b.h5")) == os.path.join(base, "sub")
    absolute = os.path.abspath(os.path.join("elsewhere", "c.h5"))
    assert external_target_folder(src, absolute) == os.path.dirname(absolute)


def test_unknown_link_kinds_get_no_attributes(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    ctx.note_link_kind(1, "/links/soft", NodeKind.UNKNOWN_LINK)
    attrs = job_attrs(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/links/soft")
    assert (attrs.rows, attrs.total) == ((), 0)


# ---------------------------------------------------------------------------------- attributes
def test_attrs_rows(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    attrs = job_attrs(ctx, token(), token_id=3, view=VIEW, file_id=1, path="/attrs/on_dataset")
    assert (attrs.token, attrs.view, attrs.file_id, attrs.path) == (3, VIEW, 1, "/attrs/on_dataset")
    rows = {r.name: r for r in attrs.rows}
    assert attrs.total == len(attrs.rows) == len(rows)
    assert attrs.nbytes > 0
    assert_plain(attrs)
    assert rows["big_f8"].truncated
    assert rows["big_f8"].preview == ""
    assert rows["big_f8"].storage_bytes == 800_000
    assert rows["vlen_utf8"].vlen
    assert not rows["int32"].vlen
    assert rows["int32"].shape == "scalar"
    assert rows["empty"].shape == "empty"
    assert rows["array_2d"].shape == "2×3"
    assert rows["enum"].preview in ("RED", "GREEN", "BLUE")
    assert rows["object_ref"].preview  # the reference is described, never sent
    assert all(len(r.preview) <= 201 and "\n" not in r.preview for r in attrs.rows)
    many = job_attrs(ctx, token(), token_id=4, view=VIEW, file_id=1, path="/attrs/many_300")
    assert many.total == len(many.rows) == 300
    broken = job_attrs(ctx, token(), token_id=5, view=VIEW, file_id=1, path="/links/soft_broken")
    assert (broken.rows, broken.total) == ((), 0)
    soft = job_attrs(ctx, token(), token_id=6, view=VIEW, file_id=1, path="/links/soft")
    assert isinstance(soft, AttrList)


@pytest.fixture(scope="session")
def attr_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """12,345 attributes on one group (more than the 10,000 listed) and values around the
    preview limits."""
    path = tmp_path_factory.mktemp("attrs") / "attrs.h5"
    with h5py.File(path, "w", libver="latest") as f:  # dense storage: values above 64 KiB
        g = f.create_group("many")
        for i in range(12_345):
            g.attrs[f"a{i:05d}"] = i
        d = f.create_group("sizes")
        d.attrs["long_text"] = "x" * 1_000  # kept by the listing, clipped by the preview
        d.attrs["ints_5000"] = np.arange(5_000, dtype="i4")  # 20 KB: kept, preview clipped
        d.attrs["ints_20000"] = np.arange(20_000, dtype="i4")  # 80 KB: not kept (64 KiB)
        d.attrs["short"] = np.arange(3)
        d.attrs["ints_300k"] = np.arange(300_000, dtype="i4")  # text above 1,000,000 characters
    return path


def test_attrs_beyond_the_listing_cap(attr_file: Path, ctx: IoContext) -> None:
    open_ok(ctx, attr_file)
    attrs = job_attrs(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/many")
    assert len(attrs.rows) == DEFAULT_MAX_ATTRS
    assert attrs.total == 12_345


def test_clipped_previews_offer_show_more(attr_file: Path, ctx: IoContext) -> None:
    open_ok(ctx, attr_file)
    rows = {
        r.name: r
        for r in job_attrs(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/sizes").rows
    }
    # A str attribute is variable-length data (h5py's default): not read on the I/O thread,
    # its preview comes from the worker (WOp.ATTR_PREVIEWS, test_worker_main).
    assert rows["long_text"].truncated
    assert rows["long_text"].vlen
    assert rows["long_text"].preview == ""
    assert rows["ints_5000"].truncated
    assert rows["ints_20000"].truncated
    assert rows["ints_20000"].preview == ""
    assert not rows["short"].truncated
    value = job_attr_value(
        ctx, token(), token_id=2, view=VIEW, file_id=1, path="/sizes", name="ints_20000"
    )
    try:
        assert value.text.startswith("[0, 1, 2")
        assert value.text.endswith("19999]")
        assert not value.clipped
        assert value.nbytes == ioc.attr_text_nbytes(value.text)
        assert ctx.budget.used(DECODED_STRINGS) == value.nbytes
    finally:
        value.release()
    big = job_attr_value(
        ctx, token(), token_id=3, view=VIEW, file_id=1, path="/sizes", name="ints_300k"
    )
    try:
        assert big.clipped
        assert len(big.text) == ATTR_TEXT_MAX + 1
        assert big.text.endswith("…")
    finally:
        big.release()
    assert ctx.budget.used(DECODED_STRINGS) == 0


@pytest.fixture(scope="session")
def huge_vlen_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 32 MiB scalar variable-length string attribute next to a small fixed-size one."""
    path = tmp_path_factory.mktemp("vlen") / "huge_vlen.h5"
    with h5py.File(path, "w", libver="latest") as f:  # dense storage: values above 64 KiB
        g = f.create_group("g")
        g.attrs["huge"] = "v" * (32 * MiB)
        g.attrs["fixed"] = np.int32(7)
    return path


def test_job_attrs_does_not_read_variable_length_values(
    huge_vlen_file: Path, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H5Aread of vlen data holds the GIL for the whole read and cannot be sized first
    (contract 3.3): the I/O thread's listing leaves such values to the worker. Before, the
    listing read the whole 32 MiB string once."""
    from tinyh5.core import nodeinfo

    reads: list[bool] = []
    real = nodeinfo._read_attr_value

    def spy(aid: Any, dtype_info: Any, shape: tuple[int, ...]) -> Any:
        reads.append(bool(dtype_info.has_vlen))
        return real(aid, dtype_info, shape)

    monkeypatch.setattr(nodeinfo, "_read_attr_value", spy)
    open_ok(ctx, huge_vlen_file)
    attrs = job_attrs(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/g")
    rows = {r.name: r for r in attrs.rows}
    assert reads.count(True) == 0
    assert reads.count(False) == 1  # the fixed-size value is still read
    huge = rows["huge"]
    assert (huge.truncated, huge.vlen, huge.preview, huge.error) == (True, True, "", None)
    assert rows["fixed"].preview == "7"
    assert not rows["fixed"].truncated


def test_attr_value_uses_the_attribute_type(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    expected = fixtures.info("zoo")["attrs"]["/attrs/on_dataset"]["enum"]["value"]
    labels = {v: k for k, v in fixtures.info("zoo")["enum_labels"].items()}
    value = job_attr_value(
        ctx, token(), token_id=1, view=VIEW, file_id=1, path="/attrs/on_dataset", name="enum"
    )
    try:
        assert value.text == labels[expected]
        assert (value.token, value.view, value.name, value.clipped) == (1, VIEW, "enum", False)
        assert_plain(value)
    finally:
        value.release()
    with pytest.raises(TinyH5Error):
        job_attr_value(
            ctx, token(), token_id=1, view=VIEW, file_id=1, path="/attrs/on_dataset", name="nope"
        )
    assert ctx.budget.used(DECODED_STRINGS) == 0


def _popup_holds(text: str) -> int:
    """What the "Show more" popup holds for ``text`` at least, from its own line splitting and
    the measured costs: the string, the editor's UTF-16 copy, 574 B per Qt text block (the
    smallest of three measurements) and 36 B per kept break position. The editor holds the
    first ``DISPLAY_BLOCKS_MAX`` display lines only."""
    from tinyh5.ui.inspector.attributes import DISPLAY_BLOCKS_MAX, _first_display_lines

    shown, breaks, _cut = _first_display_lines(text, DISPLAY_BLOCKS_MAX)
    units = len(shown.encode("utf-16-le", "surrogatepass")) // 2
    return sys.getsizeof(text) + 2 * units + 574 * (shown.count("\n") + 1) + 36 * len(breaks)


def test_attr_value_charges_what_the_popup_holds(fixtures: FixtureStore) -> None:
    """The text's reservation covers the popup's editor too (Qt keeps a UTF-16 copy and about
    580 B per line), not only the Python string (``4 × len + 64`` covered 55 % of it)."""
    ctx = IoContext(MemoryBudget(1024 * MiB))
    try:
        open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
        value = job_attr_value(
            ctx, token(), token_id=1, view=VIEW, file_id=1, path="/attrs/on_dataset", name="big_f8"
        )
        try:
            held = _popup_holds(value.text)
            assert held <= value.nbytes <= 1.15 * held
            assert ctx.budget.used(DECODED_STRINGS) == value.nbytes == value.lease.nbytes
        finally:
            value.release()
    finally:
        ctx.close_all()


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(", ".join(str(i * 0.37) for i in range(60_000)), id="numbers"),
        pytest.param("\n".join(f"line {i:04d}" for i in range(20_000)), id="short-lines"),
        pytest.param("x" * 300_001, id="no-separators"),
        pytest.param("é" * 5_000, id="latin-1"),
        pytest.param("数据 " * 5_000, id="cjk"),
        pytest.param("\U0001f600" * 2_000, id="outside-the-bmp"),
        pytest.param("short", id="short"),
        pytest.param("", id="empty"),
    ],
)
def test_attr_text_nbytes_covers_the_popup(text: str) -> None:
    held = _popup_holds(text)
    assert held <= ioc.attr_text_nbytes(text) <= 1.15 * held + 2_000


def test_attr_text_nbytes_charges_lines_the_popup_shows_only() -> None:
    """The popup holds at most 10,000 display lines; a text with 91,819 short lines was
    charged 600 B for each of them (62.6 MB for a 1 MB text)."""
    from tinyh5.ui.inspector.attributes import DISPLAY_BLOCKS_MAX

    assert DISPLAY_BLOCKS_MAX == ioc._TEXT_LINES_MAX
    text = "\n".join("0.37" for _ in range(91_819))
    assert ioc.attr_text_nbytes(text) < 4 * sys.getsizeof(text) + 610 * DISPLAY_BLOCKS_MAX


def test_attr_value_reserves_without_borrowing(
    fixtures: FixtureStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shown text is a UI holder: reserved in decoded_strings within its account limit
    (no borrow, contract 3.6 [C4]); only an approved temporary raise forces it."""
    budget = MemoryBudget(64 * MiB)  # decoded_strings: 5 % = 3.2 MiB
    calls: list[tuple[str, int, bool, bool]] = []
    real = MemoryBudget.try_reserve

    def spy(
        self: MemoryBudget, account: str, nbytes: int, *, borrow: bool = False, force: bool = False
    ) -> bool:
        calls.append((account, nbytes, borrow, force))
        return real(self, account, nbytes, borrow=borrow, force=force)

    monkeypatch.setattr(MemoryBudget, "try_reserve", spy)
    ctx = IoContext(budget)
    try:
        open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
        # 100,000 float64 values: 888,890 characters, 5.6 MB to keep (attr_text_nbytes), more
        # than the account's limit (3.2 MiB) but well within the total.
        with pytest.raises(BudgetExceededError):
            job_attr_value(
                ctx,
                token(),
                token_id=1,
                view=VIEW,
                file_id=1,
                path="/attrs/on_dataset",
                name="big_f8",
            )
        text_calls = [c for c in calls if c[0] == DECODED_STRINGS and c[1] > 3 * MiB]
        assert text_calls
        assert all(not borrow for _, _, borrow, _ in text_calls)
        assert budget.used(DECODED_STRINGS) == 0
        value = job_attr_value(
            ctx,
            token(),
            token_id=2,
            view=VIEW,
            file_id=1,
            path="/attrs/on_dataset",
            name="big_f8",
            allow_temporary_budget=2 * MiB,
        )
        try:
            assert not value.clipped
            assert value.text.endswith("99998.0, 99999.0]")
            assert value.nbytes > budget.limit(DECODED_STRINGS)
            assert budget.used(DECODED_STRINGS) == value.nbytes == ioc.attr_text_nbytes(value.text)
            final = [c for c in calls if c[1] == value.nbytes]
            assert final[-1][2:] == (False, True)  # no borrow; forced by the approved raise
        finally:
            value.release()
    finally:
        ctx.close_all()
    assert budget.used() == 0


# ---------------------------------------------------------------------------------- 7.1
def test_tune_metadata_raises_the_cap_for_an_oversize_heap(
    fixtures: FixtureStore, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = IoContext(budget, handle_mdc_max=64 * KiB)
    seen: list[Any] = []
    real_status = LocalH5File.metadata_cache_status

    def status_spy(self: LocalH5File) -> Any:
        status = real_status(self)
        seen.append(status)
        return status

    monkeypatch.setattr(LocalH5File, "metadata_cache_status", status_spy)
    try:
        open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"))
        handle = ctx.handle(1)
        assert real_status(handle).configured_max == 64 * KiB
        seen.clear()
        page = job_page(
            ctx, token(), file_id=1, node_id=1, gen=1, group="/wide", start=0, count=PAGE_SIZE
        )
        assert not page.slow_badges
        before = seen[0]
        assert before.cur_size > before.configured_max == 64 * KiB  # the heap does not fit
        target = ceil_div(before.cur_size + MDC_HEADROOM, MDC_RAISE_STEP) * MDC_RAISE_STEP
        raised = real_status(handle)
        assert raised.configured_max == target
        assert raised.cur_size <= target
        assert ctx.tune_metadata(1) is None  # nothing more to do
        assert handle.metadata_cache_bytes == budget.used(HDF5_CACHES)
        refreshed = job_refresh(ctx, token(), file_id=1)
        assert isinstance(refreshed, FileOpened)
        assert real_status(ctx.handle(1)).configured_max == target  # re-applied by core
        assert not ctx.huge_heap(1)
    finally:
        ctx.close_all()


def test_huge_heap_when_the_ceiling_is_too_low(
    fixtures: FixtureStore, budget: MemoryBudget
) -> None:
    ctx = IoContext(budget, mdc_ceiling=64 * KiB, handle_mdc_max=64 * KiB)
    try:
        open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"))
        page = job_page(
            ctx, token(), file_id=1, node_id=1, gen=1, group="/wide", start=0, count=PAGE_SIZE
        )
        assert page.slow_badges
        assert ctx.huge_heap(1)
        status = ctx.handle(1).metadata_cache_status()
        assert status.cur_size > status.configured_max == 64 * KiB  # never raised
        later = job_page(
            ctx, token(), file_id=1, node_id=1, gen=1, group="/wide", start=1_000, count=PAGE_SIZE
        )
        assert later.slow_badges
    finally:
        ctx.close_all()


def test_bad_tuning_arguments(budget: MemoryBudget) -> None:
    with pytest.raises(ValueError, match="handle_mdc_max"):
        IoContext(budget, mdc_ceiling=64 * KiB, handle_mdc_max=128 * KiB)
    with pytest.raises(ValueError, match="handle_mdc_max"):
        IoContext(budget, mdc_ceiling=256 * MiB)


def test_zoo_never_reconfigures_the_cache_after_open(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    caps: list[int] = []
    raises: list[int] = []
    real_cap = fh_mod._cap_metadata_cache
    real_raise = LocalH5File.raise_metadata_cache

    def cap_spy(fid: Any, max_size: int) -> None:
        caps.append(max_size)
        real_cap(fid, max_size)

    def raise_spy(self: LocalH5File, max_size: int) -> int:
        raises.append(max_size)
        return real_raise(self, max_size)

    monkeypatch.setattr(fh_mod, "_cap_metadata_cache", cap_spy)
    monkeypatch.setattr(LocalH5File, "raise_metadata_cache", raise_spy)
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    queue = deque(["/"])
    while queue:
        group = queue.popleft()
        page = job_page(
            ctx, token(), file_id=1, node_id=1, gen=1, group=group, start=0, count=PAGE_SIZE
        )
        rows = tuple(
            (i, n, int(k)) for i, (n, k) in enumerate(zip(page.names, page.kinds, strict=True))
        )
        drain(
            ctx,
            functools.partial(
                job_badges, file_id=1, node_id=1, gen=1, group=group, rows=rows[:100]
            ),
        )
        job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path=group)
        for name, kind in zip(page.names, page.kinds, strict=True):
            if kind == Kind.GROUP and name not in ("self", "root") and group.count("/") < 2:
                queue.append(child(group, name))
    assert raises == []
    assert caps == [MDC_MAX_SIZE]  # the open's own no-op cap (HDF5's default already)


# ---------------------------------------------------------------------------------- liveness
@pytest.fixture
def scratch(fixtures: FixtureStore, tmp_path: Path) -> Path:
    path = tmp_path / "scratch.h5"
    shutil.copy(fixtures.path("zoo", "userblock.h5"), path)
    return path


MODIFY = """
import sys
import h5py

with h5py.File(sys.argv[1], "a", locking=False) as f:
    f.attrs["touched"] = 1
    f.create_dataset("added", data=list(range(100)))
"""


@needs_posix
def test_file_changed_by_a_writer_process(scratch: Path, ctx: IoContext) -> None:
    open_ok(ctx, scratch)
    assert job_check_files(ctx, token(), file_ids=(1,)) == []
    before = scratch.stat()
    subprocess.run([sys.executable, "-c", MODIFY, str(scratch)], check=True, timeout=60)
    after = scratch.stat()
    assert (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns)
    events = job_check_files(ctx, token(), file_ids=(1, 99))
    assert len(events) == 1
    event = events[0]
    assert (event.file_id, event.state) == (1, "changed")
    assert event.error is not None
    assert event.error.kind == "FileChangedError"
    assert_plain(events)
    assert job_check_files(ctx, token(), file_ids=(1,)) == []  # only changes are reported
    refreshed = job_refresh(ctx, token(), file_id=1)
    assert "added" in refreshed.root_page.names
    assert job_check_files(ctx, token(), file_ids=(1,)) == []


def test_file_changed_when_its_mtime_moves(scratch: Path, ctx: IoContext) -> None:
    """The ``changed`` path on every platform (Windows lets another program change the times
    of a file HDF5 holds open, not write it)."""
    open_ok(ctx, scratch)
    st = scratch.stat()
    os.utime(scratch, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    (event,) = job_check_files(ctx, token(), file_ids=(1,))
    assert (event.file_id, event.state) == (1, "changed")
    assert event.error is not None
    assert event.error.kind == "FileChangedError"
    assert job_check_files(ctx, token(), file_ids=(1,)) == []
    job_refresh(ctx, token(), file_id=1)
    assert job_check_files(ctx, token(), file_ids=(1,)) == []


@needs_posix
def test_file_gone_after_delete(scratch: Path, ctx: IoContext) -> None:
    open_ok(ctx, scratch)
    scratch.unlink()
    events = job_check_files(ctx, token(), file_ids=(1,))
    assert [(e.file_id, e.state) for e in events] == [(1, "gone")]
    assert events[0].error is not None
    assert events[0].error.kind == "FileGoneError"
    assert job_check_files(ctx, token(), file_ids=(1,)) == []
    with pytest.raises(TinyH5Error):
        job_refresh(ctx, token(), file_id=1)
    assert ctx.file_ids() == []  # a failed refresh forgets the file
    assert ctx.budget.used(HDF5_CACHES) == 0


def test_replaced_file_is_gone_not_changed(scratch: Path, ctx: IoContext, tmp_path: Path) -> None:
    open_ok(ctx, scratch)
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f["y"] = 1
    if sys.platform == "win32":
        pytest.skip("an open file cannot be replaced on Windows")
    os.replace(other, scratch)
    events = job_check_files(ctx, token(), file_ids=(1,))
    assert [(e.file_id, e.state) for e in events] == [(1, "gone")]


# ---------------------------------------------------------------------------------- 400k chunks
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
    for i in range(5):
        f.create_dataset(f"small_{i}", data=np.arange(10))
"""


@pytest.fixture(scope="session")
def chunks_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("chunks") / "many_chunks.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_CHUNKS, str(path), "400000"], check=True, timeout=240
    )
    return path


def test_many_chunks_go_to_size_pending(chunks_file: Path, ctx: IoContext) -> None:
    open_ok(ctx, chunks_file)
    names, kinds = _names_kinds(ctx, "/", 0, PAGE_SIZE)
    rows = tuple((i, n, int(k)) for i, (n, k) in enumerate(zip(names, kinds, strict=True)))
    values, times = drain(
        ctx, functools.partial(job_badges, file_id=1, node_id=0, gen=0, group="/", rows=rows)
    )
    # a slice that runs past BADGE_SLICE_MS delivers its rows as a partial batch (a slow
    # machine may need several): the rows of every batch, not only the last one's
    batches = [v for v in values if isinstance(v, BadgeBatch)]
    assert len(batches) == len(values)
    assert [b.final for b in batches] == [False] * (len(batches) - 1) + [True]
    delivered = [r for b in batches for r in b.rows]
    assert sorted(delivered) == [i for i, _n, _k in rows]
    sizes = dict(zip(delivered, (s for b in batches for s in b.sizes), strict=True))
    big = names.index("big")
    assert [r for b in batches for r in b.size_pending] == [big]
    assert sizes[big] == -1
    assert all(s > 0 for r, s in sizes.items() if r != big)
    assert max(times) < limit(BADGE_SLICE_MS, 5 * BADGE_SLICE_MS)
    t0 = time.perf_counter()
    inspected = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/big")
    elapsed = (time.perf_counter() - t0) * 1e3
    assert inspected.info.storage_pending
    assert inspected.info.chunk_grid == 400_000 > STORAGE_SIZE_IO_MAX_CHUNKS
    assert elapsed < limit(15, 75)


# ---------------------------------------------------------------------------------- misc
def test_close_all_closes_every_handle(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    ctx = IoContext(budget)
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"), file_id=1)
    open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"), file_id=2)
    handles = [ctx.handle(1), ctx.handle(2)]
    assert budget.used(HDF5_CACHES) > 0
    ctx.close_all()
    assert all(not h.is_open for h in handles)
    assert ctx.file_ids() == []
    assert budget.used(HDF5_CACHES) == 0


def test_refresh_lists_the_root_again(scratch: Path, ctx: IoContext) -> None:
    first = open_ok(ctx, scratch)
    second = job_refresh(ctx, token(), file_id=1)
    assert isinstance(second, FileOpened)
    assert second.root_page.names == first.root_page.names
    assert second.file_id == 1
    assert_plain(second)


# ---------------------------------------------------------------------------------- M3: Slicer
def _spy_inspects(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Paths every ``inspect_node`` call (the Slicer's and the Inspector's) describes."""
    calls: list[str] = []
    for module in (ioc, slicer_mod):
        original = module.inspect_node

        def spy(handle: Any, path: str, *args: Any, _o: Any = original, **kwargs: Any) -> Any:
            calls.append(path)
            return _o(handle, path, *args, **kwargs)

        monkeypatch.setattr(module, "inspect_node", spy)
    return calls


def test_inspect_shares_the_dataset_nodeinfo_with_the_slicer(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3 4.2.8 [RD6]: a dataset's inspect is adopted by the I/O thread's Slicer and the
    object the Slicer keeps is delivered; the next inspect (and the grid's ``Slicer.info``)
    reuse it without describing the dataset again."""
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    handle = ctx.handle(1)
    calls = _spy_inspects(monkeypatch)
    first = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/dtypes/int32")
    assert calls == ["/dtypes/int32"]
    assert ctx.slicer.peek_info(handle, "/dtypes/int32") is first.info
    assert ctx.slicer.info(handle, "/dtypes/int32") is first.info
    again = job_inspect(ctx, token(), token_id=2, view=VIEW, file_id=1, path="/dtypes/int32")
    assert again.info is first.info
    assert again.nbytes == first.nbytes
    assert calls == ["/dtypes/int32"]  # served from the shared snapshot
    assert ctx.link_kind(1, "/dtypes/int32") is NodeKind.DATASET
    assert ctx.budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes > 0


def test_the_grid_first_then_the_inspector_share_one_nodeinfo(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    handle = ctx.handle(1)
    wide = ctx.slicer.info(handle, "/dtypes/compound_wide")
    calls = _spy_inspects(monkeypatch)
    inspected = job_inspect(
        ctx, token(), token_id=1, view=VIEW, file_id=1, path="/dtypes/compound_wide"
    )
    assert inspected.info is wide
    assert calls == []


def test_links_and_groups_are_inspected_as_in_m2(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A soft link's snapshot in the Slicer is not taken for the link (its ``kind`` is the
    link's): the path is inspected as in M2, and the resolved dataset is adopted under the
    link's path (the Slicer keeps its equal snapshot); groups and broken links are never
    adopted."""
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    handle = ctx.handle(1)
    by_slicer = ctx.slicer.info(handle, "/links/soft")
    assert by_slicer.kind is NodeKind.SOFT_LINK
    calls = _spy_inspects(monkeypatch)
    soft = job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/links/soft").info
    assert calls == ["/links/soft", "/links/soft"]  # unresolved, then resolved (M2)
    assert (soft.kind, soft.target_kind) == (NodeKind.SOFT_LINK, NodeKind.DATASET)
    assert soft is by_slicer
    group = job_inspect(ctx, token(), token_id=2, view=VIEW, file_id=1, path="/groups").info
    assert group.is_group
    assert ctx.slicer.peek_info(handle, "/groups") is None
    broken = job_inspect(
        ctx, token(), token_id=3, view=VIEW, file_id=1, path="/links/soft_broken"
    ).info
    assert broken.kind is NodeKind.BROKEN_LINK
    assert ctx.slicer.peek_info(handle, "/links/soft_broken") is None


def test_close_and_refresh_make_the_slicer_forget_the_file(
    fixtures: FixtureStore, tmp_path: Path, budget: MemoryBudget
) -> None:
    path = tmp_path / "zoo copy.h5"
    shutil.copy(fixtures.path("zoo", "zoo.h5"), path)
    ctx = IoContext(budget)
    try:
        open_ok(ctx, path)
        info = job_inspect(
            ctx, token(), token_id=1, view=VIEW, file_id=1, path="/dtypes/int16"
        ).info
        assert ctx.slicer.peek_info(ctx.handle(1), "/dtypes/int16") is info
        assert budget.used(DECODED_STRINGS) == ctx.slicer.info_nbytes > 0
        job_refresh(ctx, token(), file_id=1)
        assert ctx.slicer.info_nbytes == 0
        assert ctx.slicer.peek_info(ctx.handle(1), "/dtypes/int16") is None
        assert budget.used(DECODED_STRINGS) == 0
        job_inspect(ctx, token(), token_id=2, view=VIEW, file_id=1, path="/dtypes/int16")
        assert ctx.slicer.info_nbytes > 0
        job_close(ctx, token(), file_id=1)
        assert ctx.slicer.info_nbytes == 0
        assert budget.used(DECODED_STRINGS) == 0
    finally:
        ctx.close_all()
    assert budget.used() == 0


def test_close_all_closes_the_slicer_before_the_handles(
    fixtures: FixtureStore, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = IoContext(budget)
    open_ok(ctx, fixtures.path("zoo", "zoo.h5"))
    slicer = ctx.slicer
    assert ctx.slicer is slicer  # created once, on first use
    job_inspect(ctx, token(), token_id=1, view=VIEW, file_id=1, path="/dtypes/float64")
    assert slicer.info_nbytes > 0
    order: list[str] = []
    original_slicer_close = slicer.close
    handle = ctx.handle(1)
    original_handle_close = handle.close

    def slicer_close() -> None:
        order.append("slicer")
        original_slicer_close()

    def handle_close() -> None:
        order.append("handle")
        original_handle_close()

    monkeypatch.setattr(slicer, "close", slicer_close)
    monkeypatch.setattr(handle, "close", handle_close)
    ctx.close_all()
    assert order == ["slicer", "handle"]
    assert budget.used() == 0
    assert ctx.slicer is not slicer  # a later use gets a new one
    ctx.close_all()


def test_root_attrs_are_fixed_size_conventions(
    fixtures: FixtureStore, ctx: IoContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``root_attrs``: the root's fixed-size convention attributes (pandas_store's
    ``PYTABLES_FORMAT_VERSION``), read once per file until a refresh."""
    open_ok(ctx, fixtures.path("pandas_store", "pandas_store.h5"))
    listings: list[str] = []
    original = ni.list_attrs

    def spy(handle: Any, path: str, **kwargs: Any) -> Any:
        listings.append(path)
        assert kwargs["read_vlen"] is False
        assert kwargs["value_limit"] == ROOT_ATTR_VALUE_LIMIT
        return original(handle, path, **kwargs)

    monkeypatch.setattr(ioc, "list_attrs", spy)
    root = ctx.root_attrs(1)
    assert "PYTABLES_FORMAT_VERSION" in root
    assert set(root) <= set(CONVENTION_NAMES)
    assert_plain(root, max_items=None)
    root["PYTABLES_FORMAT_VERSION"] = "changed by the caller"
    assert ctx.root_attrs(1) != root  # a copy is returned
    assert listings == ["/"]  # read once
    job_refresh(ctx, token(), file_id=1)
    ctx.root_attrs(1)
    assert listings == ["/", "/"]  # a refresh reads it again
    with pytest.raises(TinyH5Error, match="no longer open"):
        ctx.root_attrs(9)


def test_root_attrs_without_conventions(fixtures: FixtureStore, ctx: IoContext) -> None:
    open_ok(ctx, fixtures.path("wide_group", "wide_group.h5"))
    assert ctx.root_attrs(1) == {}


@pytest.fixture
def conventions_file(tmp_path: Path) -> Path:
    path = tmp_path / "conventions.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("d", data=np.arange(4.0))
        d.attrs["units"] = "hours since 2000-01-01"  # variable-length: left to the worker
        d.attrs.create("calendar", np.bytes_("standard"))  # fixed-size: read here
        d.attrs["_FillValue"] = np.float64(-1.0)
        d.attrs["missing_value"] = np.zeros(1_000)  # 8,000 bytes: larger than the limit
        d.attrs["comment"] = "not a convention"
        d.attrs["CLASS"] = d.ref  # a reference: never read for the grid
        d.attrs.create("tz", data=h5py.Empty("f4"))
    return path


def test_listed_conventions(conventions_file: Path, ctx: IoContext) -> None:
    open_ok(ctx, conventions_file)
    wanted = {"units", "calendar", "_FillValue", "missing_value", "CLASS", "tz"}.__contains__
    fixed, vlen = listed_conventions(ctx.handle(1), "/d", wanted, value_limit=4 * KiB)
    assert vlen == {"units"}
    assert set(fixed) == {"calendar", "_FillValue"}
    assert fixed["calendar"] == b"standard"
    assert fixed["_FillValue"] == -1.0
    assert_plain(fixed, max_items=None)
    nothing, none = listed_conventions(ctx.handle(1), "/d", lambda _: False, value_limit=4 * KiB)
    assert (nothing, none) == ({}, frozenset())


# ---------------------------------------------------------------------------------- M4: cache
def _pyramid_file(path: Path) -> Path:
    """A small committed-looking pyramid file (one level of a 100-row column)."""
    from tinyh5.core.decimate import PyramidLevel, aggregate_uniform, level_bucket
    from tinyh5.core.pyramidfile import PyramidWriter
    from tinyh5.core.stats import Moments

    values = np.arange(100.0)
    writer = PyramidWriter(str(path), 100, np.dtype("f8"), (1,), {"k": str(path)})
    rec = aggregate_uniform(values, 0, level_bucket(1))
    writer.write(PyramidLevel.from_records(1, 100, 0, rec))
    moments = Moments()
    moments.update(values)
    writer.finish(moments.result(rows=100, exact=True), {"sorted": None, "first_break_row": None})
    return Path(writer.path)


def test_without_a_cache_root_the_disk_cache_is_off(budget: MemoryBudget) -> None:
    """``cache_root=None`` (every M2/M3 construction): no cache, nothing written, and
    ``AppPaths.default()`` is never a fallback (M4 4.2.7)."""
    ctx = IoContext(budget)
    try:
        assert ctx.cache_root is None
        assert ctx.plot_cache is None
        ctx.set_plot_cache_cap(5)  # remembered, harmless
        assert ctx.plot_cache is None
        with pytest.raises(ValueError, match="negative"):
            ctx.set_plot_cache_cap(-1)
    finally:
        ctx.close_all()


def test_the_plot_cache_and_its_first_use_cleanup(budget: MemoryBudget, tmp_path: Path) -> None:
    """With a root: one ``PlotCache`` with the default cap (1 GiB), a cap set later; its first
    use removes temporaries older than ``TEMP_MAX_AGE_S`` and keeps fresh ones."""
    from tinyh5.services.plot_cache import CACHE_CAP_DEFAULT, TEMP_MAX_AGE_S, CacheKey

    root = tmp_path / "cache" / "pyramids"
    root.mkdir(parents=True)
    key = CacheKey("/f.h5", 1, 2, "/d", "c", "<f8", (3,))
    old = root / f"{key.name()}.tmp.123.0badc0de"
    fresh = root / f"{key.name()}.tmp.124.0badc0df"
    for p in (old, fresh):
        p.write_bytes(b"\0" * 10)
    past = time.time() - TEMP_MAX_AGE_S - 60
    os.utime(old, (past, past))
    ctx = IoContext(budget, cache_root=root)
    try:
        assert ctx.cache_root == root
        assert old.exists()  # nothing happens before the first use
        cache = ctx.plot_cache
        assert cache is not None
        assert cache is ctx.plot_cache  # one cache
        assert cache.root == root
        assert cache.cap == CACHE_CAP_DEFAULT
        assert not old.exists()
        assert fresh.exists()
        ctx.set_plot_cache_cap(64 * MiB)
        assert cache.cap == 64 * MiB
    finally:
        ctx.close_all()


def _closed(reader: Any) -> bool:
    return bool(reader.closed)


def test_pyramid_readers_are_an_lru_of_eight(budget: MemoryBudget, tmp_path: Path) -> None:
    from tinyh5.core.pyramidfile import CacheFileError

    files = [_pyramid_file(tmp_path / f"p{k}.pyr") for k in range(10)]
    ctx = IoContext(budget, cache_root=tmp_path)
    try:
        readers = [ctx.pyramid_reader(str(p)) for p in files[:8]]
        assert ctx.pyramid_reader(str(files[0])) is readers[0]  # p0 now most recently used
        assert ioc.PYRAMID_READERS_MAX == 8
        ninth = ctx.pyramid_reader(str(files[8]))
        assert _closed(readers[1])  # the least recently used went
        assert not _closed(readers[0])
        assert not _closed(ninth)
        assert len(ctx.reader_paths()) == 8
        level = ninth.read_level(1, 0, 2)
        assert level.count == 2
        ctx.close_readers([str(files[8]), str(tmp_path / "unknown.pyr")])
        assert _closed(ninth)
        assert str(files[8]) not in ctx.reader_paths()
        again = ctx.pyramid_reader(str(files[8]))
        assert again is not ninth
        assert not _closed(again)
        with pytest.raises(FileNotFoundError):
            ctx.pyramid_reader(str(tmp_path / "missing.pyr"))
        bad = tmp_path / "bad.pyr"
        bad.write_bytes(b"garbage")
        with pytest.raises(CacheFileError):
            ctx.pyramid_reader(str(bad))
        assert str(bad) not in ctx.reader_paths()
        held = [ctx.pyramid_reader(p) for p in ctx.reader_paths()]
    finally:
        ctx.close_all()
    assert all(_closed(r) for r in held)  # close_all closes the readers (before the handles)
    assert ctx.reader_paths() == []


# ---------------------------------------------------------------------------------- M5b: cache root
def _root_now(ctx: IoContext) -> Path | None:
    """The context's root, read afresh (no narrowing from earlier asserts)."""
    return ctx.cache_root


def _cache_now(ctx: IoContext) -> object:
    return ctx.plot_cache


def test_set_plot_cache_root_closes_the_old_roots_readers(
    budget: MemoryBudget, tmp_path: Path
) -> None:
    """Milestone 5b (4.2.5, 3.5.3): a new root closes the readers of the old root's files only,
    later caches use the new root with the current cap (its first use cleans its own old
    temporaries), ``None`` turns the disk cache off, a spelling of the current root is a no-op
    and a relative root is refused. The old root's files are not touched."""
    from tinyh5.services.plot_cache import TEMP_MAX_AGE_S, CacheKey

    old_root = tmp_path / "old" / "pyramids"
    new_root = tmp_path / "new" / "pyramids"
    old_root.mkdir(parents=True)
    new_root.mkdir(parents=True)
    in_old = [_pyramid_file(old_root / f"o{k}.pyr") for k in range(2)]
    elsewhere = _pyramid_file(tmp_path / "elsewhere.pyr")
    key = CacheKey("/f.h5", 1, 2, "/d", "c", "<f8", (3,))
    stale = new_root / f"{key.name()}.tmp.123.0badc0de"
    stale.write_bytes(b"\0" * 10)
    past = time.time() - TEMP_MAX_AGE_S - 60
    os.utime(stale, (past, past))
    ctx = IoContext(budget, cache_root=old_root)
    try:
        ctx.set_plot_cache_cap(64 * MiB)
        first = ctx.plot_cache
        assert first is not None
        readers = [ctx.pyramid_reader(str(p)) for p in (*in_old, elsewhere)]
        ctx.set_plot_cache_root(Path(str(old_root) + "/"))  # the same root: nothing happens
        assert ctx.plot_cache is first
        assert not any(_closed(r) for r in readers)
        ctx.set_plot_cache_root(new_root)
        assert ctx.cache_root == new_root
        assert _closed(readers[0])
        assert _closed(readers[1])
        assert not _closed(readers[2])  # not a file of the old root
        assert ctx.reader_paths() == [str(elsewhere)]
        assert all(p.exists() for p in in_old)  # the old root is cleared by its own job
        cache = ctx.plot_cache
        assert cache is not None
        assert cache is not first
        assert (cache.root, cache.cap) == (new_root, 64 * MiB)
        assert not stale.exists()  # the new root's first use cleaned it
        ctx.set_plot_cache_root(None)
        assert _root_now(ctx) is None
        assert _cache_now(ctx) is None
        with pytest.raises(ValueError, match="absolute"):
            ctx.set_plot_cache_root(Path("relative/pyramids"))
        assert _root_now(ctx) is None
    finally:
        ctx.close_all()
    assert ctx.reader_paths() == []

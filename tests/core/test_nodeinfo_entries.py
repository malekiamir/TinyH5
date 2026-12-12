"""``child_entries`` and ``locate_child`` (M2 contract 4.1): pages of names with each link's
kind and address read in the iteration callback, and a name's position in native order."""

from __future__ import annotations

import array
import pickle
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest
from h5py import h5g

from tests import guard
from tests.conftest import ZOO_LONGDOUBLE, FixtureStore
from tinyh5.core import nodeinfo as ni
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import (
    CorruptFileError,
    FileGoneError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import (
    ENTRY_DATASET,
    ENTRY_DATATYPE,
    ENTRY_EXTERNAL,
    ENTRY_GROUP,
    ENTRY_SOFT,
    ENTRY_UNKNOWN,
    ENTRY_USER,
    ChildEntries,
    NodeKind,
    child_entries,
    child_links,
    inspect_node,
    locate_child,
)

WIDE_LINKS = 20_004  # ci profile of wide_group.h5
_LINK_ENTRY = {"soft": ENTRY_SOFT, "external": ENTRY_EXTERNAL, "user": ENTRY_USER}
_OBJECT_ENTRY = {
    NodeKind.GROUP: ENTRY_GROUP,
    NodeKind.DATASET: ENTRY_DATASET,
    NodeKind.DATATYPE: ENTRY_DATATYPE,
}


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * 1024 * 1024)


def _open(path: Path, budget: MemoryBudget) -> LocalH5File:
    handle = LocalH5File(path, budget)
    handle.open()
    return handle


@pytest.fixture
def zoo(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with _open(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        yield handle


@pytest.fixture
def wide(fixtures: FixtureStore, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with _open(fixtures.path("wide_group", "wide_group.h5"), budget) as handle:
        yield handle


def _join(group: str, name: str) -> str:
    return f"{group.rstrip('/')}/{name}"


def expected_kinds(handle: LocalH5File, group: str, names: list[str]) -> list[int]:
    """Kinds from M1's API: link types from ``child_links``, objects from ``inspect_node``."""
    kinds: list[int] = []
    links = {link.name: link for link in child_links(handle, group, 0, 1 << 62)}
    for name in names:
        link = links[name]
        if link.link_type != "hard":
            kinds.append(_LINK_ENTRY[link.link_type])
            continue
        try:
            info = inspect_node(handle, _join(group, name), resolve_links=False)
        except CorruptFileError:
            kinds.append(ENTRY_UNKNOWN)
        else:
            kinds.append(_OBJECT_ENTRY[info.kind])
    return kinds


def check_page(handle: LocalH5File, group: str, start: int, count: int) -> ChildEntries:
    page = child_entries(handle, group, start, count)
    links = child_links(handle, group, start, count)
    assert page.names == [link.name for link in links]
    assert list(page.addrs) == [-1 if link.address is None else link.address for link in links]
    assert page.addrs.typecode == "q"
    assert len(page.kinds) == len(page.names)
    assert page.exhausted == (len(page.names) < count)
    return page


# ---------------------------------------------------------------------------- wide group
@pytest.mark.parametrize("start", [0, 999, 1_000, 19_999, WIDE_LINKS, 25_000])
def test_wide_pages_match_child_links(wide: LocalH5File, start: int) -> None:
    page = check_page(wide, "/wide", start, 1_000)
    assert len(page.names) == max(0, min(1_000, WIDE_LINKS - start))
    assert page.exhausted == (start + 1_000 > WIDE_LINKS)
    assert page.index_type == "name"
    assert list(page.kinds) == expected_kinds(wide, "/wide", page.names)


def test_wide_paged_to_exhaustion(wide: LocalH5File) -> None:
    names: list[str] = []
    while not (page := child_entries(wide, "/wide", len(names), 1_000)).exhausted:
        names.extend(page.names)
    names.extend(page.names)
    assert len(names) == len(set(names)) == WIDE_LINKS
    assert names[0] == "c0000000"
    assert names[-1] == "日本語"  # non-ASCII names decode (and sort by their bytes)
    assert child_entries(wide, "/wide", 0, WIDE_LINKS).exhausted is False  # exactly all
    assert child_entries(wide, "/wide", WIDE_LINKS, 1).exhausted is True


def test_count_zero_and_bad_arguments(wide: LocalH5File) -> None:
    page = child_entries(wide, "/wide", 0, 0)
    assert (page.names, page.kinds, list(page.addrs), page.exhausted) == ([], b"", [], False)
    for start, count in ((-1, 10), (0, -1)):
        with pytest.raises(ValueError, match="non-negative"):
            child_entries(wide, "/wide", start, count)
    huge = child_entries(wide, "/wide", 1 << 64, 10)  # past HDF5's hsize_t: nothing there
    assert (huge.names, huge.exhausted) == ([], True)


# ----------------------------------------------------------------------------------- zoo
def test_zoo_walk_matches_child_links_and_kinds(zoo: LocalH5File) -> None:
    guard.reset_read_counts()
    root = inspect_node(zoo, "/")
    assert root.address is not None
    seen = {root.address.addr}
    queue: deque[str] = deque(["/"])
    groups = objects = 0
    while queue:
        group = queue.popleft()
        groups += 1
        info = inspect_node(zoo, group)
        start = 0
        while True:
            page = check_page(zoo, group, start, 1_000)
            assert page.index_type == info.index_type
            assert list(page.kinds) == expected_kinds(zoo, group, page.names)
            for name, kind, addr in zip(page.names, page.kinds, page.addrs, strict=True):
                if addr == -1 or addr in seen:
                    continue  # links, and hard links back to objects already visited
                seen.add(addr)
                objects += 1
                if kind == ENTRY_GROUP:
                    queue.append(_join(group, name))
            start += len(page.names)
            if page.exhausted:
                break
    # Besides the root: 5,142 objects, 5,021 groups, 119 datasets, 2 others (M2 fact C9: 5,118
    # objects with 96 datasets; Milestone 3 added 13 /dtypes and 4 /shapes datasets, Milestone
    # 5b the group /netcdf_dsg and its 6 datasets); on x86_64 Linux also /dtypes/longdouble.
    assert groups == 1 + 5_021
    assert objects == 5_142 + ZOO_LONGDOUBLE
    assert guard.read_counts() == {}  # metadata only: no dataset value was read


def test_zoo_links_are_never_resolved(zoo: LocalH5File) -> None:
    page = child_entries(zoo, "/links", 0, 1_000)
    kinds = dict(zip(page.names, page.kinds, strict=True))
    addrs = dict(zip(page.names, page.addrs, strict=True))
    for name in ("soft", "soft_broken", "soft_loop_a", "soft_to_group", "soft_relative"):
        assert kinds[name] == ENTRY_SOFT
        assert addrs[name] == -1
    for name in ("external", "external_missing", "external_self"):
        assert kinds[name] == ENTRY_EXTERNAL
        assert addrs[name] == -1
    assert kinds["hard"] == ENTRY_DATASET


def test_cycle_rows_have_their_ancestors_addresses(zoo: LocalH5File) -> None:
    page = child_entries(zoo, "/cycle", 0, 1_000)
    addrs = dict(zip(page.names, page.addrs, strict=True))
    root, cycle = inspect_node(zoo, "/").address, inspect_node(zoo, "/cycle").address
    assert root is not None
    assert cycle is not None
    assert addrs == {"self": cycle.addr, "root": root.addr}
    assert set(page.kinds) == {ENTRY_GROUP}


def test_empty_group(zoo: LocalH5File) -> None:
    page = child_entries(zoo, "/groups/empty", 0, 1_000)
    assert (page.names, page.kinds, list(page.addrs), page.exhausted) == ([], b"", [], True)


def test_not_a_group_or_missing_or_closed(zoo: LocalH5File, budget: MemoryBudget) -> None:
    with pytest.raises(ObjectNotFoundError):
        child_entries(zoo, "/no/such/group", 0, 10)
    with pytest.raises(TinyH5Error, match="not a group"):
        child_entries(zoo, "/links/hard", 0, 10)
    with pytest.raises(TinyH5Error):
        child_entries(zoo, "/links/soft_broken", 0, 10)
    with pytest.raises(ObjectNotFoundError):
        locate_child(zoo, "/no/such/group", "x")
    closed = LocalH5File(zoo.path, budget)
    with pytest.raises(TinyH5Error, match="closed"):
        child_entries(closed, "/", 0, 10)


# --------------------------------------------------------------------------- damaged files
def test_damaged_header_child_is_unknown(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    path = fixtures.path("bad", "bad_corrupt_header.h5")
    victim = fixtures.info("bad")["files"]["bad_corrupt_header.h5"]["corrupted_header"]["path"]
    group, _, name = victim.rpartition("/")
    with _open(path, budget) as handle:
        page = child_entries(handle, group, 0, 1_000)
        kinds = dict(zip(page.names, page.kinds, strict=True))
        assert kinds[name] == ENTRY_UNKNOWN
        assert ENTRY_DATASET in kinds.values()  # its sibling is still described
        links = {link.name: link for link in child_links(handle, group, 0, 1_000)}
        assert page.addrs[page.names.index(name)] == links[name].address  # still identified
        with pytest.raises(CorruptFileError):
            inspect_node(handle, victim)


def test_unreadable_object_type_is_unknown_unless_the_file_is_gone(
    wide: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = h5g.get_objinfo

    def failing(loc: object, name: bytes, *args: object, **kwargs: object) -> object:
        if name == b"c0000001":
            raise RuntimeError("Can't get info for object (bad object header version number)")
        return real(loc, name, *args, **kwargs)

    monkeypatch.setattr(h5g, "get_objinfo", failing)  # the module nodeinfo calls through
    page = child_entries(wide, "/wide", 0, 3)
    assert list(page.kinds) == [ENTRY_DATASET, ENTRY_UNKNOWN, ENTRY_DATASET]
    monkeypatch.setattr(wide, "alive", lambda: False)  # deleted or replaced meanwhile
    with pytest.raises(FileGoneError):
        child_entries(wide, "/wide", 0, 3)


# ------------------------------------------------------------------- synthetic link kinds
@pytest.fixture
def links_file(tmp_path: Path) -> Path:
    path = tmp_path / "links.h5"
    with h5py.File(path, "w") as f:
        ordered = f.create_group("ordered", track_order=True)
        for name in ("b", "a", "c"):
            ordered.create_group(name)
        ordered["dset"] = 1
        ordered["type"] = np.dtype("<i4")  # a named datatype
        ordered["soft"] = h5py.SoftLink("/ordered/a")
        ordered["ext"] = h5py.ExternalLink("elsewhere.h5", "/x")
        raw = f.create_group("raw")
        h5g.create(raw.id, b"bad\xffname")
        h5g.create(raw.id, b"plain")
    return path


def test_every_kind_in_a_creation_order_group(links_file: Path, budget: MemoryBudget) -> None:
    with _open(links_file, budget) as handle:
        page = check_page(handle, "/ordered", 0, 100)
        assert page.index_type == "creation_order"
        # Native order of a compact group is its header's message order, not creation order.
        kinds = dict(zip(page.names, page.kinds, strict=True))
        assert kinds == {
            "b": ENTRY_GROUP,
            "a": ENTRY_GROUP,
            "c": ENTRY_GROUP,
            "dset": ENTRY_DATASET,
            "type": ENTRY_DATATYPE,
            "soft": ENTRY_SOFT,
            "ext": ENTRY_EXTERNAL,
        }
        addrs = dict(zip(page.names, page.addrs, strict=True))
        assert {name for name, addr in addrs.items() if addr < 0} == {"soft", "ext"}
        assert child_entries(handle, "/ordered", 5, 100).names == page.names[5:]
        for position, name in enumerate(page.names):
            assert locate_child(handle, "/ordered", name) == position


def test_undecodable_names_round_trip(links_file: Path, budget: MemoryBudget) -> None:
    with _open(links_file, budget) as handle:
        page = child_entries(handle, "/raw", 0, 100)
        bad = "bad\udcffname"  # surrogateescape keeps the byte
        assert page.names == [bad, "plain"]
        assert locate_child(handle, "/raw", bad) == 0
        assert locate_child(handle, "/raw", "plain") == 1
        assert inspect_node(handle, f"/raw/{bad}").kind is NodeKind.GROUP


def test_user_defined_links_are_reported_as_such(
    wide: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5 needs a registered link class to create one (h5py cannot), so the group is a
    stand-in whose iteration reports a type-65 link next to an ordinary soft link."""

    class Info:
        def __init__(self, ltype: int) -> None:
            self.type = ltype
            self.u = 0

    class Plist:
        valid = False  # nothing for the code under test to close

        def get_link_creation_order(self) -> int:
            return 0

    class Links:
        def iterate(self, visit: Callable[..., object], **_kwargs: object) -> None:
            for raw, ltype in ((b"ud", 65), (b"soft", int(h5py.h5l.TYPE_SOFT))):
                if visit(raw, Info(ltype)):
                    return

    class Group:
        valid = False
        links = Links()

        def get_create_plist(self) -> Plist:
            return Plist()

    monkeypatch.setattr(ni, "_open_group", lambda *_args, **_kwargs: Group())
    page = child_entries(wide, "/stand-in", 0, 10)
    assert page.names == ["ud", "soft"]
    assert list(page.kinds) == [ENTRY_USER, ENTRY_SOFT]
    assert list(page.addrs) == [-1, -1]
    assert page.exhausted


# ------------------------------------------------------------------------- cancellation
class Countdown:
    """``cancelled`` callback: False for the first ``calls`` calls, then True."""

    def __init__(self, calls: int) -> None:
        self.left = calls
        self.calls = 0

    def __call__(self) -> bool:
        self.calls += 1
        self.left -= 1
        return self.left < 0


def test_child_entries_cancel_every_thousand_links(wide: LocalH5File) -> None:
    never = Countdown(1 << 30)
    page = child_entries(wide, "/wide", 0, 5_000, cancelled=never)
    assert len(page.names) == 5_000
    assert never.calls == 5  # before iterating, then at links 1,000 ... 4,000
    stop = Countdown(2)  # stops at link 2,000
    with pytest.raises(InterruptedError, match="cancelled"):
        child_entries(wide, "/wide", 0, 5_000, cancelled=stop)
    assert stop.calls == 3
    early = Countdown(0)
    with pytest.raises(InterruptedError):
        child_entries(wide, "/wide", 0, 10, cancelled=early)
    assert early.calls == 1
    # The handle stays usable: nothing was left open by the interrupted walk.
    assert child_entries(wide, "/wide", 0, 3).names == ["c0000000", "c0000001", "c0000002"]


def test_exception_from_cancelled_propagates_unchanged(wide: LocalH5File) -> None:
    class Stop(Exception):
        pass

    def raising() -> bool:
        raise Stop("from the caller")

    calls = Countdown(1)

    def later() -> bool:
        if calls():
            raise Stop("later")
        return False

    with pytest.raises(Stop, match="from the caller"):
        child_entries(wide, "/wide", 0, 10, cancelled=raising)
    with pytest.raises(Stop, match="later"):  # raised inside h5py's callback: no SystemError
        child_entries(wide, "/wide", 0, 3_000, cancelled=later)
    with pytest.raises(Stop, match="from the caller"):
        locate_child(wide, "/wide", "c0000005", cancelled=raising)


# ------------------------------------------------------------------------------- locate
def test_locate_child_in_wide(wide: LocalH5File) -> None:
    assert locate_child(wide, "/wide", "c0012345") == 12_345
    assert locate_child(wide, "/wide", "c0000000") == 0
    assert locate_child(wide, "/wide", "日本語") == WIDE_LINKS - 1
    for name in ("c9999999", "", ".", "c0000001/x", "a\x00b", "\udcff\udcfe"):
        assert locate_child(wide, "/wide", name) is None


def test_locate_child_agrees_with_pages(zoo: LocalH5File) -> None:
    names = child_entries(zoo, "/groups/dense_5000", 0, 10_000).names
    assert len(names) == 5_000
    for position in (0, 1, 999, 1_000, 2_500, 4_999):
        assert locate_child(zoo, "/groups/dense_5000", names[position]) == position


def test_locate_child_cancel_every_ten_thousand_links(wide: LocalH5File) -> None:
    stop = Countdown(1)  # allowed to start, stopped at link 10,000
    with pytest.raises(InterruptedError, match="cancelled"):
        locate_child(wide, "/wide", "c0015000", cancelled=stop)
    assert stop.calls == 2
    never = Countdown(1 << 30)
    assert locate_child(wide, "/wide", "c0015000", cancelled=never) == 15_000
    assert never.calls == 2  # before walking and at link 10,000
    absent = Countdown(0)
    assert locate_child(wide, "/wide", "nope", cancelled=absent) is None
    assert absent.calls == 0  # H5Lexists answered: no walk


def test_entries_are_plain_values(wide: LocalH5File) -> None:
    page = child_entries(wide, "/wide", 0, 10)
    assert isinstance(page.names, list)
    assert all(type(n) is str for n in page.names)
    assert type(page.kinds) is bytes
    assert isinstance(page.addrs, array.array)
    checks: list[Callable[[], object]] = [lambda: page.index_type, lambda: page.exhausted]
    assert [type(c()) for c in checks] == [str, bool]
    copy = pickle.loads(pickle.dumps(page))  # noqa: S301  (our own bytes: the worker's pipe)
    assert (copy.names, copy.kinds, copy.addrs) == (page.names, page.kinds, page.addrs)
    assert (copy.index_type, copy.exhausted) == (page.index_type, page.exhausted)

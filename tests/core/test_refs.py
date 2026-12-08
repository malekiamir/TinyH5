"""core.refs: resolving object and region references without name lookups, and locating the
paths of object addresses with one link walk (M3 contract 4.1.2, 8.1.1; facts RN13-RN15)."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import ZOO_LONGDOUBLE, FixtureStore
from tinyh5.core import refs as refs_module
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import FileChangedError, FileGoneError, TinyH5Error
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import child_entries, inspect_node
from tinyh5.core.refs import LOCATE_CANCEL_EVERY, RefCell, locate_addresses, resolve_refs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import MiB

WINDOWS = sys.platform == "win32"

#: Links under zoo.h5's root (H5Lvisit counts every link once, groups visited once); Milestone
#: 5b's /netcdf_dsg added 7 (the group and its six datasets); x86_64 Linux adds /dtypes/longdouble.
ZOO_LINKS = 5156 + ZOO_LONGDOUBLE
ZOO_OBJ_TARGETS = ("/dtypes/int32", "/groups/empty", "/types/compound_t")


# ------------------------------------------------------------------------------- helpers
def guarded_calls() -> int:
    return sum(guard.read_counts().values())


def address(handle: LocalH5File, path: str) -> int:
    info = inspect_node(handle, path)
    assert info.address is not None
    return info.address.addr


def read_values(slicer: Slicer, handle: LocalH5File, path: str, field: str | None = None) -> Any:
    with slicer.read(handle, ReadRequest(path)) as result:
        return result.array if field is None else result.array[field]


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(256 * MiB)


@pytest.fixture
def slicer(budget: MemoryBudget) -> Iterator[Slicer]:
    s = Slicer(budget)
    yield s
    s.close()


@pytest.fixture
def zoo_path(fixtures: FixtureStore) -> Path:
    return fixtures.path("zoo", "zoo.h5")


@pytest.fixture
def zoo(zoo_path: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with open_file(zoo_path, budget) as handle:
        yield handle


@pytest.fixture
def no_name_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    """``H5Iget_name`` / ``H5Rget_name`` raise for the whole test (R11, rule 0.17)."""

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("H5Iget_name / H5Rget_name must not be called")

    monkeypatch.setattr(h5py.h5i, "get_name", forbidden)
    monkeypatch.setattr(h5py.h5r, "get_name", forbidden)


class _Walks:
    """Records the link walks of locate_addresses (one per call) and their link counts."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.walks: list[Any] = []
        record = self.walks

        class Recorded(refs_module._Walk):
            def __init__(self, *args: Any) -> None:
                super().__init__(*args)
                record.append(self)

        monkeypatch.setattr(refs_module, "_Walk", Recorded)

    @property
    def visited(self) -> list[int]:
        return [walk.visited for walk in self.walks]


# --------------------------------------------------------------------------- resolve_refs
@pytest.mark.usefixtures("no_name_lookups")
def test_object_references_of_zoo(fixtures: FixtureStore, zoo: LocalH5File, slicer: Slicer) -> None:
    targets = fixtures.info("zoo")["obj_refs"]
    assert tuple(targets[:3]) == ZOO_OBJ_TARGETS
    values = read_values(slicer, zoo, "/dtypes/obj_refs")
    before = guarded_calls()
    cells = resolve_refs(zoo, values)
    assert guarded_calls() == before  # no dataset value was read
    assert [cell.kind for cell in cells] == ["object", "object", "object", "null"]
    assert [cell.obj_type for cell in cells] == ["dataset", "group", "datatype", ""]
    assert cells[3] == RefCell("null")
    assert [cell.addr for cell in cells[:3]] == [address(zoo, p) for p in ZOO_OBJ_TARGETS]
    # The address is the object tree's (child_entries) address of the target.
    page = child_entries(zoo, "/dtypes", 0, 10_000)
    assert page.addrs[page.names.index("int32")] == cells[0].addr
    # The same references inside a compound, as one column.
    compound = read_values(slicer, zoo, "/dtypes/compound_refs", "obj")
    assert resolve_refs(zoo, compound) == cells
    # Plain values only: the records pickle and hold no h5py object.
    for cell in cells:
        assert all(not type(v).__module__.startswith("h5py") for v in vars_of(cell))


def vars_of(cell: RefCell) -> list[Any]:
    return [getattr(cell, name) for name in cell.__slots__]


@pytest.mark.usefixtures("no_name_lookups")
def test_region_references_of_zoo(fixtures: FixtureStore, zoo: LocalH5File, slicer: Slicer) -> None:
    cells = resolve_refs(zoo, read_values(slicer, zoo, "/dtypes/region_refs"))
    contiguous = address(zoo, "/layouts/contiguous")
    five_d = address(zoo, "/shapes/five_d")
    assert cells == (
        RefCell("region", contiguous, "dataset", "[2:5, 3:4]", ((2, 5), (3, 4))),
        RefCell("region", contiguous, "dataset", "[10:12, 20:23]", ((10, 12), (20, 23))),
        RefCell("region", contiguous, "dataset", "[1:8, 0:1] (3 points)", ((1, 8), (0, 1))),
        RefCell(
            "region",
            five_d,
            "dataset",
            "[1:2, 2:4, 0:1, 1:3, 5:6]",
            ((1, 2), (2, 4), (0, 1), (1, 3), (5, 6)),
        ),
        RefCell("null"),
    )
    info = fixtures.info("zoo")["compound_refs"]
    compound = resolve_refs(zoo, read_values(slicer, zoo, "/dtypes/compound_refs", "reg"))
    assert [c.region for c in compound] == [
        "[2:5, 3:4]",
        "[1:8, 0:1] (3 points)",
        "[1:2, 2:4, 0:1, 1:3, 5:6]",
        None,
    ]
    assert [c.addr for c in compound[:3]] == [
        address(zoo, row["reg"]["target"]) for row in info[:3]
    ]


@pytest.mark.usefixtures("no_name_lookups")
def test_region_shapes(tmp_path: Path, budget: MemoryBudget, slicer: Slicer) -> None:
    path = tmp_path / "regions.h5"
    with h5py.File(path, "w") as f:
        square = f.create_dataset("square", data=np.arange(100.0).reshape(10, 10))
        scalar = f.create_dataset("scalar", data=1.5)
        group = f.create_group("g")
        f["named"] = np.dtype("<i2")
        regions = f.create_dataset("regions", (7,), dtype=h5py.regionref_dtype)
        regions[0] = square.regionref[(slice(0, 10, 3), slice(None))]  # 4 blocks of 10
        regions[1] = square.regionref[...]  # everything
        sel = np.zeros((10, 10), bool)
        sel[4, 6] = True
        regions[2] = square.regionref[sel]  # one point
        space = square.id.get_space()
        space.select_none()
        regions[3] = h5py.h5r.create(f.id, b"square", h5py.h5r.DATASET_REGION, space)
        regions[4] = scalar.regionref[()]
        regions[5] = square.regionref[2:4, 5]
        objects = f.create_dataset("objects", (3,), dtype=h5py.ref_dtype)
        objects[0] = group.ref
        objects[1] = f["named"].ref
        objects[2] = f.ref  # the root group
    with open_file(path, budget) as handle:
        cells = resolve_refs(handle, read_values(slicer, handle, "/regions"))
        square_addr = address(handle, "/square")
        assert cells[0] == RefCell(
            "region", square_addr, "dataset", "[0:10, 0:10] (4 blocks, 40 elements)", ((0, 10),) * 2
        )
        assert cells[1] == RefCell("region", square_addr, "dataset", "[0:10, 0:10]", ((0, 10),) * 2)
        assert cells[2].region == "[4:5, 6:7] (1 point)"
        assert cells[2].bbox == ((4, 5), (6, 7))
        assert (cells[3].region, cells[3].bbox) == ("[] (0 elements)", None)
        assert (cells[4].region, cells[4].bbox) == ("[()]", ())
        assert cells[4].addr == address(handle, "/scalar")
        assert cells[5].region == "[2:4, 5:6]"
        assert cells[6] == RefCell("null")  # never written
        objects = resolve_refs(handle, read_values(slicer, handle, "/objects"))
        assert [(c.kind, c.obj_type) for c in objects] == [
            ("object", "group"),
            ("object", "datatype"),
            ("object", "group"),
        ]
        root = address(handle, "/")
        assert objects[2].addr == root
        assert locate_addresses(handle, [c.addr for c in objects]) == {
            objects[0].addr: "/g",
            objects[1].addr: "/named",
            root: "/",
        }
        # 2-D input, None elements and empty input.
        grid = np.full((2, 2), None, dtype=object)
        grid[:, 1] = read_values(slicer, handle, "/objects")[0]
        assert [c.kind for c in resolve_refs(handle, grid)] == ["null", "object"] * 2
        assert resolve_refs(handle, np.empty((0, 3), dtype=object)) == ()
        with pytest.raises(TypeError, match="not an HDF5 reference"):
            resolve_refs(handle, np.array([1, 2]))


def _break_header(path: Path, addr: int) -> None:
    """Overwrite the first byte of the object header at ``addr``, as a later write that reuses
    a deleted object's freed space does (HDF5 then reports a bad header version)."""
    with path.open("r+b") as fh:
        fh.seek(addr)
        head = fh.read(4)
        assert head == b"OHDR" or head[:1] == b"\x01"  # a v2 or v1 object header
        fh.seek(addr)
        fh.write(b"\xff")


@pytest.fixture
def broken_copy(zoo_path: Path, tmp_path: Path) -> tuple[Path, int]:
    """A copy of zoo.h5 whose /groups/empty (referenced by obj_refs[1]) was deleted and its
    header space reused. Returns the copy and the deleted object's address."""
    copy = tmp_path / "zoo_copy.h5"
    shutil.copy(zoo_path, copy)
    with h5py.File(copy, "r+") as f:
        addr = int(h5py.h5o.get_info(f.id, b"/groups/empty").addr)
        assert h5py.h5o.get_info(f.id, b"/groups/empty").rc == 1
        del f["/groups/empty"]
    _break_header(copy, addr)
    return copy, addr


@pytest.mark.usefixtures("no_name_lookups")
def test_dangling_and_invalid_references(
    broken_copy: tuple[Path, int], tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    copy, gone = broken_copy
    with open_file(copy, budget) as handle:
        cells = resolve_refs(handle, read_values(slicer, handle, "/dtypes/obj_refs"))
        assert [c.kind for c in cells] == ["object", "invalid", "object", "null"]
        assert cells[1].error == "Unable to open object by token (bad object header version number)"
        assert cells[1].addr == -1
        assert locate_addresses(handle, [gone]) == {}  # no link leads to it any more
    path = tmp_path / "invalid.h5"
    with h5py.File(path, "w") as f:
        raw = f.create_dataset("raw", (3,), dtype=h5py.ref_dtype)
        raw.id.write(
            h5py.h5s.ALL,
            h5py.h5s.ALL,
            np.array([123_456_789, 2**40, 0], "<u8"),
            mtype=h5py.h5t.STD_REF_OBJ,
        )
    with open_file(path, budget) as handle:
        cells = resolve_refs(handle, read_values(slicer, handle, "/raw"))
        past_end = "Unable to open object by token (address of object past end of allocation)"
        assert cells == (
            RefCell("invalid", error=past_end),
            RefCell("invalid", error=past_end),
            RefCell("null"),
        )


def test_gone_changed_and_closed_files_raise(
    zoo_path: Path, tmp_path: Path, budget: MemoryBudget, slicer: Slicer
) -> None:
    for case in ("changed", "gone"):
        copy = tmp_path / f"{case}.h5"
        shutil.copy(zoo_path, copy)
        with h5py.File(copy, "r") as f:
            addr = int(h5py.h5o.get_info(f.id, b"/groups/empty").addr)
        with open_file(copy, budget) as handle:
            values = read_values(slicer, handle, "/dtypes/obj_refs")
            if WINDOWS:  # HDF5's lock is mandatory there: no other program writes the open file
                with pytest.raises(PermissionError):
                    _break_header(copy, addr)
            else:
                _break_header(copy, addr)  # another program writes the file meanwhile
            if case == "gone":
                if WINDOWS:  # nor can it rename (or delete) the open file: it cannot be gone
                    with pytest.raises(PermissionError):
                        os.replace(copy, tmp_path / "elsewhere.h5")
                else:
                    os.replace(copy, tmp_path / "elsewhere.h5")
                    with pytest.raises(FileGoneError):
                        resolve_refs(handle, values)
            else:
                os.utime(copy, ns=(1, 1))
                if WINDOWS:
                    # The write above was refused: only the time changed. The change is seen,
                    # and every reference still resolves (resolve_refs asks whether the file
                    # changed only when a reference cannot be followed).
                    assert handle.modified()
                    cells = resolve_refs(handle, values)
                    assert [cell.kind for cell in cells] == ["object", "object", "object", "null"]
                    assert cells[1].addr == addr  # /groups/empty, the header the write missed
                else:
                    with pytest.raises(FileChangedError):
                        resolve_refs(handle, values)
    with open_file(zoo_path, budget) as handle:
        values = read_values(slicer, handle, "/dtypes/obj_refs")
    with pytest.raises(TinyH5Error, match="closed"):
        resolve_refs(handle, values)
    with pytest.raises(TinyH5Error, match="closed"):
        locate_addresses(handle, [1])


# ------------------------------------------------------------------------ locate_addresses
@pytest.mark.usefixtures("no_name_lookups")
def test_locate_finds_every_wanted_address_in_one_walk(
    fixtures: FixtureStore, zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    walks = _Walks(monkeypatch)
    page = child_entries(zoo, "/dtypes", 0, 10_000)
    wanted = {a for a in page.addrs if a >= 0}
    targets = {address(zoo, p): p for p in (*ZOO_OBJ_TARGETS, "/layouts/contiguous")}
    wanted |= set(targets)
    before = guarded_calls()
    found = locate_addresses(zoo, wanted)
    assert guarded_calls() == before
    assert len(walks.walks) == 1
    assert set(found) == wanted
    for addr, path in found.items():  # every path leads to the object at its address
        assert address(zoo, path) == addr
    for addr, path in targets.items():
        if path == "/dtypes/int32":  # also reachable as /links/hard: the first link found
            assert found[addr] in ("/dtypes/int32", "/links/hard")
        else:
            assert found[addr] == path
    assert walks.visited[0] <= ZOO_LINKS


@pytest.mark.usefixtures("no_name_lookups")
def test_locate_stops_early_and_skips_unknown_addresses(
    zoo: LocalH5File, monkeypatch: pytest.MonkeyPatch
) -> None:
    walks = _Walks(monkeypatch)
    assert locate_addresses(zoo, [123_456_789]) == {}  # no object there: the whole walk
    assert walks.visited == [ZOO_LINKS]
    # The first hard link the walk meets.
    first: list[bytes] = []

    def visit(name: bytes, info: Any) -> int | None:
        if info.type == h5py.h5l.TYPE_HARD:
            first.append(name)
            return 1
        return None

    root = h5py.h5g.open(zoo.h5().id, b"/")
    root.links.visit(visit, info=True, idx_type=h5py.h5.INDEX_NAME, order=h5py.h5.ITER_NATIVE)
    early = "/" + first[0].decode()
    found = locate_addresses(zoo, [address(zoo, early)])
    assert found == {address(zoo, early): early}
    assert walks.visited[-1] < ZOO_LINKS
    assert walks.visited[-1] <= 10
    # Negative (unknown) addresses are not looked for at all; the root is "/".
    assert locate_addresses(zoo, [-1, -5]) == {}
    assert len(walks.walks) == 2
    assert locate_addresses(zoo, [address(zoo, "/")]) == {address(zoo, "/"): "/"}
    assert len(walks.walks) == 2


def test_locate_cancels_within_one_check(
    fixtures: FixtureStore, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    wide = fixtures.path("wide_group", "wide_group.h5")
    walks = _Walks(monkeypatch)
    asked: list[int] = []

    def cancelled() -> bool:
        asked.append(len(asked))
        return len(asked) >= 2  # not before the walk, then at the first check

    with open_file(wide, budget) as handle:
        with pytest.raises(InterruptedError, match="cancelled"):
            locate_addresses(handle, [123_456_789], cancelled=cancelled)
        assert asked == [0, 1]
        assert walks.visited == [LOCATE_CANCEL_EVERY]
        with pytest.raises(InterruptedError):
            locate_addresses(handle, [123_456_789], cancelled=lambda: True)
        assert len(walks.walks) == 1  # cancelled before walking

        def failing() -> bool:
            raise RuntimeError("worker shutting down")

        with pytest.raises(RuntimeError, match="worker shutting down"):
            locate_addresses(handle, [123_456_789], cancelled=failing)
        # Without cancellation the 20,004 links of /wide are walked to the end.
        assert locate_addresses(handle, [123_456_789]) == {}
        assert walks.visited[-1] > 20_000

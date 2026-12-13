"""Robustness (PROMPT.md section 7): open every file of every fixture, including the damaged and
the non-HDF5 ones, and visit every reachable object with no exception other than
:class:`~tinyh5.core.errors.TinyH5Error`.

The walk is iterative (an explicit stack, so a 1,024-level path cannot hit the recursion limit)
and keeps a set of :class:`~tinyh5.core.nodeinfo.ObjectAddress` so hard-link cycles (``zoo.h5``
``/cycle/self`` and ``/cycle/root``) end. Group links are listed with
:func:`~tinyh5.core.nodeinfo.child_links` in pages of :data:`PAGE`, as the tree fetches them;
groups with more than :data:`WIDE` children are walked by their FIRST AND LAST PAGE ONLY
(``wide_group.h5`` ``/wide``: 20,004 links in the ci profile, 2,000,000 in the full one; every
one of them is a hard link to a dataset of ``/_pool``, so no object is missed). Every object
gets :func:`~tinyh5.core.nodeinfo.inspect_node` and :func:`~tinyh5.core.nodeinfo.list_attrs`;
every dataset gets two :meth:`~tinyh5.core.slicer.Slicer.read` calls, at most :data:`EDGE`
elements along each axis from the start and the same at the end. Soft, external and
user-defined links are inspected (resolved), have their attributes listed and, when they reach
a dataset, are read through the link, but the walk never descends through them: a soft link
reaches objects of the same file that hard links reach anyway, and an external link reaches
another file, which is walked as a file of its own (``zoo_external.h5``) or would loop
(``external_self``).

Any exception that is not a ``TinyH5Error`` is reported with the file and object path. The
number of objects reached and the exact set of ``TinyH5Error`` failures are checked against
each fixture's recorded ``info`` (for the ``bad_*`` files: the failures their info records).
Finally: a file deleted while open, a file modified (appended) while open, and the same file
opened twice.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tinyh5.core.budget import HDF5_CACHES, READ_SCRATCH, MemoryBudget
from tinyh5.core.errors import (
    BrokenLinkError,
    ChunkTooLargeError,
    CorruptFileError,
    FileChangedError,
    FileGoneError,
    FileOpenError,
    FilterUnavailableError,
    NotHDF5Error,
    TinyH5Error,
)
from tinyh5.core.filehandle import LocalH5File, open_file
from tinyh5.core.nodeinfo import (
    ChildLink,
    NodeInfo,
    NodeKind,
    ObjectAddress,
    child_links,
    count_children,
    inspect_node,
    list_attrs,
)
from tinyh5.core.selection import Selection, normalize_selection
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import KiB, MiB, iprod

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fixturegen import common  # noqa: E402  (needs scripts/ on sys.path)

#: Links per page, as the tree fetches them (PROMPT.md 4.2: pages of about 1,000).
PAGE = 1000
#: Groups with more children than this are walked by their first and last page only.
WIDE = 5000
#: Elements read along each axis at each end of every dataset.
EDGE = 64
#: Elements of one edge read at most: leading axes shrink first (a 6-D dataset of 64**6
#: elements would be a 550 GB request; none of the fixtures comes close).
MAX_EDGE_ELEMENTS = EDGE**3
#: Memory budget of the walk: below the 2 GiB chunk of ``huge_sparse.h5`` ``/bigchunk_2g``,
#: above everything else the fixtures need.
BUDGET = 512 * MiB
#: Read results kept for value checks (anything larger is only shape-checked).
KEEP_VALUES_BYTES = 256 * KiB

#: ``bad`` info error categories -> the TinyH5Error subclass they must surface as.
CATEGORY_ERRORS: dict[str, type[TinyH5Error]] = {
    "corrupt": CorruptFileError,
    "truncated": CorruptFileError,
    "missing_filter": FilterUnavailableError,
    "not_hdf5": NotHDF5Error,
    "empty": NotHDF5Error,
}
#: Operations that open an object: a damaged header fails both.
OPEN_OPS = ("inspect", "attrs")
_RANGE = re.compile(r"\[(\d+):(\d+)\]")
_HARD_ALIAS = re.compile(r"\bhard link to\b")

type Failures = dict[str, dict[str, type[TinyH5Error]]]


# ------------------------------------------------------------------------------ the walk
@dataclass
class Walk:
    """What walking one file found."""

    name: str
    #: Distinct objects reached through hard links (the root included), opened or not.
    objects: set[ObjectAddress] = field(default_factory=set)
    #: Every path listed (hard, soft, external and user-defined links) plus ``"/"``.
    paths: set[str] = field(default_factory=set)
    #: Soft, external and user-defined link paths -> what inspect_node said (None: it failed).
    links: dict[str, NodeInfo | None] = field(default_factory=dict)
    #: Groups walked by their first and last page only -> their child count.
    paged: dict[str, int] = field(default_factory=dict)
    #: (path, op) -> values of small successful reads.
    values: dict[tuple[str, str], np.ndarray[Any, Any]] = field(default_factory=dict)
    reads: int = 0
    #: path -> op -> the TinyH5Error it raised.
    failures: dict[str, dict[str, TinyH5Error]] = field(default_factory=dict)
    #: Anything else: exceptions that are not TinyH5Error, and inconsistent results.
    unexpected: list[str] = field(default_factory=list)

    def attempt[T](self, path: str, op: str, call: Callable[[], T]) -> T | None:
        """``call()``; a TinyH5Error is recorded as an acceptable failure, anything else as
        unexpected (with the object path)."""
        try:
            return call()
        except TinyH5Error as exc:
            self.failures.setdefault(path, {})[op] = exc
        except Exception as exc:
            self.unexpected.append(f"{self.name}:{path}: {op} raised {type(exc).__name__}: {exc!r}")
        return None

    def problem(self, path: str, text: str) -> None:
        self.unexpected.append(f"{self.name}:{path}: {text}")


def _join(group: str, name: str) -> str:
    return f"{group.rstrip('/')}/{name}"


def _parent(path: str) -> str:
    return path.rpartition("/")[0] or "/"


def _edge_lengths(shape: tuple[int, ...]) -> list[int]:
    lengths = [min(EDGE, n) for n in shape]
    for axis in range(len(lengths)):
        if iprod(lengths) <= MAX_EDGE_ELEMENTS:
            break
        lengths[axis] = min(1, lengths[axis])
    return lengths


def edge_selections(shape: tuple[int, ...] | None) -> list[tuple[str, Selection | None]]:
    """``(op, selection)`` for the start and end reads of a dataset of ``shape``: at most
    :data:`EDGE` elements along each axis; one read when both ends are the same selection."""
    if shape is None:  # null dataspace: only "everything" can be selected
        return [("read-start", None)]
    if shape == ():
        return [("read-start", ())]
    lengths = _edge_lengths(shape)
    start = tuple(slice(0, k) for k in lengths)
    end = tuple(slice(n - k, n) for n, k in zip(shape, lengths, strict=True))
    if start == end:
        return [("read-start", start)]
    return [("read-start", start), ("read-end", end)]


def _read(
    walk: Walk,
    slicer: Slicer,
    handle: LocalH5File,
    *,
    path: str,
    op: str,
    info: NodeInfo,
    selection: Selection | None,
) -> None:
    with slicer.read(handle, ReadRequest(path, selection)) as result:
        array = result.array
        if info.shape is None:
            if array.size != 0:
                walk.problem(path, f"{op}: null dataspace read {array.size} values")
        else:
            want = normalize_selection(selection, info.shape).out_shape
            dtype_info = info.dtype_info
            if dtype_info is not None and dtype_info.read_dtype is not None:
                want += dtype_info.read_dtype.shape  # array elements add their own axes
            if array.shape != want:
                walk.problem(path, f"{op}: shape {array.shape}, want {want}")
        walk.reads += 1
        if array.nbytes <= KEEP_VALUES_BYTES:
            walk.values[(path, op)] = array


def _visit(walk: Walk, handle: LocalH5File, slicer: Slicer, path: str) -> NodeInfo | None:
    info = walk.attempt(path, "inspect", partial(inspect_node, handle, path))
    walk.attempt(path, "attrs", partial(list_attrs, handle, path))
    if info is not None and info.is_dataset:
        for op, selection in edge_selections(info.shape):
            read = partial(
                _read, walk, slicer, handle, path=path, op=op, info=info, selection=selection
            )
            walk.attempt(path, op, read)
    return info


def _group_links(walk: Walk, handle: LocalH5File, group: str) -> Iterator[ChildLink]:
    total = walk.attempt(group, "count", partial(count_children, handle, group))
    if total is None:
        return
    starts: Iterable[int]
    if total > WIDE:  # first and last page only (see the module docstring)
        walk.paged[group] = total
        starts = (0, total - PAGE)
    else:
        starts = range(0, total, PAGE)
    for start in starts:
        page = walk.attempt(
            group, f"links@{start}", partial(child_links, handle, group, start, PAGE)
        )
        if page is None:
            continue
        if len(page) != min(PAGE, total - start):
            walk.problem(group, f"page at {start} has {len(page)} links of {total}")
        yield from page


def walk_handle(walk: Walk, handle: LocalH5File, slicer: Slicer) -> None:
    """Visit every object reachable from the root of an open file (see the module docstring)."""
    walk.paths.add("/")
    root = _visit(walk, handle, slicer, "/")
    if root is None or root.address is None:
        return
    fileno = root.address.fileno
    walk.objects.add(root.address)
    stack = ["/"]
    while stack:
        group = stack.pop()
        for link in _group_links(walk, handle, group):
            path = _join(group, link.name)
            walk.paths.add(path)
            if link.link_type != "hard" or link.address is None:
                walk.links[path] = _visit(walk, handle, slicer, path)
                continue
            address = ObjectAddress(fileno, link.address)
            if address in walk.objects:
                continue
            walk.objects.add(address)
            info = _visit(walk, handle, slicer, path)
            if info is None:
                continue
            if info.address != address:
                walk.problem(path, f"address {info.address}, the link says {address}")
            if info.is_group:
                stack.append(path)


def walk_file(path: Path, budget: MemoryBudget, slicer: Slicer) -> Walk:
    """Open ``path`` (a TinyH5Error is recorded as the ``open`` failure of ``"/"``), walk it
    and close it."""
    walk = Walk(path.name)
    handle = walk.attempt("/", "open", partial(open_file, path, budget))
    if handle is None:
        return walk
    try:
        walk_handle(walk, handle, slicer)
    finally:
        walk.attempt("/", "close", handle.close)
    return walk


# ------------------------------------------------------------------------------ expectations
@dataclass(frozen=True)
class Expect:
    """What walking one file must find."""

    open_error: type[TinyH5Error] | None = None
    objects: int = 0
    failures: Failures = field(default_factory=dict)
    paged: frozenset[str] = frozenset()


def _range(text: str, length: int) -> tuple[int, int]:
    if text == "all":
        return 0, length
    match = _RANGE.fullmatch(text)
    if match is None:
        pytest.fail(f"unexpected selection {text!r} in the bad fixture's info")
    return int(match.group(1)), int(match.group(2))


def _failing_reads(
    shape: list[int], selection: str, error: type[TinyH5Error]
) -> dict[str, type[TinyH5Error]]:
    """The edge reads of a 1-D dataset that overlap the recorded failing range."""
    (length,) = shape
    low, high = _range(selection, length)
    failing: dict[str, type[TinyH5Error]] = {}
    for op, sel in edge_selections((length,)):
        assert isinstance(sel, tuple)
        item = sel[0]
        assert isinstance(item, slice)
        if item.start < high and low < item.stop:
            failing[op] = error
    return failing


def _bad_expectations(info: dict[str, Any]) -> dict[str, Expect]:
    shapes = {
        path: obj["shape"] for path, obj in {**info["objects"], **info["filter_objects"]}.items()
    }
    expected: dict[str, Expect] = {}
    for name, record in info["files"].items():
        if not record["opens"]:
            category = record["open_error"]["category"]
            expected[name] = Expect(open_error=CATEGORY_ERRORS[category])
            continue
        failures: Failures = {}
        for err in [*record.get("errors", {}).values(), *record.get("info_errors", {}).values()]:
            error = CATEGORY_ERRORS[err["category"]]
            ops = failures.setdefault(err["path"], {})
            if err["op"] in {"open", "info"}:
                ops.update(dict.fromkeys(OPEN_OPS, error))
            elif err["op"] == "read":
                ops.update(_failing_reads(shapes[err["path"]], err["selection"], error))
            else:
                pytest.fail(f"{name}: unknown op {err['op']!r} in the bad fixture's info")
        objects = 1 + sum(len(children) for children in record["lists"].values())
        expected[name] = Expect(
            objects=objects, failures={path: ops for path, ops in failures.items() if ops}
        )
    return expected


def zoo_object_count(info: dict[str, Any]) -> int:
    """Distinct objects of ``zoo.h5``: the recorded objects that are not links, minus second
    hard links to an object recorded elsewhere, plus the unrecorded children of
    ``/groups/dense_5000``."""
    objects: dict[str, dict[str, Any]] = info["objects"]
    plain = [path for path, entry in objects.items() if "target" not in entry]
    aliases = [path for path in plain if _HARD_ALIAS.search(objects[path].get("note") or "")]
    return len(plain) - len(aliases) + int(info["groups"]["dense_5000"]["children"])


def _zoo_expectations(info: dict[str, Any]) -> dict[str, Expect]:
    files = info["files"]
    broken: Failures = {
        path: dict.fromkeys(("attrs",), BrokenLinkError)
        for path, entry in info["objects"].items()
        if "target" in entry and not entry["resolves"]
    }
    single = Expect(objects=2)  # the root and one dataset
    expected = {
        files["zoo"]: Expect(objects=zoo_object_count(info), failures=broken),
        files["external"]: single,
        files["userblock"]: single,
        files["mat73"]: single,
        files["external_raw"]: Expect(open_error=NotHDF5Error),
    }
    expected.update(dict.fromkeys(files["vds_sources"], single))
    return expected


def wide_group_object_count(info: dict[str, Any]) -> int:
    """The root, ``/_pool`` and its datasets, ``/wide`` (every link of it reaches a pool
    dataset), and every object on the path to the deep leaf (``/deep``, ``l0`` ... and the leaf
    itself)."""
    on_leaf_path = len(info["leaf"].strip("/").split("/"))
    return 3 + int(info["pool_size"]) + on_leaf_path


def expectations(fixtures: FixtureStore, name: str) -> dict[str, Expect]:
    """file name -> :class:`Expect`, for every file fixture ``name`` produced."""
    info = fixtures.info(name)
    match name:
        case "bad":
            return _bad_expectations(info)
        case "zoo":
            return _zoo_expectations(info)
        case "wide_group":
            paged = frozenset({info["group"]}) if info["children"] > WIDE else frozenset()
            return {"wide_group.h5": Expect(objects=wide_group_object_count(info), paged=paged)}
        case "huge_sparse":
            too_large: Failures = {
                record["path"]: {
                    op: ChunkTooLargeError for op, _ in edge_selections(tuple(record["shape"]))
                }
                for record in info.values()
                if record["chunk_bytes"] > BUDGET
            }
            return {"huge_sparse.h5": Expect(objects=1 + len(info), failures=too_large)}
        case "huge_contig":
            return {"huge_contig.h5": Expect(objects=1 + len(info))}
        case "big_table":
            return {"big_table.h5": Expect(objects=2)}
        case "pandas_store":
            return {"pandas_store.h5": Expect(objects=len(info["objects"]))}
    pytest.fail(f"no expectations for fixture {name!r}: describe its files in this test")


def check(walk: Walk, expect: Expect) -> list[str]:
    """Everything about ``walk`` that differs from ``expect`` (``[]`` when it matches)."""
    problems = list(walk.unexpected)
    if expect.open_error is not None:
        error = walk.failures.get("/", {}).get("open")
        if not isinstance(error, expect.open_error):
            problems.append(f"{walk.name}: opening gave {error!r}, want {expect.open_error}")
        return problems
    if "open" in walk.failures.get("/", {}):
        return [*problems, f"{walk.name}: failed to open: {walk.failures['/']['open']!r}"]
    if len(walk.objects) != expect.objects:
        problems.append(f"{walk.name}: reached {len(walk.objects)} objects, want {expect.objects}")
    got = {path: set(ops) for path, ops in walk.failures.items()}
    want = {path: set(ops) for path, ops in expect.failures.items()}
    if got != want:
        detail = {
            path: {op: repr(exc) for op, exc in ops.items()} for path, ops in walk.failures.items()
        }
        problems.append(f"{walk.name}: failures {detail}, want {want}")
    else:
        for path, ops in expect.failures.items():
            for op, error_type in ops.items():
                if not isinstance(walk.failures[path][op], error_type):
                    problems.append(
                        f"{walk.name}:{path}: {op} raised {walk.failures[path][op]!r}, "
                        f"want {error_type.__name__}"
                    )
    if set(walk.paged) != expect.paged:
        problems.append(
            f"{walk.name}: paged groups {sorted(walk.paged)}, want {sorted(expect.paged)}"
        )
    return problems


# ------------------------------------------------------------------------------ fixture walks
class Walker:
    """Walks each fixture once per module (the detail tests reuse the walks)."""

    def __init__(self, fixtures: FixtureStore) -> None:
        self.fixtures = fixtures
        self._walks: dict[str, dict[str, Walk]] = {}
        self.budget_left: dict[str, tuple[int, int]] = {}

    def walks(self, name: str) -> dict[str, Walk]:
        if name not in self._walks:
            entry = self.fixtures.entry(name)
            budget = MemoryBudget(BUDGET)
            slicer = Slicer(budget)
            try:
                self._walks[name] = {
                    filename: walk_file(self.fixtures.root / filename, budget, slicer)
                    for filename in entry["files"]
                }
            finally:
                slicer.cache.close()
            self.budget_left[name] = (budget.used(READ_SCRATCH), budget.used(HDF5_CACHES))
        return self._walks[name]


@pytest.fixture(scope="module")
def walker(fixtures: FixtureStore) -> Walker:
    return Walker(fixtures)


@pytest.mark.parametrize("name", common.FIXTURE_NAMES)
def test_every_file_of_every_fixture(fixtures: FixtureStore, walker: Walker, name: str) -> None:
    expected = expectations(fixtures, name)
    files = fixtures.entry(name)["files"]
    assert sorted(expected) == sorted(files), "every produced file needs an expectation"
    walks = walker.walks(name)
    problems = [
        problem for filename in files for problem in check(walks[filename], expected[filename])
    ]
    assert problems == []
    # Every read released its lease and every handle its cache reservations.
    assert walker.budget_left[name] == (0, 0)


def test_every_fixture_is_walked() -> None:
    """The parametrisation above covers all seven fixtures (each with all of its files)."""
    assert sorted(common.FIXTURE_NAMES) == [
        "bad",
        "big_table",
        "huge_contig",
        "huge_sparse",
        "pandas_store",
        "wide_group",
        "zoo",
    ]


def test_zoo_walk_reaches_every_recorded_object(fixtures: FixtureStore, walker: Walker) -> None:
    info = fixtures.info("zoo")
    walk = walker.walks("zoo")[info["files"]["zoo"]]
    objects: dict[str, dict[str, Any]] = info["objects"]
    assert set(objects) <= walk.paths
    assert len(walk.paths) >= len(objects) + int(info["groups"]["dense_5000"]["children"])
    for path, entry in objects.items():
        if "target" not in entry:
            continue
        link = walk.links[path]
        assert link is not None, path
        if entry["resolves"]:
            assert link.target_kind is not None, path
        else:
            assert link.kind is NodeKind.BROKEN_LINK, path
            assert link.broken_reason, path
    datasets = sum(1 for entry in objects.values() if entry["kind"] == "dataset")
    assert walk.reads >= datasets
    # Unusual shapes read as what they are.
    assert walk.values[("/shapes/null_f4", "read-start")].size == 0
    assert walk.values[("/shapes/zero_2d", "read-start")].shape == (0, 5)
    assert walk.values[("/shapes/scalar_f8", "read-start")].shape == ()
    assert walk.values[("/shapes/five_d", "read-start")].shape == (3, 4, 5, 6, 7)
    # Hard-link cycles were seen and not walked twice.
    assert {"/cycle/self", "/cycle/root"} <= walk.paths
    assert not any(path.startswith(("/cycle/self/", "/cycle/root/")) for path in walk.paths)


def test_wide_group_walk(fixtures: FixtureStore, walker: Walker) -> None:
    info = fixtures.info("wide_group")
    walk = walker.walks("wide_group")["wide_group.h5"]
    group = info["group"]
    assert walk.paged == {group: info["children"]}
    listed = {path.rpartition("/")[2] for path in walk.paths if _parent(path) == group}
    assert len(listed) == 2 * PAGE
    assert {info["first_name"], info["last_name"], *info["extra_names"]} <= listed
    leaf = walk.values[(info["leaf"], "read-start")]
    assert leaf.shape == ()
    assert int(leaf) == info["leaf_value"]


def test_bad_files_list_as_recorded(fixtures: FixtureStore, walker: Walker) -> None:
    info = fixtures.info("bad")
    walks = walker.walks("bad")
    for name, record in info["files"].items():
        walk = walks[name]
        for group, children in record["lists"].items():
            listed = {
                path.rpartition("/")[2]
                for path in walk.paths
                if _parent(path) == group and path != "/"
            }
            assert listed == set(children), (name, group)
        for path in record["reads"]:
            assert path in walk.paths, (name, path)


def test_huge_reads_hit_exact_offsets(fixtures: FixtureStore, walker: Walker) -> None:
    walk = walker.walks("huge_contig")["huge_contig.h5"]
    for record in fixtures.info("huge_contig").values():
        for op, _ in edge_selections(tuple(record["shape"])):
            values = walk.values[(record["path"], op)]
            assert values.size > 0
            assert np.all(values == record["fillvalue"]), (record["path"], op)
    sparse = fixtures.info("huge_sparse")["sparse"]
    walk = walker.walks("huge_sparse")["huge_sparse.h5"]
    rows, cols = sparse["shape"]
    assert rows * cols * 8 >= 2**40
    for op, selection in edge_selections((rows, cols)):
        assert isinstance(selection, tuple)
        r, c = (
            np.arange(s.start, s.stop, dtype=np.float64) for s in selection if isinstance(s, slice)
        )
        values = walk.values[(sparse["path"], op)]
        # Both corner chunks are written: value = row + col * 2**-20 (exact in float64).
        np.testing.assert_array_equal(values, r[:, None] + c[None, :] * 2.0**-20)
    grid = fixtures.info("huge_sparse")["grid_1e10x1e6"]
    rows, cols = grid["shape"]
    assert rows * cols * 8 == grid["logical_bytes"] == 8 * 10**16
    reads = edge_selections((rows, cols))
    assert [op for op, _ in reads] == ["read-start", "read-end"]
    for op, selection in reads:
        assert isinstance(selection, tuple)
        grid_rows, grid_cols = (
            np.arange(s.start, s.stop, dtype=np.int64) for s in selection if isinstance(s, slice)
        )
        values = walk.values[(grid["path"], op)]
        assert values.dtype == np.dtype("<i8")
        # The first and the last chunk are written: value = row * 10**6 + col (exact in int64).
        np.testing.assert_array_equal(values, grid_rows[:, None] * 10**6 + grid_cols[None, :])
    assert int(walk.values[(grid["path"], "read-end")][-1, -1]) == 10**16 - 1
    # Milestone 4's /series_1e9: 10**9 float64 rows in 4 MiB zstd chunks, the first and the
    # (partial) last chunk written with the saw of contract 8.1.4, every other row NaN.
    records = fixtures.info("huge_sparse")
    assert sorted(records) == [
        "bigchunk_128m",
        "bigchunk_2g",
        "grid_1e10x1e6",
        "series_1e9",
        "sparse",
    ]
    assert len(walk.objects) == 1 + len(records)  # the root and its five datasets
    series = records["series_1e9"]
    (rows,) = series["shape"]
    assert rows == 10**9
    assert series["chunk_bytes"] == 4 * MiB
    assert series["fillvalue"] == "nan"
    chunk_rows = series["chunks"][0]
    assert {0, rows // chunk_rows} <= set(series["written_chunks"])
    reads = edge_selections((rows,))
    assert [op for op, _ in reads] == ["read-start", "read-end"]
    for op, selection in reads:
        assert isinstance(selection, tuple)
        (span,) = selection
        assert isinstance(span, slice)
        i = np.arange(span.start, span.stop, dtype=np.int64)
        want = (i % 65_536 - 32_768).astype(np.float64)
        want = np.where(i % 999_983 == 11, -1e6, np.where(i % 1_000_003 == 7, 1e6, want))
        values = walk.values[(series["path"], op)]
        assert values.dtype == np.dtype("<f8")
        np.testing.assert_array_equal(values, want)
    start = walk.values[(series["path"], "read-start")]
    assert (float(start[7]), float(start[11])) == (1e6, -1e6)  # both spikes in the first rows
    assert float(walk.values[(series["path"], "read-end")][-1]) == float(
        (rows - 1) % 65_536 - 32_768
    )


# ------------------------------------------------------------------------------ files that change
def _write_small_file(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    """A small file with chunked, contiguous and resizable datasets, a group and attributes;
    returns the arrays written."""
    arrays = {
        "/chunked": np.arange(10_000, dtype="<f8").reshape(100, 100),
        "/contiguous": np.arange(500, dtype=">i4"),
        "/grow": np.arange(10, dtype="<f8"),
        "/g/text": np.array([b"alpha", b"beta", b"gamma"]),
    }
    with h5py.File(path, "w") as f:
        f.create_dataset("chunked", data=arrays["/chunked"], chunks=(25, 25), compression="gzip")
        f.create_dataset("contiguous", data=arrays["/contiguous"])
        f.create_dataset("grow", data=arrays["/grow"], maxshape=(None,), chunks=(10,))
        group = f.create_group("g")
        group.attrs["title"] = "small"
        group.create_dataset("text", data=arrays["/g/text"])
    return arrays


def _read_all(slicer: Slicer, handle: LocalH5File, path: str) -> np.ndarray[Any, Any]:
    with slicer.read(handle, ReadRequest(path)) as result:
        return result.array


def _walk_open(name: str, handle: LocalH5File, slicer: Slicer) -> Walk:
    walk = Walk(name)
    walk_handle(walk, handle, slicer)
    return walk


def test_file_deleted_while_open(tmp_path: Path) -> None:
    path = tmp_path / "doomed.h5"
    arrays = _write_small_file(path)
    budget = MemoryBudget(BUDGET)
    slicer = Slicer(budget)
    handle = open_file(path, budget)
    try:
        first = _walk_open("doomed.h5", handle, slicer)
        assert first.unexpected == []
        assert first.failures == {}
        np.testing.assert_array_equal(_read_all(slicer, handle, "/chunked"), arrays["/chunked"])
        try:
            path.unlink()
        except PermissionError:
            if sys.platform == "win32":
                pytest.skip("Windows does not delete a file that is open")
            raise
        assert not handle.alive()
        walk = _walk_open("doomed.h5", handle, slicer)
        assert walk.unexpected == []
        # Metadata may still come from the open descriptor; every read says the file is gone,
        # cached blocks included.
        read_failures = {
            name: exc
            for name, ops in walk.failures.items()
            for op, exc in ops.items()
            if op.startswith("read")
        }
        assert set(read_failures) == set(arrays)
        assert all(isinstance(exc, FileGoneError) for exc in read_failures.values())
        with pytest.raises(FileOpenError):
            handle.refresh()
        assert not handle.is_open
        with pytest.raises(TinyH5Error):
            inspect_node(handle, "/chunked")
        with pytest.raises(FileOpenError):
            open_file(path, budget)
    finally:
        handle.close()
        slicer.cache.close()
    assert budget.used(READ_SCRATCH) == budget.used(HDF5_CACHES) == 0


_WRITER = textwrap.dedent(
    """
    import sys

    import h5py
    import numpy as np

    with h5py.File(sys.argv[1], "a", locking=False) as f:
        f.create_dataset("added", data=np.arange(7, dtype="<i8"))
        grow = f["grow"]
        grow.resize((30,))
        grow[10:] = np.arange(10, 30, dtype="<f8")
    """
)


def test_file_modified_while_open(tmp_path: Path) -> None:
    path = tmp_path / "changing.h5"
    arrays = _write_small_file(path)
    budget = MemoryBudget(BUDGET)
    slicer = Slicer(budget)
    handle = open_file(path, budget)
    try:
        before = _walk_open("changing.h5", handle, slicer)
        assert (before.unexpected, before.failures) == ([], {})
        assert not handle.modified()

        # 1. Bytes appended after the end of the HDF5 data (a copy still in progress).
        try:
            with path.open("ab") as fh:
                fh.write(b"\x00tail" * 4096)
        except PermissionError:
            if sys.platform == "win32":
                pytest.skip("Windows refused to append to a file that is open")
            raise
        assert handle.modified()
        assert handle.alive()
        walk = _walk_open("changing.h5", handle, slicer)
        assert walk.unexpected == []
        # Metadata still comes from what HDF5 read before; every read says the file changed
        # (HDF5 would go on reading at the addresses it knew) until a refresh.
        assert {op for ops in walk.failures.values() for op in ops} <= {"read-start", "read-end"}
        assert set(walk.failures) == set(arrays)
        assert all(
            isinstance(exc, FileChangedError)
            for ops in walk.failures.values()
            for exc in ops.values()
        )
        generation = handle.generation
        handle.refresh()
        assert handle.generation > generation
        assert not handle.modified()
        for name, array in arrays.items():
            np.testing.assert_array_equal(_read_all(slicer, handle, name), array)

        # 2. Another program appends a dataset and extends one (without SWMR, so this handle's
        # cached metadata is stale): only TinyH5Errors until a refresh shows the new state.
        proc = subprocess.run(
            [sys.executable, "-c", _WRITER, str(path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 and sys.platform == "win32":
            pytest.skip(f"Windows refused a second writer on an open file: {proc.stderr[-500:]}")
        assert proc.returncode == 0, proc.stderr
        assert handle.modified()
        stale = _walk_open("changing.h5", handle, slicer)
        assert stale.unexpected == []
        handle.refresh()
        after = _walk_open("changing.h5", handle, slicer)
        assert (after.unexpected, after.failures) == ([], {})
        assert "/added" in after.paths
        np.testing.assert_array_equal(_read_all(slicer, handle, "/added"), np.arange(7))
        np.testing.assert_array_equal(_read_all(slicer, handle, "/grow"), np.arange(30.0))
        np.testing.assert_array_equal(_read_all(slicer, handle, "/chunked"), arrays["/chunked"])
    finally:
        handle.close()
        slicer.cache.close()
    assert budget.used(READ_SCRATCH) == budget.used(HDF5_CACHES) == 0


def test_same_file_opened_twice(fixtures: FixtureStore, tmp_path: Path) -> None:
    info = fixtures.info("zoo")
    zoo = fixtures.path("zoo", info["files"]["zoo"])
    expected = _zoo_expectations(info)[zoo.name]
    second_path = zoo
    if sys.platform != "win32":  # a second spelling of the same file
        second_path = tmp_path / "zoo-alias.h5"
        second_path.symlink_to(zoo)
    budget = MemoryBudget(BUDGET)
    slicer = Slicer(budget)
    first = open_file(zoo, budget)
    second = open_file(second_path, budget)
    try:
        assert first.key == second.key
        for path in ("/dtypes/int32", "/images/large", "/vds/good", "/layouts/external_raw"):
            np.testing.assert_array_equal(
                _read_all(slicer, first, path), _read_all(slicer, second, path)
            )
        both = _walk_open(zoo.name, first, slicer)
        assert check(both, expected) == []
        first.close()
        for call in (
            partial(inspect_node, first, "/dtypes"),
            partial(list_attrs, first, "/"),
            partial(count_children, first, "/"),
            partial(child_links, first, "/", 0, 10),
            partial(slicer.read, first, ReadRequest("/dtypes/int32")),
        ):
            with pytest.raises(TinyH5Error):
                call()
        # Closing one handle leaves the other one whole.
        alone = _walk_open(zoo.name, second, slicer)
        assert check(alone, expected) == []
        assert alone.reads == both.reads
    finally:
        first.close()
        second.close()
        slicer.cache.close()
    assert budget.used(READ_SCRATCH) == budget.used(HDF5_CACHES) == 0


def test_second_handle_lists_attributes_of_external_raw_datasets(tmp_path: Path) -> None:
    """A dataset with external raw storage pooled by one handle (``${ORIGIN}`` external-file
    prefix) still lists its attributes through another handle on the same file, in name order
    and in tracked creation order."""
    raw = np.arange(20, dtype="<i4")
    raw.tofile(tmp_path / "segments.raw")
    path = tmp_path / "external.h5"
    with h5py.File(path, "w") as f:
        for name, track_order in (("by_name", False), ("by_creation", True)):
            dset = f.create_dataset(
                name,
                shape=(20,),
                dtype="<i4",
                external=[("segments.raw", 0, raw.nbytes)],
                track_order=track_order,
            )
            dset.attrs["zeta"] = 1
            dset.attrs["alpha"] = np.arange(3)
    budget = MemoryBudget(BUDGET)
    slicer = Slicer(budget)
    reader = open_file(path, budget)
    lister = open_file(path, budget)
    try:
        # A read pools the dataset until the reader's next metadata call, so read each one
        # right before listing it.
        listed = {}
        for name in ("by_name", "by_creation"):
            np.testing.assert_array_equal(_read_all(slicer, reader, f"/{name}"), raw)
            listed[name] = list_attrs(lister, f"/{name}")
        by_name, by_creation = listed["by_name"], listed["by_creation"]
        assert [a.name for a in by_name] == ["alpha", "zeta"]
        assert [a.name for a in by_creation] == ["zeta", "alpha"]
        assert all(a.error is None for a in (*by_name, *by_creation))
        np.testing.assert_array_equal(by_name[0].value, np.arange(3))
        _read_all(slicer, reader, "/by_name")
        assert [a.name for a in list_attrs(lister, "/by_name", max_attrs=1)] == ["alpha"]
        walk = _walk_open(path.name, lister, slicer)
        assert (walk.unexpected, walk.failures) == ([], {})
    finally:
        reader.close()
        lister.close()
        slicer.cache.close()


def test_old_style_group_is_never_measured_with_h5o_get_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """h5py's ``h5o.get_info`` computes metadata sizes, walking the whole B-tree of a
    symbol-table group: 4.5 s per call for the 2,000,004 links of the full-profile
    wide_group.h5 (docs/PERFORMANCE.md). Browsing such a group must not call it."""
    path = tmp_path / "old_style.h5"
    with h5py.File(path, "w", libver="earliest") as f:
        target = f.create_dataset("target", data=np.arange(3, dtype="<i4"))
        group = f.create_group("wide")
        for i in range(2000):
            h5py.h5o.link(target.id, group.id, b"c%04d" % i)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("h5o.get_info walks a symbol-table group's whole B-tree")

    monkeypatch.setattr(h5py.h5o, "get_info", refuse)
    budget = MemoryBudget(BUDGET)
    slicer = Slicer(budget)
    with open_file(path, budget) as handle:
        group_info = inspect_node(handle, "/wide", count_children=True)
        assert (group_info.kind, group_info.child_count) == (NodeKind.GROUP, 2000)
        assert count_children(handle, "/wide") == 2000
        links = child_links(handle, "/wide", 1990, PAGE)
        assert [link.name for link in links] == [f"c{i:04d}" for i in range(1990, 2000)]
        child = inspect_node(handle, "/wide/c1999")
        target_info = inspect_node(handle, "/target")
        assert child.address == target_info.address
        assert child.address is not None
        assert links[-1].address == child.address.addr
        assert list_attrs(handle, "/wide") == ()
        np.testing.assert_array_equal(_read_all(slicer, handle, "/wide/c0000"), np.arange(3))
    slicer.cache.close()

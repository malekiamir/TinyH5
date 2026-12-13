"""The runtime read-path guard (``tests/guard.py``): every Python-level way of reading dataset
values through h5py is refused outside ``tinyh5/core/slicer.py``, ``allow_direct_reads`` opens a
thread-local exception, and every guarded call is counted."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import h5py._hl.dataset as hl_dataset
import numpy as np
import pytest

from tests import guard
from tests.guard import (
    ReadPathViolation,
    allow_direct_reads,
    read_counts,
    reset_read_counts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_FILE = str(REPO_ROOT / "tinyh5" / "core" / "slicer.py")

NUM = np.arange(10, dtype="<i4")
GRID = np.arange(24, dtype="<f8").reshape(4, 6)
CMP = np.array([(1, 1.5), (2, 2.5), (3, 3.5)], dtype=[("a", "<i4"), ("b", "<f8")])
TXT = ["alpha", "bé", ""]
SCALAR = 2.5
EVENT_TIMEOUT = 10.0


@pytest.fixture(autouse=True)
def _guard_installed() -> Iterator[None]:
    """The session guard (tests/conftest.py), or a private one under TINYH5_READ_GUARD=0."""
    if guard.is_installed():
        yield
        return
    guard.install()
    try:
        yield
    finally:
        guard.uninstall()


@pytest.fixture
def h5(tmp_path: Path) -> Iterator[h5py.File]:
    """A small file written without any guarded call; yields it open for reading."""
    path = tmp_path / "guard.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("num", data=NUM)
        f.create_dataset("grid", data=GRID, chunks=(2, 3))
        f.create_dataset("scalar", data=SCALAR)
        f.create_dataset("cmp", data=CMP)
        f.create_dataset("txt", data=TXT, dtype=h5py.string_dtype())
        f["num"].attrs["units"] = "m"
        f["num"].attrs["limits"] = np.array([0.0, 9.0])
        f.attrs["title"] = "guard test"
    with h5py.File(path, "r") as f:
        yield f


ReadFn = Callable[[h5py.File], Any]

ENTRY_POINTS: dict[str, ReadFn] = {
    "getitem_index": lambda f: f["num"][0],
    "getitem_slice": lambda f: f["num"][2:5],
    "getitem_ellipsis": lambda f: f["grid"][...],
    "getitem_scalar": lambda f: f["scalar"][()],
    "getitem_field_name": lambda f: f["cmp"]["a"],
    "read_direct": lambda f: f["num"].read_direct(np.empty(10, dtype="<i4")),
    "iter": lambda f: iter(f["num"]),
    "list": lambda f: list(f["num"]),
    "np_asarray": lambda f: np.asarray(f["num"]),
    "np_array": lambda f: np.array(f["grid"]),
    "fields_list": lambda f: f["cmp"].fields(["a"])[...],
    "fields_name": lambda f: f["cmp"].fields("b")[:2],
    "astype": lambda f: f["num"].astype("<f8")[...],
    "asstr": lambda f: f["txt"].asstr()[...],
}


@pytest.mark.parametrize("read", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
def test_every_entry_point_is_refused(h5: h5py.File, read: ReadFn) -> None:
    with pytest.raises(ReadPathViolation, match=r"called outside tinyh5/core/slicer\.py"):
        read(h5)


def test_violation_message_names_the_method_and_caller(h5: h5py.File) -> None:
    dset = h5["num"]
    with pytest.raises(ReadPathViolation) as info:
        dset.read_direct(np.empty(10, dtype="<i4"))
    message = str(info.value)
    assert message.startswith("Dataset.read_direct called outside tinyh5/core/slicer.py")
    assert "test_guard.py" in message
    assert isinstance(info.value, AssertionError)  # a test failure, never swallowed as OSError


@pytest.mark.parametrize(
    ("make_view", "view_class"),
    [
        (lambda f: f["cmp"].fields(["a"]), hl_dataset.FieldsView),
        (lambda f: f["num"].astype("<f8"), hl_dataset.AsTypeView),
        (lambda f: f["txt"].asstr(), hl_dataset.AsStrView),
    ],
    ids=["FieldsView", "AsTypeView", "AsStrView"],
)
def test_views_made_while_allowed_are_refused_later(
    h5: h5py.File, make_view: ReadFn, view_class: type[Any]
) -> None:
    with allow_direct_reads():
        view = make_view(h5)
    assert isinstance(view, view_class)
    with pytest.raises(ReadPathViolation, match=rf"{view_class.__name__}\.__getitem__"):
        view[...]


def test_allowed_reads_return_the_written_values(h5: h5py.File) -> None:
    with allow_direct_reads():
        assert h5["num"][3] == NUM[3]
        np.testing.assert_array_equal(h5["grid"][...], GRID)
        assert h5["scalar"][()] == SCALAR
        out = np.zeros(10, dtype="<i4")
        h5["num"].read_direct(out)
        np.testing.assert_array_equal(out, NUM)
        assert [int(v) for v in h5["num"]] == NUM.tolist()
        np.testing.assert_array_equal(np.asarray(h5["num"]), NUM)
        np.testing.assert_array_equal(h5["cmp"].fields(["a"])[...]["a"], CMP["a"])
        np.testing.assert_array_equal(h5["cmp"].fields("b")[...], CMP["b"])
        np.testing.assert_array_equal(h5["num"].astype("<f8")[...], NUM.astype("<f8"))
        assert h5["txt"].asstr()[...].tolist() == TXT


def test_allow_direct_reads_nests(h5: h5py.File) -> None:
    dset = h5["num"]
    with allow_direct_reads():
        assert dset[0] == 0
        with allow_direct_reads():
            assert dset[1] == 1
        assert dset[2] == 2  # still allowed after the inner block closed
    with pytest.raises(ReadPathViolation):
        dset[0]


def test_allow_direct_reads_unwinds_on_exceptions(h5: h5py.File) -> None:
    dset = h5["num"]
    with pytest.raises(RuntimeError, match="boom"), allow_direct_reads():
        raise RuntimeError("boom")
    with pytest.raises(ReadPathViolation):
        dset[0]


def test_allow_direct_reads_is_thread_local(h5: h5py.File) -> None:
    """Another thread is refused while the main thread is inside allow_direct_reads."""
    dset = h5["num"]
    inside = threading.Event()
    outcome: dict[str, object] = {}

    def other_thread() -> None:
        if not inside.wait(EVENT_TIMEOUT):
            outcome["error"] = "timed out waiting for the main thread"
            return
        try:
            outcome["value"] = dset[0]
        except ReadPathViolation as exc:
            outcome["violation"] = exc

    worker = threading.Thread(target=other_thread)
    with allow_direct_reads():
        worker.start()
        inside.set()
        worker.join(EVENT_TIMEOUT)
        assert not worker.is_alive()
        assert dset[4] == 4  # the main thread is still allowed
    assert "error" not in outcome
    assert "value" not in outcome
    assert isinstance(outcome["violation"], ReadPathViolation)


def test_a_thread_inside_allow_direct_reads_does_not_unlock_the_main_thread(
    h5: h5py.File,
) -> None:
    dset = h5["num"]
    entered = threading.Event()
    may_read = threading.Event()
    outcome: dict[str, object] = {}

    def other_thread() -> None:
        with allow_direct_reads():
            entered.set()
            if may_read.wait(EVENT_TIMEOUT):
                outcome["value"] = int(dset[7])

    worker = threading.Thread(target=other_thread)
    worker.start()
    try:
        assert entered.wait(EVENT_TIMEOUT)
        with pytest.raises(ReadPathViolation):
            dset[0]
    finally:
        may_read.set()
        worker.join(EVENT_TIMEOUT)
    assert not worker.is_alive()
    assert outcome == {"value": 7}


def _compile_as(filename: str, source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102  (fake call-site file)
    return namespace


SLICER_SOURCE = """
def read(dset, sel):
    return dset[sel]

def read_direct(dset, out):
    dset.read_direct(out)

def fields(dset, names):
    return dset.fields(names)[...]

def as_array(dset):
    import numpy
    return numpy.asarray(dset)

def call(fn, *args):
    return fn(*args)
"""


def test_code_compiled_as_the_slicer_may_read(h5: h5py.File) -> None:
    slicer = _compile_as(SLICER_FILE, SLICER_SOURCE)
    assert slicer["read"](h5["num"], 5) == 5
    np.testing.assert_array_equal(slicer["read"](h5["grid"], (slice(1, 3), 2)), GRID[1:3, 2])
    out = np.zeros(10, dtype="<i4")
    slicer["read_direct"](h5["num"], out)
    np.testing.assert_array_equal(out, NUM)
    np.testing.assert_array_equal(slicer["fields"](h5["cmp"], ["a"])["a"], CMP["a"])
    np.testing.assert_array_equal(slicer["as_array"](h5["num"]), NUM)
    # Helpers called from a Slicer frame are allowed too: the guard walks the whole stack.
    assert slicer["call"](lambda d: d[9], h5["num"]) == 9


@pytest.mark.parametrize(
    "parts",
    [
        ("tinyh5", "ui", "slicer.py"),
        ("tinyh5", "core", "nodeinfo.py"),
        ("tinyh5", "core", "slicer_helpers.py"),
        ("tinyh5", "core", "slicer.pyc"),
        ("slicer.py",),
    ],
    ids=["ui-slicer", "nodeinfo", "slicer_helpers", "pyc", "bare-slicer"],
)
def test_code_compiled_as_other_modules_is_refused(h5: h5py.File, parts: tuple[str, ...]) -> None:
    other = _compile_as(str(REPO_ROOT.joinpath(*parts)), SLICER_SOURCE)
    with pytest.raises(ReadPathViolation):
        other["read"](h5["num"], 0)


@pytest.mark.parametrize("module", ["tables.py", "linkwalk.py"])
def test_a_non_reader_beneath_the_slicer_is_refused(h5: h5py.File, module: str) -> None:
    """Milestone 5b rule 64 (gate 1 (f)): ``core/tables.py`` runs beneath ``Slicer.info`` and
    ``Slicer.read``, so a read its own code makes has the Slicer further up the stack; the
    nearer non-reader frame makes it a violation. The Slicer's own reads made beneath a
    non-reader frame (``Slicer.read`` called by ``read_table``) stay allowed."""
    slicer = _compile_as(SLICER_FILE, SLICER_SOURCE)
    other = _compile_as(str(REPO_ROOT / "tinyh5" / "core" / module), SLICER_SOURCE)
    with pytest.raises(ReadPathViolation):
        slicer["call"](other["read"], h5["num"], 0)
    with pytest.raises(ReadPathViolation):
        slicer["call"](other["as_array"], h5["num"])
    assert other["call"](slicer["read"], h5["num"], 3) == 3


def test_read_counts_count_refused_and_allowed_calls(h5: h5py.File) -> None:
    dset = h5["num"]
    reset_read_counts()
    assert read_counts() == {}
    with pytest.raises(ReadPathViolation):
        dset[0]
    assert read_counts() == {"Dataset.__getitem__": 1}
    with allow_direct_reads():
        dset[1]
        dset.read_direct(np.empty(10, dtype="<i4"))
    assert read_counts() == {"Dataset.__getitem__": 2, "Dataset.read_direct": 1}

    snapshot = read_counts()
    snapshot["Dataset.__getitem__"] = 99
    snapshot["bogus"] = 1
    assert read_counts() == {"Dataset.__getitem__": 2, "Dataset.read_direct": 1}

    reset_read_counts()
    assert read_counts() == {}


def test_read_counts_see_nested_calls(h5: h5py.File) -> None:
    reset_read_counts()
    with allow_direct_reads():
        h5["cmp"].fields(["a"])[...]
    assert read_counts() == {
        "Dataset.fields": 1,
        "FieldsView.__getitem__": 1,
        "Dataset.__getitem__": 1,
    }
    reset_read_counts()
    with allow_direct_reads():
        list(h5["num"])
    assert read_counts() == {"Dataset.__iter__": 1, "Dataset.__getitem__": len(NUM)}


def test_read_counts_are_shared_across_threads(h5: h5py.File) -> None:
    dset = h5["num"]
    reset_read_counts()

    def read_some() -> None:
        with allow_direct_reads():
            for i in range(5):
                dset[i]

    workers = [threading.Thread(target=read_some) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(EVENT_TIMEOUT)
    assert read_counts() == {"Dataset.__getitem__": 20}


def test_metadata_and_attributes_are_not_guarded(h5: h5py.File) -> None:
    reset_read_counts()
    dset = h5["num"]
    assert dset.shape == (10,)
    assert dset.dtype == np.dtype("<i4")
    assert len(dset) == 10
    assert dset.size == 10
    assert h5["grid"].chunks == (2, 3)
    assert h5["scalar"].shape == ()
    assert h5["cmp"].dtype.names == ("a", "b")
    assert dset.id.get_storage_size() == NUM.nbytes
    # Attribute reads are not dataset reads.
    assert dset.attrs["units"] == "m"
    np.testing.assert_array_equal(dset.attrs["limits"], [0.0, 9.0])
    assert dict(h5.attrs.items()) == {"title": "guard test"}
    assert sorted(dset.attrs) == ["limits", "units"]
    assert read_counts() == {}


def test_install_is_idempotent_and_uninstall_restores_h5py() -> None:
    wrapped = {name: cls.__dict__[name] for cls, name in guard.GUARDED}
    guard.install()
    assert {name: cls.__dict__[name] for cls, name in guard.GUARDED} == wrapped
    originals = {key: guard._originals[key] for key in guard.GUARDED}
    try:
        guard.uninstall()
        assert not guard.is_installed()
        for (cls, name), original in originals.items():
            assert cls.__dict__[name] is original
    finally:
        guard.install()
    assert guard.is_installed()
    for cls, name in guard.GUARDED:
        assert cls.__dict__[name] is not originals[(cls, name)]


def test_guarded_methods_cover_the_documented_read_paths() -> None:
    names = {(cls.__name__, name) for cls, name in guard.GUARDED}
    assert names == {
        ("Dataset", "__getitem__"),
        ("Dataset", "read_direct"),
        ("Dataset", "__iter__"),
        ("Dataset", "__array__"),
        ("Dataset", "fields"),
        ("Dataset", "astype"),
        ("Dataset", "asstr"),
        ("FieldsView", "__getitem__"),
        ("AsTypeView", "__getitem__"),
        ("AsStrView", "__getitem__"),
    }

"""ErrorInfo conversion (contract 4.2, [G3][G4]): every core error converts with its extras,
the exception is stripped of frames and chain, and nothing h5py stays reachable from it."""

from __future__ import annotations

import gc
import pickle
from collections.abc import Callable
from typing import Any

import pytest

from tests.conftest import FixtureStore
from tinyh5.core import errors as core_errors
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import (
    BrokenLinkError,
    BudgetExceededError,
    ChunkTooLargeError,
    CorruptFileError,
    FieldNotFoundError,
    FileChangedError,
    FileGoneError,
    FileOpenError,
    FilterUnavailableError,
    LinkedFileError,
    NotADatasetError,
    NotHDF5Error,
    ObjectNotFoundError,
    ReadTooExpensiveError,
    SelectionError,
    TableRefusedError,
    TinyH5Error,
    UnsupportedDtypeError,
)
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import list_attrs
from tinyh5.services.errorinfo import (
    INTERNAL_MESSAGE,
    ErrorInfo,
    error_info,
    plain_error,
    strip_exception,
)

MiB = 1 << 20


def _chunk_too_large() -> ChunkTooLargeError:
    exc = ChunkTooLargeError(2 * 1024 * MiB, 512 * MiB)
    exc.required_raise = 1600 * MiB  # set by cost.check in core
    return exc


def _budget_exceeded() -> BudgetExceededError:
    exc = BudgetExceededError(80 * MiB, 70 * MiB, account="decoded_strings")
    exc.required_raise = 10 * MiB
    return exc


#: One instance of every TinyH5Error subclass and the extras it must carry.
CASES: dict[str, tuple[Callable[[], TinyH5Error], dict[str, Any]]] = {
    "TinyH5Error": (lambda: TinyH5Error("generic", detail="d", hint="h"), {}),
    "NotHDF5Error": (
        lambda: NotHDF5Error("/data/x.hdf", "HDF4", hint="Use an HDF4 tool."),
        {"path": "/data/x.hdf", "detected_format": "HDF4"},
    ),
    "FileOpenError": (
        lambda: FileOpenError("/data/x.h5", "Permission denied.", errno=13),
        {"path": "/data/x.h5", "errno": 13},
    ),
    "FileGoneError": (lambda: FileGoneError("/data/x.h5"), {"path": "/data/x.h5"}),
    "CorruptFileError": (
        lambda: CorruptFileError("/data/x.h5", where="/g/d"),
        {"path": "/data/x.h5", "where": "/g/d"},
    ),
    "FileChangedError": (
        lambda: FileChangedError("/data/x.h5", where="/g"),
        {"path": "/data/x.h5", "where": "/g"},
    ),
    "LinkedFileError": (
        lambda: LinkedFileError("/vds", "is missing", files=("a.h5",)),
        {"path": "/vds", "reason": "is missing"},
    ),
    "ObjectNotFoundError": (lambda: ObjectNotFoundError("/no/such"), {"path": "/no/such"}),
    "BrokenLinkError": (
        lambda: BrokenLinkError("/links/broken", "/nowhere", "target missing"),
        {"link_path": "/links/broken", "target": "/nowhere", "reason": "target missing"},
    ),
    "FilterUnavailableError": (
        lambda: FilterUnavailableError(32008, "bitshuffle", hint="install hdf5plugin"),
        {"filter_id": 32008, "filter_name": "bitshuffle"},
    ),
    "ChunkTooLargeError": (
        _chunk_too_large,
        {"chunk_bytes": 2 * 1024 * MiB, "budget_bytes": 512 * MiB, "required_raise": 1600 * MiB},
    ),
    "BudgetExceededError": (
        _budget_exceeded,
        {
            "needed": 80 * MiB,
            "available": 70 * MiB,
            "account": "decoded_strings",
            "required_raise": 10 * MiB,
        },
    ),
    "ReadTooExpensiveError": (lambda: ReadTooExpensiveError(10 * MiB, MiB), {}),
    "UnsupportedDtypeError": (
        lambda: UnsupportedDtypeError("float128", "no NumPy type"),
        {"reason": "no NumPy type"},
    ),
    "NotADatasetError": (lambda: NotADatasetError("/g", "group"), {"path": "/g"}),
    "FieldNotFoundError": (lambda: FieldNotFoundError("x", ("a", "b")), {}),
    "SelectionError": (lambda: SelectionError("out of range"), {}),
    "TableRefusedError": (
        lambda: TableRefusedError("its column labels take more than 4 MB.", path="/store/key"),
        {"path": "/store/key", "reason": "its column labels take more than 4 MB."},
    ),
}


def _raise_chained(make: Callable[[], TinyH5Error]) -> TinyH5Error:
    """Raise ``make()`` from an inner exception (as core's ``_guard`` does) and return it."""
    try:
        try:
            raise OSError("inner h5py-like failure")
        except OSError as inner:
            raise make() from inner
    except TinyH5Error as exc:
        return exc
    raise AssertionError("unreachable")


def _chain(exc: BaseException) -> tuple[object, object, object]:
    return (exc.__traceback__, exc.__cause__, exc.__context__)


def test_cases_cover_every_tinyh5_error_subclass() -> None:
    classes = {
        name
        for name, obj in vars(core_errors).items()
        if isinstance(obj, type) and issubclass(obj, TinyH5Error)
    }
    assert classes == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_core_error_converts_with_its_extras(name: str) -> None:
    make, expected = CASES[name]
    exc = _raise_chained(make)
    assert exc.__traceback__ is not None
    assert exc.__cause__ is not None
    info = error_info(exc, file_path="/data/x.h5", object_path="/g/d")
    assert info.kind == name
    assert not info.internal
    assert info.user_message == exc.user_message
    assert info.hint == exc.hint
    assert info.detail == exc.detail
    assert name in info.technical
    assert "inner h5py-like failure" in info.technical  # the chain is in the technical text
    assert info.file_path == "/data/x.h5"
    assert info.object_path == "/g/d"
    for key, value in expected.items():
        assert info.get(key) == value, key
    for key, value in info.extra:
        assert value is None or type(value) in (str, int, float), key
    assert _chain(exc) == (None, None, None)  # stripped
    # plain data: survives pickling (the worker sends ErrorInfo over a pipe)
    assert pickle.loads(pickle.dumps(info)) == info  # noqa: S301  (our own bytes)


def test_strip_clears_long_and_cyclic_chains() -> None:
    first = ValueError("first")
    second = KeyError("second")
    second.__context__ = first
    first.__context__ = second  # a cycle must not loop forever
    top = RuntimeError("top")
    top.__cause__ = second
    for _ in range(2000):  # deep chains must not recurse
        nxt = RuntimeError("chain")
        nxt.__context__ = top
        top = nxt
    strip_exception(top)
    for exc in (top, first, second):
        assert _chain(exc) == (None, None, None)


def test_strip_clears_frame_locals() -> None:
    class Marker:
        pass

    def fail() -> None:
        local = Marker()  # held by the frame until cleared
        raise ValueError(repr(local))

    try:
        fail()
    except ValueError as exc:
        caught = exc
    tb = caught.__traceback__
    assert tb is not None
    inner = tb.tb_next
    assert inner is not None
    assert any(isinstance(v, Marker) for v in inner.tb_frame.f_locals.values())
    error_info(caught)
    assert not any(isinstance(v, Marker) for v in inner.tb_frame.f_locals.values())


def test_internal_errors_are_flagged() -> None:
    table: dict[str, int] = {}
    try:
        _ = table["missing"]
    except KeyError as exc:
        info = error_info(exc)
    assert info.internal
    assert info.kind == "KeyError"
    assert info.user_message == INTERNAL_MESSAGE
    assert info.hint is None
    assert "KeyError" in info.detail
    assert "Traceback" in info.technical


def test_get_and_full_text() -> None:
    info = ErrorInfo(
        "BudgetExceededError",
        "Not enough memory.",
        "Close files.",
        "needed 5",
        "Traceback ...\n",
        False,
        extra=(("needed", 5), ("account", "decoded_strings")),
    )
    assert info.get("needed") == 5
    assert info.get("account") == "decoded_strings"
    assert info.get("absent") is None
    assert info.full_text() == "Not enough memory.\n\nClose files.\n\nneeded 5\n\nTraceback ..."


def test_plain_error() -> None:
    info = plain_error(
        "WorkerCrashed",
        "The background worker stopped unexpectedly.",
        hint="TinyH5 restarted it. Try again.",
    )
    assert info.kind == "WorkerCrashed"
    assert not info.internal
    assert info.technical == ""
    assert info.detail == ""
    assert info.full_text() == (
        "The background worker stopped unexpectedly.\n\nTinyH5 restarted it. Try again."
    )
    row = plain_error("UnreadableAttribute", "bad value", detail="bad value")
    assert row.full_text() == "bad value\n\nbad value"


def _h5py_objects_reachable(root: object, *, limit: int = 200_000) -> list[str]:
    """Types from h5py reachable from ``root`` through gc referents."""
    found: list[str] = []
    seen: set[int] = set()
    stack = [root]
    while stack and len(seen) < limit:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        module = type(obj).__module__ or ""
        if module.startswith("h5py"):
            found.append(f"{module}.{type(obj).__qualname__}")
            continue
        if isinstance(obj, type) or type(obj).__name__ == "module":
            continue  # classes and modules reach everything
        stack.extend(gc.get_referents(obj))
    return found


def test_core_error_holds_no_h5py_object_after_conversion(fixtures: FixtureStore) -> None:
    budget = MemoryBudget(256 * MiB)
    with LocalH5File(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        handle.open()
        try:
            list_attrs(handle, "/no/such/object")
        except TinyH5Error as exc:
            caught = exc
        else:
            pytest.fail("list_attrs did not raise")
        assert isinstance(caught, ObjectNotFoundError)
        before = _h5py_objects_reachable(caught)
        assert before, "the probe must see the h5py ids the raw chain holds [G4]"
        info = error_info(caught, file_path=handle.path, object_path="/no/such/object")
        assert _h5py_objects_reachable(caught) == []
        assert _h5py_objects_reachable(info) == []
        assert info.kind == "ObjectNotFoundError"
        assert info.get("path") == "/no/such/object"

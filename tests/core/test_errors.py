"""Tests for ``tinyh5.core.errors``: every error class, pickling (errors cross from the worker
process to the UI process), and ``translate_hdf5_error`` against exceptions that h5py 3.16 /
HDF5 2.0 really raise.

Messages observed on macOS arm64 (h5py 3.16.0, HDF5 2.0.0); numbers and paths vary:

* missing file: ``FileNotFoundError: [Errno 2] Unable to synchronously open file (unable to
  open file: name = '<path>', errno = 2, error message = 'No such file or directory',
  flags = 0, o_flags = 0)``
* random bytes, an empty file, a 4-byte prefix: ``OSError: Unable to synchronously open file
  (file signature not found)``
* ``f["nope"]``: ``KeyError: "Unable to synchronously open object (object 'nope' doesn't
  exist)"``; through a dataset: ``(message type not found)``; missing parent group or dangling
  soft link: ``(component not found)``; external link to a missing file: ``(can't open
  file)``; missing attribute: ``Unable to synchronously open attribute (can't locate
  attribute: 'nope')``
* soft-link loop: ``RuntimeError: Special link traversal failed (too many links)``
* held open for writing by another process: ``BlockingIOError: [Errno 35] Unable to
  synchronously open file (unable to lock file, errno = 35, error message = 'Resource
  temporarily unavailable')``
* writer killed (superblock v3 status flags left set): ``OSError: Unable to synchronously open
  file (file is already open for write (may use <h5clear file> to clear file consistency
  flags))``
* chmod 000: ``PermissionError: [Errno 13] Unable to synchronously open file (unable to open
  file: name = '<path>', errno = 13, error message = 'Permission denied', ...)``
* a folder: ``IsADirectoryError: [Errno 21] Unable to synchronously open file (file read
  failed: time = <date>, filename = '<path>', ..., error message = 'Is a directory', ...)``
* garbage in a gzip chunk, or a Fletcher32 mismatch: ``OSError: Can't synchronously read data
  (filter returned failure during read)``
* a filter that is not registered: ``OSError: Can't synchronously read data (can't open
  directory (<h5py build path>/lib/plugin). Please verify its existence)``; with
  ``HDF5_PLUGIN_PATH`` set to an existing folder: ``(can't find plugin. Check either
  HDF5_VOL_CONNECTOR, HDF5_PLUGIN_PATH, default location, or path set by H5PLxxx functions)``;
  with ``HDF5_PLUGIN_PRELOAD=::``: ``(filter plugins disabled)``
* truncated: ``OSError: Unable to synchronously open file (truncated file: eof = 3489,
  sblock->base_addr = 0, stored_eof = 5816)``; cut inside the superblock: ``(ring type
  mismatch occurred for cache entry)``
* other open(2) failures carry the errno: ``NotADirectoryError: [Errno 20] Unable to
  synchronously open file (unable to open file: name = '<path>', errno = 20, error message =
  'Not a directory', ...)``; likewise ``[Errno 63] ... 'File name too long'`` and ``[Errno 62]
  ... 'Too many levels of symbolic links'`` (macOS numbers)
* objects of a closed file: ``KeyError: 'Unable to synchronously open object (invalid
  identifier type to function)'`` (also for attributes), ``ValueError: Invalid dataset
  identifier (identifier is not of specified type)``, ``RuntimeError: Unable to synchronously
  get dataspace (identifier is not of specified type)``, ``ValueError: Invalid group (or file)
  id (invalid group (or file) ID)``, ``ValueError: Not a file or file object (not a file or
  file object)``
* a virtual dataset whose source file is not HDF5: ``OSError: Can't synchronously read data
  (file signature not found)``; an external link to such a file: ``KeyError: 'Unable to
  synchronously open object (file signature not found)'``
* through a handle opened before another program (without SWMR) changed the file: a resized
  dataset gives ``RuntimeError: Unable to get storage size (addr overflow, addr = 33932, size =
  2096, eoa = 22444)``, an added one ``RuntimeError: Can't get info for object: '/added' (len
  not positive after adjustment for EOA)``

Before the fixes in errors.py, random bytes were reported as corruption, missing filters,
damaged chunks and 20 other corruption texts as a generic error, several corruption KeyErrors
as "nothing exists", a missing file called ``bad_truncated.h5`` as a damaged file, objects of a
closed file as "nothing exists", and other failed opens as "could not complete this operation
on '/'".
"""

from __future__ import annotations

import copy
import errno
import json
import os
import pickle
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.guard import allow_direct_reads
from tinyh5.core import errors
from tinyh5.core.errors import (
    BUDGET_HINT,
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
    describe_exception,
    translate_hdf5_error,
)
from tinyh5.core.util import GiB, MiB

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="POSIX semantics")
LOCKING_DISABLED = os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE"

# ---------------------------------------------------------------------------------- classes


def test_base_error_message_hint_detail() -> None:
    err = TinyH5Error("Something failed.", detail="OSError: boom", hint="Try again.")
    assert str(err) == err.user_message == "Something failed."
    assert err.args == ("Something failed.",)
    assert (err.detail, err.hint) == ("OSError: boom", "Try again.")
    assert err.full_text() == "Something failed.\n\nTry again.\n\nOSError: boom"
    bare = TinyH5Error("Only the message.")
    assert (bare.detail, bare.hint) == ("", None)
    assert bare.full_text() == "Only the message."
    assert TinyH5Error("m", detail="d").full_text() == "m\n\nd"
    assert TinyH5Error("m", hint="h").full_text() == "m\n\nh"


def test_not_hdf5_error() -> None:
    err = NotHDF5Error("/data/run.mat", "MATLAB v5 MAT-file", hint="Save as v7.3.", detail="d")
    assert str(err) == "'run.mat' is not an HDF5 file."
    assert (err.path, err.detected_format, err.hint, err.detail) == (
        "/data/run.mat",
        "MATLAB v5 MAT-file",
        "Save as v7.3.",
        "d",
    )
    custom = NotHDF5Error("/x/y.nc", "NetCDF-3 classic", user_message="Custom text.")
    assert str(custom) == "Custom text."
    assert str(NotHDF5Error("/data/folder/", "folder")) == "'folder' is not an HDF5 file."
    assert str(NotHDF5Error("/", "folder")) == "'/' is not an HDF5 file."


def test_file_open_error() -> None:
    err = FileOpenError("/d/f.h5", "The file does not exist.", errno=2, detail="x", hint="h")
    assert str(err) == "The file does not exist."
    assert (err.path, err.errno, err.detail, err.hint) == ("/d/f.h5", 2, "x", "h")
    assert FileOpenError("/d/f.h5", "Locked.").errno is None


def test_file_gone_error() -> None:
    err = FileGoneError("/data/run.h5", detail="OSError: x")
    assert str(err) == "'run.h5' was deleted, moved or replaced while it was open."
    assert (err.path, err.hint, err.detail) == (
        "/data/run.h5",
        "Reopen the file to continue.",
        "OSError: x",
    )


def test_corrupt_file_error() -> None:
    err = CorruptFileError("/d/f.h5", where="/grp/ds", detail="OSError: x")
    assert str(err) == "'f.h5' is damaged or truncated at '/grp/ds'."
    assert (err.path, err.where) == ("/d/f.h5", "/grp/ds")
    assert err.hint == "Other objects in the file may still be readable."
    assert str(CorruptFileError("/d/f.h5")) == "'f.h5' is damaged or truncated."
    assert CorruptFileError("/d/f.h5").where is None


def test_file_changed_error() -> None:
    err = FileChangedError("/d/f.h5", where="/grow", detail="RuntimeError: x")
    assert str(err) == (
        "'/grow' in 'f.h5' cannot be read because the file changed on disk after it was opened."
    )
    assert (err.path, err.where, err.detail) == ("/d/f.h5", "/grow", "RuntimeError: x")
    assert err.hint == "Use Refresh to read the file again."
    assert str(FileChangedError("/d/f.h5")) == (
        "'f.h5' cannot be read because the file changed on disk after it was opened."
    )
    assert not isinstance(err, CorruptFileError)


def test_linked_file_error() -> None:
    err = LinkedFileError("/vds", "is not an HDF5 file", detail="OSError: x")
    assert str(err) == "A file that '/vds' reads from is not an HDF5 file."
    assert (err.path, err.reason, err.files, err.detail) == (
        "/vds",
        "is not an HDF5 file",
        (),
        "OSError: x",
    )
    assert err.hint is not None
    assert "not affected" in err.hint
    one = LinkedFileError("/vds", "could not be read", files=["/data/s2.h5"], hint="h")
    assert str(one) == "A file that '/vds' reads from could not be read. File involved: s2.h5."
    assert one.hint == "h"
    many = LinkedFileError("/vds", "could not be read", files=[f"s{i}.h5" for i in range(7)])
    assert str(many).endswith("Files involved: s0.h5, s1.h5, s2.h5, s3.h5, s4.h5, ….")
    assert len(many.files) == 7


def test_object_not_found_error_is_a_key_error() -> None:
    err = ObjectNotFoundError("/a/b", detail="KeyError: x")
    assert isinstance(err, KeyError)
    assert isinstance(err, TinyH5Error)
    assert str(err) == "Nothing exists at '/a/b' in this file."  # not KeyError's repr
    assert err.path == "/a/b"
    with pytest.raises(KeyError):
        raise err


def test_broken_link_error() -> None:
    err = BrokenLinkError("/links/soft_broken", "/nonexistent", "component not found")
    assert str(err) == "Link '/links/soft_broken' points to '/nonexistent', which cannot be opened."
    assert (err.link_path, err.target, err.reason, err.detail) == (
        "/links/soft_broken",
        "/nonexistent",
        "component not found",
        "component not found",
    )


@pytest.mark.parametrize(
    ("filter_id", "name", "expected"),
    [
        (32015, "Zstandard", "Filter 32015 (Zstandard) is not available"),
        (0, "custom", "Filter 0 (custom) is not available"),
        (-1, "mystery", "Filter 'mystery' is not available"),
        (-1, "", "A required filter is not available"),
    ],
)
def test_filter_unavailable_error(filter_id: int, name: str, expected: str) -> None:
    err = FilterUnavailableError(filter_id, name, hint="Install it.", detail="d")
    assert str(err) == f"{expected}, so this dataset's values cannot be decoded."
    assert (err.filter_id, err.filter_name, err.hint, err.detail) == (
        filter_id,
        name,
        "Install it.",
        "d",
    )


def test_chunk_too_large_error_exact_message() -> None:
    err = ChunkTooLargeError(2 * GiB, 512 * MiB)
    assert str(err) == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert (err.chunk_bytes, err.budget_bytes) == (2 * GiB, 512 * MiB)
    assert err.hint == "Raise the memory budget temporarily to read this dataset."


def test_budget_exceeded_error() -> None:
    err = BudgetExceededError(3 * GiB, 512 * MiB, account="read_scratch")
    assert str(err) == (
        "This needs 3.0 GB of memory, but only 512 MB of the memory budget is free."
    )
    assert (err.needed, err.available, err.account) == (3 * GiB, 512 * MiB, "read_scratch")
    # Open files and caches usually hold the memory, and not every request is a selection of
    # rows or columns (an attribute value, a metadata cache): the default hint names neither.
    assert err.hint == BUDGET_HINT
    assert BUDGET_HINT == "Close files you are not using, or raise the memory budget in Settings."
    assert BudgetExceededError(1, 0, account="worker", hint="Custom.").hint == "Custom."


def test_read_too_expensive_error() -> None:
    err = ReadTooExpensiveError(10 * GiB, 1 * GiB)
    assert str(err) == (
        "This read would decompress 10.0 GB, more than the 1.0 GB allowed for an interactive read."
    )
    assert (err.total_work, err.limit) == (10 * GiB, GiB)
    assert err.hint == "Run it as a background job, or select a smaller range."


def test_unsupported_dtype_error() -> None:
    err = UnsupportedDtypeError("long double (16 bytes)", "no NumPy type on this platform")
    assert str(err) == (
        "Values of type long double (16 bytes) cannot be displayed: no NumPy type on this platform"
    )
    assert (err.dtype_desc, err.reason) == (
        "long double (16 bytes)",
        "no NumPy type on this platform",
    )


def test_not_a_dataset_error() -> None:
    err = NotADatasetError("/grp", "group")
    assert str(err) == "'/grp' is a group, not a dataset."
    assert (err.path, err.kind) == ("/grp", "group")


def test_field_not_found_error() -> None:
    err = FieldNotFoundError("z", ["x", "y"])
    assert isinstance(err, KeyError)
    assert str(err) == "The dataset has no field 'z'."
    assert (err.field, err.available, err.detail) == ("z", ("x", "y"), "Fields: x, y")
    many = FieldNotFoundError("z", [f"f{i}" for i in range(25)])
    assert many.detail == "Fields: " + ", ".join(f"f{i}" for i in range(20)) + ", …"
    assert len(many.available) == 25


def test_selection_error_is_a_value_error() -> None:
    err = SelectionError("index 12 is out of range for axis 0 with size 10")
    assert isinstance(err, ValueError)
    assert str(err) == "index 12 is out of range for axis 0 with size 10"
    with pytest.raises(ValueError, match="out of range"):
        raise err


def test_describe_exception() -> None:
    assert describe_exception(OSError("Can't read data (x)")) == "OSError: Can't read data (x)"
    assert describe_exception(KeyError("k")) == "KeyError: 'k'"
    assert describe_exception(ValueError()) == "ValueError: "


# ---------------------------------------------------------------------------------- pickling

ERRORS: list[TinyH5Error] = [
    TinyH5Error("Something failed.", detail="OSError: boom", hint="Try again."),
    NotHDF5Error("/data/x.mat", "MATLAB v5 MAT-file", hint="h", detail="d"),
    FileOpenError("/data/x.h5", "The file is locked by another program.", errno=35, detail="d"),
    FileGoneError("/data/x.h5", detail="d"),
    CorruptFileError("/data/x.h5", where="/grp/ds", detail="d"),
    FileChangedError("/data/x.h5", where="/grow", detail="d"),
    LinkedFileError("/vds", "is not an HDF5 file", files=["s2.h5"], detail="d", hint="h"),
    ObjectNotFoundError("/missing", detail="d"),
    BrokenLinkError("/links/a", "/target", "component not found"),
    FilterUnavailableError(32015, "Zstandard", hint="h", detail="d"),
    ChunkTooLargeError(2 * GiB, 512 * MiB),
    BudgetExceededError(3 * GiB, 512 * MiB, account="read_scratch"),
    ReadTooExpensiveError(10 * GiB, GiB),
    UnsupportedDtypeError("time (8 bytes)", "HDF5 time types have no NumPy equivalent"),
    NotADatasetError("/grp", "group"),
    FieldNotFoundError("z", ["x", "y"]),
    SelectionError("step must be positive"),
    TableRefusedError("its column labels take more than 4 MB.", path="/store/key"),
]


@pytest.mark.parametrize("err", ERRORS, ids=lambda e: type(e).__name__)
def test_every_error_class_shows_its_user_message(err: TinyH5Error) -> None:
    assert isinstance(err, TinyH5Error)
    assert err.user_message
    assert str(err) == err.user_message  # also for the KeyError subclasses (no repr quotes)
    assert err.args == (err.user_message,)
    parts = [part for part in (err.user_message, err.hint, err.detail) if part]
    assert err.full_text() == "\n\n".join(parts)


def test_pickle_cases_cover_every_error_class() -> None:
    defined = {
        obj
        for obj in vars(errors).values()
        if isinstance(obj, type) and issubclass(obj, TinyH5Error)
    }
    assert {type(e) for e in ERRORS} == defined


def _assert_same_error(clone: TinyH5Error, original: TinyH5Error) -> None:
    assert type(clone) is type(original)
    assert vars(clone) == vars(original)
    assert clone.args == original.args
    assert str(clone) == str(original)
    assert clone.full_text() == original.full_text()
    assert isinstance(clone, KeyError) == isinstance(original, KeyError)
    assert isinstance(clone, ValueError) == isinstance(original, ValueError)


@pytest.mark.parametrize("err", ERRORS, ids=lambda e: type(e).__name__)
def test_pickle_round_trip_preserves_type_and_attributes(err: TinyH5Error) -> None:
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        clone = pickle.loads(pickle.dumps(err, protocol))  # noqa: S301 (data made right here)
        _assert_same_error(clone, err)
    _assert_same_error(copy.copy(err), err)
    _assert_same_error(copy.deepcopy(err), err)


def test_pickle_keeps_notes() -> None:
    err = CorruptFileError("/x.h5", where="/d")
    err.add_note("while reading block 3")
    clone = pickle.loads(pickle.dumps(err))  # noqa: S301 (data made right here)
    assert clone.__notes__ == ["while reading block 3"]


# ---------------------------------------------------------------------------------- translate:
# real h5py/HDF5 exceptions


def _gzip_file(path: Path) -> np.ndarray:
    data = np.arange(2000, dtype="f8")
    with h5py.File(path, "w") as f:
        f.create_dataset("gz", data=data, chunks=(500,), compression="gzip", compression_opts=4)
        f.create_dataset("plain", data=np.arange(10, dtype="i4"))
        f.create_dataset("fl", data=data, chunks=(500,), fletcher32=True)
    return data


def _capture(fn: object) -> BaseException:
    assert callable(fn)
    try:
        fn()
    except Exception as exc:
        return exc
    raise AssertionError("expected an exception")


def test_missing_file(tmp_path: Path) -> None:
    path = str(tmp_path / "missing.h5")
    exc = _capture(lambda: h5py.File(path, "r"))
    assert isinstance(exc, FileNotFoundError)
    assert "unable to open file" in str(exc)
    err = translate_hdf5_error(exc, path="/", file_path=path)
    assert type(err) is FileOpenError
    assert str(err) == "The file does not exist."
    assert (err.path, err.errno) == (path, errno.ENOENT)
    assert err.detail.startswith("FileNotFoundError: [Errno 2] Unable to synchronously open file")


@pytest.mark.parametrize("name", ["bad_truncated.h5", "corrupt checksum.h5", "not found/x.h5"])
def test_missing_file_named_like_a_marker_is_still_missing(tmp_path: Path, name: str) -> None:
    path = str(tmp_path / name)  # the name is part of HDF5's message
    exc = _capture(lambda: h5py.File(path, "r"))
    err = translate_hdf5_error(exc, path="/", file_path=path)
    assert type(err) is FileOpenError
    assert str(err) == "The file does not exist."


@pytest.mark.parametrize(
    "content",
    [np.random.default_rng(1).bytes(65536), b"", b"\x89HDF"],
    ids=["random", "empty", "4-bytes"],
)
def test_not_hdf5_content(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "data.bin"
    path.write_bytes(content)
    exc = _capture(lambda: h5py.File(path, "r"))
    assert str(exc) == "Unable to synchronously open file (file signature not found)"
    err = translate_hdf5_error(exc, path="/", file_path=str(path))
    assert type(err) is NotHDF5Error
    assert str(err) == "'data.bin' is not an HDF5 file."
    assert (err.path, err.detected_format) == (str(path), "unknown")
    assert err.hint is not None
    assert "signature" in err.hint


@POSIX_ONLY
def test_folder(tmp_path: Path) -> None:
    folder = tmp_path / "a folder"
    folder.mkdir()
    exc = _capture(lambda: h5py.File(folder, "r"))
    assert isinstance(exc, IsADirectoryError)
    err = translate_hdf5_error(exc, path="/", file_path=str(folder))
    assert type(err) is NotHDF5Error
    assert str(err) == "'a folder' is a folder, not a file."
    assert err.detected_format == "folder"


def test_missing_objects_and_attributes(tmp_path: Path) -> None:
    path = tmp_path / "objects.h5"
    with h5py.File(path, "w") as f:
        f["d"] = np.arange(3)
        f.create_group("g")
        f["soft_broken"] = h5py.SoftLink("/nonexistent")
        f["ext_missing"] = h5py.ExternalLink("missing_file.h5", "/x")
    cases = {
        "/nope": "object 'nope' doesn't exist",
        "/d/x": "message type not found",
        "/nope/b/c": "component not found",
        "/soft_broken": "component not found",
        "/ext_missing": "can't open file",
        # object names that contain corruption markers must not change the class
        "/truncated_run": "object 'truncated_run' doesn't exist",
        "/g/corrupt checksum": "object 'corrupt checksum' doesn't exist",
        "/g/fletcher32": "object 'fletcher32' doesn't exist",
    }
    with h5py.File(path, "r") as f:
        for obj_path, observed in cases.items():
            exc = _capture(lambda p=obj_path: f[p])
            assert isinstance(exc, KeyError)
            assert observed in exc.args[0]
            err = translate_hdf5_error(exc, path=obj_path, file_path=str(path))
            assert type(err) is ObjectNotFoundError, obj_path
            assert str(err) == f"Nothing exists at '{obj_path}' in this file."
            assert isinstance(err, KeyError)
        exc = _capture(lambda: f.attrs["nope"])
        assert "can't locate attribute: 'nope'" in exc.args[0]
        assert type(translate_hdf5_error(exc, path="/", file_path=str(path))) is ObjectNotFoundError


def test_soft_link_loop_is_a_generic_error(tmp_path: Path) -> None:
    path = tmp_path / "loop.h5"
    with h5py.File(path, "w") as f:
        f["loop_a"] = h5py.SoftLink("/loop_b")
        f["loop_b"] = h5py.SoftLink("/loop_a")
    with h5py.File(path, "r") as f:
        exc = _capture(lambda: f["loop_a"])
    assert str(exc) == "Special link traversal failed (too many links)"
    err = translate_hdf5_error(exc, path="/loop_a", file_path=str(path))
    assert type(err) is TinyH5Error
    assert str(err) == "HDF5 could not complete this operation on '/loop_a'."
    assert err.detail == "RuntimeError: Special link traversal failed (too many links)"


_HOLD_OPEN = """
import sys
import h5py
f = h5py.File(sys.argv[1], "a", libver="latest")
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def writer_process(tmp_path: Path) -> Iterator[tuple[Path, subprocess.Popen[str]]]:
    """A child process that holds ``held.h5`` open for writing until stdin closes."""
    if LOCKING_DISABLED:
        pytest.skip("HDF5_USE_FILE_LOCKING=FALSE")
    path = tmp_path / "held.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f["x"] = np.arange(10)
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD_OPEN, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        yield path, proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=30)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                stream.close()


def test_file_locked_by_another_process(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    path, _ = writer_process
    try:
        h5py.File(path, "r").close()
    except OSError as exc:
        locked = exc
    else:
        pytest.skip("file locking is not enforced on this file system")
    assert "unable to lock file" in str(locked)
    err = translate_hdf5_error(locked, path="/", file_path=str(path))
    assert type(err) is FileOpenError
    assert str(err) == "The file is locked by another program."
    assert err.errno == locked.errno
    if sys.platform == "darwin":
        assert locked.errno == errno.EAGAIN == 35
    assert err.hint is not None
    assert "without file locking" in err.hint


def test_file_left_open_for_write_by_a_killed_writer(
    writer_process: tuple[Path, subprocess.Popen[str]],
) -> None:
    path, proc = writer_process
    proc.kill()  # the superblock's "open for write" status flag stays set
    proc.wait(timeout=30)
    deadline = time.monotonic() + 30
    while True:
        try:
            h5py.File(path, "r").close()
        except OSError as exc:
            flagged = exc
        else:
            pytest.skip("HDF5 did not check the superblock status flags here")
        # Windows frees a dead process's file locks some time after it ended (LockFileEx; CI
        # run 32 still met the lock here)
        if "unable to lock file" not in str(flagged) or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert "file is already open for write" in str(flagged)
    err = translate_hdf5_error(flagged, path="/", file_path=str(path))
    assert type(err) is FileOpenError
    assert (
        str(err) == "Another program has this file open for writing, or did not close it cleanly."
    )
    assert err.hint is not None
    assert "h5clear" in err.hint


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a non-root user",
)
def test_permission_denied(tmp_path: Path) -> None:
    path = tmp_path / "secret.h5"
    with h5py.File(path, "w") as f:
        f["x"] = 1
    path.chmod(0)
    try:
        exc = _capture(lambda: h5py.File(path, "r"))
    finally:
        path.chmod(0o600)
    assert isinstance(exc, PermissionError)
    err = translate_hdf5_error(exc, path="/", file_path=str(path))
    assert type(err) is FileOpenError
    assert str(err) == "Permission denied."
    assert err.errno == errno.EACCES


@pytest.mark.parametrize("dataset", ["gz", "fl"])
def test_damaged_chunk(tmp_path: Path, dataset: str) -> None:
    path = tmp_path / "damaged.h5"
    data = _gzip_file(path)
    with h5py.File(path, "r") as f:
        info = f[dataset].id.get_chunk_info(0)
        offset, size = int(info.byte_offset), int(info.size)
    with path.open("r+b") as fh:
        fh.seek(offset + 16)  # garbage inside the first chunk's stored bytes
        fh.write(np.random.default_rng(3).bytes(64))
    with h5py.File(path, "r") as f, allow_direct_reads():
        exc = _capture(lambda: f[dataset][0:500])
        np.testing.assert_array_equal(f[dataset][500:1000], data[500:1000])  # other chunks fine
    assert size > 80
    assert str(exc) == "Can't synchronously read data (filter returned failure during read)"
    err = translate_hdf5_error(exc, path=f"/{dataset}", file_path=str(path))
    assert type(err) is CorruptFileError
    assert str(err) == f"'damaged.h5' is damaged or truncated at '/{dataset}'."
    assert (err.path, err.where) == (str(path), f"/{dataset}")


def test_truncated_file(tmp_path: Path) -> None:
    path = tmp_path / "cut.h5"
    _gzip_file(path)
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) * 6 // 10])
    exc = _capture(lambda: h5py.File(path, "r"))
    assert "truncated file: eof = " in str(exc)
    err = translate_hdf5_error(exc, path="/", file_path=str(path))
    assert type(err) is CorruptFileError
    path.write_bytes(raw[:40])  # cut inside the superblock
    exc = _capture(lambda: h5py.File(path, "r"))
    assert type(translate_hdf5_error(exc, path="/", file_path=str(path))) is CorruptFileError


_DEFLATE_ENTRY = re.compile(rb"\x01\x00\x08\x00([\x00\x01])\x00\x01\x00deflate\x00")


def _patch_filter_to_32767(src: Path, dst: Path) -> None:
    """Rewrite the gzip entry of the v1 filter-pipeline message as filter 32767 'mystery'
    (h5py flags gzip optional, flags 1; mandatory pipelines have flags 0)."""
    raw = src.read_bytes()
    assert len(_DEFLATE_ENTRY.findall(raw)) == 1
    patched = _DEFLATE_ENTRY.sub(
        lambda m: b"\xff\x7f\x08\x00" + m.group(1) + b"\x00\x01\x00mystery\x00", raw
    )
    dst.write_bytes(patched)


@pytest.fixture
def unregistered_filter_file(tmp_path: Path) -> Path:
    src = tmp_path / "gzip.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("gz", data=np.arange(100, dtype="i4"), chunks=(50,), compression="gzip")
        f.create_dataset("plain", data=np.arange(10, dtype="i4"))
    dst = tmp_path / "filter.h5"
    _patch_filter_to_32767(src, dst)
    return dst


def test_unregistered_filter(unregistered_filter_file: Path) -> None:
    path = unregistered_filter_file
    assert not h5py.h5z.filter_avail(32767)
    with h5py.File(path, "r") as f:
        code, _flags, _cd, name = f["gz"].id.get_create_plist().get_filter(0)
        assert (code, name) == (32767, b"mystery")
        with allow_direct_reads():
            exc = _capture(lambda: f["gz"][...])
            np.testing.assert_array_equal(f["plain"][...], np.arange(10))
    assert isinstance(exc, OSError)
    assert str(exc).startswith("Can't synchronously read data (")
    err = translate_hdf5_error(exc, path="/gz", file_path=str(path))
    assert type(err) is FilterUnavailableError
    assert (
        str(err)
        == "A required filter is not available, so this dataset's values cannot be decoded."
    )
    assert err.hint is not None
    assert "HDF5_PLUGIN_PATH" in err.hint


_READ_GZ = """
import json, sys
import h5py
with h5py.File(sys.argv[1], "r") as f:
    try:
        f["gz"][...]
    except Exception as exc:
        print(json.dumps([type(exc).__name__, str(exc)]))
    else:
        print(json.dumps(None))
"""


def test_unregistered_filter_with_plugin_settings(
    unregistered_filter_file: Path, tmp_path: Path
) -> None:
    """HDF5 reads its plugin settings at start-up, so each variant runs in a child process."""
    empty_plugin_dir = tmp_path / "plugins"
    empty_plugin_dir.mkdir()
    # HDF5's Windows search lists "<folder>\*.dll" (FindFirstFileA), which fails on a folder
    # without a DLL and reports "can't open directory"; POSIX reads the folder and reports
    # "can't find plugin". Both are missing-filter texts (errors._MISSING_FILTER_MARKERS).
    empty_folder = "can't open directory" if sys.platform == "win32" else "can't find plugin"
    variants = {
        empty_folder: {"HDF5_PLUGIN_PATH": str(empty_plugin_dir)},
        "filter plugins disabled": {"HDF5_PLUGIN_PRELOAD": "::"},
    }
    for observed, extra_env in variants.items():
        env = {k: v for k, v in os.environ.items() if not k.startswith("HDF5_PLUGIN")}
        env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", _READ_GZ, str(unregistered_filter_file)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=True,
        )
        result = json.loads(proc.stdout)
        assert result is not None, extra_env
        type_name, message = result
        assert type_name == "OSError"
        assert observed in message
        err = translate_hdf5_error(OSError(message), path="/gz", file_path="filter.h5")
        assert type(err) is FilterUnavailableError, message


def test_objects_of_a_closed_file(tmp_path: Path) -> None:
    """h5py objects used after their file was closed (FileHandle.refresh() reopens the file):
    the KeyError variants used to read as "Nothing exists at ..."."""
    path = tmp_path / "closed.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=np.arange(10), chunks=(5,))
        f["d"].attrs["a"] = 1
        f.create_group("g")
    f = h5py.File(path, "r")
    dset, group = f["d"], f["g"]
    dsid, gid = dset.id, group.id
    f.close()
    cases: dict[str, list[Callable[[], object]]] = {
        "/d": [
            lambda: f["d"],
            lambda: dset.attrs["a"],
            lambda: dset.dtype,
            lambda: dsid.get_chunk_info(0),
            dsid.get_create_plist,
        ],
        "/g": [lambda: len(group), lambda: gid.links.get_info(b"x")],
        "/": [lambda: f.filename, lambda: f.attrs["a"]],
    }
    raised: set[type[BaseException]] = set()
    for obj_path, calls in cases.items():
        for call in calls:
            exc = _capture(call)
            raised.add(type(exc))
            err = translate_hdf5_error(exc, path=obj_path, file_path=str(path), alive=lambda: True)
            assert type(err) is TinyH5Error, describe_exception(exc)
            assert str(err) == f"'{obj_path}' was closed before this operation could finish."
            assert err.hint == "Try again, or reopen the file if it was closed."
            assert err.detail == describe_exception(exc)
    assert raised == {KeyError, ValueError, RuntimeError}


@POSIX_ONLY
def test_other_failed_opens_keep_their_errno(tmp_path: Path) -> None:
    regular = tmp_path / "file.h5"
    regular.write_bytes(b"")
    loop = tmp_path / "loop.h5"
    loop.symlink_to(loop)
    cases = {
        errno.ENOTDIR: regular / "inner.h5",
        errno.ENAMETOOLONG: tmp_path / ("x" * 300 + ".h5"),
        errno.ELOOP: loop,
    }
    for code, path in cases.items():
        exc = _capture(lambda p=path: h5py.File(p, "r"))
        assert isinstance(exc, OSError)
        assert exc.errno == code
        assert "(unable to open file: name = '" in str(exc)
        err = translate_hdf5_error(exc, path="/", file_path=str(path))
        assert type(err) is FileOpenError, describe_exception(exc)
        assert str(err) == f"The file could not be opened: {os.strerror(code)}."
        assert (err.path, err.errno) == (str(path), code)


def test_os_error_outside_open_stays_generic() -> None:
    exc = OSError(
        errno.EIO,
        "Can't synchronously read data (file read failed: errno = 5, "
        "error message = 'Input/output error')",
    )
    err = translate_hdf5_error(exc, path="/d", file_path="/data/f.h5")
    assert type(err) is TinyH5Error
    assert str(err) == "HDF5 could not complete this operation on '/d'."


def test_alive_false_reports_file_gone(tmp_path: Path) -> None:
    path = tmp_path / "f.h5"
    _gzip_file(path)
    with h5py.File(path, "r") as f:
        exc = _capture(lambda: f["nope"])
    err = translate_hdf5_error(exc, path="/nope", file_path=str(path), alive=lambda: False)
    assert type(err) is FileGoneError
    assert err.path == str(path)
    assert "doesn't exist" in err.detail
    corrupt = OSError("Can't synchronously read data (filter returned failure during read)")
    gone = translate_hdf5_error(corrupt, path="/gz", file_path=str(path), alive=lambda: False)
    assert type(gone) is FileGoneError  # checked before corruption
    assert type(translate_hdf5_error(exc, path="/nope", alive=lambda: True)) is ObjectNotFoundError


def test_alive_that_raises_is_ignored() -> None:
    def broken_probe() -> bool:
        raise OSError("stat failed")

    exc = KeyError("Unable to synchronously open object (object 'x' doesn't exist)")
    err = translate_hdf5_error(exc, path="/x", file_path="/d/f.h5", alive=broken_probe)
    assert type(err) is ObjectNotFoundError


# Measured through a handle opened before another program (without SWMR) resized one dataset
# and added others: inspecting the resized dataset, and opening an added one.
# Without the modification they read as damage and as a generic failure.
STALE_MESSAGES: list[tuple[str, type[TinyH5Error]]] = [
    (
        "Unable to get storage size (addr overflow, addr = 33932, size = 2096, eoa = 22444)",
        CorruptFileError,
    ),
    (
        "Can't get info for object: '/added' (len not positive after adjustment for EOA)",
        TinyH5Error,
    ),
]


@pytest.mark.parametrize(("message", "otherwise"), STALE_MESSAGES)
def test_modified_file_reports_a_change_not_damage(
    message: str, otherwise: type[TinyH5Error]
) -> None:
    exc = RuntimeError(message)
    err = translate_hdf5_error(exc, path="/grow", file_path="/d/f.h5", modified=lambda: True)
    assert type(err) is FileChangedError
    assert (err.path, err.where) == ("/d/f.h5", "/grow")
    assert err.hint is not None
    assert "Refresh" in err.hint
    assert err.detail == describe_exception(exc)
    unchanged = translate_hdf5_error(exc, path="/grow", file_path="/d/f.h5", modified=lambda: False)
    assert type(unchanged) is otherwise
    assert type(translate_hdf5_error(exc, path="/grow", file_path="/d/f.h5")) is otherwise


def test_modified_file_keeps_specific_errors() -> None:
    def changed() -> bool:
        return True

    missing = KeyError("Unable to synchronously open object (object 'x' doesn't exist)")
    assert type(translate_hdf5_error(missing, path="/x", modified=changed)) is ObjectNotFoundError
    filt = OSError("Can't synchronously read data (filter plugins disabled)")
    assert type(translate_hdf5_error(filt, path="/x", modified=changed)) is FilterUnavailableError
    gone = OSError("Can't synchronously read data (bad local heap signature)")
    err = translate_hdf5_error(gone, path="/x", alive=lambda: False, modified=changed)
    assert type(err) is FileGoneError  # a vanished file first


def test_modified_that_raises_is_ignored() -> None:
    def broken_probe() -> bool:
        raise OSError("stat failed")

    exc = OSError("Can't synchronously read data (wrong B-tree signature)")
    err = translate_hdf5_error(exc, path="/x", file_path="/d/f.h5", modified=broken_probe)
    assert type(err) is CorruptFileError


def _vds_over_junk(tmp_path: Path) -> Path:
    (tmp_path / "junk.h5").write_bytes(np.random.default_rng(3).bytes(4096))
    with h5py.File(tmp_path / "good.h5", "w") as f:
        f.create_dataset("data", data=np.arange(5.0))
    path = tmp_path / "master.h5"
    with h5py.File(path, "w") as f:
        layout = h5py.VirtualLayout(shape=(2, 5), dtype="f8")
        layout[0] = h5py.VirtualSource("good.h5", "data", shape=(5,))
        layout[1] = h5py.VirtualSource("junk.h5", "data", shape=(5,))
        f.create_virtual_dataset("vds", layout, fillvalue=-1)
        f["ext_junk"] = h5py.ExternalLink("junk.h5", "/data")
    return path


def test_signature_of_another_file_does_not_blame_the_open_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _vds_over_junk(tmp_path)
    monkeypatch.chdir(tmp_path)  # the default VDS prefix resolves sources here
    with h5py.File(path, "r") as f, allow_direct_reads():
        read = _capture(lambda: f["vds"][...])
        link = _capture(lambda: f["ext_junk"])
    assert str(read) == "Can't synchronously read data (file signature not found)"
    assert isinstance(link, KeyError)
    assert link.args == ("Unable to synchronously open object (file signature not found)",)
    for exc, where in ((read, "/vds"), (link, "/ext_junk")):
        err = translate_hdf5_error(exc, path=where, file_path=str(path))
        assert type(err) is LinkedFileError
        assert str(err) == f"A file that '{where}' reads from is not an HDF5 file."
        assert err.path == where
        assert err.detail == describe_exception(exc)
    # Opening the file itself still reports it as not HDF5.
    opened = _capture(lambda: h5py.File(tmp_path / "junk.h5", "r"))
    err = translate_hdf5_error(opened, path="/", file_path=str(tmp_path / "junk.h5"))
    assert type(err) is NotHDF5Error


@pytest.mark.parametrize("err", ERRORS, ids=lambda e: type(e).__name__)
def test_tinyh5_errors_pass_through(err: TinyH5Error) -> None:
    assert translate_hdf5_error(err, path="/x", file_path="/d/f.h5") is err
    assert translate_hdf5_error(err, path="/x", alive=lambda: False) is err


# ---------------------------------------------------------------------------------- translate:
# recorded HDF5 2.0 messages (from truncating and overwriting test files and reading
# every object); the numbers in them vary from file to file

RECORDED_CORRUPTION: list[tuple[type[Exception], str]] = [
    (
        OSError,
        (
            "Unable to synchronously open file "
            "(truncated file: eof = 3489, sblock->base_addr = 0, stored_eof = 5816)"
        ),
    ),
    (
        OSError,
        "Unable to synchronously open file (incorrect metadata checksum after all read attempts)",
    ),
    (OSError, "Unable to synchronously open file (bad byte number in an address)"),
    (OSError, "Unable to synchronously open file (actual len exceeds EOA)"),
    (OSError, "Unable to synchronously open file (message not aligned)"),
    (OSError, "Unable to synchronously open file (ring type mismatch occurred for cache entry)"),
    (OSError, "Can't synchronously read data (filter returned failure during read)"),
    (OSError, "Can't synchronously read data (wrong B-tree signature)"),
    (OSError, "Can't synchronously read data (bad heap pointer, heap object = {3, 11})"),
    (
        OSError,
        "Can't synchronously read data (incorrect metadata checksum after all read attempts)",
    ),
    (OSError, "Can't synchronously read data (number of children is greater than maximum)"),
    (OSError, "Can't synchronously read data (bad coordinate offset)"),
    (OSError, "Can't synchronously read data (ran off end of input buffer while decoding)"),
    (OSError, "Can't synchronously read data (address of object past end of allocation)"),
    (OSError, "Can't synchronously read data (Expected global heap object size does not match)"),
    (RuntimeError, "Object specific failed (bad heap free list)"),
    (RuntimeError, "Object specific failed (wrong B-tree signature)"),
    (RuntimeError, "Object specific failed (bad local heap signature)"),
    (RuntimeError, "Object specific failed (number of children is greater than maximum)"),
    (RuntimeError, "Object specific failed (attempting I/O in temporary file space)"),
    (RuntimeError, "Object visitation failed (bad object header version number)"),
    (RuntimeError, "Object visitation failed (addr overflow, addr = 1840, size = 328, eoa = 1744)"),
    (RuntimeError, "Object visitation failed (bad symbol table node signature)"),
    (RuntimeError, "Object visitation failed (bad heap free list)"),
    (
        RuntimeError,
        "Object visitation failed (incorrect metadata checksum after all read attempts)",
    ),
    (RuntimeError, "Object visitation failed (message size exceeds buffer end)"),
    (RuntimeError, "Object visitation failed (bad version number for layout message)"),
    (RuntimeError, "Object visitation failed (attempting I/O in temporary file space)"),
    (RuntimeError, "Object visitation failed (message not aligned)"),
    (RuntimeError, "Object visitation failed (actual len exceeds EOA)"),
    (RuntimeError, "Object visitation failed (unknown symbol table entry cache type)"),
    (RuntimeError, "Object visitation failed (unable to offset into local heap data block)"),
    (RuntimeError, "Object visitation failed (address of object past end of allocation)"),
    (RuntimeError, "Object visitation failed (bad coordinate offset)"),
    (RuntimeError, "Object visitation failed (memory allocation failed for on disk image buffer)"),
    (RuntimeError, "Object visitation failed (bad flag combination for message)"),
    (
        RuntimeError,
        (
            "Can't get group's creation property list "
            "(incorrect metadata checksum after all read attempts)"
        ),
    ),
    (RuntimeError, "Error iterating over attributes (wrong version number in dataspace message)"),
    (KeyError, "Unable to synchronously open object (bad heap free list)"),
    (KeyError, "Unable to synchronously open object (bad object header version number)"),
    (
        KeyError,
        "Unable to synchronously open object (incorrect metadata checksum after all read attempts)",
    ),
    (KeyError, "Unable to synchronously open object (message size exceeds buffer end)"),
    (KeyError, "Unable to synchronously open object (bad version number for layout message)"),
    (KeyError, "Unable to synchronously open object (unable to offset into local heap data block)"),
    (KeyError, "Unable to synchronously open object (unknown symbol table entry cache type)"),
    (KeyError, "Unable to synchronously open object (message not aligned)"),
]


@pytest.mark.parametrize(("exc_type", "message"), RECORDED_CORRUPTION)
def test_recorded_corruption_messages(exc_type: type[Exception], message: str) -> None:
    err = translate_hdf5_error(exc_type(message), path="/grp/ds", file_path="/data/f.h5")
    assert type(err) is CorruptFileError
    assert (err.path, err.where) == ("/data/f.h5", "/grp/ds")
    assert str(err) == "'f.h5' is damaged or truncated at '/grp/ds'."


def test_undecodable_name_is_corruption() -> None:
    exc = UnicodeDecodeError("utf-8", b"ab\x8b", 2, 3, "invalid start byte")
    assert type(translate_hdf5_error(exc, path="/", file_path="/d/f.h5")) is CorruptFileError


def test_corruption_without_file_path_has_no_location() -> None:
    err = translate_hdf5_error(OSError("x (truncated file: eof = 1)"), path="/d")
    assert type(err) is CorruptFileError
    assert (err.path, err.where) == ("/d", None)


@pytest.mark.parametrize(
    ("message", "filter_id", "filter_name"),
    [
        (
            "Can't synchronously read data (required filter 'mystery' is not registered)",
            -1,
            "mystery",
        ),
        ("Can't synchronously read data (required filter 32767 is not registered)", 32767, ""),
        ("Can't synchronously read data (filter plugins disabled)", -1, ""),
        (
            (
                "Can't synchronously read data "
                "(can't open directory (/opt/hdf5/lib/plugin). Please verify its existence)"
            ),
            -1,
            "",
        ),
        ("Can't synchronously read data (Requested filter is not available)", -1, ""),
    ],
)
def test_missing_filter_messages(message: str, filter_id: int, filter_name: str) -> None:
    err = translate_hdf5_error(OSError(message), path="/gz", file_path="/d/f.h5")
    assert type(err) is FilterUnavailableError
    assert (err.filter_id, err.filter_name) == (filter_id, filter_name)


def test_generic_fallback_keeps_detail() -> None:
    exc = OSError("Can't synchronously read data (unable to open external raw data file)")
    err = translate_hdf5_error(exc, path="/ext", file_path="/d/f.h5")
    assert type(err) is TinyH5Error
    assert str(err) == "HDF5 could not complete this operation on '/ext'."
    assert err.detail == describe_exception(exc)


def test_messageless_exceptions() -> None:
    assert type(translate_hdf5_error(KeyError(), path="/k")) is ObjectNotFoundError
    assert type(translate_hdf5_error(OSError(), path="/k")) is TinyH5Error
    assert type(translate_hdf5_error(ValueError("Not a location"), path="/k")) is TinyH5Error

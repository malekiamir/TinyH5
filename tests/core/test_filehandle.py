"""FileHandle / LocalH5File / DatasetPool: identity, opening and its fallbacks (with real writer
processes), budget accounting, liveness, refresh and the pool's per-dataset chunk caches.

Nothing here reads dataset values: only shapes, property lists and budget counters are checked.
"""

from __future__ import annotations

import errno
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tinyh5.core import filehandle as fh_mod
from tinyh5.core.budget import BLOCK_CACHE, HDF5_CACHES, MemoryBudget
from tinyh5.core.cost import SOURCE_FILE_OVERHEAD
from tinyh5.core.errors import (
    BudgetExceededError,
    CorruptFileError,
    FileChangedError,
    FileGoneError,
    FileOpenError,
    NotADatasetError,
    NotHDF5Error,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import (
    FILE_OVERHEAD,
    FILE_RDCC_NBYTES,
    FILE_RDCC_NSLOTS,
    FILE_RDCC_W0,
    MAX_OPEN_DATASETS,
    MDC_INITIAL_SIZE,
    MDC_MAX_SIZE,
    NO_RDCC,
    NOTICE_NO_LOCKING,
    NOTICE_SWMR,
    NOTICE_SWMR_NO_LOCKING,
    RDCC_ENTRY_OVERHEAD,
    RDCC_SLOT_BYTES,
    SB_FLAG_SWMR_WRITE,
    SB_FLAG_WRITE,
    VIRTUAL_RDCC,
    DatasetPool,
    FileKey,
    LocalH5File,
    RdccParams,
    hdf5_path,
    open_file,
    rdcc_footprint,
    rdcc_params,
    read_superblock_status,
    virtual_source_files,
)
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import OPEN_FILES_WANTED, GiB, KiB, MiB, is_prime, next_prime

WINDOWS = sys.platform == "win32"
LOCKING_DISABLED = os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE"
needs_posix = pytest.mark.skipif(WINDOWS, reason="Windows cannot delete or replace open files")
needs_locks = pytest.mark.skipif(
    WINDOWS or LOCKING_DISABLED,
    reason="needs HDF5's advisory POSIX file locks (Windows locks are mandatory: not verified)",
)

LOCK_MSG = (
    "Unable to synchronously open file (unable to lock file, errno = 35, error message = "
    "'Resource temporarily unavailable')"
)
FLAG_MSG = (
    "Unable to synchronously open file (file is already open for write (may use <h5clear file> "
    "to clear file consistency flags))"
)
SWMR_FLAG_MSG = "Unable to synchronously open file (file is not already open for SWMR writing)"


# ------------------------------------------------------------------------------- helpers
@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(total=512 * MiB)  # hdf5_caches limit 80,530,636 -> cap 10,066,329


def make_h5(path: Path, *, libver: Any = None, userblock: int | None = None) -> Path:
    with h5py.File(path, "w", libver=libver, userblock_size=userblock) as f:
        f.create_dataset("data", data=np.arange(10, dtype="i8"), maxshape=(None,), chunks=(10,))
        f.create_dataset("contig", data=np.arange(100.0))
        f.create_group("group")
    return path


@pytest.fixture
def h5file(tmp_path: Path) -> Path:
    return make_h5(tmp_path / "plain.h5")


@pytest.fixture
def pool_file(tmp_path: Path) -> Path:
    path = tmp_path / "pool.h5"
    np.arange(6, dtype="<i4").tofile(tmp_path / "ext.raw")
    for i in range(2):
        with h5py.File(tmp_path / f"src{i}.h5", "w") as src:
            src.create_dataset("x", data=np.full((5,), i, "f4"), chunks=(5,))
    layout = h5py.VirtualLayout(shape=(2, 5), dtype="f4")
    for i in range(2):
        layout[i] = h5py.VirtualSource(f"src{i}.h5", "x", shape=(5,))
    with h5py.File(path, "w") as f:
        f.create_dataset("chunked_1m", shape=(1_000_000,), dtype="f8", chunks=(131_072,))
        f.create_dataset("chunked_8m", shape=(4 * 2**20,), dtype="f8", chunks=(2**20,))
        f.create_dataset("big_chunk", shape=(4, 2**22), dtype="f8", chunks=(1, 2**22))  # 32 MiB
        f.create_dataset("contig", data=np.arange(100.0))
        f.create_dataset("null", data=h5py.Empty("f4"))
        f.create_dataset("zero", shape=(0,), maxshape=(None,), dtype="i4", chunks=(1024,))
        f.create_dataset("größe/日本", shape=(10,), dtype="i2", chunks=(5,))
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        h5py.h5d.create(f.id, b"compact", h5py.h5t.NATIVE_INT32, h5py.h5s.create_simple((4,)), dcpl)
        f.create_dataset("ext", shape=(6,), dtype="<i4", external=[("ext.raw", 0, 24)])
        f.create_virtual_dataset("vds", layout, fillvalue=-1)
        for i in range(10):
            f.create_dataset(f"many/d{i}", shape=(1000,), dtype="f4", chunks=(100,))
        f.create_group("grp")
        f["typ"] = np.dtype("i4")
        f["soft"] = h5py.SoftLink("/chunked_1m")
        f["dangling"] = h5py.SoftLink("/nowhere")
        f["ext_link"] = h5py.SoftLink("/ext")
        f.create_dataset("name with spaces", shape=(8,), dtype="u1", chunks=(4,))
        tdcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        tdcpl.set_chunk((3,))
        sid = h5py.h5s.create_simple((6,))
        h5py.h5d.create(f.id, b"time", h5py.h5t.UNIX_D64LE, sid, tdcpl).close()
    return path


def cache_of(dataset: Any) -> tuple[int, int, float]:
    nslots, nbytes, w0 = dataset.id.get_access_plist().get_chunk_cache()
    return int(nslots), int(nbytes), float(w0)


def as_tuple(params: RdccParams | None) -> tuple[int, int, float]:
    assert params is not None
    return params.nslots, params.nbytes, params.w0


def cap_of(budget: MemoryBudget, max_open: int = MAX_OPEN_DATASETS) -> int:
    return budget.limit(HDF5_CACHES) // max_open


def held_by(handle: LocalH5File, *paths: str) -> int:
    """What ``handle`` holds in ``hdf5_caches``: its metadata cache and the named datasets."""
    return handle.metadata_cache_bytes + sum(handle.pool.reserved_bytes(p) for p in paths)


def footprint(handle: LocalH5File, path: str, chunk_bytes: int) -> int:
    """The reservation the pooled chunked dataset at ``path`` should hold."""
    params = handle.rdcc_for(path)
    assert params is not None
    return rdcc_footprint(params, chunk_bytes)


def is_open(handle: LocalH5File) -> bool:
    """Read through a call so mypy does not keep a narrowed property across open()/close()."""
    return handle.is_open


def is_closed(pool: DatasetPool) -> bool:
    return pool.closed


class FakeFile:
    """Stands in for ``h5py.File``: records each call (name and kwargs) and raises the queued
    errors before delegating to the real class, whose files it keeps in ``opened``."""

    def __init__(self, errors: list[Exception]) -> None:
        self.calls: list[dict[str, Any]] = []
        self.names: list[str] = []
        self.opened: list[Any] = []
        self.errors = list(errors)
        self.real = h5py.File

    def __call__(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self.names.append(name)
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        file = self.real(name, *args, **kwargs)
        self.opened.append(file)
        return file

    def modes(self) -> list[tuple[bool, bool]]:
        """``(swmr, locking)`` of each call."""
        return [(c.get("swmr", False), c.get("locking", True)) for c in self.calls]


def lock_error() -> BlockingIOError:
    return BlockingIOError(errno.EAGAIN, LOCK_MSG)


#: Child-script lines defining ``crash()``: the process ends as a crash ends it, without
#: closing its HDF5 files (exit code 0). On Windows ``os._exit`` goes through ``ExitProcess``,
#: which still runs the HDF5 DLL's ``atexit`` handler (``H5_term_library`` closes the file and
#: clears its superblock flags: the CI's Windows runner read flags 0 after such an exit), so
#: the process terminates itself there instead.
CRASH = """
import os, sys

def crash():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)
    os._exit(0)
"""

#: A writer that turns SWMR writing on and crashes: the superblock keeps its SWMR-write flags,
#: so ``open_file`` opens the file in SWMR read mode (test_slicer_m3, test_slicer_fill_runs).
CRASHED_SWMR_WRITER = (
    CRASH
    + """
import h5py
f = h5py.File(sys.argv[1], "a", libver="latest")
f.swmr_mode = True
crash()
"""
)

#: How an SWMR read opens, as ``h5py.File``'s ``(swmr, locking)``: with HDF5's locking, except
#: on Windows, where a reader's lock is mandatory and would fail the writer's appends
#: (``filehandle._attempt_plan``).
SWMR_MODE = (True, not WINDOWS)
SWMR_NOTICE = NOTICE_SWMR_NO_LOCKING if WINDOWS else NOTICE_SWMR

# Child process that holds a file open for writing. Modes: "hold" (plain "a"), "swmr" (libver
# latest + swmr_mode; "append" adds 10 rows to /data), and "*-crash" (crash without closing).
WRITER = (
    CRASH
    + """
import h5py
import numpy as np

path, mode = sys.argv[1], sys.argv[2]
swmr = mode.startswith("swmr")
f = h5py.File(path, "a", libver="latest" if swmr else None)
if swmr:
    f.swmr_mode = True
print("ready", flush=True)
if mode.endswith("crash"):
    crash()
d = f["data"]
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "append":
        n = d.shape[0]
        d.resize((n + 10,))
        d[n:] = np.arange(n, n + 10)
        d.flush()
        f.flush()
        print("appended", d.shape[0], flush=True)
    elif cmd == "quit":
        break
f.close()
print("closed", flush=True)
"""
)


class Writer:
    def __init__(self, path: Path, mode: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", WRITER, str(path), mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line.strip())
        self._lines.put("<eof>")

    def expect(self, prefix: str, timeout: float = 60.0) -> str:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"writer printed nothing within {timeout} s") from None
        if not line.startswith(prefix):
            stderr = ""
            if self.proc.poll() is not None and self.proc.stderr is not None:
                stderr = self.proc.stderr.read()
            raise AssertionError(f"writer printed {line!r}, expected {prefix!r}\n{stderr}")
        return line

    def send(self, command: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(timeout=30)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                stream.close()


@pytest.fixture
def start_writer() -> Iterator[Callable[[Path, str], Writer]]:
    writers: list[Writer] = []

    def start(path: Path, mode: str) -> Writer:
        writer = Writer(path, mode)
        writers.append(writer)
        writer.expect("ready")
        if mode.endswith("crash"):
            assert writer.proc.wait(timeout=60) == 0
        return writer

    yield start
    for writer in writers:
        writer.stop()


# ------------------------------------------------------------------------------- FileKey
def test_filekey_fields_come_from_realpath_and_stat(tmp_path: Path) -> None:
    target = make_h5(tmp_path / "target.h5")
    link = tmp_path / "link.h5"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("cannot create symlinks here")
    key = FileKey.from_path(link)
    st = os.stat(target)
    assert key.path == os.path.realpath(target)
    assert (key.size, key.mtime_ns, key.inode, key.dev) == (
        st.st_size,
        st.st_mtime_ns,
        st.st_ino,
        st.st_dev,
    )
    assert all(type(v) is int for v in (key.size, key.mtime_ns, key.inode, key.dev))
    assert key == FileKey.from_path(target)
    assert hash(key) == hash(FileKey.from_path(target))


def test_filekey_digest_is_16_hex_chars_and_stable(h5file: Path) -> None:
    key = FileKey("/data/x.h5", 10, 20, 30, 40)
    assert key.digest() == "0ebb15ae1684049c"  # the same in every process and on every run
    assert len(key.digest()) == 16
    int(key.digest(), 16)
    assert FileKey.from_path(h5file).digest() == FileKey.from_path(h5file).digest()
    newer = FileKey(key.path, key.size, key.mtime_ns + 1, key.inode, key.dev)
    assert newer.digest() != key.digest()
    huge = FileKey("/x", 2**70, 2**64, 2**63, 2**40)
    assert len(huge.digest()) == 16
    assert FileKey("/d/caf\udce9.h5", 1, 2, 3, 4).digest() != key.digest()  # undecodable bytes


def test_same_file_ignores_size_and_mtime() -> None:
    a = FileKey("/d/x.h5", 1, 2, 3, 4)
    assert a.same_file(FileKey("/d/x.h5", 99, 98, 3, 4))
    assert not a.same_file(FileKey("/d/x.h5", 1, 2, 5, 4))
    assert not a.same_file(FileKey("/d/x.h5", 1, 2, 3, 7))
    assert not a.same_file(FileKey("/d/y.h5", 1, 2, 3, 4))


# ------------------------------------------------------------------------------- hdf5_path
LONG = "C:\\data\\" + "x" * 300 + ".h5"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("C:\\data\\short.h5", "C:\\data\\short.h5"),
        (LONG, "\\\\?\\" + LONG),
        ("C:/data/" + "x" * 300 + ".h5", "\\\\?\\" + LONG),
        ("C:\\data\\sub\\..\\" + "x" * 300 + ".h5", "\\\\?\\" + LONG),
        ("\\\\server\\share\\" + "y" * 300, "\\\\?\\UNC\\server\\share\\" + "y" * 300),
        ("\\\\server\\share\\short.h5", "\\\\server\\share\\short.h5"),
        ("\\\\?\\C:\\" + "z" * 300, "\\\\?\\C:\\" + "z" * 300),
        ("\\\\?\\UNC\\server\\share\\" + "z" * 300, "\\\\?\\UNC\\server\\share\\" + "z" * 300),
        ("\\\\.\\C:\\" + "z" * 300, "\\\\.\\C:\\" + "z" * 300),
        ("relative\\" + "r" * 300, "relative\\" + "r" * 300),
    ],
)
def test_hdf5_path_on_windows(path: str, expected: str) -> None:
    assert hdf5_path(path, platform="win32") == expected


def test_hdf5_path_threshold_and_other_platforms() -> None:
    p259 = "C:\\" + "a" * 256
    assert len(p259) == 259
    assert hdf5_path(p259, platform="win32") == p259
    assert hdf5_path(p259 + "b", platform="win32") == "\\\\?\\" + p259 + "b"
    for platform in ("darwin", "linux"):
        assert hdf5_path(LONG, platform=platform) == LONG
        assert hdf5_path("/" + "a" * 400, platform=platform) == "/" + "a" * 400
    if not WINDOWS:
        assert hdf5_path(LONG) == LONG


def test_hdf5_path_counts_utf16_code_units() -> None:
    # Windows' 260 limit counts UTF-16 units: a character outside the BMP is two of them.
    astral = "C:\\" + "\U0001f4ca" * 129  # 132 code points, 261 UTF-16 units
    assert len(astral) == 132
    assert hdf5_path(astral, platform="win32") == "\\\\?\\" + astral
    below = "C:\\" + "\U0001f4ca" * 128  # 259 units
    assert hdf5_path(below, platform="win32") == below
    bmp = "C:\\" + "日" * 256  # 259 code points and 259 units
    assert hdf5_path(bmp, platform="win32") == bmp
    assert hdf5_path(bmp + "本", platform="win32") == "\\\\?\\" + bmp + "本"
    lone = "C:\\" + "\ud800" * 257  # a lone surrogate in a Windows name counts as one unit
    assert hdf5_path(lone, platform="win32") == "\\\\?\\" + lone
    assert hdf5_path(lone[:-1], platform="win32") == lone[:-1]


@pytest.mark.skipif(not WINDOWS, reason="needs Windows' MAX_PATH handling")
def test_long_paths_open_and_read_on_windows(tmp_path: Path) -> None:
    # A file whose path is beyond MAX_PATH in UTF-16 units, opened and read through the \\?\
    # prefix (sniffing, FileKey, liveness and HDF5 itself).
    deep = str(tmp_path)
    while len(deep.encode("utf-16-le")) // 2 < 300:
        deep = os.path.join(deep, "deep_\U0001f4ca_folder")
    os.makedirs(hdf5_path(deep))
    with h5py.File(Path(hdf5_path(deep)) / "main.h5", "w") as f:
        f.create_dataset("data", data=np.arange(10.0), chunks=(5,))
    budget = MemoryBudget(total=256 * MiB)
    slicer = Slicer(budget)
    with open_file(os.path.join(deep, "main.h5"), budget) as handle:
        assert handle.alive()
        assert not handle.modified()
        with slicer.read(handle, ReadRequest("/data", use_cache=False)) as result:
            np.testing.assert_array_equal(result.array, np.arange(10.0))
    slicer.cache.close()


# ------------------------------------------------------------------------------- rdcc_params
@pytest.mark.parametrize(
    ("chunk", "cap", "nbytes", "bypass"),
    [
        (1 * MiB, 16 * MiB, 4 * MiB, False),
        (64 * KiB, 16 * MiB, 4 * MiB, False),
        (8 * MiB, 20 * MiB, 16 * MiB, False),
        (8 * MiB, 16 * MiB, 8 * MiB, False),  # two chunks and their records exceed the cap
        (32 * MiB, 16 * MiB, 1 * MiB, True),
        (16 * MiB, 16 * MiB, 16 * MiB, False),  # chunk == cap still fits
        (3 * MiB, 4 * MiB, 3 * MiB, False),  # 2 × 3 MiB wanted, one fits in the cap
        (1, 16 * MiB, 39_843, False),  # 39,843 records of 400 B + 100,003 slots fill the cap
        (8, 4 * MiB, 66_552, False),  # 8,319 chunks of 8 B: records and slots fill 98 %
        (32 * MiB, 512 * KiB, 512 * KiB, True),  # bypass cache is min(1 MiB, cap)
        (1 * MiB, 0, 0, True),
        (2**31, 2**33, 2**32, False),  # 2 GiB chunks stay exact
        (2**40, 2**30, 1 * MiB, True),
    ],
)
def test_rdcc_params_table(chunk: int, cap: int, nbytes: int, bypass: bool) -> None:
    params = rdcc_params(chunk, cap)
    assert (params.nbytes, params.bypass, params.w0) == (nbytes, bypass, 0.5)
    assert is_prime(params.nslots)
    assert 521 <= params.nslots <= 100_003
    if not bypass and params.nbytes > chunk:  # more than one chunk: everything fits the cap
        assert rdcc_footprint(params, chunk) <= cap


def test_rdcc_params_one_chunk_above_the_cap() -> None:
    # A chunk above the cap but within max_bytes is cached alone, so it is decoded once per
    # read rather than once per block of the read.
    assert rdcc_params(32 * MiB, 16 * MiB, max_bytes=32 * MiB) == RdccParams(
        521, 32 * MiB, 0.5, bypass=False
    )
    assert rdcc_params(32 * MiB, 16 * MiB, max_bytes=40 * MiB).nbytes == 32 * MiB
    assert rdcc_params(32 * MiB, 16 * MiB, max_bytes=32 * MiB - 1).bypass
    assert rdcc_params(1 * MiB, 16 * MiB, max_bytes=64 * MiB) == rdcc_params(1 * MiB, 16 * MiB)


def test_rdcc_footprint_counts_hdf5_bookkeeping() -> None:
    assert RDCC_ENTRY_OVERHEAD == 400
    assert RDCC_SLOT_BYTES == 8
    params = RdccParams(521, 4 * MiB, 0.5, bypass=False)
    assert rdcc_footprint(params, 1 * MiB) == 4 * MiB + 4 * 400 + 521 * 8
    # HDF5 caches at most one chunk per slot: tiny chunks are bounded by the slots.
    tiny = RdccParams(100_003, 4 * MiB, 0.5, bypass=False)
    assert rdcc_footprint(tiny, 8) == 4 * MiB + 100_003 * 400 + 100_003 * 8
    assert rdcc_footprint(RdccParams(521, 1 * MiB, 0.5, bypass=True), 32 * MiB) == (
        1 * MiB + 521 * 8  # no chunk fits: slots only
    )
    assert rdcc_footprint(NO_RDCC, 1 * MiB) == 0
    assert rdcc_footprint(params, 0) == 0
    assert VIRTUAL_RDCC == NO_RDCC


def test_rdcc_params_slots_and_target() -> None:
    assert rdcc_params(1 * MiB, 16 * MiB).nslots == 521  # 4 chunks -> 400 -> floor 521
    assert rdcc_params(64 * KiB, 16 * MiB).nslots == next_prime(6400) == 6421
    assert rdcc_params(1, 16 * MiB).nslots == 100_003  # ceiling (prime)
    assert rdcc_params(8, 4 * MiB).nslots == 100_003
    assert rdcc_params(32 * MiB, 16 * MiB).nslots == 521
    assert rdcc_params(1 * MiB, 64 * MiB, target_bytes=8 * MiB).nbytes == 16 * MiB
    for bad in ((0, MiB), (MiB, -1)):
        with pytest.raises(ValueError, match="must be"):
            rdcc_params(*bad)
    with pytest.raises(ValueError, match="target_bytes"):
        rdcc_params(MiB, MiB, target_bytes=0)


# ------------------------------------------------------------------------------- superblock
@pytest.mark.parametrize(("libver", "version"), [(None, 0), ("v108", 2), ("latest", 3)])
def test_read_superblock_status(tmp_path: Path, libver: Any, version: int) -> None:
    path = make_h5(tmp_path / "f.h5", libver=libver)
    assert read_superblock_status(path) == (version, 0)


def test_read_superblock_status_short_file(tmp_path: Path) -> None:
    path = tmp_path / "short.h5"
    path.write_bytes(b"\x89HDF\r\n\x1a\n")
    assert read_superblock_status(path) == (None, 0)


# ------------------------------------------------------------------------------- lifecycle
def test_open_and_close_are_idempotent(h5file: Path, budget: MemoryBudget) -> None:
    handle = LocalH5File(h5file, budget)
    assert not is_open(handle)
    with pytest.raises(TinyH5Error, match="has not been opened"):
        _ = handle.key
    handle.open()
    file = handle.h5()
    handle.open()
    assert handle.h5() is file
    assert is_open(handle)
    assert (handle.generation, handle.notice, handle.is_swmr, handle.swmr_capable) == (
        0,
        None,
        False,
        False,
    )
    assert handle.userblock == 0
    handle.close()
    assert not is_open(handle)
    assert handle.generation == 1
    handle.close()
    assert handle.generation == 1
    handle.open()  # a closed handle can be opened again
    assert handle.h5()["data"].shape == (10,)
    handle.close()
    assert handle.generation == 2


def test_context_managers(h5file: Path, budget: MemoryBudget) -> None:
    with LocalH5File(h5file, budget) as handle:
        assert is_open(handle)
        assert handle.h5()["data"].shape == (10,)
    assert not is_open(handle)
    with open_file(h5file, budget, max_open_datasets=3) as opened:
        assert opened.pool.max_open == 3
    assert not is_open(opened)
    with pytest.raises(ValueError, match="max_open_datasets"):
        LocalH5File(h5file, budget, max_open_datasets=0)


def test_properties(h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(h5file.parent)
    handle = open_file(h5file.name, budget)
    try:
        assert handle.path == os.path.abspath(h5file.name)
        assert os.path.isabs(handle.path)
        assert handle.display_name == "plain.h5"
        assert handle.budget is budget
        assert handle.key == FileKey.from_path(h5file)
        assert "plain.h5" in repr(handle)
    finally:
        handle.close()


def test_userblock_file(tmp_path: Path, budget: MemoryBudget) -> None:
    path = make_h5(tmp_path / "ub.h5", userblock=512)
    with open(path, "r+b") as fh:
        fh.write(b"TinyH5 user block text")
    assert read_superblock_status(path, 512) == (0, 0)
    with open_file(path, budget) as handle:
        assert handle.userblock == 512
        assert handle.h5().userblock_size == 512
        assert handle.h5()["data"].shape == (10,)


@pytest.mark.parametrize("name", ["dätä 日本語.h5", "name with spaces.h5", "emoji 🙂 x.h5"])
def test_unicode_and_space_file_names(tmp_path: Path, budget: MemoryBudget, name: str) -> None:
    folder = tmp_path / "dir ü"
    folder.mkdir()
    path = make_h5(folder / name)
    with open_file(path, budget) as handle:
        assert handle.display_name == name
        assert handle.key.path == os.path.realpath(path)
        assert handle.h5()["data"].shape == (10,)
        assert handle.dataset_for_read("data").shape == (10,)


# ------------------------------------------------------------------------------- open errors
@pytest.mark.parametrize(
    ("content", "label"),
    [
        (b"", "empty file"),
        (np.random.default_rng(7).bytes(64 * KiB), "unknown"),
        (b"\x0e\x03\x13\x01" + bytes(1020), "HDF4"),
    ],
)
def test_not_hdf5_inputs(tmp_path: Path, budget: MemoryBudget, content: bytes, label: str) -> None:
    path = tmp_path / "input.h5"
    path.write_bytes(content)
    with pytest.raises(NotHDF5Error) as info:
        open_file(path, budget)
    assert info.value.detected_format == label
    assert budget.used(HDF5_CACHES) == 0


def test_directory_is_not_hdf5(tmp_path: Path, budget: MemoryBudget) -> None:
    folder = tmp_path / "folder.h5"
    folder.mkdir()
    with pytest.raises(NotHDF5Error) as info:
        open_file(folder, budget)
    assert info.value.detected_format == "folder"


def test_named_pipe_is_refused_without_blocking(tmp_path: Path, budget: MemoryBudget) -> None:
    if sys.platform == "win32":
        pytest.skip("named pipes in the file system are a POSIX feature")
    fifo = tmp_path / "pipe.h5"
    os.mkfifo(fifo)
    with pytest.raises(NotHDF5Error) as info:
        open_file(fifo, budget)  # reading a FIFO would block until a writer appears
    assert info.value.detected_format == "special file"
    assert budget.used(HDF5_CACHES) == 0


def test_missing_file(tmp_path: Path, budget: MemoryBudget) -> None:
    with pytest.raises(FileOpenError) as info:
        open_file(tmp_path / "missing.h5", budget)
    assert info.value.errno == errno.ENOENT
    assert str(info.value) == "The file does not exist."
    assert info.value.detail
    assert budget.used(HDF5_CACHES) == 0


def test_path_through_a_file_and_invalid_path(h5file: Path, budget: MemoryBudget) -> None:
    with pytest.raises(FileOpenError) as info:
        open_file(h5file / "child.h5", budget)
    assert info.value.errno == (errno.ENOENT if WINDOWS else errno.ENOTDIR)
    with pytest.raises(FileOpenError, match="path is not valid"):
        open_file(str(h5file.parent / "bad\0name.h5"), budget)


@pytest.mark.skipif(WINDOWS or os.geteuid() == 0, reason="needs POSIX permissions, not root")
def test_permission_denied(h5file: Path, budget: MemoryBudget) -> None:
    h5file.chmod(0)
    try:
        with pytest.raises(FileOpenError) as info:
            open_file(h5file, budget)
    finally:
        h5file.chmod(0o644)
    assert str(info.value) == "Permission denied."
    assert info.value.errno == errno.EACCES
    assert budget.used(HDF5_CACHES) == 0


def test_truncated_file_is_corrupt(tmp_path: Path, budget: MemoryBudget) -> None:
    path = tmp_path / "cut.h5"
    with h5py.File(path, "w") as f:
        for i in range(20):
            f.create_dataset(f"d{i}", data=np.arange(1000.0) + i)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(TinyH5Error) as info:
        open_file(path, budget)
    err = info.value
    assert isinstance(err, CorruptFileError | FileOpenError)
    assert "truncated" in err.detail  # HDF5 2.0: "truncated file: eof = ..., stored_eof = ..."
    assert budget.used(HDF5_CACHES) == 0


# ------------------------------------------------------------------------------- fallbacks
ENOLCK_MSG = (
    "Unable to synchronously open file (unable to lock file, errno = 37, error message = "
    "'No locks available')"
)
ENOSYS_MSG = (
    "Unable to synchronously open file (unable to lock file, errno = 38, error message = "
    "'Function not implemented')"
)


@pytest.mark.parametrize(
    "error",
    [
        lock_error(),
        OSError(errno.ENOLCK, ENOLCK_MSG),  # NFS without a lock daemon
        OSError(errno.ENOSYS, ENOSYS_MSG),  # file system without lock support
        OSError(errno.EWOULDBLOCK, "Unable to synchronously open file (file lock is held)"),
    ],
    ids=["EAGAIN", "ENOLCK", "ENOSYS", "EWOULDBLOCK"],
)
def test_lock_error_retries_without_locking(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    fake = FakeFile([error])
    monkeypatch.setattr(h5py, "File", fake)
    with open_file(h5file, budget) as handle:
        assert fake.modes() == [(False, True), (False, False)]
        assert "locking" not in fake.calls[0]
        assert fake.calls[1]["locking"] is False
        assert "swmr" not in fake.calls[1]
        for call in fake.calls:
            assert call["rdcc_nbytes"] == FILE_RDCC_NBYTES
            assert call["rdcc_nslots"] == FILE_RDCC_NSLOTS
            assert call["rdcc_w0"] == FILE_RDCC_W0
        assert handle.notice == NOTICE_NO_LOCKING
        assert not handle.is_swmr


def plan_on(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    """Open files with the attempt plan of ``platform`` (``"win32"`` or any other)."""
    real = fh_mod._attempt_plan
    monkeypatch.setattr(
        fh_mod, "_attempt_plan", lambda version, flags: real(version, flags, platform)
    )


@pytest.mark.parametrize("platform", ["posix", "win32"])
def test_attempt_plans(platform: str) -> None:
    """SWMR attempts lock first, then not; on Windows they never lock (HDF5's lock is
    mandatory there and would fail the writer's writes)."""
    swmr_locked = (True, platform != "win32")

    def plan(version: int | None, flags: int) -> list[tuple[bool, bool]]:
        return [(a.swmr, a.locking) for a in fh_mod._attempt_plan(version, flags, platform)]

    flagged = [swmr_locked, (True, False), (False, True), (False, False)]
    general = [(False, True), swmr_locked, (False, False), (True, False)]
    assert plan(3, SB_FLAG_WRITE | SB_FLAG_SWMR_WRITE) == list(dict.fromkeys(flagged))
    assert plan(3, 0) == plan(3, SB_FLAG_WRITE) == list(dict.fromkeys(general))
    assert plan(2, SB_FLAG_WRITE | SB_FLAG_SWMR_WRITE) == [(False, True), (False, False)]
    assert plan(0, 0) == plan(None, 0) == [(False, True), (False, False)]


@pytest.mark.parametrize("platform", ["posix", "win32"])
def test_lock_error_on_superblock_v3_tries_swmr_first(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    plan_on(monkeypatch, platform)
    locks = platform != "win32"
    path = make_h5(tmp_path / "v3.h5", libver="latest")
    fake = FakeFile([lock_error()])
    monkeypatch.setattr(h5py, "File", fake)
    with open_file(path, budget) as handle:
        assert fake.modes() == [(False, True), (True, locks)]
        assert fake.calls[1]["swmr"] is True
        assert handle.is_swmr
        assert handle.swmr_capable
        assert handle.locking is locks
        assert handle.notice == (NOTICE_SWMR if locks else NOTICE_SWMR_NO_LOCKING)


@pytest.mark.parametrize("platform", ["posix", "win32"])
def test_persistent_lock_gives_file_open_error(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    plan_on(monkeypatch, platform)
    path = make_h5(tmp_path / "v3.h5", libver="latest")
    if platform == "win32":  # the SWMR attempt does not lock: it meets the write flag
        errors: list[Exception] = [lock_error(), OSError(SWMR_FLAG_MSG), OSError(FLAG_MSG)]
        modes = [(False, True), (True, False), (False, False)]
    else:
        errors = [lock_error(), lock_error(), OSError(FLAG_MSG), OSError(SWMR_FLAG_MSG)]
        modes = [(False, True), (True, True), (False, False), (True, False)]
    fake = FakeFile(errors)
    monkeypatch.setattr(h5py, "File", fake)
    with pytest.raises(FileOpenError) as info:
        open_file(path, budget)
    assert fake.modes() == modes
    err = info.value
    assert err.errno == errno.EAGAIN
    assert "open for writing" in str(err)
    assert "unable to lock file" in err.detail
    assert "SWMR writing" in err.detail
    assert budget.used(HDF5_CACHES) == 0


def test_write_flags_without_lock_suggest_h5clear(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_h5(tmp_path / "v3.h5", libver="latest")
    errors: list[Exception] = [OSError(m) for m in (FLAG_MSG, SWMR_FLAG_MSG) * 2]
    monkeypatch.setattr(h5py, "File", FakeFile(errors))
    with pytest.raises(FileOpenError) as info:
        open_file(path, budget)
    assert info.value.errno is None
    assert "marked as still open for writing" in str(info.value)
    assert "h5clear" in (info.value.hint or "")
    assert budget.used(HDF5_CACHES) == 0


def test_eagain_without_lock_text_is_not_retried(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = "Unable to synchronously open file (resource temporarily unavailable)"
    fake = FakeFile([OSError(errno.EAGAIN, message)])
    monkeypatch.setattr(h5py, "File", fake)
    with pytest.raises(TinyH5Error) as info:
        open_file(h5file, budget)
    assert "resource temporarily unavailable" in info.value.detail
    assert len(fake.calls) == 1
    assert budget.used(HDF5_CACHES) == 0


def test_open_failing_after_hdf5_opened_the_file_releases_everything(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = FakeFile([])
    monkeypatch.setattr(h5py, "File", spy)

    def broken_pool(*args: Any, **kwargs: Any) -> DatasetPool:
        raise RuntimeError("pool construction failed")

    monkeypatch.setattr(fh_mod, "DatasetPool", broken_pool)
    handle = LocalH5File(h5file, budget)
    with pytest.raises(RuntimeError, match="pool construction failed"):
        handle.open()
    assert not is_open(handle)
    assert [bool(f.id.valid) for f in spy.opened] == [False]
    assert budget.used(HDF5_CACHES) == 0
    handle.close()  # nothing was opened: a no-op


def test_open_hands_the_hdf5_path_to_python_and_hdf5(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_hdf5_path(path: str, platform: str = sys.platform) -> str:
        seen.append(path)  # as a Windows long path would be, the name changes but not the file
        return os.path.join(os.path.dirname(path), ".", os.path.basename(path))

    monkeypatch.setattr(fh_mod, "hdf5_path", fake_hdf5_path)
    spy = FakeFile([])
    monkeypatch.setattr(h5py, "File", spy)
    with open_file(h5file, budget) as handle:
        assert spy.names == [os.path.join(str(h5file.parent), ".", h5file.name)]
        assert set(seen) == {handle.path}
        seen.clear()
        assert handle.alive()  # liveness checks stat the same name
        assert not handle.modified()
        assert set(seen) == {handle.path}


def test_first_non_lock_error_is_translated(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = "Unable to synchronously open file (truncated file: eof = 1, stored_eof = 2)"
    fake = FakeFile([OSError(message)])
    monkeypatch.setattr(h5py, "File", fake)
    with pytest.raises(CorruptFileError):
        open_file(h5file, budget)
    assert len(fake.calls) == 1
    assert budget.used(HDF5_CACHES) == 0


def test_other_error_during_fallback_stops_retrying(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = OSError("Unable to synchronously open file (bad object header version number)")
    fake = FakeFile([lock_error(), other])
    monkeypatch.setattr(h5py, "File", fake)
    with pytest.raises(FileOpenError) as info:
        open_file(h5file, budget)
    assert len(fake.calls) == 2
    assert "bad object header" in info.value.detail
    assert budget.used(HDF5_CACHES) == 0


# ------------------------------------------------------------------- real writer processes
@needs_locks
@pytest.mark.parametrize("libver", [None, "v108"])
def test_real_lock_conflict_opens_without_locking(
    tmp_path: Path,
    budget: MemoryBudget,
    start_writer: Callable[[Path, str], Writer],
    monkeypatch: pytest.MonkeyPatch,
    libver: Any,
) -> None:
    path = make_h5(tmp_path / "held.h5", libver=libver)
    start_writer(path, "hold")
    spy = FakeFile([])
    monkeypatch.setattr(h5py, "File", spy)
    with open_file(path, budget) as handle:
        assert spy.modes() == [(False, True), (False, False)]  # the first try hit the lock
        assert len(spy.opened) == 1
        assert handle.notice == NOTICE_NO_LOCKING
        assert not handle.is_swmr
        assert not handle.swmr_capable
        assert handle.h5()["data"].shape == (10,)
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes > 0
    assert budget.used(HDF5_CACHES) == 0


@needs_locks
def test_real_writer_on_superblock_v3_cannot_be_read(
    tmp_path: Path, budget: MemoryBudget, start_writer: Callable[[Path, str], Writer]
) -> None:
    # HDF5 2.0: locked for plain and SWMR opens; without locking the write flag refuses both.
    path = make_h5(tmp_path / "held_v3.h5", libver="latest")
    start_writer(path, "hold")
    assert read_superblock_status(path) == (3, SB_FLAG_WRITE)
    with pytest.raises(FileOpenError) as info:
        open_file(path, budget)
    assert info.value.errno in {errno.EAGAIN, errno.EWOULDBLOCK}
    assert "open for writing" in str(info.value)
    assert "file is already open for write" in info.value.detail
    assert budget.used(HDF5_CACHES) == 0


def test_real_swmr_writer_and_refresh(
    tmp_path: Path,
    budget: MemoryBudget,
    start_writer: Callable[[Path, str], Writer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = make_h5(tmp_path / "live.h5", libver="latest")
    writer = start_writer(path, "swmr")
    assert read_superblock_status(path) == (3, SB_FLAG_WRITE | SB_FLAG_SWMR_WRITE)
    spy = FakeFile([])
    monkeypatch.setattr(h5py, "File", spy)
    guard.reset_read_counts()
    with open_file(path, budget) as handle:
        assert spy.modes() == [SWMR_MODE]  # chosen from the superblock: no failed attempt
        assert handle.is_swmr
        assert handle.swmr_capable
        assert handle.locking is SWMR_MODE[1]
        assert handle.notice == SWMR_NOTICE
        assert handle.h5()["data"].shape == (10,)
        assert handle.dataset_for_read("data").shape == (10,)
        refreshed: list[FileKey] = []
        handle.add_refresh_listener(refreshed.append)
        old_key = handle.key
        writer.send("append")
        assert writer.expect("appended") == "appended 20"
        assert handle.modified()
        # HDF5 keeps serving the object header it cached: the new rows need a refresh.
        assert handle.h5()["data"].shape == (10,)
        assert handle.dataset_for_read("data").shape == (10,)
        handle.refresh()
        assert spy.modes() == [SWMR_MODE, SWMR_MODE]
        assert handle.generation == 1
        assert refreshed == [old_key]
        assert handle.is_swmr
        assert handle.notice == SWMR_NOTICE
        assert handle.h5()["data"].shape == (20,)
        dataset = handle.dataset_for_read("data")
        assert dataset.shape == (20,)
        assert cache_of(dataset) == as_tuple(handle.rdcc_for("data"))
        assert handle.key.same_file(old_key)
        assert not handle.modified()
        assert budget.used(HDF5_CACHES) == held_by(handle, "data")
        assert handle.pool.reserved_bytes("data") == footprint(handle, "data", 80)
    assert budget.used(HDF5_CACHES) == 0
    assert guard.read_counts() == {}


def test_real_swmr_writer_refresh_all_keeps_dataset_access_settings(
    tmp_path: Path, budget: MemoryBudget, start_writer: Callable[[Path, str], Writer]
) -> None:
    path = make_h5(tmp_path / "live.h5", libver="latest")
    writer = start_writer(path, "swmr")
    with open_file(path, budget) as handle:
        pool = handle.pool
        before = pool.get("data")
        cache = cache_of(before)
        prefix = before.id.get_access_plist().get_virtual_prefix()
        assert prefix
        writer.send("append")
        writer.expect("appended 20")
        assert before.shape == (10,)  # stale until refreshed
        pool.refresh_all()
        after = pool.get("data")
        assert after.shape == (20,)
        assert cache_of(after) == cache  # H5Drefresh alone would fall back to the file default
        assert after.id.get_access_plist().get_virtual_prefix() == prefix
        assert pool.paths() == ("/data",)
        assert budget.used(HDF5_CACHES) == held_by(handle, "data")
        assert pool.reserved_bytes("data") == footprint(handle, "data", 80)


def test_crashed_swmr_writer_opens_directly_in_swmr_mode(
    tmp_path: Path,
    budget: MemoryBudget,
    start_writer: Callable[[Path, str], Writer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = make_h5(tmp_path / "crashed_swmr.h5", libver="latest")
    start_writer(path, "swmr-crash")
    assert read_superblock_status(path) == (3, SB_FLAG_WRITE | SB_FLAG_SWMR_WRITE)
    spy = FakeFile([])
    monkeypatch.setattr(h5py, "File", spy)
    with open_file(path, budget) as handle:
        assert spy.modes() == [SWMR_MODE]
        assert handle.is_swmr
        assert handle.notice == SWMR_NOTICE
        assert handle.h5()["data"].shape == (10,)


def test_swmr_flags_are_read_after_a_user_block(
    tmp_path: Path,
    budget: MemoryBudget,
    start_writer: Callable[[Path, str], Writer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = make_h5(tmp_path / "ub_v3.h5", libver="latest", userblock=512)
    assert read_superblock_status(path, 512) == (3, 0)
    start_writer(path, "swmr-crash")
    assert read_superblock_status(path, 512) == (3, SB_FLAG_WRITE | SB_FLAG_SWMR_WRITE)
    spy = FakeFile([])
    monkeypatch.setattr(h5py, "File", spy)
    with open_file(path, budget) as handle:
        assert spy.modes() == [SWMR_MODE]
        assert (handle.userblock, handle.is_swmr, handle.swmr_capable) == (512, True, True)
        assert handle.notice == SWMR_NOTICE
        assert handle.h5()["data"].shape == (10,)


def test_crashed_writer_on_superblock_v3_needs_h5clear(
    tmp_path: Path, budget: MemoryBudget, start_writer: Callable[[Path, str], Writer]
) -> None:
    path = make_h5(tmp_path / "crashed_v3.h5", libver="latest")
    start_writer(path, "hold-crash")
    assert read_superblock_status(path) == (3, SB_FLAG_WRITE)
    with pytest.raises(FileOpenError) as info:
        open_file(path, budget)
    assert info.value.errno is None
    assert "h5clear" in (info.value.hint or "")
    assert "already open for write" in info.value.detail
    assert budget.used(HDF5_CACHES) == 0


@pytest.mark.parametrize(("libver", "status"), [(None, (0, 0)), ("v108", (2, SB_FLAG_WRITE))])
def test_crashed_writer_on_older_superblocks_opens_normally(
    tmp_path: Path,
    budget: MemoryBudget,
    start_writer: Callable[[Path, str], Writer],
    libver: Any,
    status: tuple[int, int],
) -> None:
    path = make_h5(tmp_path / "crashed.h5", libver=libver)
    start_writer(path, "hold-crash")
    assert read_superblock_status(path) == status  # v2 keeps the flag but HDF5 ignores it
    with open_file(path, budget) as handle:
        assert handle.notice is None
        assert not handle.is_swmr
        assert handle.h5()["data"].shape == (10,)


# ------------------------------------------------------------------------------- budget
def test_metadata_cache_lease(h5file: Path, budget: MemoryBudget) -> None:
    assert budget.used(HDF5_CACHES) == 0
    handle = open_file(h5file, budget)
    # HDF5's adaptive cache starts at 2 MiB, far below its 32 MiB maximum: that is reserved.
    assert int(handle.h5().id.get_mdc_size()[0]) == MDC_INITIAL_SIZE
    assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
    assert handle.metadata_cache_bytes == FILE_OVERHEAD + MDC_INITIAL_SIZE
    assert int(handle.h5().id.get_mdc_config().max_size) <= MDC_MAX_SIZE
    handle.close()
    assert handle.metadata_cache_bytes == 0
    assert budget.used(HDF5_CACHES) == 0


def test_metadata_cache_is_capped_at_its_maximum(h5file: Path, budget: MemoryBudget) -> None:
    with open_file(h5file, budget, metadata_cache_max=16 * MiB) as handle:
        assert int(handle.h5().id.get_mdc_config().max_size) == 16 * MiB
        assert budget.used(HDF5_CACHES) == FILE_OVERHEAD + MDC_INITIAL_SIZE


def test_metadata_reservation_follows_the_cache(
    tmp_path: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "wide.h5"
    with h5py.File(path, "w", libver="earliest") as f:
        target = f.create_dataset("d", data=1)
        group = f.create_group("g")
        for i in range(100_000):  # an old-style group: one local heap holds every name
            h5py.h5o.link(target.id, group.id, f"c{i:07d}".encode())
    with open_file(path, budget) as handle:
        start = handle.metadata_cache_bytes
        assert start == FILE_OVERHEAD + MDC_INITIAL_SIZE
        group = handle.h5()["g"]
        assert "c0050000" in group  # loads the 1.6 MB heap: HDF5 grows its cache at once
        del group
        fid = handle.h5().id  # every h5() call measures the cache again
        max_size, _, cur_size, _ = (int(v) for v in fid.get_mdc_size())
        assert max_size > MDC_INITIAL_SIZE  # measured: 6,134,135 bytes
        # Bytes cached above the 2 MiB starting size count twice (section 7.1 of the M2
        # contract: the 44 MiB heap of the 2,000,004-link group raised RSS by 88 MB).
        assert handle.metadata_cache_bytes == (
            FILE_OVERHEAD + max(max_size, cur_size) + max(0, cur_size - MDC_INITIAL_SIZE)
        )
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes > start
        # HDF5 shrinks the cache again when it is little used; so does the reservation, at the
        # next dataset_for_read (or h5) call.
        monkeypatch.setattr(fh_mod, "_metadata_cache_bytes", lambda _fid: start + 1)
        handle.dataset_for_read("d")
        assert handle.metadata_cache_bytes == start + 1
        assert budget.used(HDF5_CACHES) == start + 1 + handle.pool.reserved_bytes("d")
    assert budget.used(HDF5_CACHES) == 0


def test_metadata_measurement_failure_keeps_the_reservation(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_file(h5file, budget) as handle:
        reserved = handle.metadata_cache_bytes

        def broken(fid: Any) -> int:
            raise RuntimeError("get_mdc_size failed")

        monkeypatch.setattr(fh_mod, "_metadata_cache_bytes", broken)
        assert handle.h5()["data"].shape == (10,)
        assert handle.metadata_cache_bytes == reserved == budget.used(HDF5_CACHES)


def test_failing_metadata_cache_cap_does_not_fail_the_open(
    h5file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(fid: Any, max_size: int) -> None:
        raise RuntimeError("set_mdc_config failed")

    monkeypatch.setattr(fh_mod, "_cap_metadata_cache", broken)
    with open_file(h5file, budget) as handle:
        assert handle.h5()["data"].shape == (10,)


def test_forgotten_handle_is_collected_and_returns_its_reservations(
    h5file: Path, budget: MemoryBudget
) -> None:
    listeners = len(budget._listeners)
    handle = open_file(h5file, budget)
    handle.dataset_for_read("data")
    assert budget.used(HDF5_CACHES) > handle.metadata_cache_bytes > 0
    assert len(budget._listeners) == listeners + 1
    ref = weakref.ref(handle)
    del handle
    gc.collect()
    assert ref() is None  # the budget listener does not keep it alive
    assert budget.used(HDF5_CACHES) == 0  # finalized leases are returned on the next call
    budget.set_total(budget.total)  # the next notification unregisters the orphaned listener
    assert len(budget._listeners) == listeners


# ------------------------------------------------------------------------------- pool
def test_pool_dataset_has_its_own_chunk_cache(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        dataset = handle.dataset_for_read("chunked_1m")
        expected = rdcc_params(1 * MiB, cap_of(budget))
        assert expected == RdccParams(521, 4 * MiB, 0.5, bypass=False)
        assert isinstance(dataset, h5py.Dataset)
        assert cache_of(dataset) == as_tuple(expected)
        assert handle.rdcc_for("chunked_1m") == expected
        assert handle.pool.cap == cap_of(budget)
        assert handle.pool.reserved_bytes("chunked_1m") == rdcc_footprint(expected, 1 * MiB)
        assert budget.used(HDF5_CACHES) == held_by(handle, "chunked_1m")
        for alias in ("/chunked_1m", "chunked_1m/", "//chunked_1m", "/./chunked_1m"):
            assert handle.dataset_for_read(alias) is dataset
        assert handle.pool.paths() == ("/chunked_1m",)
        assert "chunked_1m" in handle.pool
        assert 42 not in handle.pool


def test_pool_is_bounded_and_releases_evicted_leases(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget, max_open_datasets=4) as handle:
        pool = handle.pool
        datasets = [pool.get(f"many/d{i}") for i in range(10)]
        assert pool.open_count == len(pool) == 4
        assert pool.paths() == tuple(f"/many/d{i}" for i in range(6, 10))
        assert [bool(d.id.valid) for d in datasets] == [False] * 6 + [True] * 4
        pooled = sum(pool.reserved_bytes(p) for p in pool.paths())
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes + pooled
        assert pooled == 4 * rdcc_footprint(rdcc_params(400, cap_of(budget, 4)), 400)
        pool.get("many/d6")  # promote the oldest, then evict the next oldest
        pool.get("many/d0")
        assert pool.paths() == ("/many/d8", "/many/d9", "/many/d6", "/many/d0")
        pool.close_all()
        assert pool.open_count == 0
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes


def test_pool_layouts_without_a_chunk_cache(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        for name in ("contig", "compact", "null"):
            dataset = handle.dataset_for_read(name)
            assert handle.rdcc_for(name) is None
            assert dataset.id.get_access_plist().get_efile_prefix() == b""
        assert handle.dataset_for_read("null").shape is None
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
        zero = handle.dataset_for_read("zero")
        assert zero.shape == (0,)
        assert handle.rdcc_for("zero") == rdcc_params(4096, cap_of(budget))
        assert handle.rdcc_for("größe/日本") == rdcc_params(10, cap_of(budget))
        assert handle.dataset_for_read("name with spaces").shape == (8,)
        assert handle.rdcc_for("/name with spaces") == rdcc_params(4, cap_of(budget))


def test_pool_chunk_above_the_cap_gets_a_one_chunk_cache(
    pool_file: Path, budget: MemoryBudget
) -> None:
    # 32 MiB chunks: above the per-dataset cap (10 MB) but within hdf5_caches (80.5 MB). A read
    # cutting such a chunk into 2 MiB blocks decodes it once instead of once per block.
    with open_file(pool_file, budget) as handle:
        dataset = handle.dataset_for_read("big_chunk")
        params = handle.rdcc_for("big_chunk")
        assert params == RdccParams(521, 32 * MiB, 0.5, bypass=False)
        assert cache_of(dataset) == (521, 32 * MiB, 0.5)
        assert handle.pool.reserved_bytes("big_chunk") == 32 * MiB + 400 + 521 * 8
        assert budget.used(HDF5_CACHES) == held_by(handle, "big_chunk")


def test_pool_chunk_above_the_account_bypasses_the_cache(pool_file: Path) -> None:
    budget = MemoryBudget(total=128 * MiB)  # hdf5_caches 20 MB < 32 MiB chunks
    with open_file(pool_file, budget) as handle:
        dataset = handle.dataset_for_read("big_chunk")
        assert handle.rdcc_for("big_chunk") == RdccParams(521, 1 * MiB, 0.5, bypass=True)
        assert cache_of(dataset) == (521, 1 * MiB, 0.5)
        assert handle.pool.reserved_bytes("big_chunk") == 1 * MiB + 521 * 8


def test_pool_virtual_dataset(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        dataset = handle.dataset_for_read("vds")
        assert dataset.shape == (2, 5)
        assert handle.rdcc_for("vds") == VIRTUAL_RDCC
        assert VIRTUAL_RDCC.nbytes == 0  # inherited by every source dataset
        prefix = dataset.id.get_access_plist().get_virtual_prefix()
        assert prefix.rstrip(b"/\\").endswith(os.fsencode(pool_file.parent.name))
        assert handle.h5()["vds"].shape == (2, 5)  # no prefix conflict with a default open
        assert "vds" in handle.pool
        # HDF5 keeps each source file a read touches open while the VDS stays pooled.
        assert handle.pool.reserved_bytes("vds") == 2 * SOURCE_FILE_OVERHEAD
        assert budget.used(HDF5_CACHES) == held_by(handle, "vds")
        handle.pool.close_all()
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes


def test_pool_external_storage_gets_origin_prefix(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        dataset = handle.dataset_for_read("ext")
        prefix = dataset.id.get_access_plist().get_efile_prefix()
        assert prefix.rstrip(b"/\\").endswith(os.fsencode(pool_file.parent.name))
        assert handle.rdcc_for("ext") is None
        # HDF5 refuses a second open with another efile prefix, so h5() closes it first.
        assert handle.h5()["ext"].shape == (6,)
        assert "ext" not in handle.pool
        assert not dataset.id.valid
        assert handle.dataset_for_read("ext").shape == (6,)


def test_pool_refuses_external_dataset_open_elsewhere(
    pool_file: Path, budget: MemoryBudget
) -> None:
    with open_file(pool_file, budget) as handle:
        # Kept open with the default dapl, whose efile prefix resolves relative raw-file names
        # against the working directory: sharing that open could read another file's bytes.
        held = handle.h5()["ext"]
        with pytest.raises(TinyH5Error, match="open elsewhere") as info:
            handle.dataset_for_read("ext")
        assert type(info.value) is TinyH5Error  # not ObjectNotFoundError
        assert "prefix does not match" in info.value.detail
        assert "Try again" in (info.value.hint or "")
        assert "ext" not in handle.pool
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
        assert held.shape == (6,)
        held.id.close()
        dataset = handle.dataset_for_read("ext")
        assert dataset.id.get_access_plist().get_efile_prefix() != b""


def test_pool_external_dataset_through_a_soft_link(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        direct = handle.dataset_for_read("ext")
        linked = handle.dataset_for_read("ext_link")  # probed while open with ${ORIGIN}
        prefix = direct.id.get_access_plist().get_efile_prefix()
        assert prefix != b""
        assert linked.id.get_access_plist().get_efile_prefix() == prefix
        assert handle.pool.paths() == ("/ext", "/ext_link")
        assert handle.h5()["ext_link"].shape == (6,)  # h5() closed both prefixed opens first
        assert handle.pool.open_count == 0
        assert not linked.id.valid


def test_pool_dataset_of_a_type_numpy_cannot_hold(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        dataset = handle.dataset_for_read("time")  # HDF5 TIME class
        assert dataset.shape == (6,)
        assert handle.rdcc_for("time") == rdcc_params(3 * 8, cap_of(budget))
        with pytest.raises(TypeError):
            _ = dataset.dtype  # h5py has no dtype for it; the pool never asks


def test_pool_already_open_dataset_keeps_existing_cache(
    pool_file: Path, budget: MemoryBudget
) -> None:
    with open_file(pool_file, budget) as handle:
        held = handle.h5()["chunked_1m"]  # file-level cache: FILE_RDCC_*
        dataset = handle.dataset_for_read("chunked_1m")
        params = handle.rdcc_for("chunked_1m")
        assert params == RdccParams(FILE_RDCC_NSLOTS, FILE_RDCC_NBYTES, FILE_RDCC_W0, False)
        assert cache_of(dataset) == as_tuple(params)
        # The reservation follows the cache HDF5 really has.
        assert handle.pool.reserved_bytes("chunked_1m") == rdcc_footprint(params, 1 * MiB)
        assert budget.used(HDF5_CACHES) == held_by(handle, "chunked_1m")
        assert held.shape == dataset.shape


def test_pool_errors(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        with pytest.raises(NotADatasetError) as info:
            handle.dataset_for_read("grp")
        assert info.value.kind == "group"
        with pytest.raises(NotADatasetError) as info:
            handle.dataset_for_read("/")
        assert info.value.kind == "group"
        with pytest.raises(NotADatasetError) as info:
            handle.dataset_for_read("typ")
        assert info.value.kind == "named datatype"
        for missing in ("missing", "dangling", "grp/nothing"):
            with pytest.raises(ObjectNotFoundError):
                handle.dataset_for_read(missing)
        with pytest.raises(ObjectNotFoundError):
            handle.rdcc_for("missing")
        assert handle.dataset_for_read("soft").shape == (1_000_000,)
        assert handle.pool.paths() == ("/soft",)
        assert handle.pool.reserved_bytes("soft") == footprint(handle, "soft", 1 * MiB)
        assert budget.used(HDF5_CACHES) == held_by(handle, "soft")


def test_pool_reads_no_values(pool_file: Path, budget: MemoryBudget) -> None:
    guard.reset_read_counts()
    with open_file(pool_file, budget, max_open_datasets=3) as handle:
        for name in ("chunked_1m", "contig", "compact", "null", "ext", "vds", "big_chunk"):
            handle.dataset_for_read(name)
            handle.rdcc_for(name)
        handle.pool.refresh_all()
        handle.refresh()
    assert guard.read_counts() == {}


def test_refresh_all_on_a_regular_file(pool_file: Path, budget: MemoryBudget) -> None:
    with open_file(pool_file, budget) as handle:
        pool = handle.pool
        for name in ("chunked_1m", "contig", "vds", "ext"):
            pool.get(name)
        caches = {name: cache_of(pool.get(name)) for name in ("chunked_1m", "vds")}
        used = budget.used(HDF5_CACHES)
        order = pool.paths()
        assert order == ("/contig", "/ext", "/chunked_1m", "/vds")
        pool.refresh_all()
        assert pool.paths() == order
        assert {name: cache_of(pool.get(name)) for name in caches} == caches
        assert pool.get("ext").id.get_access_plist().get_efile_prefix() != b""
        assert budget.used(HDF5_CACHES) == used


def test_refresh_all_drops_datasets_that_fail(
    pool_file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    with open_file(pool_file, budget) as handle:
        pool = handle.pool
        pool.get("chunked_1m")
        pool.get("contig")

        def broken(*args: Any) -> Any:
            raise OSError("Unable to synchronously open dataset (bad object header)")

        monkeypatch.setattr(h5py.h5d, "open", broken)
        pool.refresh_all()
        assert pool.open_count == 0
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes


def test_budget_change_reopens_with_the_new_cap(pool_file: Path) -> None:
    budget = MemoryBudget(total=1 * GiB)  # cap 20,132,659: 8 MiB chunks get 16 MiB
    with open_file(pool_file, budget) as handle:
        pool = handle.pool
        first = pool.get("chunked_8m")
        pool.get("contig")
        assert handle.rdcc_for("chunked_8m") == RdccParams(521, 16 * MiB, 0.5, bypass=False)
        budget.reserve(BLOCK_CACHE, 50 * MiB).release()  # usage changes alone close nothing
        assert pool.get("chunked_8m") is first
        assert pool.open_count == 2
        budget.set_total(256 * MiB)  # cap 5,033,164 < 8 MiB < 40 MB: one chunk
        dataset = pool.get("chunked_8m")
        assert dataset is not first
        assert not first.id.valid
        assert pool.paths() == ("/chunked_8m",)
        assert cache_of(dataset) == (521, 8 * MiB, 0.5)
        limit = budget.limit(HDF5_CACHES)
        assert handle.rdcc_for("chunked_8m") == rdcc_params(
            8 * MiB, cap_of(budget), max_bytes=limit
        )
        assert budget.used(HDF5_CACHES) == held_by(handle, "chunked_8m")
        budget.set_total(256 * MiB)  # same limits: nothing to do
        assert pool.get("chunked_8m") is dataset
        budget.set_total(1 * GiB)
        assert pool.apply_budget_change()
        assert pool.open_count == 0
        assert not pool.apply_budget_change()
        assert cache_of(pool.get("chunked_8m")) == (521, 16 * MiB, 0.5)
    assert budget.used(HDF5_CACHES) == 0


def test_budget_share_change_reopens_with_the_new_cap(pool_file: Path) -> None:
    budget = MemoryBudget(total=1 * GiB)
    with open_file(pool_file, budget) as handle:
        pool = handle.pool
        first = pool.get("chunked_8m")
        assert handle.rdcc_for("chunked_8m") == RdccParams(521, 16 * MiB, 0.5, bypass=False)
        shares = {name: budget.share(name) for name in budget.accounts}
        budget.set_shares({**shares, BLOCK_CACHE: 0.50, HDF5_CACHES: 0.05})  # cap 6,710,886
        dataset = pool.get("chunked_8m")
        assert dataset is not first
        assert not first.id.valid
        limit = budget.limit(HDF5_CACHES)
        assert handle.rdcc_for("chunked_8m") == rdcc_params(
            8 * MiB, cap_of(budget), max_bytes=limit
        )
        assert cache_of(dataset) == (521, 8 * MiB, 0.5)  # above the cap: one chunk
        assert budget.used(HDF5_CACHES) == held_by(handle, "chunked_8m")
    assert budget.used(HDF5_CACHES) == 0


def test_standalone_pool(h5file: Path, budget: MemoryBudget) -> None:
    with open_file(h5file, budget) as handle:
        pool = DatasetPool(handle.h5(), budget, max_open=2)
        assert pool.get("data").shape == (10,)
        assert not is_closed(pool)
        pool.close()
        assert is_closed(pool)
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
        with pytest.raises(TinyH5Error, match="is closed"):
            pool.get("data")
        with pytest.raises(ValueError, match="max_open"):
            DatasetPool(handle.h5(), budget, max_open=0)


# ------------------------------------------------------------------------ budget across files
def make_chunked_files(
    tmp_path: Path, count: int, datasets: int, chunk: tuple[int, ...]
) -> list[Path]:
    paths = []
    for i in range(count):
        path = tmp_path / f"f{i}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("tiny", data=np.arange(10.0))
            for j in range(datasets):
                d = f.create_dataset(f"d{j}", shape=chunk, dtype="f8", chunks=chunk)
                d[(0,) * (len(chunk) - 1) + (slice(0, 4),)] = 1.0
        paths.append(path)
    return paths


def test_many_open_files_leave_room_for_reads(tmp_path: Path) -> None:
    # Each open file used to reserve 32 MiB and each pool up to the whole hdf5_caches limit:
    # nine files exhausted a 256 MiB budget and every read, even of 8 bytes, was refused.
    budget = MemoryBudget(total=256 * MiB)
    limit = budget.limit(HDF5_CACHES)
    slicer = Slicer(budget)
    handles: list[LocalH5File] = []
    try:
        for path in make_chunked_files(tmp_path, 9, 8, (2048, 128)):  # 2 MiB chunks
            handle = open_file(path, budget)
            handles.append(handle)
            for j in range(8):
                request = ReadRequest(f"/d{j}", (0, slice(0, 4)), use_cache=False)
                with slicer.read(handle, request) as result:
                    assert result.array.tolist() == [1.0] * 4
                assert budget.used(HDF5_CACHES) <= limit
                assert budget.snapshot().over_limit == ()
        held = sum(
            h.metadata_cache_bytes + sum(h.pool.reserved_bytes(p) for p in h.pool.paths())
            for h in handles
        )
        assert budget.used(HDF5_CACHES) == held
        # Least recently used caches were closed in earlier files to make room for later ones.
        assert sum(h.pool.open_count for h in handles[:-1]) < 8 * 8
        with slicer.read(handles[0], ReadRequest("/tiny", slice(0, 1), use_cache=False)) as one:
            assert one.array.tolist() == [0.0]
    finally:
        for handle in handles:
            handle.close()
        slicer.cache.close()
    assert budget.used() == 0


def test_room_is_made_by_closing_the_least_recently_used_dataset_in_any_file(
    tmp_path: Path,
) -> None:
    budget = MemoryBudget(total=64 * MiB)  # hdf5_caches 10,066,329; cap 1,258,291
    first_path, second_path = make_chunked_files(tmp_path, 2, 4, (131_072,))  # 1 MiB chunks
    with open_file(first_path, budget) as first, open_file(second_path, budget) as second:
        assert first.pool._lock is second.pool._lock  # one lock for every pool of the budget
        opened = [first.dataset_for_read(f"d{j}") for j in range(4)]
        each = first.pool.reserved_bytes("d0")
        assert each == rdcc_footprint(RdccParams(521, 1 * MiB, 0.5, False), 1 * MiB)
        assert budget.available(HDF5_CACHES) < each  # the next cache needs room
        first.dataset_for_read("d1")  # d0 is now the least recently used
        second.dataset_for_read("d0")
        assert first.pool.paths() == ("/d2", "/d3", "/d1")
        assert not opened[0].id.valid
        assert second.pool.reserved_bytes("d0") == each
        assert budget.used(HDF5_CACHES) <= budget.limit(HDF5_CACHES)
        assert budget.snapshot().over_limit == ()
    assert budget.used(HDF5_CACHES) == 0


def test_cache_shrinks_to_the_room_left(pool_file: Path) -> None:
    budget = MemoryBudget(total=64 * MiB)
    with open_file(pool_file, budget) as handle:
        room = budget.available(HDF5_CACHES)
        blocker = budget.reserve(HDF5_CACHES, room - 2 * MiB)  # held by another component
        dataset = handle.dataset_for_read("chunked_1m")  # wants 1 MiB: fits as is
        assert handle.rdcc_for("chunked_1m") == RdccParams(521, 1 * MiB, 0.5, False)
        handle.pool.close_all()
        blocker.release()
        blocker = budget.reserve(HDF5_CACHES, budget.available(HDF5_CACHES) - 600 * KiB)
        dataset = handle.dataset_for_read("many/d0")  # 400 B chunks: as many as fit
        params = handle.rdcc_for("many/d0")
        assert params is not None
        assert not params.bypass
        assert 0 < handle.pool.reserved_bytes("many/d0") <= 600 * KiB
        assert cache_of(dataset) == as_tuple(params)
        assert handle.dataset_for_read("chunked_1m") is not None  # 1 MiB chunks: no room
        assert handle.rdcc_for("chunked_1m") == NO_RDCC
        assert handle.pool.reserved_bytes("chunked_1m") == 0
        assert budget.snapshot().over_limit == ()
        blocker.release()
    assert budget.used() == 0


def make_vds(tmp_path: Path, sources: int, name: str = "v.h5") -> Path:
    layout = h5py.VirtualLayout(shape=(sources, 3), dtype="f4")
    for i in range(sources):
        source = tmp_path / f"s{i}.h5"
        if not source.exists():
            with h5py.File(source, "w") as f:
                f.create_dataset("x", data=np.full(3, i, "f4"))
        layout[i] = h5py.VirtualSource(source.name, "x", shape=(3,))
    with h5py.File(tmp_path / name, "w") as f:
        f.create_virtual_dataset("v", layout, fillvalue=-1)
    return tmp_path / name


def test_pooled_virtual_dataset_reserves_its_source_files(tmp_path: Path) -> None:
    budget = MemoryBudget(total=64 * MiB)  # hdf5_caches 9.6 MB < 20 × 640 KiB
    with open_file(make_vds(tmp_path, 20), budget) as handle:
        handle.dataset_for_read("v")
        assert handle.pool.reserved_bytes("v") == 20 * SOURCE_FILE_OVERHEAD
        snapshot = budget.snapshot()
        assert snapshot.over_limit == (HDF5_CACHES,)  # borrowed from the total: still within it
        assert budget.used(HDF5_CACHES) == held_by(handle, "v")
        handle.pool.close_all()
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes


def test_virtual_dataset_whose_sources_do_not_fit_is_refused(tmp_path: Path) -> None:
    budget = MemoryBudget(total=16 * MiB)
    with open_file(make_vds(tmp_path, 30), budget) as handle:  # 30 × 640 KiB > 16 MiB
        guard.reset_read_counts()
        with pytest.raises(BudgetExceededError) as info:
            handle.dataset_for_read("v")
        assert info.value.needed == 30 * SOURCE_FILE_OVERHEAD
        assert info.value.hint is not None
        assert "30 source files" in info.value.hint
        assert "v" not in handle.pool
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
        assert guard.read_counts() == {}


def test_virtual_source_files(tmp_path: Path) -> None:
    for k in range(3):
        with h5py.File(tmp_path / f"series_{k}.h5", "w") as f:
            f.create_dataset("data", data=np.full(3, k, "i4"))
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f.create_dataset("x", data=np.zeros(3, "i4"))
    path = tmp_path / "virtual.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_dataset("own", data=np.zeros(3, "i4"))
        layout = h5py.VirtualLayout(shape=(4, 3), dtype="i4")
        layout[0] = h5py.VirtualSource("s.h5", "x", shape=(3,))
        layout[1] = h5py.VirtualSource("s.h5", "x", shape=(3,))  # the same file again
        layout[2] = h5py.VirtualSource(".", "own", shape=(3,))  # its own file: nothing opened
        layout[3] = h5py.VirtualSource("100%%.h5", "x", shape=(3,))  # %% is a percent sign
        f.create_virtual_dataset("mixed", layout)
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        vspace = h5py.h5s.create_simple((0,), (h5py.h5s.UNLIMITED,))
        vspace.select_hyperslab((0,), (h5py.h5s.UNLIMITED,), stride=(3,), block=(3,))
        dcpl.set_virtual(vspace, b"series_%b.h5", b"data", h5py.h5s.create_simple((3,)))
        space = h5py.h5s.create_simple((0,), (h5py.h5s.UNLIMITED,))
        h5py.h5d.create(f.id, b"series", h5py.h5t.STD_I32LE, space, dcpl).close()
    budget = MemoryBudget(total=64 * MiB)
    with open_file(path, budget) as handle:
        assert virtual_source_files(handle.dataset_for_read("mixed").id) == 2
        series = handle.dataset_for_read("series")
        assert series.shape == (9,)  # three files found next to the VDS
        assert virtual_source_files(series.id) == 3
        assert handle.pool.reserved_bytes("series") == 3 * SOURCE_FILE_OVERHEAD


def test_small_chunks_reserve_hdf5_bookkeeping(tmp_path: Path) -> None:
    # 8-byte chunks used to get a 4 MiB cache with 100,003 slots and a 4 MiB reservation, while
    # HDF5 held about 400 B per cached chunk on top (15.6 MiB for 40,000 chunks).
    with h5py.File(tmp_path / "tiny.h5", "w") as f:
        f.create_dataset("t", shape=(40_000,), dtype="f8", chunks=(1,))
    budget = MemoryBudget(total=256 * MiB)
    with open_file(tmp_path / "tiny.h5", budget) as handle:
        params = handle.rdcc_for("t")
        assert params is not None
        held = handle.pool.reserved_bytes("t")
        entries = min(params.nslots, params.nbytes // 8)
        assert held == params.nbytes + entries * RDCC_ENTRY_OVERHEAD + params.nslots * 8
        assert held <= handle.pool.cap
        assert budget.used(HDF5_CACHES) == held_by(handle, "t")


def test_cache_share_does_not_keep_the_budget_alive(h5file: Path) -> None:
    budget = MemoryBudget(total=64 * MiB)
    with open_file(h5file, budget) as handle:
        handle.dataset_for_read("data")
    ref = weakref.ref(budget)
    del budget, handle
    gc.collect()
    assert ref() is None


# ------------------------------------------------------------------------------- refresh
def test_refresh_reopens_the_file(h5file: Path, budget: MemoryBudget) -> None:
    with open_file(h5file, budget) as handle:
        old_file = handle.h5()
        old_pool = handle.pool
        handle.dataset_for_read("data")
        refreshed: list[FileKey] = []
        closed: list[FileKey] = []
        handle.add_refresh_listener(refreshed.append)
        handle.add_close_listener(closed.append)
        old_key = handle.key
        handle.refresh()
        assert handle.generation == 1
        assert refreshed == [old_key]
        assert closed == []
        assert handle.h5() is not old_file
        assert not old_file.id.valid
        assert old_pool.closed
        assert handle.pool.open_count == 0
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
        handle.refresh()
        assert refreshed == [old_key, old_key]
        assert handle.generation == 2


@needs_posix
def test_refresh_follows_a_replaced_file(tmp_path: Path, budget: MemoryBudget) -> None:
    path = make_h5(tmp_path / "a.h5")
    other = tmp_path / "b.h5"
    with h5py.File(other, "w") as f:
        f.create_dataset("only_in_b", data=np.arange(3))
    with open_file(path, budget) as handle:
        old_key = handle.key
        os.replace(other, path)
        assert not handle.alive()
        with pytest.raises(FileGoneError):
            handle.check_alive()
        handle.refresh()
        assert handle.alive()
        assert not handle.key.same_file(old_key)
        assert "only_in_b" in handle.h5()


@needs_posix
def test_failed_refresh_closes_the_handle(h5file: Path, budget: MemoryBudget) -> None:
    junk = h5file.with_name("junk.bin")
    junk.write_bytes(b"not an HDF5 file at all")
    with open_file(h5file, budget) as handle:
        closed: list[FileKey] = []
        handle.add_close_listener(closed.append)
        key = handle.key
        os.replace(junk, h5file)
        with pytest.raises(NotHDF5Error):
            handle.refresh()
        assert not is_open(handle)
        assert closed == [key]
        assert handle.generation == 1
        assert budget.used(HDF5_CACHES) == 0
    assert closed == [key]  # leaving the block closes nothing twice


# ------------------------------------------------------------------------------- liveness
@needs_posix
def test_alive_after_delete(h5file: Path, budget: MemoryBudget) -> None:
    with open_file(h5file, budget) as handle:
        assert handle.alive()
        handle.check_alive()
        os.remove(h5file)
        assert not handle.alive()
        with pytest.raises(FileGoneError):
            handle.check_alive()
        assert handle.modified()
        assert handle.h5()["data"].shape == (10,)  # the open file still works


@needs_posix
def test_alive_follows_the_path_that_was_opened(tmp_path: Path, budget: MemoryBudget) -> None:
    first = make_h5(tmp_path / "first.h5")
    second = make_h5(tmp_path / "second.h5")
    link = tmp_path / "current.h5"
    link.symlink_to(first)
    with open_file(link, budget) as handle:
        assert handle.key.path == os.path.realpath(first)
        assert handle.alive()
        assert not handle.modified()
        link.unlink()
        link.symlink_to(second)  # the same path now names another file
        assert not handle.alive()
        assert handle.modified()
        with pytest.raises(FileGoneError):
            handle.check_alive()
        handle.refresh()
        assert handle.alive()
        assert handle.key.path == os.path.realpath(second)


def test_alive_on_handles_that_never_opened(h5file: Path, budget: MemoryBudget) -> None:
    handle = LocalH5File(h5file, budget)
    assert not handle.alive()
    with pytest.raises(FileGoneError):
        handle.check_alive()


STALE_WRITER = """
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "a", locking=False) as f:
    f.create_dataset("added", data=np.arange(7, dtype="<i8"))
    f["data"].resize((30_000,))
    f.create_dataset("big", data=np.arange(200_000.0), chunks=(1000,))
"""


def test_stale_handle_reports_that_the_file_changed(h5file: Path, budget: MemoryBudget) -> None:
    # Another program writes the file without SWMR while it is open here: HDF5 then follows
    # addresses it read before the change ("len not positive after adjustment for EOA").
    with open_file(h5file, budget) as handle:
        proc = subprocess.run(
            [sys.executable, "-c", STALE_WRITER, str(h5file)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 and WINDOWS:
            pytest.skip(f"Windows refused a second writer on an open file: {proc.stderr[-300:]}")
        assert proc.returncode == 0, proc.stderr
        assert handle.modified()
        with pytest.raises(FileChangedError) as info:
            handle.dataset_for_read("added")
        assert isinstance(info.value, TinyH5Error)
        assert info.value.hint is not None
        assert "Refresh" in info.value.hint
        assert "EOA" in info.value.detail
        handle.refresh()
        assert handle.dataset_for_read("added").shape == (7,)


def test_modified_after_mtime_change_and_append(h5file: Path, budget: MemoryBudget) -> None:
    with open_file(h5file, budget) as handle:
        assert not handle.modified()
        st = os.stat(h5file)
        os.utime(h5file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        assert handle.modified()
        assert handle.alive()
        handle.refresh()
        assert not handle.modified()
        if WINDOWS:
            return  # HDF5 holds a mandatory lock on Windows
        with open(h5file, "ab") as fh:
            fh.write(bytes(16))
        assert handle.modified()
        assert handle.alive()


# ------------------------------------------------------------------------------- listeners
@pytest.mark.allow_logged_errors  # the failing listener is logged on purpose
def test_close_listeners_are_called_once(h5file: Path, budget: MemoryBudget) -> None:
    handle = open_file(h5file, budget)

    def failing(key: FileKey) -> None:
        raise RuntimeError("a failing listener does not stop the others")

    handle.add_close_listener(failing)
    calls: list[FileKey] = []
    handle.add_close_listener(calls.append)
    removed: list[FileKey] = []
    unsubscribe = handle.add_close_listener(removed.append)
    unsubscribe()
    unsubscribe()
    key = handle.key
    handle.close()
    handle.close()
    assert calls == [key]
    assert removed == []


def test_closed_handle_raises(h5file: Path, budget: MemoryBudget) -> None:
    handle = open_file(h5file, budget)
    pool = handle.pool
    handle.close()
    calls: list[Callable[[], object]] = [
        handle.h5,
        lambda: handle.dataset_for_read("data"),
        lambda: handle.rdcc_for("data"),
        handle.refresh,
        lambda: handle.pool,
        lambda: pool.get("data"),
    ]
    for call in calls:
        with pytest.raises(TinyH5Error, match="closed"):
            call()
    assert handle.key == FileKey.from_path(h5file)  # still known after close


REPO_ROOT = Path(__file__).resolve().parents[2]
FD_LIMIT_SCRIPT = r"""
import json, logging, resource, sys
import h5py
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.filehandle import open_file
from tinyh5.core.util import open_file_limit

path = sys.argv[1]
with h5py.File(path, "w") as f:
    f["x"] = [1, 2, 3]
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))  # launchd's default on macOS
logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s", stream=sys.stderr)
report = {"before": open_file_limit()}
budget = MemoryBudget(64 * 2**20)
with open_file(path, budget):
    report["after_open"] = open_file_limit()
resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
with open_file(path, budget):  # once per process
    report["second_open"] = open_file_limit()
report["hard"] = hard if hard != resource.RLIM_INFINITY else None
print(json.dumps(report))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no RLIMIT_NOFILE on Windows")
def test_first_open_raises_the_open_file_limit(tmp_path: Path) -> None:
    """Apps started from Finder get a soft limit of 256 descriptors; open files, external links
    and virtual-dataset sources share it, so the first open raises it, once per process."""
    proc = subprocess.run(
        [sys.executable, "-c", FD_LIMIT_SCRIPT, str(tmp_path / "small.h5")],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    report = json.loads(proc.stdout)
    hard = report["hard"]
    wanted = OPEN_FILES_WANTED if hard is None else min(OPEN_FILES_WANTED, hard)
    assert report["before"] == 256
    assert report["after_open"] == max(256, wanted)
    assert report["second_open"] == 256
    if wanted > 256:
        assert proc.stderr.count("raised the open-file limit from 256") == 1

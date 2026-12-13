"""Storage sizes that ``inspect_node`` may skip (M2 contract 4.1, fact C1), ``storage_size``,
``NodeInfo.chunk_grid`` / ``storage_pending``, ``library_versions`` and
``LocalH5File.locking``."""

from __future__ import annotations

import errno
import importlib
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests import guard
from tests.conftest import FixtureStore
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.errors import BrokenLinkError, NotADatasetError, ObjectNotFoundError
from tinyh5.core.filehandle import NOTICE_NO_LOCKING, LocalH5File, open_file
from tinyh5.core.nodeinfo import (
    STORAGE_SIZE_IO_MAX_CHUNKS,
    Layout,
    NodeInfo,
    NodeKind,
    inspect_node,
    storage_size,
)
from tinyh5.core.util import NOT_INSTALLED, library_versions

BIG_CHUNKS = 400_000
LIMIT = STORAGE_SIZE_IO_MAX_CHUNKS

# Built in a child process, written in slices of 10,000 chunks (147 MB peak RSS, 1.4 s):
# building such files in the test process took it to 1.96 GB (M2 fact C1).
MAKE_CHUNKS = """
import sys
import h5py
import numpy as np

big, limit = int(sys.argv[2]), int(sys.argv[3])
with h5py.File(sys.argv[1], "w", libver="earliest") as f:  # v1 B-tree chunk index
    d = f.create_dataset("big", shape=(big,), chunks=(1,), dtype="u1")
    ones = np.ones(10_000, "u1")
    for i in range(0, big, 10_000):
        d[i : i + 10_000] = ones[: min(10_000, big - i)]
    f["big_link"] = h5py.SoftLink("/big")
    sparse = f.create_dataset(
        "sparse_gz", shape=(100_000,), chunks=(1,), dtype="<f8", compression="gzip"
    )
    sparse[:10] = np.arange(10.0)
    f.create_dataset("at_limit", shape=(limit,), chunks=(1,), dtype="u1")
    f.create_dataset("over_limit", shape=(limit + 1,), chunks=(1,), dtype="u1")
    f.create_dataset("grid2d", data=np.ones((10, 7), "u1"), chunks=(3, 4))
    f.create_dataset("empty_ext", shape=(0,), maxshape=(None,), chunks=(10,), dtype="u1")
    f.create_dataset("contig", data=np.arange(100))
    f.create_dataset("scalar", data=1.5)
    f.create_dataset("null", data=h5py.Empty("f4"))
    f.create_group("group")
    f["dangling"] = h5py.SoftLink("/nowhere")
"""


@pytest.fixture(scope="session")
def chunks_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("chunks") / "many_chunks.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_CHUNKS, str(path), str(BIG_CHUNKS), str(LIMIT)],
        check=True,
        timeout=240,
    )
    return path


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * 1024 * 1024)


@pytest.fixture
def chunks(chunks_file: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with open_file(chunks_file, budget) as handle:
        yield handle


# ----------------------------------------------------------------------- pending storage
def test_many_chunks_are_left_pending(chunks: LocalH5File) -> None:
    guard.reset_read_counts()
    pending = inspect_node(chunks, "/big", storage_size_max_chunks=LIMIT)
    assert pending.layout is Layout.CHUNKED
    assert pending.chunk_grid == BIG_CHUNKS
    assert pending.storage_pending
    assert pending.storage_bytes == 0
    assert pending.compression_ratio is None
    full = inspect_node(chunks, "/big")  # M1 behaviour: always sized
    assert (full.chunk_grid, full.storage_pending) == (BIG_CHUNKS, False)
    assert full.storage_bytes == BIG_CHUNKS  # one byte per chunk
    assert storage_size(chunks, "/big") == full.storage_bytes
    assert guard.read_counts() == {}


def test_limit_is_inclusive(chunks: LocalH5File) -> None:
    at = inspect_node(chunks, "/at_limit", storage_size_max_chunks=LIMIT)
    assert (at.chunk_grid, at.storage_pending, at.storage_bytes) == (LIMIT, False, 0)
    over = inspect_node(chunks, "/over_limit", storage_size_max_chunks=LIMIT)
    assert (over.chunk_grid, over.storage_pending) == (LIMIT + 1, True)
    assert storage_size(chunks, "/over_limit") == 0  # no chunk was ever written


def test_compression_ratio_waits_for_the_size(chunks: LocalH5File) -> None:
    pending = inspect_node(chunks, "/sparse_gz", storage_size_max_chunks=LIMIT)
    assert pending.filters
    assert pending.storage_pending
    assert pending.compression_ratio is None
    sized = inspect_node(chunks, "/sparse_gz", storage_size_max_chunks=100_000)
    assert not sized.storage_pending
    assert sized.storage_bytes == storage_size(chunks, "/sparse_gz") > 0
    assert sized.compression_ratio == sized.logical_bytes / sized.storage_bytes


@pytest.mark.parametrize(
    ("path", "grid"),
    [
        ("/grid2d", 4 * 2),  # ceil(10/3) x ceil(7/4)
        ("/empty_ext", 0),
        ("/contig", None),
        ("/scalar", None),
        ("/null", None),
    ],
)
def test_chunk_grid(chunks: LocalH5File, path: str, grid: int | None) -> None:
    info = inspect_node(chunks, path, storage_size_max_chunks=0)
    assert info.chunk_grid == grid
    assert info.storage_pending == (grid is not None and grid > 0)
    if not info.storage_pending:
        assert info.storage_bytes == storage_size(chunks, path)


def test_resolved_link_and_unresolved_records(chunks: LocalH5File) -> None:
    via_link = inspect_node(chunks, "/big_link", storage_size_max_chunks=LIMIT)
    assert via_link.link is not None
    assert (via_link.chunk_grid, via_link.storage_pending) == (BIG_CHUNKS, True)
    assert storage_size(chunks, "/big_link") == BIG_CHUNKS
    unresolved = inspect_node(chunks, "/big_link", resolve_links=False)
    assert (unresolved.chunk_grid, unresolved.storage_pending) == (None, False)
    group = inspect_node(chunks, "/group", storage_size_max_chunks=0)
    assert (group.chunk_grid, group.storage_pending) == (None, False)


def test_storage_size_errors(chunks: LocalH5File) -> None:
    with pytest.raises(NotADatasetError):
        storage_size(chunks, "/group")
    with pytest.raises(ObjectNotFoundError):
        storage_size(chunks, "/missing")
    with pytest.raises(BrokenLinkError):
        storage_size(chunks, "/dangling")
    with pytest.raises(ValueError, match="storage_size_max_chunks"):
        inspect_node(chunks, "/big", storage_size_max_chunks=-1)


def test_new_fields_keep_m1_constructions_valid() -> None:
    info = NodeInfo("/x", "x", NodeKind.GROUP)
    assert (info.chunk_grid, info.storage_pending) == (None, False)


def test_zoo_storage_sizes_match_m1(fixtures: FixtureStore, budget: MemoryBudget) -> None:
    objects: dict[str, dict[str, Any]] = fixtures.info("zoo")["objects"]
    datasets = [path for path, entry in objects.items() if entry["kind"] == "dataset"]
    assert len(datasets) >= 50
    with open_file(fixtures.path("zoo", "zoo.h5"), budget) as zoo:
        for path in datasets:
            full = inspect_node(zoo, path)
            limited = inspect_node(zoo, path, storage_size_max_chunks=LIMIT)
            assert storage_size(zoo, path) == full.storage_bytes, path
            assert not limited.storage_pending, path  # no zoo dataset has 25,000 chunks
            assert limited.storage_bytes == full.storage_bytes, path
            assert limited.chunk_grid == full.chunk_grid, path
            assert (full.chunk_grid is not None) == (full.layout is Layout.CHUNKED), path


# ------------------------------------------------------------------------------ versions
def test_library_versions() -> None:
    versions = library_versions()
    assert list(versions) == ["python", "numpy", "h5py", "hdf5", "hdf5plugin", "platform"]
    assert versions["python"] == ".".join(str(v) for v in sys.version_info[:3])
    assert versions["numpy"] == np.__version__
    assert versions["h5py"] == h5py.version.version
    assert versions["hdf5"] == h5py.version.hdf5_version
    assert versions["hdf5plugin"] == importlib.import_module("hdf5plugin").version
    assert all(versions.values())


def test_library_versions_without_hdf5plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def without_plugin(name: str, package: str | None = None) -> Any:
        if name == "hdf5plugin":
            raise ImportError("No module named 'hdf5plugin'")
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", without_plugin)
    assert library_versions()["hdf5plugin"] == NOT_INSTALLED == "not installed"


# ------------------------------------------------------------------------------- locking
@pytest.fixture
def small_file(tmp_path: Path) -> Path:
    path = tmp_path / "small.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.arange(10))
    return path


def test_locking_after_a_normal_open(small_file: Path, budget: MemoryBudget) -> None:
    handle = LocalH5File(small_file, budget)
    assert handle.locking  # before the first open
    with handle:
        assert handle.locking
        assert handle.notice is None


def test_locking_false_after_a_lock_retry(
    small_file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = h5py.File
    calls: list[dict[str, Any]] = []

    def locked_once(name: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            raise BlockingIOError(errno.EAGAIN, "Unable to synchronously open file (unable to lock")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", locked_once)
    with open_file(small_file, budget) as handle:
        assert calls[1]["locking"] is False
        assert not handle.locking
        assert handle.notice == NOTICE_NO_LOCKING


def state_of(handle: LocalH5File) -> tuple[bool, str | None]:
    """Read through a call so mypy does not keep properties narrowed across refresh()."""
    return handle.locking, handle.notice


HOLD = """
import sys
import h5py

f = h5py.File(sys.argv[1], "a")
print("ready", flush=True)
sys.stdin.readline()
f.close()
"""


@pytest.mark.skipif(
    sys.platform == "win32" or os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE",
    reason="needs HDF5's advisory POSIX file locks",
)
def test_locking_false_while_a_writer_holds_the_file(
    small_file: Path, budget: MemoryBudget
) -> None:
    writer = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(small_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert writer.stdout is not None
        assert writer.stdout.readline().strip() == "ready"
        handle = open_file(small_file, budget)
        try:
            assert not handle.locking
            assert handle.notice == NOTICE_NO_LOCKING
            assert writer.stdin is not None
            writer.stdin.write("quit\n")
            writer.stdin.flush()
            assert writer.wait(timeout=60) == 0
            handle.refresh()  # the lock is gone: the reopen uses locking again
            assert state_of(handle) == (True, None)
        finally:
            handle.close()
    finally:
        if writer.poll() is None:
            writer.kill()
            writer.wait(timeout=30)
        for stream in (writer.stdin, writer.stdout):
            if stream is not None:
                stream.close()

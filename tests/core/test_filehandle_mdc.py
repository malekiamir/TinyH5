"""Metadata-cache control of ``LocalH5File`` (M2 contract 4.1 and 7.1): the configured cap
applied at open and refresh, ``metadata_cache_status``, ``raise_metadata_cache`` (clamped,
never lowering, kept across refresh), the reservation formula that counts the bytes cached
above the 2 MiB starting size twice, and the worker handles' slack."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tinyh5.core import filehandle as fh_mod
from tinyh5.core.budget import HDF5_CACHES, MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import (
    FILE_OVERHEAD,
    MDC_CEILING,
    MDC_HEADROOM,
    MDC_INITIAL_SIZE,
    MDC_MAX_SIZE,
    WORKER_MDC_MAX,
    WORKER_MDC_SLACK,
    LocalH5File,
    MdcStatus,
    open_file,
)
from tinyh5.core.nodeinfo import child_entries
from tinyh5.core.util import KiB, MiB, ceil_div

#: Links of the synthetic old-style group: its local heap (measured 11.5 MB of cached
#: metadata after the first page) does not fit a 4 MiB cap.
HEAP_LINKS = 400_000

# Built in a child process (82 MB RSS, 0.8 s), so the test process never holds the writer's
# metadata.
MAKE_HEAP_GROUP = """
import sys
import h5py
from h5py import h5o

with h5py.File(sys.argv[1], "w", libver="earliest") as f:
    target = f.create_dataset("d", data=1)
    group = f.create_group("g")
    for i in range(int(sys.argv[2])):
        h5o.link(target.id, group.id, b"c%07d" % i)
"""


@pytest.fixture(scope="session")
def heap_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An old-style group of :data:`HEAP_LINKS` links (one local heap holds every name)."""
    path = tmp_path_factory.mktemp("mdc") / "heap.h5"
    subprocess.run(
        [sys.executable, "-c", MAKE_HEAP_GROUP, str(path), str(HEAP_LINKS)],
        check=True,
        timeout=240,
    )
    return path


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


@pytest.fixture
def small_file(tmp_path: Path) -> Path:
    path = tmp_path / "small.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.arange(10))
        f.create_group("g")
    return path


def config_of(handle: LocalH5File) -> tuple[int, int, int]:
    config = handle.h5().id.get_mdc_config()
    return int(config.max_size), int(config.min_size), int(config.initial_size)


def expected_reservation(status: MdcStatus, slack: int = 0) -> int:
    """Section 7.1 of the M2 contract."""
    return (
        FILE_OVERHEAD
        + max(status.max_size, status.cur_size)
        + max(0, status.cur_size - MDC_INITIAL_SIZE)
        + slack
    )


def round_up(n: int, step: int) -> int:
    return ceil_div(n, step) * step


# ------------------------------------------------------------------------------ status
def test_metadata_cache_status(small_file: Path, budget: MemoryBudget) -> None:
    with open_file(small_file, budget) as handle:
        status = handle.metadata_cache_status()
        assert isinstance(status, MdcStatus)
        max_size, min_clean, cur_size, entries = (int(v) for v in handle.h5().id.get_mdc_size())
        assert status == MdcStatus(max_size, min_clean, cur_size, entries, MDC_MAX_SIZE)
        assert status.max_size == MDC_INITIAL_SIZE
        assert 0 < status.cur_size <= MDC_INITIAL_SIZE
        assert status.entries > 0


def test_metadata_cache_status_needs_an_open_file(small_file: Path, budget: MemoryBudget) -> None:
    handle = LocalH5File(small_file, budget)
    with pytest.raises(TinyH5Error, match="closed"):
        handle.metadata_cache_status()
    handle.open()
    handle.close()
    with pytest.raises(TinyH5Error, match="closed"):
        handle.metadata_cache_status()
    with pytest.raises(TinyH5Error, match="closed"):
        handle.raise_metadata_cache(64 * MiB)


# ------------------------------------------------------------------- configured maximum
def test_default_cap_is_hdf5s_own(small_file: Path, budget: MemoryBudget) -> None:
    with open_file(small_file, budget) as handle:
        assert config_of(handle) == (MDC_MAX_SIZE, 1 * MiB, MDC_INITIAL_SIZE)
        assert handle.metadata_cache_bytes == FILE_OVERHEAD + MDC_INITIAL_SIZE


def test_worker_cap_is_applied_at_open(small_file: Path, budget: MemoryBudget) -> None:
    with open_file(
        small_file, budget, metadata_cache_max=WORKER_MDC_MAX, metadata_slack=WORKER_MDC_SLACK
    ) as handle:
        assert config_of(handle)[0] == WORKER_MDC_MAX == 4 * MiB
        status = handle.metadata_cache_status()
        assert status.configured_max == WORKER_MDC_MAX
        assert handle.metadata_cache_bytes == expected_reservation(status, WORKER_MDC_SLACK)
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
    assert budget.used(HDF5_CACHES) == 0


def test_a_cap_below_the_starting_size_lowers_minimum_and_start(
    small_file: Path, budget: MemoryBudget
) -> None:
    with open_file(small_file, budget, metadata_cache_max=64 * KiB) as handle:
        assert config_of(handle) == (64 * KiB, 64 * KiB, 64 * KiB)
        status = handle.metadata_cache_status()
        assert status.max_size <= 64 * KiB
        assert handle.metadata_cache_bytes == expected_reservation(status)
        assert handle.h5()["data"].shape == (10,)


@pytest.mark.parametrize("cap", [0, 1023, MDC_CEILING + 1])
def test_cap_outside_what_hdf5_accepts_is_refused(
    small_file: Path, budget: MemoryBudget, cap: int
) -> None:
    with pytest.raises(ValueError, match="metadata_cache_max"):
        LocalH5File(small_file, budget, metadata_cache_max=cap)
    LocalH5File(small_file, budget, metadata_cache_max=1 * KiB)  # the bounds themselves work
    LocalH5File(small_file, budget, metadata_cache_max=MDC_CEILING)


def test_negative_slack_is_refused(small_file: Path, budget: MemoryBudget) -> None:
    with pytest.raises(ValueError, match="metadata_slack"):
        LocalH5File(small_file, budget, metadata_slack=-1)


class _Config:
    def __init__(self, max_size: int, min_size: int, initial_size: int) -> None:
        self.max_size = max_size
        self.min_size = min_size
        self.initial_size = initial_size


class _FakeFid:
    """Records ``set_mdc_config`` calls (h5py's FileID cannot be monkeypatched)."""

    def __init__(self, config: _Config) -> None:
        self.config = config
        self.applied: list[tuple[int, int, int]] = []

    def get_mdc_config(self) -> _Config:
        return _Config(self.config.max_size, self.config.min_size, self.config.initial_size)

    def set_mdc_config(self, config: _Config) -> None:
        self.applied.append((config.max_size, config.min_size, config.initial_size))
        self.config = config


def test_cap_helper_sets_only_a_different_maximum() -> None:
    # Every set_mdc_config restarts HDF5's resize epoch: none when the maximum already fits.
    fid: Any = _FakeFid(_Config(MDC_MAX_SIZE, 1 * MiB, MDC_INITIAL_SIZE))
    fh_mod._cap_metadata_cache(fid, MDC_MAX_SIZE)
    assert fid.applied == []
    fh_mod._cap_metadata_cache(fid, 48 * MiB)  # raises
    assert fid.applied == [(48 * MiB, 1 * MiB, MDC_INITIAL_SIZE)]
    fh_mod._cap_metadata_cache(fid, 512 * KiB)  # lowers, minimum and start included
    assert fid.applied[-1] == (512 * KiB, 512 * KiB, 512 * KiB)


def test_opening_and_paging_zoo_never_reconfigure_the_cache(
    fixtures: FixtureStore, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = fh_mod._cap_metadata_cache

    def spy(fid: Any, max_size: int) -> None:
        before = int(fid.get_mdc_config().max_size)
        real(fid, max_size)
        if int(fid.get_mdc_config().max_size) != before:
            calls.append(max_size)

    monkeypatch.setattr(fh_mod, "_cap_metadata_cache", spy)
    with open_file(fixtures.path("zoo", "zoo.h5"), budget) as handle:
        for group in ("/", "/groups/dense_5000", "/links", "/cycle"):
            start = 0
            while not (page := child_entries(handle, group, start, 1_000)).exhausted:
                start += len(page.names)
        handle.metadata_cache_status()
        handle.refresh()
    assert calls == []


# ------------------------------------------------------------------------------- raising
def test_raise_clamps_and_never_lowers(small_file: Path, budget: MemoryBudget) -> None:
    with open_file(small_file, budget, metadata_cache_max=WORKER_MDC_MAX) as handle:
        _, min_size, initial = config_of(handle)
        assert handle.raise_metadata_cache(1 * MiB) == WORKER_MDC_MAX  # below the configured cap
        assert config_of(handle)[0] == WORKER_MDC_MAX
        assert handle.raise_metadata_cache(48 * MiB) == 48 * MiB
        assert config_of(handle) == (48 * MiB, min_size, initial)  # only the maximum moved
        assert handle.metadata_cache_status().configured_max == 48 * MiB
        assert handle.raise_metadata_cache(40 * MiB) == 48 * MiB  # never lowers
        assert handle.raise_metadata_cache(10 * MDC_CEILING) == MDC_CEILING
        assert config_of(handle)[0] == MDC_CEILING == 128 * MiB
        assert handle.raise_metadata_cache(-1) == MDC_CEILING


def test_raised_cap_survives_refresh_but_not_close(small_file: Path, budget: MemoryBudget) -> None:
    handle = open_file(small_file, budget)
    try:
        assert handle.raise_metadata_cache(64 * MiB) == 64 * MiB
        handle.refresh()
        assert config_of(handle)[0] == 64 * MiB
        assert handle.metadata_cache_status().configured_max == 64 * MiB
        handle.close()
        handle.open()
        assert config_of(handle)[0] == MDC_MAX_SIZE
        assert handle.metadata_cache_status().configured_max == MDC_MAX_SIZE
    finally:
        handle.close()


def test_raise_refused_by_hdf5_keeps_the_cap(
    small_file: Path, budget: MemoryBudget, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fh_mod, "MDC_CEILING", MDC_CEILING + 1)  # HDF5 2.0 refuses this
    with open_file(small_file, budget) as handle:
        reserved = handle.metadata_cache_bytes
        with pytest.raises(TinyH5Error):
            handle.raise_metadata_cache(MDC_CEILING + 1)
        assert config_of(handle)[0] == MDC_MAX_SIZE
        assert handle.metadata_cache_status().configured_max == MDC_MAX_SIZE
        assert handle.metadata_cache_bytes == reserved == budget.used(HDF5_CACHES)


# ----------------------------------------------------------------------------- accounting
@pytest.fixture
def heap_handle(heap_file: Path, budget: MemoryBudget) -> Iterator[LocalH5File]:
    with open_file(heap_file, budget, metadata_cache_max=WORKER_MDC_MAX) as handle:
        yield handle
    assert budget.used(HDF5_CACHES) == 0


def test_reservation_counts_large_entries_twice(
    heap_handle: LocalH5File, budget: MemoryBudget
) -> None:
    small = heap_handle.metadata_cache_status()
    assert small.cur_size <= MDC_INITIAL_SIZE
    assert heap_handle.metadata_cache_bytes == FILE_OVERHEAD + MDC_INITIAL_SIZE
    page = child_entries(heap_handle, "/g", 0, 1_000)  # loads the local heap
    assert page.names[0] == "c0000000"
    status = heap_handle.metadata_cache_status()  # measures the reservation again
    # The heap does not fit the configured 4 MiB: what IoContext.tune_metadata looks for.
    assert status.cur_size > status.configured_max == WORKER_MDC_MAX
    extra = status.cur_size - MDC_INITIAL_SIZE
    assert extra > 0
    assert heap_handle.metadata_cache_bytes == (
        FILE_OVERHEAD + max(status.max_size, status.cur_size) + extra
    )
    assert budget.used(HDF5_CACHES) == heap_handle.metadata_cache_bytes


def test_raising_for_an_oversize_entry_resyncs_the_reservation(
    heap_handle: LocalH5File, budget: MemoryBudget
) -> None:
    child_entries(heap_handle, "/g", 0, 1_000)
    status = heap_handle.metadata_cache_status()
    target = round_up(status.cur_size + MDC_HEADROOM, 4 * MiB)  # the services' rule (7.1)
    assert target > WORKER_MDC_MAX
    assert heap_handle.raise_metadata_cache(target) == target
    raised = heap_handle.metadata_cache_status()
    assert raised.configured_max == target
    assert raised.cur_size <= target  # the heap fits now
    assert heap_handle.metadata_cache_bytes == expected_reservation(raised)
    assert budget.used(HDF5_CACHES) == heap_handle.metadata_cache_bytes
    # Later pages and lookups keep the heap cached.
    last = child_entries(heap_handle, "/g", HEAP_LINKS - 1, 1_000)
    assert (last.names, last.exhausted) == ([f"c{HEAP_LINKS - 1:07d}"], True)
    heap_handle.refresh()
    assert config_of(heap_handle)[0] == target


def test_slack_is_reserved_on_top_of_the_cache(heap_file: Path, budget: MemoryBudget) -> None:
    with open_file(
        heap_file, budget, metadata_cache_max=WORKER_MDC_MAX, metadata_slack=WORKER_MDC_SLACK
    ) as handle:
        assert handle.metadata_cache_bytes == (FILE_OVERHEAD + MDC_INITIAL_SIZE + WORKER_MDC_SLACK)
        child_entries(handle, "/g", 0, 1_000)
        status = handle.metadata_cache_status()
        assert handle.metadata_cache_bytes == expected_reservation(status, WORKER_MDC_SLACK)
        assert budget.used(HDF5_CACHES) == handle.metadata_cache_bytes
    assert budget.used(HDF5_CACHES) == 0


def test_reservation_growth_keeps_one_lease(heap_handle: LocalH5File, budget: MemoryBudget) -> None:
    """The reservation grows in place (``BudgetLease.grow``), not by release and reserve,
    which another thread could slip in between."""
    lease = heap_handle._mdc_lease
    assert lease is not None
    child_entries(heap_handle, "/g", 0, 1_000)
    heap_handle.metadata_cache_status()
    assert heap_handle._mdc_lease is lease
    assert lease.nbytes == heap_handle.metadata_cache_bytes > FILE_OVERHEAD + MDC_INITIAL_SIZE
    assert budget.used(HDF5_CACHES) == lease.nbytes

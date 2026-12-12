"""``services.page_cost.PageRouter``: the I/O-thread offset limits (78,947 links for
name-indexed groups, 300,000 for creation-order-indexed ones at 15 ms), the first page always
on the I/O thread, slow-group marking and the ``max_hold_ms=0`` test mode."""

from __future__ import annotations

import pytest

from tinyh5.services.page_cost import (
    ATTR_IO_MAX_BYTES,
    IO_MAX_HOLD_MS,
    PAGE_SIZE,
    RATE_CRT_INDEX_US,
    RATE_NAME_INDEX_US,
    SLOW_PAGE_MS,
    WORKER_PAGE_SIZE,
    PageRouter,
)

NAME_LIMIT = 78_947
CRT_LIMIT = 300_000


def test_constants_match_the_measurements() -> None:
    assert IO_MAX_HOLD_MS == 15.0
    assert RATE_NAME_INDEX_US == 0.19
    assert RATE_CRT_INDEX_US == 0.05
    assert SLOW_PAGE_MS == 40.0
    assert PAGE_SIZE == 1_000
    assert WORKER_PAGE_SIZE == 10_000
    assert ATTR_IO_MAX_BYTES == 16 * 1024 * 1024


@pytest.mark.parametrize(
    ("index_type", "limit"),
    [
        ("name", NAME_LIMIT),
        (None, NAME_LIMIT),
        ("unknown", NAME_LIMIT),
        ("creation_order", CRT_LIMIT),
    ],
)
def test_io_offset_limits(index_type: str | None, limit: int) -> None:
    router = PageRouter()
    assert router.io_offset_limit(index_type) == limit
    assert router.place(1, "/g", limit, index_type) == "io"
    assert router.place(1, "/g", limit + 1, index_type) == "worker"
    assert router.place(1, "/g", 1_000, index_type) == "io"
    assert router.place(1, "/g", 2_000_000, index_type) == "worker"


@pytest.mark.parametrize("max_hold_ms", [IO_MAX_HOLD_MS, 0.0, 1.0, 1e9])
@pytest.mark.parametrize("index_type", ["name", "creation_order", None])
def test_the_first_page_always_runs_on_the_io_thread(
    max_hold_ms: float, index_type: str | None
) -> None:
    router = PageRouter(max_hold_ms=max_hold_ms)
    router.record(1, "/g", 0, 10_000.0)  # even a slow first page
    assert router.place(1, "/g", 0, index_type) == "io"


def test_max_hold_zero_routes_every_later_page_to_the_worker() -> None:
    router = PageRouter(max_hold_ms=0)
    assert router.io_offset_limit("name") == 0
    assert router.io_offset_limit("creation_order") == 0
    for start in (1, 999, 1_000, 15_000, 2_000_000):
        for index_type in ("name", "creation_order", None):
            assert router.place(3, "/wide", start, index_type) == "worker"


def test_custom_hold_scales_the_limits() -> None:
    router = PageRouter(max_hold_ms=1.0)
    assert router.io_offset_limit("name") == 5_263  # 1 ms / 0.19 µs
    assert router.io_offset_limit("creation_order") == 20_000


def test_slow_pages_send_later_pages_to_the_worker() -> None:
    router = PageRouter()
    router.record(1, "/wide", 30_000, SLOW_PAGE_MS)  # exactly at the limit: not slow
    assert not router.is_slow(1, "/wide")
    assert router.place(1, "/wide", 40_000, "name") == "io"
    router.record(1, "/wide", 30_000, SLOW_PAGE_MS + 0.1)
    assert router.is_slow(1, "/wide")
    assert router.place(1, "/wide", 30_001, "name") == "worker"
    assert router.place(1, "/wide", 30_000, "name") == "io"  # larger offsets only
    assert router.place(1, "/wide", 10_000, "name") == "io"
    assert router.place(1, "/wide", 0, "name") == "io"
    # A slow page at a smaller offset lowers the threshold; a larger one does not raise it.
    router.record(1, "/wide", 5_000, 80.0)
    assert router.place(1, "/wide", 10_000, "name") == "worker"
    router.record(1, "/wide", 50_000, 80.0)
    assert router.place(1, "/wide", 10_000, "name") == "worker"
    # Other groups and other files are not affected.
    assert router.place(1, "/other", 10_000, "name") == "io"
    assert router.place(2, "/wide", 10_000, "name") == "io"


@pytest.mark.parametrize("elapsed", [float("nan"), -1.0, 0.0, 39.99])
def test_fast_or_bogus_timings_do_not_mark_slow(elapsed: float) -> None:
    router = PageRouter()
    router.record(1, "/g", 1_000, elapsed)
    assert not router.is_slow(1, "/g")
    assert router.place(1, "/g", 2_000, "name") == "io"


def test_forget_drops_a_files_marks() -> None:
    router = PageRouter()
    router.record(1, "/a", 1_000, 100.0)
    router.record(1, "/b", 1_000, 100.0)
    router.record(2, "/a", 1_000, 100.0)
    router.forget(1)
    assert not router.is_slow(1, "/a")
    assert not router.is_slow(1, "/b")
    assert router.is_slow(2, "/a")
    assert router.place(1, "/a", 5_000, "name") == "io"
    router.forget(99)  # unknown file: nothing happens


def test_unicode_group_paths_are_distinct() -> None:
    router = PageRouter()
    router.record(1, "/données/数据", 100, 100.0)
    assert router.place(1, "/données/数据", 200, "name") == "worker"
    assert router.place(1, "/donnees/数据", 200, "name") == "io"


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_hold_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="max_hold_ms"):
        PageRouter(max_hold_ms=bad)


def test_negative_offsets_are_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        PageRouter().place(1, "/g", -1, "name")

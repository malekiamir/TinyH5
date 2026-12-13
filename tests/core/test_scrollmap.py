"""64-bit scroll mapping (contract 8.3, PROMPT 7's core unit test): exact integer arithmetic from
0 to 2**63 - 1 rows. Port of the grid probe's ``prove_scrollmap.py`` and the test probe's
``test_scrollmap.py`` [GR2][GR3][TS1]."""

from __future__ import annotations

import random
import time
from fractions import Fraction

import numpy as np
import pytest

from tests.timing import ui_limit
from tinyh5.core.scrollmap import (
    ANGLE_PER_NOTCH,
    MIN_THUMB_PX,
    Axis,
    Wheel,
    device_step,
    div_round,
    div_trunc,
    drag_to,
    key_step,
    offset_to_thumb,
    offset_to_thumb_px,
    snap_to_row,
    thumb_length,
    thumb_to_offset,
    thumb_travel,
)

#: The probe's configuration grid (439,569 thumb positions over 1,088 axes [GR2]).
COUNTS = [
    0, 1, 2, 31, 32, 33, 1000, 10**6, 89_478_485, 89_478_486, 10**9, 10**10,
    26_843_545_600, 2**31, 2**53 + 1, 2**62, 2**63 - 1,
]  # fmt: skip
ROW_PX = [24, 22, 30, 1]
VIEW_PX = [776, 1392, 23, 0]
GROOVES = [776, 1392, 30, 24]
EXPECTED_POSITIONS = 439_569
EXPECTED_AXES = 1_088
BIG = [10**10, 26_843_545_600, 2**63 - 1]


# -- integer helpers ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (7, 2, 4),  # 3.5 -> away from zero
        (-7, 2, -4),
        (5, 2, 3),
        (4, 3, 1),
        (5, 3, 2),
        (-5, 3, -2),
        (0, 9, 0),
        (2**64 + 1, 2, 2**63 + 1),
        ((2**63 - 1) * 24, 24, 2**63 - 1),
    ],
)
def test_div_round(a: int, b: int, expected: int) -> None:
    assert div_round(a, b) == expected
    assert type(div_round(a, b)) is int


def test_div_round_needs_a_positive_divisor() -> None:
    with pytest.raises(ValueError, match="positive"):
        div_round(1, 0)
    with pytest.raises(ValueError, match="positive"):
        div_round(1, -2)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(7, 2, 3), (-7, 2, -3), (7, -2, -3), (-7, -2, 3), (-24_862 * 3, 120, -621), (0, 5, 0)],
)
def test_div_trunc(a: int, b: int, expected: int) -> None:
    assert div_trunc(a, b) == expected
    assert div_trunc(2**200 + 1, 2) == 2**199  # exact far beyond doubles


def test_div_trunc_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        div_trunc(1, 0)


# -- the axis -----------------------------------------------------------------------------------


def test_axis_validates_and_keeps_python_ints() -> None:
    with pytest.raises(ValueError, match="count"):
        Axis(-1, 24, 100)
    with pytest.raises(ValueError, match="item_px"):
        Axis(10, 0, 100)
    with pytest.raises(ValueError, match="view_px"):
        Axis(10, 24, -1)
    with pytest.raises(TypeError):
        Axis(10, 24, 100.0)  # type: ignore[arg-type]  # floats lose rows above 2**53
    ax = Axis(np.int64(10**10), np.int32(24), np.int16(776), np.int64(10**13))  # type: ignore[arg-type]
    assert all(type(v) is int for v in (ax.count, ax.item_px, ax.view_px, ax.offset))
    assert ax.offset == ax.max_offset  # an offset past the end is clamped
    ax.set_offset(np.int64(48))  # type: ignore[arg-type]
    assert type(ax.offset) is int
    assert ax.offset == 48


def test_axis_geometry() -> None:
    ax = Axis(100, 24, 100)
    assert (ax.content_px, ax.max_offset, ax.page_items) == (2400, 2300, 4)
    assert ax.visible_range() == (0, 5)  # 100 px show 4 full rows and 4 px of the fifth
    ax.set_offset(30)
    assert (ax.first_item, ax.first_item_shift) == (1, 6)
    assert ax.visible_range() == (1, 6)
    assert ax.item_at(0) == 1
    assert ax.item_at(17) == 1
    assert ax.item_at(18) == 2
    assert ax.item_at(-1) is None
    assert ax.item_at(100) is None
    assert ax.set_offset(10**30) == ax.max_offset
    assert ax.set_offset(-5) == 0
    assert Axis(0, 24, 100).visible_range() == (0, 0)
    assert Axis(10, 24, 0).visible_range() == (0, 0)
    assert Axis(3, 24, 1000).max_offset == 0
    assert Axis(3, 24, 1000).item_at(80) is None  # past the last row
    assert Axis(5, 24, 10).page_items == 1  # never 0


def test_axis_resize_reclamps() -> None:
    ax = Axis(10**10, 24, 776, offset=(10**10 - 100) * 24)
    assert ax.resize(count=1000) == 1000 * 24 - 776
    assert ax.resize(view_px=24_000) == 0
    assert ax.resize(count=0, view_px=0) == 0
    with pytest.raises(ValueError, match="count"):
        ax.resize(count=-1)
    with pytest.raises(ValueError, match="view_px"):
        ax.resize(view_px=-1)


def test_ensure_visible_makes_the_smallest_scroll() -> None:
    ax = Axis(10**10, 24, 100)
    assert ax.ensure_visible(0) == 0
    assert ax.ensure_visible(4) == 5 * 24 - 100  # row 4 bottom-aligned
    assert ax.ensure_visible(2) == 5 * 24 - 100  # already fully visible: no scroll
    ax.set_offset(100)
    assert ax.ensure_visible(1) == 24  # top-aligned when above
    assert ax.ensure_visible(10**10 - 1) == ax.max_offset
    assert ax.ensure_visible(10**20) == ax.max_offset  # clamped to the last row
    short = Axis(100, 24, 10)  # a view shorter than one row shows the row's start
    assert short.ensure_visible(5) == 5 * 24
    assert short.ensure_visible(3) == 3 * 24
    assert Axis(0, 24, 100).ensure_visible(3) == 0


def test_scroll_to_item_top_and_center() -> None:
    ax = Axis(10**10, 24, 776)
    assert ax.scroll_to_item(1000) == 24_000
    assert ax.scroll_to_item(1000, "center") == 24_000 - (776 - 24) // 2
    assert ax.scroll_to_item(0, "center") == 0
    assert ax.scroll_to_item(10**10 - 1) == ax.max_offset
    assert ax.scroll_to_item(-5) == 0
    with pytest.raises(ValueError, match="where"):
        ax.scroll_to_item(1, "bottom")  # type: ignore[arg-type]
    short = Axis(100, 24, 10)
    assert short.scroll_to_item(5, "center") == 5 * 24  # never hides the row's start
    assert Axis(0, 24, 100).scroll_to_item(7) == 0


# -- thumb mapping, exhaustively ------------------------------------------------------------------


def test_thumb_mapping_exhaustive() -> None:
    """First row reachable (thumb 0), last row reachable and fully visible (thumb at the end of
    its travel), monotonic, nearest content pixel then nearest row start, and a press without
    motion maps back to the same thumb pixel; over the probe's 1,088 axes and 439,569 thumb
    positions, within 3 s (2.0 s measured [GR2])."""
    positions = axes = round_trip_axes = 0
    t0 = time.perf_counter()
    for n in COUNTS:
        for h in ROW_PX:
            for v in VIEW_PX:
                for g in GROOVES:
                    ax = Axis(n, h, v)
                    travel = thumb_travel(g, ax)
                    mo = ax.max_offset
                    axes += 1
                    if travel == 0:
                        ax.offset = 7 if mo >= 7 else 0
                        keep = ax.offset
                        assert drag_to(0, 0, ax) == keep  # nothing to drag: nothing moves
                        continue
                    # First row: the thumb at 0.
                    assert drag_to(0, travel, ax) == 0
                    assert ax.first_item == 0
                    # Last row: the end of the track shows the last row fully at the bottom.
                    assert drag_to(travel, travel, ax) == mo
                    assert drag_to(travel + 50, travel, ax) == mo
                    if n and v:
                        assert ax.visible_range()[1] == n
                        if n * h >= v:
                            assert ax.offset + v == n * h
                    prev = -1
                    round_trip = mo >= travel
                    for pos in range(travel + 1):
                        o = thumb_to_offset(pos, travel, ax)
                        assert 0 <= o <= mo
                        assert o >= prev  # monotonic
                        prev = o
                        # Nearest content pixel: |o - pos * mo / travel| <= 1/2, in integers.
                        assert abs(2 * o * travel - 2 * pos * mo) <= travel
                        s = snap_to_row(o, ax)
                        if s != mo:  # snapped to the nearest row start (or clamped to the end)
                            assert s % h == 0
                            assert abs(2 * (s - o)) <= h
                        if round_trip:  # a press on the thumb maps back to the same pixel
                            ax.offset = o
                            assert offset_to_thumb_px(ax, travel) == pos
                        positions += 1
                    round_trip_axes += round_trip
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert axes == EXPECTED_AXES
    assert positions == EXPECTED_POSITIONS
    assert round_trip_axes == 573
    assert elapsed_ms <= ui_limit(3000.0), f"{elapsed_ms:.0f} ms for {positions:,} positions"


@pytest.mark.parametrize(
    ("n", "limit_rows"), [(10**10, Fraction(167, 1000)), (2**63 - 1, Fraction(334, 1000))]
)
def test_the_middle_thumb_lands_within_one_step_of_the_proportional_row(
    n: int, limit_rows: Fraction
) -> None:
    ax = Axis(n, 24, 776)
    travel = thumb_travel(776, ax)
    assert travel == 752
    drag_to(travel // 2, travel, ax)
    proportional = Fraction(travel // 2 * ax.max_offset, travel) / 24
    error = abs(ax.first_item - proportional)
    assert error <= Fraction(1, 2)  # the nearest row
    assert error <= limit_rows  # GR2: 0.167 rows at 10**10, 0.333 at 2**63 - 1
    assert error <= Fraction(ax.max_offset, travel * 24)  # within one thumb step
    assert ax.first_item_shift == 0


@pytest.mark.parametrize("n", BIG)
def test_go_to_the_middle_row_end_and_home_are_exact(n: int) -> None:
    ax = Axis(n, 24, 776)
    m = (n - 1) // 2
    ax.scroll_to_item(m)
    assert (ax.first_item, ax.first_item_shift) == (m, 0)
    assert key_step(ax, m, "end") == n - 1
    assert ax.offset == ax.max_offset
    assert ax.visible_range()[1] == n
    assert key_step(ax, n - 1, "home") == 0
    assert ax.offset == 0


@pytest.mark.parametrize("n", BIG)
def test_a_thousand_downs_then_ups_return_to_the_start_row(n: int) -> None:
    ax = Axis(n, 24, 776)
    m = (n - 1) // 2
    ax.scroll_to_item(m)
    cur = m
    for _ in range(1000):
        nxt = key_step(ax, cur, "down")
        assert nxt == cur + 1  # one row exactly, even at 2**63 - 1 rows
        cur = nxt
        first, stop = ax.visible_range()
        assert first <= cur < stop
    for _ in range(1000):
        cur = key_step(ax, cur, "up")
    assert cur == m


def test_every_row_near_both_ends_is_reached_by_arrows() -> None:
    n = 10**10
    ax = Axis(n, 24, 776)
    seen: set[int] = set()
    cur = 0
    for _ in range(200):
        first, stop = ax.visible_range()
        seen.update(range(first, stop))
        cur = key_step(ax, cur, "down")
    assert set(range(200)) <= seen
    cur = key_step(ax, cur, "end")
    seen.clear()
    for _ in range(200):
        first, stop = ax.visible_range()
        seen.update(range(first, stop))
        cur = key_step(ax, cur, "up")
    assert set(range(n - 200, n)) <= seen


def test_page_keys_move_current_and_offset_by_a_page() -> None:
    ax = Axis(10**10, 24, 776)
    page = ax.page_items
    assert page == 32
    cur = key_step(ax, 0, "pagedown")
    assert cur == page
    assert ax.offset == page * 24
    cur = key_step(ax, cur, "pagedown")
    assert (cur, ax.offset) == (2 * page, 2 * page * 24)
    cur = key_step(ax, cur, "pageup")
    assert (cur, ax.offset) == (page, page * 24)
    assert key_step(ax, 3, "pageup") == 0
    assert ax.offset == 0
    ax.scroll_to_item(10**10 - 1)
    assert key_step(ax, 10**10 - 5, "pagedown") == 10**10 - 1
    assert ax.offset == ax.max_offset


def test_key_step_edges() -> None:
    empty = Axis(0, 24, 776)
    assert key_step(empty, 0, "down") == 0
    assert empty.offset == 0
    one = Axis(1, 24, 776)
    assert key_step(one, 0, "down") == 0
    assert key_step(one, 0, "end") == 0
    with pytest.raises(ValueError, match="navigation key"):
        key_step(one, 0, "left")  # type: ignore[arg-type]


def test_columns_as_content_pixels() -> None:
    """10**6 uniform columns of 100 px in a 1,100 px view: both ends exact."""
    ax = Axis(10**6, 100, 1100)
    travel = thumb_travel(1100, ax)
    assert drag_to(0, travel, ax) == 0
    assert drag_to(travel, travel, ax) == ax.max_offset
    assert ax.visible_range()[1] == 10**6
    px = Axis(10**6 * 100, 1, 1100)  # columns with item_px = 1: any pixel offset
    t2 = thumb_travel(1100, px)
    assert drag_to(t2, t2, px) == 10**8 - 1100
    assert drag_to(t2 // 3, t2, px) == thumb_to_offset(t2 // 3, t2, px)


def test_thumb_length_and_painting_position() -> None:
    ax = Axis(10**10, 24, 776)
    assert thumb_length(776, ax) == MIN_THUMB_PX
    assert thumb_travel(776, ax) == 776 - MIN_THUMB_PX
    assert thumb_length(776, Axis(10, 24, 776)) == 776  # everything visible: the whole groove
    assert thumb_length(776, Axis(64, 24, 776)) == 776 * 776 // (64 * 24)  # proportional
    assert thumb_length(0, ax) == 0
    assert thumb_length(-3, ax) == 0
    assert thumb_length(10, ax) == 10  # never longer than the groove
    ax.set_offset(ax.max_offset)
    assert offset_to_thumb(ax, 752) == 752.0
    assert offset_to_thumb_px(ax, 752) == 752
    ax.set_offset(0)
    assert offset_to_thumb(ax, 752) == 0.0
    assert offset_to_thumb(Axis(3, 24, 776), 752) == 0.0
    assert offset_to_thumb_px(ax, 0) == 0
    assert thumb_to_offset(10, 0, ax) == 0
    assert thumb_to_offset(-5, 752, ax) == 0
    assert thumb_to_offset(10**9, 752, ax) == ax.max_offset


def test_a_press_without_motion_moves_nothing() -> None:
    """The scroll bar records the grab offset on press and calls drag_to only on motion; the
    thumb pixel of any offset maps back to the same offset's row."""
    ax = Axis(10**10, 24, 776)
    travel = thumb_travel(776, ax)
    rnd = random.Random(3)
    for _ in range(2_000):
        drag_to(rnd.randrange(travel + 1), travel, ax)
        before = ax.offset
        pos = offset_to_thumb_px(ax, travel)
        assert drag_to(pos, travel, ax) == before


# -- wheel ----------------------------------------------------------------------------------------


def _mid(n: int) -> Axis:
    ax = Axis(n, 24, 776)
    ax.set_offset(ax.max_offset // 2 // 24 * 24)
    return ax


@pytest.mark.parametrize("n", [10**10, 2**63 - 1])
def test_wheel_notches_and_high_resolution_deltas(n: int) -> None:
    ax = _mid(n)
    start = ax.offset
    w = Wheel(lines=3)
    w.apply(ax, 0, -ANGLE_PER_NOTCH)  # one notch down: 3 rows
    assert ax.offset - start == 3 * 24
    ax.set_offset(start)
    steps = []
    for _ in range(8):  # 8 x 15 = one notch: exactly 3 rows, never a fraction of a row
        w.apply(ax, 0, -15)
        steps.append((ax.offset - start) // 24)
        assert (ax.offset - start) % 24 == 0
    assert steps == [0, 0, 1, 1, 1, 2, 2, 3]
    assert w.acc == 0


@pytest.mark.parametrize("n", [10**10, 2**63 - 1])
def test_wheel_random_small_deltas_sum_exactly(n: int) -> None:
    ax = _mid(n)
    start = ax.offset
    w = Wheel()
    rnd = random.Random(1)
    total = 0
    for _ in range(1200):
        d = -rnd.randint(1, 40)
        total += d
        w.apply(ax, 0, d)
    assert total == -24_862
    assert (ax.offset - start) // 24 == 621
    assert (ax.offset - start) % 24 == 0
    assert w.acc == -66  # the exact remainder, kept for the next event


def test_wheel_direction_change_drops_the_remainder() -> None:
    ax = _mid(10**10)
    start = ax.offset
    w = Wheel()
    w.apply(ax, 0, -30)  # 0.75 row pending
    assert w.acc == -90
    w.apply(ax, 0, +30)  # reversed: the remainder is reset, 0.75 row the other way pending
    assert ax.offset == start
    assert w.acc == 90


def test_wheel_is_capped_at_a_page_per_event() -> None:
    ax = _mid(10**10)
    start = ax.offset
    w = Wheel()
    w.apply(ax, 0, -ANGLE_PER_NOTCH * 1000)
    assert ax.offset - start == ax.page_items * 24
    assert w.acc == 0  # what the cap cut off is not carried over


def test_wheel_pixels_are_exact_and_keep_a_sub_row_shift() -> None:
    ax = _mid(10**10)
    start = ax.offset
    w = Wheel()
    w.apply(ax, 0, -30)
    tot = 0
    for d in [-1, -2, -7, -13, -40, -3, 5, -1]:
        tot += d
        w.apply(ax, d, d * 2)  # cocoa: pixelDelta and angleDelta = 2 x pixels [GR3]
    assert ax.offset - start == -tot  # 62 px: exactly the pixels, a sub-row shift of 14
    assert w.acc == 0  # pixel scrolling clears the angle remainder
    shift = ax.first_item_shift
    assert shift == 62 % 24
    w.apply(ax, 0, -ANGLE_PER_NOTCH)  # a mouse notch after the trackpad keeps the shift
    assert ax.first_item_shift == shift
    assert ax.offset - start == 62 + 72


def test_wheel_at_the_ends_forgets_the_remainder() -> None:
    ax = Axis(10**10, 24, 776)
    ax.set_offset(ax.max_offset)
    w = Wheel()
    w.apply(ax, 0, -60)
    w.apply(ax, 0, -60)
    assert ax.offset == ax.max_offset
    assert w.acc == 0
    ax.set_offset(24)  # one row from the top: a notch up stops at 0
    w.apply(ax, 0, 2 * ANGLE_PER_NOTCH)
    assert ax.offset == 0
    assert w.acc == 0
    assert w.apply(ax, 0, 0) == 0
    w.acc = 50
    w.reset()
    assert w.acc == 0


def test_ctrl_wheel_scrolls_by_pages() -> None:
    ax = _mid(10**10)
    start = ax.offset
    w = Wheel()
    w.apply(ax, 0, -ANGLE_PER_NOTCH, page=True)
    assert ax.offset - start == ax.page_items * 24
    for _ in range(8):  # 8 x 15 in page mode: one page, exactly
        w.apply(ax, 0, -15, page=True)
    assert ax.offset - start == 2 * ax.page_items * 24
    w.apply(ax, 0, ANGLE_PER_NOTCH * 10, page=True)  # capped at one page per event
    assert ax.offset - start == ax.page_items * 24


def test_wheel_with_no_lines_does_nothing() -> None:
    ax = _mid(1000)
    start = ax.offset
    assert Wheel(lines=0).apply(ax, 0, -ANGLE_PER_NOTCH) == start


# -- why not floats --------------------------------------------------------------------------------


def test_doubles_fail_at_2_63_minus_1() -> None:
    """Why rule 0.12 asks for Python ints: a double near the end of 2**63 - 1 rows cannot even
    hold ``offset + 24``, and a float thumb mapping lands on other rows almost everywhere."""
    n = 2**63 - 1
    ax = Axis(n, 24, 776)
    travel = thumb_travel(776, ax)
    f = float(ax.max_offset - 24)
    assert f + 24.0 == f  # one row step is lost in a double
    float_rows = [int((p / travel) * float(ax.max_offset)) // 24 for p in range(travel + 1)]
    int_rows = [snap_to_row(thumb_to_offset(p, travel, ax), ax) // 24 for p in range(travel + 1)]
    differing = sum(1 for a, b in zip(float_rows, int_rows, strict=True) if a != b)
    assert differing >= 700  # GR2: 750 of 753 thumb pixels
    assert int(travel / travel * float(ax.max_offset)) != ax.max_offset  # the end is lost too
    assert drag_to(travel, travel, ax) == ax.max_offset  # the ints are exact


# -- fractional device pixel ratios ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("dpr", "step"),
    [
        (1.0, 1),
        (2.0, 1),
        (3.0, 1),
        (1.25, 4),
        (1.5, 2),
        (1.75, 4),
        (2.5, 2),
        (4 / 3, 3),
        (1.1, 1),  # k = 10 is beyond 8: plain pixels
        (0.0, 1),
        (-1.0, 1),
        (float("nan"), 1),
        (float("inf"), 1),
    ],
)
def test_device_step(dpr: float, step: int) -> None:
    assert device_step(dpr) == step


def test_row_steps_are_whole_device_pixels_at_common_scales() -> None:
    """A 24 px row step is a whole number of device pixels at 100-200 % [GR7]."""
    for dpr in (1.0, 1.25, 1.5, 1.75, 2.0):
        assert (24 * dpr).is_integer()
        assert (device_step(dpr) * dpr).is_integer()

"""Grid geometry and state (contract 4.2.1, 8.1.2): ``ColumnLayout`` against brute force at 100,
10**6 and 2**40 columns [GR9], ``Selection64`` against brute force [GR10], ``SliceSpec`` on every
ci shape, ``TileGeometry`` on the 3.4 table (ci fixtures and synthetic NodeInfos) [V2][V3],
``CellMetrics``."""

from __future__ import annotations

import gc
import itertools
import math
import random
import statistics
import time
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.conftest import FixtureStore
from tests.timing import ui_limit
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.dtypes import describe_dtype, describe_type
from tinyh5.core.filehandle import open_file
from tinyh5.core.filters import FilterInfo
from tinyh5.core.nodeinfo import Layout, NodeInfo, NodeKind, inspect_node
from tinyh5.core.util import GiB, KiB, MiB
from tinyh5.services.gridgeom import (
    AUTO_COLUMN_MAX_PX,
    DECODE_DEBOUNCE_BYTES,
    FIELD_GROUP,
    MAX_COLUMN_PX,
    MIN_COLUMN_PX,
    MIN_TILE_ROWS_2D,
    OBJECT_ROWS_MAX,
    PREFETCH_MIN_ROWS,
    SUPER_BOX_MAX_BYTES,
    TILE_BYTES,
    TILE_COLS,
    TILE_MAX_CHUNKS,
    TILE_ROWS_1D,
    TILE_ROWS_2D,
    TILE_ROWS_OBJECT,
    WIDE_COMPOUND_BYTES,
    CellMetrics,
    CellRange,
    CellSource,
    ColumnCells,
    ColumnLayout,
    GridSelection,
    LayoutState,
    Selection64,
    SliceSpec,
    TileGeometry,
    TileKey,
)

GZIP = FilterInfo(1, "deflate", 0, False, (1,), "level 1", True, None)
N10 = 10**10
M6 = 10**6


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


# ============================================================================== CellMetrics


def test_cell_metrics_widths() -> None:
    m = CellMetrics(advance=7.22, row_px=24, header_px=40)
    assert m.pad_px == 4
    assert m.width_for(11) == 96  # an int32 column (8.5): ceil(79.42) + 16
    assert m.width_for(4) == 45  # an int8 column (8.5)
    assert m.width_for(13) == 110  # the index at 10**10 rows: ceil(93.86) + 16
    assert m.width_for(24) == 190  # float64 auto
    assert m.width_for(0) == 16
    assert m.width_for(-3) == 16
    exact = CellMetrics(advance=7.0, row_px=24, header_px=40)
    assert exact.width_for(3) == 37  # an exact product gets no extra pixel
    assert CellMetrics(advance=7.2, row_px=24, header_px=40).width_for(5) == 52
    assert m.max_chars(96) == 12  # floor((96 - 8) / 7.22)
    assert m.max_chars(10) == 1
    assert m.max_chars(-50) == 1
    assert exact.max_chars(8 + 70) == 10  # exact quotient: no character lost
    assert CellMetrics(advance=0.0, row_px=24, header_px=40).max_chars(500) == 1
    for chars in range(60):
        width = m.width_for(chars)
        assert m.max_chars(width) >= chars  # a default width always holds its characters
    with pytest.raises(AttributeError):
        m.advance = 8.0  # type: ignore[misc]


class _Source:
    """A minimal CellSource: what W2-C1's painter tests use."""

    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:  # noqa: ARG002
        texts: list[str | None] = [f"{r:,}" if r % 2 else None for r in range(r0, r1)]
        return ColumnCells(texts, bytearray(r1 - r0), right=True)

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:  # noqa: ARG002
        return None

    def header(self, logical: int) -> tuple[str | None, str]:
        return (f"{logical:,}", "int32")

    def corner_text(self) -> str:
        return "row"


def test_column_cells_and_the_cell_source_protocol() -> None:
    source: CellSource = _Source()
    cells = source.column_cells(0, 7, 10, 14)
    assert cells.texts == [None, "11", None, "13"]
    assert cells.styles == bytearray(4)
    assert cells.right
    cells.texts[0] = "10"  # mutable: the painter fills and cuts texts in place
    assert source.header(1_000_000) == ("1,000,000", "int32")
    assert source.row_labels(0, 5) is None
    assert source.corner_text() == "row"


# ============================================================================== ColumnLayout


class _ListModel:
    """Brute force: the visual order as an explicit list (small counts)."""

    def __init__(self, n: int, default: int) -> None:
        self.n, self.default = n, default
        self.order = list(range(n))
        self.user: dict[int, int] = {}
        self.defaults: dict[int, int] = {}

    def vcount(self) -> int:
        return len(self.order)

    def logical(self, v: int) -> int:
        return self.order[v]

    def visual(self, lg: int) -> int | None:
        return self.order.index(lg) if lg in self.order else None

    def width(self, lg: int) -> int:
        return self.user.get(lg, self.defaults.get(lg, self.default))

    def move(self, a: int, b: int) -> None:
        self.order.insert(b, self.order.pop(a))

    def hide(self, lg: int) -> None:
        if lg in self.order and len(self.order) > 1:
            self.order.remove(lg)

    def show_all(self) -> None:
        self.order += sorted(set(range(self.n)) - set(self.order))

    def xs(self) -> list[int]:
        out = [0]
        for lg in self.order:
            out.append(out[-1] + self.width(lg))
        return out


class _SegmentModel:
    """Brute force for 10**6 and 2**40 columns: the order as a naive list of ``[start, stop)``
    segments (never merged, scanned linearly) and positions summed over the overridden columns.
    Cross-checked against :class:`_ListModel` at 100 columns."""

    def __init__(self, n: int, default: int) -> None:
        self.n, self.default = n, default
        self.segs: list[tuple[int, int]] = [(0, n)] if n else []
        self.user: dict[int, int] = {}
        self.defaults: dict[int, int] = {}

    def vcount(self) -> int:
        return sum(b - a for a, b in self.segs)

    def logical(self, v: int) -> int:
        for a, b in self.segs:
            if v < b - a:
                return a + v
            v -= b - a
        raise IndexError(v)

    def visual(self, lg: int) -> int | None:
        acc = 0
        for a, b in self.segs:
            if a <= lg < b:
                return acc + lg - a
            acc += b - a
        return None

    def width(self, lg: int) -> int:
        return self.user.get(lg, self.defaults.get(lg, self.default))

    def _remove(self, lg: int) -> None:
        out: list[tuple[int, int]] = []
        for a, b in self.segs:
            if a <= lg < b:
                if a < lg:
                    out.append((a, lg))
                if lg + 1 < b:
                    out.append((lg + 1, b))
            else:
                out.append((a, b))
        self.segs = out

    def _insert(self, v: int, lg: int) -> None:
        out: list[tuple[int, int]] = []
        acc, done = 0, False
        for a, b in self.segs:
            if not done and acc <= v < acc + (b - a):
                k = v - acc
                if k:
                    out.append((a, a + k))
                out.append((lg, lg + 1))
                out.append((a + k, b))
                done = True
            else:
                out.append((a, b))
            acc += b - a
        if not done:
            out.append((lg, lg + 1))
        self.segs = out

    def move(self, a: int, b: int) -> None:
        lg = self.logical(a)
        self._remove(lg)
        self._insert(b, lg)

    def hide(self, lg: int) -> None:
        if self.visual(lg) is not None and self.vcount() > 1:
            self._remove(lg)

    def show_all(self) -> None:
        cur, missing = 0, []
        for a, b in sorted(self.segs):
            if a > cur:
                missing.append((cur, a))
            cur = max(cur, b)
        if cur < self.n:
            missing.append((cur, self.n))
        self.segs += missing

    def x_func(self) -> tuple[list[int], list[int]]:
        """Sorted visual indices of the overridden visible columns and their deltas."""
        pairs = []
        for lg in set(self.user) | set(self.defaults):
            v = self.visual(lg)
            w = self.width(lg)
            if v is not None and w != self.default:
                pairs.append((v, w - self.default))
        pairs.sort()
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def x(self, v: int, ov: tuple[list[int], list[int]]) -> int:
        vis, deltas = ov
        return v * self.default + sum(d for vv, d in zip(vis, deltas, strict=True) if vv < v)


type _Model = _ListModel | _SegmentModel


def _model_x(model: _Model, v: int, cache: dict[str, object]) -> int:
    if isinstance(model, _ListModel):
        if "xs" not in cache:
            cache["xs"] = model.xs()
        xs = cache["xs"]
        assert isinstance(xs, list)
        return int(xs[v])
    if "ov" not in cache:
        cache["ov"] = model.x_func()
    ov = cache["ov"]
    assert isinstance(ov, tuple)
    return model.x(v, ov)


def _pick_visual(rnd: random.Random, n: int) -> int:
    """Mostly near the ends, where operations interact; sometimes anywhere."""
    r = rnd.random()
    if r < 0.4:
        return rnd.randrange(min(n, 40))
    if r < 0.6:
        return max(0, n - 1 - rnd.randrange(min(n, 40)))
    return rnd.randrange(n)


def _apply_random_op(
    rnd: random.Random, layout: ColumnLayout, model: _Model, touched: set[int]
) -> None:
    n = model.n
    vc = model.vcount()
    op = rnd.random()
    if op < 0.30:
        a, b = _pick_visual(rnd, vc), _pick_visual(rnd, vc)
        touched.add(model.logical(a))
        layout.move(a, b)
        model.move(a, b)
    elif op < 0.48:
        lg = model.logical(_pick_visual(rnd, vc)) if rnd.random() < 0.8 else rnd.randrange(n)
        touched.add(lg)
        layout.hide(lg)
        model.hide(lg)
    elif op < 0.75:
        lg = model.logical(_pick_visual(rnd, vc)) if rnd.random() < 0.8 else rnd.randrange(n)
        px = rnd.choice([rnd.randint(1, 5000), model.default, MIN_COLUMN_PX, 41])
        touched.add(lg)
        layout.set_width(lg, px)
        model.user[lg] = min(max(px, MIN_COLUMN_PX), MAX_COLUMN_PX)
    elif op < 0.83:
        lg = model.logical(_pick_visual(rnd, vc))
        px = rnd.choice([rnd.randint(40, 300), model.default])
        touched.add(lg)
        layout.set_width(lg, px, user=False)
        px = min(max(px, MIN_COLUMN_PX), MAX_COLUMN_PX)  # set_width clamps either kind
        if px == model.default:
            model.defaults.pop(lg, None)
        else:
            model.defaults[lg] = px
    elif op < 0.90:
        default = rnd.randint(30, 120)
        widths = {model.logical(_pick_visual(rnd, vc)): rnd.randint(20, 400) for _ in range(3)}
        touched.update(widths)
        layout.set_defaults(default, widths)
        model.default = default
        model.defaults = {lg: px for lg, px in widths.items() if px != default}
    else:
        layout.show_all()
        model.show_all()


def _check_layout(
    layout: ColumnLayout, model: _Model, rnd: random.Random, touched: set[int], *, full: bool
) -> None:
    cache: dict[str, object] = {}
    vc = model.vcount()
    assert layout.count == model.n
    assert layout.visual_count == vc
    assert layout.hidden_count == model.n - vc
    total = _model_x(model, vc, cache)
    assert layout.total_px == total
    assert type(layout.total_px) is int
    samples = set(range(vc)) if full else {0, vc - 1, *(rnd.randrange(vc) for _ in range(8))}
    samples |= {v for lg in touched if (v := model.visual(lg)) is not None}
    for v in sorted(samples):
        lg = model.logical(v)
        assert layout.logical(v) == lg
        assert layout.visual(lg) == v
        x = _model_x(model, v, cache)
        w = model.width(lg)
        assert layout.x(v) == x
        assert layout.width(lg) == w
        assert layout.column_at(x) == v
        assert layout.column_at(x + w - 1) == v
    for lg in touched:
        assert layout.visual(lg) == model.visual(lg)
        assert layout.width(lg) == model.width(lg)
        assert layout.user_resized(lg) == (lg in model.user)
    assert layout.column_at(-5) == 0
    assert layout.column_at(total + 10**6) == vc - 1
    # visible(): consecutive columns from the one under offset, x in view, widths, and nothing
    # visible left out at the far end.
    for offset in (0, total - 100, _model_x(model, rnd.randrange(vc), cache) - 7):
        cols = layout.visible(offset, 2560)
        assert cols, (offset, total)
        v0 = cols[0][0]
        x0 = _model_x(model, v0, cache)
        assert x0 <= max(0, offset)
        assert x0 + model.width(model.logical(v0)) > offset
        for k, (v, lg, xin, w) in enumerate(cols):
            assert v == v0 + k
            assert lg == model.logical(v)
            assert w == model.width(lg)
            assert xin == _model_x(model, v, cache) - offset
            assert xin < 2560
        last = cols[-1][0]
        if last + 1 < vc:
            assert _model_x(model, last + 1, cache) >= offset + 2560


@pytest.mark.parametrize("count", [100, 10**6, 2**40])
def test_column_layout_against_brute_force(count: int) -> None:
    """300 random sequences of moves, hides, resizes (user and default widths), new defaults
    and show-all, checked after every operation (port of ``prove_layout.py`` [GR9])."""
    rnd = random.Random(5 + count % 97)
    for trial in range(300):
        default = rnd.choice([96, 45, 10, 190])
        model = _SegmentModel(count, default)
        listed = _ListModel(count, default) if count <= 100 else None
        layout = ColumnLayout(count, default)
        twin = ColumnLayout(count, default)
        touched: set[int] = set()
        for _ in range(rnd.randint(1, 25)):
            state = rnd.getstate()
            _apply_random_op(rnd, layout, model, touched)
            if listed is not None:  # the same operation on the list model
                rnd2 = random.Random()
                rnd2.setstate(state)
                _apply_random_op(rnd2, twin, listed, set())
            _check_layout(layout, model, rnd, touched, full=False)
        if listed is not None:
            _check_layout(layout, listed, rnd, touched, full=True)
            assert listed.order == [model.logical(v) for v in range(model.vcount())]
        # The order and hidden set differ from the logical order exactly when reordered().
        merged: list[tuple[int, int]] = []
        for a, b in model.segs:
            if merged and merged[-1][1] == a:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        assert layout.reordered() == (merged != [(0, count)]), trial
        # A snapshot restores the same layout into a fresh one with the same defaults.
        fresh = ColumnLayout(count, model.default, dict(model.defaults))
        fresh.restore(layout.snapshot())
        for v in {
            0,
            layout.visual_count - 1,
            *(rnd.randrange(layout.visual_count) for _ in range(5)),
        }:
            assert fresh.logical(v) == layout.logical(v)
            assert fresh.x(v) == layout.x(v)
        assert fresh.total_px == layout.total_px


def _join(logicals: list[int]) -> tuple[tuple[int, int], ...]:
    """Consecutive logical columns as ``(start, length)`` runs."""
    out: list[list[int]] = []
    for lg in logicals:
        if out and out[-1][0] + out[-1][1] == lg:
            out[-1][1] += 1
        else:
            out.append([lg, 1])
    return tuple((a, n) for a, n in out)


def _model_runs(model: _Model, v0: int, v1: int) -> tuple[tuple[int, int], ...]:
    """Brute force of ``ColumnLayout.logical_runs``: the visible columns ``[v0, v1)`` (clamped
    as a slice) listed one by one (the list model) or clipped segment by segment (the
    segment model), consecutive ones joined."""
    n = model.vcount()
    v0, v1 = min(max(v0, 0), n), min(max(v1, 0), n)
    if isinstance(model, _ListModel):
        return _join(model.order[v0:v1])
    runs: list[list[int]] = []
    acc = 0
    for a, b in model.segs:
        lo, hi = max(v0, acc), min(v1, acc + (b - a))
        if lo < hi:
            first, length = a + lo - acc, hi - lo
            if runs and runs[-1][0] + runs[-1][1] == first:
                runs[-1][1] += length
            else:
                runs.append([first, length])
        acc += b - a
    return tuple((a, k) for a, k in runs)


@pytest.mark.parametrize("count", [100, 10**6, 2**40])
def test_logical_runs_against_brute_force(count: int) -> None:
    """M5a 8.1.2: ``logical_runs(v0, v1)`` equals brute force after random moves, hides,
    resizes and show-all (the list model at 100 columns, the segment model above), for random,
    empty, single-column, whole and out-of-range ranges; runs are Python ints, consecutive
    logical columns are one run and every run is non-empty."""
    rnd = random.Random(31 + count % 89)
    for _ in range(200):
        model: _Model = _ListModel(count, 96) if count <= 100 else _SegmentModel(count, 96)
        layout = ColumnLayout(count, 96)
        for _ in range(rnd.randint(0, 20)):
            _apply_random_op(rnd, layout, model, set())
        vc = model.vcount()
        assert layout.visual_count == vc
        cases = [(0, vc), (0, 0), (vc, vc), (-5, vc + 5), (vc - 1, vc), (3, 1)]
        for _ in range(6):
            a, b = sorted((_pick_visual(rnd, vc), _pick_visual(rnd, vc)))
            cases.append((a, b + 1))
        for v0, v1 in cases:
            runs = layout.logical_runs(v0, v1)
            assert runs == _model_runs(model, v0, v1), (v0, v1)
            assert all(type(a) is int and type(n) is int and n > 0 for a, n in runs)
            assert all(a + n != b for (a, n), (b, _) in itertools.pairwise(runs))
            lo, hi = min(max(v0, 0), vc), min(max(v1, 0), vc)
            assert sum(n for _, n in runs) == max(0, hi - lo)
            if runs:
                assert runs[0][0] == layout.logical(lo)
                assert runs[-1][0] + runs[-1][1] - 1 == layout.logical(hi - 1)


def test_logical_runs_cost_is_per_run_not_per_column() -> None:
    """M5a 8.1.2 (O(runs)): a million columns after 3 moves and a hide give at most 9 runs,
    the whole width in well under a millisecond (median of 7 with the collector frozen, rule
    44); a fresh layout of 2**40 columns is one run."""
    lay = ColumnLayout(M6, 96)
    lay.move(10, 999_000)
    lay.move(500_000, 3)
    lay.move(M6 - 1, 0)
    lay.hide(250_000)
    runs = lay.logical_runs(0, lay.visual_count)
    assert len(runs) <= 9
    assert sum(n for _, n in runs) == M6 - 1
    # move(10, 999_000) shifted later columns left, so visual 500,000 was logical 500,001
    assert [lay.logical(v) for v in range(6)] == [M6 - 1, 0, 1, 2, 500_001, 3]
    assert runs[:4] == ((M6 - 1, 1), (0, 3), (500_001, 1), (3, 7))
    assert lay.visual(10) is not None
    assert lay.visual(250_000) is None
    gc_was = gc.isenabled()
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            lay.logical_runs(0, lay.visual_count)
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
        if not gc_was:  # pragma: no cover - the collector is on in tests
            gc.disable()
    assert statistics.median(times) < ui_limit(1.0), times
    huge = ColumnLayout(2**40, 96)
    assert huge.logical_runs(0, 2**40) == ((0, 2**40),)
    assert huge.logical_runs(2**40 - 3, 2**41) == ((2**40 - 3, 3),)
    assert ColumnLayout(0, 96).logical_runs(0, 10) == ()


def test_layout_basics() -> None:
    lay = ColumnLayout(5, 100, {1: 50, 3: 200})
    assert (lay.count, lay.visual_count, lay.hidden_count) == (5, 5, 0)
    assert [lay.x(v) for v in range(6)] == [0, 100, 150, 250, 450, 550]
    assert lay.total_px == 550
    assert not lay.reordered()
    assert not lay.user_resized(1)
    lay.move(0, 4)  # QHeaderView rule: column 0 ends at visual 4
    assert [lay.logical(v) for v in range(5)] == [1, 2, 3, 4, 0]
    assert lay.reordered()
    lay.move(4, 0)
    assert not lay.reordered()
    lay.move(2, 2)
    lay.hide(2)
    assert lay.visual(2) is None
    assert lay.width(2) == 100  # a hidden column keeps its width
    assert lay.reordered()
    lay.show_all()
    assert [lay.logical(v) for v in range(5)] == [0, 1, 3, 4, 2]  # hidden appended
    assert lay.visual(99) is None
    assert lay.visual(-1) is None
    with pytest.raises(IndexError):
        lay.logical(5)
    with pytest.raises(IndexError):
        lay.move(0, 5)
    with pytest.raises(IndexError):
        lay.set_width(5, 100)
    with pytest.raises(ValueError, match="count"):
        ColumnLayout(-1, 10)
    with pytest.raises(ValueError, match="default_px"):
        ColumnLayout(3, 0)


def test_hide_refuses_the_last_visible_column() -> None:
    lay = ColumnLayout(3, 50)
    lay.hide(0)
    lay.hide(1)
    lay.hide(2)
    assert lay.visual_count == 1
    assert lay.logical(0) == 2
    lay.hide(1)  # already hidden: nothing happens
    assert lay.hidden_count == 2


def test_widths_are_clamped() -> None:
    lay = ColumnLayout(3, 96)
    lay.set_width(0, 1)
    lay.set_width(1, 10**9)
    assert (lay.width(0), lay.width(1)) == (MIN_COLUMN_PX, MAX_COLUMN_PX)
    assert lay.user_resized(0)
    lay.set_width(2, 5, user=False)
    assert lay.width(2) == MIN_COLUMN_PX
    assert not lay.user_resized(2)


def test_set_defaults_keeps_user_widths() -> None:
    """A number-format change recomputes the defaults; columns the user resized keep their
    width (4.4.4)."""
    lay = ColumnLayout(1000, 96, {5: 190})
    lay.set_width(7, 300)
    lay.set_width(5, 60)  # the user narrowed a column with its own default
    lay.set_defaults(110, {5: 200, 9: 150})
    assert lay.width(7) == 300
    assert lay.width(5) == 60
    assert lay.width(9) == 150
    assert lay.width(8) == 110
    assert lay.user_resized(5)
    assert not lay.user_resized(9)
    assert lay.total_px == 997 * 110 + 300 + 60 + 150
    lay.set_defaults(96)
    assert lay.width(9) == 96
    assert lay.width(7) == 300


def test_empty_and_single_layouts() -> None:
    empty = ColumnLayout(0, 96)
    assert (empty.visual_count, empty.total_px) == (0, 0)
    assert empty.visible(0, 2560) == []
    assert empty.column_at(50) == 0
    assert not empty.reordered()
    assert empty.snapshot() == LayoutState((), ())
    empty.show_all()
    one = ColumnLayout(1, 96)
    assert one.visible(-30, 100) == [(0, 0, 30, 96)]  # the column starts 30 px into the view
    assert one.visible(40, 100) == [(0, 0, -40, 96)]
    assert one.visible(96, 100) == []
    assert one.visible(0, 0) == []


def test_visible_at_the_scale_of_two_to_the_forty() -> None:
    count = 2**40
    lay = ColumnLayout(count, 4000)
    lay.move(0, count - 1)
    offset = lay.total_px - 2560
    cols = lay.visible(offset, 2560)
    assert cols[-1][:2] == (count - 1, 0)  # column 0 moved to the very end
    assert all(type(v) is int and type(lg) is int for v, lg, _, _ in cols)
    assert lay.total_px == count * 4000  # 4.4e15 px: exact


def test_snapshot_and_restore() -> None:
    lay = ColumnLayout(10**6, 96)
    lay.move(5, 999_000)
    lay.hide(17)
    lay.set_width(3, 250)
    lay.set_width(4, 100, user=False)
    state = lay.snapshot()
    assert state.widths == ((3, 250),)  # default widths are recomputed on open, not saved
    other = ColumnLayout(10**6, 96)
    other.restore(state)
    assert other.snapshot() == state
    # The same order and user widths; column 4's default width (user=False) is not saved.
    assert other.width(3) == 250
    assert other.width(4) == 96
    assert other.visual(17) is None
    assert [other.logical(v) for v in range(998_990, 999_010)] == [
        lay.logical(v) for v in range(998_990, 999_010)
    ]
    before = other.snapshot()
    for bad in (
        LayoutState(((0, 10**6 + 1),), ()),  # past the end
        LayoutState(((0, 10), (5, 10)), ()),  # overlapping
        LayoutState(((0, 0),), ()),  # empty run
        LayoutState((), ()),  # nothing visible
        LayoutState(((-1, 5),), ()),
    ):
        with pytest.raises(ValueError, match="saved column layout"):
            other.restore(bad)
        assert other.snapshot() == before
    other.restore(LayoutState(((0, 10**6),), ((5, 10), (10**7, 300), (6, 10**6))))
    assert other.width(5) == MIN_COLUMN_PX
    assert other.width(6) == MAX_COLUMN_PX
    assert other.snapshot().widths == ((5, MIN_COLUMN_PX), (6, MAX_COLUMN_PX))


@pytest.mark.parametrize("count", [10**6, 2**40])
def test_layout_cost_with_many_overrides(count: int) -> None:
    """1,000 width overrides, 100 moves and 100 hides: ``visible(…, 2560)`` within 0.5 ms
    (0.019-0.027 ms measured) and at most 512 KiB held (280-345 KB measured) [GR9]."""
    rnd = random.Random(7)
    lay = ColumnLayout(count, 96)
    for _ in range(1000):
        lay.set_width(rnd.randrange(count), rnd.randint(40, 400))
    for _ in range(100):
        lay.move(rnd.randrange(lay.visual_count), rnd.randrange(lay.visual_count))
    for _ in range(100):
        lay.hide(rnd.randrange(count))
    lay.visible(0, 2560)  # the rebuild after the last change
    samples = []
    for _ in range(200):
        offset = rnd.randrange(lay.total_px)
        t0 = time.perf_counter()
        cols = lay.visible(offset, 2560)
        samples.append((time.perf_counter() - t0) * 1000.0)
        assert cols
    assert statistics.median(samples) <= ui_limit(0.5)
    assert lay.nbytes() <= 512 * KiB
    assert lay.nbytes() >= 100 * KiB  # a real measure, not a constant
    # A resize patches the arrays in O(overrides): no full rebuild per mouse move.
    v = lay.visual_count // 2
    lg = lay.logical(v)
    steps = []
    for w in range(100, 160):
        t0 = time.perf_counter()
        lay.set_width(lg, w)
        lay.visible(lay.x(v) - 500, 2560)
        steps.append((time.perf_counter() - t0) * 1000.0)
    assert statistics.median(steps) <= ui_limit(2.0)
    assert lay.width(lg) == 159


def test_many_per_column_defaults_like_compound_wide() -> None:
    """2,340 columns with their own default widths (a wide compound)."""
    widths = {lg: 52 + (lg * 37) % 270 for lg in range(2340)}
    lay = ColumnLayout(2340, 96, widths)
    assert lay.total_px == sum(widths.values())
    assert lay.x(1000) == sum(widths[lg] for lg in range(1000))
    lay.set_width(500, 999)
    assert lay.x(1000) == sum(widths[lg] for lg in range(1000)) - widths[500] + 999
    assert lay.column_at(lay.x(1000)) == 1000


# ============================================================================== selection


def test_cell_range() -> None:
    g = CellRange(2, 5, 1, 3)
    assert g.cells == 6
    assert g.contains(2, 1)
    assert g.contains(4, 2)
    assert not g.contains(5, 1)
    assert not g.contains(2, 3)
    assert g.clip(0, 3, 0, 10) == CellRange(2, 3, 1, 3)
    assert g.clip(5, 9, 0, 9) is None
    assert CellRange(5, 2, 0, 1).cells == 0


def test_selection_count_against_brute_force() -> None:
    rnd = random.Random(5)
    for _ in range(300):
        rows, cols = rnd.randint(1, 30), rnd.randint(1, 30)
        sel = Selection64(rows, cols)
        cells: set[tuple[int, int]] = set()
        for _ in range(rnd.randint(1, 6)):
            r0, r1 = sorted((rnd.randrange(rows), rnd.randrange(rows)))
            c0, c1 = sorted((rnd.randrange(cols), rnd.randrange(cols)))
            sel.ranges.append(CellRange(r0, r1 + 1, c0, c1 + 1))
            cells |= {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}
        assert sel.count() == len(cells)
        for r in range(rows):
            for c in range(cols):
                assert sel.is_selected(r, c) == ((r, c) in cells)
        # spans: the rows and columns any range touches; Copy copies their product
        row_set = {r for r, _ in cells}
        col_set = {c for _, c in cells}
        row_spans, col_spans = sel.spans()
        assert {r for s, e in row_spans for r in range(s, e)} == row_set
        assert {c for s, e in col_spans for c in range(s, e)} == col_set
        assert all(e1 < s2 for (_, e1), (s2, _) in itertools.pairwise(row_spans))  # merged
        assert sel.copy_cells() == len(row_set) * len(col_set)
        box = sel.bounding()
        assert box == CellRange(min(row_set), max(row_set) + 1, min(col_set), max(col_set) + 1)
        # clipped(): exactly the selected cells of a window
        w = (rnd.randrange(rows), rnd.randrange(rows) + 1, rnd.randrange(cols), cols)
        clipped = sel.clipped(*w)
        inside = {(r, c) for r in range(w[0], w[1]) for c in range(w[2], w[3]) if (r, c) in cells}
        assert {(r, c) for g in clipped for r in range(g.r0, g.r1) for c in range(g.c0, g.c1)} == (
            inside
        )


def test_selection_at_ten_billion_rows() -> None:
    sel = Selection64(N10, M6)
    sel.click(5, 5)
    sel.shift_click(N10 - 1, M6 - 1)
    assert sel.count() == (N10 - 5) * (M6 - 5)
    assert sel.current == (N10 - 1, M6 - 1)
    assert sel.anchor == (5, 5)
    sel.select_all()
    assert sel.count() == N10 * M6 == 10**16
    assert sel.copy_cells() == 10**16
    # Two cells far apart copy as a 2 × 1 TSV, not as the 10**10-cell bounding box (7 #4).
    sel.click(0, 0)
    sel.ctrl_click(N10 - 1, 0)
    assert sel.count() == 2
    assert sel.copy_cells() == 2
    assert sel.spans() == (((0, 1), (N10 - 1, N10)), ((0, 1),))
    assert sel.bounding() == CellRange(0, N10, 0, 1)
    assert sel.bounding() is not None
    assert sel.bounding().cells == N10  # type: ignore[union-attr]
    many = Selection64(N10, M6)
    rnd = random.Random(9)
    for _ in range(50):
        r0, c0 = rnd.randrange(N10 - 10**6), rnd.randrange(M6 - 100)
        many.ranges.append(CellRange(r0, r0 + rnd.randint(1, 10**6), c0, c0 + rnd.randint(1, 100)))
    t0 = time.perf_counter()
    count = many.count()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert 0 < count <= sum(g.cells for g in many.ranges)
    assert elapsed_ms <= ui_limit(5.0)  # 0.17-0.19 ms measured for 50 ranges [GR10]


def test_selection_commands() -> None:
    sel = Selection64(100, 10)
    assert sel.count() == 0
    assert sel.bounding() is None
    assert sel.spans() == ((), ())
    sel.click(10, 3)
    assert (sel.anchor, sel.current, sel.ranges) == ((10, 3), (10, 3), [CellRange(10, 11, 3, 4)])
    sel.drag(12, 5)  # a drag extends from the press cell
    assert sel.ranges == [CellRange(10, 13, 3, 6)]
    sel.shift_click(8, 1)  # extends from the anchor, replacing the last range
    assert sel.ranges == [CellRange(8, 11, 1, 4)]
    assert sel.current == (8, 1)
    sel.ctrl_click(50, 9)  # adds a range; the new cell is the anchor
    assert sel.ranges == [CellRange(8, 11, 1, 4), CellRange(50, 51, 9, 10)]
    assert sel.anchor == (50, 9)
    sel.shift_click(52, 9)
    assert sel.ranges == [CellRange(8, 11, 1, 4), CellRange(50, 53, 9, 10)]
    assert sel.count() == 9 + 3
    sel.collapse()
    assert sel.ranges == [CellRange(52, 53, 9, 10)]
    assert sel.anchor == (52, 9)
    sel.select_rows(7, 3)  # inclusive, either order
    assert sel.ranges == [CellRange(3, 8, 0, 10)]
    sel.select_cols(4, 4)
    assert sel.ranges == [CellRange(0, 100, 4, 5)]
    sel.click(-5, 99)  # clamped into the grid
    assert sel.current == (0, 9)
    sel.select_all()
    sel.set_extent(50, 4)  # a dims change: everything clipped and clamped
    assert sel.ranges == [CellRange(0, 50, 0, 4)]
    assert sel.current == (0, 3)
    sel.ranges = [CellRange(60, 70, 0, 1)]
    sel.set_extent(50, 4)
    assert sel.ranges == []
    empty = Selection64(0, 5)
    empty.click(3, 3)
    empty.ctrl_click(1, 1)
    empty.shift_click(2, 2)
    empty.select_all()
    empty.select_rows(0, 3)
    empty.select_cols(0, 3)
    empty.collapse()
    assert empty.ranges == []
    assert empty.count() == 0
    assert empty.copy_cells() == 0


# ============================================================================== SliceSpec


def _datasets_in(path: Path) -> list[tuple[str, tuple[int, ...], bool]]:
    """(path, shape, compound) of every dataset with a dataspace in one file."""
    found: list[tuple[str, tuple[int, ...], bool]] = []

    def visit(obj_name: str, obj: object) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        shape = obj.id.shape
        if shape is None:
            return
        info = describe_type(obj.id.get_type())
        compound = info.hdf5_class == "compound" and not info.is_complex
        found.append((f"/{obj_name}", tuple(int(s) for s in shape), compound))

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return found


def _ci_dataset_shapes(fixtures: FixtureStore) -> Iterator[tuple[str, tuple[int, ...], bool]]:
    """(file:path, shape, compound) of every distinct dataset shape in the ci fixtures (every
    zoo.h5 dataset)."""
    files = [
        ("zoo", "zoo.h5"),
        ("zoo", "userblock.h5"),
        ("zoo", "mat73.mat"),
        ("zoo", "vds_src_0.h5"),
        ("huge_sparse", "huge_sparse.h5"),
        ("huge_contig", "huge_contig.h5"),
        ("big_table", "big_table.h5"),
        ("pandas_store", "pandas_store.h5"),
        ("wide_group", "wide_group.h5"),
    ]
    seen: set[tuple[tuple[int, ...], bool]] = set()
    for name, filename in files:
        for obj_path, shape, compound in _datasets_in(fixtures.path(name, filename)):
            if (shape, compound) not in seen or filename == "zoo.h5":
                seen.add((shape, compound))
                yield f"{filename}:{obj_path}", shape, compound


def test_slice_spec_default_for_every_ci_shape(fixtures: FixtureStore) -> None:
    shapes = list(_ci_dataset_shapes(fixtures))
    assert len(shapes) > 50
    by_path = {where: (shape, compound) for where, shape, compound in shapes}
    for where, shape, compound in shapes:
        spec = SliceSpec.default(shape, compound=compound)
        ndim = len(shape)
        assert spec.shape == shape
        assert spec.index == (0,) * ndim, where
        if ndim == 0:
            assert (spec.row_dim, spec.col_dim, spec.sliders, spec.nrows) == (-1, None, (), 1)
            continue
        assert spec.nrows == shape[spec.row_dim]
        if ndim == 1:
            assert (spec.row_dim, spec.col_dim) == (0, None)
        elif compound:
            assert spec.col_dim is None
            longest = max(shape)
            assert shape[spec.row_dim] == longest
            assert all(s < longest for s in shape[spec.row_dim + 1 :]), where  # ties: the last
        elif ndim == 3 and shape[2] <= 4:
            assert (spec.row_dim, spec.col_dim) == (0, 1), where
        else:
            assert (spec.row_dim, spec.col_dim) == (ndim - 2, ndim - 1), where
        others = tuple(d for d in range(ndim) if d not in (spec.row_dim, spec.col_dim))
        assert spec.sliders == (() if 0 in shape else others), where
        assert not spec.transposed
    expected = {
        "zoo.h5:/shapes/five_d": (3, 4, (0, 1, 2)),
        "zoo.h5:/shapes/six_d": (4, 5, (0, 1, 2, 3)),
        "zoo.h5:/images/rgb": (0, 1, (2,)),
        "zoo.h5:/images/stack": (1, 2, (0,)),
        "zoo.h5:/netcdf/temperature": (1, 2, (0,)),
        "zoo.h5:/shapes/compound_2d": (0, None, (1,)),
        "zoo.h5:/shapes/zero_3d": (0, 1, ()),
        "zoo.h5:/shapes/zero_2d": (0, 1, ()),
        "zoo.h5:/shapes/zero_cols": (0, 1, ()),
        "zoo.h5:/shapes/zero_compound": (0, None, ()),
        "zoo.h5:/shapes/scalar_f8": (-1, None, ()),
        "zoo.h5:/dtypes/compound_wide": (0, None, ()),
        "huge_sparse.h5:/grid_1e10x1e6": (0, 1, ()),
        "big_table.h5:/table": (0, None, ()),
    }
    for where, (row, col, sliders) in expected.items():
        shape, compound = by_path[where]
        spec = SliceSpec.default(shape, compound=compound)
        assert (spec.row_dim, spec.col_dim, spec.sliders) == (row, col, sliders), where
    assert by_path["zoo.h5:/shapes/compound_2d"] == ((1000, 4), True)
    assert SliceSpec.default((10**6, 2), compound=True).row_dim == 0  # not a 2-row grid
    assert SliceSpec.default((4, 4), compound=True).row_dim == 1  # ties: the last
    assert SliceSpec.default((3, 3, 5), compound=False).sliders == (0,)
    assert SliceSpec.default((np.int64(5), np.int64(6)), compound=False).shape == (5, 6)  # type: ignore[arg-type]


def test_slice_spec_dims_and_index() -> None:
    spec = SliceSpec.default((24, 10, 20), compound=False)
    assert (spec.row_dim, spec.col_dim, spec.sliders) == (1, 2, (0,))
    s2 = spec.with_index(0, 7)
    assert s2.index == (7, 0, 0)
    assert spec.with_index(0, 10**9).index == (23, 0, 0)  # clamped
    assert spec.with_index(0, -3).index == (0, 0, 0)
    with pytest.raises(ValueError, match="no slider"):
        spec.with_index(1, 3)
    swapped = s2.swapped()
    assert (swapped.row_dim, swapped.col_dim, swapped.index) == (2, 1, (7, 0, 0))
    assert swapped.transposed
    assert swapped.nrows == 20
    # Picking the other picker's dimension swaps the two.
    assert s2.with_dims(2, 2) == SliceSpec((24, 10, 20), 2, 1, (7, 0, 0))  # rows took columns'
    assert s2.with_dims(1, 1) == SliceSpec((24, 10, 20), 2, 1, (7, 0, 0))  # columns took rows'
    rows0 = s2.with_dims(0, 2)  # rows now dimension 0: dimension 1 becomes a slider at 0
    assert (rows0.row_dim, rows0.col_dim, rows0.index, rows0.sliders) == (0, 2, (0, 0, 0), (1,))
    assert not rows0.transposed
    assert rows0.with_dims(2, 0).transposed
    with pytest.raises(ValueError, match="outside"):
        s2.with_dims(3, 1)
    with pytest.raises(ValueError, match="column dimension"):
        s2.with_dims(0, None)
    comp = SliceSpec.default((5, 1000, 3), compound=True)
    assert (comp.row_dim, comp.sliders) == (1, (0, 2))
    assert comp.with_dims(0, None).sliders == (1, 2)
    assert comp.swapped() is comp
    with pytest.raises(ValueError, match="column dimension"):
        comp.with_dims(0, 2)
    scalar = SliceSpec.default((), compound=False)
    assert scalar.nrows == 1
    with pytest.raises(ValueError, match="scalar"):
        scalar.with_dims(0, None)


def test_slice_spec_validation() -> None:
    with pytest.raises(ValueError, match="does not match"):
        SliceSpec((3, 4), 0, 1, (0,))
    with pytest.raises(ValueError, match="row_dim"):
        SliceSpec((3, 4), 2, None, (0, 0))
    with pytest.raises(ValueError, match="col_dim"):
        SliceSpec((3, 4), 0, 0, (0, 0))
    with pytest.raises(ValueError, match="not 0"):
        SliceSpec((3, 4), 0, 1, (1, 0))
    with pytest.raises(ValueError, match="outside dimension"):
        SliceSpec((3, 4, 5), 1, 2, (3, 0, 0))
    with pytest.raises(ValueError, match="scalar"):
        SliceSpec((), 0, None, ())
    with pytest.raises(ValueError, match="negative"):
        SliceSpec((-1,), 0, None, (0,))
    assert SliceSpec((2, 0, 3), 0, 1, (0, 0, 0)).sliders == ()


# ============================================================================== TileGeometry


def _info(
    shape: tuple[int, ...] | None,
    dtype: object,
    *,
    chunks: tuple[int, ...] | None = None,
    filters: tuple[FilterInfo, ...] = (),
    layout: Layout | None = None,
) -> NodeInfo:
    """A synthetic dataset NodeInfo (metadata only)."""
    if layout is None:
        layout = Layout.CHUNKED if chunks else Layout.CONTIGUOUS
    return NodeInfo(
        path="/x",
        name="x",
        kind=NodeKind.DATASET,
        shape=shape,
        is_empty=shape is None,
        dtype_info=describe_dtype(np.dtype(dtype)),  # type: ignore[call-overload]
        layout=layout,
        chunks=chunks,
        filters=filters,
    )


def _geom(
    info: NodeInfo,
    *,
    budget: int = 512 * MiB,
    elem_bytes: int = 0,
    bypass: bool = False,
    spec: SliceSpec | None = None,
) -> TileGeometry:
    compound = info.dtype_info is not None and (
        info.dtype_info.hdf5_class == "compound" and not info.dtype_info.is_complex
    )
    if spec is None:
        spec = SliceSpec.default(info.shape or (), compound=compound)
    return TileGeometry.for_dataset(
        info,
        spec,
        block_cache_limit=MemoryBudget(budget).limit("block_cache"),
        elem_bytes=elem_bytes,
        cache_bypass=bypass,
    )


@pytest.fixture(scope="module")
def fixture_infos(fixtures: FixtureStore) -> dict[str, NodeInfo]:
    wanted = {
        ("zoo", "zoo.h5"): [
            "/dtypes/int32", "/dtypes/vlen_utf8", "/dtypes/compound_wide",
            "/dtypes/compound_nested", "/dtypes/compound_refs", "/dtypes/complex128",
            "/dtypes/fixed_s4096", "/shapes/compound_2d",
            "/shapes/scalar_f8", "/shapes/scalar_compound", "/shapes/six_d", "/shapes/null_f4",
            "/shapes/zero_3d", "/shapes/zero_cols", "/netcdf/temperature", "/images/rgb",
            "/layouts/contiguous",
        ],
        ("big_table", "big_table.h5"): ["/table"],
        ("huge_sparse", "huge_sparse.h5"): ["/bigchunk_128m", "/sparse", "/grid_1e10x1e6"],
        ("huge_contig", "huge_contig.h5"): ["/contig_200g", "/contig_2d_400g"],
    }  # fmt: skip
    out: dict[str, NodeInfo] = {}
    budget = MemoryBudget(256 * MiB)
    for (name, filename), paths in wanted.items():
        with open_file(fixtures.path(name, filename), budget) as handle:
            for p in paths:
                out[p] = inspect_node(handle, p)
    return out


def test_the_tile_table_on_ci_fixtures(fixture_infos: dict[str, NodeInfo]) -> None:
    infos = fixture_infos
    # 1-D, fixed-size type: TILE_ROWS_1D × 1.
    g = _geom(infos["/dtypes/int32"])
    assert (g.kind, g.tile_rows, g.tile_cols, g.ncols, g.heavy) == (
        "plain",
        TILE_ROWS_1D,
        1,
        1,
        False,
    )
    g = _geom(infos["/contig_200g"])
    assert (g.kind, g.nrows, g.tile_rows) == ("plain", 26_843_545_600, TILE_ROWS_1D)
    # 1-D holding objects: TILE_ROWS_OBJECT.
    g = _geom(infos["/dtypes/vlen_utf8"])
    assert (g.kind, g.tile_rows) == ("plain", TILE_ROWS_OBJECT)
    # A complex compound is one column, not a record.
    assert _geom(infos["/dtypes/complex128"]).kind == "plain"
    # Compound up to 1 KiB: all fields in one group (one block serves every column [RD5]).
    g = _geom(infos["/table"])
    assert (g.kind, g.tile_rows, g.ncols) == ("record", TILE_ROWS_OBJECT, 7)
    assert g.group_fields is None
    assert g.group_cols == ((0, 7),)
    assert g.elem_bytes == infos["/table"].itemsize
    nested = _geom(infos["/dtypes/compound_nested"])
    assert (nested.ncols, nested.group_cols) == (7, ((0, 7),))  # pos.x, pos.err.sx ... leaves
    # Wide compound: aligned groups of 64 top-level fields.
    info = infos["/dtypes/compound_wide"]
    assert info.itemsize > WIDE_COMPOUND_BYTES
    g = _geom(info)
    assert g.kind == "record"
    assert g.ncols == 2340
    assert g.group_fields is not None
    assert g.group_cols is not None
    assert len(g.group_fields) == len(g.group_cols) == math.ceil(2340 / FIELD_GROUP)
    assert info.dtype_info is not None
    names = [m.name for m in info.dtype_info.fields]
    for k, (fields, (c0, c1)) in enumerate(zip(g.group_fields, g.group_cols, strict=True)):
        assert fields == tuple(names[k * FIELD_GROUP : (k + 1) * FIELD_GROUP])
        assert (c0, c1) == (k * FIELD_GROUP, min(2340, (k + 1) * FIELD_GROUP))  # flat fields
    assert g.tile_cols == FIELD_GROUP
    assert g.elem_bytes == 64 * 4  # the widest group's row
    # 2-D and N-D: 256 × 64 (bounded).
    for path in ("/sparse", "/grid_1e10x1e6", "/contig_2d_400g", "/layouts/contiguous"):
        g = _geom(infos[path])
        assert (g.kind, g.tile_rows, g.tile_cols) == ("matrix", TILE_ROWS_2D, TILE_COLS), path
    g = _geom(infos["/netcdf/temperature"])
    assert (g.kind, g.nrows, g.ncols, g.tile_rows, g.tile_cols) == ("matrix", 10, 20, 256, 64)
    g = _geom(infos["/shapes/six_d"])  # chunks (1, 2, 3, 2, 2, 3): 256 chunks at most
    assert (g.tile_rows, g.tile_cols) == (16, 64)
    assert math.ceil(16 / 2) * math.ceil(64 / 3) <= TILE_MAX_CHUNKS
    # A compound with ndim >= 2 is a record on its longest axis.
    g = _geom(infos["/shapes/compound_2d"])
    assert (g.kind, g.nrows, g.ncols) == ("record", 1000, 3)
    # Scalars: the whole value.
    g = _geom(infos["/shapes/scalar_f8"])
    assert (g.kind, g.nrows, g.ncols, g.tile_rows) == ("scalar", 1, 1, 1)
    g = _geom(infos["/shapes/scalar_compound"])
    assert (g.kind, g.ncols) == ("scalar", 3)
    # Zero-size and null: no tiles.
    for path in ("/shapes/zero_3d", "/shapes/zero_cols", "/shapes/null_f4"):
        g = _geom(infos[path])
        spec = SliceSpec.default(infos[path].shape or (), compound=False)
        assert g.tiles((0, 100), (0, 100), spec) == [], path


@pytest.mark.parametrize(
    ("budget", "box"),
    [(64 * MiB, (4096, 64)), (512 * MiB, (4096, 512)), (2 * GiB, (4096, 512))],
)
def test_bigchunk_128m_read_boxes(
    fixture_infos: dict[str, NodeInfo], budget: int, box: tuple[int, int]
) -> None:
    """Heavy when filtered, its 128 MiB chunk above 32 MiB and the chunk cache bypassed: boxes of
    4,096 × 64 at 64 MiB and 4,096 × 512 from 512 MiB (16 MiB) [V3]; at 2 GiB the dataset has
    its own chunk cache (``cache_bypass=False``) and is not heavy."""
    info = fixture_infos["/bigchunk_128m"]
    assert (info.chunk_bytes or 0) > DECODE_DEBOUNCE_BYTES
    g = _geom(info, budget=budget, bypass=True)
    assert g.heavy
    assert (g.tile_rows, g.tile_cols) == (TILE_ROWS_2D, TILE_COLS)
    assert (g.box_rows, g.box_cols) == box
    limit = MemoryBudget(budget).limit("block_cache")
    box_bytes = min(SUPER_BOX_MAX_BYTES, limit // 8)
    assert g.box_rows * g.box_cols * g.elem_bytes <= box_bytes <= limit // 4
    spec = SliceSpec.default((8192, 8192), compound=False)
    key = TileKey(0, (0, 1), (0, 0), 3, 5)
    c0 = 320 // box[1] * box[1]
    assert g.read_box(key) == (0, box[0], c0, c0 + box[1])
    calm = _geom(info, budget=budget, bypass=False)
    assert not calm.heavy
    assert (calm.box_rows, calm.box_cols) == (TILE_ROWS_2D, TILE_COLS)
    assert calm.read_box(key) == calm.tile_rect(key) == (768, 1024, 320, 384)
    assert calm.box_key(key) == (0, 768, 1024, 320, 384)
    # Every tile asks for the box that holds it, and the boxes of one chunk tile it.
    tiles = g.tiles((0, 8192), (0, 8192), spec)
    assert len(tiles) == 32 * 128
    by_box: dict[tuple[int, int, int, int, int], list[TileKey]] = {}
    for t in tiles:
        r0, r1, c0, c1 = g.tile_rect(t)
        b = g.box_key(t)
        assert b[1] <= r0 < r1 <= b[2]
        assert b[3] <= c0 < c1 <= b[4]
        assert b[1] // 4096 == (b[2] - 1) // 4096  # one chunk per box
        assert b[3] // 4096 == (b[4] - 1) // 4096
        by_box.setdefault(b, []).append(t)
    assert sum((b[2] - b[1]) * (b[4] - b[3]) for b in by_box) == 8192 * 8192  # no overlap
    assert all(len(v) == (box[0] // 256) * (box[1] // 64) for v in by_box.values())


@pytest.mark.parametrize(
    ("shape", "chunks", "budget", "box_rows", "box_cols"),
    [
        ((10**6, 1000), (65536, 128), 256 * MiB, 26_112, 64),
        ((10**6, 1000), (65536, 128), 2 * GiB, 32_768, 64),
        ((10**6, 1000), (65536, 128), 64 * MiB, 6_400, 64),
        ((10**8,), (8_388_608,), 256 * MiB, 1_675_264, 1),
        ((10**8,), (8_388_608,), 2 * GiB, 2_097_152, 1),
        ((10**8,), (8_388_608,), 64 * MiB, 417_792, 1),
    ],
)
def test_read_boxes_of_large_gzip_chunks(
    shape: tuple[int, ...], chunks: tuple[int, ...], budget: int, box_rows: int, box_cols: int
) -> None:
    """V3's boxes: bounded by ``box_bytes`` = min(16 MiB, block_cache / 8), which is at most a
    quarter of the BlockCache account (its per-entry limit), so a box is decoded once."""
    g = _geom(_info(shape, "<f8", chunks=chunks, filters=(GZIP,)), budget=budget, bypass=True)
    assert g.heavy
    assert (g.box_rows, g.box_cols) == (box_rows, box_cols)
    limit = MemoryBudget(budget).limit("block_cache")
    box_bytes = min(SUPER_BOX_MAX_BYTES, limit // 8)
    assert g.box_rows * g.box_cols * g.elem_bytes <= box_bytes <= limit // 4
    assert g.box_rows % g.tile_rows == 0
    assert g.box_cols % g.tile_cols == 0
    spec = SliceSpec.default(shape, compound=False)
    # Boxes are counted from each chunk's first row and end with the chunk.
    last = g.tiles((chunks[0] - 1, chunks[0]), (0, 1), spec)[0]
    r0, r1, _, _ = g.read_box(last)
    assert r1 == chunks[0]
    assert r0 % chunks[0] % box_rows == 0
    nxt = g.tiles((chunks[0], chunks[0] + 1), (0, 1), spec)[0]
    assert g.read_box(nxt)[0] == chunks[0]


def test_boxes_hold_their_tiles_when_chunks_are_not_tile_aligned() -> None:
    """A 3,000 × 3,000 float64 chunk (72 MB) is no multiple of the 256 × 64 tile: boxes are then
    counted from 0 (a box may straddle two chunks), and still hold every tile whole."""
    g = _geom(_info((20_000, 20_000), "<f8", chunks=(3000, 3000), filters=(GZIP,)), bypass=True)
    assert g.heavy
    assert (g.chunk_rows, g.chunk_cols) == (0, 0)
    spec = SliceSpec.default((20_000, 20_000), compound=False)
    rnd = random.Random(4)
    for _ in range(500):
        r, c = rnd.randrange(20_000), rnd.randrange(20_000)
        (key,) = g.tiles((r, r + 1), (c, c + 1), spec)
        t = g.tile_rect(key)
        b = g.read_box(key)
        assert b[0] <= t[0] < t[1] <= b[1]
        assert b[2] <= t[2] < t[3] <= b[3]
        assert (b[1] - b[0]) * (b[3] - b[2]) * 8 <= 16 * MiB


def test_heavy_needs_a_filter_a_big_chunk_and_a_bypassed_cache() -> None:
    big = (4096, 4096)
    assert _geom(_info((8192, 8192), "<f8", chunks=big, filters=(GZIP,)), bypass=True).heavy
    assert not _geom(_info((8192, 8192), "<f8", chunks=big), bypass=True).heavy  # no filter
    assert not _geom(
        _info((8192, 8192), "<f8", chunks=(1024, 1024), filters=(GZIP,)), bypass=True
    ).heavy  # 8 MiB chunk: decoded in about 8 ms
    assert not _geom(_info((8192, 8192), "<f8", chunks=big, filters=(GZIP,)), bypass=False).heavy
    assert not _geom(_info((8192, 8192), "<f8"), bypass=True).heavy  # contiguous
    # A heavy compound is read in row boxes, group by group.
    rec = np.dtype([("a", "<f8"), ("b", "<i4")])
    g = _geom(
        _info((10**8,), rec, chunks=(4_000_000,), filters=(GZIP,)), bypass=True, budget=256 * MiB
    )
    assert (g.kind, g.heavy) == ("record", True)
    assert g.box_rows % g.tile_rows == 0
    assert g.box_rows * g.elem_bytes <= 16 * MiB
    key = TileKey(0, (0, None), (0,), 5, 0)
    assert g.read_box(key)[2:] == g.tile_rect(key)[2:] == (0, 2)


@pytest.mark.parametrize(
    ("label", "shape", "dtype", "chunks", "estimate", "tile"),
    [
        ("f8 1-row chunks", (10**6,), "<f8", (1,), 0, (256, 1)),
        ("f8 1,024-row chunks", (10**6,), "<f8", (1024,), 0, (4096, 1)),
        ("f8(256,256) cells", (100_000,), ("<f8", (256, 256)), (4,), 0, (4, 1)),
        ("300 KB vlen blobs", (256,), "vlen_u1", (64,), 300_120, (4, 1)),
        ("record 50 B", (10**6,), "rec50", (65536,), 0, (1024, 7)),
        ("matrix 1,024 chunks", (10**6, 10**6), "<f8", (1024, 1024), 0, (256, 64)),
        ("matrix 1×1 chunks", (10**6, 10**6), "<f8", (1, 1), 0, (16, 16)),
        ("matrix 1×1,000 chunks", (10**6, 10**6), "<f8", (1, 1000), 0, (256, 64)),
        ("matrix f8(16,16) cells", (10**4, 10**4), ("<f8", (16, 16)), (64, 64), 0, (16, 64)),
        ("matrix f8(256,256) cells", (10**4, 10**4), ("<f8", (256, 256)), (1, 1), 0, (4, 1)),
    ],
)
def test_tile_sizes_of_the_revision_probe(  # noqa: PLR0917  (parametrized)
    label: str,
    shape: tuple[int, ...],
    dtype: object,
    chunks: tuple[int, ...],
    estimate: int,
    tile: tuple[int, int],
) -> None:
    """The tile examples of ``$PROBES/revise/box_geom.out`` [V2][V3]."""
    if dtype == "vlen_u1":
        dtype = h5py.vlen_dtype(np.uint8)
    elif dtype == "rec50":
        dtype = np.dtype(
            [
                ("a", "<f8"),
                ("b", "<f8"),
                ("c", "<f8"),
                ("d", "<f8"),
                ("e", "<f8"),
                ("f", "<i8"),
                ("g", "S2"),
            ]
        )
    g = _geom(_info(shape, dtype, chunks=chunks), elem_bytes=estimate)
    assert (g.tile_rows, g.tile_cols) == tile, label


def test_the_variable_length_estimate_shrinks_tiles() -> None:
    vlen = _info((10**6,), h5py.vlen_dtype(np.dtype("<f8")))
    assert _geom(vlen).tile_rows == TILE_ROWS_OBJECT
    g = _geom(vlen, elem_bytes=300_112)
    assert g.elem_bytes == 300_120  # an 8-byte object pointer plus the Slicer's estimate
    assert g.tile_rows == 4
    one = _geom(vlen, elem_bytes=64 * MiB)  # one element larger than a tile: one-row tiles
    assert one.tile_rows == 1
    rec = np.dtype([("id", "<i4"), ("note", h5py.string_dtype())])
    g = _geom(_info((10**6,), rec), elem_bytes=1_000_000)
    assert (g.kind, g.tile_rows) == ("record", 2)


def test_tiles_never_exceed_the_byte_and_chunk_bounds() -> None:
    """Random shapes, element sizes and chunks: every tile holds at most TILE_BYTES and spans at
    most TILE_MAX_CHUNKS chunks, unless one element is larger; sizes are powers of two."""
    rnd = random.Random(12)
    for _ in range(400):
        ndim = rnd.choice([1, 2, 3])
        shape = tuple(rnd.choice([1, 7, 1000, 10**6, 10**10]) for _ in range(ndim))
        cell = rnd.choice([1, 2, 8, 24, 1000, 70_000, 600_000, 3 * MiB])
        dtype = np.dtype("u1") if cell == 1 else np.dtype(("u1", (cell,)))
        chunked = rnd.random() < 0.7
        chunks = tuple(max(1, min(s, rnd.choice([1, 2, 3, 64, 1000, 65536]))) for s in shape)
        info = _info(shape, dtype, chunks=chunks if chunked else None)
        g = _geom(info)
        assert _pow2(g.tile_rows)
        assert _pow2(g.tile_cols)
        if g.kind == "matrix":
            spec = SliceSpec.default(shape, compound=False)
            assert spec.col_dim is not None
            nbytes = g.tile_rows * g.tile_cols * g.elem_bytes
            if g.elem_bytes <= TILE_BYTES:
                assert nbytes <= TILE_BYTES
            else:
                assert (g.tile_rows, g.tile_cols) == (1, 1)
            if chunked:
                span = math.ceil(g.tile_rows / chunks[spec.row_dim]) * math.ceil(
                    g.tile_cols / chunks[spec.col_dim]
                )
                assert span <= TILE_MAX_CHUNKS
            assert g.tile_rows >= min(MIN_TILE_ROWS_2D, g.tile_rows) or g.tile_cols == 1
        else:
            assert g.kind == "plain"
            assert g.tile_rows * g.elem_bytes <= TILE_BYTES or g.tile_rows == 1
            if chunked:
                assert math.ceil(g.tile_rows / chunks[0]) <= TILE_MAX_CHUNKS
        assert g.tile_rows <= max(TILE_ROWS_1D, TILE_ROWS_2D)


def test_object_rows_are_capped() -> None:
    assert OBJECT_ROWS_MAX >= TILE_ROWS_OBJECT
    g = _geom(_info((10**6, 10**6), h5py.string_dtype()))
    assert g.tile_rows <= OBJECT_ROWS_MAX


def test_tiles_at_ten_billion_by_a_million_are_visible_only(
    fixture_infos: dict[str, NodeInfo],
) -> None:
    info = fixture_infos["/grid_1e10x1e6"]
    spec = SliceSpec.default(info.shape or (), compound=False)
    g = _geom(info)
    assert (g.nrows, g.ncols) == (N10, M6)
    rows = (N10 - 40, N10)
    cols = (M6 - 30, M6)
    keys = g.tiles(rows, cols, spec)
    assert keys == [TileKey(0, (0, 1), (0, 0), (N10 - 1) // 256, (M6 - 1) // 64)]
    r0, r1, c0, c1 = g.tile_rect(keys[0])
    assert (r1, c1) == (N10, M6)  # clipped at both ends
    assert r0 == (N10 - 1) // 256 * 256
    assert c0 == (M6 - 1) // 64 * 64
    across = g.tiles((255, 257), (63, 65), spec)  # straddles a tile corner: 2 × 2 tiles
    assert [(k.tr, k.tc) for k in across] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert g.tiles((N10, N10 + 50), (0, 10), spec) == []  # past the end
    assert g.tiles((5, 5), (0, 10), spec) == []
    assert g.tiles((-50, 1), (-5, 1), spec) == [TileKey(0, (0, 1), (0, 0), 0, 0)]


def test_tiles_are_constant_time_in_the_column_count() -> None:
    """Never enumerated per column: the same viewport costs the same at 10**6 and 2**40
    columns [GR9]."""
    spec_small = SliceSpec((N10, M6), 0, 1, (0, 0))
    spec_huge = SliceSpec((N10, 2**40), 0, 1, (0, 0))
    small = _geom(_info((N10, M6), "<i8", chunks=(1024, 1024)), spec=spec_small)
    huge = _geom(_info((N10, 2**40), "<i8", chunks=(1024, 1024)), spec=spec_huge)

    def cost(g: TileGeometry, spec: SliceSpec, ncols: int) -> float:
        rnd = random.Random(1)
        samples = []
        for _ in range(500):
            r0, c0 = rnd.randrange(N10 - 40), rnd.randrange(ncols - 30)
            t0 = time.perf_counter()
            keys = g.tiles((r0, r0 + 40), (c0, c0 + 30), spec)
            samples.append((time.perf_counter() - t0) * 1000.0)
            assert 1 <= len(keys) <= 4
        return statistics.median(samples)

    a, b = cost(small, spec_small, M6), cost(huge, spec_huge, 2**40)
    assert a <= ui_limit(0.05)
    assert b <= ui_limit(0.05)
    assert b <= max(4 * a, ui_limit(0.02))


def test_record_tiles_follow_the_field_groups(fixture_infos: dict[str, NodeInfo]) -> None:
    info = fixture_infos["/dtypes/compound_wide"]
    g = _geom(info)
    spec = SliceSpec.default((100,), compound=True)
    keys = g.tiles((0, 40), (60, 130), spec)
    assert [(k.tr, k.tc) for k in keys] == [(0, 0), (0, 1), (0, 2)]
    assert g.tile_rect(keys[1]) == (0, 100, 64, 128)
    assert g.tiles((0, 40), (2339, 2340), spec)[0].tc == 36
    assert g.tile_rect(TileKey(0, (0, None), (0,), 0, 36)) == (0, 100, 2304, 2340)
    assert g.tiles((0, 40), (2340, 2400), spec) == []
    one = _geom(fixture_infos["/table"])
    keys = one.tiles((1000, 3000), (2, 5), SliceSpec.default((262_144,), compound=True))
    assert [(k.tr, k.tc) for k in keys] == [(0, 0), (1, 0), (2, 0)]


def test_tile_keys_carry_the_slice(fixture_infos: dict[str, NodeInfo]) -> None:
    info = fixture_infos["/netcdf/temperature"]
    spec = SliceSpec.default((24, 10, 20), compound=False).with_index(0, 5)
    g = _geom(info, spec=spec)
    (key,) = g.tiles((0, 10), (0, 20), spec)
    assert key == TileKey(0, (1, 2), (5, 0, 0), 0, 0)
    swapped = spec.swapped()
    g2 = _geom(info, spec=swapped)
    assert (g2.nrows, g2.ncols) == (20, 10)
    (key2,) = g2.tiles((0, 20), (0, 10), swapped)
    assert key2.dims == (2, 1)
    assert key2 != key
    assert {key: 1}.get(TileKey(0, (1, 2), (5, 0, 0), 0, 0)) == 1  # hashable, by value


def test_scale_sources() -> None:
    g = TileGeometry.for_scale(10**6)
    assert (g.kind, g.nrows, g.ncols, g.heavy) == ("plain", 10**6, 1, False)
    spec = SliceSpec((24, 10**6, 20), 1, 2, (7, 0, 0))
    rows = g.tiles((5000, 5040), (3, 9), spec, source=1)
    assert rows == [TileKey(1, (1, 2), (), 5000 // TILE_ROWS_OBJECT, 0)]
    col_scale = TileGeometry.for_scale(20)
    assert col_scale.tiles((5000, 5040), (3, 9), spec, source=2) == [TileKey(2, (1, 2), (), 0, 0)]
    slider = TileGeometry.for_scale(24)
    assert slider.tiles((0, 40), (0, 9), spec, source=3) == [TileKey(3, (1, 2), (), 0, 0)]
    assert g.tile_rect(rows[0]) == (4096, 5120, 0, 1)
    assert TileGeometry.for_scale(0).tiles((0, 10), (0, 1), spec, source=1) == []


def test_prefetch_in_the_scroll_direction(fixture_infos: dict[str, NodeInfo]) -> None:
    info = fixture_infos["/sparse"]
    spec = SliceSpec.default(info.shape or (), compound=False)
    g = _geom(info)
    cols = (100, 130)  # column tiles 1 and 2
    # Down: the viewport's bottom within 40 rows of the last needed tile's end.
    assert g.prefetch((180, 220), cols, spec, "down", PREFETCH_MIN_ROWS, 30) == [
        TileKey(0, (0, 1), (0, 0), 1, 1),
        TileKey(0, (0, 1), (0, 0), 1, 2),
    ]
    assert g.prefetch((100, 140), cols, spec, "down", PREFETCH_MIN_ROWS, 30) == []
    assert g.prefetch((300, 340), cols, spec, "up", PREFETCH_MIN_ROWS, 30) == []  # 44 rows in
    assert g.prefetch((280, 320), cols, spec, "up", PREFETCH_MIN_ROWS, 30) == [
        TileKey(0, (0, 1), (0, 0), 0, 1),
        TileKey(0, (0, 1), (0, 0), 0, 2),
    ]
    assert g.prefetch((0, 40), cols, spec, "up", 40, 30) == []  # nothing above row 0
    n = info.shape[0] if info.shape else 0
    assert g.prefetch((n - 40, n), cols, spec, "down", 40, 30) == []  # nothing below the end
    # Right/left: the next column tile for the visible rows.
    assert g.prefetch((0, 40), (100, 125), spec, "right", 40, 30) == [
        TileKey(0, (0, 1), (0, 0), 0, 2)
    ]
    assert g.prefetch((0, 40), (65, 90), spec, "right", 40, 30) == []
    assert g.prefetch((0, 40), (130, 160), spec, "left", 40, 30) == [
        TileKey(0, (0, 1), (0, 0), 0, 1)
    ]
    m = info.shape[1] if info.shape else 0
    assert g.prefetch((0, 40), (m - 30, m), spec, "right", 40, 30) == []
    assert g.prefetch((0, 40), (0, 30), spec, "left", 40, 30) == []
    with pytest.raises(ValueError, match="direction"):
        g.prefetch((0, 40), (0, 30), spec, "diagonal", 40, 30)  # type: ignore[arg-type]
    # Plain datasets prefetch rows only; scalars nothing.
    plain = _geom(fixture_infos["/contig_200g"])
    pspec = SliceSpec.default((26_843_545_600,), compound=False)
    assert plain.prefetch((4060, 4096), (0, 1), pspec, "down", 40, 1) == [
        TileKey(0, (0, None), (0,), 1, 0)
    ]
    assert plain.prefetch((4060, 4096), (0, 1), pspec, "right", 40, 1) == []
    scalar = _geom(fixture_infos["/shapes/scalar_f8"])
    assert (
        scalar.prefetch((0, 1), (0, 1), SliceSpec.default((), compound=False), "down", 40, 1) == []
    )
    # Records prefetch the next field group.
    wide = _geom(fixture_infos["/dtypes/compound_wide"])
    wspec = SliceSpec.default((100,), compound=True)
    assert wide.prefetch((0, 40), (100, 120), wspec, "right", 40, 20) == [
        TileKey(0, (0, None), (0,), 0, 2)
    ]
    assert wide.prefetch((0, 40), (130, 150), wspec, "left", 40, 20) == [
        TileKey(0, (0, None), (0,), 0, 1)
    ]
    assert wide.prefetch((0, 40), (2320, 2340), wspec, "right", 40, 20) == []


def test_scalar_geometry_has_one_tile(fixture_infos: dict[str, NodeInfo]) -> None:
    g = _geom(fixture_infos["/shapes/scalar_compound"])
    spec = SliceSpec.default((), compound=True)
    (key,) = g.tiles((0, 1), (0, 3), spec)
    assert key == TileKey(0, (-1, None), (), 0, 0)
    assert g.tile_rect(key) == (0, 1, 0, 3)
    assert g.read_box(key) == (0, 1, 0, 3)


def test_geometry_is_a_frozen_plain_record(fixture_infos: dict[str, NodeInfo]) -> None:
    g = _geom(fixture_infos["/sparse"])
    with pytest.raises(AttributeError):
        g.tile_rows = 5  # type: ignore[misc]
    assert all(
        type(getattr(g, name)) is int
        for name in (
            "nrows",
            "ncols",
            "tile_rows",
            "tile_cols",
            "box_rows",
            "box_cols",
            "elem_bytes",
        )
    )
    assert AUTO_COLUMN_MAX_PX < MAX_COLUMN_PX


# ============================================================================== GridSelection


def test_grid_selection_cells() -> None:
    spec = SliceSpec.default((N10, M6), compound=False)
    assert GridSelection(spec, (0, 2000), (10, 60), None, (), False).cells == 100_000
    one_d = SliceSpec.default((N10,), compound=False)
    assert GridSelection(one_d, (5, 15), None, None, (), False).cells == 10
    comp = SliceSpec.default((1000,), compound=True)
    assert GridSelection(comp, (0, 10), None, ("pos",), ("pos.x", "pos.y"), True).cells == 20
    assert GridSelection(comp, (0, 10), None, ("id", "value"), (), False).cells == 20
    assert GridSelection(comp, (0, 10), None, None, (), False).cells == 10
    assert GridSelection(spec, (5, 5), (0, 3), None, (), False).cells == 0


def test_the_module_is_qt_free_and_exports_its_api() -> None:
    from tinyh5.services import gridgeom

    assert "TileGeometry" in gridgeom.__all__
    assert "CellSource" in gridgeom.__all__
    source = Path(gridgeom.__file__).read_text("utf-8")
    assert "PySide6" not in source


def test_slice_spec_holds_python_ints() -> None:
    spec = SliceSpec(
        (np.int64(N10), np.int64(5)),  # type: ignore[arg-type]
        np.int64(0),  # type: ignore[arg-type]
        np.int32(1),  # type: ignore[arg-type]
        (np.int64(0), np.int64(0)),  # type: ignore[arg-type]
    )
    assert all(type(v) is int for v in (*spec.shape, *spec.index, spec.row_dim, spec.col_dim))
    assert type(spec.nrows) is int
    assert spec == SliceSpec((N10, 5), 0, 1, (0, 0))
    assert hash(spec) == hash(SliceSpec((N10, 5), 0, 1, (0, 0)))


def test_selection_count_stays_cheap_with_many_ranges() -> None:
    """3,000 Ctrl+clicks: the union is counted in a sweep that keeps only the ranges crossing
    each row band (the position line recounts after every click)."""
    sel = Selection64(N10, M6)
    rnd = random.Random(2)
    cells = set()
    sel.click(0, 0)
    cells.add((0, 0))
    for _ in range(3000):
        cell = (rnd.randrange(N10), rnd.randrange(M6))
        sel.ctrl_click(*cell)
        cells.add(cell)
    sel.ctrl_click(0, 0)  # a duplicate range counts once
    t0 = time.perf_counter()
    count = sel.count()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert count == len(cells)
    assert elapsed_ms <= ui_limit(20.0)
    stripes = Selection64(1000, 1000)  # overlapping rectangles: still exact
    for k in range(200):
        stripes.ranges.append(CellRange(k, k + 300, 2 * k, 2 * k + 5))
    brute = {(r, c) for g in stripes.ranges for r in range(g.r0, g.r1) for c in range(g.c0, g.c1)}
    assert stripes.count() == len(brute)
